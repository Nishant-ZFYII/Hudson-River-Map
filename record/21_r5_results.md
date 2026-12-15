# R5 -- the full-map deliverable, and what its evaluation showed

Written 2026-12-14, after R5 completed. Covers the run itself, the OOM that
cost a day, the evaluation, and a defect found in the R1-R4 backfills while
reading it.

---

## 1. The run

| | |
|---|---|
| config | `winner.args` + `--iters 30000 --split splat2/split.json` |
| scope | 19 chunks, 60 m core + 15 m overlap, 1,142 m |
| duration | 67 h 03 m (2026-12-11 11:35 -> 2026-12-14 06:49) |
| gaussians | 56,368,764 exported |
| render | 1920x1080, 8,130 frames, 135.5 s, 2,038 MB, 331 s to render |
| figures | 55 |

Per-chunk cost rose from 3 h 05 m (chunk 00, 133 views) to 4 h 35 m (chunk 18),
tracking view count rather than anything pathological.

## 2. The OOM, and the defect behind it

The first attempt at 60,000 iterations died at 23:27 on 2026-12-10, in chunk 00
at iteration ~36,300, with 12.6 M gaussians and 29.36 of 31.40 GiB in use.

**Root cause.** `DefaultStrategy` was constructed with
`refine_stop_iter=int(a.iters * 0.75)`. The densification *window* therefore
scaled with the iteration count. At the validated 15,000 iters it stops at
11,250 and the model plateaus; at 60,000 it kept cloning to 45,000. Choosing
60,000 from X2's "+12.93% per doubling" treated iterations as pure extra
optimisation of a fixed-size model. In this trainer they are not: **doubling
iterations also doubles the model.** The quality curve extrapolated was partly
a capacity curve, and capacity has a hard wall at 31.4 GiB.

**Fix** (`splat_train.py:521`): `refine_stop_iter=min(int(a.iters*0.75), 11250)`.
Runs at <=15,000 iters are bit-identical, so nothing already measured moves.

**Confirmed by measurement**, not inference -- chunk 00 of the restarted run:

| iteration | gaussians |
|---|---|
| 6,000 | 6,286,093 |
| 9,000 | 7,327,356 |
| 12,000 | 7,992,047 |
| 15,000 - 30,000 | 7,992,047 (flat) |

Peak memory 16.2 GiB of 31.8, against 29.4/31.4 at the crash. Memory is
released at each chunk boundary (`splat_train.py:848-849`,
`del params, optz, gts, msks, deps` then `empty_cache()`); observed dropping
16,223 -> 8,103 MiB between chunk 00 and chunk 01, so it does not accumulate.

**A second defect cost the 9 hours, not the first.** The watchdog tested
`pgrep -f 'splat_train.py.*R5_full15k'`, which also matched the *shell that
created the watchdog*, because that shell's argv contains the heredoc with the
pattern inside it. "Is the trainer alive" was therefore always true: when the
trainer died, the watchdog reported `STALLED ... (pid 4051028 alive)` -- that
pid being the creating shell -- and never exited. It also rewrote the alert
with `>` each cycle, so the timestamp always read as current, hiding a 23:27
failure behind an 08:58 mtime. v2 resolves every match through
`/proc/PID/comm` and greps the log for `OutOfMemoryError|Traceback`, so a crash
is caught by its exception text even if the liveness test fails again.

Both defects are the same shape as the ones already in `20_findings.md` s8:
**the failure path reported success.**

## 3. The evaluation

285 genuinely held-out views against 2,281 training views.

| metric | training views | held-out | gap |
|---|---|---|---|
| PSNR | 19.54 | 18.35 | -1.19 |
| SSIM | 0.379 | 0.252 | -0.127 |
| LPIPS | 0.476 | 0.523 | +0.047 |

Band coherence, and retention (held-out / training):

| band | training | held-out | retention |
|---|---|---|---|
| 1-2 px | 0.1149 | 0.0127 | **11.0%** |
| 2-4 px | 0.3001 | 0.1177 | **39.2%** |
| 4-8 px | 0.5461 | 0.3904 | 71.5% |
| 8-16 px | 0.6568 | 0.5735 | 87.3% |

The shape is exactly the one s41 reported: full retention at coarse scales,
near-total loss at the finest. **Gaussians can represent 1-2 px detail and
cannot place it so it survives a half-metre camera move.**

Geometry at shipped settings: median gaussian max-axis 1.95 cm, 95th pct
6.67 cm (the `--max_scale 0.07` clamp binding at the 99th), anisotropy median
32:1 against the 50:1 clamp, which binds for the top ~6% of the population.

## 4. A defect in the R1-R4 backfills, found while reading the above

Computing retention across all five full-map runs gave this:

| run | iters | b1 | b2 | b3 | b4 |
|---|---|---|---|---|---|
| R1_baseline | 5,000 | 1.038 | 1.030 | 1.016 | 1.012 |
| R2_capacity | 5,000 | 1.135 | 1.043 | 1.049 | 1.048 |
| R3_iterations | 15,000 | 1.327 | 1.102 | 1.057 | 1.040 |
| R4_artifact | 5,000 | 1.149 | 1.034 | 1.031 | 1.019 |
| R5_full15k | 30,000 | 0.110 | 0.392 | 0.715 | 0.873 |

Retention above 1.0 -- held-out scoring *better* than training, on every band
of every run -- is not a property any real split produces. Checking the stored
argv in each manifest:

```
R1_baseline      NO --split  (trained on ALL views)
R2_capacity      NO --split
R3_iterations    NO --split
R4_artifact      NO --split
R5_full15k       SPLIT: splat2
```

**R1-R4 trained on every view, including the 285 their "held-out" evaluation
then scored.** Those evaluations measure training views under another name.
Their retention figures are meaningless and no cross-run generalisation claim
may rest on them.

What survives: R1-R4's *training-view* quality numbers and their 55-figure
sets are valid, and the absolute coherence column is still a fair read of
fit quality. What does not: any statement of the form "R3 generalises better
than R1".

This is the third occurrence of the same error in this project --
`20_findings.md` s8 already records "six pre-campaign runs trained without a
held-out split", found the same way, by noticing a result that was too good.
The backfill scripts inherited the omission because they were written before
`--split` existed and were never revisited when it was added.

**R5 is the only full-map run in the project with a valid generalisation
measurement.**

## 5. Why R6 is gated, and whether to run it

Not a technical blocker. The data exists -- `splat_m10` (1,679 views) for R6a
and `splat_m05` (4,318 views) for R6b, both written by the run1 harvest -- the
code runs, and the OOM fix covers them.

The gate (`R6_iters.conf`, absent, no fallback) exists because **the iteration
count cannot be copied from R5.** R6b has 4,318 views against R5's 2,281, so
the same `--iters` gives each view 53% of the gradient steps. That is exactly
the confound s46 measured: merging at a fixed budget lost on every band
(t -3.4 to -5.2) with LPIPS t=+23.8, the largest effect against any arm in the
campaign, and the cause was 30.3 -> 15.8 steps per view, not the merge itself.
A default iteration count is precisely what would cause the harm, so the
scripts refuse to guess.

Matching R5's steps-per-view on `splat_m05` needs ~56,800 iterations:
19 chunks x 56,800 x ~0.35 s/it ~= **105 h**, four and a half days.

**Recommendation: do not run it for quality.** s47's Z2 repeated the merge at
matched epochs on one chunk and it still lost -- b2 t=-2.42, b3 t=-3.85,
b4 t=-4.32, LPIPS t=+9.24. The matched-epochs hypothesis, listed as the last
untested one in `20_findings.md` s6, has been tested and rejected. Spending
105 h to reproduce a known loss at full scale buys a completeness row in a
table, not a better map.

The case *for* running it is narrow: if the paper claims view density does not
help, a full-map demonstration is stronger evidence than a single chunk. That
is a publication argument, not an engineering one.

## 6. `_post.sh`'s "second render pass" -- there isn't one

`_post.sh:75` and `:80` are the two branches of an `if/else`, not two passes:

- **if** (full-map model): fit the backdrop with `bg_profile.py`, then render
  the whole route at 1920x1080, 60 fps, `--ss 2`, crf 10.
- **else** (chunk-scoped model): render a fixed 601.5-667.1 m window at
  1280x720, 30 fps, crf 16, with no backdrop fit.

R5 is a full-map model, took the `if` branch, and produced exactly the one
file it should have. Nothing failed. The earlier report that "the second pass
didn't run" was a misreading of the script.

## 7. The web viewer: two measurement artefacts, found 2026-12-14

Building a browser walkthrough of R5 took most of a day because two separate
problems each looked like a modelling defect.

### 7.1 The browser was rendering on the CPU

Every early viewer measurement ran at ~2.5-3.0 M splats/second regardless of
renderer (@mkkellogg/gaussian-splats-3d: 0.5 M at 6 FPS; Spark: 2.5 M at 1 FPS
and 0.4 M at 7 FPS). Two unrelated renderers converging on the same throughput
was the tell, and it was read late. Cause: X on this machine runs on the Intel
iGPU (PCI 8086:7d67), which this Mesa does not support, so Chrome's GL path
fell to `llvmpipe` and WebGL was blocklisted outright. Vulkan reaches the RTX
5090 fine, so `google-chrome --use-angle=vulkan --enable-features=Vulkan
--ignore-gpu-blocklist` gives hardware WebGL (verified headless:
`ANGLE (NVIDIA, Vulkan 1.4.341 (NVIDIA GeForce RTX 5090))`). Throughput went
from ~3 M to ~270 M splats/s. The decimation to 11%, the 40k horizon tier and
the 1.7x inflation hack were all compensating for software rasterisation and
were removed.

### 7.2 Spark stores splat centres as float16

With the GPU fixed, the full-resolution model rendered with severe dark bands
fanning across the pavement. Ruled out, each by direct test: the model (video
clean at the same spot), geometry encoding (covariance error < 1.3%), opacity
filtering, spherical harmonics (DC-only offline render clean), Spark's dilation
and opacity compensation (same `sqrt(detOrig/det)` formula as gsplat), LoD,
2x supersampling, camera pitch, near plane, a float32 .ply, and a 6:1
anisotropy clamp. None changed the bands.

Cause: Spark packs centres as float16. The scene sits ~1,040 m from the origin
(y in -1073..-1006), where float16 represents only every 1.0 m in y and every
0.125 m in x. Every gaussian snapped onto 1 m planes of constant y; with the
route heading 163 degrees those planes lie along the line of sight. Reproduced
exactly offline by rounding gsplat's centres to float16.

Fix: each section is exported relative to its own bbox centre (max local
extent 40.1 m, float16 step <= 3.1 cm) and placed with `mesh.position`.
Offline float16-local render is indistinguishable from float32; the browser
now matches the offline render at 52 FPS with 9.27 M gaussians resident.

Generalisation worth stating in the paper: any georeferenced splat map viewed
in a float16-centre renderer will do this. Most published scenes are captured
near their own origin and never meet it.

Why the float32 .ply test did not catch it: Spark repacks every input format
into the same float16 PackedSplats, so file precision was irrelevant.

## 8. Hosting the point cloud: Hugging Face rate limit (2026-12-15)

**What broke.** The true-colour map on GitHub Pages streamed its 454 MB octree from the
Hugging Face dataset through `resolve/` URLs. Potree reads an octree as thousands of
small byte ranges, and every one was a Hugging Face `resolve` request. Anonymous
visitors get **3,000 resolve requests per 5 minutes per IP address** (`RateLimit-Policy:
"fixed window";"resolvers";q=3000;w=300`). Measured offline by counting requests:
opening the map took ~1,600, 10 s of walking reached 3,000, and 100 s reached 11,000.
After that Hugging Face answered 429. Upstream Potree decoded the 429 page as point
data, those nodes stayed "loading" forever, and the map stopped. The splat Space on
the same IP then failed at `manifest.json`. Earlier checks loaded one view and never
counted requests, which is how it shipped.

**Fix.**
- The octree is served by GitHub Pages, split into five parts of ≤ 96 MiB
  (`parts.json`; SHA-256 of the concatenation equals the original).
- A page-side reader (`window.potreeFetchRange`, hooked into Potree at the two
  `HUDSON PATCH` sites) stitches ranges across parts and validates every response.
- Hugging Face is an automatic fallback. The page resolves each file **once** to its
  CDN link (`us.aws.cdn.hf.co`, `Expires` = 1 h) and reads ranges from the CDN,
  renewing the link 5 min early or on a 403.
- Measured on the live service: 751 CDN reads moved the resolver count by 7. CDN
  reads are not counted.

**Tests** (`tools/viewer_test/pcsources.mjs`, offline, staged site at its real
github.io address, Hugging Face simulated incl. the 302 to the CDN):
- 31/31 octree ranges byte-exact, 16 of them crossing part boundaries.
- Normal visit: 8,325 pieces from GitHub, 0 Hugging Face requests.
- GitHub down: 6,659 pieces via the CDN for 2 link requests.
- Links expiring every 400 reads: kept loading.
- 429 on link: rested the `t=` seconds, resumed.
- 8% random GitHub failures: all retried, no holes.

**Rule.** Never point a tiled or range-reading viewer at Hugging Face `resolve/` URLs
per piece. Resolve once, then read from the CDN. And when testing anything served by
a rate-limited host, count requests; the tests here share the user's IP and quota.
