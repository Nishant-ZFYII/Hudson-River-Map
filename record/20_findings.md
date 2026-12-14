# What the campaign found

`18_ablations.md` is 2,100 lines in the order things happened, including the
wrong turns. This is the same material organised by what it means, with every
claim pointing back to the section that measured it. Written 2026-12-10, while
R5 is still queued; the two open items are marked as open.

Read `winner.args` alongside this -- it carries the shipped configuration with
the evidence for each flag in comments, including the flags that were rejected
despite positive results.

---

## 1. The headline

A bare 3D Gaussian Splatting pipeline over LiDAR-initialised surfels was
improved by **+22.15%** in band-2 coherence on genuinely held-out views
(t = +3.93; the figure is +22.78% on the mixed evaluation set -- see s37 for why
those differ and which to quote) by switching
on three mechanisms that were already present in the code and disabled, then by
a further measured margin from a parameter that had never been varied. None of
it required more compute, a better GPU, or new data.

| change | effect | t |
|---|---|---|
| masked D-SSIM | +11.42% | +7.92 |
| Mip-Splatting antialiasing | +13.13% | +8.11 |
| anisotropy clamp 50:1 | needles 6.84% -> 2.17% | -- |
| **combined (N3)** | **+22.78%** | **+9.07** |
| depth weight 0.08 -> 0.32 | SSIM t=+4.96, LPIPS t=-4.81 | -- |
| supersampled render (ss=2) | b1 +11.50%, LPIPS -2.83% | +8.11 / -28.82 |

The levers are additive, which was predicted before measurement and held:
M1 + N1 predicted 22.93, observed 22.78.

---

## 2. Audit the machinery that is switched off, not the knobs that are on

Eight mechanisms were found disabled. This produced far more than parameter
tuning did.

| mechanism | why it was off | outcome |
|---|---|---|
| masked D-SSIM | structural loss computed over unsupervised pixels | **+11.42%** |
| antialiasing | `rasterize_mode='classic'`, no eps2d compensation | **+13.13%** |
| anisotropy clamp | did not exist; `--max_scale` bounds only the largest axis | **needles 6.84% -> 2.17%** |
| opacity reset | gsplat guard `step % n == 0 & step > 0` parses as `and (0 > 0)` | fixed, measured, **hurts** |
| gaussian splitting | needs max_axis > 0.45 m; `--max_scale` clamps to 0.07 m | fixed, 138k splits, **no change** |
| silhouette culling | `--disc` default 100 m, never fires | tested, **catastrophic** (-67%) |
| position LR decay | no scheduler anywhere | **no effect** |
| 3D gaussian evaluation | `with_eval3d=False` | **untestable** -- kernel asserts 3 channels, we render 4 |

Three were wins, four were measured losses, one could not be tested. The
measured losses matter as much: they close families of hypothesis permanently.

---

## 3. Audit after the optimiser too

The largest single perceptual gain in the whole project was **not** in the
training loop. Four findings in code nobody had questioned because it was not
where the modelling lived (s27-s32).

| finding | effect |
|---|---|
| renderer took one sample per output pixel | **b1 +11.50%, LPIPS -2.83%** -- the biggest LPIPS effect measured anywhere |
| eval scored gaussians the video never rendered | 15.3% population mismatch; reinterpreted Q4 |
| encoder discarded 3.3% of high-frequency energy | recovered for disk space alone (crf 14 -> 10) |
| backdrop was two hand-picked colours | wrong by **74/255** over ~half of every frame |
| no motion blur | measured, **left alone** -- costs 63% of high-frequency energy at this speed |

**The lesson generalises past this project.** The audit was scoped to the loss
function and the densification strategy, and for weeks that scope was invisible
because everything inside it was being examined so carefully.

---

## 4. Defaults that were never varied are not defaults that were chosen

Two parameters were constant across every run in the project's life.

- **`--depth_w 0.08`** was **two doublings below optimum** (s30). 0.04 is worse,
  0.16 better, 0.32 better again, and the curve has still not turned. Raising
  it improves photometric *and* perceptual metrics together -- stronger
  geometric anchoring stops gaussians drifting off-surface to chase photometric
  noise, and a gaussian in the right place renders better from a view it never
  saw.
- **`--grow_grad2d 8e-4`** was hardcoded inside the strategy constructor, not
  even exposed as a flag. It turns out to be **correctly chosen**: lowering it
  degrades memory, time, PSNR, SSIM, LPIPS, coherence, needles and faint
  fraction simultaneously, monotonically, with no trade anywhere (s44).

The difference between them is the point: one was two doublings below optimum
and the other was exactly right, with identical provenance -- a constant nobody
had ever varied. **"It has always been this value" carried no information in
either direction.** Only measurement separated them, and the campaign would
have been wrong to guess either way.

---

## 5. The metric has to be able to tell detail from artifact

PSNR is blind to sharpness here. The primary metric is band coherence,
`rho^2 x var(render)/var(photo)` over difference-of-Gaussian bands, because the
raw power ratio cannot tell real texture from needle artifacts -- and the
campaign produced a direct demonstration (s33): **N3 carries LESS fine-scale
energy than the baseline while being 22.78% better**, because the baseline's
extra energy was needles.

Three disciplines that repeatedly changed conclusions:

- **Pair every comparison per view.** Between-view variance swamps these
  effects. P1's photometric drops were called noise from summary means and were
  real when paired (SSIM t=-2.20, LPIPS t=+3.82).
- **Read effect sizes, not just t.** The linear-light experiment (s27a) returned
  |t| from 4 to 10 on deltas in the fourth decimal, because the comparison was
  nearly deterministic. Large t, negligible effect.
- **Pre-register.** Predictions were written before Q1-Q4 and before D1/D2.
  Q1 failed exactly as its pre-registered risk described, which is worth more
  than if it had succeeded.

---

## 6. What bounds the result

Corrected three times. The first two versions were wrong in opposite
directions, both because of how the evaluation set was composed (s37, s38); the
third named geometric accuracy as the constraint and was falsified by measuring
it (39a, 41). What follows is the current state, not a settled one.

| bound | status |
|---|---|
| warp ceiling, measured on the SAME held-out views | **we are BELOW it where it matters**: 0.15x at 1-2 px, 0.47x at 2-4 px; above it at 4-8 px (1.21x) and 8-16 px (1.52x) |
| capacity (more or finer gaussians) | **closed four ways**: seeding at the cloud's 1.29 cm limit; splitting (138k splits, no change); clone threshold at 4e-4 (D1, +32% gaussians, worse) and at 2e-4 (D2, +118% gaussians, 1.7x memory, 1.7x time, worse on every metric). gsplat's own default is the wrong one for `absgrad=True` |
| capture resolution | 1280x720 native, no higher-resolution imagery exists (s33). Real, but **not** the binding constraint |
| compute | **OPEN** -- X2 measures it on the shipped config |
| geometric accuracy | proposed as the binding constraint in s39, then **falsified** -- gaussians sit 5.75 mm from the LiDAR surface in every configuration and `depth_w` does not move it (39a) |
| view density, at FIXED compute | **measured, and it LOSES** (s46). Merging run1 at the same iteration budget: every coherence band down (t -3.4 to -5.2), LPIPS up with t=+23.8 -- the largest effect against any arm in the campaign. Cause: ~2x the views on the same budget gives each view HALF the gradient steps (30.3 -> 15.8) |
| view density, at MATCHED epochs | **OPEN** -- Z2 repeats the merge at 7,667 iterations so each view gets Z0's 30.3 steps. The last untested hypothesis |

### The diagnosis, after three corrections (s39 -> 39a -> 41)

Splitting the evaluation by train/held-out membership, by frequency band:

| band | training views | held-out | retention |
|---|---|---|---|
| 1-2 px | 0.1035 | 0.0052 | **5%** |
| 2-4 px | 0.3151 | 0.0701 | **22%** |
| 4-8 px | 0.5897 | 0.3684 | 62% |
| 8-16 px | 0.7165 | 0.5901 | 82% |

At 1-2 px on training views the model reaches **three times** what warping a
real photograph achieves on held-out views. **Gaussians can represent the fine
detail; they cannot place it so it survives a half-metre camera move.** The
deficit is generalisation, not representation.

My first explanation was sub-pixel geometric error. **It was wrong**, and the
record keeps the whole arc because the corrections are the useful part:

- **40a**: a global camera misalignment would explain it. Measured by phase
  correlation: 0.04-0.075 px, worth 1.7-3.3%. Excluded.
- **39a**: gaussians drifting off the LiDAR surface would explain it. Measured
  against the cloud: 5.75 mm median in *every* configuration, and `depth_w`
  moves it by 1% across an 8x range -- in the wrong direction. Excluded, and it
  means `depth_w` does not work the way s39 claimed.
- **41**: per-gaussian appearance fitted per view would explain it. Measured:
  **retention is invariant** across a 78% change in SH capacity, a 32% change
  in gaussian count, a 2.5x change in the anisotropy bound, and a 4x change in
  the depth weight. 1-2 px retention is 0.048-0.050 in all of them. Excluded.

**Every lever this campaign found changes how good the model is. None changes
how much of that quality survives the viewpoint change.** Retention is a
property of the scene and the capture geometry.

s42 supports that directly: coherence falls steeply with distance from the
nearest training view -- 0.0709 at 0.50 m, 0.0323 at 0.75 m on N3's own probes.
(Caveat in s42: the far set is extrapolation into a hole, not merely a longer
reach, so that is an upper bound on the pure distance effect.)

### So the answer is converging, and it is not the one s39 gave

For this method on this capture, **we are close to the limit** -- nine
configurations spanning every lever produce the same retention curve. The one
untested intervention changes the **data**, not the model: merging run1 roughly
halves the view spacing, which is the only thing that reduces the parallax the
fine detail has to survive. Z1 tests that on one chunk for ~35 minutes before
any full-map run commits to it.

The headroom against the warp (s38) is probably not reachable by tuning at all:
it comes from carrying real photographic texture, which argues for a different
representation rather than a different hyperparameter.

## 7. Open

- **X2** -- saturation on the shipped config. Decides R5's iteration count
  automatically (`decide_r5_iters.py`), and settles whether camera poses
  converge by 30k (s35 found them still moving at 4k).
- **R5** -- the full-map deliverable. ~23 h at 15k, ~46 h at 30k.
- **P6** (`depth_w 0.64`) -- more geometric anchoring. On the s39 account it
  should raise held-out b1/b2 specifically. Read it on held-out fine bands, not
  only on LPIPS, which mixes all scales.
- **V1/V2** (pose refinement off / 5x faster) -- pose is half the geometry and
  `--pose_lr 2e-5` has never been ablated. V1 is the control this project has
  never had: if refinement is absorbing model error rather than correcting
  calibration error, it is HURTING generalisation and R5 must not use it.
- **R6a/R6b** -- NOW GATED. They were configured to run R5's iteration count on
  ~2x the views, which s46 measures as producing a WORSE model than R5. Both
  scripts now exit unless `R6_iters.conf` names a deliberate budget; there is
  no fallback, because a default is what would cause the harm. Original note:
  the run1 merge, for angular diversity. On the s39 account this
  should help fine-band generalisation more than anything else queued, because
  it constrains geometry from directions the current capture never saw. It is
  also the only queued work that adds information rather than extracting more
  from what exists.

### Note on editing a running campaign

`ablation_figs.py` and a final `verdict.py` dump were added to the campaign
tail. They were initially held back from the live script, because bash reads a
running script incrementally and editing a region it may already have buffered
risks the change silently not applying. The campaign was subsequently restarted
from the master copy (to add the pose arms), so the live script now carries
them and no manual step is required -- verified by grepping `campaign_LIVE.sh`
rather than assuming.

The rule that produced this, and that still applies: **a Python file the
campaign invokes by path is safe to edit mid-run; the bash script bash is
executing is not.** `decide_depth.py` was changed mid-run on that basis and
took effect immediately.

---

## 8. Errors corrected in flight

Recorded because a findings document that lists only successes is not a record
of what happened.

| error | how it was caught |
|---|---|
| "73% of the ceiling" | compared a probe number to an eval number; withdrawn |
| "LPIPS detects the needles" | falsified by N1; the correlation was confounded with antialiasing |
| P1's photometric drops called noise | asserted from means without the paired test |
| Q4 reported as a +2.26% quality win | it is a consistency fix; the video already dropped those gaussians |
| config fingerprint omitted `ssim_masked`, `max_aniso` | two of the three shipped flags; checkpoints could resume across incompatible configs |
| supersampling fix built the sky at the wrong size | would have crashed the 46 h render at its final step |
| `bg_profile.py` could not take an absolute model path | would have silently skipped the backdrop fix; `splat_fly.py` already carried the fix for this exact bug |
| `bg_profile.py` rasterised the full map per view | ~42M gaussians, unwindowed, for ~570 views |
| six pre-campaign runs trained without a held-out split | found by checking why one of them "beat" the shipped config |
| the evaluation set is ~85% TRAINING views | every `d%` in the campaign; headline survives at +22.15%, but P5's SSIM claim is withdrawn |
| "we beat the warp ceiling at every band" | **retracted** -- our mixed-set score against the warp's split-agnostic one. We are at 0.15x and 0.47x in the fine bands |

The last four are in code written during this session, all in the render path,
all of which would have surfaced only at the end of the longest run in the
project. The pattern -- testing the measurement and not the plumbing -- is
worth carrying into the remaining work.
