# Ablations: what we changed, what it produced, and why

Hudson esplanade 3D Gaussian Splatting. All single-chunk ablations are chunk 2,
s = 120-180 m, 182 views, trained from the same 3,075,463 LiDAR surfel seeds and
evaluated on the same 30 views with the same evaluator. Numbers are reproducible
with `splat_eval.py`.

---

## 0. The diagnosis that drove every ablation

The delivered map scored **19.48 dB PSNR** against the photographs, where published
outdoor 3DGS sits at 24-27 dB. Before tuning anything we established WHERE the error
was, because tuning the wrong knob is how weeks disappear.

| hypothesis | test | result | verdict |
|---|---|---|---|
| per-image exposure drift | mean intensity render vs photo | bias **+0.0005**, per-view sd 0.019 | REJECTED. The trainer already learns a per-image gain/bias (`a_gain`/`a_bias`). |
| structural loss missing | read the loss | D-SSIM already present at weight 0.2 | REJECTED, already done |
| pose / extrinsic error | search +/-4 px per view for the best PSNR | **+0.29 dB** at ~1 px | REJECTED. LIO-SAM track, solved extrinsic and timestamp alignment are all essentially correct. |
| blur / under-fitting | radially averaged power spectrum, render/photo | 1.156 / 0.724 / 0.431 / **0.234** / **0.195** from low to high frequency | **CONFIRMED** |

We reproduce roughly **20% of the high-frequency power** in the photographs. That is
the photorealism gap expressed as one number, and it is an under-fitting signature.

---

## 1. Capacity: finer seeding  (`seed_voxel 0.022 -> 0.014`, `max_seed 4M -> 8M`)

**Hypothesis.** Gaussians are seeded on a 2.2 cm voxel grid. At focal length 835 px a
gaussian of diameter d at distance z subtends d/z x 835 pixels:

| distance | 1 m | 3 m | 5 m | 10 m | 20 m |
|---|---|---|---|---|---|
| footprint | 18.4 px | 6.1 px | 3.7 px | 1.8 px | 0.9 px |

The ground fills the frame from ~3 m to ~30 m, so across most of the image the spacing
between gaussian centres is coarser than the pixel grid. Nothing can represent detail
finer than its sample spacing.

**Result.**

| | PSNR | hi-freq ratio | gaussians | time |
|---|---|---|---|---|
| baseline | 20.665 dB | 0.1682 | 2,256,404 | 24m17s |
| finer seeding | 20.734 dB | 0.1796 | 3,108,765 | 1h26m |

**+0.07 dB and +7% relative sharpness for 38% more gaussians and ~2x the time.**

**Why it did not work.** Two measurements, both of which were available before the run
and which we should have checked first:

1. Halving the voxel gave only **+44%** seeds, not the ~150% the voxel ratio predicts.
   The cloud's own median point spacing is **0.0129 m**, so a 0.014 m voxel is already
   AT the LiDAR's resolution. There is no more geometry in the data to seed from.
2. Densification was already near-saturated, adding only **+10.6%** gaussians over a
   whole baseline run.

More gaussians do not help when gaussians were not the thing in short supply. The
binding constraint is the information in the supervision, not the capacity of the model.

---

## 2. Iterations: 5,000 -> 15,000

**Hypothesis.** At 5,000 iterations with `refine_stop_iter` at 75%, densification runs
from step 500 to 3,750 every 100 steps: **33 densification events against stock 3DGS's
145**. We give the optimiser less than a quarter of the opportunities it normally has
to grow structure.

**Result.**

| | PSNR | hi-freq ratio | LPIPS | gaussians | time |
|---|---|---|---|---|---|
| baseline 5k | 20.665 dB | 0.1682 | 0.5824 | 2,256,404 | 24m17s |
| 15k | 20.668 dB | **0.2639** | **0.5261** | 2,321,217 | 2h13m |

**PSNR is flat (+0.003 dB) while sharpness rises 57% relative and LPIPS improves 9.7%.**

**Why PSNR missed it.** Sharper detail that is sub-pixel misaligned keeps squared error
flat while looking dramatically better. PSNR is dominated by low-frequency content and
is the wrong instrument for this question. We led with it initially and it nearly cost
us the right conclusion.

**The trap we then walked into.** The power-spectrum ratio is itself not safe:

| | hi-freq ratio | aniso p99 | frac aniso > 50 |
|---|---|---|---|
| baseline 5k | 0.1682 | 90.9 | **2.76%** |
| 15k | 0.2639 | **1218.6** | **20.21%** |

The 15k model grew its >50:1-aspect-ratio population **7.3-fold**. Those are the
feathery needle artifacts visible on thin railing cables. A needle deposits
high-frequency power exactly like a sharp paving edge does, so *a power ratio cannot
tell real texture from artifact energy*. We were one step from spending 23 GPU-hours
optimising a metric that rewards the defect.

**The metric that settles it.** For each spatial band (difference of Gaussians at
sigma 1-2, 2-4, 4-8, 8-16 px) compute the Pearson correlation rho between band-passed
render and band-passed photograph, and report

    coherent_ratio = rho^2 * var(render_band) / var(photo_band)

the share of the photograph's band energy reproduced IN THE RIGHT PLACE. Artifact
energy is uncorrelated, drives rho to zero, and cannot inflate it.

| | b1 (1-2 px) | b2 (2-4 px) | b3 (4-8 px) | b4 (8-16 px) | LPIPS |
|---|---|---|---|---|---|
| baseline 5k | rho +0.316, coh 0.0699 | +0.476, 0.2380 | +0.594, 0.4686 | +0.644, 0.6247 | 0.5824 |
| 15k | rho **+0.321**, coh **0.0871** | **+0.508**, **0.2796** | **+0.632**, **0.5329** | **+0.672**, **0.6693** | **0.5261** |

**rho rises in every band.** Uncorrelated needles would raise power while pushing rho
DOWN. So the 15k gain is genuine detail in the right place, and the needles are a
separate, concurrent defect. Iterations is the real lever; needles must be fixed
alongside it, not by abandoning it.

---

## 3. Artifact control  (`max_scale 0.15 -> 0.07`, `thin 0.12 -> 0.10`, `export_opa 0.02 -> 0.05`)

**Hypothesis.** Railing needles come from over-elongated gaussians; canopy bloom comes
from semi-transparent gaussians fitted to blend foliage into sky.

**Result** (at 5,000 iterations, so sharpness is NOT expected to move):

| | hi-freq | max extent p99 | aniso p50 / p99 | frac aniso>50 | frac opacity<0.3 | gaussians |
|---|---|---|---|---|---|---|
| baseline | 0.1682 | 9.60 cm | 11.3 / 90.9 | 2.76% | 34.12% | 2,256,404 |
| 15k | 0.2639 | 14.28 cm | 17.9 / 1218.6 | 20.21% | 25.78% | 2,321,217 |
| artifact fix | 0.1812 | **6.86 cm** | 13.7 / **95.1** | **3.77%** | 26.35% | 2,026,916 |

The clamp works: p99 extent 9.6 -> 6.9 cm and anisotropy p99 held at 95 instead of
1218. It costs 10% of the gaussians (export threshold) and, as expected at the same
iteration count, buys no sharpness.

### A real bug in gsplat 1.5.3: opacity reset can never fire

While enabling opacity reset we found that `DefaultStrategy.step_post_backward` guards
it with

```python
if step % self.reset_every == 0 & step > 0:
```

In Python `&` binds TIGHTER than `==`, so this parses as the chained comparison
`(step % reset_every) == (0 & step) > 0`. Since `0 & step` is always `0`, the whole
expression reduces to `(step % reset_every == 0) and (0 > 0)` -- **identically False**.
Verified by enumeration: with `reset_every=1500` it fires at `[]` where it should fire
at `[1500, 3000, 4500]`.

`reset_every` is therefore dead code in this version, our original "no opacity reset"
setting was describing something unreachable anyway, and the first artifact-fix run did
not actually test opacity reset. We now perform the reset ourselves in `splat_train.py`
and log every occurrence as an `opacity_reset` record.

---

## 4. What densification is actually doing

Instrumenting `_grow_gs` / `_prune_gs` (gsplat computes `n_dupli`, `n_split`, `n_prune`
and then discards them unless verbose printing is on) shows, at a refinement step:

    n_dupli = 46,121    n_split = 0    n_prune = 392

**Splitting never happens.** All growth is duplication. Counting gaussians alone cannot
reveal this, and the three operations mean very different things: clone = under-
reconstruction, split = over-reconstruction, prune = cleanup. This is now recorded for
every refinement step of every run.

---

## 5. Summary of levers

| lever | sharpness effect | cost | verdict |
|---|---|---|---|
| finer seeding | +7% rel | +38% gaussians, 2x time | **rejected** -- at the LiDAR resolution limit already |
| 15,000 iterations | **+57% rel, LPIPS -9.7%** | 3x time | **accepted** -- the real lever |
| artifact clamp | none (by design) | -10% gaussians | **accepted** -- needed alongside iterations |
| opacity reset | untested until now (gsplat bug) | negligible | under test |
| run1 merge | untested, blocked on registration | see record 16 | highest expected value |

**The ceiling that none of these move.** Only 45-60% of each image carries gradient
(the support mask excludes sky, river and anything past ~25 m laterally), every surface
is seen from a single cone of directions because the capture is one forward pass, and
~12,400 gaussians are supervised per image. The result can be made sharper. It cannot
be made free-viewpoint photorealistic without more angular diversity, which means run1
or a new capture.

---

## 6. Densification was clone-only: splitting was impossible by construction

Instrumenting gsplat's `_grow_gs` showed `n_split = 0` at every single refinement
of every run. That is not a coincidence, it is arithmetic.

gsplat splits a gaussian only when

    max_axis > grow_scale3d * scene_scale

Our `scene_scale = max(ptp(points)) * 0.5`, which for a 60 m core with 15 m overlap
and a 30 m seed radius is about **45 m**. With gsplat's default `grow_scale3d=0.01`
the split threshold is therefore **0.45 m** -- while `--max_scale` clamps every
scale to **0.07 m** on every iteration. No gaussian can ever reach the threshold.

The second split path is dead too: `is_split |= radii > grow_scale2d` is guarded by
`if step < self.refine_scale2d_stop_iter`, and that field defaults to **0**, so the
condition is `step < 0` -- never true.

**Consequence.** Densification has been CLONE-ONLY in every run. A gaussian whose
image gradient says "you are too coarse for the detail here" was answered by making
a second gaussian of exactly the same size next to it, rather than by subdividing.
Splitting is the adaptive-resolution mechanism of 3DGS; without it the scale
distribution is fixed by the LiDAR seeding and the optimiser can only add copies.

This also corrects an earlier conclusion in this document. The +10.6% densification
saturation was attributed to "gradients rarely exceeding grow_grad2d". The real
cause is that half the growth mechanism was switched off by a threshold six times
above a ceiling we impose ourselves.

Sizing the fix against the real scale distribution (seed voxel is 0.022 m, so a
gaussian above ~2 cm is coarse relative to the data that placed it):

| grow_scale3d | threshold | split-eligible gaussians |
|---|---|---|
| 0.01 (default) | 45.00 cm | 0.00% |
| 0.002 | 9.00 cm | 0-1.2% |
| 0.001 | 4.50 cm | 6-12% |
| 0.0005 | 2.25 cm | 31-41% |

With `--grow_scale3d 0.0005` the mechanism engages immediately. At the first
refinement of chunk 2:

    default  it=600  dupli=25,407  split=     0   3,075,463 -> 3,100,870
    fixed    it=600  dupli= 4,886  split=20,517   3,075,463 -> 3,100,866

Identical gaussian counts -- clone and split both turn one into two -- but the
fixed arm SUBDIVIDES where the default arm COPIES. 80% of the adaptive capacity
was previously going into redundant copies.

Whether that improves measured quality is a separate question, under test as
`T1_nosplit` vs `T2_split` (chunk 2, 4,000 iterations, identical otherwise).

### Result: fixing the split mechanism changes nothing measurable

Chunk 2, 4,000 iterations, identical in every respect except `grow_scale3d`.

| | duplicated | split | holdout PSNR | holdout b2_coh | trainpm PSNR | trainpm b2_coh | scale p99 |
|---|---|---|---|---|---|---|---|
| default (split impossible) | 381,433 | 0 | 18.662 | 0.0372 | 19.908 | 0.1998 | 6.71 cm |
| grow_scale3d 0.0005 | 235,672 | **138,300** | 18.673 | 0.0365 | 19.961 | 0.1980 | 6.18 cm |

138,300 subdivisions happened and visibly tightened the scale distribution, yet
quality is identical within noise -- held-out coherence is 1.9% LOWER with
splitting. **Do not restart R5 for this.**

The negative result is informative. Splitting exists to fix gaussians that are too
coarse for the detail they cover. Here they are not: the surfel initialisation
derives each gaussian's scale from a local PCA of the LiDAR neighbourhood, so they
already arrive at roughly the right size, and the median largest axis is 1.7 cm
against a 2.2 cm seed voxel. There is nothing for subdivision to discover.

Together with the capacity ablation (finer seeding is at the cloud's own 1.29 cm
resolution limit, +7% sharpness) this closes the whole "more or finer gaussians"
family of levers with measurement rather than assumption. What remains is
supervision -- the S arms, which supervise the 40-55% of each frame that currently
receives no gradient -- and angular diversity, which only run1 or a new capture
can supply.

Systems note from the same experiment: three trainers on one RTX 5090 ran
**4.5x slower** each (0.19 -> 0.89 s/iter), not the 3x a naive share would predict.
GPU contention is superlinear for this workload, which is why the campaign
serialises every measured run.

---

## 7. Mechanisms that were silently disabled

Auditing for machinery that is switched OFF has yielded far more than tuning
knobs that are on. Five found so far:

| # | mechanism | why it was off | verdict |
|---|---|---|---|
| 1 | opacity reset | gsplat 1.5.3 guard `step % reset_every == 0 & step > 0` parses as `and (0 > 0)` -- always False | fixed, tested, **HURTS** (LPIPS +6.3%) |
| 2 | gaussian splitting | needs `max_axis > 0.01 * scene_scale` = 0.45 m, but `--max_scale` clamps to 0.07 m | fixed, 138k splits, **NO CHANGE** |
| 3 | antialiasing | `rasterize_mode='classic'`; gsplat dilates by `eps2d=0.3` and never compensates | under test (A1/A2) |
| 4 | position LR decay | no scheduler exists anywhere; constant rate for all 15,000 iterations | under test (L1/L2) |
| 5 | 3D gaussian evaluation | `with_eval3d=False`; projection uses an affine approximation whose error grows toward the frame edge (37.5 deg half-FOV) | under test (E1) |

Two are settled negatives, which is genuine information: together with the
capacity ablation they close the entire "more or finer gaussians" family by
measurement. The three under test all attack blur directly, which is the one
thing the spectrum says we are short of.

**Operational note.** campaign.sh was edited while bash was executing it. Bash
reads a script incrementally by byte offset, so inserting text ahead of the
current position can desynchronise the interpreter and make it read a partial
line as the next command. The running arm is unaffected (its process is already
forked) but the sequencing can break. Snapshot before editing, or edit only
between arms.

---

## 8. A path bug that silently discarded a finished run

Symptom: `S0_outside000` logged 4,000 iterations, a `chunk_end` and a `run_end`,
then evaluation reported **"no chunks"** and the figure pass reported **0 views**.
The output directory `splat_S0_outside000/` was empty.

Cause: every path in `splat_train.py` was written as

```python
np.savez(f'{HERE}/{a.out}/chunk_{ci:03d}.npz', **out)
```

With a RELATIVE `--out` (`splat_c1`) that is correct. With an ABSOLUTE `--out`,
which is what `campaign.sh` passes (`OUT=$P/splat_$R`), Python happily
concatenates and produces

```
/home/asas_labs/hudson/present/home/asas_labs/hudson/present/splat_S0_outside000/chunk_002.npz
```

`np.savez` creates the tree, so the export SUCCEEDS and the run reports success.
Nothing downstream can find it, because `splat_eval.py` and `splat_fly.py`
resolve the model name against `HERE`. 159 MB of correctly trained model, in a
directory nobody would look in.

Fixed by resolving once, in both files:

```python
def _P(x):
    return x if os.path.isabs(x) else os.path.join(HERE, x)
```

Why it is worth recording: the run did not crash, exit non-zero, or log a
warning. It reported "TOTAL 2,0xx,xxx gaussians", the campaign moved on, and the
only visible symptom was a figure set with no quality plots. A silent success is
far more dangerous than a failure, and the thing that caught it was checking
`summary.json` existed rather than trusting the exit status.

**Second-order effect.** `campaign.sh` was also edited while bash was executing
it. Bash reads a script incrementally by byte offset, so the insertion shifted
everything after the current position and bash re-ran `ablate S0_outside000`.
The second invocation found the (misplaced) chunk file, printed
"chunk 02 already done -- skipped", and exited with TOTAL 0 gaussians. Two
independent faults compounding into one confusing symptom. Snapshot a script
before editing it, and never edit one that is running.

## 9. Findings summary, for the write-up

| # | finding | kind | status |
|---|---|---|---|
| 1 | gsplat 1.5.3 opacity reset can never fire -- `&` binds tighter than `==` so the guard is `and (0 > 0)` | upstream bug | fixed; tested; **hurts** (LPIPS +6.3%) |
| 2 | gaussian splitting impossible: needs 0.45 m, we clamp to 0.07 m. Densification was clone-only | config interaction | fixed; 138k splits; **no change** |
| 3 | `rasterize_mode='classic'`: eps2d=0.3 dilation never compensated -- a render-time blur | default never changed | under test |
| 4 | no learning-rate schedule anywhere; constant position LR for all 15,000 iterations | missing entirely | under test |
| 5 | `with_eval3d=False`: affine projection error grows toward the frame edge (37.5 deg half-FOV) | default never changed | under test |
| 6 | 8-10% of iterations trained on views with an EMPTY support mask -- zero gradient, logged as a perfect l1=0 | our bug | fixed (support 60% -> 68%) |
| 7 | every metric was a TRAINING metric; no held-out set existed | methodology | fixed (1896/285/100 split) |
| 8 | the "generalisation gap" was an artifact of comparing different masks, poses and exposures | methodology | fixed; held-out actually scores HIGHER |
| 9 | spectral power ratio cannot distinguish real texture from needle artifacts | methodology | replaced with band coherence rho^2 var-ratio |
| 10 | absolute `--out` silently wrote 159 MB into a nested path; run reported success | our bug | fixed |
| 11 | three trainers on one GPU run 4.5x slower each, not 3x -- contention is superlinear | systems | campaign now strictly serial |
| 12 | device-wide power/util cannot be attributed per process; 62% of R5's telemetry was contaminated | systems | figures now shade and exclude non-exclusive spans |

## 10. Verification pass before the long campaign

Asked to confirm there are no more faults of the same family, the following was
checked rather than assumed.

**Path handling, the family that produced finding 10.** Every
`f'{HERE}/{user_arg}'` in the codebase was enumerated and cross-referenced
against what `campaign.sh` actually passes as an absolute path. Seven absolute
args are passed; six were already safe because they use `os.makedirs` /
`os.path.join` / a direct `open` -- `os.path.join(HERE, '/abs')` correctly
discards `HERE`, which is why the VIDEO path was never affected even though the
MODEL path was. One latent unguarded case remained (`splat_fly.py --stills`, a
code path the campaign does not use) plus five in the registration and
localisation tools; all are now guarded.

While fixing those, `os.path.isabs` was added to `reloc3.py`, which did not
import `os` -- an error that would have surfaced only at write time, after the
work was done. Caught by running `--help` on all 22 tools; all 22 import and
parse arguments cleanly.

**Experimental consistency.** Every ablation arm is produced by one `ablate()`
function, so all of them share: 4,000 iterations, seed_voxel 0.022, max_seed 4M,
chunk 60 / overlap 15 / radius 30, sh_degree 2, depth_w 0.08, lr_means 5e-5,
pose_lr 2e-5, max_scale 0.07, thin 0.10, export_opa 0.05, reset_every 0, the same
split file, and the same probe/metrics/gradient cadence. They differ ONLY in the
named variable. Evaluation is pinned to the same views (`--s0 120 --s1 180
--stride 3`) and -- importantly -- to the same `rasterize_mode` and `eval3d` the
model was trained under, because opacities are fitted to whichever was in force.

**Encoding parity.** All single-chunk comparison clips: 1280x720, 30 fps, speed
4x, CRF 16, preset slow. All full-map deliverables: 1920x1080, 60 fps, speed 15x,
CRF 14, preset slow. Equal within each class; the two classes differ by purpose,
not by accident.

**Silent-success guard.** The campaign now verifies ARTEFACTS after every arm
rather than trusting the exit status: a non-empty model file, train.jsonl,
gpu.jsonl, summary.json, and at least 40 figures. S0 exited 0 while producing
nothing findable; exit status is not evidence.

**Operational discipline.** campaign.sh was edited while bash was executing it --
twice, the second time immediately after writing down that one must not. Bash
reads a script incrementally by byte offset, so an insertion ahead of the current
position makes the next read land mid-line. The first occurrence caused an arm to
be run twice; the second was caught before it could fire, and the campaign is
being replaced cleanly once the current arm completes. Edit a staging copy and
swap between arms.

## 11. D-SSIM was running at two-thirds strength, unevenly across the map

`splat_train.py` computed the structural term as

```python
lss = 1 - ssim(rgbp * m3, gt * m3)      # .mean() over ALL pixels
```

Where both images are zeroed by the mask, `ma = mb = 0` and `va = vb = vab = 0`,
so the SSIM expression reduces to `(C1*C2) / (C1*C2)` -- **exactly 1.0**. Those
pixels report perfect structural agreement while carrying no information.

Averaged over the frame, that scales the D-SSIM term by the support coverage:

    support 0.678  ->  effective weight 0.2 x 0.678 = 0.136, not 0.20

and support ranges **45-77% across the 19 chunks**, so some regions of the map
receive roughly **70% more structural supervision than others**. D-SSIM is the
term most responsible for structure and sharpness, which is the exact quantity
the spectrum says we are short of.

Fixed by averaging only over supervised pixels, with the mask eroded by the
window half-width first so no 11x11 window straddles the boundary and mixes real
pixels with zeroed ones. Verified against ground truth on a synthetic case where
only the differing half of an image is supervised:

    unmasked   0.9575      inflated by the zeroed half
    masked     0.9261
    reference  0.9263      true SSIM of the supervised region alone

Under test as `M1_ssimmasked`, and combined with the other candidates as
`M2_all_winners`.

## 12. Audited and found correct (so these are not re-examined)

- **Training resolution**: 1280x720, identical to the source images. No silent
  downsampling.
- **Depth supervision**: `render_mode='RGB+ED'` returns the EXPECTED depth
  `sum(w_i z_i) / sum(w_i)`, properly normalised by accumulated weight, so
  comparing it to the LiDAR depth buffer is unbiased. The depth mask correctly
  requires both a LiDAR return and support.
- **Densification thresholds**: `grow_grad2d=8e-4` IS the correct
  absgrad-equivalent of stock 3DGS's 2e-4 (gsplat documents ~8e-4 for absgrad).
  `refine_start_iter=500` and `refine_every=100` match stock;
  `refine_stop_iter` at 75% of the run is MORE densification than stock's 50%.
- **SH ramp**: degree 0 until iteration 1200, 1 until 2400, 2 thereafter --
  appropriate for a 15,000-iteration run.

**Known inconsistency, recorded not fixed:** evaluation renders with
`near_plane=0.2`, matching training, while the delivered fly-through uses
`--near 1.5` because near-field gaussians smear badly on screen. The measured
numbers therefore include geometry the video culls, so the reported quality
slightly UNDERSTATES what the video shows. Fixing it either way breaks a
different consistency (eval-vs-training, or eval-vs-delivery), so it is
documented rather than silently chosen.

---

## 13. The yardstick was wrong: measuring what this capture can actually support

Every quality number in this document has been compared, implicitly, against
1.0 -- perfect agreement with the photograph -- and against the 24-27 dB that
published outdoor 3DGS reports. Both comparisons are misleading, and it took far
too long to question them.

**The measurement.** Take view i. Back-project its pixels to 3D using the LiDAR
depth. Project them into neighbouring view j (0.5 m away) and sample j's
photograph. That produces "what view i would look like if reconstructed
PERFECTLY from a real photograph using real geometry". Score it against view i's
actual photograph with exactly the band-coherence metric used everywhere else.

    photo -> photo warp, 0.5 m baseline, LiDAR geometry, 24 pairs
      PSNR          19.058 dB
      coh 1-2 px    0.0231   (rho +0.075)
      coh 2-4 px    0.1304   (rho +0.338)
      coh 4-8 px    0.3035   (rho +0.588)

    our S0 control model, same metric, same views
      PSNR          20.438 dB      1.07x
      coh 1-2 px    0.0733         3.17x
      coh 2-4 px    0.2219         1.70x
      coh 4-8 px    0.4437         1.46x

**The reconstruction beats a real photograph warped by real geometry, on every
measure.** By 1.4 dB and by 1.5-3.2x on coherence.

**What this does and does not prove.** It is NOT a strict upper bound: the warp
inherits one photograph's noise, exposure and pedestrians, plus resampling blur
and disocclusion error, while the splat averages ~150 views and denoises. Fusing
more source views does not fix this -- medianing 4 and 8 sources made it WORSE
(PSNR 19.19 and 18.46, coh 2-4 px 0.092 and 0.063), because more distant sources
carry larger baselines and so more occlusion error.

What it DOES establish is that **this capture has inherently low multi-view
photometric consistency**. Two photographs taken 0.5 m apart, related by exact
geometry, agree only at ~19 dB. The causes are physical, not algorithmic:
pedestrians move between frames, auto-exposure drifts, the sun angle changes over
a 34-minute traverse, and wet or polished surfaces are genuinely view-dependent.

Published 3DGS results of 24-27 dB come from captures where photo-consistency is
far higher -- static scenes, controlled exposure, dense orbits. Comparing our
19.48 dB to those numbers was never apples to apples, and framing the project as
having "a 5 dB gap to close" was wrong. The right question is not "how far from
27 dB" but "how far from what these photographs can agree with each other", and
by that measure we are already past it.

This does not mean no improvement is possible -- the arms under test may still
move the number, and run1 would add genuine angular diversity. But it does mean
the remaining headroom is far smaller than the headline comparison implied, and
any claim of large gains should be treated with suspicion.

## 14. Also audited clean: source image quality

JPEG compression of the harvested views was checked, since lossy compression
destroys exactly the high-frequency content the project is short of.

    quality setting   94 (splat_prep.py)
    measured          396 KiB mean per 1280x720 frame = 3.52 bits/pixel
    luma quantisation table, first eight: 2 1 1 2 3 5 6 7

Those are near-lossless numbers -- a quality-94 JPEG at 3.5 bpp discards very
little above the noise floor of the sensor. Source image compression is NOT a
limiter and is removed from the candidate list.

### Candidates eliminated by measurement so far

| candidate | why it is not the limiter |
|---|---|
| source image compression | JPEG q94, 3.52 bpp, near-lossless |
| training resolution | full 1280x720, no downsampling |
| pose / extrinsic error | best +/-4 px shift search gains only +0.29 dB |
| per-image exposure (global) | brightness bias +0.0005, per-view sd 0.019 |
| gaussian count / seed density | at the cloud's own 1.29 cm spacing; +7% sharpness for +38% gaussians |
| gaussian scale adaptivity | splitting enabled, 138k splits, zero quality change |
| opacity reset | enabled, LPIPS 6.3% WORSE |
| depth supervision correctness | `RGB+ED` is properly normalised expected depth |
| densification thresholds | grow_grad2d 8e-4 IS the absgrad equivalent of stock 2e-4 |

What that leaves is supervision and illumination -- the arms under test -- and
angular diversity, which is a property of the capture rather than of the device.

## 15. Surfel initialisation: audited, two notes

`splat_seed.surfel_init` builds each gaussian from a local PCA of its 9 nearest
LiDAR neighbours. The convention is correct: eigenvector COLUMNS become the local
axes, the smallest eigenvalue's direction is the normal, `scales[0] = r * thin`
puts the thin axis along it, and a determinant check keeps the frame
right-handed. Flipping the normal column when `det < 0` is harmless because a
gaussian is symmetric.

Two observations, neither acted on:

1. **The clip ceiling is dead.** Radii are clipped to `[0.006, 0.12]` m, but
   `--max_scale 0.07` clamps every scale on the first optimiser step, so the
   effective ceiling is 0.07, not 0.12. Harmless, but the 0.12 is misleading to
   a reader.

2. **Surfels are initialised CIRCULAR.** `r = mean(sd[1], sd[2])` is used for
   BOTH tangent axes, so an elongated local structure -- a railing, a kerb edge,
   a step riser -- starts as a disc rather than an ellipse aligned to it. Using
   `sd[1]` and `sd[2]` separately would fit linear structure better at
   initialisation. NOT tested, because the optimiser can change scales freely
   and the splitting experiment already showed that scale adaptivity buys
   nothing measurable here (138,300 subdivisions, zero quality change). The
   expected value is low and there are already eleven arms queued.

## 16. RESULT: supervising outside the support mask HURTS

S1 vs the S0 control -- identical in every respect except `--outside_w 0.05`,
which adds a photometric L1 term on pixels with no LiDAR behind them (sky,
river, skyline: 32-55% of every frame).

| metric | S0 | S1 | change |
|---|---|---|---|
| PSNR | 20.4378 | 20.1661 | **-1.33%** |
| SSIM | 0.3465 | 0.3496 | +0.91% |
| LPIPS | 0.5831 | 0.5809 | +0.39% better |
| coherent 1-2 px | 0.0733 | 0.0715 | **-2.52%** |
| coherent 2-4 px | 0.2219 | 0.2135 | **-3.77%** |
| coherent 4-8 px | 0.4437 | 0.4332 | **-2.35%** |
| alpha coverage | 0.6365 | 0.6428 | +0.99% |
| needles >50:1 | 3.00% | 3.12% | +4% |

It does what it was designed to do -- coverage rises, more of the frame is
modelled -- and it costs sharpness everywhere else, consistently across all
three bands. SSIM and LPIPS drift marginally the other way, which is the mixed
signature of trading detail for coverage.

**Why.** Those pixels have no LiDAR geometry behind them. Gradient flowing there
spawns and feeds gaussians at arbitrary depths, and that capacity and optimiser
attention is taken from the region that CAN be reconstructed. The support mask
was not an oversight to be corrected; it was protecting the reconstruction.

The hypothesis was reasonable -- a flat synthetic sky is a visible realism
defect, and `alpha_outside_support` was measurably creeping up -- but the data
says the cure is worse than the symptom. S2 (`--outside_w 0.20`) is running and
is expected to be worse still; if so, the lever is closed.

### Levers settled by measurement

| lever | verdict |
|---|---|
| opacity reset | HURTS (LPIPS +6.3%) |
| gaussian splitting | NO CHANGE (138k splits) |
| sky supervision @0.05 | HURTS (coherence -2.5 to -3.8%) |
| sky supervision @0.20 | no effect (-1.31%, t=-1.51) -- lever closed |
| finer seeding | +7% sharpness, +38% gaussians -- poor value |
| more iterations | **SPLIT** -- wins coherence, loses held-out PSNR past ~4k (section 17) |
| needle clamp | WINS (needles 20.2% -> 3.8%, no sharpness cost) |
| raw compute | NOT the limit -- +7.7%/doubling, GPU at 22% power (section 17) |

## 17. RESULT: the saturation test -- compute is NOT the binding constraint

X1_sat30k: chunk 2, 30,000 iterations (2x the longest arm, 6x R1), probes every
500 iterations on four fixed view sets. 59 probe points. Probing cost 168 s of
an 11,000 s run (1.5%), so the instrument did not distort the measurement.

This arm exists to answer one question the whole campaign hangs on: if we simply
spent more compute, would it get better? The rule for reading it was written
into `verdict.py` **before the run started** -- final-quarter gain < 1% AND
fitted headroom < 3% means saturated -- so the answer could not be chosen after
seeing the curve.

### The two metrics disagree, and that is the finding

| iterations | held-out b2 coherence | per doubling | held-out PSNR |
|---|---|---|---|
| 1,000 | 0.0348 | | 18.580 |
| 2,000 | 0.0454 | +30.3% | 18.818 |
| 4,000 | 0.0622 | +37.1% | **18.818 (peak)** |
| 8,000 | 0.0749 | +20.4% | 18.729 |
| 16,000 | 0.0863 | +15.2% | 18.629 |
| 28,000 | 0.0929 | +7.7% | 18.585 |

Training-view PSNR climbs the whole way, 17.08 -> 22.73 dB, and was still
climbing at 30,000. Held-out PSNR **peaks at iteration 4,000 and then declines
monotonically**: slope -0.0087 dB per 1,000 iterations over the 51 probe points
after the peak, t = **-10.90**. The extrapolation probe (contiguous held-out
blocks) peaks even earlier, at iteration 1,000, and loses 0.20 dB. The
generalisation gap opens from -0.29 dB at initialisation (held-out scored
*higher* than train) to **+4.13 dB** at 30,000.

Meanwhile coherent high-frequency detail on those same held-out views rises
throughout, +167% from iteration 4,000 to 28,000.

**Both are true and they are not contradictory.** The model keeps adding
high-frequency structure that is genuinely correlated with the photograph --
coherence measures correlation, and it goes up -- but places it with a
sub-pixel-to-pixel error, and PSNR punishes misplacement. Past about 4,000
iterations the optimiser is buying apparent sharpness with fidelity. That is
the signature of a reconstruction whose geometry cannot localise the detail it
is confident exists, which is what you expect from a single-traverse capture.

### Where that sits against the ceiling -- RETRACTED AND CORRECTED

**The first version of this section was wrong, in both scale and direction.** It
read "73% of the measurable ceiling" by dividing the in-training *probe*
coherence (0.0953) by the *ceiling* coherence (0.1304). Those are not the same
measurement. The probe scores 7 held-out views against the raw dynamic-object
mask; `splat_eval.py` scores 40 views at stride 3 against the support mask, and
on the same chunk and the same arm it returns **0.2219**, 2.3x the probe value.
Comparing a probe number to a ceiling number is the same apples-to-oranges error
this project already retracted twice: the "5 dB gap to published work" and the
"0.52 dB generalisation gap". Probe numbers are for comparing *iterations within
one run*; eval numbers are for comparing *runs*. Only the latter is commensurate
with the ceiling.

Corrected, and decomposed into the two factors of `coh = rho^2 * var(render)/var(photo)`:

| | b2 rho | b2 coh | var ratio |
|---|---|---|---|
| S0 control (eval, 40 views) | 0.4341 | 0.2219 | 1.177 |
| A1 antialiased (eval, 40 views) | **0.4592** | **0.2510** | 1.190 |
| warped photograph, 1 source (`ceiling_1`) | 0.3380 | 0.1304 | 1.142 |
| warped photograph, 24 pairs (`ceiling`) | 0.3356 | 0.1272 | 1.129 |

The variance ratios agree to within 5% across every row, so essentially all of
the difference is in the correlation. **The model correlates with a held-out
photograph better than a real neighbouring photograph warped through the same
LiDAR geometry does** -- 0.459 against 0.338, 36% higher. This is the same
direction as the PSNR result in section 13 (model 20.44 dB, warp 19.06 dB), so
the two independent ceiling measurements agree.

`ceiling.py`'s own `--nsrc` help predicted why: a single-source warp "inherits
that photo noise, its exposure and its pedestrians", while the splat averages
~150 views and suppresses all three. Fusing more sources does not raise the
high-band ceiling either -- it lowers it, because each warp carries independent
geometric error and the median blurs them together (b2 coh 0.1304 -> 0.0916 ->
0.0627 for 1, 4, 8 sources), while only the lowest band improves (b4 coh 0.375
-> 0.393 -> 0.413). So nsrc=1 is the right ceiling for the bands we care about,
and we are above it.

**"% of ceiling" was never a sound framing for this metric and is withdrawn.**
`rho^2 * vr/vg` has no upper bound of 1: a render with excess high-frequency
variance scores above a bandwidth-limited warp regardless of correctness. The
ratio is useful for ranking arms against a shared control, which is exactly how
`verdict.py` uses it, and not for expressing a fraction of an achievable maximum.

What survives is the cost argument, which never depended on the ceiling: at
+7.7% per doubling, the next doubling is 3 hours on one 60 m chunk and roughly
60 hours over the 19-chunk map, for a single-digit coherence gain and a further
loss of held-out PSNR.

### Verdict, against the pre-registered rule

The rule returns **STILL CLIMBING**: final-quarter coherence gain +4.62%, which
is above the 1% threshold. The first clause is sound. The second is not, and
this is a retraction of the method rather than the result: the rule fits
`coh = a - b/it` over the final half and reports headroom to `a`, but across
iterations 15,000-29,000 the regressor `1/it` moves only from 6.7e-5 to 3.4e-5
while the coherence noise is ~9% of its value, so the fit is ill-conditioned.
It returned a negative `b` -- implying coherence approaches its asymptote from
*above* -- and the implied iteration counts are negative. Refitting over the
full range is no better: it puts the asymptote at 0.0864, *below* the observed
0.0953, so the `1/it` form simply does not describe this curve. **The
extrapolated-headroom number should not be used.** The assumption-free
gain-per-doubling table above replaces it.

So, on the question the arm was built for:

- **Compute is not the limit.** The practical iteration budget is already past
  the held-out fidelity optimum (4,000) by 4x, the GPU sat at 22% of its power
  limit, 17% of VRAM and 0/1331 throttle samples, and each further doubling
  returns less while making PSNR worse.
- **And we are at or above every ceiling this capture can supply** -- higher
  correlation than a warped neighbouring photograph (0.459 vs 0.338) and higher
  PSNR (20.44 vs 19.06 dB). That does *not* mean the render looks photorealistic:
  it means these photographs can no longer tell us we are wrong. The visible
  defects -- railing needles, tree bloom -- are localised, and both band
  coherence and PSNR average them away over the frame. Further progress has to
  be measured by the artifact counters (`needles >50:1`,
  `alpha_outside_support`) rather than by the fidelity metrics, or it needs a
  capture with more angular diversity (R6a/R6b, two opposing traverses), which
  is what the 4,000-iteration PSNR peak points at.

**Caveats.** The held-out probe is 7 views and the block probe 4, so a single
probe point is noisy; the trend is trustworthy because it is 51 points on a
fixed view set, but the magnitude of any one point is not. This is one 60 m
chunk (155 views, 68% support) and the result is assumed, not shown, to hold
for the other 18.

### Does this mean R5 should train for 4,000 iterations, not 15,000?

No, and the reasoning matters because it decides the deliverable.

Held-out PSNR peaks at 4,000. R3 measured that 15,000 iterations improves
held-out coherence by 35-52% and LPIPS by 9.7%. Those point opposite ways, so
one of them has to be the objective.

PSNR is the wrong one here, and that is not a convenient choice made after
seeing the data -- it is why `verdict.py` names `b2_high_coh` as `PRIMARY` and
says so in a comment written before the campaign started. PSNR is a per-pixel
squared error, and squared error is minimised by predicting the conditional
mean, which for an uncertain high-frequency detail means predicting its average
-- i.e. blur. A model that declines to draw the railing at all outscores one
that draws it half a pixel off. The deficit this whole project is chasing is
*blur*, so optimising the metric that rewards blur would be self-defeating.

The 4,000-iteration PSNR peak is therefore read as a **diagnosis, not a
target**: it localises where the capture stops being able to say exactly where
detail belongs. R5 stays at 15,000 iterations, and the honest statement of what
that buys is "visibly sharper, measurably less pixel-faithful."

## 18. RESULT: antialiasing is the largest single win -- and it doubles the needles

Six of twelve arms are in. All are 4,000 iterations on chunk 2 against the same
S0 control, scored on 40 held-out views at stride 3, paired per view.

| arm | change | b2 coh | t | needles >50:1 | LPIPS |
|---|---|---|---|---|---|
| S0 | control | 0.2219 | | 3.00% | 0.5831 |
| S1 | sky @0.05 | -3.77% | -6.66 | 3.12% | -0.4% |
| S2 | sky @0.20 | -1.31% | -1.51 | 3.36% | -0.2% |
| **A1** | **antialiased** | **+13.13%** | **+8.11** | **6.84%** | +2.7% worse |
| A2 | antialiased + sky @0.05 | +9.09% | +6.38 | 6.96% | +2.1% worse |
| L1 | position LR decay 100x | -1.36% | -1.83 | 3.84% | +1.6% worse |
| L2 | antialiased + LR decay | +9.49% | +6.31 | 7.71% | +4.3% worse |

**A1 is the biggest effect the campaign has found.** +13.1% held-out coherence
at t=+8.11, and it is not a sharpness-for-fidelity trade: PSNR +0.31 dB
(t=+9.12), SSIM +0.0085 (t=+11.03), and band correlation rho +0.0251 (t=+10.32)
all improve together. One rasterizer flag.

The cause was predicted before the run. gsplat dilates every projected gaussian
by `eps2d=0.3` px, and `classic` mode never compensates, so a small gaussian
renders larger than it is -- a render-time blur sitting underneath the deficit
this project is chasing. `antialiased` applies Mip-Splatting's opacity
compensation `rho = sqrt(det S / det(S + eps I))`. It was one argument away the
whole time.

Combining it with anything else only dilutes it: +13.13% alone, +9.09% with sky
supervision (which costs ~4 points, matching S1's -3.77% measured alone),
+9.49% with LR decay. **No combination beat the single flag.**

### The cost, and why LPIPS was the only metric that saw it

LPIPS gets worse in every one of the four new arms, with t from +13.7 to +22.5
-- while coherence, PSNR, SSIM and rho say "better". That is not noise and it is
not LPIPS being unreliable. Ranked by needle population, the arms line up almost
exactly with their LPIPS damage:

| arm | needles >50:1 | needles >100:1 | aniso 99.9th pct | LPIPS worse by |
|---|---|---|---|---|
| S0 | 3.00% | 0.62% | 234:1 | -- |
| L1 | 3.84% | 0.74% | 243:1 | +0.0092 |
| A1 | 6.84% | 2.36% | 650:1 | +0.0155 |
| A2 | 6.96% | 2.45% | 709:1 | +0.0120 |
| L2 | 7.71% | 2.67% | 651:1 | +0.0248 |

Antialiasing **more than doubles** the >50:1 population and nearly quadruples
>100:1. LPIPS is a deep-feature metric, so a sparse population of bright
starbursts registers; band coherence and PSNR average over the whole frame and
wash them out. This is the first time in the campaign that a metric disagreement
resolved to "both metrics are right about different things" with a mechanism
attached -- and the artifact in question is precisely the railing spikes and
blobs the user pointed at in the frames.

### Why `--max_scale` did not stop it

`--max_scale 0.07` was validated in R4 and is active in every arm here. It is
implemented as

    params['scales'].data.clamp_(max=math.log(a.max_scale))

which bounds **only the largest axis of each gaussian**. A needle is not a large
gaussian; it is a gaussian whose *smallest* axis has collapsed. Antialiasing's
opacity compensation is what makes those sub-millimetre minor axes viable --
A1's 1st-percentile minor axis is 0.000200 m against S0's 0.000376 m, half the
size -- while every max axis stays legally under 0.07 m. A 0.07 m major axis
with a 0.0002 m minor axis is a 350:1 needle that the clamp passes without
comment.

So R4's conclusion, "the scale clamp controls needles", was true for the failure
mode R4 tested (gaussians stretched over metres) and does not generalise to this
one. Recorded as a limit of that finding, not a retraction of it.

### The fix, now queued as N1/N2

`--max_aniso R` bounds `max_axis / min_axis` per gaussian, applied right after
the existing clamp:

    if a.max_aniso > 0:
        _s = params['scales'].data
        _mx = _s.max(dim=1, keepdim=True).values
        _s.clamp_(min=_mx - math.log(a.max_aniso))

A ratio bound rather than an absolute floor on purpose: a floor at
`max_scale/50` would move more than half of all gaussians, because the median
minor axis is 0.0013 m. Surfel initialisation starts every gaussian at
`1/--thin` = 10:1, so any bound above ~10 leaves the initialisation untouched;
N1 uses 50 and N2 uses 20. Unit-tested on CPU: the ratio is bounded, no max axis
is lowered, and isotropic and 10:1 surfel gaussians pass through unchanged.
Default is 0 (disabled), so no arm already run changes meaning.

**The open question:** does A1's +13% survive the clamp? If it does, that is the
configuration the full-map run should use and the first change in this project
that improves sharpness and the visible artifact at the same time. If the +13%
*depends* on the needles, then antialiasing is trading one visible defect for
another and the arm settles it either way.

### Arms 7-9: masked D-SSIM wins cleanly, the appearance field does not

| arm | change | b2 coh | t | needles >50:1 | LPIPS |
|---|---|---|---|---|---|
| **M1** | **masked D-SSIM** | **+11.42%** | **+7.92** | **2.86%** (down) | +0.19% (flat) |
| M2 | masked D-SSIM + LR decay + AA | +20.74% | +8.48 | 7.41% | +4.55% worse |
| G1 | 8x8 spatial appearance field | -1.29% | -2.30 | 2.54% | -0.10% |

**M1 is the cleanest result in the campaign.** It is the only lever found that
improves sharpness while *reducing* the artifact: +11.42% coherence at t=+7.92,
needles 3.00% -> 2.86%, and LPIPS flat. Section 11 predicted the size of this
from the arithmetic alone -- `ssim(pred*mask, gt*mask)` scores masked pixels as
exactly 1.0, because where both images are zero the expression collapses to
`(C1*C2)/(C1*C2)`, which at 0.678 support put the effective D-SSIM weight at
0.136 instead of 0.20, unevenly across a map whose support varies 45-77%. Fixing
the weight fixed the structure term, and D-SSIM is the term most responsible for
structure. No artifact cost because nothing about it encourages small gaussians.

**M2 is the largest effect measured** (+20.74%), and M1 and A1 account for
almost all of it -- 11.42 + 13.13 = 24.55 against 20.74 observed, so they stack
with mild saturation. **M2 is nonetheless the wrong configuration to ship.** It
includes `--lr_decay 0.01`, which L1 measured at -1.36% (t=-1.83, no effect)
while still raising needles to 3.84%; M2 was specified before L1 reported. M2
carries 7.41% needles and the worst LPIPS of any arm for a component that buys
nothing. The ship candidate is M1 + A1 with the needle bounded, which is what
N3/N4 test.

**G1 closes the appearance-field lever.** The hypothesis was reasonable and came
out of the ceiling measurement: inter-image agreement is only ~19 dB with
illumination a named cause (34-minute traverse, moving sun, auto-exposure), and
one global gain and bias per frame cannot represent a shadow crossing the
pavement. An 8x8 bilinearly-upsampled field can. It measures -1.29% at t=-2.30
-- a real effect, just past the threshold, in the wrong direction. The most
likely reading is the one the arm was deliberately kept coarse to avoid: the
field absorbs signal that the geometry should have explained, and a model given
a cheaper way to match the photograph takes it. Consistent with that, G1 has the
*lowest* needle count of any arm (2.54%), i.e. it is fitting less sharp
structure overall.

### Levers after nine arms

| lever | verdict |
|---|---|
| **antialiasing** | **WINS BIGGEST (+13.13%) -- but supplies all the needles** |
| **masked D-SSIM** | **WINS CLEANEST (+11.42%, needles DOWN, LPIPS flat)** |
| position LR decay | no effect (-1.36%), still adds needles -- excluded |
| spatial appearance field | WORSE (-1.29%, t=-2.30) -- lever closed |
| sky supervision @0.05 / @0.20 | worse / no effect -- lever closed |
| 3D gaussian evaluation | NOT TESTABLE -- kernel requires 3 channels, we need 4 |
| opacity reset | HURTS (LPIPS +6.3%) |
| gaussian splitting | NO CHANGE (138k splits) |
| finer seeding | +7% sharpness, +38% gaussians -- poor value |
| more iterations | SPLIT -- wins coherence, loses held-out PSNR past ~4k |
| needle clamp (`--max_scale`) | wins for metre-scale blobs, CANNOT stop needles |
| raw compute | NOT the limit -- +7.7%/doubling, GPU at 22% power |

## 19. RESULT: the anisotropy clamp works -- and falsifies my LPIPS explanation

N1 = antialiasing + `--max_aniso 50`, against the same S0 control.

| | b2 coh | vs S0 | t | needles >50:1 | needles >100:1 | aniso 99.9th | LPIPS |
|---|---|---|---|---|---|---|---|
| S0 control | 0.2219 | -- | | 3.00% | 0.62% | 234:1 | 0.5831 |
| A1 antialiased | 0.2510 | +13.13% | +8.11 | 6.84% | 2.36% | 650:1 | 0.5986 |
| **N1 AA + clamp 50** | 0.2474 | **+11.51%** | +7.99 | **2.22%** | **0.00%** | **50:1** | 0.5989 |

**The clamp does exactly what it was designed to do.** The anisotropy tail is cut
off precisely at the bound -- 99.9th percentile 50.1, against A1's 650 and the
control's 234 -- the >100:1 population is **eliminated entirely**, and >50:1
falls to 2.22%, *below* the control that has no antialiasing at all. The cost is
1.6 points of the coherence gain: +11.51% instead of +13.13%, so it keeps 88% of
it. Paired against A1 directly the loss is real but tiny (coh -0.0036, t=-6.73;
PSNR -0.013 dB, t=-4.35) and the per-iteration cost is unmeasurable.

For the goal that actually matters here -- the railing spikes and blobs visible
in the frames -- this is the right trade: give up an eighth of the sharpness
gain to remove the artifact completely.

### Retraction: needles do NOT explain the LPIPS damage

Section 18 claimed LPIPS was detecting the needle population, on the strength of
the two ranking almost in lockstep across five arms. **N1 falsifies that.** It
has the *lowest* needle count of any arm run (2.22%, below control) and its
LPIPS is 0.5989 -- indistinguishable from A1's 0.5986 at 6.84% needles.
Eliminating the entire >100:1 population moved LPIPS by +0.0003.

The correlation was a confound, and the numbers show it plainly:

| group | mean dLPIPS | mean needles >50:1 |
|---|---|---|
| antialiased arms (n=5) | **+0.0189** | 6.23% |
| classic arms (n=5) | **+0.0013** | 3.14% |

corr(needles, dLPIPS) = +0.768 pooled, but only +0.400 within the antialiased
arms and +0.690 within the classic ones. The grouping variable is
**antialiasing**, not needles; antialiased arms happened to be the ones with
needles, because antialiasing is what creates them.

So: **antialiasing costs LPIPS for some reason other than its needles, and what
that reason is has not been measured.** One candidate worth stating as a
hypothesis and not a finding: the photographs carry their own motion blur,
defocus and JPEG artifacts, and a render that is genuinely sharper than the
photograph can deviate in deep-feature space while correlating better band by
band -- which would mean LPIPS is partly scoring "matches the photograph's
blur", not "looks real". That is testable (LPIPS against a deliberately blurred
render) and has not been tested.

**Consequence for the decision.** If LPIPS penalises antialiasing regardless of
the needles, then LPIPS is not a reason to reject antialiasing, and the clamp
has to be justified on the artifact itself rather than on LPIPS. It is: >100:1
goes to zero and the user can see those. The clamp stays in the shipping
configuration; 50 vs 20 is what N2 decides.

This is the second claim in this document that a later arm overturned (the first
was "% of ceiling"). Both times the error was the same shape: reading a
correlation across arms that differ in more than one way, instead of waiting for
the arm that varies one thing.

### N2: 20:1 is too tight -- 50:1 is the setting

| arm | b2 coh | vs S0 | t | >50:1 | >100:1 | aniso 99.9th | PSNR |
|---|---|---|---|---|---|---|---|
| S0 control | 0.2219 | -- | | 3.00% | 0.62% | 234:1 | 20.438 |
| A1 no clamp | 0.2510 | +13.13% | +8.11 | 6.84% | 2.36% | 650:1 | 20.751 |
| **N1 clamp 50** | 0.2474 | **+11.51%** | +7.99 | 2.22% | 0.00% | 50.1 | 20.738 |
| N2 clamp 20 | 0.2335 | +5.26% | +4.82 | 0.00% | 0.00% | 20.0 | 20.646 |

N2 gives up **more than half** the antialiasing gain to remove the last 2.22% of
>50:1 gaussians, and is worse than N1 on every metric measured, all strongly
significant: coherence -0.0139 (t=-11.65), rho -0.0107 (t=-12.39), PSNR -0.093 dB
(t=-13.46), SSIM -0.0024 (t=-8.51), LPIPS +0.0013 (t=+6.61).

The reason is that 20:1 is close to the surfel initialisation's own 10:1 (set by
`--thin 0.10`), so the clamp starts fighting the geometry the LiDAR provided
rather than only the degenerate tail the optimiser invented. 50:1 leaves the
initialisation a factor of five of headroom and still cuts the tail at exactly
the bound.

**50:1 is the chosen value**, and the decision rests on where the visible
artifact lives: at 50:1 the >100:1 population -- the bright starbursts -- is
already *zero*, and >50:1 sits below the no-antialiasing control. Paying six
points of coherence to clean up a population that is already smaller than the
baseline's is a bad trade.

**Not tested: 75:1 or 100:1.** The gradient between 20 and 50 is steep, so an
intermediate above 50 would likely recover roughly a point of coherence while
letting part of the extreme tail back in. Not run, because the brief was the
visible artifact and 50:1 already eliminates it; recorded as an open option
rather than a closed lever.

### Pre-registered prediction for N3

N3 is `--ssim_masked 1 --rasterize_mode antialiased --max_aniso 50` -- the exact
configuration now in `winner.args` and the one R5 will train with. Writing the
expectation down before it reports, so the result can contradict it:

- **coherence +18% to +21%.** M1 and A1 stacked to +20.74% in M2 with mild
  saturation; the clamp cost N1 1.6 points against A1, and M1's own +11.42%
  carries no artifact cost. So M1 + A1 + clamp should land a little under M2.
- **needles >100:1 at 0.00%, >50:1 at or below 2.5%.** The clamp binds
  identically regardless of the loss term, and M1 independently *lowers* needles.
- **LPIPS worse than control by roughly +2 to +3%**, i.e. about A1's penalty and
  not M1's, since the retraction above established that the LPIPS cost tracks
  antialiasing rather than needles.

If coherence comes in below +15%, or if needles exceed control, the assumption
that these levers compose has to be re-examined before R5 commits 23 hours.

## 20. RESULT: N3 is the configuration. The levers are additive.

`--ssim_masked 1 --rasterize_mode antialiased --max_aniso 50`

| arm | b2 coh | vs S0 | t | >50:1 | >100:1 | LPIPS |
|---|---|---|---|---|---|---|
| S0 control | 0.2219 | -- | | 3.00% | 0.62% | -- |
| A1 antialiased | 0.2510 | +13.13% | +8.11 | 6.84% | 2.36% | +2.66% |
| M1 masked D-SSIM | 0.2472 | +11.42% | +7.92 | 2.86% | 0.53% | +0.19% |
| N1 AA + clamp 50 | 0.2474 | +11.51% | +7.99 | 2.22% | 0.00% | +2.71% |
| M2 "all winners" | 0.2679 | +20.74% | +8.48 | 7.41% | 2.55% | +4.55% |
| **N3 ship config** | **0.2724** | **+22.78%** | **+9.07** | **2.17%** | **0.00%** | +2.85% |

**N3 is the largest effect in the campaign** and it simultaneously has fewer
needles than the control that has no antialiasing at all. +22.78% coherent
high-frequency detail on held-out views, >100:1 gaussians eliminated, >50:1 at
2.17% against the control's 3.00%.

### The prediction, scored

Registered before the arm ran: coherence +18 to +21%, >100:1 at zero, >50:1
below 2.5%, LPIPS +2 to +3%. Three hit; **coherence missed, at +22.78%** --
above the range, so the error was pessimism.

The miss is informative. I predicted "mild saturation" when stacking, from M2
landing at +20.74% against a naive additive +24.55%. The right model is simply
additive, and M2 was depressed by its third component:

    M1 + N1  =  11.42 + 11.51  =  22.93  predicted additively
    N3 observed                 =  22.78     (99.3% of additive)

    M1 + A1 + L1 = 11.42 + 13.13 - 1.36 = 23.19
    M2 observed                          = 20.74   (some saturation)

So masked D-SSIM and antialiasing are **independent and additive** -- which
makes sense, since one fixes a loss-term weight and the other fixes a
projection-time dilation, and they touch nothing in common. M2's apparent
saturation was LR decay interacting badly, not the two winners competing.

### N3 beats M2, which is the point

M2 was the arm named "all winners" and would have been the obvious thing to
ship. Paired per view, N3 beats it on the primary metric (+0.0045, t=+2.12),
loses a negligible 0.046 dB of PSNR (t=-3.39), and is dramatically better on
LPIPS (-0.0099, t=-18.54) with needles at 2.17% against M2's 7.41%. Dropping
`--lr_decay` -- a component that measured as no-effect on its own -- and adding
the anisotropy bound produced a configuration that is better on nearly
everything.

### Cost

Per-iteration cost of the winning configuration is unchanged from the control:

| config | s/iteration |
|---|---|
| S0 control (classic) | 0.3282 |
| A1 antialiased | 0.3290 |
| N1 AA + clamp | 0.3290 |
| M1 masked D-SSIM | 0.3665 |

Antialiasing and the anisotropy clamp are **free**. Masked D-SSIM costs ~12% for
the erosion `max_pool`. So R5 should be budgeted at ~0.35 s/iteration rather
than the 0.29 the original 23-hour estimate assumed:
19 chunks x 15,000 x 0.35 = ~99,750 s = **~27-28 h**.

### Open, deliberately not run

`--max_aniso 75` or `100` with masked D-SSIM. Now that the levers are known to
be additive, an intermediate bound would likely recover ~1 point of coherence.
Not run because it would let part of the >100:1 population back, and that
population is the visible defect the whole exercise is about. One point of a
band statistic is not worth reintroducing a starburst.

## 21. CAMPAIGN COMPLETE: all 13 arms

Every arm is 4,000 iterations on chunk 2, scored on 40 held-out views at
stride 3, paired per view against the S0 control. |t| > 2 is a real effect.

| arm | change | d% | t | needles >50:1 | LPIPS | verdict |
|---|---|---|---|---|---|---|
| S1 | sky @0.05 | -3.77 | -6.66 | 3.12% | -0.39 | worse |
| S2 | sky @0.20 | -1.31 | -1.51 | 3.36% | -0.19 | no effect |
| A1 | antialiasing | +13.13 | +8.11 | 6.84% | +2.66 | BETTER |
| A2 | antialiasing + sky @0.05 | +9.09 | +6.38 | 6.96% | +2.06 | BETTER |
| L1 | position LR decay 100x | -1.36 | -1.83 | 3.84% | +1.57 | no effect |
| L2 | antialiasing + LR decay | +9.49 | +6.31 | 7.71% | +4.26 | BETTER |
| M1 | masked D-SSIM | +11.42 | +7.92 | 2.86% | +0.19 | BETTER |
| M2 | masked D-SSIM + LR decay + AA | +20.74 | +8.48 | 7.41% | +4.55 | BETTER |
| G1 | 8x8 spatial appearance field | -1.29 | -2.30 | 2.54% | -0.10 | worse |
| N1 | AA + aniso 50:1 | +11.51 | +7.99 | 2.22% | +2.71 | BETTER |
| N2 | AA + aniso 20:1 | +5.26 | +4.82 | 0.00% | +2.93 | BETTER |
| **N3** | **masked D-SSIM + AA + aniso 50:1** | **+22.78** | **+9.07** | **2.17%** | +2.85 | **SHIPPED** |
| N4 | masked D-SSIM + AA + aniso 20:1 | +16.41 | +8.14 | 0.00% | +3.09 | BETTER |
| E1 | 3D gaussian evaluation | -- | -- | -- | -- | NOT TESTABLE |

N4 confirms N2's finding independently: tightening the bound from 50:1 to 20:1
costs 6.4 points of coherence (22.78 -> 16.41) and is worse than N3 on every
metric (coh t=-9.06, PSNR -0.071 dB t=-10.47, SSIM t=-5.72, LPIPS t=+7.83), to
remove a >50:1 population that is already below the control's. Two independent
arms, same conclusion, so 50:1 is not a lucky draw.

### What the campaign actually found

**+22.78% coherent high-frequency detail on held-out views, with the visible
artifact removed rather than traded away** -- >100:1 gaussians eliminated and
>50:1 at 2.17% against the control's 3.00%.

**Both winning levers were disabled mechanisms, not new ideas.** Masked D-SSIM
restored a loss term that had been running at 0.136 effective weight instead of
0.20, unevenly across a map whose support varies 45-77%. Antialiasing supplied
the opacity compensation for a 0.3 px projection dilation that `classic` mode
never applied. Both were one argument away. Everything genuinely new that was
tried -- sky supervision, spatial appearance fields, LR scheduling -- measured
as worse or as noise.

That is the honest headline of the campaign: the gap was not a modelling
limitation, it was seven silently-disabled mechanisms, and the two that mattered
account for essentially all of the recovered quality.

**The anisotropy clamp is the one genuinely new thing that worked**, and only
because measurement exposed the gap: `--max_scale` had been validated in R4 and
believed to control needles, but it clamps only each gaussian's largest axis,
and a needle is the smallest axis collapsing. A1 made that visible by halving
the 1st-percentile minor axis while every major axis stayed legally under
0.07 m.

### Three of my own claims were overturned, by later arms

1. **"73% of the measurable ceiling"** -- compared probe coherence to eval
   coherence, two different scales. Corrected: the model *exceeds* the
   photo-warp ceiling (rho 0.459 vs 0.338). "% of ceiling" withdrawn entirely
   as a framing, since `rho^2 * vr/vg` has no upper bound of 1.
2. **"LPIPS is detecting the needles"** -- a confound across arms that differed
   in more than one way. N1 falsified it: lowest needle count of any arm, LPIPS
   unchanged. The LPIPS cost tracks antialiasing, for a reason still unmeasured.
3. **"the levers will saturate when stacked"** -- they are additive to within
   0.7%. M2's apparent saturation was LR decay dragging it down.

Each error was the same shape: inferring a mechanism from a pattern across arms
instead of waiting for the arm that varies one thing.

## 22. PHASE 2: four levers that have never been varied

Phase 1 measured every lever against the bare S0 control, which is the right
design for finding levers. N3 is now the best known configuration (+22.78%), so
the question changes: what does a further change buy *on top of it*? These four
are therefore controlled against **N3, not S0**, and `verdict.py` is configured
with a separate `SHIPPED` control for them.

They are queued after R5, so the full-map deliverable is not delayed, and before
the merged runs, so R6a/R6b inherit anything that wins. ~25 min each.

| arm | change | why |
|---|---|---|
| P1 | `--sh_degree 3` | every run ever has used degree 2 |
| P2 | `--max_aniso 75` | 50 vs 20 showed a steep curve; 75 is unmeasured |
| P3 | `--depth_w 0.04` | depth weight has NEVER been varied |
| P4 | `--depth_w 0.16` | ...in either direction |

**P1 is the one with a real mechanism behind it.** Spherical harmonic degree is
what carries *view-dependent* appearance: sun glint on the river, sheen on the
painted railings, the sky's angular gradient. Degree 2 is 9 coefficients per
channel; gsplat supports 3, which is 16. This matters more than the band metrics
can see, and that is the point -- a view-independent model can match a single
photograph's texture perfectly and still look like matte plastic the moment the
camera moves, which is exactly the complaint that started this work. Costs ~78%
more SH memory.

**P3/P4 probe the one parameter that ties this method to its data.** `--depth_w
0.08` has been constant across every run in the project. It trades geometric
truth against photometric sharpness directly: too high and gaussians are pinned
to a cloud carrying its own centimetre-scale errors; too low and the LiDAR
anchor that makes this approach work starts to let go. Both directions, because
the sign is not predictable from theory -- and because if 0.08 turns out to be
badly chosen, every result in this document inherited that choice.

**P2 closes a gap I left open.** Section 20 declined to test 75:1, reasoning
that a point of coherence was not worth reintroducing starbursts. That was a
judgement substituted for a measurement, which is the error this whole campaign
exists to avoid. Measuring it costs 25 minutes.

### Implementation note

`ablate_on_n3()` prepends N3's three flags, so a phase-2 arm's command line
carries e.g. `--max_aniso 50 --max_aniso 75`. This relies on argparse's
last-wins behaviour for `store` actions. Verified rather than assumed: all three
affected options (`--sh_degree`, `--depth_w`, `--max_aniso`) are plain `store`
with no `append` or `nargs`, and a parser built with the same declarations
resolves the duplicated pairs to 3, 0.04 and 75.0 respectively.

## 23. The remaining defect is a 20 px rind -- and the mechanism guarding it has never run

### Where N3's win actually lands

The campaign's numbers are whole-frame averages. Rendering the control and the
winning config on the same held-out views and splitting each frame by distance
inside the painted silhouette (`scratch/zones.py`, 7 held-out views, 2-4 px band):

| zone | S0 | N3 | change |
|---|---|---|---|
| interior (>40 px inside) | 0.0558 | 0.0679 | **+21.6%** |
| near edge (<=20 px inside) | 0.0140 | 0.0144 | **+2.4%** |
| all painted | 0.0394 | 0.0471 | +19.6% |

**Every bit of the +22.78% lands in the interior.** The 20 px rind just inside
the silhouette gains essentially nothing and is **4x worse in absolute terms**
than the interior. It is simultaneously the worst region in the render and the
one none of the campaign's wins reach.

That rind is where the white bloom at tree-against-sky edges sits. With the
needles now clamped away, bloom is the most visible artifact left in the frames.

This also explains an apparent contradiction. Automatic crops placed where the
two models differ most put S0 ahead of N3 in 3 of 4 windows, while N3 wins by
+22.78% overall. Both are true: the max-difference windows land on the boundary
rind, where extra sharpness is extra wrongness, and the aggregate is carried by
the interior.

### Eighth silently-disabled mechanism: silhouette culling

The mask builder computes

    tol  = np.maximum(a.disc, a.disc_rel * near)
    jump = (near < 1e8) & ((far - near) > tol)

and `--disc` defaults to **100.0 metres**. Chunks are 60 m long with a 30 m
radius, so `far - near` cannot approach 100 and the test can never fire. Every
mask line in every log in this project reads `-silhouette 0%` -- including the
one printed four lines into the run that is training right now.

The relative term alone, `0.06 * near`, gives 0.6 m at 10 m range, which is a
sensible silhouette threshold. `--disc` was evidently intended as a *floor* in
metres; set to 100 it becomes a ceiling that disables the feature it guards.

The comment two lines above it is explicit about what the mechanism is for --
"windows holding both a near and a far surface (railing over water)" -- and the
`--band 25` cutback exists solely to pull supervision back from those edges. The
cutback still runs for the sky mask; for silhouettes it has never once been
applied.

**This is the eighth disabled mechanism found in this project, and it is the
first one that targets the specific artifact still visible in the output.**

### Queued as phase 3

| arm | change | hypothesis |
|---|---|---|
| Q1 | `--disc 0.3` | enable silhouette culling, tight |
| Q2 | `--disc 1.0` | enable it, gentler |
| Q3 | `--support_dilate 5` | stop supervising 10 px of unsupported fringe |
| Q4 | `--export_opa 0.15` | cull the faint gaussians bloom is made of |

Q3 and Q4 attack the same rind from different directions: Q3 reduces the
unsupported fringe that gets photometric gradient with no geometry behind it --
the same error S1/S2 proved harmful, in miniature around every silhouette --
while Q4 removes low-opacity gaussians at export, which is what a canopy-edge
bloom is physically made of (24-27% of all gaussians sit below 0.3 alpha).

All four are controlled against N3 and cost ~25 minutes each.

## 24. A bloom metric, and the baseline it establishes

Bloom is now the most visible defect and nothing measured it. `bloom_metric.py`
defines it where it physically occurs: in the rind just inside the painted
silhouette, bloom is render luminance exceeding the photograph's by more than
0.15. That is the signature of a faint, large gaussian blended over a canopy
edge -- it adds light where the photograph has dark leaves behind.

The definition was fixed, and the baseline measured, **before any of Q1-Q4
exist**, so those arms cannot be scored against a yardstick chosen to suit them.

**One confound had to be removed first.** Dynamic objects are masked out of
training but are still in the photograph, so a pedestrian the model correctly
declined to build reads as "render brighter than photo" -- bloom's exact
signature with none of its cause. At 14% of pixels this was not a rounding
detail: it inflated every measurement by about 23%, from ~8.1% to ~10.5%.
`splat2/masks` is applied with the trainer's own `> 127 is KEEP` convention.

| run | bloom fraction of rind | mean excess luminance |
|---|---|---|
| S0 control | 8.14% | 0.2679 |
| A1 antialiased | 8.21% | 0.2671 |
| M1 masked D-SSIM | 8.38% | 0.2704 |
| N1 AA + clamp | 8.22% | 0.2667 |
| **N3 shipped** | **8.08%** | 0.2717 |
| N4 | 8.32% | 0.2725 |
| G1 appearance field | **7.35%** | 0.2629 |

**Bloom is flat across the entire campaign.** The spread is 8.08% to 8.38%, a
relative range under 4%, and N3 -- which gained +22.78% in coherence and
eliminated the needles -- moves bloom by **-0.8%**, i.e. not at all.

This is the clearest possible confirmation that bloom is a structurally separate
defect from the one the campaign fixed, and it agrees with the zone analysis in
section 23 from an independent direction: every win landed in the interior, and
bloom lives in the rind.

**G1 is the single exception, at -9.7%.** The spatial appearance field is the
only thing yet tried that reduces bloom, presumably because a per-region gain
and bias can absorb a brightness excess that geometry would otherwise have to
explain. It cost -1.29% of coherence to do it, so it is not a trade worth taking
on its own -- but it does establish that bloom responds to appearance modelling,
which is worth remembering if Q1-Q4 all fail.

### Pre-registered expectations for Q1-Q4

Written before the arms run:

- **Q1 `--disc 0.3`** should move bloom the most, because it is the only one
  that stops the model from ever receiving gradient at a depth discontinuity.
  Expect bloom down 20%+ ; the risk is that it also removes real supervision
  and costs interior coherence, in which case the `-silhouette %` line in its
  log will be large (>10%) and that is the number to check first.
- **Q2 `--disc 1.0`** the same, weaker, and safer against over-culling.
- **Q3 `--support_dilate 5`** should help modestly: less unsupported fringe
  carries gradient, which is the S1/S2 result applied locally.
- **Q4 `--export_opa 0.15`** is the one I would bet on for a clean win, because
  it removes faint gaussians at EXPORT, touching nothing about training. If
  bloom is made of sub-0.15 alpha gaussians it should fall sharply at no cost
  to the interior; if it does not fall, bloom is made of *opaque* gaussians in
  the wrong place and Q1/Q2 are the only remedies.

Any arm that reduces bloom without costing interior coherence goes into
`winner.args` for R6a/R6b.

## 25. RESULT: Phase 2 (P1-P3) -- two real effects, one of them rejected anyway

P4 was still running when this was written; P1, P2 and P3 are complete. All
three are controlled against **N3**, not S0, so the `d%` column is the gain *on
top of the best known configuration* and the numbers are necessarily an order
of magnitude smaller than Phase 1's.

| arm | change | d% | t | needles>50:1 | peak VRAM | disposition |
|---|---|---|---|---|---|---|
| (control) N3 | masked SSIM + AA + aniso 50:1 | -- | -- | 2.17% | 6.86 GiB | shipped |
| P1 | `--sh_degree 3` | +0.93 | +3.96 | 2.11% | 9.71 GiB | **accept, with caveat** |
| P2 | `--max_aniso 75` | +0.56 | +2.89 | **6.62%** | 6.86 GiB | **reject** |
| P3 | `--depth_w 0.04` | -1.48 | -2.01 | 2.07% | 6.83 GiB | reject |
| P4 | `--depth_w 0.16` | pending | | | | |

`d%`/`t` are paired per-view differences in `b2_high_coh` over the shared
held-out views (`per_view_delta`), so they are not one mean against another;
pairing removes the between-view variance that swamps effects this small.

### P1: the primary metric and the photometric metrics disagree

This is the result that needs stating carefully, because I reported it to the
user as a clean accept before looking at the full row, and it is not quite that.

|  | N3 | P1 | direction |
|---|---|---|---|
| b2_high coherence | 0.2724 | 0.2749 | **better** (t=+3.96) |
| PSNR | 20.381 | 20.377 | marginally worse |
| SSIM | 0.3511 | 0.3505 | marginally worse |
| LPIPS | 0.5997 | 0.6003 | marginally worse |

**CORRECTION (written one hour later).** The paragraph that stood here claimed
the three photometric drops were "far inside their noise". That was asserted
from the summary means without running the paired test, and it is false. Paired
per-view, against the same 40 held-out views:

| metric | mean delta | t | real? |
|---|---|---|---|
| b2_high_coh | +0.00254 | +3.96 | yes, better |
| SSIM | -0.00064 | -2.20 | **yes, worse** |
| LPIPS | +0.00051 | +3.82 | **yes, worse** |
| PSNR | -0.00373 | -0.80 | no |

So P1 is not "a real gain plus three noise-level drifts". It is a **genuine
trade**: coherent high-frequency structure up, SSIM and perceptual distance
down, all three statistically real. Only PSNR is indifferent. The error was
reading summary means and calling the difference noise without pairing -- the
precise mistake `per_view_delta` exists to prevent, made while writing the
section that praises it.

Magnitudes keep this from reversing the decision: +0.93% coherence against
-0.18% SSIM and -0.085% LPIPS, so the gain is five to ten times the losses in
relative terms. But "small real gain, small real losses" is a different claim
from "gain plus noise", and the trade has to be stated as a trade.

**Why accept it anyway.** The mechanism argument is specific and it is about the
deliverable rather than the metric. Spherical harmonic degree is the only thing
in this model that carries *view-dependent* appearance: degree 2 is 9
coefficients per colour channel, degree 3 is 16. A view-independent model can
fit any single held-out photograph's texture and still shade like matte plastic
the instant the camera moves, which is the complaint that started this project.
Every held-out view is scored as a still, so the eval can see at most a fraction
of what degree 3 is for. The flythrough is 100% camera motion.

**What that argument is worth: it is unmeasured.** A +0.93% still-frame gain is
consistent with "degree 3 helps a little", and it is equally consistent with
"degree 3 helps a lot under motion and the still-frame eval barely registers
it". Nothing here distinguishes those. The accept is therefore a bet on a
mechanism, priced at +41% peak VRAM (6.86 -> 9.71 GiB, comfortable on 32 GiB
since chunk size is unchanged) and ~78% more SH storage in the exported model.
If VRAM on the full-map run ever becomes the binding constraint, P1 is the
first flag to drop, because it is the one justified by theory rather than by
measurement.

A proper test exists and was not run: render the same surface patch from a
spread of angles and measure whether degree 3 reproduces the photographed
angular falloff better than degree 2. That is a view-dependence metric, not a
texture metric, and it is the only thing that would turn this bet into a result.
Noted as outstanding work rather than quietly skipped.

### P2: rejected against its own positive t

P2 is a real improvement on the primary metric (+0.56%, t=+2.89) and it is
rejected. Loosening the anisotropy bound from 50:1 to 75:1 triples the needle
fraction, 2.17% -> 6.62%, which is most of the way back to bare antialiasing's
6.84% (section 18) -- the artifact N1-N4 existed to remove. Half a percent of
band coherence does not buy back a visible starburst.

This is a judgement overriding a measurement, which is the exact move section 22
criticised when it was used to *avoid* running P2. The difference is that the
judgement now rests on a measured cost rather than a predicted one. Section 22
was right that declining to measure was the error; running it produced a number
that settles the question in the opposite direction from the d% column alone.
Needles are reported in `verdict.py` precisely so a coherence win that arrives
packaged with an artifact cannot be read as a plain win.

### P3: the depth weight was not badly chosen

`--depth_w 0.08` has been constant across every run in this project, so section
22 flagged that if it were badly chosen every result in this document inherited
the mistake. Halving it is worse (-1.48%, t=-2.01) on coherence and worse on all
three photometric summaries (PSNR 20.310, SSIM 0.3482, LPIPS 0.6021). Weakening
the LiDAR anchor costs texture as well as geometry; the two are not in tension
at this operating point. P4 tests the other direction. One side of the curve
being wrong does not establish 0.08 as the optimum, only that the error is not
downward.

### Running tally for `winner.args`

Accepted into the config for R5/R6: N3's three flags plus `--sh_degree 3`.
Rejected: `--max_aniso 75`, `--depth_w 0.04`. Pending: P4, Q1-Q4.

## 26. The saturation verdict was measured on a model we no longer ship

Section 17 asked "is compute the binding constraint on this device?" and
answered STILL CLIMBING: +11.58% headroom to the fitted asymptote at 30k
iterations. That answer has been quoted ever since, including to the user, as
the reason the device is a limit.

It was measured on X1, whose command line is:

    --iters 30000 --sh_degree 2 --depth_w 0.08 --export_opa 0.05

and which carries **none** of `--ssim_masked`, `--rasterize_mode antialiased`
or `--max_aniso`. X1 is therefore the bare S0 configuration, the one the
campaign subsequently beat by **+22.78%**. Every statement of the form "more
compute would help" rests on the convergence behaviour of a model we abandoned.

This is not a small caveat. A better-conditioned model can saturate **earlier**
-- there is less left to learn, because masked D-SSIM and antialiasing already
supply the high-frequency structure that extra iterations were slowly
discovering -- or **later**, because the model can now represent detail it
previously could not and has further to climb. Neither direction is predictable
from theory, and the two have opposite consequences for the deliverable.

### Why it has to be settled before R5, not after

R5 at 15,000 iterations is ~23 h; at 30,000 it is ~46 h. That is the single
most expensive decision left in the project and it was about to be made by
inheriting a default. X1's curve, read honestly, says doubling buys:

| window | measured gain |
|---|---|
| 1,875 -> 3,750 | +16.15% |
| 3,750 -> 7,500 | +30.15% |
| 7,500 -> 15,000 | +7.28% |
| 15,000 -> 30,000 | +13.14% (single probe) / **+9.99%** (neighbour-averaged) |

The last row is quoted two ways on purpose. A single probe at 30k against a
single probe at 15k gives +13.14%; averaging the probes within +/-2,500
iterations of each endpoint gives +9.99%. Individual probes scatter by several
percent (24k reads +15.98%, 27k reads +10.64%, 30k reads +13.14% against the
same baseline), so the single-point number is partly noise and the averaged one
is what should be acted on. `decide_r5_iters.py` uses the averaged form.

**X2_sat30k_win** repeats X1 exactly -- same chunk, same probe cadence, same
30,000 iterations -- with `$WARGS` appended, so it measures the saturation
curve of the configuration that actually ships. ~3 hours, against a decision
worth 23.

### The decision is automatic, not deferred to a human

The first implementation held R5 behind a gate file that a person had to touch
after reading X2. That is wrong: it stalls a 46-hour run indefinitely whenever
nobody is watching, which on a multi-day campaign is most of the time.
`decide_r5_iters.py` instead reads X2's probe curve and writes
`experiments/R5_iters.conf`; `R5_full15k.sh` reads that file and falls back to
15,000 if it is absent. The threshold is 5%, set from the observed probe
scatter -- a doubling of wall clock has to beat the noise floor to be worth
taking.

### A bug caught in the wiring, worth recording

The X2 block was written to append `$WARGS`, and `campaign_RUNNING.sh` **does
not source `common.sh`** -- its ablation helpers are defined inline, so
`load_winner_args` had never been needed there. `$WARGS` would have expanded to
the empty string and X2 would have trained the **bare** configuration: a
three-hour run producing a saturation curve for the one model whose curve we
already had, while appearing in every log as the shipped-config measurement.
The failure is silent in exactly the way that matters -- no error, no missing
file, just a wrong number carried forward into a 46-hour decision. Fixed by
sourcing `common.sh` and calling `load_winner_args` before the block, and
verified by expanding `$WARGS` outside the script before relaunching.

## 27. RESULT: the renderer was undersampling, and fixing it is free

Everything in this document until now optimises the MODEL. Nothing has ever
examined the thing that turns the model into the deliverable. `splat_fly.py`
rasterises **one sample per output pixel** and pipes frames straight to ffmpeg;
`splat_eval.py` does the same. A photograph does not work that way -- a sensor
cell integrates over its area -- so thin high-contrast structure (railings,
foliage, wires) aliases in our render and does not in the photograph we score
against.

For a still that is a small error. For a **video** it is not: single-sample
aliasing *crawls* from frame to frame as the camera moves, and crawling edges
are among the strongest "this is computer graphics" cues a viewer gets. No
metric in this campaign scores it, because every metric here is computed on
stills.

### Measurement

`--ss N` added to both renderers: rasterise at N x resolution with intrinsics
scaled to match, then area-average back down (N^2 samples per output pixel).
`INTER_AREA` on CPU for eval, `avg_pool2d` on GPU for video. The model is not
touched -- this is purely how it is sampled.

N3, 40 paired held-out views, ss=2 against ss=1:

| metric | ss=1 | ss=2 | change | t |
|---|---|---|---|---|
| b1 coherence (1-2 px) | 0.0862 | 0.0961 | **+11.50%** | +8.11 |
| b2 coherence (2-4 px) | 0.2724 | 0.2854 | **+4.78%** | +10.04 |
| b3 coherence (4-8 px) | 0.5431 | 0.5552 | +2.22% | +13.36 |
| b4 coherence (8-16 px) | 0.6868 | 0.6928 | +0.87% | +9.53 |
| LPIPS | 0.5997 | 0.5828 | **-2.83%** | **-28.82** |
| PSNR | 20.381 | 20.272 | -0.53% | -21.42 |
| SSIM | 0.3511 | 0.3457 | -1.53% | -14.05 |

The LPIPS effect is the largest measured anywhere in this campaign, by a wide
margin, and it costs no training time at all. The gain is monotone in frequency
-- biggest in the finest band, smallest in the coarsest -- which is exactly the
signature of fixing an undersampling error rather than a modelling one.

### Why PSNR and SSIM fall, and why that is not an objection

Both fall, and both fall with large |t|, so this is a real trade and not noise.
The mechanism is straightforward: the model was **trained** against these
photographs with a single-sample renderer. The optimiser drove the
one-sample-per-pixel image toward the photograph in L1 and D-SSIM terms, so
that is the operating point those losses were minimised at. Supersampling moves
the render off that point. PSNR and SSIM measure exactly what training
optimised, so they register the move as a loss.

What they cannot see is that the single-sample image achieved its score partly
with aliased energy that happened to land near the right pixel values.
Decomposed by frequency, the render's high-frequency *power* moves toward the
photograph's (b1 power ratio 0.722 -> 0.803, where 1.0 is parity) while the
*correlation* is essentially unchanged (rho +0.307 -> +0.308). The render is not
becoming better correlated with the photograph; it is carrying the right
**amount** of fine detail instead of too little, having previously filled part
of that band with aliasing artifacts.

### Diminishing returns, and what ships

| factor | samples/px | b1 coherence | vs ss=1 | LPIPS | render cost |
|---|---|---|---|---|---|
| 1 | 1 | 0.0862 | -- | 0.5997 | 1x |
| 2 | 4 | 0.0961 | +11.5% | 0.5828 | 4x |
| 3 | 9 | 0.0980 | +13.7% | 0.5801 | 9x |
| 4 | 16 | 0.0987 | +14.5% | 0.5792 | 16x |

ss=2 takes 79% of the available gain for 4x; ss=4 takes all of it for 16x.
`_post.sh` now renders the full-map deliverable at **--ss 2**. The single-chunk
comparison clips stay at ss=1 deliberately, so they remain comparable with the
25 already rendered.

Rendering is cheap and repeatable in a way training is not: the factor can be
raised on the finished model at any time without retraining. That asymmetry is
the reason to default to the conservative value rather than the maximal one.

### The wider point

Eight disabled mechanisms have been found inside the training loop. This is the
first defect found **outside** it, and it produced a larger perceptual gain than
any single training lever except antialiasing. The audit was scoped to the
optimiser and never asked what happened to the image afterwards.

### 27a. Linear-light averaging: correct in theory, slightly worse in practice

The supersample in s27 averages the samples in the sRGB-encoded values the
model emits. That is not what a camera does. A sensor integrates **linear
light** across the cell and applies the transfer function afterwards, and the
two differ most exactly where this project hurts: a black-to-white edge
averages to 0.500 encoded if done naively, but to 0.735 if done correctly -- a
23-point error on a 0-1 scale, at bright-sky-against-dark-foliage boundaries.

`--ss_linear 1` added to `splat_eval.py`: linearise (IEC 61966-2-1), average,
re-encode. Transfer functions verified to round-trip at 1.1e-16.

Measured, ss=2 linear against ss=2 naive, same model, same 40 views:

| metric | naive | linear | delta | t |
|---|---|---|---|---|
| b1 coherence | 0.0961 | 0.0958 | -0.00031 | -5.49 |
| b2 coherence | 0.2854 | 0.2848 | -0.00061 | -5.91 |
| b3 coherence | 0.5552 | 0.5547 | -0.00052 | -4.32 |
| LPIPS | 0.5828 | 0.5827 | -0.00011 | -5.75 |
| SSIM | 0.3457 | 0.3458 | +0.00008 | +9.54 |

**Read the effect sizes, not the t values.** Every |t| here is large and every
delta is in the fourth or fifth decimal. The t values are big because this
comparison is almost deterministic -- same model, same views, same samples, the
only difference being how four numbers are combined -- so the paired variance
is nearly zero and almost any systematic difference clears |t|=2. A 0.2% change
in b2 coherence is not a finding of the same kind as antialiasing's +13%.

With that said, the sign is consistent: the physically correct averaging is
very slightly **worse** on all three coherence bands and very slightly better
on SSIM and LPIPS. The reason is that the premise does not hold here. Our
renderer does not emit linear light. It emits whatever values minimise L1 and
D-SSIM against sRGB-encoded JPEGs, because that is what it was trained on --
a learned sRGB-matching space, not a radiometric one. Linearising those values
applies an inverse transfer function to a signal that never had the forward one
applied, and brightening the edges slightly overshoots the photograph.

**`--ss_linear` stays off by default.** It is kept, documented, because the
argument for it becomes correct the moment any part of this pipeline moves to
linear-light supervision, and the next person to consider that will want the
measurement rather than the theory.

## 28. CORRECTION: the metrics were scoring a model the video never showed

`_post.sh` renders every video with `--min_opa 0.15`, which drops gaussians
below 0.15 opacity **at load**. `splat_eval.py` has no such filter. Until Q4,
the trainer exported at `--export_opa 0.05`. So for every arm in this campaign:

- the **eval** scored the population with opacity >= 0.05
- the **video** rendered the population with opacity >= 0.15

Those are not the same model. On N3 the gap is **341,060 gaussians, 15.3% of
the exported population** (2,232,826 scored vs 1,891,766 rendered), all of them
sitting in opacity [0.05, 0.15).

### What this does to the Q4 result

Q4 differs from N3 only in `--export_opa`; the training is identical, so Q4's
model *is* N3's model exported at a higher threshold. Its gaussian count
(1,891,766) matches exactly what N3's video renders after `--min_opa 0.15`.

Therefore **Q4's +2.26% is not an improvement to the video.** The video was
already dropping those gaussians. What Q4 changed is the *export* threshold, so
the metric now scores the same population the renderer shows. The number
measures how wrong the metric was, not how much better the deliverable got.

I reported Q4 as a "+2.26%, t=+6.38, zero training cost" win and put it in
`winner.args` on that basis. The flag should still ship -- it makes the eval
honest, it removes 15% of the file size for gaussians the renderer discards
anyway, and it ends the export/render divergence -- but not for the reason
given. It buys consistency, not quality.

### What it does to everything else

Every coherence figure in this document understates what the video actually
showed, by roughly the N3->Q4 margin (~2.3% on b2). The *relative* comparisons
survive, because every arm was scored the same inconsistent way and every arm's
video dropped the same band, so the ranking of levers is unaffected. The
absolute numbers describe an artifact nobody ever looked at.

This is the second finding in two sections from auditing the path **after** the
optimiser. The first (s27, supersampling) found the deliverable was worse than
the metric said. This one finds it was better. Neither was visible from inside
the training loop, and the campaign ran 27 arms without either being noticed.

### Resolved going forward

With `--export_opa 0.15` in `winner.args`, export and render now agree and
`--min_opa 0.15` becomes a no-op. It stays in `_post.sh` as a guard: if the
export threshold is ever lowered again, the renderer still does the right
thing, and now the eval will visibly disagree -- which is the signal that
caught this.

## 29. The encoder was handing back 3.3% of what supersampling bought

Last piece of the post-optimiser path. The deliverable was encoded at
`--crf 14 --pix_fmt yuv420p`, chosen once and never measured. Measuring it is
easy because the renderer is deterministic: encode the identical frames
losslessly (`--crf 0 --pix_fmt yuv444p`) and compare.

24 frames, 1920x1080, ss=2, against the lossless reference (31.3 MB):

| encode | size | PSNR | mean abs err | HF energy lost |
|---|---|---|---|---|
| crf 10, yuv420p | 7.9 MB | 41.04 dB | 1.719/255 | **0.32%** |
| crf 14, yuv420p (was shipping) | 5.5 MB | 39.60 dB | 1.987/255 | **3.33%** |
| crf 14, yuv444p | 5.5 MB | 40.74 dB | 1.554/255 | 3.43% |
| crf 18, yuv420p | 3.7 MB | 37.79 dB | 2.395/255 | 9.75% |

Supersampling buys roughly 55% more high-frequency energy (laplacian variance
166 -> 257 full frame, 815 -> 1463 in a foliage crop). crf 14 was giving 3.3%
of that straight back at the last step. **crf 10 is near-transparent at 0.32%**
and costs only disk -- no compute, no retraining, no risk. `_post.sh` now uses
it. Expect ~2.5-3 GB for the full 1.14 km; it can be transcoded down afterwards
without re-rendering.

crf 18 is included to show the knee is real and sits between 14 and 18, not
above it.

### Chroma: free quality we are declining on purpose

`yuv444p` at crf 14 gives **+1.14 dB at identical file size**. That is free, and
we are not taking it. H.264 High 4:4:4 Predictive is not decodable on many
devices or in most browsers, and this is a file meant to be handed to people.
The loss from 4:2:0 is chroma-only -- luma high-frequency detail is unchanged
(3.43% vs 3.33%), which is exactly why it does not appear in the HF column and
why the trade is acceptable. If the video is ever for local viewing only,
`--pix_fmt yuv444p` is a free 1.14 dB.

### Tally for the post-optimiser audit

Four findings, none visible from inside the training loop:

| # | finding | effect |
|---|---|---|
| 1 | renderer took one sample per pixel (s27) | b1 coherence **+11.5%**, LPIPS **-2.83%** |
| 2 | eval scored a population the video never showed (s28) | Q4's "+2.26% win" reinterpreted as a consistency fix |
| 3 | my own ss fix built the sky background at the wrong size | would have **crashed the 46 h render** at its final step |
| 4 | encoder discarded 3.3% of the high-frequency energy (s29) | recovered for disk space alone |

The campaign spent 27 arms and several days inside the optimiser. The single
largest perceptual gain found anywhere in it -- supersampling -- was outside,
in code nobody had thought to question because it was not where the modelling
was. Worth remembering before the next audit scopes itself to the loss
function.

## 30. RESULT: depth_w was two doublings below optimum, and the curve still has not turned

`--depth_w 0.08` was constant across every run in this project. Section 22
flagged that if it were badly chosen, every result in this document inherited
the mistake. It was badly chosen.

| depth_w | b1 coh | b2 coh | PSNR | SSIM | LPIPS | needles |
|---|---|---|---|---|---|---|
| 0.04 | -- | 0.2684 | 20.310 | 0.3482 | 0.6021 | 2.07% |
| **0.08 (the whole project)** | -- | 0.2724 | 20.381 | 0.3511 | 0.5997 | 2.17% |
| 0.16 | 0.0909 | 0.2725 | 20.460 | 0.3560 | 0.5976 | 2.35% |
| 0.32 | 0.0974 | 0.2757 | 20.515 | 0.3613 | 0.5958 | 2.64% |

0.32 against 0.16 paired, which is the decision that matters:

| metric | delta | t |
|---|---|---|
| b1 coherence | +0.00646 | **+3.64** |
| SSIM | +0.00528 | **+4.96** |
| LPIPS | -0.00172 | **-4.81** |
| PSNR | +0.05481 | **+3.71** |
| b2 coherence | +0.00317 | +1.32 (not real) |

Four of five metrics, all comfortably real, for +0.29 points of needles --
against the +4.45 that got P2 rejected. The project's lifetime value was two
doublings below the best measured setting, and P6 (0.64) is queued because the
curve has still not turned. Gains are shrinking (+0.079 then +0.055 PSNR per
doubling) and needles are climbing (2.17 -> 2.35 -> 2.64%), so the turn should
be close.

**Mechanism.** Weighting the LiDAR depth term more heavily does not trade
photometric quality for geometric truth, as the name suggests it might. It
improves both. The reading that fits: stronger geometric anchoring stops
gaussians drifting off-surface to chase photometric noise, and a gaussian in
the right place renders better from the held-out view it was never fitted to.
P3 (0.04) is the same mechanism in reverse -- weaken the anchor and both
geometry and texture degrade together.

### The number is no longer hardcoded

W1 had already started stacking `--depth_w 0.16` when P5 landed, so the
stacking check was testing a config that was already superseded. Patching the
literal again would have left the same trap for P6. `decide_depth.py` now reads
the P3/N3/P4/P5/P6 curve and writes the winner into `winner.args`, and W1
trains on `$WARGS` **verbatim -- the same string R5 receives**, rather than a
hand-copied approximation of it. A stacking check that does not stack what
ships is not a check.

Selection is on **LPIPS**, paired against the 0.08 control, because it is the
perceptual metric and the deliverable is something people look at. It is
guarded at 4% needles, so a depth weight cannot buy perceptual quality by
growing the artifact the N arms removed.

## 31. The backdrop: measured, and in the render's exposure space

Covered in full above (s27-s29 are the render path; this is the fourth
finding there). Two details worth keeping.

**The obvious implementation is wrong.** A per-row average of the backdrop
pixels paints a muddy olive band across the horizon, because some views see sky
there and others see distant trees. Filtering those rows by variance does not
save it: real sky varies plenty, so any threshold strict enough to cut the mud
also cuts the sky and the profile collapses to flat grey. Both were built, both
were rendered, both were visibly worse than the wrong-but-uniform ramp. What
ships keeps the ramp's *shape* -- which cannot band, having no horizontal
structure -- and fits its endpoints to the rows that are confidently sky, then
**holds the colour below the fitted band** instead of extrapolating, because
extending the line down the frame picked up a yellow-green cast.

**The backdrop and the geometry are not in the same exposure space.** Training
learns a per-image gain and bias; rendering applies neither, so the canonical
render is measurably brighter than the photographs the backdrop is measured
from (+1.05, +1.31, +1.64 /255 over the views used; +3.9/255 on a tighter
central subset, t=+3.14). Matching the photographs exactly would put a small
step between sky and skyline. `bg_profile.py` measures the offset on pixels the
geometry solidly covers (alpha > 0.9) and carries it into the backdrop, so the
composite is internally consistent rather than absolutely accurate. For a
viewer, a seam is worse than a uniform 1.5% exposure shift.

## 32. Motion blur: physically correct, visually wrong at this speed

Our frames are instantaneous samples. A real camera integrates over the
shutter, so real footage has motion blur and ours has none -- strobing of
exactly the kind that reads as computer graphics. At `--speed 15 --fps 60` the
camera travels 0.25 m per frame; on a subject 10 m away that is roughly 18 px
of smear in real footage and 0 px in ours.

`--mblur N --shutter F` added to `splat_fly.py`: render N sub-frames at camera
poses interpolated across the shutter interval and average them. Position
interpolates linearly; rotation is lerped and re-orthonormalised by SVD, which
over a fraction of one frame is well inside the error a slerp would correct.
Default `--shutter 0.5` is a 180-degree shutter, the film convention.

Measured at the deliverable's own speed, 16 frames, ss=2:

| | laplacian variance | vs no blur |
|---|---|---|
| no blur (ships) | 294.3 | -- |
| 4 sub-frames, 180-degree shutter | 107.7 | **-63%** |

**It removes 63% of the high-frequency energy.** Supersampling bought about
+55%; motion blur at this speed gives that back several times over and keeps
going. Side by side the stonework loses its texture entirely.

**So it stays off, and the reason is the speed, not the technique.** 15x is not
a camera speed -- no real capture moves at 54 km/h along a footbridge. The
flythrough is a synthetic camera move, and viewers read synthetic moves
(architectural walkthroughs, Google Earth) as sharp without complaint. Adding
physically correct blur for an impossible camera makes the image worse while
making it more "correct".

Worth stating as a trade rather than a closed door: if the goal were footage
that passes as real capture, the answer is not to add blur at 15x but to slow
the camera to walking pace, where the blur would be a couple of pixels and the
detail would survive. That costs video length -- 1.14 km at walking pace is
about 14 minutes instead of 135 seconds. The 15x speed is a presentation choice
that trades realism for watchability, and it was made long before this audit.
`--mblur` is kept so the trade can be revisited without rebuilding anything.

### The render path, closed

Five findings, four kept:

| finding | disposition |
|---|---|
| one sample per pixel (s27) | **fixed**, ss=2: b1 +11.5%, LPIPS -2.83% |
| eval scored a population the video never showed (s28) | **corrected**, Q4 reinterpreted |
| encoder discarded 3.3% of high-frequency energy (s29) | **fixed**, crf 14 -> 10 |
| backdrop was a hand-picked guess, wrong by 74/255 (s31) | **fixed**, fitted to photographs |
| no motion blur (s32) | **left alone**, measured as a regression at this speed |

Plus one bug of my own making: the supersampling fix built the sky background
at output size while rasterising at supersampled size, which would have crashed
the 46-hour render at its final step. Caught by rendering 12 frames instead of
trusting the diff.

## 33. Where the remaining gap actually is, and what bounds it

The campaign has been ranking levers. This is the other question: decomposed by
spatial frequency, how much of the photograph's structure does the render
carry? `summary.json` already stores the radial power spectra of both, so the
answer needs no new run.

Render energy divided by photo energy, by feature size. 1.000 is parity;
below 1 the render is missing structure, above 1 it has energy the photograph
does not (artifact, not detail).

| feature size | photo energy | baseline S0 | shipped N3 | N3 + depth 0.32 |
|---|---|---|---|---|
| >640 px | 5.13e+07 | 3.731 | 3.861 | 3.886 |
| 320-640 px | 2.90e+07 | 1.257 | 1.343 | 1.373 |
| 160-320 px | 5.50e+06 | 0.794 | 0.834 | 0.802 |
| 80-160 px | 2.36e+06 | 0.985 | 1.059 | 1.022 |
| 40-80 px | 1.04e+06 | 0.987 | 1.105 | 1.085 |
| 20-40 px | 4.23e+05 | 0.685 | 0.769 | 0.771 |
| 10-20 px | 1.67e+05 | 0.474 | 0.510 | **0.525** |
| 5-10 px | 7.08e+04 | 0.246 | 0.224 | **0.254** |
| 2.5-5 px | 1.24e+04 | 0.134 | 0.089 | **0.112** |

**The deficit is monotone toward fine scales.** Coarse structure is at or above
parity; by 10-20 px we carry half the photograph's energy, by 5-10 px a
quarter, by 2.5-5 px a ninth. Everything this project calls "blur" lives in the
bottom three rows.

**N3 is WORSE than the baseline at the two finest bands** (0.224 vs 0.246,
0.089 vs 0.134) while being 22.78% better on coherence. That is not a
contradiction, it is the anisotropy clamp doing its job: the baseline's extra
fine-scale energy was needles -- spurious structure that raised the power ratio
without matching anything in the photograph. Removing it lowers the energy and
raises the correlation. Power alone is the wrong target; this is exactly why
the primary metric is coherence (rho^2 x variance ratio) rather than sharpness.

**depth_w 0.32 recovers real fine detail.** It beats both baseline and N3 at
5-10 px and improves on N3 at 2.5-5 px and 10-20 px. It is adding energy that
correlates, which is the only kind worth having, and it independently supports
the P5 decision made on LPIPS.

### The bound

To close the bottom rows the model would need supervision that contains them.
It does not. Tracing the capture path:

- `cameras.json`: 1280 x 720
- every image set on disk (`splat2`, `splat`, `splat_r1test`): 1280 x 720
- `extract_frames.py` reshapes `m.data` to `(m.height, m.width, 3)` and writes
  it straight to JPEG. **There is no resize anywhere in extraction.**

So 1280 x 720 is the camera's native capture resolution, not a downscale we
chose, and no higher-resolution imagery of this scene exists. A 2.5-5 px
feature in a 720p frame sits at the sensor's own resolution limit, where
demosaicing and JPEG (quality 95) are already competing with the signal. A
meaningful share of the photograph's energy in that band is not structure we
could ever learn -- it is noise.

**This is a capture limit, not a compute limit, and the two have different
answers.** More GPU time cannot synthesise detail the supervision never
recorded. The only things that would move the bottom three rows are a
higher-resolution camera, a slower traverse with more frames per metre, or
more angular diversity -- all of them new captures, none of them available on
this device with this data.

It also sets up the saturation question properly. X2 asks whether more
iterations still buy coherence on the shipped config. If it saturates, compute
has stopped being the constraint and this table is what remains. If it is still
climbing, compute is worth spending -- but only up to the ceiling this table
describes, not past it.

## 34. Against the data ceiling, by band

Section 33 says the render carries 11-25% of the photograph's energy at fine
scales. That number is only interesting next to what is *achievable*, so:
`ceiling.py` takes a real photograph, warps it into a neighbouring held-out
view using our LiDAR geometry, and scores it exactly as a render is scored. A
real texture, perfectly sharp, moved to another viewpoint.

| source | psnr | 1-2 px | 2-4 px | 4-8 px | 8-16 px |
|---|---|---|---|---|---|
| warp, 1 source view | 19.058 | 0.0231 | 0.1304 | 0.3035 | 0.3752 |
| warp, 4 source views | 19.193 | 0.0135 | 0.0916 | 0.2679 | 0.3932 |
| warp, 8 source views | 18.457 | 0.0081 | 0.0627 | 0.2345 | 0.4129 |
| **N3 shipped** | 20.381 | 0.0862 | 0.2724 | 0.5431 | 0.6868 |
| **N3 + depth 0.32** | 20.515 | **0.0974** | **0.2757** | 0.5328 | 0.6649 |

Our best against the strongest warp:

| band | multiple |
|---|---|
| 1-2 px | **4.21x** |
| 2-4 px | **2.11x** |
| 4-8 px | 1.76x |
| 8-16 px | 1.77x |

**We beat it everywhere, and by the widest margin where the detail is finest.**
A single real photograph reprojected through our geometry scores 0.1304 at
2-4 px; the model scores 0.2757. That is the clearest statement available that
the model is not merely memorising photographs -- it integrates hundreds of
views and refines the poses while doing so, and a single-view reprojection
inherits the full geometry error that the optimisation averages away.

**So the warp ceiling is a floor, not a ceiling.** This was retracted once
already (an earlier claim of "73% of ceiling" compared a probe number to an
eval number and was withdrawn). Stated correctly: it is a reference showing
what naive reprojection of the same data achieves, and we are 1.8-4.2x past it.
It cannot bound what is achievable, because we have already passed it.

### A naming trap, recorded

`ceiling_1.json`, `ceiling_4.json`, `ceiling_8.json` look like a sweep over
frame gap. They are not. All three carry `gap=1`; they differ in `nsrc`, the
number of source views blended into the warp -- 1, 4 and 8. I read them as a
gap sweep at first and would have reported a trend in the wrong variable.

The trend they actually show is worth keeping: blending **more** source views
makes the warp **worse** at high frequency (0.1304 -> 0.0916 -> 0.0627 at
2-4 px) while barely moving the coarsest band. Each warped photograph carries
its own geometry error, so averaging them blurs rather than reinforces. That is
the same failure a splat model would have if it treated multi-view agreement as
averaging instead of as constraint -- and it is a small piece of evidence that
optimising the geometry, as we do, is what buys the 2.1x.

### Where this leaves the bound

No hard upper bound on achievable quality has been established. The warp
ceiling is beaten. The photograph's own energy at 2.5-5 px is partly sensor and
JPEG noise, so parity with it is not a target either. The one firm limit
identified anywhere in this campaign remains the capture itself (s33): 1280x720
native, no higher-resolution imagery in existence for this scene.

What is still open is whether **compute** binds below that limit. That is
exactly X2's question, and it is the last piece needed before the standing
question -- is this the best this device can do -- can be answered honestly
rather than asserted.

### Pre-registered expectation for D1/D2 (written at 50% of D1, before any eval)

`grow_grad2d` was hardcoded at 8e-4 and never varied. D1 lowers it to 4e-4 and
D2 to 2e-4 (gsplat's own default), both densifying more aggressively. At the
halfway point D1's held-out probe is **below** the control at every probe past
the first:

| iteration | N3 | D1 (4e-4) |
|---|---|---|
| 500 | 0.0285 | 0.0285 |
| 1000 | 0.0396 | 0.0377 |
| 1500 | 0.0472 | 0.0418 |
| 2000 | 0.0587 | 0.0546 |

and it is carrying more gaussians doing it (4.46M at iteration 2000 against
roughly 3.8M). **Prediction: D1 finishes worse than N3, and D2 worse than D1.**

If that holds, 8e-4 was correctly chosen -- gsplat's advice to raise the
threshold when `absgrad=True` is right for this scene, and the project's one
hardcoded densification constant is the one hardcoded value that was not
mis-set. It would also close the "more gaussians" family for the third time:
capacity (finer seeding, at the cloud's own resolution limit), splitting (T1/T2,
138k splits, no change), and now the clone threshold.

Recording the prediction before the result because the alternative -- reading
the trajectory after seeing the verdict -- is how a trend gets narrated into
whatever the number turned out to be.

## 35. The cameras had not stopped moving when the ablations ended

`--pose_lr 2e-5` is constant in every arm and every full-map run in this
project; it has never been ablated. It also has a direct line to blur -- a
camera a pixel out of place smears every gaussian it supervises -- so it is
worth knowing whether it is set high enough. The trainer already logs
`pose_delta`, so this needed no new run.

Cumulative pose movement on N3, 4,000 iterations, 155 views:

| iteration | median translation (m) | median rotation (deg) |
|---|---|---|
| 999 | 0.00099 | 0.0182 |
| 1799 | 0.00174 | 0.0399 |
| 2599 | 0.00217 | 0.0476 |
| 3399 | 0.00265 | 0.0554 |
| 3799 | 0.00281 | 0.0587 |

**The cameras are still moving when training stops.** The rate decelerates
(0.94, 0.54, 0.60, 0.40 micrometres per iteration across those windows) but
never reaches zero. By the end they have shifted 2.8 mm and rotated 0.059 deg
from where they started, and were still going.

In the units that matter: 0.059 deg at 10 m is about 10 mm of lateral
displacement, plus 2.8 mm of translation. Projected through fx = 842 at 1280 px
that is roughly **0.8 px of apparent motion** -- the same scale as the 2.5-5 px
band where section 33 puts the deficit.

### What this does and does not mean

It does **not** obviously mean `pose_lr` is too low for the deliverable. R5
runs 15,000-30,000 iterations, four to eight times the ablation length, so the
cameras get correspondingly longer to settle. Extrapolating the deceleration,
total displacement by 30k lands somewhere near 7 mm and 0.15 deg -- still
small, and probably converged or close to it.

What it does mean is a **validity caveat on every lever ranking in this
document**: the 4,000-iteration arms were scored with cameras that had not
finished converging, while the deliverable trains with cameras that will.
Anything whose benefit interacts with pose accuracy -- antialiasing and the
anisotropy clamp both plausibly do, since both change how a gaussian's
footprint meets a slightly wrong camera -- could rank differently at length.
The rankings are not invalidated; they are measured at one operating point and
applied at another, which has been true all along and is now quantified.

### Why no arm is being added

X2 answers this for free. It is 30,000 iterations on the shipped config and it
logs `pose_delta` like everything else, so its curve shows directly whether the
cameras converge by 30k or are still drifting. Adding a `pose_lr` arm before
reading a run already in the queue that measures the same thing would be
spending 25 minutes of GPU to learn something that is arriving anyway.

If X2 shows the poses still moving at 30k, `pose_lr` becomes a first-class
experiment for R6a/R6b -- and a caution for R5, which would then be training
with cameras that never settle. If it shows them flat by 10k, this is closed
and the 4k caveat above is the whole of it.

## 36. Six stored runs were evaluated on their own training views

While checking whether `--max_scale` had ever been varied, `C1_clamp` turned up
with a **better** held-out score than the shipped config: b2 coherence 0.2910
against N3's 0.2724, PSNR 20.613 against 20.381. If true that would mean the
campaign had missed something large.

It is not true, and the reason is worth recording.

### First check: were they even scored the same way

| | C1_clamp | N3_best50 |
|---|---|---|
| eval stride | 4 | 3 |
| eval views | 30 | 40 |

Different view sets, so the two summary numbers are not comparable as printed.
Between-view variance is exactly what the campaign pairs away, so comparing two
means over different views is the error the whole `per_view_delta` machinery
exists to prevent.

Paired over the 10 views they do share, C1 still looked far better -- LPIPS
0.5256 against 0.5987, **t = -11.91**. That is a very large effect, and it is
the size of it that made it suspicious rather than convincing.

### What it actually was

C1's trainer log has no `split: train 1896 test 285 (sha ...)` header, and it
reports **182 views on chunk 02** where every campaign arm reports **155**.
The missing 27 are the views the campaign holds out.

**C1 trained on the views it was then evaluated against.** The leak produced
the entire margin. It also ran 15,000 iterations against the arms' 4,000, so it
was doubly incomparable.

### How far it spreads

Checked across every run log. Every campaign arm (`exp_*`) carries the split
header. Six pre-campaign runs do not:

    A1_baseline  A2_capacity  A3_iterations  A4_artifact  C1_clamp  C2_clamp_reset

**The campaign itself is clean.** `verdict.py` lists its arms explicitly and
none of these appear, so no conclusion in this document is affected. The risk
was never to the measurements -- it was that these six `summary.json` files sit
in `runs/` beside the campaign arms with no marking, and anyone reading them
would get a confident wrong answer, exactly as I nearly did.

Each of the six now carries a `DO_NOT_COMPARE.md` stating the problem, the
measured size of the spurious margin, and which clean run supersedes it.

### A naming hazard, since it nearly caught me

`A1_baseline` (contaminated, pre-campaign) and `A1_antialiased` (clean,
campaign) differ by a suffix. So do `A2_capacity` and `A2_aa_outside005`. The
prefixes were reused across two eras of this project with different meanings,
and nothing but the suffix separates a leaked run from a measured one.

The clean replacements are already queued -- R1_baseline, R2_capacity,
R3_iterations, R4_artifact -- which is what the backfills in the campaign tail
were always for. They will carry the split, the shipped config, and the same
figure set as R5 and R6.

## 37. The evaluation set is ~85% training views -- what that does and does not change

Found while verifying that the current campaign did not share the leak that
contaminated the six pre-campaign runs (s36). It does not share that leak --
every arm trains on a proper split -- but the evaluation has a related problem
that had gone unexamined for the whole campaign.

`splat_eval.py` selects views like this:

    V = [v for v in meta['views'] if a.s0 <= v['s'] < a.s1][::a.stride]

**Path position and stride only. No split filter.** The split marks every
eighth view as test, so a stride-3 sample lands on training views seven times
out of eight. For N3's 40 evaluation views:

| | count |
|---|---|
| in `split['train']` | **33** |
| in `split['test']` | 5 |
| in neither | 2 |

Every `d%` and `t` in `verdict.py`, and every "held-out" claim in this
document before this section, was computed on that set.

The probe is NOT affected. `probe_holdout` records in `train.jsonl` are
selected from `split['test']` inside the chunk, so the saturation analysis
(s17, X1, and X2 when it lands) was always measured on genuinely held-out
views.

### Why the arm rankings still stand

Every arm shares the identical view set with the identical train/test
membership, so arm-to-arm comparison is internally consistent. The risk is
narrower and specific: a lever that fits the training set harder is flattered,
and capacity- or convergence-like levers are exactly that kind.

So it had to be measured rather than argued. `--split_test` added to
`splat_eval.py`; six arms re-evaluated at stride 1 restricted to the 15
held-out test views in the chunk.

| arm vs S0 | true held-out (n=15) | t | mixed set (n=40) |
|---|---|---|---|
| M1 masked D-SSIM | **+18.00%** | +3.88 | +11.42% |
| A1 antialiasing | **+14.17%** | +4.25 | +13.13% |
| N3 shipped | **+22.15%** | +3.93 | +22.78% |
| P4 depth 0.16 | +23.95% | +3.82 | +22.81% |
| P5 depth 0.32 | +23.83% | +3.42 | +24.25% |

**The headline survives.** +22.78% becomes +22.15% on views the model never
saw, with t = +3.93. Masked D-SSIM is in fact *stronger* on held-out views
(+18.00% against +11.42%), which is the opposite of an overfitting signature
and makes sense -- restricting the structural loss to supervised pixels should
generalise better, not worse.

An earlier n=5 check appeared to show every effect shrinking by 20-30% and a
ranking reversal between N3 and P5. With the full 15 views that disappears. It
was noise, and it is recorded because acting on it would have been wrong.

### What does NOT survive: the SSIM claim for the depth weight

Section 30 reported P5 (depth 0.32) beating P4 (0.16) with **SSIM t = +4.96**.
On genuinely held-out views:

| arm vs N3 | PSNR | SSIM | LPIPS | b2 coh |
|---|---|---|---|---|
| P4 depth 0.16 | +0.29% (t=+4.31) | +0.07% (t=+0.22) | -0.24% (t=-2.79) | +1.47% (t=+0.96) |
| P5 depth 0.32 | +0.42% (t=+3.19) | **-0.24% (t=-0.47)** | **-0.55% (t=-4.51)** | +1.37% (t=+0.49) |

**The SSIM gain was a training-set effect and is withdrawn.** On held-out views
P5's SSIM is marginally negative and not distinguishable from zero. The
coherence gains for both depth arms are also not significant held-out.

**The decision to ship depth 0.32 still stands, on a narrower basis.** PSNR
(t=+3.19) and LPIPS (t=-4.51) both improve on views the model never saw, and
LPIPS is the perceptual metric the deliverable is judged by. P5 beats P4 on
LPIPS held-out (-0.55% against -0.24%). What changes is the justification: it
is a perceptual and photometric win, not the across-the-board win s30 claimed.

### Changed going forward

`_post.sh` now runs the evaluation twice -- the existing mixed set, so earlier
runs stay comparable, and a `holdout/` subdirectory restricted to test views.
R5, R6a and R6b will report both. The honest number for the deliverable is the
second one.

This is the third measurement error of the campaign found by checking a
suspicious result rather than accepting it, after the "73% of ceiling"
retraction and the P1 noise claim. The pattern each time was a number that was
easier to quote than to verify.

## 38. RETRACTION of s34: we do NOT beat the ceiling where it matters

Section 34 claimed the model beats a warped photograph at every band, "by the
widest margin where the detail is finest" -- 4.21x at 1-2 px, 2.11x at 2-4 px.
**That is wrong, and it is wrong in the direction that matters.**

The error is s37's, applied to a comparison. Our model's score was taken from
`runs/<arm>/summary.json`, which is the ~85%-training-views set. The ceiling's
score came from `ceiling.py`, which warps a photograph -- and **a warp does not
train**, so its score is identical on training and held-out views while ours is
4x higher on training views. I compared our inflated number against their fair
one and concluded we were ahead.

`--split_test` added to `ceiling.py`; both sides re-measured on the same 15
held-out views in chunk 02.

| band | warp of a real photo | our model (N3) | ratio |
|---|---|---|---|
| 1-2 px | 0.0353 | 0.0052 | **0.15x** |
| 2-4 px | 0.1507 | 0.0701 | **0.47x** |
| 4-8 px | 0.3042 | 0.3684 | 1.21x |
| 8-16 px | 0.3884 | 0.5901 | 1.52x |
| PSNR | 19.686 | 19.171 | -- |

The true picture is the opposite of what s34 described, and it is more
interesting:

- **At coarse scales (4-16 px) we beat the warp**, 1.2-1.5x. That is the
  multi-view optimisation doing its job: a single warped photograph inherits
  the full geometry error of one reprojection, and the model averages it away
  across hundreds of views while refining the poses.
- **At fine scales (1-4 px) we are far behind it**, at 15% and 47%. A warped
  photograph carries *real photographic texture*; our gaussians must synthesise
  it, and they do not.

### What this does to the standing question

It changes the answer. s33 located the deficit at fine scales but could not say
how much of it was reachable, because the photograph's own energy there is
partly sensor and JPEG noise. This bounds it from the other side: **a real
photograph of this scene, reprojected through our own LiDAR geometry into the
same held-out view, achieves 2.1x our coherence at 2-4 px and 6.8x at 1-2 px.**

That is achieved with the same capture, the same resolution, the same geometry.
It is not a bound that needs a better camera. So there is measured headroom at
fine scales, and "this is the best the device can do" is not supportable on the
current evidence.

### What could close it, and what cannot

The capacity family is closed three independent ways -- seeding at the cloud's
resolution limit, splitting (138k splits, no change), and the clone threshold
(D1, worse on every photometric metric with 32% more gaussians). So the gap is
**not** a shortage of gaussians.

The remaining candidates, in the order the evidence favours them:

1. **Training length.** Poses were still moving at 4k (s35) and the saturation
   curve was still climbing at 30k on the bare config. X2 measures this on the
   shipped config and is queued.
2. **Representational limit at 1-2 px.** gsplat dilates every projected gaussian
   by `eps2d=0.3` px and the antialiasing mode compensates the opacity for it.
   That sets a floor on how sharp a single gaussian can render, and 1-2 px is
   where a gaussian's footprint stops being larger than a pixel. The 0.15x
   ratio at that band may be structural rather than fixable.
3. **Angular diversity.** R6a/R6b merge run1, which is the only queued work that
   adds information rather than extracting more from what exists.

### Why s34 survived its own writing

Section 34 contains the sentence "it is the clearest statement available that
the model is not merely memorising photographs". The number it rested on was
produced largely by views the model had memorised. The section even flagged the
earlier "73% of ceiling" retraction and claimed to have restated it correctly.

Two retractions of the same comparison, for two different reasons, is a signal
about the comparison and not about either mistake. The ceiling is the hardest
number in this project to use correctly, because it is the only one measured by
a method that does not train -- so every property that makes our own numbers
comparable to each other fails to hold between the two.

## 39. The gap is generalisation, not representation -- and it is sub-pixel geometry

Splitting N3's own evaluation by split membership, against the warp measured on
the same held-out views:

| band | training views | held-out | retention | warp (held-out) | ours/warp |
|---|---|---|---|---|---|
| 1-2 px | 0.1035 | 0.0052 | **5%** | 0.0353 | 0.15x |
| 2-4 px | 0.3151 | 0.0701 | **22%** | 0.1507 | 0.47x |
| 4-8 px | 0.5897 | 0.3684 | 62% | 0.3042 | 1.21x |
| 8-16 px | 0.7165 | 0.5901 | 82% | 0.3884 | 1.52x |

**Retention collapses with frequency.** Coarse structure transfers to a novel
viewpoint almost intact (82%); the finest structure essentially does not (5%).

### The model CAN represent fine detail

At 1-2 px on training views the model reaches 0.1035 -- nearly **three times**
what warping a real photograph achieves on held-out views (0.0353). Gaussians
are not too coarse a primitive to carry 1-2 px structure. They carry it fine.

What they cannot do is place it so that it is still correct from half a metre
away. **The deficit is generalisation, not representation**, and that reframes
everything the campaign has been doing.

### Why it has to be sub-pixel geometry

A gaussian whose position or shape is slightly wrong still composites to
roughly the right image at the view it was fitted to -- the optimiser saw that
view and tuned it there. Move the camera and the error projects differently.
How much that matters depends entirely on the scale of the structure involved:
a half-pixel misplacement destroys 1-2 px detail, degrades 2-4 px detail, and
is nearly invisible at 8-16 px.

That is precisely the shape of the retention column. 5 / 22 / 62 / 82 is what a
sub-pixel geometric error looks like when you decompose it by frequency.

It also explains the rest of the campaign's results at a stroke:

- **Why the capacity family is closed three ways.** More gaussians, finer
  gaussians, and split gaussians all add representational power, and
  representation was never the constraint.
- **Why `depth_w` improves held-out quality monotonically** (s30), and why it
  improves photometric *and* perceptual metrics together rather than trading
  them. It is the only lever in the project that directly reduces geometric
  error, and P5's held-out b1 (0.0059) beats N3's (0.0052) by 13%.
- **Why the poses still moving at 4k matters** (s35). Pose error *is* geometric
  error, and 0.8 px of residual camera motion sits exactly in the band where
  retention has collapsed.
- **Why the warp wins at fine scales and loses at coarse ones** (s38). It uses
  the LiDAR geometry directly with real texture, so it has no learned-geometry
  error to generalise -- only reprojection error, which is a coarse-scale
  problem, and that is the band we beat it in.

### What this predicts

Anything that reduces geometric error should raise fine-band held-out coherence
specifically, leaving the coarse bands roughly unchanged. Three queued items
test it without any new work:

1. **P6 (`depth_w 0.64`)** -- more geometric anchoring. Should raise held-out
   b1/b2 if the account is right. Worth reading on held-out b1 and b2 and not
   only on LPIPS, which mixes all scales.
2. **X2 (30k iterations)** -- longer optimisation, hence more pose convergence.
   Its `pose_delta` curve and its probe curve together test whether the residual
   is still shrinking.
3. **R6a/R6b (run1 merge)** -- more angular diversity, which constrains geometry
   from directions the current capture never saw. On this account it should help
   fine-band generalisation more than anything else queued.

### And what it means for "is this the best this device can do"

No. Not on this evidence. The model already contains fine detail it cannot
place; a warped photograph of the same scene, through the same geometry, is
2.1x better at 2-4 px on views neither had fitted. The limit being hit is not
the camera (s33), not the gaussian count (closed three ways), and not yet
demonstrably the compute -- it is the accuracy with which this pipeline recovers
geometry, and that is a lever rather than a wall.

## 40. Pose refinement cannot transfer, and the evaluation renders from poses the model was never fitted to

Found while setting up V1/V2. Two facts that are individually unremarkable and
together matter a great deal.

**1. Only training views are refined.** `p_rot` and `p_tr` are allocated over
`len(sel)` -- the training views of the chunk. Held-out views are never given
pose parameters, which is correct: optimising a held-out view's pose against
its own photograph would be cheating.

**2. The refined poses are discarded.** `chunk_*.npz` contains exactly
`means, quats, scales, opacities, sh0, shN, sh_degree`. No poses.
`splat_eval.py` and `splat_fly.py` both read `cameras.json`, which holds the
ORIGINAL poses.

### What follows

The gaussians are optimised jointly with the camera poses, so the model ends up
in the frame defined by the *refined* poses. Every evaluation then renders it
from the *unrefined* poses. **The model is always scored from a viewpoint it
was not fitted to**, off by however far refinement moved things -- 2.8 mm and
0.059 deg at 4k on N3, roughly 0.8 px (s35).

Worse, the benefit of refinement is structurally non-transferable. A held-out
view has no refined pose and cannot be given one. If the refinement were a
global rigid drift it could in principle be estimated and applied to held-out
cameras; if it is per-view, it cannot, and then **pose refinement is a pure
training-set fit** -- it lowers training loss by moving cameras to explain
residual model error, and buys the held-out view nothing at all.

That is precisely the failure the trainer's own comments warn about, written
about run1's registration error and never tested on run2.

### This confounds V1/V2, and clarifies what they measure

The pose arms were queued an hour ago to test whether refinement helps. The
export gap changes how their result must be read:

- **V1 (`pose_lr 0`)** has no mismatch at all. Poses never move, so evaluation
  renders from exactly the frame the gaussians were fitted in.
- **N3 (`2e-5`)** carries a ~0.8 px mismatch.
- **V2 (`1e-4`)** should carry a larger one.

So V1 is advantaged relative to the others by an *evaluation* effect on top of
any *modelling* effect, and the two cannot be separated by the arms alone. A V1
win would be real in the sense that matters -- it is the configuration that
produces the better deliverable -- but the mechanism would be ambiguous between
"refinement overfits the cameras" and "refinement helps but we throw the
benefit away at export".

**Both readings point the same way for R5**, which is why the arms are still
worth running: if V1 wins, R5 should not refine poses. They differ for what to
do afterwards -- the first says remove the mechanism, the second says export
the poses and use them.

### The fix, if V1 wins for the second reason

Export `p_rot`/`p_tr` alongside the chunk and have `splat_eval.py` and
`splat_fly.py` use the refined pose for any view that has one. Training views
would then be scored from the frame they were fitted in, and the flythrough --
whose camera is interpolated along the capture path, not drawn from the
held-out set -- would be rendered in the model's own frame rather than one
0.8 px away from it.

That is a change to the deliverable's geometry and is NOT being made before
R5 on a hypothesis. It is recorded as the obvious next experiment.

### 40a. Measured: the pose-export gap does not materially affect anything

Section 40 reasoned that discarding the refined poses leaves the model rendered
from a viewpoint ~0.8 px from the one it was fitted in, and that this would
confound V1/V2. That is a hypothesis about a *global* misalignment, and it is
directly measurable without retraining: phase-correlate each render against its
photograph inside the covered region, then re-score after correcting the shift.

N3, 10 training and 10 held-out views in chunk 02:

| | median shift | b1 coherence | after correcting the shift |
|---|---|---|---|
| training views | **0.075 px** | 0.0563 | 0.0573 (+1.7%) |
| held-out views | **0.040 px** | 0.0039 | 0.0040 (+3.3%) |

**There is no meaningful global misalignment.** The shifts are an order of
magnitude below the 0.8 px s40 predicted, and correcting them perfectly buys
1.7-3.3% -- nothing next to the 14x gap between training and held-out fine-band
coherence in the same measurement (0.0563 against 0.0039).

So:

- **The pose-export gap is real but practically negligible.** The gaussians
  co-adapt with the cameras during joint optimisation, and the net effect does
  not leave the model systematically displaced. s40's fix (export `p_rot`/`p_tr`
  and render from them) is therefore NOT worth making -- it would buy a couple
  of percent in one band.
- **V1/V2 are not meaningfully confounded.** They will give a clean read on
  whether pose refinement helps.
- **s39 survives and sharpens.** The geometric error limiting fine-scale
  generalisation is *local* -- per-gaussian placement -- not a global camera
  offset. A single rigid correction cannot touch it, which is exactly what this
  measurement shows. That also predicts the pose arms will move things less
  than `depth_w` does, because `depth_w` constrains where each gaussian sits
  and `pose_lr` only moves the camera.

Recorded as a correction rather than quietly dropped: s40 spent a page
reasoning carefully from two true facts to a conclusion that measurement does
not support. The facts remain true -- the poses really are discarded, and
refinement really cannot transfer to a held-out view -- but the magnitude makes
them uninteresting, and the magnitude was one phase correlation away the whole
time.

### 39a. Qualification: the gaussians are not drifting off the surface

Section 39 attributed the fine-scale generalisation collapse to "sub-pixel
geometric error", and 40a sharpened that to *local* error -- per-gaussian
placement rather than a global camera offset. The obvious form of local
placement error is gaussians drifting off the LiDAR surface they were seeded
on, and `depth_w` is the lever that should prevent it. Both are measurable
against the point cloud directly.

Distance from each exported gaussian to the nearest point of
`hudson_run2_clean3.pcd`, 300k gaussians sampled per run, chunk-02
neighbourhood (4.69M cloud points):

| run | depth_w | median | p90 |
|---|---|---|---|
| P3 | 0.04 | 0.574 cm | 1.08 cm |
| N3 | 0.08 | 0.575 cm | 1.07 cm |
| P4 | 0.16 | 0.579 cm | 1.08 cm |
| P5 | 0.32 | 0.584 cm | 1.09 cm |

**Two things follow, and both cut against s39 as written.**

1. **The gaussians sit on the surface in every configuration.** 5.75 mm median
   against a cloud whose own voxel spacing is 2.2 cm and whose resolution limit
   is 1.29 cm: that is "on the surface" to within discretisation. There is no
   drift to prevent.
2. **`depth_w` does not work by reducing drift.** Across an 8x range of the
   depth weight the distance moves by 1% -- and in the *wrong* direction, the
   strongest anchoring giving the largest distance. Whatever makes
   `depth_w 0.32` better on held-out views, it is not holding gaussians closer
   to the LiDAR surface.

So the s39 mechanism is wrong in its specifics while its *evidence* stands. The
retention profile (5 / 22 / 62 / 82 by frequency) is still there and still
demands an explanation that is scale-dependent. What it cannot be:

- a global camera offset (40a: 0.04-0.075 px, worth 1.7-3.3%)
- gaussians off the LiDAR surface (this section)
- insufficient capacity (closed three ways)
- capture resolution alone (that bounds the photograph too, and the warp of a
  real photograph achieves 2.1x our held-out coherence at 2-4 px)

What remains, untested and in the order I would rank them:

- **Per-gaussian appearance fitted per-view.** With SH degree 3 each gaussian
  carries 48 colour coefficients. Fine detail assembled from many small
  gaussians whose colours were tuned to make the training views correct need
  not reassemble correctly from a new angle. This predicts that *more views per
  gaussian* helps and more gaussians hurts -- and D1 (32% more gaussians, worse
  on every photometric metric) is consistent with it.
- **Shape and orientation error** rather than position error: a gaussian
  centred correctly but with the wrong covariance projects differently from a
  new viewpoint.

**I am not writing a third mechanism into the record on reasoning alone.** Two
have now been proposed and measured down today -- linear-light averaging and
the pose-export gap -- and this is the second time s39's account has needed
qualification. The honest state is: the retention collapse is measured and
robust, four candidate causes are excluded by measurement, and the remaining
candidates are untested. R6a/R6b (the run1 merge, which adds angular diversity)
is the queued work that discriminates between them.

## 41. Retention is invariant to every lever we can pull

The leading remaining explanation for the fine-scale collapse (s39, as
qualified by 39a and 40a) was per-gaussian appearance fitted per view: with SH
degree 3 each gaussian carries 48 colour coefficients, and detail assembled
from many small gaussians tuned to the training views need not reassemble from
a new angle. That predicts more appearance capacity worsens retention.

It is free to test -- P1 is N3 with SH degree 3, and D1 is N3 with 32% more
gaussians. Held-out evaluations generated for both, retention computed as
held-out coherence over training-view coherence in the same band:

| run | what | 1-2 px | 2-4 px | 4-8 px | 8-16 px |
|---|---|---|---|---|---|
| N3 | sh2, 2.23M gaussians | 0.050 | 0.223 | 0.625 | 0.824 |
| P1 | **sh3** (+78% colour capacity) | 0.050 | 0.224 | 0.627 | 0.825 |
| D1 | **2.94M gaussians** (+32%) | 0.048 | 0.221 | 0.616 | 0.821 |
| N2 | anisotropy clamp 20:1 | 0.050 | 0.221 | 0.629 | 0.838 |
| P5 | depth weight 0.32 (4x N3's) | 0.050 | 0.222 | 0.632 | 0.828 |

**Retention does not move.** Across a 78% change in per-gaussian appearance
capacity, a 32% change in gaussian count, a 2.5x change in the anisotropy
bound, and a 4x change in the geometric anchoring term, the 1-2 px figure is
0.048-0.050 and the 2-4 px figure is 0.221-0.224.

The appearance hypothesis is falsified along with the rest. Every lever this
campaign has identified changes *how good the model is*, and none of them
changes *how much of that quality survives a half-metre camera move*.

### What that means

Retention is a property of the scene and the capture geometry, not of the model
configuration. Training views sit roughly 0.5 m apart along a line. At coarse
scales a half-metre move barely changes what the camera sees, so 82% transfers.
At 1-2 px it changes almost everything -- foliage self-occludes differently,
thin structures move against their background, specular response shifts -- and
5% transfers.

That also explains why a warped photograph beats us at fine scales while losing
at coarse ones (s38). It faces the same parallax, but it *carries real texture*
rather than synthesising it, and approximately-transported real detail beats
correctly-placed synthetic detail when the detail is finer than the geometry is
accurate.

### Consequences for the standing question

This is the strongest evidence yet, and it points the opposite way from s39's
conclusion:

- **Within this method and this capture, we are close to the limit.** Nine
  configurations spanning every lever the campaign found produce the same
  retention curve. There is no setting of this pipeline that makes fine detail
  survive the viewpoint change.
- **The one untested lever changes the DATA, not the model.** R6a/R6b merge
  run1, which roughly halves the spacing between a held-out view and its
  nearest training views. On this account that is the only thing left that
  should move retention, because it is the only thing that reduces the
  parallax the detail has to survive.
- **The remaining headroom against the warp (s38) is probably not reachable by
  tuning.** It comes from carrying real texture, which is an argument for a
  different representation, not a different hyperparameter.

So the answer to "is this the best this device can do" is converging on: for
this method on this capture, close to it -- with R6 the one experiment that
could still move it, and compute (X2) still unmeasured on the shipped config.
That is a materially different answer from s39's, and it got there by testing
the mechanism instead of believing it.

## 42. Coherence falls steeply with distance from the nearest training view

s41 showed retention is invariant to every model lever and concluded it is a
property of the capture geometry. The split already contains the data to test
that directly: alongside the interleaved test views it carries `block_test`
views sitting inside deliberate 2, 5 and 10 m holes, so distance from the
nearest training view varies by design.

Distances, computed along the path:

| view set | median distance to nearest training view |
|---|---|
| test (every 8th view, interleaved) | 0.50 m |
| block, 2 m hole | 0.75 m (max 1.00) |
| block, 5 m hole | 1.50-2.00 m |
| block, 10 m hole | 3.00 m (max 5.00) |

N3's own probes on chunk 02, tail-mean band-2 coherence:

| | distance | b2 coherence |
|---|---|---|
| `probe_holdout` (interleaved test views) | 0.50 m | **0.0709** |
| `probe_block` (the 2 m hole at 128.5 m) | 0.75 m | **0.0323** |

**A 1.5x increase in distance costs 54% of the coherence.** Fitted as a power
law on these two points, coherence falls roughly as 1/d^1.9.

### The caveat, which is substantial

Block views are not simply "test views that are further away". They sit in a
contiguous hole, so the model received no supervision anywhere in that stretch,
while an interleaved test view has training views 0.5 m away on *both* sides.
That is extrapolation against interpolation, and it differs in more than
distance. The 1/d^1.9 figure is therefore an upper bound on the pure distance
effect, not an estimate of it.

What survives the caveat is the direction and the rough scale: **view density
matters a great deal, and it matters most at exactly the frequencies where
retention has collapsed.**

### Why this makes R6 the priority experiment, not a nice-to-have

R6a/R6b merge run1 with run2. Both runs traverse the same 1.14 km, so merging
roughly halves the spacing between any held-out view and its nearest training
view. On the s41 account -- retention limited by parallax, invariant to every
model lever -- that is the only intervention left that should move it.

It also raises a question about the deliverable itself. R5 is the full map from
run2 alone. R6b is the full map from the merged set. If halving the view
spacing moves fine-scale quality anything like as much as this section
suggests, **R6b is the better deliverable and R5 is the control** -- which
inverts how the campaign has been treating them.

That is not a reason to reorder anything yet. It is a reason to test the merge
cheaply -- one chunk, 4,000 iterations, the same ablation machinery as every
other arm -- before committing 23-46 hours to either full-map run. The run1
harvest is the prerequisite and has not been done.

### 42a. The merge test cannot be compared naively, and why

Staging the Z1 arm (N3's config on the merged view set) surfaced a trap worth
recording before the number exists, because once a number exists it is hard not
to use it.

`make_merged.py` splits the merged set by **arc-length interval**, not by every
eighth view, and its docstring explains why: with two runs traversing the same
path, a run1 camera can sit 20 cm from a held-out run2 view, so a per-view
split puts the "held-out" content straight back into training and every merged
number comes out optimistic. The spatial split is correct.

But it means Z1's held-out views are a different kind of object from N3's:

| | held-out definition | distance to nearest training view |
|---|---|---|
| N3 (run2) | every 8th view | 0.50 m, with training views on both sides |
| Z1 (merged) | whole arc-length intervals | the interval boundary -- metres, not centimetres |

So a raw Z1-vs-N3 comparison is wrong in **both** directions at once. Z1 is
flattered by denser training coverage and penalised by a much harder held-out
definition, and the two effects do not cancel in any knowable way.

The valid comparison evaluates both models on the views held out by **both**
splits -- the intersection of run2's test set with the merged set's held-out
intervals. That has to be computed once `splat_m05` exists, and the eval in the
campaign block is marked as producing figures and a sanity check only.

This is the fourth comparability trap in the campaign: C1's missing split
(s36), the ~85%-training evaluation set (s37), the ceiling measured on a
different population (s38), and now this. The pattern is constant -- two
numbers that look like the same measurement, computed over different view
populations -- and it has produced two retractions already. Writing the hazard
down before the number arrives is the only defence that has worked.

## 43. run1 is not misregistered -- it walked a different line, and that is what we need

Before committing to the merge test, the run1 harvest's geometry was checked
against run2 using the existing 51-view test harvest (same solved extrinsic,
same convention, both regenerated this month). Each run1 camera centre was
matched to its nearest run2 camera and the offset decomposed against the local
path tangent.

| component | median | p95 |
|---|---|---|
| total | 3.15 m | 5.03 m |
| **along-track** | **0.13 m** | 0.28 m |
| **cross-track** | **3.13 m** | 5.03 m |
| vertical | 0.68 m | 2.05 m |

**The offset is almost entirely lateral.** Along the path the two runs agree to
13 cm -- a quarter of one view spacing.

### This contradicts the project's standing assumption, in a good way

The trainer carries `--pose_lr_run1` at 10x the normal rate and an optional
`--pose_prewarm`, both added because "run1's poses carry residual registration
error -- six attempts to remove it beforehand all failed, because point-cloud
alignment on a 1 km corridor is rank deficient **along the path**."

Along the path is precisely where the measurement says it is accurate. Whatever
those six attempts were fighting, the current pipeline's along-track
registration is good to 13 cm, most likely because the poses come from the
LIO-SAM track composed with `extrinsic_solved.json` and anchored by GNSS,
rather than from point-cloud alignment.

A 3 m lateral separation on a pier walkway is not an error signature. It is two
people walking different lines, and the vertical spread (0.68 m) is consistent
with that too -- different height, different gait.

### Why this makes the merge more interesting, not less

s41 and s42 located the remaining limit in view density and parallax. If run1
simply retraced run2's line, merging would halve the spacing along a single
line and add no new viewing angles. Instead it contributes a **second line
roughly 3 m to the side**, which is genuinely new angular coverage of the same
surfaces -- the one thing the campaign has repeatedly concluded it cannot
synthesise.

It also means `--pose_lr_run1 2e-4` should be kept for the merged arm (the
cross-track offset is real geometry, but run1's own poses still deserve the
freedom to settle), while `--pose_prewarm` is probably unnecessary.

### Two caveats for reading Z1

1. **Coverage.** run1 maps to run2 arc length **143-1142 m**; it does not reach
   the first 143 m. Chunk 02 is s 120-180 m, so only about 62% of it receives
   run1 views. Z1 therefore *understates* the merge benefit, which makes a
   positive result strong and a null result ambiguous.
2. **The 3 m could still be systematic.** Nothing here proves the lateral
   offset is real rather than a constant cross-track bias. The along-track
   accuracy argues against a general registration failure, but a purely lateral
   bias would look exactly like this. If Z1 comes out *worse* than N3, that is
   the first hypothesis to test, not the last.

## 44. RESULT: D1/D2 -- the pre-registration held, and the capacity family closes for the fourth time

Predicted at D1's halfway point, before any evaluation existed: *"D1 finishes
worse than N3, and D2 worse than D1."* Both held, and the ordering is monotone
in the threshold on every column measured.

| | N3 (8e-4, shipped) | D1 (4e-4) | D2 (2e-4, gsplat default) |
|---|---|---|---|
| exported gaussians | 2,232,826 | 2,943,289 | **4,854,282** |
| peak trained count | ~3.8M | ~5.2M | **8.6M** |
| peak VRAM | 6.9 GB | 7.5 GB | **11.8 GB** |
| wall clock | 22m55s | 27m36s | **38m37s** |
| PSNR | 20.381 | 20.055 | **19.497** |
| SSIM | 0.3511 | 0.3471 | **0.3370** |
| LPIPS | 0.5997 | 0.6019 | **0.6069** |
| b2 coherence | 0.2724 | 0.2718 | **0.2622** |
| needles >50:1 | 2.17% | 2.56% | **2.73%** |
| faint <0.3 | 24.8% | 28.3% | **30.8%** |

Paired against N3, D1 is worse on PSNR (t=-8.60), SSIM (t=-4.12) and LPIPS
(t=+3.81) with coherence flat (t=-0.26). D2 is worse again on all of them.

**There is no trade here.** Lowering the densification threshold costs memory,
time, photometric quality, perceptual quality AND artifact fraction at the same
time. Every column degrades together.

### What it settles

`--grow_grad2d 8e-4` was hardcoded in the `DefaultStrategy` constructor and
never exposed as a flag, which made it indistinguishable from the other
never-varied constants. It turns out to be **correctly chosen** -- gsplat's own
documentation says to raise the threshold when `absgrad=True`, and 8e-4 sits at
the top of the recommended band. Its own default of 2e-4 is for
`absgrad=False` and is badly wrong here: 2.2x the gaussians, 1.7x the memory,
1.7x the time, and worse on every quality metric.

That is the interesting pairing with s30. `--depth_w 0.08` was also a
never-varied constant and was **two doublings below optimum**. Same provenance,
opposite verdict, and nothing but measurement separated them. "It has always
been this value" carries no information in either direction.

### The capacity family, closed four ways

| mechanism | result |
|---|---|
| seed density (`--seed_voxel`) | at the cloud's own 1.29 cm resolution limit; +7% sharpness and no further |
| gaussian splitting (`--grow_scale3d`) | mechanism was impossible by construction, fixed, 138,300 splits, quality identical |
| clone threshold 4e-4 (D1) | 32% more gaussians, worse on every photometric metric |
| clone threshold 2e-4 (D2) | 118% more gaussians, worse again |

Four independent mechanisms for spending more capacity, four measurements
saying the model is not capacity-limited. Taken with s41 -- where 32% more
gaussians moved *retention* by 0.002 -- the conclusion is firm in both the
absolute and the generalisation sense.

This is also why Z1 was moved ahead of the remaining arms. Every lever that
adds model capacity has now been measured and closed. The only untested
intervention adds **data**.

## 45. A bug that would have destroyed both merged full-map runs

Z1 was staged, the merge was built, and the arm started. Its first log line
read:

    chunk 02  s 120..180 m   31 views   831,095 seeds   support 38%

N3, the same chunk of the same path, reports **155 views and 3,075,463 seeds**.
Nothing had failed; the run was training happily on a fifth of the data.

### Cause

Chunks are cut on arc length, and the trainer derived it as

    s_cam = path_arclen(cs)        # cumsum of |c[i+1] - c[i]|

That is an arc length only when the views trace **one path in order**. The
merged set is sorted by arc length, so consecutive views alternate between
run1's line and run2's line -- **3.15 m apart** (s43). Every step adds that
lateral hop.

| view set | stored arc length | centre-derived | inflation |
|---|---|---|---|
| `splat2` (run2 alone) | 1142 m | 1140 m | **1.00x** |
| `splat_m05` (merged, 0.5 m) | 1142 m | 7302 m | **6.39x** |
| `splat_m05` (merged, full density) | 1142 m | 12330 m | **10.80x** |

The inflation grows with density, because denser interleaving means more
lateral hops per step.

### What it would have cost

`--chunk 60` against an inflated path cuts chunks of 60 *inflated* metres --
5.7 real metres at full density. The full map would have become **~200 chunks
instead of 19**, each covering a sliver, each with a fraction of its proper
views and seeds.

**R6a and R6b would both have hit this**, 23-46 h each. Neither would have
crashed. Both would have produced a model, a video and a full figure set, all
quietly wrong, and the natural reading would have been "merging the runs does
not help" -- the exact conclusion the experiment exists to test.

### Fix

`cameras.json` already carries the right number: `make_merged.py` projects every
run1 camera onto run2's polyline and stores run2's `s`. The trainer now prefers
the stored field, re-sorts if it is not monotone, and **prints a notice when the
two disagree by more than 1.5x**, so a multi-path set announces itself:

    NOTE: centre-derived arc length 12330 m vs 1142 m from cameras.json
          -- using the file (multi-path view set)
    4318 views over 1142 m
    chunk 02  s 120..180 m   270 views   3,083,017 seeds   support 54%

270 views, and the seed count now matches N3's 3,075,463 to within 0.2% -- as
it must, since both seed from the same cloud over the same 60 m. That agreement
is the check that the chunking is right rather than merely larger.

`splat_eval.py` and `bg_profile.py` already read `v['s']` and were never
affected. `splat_fly.py` carried the same pattern; as invoked from `_post.sh` it
reads `splat2` (a single run) and was safe, but `--dir` is a flag and nothing
stopped a merged set being passed, so it was hardened identically.

### A second confound found at the same time

`make_merged`'s `thin()` keeps views at `spacing` metres of each run's own arc
length -- and it computes that arc length the same way. At `--spacing 0.5` it
cut run2 from 2281 views to 1446. The merged chunk-02 training set was then
**87 run2 + 81 run1 against N3's 153 run2**: fewer run2 views, plus some run1
views. That is not a test of "more views", it is a test of "different views",
and it would have been read as the former.

Rebuilt with `--spacing 0`:

| | run2 train views | run1 train views | total |
|---|---|---|---|
| N3 | 153 | -- | 153 |
| Z1 | 149 | 121 | **270** |

run2 coverage preserved, run1 added, **1.76x density, one variable**.

### The pattern

Three bugs today in merged-data paths -- arc length, the density trade, and a
missing `--only_views` for scoring two models on identical views. All three
were in code written once and never exercised, because every run until now has
been a single traverse. None would have crashed. Each would have produced a
confident wrong answer.

### 45a. Z1's effective supervision gain is 1.40x, not 1.76x

The rebuilt merge gives chunk 02 **270 training views against N3's 153** --
1.76x. But the trainer reports support per chunk, and the two differ:

| | training views | support | views x support |
|---|---|---|---|
| N3 (run2 only) | 153 | **68%** | 104.0 |
| Z1 (merged) | 270 | **54%** | 145.8 |

**The effective supervision increase is 1.40x**, not 1.76x.

The cause is structural and worth stating, because it bounds what the merge can
do. The support mask marks pixels backed by LiDAR, and the cloud is
`hudson_run2_clean3.pcd` -- **run2's** LiDAR. run1's cameras sit 3.15 m to the
side, so they view surfaces the run2 cloud samples at grazing angles or does not
reach at all, and a larger fraction of each run1 frame carries no gradient.

So a run1 view is worth less than a run2 view to this pipeline, through no
fault of the view. A merged LiDAR cloud would fix it and is not something to
attempt before R5; recorded as the obvious follow-up if Z1 comes out positive
but modest, because the ceiling measured here is not the ceiling of the idea.

This joins the other two reasons Z1 understates the merge:

1. run1 begins at s = 143 m, so the first 23 m of chunk 02's core has no run1
   views at all (s43).
2. run1 views carry lower LiDAR support, as above.

All three push the same way. **A positive Z1 is strong evidence; a null Z1 is
ambiguous**, and that asymmetry was fixed before the number existed.

## 46. RESULT: at a fixed compute budget, merging run1 makes the model WORSE

Z1 (merged) against Z0 (run2 alone), both trained on chunk 02 for 4,000
iterations with identical flags, identical held-out intervals, and the same 149
run2 training views -- the only difference being run1's 121 extra views. Both
scored on the SAME 20 held-out run2 views, rendered from the SAME cameras.

| metric | Z0 (run2) | Z1 (merged) | delta | t |
|---|---|---|---|---|
| b1 coherence | 0.0028 | 0.0019 | -0.00089 | -1.42 |
| b2 coherence | 0.0361 | 0.0246 | -0.01154 | **-3.38** |
| b3 coherence | 0.2644 | 0.2133 | -0.05109 | **-4.75** |
| b4 coherence | 0.5001 | 0.4403 | -0.05978 | **-5.16** |
| PSNR | 18.457 | 18.372 | -0.085 | -0.71 |
| SSIM | 0.2285 | 0.2256 | -0.00294 | -1.51 |
| **LPIPS** | 0.6255 | 0.6742 | +0.04868 | **+23.84** |

Worse on every coherence band, and the perceptual metric moves by the largest
|t| recorded against any arm in this campaign.

### The result is uniform across the chunk, which is what exposed the cause

Restricted to s 143-180 m, where run1 actually contributes, the deltas are
-0.0098 (b2), -0.0490 (b3), -0.0619 (b4), +0.0520 (LPIPS). Over the full chunk,
including the 23 m run1 never reaches: -0.0115, -0.0511, -0.0598, +0.0487.

**The same magnitude either way.** If run1's views were corrupting the regions
they cover -- bad poses, poor support, a lateral bias -- the damage would
concentrate where they are. It does not. Something global was degrading the
whole chunk.

### What it was: half the optimisation per view

    Z0: 132 views, 4000 iterations -> 30.3 gradient steps per view
    Z1: 253 views, 4000 iterations -> 15.8 gradient steps per view

The merged set has roughly twice the views and received the same iteration
budget, so **each view was optimised half as much**. That is a global effect on
the whole chunk, exactly as observed.

`grad_steps_per_view` is logged in every `chunk_start` record, and
`17_instrumentation_spec.md` lists it as L03 with the stated purpose of making
iteration counts interpretable across runs. It was available from the first
Z1 log line. I designed six iterations of this experiment and read that field
on the seventh.

### So the result answers a different question than intended

- **"Are more views worth it at a FIXED compute budget?"** -- answered, and
  the answer is a clear no.
- **"Do more views help?"** -- not answered. Z2 repeats the merge at 7,667
  iterations (4000 x 253/132) to match epochs per view.

### What is already actionable

R6a and R6b are configured to run R5's iteration count on roughly twice the
views. On this evidence **they would produce a WORSE deliverable than R5**, and
the margin is not small. Whatever Z2 shows about the hypothesis, the merged
full-map runs must not be launched at R5's budget.

If Z2 wins, R6b needs ~2x R5's iterations -- 92 h at 30k, which is its own
decision. If Z2 loses, the merge is dead and R5 is the deliverable.

## 47. RESULT: view density does not help. The merge is dead.

Z2 repeats the merge with the iteration count scaled so each view receives the
same optimisation as the control: 7,667 iterations over 253 views against Z0's
4,000 over 132, both **30.3 gradient steps per view**. Scored on the same 20
held-out run2 views, rendered from the same cameras.

| metric | Z0 (run2) | Z2 (merged) | delta | t |
|---|---|---|---|---|
| b1 coherence | 0.0028 | 0.0027 | -0.00003 | -0.07 |
| b2 coherence | 0.0361 | 0.0316 | -0.00455 | **-2.42** |
| b3 coherence | 0.2644 | 0.2380 | -0.02644 | **-3.85** |
| b4 coherence | 0.5001 | 0.4689 | -0.03119 | **-4.32** |
| PSNR | 18.457 | 18.384 | -0.0725 | -0.88 |
| SSIM | 0.2285 | 0.2235 | -0.00495 | **-2.96** |
| LPIPS | 0.6255 | 0.6406 | +0.01509 | **+9.24** |

**Merging a second traverse makes the model worse, even paying for the extra
compute.**

### How much of the earlier result was the confound

| | b2 delta | LPIPS t |
|---|---|---|
| Z1 vs Z0, fixed iterations | -0.01154 | +23.84 |
| Z2 vs Z0, matched epochs | -0.00455 | +9.24 |

Roughly **60% of the fixed-budget damage was the epochs confound** (halved
gradient steps per view) and **40% is a genuine negative effect** of the extra
views. Correcting the confound more than halved the effect without reversing
its sign, which is the cleanest possible outcome -- the confound was real and
so is the result underneath it.

### Why adding views hurts

The likeliest mechanism is measured and already on record (s45a): run1's
cameras sit 3.15 m off run2's line, and the LiDAR cloud is **run2's**. run1
views therefore carry **54% support against run2's 68%** -- they bring
photometric constraint into regions the geometry cannot anchor. The model is
asked to satisfy two viewpoints with a cloud that properly serves one.

That is a statement about *this* merge, not about view density in general. A
merged LiDAR cloud would test the idea properly and is the obvious follow-up;
it is not something to attempt before the deliverable exists.

### What it closes

s41 showed retention is invariant to **every model lever**: 78% more SH
capacity, 32% more gaussians, 2.5x the anisotropy bound, 4x the depth weight --
all the same retention curve. s42 showed coherence falls steeply with distance
from the nearest training view, which made view density the one remaining
candidate. **s47 kills it.**

So: no model lever moves generalisation, and the only data intervention
available on this machine makes it worse. **For this method on this capture,
the campaign is at its limit.**

The one bound not yet measured is compute, which X2 settles on the shipped
config.

## 48. The depth curve turned, and the decision script picked the wrong side of it

P6 (`--depth_w 0.64`) completes the sweep. Paired against the N3 control on
held-out views:

| depth_w | LPIPS delta | t | needles |
|---|---|---|---|
| 0.04 | +0.00211 | +4.68 | 2.07% |
| 0.16 | -0.00149 | -2.79 | 2.35% |
| **0.32** | **-0.00345** | **-4.51** | 2.64% |
| 0.64 | +0.00402 | +0.75 | 3.15% |

**0.32 is the optimum.** The curve finally turns, after three sections of it
refusing to.

### The bug

`decide_depth.py` selected the arm with the lowest **raw LPIPS mean**, and
wrote `depth_w 0.64` into `winner.args`. W1 started training on it.

Each arm is paired against the control on **its own view intersection**, so the
raw means are computed over different view sets and are not comparable across
rows. 0.64's raw LPIPS was the lowest in the table (0.6185) while its *paired*
delta was **+0.00402** -- worse than the control on the views they actually
share. The table shows both numbers side by side and they disagree in sign.

Fixed to select on the paired delta. Re-run, `winner.args` corrected to 0.32,
W1 killed and restarted.

Left alone it would have gone into X2 (3 h) and then R5 (23-46 h).

## 49. RESULT: pose refinement is correctly configured

V1 turns refinement off; V2 runs it 5x faster. Against N3:

| arm | d% | t | needles | LPIPS% |
|---|---|---|---|---|
| V1 (`pose_lr 0`) | +0.82 | +1.20 | 2.24% | +1.51 |
| V2 (`pose_lr 1e-4`) | **-20.28** | **-4.91** | 1.73% | **+14.50** |

**Turning refinement off changes nothing** (t=+1.20), and **speeding it up is
badly destructive** (-20%, LPIPS +14.5%).

s35 measured the cameras still moving at 4,000 iterations -- 2.8 mm and
0.059 deg, roughly 0.8 px -- and raised under-convergence as a concern. V2
answers it: the cameras are not under-converged, they are near a good operating
point, and pushing them harder makes them absorb model error instead of
correcting calibration error. That is the failure the trainer's comments warn
about, now measured on run2 rather than assumed about run1.

V1's null is the more interesting half. Pose refinement at 2e-5 is doing
almost nothing measurable, which also explains why the pose-export gap (s40)
turned out to be worth 1.7-3.3%: there is very little refinement to export.

## 50. RESULT: W1 -- the levers do NOT stack, and the refinements are marginal

W1 trains the full shipped stack: N3 + `sh_degree 3` + `depth_w 0.32` +
`export_opa 0.15`. Pre-registered before it finished: if the levers are
additive as phase 1's were (M1+N1 predicted 22.93, observed 22.78), held-out
LPIPS should land at **-0.00306** against N3.

Observed: **+0.00787**. A swing of +0.011 the wrong way.

On the same 14 held-out views:

| arm | LPIPS vs N3 | t |
|---|---|---|
| P1 (`sh_degree 3`) | +0.00040 | +2.38 |
| P5 (`depth_w 0.32`) | **-0.00350** | **-4.26** |
| Q4 (`export_opa 0.15`) | +0.00239 | +4.11 |
| sum if additive | -0.00071 | |
| **W1 (all three)** | **+0.00787** | +1.46 |

Even accounting for Q4 -- which the earlier prediction omitted, because s28
established it as a consistency fix rather than a quality one -- the stack
underperforms the sum of its parts by +0.0086.

### Q4 is a genuine trade, which s28 did not establish

Measured on held-out views for the first time here:

| metric | Q4 vs N3 | t |
|---|---|---|
| b2 coherence | +0.00189 | +4.11 |
| b3 coherence | +0.00893 | +6.68 |
| PSNR | -0.07003 | -5.67 |
| SSIM | -0.00311 | -7.77 |
| LPIPS | +0.00239 | +4.11 |

Raising the export threshold improves coherence and costs photometric and
perceptual quality, all significantly. s28 called it "consistency, not
quality"; it is in fact a real trade in both directions, and the consistency
argument is why it ships regardless -- **the video renders with
`--min_opa 0.15` either way**, so this threshold changes what the METRIC sees,
not what the viewer sees.

### The comparison that matters for the deliverable

Because the video drops sub-0.15 gaussians regardless, the like-for-like
comparison holds the export threshold constant. W1 against Q4:

| metric | delta | t |
|---|---|---|
| b1 coherence (finest) | +0.00101 | **+2.36** |
| PSNR | +0.18346 | **+3.26** |
| b2, b3, b4, SSIM, LPIPS | -- | all ns |

So `sh_degree 3` + `depth_w 0.32` together buy a real gain in the finest band
and in PSNR, and nothing measurable elsewhere at n=14.

### What this says about the campaign's shape

**The big win was phase 1 and nothing since has come close.** N3 over S0 is
+22.15% on held-out views (t=+3.93) -- three mechanisms that were present in
the code and switched off. Everything after it is parameter tuning, and the
tuning has produced effects an order of magnitude smaller that partly cancel
when combined.

That is worth stating plainly because the campaign's own structure obscures it:
sections 30, 37, 44, 48 and 49 are all about single parameters, and their
individual t values look impressive. Stacked, they deliver b1 +0.001 and PSNR
+0.18. The audit for disabled machinery was worth roughly twenty times the
entire parameter sweep that followed it.

The shipped config stays as it is -- every flag is justified on held-out
evidence and the stack is no worse than N3 on any metric at significance -- but
the deliverable's quality is overwhelmingly determined by the three phase-1
mechanisms, not by the refinements.

## 51. RESULT: the dilation floor is not the limit either

`eps2d` is the last never-questioned default in this pipeline. gsplat dilates
every projected gaussian's 2D covariance by 0.3 px for numerical stability, and
A1 showed that failing to COMPENSATE for that dilation cost 13.13% -- the
largest training-side win in the project. The dilation AMOUNT had never been
touched in any run this project has ever done.

It is well targeted on paper: 0.3 px is a hard floor on how sharp any gaussian
can render, and s38 puts us at **0.15x the warp ceiling in the 1-2 px band**,
exactly where such a floor would bind.

E2 lowers it to 0.1. Held-out, n=14:

| metric | eps 0.3 | eps 0.1 | delta | t |
|---|---|---|---|---|
| b1 coherence | 0.0055 | 0.0061 | +0.00055 | +1.66 |
| b2 coherence | 0.0744 | 0.0742 | -0.00017 | -0.07 |
| b3 coherence | 0.3886 | 0.3826 | -0.00604 | -0.81 |
| b4 coherence | 0.6145 | 0.6073 | -0.00728 | -1.00 |
| PSNR | 19.124 | 19.208 | +0.08390 | +1.70 |
| SSIM | 0.2545 | 0.2504 | -0.00412 | -1.30 |
| LPIPS | 0.6144 | 0.6085 | -0.00598 | -1.11 |

**Nothing is significant.** The 0.3 px dilation is not what limits band 1.

### The mixed set says otherwise, and is wrong

On the ~85%-training evaluation set the same comparison looks decisive:
b1 coherence 0.0770 against 0.0862, b2 0.2469 against 0.2724 -- large, and in
the direction of eps2d 0.1 being clearly WORSE. Held-out, those differences
vanish.

So the dilation changes how well the model fits the views it was trained on,
and does not change how well it generalises. That is the s37 lesson arriving
for the sixth time, and it is the reason every conclusion in this document
after s37 is quoted on held-out views only.

### A detail that is worth not over-reading

E2's band-1 POWER ratio fell (0.633 against N3's 0.722) while its coherence was
unchanged. Less dilation produced LESS high-frequency energy, which is the
opposite of the mechanical prediction. The likely reason is that the opacity
compensation `rho = sqrt(detS/det(S+eps I))` approaches 1 as eps falls, so the
optimiser reaches a different opacity/scale equilibrium -- the gaussians end up
individually sharper but collectively flatter. That is a plausible story and it
is NOT measured here, so it is recorded as a story.

### What is now closed

Every mechanism and default this campaign could identify has been measured:

| family | result |
|---|---|
| disabled mechanisms (8) | 3 wins totalling **+22.15% held-out**, 4 losses, 1 untestable |
| capacity (4 ways) | not the limit |
| render path (5) | 4 fixed, 1 measured negative |
| hyperparameters (6 sweeps) | `depth_w` mis-set; the rest correct |
| view density | makes it worse |
| retention vs every model lever | invariant |
| **dilation floor** | **not the limit** |

The one bound never measured on the shipped configuration is **compute**, and
X2 settles it.

## 52. ANSWERED: compute is the binding constraint, and the shipped config has MORE headroom

X2 repeats X1's saturation test -- same chunk, same probe cadence, 30,000
iterations -- with `$WARGS` appended, so it measures the configuration that
actually ships rather than the bare S0 config X1 used (s26).

| | bare config (X1) | shipped config (X2) |
|---|---|---|
| b2 coherence near 15k | 0.08484 | **0.11393** |
| b2 coherence near 30k | 0.09332 | **0.12867** |
| gain per doubling | +9.99% | **+12.93%** |
| late window (22k -> 30k) | +2.60% | **+3.55%** |

### The question s26 raised, answered

s26 flagged that a better-conditioned model could saturate **earlier** -- the
levers already supply the high-frequency structure extra iterations were slowly
discovering -- or **later**, because it can now represent detail it previously
could not. The sign was not predictable from theory and the two have opposite
consequences.

**It is later.** The shipped config gains 12.93% per doubling against the bare
config's 9.99%, and its late-window slope is steeper (+3.55% against +2.60%).
Masked D-SSIM, antialiasing and the anisotropy clamp did not merely raise the
curve; they raised what further training can reach.

That also retroactively justifies re-measuring. Had R5 been launched on X1's
curve it would have run 60k anyway, but for a reason that was 30% wrong about
the magnitude and could as easily have pointed the other way.

### What it decides

`decide_r5_iters` selects **60,000 iterations** -- the maximum authorised --
because the curve is still rising at the end of the measured range. R5 is
roughly 92 hours at that budget.

### And what it says about the standing question

**Compute is the binding constraint on this device.** Not capacity (closed four
ways), not view density (makes it worse), not the dilation floor, not any model
lever (generalisation is invariant to all of them), and not yet the capture
resolution -- the deficit at 2.5-10 px is real but we are still climbing toward
it, not stuck against it.

The honest statement is therefore: **the configuration is optimal and the
remaining gain is bought in days of training, at roughly 10-13% per doubling.**
R5 at 60k takes the next doubling. A further one would cost about four more
days for a similar increment, and that is a decision about time rather than
about this pipeline.
