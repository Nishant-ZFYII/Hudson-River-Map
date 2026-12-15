# Switched Off, Not Tuned Wrong: An Audit-First Study of 3D Gaussian Splatting on a 1.14 km Outdoor Capture

**Draft, 2026-12-14.** All numbers are measured on the capture described in
Section 3; none are reproduced from other papers.

---

## Abstract

We report a controlled campaign of 30 training runs on a single 1.14 km
outdoor driving capture reconstructed with LiDAR-initialised 3D Gaussian
Splatting. Two results are central. First, **auditing for mechanisms that were
present but disabled returned +22.15% in band-2 coherence on held-out views
(t = +3.93), while 22 subsequent arms of parameter tuning returned +0.001 in
band-1 coherence and +0.18 dB** -- a factor of roughly twenty in return per
unit of effort, in favour of asking what is switched off rather than what is
mistuned. Second, we introduce **band-coherence retention**, the ratio of
held-out to training-view coherence within a difference-of-Gaussian frequency
band, and show it is **invariant across nine configurations** spanning a 78%
change in spherical-harmonic capacity, a 32% change in gaussian count, a 2.5x
change in the anisotropy bound and a 4x change in the depth weight. Every lever
we found changes how good the model is; none changes how much of that quality
survives a viewpoint change. We argue retention isolates a property of the
scene and capture geometry rather than of the model, and we use it to falsify
three successive explanations of our own, including two we had published
internally as settled.

---

## 1. Introduction

Work on 3D Gaussian Splatting pipelines tends to proceed by tuning: a
hyperparameter sweep, a loss re-weighting, a densification schedule. This paper
reports what happened when a mature pipeline was instead audited -- when we
asked, for each mechanism in the codebase, whether it was actually running.

Eight mechanisms were found disabled. Three of those were worth more than every
parameter we subsequently tuned, combined. Four were measured losses, which we
report because a negative result closes a family of hypotheses permanently. One
could not be tested at all, for a reason that is itself instructive (Section 4).

We also report a measurement discipline that repeatedly overturned our own
conclusions, and a diagnostic -- retention -- that let us distinguish "the
model cannot represent this detail" from "the model cannot place this detail
where a new viewpoint will find it". These turn out to be very different
problems with very different remedies, and the second is the one that bounds
this capture.

**Contributions.**

1. A quantified comparison of audit-driven versus tuning-driven improvement on
   the same pipeline, same data, same metric (Section 4).
2. Band-coherence retention as a diagnostic that separates representation
   capacity from viewpoint generalisation (Section 5).
3. Evidence that retention is invariant to every model-side lever we could
   vary, and that view density does not improve it even at matched epochs
   (Sections 5, 6).
4. A record of three self-falsified explanations and the measurements that
   killed them (Section 7).

---

## 2. Related position

We make no claim of novelty for Gaussian Splatting, Mip-Splatting's
antialiasing, or masked structural losses; all three exist in the literature
and, in our case, in our own repository. The contribution is empirical and
methodological: what a careful audit of an existing system yields relative to
tuning it, and a metric that makes the distinction between representation and
generalisation measurable rather than rhetorical.

---

## 3. Setup

**Capture.** A single continuous 1.14 km route, 2,281 camera views at
1280x720, with a registered LiDAR point cloud used to initialise gaussian
positions. No higher-resolution imagery of this route exists, which makes
capture resolution a real but non-binding constraint (Section 6).

**Training.** gsplat 1.5.3, `DefaultStrategy` densification, chunked at 60 m
cores with 15 m overlap -- 19 chunks. Chunk boundaries are defined by arc
length along the camera path. Each chunk trains independently and exports only
its core, so the overlap exists to condition the boundary, not to be rendered
twice.

**Evaluation.** 285 views held out by spatial arc-length interval, never seen
in training. We stress this because a per-view random split leaks across
adjacent frames of a continuous drive, and because -- as Section 8 records --
we twice shipped runs whose "held-out" set had in fact been trained on.

**Primary metric.** Band coherence

> coh = rho^2 x var(render) / var(photo)

computed over difference-of-Gaussian bands at 1-2, 2-4, 4-8 and 8-16 px.
PSNR is near-blind to sharpness at this scale, and a raw power ratio cannot
distinguish real texture from needle-shaped artifacts. The campaign produced a
direct demonstration of why this matters: our best configuration carries
**less** fine-scale energy than the baseline while scoring 22.78% better,
because the baseline's surplus energy was needles.

**Statistics.** Every comparison is paired per view. Between-view variance
swamps these effects: one arm's photometric regressions were dismissed as
noise from summary means and proved real when paired (SSIM t = -2.20,
LPIPS t = +3.82). We read effect sizes alongside t, having once obtained
|t| between 4 and 10 on differences in the fourth decimal place because the
comparison was nearly deterministic. Predictions were pre-registered before
each of two four-arm blocks.

---

## 4. The audit

### 4.1 What was switched off

| mechanism | why it was inert | outcome |
|---|---|---|
| masked D-SSIM | structural loss computed over unsupervised pixels | **+11.42%** (t=+7.92) |
| Mip-Splatting antialiasing | `rasterize_mode='classic'`, no opacity compensation | **+13.13%** (t=+8.11) |
| anisotropy clamp | did not exist; the scale clamp bounds only the largest axis | needles 6.84% -> **2.17%** |
| opacity reset | guard `step % n == 0 & step > 0` parses as `and (0 > 0)` | fixed, measured, **hurts** |
| gaussian splitting | requires max-axis > 0.45 m; the scale clamp caps at 0.07 m | fixed; 138k splits, **no change** |
| silhouette culling | threshold defaulted to 100 m and never fired | tested, **catastrophic** (-67%) |
| position LR decay | no scheduler present | **no effect** |
| 3D gaussian evaluation | `with_eval3d=False` | **untestable**: the kernel asserts 3 channels; we render 4 |

The three wins are additive, which we predicted before measuring and which
held: 22.93 predicted, 22.78 observed.

The splitting entry deserves a sentence because it is the subtlest. gsplat
splits a gaussian only when its largest axis exceeds `grow_scale3d x
scene_scale`. With a ~45 m scene scale that demands 0.45 m, while our own
scale clamp held every axis to 0.07 m. **Splitting was impossible by
construction**, which is why every refinement had logged `n_split = 0` and
densification had been clone-only for the project's entire life. Fixing it
produced 138,000 splits and no measurable change -- a negative result, but one
that could only be obtained by first noticing the mechanism was dead.

### 4.2 What the audit did not cover, and should have

The largest single perceptual effect in the project was not in the training
loop at all. It was in the renderer: it took one sample per output pixel.
Supersampling at 2x gave **b1 +11.50% and LPIPS -2.83%**, the largest LPIPS
effect measured anywhere in the campaign.

Three further findings sat in the same blind spot -- code downstream of the
optimiser, unexamined because that was not where the modelling lived:

- the evaluation scored gaussians the video never rendered (15.3% population
  mismatch), which reinterpreted an earlier arm's result;
- the encoder discarded 3.3% of high-frequency energy, recoverable for disk
  space alone;
- the backdrop -- covering 40-55% of every frame, since no gaussian is placed
  in sky or water -- was two hand-picked colours, measured against the
  photographs as wrong by **74/255**, constant over 1.14 km.

The generalisable lesson is uncomfortable: the audit's scope was the loss
function and the densification strategy, and for weeks that scope was invisible
*because everything inside it was being examined so carefully*.

### 4.3 Tuning, for comparison

After the audit, 22 arms swept the remaining parameters. Net result:
**b1 +0.001 and PSNR +0.18 dB.**

Two parameters had been constant for the project's entire life, with identical
provenance -- nobody had ever varied either:

- the **depth weight** was two doublings below optimum (0.08 -> 0.32; the curve
  turns at 0.64);
- the **clone-gradient threshold**, hardcoded inside the strategy constructor
  and not even exposed as a flag, was **exactly right**. Lowering it degraded
  memory, time, PSNR, SSIM, LPIPS, coherence, needle fraction and faint
  fraction simultaneously and monotonically, with no trade anywhere.

That is the point of the pair. *"It has always been this value"* carried no
information in either direction, and only measurement separated them.

---

## 5. Retention

### 5.1 Definition and motivation

Report a single coherence number and a model that memorises its training views
is indistinguishable from one that generalises. We therefore evaluate on both
splits and report

> retention(band) = coherence(held-out) / coherence(training views)

On the full-map run at 30,000 iterations:

| band | training | held-out | retention |
|---|---|---|---|
| 1-2 px | 0.1149 | 0.0127 | **11.0%** |
| 2-4 px | 0.3001 | 0.1177 | **39.2%** |
| 4-8 px | 0.5461 | 0.3904 | 71.5% |
| 8-16 px | 0.6568 | 0.5735 | 87.3% |

Coarse structure transfers almost completely; fine structure almost not at all.
On training views at 1-2 px the model reaches roughly **three times** what
warping a real photograph into the held-out pose achieves. The representation
is not the problem. **Gaussians can represent 1-2 px detail; they cannot place
it so that it survives a half-metre camera move.**

### 5.2 Retention does not move

Across nine configurations spanning a 78% change in SH capacity, a 32% change
in gaussian count, a 2.5x change in the anisotropy bound and a 4x change in the
depth weight, 1-2 px retention was **0.048-0.050 in every one**.

Every lever we found changes how good the model is. None changes how much of
that quality survives the viewpoint change.

Retention also falls steeply with distance from the nearest training view --
0.0709 at 0.50 m against 0.0323 at 0.75 m. (That far set extrapolates into a
capture hole rather than merely reaching further, so it bounds the pure
distance effect from above.)

---

## 6. What bounds the result

| candidate | status |
|---|---|
| representation capacity | **closed four ways**: seeding at the cloud's 1.29 cm limit; splitting (138k splits, no change); two clone-threshold reductions giving +32% and +118% gaussians, both worse on every metric |
| capture resolution | real (1280x720 native, no better imagery exists) but **not binding** |
| global camera misalignment | measured by phase correlation at 0.04-0.075 px, worth 1.7-3.3%. **Excluded** |
| gaussians drifting off the LiDAR surface | 5.75 mm median in *every* configuration; the depth weight moves it 1% across an 8x range, in the wrong direction. **Excluded** |
| per-view appearance fitting | would predict retention sensitive to SH capacity. It is not. **Excluded** |
| view density at fixed compute | **loses**, decisively: every band down (t -3.4 to -5.2), LPIPS t=+23.8. Cause identified as 30.3 -> 15.8 gradient steps per view, not the merge |
| view density at matched epochs | **loses**: b2 t=-2.42, b3 t=-3.85, b4 t=-4.32, LPIPS t=+9.24 |
| compute | the one lever still returning: **+12.93% per doubling** on the shipped configuration, still rising at the end of the measured range |

The view-density result is worth isolating because it was our leading
hypothesis and we tested it twice. Doubling view density halves the parallax
that fine detail must survive, so on any account where retention is limited by
viewpoint change it should be the single most effective intervention
available. At fixed compute it loses, and the cause is a confound -- twice the
views on the same budget halves the gradient steps each one receives. Repeating
at matched epochs removes the confound. **It still loses.**

We take the honest reading to be that the headroom against a photographic warp
comes from carrying real photographic texture, and is therefore not reachable
by tuning this representation at all.

---

## 7. Three explanations we falsified, in order

We report these because the corrections are the useful part.

1. **"A global camera misalignment explains the fine-band deficit."** Measured
   at 0.04-0.075 px. Too small by an order of magnitude.
2. **"Gaussians drift off the LiDAR surface."** Measured at 5.75 mm median,
   identical in every configuration, and unmoved by an 8x change in the
   parameter that supposedly controls it. This also falsified our stated
   account of what that parameter does.
3. **"Appearance is being fitted per view."** Predicts retention sensitive to
   SH capacity. A 78% capacity change moved retention by less than 0.002.

Each was plausible, each was stated before it was measured, and each was
killed by a measurement that took under an hour. The campaign's largest
methodological return came from the cheapness of falsification relative to the
cost of believing a wrong model of the failure.

---

## 8. Threats to validity

**Single scene.** Every number here is one capture, one route, one sensor rig.
We make no claim that the magnitudes transfer; we claim the *method* of
auditing and the *diagnostic* of retention transfer.

**Evaluation-set composition bit us twice.** An early headline of "73% of the
ceiling" compared a probe number to an evaluation number and was withdrawn. A
later claim that we exceeded a photographic-warp ceiling at every band compared
our mixed-set score against the warp's split-agnostic one; re-measured on
identical held-out views we are at **0.15x at 1-2 px and 0.47x at 2-4 px**, and
above the warp only at 4-8 px (1.21x) and 8-16 px (1.52x). Both claims are
retracted in the record rather than quietly dropped.

**Four comparison runs are invalid for generalisation.** While preparing this
paper we found that four of five full-map runs had been launched without the
`--split` flag and had therefore trained on the 285 views their "held-out"
evaluation then scored. The signature was retention **above 1.0** on every band
of every one of them -- held-out scoring better than training, which no real
split produces. Their training-view numbers stand; their generalisation numbers
do not, and no cross-run generalisation claim in this paper rests on them.
**Only the 30,000-iteration full-map run carries a valid generalisation
measurement.** This is the third occurrence of this specific error in the
project's history.

**Absolute photometric scores are low** (held-out PSNR 18.35, SSIM 0.252,
LPIPS 0.523) relative to indoor or object-centric benchmarks. A 1.14 km
outdoor drive-by with sky and water across half of every frame is not
comparable to those settings, and we report the numbers rather than a
flattering subset.

**The compute result is an extrapolation.** "+12.93% per doubling" is measured
over a finite range on one configuration. Our own attempt to act on it failed:
we selected 60,000 iterations and the run exhausted a 31.4 GiB card, because
the densification window in this trainer scales with the iteration count, so
doubling iterations also doubles the model. The quality-versus-compute curve we
extrapolated was partly a capacity curve. We note it as a trap for anyone
reading a saturation curve off a framework they did not write.

---

## 8a. Delivering the model to a browser

The trained model (19 sections, 56,368,764 gaussians, 1,142 m) is published as an
interactive walkthrough using the Spark WebGL renderer, streaming sections along the
capture trajectory. Four effects each made the browser render visibly worse than the
offline renderer that produced the project video. Each was isolated by **reproducing the
browser's defect inside the offline renderer at an identical pose**, so no attribution
rests on reasoning about an opaque renderer.

**Float16 centres at a georeferenced offset.** Long dark bands fanned across the ground.
Ten hypotheses were excluded by direct test — spherical harmonics, a 6:1 anisotropy clamp,
level of detail, near plane, supersampling, and a float32 `.ply`. The cause: Spark stores
splat centres as float16, and this scene sits ~1,040 m from the origin, where float16
resolves only 1.0 m in y and 0.125 m in x. Every gaussian snapped onto a 1 m plane, and
with the route heading 163° those planes lie along the line of sight. Rounding gsplat's
centres to float16 reproduced the bands exactly. Storing each section relative to its own
origin (max local extent 40.1 m, step ≤ 3.1 cm) removed them. The float32 file could not
help because the renderer repacks every format into the same float16 layout.

**Spherical harmonics carry the fine detail.** The browser measured 71% of the offline
renderer's sharpness. Precision was not the cause; stripping SH from the *offline* renderer
reproduced the deficit exactly.

| render | sharpness |
|---|---|
| offline, SH degree 3 (reference) | 100% |
| offline, SH degree 2 | 85% |
| offline, SH degree 1 | 76% |
| offline / browser, base colour only | 71% |
| browser, SH3 `.spz`, default encoder | 82% |
| **browser, SH3 `.spz`, 6-bit SH** | **92.5%** |

Spark's `.spz` encoder quantises SH to 5 bits (degree 1) and 4 bits (degrees 2–3) while this
model's coefficients have median magnitude ≈ 0.02, so most view-dependent colour rounded to
zero. Re-quantising at 6 bits reached 92.5% (8 bits: 92.3% at 35% more data); decoded colour
is within a median 1.4/255 of the trained model.

**A software rasteriser masquerading as a renderer limit.** Two unrelated renderers measured
the same 2.5–3.0 M splats/s across a 6× budget range — identical throughput from different
implementations should implicate what they share. The display server runs on an integrated
GPU the installed graphics stack does not support, so WebGL fell back to a CPU rasteriser
while the discrete GPU sat idle. Routing WebGL through Vulkan gave ~270 M splats/s (90×).
Every decimation and level-of-detail workaround introduced for the "renderer limit" was
compensating for software rendering and was removed.

**Viewpoint extrapolation beyond a forward-only capture.** A 90° turn produced dense needle
artefacts on a bench and hedge — identically in the offline renderer, so it is the model.
Of 81 training images within 10 m, the nearest viewing direction was 72° away. Along the
straight, a training view lies within 20° for 100% of the route at a 15° turn, 24% at 30°,
and 1% beyond 60°. Surfaces seen only edge-on are fitted by thin gaussians that are right
from the path and wrong from the side. This is the retention finding at a larger scale, and
it is fixed by side-facing views, not by more forward ones.

## 9. Practical recommendations

1. **Before tuning, audit for mechanisms that are inert.** Grep for the
   guards, not the parameters. Log the count of every operation that is
   supposed to be happening; `n_split = 0` was visible for the project's
   entire life and nobody had read it.
2. **Extend the audit past the optimiser.** Renderer, evaluator, encoder,
   backdrop. Our largest perceptual win and our largest absolute error
   (74/255 over half the frame) were both downstream of training.
3. **Evaluate on both splits and report the ratio.** A single score cannot
   distinguish representation from placement, and those have different
   remedies.
4. **Pair every comparison per view**, and read effect sizes beside t.
5. **Treat a result that is too good as a bug report.** Retention above 1.0
   found a training-set leak that four runs and two prior occurrences had
   not surfaced.
6. **Make the failure path loud.** Two of our worst time losses came from
   monitors that reported success when the thing they monitored was dead.

---

## 10. Conclusion

On this capture, a Gaussian Splatting pipeline was improved far more by
switching on machinery that was already present and inert than by tuning the
machinery that was running -- by roughly a factor of twenty in our accounting.
Beyond that point the model-side levers are exhausted: nine configurations
spanning every parameter we could vary produce the same retention curve, and
the one data-side intervention that should have helped loses twice, under two
different controls. What remains is compute, which still returns, and a
representation question that tuning cannot reach: the deficit at 1-2 px is not
that gaussians cannot represent fine detail, but that they cannot place it so
it survives half a metre of camera motion.

---

## Appendix A -- shipped configuration

```
--ssim_masked 1 --rasterize_mode antialiased --max_aniso 50 \
--sh_degree 3 --depth_w 0.32 --export_opa 0.15 \
--grow_grad2d 8e-4 --pose_lr 2e-5 --eps2d 0.3
```

## Appendix B -- deliverable

19 chunks over 1,142 m, 56,368,764 gaussians, 67 h 03 m on one GPU.
Render: 1920x1080, 8,130 frames, 135.5 s, 2x supersampled, per-position fitted
backdrop.
