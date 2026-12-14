# 16 — Gaussian splat of the whole esplanade (overnight build, 2026-12-08)

## What this is

A 3D Gaussian Splat of the full 1,142 m Hudson River Park esplanade run (run 2,
2026-08-14), built from the cleaned LiDAR map plus the kart's camera, and a
fly-through video along the recorded trajectory.

Scripts live in `~/hudson/present/`:

| script | stage |
|---|---|
| `splat_prep.py`  | harvest posed, undistorted, masked camera views from the bag |
| `splat_dog.py`   | find and erase the robodog (detect / apply) |
| `splat_seed.py`  | surfel initialisation from the LiDAR cloud |
| `splat_train.py` | chunked gsplat training |
| `splat_fly.py`   | render the trajectory fly-through, and photo-vs-splat stills |
| `splat_ply.py`   | merge chunks into a standard 3DGS `.ply` |

## Why it is built this way

**No COLMAP.** The earlier `build_splat.py` used SfM because no LiDAR→camera
extrinsic existed. `extrinsic_solved.json` now does, so camera poses come
straight from the LIO-SAM track composed with it. Verified by projecting the
clean cloud into harvested views: the overlay is seamless under a checkerboard
test at the start, middle and end of the run.

**Views at even arc length, not even time.** The kart covers 1,142 m in 2,033 s
and stops a lot. Even time sampling would pile hundreds of near-identical views
on the stops. 0.5 m spacing gives 2,281 views.

**Chunked.** A 1.1 km corridor cannot be one model. 60 m cores with 15 m
training overlap; each chunk exports only its core, so chunks tile the space
without two sets of gaussians covering one surface.

**Surfel init.** Gaussians start as flat disks lying in the measured surface,
oriented by local PCA of the LiDAR neighbourhood. An isotropic sphere of radius
r at range d blurs over 2·f·r/d pixels — 17 px for a 2 cm sphere 1 m away.

**Supervise only where LiDAR supports.** The source cloud is capped at 25 m per
scan, so sky, open river and the Jersey skyline have no geometry. Those pixels
are excluded from the loss, so nothing densifies there and no floaters appear.
They render as a flat sky gradient. This is a deliberate limit, not a bug.

**Chunk ownership is by arc length, not visibility.** Each point belongs to the
chunk whose path range contains its nearest camera. Where the path doubles back,
a chunk's cameras see ground owned by a neighbouring chunk, so a SINGLE chunk
rendered alone has holes. The merged model does not. Judge quality only on the
merged model.

**Pose refinement per view.** A learnable se(3) delta absorbs LIO-SAM drift, the
extrinsic residual, and the ~98 ms image-timestamp lag that `extract_pairs.py`
documented but never applied.

## The robodog

Mask R-CNN sees it in only ~47% of frames (and labels it `dog`, `horse`,
`sheep` or `chair` by turns). Viewpoint voting in `build_clean_map.py` keeps it
because it stands still while the *kart* moves, so its voxels do collect votes
from three distinct sensor positions — the one failure mode that method has.

OWLv2 prompted with "a robot dog" finds it in ~85% of frames where it is near,
26% across the whole run (it is often far away and small), with boxes smooth
enough that short gaps interpolate. Both the loss masks and the seed geometry
are cut, because masking only one leaves it in the result.

## Known limits

- **Anything behind the chain-link fence is absent** (e.g. the ball courts at
  s~30-90 m). The LiDAR beam diverges enough that the wire mesh returns a hit
  almost everywhere, so the fence is an opaque occluder to the sensor and a
  dense speckled wall in the cloud, while the camera sees straight through it.
  The splat therefore reconstructs the FENCE, not what is behind it, and it
  renders as a messy translucent wall. No post-processing can recover this --
  there is no geometry there to colour. Fixing it needs a capture pass from
  inside the fenced area.
- Nothing beyond ~25 m laterally: no river surface, no skyline, flat sky.
- One forward pass only, so no parallax for anything dead ahead. LiDAR
  initialisation and depth supervision carry the geometry instead.
- Run 2 only. Run 1 is ~5 m out along-track (≈1.6 m of it a GPS time lag);
  merging the two needs that fixed first.

## Render settings, settled by test (2026-12-09, 03:0x)

Checked on the nine chunks finished by then, rendering `t=400..1200 s`, which
crosses eight core boundaries.

**Seams: none.** Ground, walls, railings and the checkerboard paving run across
every core boundary with no step in brightness or density. The 60 m core +
15 m overlap scheme with export-by-core tiles correctly. This was the one thing
that could not be checked on a single chunk, and it is clean.

**`--min_opa` is the wrong knob for the white wisps.** Raising it 0.15 -> 0.45
removes 19% of the gaussians (16.4 M -> 13.3 M) and leaves the wisps exactly
where they were, while visibly thinning real foliage and grass. They are not
low-opacity floaters; they are opaque gaussians fitted to near-field foliage.
Keep 0.15.

**`--near 1.5` added and made the default for the delivery render.** gsplat's
near plane was hardcoded at 0.2 m. Gaussians a few tens of centimetres from the
camera are magnified enormously and smear across the frame; culling by centre
depth at 1.5 m removes that without touching anything the viewer can see.
Verified on a ground-dominated frame (s=300 m, the checkerboard): the paving is
pixel-for-pixel the same at 0.2 and 1.5, and the left railing is cleaner.
3.0 m is too far -- it starts eating the bottom edge of the frame, because the
camera pitches down slightly and the ground reaches closer than the 5.4 m that
a level camera at 2.33 m with a 23.3 deg half-FOV would give.

**Remaining defect, not fixed.** White wispy artefacts in tree canopy, worst
where the kart passes close under a tree. Single forward pass gives almost no
parallax on foliage, so the fit is under-constrained there. Fixing it needs
either a second pass or a foliage-aware regulariser; neither is a tonight job.

Delivery render command:

    ./splatenv/bin/python splat_fly.py --model splat_out \
        --orient smooth --min_opa 0.15 --near 1.5 --speed 15 --fps 30 \
        --out splat_fly.mp4

## Bug found in QA: the tail of the run was owned by nobody (fixed 2026-12-09)

The final view (s=1142 m) rendered as pure sky, 0% alpha coverage, while the
photograph at the same pose shows a brick building, planters and a pedestrian.
It is NOT a camera problem -- pitch is a steady -8.5 deg over the last 130 s.

Cause, in the chunk loop:

    edges = np.arange(0, total + a.chunk, a.chunk)   # 0, 60, ..., 1140, 1200

The run is 1142 m, so the final bin spans 1140..1200 and holds ONE camera.
`--min_core 10` skipped it as too small to train. But export keeps only
`c0 <= s_g < c1`, so every gaussian past s=1140 was owned by no chunk at all
and was dropped by all of them. The last ~15 m of the esplanade thinned out
and then vanished.

Fix: merge an undersized tail bin back into the previous chunk, then let that
chunk own everything to the end of the scene (`edges[-1] = np.inf`).

Retraining chunk 18 alone (38m37s) exported 2,851,559 gaussians against
2,343,403 before -- 508 k of recovered tail.

Verification, alpha coverage over 58 views sampled end to end:

    before   mean 80.5%   1 view below 40% (the last, at 0.0%)
    after    mean 82.2%   0 views below 40%

Lesson worth keeping: chunked export by ownership silently drops anything
outside the union of the cores. The union has to be closed at BOTH ends of
the scene, not just tiled in the middle. A per-view alpha-coverage sweep is
the cheap way to catch it -- a single number per view, and the hole showed up
immediately.

## Why the map is not photorealistic, measured (2026-12-09)

Against the photographs, inside pixels the splat covers and that are not
dynamic-masked:

    PSNR  19.48 dB   render mean 0.5275 / photo 0.5270   bias +0.0005
                     render std  0.2262 / photo 0.2328   ratio 0.972

Published 3DGS outdoors sits at 24-27 dB, so there is ~5 dB of headroom.

**Ruled out as causes.** Per-image exposure: brightness bias is +0.0005 with
per-view std 0.019, so an exposure term buys nothing. D-SSIM: already in the
loss at 0.2. Pose/extrinsic error: searching +/-4 px per view gains only
+0.29 dB at ~1 px, so the LIO-SAM track, the solved extrinsic and the
timestamp alignment are all essentially correct.

**The actual cause is blur.** Radially averaged power spectrum, render/photo:

    very low 1.156   low 0.724   mid 0.431   high 0.234   very high 0.195

We reproduce ~20% of the high-frequency power in the photographs. That is the
photorealism gap in one number, and it is an under-fitting signature.

`grow_grad2d=8e-4` is NOT too strict -- it is the absgrad-equivalent of stock
3DGS's 2e-4. The binding constraint is iterations: at 5000 with refine_stop at
75%, densification runs 500->3750 every 100 steps = 33 densification events,
against stock 3DGS's 145.

## run1 is unusable as-is: measured misregistration (2026-12-09)

Two traverses exist and only run2 is used:

    run1  1808 poses  23.1 min  1019.2 m  north -> south   UNUSED
    run2  1985 poses  33.9 min  1142.2 m  south -> north   the map

Adding run1 is the single biggest quality lever available, because the
high-frequency deficit traces to a single forward pass with almost no
parallax, and a reverse traverse sees every surface from the opposite side.

But the two LIO-SAM solutions do not share a frame. Geometric, full
resolution, lighting-independent -- nearest-neighbour distance from run1_M5
(full) to hudson_run2_clean3, no alignment:

    y=-60   median 0.918 m      y=-300  median 1.015 m
    y=-600  median 0.664 m      y=-900  median 1.517 m

    run2's own point spacing (the floor): 0.0129 m

So run1 sits 0.7-1.5 m away, 50-120x the cloud's own resolution. Merging as-is
would ghost every surface.

Also measured and ruled out: a single rigid transform (global ICP gives
4.28 m / 2.44 deg and buys only 8.40 -> 9.41 dB); accumulated drift as the sole
story (photometric error is flat along the corridor, 10.9 dB at the origin and
10.8 dB a km away); SH extrapolation to the opposite hemisphere (forcing
degree 0 changes the score by 0.00 dB).

CAUTION on method: scoring run1 views against a run2-trained model cannot
reach 18.5 dB even with perfect poses -- run1 was shot at 07:57 and run2 at
11:37, so sun angle and shadows differ, and surfels fitted from one side do
not render correctly from the other. Use the GEOMETRIC number above to judge
registration, not PSNR.

Two earlier conclusions in this session were wrong and are retracted:
local per-chunk ICP "leaving 0.13 m" was measuring the 0.16 m point spacing of
the downsampled view clouds, not alignment; and the single-pass parallax limit
is not a hard ceiling, since run1 exists.

**The fix** is scan-to-map relocalization: register each of run1's 1808 LiDAR
scans against the run2 map, which is already clean and dense. That puts run1
poses in run2's frame and absorbs arbitrary drift, because every scan anchors
to the reference map instead of to its own odometry chain. The trainer's
existing per-camera se(3) refinement then absorbs the residual centimetres.

## run1 registration: five attempts, all failed (2026-12-09)

Goal: put run1's cameras in run2's frame accurately enough to train one splat from
both. run1 is internally consistent -- its own cloud projects into its own photos
exactly -- so only the frame relationship is wrong. Measured separation between the
two clouds: 0.66-1.52 m everywhere, against run2's own 0.0129 m point spacing.

| # | approach | outcome |
|---|---|---|
| 1 | plain piecewise ICP | "corrections" of 10-58 m, inlier RMSE a healthy 0.067 m |
| 2 | point-to-plane + anisotropic Tikhonov prior, global-ICP seed, constant-velocity prediction | ran away to 23 m; independent check 98.8 -> 111.0 cm |
| 3 | identity seed, prior anchored to identity, directional weighting on \|n.e_path\|, 2.5 m cap | **97.1 -> 456.8 cm, 15 of 17 windows worse.** VERDICT FAIL |
| 4 | SIFT match run1 photos to run2 photos, PnP on LiDAR depth | 130-290 matches but NOT ONE 3D point in front of the run1 camera |
| 5 | SIFT match run1 photos to a render of run2's coloured cloud at run1's pose | 318-581 matches, 5-10 RANSAC inliers |

**Why 1-3 fail.** A 1 km straight esplanade is rank deficient along its own axis:
ground and railings are invariant under translation down the path, so a slid
solution fits as well as the right one. The information matrix reaches a condition
number of 1.4e10 and every regulariser was swamped in that direction. Critically
the solver's OWN residual cannot see this -- inlier RMSE stayed at 4-5 cm while the
alignment degraded 5x. Only an independent, all-points, unfiltered
nearest-neighbour check (verify_reloc.py) exposes it. Trust nothing else.

**Why 4 fails.** run1 goes north->south and run2 south->north, so at the same place
the two cameras face OPPOSITE directions and share almost no field of view. The
matches are repetitive structure -- paving joints, railing uprights -- matching
anywhere.

**Why 5 fails.** A sparse point projection is speckled and, being midday, far
brighter than run1's 07:57 photographs. SIFT needs coherent gradients; heavier
dilation did not close the modality gap.

**Not yet tried:** a learned cross-modal matcher (LoFTR / LightGlue), which is
designed for exactly this; mutual-information alignment; or a joint pose-graph over
both sequences. Matching against a SPLAT render rather than a point projection
looks attractive but is unlikely to help -- the gaussians are one-sided surfels
fitted to run2's viewing direction and render incorrectly from the opposite side,
which is the same reason run1 views score 8-12 dB on the run2 model.

**Decision for R6:** per the user's instruction ("try run1 anyway at whatever
accuracy I reach"), train with the UNCORRECTED run1 poses, which are already within
0.66-1.52 m, and rely on the trainer's per-camera se(3) refinement with a raised
learning rate to absorb what it can. Expect ghosting; measure it rather than
assume it. The alternative -- shipping a correction field that an independent check
says makes things 5x worse -- is strictly worse than doing nothing.

### Attempt 6: brute-force correlation of landmark maps -- also failed

Reasoning: attempts 1-3 all failed because they were GRADIENT DESCENT on a
degenerate corridor. So do no descent at all -- reduce each cloud to sparse
vertical landmarks and cross-correlate exhaustively over the plausible shift
range, which is globally optimal inside the search box by construction.

Three sub-iterations, each fixing a real defect found by measurement:
  a) correlated run1's RAW map against run2's CLEANED cloud: 7,375 vs 746
     columns. Populations incomparable, surface flat. Fixed by using both raw maps.
  b) with matched raw maps the peak rose to 0.59-0.80 but the surface stayed flat
     (ratio ~1.0) and the optimum pinned at the search boundary. Cause: 7,000-
     14,000 "columns" per 80 m window is vegetation TEXTURE, and dense random
     points cross-correlate into a broad maximum. The per-cell footprint test was
     inert -- a 0.25 m cell always passes a 0.5 m test -- so it was detecting tall
     CELLS, not tall OBJECTS.
  c) clustered adjacent tall cells and kept only components of <=4 cells. This
     gives the right regime, 11-85 post-like landmarks per window with comparable
     counts between runs. But the correlation peak then fell to 0.07-0.22: with
     so few landmarks and only partial overlap between the two runs' detections,
     there is not enough signal to localise.

Worth keeping: the method DECLINES rather than inventing a shift when the
correlation surface is flat. Every earlier attempt produced a confident, wrong
answer; this one reports that the data cannot determine the shift, which is the
honest outcome.

### The remaining idea: let the renderer do the registration

Attempts 4 and 5 failed on correspondence, but they established the point that
still stands: PHOTOMETRIC error is not degenerate along-track. Slide a camera a
metre down the path and the picture visibly changes, which is exactly the
constraint ICP cannot get from a plane.

splat_train.py already optimises a per-camera se(3) delta against photometric
loss. So rather than registering clouds beforehand, give run1's cameras a much
larger pose learning rate and a POSE-ONLY PREWARM: freeze the gaussians, let only
the run1 camera poses move against the run2-initialised model, then unfreeze and
train jointly. The renderer becomes the registration engine, on the one signal
that is not rank deficient here.

Risk: run1 poses start ~1 m off, and one-sided surfels render poorly from the
reverse direction, so the prewarm may converge slowly or not at all. It is
measurable -- log each run1 camera's pose delta per iteration and watch whether
they converge and whether held-out run1 views improve. That is the R6 design.
