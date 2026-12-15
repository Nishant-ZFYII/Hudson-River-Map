#!/usr/bin/env python3
"""Build figure_catalog.json: a plain-language entry for every distinct figure
filename produced by the campaign.

Descriptions are derived from the code that writes each figure:
    splat_figs.py      per-run figures   (training_figs / telemetry_figs / quality_figs)
    splat_compare.py   runs/_compare and runs/_compare_ablations
    ablation_figs.py   runs/_ablation_effects

Filenames carry a running index prefix (001_, 002_, ...) assigned in the order
the figures happened to be drawn for that run, so the SAME figure appears under
several prefixes across runs. The catalog therefore keys on the full filename
but derives meaning from the stem.

    ./splatenv/bin/python build_figure_catalog.py
"""
import json, os, subprocess, sys

RUNS = '/home/asas_labs/hudson/runs'
OUT = '/home/asas_labs/hudson/present/figure_catalog.json'

PREAMBLE = {
    "what_this_is": (
        "These figures come from a Gaussian-splatting reconstruction of the Hudson "
        "River Park esplanade in Manhattan, built from a LiDAR + camera walk. A run "
        "trains a cloud of translucent 3D gaussians to reproduce the photographs; the "
        "figures measure how well it does that, what the gaussians look like, and what "
        "the training cost."
    ),
    "band_coherence": (
        "The campaign's primary quality metric is BAND COHERENCE. Render and photograph "
        "are both band-pass filtered with a difference of gaussians, into four feature "
        "sizes: b1 = 1-2 px (finest detail), b2 = 2-4 px, b3 = 4-8 px, b4 = 8-16 px "
        "(coarsest). For each band the metric is\n"
        "    coh = rho^2 * var(render_band) / var(photo_band)\n"
        "where rho is the Pearson correlation between the two band images over the "
        "evaluated pixels. coh is the share of the photograph's detail at that scale "
        "that the render reproduces IN THE RIGHT PLACE. 0 means nothing matches, 1 means "
        "a full, correctly-placed match. It is reported alongside its two factors: rho "
        "(band_rho: is the detail in the right place?) and the raw power ratio "
        "(band_pow: is there as much detail?)."
    ),
    "why_not_psnr_or_power": (
        "PSNR is near-blind to sharpness at this scale -- a blurred render and a "
        "needle-streaked render can score the same. And a raw power ratio near 1.0 is "
        "NOT evidence of real texture, because streak artifacts carry high-frequency "
        "power too. That is the whole reason coherence exists: uncorrelated artifact "
        "energy drives rho towards zero and so cannot inflate coh. Whenever you see "
        "band_pow or a spectrum ratio, read it together with band_rho."
    ),
    "needles": (
        "A NEEDLE is a degenerate gaussian: its longest axis is more than 50 times its "
        "shortest (anisotropy > 50:1). Needles look like thin streaks or spikes in a "
        "render, especially from viewpoints the camera never visited; they are how the "
        "optimiser cheats a sharpness loss. 'Needle fraction' is the percentage of all "
        "gaussians past that 50:1 bound. The campaign drove it from 6.84% down to 2.17%. "
        "Anisotropy is also reported as a 100:1 fraction, as percentiles, and as a "
        "log10 histogram (so x = 0 is 1:1 round, x = 2 is 100:1, x = 4 is 10000:1)."
    ),
    "retention": (
        "RETENTION = coh(held-out views) / coh(training views), per band. It says how "
        "much of the detail the model fitted actually survives on a camera position it "
        "never saw. The final run R5 retained b1 11.0%, b2 39.2%, b3 71.5%, b4 87.3%: "
        "coarse structure generalises, the finest detail is largely memorised. Any "
        "figure comparing a 'train' series with a 'holdout' series is showing this gap."
    ),
    "probe_sets": (
        "During training, quality is probed on up to four view sets, which appear as "
        "separate series in the probe_* figures. 'train' = training views scored with "
        "the support mask, refined poses and fitted exposure. 'trainpm' = the same "
        "training views scored under the HELD-OUT conventions (plain mask, raw poses, no "
        "exposure fit) -- this is the only series a held-out curve may fairly be "
        "differenced against. 'holdout' = interleaved unseen views roughly 0.5 m from two "
        "training views, which measures INTERPOLATION. 'block' = views inside a "
        "deliberately removed 2/5/10 m hole, which measures EXTRAPOLATION and is always "
        "the hardest. Do not average holdout and block: their mix changes per chunk."
    ),
    "r1_r4_split_caveat": (
        "IMPORTANT. Runs R1-R4 were launched without the --split flag, so they trained "
        "on the very views their 'held-out' evaluation then scored. Every generalisation "
        "number from R1-R4 -- any held-out curve, gap, or retention figure in those runs, "
        "and any cross-run comparison that includes them -- is invalid and will look far "
        "too good. Their training-view numbers are fine. R5_full15k is the only run with "
        "a valid held-out measurement."
    ),
    "chunks": (
        "Big runs are trained in spatial chunks along the walk (R5: 19 chunks over "
        "1142 m). Per-chunk figures show one series or bar per chunk. A single-chunk run "
        "and a 19-chunk run are NOT comparable on anything that depends on the "
        "background, because the full model fills distance from neighbouring chunks while "
        "the single-chunk model renders sky."
    ),
    "filename_convention": (
        "The leading number in a filename (001_, 027_, ...) is only the order in which "
        "that figure was drawn for that particular run. Because figures are skipped when "
        "their input is missing, the same figure gets different numbers in different "
        "runs: 011_band_coh.png, 037_band_coh.png and 047_band_coh.png are the same plot "
        "of different runs. Match on the part after the number."
    ),
    "where_they_live": (
        "runs/<RUN>/figs/ = per-run figures from splat_figs.py. runs/_compare/ and "
        "runs/_compare_ablations/ = cross-run bar charts and overlays from "
        "splat_compare.py. runs/_ablation_effects/ = paired per-lever effect figures from "
        "ablation_figs.py. Every figure also exists as a .pdf beside the .png."
    ),
    "final_numbers": (
        "R5_full15k, held out on 285 unseen views against 2281 training views: PSNR "
        "18.35, SSIM 0.252, LPIPS 0.523, 56,368,764 gaussians in 19 chunks over 1142 m, "
        "67 h 03 m of training, needle fraction 2.17%."
    ),
}

# --------------------------------------------------------------------------
# Per-run figures: splat_figs.py
# --------------------------------------------------------------------------
TRAIN_SRC = "runs/<RUN>/train.jsonl, records of kind 'iter' written from inside the training loop"
DIST_SRC = ("runs/<RUN>/train.jsonl, records of kind 'dist' -- a periodic sweep over every "
            "gaussian's scales and opacity (splat_metrics.py Log.distributions)")
VIEWS_SRC = ("runs/<RUN>/views.jsonl, one record per evaluated view from splat_eval.py "
             "(field 's' is arc length along the walk in metres)")
GPU_SRC = ("runs/<RUN>/gpu.jsonl, 1 Hz nvidia-smi samples; each sample also records which "
           "PIDs held the card")
PROBE_SRC = ("runs/<RUN>/train.jsonl, records of kind probe_train / probe_trainpm / "
             "probe_holdout / probe_block, written every --probe_every iterations")

LOSS_READ = (
    "Log y-axis, one line per chunk. A healthy curve falls fast for a few hundred "
    "iterations then flattens into a noisy floor; the noise is per-view variance, not "
    "instability. Steps or a sudden rise mark densification or an opacity reset, not a "
    "bug. Chunks sitting at visibly different floors means those stretches of the walk "
    "are harder, not that training failed."
)

PERRUN = {
    # ---- optimisation ----------------------------------------------------
    "loss_l1": dict(
        title="L1 photometric loss vs iteration",
        group="optimisation",
        plots="x = training iteration; y = L1 loss (mean absolute pixel error, log scale); one line per chunk.",
        source=TRAIN_SRC + ", field 'l1'",
        read_as=LOSS_READ + " L1 is the plain pixel-difference term.",
    ),
    "loss_dssim": dict(
        title="D-SSIM structural loss vs iteration",
        group="optimisation",
        plots="x = training iteration; y = D-SSIM loss, 1 - SSIM over the patch (log scale); one line per chunk.",
        source=TRAIN_SRC + ", field 'dssim'",
        read_as=LOSS_READ + " D-SSIM is the structural term, and it is the one that "
                "rewards sharpness -- so it is also the term a needle can satisfy "
                "dishonestly. Falling D-SSIM is good news only if the needle fraction "
                "is not climbing at the same time.",
    ),
    "loss_depth": dict(
        title="LiDAR depth loss vs iteration",
        group="optimisation",
        plots="x = training iteration; y = depth-supervision loss against the LiDAR range image (log scale); one line per chunk.",
        source=TRAIN_SRC + ", field 'depth'",
        read_as=LOSS_READ + " This is the only term that holds the gaussians at the "
                "right distance rather than merely in the right place on screen; it is "
                "what keeps the model from becoming a painted billboard.",
        caveat="Weighted by --depth_w, which was left at 0.08 for the whole campaign; "
               "see 014_depth_curve.png, which shows 0.08 was mis-set.",
    ),
    "loss_total": dict(
        title="Total training loss vs iteration",
        group="optimisation",
        plots="x = training iteration; y = the weighted sum actually being minimised (log scale); one line per chunk.",
        source=TRAIN_SRC + ", field 'total'",
        read_as=LOSS_READ + " This is the quantity the optimiser sees. It is useful for "
                "spotting divergence and comparing budgets, but it is not a quality "
                "measure -- a lower total loss does not mean a better-looking render, "
                "and definitely does not mean better generalisation.",
    ),
    "loss_components": dict(
        title="All loss components on one axis (first chunk)",
        group="optimisation",
        plots="x = training iteration; y = loss value (log scale); four lines -- L1, D-SSIM, depth, total -- for the first chunk only.",
        source=TRAIN_SRC + ", fields l1 / dssim / depth / total, filtered to the lowest chunk index",
        read_as="Read this to see which term dominates the total and when that changes. "
                "The vertical gaps between lines are the effective weighting. If one "
                "component sits orders of magnitude below the others it is contributing "
                "nothing and its weight is mis-set. Only the first chunk is drawn, so "
                "this is a sample of training behaviour, not a whole-run summary.",
    ),
    "gradient_norms": dict(
        title="Gradient norms by parameter group",
        group="optimisation",
        plots="x = training iteration; y = L2 norm of the gradient (log scale); one line per optimised parameter group -- means, scales, quats, opacities, spherical-harmonic coefficients, camera poses.",
        source=TRAIN_SRC + ", records of kind 'grad' (fields gnorm_*)",
        read_as="This is a health check, not a result. Every group should stay within a "
                "few orders of magnitude of the others and should not trend to zero or "
                "blow up. A group pinned near zero is frozen and is not learning; a "
                "spiking group is the one to suspect when training destabilises. Jumps "
                "at densification steps are expected, because the parameter count changes.",
    ),
    "throughput": dict(
        title="Training throughput",
        group="telemetry",
        plots="x = training iteration; y = iterations per second, from a 50-sample finite difference of the wall clock; one line per chunk.",
        source=TRAIN_SRC + ", fields 'it' and 'wall'",
        read_as="Throughput falls as the model grows, because every added gaussian costs "
                "render time -- so a downward slope here is the price of densification, "
                "not a problem. Flat-topped plateaus followed by cliffs usually mark "
                "chunk boundaries or densification steps. Sudden dips with no size change "
                "mean the GPU was shared or thermally throttled; check the gpu_* figures.",
    ),

    # ---- densification ---------------------------------------------------
    "n_gaussians": dict(
        title="Model size vs iteration",
        group="densification",
        plots="x = training iteration; y = number of gaussians in millions; one line per chunk.",
        source=TRAIN_SRC + ", field 'n_gs'",
        read_as="A staircase: each step up is a densification pass that duplicated or "
                "split gaussians, each step down is a prune. What you want is growth that "
                "flattens before training ends -- that means the model stopped needing "
                "more primitives. A curve still climbing steeply at the last iteration "
                "means capacity, not iterations, was the binding limit.",
    ),
    "densification_events": dict(
        title="Densification events",
        group="densification",
        plots="x = training iteration; y = gaussians added or removed at that event. Bars above zero stack duplicated (blue) on split (orange); bars below zero are pruned (pink).",
        source=TRAIN_SRC + ", records of kind 'refine_grow' (n_dupli, n_split) and 'refine_prune' (n_prune)",
        read_as="Duplication clones a gaussian that is under-covering its area; splitting "
                "cuts one that is too large; pruning deletes ones that went transparent. "
                "Healthy training shows all three active, with growth tapering off and "
                "pruning keeping pace late. Growth that never tapers, or pruning that "
                "never fires, both mean the thresholds are wrong.",
    ),
    "densification_cumulative": dict(
        title="Cumulative densification",
        group="densification",
        plots="x = training iteration; y = running total of gaussians duplicated, split and pruned since the start (three lines).",
        source=TRAIN_SRC + ", cumulative sums of the same 'refine_grow' / 'refine_prune' records",
        read_as="The same events as the event figure, integrated, which makes the balance "
                "easy to read: the vertical gap between total created and total pruned is "
                "the net model growth. If the pruned line is far below the created lines "
                "the model is hoarding primitives it does not use, which costs memory and "
                "render time for nothing.",
    ),
    "gaussians_per_chunk": dict(
        title="Exported vs trained gaussians per chunk",
        group="densification",
        plots="x = chunk index; y = gaussians in millions. Coloured bar = exported (inside that chunk's core arc-length window); grey stacked on top = trained but outside the core.",
        source=TRAIN_SRC + ", records of kind 'chunk_end' (n_exported, n_total)",
        read_as="Chunks overlap on purpose, so each one trains gaussians that its "
                "neighbour will export; only the core is kept to avoid double-counting. "
                "Read the coloured bars as the real model, and the grey as overlap "
                "overhead. A chunk whose grey fraction is much larger than its "
                "neighbours' wasted compute on geometry someone else shipped.",
    ),

    # ---- geometry / gaussian shape --------------------------------------
    "dist_opacity_pct": dict(
        title="Opacity percentiles over training",
        group="geometry",
        plots="x = training iteration; y = opacity (0-1); eight lines, the p1 / p5 / p25 / p50 / p75 / p95 / p99 / p99.9 percentiles across all gaussians, coloured dark-to-light.",
        source=DIST_SRC + ", field 'opacity_pct'",
        read_as="This shows the whole population's transparency at once, not an average. "
                "A healthy model separates: most gaussians become solid while a tail stays "
                "faint. The low percentiles dropping towards zero is the pruning candidate "
                "pool filling up; sharp vertical drops across all percentiles are opacity "
                "resets. A median stuck low means the model is building haze instead of "
                "surfaces.",
    ),
    "dist_scale_max_pct": dict(
        title="Largest-axis percentiles over training",
        group="geometry",
        plots="x = training iteration; y = length of each gaussian's longest axis in metres (log scale); eight percentile lines p1 to p99.9.",
        source=DIST_SRC + ", field 'scale_max_pct'",
        read_as="Read this as the physical size distribution of the primitives. The bulk "
                "should shrink over training as splitting replaces big blobs with small "
                "ones. The p99.9 line is the one to watch: a handful of metre-scale "
                "gaussians can smear a whole frame, and if that line is not coming down, "
                "splitting is not reaching them.",
    ),
    "dist_aniso_pct": dict(
        title="Anisotropy percentiles over training",
        group="geometry",
        plots="x = training iteration; y = anisotropy, longest axis divided by shortest (log scale); eight percentile lines p1 to p99.9. A value of 1 is a sphere.",
        source=DIST_SRC + ", field 'aniso_pct'",
        read_as="THIS IS THE NEEDLE FIGURE in percentile form, and the clearest single "
                "view of why needles appear. The median usually sits around a few to one, "
                "which is fine -- real surfaces are flat, so disc-like gaussians are "
                "correct. The p99 and p99.9 lines are the problem: if they climb past "
                "50:1 and keep going, the optimiser is manufacturing streaks to satisfy "
                "the sharpness term. A rising top percentile with a flat median means the "
                "needles are a small, extreme subpopulation -- which is exactly what makes "
                "them easy to miss in any averaged metric and very visible in a render.",
    ),
    "artifact_populations": dict(
        title="Artifact populations over training",
        group="geometry",
        plots="x = training iteration; y = percent of all gaussians; four lines -- aspect > 50:1, aspect > 100:1, opacity < 0.3, opacity > 0.7.",
        source=DIST_SRC + ", fields frac_needle_50 / frac_needle_100 / frac_faint_0p3 / frac_solid_0p7",
        read_as="The headline needle plot: the 'aspect > 50:1' line IS the needle "
                "fraction, and the campaign's goal was to push its final value down "
                "(6.84% to 2.17% over the campaign). Needles typically appear in a burst "
                "right after densification begins and then either get pruned away or "
                "entrench. 'Opacity < 0.3' is the faint population -- prune fodder, and "
                "the source of haze if it is never cleared; 'opacity > 0.7' is the solid "
                "surface population and should grow. Falling needle and faint lines with "
                "a rising solid line is what a good run looks like.",
    ),
    "heat_aniso_hist": dict(
        title="Anisotropy distribution over training (heatmap)",
        group="geometry",
        plots="x = training iteration; y = log10 anisotropy from 0 to 4 (0 = 1:1 sphere, 1.7 = 50:1, 2 = 100:1, 4 = 10000:1); colour = fraction of gaussians in that bin, on a log colour scale.",
        source=DIST_SRC + ", field 'aniso_hist' (60 bins), row-normalised to sum to 1",
        read_as="The full shape of the needle problem rather than a few percentiles. A "
                "good run keeps a bright band low down and leaves the region above "
                "y = 1.7 nearly black. A bright plume creeping up the right-hand side is "
                "needles being created late in training and not pruned. Because the "
                "colour scale is logarithmic, faint colour above 1.7 still means millions "
                "of needles in a 56 M-gaussian model -- do not read 'dark' as 'none'.",
    ),
    "heat_opacity_hist": dict(
        title="Opacity distribution over training (heatmap)",
        group="geometry",
        plots="x = training iteration; y = opacity 0 to 1; colour = fraction of gaussians in that bin, log colour scale.",
        source=DIST_SRC + ", field 'opacity_hist' (50 bins), row-normalised",
        read_as="You want to watch the distribution become bimodal: mass piling up near 1 "
                "(real surfaces) and near 0 (about to be pruned), with the middle "
                "emptying out. Vertical discontinuities are opacity resets, which "
                "deliberately dump everything back towards the middle. Mass that stays "
                "smeared across the middle is semi-transparent fog, which reads as haze "
                "in renders and inflates coverage without adding structure.",
    ),
    "heat_scale_max_hist": dict(
        title="Gaussian size distribution over training (heatmap)",
        group="geometry",
        plots="x = training iteration; y = log10 of the longest axis in metres, from -4 (0.1 mm) to 0 (1 m); colour = fraction of gaussians, log colour scale.",
        source=DIST_SRC + ", field 'scale_max_hist' (60 bins), row-normalised",
        read_as="The bright band should drift downwards as splitting refines big "
                "primitives into small ones, and should settle around the scale at which "
                "a pixel projects onto the surface at typical camera distance. Mass "
                "pinned at the top edge means splitting is not keeping up; mass crushed "
                "against the bottom edge means the model is spending primitives on "
                "sub-pixel detail that no view can resolve.",
    ),
    "final_aniso_hist": dict(
        title="Final anisotropy distribution",
        group="geometry",
        plots="x = log10 anisotropy, 0 to 4 (0 = sphere, 1.7 = the 50:1 needle bound); y = fraction of gaussians (log scale); bar histogram of the finished model.",
        source="runs/<RUN>/summary.json, gaussian_stats.aniso_hist",
        read_as="The shipped model's needle census. Everything right of x = 1.7 is a "
                "needle by the campaign's definition. Good looks like a single hump below "
                "1 with a steep cliff after it; bad is a long shelf running out to the "
                "right. The y-axis is logarithmic, so a bar that looks negligible can "
                "still be a million primitives -- use the needle-fraction bar charts for "
                "the actual number.",
    ),
    "final_opacity_hist": dict(
        title="Final opacity distribution",
        group="geometry",
        plots="x = opacity 0 to 1; y = fraction of gaussians (log scale); bar histogram of the finished model.",
        source="runs/<RUN>/summary.json, gaussian_stats.opacity_hist",
        read_as="A finished model should be mostly solid: a tall spike near 1, a small "
                "residue near 0, and little in between. A fat middle is semi-transparent "
                "fill that makes the render look hazy and washed out. Note that the "
                "export step drops gaussians below an opacity cut-off, so the very "
                "leftmost bins may already have been trimmed.",
    ),
    "final_scale_max_hist": dict(
        title="Final gaussian size distribution",
        group="geometry",
        plots="x = log10 of the longest axis in metres, -4 to 0; y = fraction of gaussians (log scale); bar histogram of the finished model.",
        source="runs/<RUN>/summary.json, gaussian_stats.scale_max_hist",
        read_as="Tells you what physical scale the model actually represents. A "
                "concentrated hump means a consistent level of detail; a long right tail "
                "means a few large gaussians are still covering ground, and those are the "
                "ones that smear when the camera moves off the training path. Values are "
                "clamped into the -4..0 window, so bars at the edges are pile-ups, not "
                "true peaks.",
    ),
    "opacity_reset_effect": dict(
        title="Effect of opacity reset on the faint population",
        group="geometry",
        plots="x = training iteration; y = percent of gaussians with opacity below 0.3; vertical dashed lines mark each opacity-reset step.",
        source=DIST_SRC + ", field 'frac_faint_0p3', with records of kind 'opacity_reset'",
        read_as="Opacity reset deliberately pushes every gaussian back towards "
                "transparency so that the next prune can clear out the ones that never "
                "earned their place. Read the jump at each dashed line as the intervention "
                "and the decay afterwards as recovery. If the faint fraction does not come "
                "back down between resets, the resets are destroying useful geometry "
                "rather than cleaning up; if the line barely moves, the reset is doing "
                "nothing and is pure wasted compute.",
    ),
    "support_per_chunk": dict(
        title="Support-mask coverage per chunk",
        group="geometry",
        plots="x = chunk index; y = percent of image pixels that are supervised (inside the support mask).",
        source=TRAIN_SRC + ", records of kind 'chunk_start', field 'support'",
        read_as="The support mask is the set of pixels backed by LiDAR geometry -- the "
                "rest is sky, water, pedestrians and anything out of range, and no loss is "
                "applied there. This bar chart tells you how much of each chunk was "
                "actually trainable. Low-support chunks are open-water and open-sky "
                "stretches; their quality numbers rest on fewer pixels and are "
                "correspondingly noisier, and the unsupervised region is exactly where "
                "haze and bloom can grow unpunished.",
    ),
    "views_seeds_per_chunk": dict(
        title="Views and seed gaussians per chunk",
        group="geometry",
        plots="x = chunk index; left y (blue bars) = number of training views in that chunk; right y (orange line with markers) = seed gaussians in millions, i.e. the LiDAR points the chunk started from.",
        source=TRAIN_SRC + ", records of kind 'chunk_start', fields 'n_views' and 'n_seeds'",
        read_as="This is the input budget per chunk, and it explains most of the "
                "chunk-to-chunk variation in every other figure. A chunk with few views "
                "but many seeds is under-observed geometry -- prime territory for needles, "
                "because there are not enough viewpoints to contradict a streak. Few seeds "
                "with many views means the LiDAR was sparse there and the model had to "
                "invent structure. Dual axes are used here, so compare each series against "
                "its own scale, never against the other.",
    ),

    # ---- generalisation --------------------------------------------------
    "probe_psnr": dict(
        title="Probe PSNR vs iteration",
        group="generalisation",
        plots="x = training iteration; y = PSNR in dB on the probe views; up to four series -- train, trainpm, holdout, block -- with one faint line per chunk behind the leading one.",
        source=PROBE_SRC + ", field 'psnr'",
        read_as="These are the only figures that answer 'did 15,000 iterations actually "
                "need 15,000?'. A held-out curve that has gone flat says more iterations "
                "buy nothing; one still rising says the budget was the limit. The vertical "
                "distance between a training series and a held-out series is the "
                "over-fitting signal. 'block' sits lowest by construction -- it is "
                "extrapolation into a removed hole, not interpolation.",
        caveat="The 'train' series is scored with the support mask, refined poses and "
               "fitted exposure, while 'holdout' is not, so the gap between THOSE two "
               "measures scoring conventions as well as generalisation. Compare 'trainpm' "
               "against 'holdout' instead. In R1-R4 the holdout series is meaningless "
               "anyway: those runs trained on the views they then scored.",
    ),
    "probe_b1_coh": dict(
        title="Probe band coherence, 1-2 px detail, vs iteration",
        group="generalisation",
        plots="x = training iteration; y = coherent power ratio in the 1-2 px band (0-1); series for train / trainpm / holdout / block, faint lines per chunk.",
        source=PROBE_SRC + ", field 'b1_coh' (computed in-loop as rho^2 * var ratio on a difference of gaussians at sigma 1 and 2 px)",
        read_as="The finest detail band, and the one that separates genuine "
                "reconstruction from memorisation. Expect the training series to climb "
                "steadily and the held-out series to climb much less and plateau early: "
                "in R5 only 11% of the fitted b1 coherence survived to unseen views. If "
                "the training curve keeps rising while the held-out curve is flat, further "
                "training is buying memorisation, and often needles with it.",
        caveat="Probe sets are only --probe_n views each (8 by default), so these curves "
               "are noisy; the full views.jsonl evaluation is the authoritative number. "
               "R1-R4 held-out series are invalid (no --split).",
    ),
    "probe_b2_coh": dict(
        title="Probe band coherence, 2-4 px detail, vs iteration",
        group="generalisation",
        plots="x = training iteration; y = coherent power ratio in the 2-4 px band (0-1); series for train / trainpm / holdout / block, faint lines per chunk.",
        source=PROBE_SRC + ", field 'b2_coh'",
        read_as="b2 is the campaign's working metric -- fine enough to care about "
                "sharpness, coarse enough to generalise (39.2% retention in R5), which is "
                "why the ablation and pareto figures are all keyed on it. Read the "
                "held-out series as the real result and the training series as the "
                "ceiling that fitting could reach. The two converging is good; diverging "
                "is over-fitting.",
        caveat="Small probe sets make these curves noisy; R1-R4 held-out series are "
               "invalid (no --split).",
    ),
    "probe_coverage": dict(
        title="Probe alpha coverage vs iteration",
        group="generalisation",
        plots="x = training iteration; y = mean alpha coverage, the fraction of the probe frame the model actually renders something into (0-1); series for train / trainpm / holdout / block.",
        source=PROBE_SRC + ", field 'coverage'",
        read_as="Coverage is how much of the frame is modelled at all, as opposed to left "
                "empty. It should rise early as the model fills in and then settle. "
                "Higher is not automatically better: coverage can be bought with "
                "semi-transparent fog, so read it next to the opacity figures and the "
                "quality metrics. Coverage climbing while coherence is flat means haze.",
    ),
    "probe_generalisation_gap": dict(
        title="Generalisation gap vs iteration",
        group="generalisation",
        plots="x = training iteration; y = training-view PSNR minus held-out PSNR, in dB, one faint line per chunk, with a zero reference line.",
        source=PROBE_SRC + ", probe_trainpm (falling back to probe_train) minus probe_holdout, matched on iteration within each chunk",
        read_as="A single number for over-fitting: zero means the model does as well on "
                "views it never saw as on the ones it trained on, and a growing positive "
                "value means increasingly that it has memorised rather than reconstructed. "
                "The shape matters more than the level -- a gap that opens steadily "
                "through training tells you where to stop. A gap that is flat from early "
                "on is a constant offset, usually a scoring-convention difference rather "
                "than real over-fitting.",
        caveat="The code prefers the 'trainpm' series precisely because differencing raw "
               "'train' against 'holdout' measures mask, pose and exposure conventions as "
               "well as generalisation, and that bias grows with training. If a run has "
               "no trainpm records the figure silently falls back to 'train' and is then "
               "an overestimate. In R1-R4 the whole figure is void: those runs trained on "
               "their own holdout views, so the gap is near zero for the wrong reason.",
    ),
    "alpha_outside_support": dict(
        title="Haze and bloom outside the supervised pixels",
        group="quality",
        plots="x = training iteration; y = mean alpha rendered OUTSIDE the support mask (0-1), i.e. in sky, water and other unsupervised regions.",
        source=PROBE_SRC + ", field 'alpha_outside_support'",
        read_as="Every masked metric throws away exactly these pixels, so this is the only "
                "figure that catches the model spraying translucent material into the sky. "
                "Flat and low is what you want. A rising line means bloom is accumulating "
                "where nothing penalises it, which is invisible to PSNR, SSIM, LPIPS and "
                "band coherence alike but very visible in a flythrough -- this is the "
                "figure that justified the --outside supervision experiments (S0/S1/S2).",
        caveat="A filtering quirk in splat_figs.py means only the 'holdout' series is "
               "ever drawn, despite the legend being built for trainpm/holdout/block: the "
               "records are pre-filtered to kinds probe_train and probe_holdout, so the "
               "trainpm and block series are always empty. Read the single plotted line "
               "as held-out probe views.",
    ),

    # ---- telemetry -------------------------------------------------------
    "gpu_power": dict(
        title="GPU power draw",
        group="telemetry",
        plots="x = hours since the run started; y = instantaneous board power in watts. Red shaded spans mark stretches where another process shared the card.",
        source=GPU_SRC + ", field power.draw",
        read_as="Power is a device-wide counter, so inside a red span it is the sum over "
                "every job on the card and cannot be attributed to this run -- that is "
                "what the shading is for, and the title states the exclusive fraction. A "
                "run at a flat ceiling is power-capped; sawtooth or periodic dips are "
                "data loading or evaluation pauses, not training. Compare the plateau "
                "height against the throttling figure before concluding anything about "
                "efficiency.",
    ),
    "gpu_util": dict(
        title="GPU utilisation",
        group="telemetry",
        plots="x = hours since start; y = GPU utilisation percent. Red spans = GPU shared with another process.",
        source=GPU_SRC + ", field utilization.gpu",
        read_as="Utilisation only says a kernel was resident, not that it was doing useful "
                "work, so read it as a floor on busy-ness. Sustained values near 100% mean "
                "the pipeline is GPU-bound; regular dips to low values mean the GPU is "
                "waiting on the CPU or on disk, and that is recoverable throughput. Inside "
                "a red span the number includes the other job.",
    ),
    "gpu_memory": dict(
        title="GPU memory in use",
        group="telemetry",
        plots="x = hours since start; y = device memory used in GiB. Red spans = GPU shared.",
        source=GPU_SRC + ", field memory.used",
        read_as="This is the whole device's memory, including any other process, so it is "
                "the figure to check against an out-of-memory failure -- and this campaign "
                "had several (see the R5 OOM run directories). A staircase upward tracks "
                "densification; a sudden drop is a chunk boundary releasing the previous "
                "chunk. For this run's own allocation rather than the device total, use "
                "the torch_memory figure instead.",
    ),
    "gpu_temp": dict(
        title="GPU temperature",
        group="telemetry",
        plots="x = hours since start; y = core temperature in degrees Celsius. Red spans = GPU shared.",
        source=GPU_SRC + ", field temperature.gpu",
        read_as="Mostly a safety trace. The thing to look for is a plateau that coincides "
                "with the SM clock dropping in the clock figure and with a thermal reason "
                "going active in the throttling figure -- together those three say the run "
                "was heat-limited, which costs wall time and shows up as a sag in "
                "throughput. A steady temperature well below the plateau means cooling was "
                "not the constraint.",
    ),
    "gpu_clock": dict(
        title="GPU SM clock",
        group="telemetry",
        plots="x = hours since start; y = streaming-multiprocessor clock in MHz. Red spans = GPU shared.",
        source=GPU_SRC + ", field clocks.sm",
        read_as="Flat at the boost ceiling is healthy. Step-downs are the card throttling, "
                "and the throttling figure says why -- power cap, thermal, or a hardware "
                "brake. Clock drops are the mechanism behind most unexplained dips in the "
                "throughput figure, so read the two together before blaming the code.",
    ),
    "gpu_energy": dict(
        title="Cumulative GPU energy",
        group="telemetry",
        plots="x = hours since start; y = cumulative energy in watt-hours. Grey line = device total including any other job; blue line = energy accumulated only while this run had the card to itself. The title states the exclusive fraction and, when the card was shared, an extrapolated run estimate.",
        source=GPU_SRC + ", trapezoidal integration of power.draw over the measured sample spacing, with restart gaps (seq discontinuity or dt > 10 s) excluded rather than bridged",
        read_as="This is the cost axis for every pareto figure. Use the blue line, not the "
                "grey one: the grey total includes other people's jobs. When the card was "
                "ever shared, the only defensible per-run number is the exclusive integral "
                "scaled up to the full elapsed time, which is the estimate printed in the "
                "title. Gaps are deliberately not bridged, so a long flat stretch means "
                "the telemetry daemon was down, not that the GPU was idle.",
    ),
    "gpu_power_hist": dict(
        title="GPU power distribution",
        group="telemetry",
        plots="x = board power in watts; y = number of 1 Hz samples in that bin; 60-bin histogram over the whole run.",
        source=GPU_SRC + ", field power.draw",
        read_as="The shape tells you what regime the run lived in. One tight peak means a "
                "steady workload; a second peak at low power is idle or stalled time, and "
                "its area is how much of the run was wasted. A hard wall at the top with "
                "mass piled against it is a power cap, which caps throughput too.",
        caveat="All samples are included, shared-GPU periods as well, so a contaminated "
               "run's histogram mixes in another job's draw.",
    ),
    "gpu_throttle": dict(
        title="GPU throttling reasons",
        group="telemetry",
        plots="x = throttle reason (software power cap, hardware thermal slowdown, software thermal slowdown, hardware power brake); y = percent of telemetry samples where that reason was active.",
        source=GPU_SRC + ", fields clocks_event_reasons.*",
        read_as="A diagnosis, not a result: it says why the clock figure has step-downs. A "
                "high software power cap percentage means the run was limited by the power "
                "budget and a higher cap would finish sooner; thermal reasons mean cooling "
                "was the limit; a hardware power brake is a serious electrical event and "
                "should be near zero. All bars near zero means the run was compute-bound, "
                "and the timing figures can be taken at face value.",
    ),
    "torch_memory": dict(
        title="PyTorch CUDA memory",
        group="telemetry",
        plots="x = training iteration; y = GiB; three lines -- allocated (live tensors), reserved (held by the caching allocator), and peak allocated (dashed).",
        source=TRAIN_SRC + ", records of kind 'mem' (alloc_mib, reserved_mib, max_alloc_mib)",
        read_as="Unlike the device-wide gpu_memory figure, this is this process's own "
                "accounting. The gap between reserved and allocated is allocator "
                "fragmentation: large and growing means an out-of-memory failure can "
                "happen while plenty of memory is technically free. The peak line is the "
                "number to size a future run against -- not the allocated line.",
    ),
    "time_per_chunk": dict(
        title="Training time per chunk",
        group="telemetry",
        plots="x = chunk index; y = wall-clock minutes spent training that chunk.",
        source=TRAIN_SRC + ", records of kind 'chunk_end', field 'dur'",
        read_as="With a fixed iteration budget per chunk, the differences here are almost "
                "entirely model size and view count -- so this figure plus "
                "views_seeds_per_chunk explains most of the run's wall clock. An outlier "
                "chunk usually means it grew far more gaussians than its neighbours, or "
                "shared the GPU; cross-check against the densification and telemetry "
                "figures before reading anything else into it.",
    ),

    # ---- quality ---------------------------------------------------------
    "perview_psnr": dict(
        title="PSNR along the walk",
        group="quality",
        plots="x = arc length along the esplanade in metres; y = PSNR in dB per evaluated view; thin line is per-view, thick line is a 21-view moving average.",
        source=VIEWS_SRC + ", field 'psnr' (computed inside the evaluation mask only)",
        read_as="Use this to find WHERE the model is weak rather than how good it is "
                "overall -- the smoothed line locates stretches of the walk that are "
                "genuinely hard (open water, glass facades, crowds) and the raw line shows "
                "how much view-to-view variance sits under any single headline number. "
                "Be careful: PSNR here is near-blind to sharpness, so a high-PSNR stretch "
                "can be a blurred one. Confirm against the band_coh figure before "
                "concluding a region is well reconstructed.",
    ),
    "perview_ssim": dict(
        title="SSIM along the walk",
        group="quality",
        plots="x = arc length in metres; y = SSIM over the masked bounding box per view; thin raw line plus a 21-view moving average.",
        source=VIEWS_SRC + ", field 'ssim'",
        read_as="SSIM rewards matching local structure and contrast rather than exact "
                "pixel values, so it drops where the render is blurred even when PSNR "
                "holds up. Compare its shape against the PSNR trace: the places the two "
                "disagree are the informative ones. Absolute values are low across this "
                "campaign (R5 held-out 0.252) because the scene is a highly textured "
                "outdoor environment, so read the profile, not the number.",
    ),
    "perview_lpips": dict(
        title="LPIPS along the walk",
        group="quality",
        plots="x = arc length in metres; y = LPIPS perceptual distance per view, LOWER IS BETTER; thin raw line plus a 21-view moving average.",
        source=VIEWS_SRC + ", field 'lpips' (learned perceptual distance on the masked crop)",
        read_as="LPIPS is the metric that most closely tracks 'does this look right to a "
                "person', so it is the best per-view proxy for the viewing experience. "
                "Remember the axis is inverted in meaning: peaks are bad stretches. LPIPS "
                "does penalise needle streaks, which is why it is used as the cost axis "
                "opposite coherence in the ablation trade-off figures.",
    ),
    "perview_coverage_own": dict(
        title="Alpha coverage along the walk",
        group="quality",
        plots="x = arc length in metres; y = fraction of the frame the model rendered something into (0-1); thin raw line plus a 21-view moving average.",
        source=VIEWS_SRC + ", field 'coverage_own' -- in splat_eval.py this is the mean of "
               "(render alpha > alpha_thresh) AND (dynamic-object mask > 127) over the whole "
               "frame, so pedestrians and traffic masked out of the loss also lower it; it is "
               "not pure alpha coverage",
        read_as="This is how much of each frame the model attempted at all, and it is "
                "context for every other per-view metric -- a view scored on 20% of its "
                "pixels is not comparable to one scored on 80%. Dips are where the model "
                "has no geometry: open water, sky, and the far end of long sightlines. "
                "Higher is not better by itself, because translucent haze also raises "
                "coverage; see psnr_vs_coverage.",
    ),
    "perview_mae": dict(
        title="Mean absolute error along the walk",
        group="quality",
        plots="x = arc length in metres; y = mean absolute pixel error in 0-1 intensity units per view; thin raw line plus a 21-view moving average.",
        source=VIEWS_SRC + ", field 'mae'",
        read_as="A linear-scale companion to PSNR, which is just a log transform of the "
                "squared version. MAE is less dominated by a few badly wrong pixels, so "
                "where MAE is fine but PSNR is poor the errors are concentrated in a small "
                "region -- a single blown-out window, a moving pedestrian -- rather than "
                "spread over the frame. Like PSNR it says nothing about sharpness.",
    ),
    "hist_psnr": dict(
        title="PSNR distribution across views",
        group="quality",
        plots="x = PSNR in dB; y = number of views in that bin; 40-bin histogram with a dashed line at the median, labelled.",
        source=VIEWS_SRC + ", field 'psnr'",
        read_as="Shows the spread the headline mean hides. A single narrow peak means the "
                "model performs consistently along the walk; a long left tail means a "
                "minority of views are badly broken and will dominate any flythrough. "
                "Compare the median in the label against the mean quoted elsewhere -- a "
                "large difference means the mean is being dragged by that tail.",
    ),
    "hist_ssim": dict(
        title="SSIM distribution across views",
        group="quality",
        plots="x = SSIM; y = number of views; 40-bin histogram with the median marked.",
        source=VIEWS_SRC + ", field 'ssim'",
        read_as="Read the spread, not the centre. Bimodality here usually separates "
                "close-range built surfaces from open water and sky stretches, and if you "
                "see it the single-number SSIM for the run is describing two different "
                "populations at once.",
    ),
    "hist_lpips": dict(
        title="LPIPS distribution across views",
        group="quality",
        plots="x = LPIPS (lower is better); y = number of views; 40-bin histogram with the median marked.",
        source=VIEWS_SRC + ", field 'lpips'",
        read_as="The right tail is the set of views a viewer would call broken, and its "
                "area is a fair estimate of how often a flythrough will look wrong. "
                "Because lower is better, improvement between runs shows up as the whole "
                "histogram sliding LEFT -- check which direction before declaring a "
                "winner.",
    ),
    "hist_coverage_own": dict(
        title="Alpha coverage distribution across views",
        group="quality",
        plots="x = fraction of the frame modelled; y = number of views; 40-bin histogram with the median marked.",
        source=VIEWS_SRC + ", field 'coverage_own'",
        read_as="Tells you how many views were scored on very little of their frame. Views "
                "in the lowest bins contribute noisy numbers to every other metric; the "
                "evaluator already drops anything under 20,000 valid pixels outright "
                "(those records are marked skipped and excluded here).",
    ),
    "hist_mae": dict(
        title="Mean absolute error distribution across views",
        group="quality",
        plots="x = mean absolute pixel error in 0-1 units; y = number of views; 40-bin histogram with the median marked.",
        source=VIEWS_SRC + ", field 'mae'",
        read_as="The linear-error twin of the PSNR histogram, and easier to reason about "
                "physically: an MAE of 0.05 means the average pixel is 5% of full scale "
                "away from the photograph. Use it to sanity-check the PSNR histogram's "
                "shape, since the two are monotone transforms of related quantities and "
                "should disagree only where error is concentrated.",
    ),
    "band_coh": dict(
        title="Band coherence by spatial frequency, along the walk",
        group="quality",
        plots="x = arc length along the esplanade in metres; y = coherent power ratio, rho^2 * var(render)/var(photo), dimensionless, 0 to about 1; four lines, one per band -- veryhigh (1-2 px), high (2-4 px), mid (4-8 px), low (8-16 px).",
        source=VIEWS_SRC + ", fields b1_veryhigh_coh / b2_high_coh / b3_mid_coh / b4_low_coh",
        read_as="THE primary quality figure. Each line is the share of the photograph's "
                "detail at that feature size that the render puts in the right place, so "
                "higher is better and the lines should order themselves with the coarse "
                "band on top and the finest at the bottom -- coarse structure generalises, "
                "fine detail does not. The gap between the top and bottom lines is the "
                "reconstruction's effective resolution limit. Unlike a raw power ratio "
                "this cannot be inflated by needles: artifact energy is uncorrelated with "
                "the photograph, which drives rho and hence coh towards zero.",
        caveat="For R1-R4 these are training views in disguise (no --split), so the values "
               "are far too high; only R5_full15k's are a valid held-out measurement.",
    ),
    "band_rho": dict(
        title="Band correlation rho by spatial frequency, along the walk",
        group="quality",
        plots="x = arc length in metres; y = Pearson correlation between the band-passed render and the band-passed photograph, -1 to 1; four lines, one per band.",
        source=VIEWS_SRC + ", fields b1_veryhigh_rho / b2_high_rho / b3_mid_rho / b4_low_rho",
        read_as="This is the 'is the detail in the RIGHT PLACE' half of coherence, with "
                "the 'is there enough of it' half divided out. Read it next to band_pow: "
                "high rho with low power means the render is correct but too soft, while "
                "low rho with high power means it is manufacturing detail that does not "
                "belong -- the needle signature. Values near zero in the finest band mean "
                "that band is essentially noise, whatever its power says.",
    ),
    "band_pow": dict(
        title="Raw power ratio by spatial frequency, along the walk",
        group="quality",
        plots="x = arc length in metres; y = var(render band) / var(photo band), dimensionless; 1.0 would mean the render has exactly as much energy at that scale as the photograph; four lines, one per band.",
        source=VIEWS_SRC + ", fields b1_veryhigh_pow / b2_high_pow / b3_mid_pow / b4_low_pow",
        read_as="This is the diagnostic half of coherence and it is the figure most likely "
                "to mislead: higher is NOT better here. A ratio near or above 1 can mean "
                "the render reproduces the photograph's texture, or it can mean needles "
                "and noise are contributing energy of their own -- the number alone cannot "
                "tell those apart. Use it only to interpret band_coh: coh = rho^2 x pow, "
                "so when coh is low this figure says whether the cause is missing detail "
                "(pow below 1) or misplaced detail (pow fine, rho low).",
        caveat="Values above 1.0 should be read as a warning sign, not an achievement.",
    ),
    "psnr_vs_coverage": dict(
        title="Quality against how much of the frame is modelled",
        group="quality",
        plots="Scatter, one dot per evaluated view: x = alpha coverage in percent, y = PSNR in dB.",
        source=VIEWS_SRC + ", fields 'coverage_own' and 'psnr'",
        read_as="A confound check. If the cloud slopes strongly upward, the run's headline "
                "PSNR is partly just a statement about how much of each frame was "
                "modelled, and comparing it against a run with different coverage is "
                "unfair. A flat cloud means quality and coverage are independent and the "
                "headline number is safe to quote. Clusters at low coverage are "
                "open-water and sky-heavy views.",
    ),
    "spectrum": dict(
        title="Radially averaged power spectrum, render vs photograph",
        group="quality",
        plots="Log-log. x = radial frequency index divided by the number of radial bins, so 0 is the whole image and 1 is the far corner of the Fourier plane; the per-pixel Nyquist limit sits at about 0.71 (= 1/sqrt(2)), not at 1. y = radially averaged power; two lines, photograph (orange) and render (blue).",
        source="runs/<RUN>/summary.json, spectrum_render and spectrum_photo -- the mean radial spectrum of the luminance over all evaluated views",
        read_as="Natural images fall off as a near-straight line on these axes, and the "
                "photograph line is the target shape. Where the render line drops below "
                "it, detail at that scale is missing; where it runs above, the render has "
                "energy the scene does not. The frequency at which the two separate is the "
                "model's practical resolution. This figure says nothing about whether the "
                "energy is in the right PLACE -- for that, use band_coh.",
    ),
    "spectrum_ratio": dict(
        title="Spectral power ratio",
        group="quality",
        plots="Semi-log x. x = normalised spatial frequency; y = render power divided by photograph power, y-axis clipped to 0-1.6, with a dashed reference line at 1.0.",
        source="runs/<RUN>/summary.json, spectrum_render / spectrum_photo",
        read_as="The two spectra divided, so parity with the photograph is the dashed line "
                "and the curve usually sags below it towards high frequency -- that sag is "
                "the sharpness deficit. The trap: driving this curve up to 1.0 is NOT the "
                "goal, because needles and noise raise it just as readily as real texture, "
                "and a curve sitting above 1 at high frequency is evidence of artifacts. "
                "Judge sharpness from band_coh and use this only to see at which scale the "
                "deficit lives.",
        caveat="The y-axis is clipped at 1.6, so excursions above that are off-scale rather "
               "than absent.",
    ),
}

# --------------------------------------------------------------------------
# Cross-run comparison figures: splat_compare.py
# (runs/_compare and runs/_compare_ablations)
# --------------------------------------------------------------------------
CMP_SRC = "runs/<RUN>/summary.json for each run in the comparison (means over evaluated views)"
CMP_CAVEAT = ("Cross-run fairness: a model holding one 60 m chunk and one holding all 19 "
              "are not comparable on anything that depends on the background, because the "
              "full model fills distance from neighbouring chunks while the single-chunk "
              "model renders sky. Any comparison including R1-R4 also inherits their "
              "missing --split flag, so their numbers are training-view numbers wearing a "
              "held-out label.")

def _bar(metric, label, better, extra_read, src_key=None, caveat=CMP_CAVEAT):
    return dict(
        title=f"{label} by run",
        group="comparison",
        plots=f"x = run name (one bar per run, value printed above each bar); y = {label}, averaged over that run's evaluated views.",
        source=CMP_SRC + f", field '{src_key or metric}' (mean)",
        read_as=extra_read + (f" {better}" if better else ""),
        caveat=caveat,
    )

COMPARE = {
    "bar_psnr": _bar("psnr", "PSNR (dB)", "Higher is better, as the title states.",
        "The headline pixel-accuracy comparison. Treat differences under a few tenths of "
        "a dB as noise: between-view variance in this scene is far larger than most of "
        "the effects the campaign was chasing, which is exactly why the ablation figures "
        "use paired per-view differences instead of bars like this one. PSNR is also "
        "near-blind to sharpness, so a run can win here by being blurrier."),
    "bar_ssim": _bar("ssim", "SSIM", "Higher is better.",
        "Structural agreement per run. The y-axis is auto-zoomed to the range of the bars, "
        "so a dramatic-looking difference may be a third of a percent -- read the printed "
        "values, not the bar heights."),
    "bar_lpips": _bar("lpips", "LPIPS", "LOWER is better, as the title states.",
        "The perceptual comparison, and the one closest to how a viewer would rank these "
        "runs. The shortest bar wins. The y-axis is auto-zoomed to the data range, so "
        "check the printed numbers before believing the visual gap."),
    "bar_mae": _bar("mae", "mean absolute error", "LOWER is better.",
        "Linear-scale pixel error per run, a cross-check on the PSNR bars. If the two "
        "disagree about an ordering, the errors differ in concentration: MAE treats a "
        "thousand small errors like PSNR does not."),
    "bar_coverage_own": _bar("coverage_own", "alpha coverage", "",
        "How much of the frame each run modelled on average. This is context, not a "
        "score -- neither direction is good in itself, since coverage can be bought with "
        "translucent haze. Its real use is fairness: if two runs differ a lot here, their "
        "other bars are not measuring the same thing."),
    "bands_coh": dict(
        title="Band coherence by band and run",
        group="comparison",
        plots="x = spatial band, grouped at 1-2 px, 2-4 px, 4-8 px, 8-16 px; y = coherent power ratio (rho^2 x var ratio); one coloured bar per run within each group.",
        source=CMP_SRC + ", fields b1_veryhigh_coh / b2_high_coh / b3_mid_coh / b4_low_coh",
        read_as="The fairest cross-run quality figure, because it separates WHERE a change "
                "helped from how much. Higher is better in every group. A run that wins "
                "only in the coarse bands got smoother, not better; a run that gains in "
                "the fine bands without losing elsewhere genuinely reconstructed more "
                "detail. Expect every run's bars to descend from the coarse group to the "
                "fine group -- that ordering is the retention story.",
        caveat=CMP_CAVEAT,
    ),
    "bands_rho": dict(
        title="Band correlation rho by band and run",
        group="comparison",
        plots="x = spatial band (1-2, 2-4, 4-8, 8-16 px); y = Pearson correlation between band-passed render and photograph; one bar per run per group.",
        source=CMP_SRC + ", fields b*_rho",
        read_as="Placement without amount. Read it against the bands_pow figure: a run with "
                "high rho and low power is honest but soft; one with low rho and high power "
                "is inventing detail. This is the figure that distinguishes a sharpening "
                "change that worked from one that only added texture-shaped noise.",
        caveat=CMP_CAVEAT,
    ),
    "bands_pow": dict(
        title="Raw power ratio by band and run (artifact-prone)",
        group="comparison",
        plots="x = spatial band (1-2, 2-4, 4-8, 8-16 px); y = var(render band) / var(photo band), where 1.0 is parity with the photograph; one bar per run per group.",
        source=CMP_SRC + ", fields b*_pow",
        read_as="The code's own title flags this one as FOOLED BY ARTIFACTS, and that is "
                "the point: a taller bar is not a better run. Needles add band energy that "
                "is uncorrelated with the photograph, so a run can top this chart while "
                "looking worse. Use it only to explain the bands_coh chart -- it tells you "
                "whether a coherence deficit is missing detail or misplaced detail.",
        caveat="Never rank runs on this figure. " + CMP_CAVEAT,
    ),
    "bar_gs_n_gaussians": dict(
        title="Model size by run",
        group="comparison",
        plots="x = run name; y = number of gaussians in the exported model, in millions, printed above each bar.",
        source=CMP_SRC + ", gaussian_stats.n_gaussians",
        read_as="The capacity axis. Bigger is not better: it is the cost side of every "
                "quality bar, in memory, render time and download size. Use it to tell a "
                "run that improved because of a smarter configuration from one that "
                "improved because it was simply allowed more primitives.",
        caveat=CMP_CAVEAT,
    ),
    "bar_gs_frac_needle_50": dict(
        title="Needle fraction (anisotropy over 50:1) by run",
        group="comparison",
        plots="x = run name; y = percent of all gaussians whose longest axis exceeds 50 times its shortest, printed above each bar.",
        source=CMP_SRC + ", gaussian_stats.frac_needle_50",
        read_as="THE needle headline, and the number the campaign was driven against: 6.84% "
                "at the start, 2.17% in the final R5 model. LOWER IS BETTER. Needles are "
                "thin streaks that satisfy the sharpness term without corresponding to any "
                "real surface, and they are what make a render fall apart as soon as the "
                "camera leaves the training path. Read this bar against the same run's "
                "coherence bars: a run that gained coherence while this bar rose bought the "
                "gain with artifacts, which is precisely the trade-off the "
                "005_tradeoff_needle figure plots.",
        caveat=CMP_CAVEAT,
    ),
    "bar_gs_frac_needle_100": dict(
        title="Extreme needle fraction (over 100:1) by run",
        group="comparison",
        plots="x = run name; y = percent of gaussians with anisotropy above 100:1.",
        source=CMP_SRC + ", gaussian_stats.frac_needle_100",
        read_as="The same measurement at a stricter bound, which isolates the worst "
                "offenders -- the ones most visible as spikes in a render. Lower is better. "
                "Compare its ratio to the 50:1 bar: if the two move together the whole "
                "anisotropy tail is shifting, while a 100:1 bar that stays flat while 50:1 "
                "rises means the new needles are mild.",
        caveat=CMP_CAVEAT,
    ),
    "bar_gs_frac_faint_0p3": dict(
        title="Faint-gaussian fraction (opacity below 0.3) by run",
        group="comparison",
        plots="x = run name; y = percent of gaussians with opacity under 0.3.",
        source=CMP_SRC + ", gaussian_stats.frac_faint_0p3",
        read_as="The haze population. These contribute little individually but in bulk they "
                "wash out contrast and inflate coverage, and they cost render time for "
                "almost no signal. Lower is generally better, though a run that prunes too "
                "aggressively here can lose genuine soft geometry such as foliage.",
        caveat=CMP_CAVEAT,
    ),
    "bar_gs_frac_solid_0p7": dict(
        title="Solid-gaussian fraction (opacity above 0.7) by run",
        group="comparison",
        plots="x = run name; y = percent of gaussians with opacity above 0.7.",
        source=CMP_SRC + ", gaussian_stats.frac_solid_0p7",
        read_as="The inverse view: how much of the model is committed, opaque surface. "
                "Higher usually means a cleaner, better-converged model. Read it together "
                "with the faint-fraction bar -- what you want is both ends growing at the "
                "expense of the middle, because a model full of half-transparent "
                "primitives is a model that has not decided where the surfaces are.",
        caveat=CMP_CAVEAT,
    ),
    "bar_gs_mean_opacity": dict(
        title="Mean opacity by run",
        group="comparison",
        plots="x = run name; y = mean opacity over all gaussians (0-1).",
        source=CMP_SRC + ", gaussian_stats.mean_opacity",
        read_as="A one-number summary of the opacity distribution, and the least "
                "informative of this group because it averages the faint and solid "
                "populations together. Use the faint and solid fraction bars instead "
                "unless you specifically want the aggregate.",
        caveat=CMP_CAVEAT,
    ),
    "pct_aniso_pct": dict(
        title="Anisotropy percentiles by run",
        group="comparison",
        plots="x = percentile, p1 through p99.9 as evenly spaced categories; y = anisotropy, longest over shortest axis, log scale; one marked line per run.",
        source=CMP_SRC + ", gaussian_stats.aniso_pct",
        read_as="Where the needle bar charts give one number per run, this shows the whole "
                "shape, and it is the better figure for understanding WHY one run has more "
                "needles. If two runs agree up to p95 and diverge at p99.9, the difference "
                "is a small extreme tail -- the kind that barely moves any average yet "
                "dominates what you see in a render. A run whose whole curve is shifted up "
                "has systematically flatter primitives, which is a different problem.",
        caveat="The x-axis is categorical, so the horizontal spacing between p95, p99 and "
               "p99.9 is not proportional to the population they cover. " + CMP_CAVEAT,
    ),
    "pct_scale_max_pct": dict(
        title="Largest-axis percentiles by run",
        group="comparison",
        plots="x = percentile p1 to p99.9; y = longest gaussian axis in metres, log scale; one line per run.",
        source=CMP_SRC + ", gaussian_stats.scale_max_pct",
        read_as="The physical size distribution of each run's primitives, side by side. The "
                "upper percentiles matter most: a few metre-scale gaussians smear whole "
                "frames when the camera moves. A run with a lower p99.9 is cleaner in "
                "motion even if its headline metrics are no better.",
        caveat=CMP_CAVEAT,
    ),
    "pct_opacity_pct": dict(
        title="Opacity percentiles by run",
        group="comparison",
        plots="x = percentile p1 to p99.9; y = opacity, log scale; one line per run.",
        source=CMP_SRC + ", gaussian_stats.opacity_pct",
        read_as="A steep curve means a decisive model -- most gaussians near-opaque, a "
                "small transparent tail. A shallow curve means a large half-transparent "
                "middle, which renders as fog. The log y-axis exaggerates the low "
                "percentiles, so most of the visual difference between runs here lives in "
                "the few percent of gaussians that are nearly invisible.",
        caveat=CMP_CAVEAT,
    ),
    "spectrum_ratio_overlay": dict(
        title="Spectral power ratio, all runs overlaid",
        group="comparison",
        plots="Semi-log x. x = normalised spatial frequency; y = render power over photograph power, clipped to 0-1.8, dashed reference line at 1.0; one line per run.",
        source=CMP_SRC + ", field 'spectrum_ratio'",
        read_as="Where each run's sharpness deficit sits across scales. The figure's own "
                "title says 'raw -- see coherence figures', and that warning is the point: "
                "a run whose curve sits higher is NOT necessarily sharper, because needles "
                "raise this curve exactly like real texture does. Use it to locate the "
                "frequency at which runs diverge, then settle the question with bands_coh.",
        caveat="Never rank runs on this figure. " + CMP_CAVEAT,
    ),
    "alongrun_psnr": dict(
        title="PSNR along the esplanade, all runs overlaid",
        group="comparison",
        plots="x = arc length along the walk in metres; y = PSNR in dB, smoothed with a 21-view moving average; one line per run.",
        source="runs/<RUN>/views.jsonl for each run, field 'psnr', sorted by arc length and smoothed",
        read_as="Shows whether a configuration change helped everywhere or only in certain "
                "terrain. Lines that are parallel mean a uniform gain; lines that cross "
                "mean the change traded one stretch of the walk for another, which a single "
                "mean would hide completely. Where the lines cover different arc-length "
                "windows, those runs trained different chunks and should not be compared "
                "at all.",
        caveat=CMP_CAVEAT,
    ),
    "alongrun_lpips": dict(
        title="LPIPS along the esplanade, all runs overlaid",
        group="comparison",
        plots="x = arc length in metres; y = LPIPS, lower is better, 21-view moving average; one line per run.",
        source="runs/<RUN>/views.jsonl, field 'lpips'",
        read_as="The perceptual version of the same comparison, and the one that best "
                "predicts how a flythrough will look. Lower lines win. Watch for a run that "
                "improves the mean while spiking somewhere specific -- those spikes are what "
                "a viewer will actually notice.",
        caveat=CMP_CAVEAT,
    ),
    "alongrun_ssim": dict(
        title="SSIM along the esplanade, all runs overlaid",
        group="comparison",
        plots="x = arc length in metres; y = SSIM, 21-view moving average; one line per run.",
        source="runs/<RUN>/views.jsonl, field 'ssim'",
        read_as="Structural agreement along the walk, per run. Its main use is as a "
                "cross-check on the PSNR overlay: stretches where SSIM and PSNR rank the "
                "runs differently are stretches where one run is blurrier but more "
                "pixel-accurate, which is the usual failure mode of optimising PSNR.",
        caveat=CMP_CAVEAT,
    ),
    "curve_total": dict(
        title="Total loss vs iteration, all runs overlaid",
        group="comparison",
        plots="x = training iteration; y = total loss, log scale; one line per run, first chunk only.",
        source="runs/<RUN>/train.jsonl, kind 'iter', field 'total', restricted to each run's lowest chunk index",
        read_as="Useful for spotting divergence and comparing convergence speed, not for "
                "ranking quality: runs with different loss weights are minimising different "
                "quantities, so their totals are not on a common scale. Two runs whose "
                "curves land on the same floor can still differ substantially in how the "
                "renders look.",
        caveat="Only the first chunk is plotted, so this is a sample of each run, not a "
               "whole-run summary.",
    ),
    "curve_l1": dict(
        title="L1 loss vs iteration, all runs overlaid",
        group="comparison",
        plots="x = training iteration; y = L1 photometric loss, log scale; one line per run, first chunk only.",
        source="runs/<RUN>/train.jsonl, kind 'iter', field 'l1', first chunk",
        read_as="L1 is comparable across runs in a way the total is not, because it is the "
                "same pixel-difference term whatever the weights. Read it as 'how closely "
                "does each run fit the training pixels' -- which is a fitting comparison, "
                "not a generalisation one. A run that fits best here and generalises worst "
                "is the classic over-fitting result.",
        caveat="First chunk only.",
    ),
    "curve_n_gs": dict(
        title="Model size vs iteration, all runs overlaid",
        group="comparison",
        plots="x = training iteration; y = gaussians in millions; one line per run, first chunk only.",
        source="runs/<RUN>/train.jsonl, kind 'iter', field 'n_gs', first chunk",
        read_as="How fast each configuration grew its model. Read it as the capacity "
                "explanation behind the quality bars: a run that ends far higher had more "
                "primitives to work with, so any win it shows may be capacity rather than "
                "technique. A curve that flattens before the end means that run stopped "
                "needing more primitives.",
        caveat="First chunk only.",
    ),
    "pareto_lpips_vs_hours": dict(
        title="LPIPS against GPU hours",
        group="comparison",
        plots="Scatter, one labelled point per run: x = GPU hours, y = LPIPS (lower is better, and the axis label says so).",
        source="runs/<RUN>/resource.json (field 'hours') against summary.json (field 'lpips')",
        read_as="The cost-benefit view: the desirable corner is bottom-left, cheap and "
                "perceptually close. A point far to the right with no y advantage is a "
                "configuration that bought nothing with its extra compute. Read the slope "
                "between neighbouring points as the exchange rate -- how many GPU hours one "
                "unit of LPIPS cost -- which is what a budget decision actually needs.",
        caveat=CMP_CAVEAT,
    ),
    "pareto_psnr_vs_hours": dict(
        title="PSNR against GPU hours",
        group="comparison",
        plots="Scatter, one labelled point per run: x = GPU hours, y = PSNR in dB.",
        source="runs/<RUN>/resource.json (field 'hours') against summary.json (field 'psnr')",
        read_as="Same cost axis, pixel-accuracy benefit; the desirable corner is top-left. "
                "Treat it as the weakest of the three pareto figures, because PSNR is "
                "near-blind to the sharpness difference these runs were actually chasing -- "
                "the coherence version is the one that informed decisions.",
        caveat=CMP_CAVEAT,
    ),
    "pareto_b2_high_coh_vs_hours": dict(
        title="Band-2 coherence against GPU hours",
        group="comparison",
        plots="Scatter, one labelled point per run: x = GPU hours, y = coherent power ratio in the 2-4 px band.",
        source="runs/<RUN>/resource.json (field 'hours') against summary.json (field 'b2_high_coh')",
        read_as="The pareto figure that mattered to this campaign, because b2 coherence is "
                "the metric that cannot be gamed by needles and 2-4 px is the finest scale "
                "that meaningfully generalises. Top-left wins. The flattening of the "
                "frontier is the saturation argument: past the knee, more hours stop buying "
                "real detail.",
        caveat=CMP_CAVEAT,
    ),
    "pareto_lpips_vs_energy_wh": dict(
        title="LPIPS against energy",
        group="comparison",
        plots="Scatter, one labelled point per run: x = energy in watt-hours, y = LPIPS (lower is better).",
        source="runs/<RUN>/resource.json (field 'energy_wh') against summary.json (field 'lpips')",
        read_as="The same trade-off priced in electricity rather than time, which differs "
                "whenever a run was throttled or ran at a different clock. Bottom-left "
                "wins. If a run moves relative to its neighbours between this figure and "
                "the hours version, its power profile was unusual -- check gpu_power and "
                "gpu_throttle for that run.",
        caveat="Energy comes from the telemetry integral; when the card was shared the value "
               "is an extrapolation from the exclusive stretches (see gpu_energy). "
               + CMP_CAVEAT,
    ),
    "pareto_psnr_vs_energy_wh": dict(
        title="PSNR against energy",
        group="comparison",
        plots="Scatter, one labelled point per run: x = energy in watt-hours, y = PSNR in dB.",
        source="runs/<RUN>/resource.json (field 'energy_wh') against summary.json (field 'psnr')",
        read_as="Pixel accuracy per watt-hour; top-left wins. As with the hours version, "
                "PSNR is the least sensitive of the three benefit axes here, so use it as a "
                "sanity check rather than a decision input.",
        caveat="Energy is extrapolated from exclusive stretches when the GPU was shared. "
               + CMP_CAVEAT,
    ),
    "pareto_b2_high_coh_vs_energy_wh": dict(
        title="Band-2 coherence against energy",
        group="comparison",
        plots="Scatter, one labelled point per run: x = energy in watt-hours, y = coherent power ratio in the 2-4 px band.",
        source="runs/<RUN>/resource.json (field 'energy_wh') against summary.json (field 'b2_high_coh')",
        read_as="Real, correctly-placed detail per watt-hour -- the honest efficiency "
                "figure. Top-left wins. A frontier that bends flat says extra energy is "
                "being spent on memorisation and artifacts rather than structure, which is "
                "the same conclusion the saturation figure reaches from training curves.",
        caveat="Energy is extrapolated from exclusive stretches when the GPU was shared. "
               + CMP_CAVEAT,
    ),
    "delta_vs_baseline": dict(
        title="What each configuration change bought",
        group="comparison",
        plots="Grouped bars. x = metric (PSNR, SSIM, LPIPS, coherence at 1-2 / 2-4 / 4-8 px, rho at 2-4 px); y = percent change relative to the FIRST run in the comparison, sign-corrected so positive always means better; one coloured bar per non-baseline run, with a zero line.",
        source="runs/<RUN>/summary.json for every run in the comparison, each metric expressed as a percentage of the baseline run's value",
        read_as="The single summary of a comparison set: bars above zero are improvements "
                "on the baseline, below zero are regressions, and LPIPS has already been "
                "sign-flipped so you do not have to remember its direction. Read across a "
                "run's bars rather than down a metric: a run that gains in the coarse "
                "coherence bands but loses in the fine one got smoother, which is a "
                "different outcome from one that gained everywhere.",
        caveat="Percentages are unpaired differences of means with no confidence interval, "
               "and in this scene between-view variance dwarfs most of these effects -- a "
               "small bar here may be pure noise. The paired effect figures in "
               "runs/_ablation_effects/ are the ones with error bars; prefer those. "
               + CMP_CAVEAT,
    ),
    "summary_table": dict(
        title="Run comparison table",
        group="comparison",
        plots="A table rendered as an image, one row per run, with columns: run, PSNR, SSIM, LPIPS, coherence at 2-4 px, rho at 2-4 px, gaussians in millions, needle percent (over 50:1), GPU hours, and kWh.",
        source="runs/<RUN>/summary.json and resource.json for every run; also written as JSON beside the figure in summary.json",
        read_as="The numbers behind every bar chart in the directory, in one place, so you "
                "can check a visual impression against the actual value. Columns are not "
                "all in the same direction: higher is better for PSNR, SSIM and coherence, "
                "lower for LPIPS, needle percent, hours and kWh. A dash in the cost columns "
                "means that run has no resource.json, usually because telemetry was not "
                "running.",
        caveat=CMP_CAVEAT,
    ),
}

# --------------------------------------------------------------------------
# Ablation effect figures: ablation_figs.py (runs/_ablation_effects)
# --------------------------------------------------------------------------
PAIRED_SRC = ("per-view values from runs/<ARM>/views.jsonl and runs/<CONTROL>/views.jsonl, "
              "matched on view id; the plotted quantity is the mean paired difference as a "
              "percentage of the control's mean, with a 95% confidence interval from the "
              "standard error of the differences")
PAIRED_READ = (
    "Colour is the verdict: green = a real improvement, red = a real regression, amber = "
    "indistinguishable from noise, where 'real' means the paired t statistic exceeds 2 in "
    "magnitude. Each bar is annotated with its percentage change and t value, and the "
    "error bar is the 95% confidence interval -- a bar whose interval crosses zero has not "
    "been shown to do anything. The pairing is what makes this readable: every arm is "
    "compared against its own control on the SAME views, which removes the between-view "
    "variance that drowns these effects in an ordinary bar chart."
)
ABL_CAVEAT = ("Arms are compared against their own control, which is S0_outside000 for the "
              "early levers and N3_best50 (the shipped config) for the later ones, so bars "
              "in the same figure are not all relative to the same reference. Arms that had "
              "not finished are skipped rather than estimated.")

ABLATION = {
    "effect_b2_high_coh": dict(
        title="What each lever changed: band-2 coherence",
        group="ablation",
        plots="Horizontal bars, one per ablation arm, sorted by effect size. x = paired change in 2-4 px band coherence as a percentage of the control, with 95% confidence intervals; y = the configuration lever, named in plain language.",
        source=PAIRED_SRC + " on field 'b2_high_coh'",
        read_as="The campaign's master result figure: which levers actually improved real, "
                "correctly-placed detail at the scale that generalises. " + PAIRED_READ,
        caveat=ABL_CAVEAT,
    ),
    "effect_psnr": dict(
        title="What each lever changed: PSNR",
        group="ablation",
        plots="Horizontal bars, one per arm, sorted. x = paired change in PSNR as a percentage of the control, with 95% confidence intervals; y = the lever.",
        source=PAIRED_SRC + " on field 'psnr'",
        read_as="The same analysis on pixel accuracy. " + PAIRED_READ + " Expect this figure "
                "to be flatter and greyer than the coherence version: PSNR is near-blind to "
                "the sharpness differences most of these levers were designed to change, so "
                "amber here next to green in the coherence figure is an expected result, "
                "not a contradiction.",
        caveat=ABL_CAVEAT,
    ),
    "effect_ssim": dict(
        title="What each lever changed: SSIM",
        group="ablation",
        plots="Horizontal bars, one per arm, sorted. x = paired change in SSIM as a percentage of the control, with 95% confidence intervals; y = the lever.",
        source=PAIRED_SRC + " on field 'ssim'",
        read_as="Structural agreement per lever. " + PAIRED_READ + " SSIM sits between PSNR "
                "and coherence in sensitivity, so it is mostly useful as a tie-breaker: a "
                "lever that is green here and in the coherence figure is a safe bet.",
        caveat=ABL_CAVEAT,
    ),
    "effect_lpips": dict(
        title="What each lever changed: LPIPS",
        group="ablation",
        plots="Horizontal bars, one per arm, sorted. x = paired change in LPIPS as a percentage of the control, with 95% confidence intervals; y = the lever. LPIPS is lower-is-better, and the colour coding already accounts for that.",
        source=PAIRED_SRC + " on field 'lpips'",
        read_as="The perceptual verdict on each lever, and the best single proxy for "
                "whether a change makes the renders look better to a person. " + PAIRED_READ
                + " Do not read the bar direction directly -- trust the colours, since the "
                "figure knows LPIPS is inverted.",
        caveat=ABL_CAVEAT,
    ),
    "tradeoff_needle": dict(
        title="Coherence against the artifact it can buy",
        group="ablation",
        plots="Scatter, one labelled point per ablation arm: x = needle fraction, the percent of gaussians past 50:1 anisotropy in that arm's model; y = paired change in 2-4 px band coherence as a percent of control. A horizontal line marks zero effect, and a vertical dashed line marks the shipped configuration's needle fraction.",
        source="runs/<ARM>/summary.json gaussian_stats.frac_needle_50 for x; " + PAIRED_SRC + " on 'b2_high_coh' for y",
        read_as="This is the figure that defines the campaign's central trade-off, and the "
                "one to read if you are asking why there are so many needles. A sharpness "
                "lever can raise coherence honestly, or it can raise it by growing streaks; "
                "this separates the two by plotting the gain against the artifact "
                "simultaneously. The desirable quadrant is UP AND LEFT: coherence gained, "
                "needle fraction no worse than the shipped config's dashed line. A point up "
                "and to the RIGHT bought its detail with artifacts and should not ship. "
                "Point colours carry the same green/red/amber significance coding as the "
                "effect figures, and only arms with a visible effect or under active "
                "consideration are labelled, to keep the cluster around zero legible.",
        caveat=ABL_CAVEAT,
    ),
    "tradeoff_needle_zoom": dict(
        title="Coherence against needle fraction (zoom on small effects)",
        group="ablation",
        plots="The same scatter as tradeoff_needle, restricted to arms whose coherence effect is under 5 percent in magnitude, so the cluster near zero becomes readable. x = needle fraction in percent; y = paired change in 2-4 px coherence in percent.",
        source="same as tradeoff_needle, filtered to abs(effect) <= 5%",
        read_as="Most arms do almost nothing to coherence, and in the unzoomed figure they "
                "collapse into one blob; this version spreads them out so you can see which "
                "near-zero arms nevertheless differ a lot in needle fraction. That is the "
                "practical decision: among levers that cost nothing in quality, prefer the "
                "one furthest left. Every arm is labelled here, not just the significant "
                "ones.",
        caveat="Large-effect arms are absent by construction -- this is a crop, not the "
               "whole picture. " + ABL_CAVEAT,
    ),
    "tradeoff_lpips": dict(
        title="Coherence against perceptual distance",
        group="ablation",
        plots="Scatter, one labelled point per arm: x = paired change in LPIPS as a percent of control (lower is better, so left is good); y = paired change in 2-4 px band coherence as a percent of control (higher is better, so up is good). A horizontal line marks zero coherence effect.",
        source=PAIRED_SRC + " on both 'lpips' and 'b2_high_coh'",
        read_as="Checks whether a coherence gain is something a person would actually "
                "notice, or whether it came at a perceptual cost. The desirable quadrant is "
                "UP AND LEFT -- more real detail, better perceptual match. Points up and to "
                "the right gained measured detail while looking worse, which usually means "
                "the added energy is artifact-shaped. Colours carry the significance coding; "
                "only arms with a visible effect or under consideration are labelled.",
        caveat=ABL_CAVEAT,
    ),
    "tradeoff_lpips_zoom": dict(
        title="Coherence against perceptual distance (zoom on small effects)",
        group="ablation",
        plots="The same scatter as tradeoff_lpips, restricted to arms whose coherence effect is under 5 percent in magnitude, with every arm labelled.",
        source="same as tradeoff_lpips, filtered to abs(effect) <= 5%",
        read_as="The near-zero cluster spread out so the small movers can be told apart. "
                "Among arms that barely change coherence, this shows which ones still "
                "improve or hurt how the render looks -- a cheap perceptual win with no "
                "measured coherence change is still a win worth shipping.",
        caveat="A crop: large-effect arms are excluded. " + ABL_CAVEAT,
    ),
    "bands_by_config": dict(
        title="Where the gain sits: coherence by frequency band",
        group="ablation",
        plots="x = spatial frequency band as feature size (1-2 px, 2-4 px, 4-8 px, 8-16 px); y = coherence, rho^2 x var(render)/var(photo); one marked line per configuration -- baseline S0, masked D-SSIM, antialiasing, and the shipped N3 -- each labelled at its right-hand end.",
        source="runs/<RUN>/summary.json for S0_outside000, M1_ssimmasked, A1_antialiased and N3_best50, fields b1_veryhigh_coh through b4_low_coh",
        read_as="Answers 'at what scale did the campaign's changes actually help'. Every "
                "line rises left to right, because coarse structure is reproduced far better "
                "than fine detail -- that slope IS the retention story. The useful reading is "
                "the vertical gap between the shipped line and the baseline at each band: a "
                "change that lifts only the right-hand side made the model smoother and "
                "more faithful at large scales, while a lift at the left-hand side is a real "
                "fine-detail gain, which is much harder to get.",
        caveat="Only four hand-picked configurations are shown, chosen to tell the story; "
               "this is not every arm.",
    ),
    "paired_per_view": dict(
        title="Every held-out view, paired against its control",
        group="ablation",
        plots="Strip plot. x = configuration change (six selected arms); y = the per-view change in 2-4 px band coherence against that arm's control, with one jittered dot per matched view and a black horizontal bar at the mean. Each column is annotated with its t statistic.",
        source="per-view 'b2_high_coh' from runs/<ARM>/views.jsonl minus runs/<CONTROL>/views.jsonl, matched on view id",
        read_as="This is the figure that justifies believing the small numbers elsewhere. "
                "The cloud of dots is wide -- individual views disagree enormously -- yet the "
                "mean can still be reliably non-zero, because pairing compares each view "
                "against itself under the other configuration and cancels the between-view "
                "variance. Read the t annotation, not the apparent spread: a t of 4 with a "
                "visually scattered cloud is a real effect, while a tight cloud centred on "
                "zero is not. Dot colour follows the same green/red/amber significance "
                "coding.",
        caveat="Six arms chosen to make the point, not an exhaustive set.",
    ),
    "saturation": dict(
        title="Saturation: is compute still the limit?",
        group="ablation",
        plots="x = training iteration out to 30,000; y = held-out 2-4 px band coherence. Faint lines are raw probe measurements, bold lines are a 5-probe moving mean; one pair per configuration (bare X1 and shipped X2). Vertical dashed lines mark the 15k and 30k iteration budgets.",
        source="runs/X1_sat30k/train.jsonl and runs/X2_sat30k_win/train.jsonl, records of kind 'probe_holdout', field 'b2_coh'",
        read_as="Decides whether the final run should have been given 15,000 or 30,000 "
                "iterations. A bold curve that is still climbing at the 15k line says "
                "compute was the binding constraint; one that has gone flat says more "
                "iterations buy nothing and the limit is elsewhere -- capacity, geometry or "
                "the data itself. Judge only from the bold lines: single probes use a handful "
                "of views and are far too noisy to read individually.",
        caveat="These are dedicated 30k saturation runs, not the production runs, and the "
               "probe sets are small.",
    ),
    "spectrum_deficit": dict(
        title="Where the remaining gap is",
        group="ablation",
        plots="x = feature size in pixels, nine bands from coarse (over 640 px) down to fine (2.5-5 px); y = render energy divided by photograph energy, log scale, with a dashed parity line at 1.0; one marked line per configuration (baseline S0, shipped N3, and N3 with depth weight 0.32).",
        source="runs/<RUN>/summary.json, spectrum_render and spectrum_photo summed over each band's frequency range",
        read_as="A scale-by-scale audit of what the render is missing. The figure's own "
                "subtitle states the rule: below 1 the render lacks structure the photograph "
                "has, above 1 it has energy the photograph does not, and energy the "
                "photograph does not have is an artifact. So parity is the target in both "
                "directions -- a configuration whose curve rises above the dashed line at "
                "fine scales is not winning, it is manufacturing texture. The scale at which "
                "a curve falls away is that configuration's real resolution limit.",
        caveat="This is a raw energy ratio and says nothing about placement; it cannot "
               "distinguish correct texture from needles on its own. Pair it with "
               "bands_by_config.",
    ),
    "vs_ceiling": dict(
        title="Coherence against the warp ceiling",
        group="ablation",
        plots="x = spatial frequency band (1-2, 2-4, 4-8, 8-16 px); y = coherence with the held-out photograph. Dashed grey lines with square markers are the ceiling -- a real neighbouring photograph back-projected through the LiDAR geometry into the held-out view, at several source counts; solid coloured lines with round markers are the shipped N3 model and an N3 variant with depth weight 0.32.",
        source="present/ceiling_*.json from ceiling.py (per-band 'coh') against runs/<RUN>/summary.json band coherences",
        read_as="This is the figure that tells you what a good score even IS. Comparing "
                "coherence against 1.0 is the wrong yardstick, because no reconstruction can "
                "match a photograph better than another photograph of the same surfaces can: "
                "the residual contains specular response, moving pedestrians, rolling "
                "auto-exposure and occlusion parallax. The dashed ceiling is that limit, "
                "measured rather than assumed. A solid line at or above the dashed line in a "
                "band means the model has extracted essentially everything the capture "
                "contains at that scale, and further effort there is wasted; the vertical "
                "distance below it is the only headroom that actually exists.",
        caveat="The ceiling depends on how many source photographs are warped in and on the "
               "LiDAR geometry's accuracy, so treat it as a strong estimate rather than a "
               "hard bound. ceiling.py stores bands without the '_coh' suffix the summaries "
               "use, which is why the two are keyed differently in the code.",
    ),
    "depth_curve": dict(
        title="The depth weight was never varied, and 0.08 was mis-set",
        group="ablation",
        plots="Three panels side by side -- PSNR, SSIM, and LPIPS (lower better). In each, x = the --depth_w LiDAR depth-loss weight on a log2 axis with measured points at 0.04, 0.08, 0.16, 0.32 and 0.64; y = that metric on held-out views. A dashed vertical line marks 0.08, the value used for the whole project.",
        source="runs/P3_depth04, N3_best50, P4_depth16, P5_depth32 and P6_depth64 summary.json, fields psnr / ssim / lpips",
        read_as="A single-parameter sweep of the one knob nobody had touched. Read where "
                "each curve's optimum sits relative to the dashed project-default line: if "
                "the best value is elsewhere, the whole campaign ran with this parameter "
                "mis-set, which is exactly the title's claim. Check all three panels agree "
                "before acting -- PSNR and LPIPS disagreeing about the optimum means the "
                "weight is trading sharpness against pixel accuracy, and LPIPS is the better "
                "guide. Note the y-axes are independent per panel and LPIPS is inverted.",
        caveat="One arm per weight, with no repeats, so there is no error estimate on these "
               "points; and the sweep was run on the shipped configuration only.",
    ),
    "supersampling": dict(
        title="Supersampling: a render-side gain that costs no training",
        group="ablation",
        plots="Two panels. Left: x = spatial frequency band (1-2, 2-4, 4-8, 8-16 px), y = coherence, one line per supersampling factor labelled by samples per pixel (1, 4, 9, 16). Right: x = samples per output pixel, which is the render cost, y = LPIPS (lower is better).",
        source="runs/_render_audit/ss/ss<N>.summary.json for N = 1..4, the same evaluator run at each supersampling factor",
        read_as="Shows how much quality is available without retraining anything, purely by "
                "rendering more samples per output pixel. The left panel says at which "
                "feature size the gain lands, the right panel says what it costs. Look for "
                "the knee: once coherence and LPIPS stop improving, further samples are pure "
                "expense. Because this is render-side, any gain here applies to every model "
                "already trained, which makes it the cheapest improvement in the campaign.",
        caveat="Measured on the render audit's held-out view set, not the full evaluation, "
               "and only on whichever model that audit used.",
    ),
}


def build():
    entries = {}
    unknown = 0

    # ---- per-run figures --------------------------------------------------
    perrun_files = sorted(set(
        subprocess.run(
            ["find", RUNS, "-path", "*/figs/*.png", "-printf", "%f\n"],
            capture_output=True, text=True, check=True).stdout.split()))

    for fn in perrun_files:
        stem = fn[:-4]
        key = stem.split('_', 1)[1] if stem[:3].isdigit() else stem
        spec = PERRUN.get(key)
        if spec is None:
            unknown += 1
            entries[fn] = {"file": fn, "title": key.replace('_', ' '),
                           "group": "unknown",
                           "plots": "UNDETERMINED",
                           "source": "UNDETERMINED",
                           "read_as": "UNDETERMINED -- generating code not located"}
            continue
        e = {"file": fn, **spec}
        entries[fn] = e

    # ---- cross-run figures ------------------------------------------------
    for d, table in (('_compare', COMPARE), ('_compare_ablations', COMPARE),
                     ('_ablation_effects', ABLATION)):
        p = os.path.join(RUNS, d)
        if not os.path.isdir(p):
            continue
        for fn in sorted(f for f in os.listdir(p) if f.endswith('.png')):
            stem = fn[:-4]
            key = stem.split('_', 1)[1] if stem[:3].isdigit() else stem
            spec = table.get(key)
            full = f'{d}/{fn}'
            if spec is None:
                unknown += 1
                entries[full] = {"file": full, "title": key.replace('_', ' '),
                                 "group": "unknown",
                                 "plots": "UNDETERMINED",
                                 "source": "UNDETERMINED",
                                 "read_as": "UNDETERMINED -- generating code not located"}
                continue
            e = {"file": full, **spec}
            if d == '_compare_ablations':
                e = dict(e)
                e['caveat'] = (e.get('caveat', '') + ' This copy lives in '
                               '_compare_ablations, comparing the single-chunk ablation '
                               'arms rather than the R1-R5 production runs.').strip()
            entries[full] = e

    # drop empty optional keys, enforce key order
    ordered = []
    for k in sorted(entries):
        e = entries[k]
        o = {kk: e[kk] for kk in ('file', 'title', 'group', 'plots', 'source', 'read_as')
             if kk in e}
        if e.get('caveat'):
            o['caveat'] = e['caveat']
        ordered.append(o)

    doc = {
        "preamble": PREAMBLE,
        "generated_by": "present/build_figure_catalog.py",
        "figures": ordered,
        "n_documented": sum(1 for e in ordered
                            if not e['read_as'].startswith('UNDETERMINED')),
        "n_unknown": unknown,
    }
    with open(OUT, 'w') as f:
        json.dump(doc, f, indent=1)
    return doc


if __name__ == '__main__':
    d = build()
    print(f'{len(d["figures"])} entries -> {OUT}')
    print(f'  documented {d["n_documented"]}  unknown {d["n_unknown"]}')
    groups = {}
    for e in d['figures']:
        groups[e['group']] = groups.get(e['group'], 0) + 1
    for g, n in sorted(groups.items(), key=lambda x: -x[1]):
        print(f'  {g:16s} {n}')
