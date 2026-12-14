#!/usr/bin/env python
"""
jsonl_to_tb.py -- convert Hudson splat run logs (train.jsonl / gpu.jsonl) into
TensorBoard event files, one event dir per run, so every run can be overlaid
and compared in a single TensorBoard instance:

    ~/hudson/present/splatenv/bin/python ~/hudson/present/jsonl_to_tb.py
    ~/hudson/present/splatenv/bin/tensorboard --logdir ~/hudson/tb

Global step
-----------
step = chunk * iters_per_chunk + it      (iters_per_chunk from chunk_start)

'it' restarts at 0 in every chunk, so the chunk offset is what makes the 19
chunks of R5_full15k lay end to end.  Note the consequence for cross-run
overlay: the single-chunk ablations all ran as chunk 2 with iters=4000, so they
land at step 8000..12000, while R5's chunk 2 (iters=30000) lands at
60000..90000.  Ablation-vs-ablation overlay is therefore exact; ablation-vs-R5
is not, and for that comparison use TensorBoard's WALL / RELATIVE time axis,
which is correct for every run because each scalar carries its true timestamp.

Histograms
----------
The *_hist lists go in as real TensorBoard histograms via add_histogram_raw.
The bin edges are not in the log, they come from the producer
(present/splat_metrics.py, distributions()):

    opacity_hist    torch.histc(opacity,          50 bins, [ 0, 1])
    aniso_hist      torch.histc(log10(aniso),     60 bins, [ 0, 4])
    scale_max_hist  torch.histc(log10(scale_max), 60 bins, [-4, 0])

so the two log-scaled ones are logged in log10 units and tagged _log10.  The
raw counts are exact; min/max come from the outermost occupied bin edges and
sum/sum_squares are reconstructed from bin centres (the per-gaussian values
themselves were never logged), which is enough for TB's rendering.  The
matching *_pct order statistics are ALSO logged as scalars (dist/<x>_p50 etc.)
because they are exact and cheap -- percentiles are
[1, 5, 25, 50, 75, 95, 99, 99.9].
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import re
import sys
import time
from collections import Counter, OrderedDict

# --------------------------------------------------------------- constants --

# percentile grid used by splat_metrics.distributions() for every *_pct list
PCT_Q = [1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0, 99.9]
PCT_LABELS = ["p01", "p05", "p25", "p50", "p75", "p95", "p99", "p999"]

# *_hist name -> (n_bins, lo, hi, tag suffix); see module docstring
HIST_SPEC = {
    "opacity_hist":    (50,  0.0, 1.0, "hist/opacity"),
    "aniso_hist":      (60,  0.0, 4.0, "hist/aniso_log10"),
    "scale_max_hist":  (60, -4.0, 0.0, "hist/scale_max_log10"),
}

# kind -> {record key: tag}.  Only these are emitted as scalars.
SCALARS = {
    "iter": {
        "l1":          "loss/l1",
        "dssim":       "loss/dssim",
        "depth":       "loss/depth",
        "total":       "loss/total",
        "l1_outside":  "loss/l1_outside",
        "n_gs":        "model/n_gaussians",
        "wall":        "time/wall_s",
    },
    "dist": {
        "n_gs":                  "model/n_gaussians",
        "mean_opacity":          "model/mean_opacity",
        "frac_needle_50":        "model/frac_needle_50",
        "frac_needle_100":       "model/frac_needle_100",
        "frac_faint_0p1":        "model/frac_faint_0p1",
        "frac_faint_0p3":        "model/frac_faint_0p3",
        "frac_solid_0p7":        "model/frac_solid_0p7",
        "frac_quat_degenerate":  "model/frac_quat_degenerate",
        "n_nonfinite_means":     "model/n_nonfinite_means",
    },
    "grad": {
        "gnorm_means":      "grad/means",
        "gnorm_scales":     "grad/scales",
        "gnorm_quats":      "grad/quats",
        "gnorm_opacities":  "grad/opacities",
        "gnorm_sh0":        "grad/sh0",
        "gnorm_shN":        "grad/shN",
    },
    # NOTE: refine_grow and refine_prune log at the SAME (chunk, it) -- prune
    # runs straight after grow (prune.n_before == grow.n_after), so writing both
    # n_after to one tag put two different values on every step and drew as a
    # zigzag.  refine/n_after is the post-prune (true end-of-refinement) count;
    # the intermediate post-densify count gets its own tag.
    "refine_grow": {
        "n_dupli":  "refine/n_dupli",
        "n_split":  "refine/n_split",
        "n_after":  "refine/n_after_grow",
    },
    "refine_prune": {
        "n_prune":  "refine/n_prune",
        "n_after":  "refine/n_after",
    },
    "mem": {
        "alloc_mib":         "mem/alloc_mib",
        "reserved_mib":      "mem/reserved_mib",
        "max_alloc_mib":     "mem/max_alloc_mib",
        "max_reserved_mib":  "mem/max_reserved_mib",
    },
    "pose_delta": {
        "r2_rot_med_deg":  "pose/r2_rot_med_deg",
        "r2_t_med":        "pose/r2_t_med",
        "r2_t_p95":        "pose/r2_t_p95",
        "r2_n":            "pose/r2_n",
    },
    "lr": {
        "lr_means":  "lr/means",
    },
    "checkpoint": {
        "bytes":    "checkpoint/bytes",
        "write_s":  "checkpoint/write_s",
    },
}

# the four probe kinds share a key set; each gets its own tag namespace
PROBE_KEYS = {
    "psnr":                   "psnr",
    "psnr_med":               "psnr_med",
    "b1_coh":                 "b1_coh",
    "b2_coh":                 "b2_coh",
    "coverage":               "coverage",
    "alpha_outside_support":  "alpha_outside_support",
    "n":                      "n",
    "probe_s":                "probe_s",
}
PROBE_KINDS = ("probe_holdout", "probe_train", "probe_trainpm", "probe_block")
for _k in PROBE_KINDS:
    SCALARS[_k] = {rk: "%s/%s" % (_k, tg) for rk, tg in PROBE_KEYS.items()}

# iter records are the only high-rate kind; everything else is never thinned
DOWNSAMPLED_KINDS = {"iter"}

# chunk_start fields promoted to hparams (strings and numbers both fine)
HPARAM_KEYS = [
    "rasterize_mode", "eps2d", "ssim_masked", "max_scale", "seed_voxel",
    "grad_steps_per_view", "iters", "n_views", "n_views_live", "n_views_held",
    "n_core_views", "n_seeds", "outside_w", "grow_scale3d", "lr_decay",
    "eval3d", "app_grid", "reset_every", "export_opa", "scene_scale",
    "epochs_per_chunk", "pose_lr_run1", "pose_prewarm", "support",
    "raw_hit", "dilated", "sky", "silhouette", "c0", "c1",
]
# final-metric tags paired with the hparams in the HPARAMS tab
HPARAM_METRICS = [
    ("probe_holdout/psnr",      "hp/holdout_psnr"),
    ("probe_holdout/psnr_med",  "hp/holdout_psnr_med"),
    ("probe_holdout/b1_coh",    "hp/holdout_b1_coh"),
    ("probe_holdout/b2_coh",    "hp/holdout_b2_coh"),
    ("probe_holdout/coverage",  "hp/holdout_coverage"),
    ("probe_train/psnr",        "hp/train_psnr"),
]

MARKER = "_tb_convert.json"

RE_KIND = re.compile(r'"kind"\s*:\s*"([A-Za-z0-9_]+)"')
RE_SESSION = re.compile(r'"session"\s*:\s*"([^"]+)"')


# ----------------------------------------------------------------- helpers --

def finite(x):
    """Return float(x) if it is a real finite number, else None."""
    if x is None or isinstance(x, bool):
        return None
    if not isinstance(x, (int, float)):
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def iter_json_lines(path, stats):
    """Yield parsed records, tolerating blank lines and a truncated final line."""
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                stats["bad_lines"] += 1
                continue
            if isinstance(rec, dict):
                yield rec


def gpu_tag(key):
    """'power.draw' -> 'gpu/power_draw'; throttle reasons get a short name."""
    if key.startswith("clocks_event_reasons."):
        return "gpu/throttle_" + key.split(".", 1)[1]
    return "gpu/" + key.replace(".", "_")


def gpu_value(key, val):
    """Numbers pass through; the 'Active'/'Not Active' reasons become 1/0."""
    if key.startswith("clocks_event_reasons."):
        if isinstance(val, str):
            return 1.0 if val.strip().lower() == "active" else 0.0
        return None
    return finite(val)


def pick_session(path, stats):
    """
    A run restarted from scratch writes two sessions into one train.jsonl with
    overlapping (chunk, it), which would draw as a zigzag.  Cheap regex scan of
    kinds per session; if more than one session produced 'iter' records, keep
    only the one that produced the most (the run that actually got somewhere).
    Returns a session id to filter on, or None for "keep everything".
    """
    per_session = Counter()
    seen = OrderedDict()
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            ms = RE_SESSION.search(line)
            if not ms:
                continue
            sid = ms.group(1)
            seen.setdefault(sid, 0)
            seen[sid] += 1
            mk = RE_KIND.search(line)
            if mk and mk.group(1) == "iter":
                per_session[sid] += 1
    stats["sessions"] = list(seen)
    if len(per_session) > 1:
        best = per_session.most_common(1)[0][0]
        stats["sessions_dropped"] = [s for s in seen if s != best]
        return best
    return None


class StepMapper:
    """step = chunk * iters_per_chunk + it, with a fallback when chunk_start is
    missing (an aborted run can log iters before any chunk_start survives)."""

    def __init__(self, fallback_iters):
        self.iters = {}            # chunk -> iters, from chunk_start
        self.last_iters = None
        self.fallback = fallback_iters
        self.used_fallback = False

    def note_chunk_start(self, rec):
        it = finite(rec.get("iters"))
        ch = rec.get("chunk")
        if it and it > 0:
            self.iters[ch] = int(it)
            self.last_iters = int(it)

    def step(self, rec):
        it = rec.get("it")
        if it is None:
            return None
        ch = rec.get("chunk")
        if ch is None:
            ch = 0
        try:
            ch = int(ch)
            it = int(it)
        except (TypeError, ValueError):
            return None
        per = self.iters.get(ch)
        if per is None:
            # no chunk_start for this chunk: reuse the run's last known size,
            # else the CLI fallback, else fold every chunk onto 'it' alone.
            per = self.last_iters if self.last_iters else self.fallback
            if per is None or per <= 0:
                per = 0
            self.used_fallback = True
        return ch * per + it


def hist_from_counts(counts, n_bins, lo, hi):
    """
    Build add_histogram_raw arguments from torch.histc output.
    bucket_limits are right edges (len == len(bucket_counts), as torch asserts).
    min/max are the outermost occupied bin edges; sum/sum_squares are rebuilt
    from bin centres since the raw samples were never logged.
    """
    counts = [finite(c) or 0.0 for c in counts[:n_bins]]
    if len(counts) < n_bins or sum(counts) <= 0:
        return None
    width = (hi - lo) / n_bins
    edges = [lo + width * (i + 1) for i in range(n_bins)]
    centres = [lo + width * (i + 0.5) for i in range(n_bins)]
    total = sum(counts)
    s = sum(c * x for c, x in zip(counts, centres))
    ss = sum(c * x * x for c, x in zip(counts, centres))
    occupied = [i for i, c in enumerate(counts) if c > 0]
    vmin = lo + width * occupied[0]
    vmax = lo + width * (occupied[-1] + 1)
    return dict(min=vmin, max=vmax, num=total, sum=s, sum_squares=ss,
                bucket_limits=edges, bucket_counts=counts)


def sanitize_hparams(raw):
    """add_hparams accepts only int/float/str/bool; drop or stringify the rest."""
    out = {}
    for k, v in raw.items():
        if v is None:
            continue
        if isinstance(v, bool):
            out[k] = v
        elif isinstance(v, (int, float)):
            if math.isfinite(float(v)):
                out[k] = float(v)
        elif isinstance(v, str):
            out[k] = v
    return out


# -------------------------------------------------------------- conversion --

def convert_run(run, runs_dir, out_dir, downsample, fallback_iters, verbose):
    """Convert one run.  Returns a dict of counters, or None if nothing to do."""
    from torch.utils.tensorboard import SummaryWriter

    rd = os.path.join(runs_dir, run)
    train_path = os.path.join(rd, "train.jsonl")
    gpu_path = os.path.join(rd, "gpu.jsonl")
    stats = {"run": run, "bad_lines": 0, "scalars": 0, "hists": 0,
             "gpu_points": 0, "iter_kept": 0, "iter_total": 0,
             "sessions": [], "sessions_dropped": [], "chunks": 0,
             "hparams": False, "gpu": False}

    if not os.path.isfile(train_path) or os.path.getsize(train_path) == 0:
        stats["skipped"] = "no train.jsonl"
        return stats

    keep_session = pick_session(train_path, stats)

    od = os.path.join(out_dir, run)
    os.makedirs(od, exist_ok=True)
    writer = SummaryWriter(log_dir=od)

    mapper = StepMapper(fallback_iters)
    anchors_t, anchors_step = [], []     # t -> global step, for gpu.jsonl
    iter_seen = Counter()                # per-chunk counter for downsampling
    pending_iter = {}                    # chunk -> last iter rec (always kept)
    first_chunk_start = None
    chunk_indices = set()
    last_metrics = {}                    # tag -> last value, for hparams
    run_start = None
    run_end = None

    def emit(tag, value, step, wall):
        v = finite(value)
        if v is None or step is None:
            return
        writer.add_scalar(tag, v, global_step=step, walltime=wall)
        stats["scalars"] += 1
        last_metrics[tag] = v

    def flush_iter(rec):
        """Write one 'iter' record's scalars."""
        step = mapper.step(rec)
        wall = finite(rec.get("t"))
        for key, tag in SCALARS["iter"].items():
            emit(tag, rec.get(key), step, wall)
        stats["iter_kept"] += 1

    for rec in iter_json_lines(train_path, stats):
        if keep_session and rec.get("session") != keep_session:
            continue
        kind = rec.get("kind")
        wall = finite(rec.get("t"))

        if kind == "run_start":
            run_start = rec
            continue
        if kind == "run_end":
            run_end = rec
            continue

        if kind == "chunk_start":
            mapper.note_chunk_start(rec)
            if first_chunk_start is None:
                first_chunk_start = rec
            ch = rec.get("chunk")
            if ch is not None:
                chunk_indices.add(ch)
                base = mapper.step({"chunk": ch, "it": 0})
                emit("chunk/index", ch, base, wall)
                for k in ("n_views", "n_views_live", "n_views_held", "n_seeds",
                          "support", "raw_hit", "dilated", "sky"):
                    emit("chunk/" + k, rec.get(k), base, wall)
            continue

        if kind == "chunk_end":
            ch = rec.get("chunk")
            per = mapper.iters.get(ch, mapper.last_iters or 0)
            # last step INSIDE the chunk, not the first step of the next one:
            # ch*per+per collides with chunk ch+1's chunk_start, which made
            # chunk/index saw-tooth at every boundary.
            step = max(int(ch) * per + per - 1, 0) if ch is not None else None
            if ch is not None:
                # the last iter record of a chunk is always kept, even if the
                # downsample stride would have dropped it
                pr = pending_iter.pop(ch, None)
                if pr is not None:
                    flush_iter(pr)
                emit("chunk/index", ch, step, wall)
            emit("chunk/dur_s", rec.get("dur"), step, wall)
            emit("chunk/n_total", rec.get("n_total"), step, wall)
            emit("chunk/n_exported", rec.get("n_exported"), step, wall)
            emit("chunk/n_resets", rec.get("n_resets"), step, wall)
            continue

        if kind == "iter":
            stats["iter_total"] += 1
            ch = rec.get("chunk")
            n = iter_seen[ch]
            iter_seen[ch] += 1
            step = mapper.step(rec)
            if step is not None and (len(anchors_t) == 0 or
                                     stats["iter_total"] % 500 == 0) and wall:
                if not anchors_t or wall >= anchors_t[-1]:
                    anchors_t.append(wall)
                    anchors_step.append(step)
            if downsample > 1 and n % downsample:
                pending_iter[ch] = rec
                continue
            pending_iter.pop(ch, None)
            flush_iter(rec)
            continue

        if kind == "dist":
            step = mapper.step(rec)
            for key, tag in SCALARS["dist"].items():
                emit(tag, rec.get(key), step, wall)
            # exact order statistics, as scalars
            for key in ("opacity_pct", "scale_min_pct", "scale_max_pct",
                        "aniso_pct", "quat_norm_pct"):
                vals = rec.get(key)
                if not isinstance(vals, list):
                    continue
                base = "dist/" + key[:-4]
                for lab, v in zip(PCT_LABELS, vals):
                    emit("%s_%s" % (base, lab), v, step, wall)
            # real histograms
            for key, (nb, lo, hi, tag) in HIST_SPEC.items():
                vals = rec.get(key)
                if not isinstance(vals, list):
                    continue
                h = hist_from_counts(vals, nb, lo, hi)
                if h is None or step is None:
                    continue
                try:
                    writer.add_histogram_raw(tag=tag, global_step=step,
                                             walltime=wall, **h)
                    stats["hists"] += 1
                except Exception as exc:           # never lose a run to one hist
                    if verbose:
                        print("    hist %s @%s failed: %s" % (tag, step, exc))
            continue

        table = SCALARS.get(kind)
        if table:
            step = mapper.step(rec)
            for key, tag in table.items():
                emit(tag, rec.get(key), step, wall)
            continue
        # phase_start / phase_end / anything unknown: nothing numeric worth a tag

    stats["chunks"] = len(chunk_indices)

    # --------------------------------------------------------------- gpu --
    if os.path.isfile(gpu_path) and os.path.getsize(gpu_path) > 0:
        stats["gpu"] = True
        n_gpu = 0
        for rec in iter_json_lines(gpu_path, stats):
            if rec.get("kind") != "gpu":
                continue          # telemetry_start header, etc.
            n = n_gpu
            n_gpu += 1
            if downsample > 1 and n % downsample:
                continue
            wall = finite(rec.get("t"))
            step = None
            if anchors_t and wall is not None:
                # Linearly interpolate between the two bracketing anchors.
                # Snapping to the nearest anchor instead collapsed ~12k gpu
                # samples onto ~1.1k steps (anchors are only every 500 iters),
                # piling up to 15 samples on one step and costing ~10x of the
                # time resolution of every gpu/* curve.
                i = bisect.bisect_left(anchors_t, wall)
                if i <= 0:
                    step = anchors_step[0]
                elif i >= len(anchors_t):
                    step = anchors_step[-1]
                else:
                    t0, t1 = anchors_t[i - 1], anchors_t[i]
                    s0, s1 = anchors_step[i - 1], anchors_step[i]
                    span = t1 - t0
                    frac = ((wall - t0) / span) if span > 0 else 0.0
                    step = s0 + (s1 - s0) * frac
                step = int(round(step))
            if step is None:
                step = finite(rec.get("seq"))
                step = int(step) if step is not None else n
            for key, val in rec.items():
                if key in ("kind", "seq", "t", "timestamp", "run", "session",
                           "procs", "pstate"):
                    continue
                v = gpu_value(key, val)
                if v is None:
                    continue
                writer.add_scalar(gpu_tag(key), v, global_step=int(step),
                                  walltime=wall)
                stats["scalars"] += 1
                stats["gpu_points"] += 1

    # ----------------------------------------------------------- hparams --
    if first_chunk_start is not None:
        hp = {k: first_chunk_start.get(k) for k in HPARAM_KEYS}
        hp["run"] = run
        hp["n_chunks"] = len(chunk_indices)
        hp["downsample"] = downsample
        if run_start:
            for k in ("gpu_name", "gsplat", "torch", "driver"):
                hp[k] = run_start.get(k)
        if run_end:
            hp["run_dur_s"] = finite(run_end.get("dur"))
            hp["total_gaussians"] = finite(run_end.get("total_gaussians"))
        hp = sanitize_hparams(hp)
        metrics = {}
        for src, dst in HPARAM_METRICS:
            if src in last_metrics:
                metrics[dst] = last_metrics[src]
        if "model/n_gaussians" in last_metrics:
            metrics["hp/final_n_gaussians"] = last_metrics["model/n_gaussians"]
        if metrics:
            try:
                # run_name='.' keeps the hparams session in THIS run's dir
                # instead of spawning a nested sub-run in the TB sidebar.
                writer.add_hparams(hp, metrics, run_name=".")
                stats["hparams"] = True
            except Exception as exc:
                print("    hparams failed for %s: %s" % (run, exc))

    writer.flush()
    writer.close()

    stats["used_fallback_iters"] = mapper.used_fallback
    stats["bytes"] = sum(
        os.path.getsize(os.path.join(od, f)) for f in os.listdir(od)
        if f != MARKER
    )
    with open(os.path.join(od, MARKER), "w") as fh:
        json.dump({"run": run, "converted_at": time.time(),
                   "downsample": downsample,
                   "source": os.path.abspath(train_path),
                   "stats": stats}, fh, indent=1)
    return stats


def has_events(path):
    return os.path.isdir(path) and any(
        f.startswith("events.out.tfevents") for f in os.listdir(path))


def main(argv=None):
    home = os.path.expanduser("~")
    ap = argparse.ArgumentParser(
        description="Convert Hudson run JSONL logs to TensorBoard event files.")
    ap.add_argument("--runs-dir", default=os.path.join(home, "hudson", "runs"))
    ap.add_argument("--out", default=os.path.join(home, "hudson", "tb"))
    ap.add_argument("--only", action="append", default=None, metavar="RUN",
                    help="convert only this run; repeatable")
    ap.add_argument("--downsample", type=int, default=20, metavar="N",
                    help="keep every Nth 'iter' record and every Nth gpu "
                         "sample (default 20); sparse kinds are never thinned")
    ap.add_argument("--fallback-iters", type=int, default=0, metavar="N",
                    help="iters_per_chunk to assume when a chunk_start record "
                         "is missing (default 0 = no chunk offset)")
    ap.add_argument("--force", action="store_true",
                    help="rewrite runs that already have event files")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    runs_dir = os.path.abspath(os.path.expanduser(args.runs_dir))
    out_dir = os.path.abspath(os.path.expanduser(args.out))
    if args.downsample < 1:
        ap.error("--downsample must be >= 1")
    if not os.path.isdir(runs_dir):
        ap.error("no such runs dir: %s" % runs_dir)

    if args.only:
        runs = list(args.only)
    else:
        runs = sorted(d for d in os.listdir(runs_dir)
                      if os.path.isdir(os.path.join(runs_dir, d))
                      and not d.startswith("_"))
    os.makedirs(out_dir, exist_ok=True)

    done, skipped, empty = [], [], []
    t0 = time.time()
    for run in runs:
        od = os.path.join(out_dir, run)
        if has_events(od) and not args.force:
            skipped.append(run)
            print("skip   %-28s (already converted; --force to redo)" % run)
            continue
        if has_events(od) and args.force:
            for f in os.listdir(od):
                if f.startswith("events.out.tfevents") or f == MARKER:
                    os.remove(os.path.join(od, f))
        t1 = time.time()
        try:
            st = convert_run(run, runs_dir, out_dir, args.downsample,
                             args.fallback_iters or None, args.verbose)
        except FileNotFoundError as exc:
            print("ERROR  %-28s %s" % (run, exc))
            continue
        if st.get("skipped"):
            empty.append(run)
            print("empty  %-28s %s" % (run, st["skipped"]))
            try:
                os.rmdir(od)
            except OSError:
                pass
            continue
        done.append(st)
        print("ok     %-28s %7d scalars  %4d hists  %3d chunks  "
              "iter %d/%d  gpu=%s  hparams=%s  %6.1f MB  %5.1fs%s"
              % (run, st["scalars"], st["hists"], st["chunks"],
                 st["iter_kept"], st["iter_total"], st["gpu"], st["hparams"],
                 st.get("bytes", 0) / 1e6, time.time() - t1,
                 "  [dropped session(s) %s]" % ",".join(st["sessions_dropped"])
                 if st["sessions_dropped"] else ""))
        if st["bad_lines"]:
            print("       %-28s %d unparseable line(s) skipped"
                  % ("", st["bad_lines"]))

    print("\n%d converted, %d skipped, %d empty, %.1fs total"
          % (len(done), len(skipped), len(empty), time.time() - t0))
    if done:
        print("total event bytes: %.1f MB"
              % (sum(s.get("bytes", 0) for s in done) / 1e6))
    print("tensorboard --logdir %s" % out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
