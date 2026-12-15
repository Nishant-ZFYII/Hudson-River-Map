#!/usr/bin/env python3
"""
make_gallery.py -- static, self-contained HTML gallery of every analysis figure
produced by the Hudson River Gaussian-splatting campaign, written so that a
reader who was not part of the campaign can understand what each figure shows.

Reads:   ~/hudson/runs/<RUN>/figs/*.png        (per-run figures)
         ~/hudson/runs/_<crossdir>/*.png       (cross-run comparison figures)
         ~/hudson/runs/<RUN>/train.jsonl       (run metadata, cheap prefix scan)
         ~/hudson/runs/<RUN>/manifest_*.json   (was this run launched with --split?)
         ~/hudson/runs/<RUN>/DO_NOT_COMPARE.md (per-run contamination notice)
         ~/hudson/present/figure_catalog.json  (plain-language caption per figure)
Writes:  ~/hudson/deliverables/figs_site/
             index.html      the landing page: what this project is
             glossary.html   band coherence, retention, needles, the bands, held-out
             topic/*.html    navigation axis 1: the catalog's subject taxonomy
             run/*.html      navigation axis 2: one page per run
             cross/*.html                      one page per cross-run directory
             type/*.html     navigation axis 3: one page per figure type, all arms
             img/<owner>/*.png    full-resolution figures (hardlinked when possible)
             thumb/<owner>/*.webp downscaled cards, so a 55-figure page is ~1 MB
                                  of image instead of ~8 MB

Every figure carries its catalog caption as visible text: what is plotted, how
to read it, where the numbers came from, and any caveat. Figures with no
catalog entry say so rather than guessing.

No CDN, no external JS, no webfonts -- the directory can be zipped and opened
offline.

Usage:  ~/hudson/present/splatenv/bin/python ~/hudson/present/make_gallery.py
            [--out DIR] [--catalog FILE] [--copy] [--no-thumbs] [--jobs N]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import html
import json
import os
import re
import shutil
import struct
import sys
from collections import defaultdict
from pathlib import Path

HOME = Path.home()
RUNS = HOME / "hudson" / "runs"
DEFAULT_OUT = HOME / "hudson" / "deliverables" / "figs_site"
DEFAULT_CATALOG = HOME / "hudson" / "present" / "figure_catalog.json"

# A figure file is "<NNN>_<stem>.png". The numeric prefix is a per-run ordering
# index and is NOT stable across runs (the same stem has different numbers in
# different runs), so the stem is the identity of a figure *type*.
FIG_RE = re.compile(r"^(?P<num>\d+)_(?P<stem>.+)\.png$")

# Catalog entries name either "<NNN>_<stem>.png" (a per-run figure, documented
# once for every run) or "_<crossdir>/<NNN>_<stem>.png" (a cross-run figure --
# and the same stem genuinely means different things in _compare and in
# _compare_ablations, so the directory is part of the key there).
CAT_RE = re.compile(r"^(?:(?P<dir>[^/]+)/)?(?:(?P<num>\d+)_)?(?P<stem>.+)\.png$")

# The flagship run is pinned to the top of every ordering.
FLAGSHIP = "R5_full15k"

# Thumbnail long edge in CSS pixels * 2, so cards stay sharp on a HiDPI screen.
THUMB_MAX = 820

# --------------------------------------------------------------------------- #
# headline facts, shown on the landing page. Every number here is quoted from
# record/20_findings.md, record/21_r5_results.md, or the catalog preamble.
# --------------------------------------------------------------------------- #
SITE_TITLE = "Hudson River Gaussian splatting"
def headline_stats(n_campaign: int, n_legacy: int) -> list[tuple[str, str]]:
    """Run counts are measured at build time; the rest is quoted from the record."""
    return [
        ("walk reconstructed", "1,142 m"),
        ("campaign runs", f"{n_campaign}"),
        ("pre-campaign runs kept", f"{n_legacy}"),
        ("gaussians, final model", "56,368,764"),
        ("band-2 coherence gain", "+22.15%"),
        ("needle fraction", "6.84% &rarr; 2.17%"),
        ("final run wall clock", "67 h 03 m"),
    ]
PUBLISHED = [
    ("Walkthrough (Hugging Face Space)",
     "https://huggingface.co/spaces/NishantPushparaju/hudson-esplanade"),
    ("Figures (Hugging Face Space)",
     "https://huggingface.co/spaces/NishantPushparaju/hudson-esplanade-figures"),
    ("Splats (dataset)",
     "https://huggingface.co/datasets/NishantPushparaju/hudson-esplanade-splats"),
    ("TensorBoard logs (dataset)",
     "https://huggingface.co/datasets/NishantPushparaju/hudson-esplanade-tensorboard"),
]


# --------------------------------------------------------------------------- #
# grouping -- the *shelf* a figure sits on within a run page
# --------------------------------------------------------------------------- #
GROUP_RULES: list[tuple[str, str]] = [
    (r"^loss_", "Losses"),
    (r"^(n_gaussians|densification_|gaussians_per_chunk)", "Densification & capacity"),
    (r"^(throughput|time_per_chunk)$", "Throughput & timing"),
    (r"^(support_per_chunk|views_seeds_per_chunk)$", "Chunk structure"),
    (r"^(gradient_norms|lr_|opacity_reset_effect)", "Optimiser & gradients"),
    (r"^torch_memory$", "Memory"),
    (r"^gpu_", "GPU telemetry"),
    (r"^(probe_|alpha_outside_support)", "Probes & generalisation"),
    (r"^perview_", "Per-view metrics"),
    (r"^hist_", "Per-view histograms"),
    (r"^psnr_vs_coverage$", "Per-view metrics"),
    (r"^(band_|spectrum)", "Spectral & band coherence"),
    (r"^(dist_|heat_|final_.*_hist|artifact_populations)", "Gaussian distributions"),
    (r"^pose", "Pose"),
    (r"^bar_gs_", "Cross-run: Gaussian population"),
    (r"^bar_", "Cross-run: quality bars"),
    (r"^bands_", "Cross-run: band coherence"),
    (r"^pct_", "Cross-run: percentiles"),
    (r"^curve_", "Cross-run: training curves"),
    (r"^alongrun_", "Cross-run: along-run quality"),
    (r"^pareto_", "Cross-run: cost/quality Pareto"),
    (r"^(delta_vs_baseline|summary_table)$", "Cross-run: summary"),
    (r"^effect_", "Ablation effects"),
    (r"^tradeoff_", "Ablation trade-offs"),
    (r"^(paired_per_view|saturation|spectrum_deficit|vs_ceiling|depth_curve"
     r"|supersampling|bands_by_config)$", "Ablation effects"),
    (r"^(bg_compare|crop_detail|frame_ss\d+|mblur_compare)$", "Render audit"),
    (r"^(crop|full)_.+_vs_.+", "Visual comparisons"),
]
_GROUP_RULES = [(re.compile(p), g) for p, g in GROUP_RULES]

GROUP_ORDER = [
    "Losses",
    "Densification & capacity",
    "Gaussian distributions",
    "Probes & generalisation",
    "Per-view metrics",
    "Per-view histograms",
    "Spectral & band coherence",
    "Optimiser & gradients",
    "Throughput & timing",
    "Memory",
    "GPU telemetry",
    "Chunk structure",
    "Pose",
    "Cross-run: quality bars",
    "Cross-run: Gaussian population",
    "Cross-run: band coherence",
    "Cross-run: percentiles",
    "Cross-run: training curves",
    "Cross-run: along-run quality",
    "Cross-run: cost/quality Pareto",
    "Cross-run: summary",
    "Ablation effects",
    "Ablation trade-offs",
    "Render audit",
    "Visual comparisons",
    "Other",
]


def group_of(stem: str) -> str:
    for rx, grp in _GROUP_RULES:
        if rx.search(stem):
            return grp
    return "Other"


# --------------------------------------------------------------------------- #
# topics -- the third navigation axis, taken from the catalog's own "group"
# field. The blurbs describe what the shelf holds; they do not assign meaning
# to any individual figure (that only ever comes from the catalog).
# --------------------------------------------------------------------------- #
TOPICS: dict[str, tuple[str, str]] = {
    "quality": (
        "Image quality",
        "How closely a render reproduces the photograph it was trained to match: "
        "band coherence and its two factors, PSNR, SSIM, LPIPS, per-view spreads "
        "and histograms.",
    ),
    "generalisation": (
        "Generalisation",
        "What survives on a camera position the model never saw. Train-versus-"
        "held-out gaps, retention per band, and the probes that track the gap "
        "while training runs.",
    ),
    "geometry": (
        "Gaussian geometry",
        "The shape of the primitives themselves: anisotropy (needles), scale, "
        "opacity, and where in the scene the degenerate ones live.",
    ),
    "densification": (
        "Densification & capacity",
        "How many gaussians exist, when they were cloned or split, and where the "
        "model hits its memory ceiling.",
    ),
    "optimisation": (
        "Optimiser",
        "Loss curves, gradient norms, learning-rate schedules and opacity resets "
        "-- the mechanics of the fit rather than its result.",
    ),
    "telemetry": (
        "Machine telemetry",
        "What the GPU was doing: power, clocks, temperature, utilisation, memory "
        "and throughput. Cost evidence, not quality evidence.",
    ),
    "comparison": (
        "Cross-run comparisons",
        "One chart per metric with every arm of the campaign side by side -- bars, "
        "overlaid curves and Pareto fronts.",
    ),
    "ablation": (
        "Ablation effects",
        "Paired, per-lever measurements: what one change did, with the matched "
        "control it was measured against.",
    ),
    "undocumented": (
        "Not documented",
        "Figures with no entry in the figure catalog. What is written about them "
        "here is only what their own panel labels state.",
    ),
}
TOPIC_ORDER = ["quality", "generalisation", "geometry", "densification",
               "optimisation", "comparison", "ablation", "telemetry",
               "undocumented"]


def topic_slug(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", t.lower()).strip("-")


def pretty(stem: str) -> str:
    """Human label for a figure stem, without inventing meaning."""
    words = {
        "psnr": "PSNR", "ssim": "SSIM", "dssim": "DSSIM", "lpips": "LPIPS",
        "mae": "MAE", "l1": "L1", "gpu": "GPU", "gs": "GS", "lr": "LR",
        "sh": "SH", "pct": "percentiles", "hist": "histogram",
        "coh": "coherence", "rho": "rho", "pow": "power", "aniso": "anisotropy",
        "n": "n", "b1": "band 1", "b2": "band 2", "ss1": "SS1", "ss2": "SS2",
    }
    out = [words.get(w, w) for w in stem.split("_")]
    s = " ".join(out)
    return s[:1].upper() + s[1:]


# --------------------------------------------------------------------------- #
# the figure catalog
# --------------------------------------------------------------------------- #
# Seven figures on disk have no catalog entry. Five of them (_render_audit/*)
# have no generating script left in the tree either; the text below is read
# straight off the panel labels drawn inside each image and is marked as such,
# rather than guessing at what was being tested. The two _visual/* figures are
# derived from the code that draws them, present/compare_visual.py.
LOCAL_CATALOG: dict[str, dict] = {
    "_visual/full": {
        "title": "Held-out views: photograph against two models, full frame",
        "group": "comparison",
        "plots": "One row per held-out view, three columns: the photograph, the "
                 "control model's render of the same camera, and the candidate "
                 "model's render. The red box on each render marks the 200 px "
                 "window where the two models differ most in the 2-4 px band.",
        "source": "present/compare_visual.py -- probe_png/<tag>/ renders of the two "
                  "runs named in the filename, against the source photograph; the "
                  "window is chosen on a difference-of-gaussians band image over "
                  "pixels both models actually painted.",
        "read_as": "This is a sanity check on the numbers, not a measurement. Look "
                   "for differences in the boxed region: everything else in the "
                   "frame is dominated by content both models get equally right or "
                   "equally wrong. Pixels no model painted are excluded from the "
                   "window search, so a black border is not a defect.",
        "derived": "Derived for this gallery from present/compare_visual.py; not in "
                   "figure_catalog.json.",
    },
    "_visual/crop": {
        "title": "Held-out views: the same windows, magnified",
        "group": "comparison",
        "plots": "The 200 px windows boxed in the full-frame figure, enlarged with "
                 "nearest-neighbour sampling: photograph, control, candidate. Under "
                 "each render, rho and coh for that crop in the 2-4 px band.",
        "source": "present/compare_visual.py -- same renders as the full-frame "
                  "figure; rho is the Pearson correlation of the crop's 2-4 px "
                  "difference-of-gaussians band against the photograph's, and "
                  "coh = rho^2 * var(render band) / var(photo band).",
        "read_as": "Read the picture and the number together. A crop that looks "
                   "busier but scores a lower rho is carrying artifact energy, not "
                   "recovered texture -- which is the whole reason coherence is the "
                   "primary metric. Nearest-neighbour magnification means the blocky "
                   "pixels are the real render resolution, not a resampling artifact.",
        "derived": "Derived for this gallery from present/compare_visual.py; not in "
                   "figure_catalog.json.",
    },
    "_render_audit/bg_compare": {
        "title": "Background ramp: guessed against fitted",
        "group": "undocumented",
        "plots": "The same flythrough frame rendered twice. The panels are labelled "
                 "'hardcoded ramp (guessed)' on the left and 'ramp fitted to "
                 "photographs, held below fit' on the right.",
        "source": "Unknown. No script in the campaign tree writes this file, and it "
                  "has no catalog entry. It sits beside the supersampling audit in "
                  "runs/_render_audit/ and the labels match the background options "
                  "of present/splat_fly.py.",
        "read_as": "Undocumented: the only reliable statement about this figure is "
                   "what its own panel labels say -- two choices of sky/background "
                   "colour ramp for the same frame. Do not read a quality claim into "
                   "it; nothing here is measured.",
        "undocumented": True,
    },
    "_render_audit/crop_detail": {
        "title": "Supersampling, magnified crop",
        "group": "undocumented",
        "plots": "A magnified crop of foliage against the esplanade wall, rendered "
                 "twice. Panels are labelled 'ss=1 (one sample/pixel)' and "
                 "'ss=2 (four samples/pixel)'.",
        "source": "Unknown. No script in the campaign tree writes this file, and it "
                  "has no catalog entry; the labels match the --ss option of "
                  "present/splat_fly.py.",
        "read_as": "Undocumented: read it as the picture it is -- the same crop at "
                   "one and at four samples per pixel. The measured version of this "
                   "comparison is the 'supersampling' figure in _ablation_effects, "
                   "which carries numbers; this one does not.",
        "undocumented": True,
    },
    "_render_audit/frame_ss1": {
        "title": "Flythrough frame, one sample per pixel",
        "group": "undocumented",
        "plots": "A single full flythrough frame of the esplanade, rendered at "
                 "ss=1. Its companion frame_ss2 is the same camera at ss=2.",
        "source": "Unknown. No script in the campaign tree writes this file, and it "
                  "has no catalog entry.",
        "read_as": "Undocumented: a reference frame kept so the supersampling pair "
                   "can be compared full-size. Treat it as an illustration, not a "
                   "measurement.",
        "undocumented": True,
    },
    "_render_audit/frame_ss2": {
        "title": "Flythrough frame, four samples per pixel",
        "group": "undocumented",
        "plots": "The same full flythrough frame as frame_ss1, rendered at ss=2.",
        "source": "Unknown. No script in the campaign tree writes this file, and it "
                  "has no catalog entry.",
        "read_as": "Undocumented: compare against frame_ss1 at full size. Treat it "
                   "as an illustration, not a measurement.",
        "undocumented": True,
    },
    "_render_audit/mblur_compare": {
        "title": "Motion blur: off against a 180-degree shutter",
        "group": "undocumented",
        "plots": "The same frame rendered twice, labelled 'no motion blur (current)' "
                 "and '180-deg shutter, 4 sub-frames'.",
        "source": "Unknown. No script in the campaign tree writes this file, and it "
                  "has no catalog entry; the labels match the --mblur option of "
                  "present/splat_fly.py.",
        "read_as": "Undocumented: a video-rendering choice, not a reconstruction "
                   "result. It says nothing about the model -- both panels are the "
                   "same gaussians.",
        "undocumented": True,
    },
}


def load_catalog(path: Path) -> tuple[dict, dict, dict]:
    """Return (by_key, preamble, meta). Keys are 'stem' and '<dir>/stem'."""
    try:
        doc = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        print(f"warning: no usable figure catalog at {path}: {exc}", file=sys.stderr)
        return {}, {}, {}
    entries = doc.get("figures") or []
    by_key: dict[str, dict] = {}
    # per-run figures first, so a bare stem always resolves to the per-run text
    for e in entries:
        m = CAT_RE.match(e.get("file", ""))
        if not m or m.group("dir"):
            continue
        by_key.setdefault(m.group("stem"), e)
    for e in entries:
        m = CAT_RE.match(e.get("file", ""))
        if not m or not m.group("dir"):
            continue
        d, stem = m.group("dir"), m.group("stem")
        by_key.setdefault(f"{d}/{stem}", e)
        by_key.setdefault(stem, e)
    for key, e in LOCAL_CATALOG.items():
        by_key.setdefault(key, e)
    meta = {k: v for k, v in doc.items() if k not in ("figures", "preamble")}
    return by_key, doc.get("preamble") or {}, meta


# --------------------------------------------------------------------------- #
# run provenance -- was this run launched with a held-out split?
# --------------------------------------------------------------------------- #
SPLIT_OK, SPLIT_NO, SPLIT_UNKNOWN = "split", "nosplit", "unknown"


def run_provenance(run_dir: Path) -> tuple[str, str]:
    """(state, evidence). Read from the run's own manifest, never hardcoded."""
    notice = run_dir / "DO_NOT_COMPARE.md"
    manifests = sorted(run_dir.glob("manifest_*.json"))
    if manifests:
        try:
            argv = json.loads(manifests[-1].read_text()).get("argv") or []
        except (OSError, json.JSONDecodeError):
            argv = []
        if argv:
            has = "--split" in argv
            return ((SPLIT_OK if has else SPLIT_NO),
                    f"{manifests[-1].name} records the launch command; it does"
                    f"{'' if has else ' not'} contain --split.")
    if notice.is_file():
        return SPLIT_NO, f"{notice.name} in the run directory states it trained on the views it was scored on."
    return SPLIT_UNKNOWN, "No launch manifest was kept for this run, so the split cannot be confirmed either way."


def has_manifest(run_dir: Path) -> bool:
    """A launch manifest is what separates a campaign arm from a pre-campaign run."""
    return any(run_dir.glob("manifest_*.json"))


def notice_text(run_dir: Path) -> str:
    """First prose paragraph of a run's DO_NOT_COMPARE.md, if it has one."""
    p = run_dir / "DO_NOT_COMPARE.md"
    if not p.is_file():
        return ""
    para: list[str] = []
    for line in p.read_text(errors="replace").splitlines():
        s = line.strip()
        if s.startswith("#"):
            continue
        if not s:
            if para:
                break
            continue
        para.append(s)
    return " ".join(para)


# --------------------------------------------------------------------------- #
# discovery
# --------------------------------------------------------------------------- #
class Fig:
    __slots__ = ("src", "name", "num", "stem", "group", "owner", "owner_kind",
                 "rel", "thumb", "w", "h", "tw", "th", "size", "cap", "topic")

    def __init__(self, src: Path, owner: str, owner_kind: str):
        self.src = src
        self.name = src.name
        m = FIG_RE.match(src.name)
        self.num = int(m.group("num")) if m else -1
        self.stem = m.group("stem") if m else src.stem
        self.group = group_of(self.stem)
        self.owner = owner            # run name, or cross-run dir name
        self.owner_kind = owner_kind  # "run" | "cross"
        self.rel = f"img/{owner}/{src.name}"
        self.thumb = f"thumb/{owner}/{src.stem}.webp"
        self.w = self.h = self.tw = self.th = 0
        self.size = 0
        self.cap: dict | None = None
        self.topic = "undocumented"


def png_size(path: Path) -> tuple[int, int]:
    """Width/height from the PNG IHDR, so pages reserve space and never jump."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(24)
        if len(head) == 24 and head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
            return struct.unpack(">II", head[16:24])
    except OSError:
        pass
    return (0, 0)


def discover(runs_dir: Path) -> tuple[list[Fig], list[str], list[str]]:
    figs: list[Fig] = []
    runs: list[str] = []
    crosses: list[str] = []

    for d in sorted(runs_dir.iterdir()):
        if not d.is_dir():
            continue
        if d.name.startswith("_"):
            pngs = sorted(p for p in d.glob("*.png") if p.is_file())
            if pngs:
                crosses.append(d.name)
                figs += [Fig(p, d.name, "cross") for p in pngs]
            continue
        fd = d / "figs"
        if fd.is_dir():
            pngs = sorted(p for p in fd.glob("*.png") if p.is_file())
            if pngs:
                runs.append(d.name)
                figs += [Fig(p, d.name, "run") for p in pngs]

    for f in figs:
        f.w, f.h = png_size(f.src)
        try:
            f.size = f.src.stat().st_size
        except OSError:
            f.size = 0

    return figs, runs, crosses


def attach_captions(figs: list[Fig], cat: dict) -> tuple[int, int]:
    """Bind each figure to its catalog entry. Returns (documented, undocumented)."""
    ok = miss = 0
    for f in figs:
        e = None
        if f.owner_kind == "cross":
            e = cat.get(f"{f.owner}/{f.stem}")
            if e is None:
                # _visual/_render_audit files have no numeric prefix; try a
                # prefix match so crop_A_vs_B.png finds the "_visual/crop" entry
                for key in (f"{f.owner}/{f.stem.split('_')[0]}",):
                    e = cat.get(key)
                    if e is not None:
                        break
        if e is None:
            e = cat.get(f.stem)
        f.cap = e
        if e is None:
            miss += 1
            f.topic = "undocumented"
        else:
            ok += 1
            f.topic = e.get("group") or "undocumented"
    return ok, miss


def run_sort_key(name: str):
    return (0 if name == FLAGSHIP else 1, name)


# --------------------------------------------------------------------------- #
# run metadata (cheap prefix scan of train.jsonl -- these files reach 200 MiB)
# --------------------------------------------------------------------------- #
WANTED_KINDS = ("run_start", "run_end", "chunk_start", "chunk_end")
_PREFIXES = tuple(f'{{"kind": "{k}"' for k in WANTED_KINDS)


def run_meta(run_dir: Path) -> dict:
    """Pull run_start / chunk_start / chunk_end / run_end without parsing iter records."""
    meta: dict = {}
    jl = run_dir / "train.jsonl"
    if not jl.is_file():
        return meta
    # A run that was restarted emits a second run_start and repeats the
    # chunk_start for the chunk it was retrying. Key these by chunk id so a
    # retried chunk is counted once, keeping the last record.
    chunk_by_id: dict = {}
    end_by_id: dict = {}
    try:
        with open(jl, "r", errors="replace") as fh:
            for line in fh:
                if not line.startswith(_PREFIXES):
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                k = rec.get("kind")
                if k == "run_start":
                    meta["run_start"] = rec
                elif k == "run_end":
                    meta["run_end"] = rec
                elif k == "chunk_start":
                    chunk_by_id[rec.get("chunk")] = rec
                elif k == "chunk_end":
                    end_by_id[rec.get("chunk")] = rec
    except OSError:
        return meta
    chunks = [chunk_by_id[c] for c in sorted(chunk_by_id, key=lambda c: (c is None, c))]
    ends = [end_by_id[c] for c in sorted(end_by_id, key=lambda c: (c is None, c))]
    if chunks:
        meta["chunks"] = chunks
        meta["n_chunks"] = len(chunks)
        meta["iters"] = chunks[0].get("iters")
        meta["total_iters"] = sum(int(c.get("iters") or 0) for c in chunks)
    if ends:
        meta["n_exported"] = sum(int(e.get("n_exported") or 0) for e in ends)
    return meta


def fmt_int(n) -> str:
    try:
        return f"{int(n):,}"
    except (TypeError, ValueError):
        return "--"


def fmt_dur(sec) -> str:
    try:
        sec = float(sec)
    except (TypeError, ValueError):
        return "--"
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"


def fmt_bytes(n: int) -> str:
    x = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if x < 1024 or unit == "GiB":
            return f"{x:,.1f} {unit}" if unit != "B" else f"{int(x)} B"
        x /= 1024
    return f"{x:.1f} GiB"


# --------------------------------------------------------------------------- #
# markup
# --------------------------------------------------------------------------- #
E = html.escape

CSS = """\
/* Light is the baseline: every colour is a custom property on :root, and the
   dark values are repeated in a guarded override so that a reader who has
   forced light mode on a dark OS still gets light. No colour is defined only
   inside a media query. */
:root {
  --bg: #fcfcfb;
  --surface: #ffffff;
  --surface-2: #f3f3f1;
  --border: #d9d9d4;
  --border-strong: #b4b4ad;
  --fg: #16160f;
  --fg-muted: #51514a;
  --fg-faint: #7c7c73;
  --accent: #1f4f7a;
  --accent-bg: #e7eef5;
  --warn-fg: #6d3410;
  --warn-bg: #fbf0e4;
  --warn-border: #d8a570;
  --shadow: 0 1px 2px rgba(0,0,0,.06);
  --img-bg: #ffffff;
  color-scheme: light dark;
}
:root[data-theme="dark"] {
  --bg: #131315;
  --surface: #1b1b1e;
  --surface-2: #232327;
  --border: #33333a;
  --border-strong: #4d4d56;
  --fg: #ececea;
  --fg-muted: #b0b0a9;
  --fg-faint: #85857e;
  --accent: #8ab6dd;
  --accent-bg: #1e2a35;
  --warn-fg: #f0c89a;
  --warn-bg: #2b2016;
  --warn-border: #7a5630;
  --shadow: 0 1px 2px rgba(0,0,0,.4);
  --img-bg: #f7f7f5;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #131315;
    --surface: #1b1b1e;
    --surface-2: #232327;
    --border: #33333a;
    --border-strong: #4d4d56;
    --fg: #ececea;
    --fg-muted: #b0b0a9;
    --fg-faint: #85857e;
    --accent: #8ab6dd;
    --accent-bg: #1e2a35;
    --warn-fg: #f0c89a;
    --warn-bg: #2b2016;
    --warn-border: #7a5630;
    --shadow: 0 1px 2px rgba(0,0,0,.4);
    --img-bg: #f7f7f5;
  }
}

* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--fg);
  font: 15px/1.55 ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto,
        "Helvetica Neue", Arial, sans-serif;
}
.num, td.num, .meta td, .stat b, .n { font-variant-numeric: tabular-nums; }
code, kbd { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: .92em; }

header {
  position: sticky; top: 0; z-index: 20;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  padding: .6rem 1.25rem;
}
.bar { display: flex; flex-wrap: wrap; gap: .5rem .9rem; align-items: baseline; }
.brand { font-weight: 650; letter-spacing: -.01em; }
.nav { display: flex; flex-wrap: wrap; gap: .6rem; font-size: .9rem; }
.nav a[aria-current="page"] { font-weight: 600; text-decoration: underline; }
.crumb { color: var(--fg-muted); font-size: .9rem; }
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
.spacer { flex: 1 1 auto; }

input[type="search"] {
  font: inherit; padding: .35rem .6rem; min-width: 15rem;
  color: var(--fg); background: var(--bg);
  border: 1px solid var(--border-strong); border-radius: 3px;
}
input[type="search"]:focus { outline: 2px solid var(--accent); outline-offset: 1px; }
button.theme {
  font: inherit; padding: .32rem .6rem; cursor: pointer;
  color: var(--fg); background: var(--surface-2);
  border: 1px solid var(--border-strong); border-radius: 3px;
}

main { padding: 1.25rem 1.25rem 4rem; max-width: 1760px; margin: 0 auto; }
h1 { font-size: 1.45rem; margin: .2rem 0 .4rem; letter-spacing: -.015em; }
h2 {
  font-size: 1rem; margin: 2rem 0 .6rem; padding-bottom: .3rem;
  border-bottom: 1px solid var(--border); letter-spacing: -.005em;
}
h2:first-of-type { margin-top: .8rem; }
h3 { font-size: .95rem; margin: 1.2rem 0 .35rem; }
.lede { color: var(--fg-muted); margin: 0 0 1rem; max-width: 74ch; }
.lede strong { color: var(--fg); }
.count { color: var(--fg-faint); font-weight: 400; }

/* landing hero -- a stranger must be able to read this without scrolling */
.hero { border: 1px solid var(--border); background: var(--surface); border-radius: 4px;
        padding: 1.1rem 1.25rem 1.25rem; margin: .2rem 0 1.1rem; }
.hero h1 { margin-top: 0; }
.hero p { max-width: 78ch; margin: 0 0 .7rem; }
.hero p.last { margin-bottom: 0; }

.stats { display: flex; flex-wrap: wrap; gap: .5rem; margin: .9rem 0 0; padding: 0; list-style: none; }
.stat {
  background: var(--surface-2); border: 1px solid var(--border); border-radius: 3px;
  padding: .45rem .7rem; min-width: 8.5rem;
}
.stat span { display: block; color: var(--fg-faint); font-size: .74rem; text-transform: uppercase; letter-spacing: .04em; }
.stat b { font-size: 1.05rem; font-weight: 600; }

.warn, .note {
  border: 1px solid var(--warn-border); background: var(--warn-bg); color: var(--warn-fg);
  border-radius: 3px; padding: .6rem .8rem; margin: 0 0 1rem; max-width: 92ch;
}
.warn b, .note b { display: block; margin-bottom: .2rem; }
.warn p, .note p { margin: .35rem 0 0; }
.warn a, .note a { color: inherit; text-decoration: underline; }
figcaption .warn { margin: .5rem 0 0; font-size: .82rem; padding: .4rem .55rem; }
.badge {
  display: inline-block; border: 1px solid var(--warn-border); background: var(--warn-bg);
  color: var(--warn-fg); border-radius: 2px; padding: 0 .35rem; font-size: .74rem;
  text-transform: uppercase; letter-spacing: .03em; vertical-align: .08em;
}

.links { display: flex; flex-wrap: wrap; gap: .4rem; margin: 0 0 .4rem; padding: 0; list-style: none; }
.links li a {
  display: inline-block; padding: .22rem .55rem;
  background: var(--surface); border: 1px solid var(--border); border-radius: 3px;
  font-size: .9rem;
}
.links li a:hover { background: var(--accent-bg); text-decoration: none; }
.links li a .n { color: var(--fg-faint); }
.links li a.flag { border-color: var(--border-strong); font-weight: 600; }
.links li a.tainted { border-color: var(--warn-border); }

.cards { display: grid; gap: .6rem; grid-template-columns: repeat(auto-fill, minmax(290px, 1fr)); margin-bottom: .6rem; }
.card { display: block; background: var(--surface); border: 1px solid var(--border);
        border-radius: 3px; padding: .6rem .75rem .7rem; color: inherit; }
.card:hover { background: var(--accent-bg); text-decoration: none; }
.card b { display: block; font-weight: 600; }
.card span { display: block; color: var(--fg-muted); font-size: .85rem; margin-top: .15rem; }

.grid {
  display: grid; gap: .9rem;
  grid-template-columns: repeat(auto-fill, minmax(400px, 1fr));
}
figure {
  margin: 0; background: var(--surface); border: 1px solid var(--border);
  border-radius: 3px; box-shadow: var(--shadow); overflow: hidden;
  display: flex; flex-direction: column;
}
figure a.shot { display: block; background: var(--img-bg); }
figure img { display: block; width: 100%; height: auto; }
figcaption {
  padding: .5rem .7rem .65rem; border-top: 1px solid var(--border);
  font-size: .86rem; line-height: 1.42;
}
figcaption .t { display: block; font-weight: 600; font-size: .95rem; }
figcaption .s { display: block; color: var(--fg-faint); font-size: .76rem; margin-bottom: .35rem; }
figcaption p { margin: .3rem 0 0; color: var(--fg-muted); }
figcaption p b { color: var(--fg); font-weight: 600; }
figcaption p.src { font-size: .78rem; color: var(--fg-faint); }
figcaption p.src b { color: var(--fg-faint); font-weight: 600; }

/* the full caption, shown once at the top of a figure-type page */
.explain { border: 1px solid var(--border); background: var(--surface); border-radius: 4px;
           padding: .9rem 1.1rem; margin: 0 0 1.2rem; max-width: 92ch; }
.explain p { margin: .45rem 0 0; }
.explain p:first-child { margin-top: 0; }
.explain b { font-weight: 600; }

table.meta, table.prov { border-collapse: collapse; font-size: .87rem; margin: 0 0 1rem; }
table.meta th, table.meta td, table.prov th, table.prov td {
  text-align: left; padding: .24rem .9rem .24rem 0; vertical-align: top;
}
table.meta th { color: var(--fg-faint); font-weight: 500; white-space: nowrap; }
table.prov { border-top: 1px solid var(--border); }
table.prov thead th { color: var(--fg-faint); font-weight: 500; border-bottom: 1px solid var(--border); }
table.prov td { border-bottom: 1px solid var(--border); }

dl.gloss { margin: 0; max-width: 88ch; }
dl.gloss dt { font-weight: 600; margin: 1.1rem 0 .2rem; }
dl.gloss dd { margin: 0; color: var(--fg-muted); }
dl.gloss dd p { margin: .4rem 0 0; }

.empty { color: var(--fg-muted); padding: 1rem 0; }
footer { color: var(--fg-faint); font-size: .82rem; border-top: 1px solid var(--border); padding: .9rem 1.25rem; }
"""

JS = """\
(function () {
  var root = document.documentElement;
  try {
    var saved = localStorage.getItem('hudson-theme');
    if (saved === 'light' || saved === 'dark') root.setAttribute('data-theme', saved);
  } catch (e) {}
  function wire() {
    var btn = document.getElementById('theme');
    if (btn) btn.addEventListener('click', function () {
      var cur = root.getAttribute('data-theme');
      if (!cur) {
        cur = window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
      }
      var next = cur === 'dark' ? 'light' : 'dark';
      root.setAttribute('data-theme', next);
      try { localStorage.setItem('hudson-theme', next); } catch (e) {}
    });

    var box = document.getElementById('filter');
    if (!box) return;
    var items = [].slice.call(document.querySelectorAll('[data-text]'));
    var sections = [].slice.call(document.querySelectorAll('[data-section]'));
    var out = document.getElementById('filter-count');
    function apply() {
      var terms = box.value.toLowerCase().split(/\\s+/).filter(Boolean);
      var shown = 0;
      for (var i = 0; i < items.length; i++) {
        var hay = items[i].getAttribute('data-text');
        var ok = true;
        for (var j = 0; j < terms.length; j++) {
          if (hay.indexOf(terms[j]) === -1) { ok = false; break; }
        }
        items[i].hidden = !ok;
        if (ok) shown++;
      }
      for (var s = 0; s < sections.length; s++) {
        var sec = sections[s];
        sec.hidden = !sec.querySelector('[data-text]:not([hidden])');
      }
      if (out) out.textContent = terms.length ? (shown + ' of ' + items.length + ' shown') : '';
    }
    box.addEventListener('input', apply);
    if (box.value) apply();
    document.addEventListener('keydown', function (ev) {
      if (ev.key === '/' && document.activeElement !== box) { ev.preventDefault(); box.focus(); }
      if (ev.key === 'Escape' && document.activeElement === box) { box.value = ''; apply(); }
    });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', wire);
  else wire();
})();
"""

NAV = [("index.html", "Overview"), ("topics.html", "By topic"),
       ("runs.html", "By run"), ("types.html", "By figure type"),
       ("glossary.html", "Glossary")]


def page(depth: int, title: str, crumb: str, body: str, foot: str,
         search_placeholder: str | None, current: str = "") -> str:
    up = "../" * depth
    search = ""
    if search_placeholder:
        search = (
            f'<input type="search" id="filter" placeholder="{E(search_placeholder)}" '
            f'aria-label="{E(search_placeholder)}" autocomplete="off" spellcheck="false">'
            f'<span class="crumb num" id="filter-count"></span>'
        )
    nav_bits = []
    for href, label in NAV:
        cur = ' aria-current="page"' if href == current else ""
        nav_bits.append(f'<a href="{up}{href}"{cur}>{E(label)}</a>')
    nav = "".join(nav_bits)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{E(title)}</title>
<link rel="stylesheet" href="{up}assets/gallery.css">
</head>
<body>
<header>
  <div class="bar">
    <span class="brand"><a href="{up}index.html">Hudson figure gallery</a></span>
    <nav class="nav">{nav}</nav>
    <span class="crumb">{crumb}</span>
    <span class="spacer"></span>
    {search}
    <button class="theme" id="theme" type="button">Light / dark</button>
  </div>
</header>
<main>
{body}
</main>
<footer>{foot}</footer>
<script src="{up}assets/gallery.js"></script>
</body>
</html>
"""


def caption_block(cap: dict | None, stem: str, cls: str | None = "explain") -> str:
    """The catalog text, as visible prose. Never invents meaning.

    cls=None returns the paragraphs bare, for use inside a <figcaption>.
    """
    def wrap(inner: str) -> str:
        return f'<div class="{cls}">{inner}</div>' if cls else inner
    if cap is None:
        return wrap(f'<p><b>Not documented.</b> '
                f'<code>{E(stem)}</code> has no entry in '
                f'<code>figure_catalog.json</code>, and no script in the campaign '
                f'tree was found that draws it. What it plots is therefore not '
                f'stated here rather than guessed.</p>')
    bits = []
    if cap.get("plots"):
        bits.append(f'<p><b>What is plotted.</b> {E(cap["plots"])}</p>')
    if cap.get("read_as"):
        bits.append(f'<p><b>How to read it.</b> {E(cap["read_as"])}</p>')
    if cap.get("caveat"):
        bits.append(f'<p class="warn"><b>Caveat</b>{E(cap["caveat"])}</p>')
    if cap.get("source"):
        bits.append(f'<p class="src"><b>Source.</b> {E(cap["source"])}</p>')
    if cap.get("derived"):
        bits.append(f'<p class="src"><b>Provenance.</b> {E(cap["derived"])}</p>')
    if cap.get("undocumented"):
        bits.append('<p class="src"><b>Provenance.</b> No catalog entry and no '
                    'generating script; the description above is read off the '
                    'panel labels drawn inside the image itself.</p>')
    return wrap("".join(bits))


def cap_title(f: Fig) -> str:
    if f.cap and f.cap.get("title"):
        return f.cap["title"]
    return pretty(f.stem)


def figure_card(f: Fig, depth: int, sub: str, link_href: str | None,
                heading: str | None = None, warn: str = "",
                full_caption: bool = True) -> str:
    """One figure with its caption rendered beneath it as visible text."""
    up = "../" * depth
    full = up + f.rel
    thumb = up + (f.thumb if f.tw else f.rel)
    tw, th = (f.tw, f.th) if f.tw else (f.w, f.h)
    dims = f' width="{tw}" height="{th}"' if tw and th else ""
    title = heading or cap_title(f)
    cap = f.cap or {}
    # The filter searches the caption, not just the name: "needle", "retention"
    # and "held-out" only ever appear in read_as, so it has to be in the haystack.
    hay = " ".join([f.owner, f.stem, f.name, f.group, f.topic, title,
                    cap.get("plots", "")[:240], cap.get("read_as", "")[:320],
                    cap.get("caveat", "")[:160]]).lower()
    head = E(title)
    if link_href:
        head = f'<a href="{E(up + link_href)}">{head}</a>'
    body = caption_block(f.cap, f.stem, cls=None) if full_caption else ""
    return (
        f'<figure data-text="{E(hay)}">'
        f'<a class="shot" href="{E(full)}" target="_blank" rel="noopener">'
        f'<img src="{E(thumb)}" alt="{E(title)}" loading="lazy" decoding="async"{dims}>'
        f"</a>"
        f'<figcaption><span class="t">{head}</span>'
        f'<span class="s num">{E(sub)}</span>'
        f"{warn}{body}</figcaption>"
        f"</figure>"
    )


# --------------------------------------------------------------------------- #
# images
# --------------------------------------------------------------------------- #
def link_or_copy(src: Path, dst: Path, prefer_link: bool) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if prefer_link:
        try:
            os.link(src, dst)
            return "link"
        except OSError:
            pass
    shutil.copy2(src, dst)
    return "copy"


def _thumb_one(job: tuple[str, str, int]) -> tuple[str, int, int, int]:
    """(src, dst, maxpx) -> (dst, w, h, bytes). Runs in a worker process."""
    from PIL import Image  # imported in the worker so --no-thumbs needs no PIL
    src, dst, maxpx = job
    try:
        st = os.stat(src)
        if os.path.exists(dst) and os.stat(dst).st_mtime >= st.st_mtime:
            with Image.open(dst) as im:
                return dst, im.width, im.height, os.path.getsize(dst)
    except OSError:
        pass
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with Image.open(src) as im:
        im = im.convert("RGB")
        im.thumbnail((maxpx, maxpx), Image.LANCZOS)
        im.save(dst, "WEBP", quality=80, method=4)
        w, h = im.size
    try:
        size = os.path.getsize(dst)
    except OSError:
        size = 0
    return dst, w, h, size


def build_thumbs(figs: list[Fig], out: Path, jobs: int) -> tuple[int, int]:
    """Downscaled WebP cards. Returns (count, bytes). Falls back silently."""
    try:
        import PIL  # noqa: F401
    except ImportError:
        print("  Pillow not available: cards will load full-size PNGs", file=sys.stderr)
        return 0, 0
    work = [(str(f.src), str(out / f.thumb), THUMB_MAX) for f in figs]
    done, total = 0, 0
    by_dst = {str(out / f.thumb): f for f in figs}
    with cf.ProcessPoolExecutor(max_workers=jobs) as pool:
        for dst, w, h, size in pool.map(_thumb_one, work, chunksize=16):
            f = by_dst[dst]
            # CSS pixels: the WebP is 2x so it stays sharp on a HiDPI screen
            f.tw, f.th = max(1, w // 2), max(1, h // 2)
            done += 1
            total += size
    return done, total


# --------------------------------------------------------------------------- #
# the split caveat, carried onto every page that could mislead without it
# --------------------------------------------------------------------------- #
SPLIT_HEADLINE = (
    "This run was not launched with <code>--split</code>, so it trained on the "
    "very views its &ldquo;held-out&rdquo; evaluation then scored."
)
SPLIT_UNKNOWN_HEADLINE = (
    "No launch manifest survives for this run, so it cannot be confirmed that it "
    "was trained with a held-out split."
)


def split_banner(state: str, evidence: str, notice: str) -> str:
    if state == SPLIT_OK:
        return ""
    head = SPLIT_HEADLINE if state == SPLIT_NO else SPLIT_UNKNOWN_HEADLINE
    tail = ("Every generalisation number on this page &mdash; any held-out curve, "
            "gap or retention figure &mdash; is invalid and will look far too good. "
            "The training-view numbers are fine. "
            "<a href=\"../glossary.html#split\">R5_full15k is the only run with a "
            "valid held-out measurement</a>.")
    extra = f"<p>{E(notice)}</p>" if notice else ""
    return (f'<div class="warn"><b>Do not read generalisation numbers from this run</b>'
            f"<p>{head} {tail}</p><p>{E(evidence)}</p>{extra}</div>")


def split_card_warn(state: str) -> str:
    if state == SPLIT_OK:
        return ""
    msg = ("trained without a held-out split, so any held-out series here scores "
           "views this model was fitted on"
           if state == SPLIT_NO else
           "held-out split unconfirmed: no launch manifest survives for this run")
    return f'<p class="warn"><b>Not comparable</b>{E(msg)}</p>'


# --------------------------------------------------------------------------- #
# glossary
# --------------------------------------------------------------------------- #
GLOSSARY_ORDER = [
    ("what_this_is", "What these figures are", ""),
    ("band_coherence", "Band coherence &mdash; the primary metric", "coherence"),
    ("why_not_psnr_or_power", "Why not PSNR, and why not raw power", ""),
    ("retention", "Retention", "retention"),
    ("needles", "Needles and anisotropy", "needles"),
    ("probe_sets", "Held-out, train, trainpm, block", "heldout"),
    ("chunks", "Chunks", "chunks"),
    ("r1_r4_split_caveat", "The R1&ndash;R4 split defect", "split"),
    ("filename_convention", "Reading a figure filename", "filenames"),
    ("where_they_live", "Where the figures come from", ""),
    ("final_numbers", "The final numbers", "final"),
]

BANDS = [
    ("b1", "1&ndash;2 px", "finest detail: individual leaves, paving grain, railing texture", "11.0%"),
    ("b2", "2&ndash;4 px", "fine texture; the band the campaign optimised and quotes", "39.2%"),
    ("b3", "4&ndash;8 px", "object-scale structure: bollards, planks, branches", "71.5%"),
    ("b4", "8&ndash;16 px", "coarse layout: walls, the path, tree crowns", "87.3%"),
]


def glossary_body(preamble: dict, runs: list[str], prov: dict) -> str:
    out = ['<h1>Glossary</h1>',
           '<p class="lede">Everything a reader needs in order to take a figure on '
           'this site at face value. The definitions are the campaign&rsquo;s own, '
           'quoted from the figure catalog that the plotting code was documented '
           'into.</p>']

    rows = "".join(
        f'<tr><td class="num">{b}</td><td class="num">{px}</td><td>{what}</td>'
        f'<td class="num">{ret}</td></tr>'
        for b, px, what, ret in BANDS)
    out.append(
        '<h2 id="bands">The four frequency bands</h2>'
        '<p class="lede">Render and photograph are both band-pass filtered with a '
        'difference of gaussians before anything is measured, so detail of each '
        'size is scored separately. The last column is what the final run, R5, '
        'retained on views it had never seen.</p>'
        '<table class="prov"><thead><tr><th>band</th><th>feature size</th>'
        '<th>what lives there</th><th>R5 retention</th></tr></thead>'
        f'<tbody>{rows}</tbody></table>')

    items = []
    for key, heading, anchor in GLOSSARY_ORDER:
        text = preamble.get(key)
        if not text:
            continue
        aid = f' id="{anchor}"' if anchor else ""
        paras = "".join(f"<p>{E(p)}</p>" for p in text.split("\n") if p.strip())
        items.append(f"<dt{aid}>{heading}</dt><dd>{paras}</dd>")
    out.append(f'<h2>Definitions</h2><dl class="gloss">{"".join(items)}</dl>')

    # run provenance, read from each run's own launch manifest
    body = []
    for r in runs:
        state, evidence = prov.get(r, (SPLIT_UNKNOWN, ""))
        label = {SPLIT_OK: "yes", SPLIT_NO: "no", SPLIT_UNKNOWN: "unknown"}[state]
        cls = "" if state == SPLIT_OK else ' class="badge"'
        body.append(
            f'<tr><td><a href="run/{E(r)}.html">{E(r)}</a></td>'
            f'<td><span{cls}>{label}</span></td><td>{E(evidence)}</td></tr>')
    out.append(
        '<h2 id="provenance">Which runs have a valid held-out split</h2>'
        '<p class="lede">Read from each run&rsquo;s own launch manifest '
        '(<code>manifest_*.json</code>, field <code>argv</code>) at build time, not '
        'from a hand-maintained list. A run marked <em>no</em> or <em>unknown</em> '
        'carries a warning banner on its page.</p>'
        '<table class="prov"><thead><tr><th>run</th><th>--split</th>'
        f'<th>evidence</th></tr></thead><tbody>{"".join(body)}</tbody></table>')
    return "".join(out)


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=RUNS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    ap.add_argument("--copy", action="store_true", help="copy PNGs instead of hardlinking")
    ap.add_argument("--no-meta", action="store_true", help="skip the train.jsonl metadata scan")
    ap.add_argument("--no-thumbs", action="store_true", help="cards load the full PNGs")
    ap.add_argument("--jobs", type=int, default=min(12, (os.cpu_count() or 4)))
    args = ap.parse_args()

    runs_dir: Path = args.runs.expanduser()
    out: Path = args.out.expanduser()
    if not runs_dir.is_dir():
        print(f"no such runs directory: {runs_dir}", file=sys.stderr)
        return 2

    print(f"scanning {runs_dir} ...", file=sys.stderr)
    figs, runs, crosses = discover(runs_dir)
    if not figs:
        print("no figures found", file=sys.stderr)
        return 1
    runs.sort(key=run_sort_key)

    cat, preamble, cat_meta = load_catalog(args.catalog.expanduser())
    documented, undocumented = attach_captions(figs, cat)
    print(f"  catalog: {len(cat)} keys from {args.catalog}; "
          f"{documented} figures captioned, {undocumented} undocumented",
          file=sys.stderr)
    if undocumented:
        miss = sorted({f"{f.owner}/{f.stem}" for f in figs if f.cap is None})
        print("  undocumented: " + ", ".join(miss), file=sys.stderr)

    unmatched = sorted({f.stem for f in figs if f.group == "Other"})
    if unmatched:
        print(f"warning: {len(unmatched)} stem(s) fell through the grouping rules: "
              + ", ".join(unmatched), file=sys.stderr)

    by_stem: dict[str, list[Fig]] = defaultdict(list)
    by_owner: dict[str, list[Fig]] = defaultdict(list)
    by_topic: dict[str, set[str]] = defaultdict(set)
    for f in figs:
        by_stem[f.stem].append(f)
        by_owner[f.owner].append(f)
        by_topic[f.topic].add(f.stem)
    for v in by_stem.values():
        v.sort(key=lambda f: (f.owner_kind != "run", run_sort_key(f.owner)))
    for v in by_owner.values():
        v.sort(key=lambda f: (f.num, f.name))

    total_bytes = sum(f.size for f in figs)
    print(f"  {len(figs)} figures, {len(runs)} runs, {len(crosses)} cross-run dirs, "
          f"{len(by_stem)} figure types, {fmt_bytes(total_bytes)}", file=sys.stderr)

    # provenance + metadata
    prov: dict[str, tuple[str, str]] = {}
    notices: dict[str, str] = {}
    for r in runs:
        prov[r] = run_provenance(runs_dir / r)
        notices[r] = notice_text(runs_dir / r)
    tainted = [r for r in runs if prov[r][0] != SPLIT_OK]
    print(f"  split provenance: {len(runs) - len(tainted)} runs with --split, "
          f"{len(tainted)} without or unknown ({', '.join(tainted)})", file=sys.stderr)

    meta: dict[str, dict] = {}
    if not args.no_meta:
        print("reading run metadata ...", file=sys.stderr)
        for r in runs:
            meta[r] = run_meta(runs_dir / r)

    # ---- assets + images --------------------------------------------------- #
    out.mkdir(parents=True, exist_ok=True)
    (out / "assets").mkdir(exist_ok=True)
    (out / "assets" / "gallery.css").write_text(CSS)
    (out / "assets" / "gallery.js").write_text(JS)

    prefer_link = not args.copy
    if prefer_link:
        try:
            prefer_link = os.stat(runs_dir).st_dev == os.stat(out).st_dev
        except OSError:
            prefer_link = False
    modes = {"link": 0, "copy": 0}
    for f in figs:
        modes[link_or_copy(f.src, out / f.rel, prefer_link)] += 1
    print(f"  images: {modes['link']} hardlinked, {modes['copy']} copied", file=sys.stderr)

    thumb_n = thumb_bytes = 0
    if not args.no_thumbs:
        print(f"building thumbnails on {args.jobs} workers ...", file=sys.stderr)
        thumb_n, thumb_bytes = build_thumbs(figs, out, args.jobs)
        if thumb_n:
            print(f"  thumbnails: {thumb_n} webp, {fmt_bytes(thumb_bytes)} total "
                  f"({fmt_bytes(thumb_bytes / max(1, thumb_n))} each, against "
                  f"{fmt_bytes(total_bytes / len(figs))} per full PNG)", file=sys.stderr)

    pages = 0

    def write(relpath: str, text: str) -> None:
        nonlocal pages
        p = out / relpath
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        pages += 1

    def type_href(stem: str) -> str:
        return f"type/{stem}.html"

    def owner_href(owner: str, kind: str) -> str:
        return (f"cross/{owner.lstrip('_')}.html" if kind == "cross"
                else f"run/{owner}.html")

    foot_common = (
        f'{len(figs):,} figures from {len(runs)} runs and {len(crosses)} cross-run '
        f'directories &middot; captions from '
        f'<code>~/hudson/present/figure_catalog.json</code> &middot; '
        f'generated by <code>~/hudson/present/make_gallery.py</code> &middot; '
        f'sources under <code>~/hudson/runs</code>'
    )

    # ---- one page per figure type (all arms side by side) ------------------- #
    for stem, items in by_stem.items():
        rep = items[0]
        tainted_here = sorted({f.owner for f in items
                               if f.owner_kind == "run" and prov[f.owner][0] != SPLIT_OK})
        # the same stem can be documented differently in two cross-run
        # directories (_compare vs _compare_ablations). When that happens the
        # shared explanation would be wrong for half the page, so each card
        # carries its own instead.
        def cap_id(f: Fig):
            c = f.cap or {}
            return (c.get("title"), c.get("plots"), c.get("read_as"),
                    c.get("caveat"), c.get("source"))
        shared_cap = len({cap_id(f) for f in items}) == 1
        cards = []
        for f in items:
            sub = f.name + (f"  ·  {f.w}×{f.h}" if f.w else "")
            warn = (split_card_warn(prov[f.owner][0])
                    if f.owner_kind == "run" else "")
            cards.append(figure_card(f, 1, sub, owner_href(f.owner, f.owner_kind),
                                     heading=f.owner, warn=warn,
                                     full_caption=not shared_cap))
        note = ""
        if tainted_here:
            note = (f'<div class="warn"><b>Some arms on this page cannot be '
                    f'compared on generalisation</b><p>'
                    f'{E(", ".join(tainted_here))} '
                    f'{"was" if len(tainted_here) == 1 else "were"} trained without '
                    f'a held-out split, or cannot be confirmed to have had one, so '
                    f'any held-out, gap or retention number they show scores views '
                    f'they were fitted on. '
                    f'<a href="../glossary.html#split">What that means</a>.</p></div>')
        body = (
            f"<h1>{E(cap_title(rep))}</h1>"
            f'<p class="lede"><code>{E(stem)}</code> &middot; '
            f'{E(TOPICS.get(rep.topic, (rep.topic, ""))[0])} &middot; '
            f'{E(group_of(stem))} &middot; '
            f'<span class="num">{len(items)}</span> '
            f'{"instance" if len(items) == 1 else "instances"}'
            + (", one per arm of the campaign. "
               if all(f.owner_kind == "run" for f in items) else ". ")
            + ('The explanation below applies to all of them; '
               if shared_cap else
               'These instances are documented differently from one another, so '
               'each carries its own explanation; ')
            + 'click any figure for full resolution, or its heading for that '
              "arm&rsquo;s own page.</p>"
            + (caption_block(rep.cap, stem) if shared_cap else "")
            + f"{note}"
            + f'<div class="grid">{"".join(cards)}</div>'
        )
        write(type_href(stem), page(
            1, f"{cap_title(rep)} — {SITE_TITLE}",
            f'<a href="../types.html">figure types</a> / {E(stem)}',
            body, foot_common, "Filter arms (press /)", "types.html"))

    # ---- one page per run ---------------------------------------------------- #
    for r in runs:
        items = by_owner[r]
        m = meta.get(r, {})
        rs = m.get("run_start", {})
        re_ = m.get("run_end", {})
        state, evidence = prov[r]
        rows = []

        def row(k, v, num=True):
            if v not in (None, "", "--"):
                cls = " class='num'" if num else ""
                rows.append(f"<tr><th>{E(k)}</th><td{cls}>{v}</td></tr>")

        row("chunks", fmt_int(m["n_chunks"]) if m.get("n_chunks") else None)
        row("iters per chunk", fmt_int(m["iters"]) if m.get("iters") else None)
        row("total iterations", fmt_int(m["total_iters"]) if m.get("total_iters") else None)
        row("final Gaussians", fmt_int(re_["total_gaussians"]) if re_.get("total_gaussians") else None)
        row("wall clock", fmt_dur(re_.get("dur")) if re_.get("dur") else None)
        c0 = (m.get("chunks") or [{}])[0]
        row("rasterize mode", E(str(c0["rasterize_mode"])) if c0.get("rasterize_mode") else None,
            num=False)
        row("eps2d", c0.get("eps2d"))
        row("max scale", c0.get("max_scale"))
        row("outside weight", c0.get("outside_w"))
        row("views (live / held)",
            f"{fmt_int(c0['n_views_live'])} / {fmt_int(c0['n_views_held'])}"
            if c0.get("n_views_live") is not None else None)
        row("held-out split", {SPLIT_OK: "yes", SPLIT_NO: "no",
                               SPLIT_UNKNOWN: "unknown"}[state], num=False)
        row("GPU", E(str(rs["gpu_name"])) if rs.get("gpu_name") else None, num=False)
        row("torch / gsplat",
            f"{E(str(rs.get('torch','?')))} / {E(str(rs.get('gsplat','?')))}" if rs else None,
            num=False)
        table = f"<table class='meta'><tbody>{''.join(rows)}</tbody></table>" if rows else ""

        card_warn = split_card_warn(state)
        sections = []
        for grp in GROUP_ORDER:
            gi = [f for f in items if f.group == grp]
            if not gi:
                continue
            cards = []
            for f in gi:
                sub = f"{f.name}" + (f"  ·  {f.w}×{f.h}" if f.w else "")
                # only mark the figures the defect can actually distort
                w = card_warn if f.topic in ("generalisation", "quality") else ""
                cards.append(figure_card(f, 1, sub, type_href(f.stem), warn=w))
            sections.append(
                f'<section data-section><h2>{E(grp)} '
                f'<span class="count num">{len(gi)}</span></h2>'
                f'<div class="grid">{"".join(cards)}</div></section>')

        flagship_note = (
            " This is the flagship run: the full 1,142 m map, and the only run with "
            "a valid held-out measurement." if r == FLAGSHIP else "")
        body = (
            f"<h1>{E(r)}"
            + ('' if state == SPLIT_OK else ' <span class="badge">no held-out split</span>')
            + "</h1>"
            f'<p class="lede"><span class="num">{len(items)}</span> figures from this '
            f'run.{flagship_note} Every figure carries its explanation underneath; '
            f'click a figure for full resolution, or its heading to compare that '
            f'same figure across every arm.</p>'
            f"{split_banner(state, evidence, notices.get(r, ''))}"
            f"{table}"
            + "".join(sections)
        )
        write(owner_href(r, "run"), page(
            1, f"{r} — {SITE_TITLE}",
            f'<a href="../runs.html">runs</a> / {E(r)}',
            body, foot_common, "Filter figures (press /)", "runs.html"))

    # ---- one page per cross-run directory ------------------------------------ #
    for c in crosses:
        items = by_owner[c]
        sections = []
        for grp in GROUP_ORDER:
            gi = [f for f in items if f.group == grp]
            if not gi:
                continue
            cards = []
            for f in gi:
                sub = f"{f.name}" + (f"  ·  {f.w}×{f.h}" if f.w else "")
                cards.append(figure_card(f, 1, sub, type_href(f.stem)))
            sections.append(
                f'<section data-section><h2>{E(grp)} '
                f'<span class="count num">{len(gi)}</span></h2>'
                f'<div class="grid">{"".join(cards)}</div></section>')
        # only the directories whose figures actually put several arms on one
        # chart need the provenance banner; _visual and _render_audit do not
        aggregates = any(f.group.startswith(("Cross-run", "Ablation"))
                         for f in items)
        note = (f'<div class="warn"><b>These charts put arms of mixed provenance on '
                f'one axis</b><p>If a bar, point or curve here is labelled with one '
                f'of {E(", ".join(tainted))}, that arm had no held-out split (or '
                f'none that can be confirmed), so its held-out, gap and retention '
                f'values score views the model was fitted on and sit too high. Read '
                f'those arms on their training-view series only. '
                f'<a href="../glossary.html#split">Detail</a>.</p></div>'
                if (tainted and aggregates) else "")
        lede_tail = ("Each one already puts several arms on a single chart, so there "
                     "is one figure per metric rather than one per run."
                     if aggregates else
                     "These are rendered images rather than measurements; each "
                     "figure says underneath what it shows.")
        body = (
            f"<h1>{E(c)}</h1>"
            f'<p class="lede">Figures from '
            f"<code>~/hudson/runs/{E(c)}</code> &middot; "
            f'<span class="num">{len(items)}</span> figures. {lede_tail}</p>'
            f"{note}"
            + "".join(sections)
        )
        write(owner_href(c, "cross"), page(
            1, f"{c} — {SITE_TITLE}",
            f'<a href="../runs.html#cross">cross-run</a> / {E(c)}',
            body, foot_common, "Filter figures (press /)", "runs.html"))

    # ---- navigation axis: by topic ------------------------------------------- #
    stems_by_group: dict[str, list[str]] = defaultdict(list)
    for stem in by_stem:
        stems_by_group[group_of(stem)].append(stem)
    for v in stems_by_group.values():
        v.sort()

    def stem_item(s: str) -> str:
        reps = by_stem[s][0]
        plots = (reps.cap or {}).get("plots", "")
        hay = " ".join([s, cap_title(reps), reps.topic, group_of(s), plots[:200]]).lower()
        # topic pages live one level down, so the type link needs the prefix
        return (f'<a class="card" data-text="{E(hay)}" href="../{E(type_href(s))}">'
                f'<b>{E(cap_title(reps))}</b>'
                f'<span><code>{E(s)}</code> &middot; '
                f'<span class="n">{len(by_stem[s])}</span> '
                f'{"instance" if len(by_stem[s]) == 1 else "instances"}</span></a>')

    for t in TOPIC_ORDER:
        stems = sorted(by_topic.get(t, ()))
        if not stems:
            continue
        label, blurb = TOPICS[t]
        n = sum(len(by_stem[s]) for s in stems)
        body = (
            f"<h1>{E(label)}</h1>"
            f'<p class="lede">{E(blurb)}</p>'
            f'<p class="lede"><span class="num">{len(stems)}</span> figure types, '
            f'<span class="num">{n}</span> figures in total. Each card opens that '
            f'figure&rsquo;s own page, where it is explained once and then shown for '
            f'every arm of the campaign.</p>'
            f'<section data-section><div class="cards">'
            f'{"".join(stem_item(s) for s in stems)}</div></section>'
        )
        write(f"topic/{topic_slug(t)}.html", page(
            1, f"{label} — {SITE_TITLE}",
            f'<a href="../topics.html">topics</a> / {E(label)}',
            body, foot_common, "Filter figure types (press /)", "topics.html"))

    topic_cards = []
    for t in TOPIC_ORDER:
        stems = by_topic.get(t)
        if not stems:
            continue
        label, blurb = TOPICS[t]
        n = sum(len(by_stem[s]) for s in stems)
        topic_cards.append(
            f'<a class="card" data-text="{E((label + " " + blurb).lower())}" '
            f'href="topic/{topic_slug(t)}.html"><b>{E(label)} '
            f'<span class="n">{len(stems)}</span></b><span>{E(blurb)}</span></a>')
    write("topics.html", page(
        0, f"By topic — {SITE_TITLE}", "by topic",
        "<h1>By topic</h1>"
        '<p class="lede">The campaign&rsquo;s own subject taxonomy, taken from the '
        'figure catalog. Every figure type belongs to exactly one topic. This is the '
        'axis to use if you know what you want to know but not which figure answers '
        'it.</p>'
        f'<section data-section><div class="cards">{"".join(topic_cards)}</div></section>',
        foot_common, "Filter topics (press /)", "topics.html"))

    # ---- navigation axis: by run --------------------------------------------- #
    def run_li(r: str) -> str:
        m = meta.get(r, {})
        state = prov[r][0]
        bits = [r, str(len(by_owner[r]))]
        if m.get("n_chunks"):
            bits.append(f"{m['n_chunks']} chunks")
        if m.get("iters"):
            bits.append(f"{m['iters']} iters")
        if state != SPLIT_OK:
            bits.append("no split not comparable")
        cls = "flag" if r == FLAGSHIP else ""
        if state != SPLIT_OK:
            cls = (cls + " tainted").strip()
        mark = "" if state == SPLIT_OK else ' <span class="badge">no split</span>'
        return (f'<li data-text="{E(" ".join(bits).lower())}">'
                f'<a class="{cls}" href="{E(owner_href(r, "run"))}">{E(r)} '
                f'<span class="n">{len(by_owner[r])}</span>{mark}</a></li>')

    cross_lis = "".join(
        f'<li data-text="{E((c + " cross run comparison").lower())}">'
        f'<a href="{E(owner_href(c, "cross"))}">{E(c)} '
        f'<span class="n">{len(by_owner[c])}</span></a></li>'
        for c in crosses)
    run_lis = "".join(run_li(r) for r in runs)

    runs_body = (
        "<h1>By run</h1>"
        '<p class="lede">One page per arm of the campaign, with that run&rsquo;s '
        'figures grouped by subject and its launch configuration at the top. '
        f'<strong>{len(tainted)} of {len(runs)} runs</strong> were launched without a '
        'held-out split, or cannot be confirmed to have had one; those are marked '
        'and carry a warning banner. '
        '<a href="glossary.html#provenance">The provenance table</a> lists every '
        'run and the evidence.</p>'
        f'<section data-section id="runs"><h2>Runs '
        f'<span class="count num">{len(runs)}</span></h2>'
        f'<ul class="links">{run_lis}</ul></section>'
        f'<section data-section id="cross"><h2>Cross-run directories '
        f'<span class="count num">{len(crosses)}</span></h2>'
        f'<ul class="links">{cross_lis}</ul></section>')
    write("runs.html", page(0, f"By run — {SITE_TITLE}", "by run", runs_body,
                            foot_common, "Filter runs (press /)", "runs.html"))

    # ---- navigation axis: by figure type ------------------------------------- #
    type_sections = []
    for grp in GROUP_ORDER:
        stems = stems_by_group.get(grp)
        if not stems:
            continue
        lis = []
        for s in stems:
            rep = by_stem[s][0]
            hay = " ".join([s, cap_title(rep), grp, rep.topic]).lower()
            lis.append(
                f'<li data-text="{E(hay)}">'
                f'<a href="{E(type_href(s))}" title="{E(cap_title(rep))}">{E(pretty(s))} '
                f'<span class="n">{len(by_stem[s])}</span></a></li>')
        nfigs = sum(len(by_stem[s]) for s in stems)
        type_sections.append(
            f'<section data-section><h2>{E(grp)} '
            f'<span class="count num">{len(stems)} types · {nfigs} figures</span></h2>'
            f'<ul class="links">{"".join(lis)}</ul></section>')
    types_body = (
        "<h1>By figure type</h1>"
        '<p class="lede">One page per kind of figure, showing that figure for every '
        'arm side by side, explained once at the top. This is the axis to use when '
        'comparing runs. The leading number in a filename is only the order a figure '
        'was drawn in for that run and is not stable across runs, so figures are '
        'identified by the part after it.</p>'
        + "".join(type_sections))
    write("types.html", page(0, f"By figure type — {SITE_TITLE}", "by figure type",
                             types_body, foot_common,
                             "Filter figure types (press /)", "types.html"))

    # ---- glossary ------------------------------------------------------------ #
    write("glossary.html", page(0, f"Glossary — {SITE_TITLE}", "glossary",
                                glossary_body(preamble, runs, prov),
                                foot_common, None, "glossary.html"))

    # ---- landing page -------------------------------------------------------- #
    n_campaign = sum(1 for r in runs if has_manifest(runs_dir / r))
    n_legacy = len(runs) - n_campaign
    stats = "".join(f'<li class="stat"><span>{lab}</span><b>{val}</b></li>'
                    for lab, val in headline_stats(n_campaign, n_legacy))
    axis_cards = "".join([
        '<a class="card" href="topics.html"><b>By topic</b><span>Start here if you '
        'know the question but not the figure: image quality, generalisation, '
        'gaussian geometry, optimiser, telemetry, cross-run comparisons, '
        'ablations.</span></a>',
        '<a class="card" href="runs.html"><b>By run</b><span>One page per arm of the '
        f'campaign &mdash; {len(runs)} of them, plus {len(crosses)} cross-run '
        'directories. Read a single run end to end.</span></a>',
        '<a class="card" href="types.html"><b>By figure type</b><span>One page per '
        f'kind of figure &mdash; {len(by_stem)} of them &mdash; with every arm side '
        'by side under one explanation. Use this to compare runs.</span></a>',
        '<a class="card" href="glossary.html"><b>Glossary</b><span>Band coherence, '
        'retention, needles, anisotropy, the four frequency bands, and what '
        '&ldquo;held-out&rdquo; means here. Read this before reading a '
        'number.</span></a>',
    ])
    published = "".join(
        f'<li><a href="{E(url)}" rel="noopener">{E(label)}</a></li>'
        for label, url in PUBLISHED)

    hero = (
        '<section class="hero">'
        f"<h1>{SITE_TITLE} &mdash; figure gallery</h1>"
        "<p>A 1,142 m walk along the Hudson River Park esplanade in Manhattan was "
        "recorded with a LiDAR and camera rig, then reconstructed as a cloud of "
        "<strong>56,368,764 translucent 3D gaussians</strong> &mdash; a scene "
        "representation that renders photographs of a place from camera positions "
        "that were never photographed. Getting there took "
        f"<strong>{n_campaign} training runs</strong>; {n_legacy} earlier runs that "
        "predate the campaign are kept here too, each marked as not comparable. "
        "This site holds all "
        f"<strong>{len(figs):,}</strong> analysis figures from them, and explains "
        "every one in plain language: what is plotted, what the axes are, and what "
        "to conclude.</p>"
        "<p><strong>The headline.</strong> A stock 3D Gaussian Splatting pipeline was "
        "improved by <strong>+22.15% in band-2 coherence on genuinely unseen "
        "views</strong> (t = +3.93) by switching on three mechanisms that were "
        "already in the code and disabled: masked D-SSIM (+11.42%), Mip-Splatting "
        "antialiasing (+13.13%), and a 50:1 anisotropy clamp that cut "
        "<a href=\"glossary.html#needles\">needle artifacts</a> from 6.84% to 2.17% "
        "of all gaussians. None of it needed more compute, a better GPU, or more "
        "data. Auditing the machinery that was switched off produced far more than "
        "tuning the knobs that were on.</p>"
        "<p>Quality here is <a href=\"glossary.html#coherence\"><strong>band "
        "coherence</strong></a>, not PSNR: the share of the photograph&rsquo;s "
        "detail at a given feature size that the render reproduces <em>in the right "
        "place</em>. PSNR is near-blind to sharpness at this scale, and raw "
        "high-frequency power cannot tell real texture from streak artifacts. "
        "Measured that way, the final model keeps <span class=\"num\">87.3%</span> of "
        "8&ndash;16 px structure on cameras it never saw, but only "
        "<span class=\"num\">11.0%</span> of 1&ndash;2 px detail: coarse structure "
        "generalises, the finest texture is largely memorised. That gap, not the "
        "PSNR, is the result.</p>"
        "<p class=\"last\"><strong>Before comparing runs:</strong> "
        f"{len(tainted)} of the {len(runs)} runs were launched without a held-out "
        "split (or kept no manifest that proves one), so they were scored on views "
        "they had trained on. Their generalisation numbers are invalid and look far "
        "too good; their training-view numbers are fine. "
        "<strong>R5_full15k is the only run with a valid held-out measurement.</strong> "
        "Those runs are marked throughout and "
        "<a href=\"glossary.html#provenance\">listed with the evidence</a>.</p>"
        f'<ul class="stats">{stats}</ul>'
        "</section>")

    index_body = (
        hero
        + '<h2>Three ways in</h2>'
        + f'<div class="cards">{axis_cards}</div>'
        + f'<section data-section id="runs"><h2>Runs '
          f'<span class="count num">{len(runs)}</span></h2>'
          f'<ul class="links">{run_lis}</ul></section>'
        + f'<section data-section id="cross"><h2>Cross-run directories '
          f'<span class="count num">{len(crosses)}</span></h2>'
          f'<ul class="links">{cross_lis}</ul></section>'
        + '<h2>Published alongside this</h2>'
          f'<ul class="links">{published}</ul>'
    )
    write("index.html", page(0, f"{SITE_TITLE} — figure gallery", "overview",
                             index_body, foot_common,
                             "Filter runs (press /)", "index.html"))

    html_bytes = sum(p.stat().st_size for p in out.rglob("*.html"))
    site_bytes = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"\nwrote {pages} HTML pages ({fmt_bytes(html_bytes)}) to {out}", file=sys.stderr)
    if thumb_n:
        print(f"card images total {fmt_bytes(thumb_bytes)} against "
              f"{fmt_bytes(total_bytes)} of full-resolution PNG", file=sys.stderr)
    if modes["link"]:
        note = (f"{modes['link']} images hardlinked, so most of that is shared "
                f"with {runs_dir} rather than new bytes on disk")
    else:
        note = f"{modes['copy']} images copied, so that is all new bytes on disk"
    print(f"site apparent size {fmt_bytes(site_bytes)} ({note})", file=sys.stderr)
    print(f"captions: {documented} figures from the catalog, {undocumented} marked "
          f"undocumented", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
