#!/usr/bin/env python3
"""
make_gallery.py -- static, self-contained HTML gallery of every analysis figure
produced by the Hudson River Gaussian-splatting campaign.

Reads:   ~/hudson/runs/<RUN>/figs/*.png        (per-run figures)
         ~/hudson/runs/_<crossdir>/*.png       (cross-run comparison figures)
         ~/hudson/runs/<RUN>/train.jsonl       (run metadata, cheap prefix scan)
Writes:  ~/hudson/deliverables/figs_site/      (index.html + type/ + run/ + cross/ + img/)

Images are hardlinked when source and destination share a filesystem, else copied.
No CDN, no external JS, no webfonts -- the directory can be zipped and opened offline.

Usage:  ~/hudson/present/splatenv/bin/python ~/hudson/present/make_gallery.py [--out DIR] [--copy]
"""

from __future__ import annotations

import argparse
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

# A figure file is "<NNN>_<stem>.png". The numeric prefix is a per-run ordering
# index and is NOT stable across runs (the same stem has different numbers in
# different runs), so the stem is the identity of a figure *type*.
FIG_RE = re.compile(r"^(?P<num>\d+)_(?P<stem>.+)\.png$")

# The flagship run is pinned to the top of every ordering.
FLAGSHIP = "R5_full15k"


# --------------------------------------------------------------------------- #
# grouping
# --------------------------------------------------------------------------- #
# Ordered rules matched against the figure stem (first match wins). These were
# derived by inventorying the stems actually present on disk:
#   find ~/hudson/runs -path '*/figs/*.png' -printf '%f\n' \
#     | sed -E 's/^[0-9]+_//; s/\.png$//' | sort -u
# Anything unmatched lands in "Other" and is reported on stderr so the rules can
# be extended rather than silently losing a figure.
GROUP_RULES: list[tuple[str, str]] = [
    # --- per-run training figures -------------------------------------------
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
    # --- cross-run figures ---------------------------------------------------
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

# Display order for groups on the index page.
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


def pretty(stem: str) -> str:
    """Human label for a figure stem, without inventing meaning."""
    words = {
        "psnr": "PSNR", "ssim": "SSIM", "dssim": "DSSIM", "lpips": "LPIPS",
        "mae": "MAE", "l1": "L1", "gpu": "GPU", "gs": "GS", "lr": "LR",
        "sh": "SH", "pct": "percentiles", "hist": "histogram",
        "coh": "coherence", "rho": "rho", "pow": "power", "aniso": "anisotropy",
        "n": "n", "b1": "band 1", "b2": "band 2", "ss1": "SS1", "ss2": "SS2",
    }
    out = []
    for w in stem.split("_"):
        out.append(words.get(w, w))
    s = " ".join(out)
    return s[:1].upper() + s[1:]


# --------------------------------------------------------------------------- #
# discovery
# --------------------------------------------------------------------------- #
class Fig:
    __slots__ = ("src", "name", "num", "stem", "group", "owner", "owner_kind", "rel", "w", "h", "size")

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
        self.w = self.h = 0
        self.size = 0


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
            # cross-run directory: PNGs sit at its top level (siblings of .pdf)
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
    # chunk_start for the chunk it was retrying (observed in A1_antialiased and
    # E1_eval3d, where chunk 2 appears twice across two sessions). Key these by
    # chunk id so a retried chunk is counted once, keeping the last record --
    # that is the session that actually ran to completion. A genuinely resumed
    # run contributing *different* chunks is unaffected.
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
        # 'it' resets per chunk, so the campaign-wide step count is the sum.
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
/* Every colour is a custom property defined on :root, so light mode is the
   baseline and nothing is defined only inside a media query. */
:root {
  --bg: #fcfcfb;
  --surface: #ffffff;
  --surface-2: #f3f3f1;
  --border: #d9d9d4;
  --border-strong: #b4b4ad;
  --fg: #16160f;
  --fg-muted: #5d5d55;
  --fg-faint: #85857c;
  --accent: #1f4f7a;
  --accent-bg: #e7eef5;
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
  --fg-muted: #a6a6a0;
  --fg-faint: #80807a;
  --accent: #8ab6dd;
  --accent-bg: #1e2a35;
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
    --fg-muted: #a6a6a0;
    --fg-faint: #80807a;
    --accent: #8ab6dd;
    --accent-bg: #1e2a35;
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
.num, td.num, .meta td, .stat b { font-variant-numeric: tabular-nums; }

header {
  position: sticky; top: 0; z-index: 20;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  padding: .7rem 1.25rem;
}
.bar { display: flex; flex-wrap: wrap; gap: .75rem 1rem; align-items: baseline; }
.brand { font-weight: 650; letter-spacing: -.01em; margin-right: .25rem; }
.crumb { color: var(--fg-muted); font-size: .9rem; }
.crumb a { color: var(--accent); }
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
.spacer { flex: 1 1 auto; }

input[type="search"] {
  font: inherit; padding: .35rem .6rem; min-width: 16rem;
  color: var(--fg); background: var(--bg);
  border: 1px solid var(--border-strong); border-radius: 3px;
}
input[type="search"]:focus { outline: 2px solid var(--accent); outline-offset: 1px; }
button.theme {
  font: inherit; padding: .32rem .6rem; cursor: pointer;
  color: var(--fg); background: var(--surface-2);
  border: 1px solid var(--border-strong); border-radius: 3px;
}

main { padding: 1.25rem 1.25rem 4rem; max-width: 1800px; margin: 0 auto; }
h1 { font-size: 1.4rem; margin: .2rem 0 .3rem; letter-spacing: -.015em; }
h2 {
  font-size: 1rem; margin: 2rem 0 .6rem; padding-bottom: .3rem;
  border-bottom: 1px solid var(--border); letter-spacing: -.005em;
}
h2:first-of-type { margin-top: .8rem; }
.lede { color: var(--fg-muted); margin: 0 0 1rem; max-width: 62ch; }
.count { color: var(--fg-faint); font-weight: 400; font-variant-numeric: tabular-nums; }

.stats { display: flex; flex-wrap: wrap; gap: .5rem; margin: 0 0 1.25rem; padding: 0; list-style: none; }
.stat {
  background: var(--surface); border: 1px solid var(--border); border-radius: 3px;
  padding: .45rem .7rem; min-width: 7.5rem;
}
.stat span { display: block; color: var(--fg-faint); font-size: .76rem; text-transform: uppercase; letter-spacing: .04em; }
.stat b { font-size: 1.05rem; font-weight: 600; }

.links { display: flex; flex-wrap: wrap; gap: .4rem; margin: 0 0 .4rem; padding: 0; list-style: none; }
.links li a {
  display: inline-block; padding: .22rem .55rem;
  background: var(--surface); border: 1px solid var(--border); border-radius: 3px;
  font-size: .9rem;
}
.links li a:hover { background: var(--accent-bg); text-decoration: none; }
.links li a .n { color: var(--fg-faint); font-variant-numeric: tabular-nums; }
.links li a.flag { border-color: var(--border-strong); font-weight: 600; }

.grid {
  display: grid; gap: .85rem;
  grid-template-columns: repeat(auto-fill, minmax(340px, 1fr));
}
figure {
  margin: 0; background: var(--surface); border: 1px solid var(--border);
  border-radius: 3px; box-shadow: var(--shadow); overflow: hidden;
}
figure a { display: block; background: var(--img-bg); }
figure img { display: block; width: 100%; height: auto; }
figcaption {
  padding: .4rem .6rem .5rem; border-top: 1px solid var(--border);
  font-size: .85rem; line-height: 1.35;
}
figcaption .t { display: block; font-weight: 580; }
figcaption .s { display: block; color: var(--fg-faint); font-size: .78rem; font-variant-numeric: tabular-nums; }
figcaption a { text-decoration: none; }

table.meta { border-collapse: collapse; font-size: .87rem; margin: 0 0 1rem; }
table.meta th, table.meta td { text-align: left; padding: .22rem .9rem .22rem 0; vertical-align: top; }
table.meta th { color: var(--fg-faint); font-weight: 500; white-space: nowrap; }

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


def page(depth: int, title: str, crumb: str, body: str, foot: str,
         search_placeholder: str | None) -> str:
    up = "../" * depth
    search = ""
    if search_placeholder:
        search = (
            f'<input type="search" id="filter" placeholder="{E(search_placeholder)}" '
            f'aria-label="{E(search_placeholder)}" autocomplete="off" spellcheck="false">'
            f'<span class="crumb num" id="filter-count"></span>'
        )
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


def figure_card(f: Fig, depth: int, caption_title: str, caption_sub: str,
                link_href: str | None) -> str:
    up = "../" * depth
    src = up + f.rel
    dims = f' width="{f.w}" height="{f.h}"' if f.w and f.h else ""
    hay = " ".join([f.owner, f.stem, f.name, f.group, caption_title, caption_sub]).lower()
    title = E(caption_title)
    if link_href:
        title = f'<a href="{E(up + link_href)}">{title}</a>'
    return (
        f'<figure data-text="{E(hay)}">'
        f'<a href="{E(src)}" target="_blank" rel="noopener">'
        f'<img src="{E(src)}" alt="{E(caption_title)} -- {E(caption_sub)}" loading="lazy" decoding="async"{dims}>'
        f"</a>"
        f'<figcaption><span class="t">{title}</span>'
        f'<span class="s">{E(caption_sub)}</span></figcaption>'
        f"</figure>"
    )


# --------------------------------------------------------------------------- #
# build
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=RUNS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--copy", action="store_true", help="copy PNGs instead of hardlinking")
    ap.add_argument("--no-meta", action="store_true", help="skip the train.jsonl metadata scan")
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

    unmatched = sorted({f.stem for f in figs if f.group == "Other"})
    if unmatched:
        print(f"warning: {len(unmatched)} stem(s) fell through the grouping rules: "
              + ", ".join(unmatched), file=sys.stderr)

    by_stem: dict[str, list[Fig]] = defaultdict(list)
    by_owner: dict[str, list[Fig]] = defaultdict(list)
    for f in figs:
        by_stem[f.stem].append(f)
        by_owner[f.owner].append(f)
    for v in by_stem.values():
        v.sort(key=lambda f: (f.owner_kind != "run", run_sort_key(f.owner)))
    for v in by_owner.values():
        v.sort(key=lambda f: (f.num, f.name))

    total_bytes = sum(f.size for f in figs)
    print(f"  {len(figs)} figures, {len(runs)} runs, {len(crosses)} cross-run dirs, "
          f"{len(by_stem)} figure types, {fmt_bytes(total_bytes)}", file=sys.stderr)

    # metadata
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

    owner_kind = {f.owner: f.owner_kind for f in figs}
    foot_common = (
        f'{len(figs):,} figures from {len(runs)} runs and {len(crosses)} cross-run '
        f'directories &middot; generated by '
        f'<code>~/hudson/present/make_gallery.py</code> &middot; '
        f'sources under <code>~/hudson/runs</code>'
    )

    # ---- one page per figure type (all runs side by side) ------------------- #
    for stem, items in by_stem.items():
        cards = []
        for f in items:
            sub = f"{f.name}  ·  {f.w}×{f.h}" if f.w else f.name
            cards.append(figure_card(f, 1, f.owner, sub, owner_href(f.owner, f.owner_kind)))
        body = (
            f"<h1>{E(pretty(stem))}</h1>"
            f'<p class="lede"><code>{E(stem)}</code> &middot; '
            f'{E(group_of(stem))} &middot; '
            f'<span class="num">{len(items)}</span> '
            f'{"instance" if len(items) == 1 else "instances"}. '
            f"Each card is one arm of the campaign; click a figure for full size, "
            f"or a caption for that arm&rsquo;s own page.</p>"
            f'<div class="grid">{"".join(cards)}</div>'
        )
        write(type_href(stem), page(
            1, f"{pretty(stem)} — Hudson figure gallery",
            f'<a href="../index.html#types">figure types</a> / {E(stem)}',
            body, foot_common, "Filter arms (press /)"))

    # ---- one page per run --------------------------------------------------- #
    for r in runs:
        items = by_owner[r]
        m = meta.get(r, {})
        rs = m.get("run_start", {})
        re_ = m.get("run_end", {})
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
        row("GPU", E(str(rs["gpu_name"])) if rs.get("gpu_name") else None, num=False)
        row("torch / gsplat",
            f"{E(str(rs.get('torch','?')))} / {E(str(rs.get('gsplat','?')))}" if rs else None,
            num=False)
        table = f"<table class='meta'><tbody>{''.join(rows)}</tbody></table>" if rows else ""

        sections = []
        for grp in GROUP_ORDER:
            gi = [f for f in items if f.group == grp]
            if not gi:
                continue
            cards = [figure_card(f, 1, pretty(f.stem), f"{f.num:03d} · {f.name}", type_href(f.stem))
                     for f in gi]
            sections.append(
                f'<section data-section><h2>{E(grp)} '
                f'<span class="count">{len(gi)}</span></h2>'
                f'<div class="grid">{"".join(cards)}</div></section>')

        flagship_note = (" This is the flagship run." if r == FLAGSHIP else "")
        body = (
            f"<h1>{E(r)}</h1>"
            f'<p class="lede"><span class="num">{len(items)}</span> figures.'
            f"{flagship_note} Click a figure for full size, or a caption to compare "
            f"that figure across every arm.</p>"
            f"{table}"
            + "".join(sections)
        )
        write(owner_href(r, "run"), page(
            1, f"{r} — Hudson figure gallery",
            f'<a href="../index.html#runs">runs</a> / {E(r)}',
            body, foot_common, "Filter figures (press /)"))

    # ---- one page per cross-run directory ----------------------------------- #
    for c in crosses:
        items = by_owner[c]
        sections = []
        for grp in GROUP_ORDER:
            gi = [f for f in items if f.group == grp]
            if not gi:
                continue
            cards = [figure_card(f, 1, pretty(f.stem), f"{f.num:03d} · {f.name}", type_href(f.stem))
                     for f in gi]
            sections.append(
                f'<section data-section><h2>{E(grp)} '
                f'<span class="count">{len(gi)}</span></h2>'
                f'<div class="grid">{"".join(cards)}</div></section>')
        body = (
            f"<h1>{E(c)}</h1>"
            f'<p class="lede">Cross-run figures from '
            f"<code>~/hudson/runs/{E(c)}</code> &middot; "
            f'<span class="num">{len(items)}</span> figures. '
            f"Each one already aggregates multiple arms.</p>"
            + "".join(sections)
        )
        write(owner_href(c, "cross"), page(
            1, f"{c} — Hudson figure gallery",
            f'<a href="../index.html#cross">cross-run</a> / {E(c)}',
            body, foot_common, "Filter figures (press /)"))

    # ---- index -------------------------------------------------------------- #
    stems_by_group: dict[str, list[str]] = defaultdict(list)
    for stem in by_stem:
        stems_by_group[group_of(stem)].append(stem)
    for v in stems_by_group.values():
        v.sort()

    type_sections = []
    for grp in GROUP_ORDER:
        stems = stems_by_group.get(grp)
        if not stems:
            continue
        lis = []
        for s in stems:
            n = len(by_stem[s])
            lis.append(
                f'<li data-text="{E((s + " " + pretty(s) + " " + grp).lower())}">'
                f'<a href="{E(type_href(s))}">{E(pretty(s))} '
                f'<span class="n">{n}</span></a></li>')
        nfigs = sum(len(by_stem[s]) for s in stems)
        type_sections.append(
            f'<section data-section><h2>{E(grp)} '
            f'<span class="count">{len(stems)} types · {nfigs} figures</span></h2>'
            f'<ul class="links">{"".join(lis)}</ul></section>')

    run_lis = []
    for r in runs:
        m = meta.get(r, {})
        bits = [r, str(len(by_owner[r]))]
        if m.get("n_chunks"):
            bits.append(f"{m['n_chunks']} chunks")
        if m.get("iters"):
            bits.append(f"{m['iters']} iters")
        run_lis.append(
            f'<li data-text="{E(" ".join(bits).lower())}">'
            f'<a class="{"flag" if r == FLAGSHIP else ""}" href="{E(owner_href(r, "run"))}">'
            f'{E(r)} <span class="n">{len(by_owner[r])}</span></a></li>')

    cross_lis = [
        f'<li data-text="{E((c + " cross run comparison").lower())}">'
        f'<a href="{E(owner_href(c, "cross"))}">{E(c)} '
        f'<span class="n">{len(by_owner[c])}</span></a></li>'
        for c in crosses
    ]

    stats = "".join([
        f'<li class="stat"><span>figures</span><b>{len(figs):,}</b></li>',
        f'<li class="stat"><span>figure types</span><b>{len(by_stem):,}</b></li>',
        f'<li class="stat"><span>runs</span><b>{len(runs):,}</b></li>',
        f'<li class="stat"><span>cross-run dirs</span><b>{len(crosses):,}</b></li>',
        f'<li class="stat"><span>image bytes</span><b>{fmt_bytes(total_bytes)}</b></li>',
    ])

    body = (
        "<h1>Hudson River Gaussian splatting — figure gallery</h1>"
        f'<p class="lede">Every analysis figure from the campaign, navigable two ways: '
        f"by <strong>figure type</strong> (one page per type with all arms side by side, "
        f"for comparing arms) and by <strong>run</strong> (one page per arm with all its "
        f"figures, for reading a single run). The filter box searches whatever this page "
        f"lists; press <kbd>/</kbd> to focus it.</p>"
        f'<ul class="stats">{stats}</ul>'
        f'<section data-section id="runs"><h2>By run '
        f'<span class="count">{len(runs)} arms</span></h2>'
        f'<ul class="links">{"".join(run_lis)}</ul></section>'
        f'<section data-section id="cross"><h2>Cross-run comparisons '
        f'<span class="count">{len(crosses)} directories</span></h2>'
        f'<ul class="links">{"".join(cross_lis)}</ul></section>'
        f'<h2 id="types">By figure type</h2>'
        + "".join(type_sections)
    )
    write("index.html", page(0, "Hudson River Gaussian splatting — figure gallery",
                             "index", body, foot_common,
                             "Filter runs and figure types (press /)"))

    site_bytes = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"\nwrote {pages} HTML pages to {out}", file=sys.stderr)
    if modes["link"]:
        note = (f"{modes['link']} images hardlinked, so most of that is shared "
                f"with {runs_dir} rather than new bytes on disk")
    else:
        note = f"{modes['copy']} images copied, so that is all new bytes on disk"
    print(f"site apparent size {fmt_bytes(site_bytes)} ({note})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
