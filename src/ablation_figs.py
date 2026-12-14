#!/usr/bin/env python3
"""Ablation figure set: what each variable changed, and by how much.

The existing _compare_ablations figures are per-metric bar charts across arms.
They answer "which arm scored highest". They do NOT answer the question the
campaign exists to answer, which is "what did each LEVER do, and is that effect
distinguishable from noise". Every figure here is built on the PAIRED per-view
difference against that arm's own control, because the between-view variance is
far larger than the effects being chased and an unpaired bar chart hides that.

Colours are the dataviz reference palette, used unchanged.
Re-runnable: arms that have not finished are skipped, not faked.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RUNS = '/home/asas_labs/hudson/runs'
OUT = f'{RUNS}/_ablation_effects'

# dataviz reference palette (validated instance; values used unchanged)
C_GOOD, C_CRIT, C_WARN = '#0ca30c', '#d03b3b', '#fab219'
C_S1, C_S2, C_S3, C_S4 = '#2a78d6', '#eb6834', '#1baf7a', '#eda100'
INK, INK2, INK3 = '#0b0b0b', '#52514e', '#8a8984'
SURF = '#fcfcfb'

BASE = 'S0_outside000'
SHIPPED = 'N3_best50'

# (arm, label, control). Order = the story, not alphabetical.
ARMS = [
    ('S1_outside005',   'supervise outside mask 0.05',      BASE),
    ('S2_outside020',   'supervise outside mask 0.20',      BASE),
    ('G1_appgrid8',     'appearance grid 8x8',              BASE),
    ('L1_lrdecay',      'position LR decay 100x',           BASE),
    ('M1_ssimmasked',   'masked D-SSIM',                    BASE),
    ('A1_antialiased',  'Mip-Splatting antialiasing',       BASE),
    ('A2_aa_outside005','antialiasing + sky 0.05',          BASE),
    ('L2_aa_lrdecay',   'antialiasing + LR decay',          BASE),
    ('N2_aa_aniso20',   'antialiasing + aniso 20:1',        BASE),
    ('N1_aa_aniso50',   'antialiasing + aniso 50:1',        BASE),
    ('N4_best20',       'masked SSIM + AA + aniso 20:1',    BASE),
    ('M2_all_winners',  'masked SSIM + AA + LR decay',      BASE),
    ('N3_best50',       'masked SSIM + AA + aniso 50:1',    BASE),
    ('P1_sh3',          'SH degree 3',                      SHIPPED),
    ('P2_aniso75',      'aniso bound 75:1',                 SHIPPED),
    ('P3_depth04',      'depth weight 0.04',                SHIPPED),
    ('P4_depth16',      'depth weight 0.16',                SHIPPED),
    ('P5_depth32',      'depth weight 0.32',                SHIPPED),
    ('Q1_disc03',       'silhouette cull 0.3 m',            SHIPPED),
    ('Q2_disc10',       'silhouette cull 1.0 m',            SHIPPED),
    ('Q3_dilate5',      'support dilate 5',                 SHIPPED),
    ('Q4_expopa15',     'export opacity 0.15',              SHIPPED),
    ('D1_grow4e4',      'densify threshold 4e-4',           SHIPPED),
    ('D2_grow2e4',      'densify threshold 2e-4',           SHIPPED),
    ('W1_stacked',      'P1+P4+Q4 stacked',                 SHIPPED),
]
METRICS = [('b2_high_coh', 'band-2 coherence', True),
           ('psnr', 'PSNR (dB)', True),
           ('ssim', 'SSIM', True),
           ('lpips', 'LPIPS (lower better)', False)]


def load(run):
    p = f'{RUNS}/{run}/summary.json'
    return json.load(open(p)) if os.path.exists(p) else None


def val(d, k):
    """summary.json stores some metrics as {'mean':..,'std':..} and others bare."""
    v = d.get(k)
    if isinstance(v, dict):
        return v.get('mean')
    return v if isinstance(v, (int, float)) else None


def views(run, key):
    p = f'{RUNS}/{run}/views.jsonl'
    out = {}
    if not os.path.exists(p):
        return out
    for line in open(p):
        line = line.strip()
        if not line:
            continue
        try:
            j = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not j.get('skipped') and j.get(key) is not None:
            out[j['view']] = j[key]
    return out


def paired(run, ctrl, key):
    """Paired difference + 95% CI. None when either side is missing."""
    A, B = views(run, key), views(ctrl, key)
    both = sorted(set(A) & set(B))
    if len(both) < 8:
        return None
    d = np.array([A[v] - B[v] for v in both], float)
    se = d.std(ddof=1) / np.sqrt(len(d))
    base = np.mean([B[v] for v in both])
    return dict(n=len(d), mean=float(d.mean()), se=float(se),
                t=float(d.mean() / se) if se > 0 else np.nan,
                ci=1.96 * float(se), base=float(base))


def style(ax):
    ax.set_facecolor(SURF)
    ax.grid(True, axis='x', color='#e6e5e1', lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color('#d6d5d1')
    ax.tick_params(colors=INK2, labelsize=9, length=0)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(f'{OUT}/{name}.{ext}', dpi=200, bbox_inches='tight',
                    facecolor=SURF)
    plt.close(fig)
    print(f'  {name}')


def fig_effects(key, label, higher_better, idx):
    """Master figure: paired effect per lever, with 95% CI, sorted."""
    rows = []
    for run, lab, ctrl in ARMS:
        r = paired(run, ctrl, key)
        if r is None or r['base'] == 0:
            continue
        pct = 100.0 * r['mean'] / abs(r['base'])
        ci = 100.0 * r['ci'] / abs(r['base'])
        rows.append((lab, pct, ci, r['t'], ctrl, run))
    if not rows:
        return
    rows.sort(key=lambda x: x[1])
    labs = [f"{r[0]}" for r in rows]
    vals = np.array([r[1] for r in rows])
    cis = np.array([r[2] for r in rows])
    ts = np.array([r[3] for r in rows])

    def colour(v, t):
        good = (v > 0) if higher_better else (v < 0)
        if abs(t) < 2:
            return C_WARN
        return C_GOOD if good else C_CRIT

    cols = [colour(v, t) for v, t in zip(vals, ts)]
    fig, ax = plt.subplots(figsize=(9.5, 0.33 * len(rows) + 1.9))
    style(ax)
    y = np.arange(len(rows))
    ax.barh(y, vals, xerr=cis, color=cols, height=0.62, zorder=3,
            error_kw=dict(ecolor=INK3, elinewidth=1.1, capsize=2.5))
    ax.axvline(0, color=INK2, lw=1.1, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels(labs, fontsize=9, color=INK)
    ax.set_xlabel(f'paired change in {label}  (% of control, 95% CI)',
                  fontsize=9.5, color=INK2)
    span = max(abs(vals).max() + cis.max(), 1.0)
    for yi, (v, c, t) in enumerate(zip(vals, cis, ts)):
        off = (c + span * 0.02) * (1 if v >= 0 else -1)
        ax.text(v + off, yi, f'{v:+.2f}%  t={t:+.1f}', va='center',
                ha='left' if v >= 0 else 'right', fontsize=7.8, color=INK2)
    # Asymmetric limits: leave room for the label on whichever side each bar
    # points, instead of padding both sides to the largest magnitude.
    lo = min(0.0, (vals - cis).min())
    hi = max(0.0, (vals + cis).max())
    pad_l = span * 0.34 if lo < 0 else span * 0.02
    pad_r = span * 0.34 if hi > 0 else span * 0.02
    ax.set_xlim(lo - pad_l, hi + pad_r)
    # pad clears the subtitle; the note sits between title and plot, not on it
    ax.set_title(f'What each lever changed: {label}', fontsize=12,
                 color=INK, loc='left', pad=30, weight='bold')
    note = ('green = real improvement (|t|>2)    red = real regression    '
            'amber = indistinguishable from noise')
    ax.text(0, 1.012, note, transform=ax.transAxes, fontsize=8.2, color=INK3,
            va='bottom')
    save(fig, f'{idx:03d}_effect_{key}')


# Arms worth naming even when they sit in the crowded near-zero cluster.
HIGHLIGHT = {'N3_best50', 'P1_sh3', 'P4_depth16', 'Q4_expopa15', 'P2_aniso75',
             'D1_grow4e4', 'D2_grow2e4', 'W1_stacked', 'P5_depth32'}


def fig_tradeoff(xkey, xlabel, idx, name, zoom=None):
    """Coherence gain against a cost. One axis each -- never dual-axis."""
    pts = []
    for run, lab, ctrl in ARMS:
        d = load(run)
        c = paired(run, ctrl, 'b2_high_coh')
        if d is None or c is None or c['base'] == 0:
            continue
        gs = d.get('gaussian_stats') or {}
        if xkey == 'needle':
            x = 100.0 * (gs.get('frac_needle_50') or 0)
        else:
            lp = paired(run, ctrl, 'lpips')
            if lp is None:
                continue
            x = 100.0 * lp['mean'] / abs(lp['base'])
        pts.append((x, 100.0 * c['mean'] / abs(c['base']), lab, c['t'], run))
    if not pts:
        return
    if zoom is not None:
        pts = [p for p in pts if abs(p[1]) <= zoom]
        if not pts:
            return
    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    style(ax)
    ax.grid(True, axis='y', color='#e6e5e1', lw=0.8)
    # Selective labels. Naming all 25 arms collides illegibly in the cluster
    # around zero, so label the ones that carry the argument: anything with a
    # visible effect, plus the arms under active consideration.
    thresh = 2.0 if zoom is None else 0.0
    side = 1
    for x, y, lab, t, run in pts:
        col = C_GOOD if (y > 0 and abs(t) >= 2) else (C_CRIT if y < 0 and abs(t) >= 2 else C_WARN)
        ax.scatter([x], [y], s=74, color=col, zorder=3,
                   edgecolor=SURF, linewidth=1.6)
        if abs(y) >= thresh or run in HIGHLIGHT:
            side = -side
            ax.annotate(lab, (x, y), fontsize=7.6, color=INK2,
                        xytext=(8, 5 * side), textcoords='offset points')
    ax.axhline(0, color=INK2, lw=1.0)
    if xkey == 'needle':
        ctl = load(SHIPPED)
        if ctl:
            v = 100.0 * ((ctl.get('gaussian_stats') or {}).get('frac_needle_50') or 0)
            ax.axvline(v, color=INK3, lw=1.0, ls='--')
            ax.text(v, ax.get_ylim()[1], ' shipped config', fontsize=7.6,
                    color=INK3, va='top')
    ax.set_xlabel(xlabel, fontsize=9.5, color=INK2)
    ax.set_ylabel('paired change in band-2 coherence (%)', fontsize=9.5, color=INK2)
    ttl = name + ('' if zoom is None else f'  -- zoom: |effect| < {zoom:g}%')
    ax.set_title(ttl, fontsize=12, color=INK, loc='left', pad=12, weight='bold')
    save(fig, f'{idx:03d}_tradeoff_{xkey}' + ('' if zoom is None else '_zoom'))


def fig_bands(idx):
    """Coherence across spatial-frequency bands -- where the gain actually sits."""
    keys = [('b1_veryhigh_coh', '1-2 px'), ('b2_high_coh', '2-4 px'),
            ('b3_mid_coh', '4-8 px'), ('b4_low_coh', '8-16 px')]
    show = [(BASE, 'baseline (S0)', C_S1), ('M1_ssimmasked', 'masked D-SSIM', C_S3),
            ('A1_antialiased', 'antialiasing', C_S4), (SHIPPED, 'shipped (N3)', C_S2)]
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    style(ax)
    ax.grid(True, axis='y', color='#e6e5e1', lw=0.8)
    x = np.arange(len(keys))
    for run, lab, col in show:
        d = load(run)
        if not d:
            continue
        ys = [val(d, k) for k, _ in keys]
        if any(v is None for v in ys):
            continue
        ax.plot(x, ys, color=col, lw=2.0, marker='o', ms=8,
                mec=SURF, mew=1.6, zorder=3, label=lab)
        ax.annotate(lab, (x[-1], ys[-1]), xytext=(8, 0),
                    textcoords='offset points', fontsize=8.4, color=col,
                    va='center')
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in keys])
    ax.set_xlabel('spatial frequency band (feature size)', fontsize=9.5, color=INK2)
    ax.set_ylabel('coherence  rho^2 * var(render)/var(photo)', fontsize=9.5, color=INK2)
    ax.set_xlim(-0.25, len(keys) - 0.35)
    ax.legend(frameon=False, fontsize=8.6, labelcolor=INK2, loc='upper left')
    ax.set_title('Where the gain sits: coherence by frequency band',
                 fontsize=12, color=INK, loc='left', pad=12, weight='bold')
    save(fig, f'{idx:03d}_bands_by_config')


def fig_paired_dist(idx):
    """Per-view paired deltas: why a 1% mean can still be real."""
    show = [('M1_ssimmasked', BASE, 'masked D-SSIM'),
            ('A1_antialiased', BASE, 'antialiasing'),
            (SHIPPED, BASE, 'shipped (N3)'),
            ('P1_sh3', SHIPPED, 'SH degree 3'),
            ('P4_depth16', SHIPPED, 'depth 0.16'),
            ('Q4_expopa15', SHIPPED, 'export opa 0.15')]
    data, labs, ts = [], [], []
    for run, ctrl, lab in show:
        A, B = views(run, 'b2_high_coh'), views(ctrl, 'b2_high_coh')
        both = sorted(set(A) & set(B))
        if len(both) < 8:
            continue
        d = np.array([A[v] - B[v] for v in both])
        se = d.std(ddof=1) / np.sqrt(len(d))
        data.append(d)
        labs.append(lab)
        ts.append(d.mean() / se if se > 0 else np.nan)
    if not data:
        return
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    style(ax)
    ax.grid(True, axis='y', color='#e6e5e1', lw=0.8)
    rng = np.random.default_rng(0)
    for i, (d, t) in enumerate(zip(data, ts)):
        col = C_GOOD if t >= 2 else (C_CRIT if t <= -2 else C_WARN)
        ax.scatter(np.full(len(d), i) + rng.uniform(-.13, .13, len(d)), d,
                   s=22, color=col, alpha=0.55, zorder=3, edgecolor='none')
        ax.plot([i - .26, i + .26], [d.mean()] * 2, color=INK, lw=2.2, zorder=4)
    # t labels go on ONE row, placed after every series is drawn. Reading
    # get_ylim() inside the loop put them at whatever the limit happened to be
    # at that moment, so they stepped up the figure and collided with the
    # subtitle.
    ax.margins(y=0.14)
    ymax = ax.get_ylim()[1]
    for i, t in enumerate(ts):
        ax.text(i, ymax, f't={t:+.1f}', ha='center', va='top',
                fontsize=8.4, color=INK2)
    ax.axhline(0, color=INK2, lw=1.1)
    ax.set_xticks(range(len(labs)))
    ax.set_xticklabels(labs, fontsize=8.6)
    ax.set_ylabel('per-view change in band-2 coherence', fontsize=9.5, color=INK2)
    ax.set_title('Every held-out view, paired against its control',
                 fontsize=12, color=INK, loc='left', pad=30, weight='bold')
    ax.text(0, 1.012, 'black bar = mean. Pairing removes between-view variance, '
            'which is why small means survive.', transform=ax.transAxes,
            fontsize=8, color=INK3)
    save(fig, f'{idx:03d}_paired_per_view')


def fig_saturation(idx):
    """Does more compute still buy anything -- on each config."""
    fig, ax = plt.subplots(figsize=(9.0, 5.4))
    style(ax)
    ax.grid(True, axis='y', color='#e6e5e1', lw=0.8)
    n_series = 0
    for run, lab, col in [('X1_sat30k', 'bare config (X1)', C_S1),
                          ('X2_sat30k_win', 'shipped config (X2)', C_S2)]:
        p = f'{RUNS}/{run}/train.jsonl'
        if not os.path.exists(p):
            continue
        it, coh = [], []
        for line in open(p):
            line = line.strip()
            if not line:
                continue
            try:
                j = json.loads(line)
            except json.JSONDecodeError:
                continue
            if j.get('kind') == 'probe_holdout' and j.get('b2_coh') is not None:
                it.append(j['it'])
                coh.append(j['b2_coh'])
        if len(it) < 10:
            continue
        o = np.argsort(it)
        it, coh = np.array(it)[o], np.array(coh)[o]
        ax.plot(it, coh, color=col, lw=1.0, alpha=0.35, zorder=2)
        k = 5
        sm = np.convolve(coh, np.ones(k) / k, mode='valid')
        ax.plot(it[k - 1:], sm, color=col, lw=2.2, zorder=3, label=lab)
        ax.annotate(lab, (it[-1], sm[-1]), xytext=(8, 0),
                    textcoords='offset points', fontsize=8.4, color=col, va='center')
        n_series += 1
    if n_series == 0:
        plt.close(fig)
        return
    for v in (15000, 30000):
        ax.axvline(v, color=INK3, lw=1.0, ls='--', zorder=1)
        ax.text(v, ax.get_ylim()[0], f' {v//1000}k', fontsize=7.8, color=INK3)
    ax.set_xlabel('training iteration', fontsize=9.5, color=INK2)
    ax.set_ylabel('held-out band-2 coherence', fontsize=9.5, color=INK2)
    # One series is already named by its direct label and the title; a legend
    # box would just repeat it. Two series earn one.
    if n_series >= 2:
        ax.legend(frameon=False, fontsize=8.6, labelcolor=INK2, loc='lower right')
    ax.set_title('Saturation: is compute still the limit?', fontsize=12,
                 color=INK, loc='left', pad=30, weight='bold')
    ax.text(0, 1.012, 'faint line = raw probes, bold = 5-probe mean. The 15k/30k '
            'rules are R5\'s two candidate budgets.', transform=ax.transAxes,
            fontsize=8, color=INK3)
    save(fig, f'{idx:03d}_saturation')



# ---------------------------------------------------------------------------
# Figures for the frequency-domain findings (s27, s30, s33, s34)
# ---------------------------------------------------------------------------
BANDS4 = [('b1_veryhigh_coh', '1-2 px'), ('b2_high_coh', '2-4 px'),
          ('b3_mid_coh', '4-8 px'), ('b4_low_coh', '8-16 px')]


def fig_spectrum(idx):
    """Render energy / photo energy by feature size -- where the gap lives."""
    bands = [(1, 2, '>640'), (2, 4, '320-640'), (4, 8, '160-320'),
             (8, 16, '80-160'), (16, 32, '40-80'), (32, 64, '20-40'),
             (64, 128, '10-20'), (128, 256, '5-10'), (256, 510, '2.5-5')]
    show = [(BASE, 'baseline (S0)', C_S1), (SHIPPED, 'shipped (N3)', C_S2),
            ('P5_depth32', 'N3 + depth 0.32', C_S3)]
    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    style(ax)
    ax.grid(True, axis='y', color='#e6e5e1', lw=0.8)
    x = np.arange(len(bands))
    plotted = 0
    for run, lab, col in show:
        d = load(run)
        if not d or 'spectrum_photo' not in d:
            continue
        P = np.array(d['spectrum_photo'])
        R = np.array(d['spectrum_render'])
        y = [R[lo:hi].sum() / max(P[lo:hi].sum(), 1e-12) for lo, hi, _ in bands]
        ax.plot(x, y, color=col, lw=2.0, marker='o', ms=7, mec=SURF, mew=1.5,
                zorder=3, label=lab)
        plotted += 1
    if not plotted:
        plt.close(fig)
        return
    ax.axhline(1.0, color=INK2, lw=1.2, ls='--', zorder=2)
    ax.text(len(bands) - 0.5, 1.0, ' parity with the photograph', fontsize=8,
            color=INK2, va='bottom', ha='right')
    ax.set_yscale('log')
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, _, n in bands], rotation=30, ha='right')
    ax.set_xlabel('feature size (pixels)', fontsize=9.5, color=INK2)
    ax.set_ylabel('render energy / photo energy', fontsize=9.5, color=INK2)
    ax.legend(frameon=False, fontsize=8.6, labelcolor=INK2, loc='lower left')
    ax.set_title('Where the remaining gap is', fontsize=12, color=INK,
                 loc='left', pad=30, weight='bold')
    ax.text(0, 1.012, 'below 1 the render is missing structure; above 1 it has '
            'energy the photograph does not (artifact)', transform=ax.transAxes,
            fontsize=8, color=INK3, va='bottom')
    save(fig, f'{idx:03d}_spectrum_deficit')


def fig_ceiling(idx):
    """Our coherence against what warping a real photograph achieves."""
    import glob
    cl = []
    for f in sorted(glob.glob('/home/asas_labs/hudson/present/ceiling_*.json')):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        # ceiling.py keys bands WITHOUT the _coh suffix the summaries use
        if all(b[:-4] in d for b, _ in BANDS4):
            cl.append((d.get('nsrc', '?'), d))
    if not cl:
        return
    fig, ax = plt.subplots(figsize=(9.0, 5.6))
    style(ax)
    ax.grid(True, axis='y', color='#e6e5e1', lw=0.8)
    x = np.arange(len(BANDS4))
    for nsrc, d in sorted(cl):
        ax.plot(x, [d[b[:-4]]['coh'] for b, _ in BANDS4], color=INK3, lw=1.6,
                ls='--', marker='s', ms=6, mec=SURF, mew=1.2, zorder=3,
                label=f'warp of a real photo ({nsrc} src)' if nsrc == 1 else None)
    for run, lab, col in [(SHIPPED, 'shipped (N3)', C_S2),
                          ('P5_depth32', 'N3 + depth 0.32', C_S3)]:
        d = load(run)
        if not d:
            continue
        ax.plot(x, [val(d, b) for b, _ in BANDS4], color=col, lw=2.2,
                marker='o', ms=8, mec=SURF, mew=1.5, zorder=4, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in BANDS4])
    ax.set_xlabel('spatial frequency band', fontsize=9.5, color=INK2)
    ax.set_ylabel('coherence with the held-out photograph', fontsize=9.5,
                  color=INK2)
    ax.legend(frameon=False, fontsize=8.4, labelcolor=INK2, loc='upper left')
    ax.set_title('We beat the warp ceiling at every band', fontsize=12,
                 color=INK, loc='left', pad=30, weight='bold')
    ax.text(0, 1.012, 'dashed = a real photograph reprojected into the held-out '
            'view through our LiDAR geometry', transform=ax.transAxes,
            fontsize=8, color=INK3, va='bottom')
    save(fig, f'{idx:03d}_vs_ceiling')


def fig_depth_curve(idx):
    """depth_w was constant at 0.08 for the whole project. It was mis-set."""
    arms = [(0.04, 'P3_depth04'), (0.08, SHIPPED), (0.16, 'P4_depth16'),
            (0.32, 'P5_depth32'), (0.64, 'P6_depth64')]
    pts = [(w, load(r)) for w, r in arms if load(r)]
    if len(pts) < 3:
        return
    metrics = [('psnr', 'PSNR (dB)', C_S1), ('ssim', 'SSIM', C_S3),
               ('lpips', 'LPIPS (lower better)', C_S2)]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3))
    for ax, (k, lab, col) in zip(axes, metrics):
        style(ax)
        ax.grid(True, axis='y', color='#e6e5e1', lw=0.8)
        w = [p[0] for p in pts]
        y = [val(p[1], k) for p in pts]
        ax.plot(w, y, color=col, lw=2.2, marker='o', ms=8, mec=SURF, mew=1.5,
                zorder=3)
        ax.axvline(0.08, color=INK3, lw=1.2, ls='--', zorder=2)
        ax.text(0.08, ax.get_ylim()[1], ' project default', fontsize=7.8,
                color=INK3, va='top')
        ax.set_xscale('log', base=2)
        ax.set_xticks(w)
        ax.set_xticklabels([f'{v:g}' for v in w])
        ax.set_xlabel('--depth_w', fontsize=9.5, color=INK2)
        ax.set_title(lab, fontsize=10, color=INK, loc='left', weight='bold')
    fig.suptitle('The depth weight was never varied, and 0.08 was mis-set',
                 fontsize=12, color=INK, x=0.012, ha='left', weight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save(fig, f'{idx:03d}_depth_curve')


def fig_supersample(idx):
    """Render-side: supersampling, measured on held-out views."""
    base = '/home/asas_labs/hudson/runs/_render_audit/ss'
    if not os.path.isdir(base):
        return
    facs = []
    for n in (1, 2, 3, 4):
        p = f'{base}/ss{n}.summary.json'
        if os.path.exists(p):
            facs.append((n, json.load(open(p))))
    if len(facs) < 2:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.4, 4.6))
    style(a1); style(a2)
    a1.grid(True, axis='y', color='#e6e5e1', lw=0.8)
    a2.grid(True, axis='y', color='#e6e5e1', lw=0.8)
    x = np.arange(len(BANDS4))
    cols = [C_S1, C_S2, C_S3, C_S4]
    for (n, d), c in zip(facs, cols):
        a1.plot(x, [val(d, b) for b, _ in BANDS4], color=c, lw=2.0, marker='o',
                ms=7, mec=SURF, mew=1.4, zorder=3, label=f'{n*n} samples/px')
    a1.set_xticks(x); a1.set_xticklabels([n for _, n in BANDS4])
    a1.set_xlabel('spatial frequency band', fontsize=9.5, color=INK2)
    a1.set_ylabel('coherence', fontsize=9.5, color=INK2)
    a1.legend(frameon=False, fontsize=8.4, labelcolor=INK2)
    a1.set_title('Coherence by band', fontsize=10, color=INK, loc='left',
                 weight='bold')
    ns = [n * n for n, _ in facs]
    a2.plot(ns, [val(d, 'lpips') for _, d in facs], color=C_S2, lw=2.2,
            marker='o', ms=8, mec=SURF, mew=1.5, zorder=3)
    a2.set_xlabel('samples per output pixel (= render cost)', fontsize=9.5,
                  color=INK2)
    a2.set_ylabel('LPIPS (lower is better)', fontsize=9.5, color=INK2)
    a2.set_title('Perceptual distance vs render cost', fontsize=10, color=INK,
                 loc='left', weight='bold')
    fig.suptitle('Supersampling: a render-side gain that costs no training',
                 fontsize=12, color=INK, x=0.012, ha='left', weight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save(fig, f'{idx:03d}_supersampling')


def main():
    os.makedirs(OUT, exist_ok=True)
    print(f'ablation figures -> {OUT}')
    i = 1
    for key, label, hb in METRICS:
        fig_effects(key, label, hb, i)
        i += 1
    fig_tradeoff('needle', 'needle fraction (>50:1 anisotropy, % of gaussians)',
                 i, 'Coherence against the artifact it can buy'); i += 1
    fig_tradeoff('needle', 'needle fraction (>50:1 anisotropy, % of gaussians)',
                 i, 'Coherence against the artifact it can buy', zoom=5); i += 1
    fig_tradeoff('lpips', 'paired change in LPIPS (%, lower is better)',
                 i, 'Coherence against perceptual distance'); i += 1
    fig_tradeoff('lpips', 'paired change in LPIPS (%, lower is better)',
                 i, 'Coherence against perceptual distance', zoom=5); i += 1
    fig_bands(i); i += 1
    fig_paired_dist(i); i += 1
    fig_saturation(i); i += 1
    fig_spectrum(i); i += 1
    fig_ceiling(i); i += 1
    fig_depth_curve(i); i += 1
    fig_supersample(i); i += 1
    n = len([f for f in os.listdir(OUT) if f.endswith('.png')])
    print(f'{n} figures written')


if __name__ == '__main__':
    main()
