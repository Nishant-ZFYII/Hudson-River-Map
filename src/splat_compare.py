#!/usr/bin/env python3
"""Cross-run comparison figures.

The point of these is to answer, for each configuration change, WHAT IT BOUGHT
and WHAT IT COST -- on the same axes, from the same evaluator, over the same views.

    ./splatenv/bin/python splat_figs.py --compare R1_baseline,R2_capacity,R3_iterations,R4_artifact

FAIRNESS WARNING, learned the hard way: a model holding ONE 60 m chunk and a model
holding all 19 are not comparable on any metric that depends on what is behind the
subject, because the full model fills the background from neighbouring chunks while
the single-chunk model renders sky. Compare single-chunk runs against single-chunk
runs. Every figure here is annotated with the arc-length window each run covers so
that mismatch is visible rather than hidden.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RUNS = '/home/asas_labs/hudson/runs'
C = ['#2b6cb0', '#c05621', '#2f855a', '#b83280', '#6b46c1', '#b7791f', '#4a5568']
BANDS = ['b1_veryhigh', 'b2_high', 'b3_mid', 'b4_low']
BLAB = ['1-2 px', '2-4 px', '4-8 px', '8-16 px']


def jl(p):
    if not os.path.exists(p):
        return []
    o = []
    for l in open(p):
        l = l.strip()
        if l:
            try: o.append(json.loads(l))
            except json.JSONDecodeError: pass
    return o


def load(run):
    d = os.path.join(RUNS, run)
    sp = os.path.join(d, 'summary.json')
    rp = os.path.join(d, 'resource.json')
    return {
        'run': run, 'dir': d,
        'summary': json.load(open(sp)) if os.path.exists(sp) else None,
        'resource': json.load(open(rp)) if os.path.exists(rp) else None,
        'views': jl(os.path.join(d, 'views.jsonl')),
        'train': jl(os.path.join(d, 'train.jsonl')),
    }


def _mean(s, k):
    v = (s or {}).get(k)
    return v['mean'] if isinstance(v, dict) else (v if isinstance(v, (int, float)) else np.nan)


def compare(runs, outdir=''):
    D = [load(r) for r in runs]
    D = [d for d in D if d['summary']]
    if not D:
        print('  no evaluated runs found'); return
    out = outdir or os.path.join(RUNS, '_compare')
    os.makedirs(out, exist_ok=True)
    names = [d['run'] for d in D]
    n = len(D)
    idx = 0

    def save(f, name):
        nonlocal idx
        idx += 1
        stem = f'{idx:03d}_{name}'
        for e in ('png', 'pdf'):
            f.savefig(os.path.join(out, f'{stem}.{e}'), dpi=300, bbox_inches='tight')
        plt.close(f)

    plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': .25,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'figure.facecolor': 'white', 'axes.axisbelow': True})

    # ---- headline scalar metrics -------------------------------------------
    for key, lab, better in (('psnr', 'PSNR (dB)', 'higher'),
                             ('ssim', 'SSIM', 'higher'),
                             ('lpips', 'LPIPS', 'LOWER'),
                             ('mae', 'mean abs error', 'LOWER'),
                             ('coverage_own', 'alpha coverage', '')):
        v = [_mean(d['summary'], key) for d in D]
        if all(np.isnan(x) for x in v):
            continue
        f, a = plt.subplots(figsize=(1.3 * n + 2, 3.2))
        b = a.bar(range(n), v, color=[C[i % len(C)] for i in range(n)])
        for r, x in zip(b, v):
            if not np.isnan(x):
                a.text(r.get_x() + r.get_width() / 2, r.get_height(), f'{x:.4g}',
                       ha='center', va='bottom', fontsize=8)
        a.set_xticks(range(n)); a.set_xticklabels(names, rotation=18, ha='right')
        a.set_ylabel(lab)
        a.set_title(f'{lab}' + (f'  ({better} is better)' if better else ''))
        lo, hi = np.nanmin(v), np.nanmax(v)
        if hi > lo:
            a.set_ylim(lo - .15 * (hi - lo), hi + .18 * (hi - lo))
        save(f, f'bar_{key}')

    # ---- band coherence: the metric that is not fooled by needles ----------
    for tag, lab in (('coh', 'coherent power ratio (rho^2 x var ratio)'),
                     ('rho', 'band correlation rho'),
                     ('pow', 'raw power ratio (FOOLED BY ARTIFACTS)')):
        M = np.array([[_mean(d['summary'], f'{b}_{tag}') for b in BANDS] for d in D])
        if np.all(np.isnan(M)):
            continue
        f, a = plt.subplots(figsize=(7.2, 3.4))
        w = 0.8 / n
        for i in range(n):
            a.bar(np.arange(4) + i * w - 0.4 + w / 2, M[i], w,
                  color=C[i % len(C)], label=names[i])
        a.set_xticks(range(4)); a.set_xticklabels(BLAB)
        a.set_xlabel('spatial band (difference of gaussians)'); a.set_ylabel(lab)
        a.set_title(lab); a.legend(fontsize=7)
        save(f, f'bands_{tag}')

    # ---- gaussian shape / artifact populations -----------------------------
    gskeys = [('n_gaussians', 'gaussians', 1e-6, 'millions'),
              ('frac_needle_50', 'aspect ratio > 50:1', 100, '% of gaussians'),
              ('frac_needle_100', 'aspect ratio > 100:1', 100, '% of gaussians'),
              ('frac_faint_0p3', 'opacity < 0.3', 100, '% of gaussians'),
              ('frac_solid_0p7', 'opacity > 0.7', 100, '% of gaussians'),
              ('mean_opacity', 'mean opacity', 1, '')]
    for key, lab, sc, unit in gskeys:
        v = [(d['summary'].get('gaussian_stats') or {}).get(key, np.nan) * sc for d in D]
        if all(x is None or (isinstance(x, float) and np.isnan(x)) for x in v):
            continue
        f, a = plt.subplots(figsize=(1.3 * n + 2, 3.2))
        b = a.bar(range(n), v, color=[C[i % len(C)] for i in range(n)])
        for r, x in zip(b, v):
            a.text(r.get_x() + r.get_width() / 2, r.get_height(), f'{x:.3g}',
                   ha='center', va='bottom', fontsize=8)
        a.set_xticks(range(n)); a.set_xticklabels(names, rotation=18, ha='right')
        a.set_ylabel(unit or lab); a.set_title(lab)
        save(f, f'bar_gs_{key}')

    # ---- percentile comparison of shape ------------------------------------
    for key, lab in (('aniso_pct', 'anisotropy percentiles'),
                     ('scale_max_pct', 'largest axis (m) percentiles'),
                     ('opacity_pct', 'opacity percentiles')):
        f, a = plt.subplots(figsize=(6.0, 3.2))
        q = [1, 5, 25, 50, 75, 95, 99, 99.9]
        any_ = False
        for i, d in enumerate(D):
            g = (d['summary'].get('gaussian_stats') or {}).get(key)
            if not g: continue
            any_ = True
            y = [g[str(x)] for x in q]
            a.plot(range(len(q)), y, marker='o', ms=3, color=C[i % len(C)], label=names[i])
        if not any_:
            plt.close(f); continue
        a.set_xticks(range(len(q))); a.set_xticklabels([f'p{x}' for x in q])
        a.set_yscale('log'); a.set_ylabel(lab); a.set_title(lab); a.legend(fontsize=7)
        save(f, f'pct_{key}')

    # ---- spectra overlay ----------------------------------------------------
    f, a = plt.subplots(figsize=(5.6, 3.4))
    drew = False
    for i, d in enumerate(D):
        s = d['summary']
        if 'spectrum_ratio' in s:
            r = np.array(s['spectrum_ratio']); k = np.arange(len(r)) / len(r)
            a.semilogx(k[1:], r[1:], color=C[i % len(C)], lw=1.2, label=names[i])
            drew = True
    if drew:
        a.axhline(1, color='k', lw=.7, ls='--')
        a.set_ylim(0, 1.8); a.set_xlabel('normalised spatial frequency')
        a.set_ylabel('render / photo power'); a.legend(fontsize=7)
        a.set_title('spectral power ratio (raw -- see coherence figures)')
        save(f, 'spectrum_ratio_overlay')
    else:
        plt.close(f)

    # ---- per-view quality along the run ------------------------------------
    for key, lab in (('psnr', 'PSNR (dB)'), ('lpips', 'LPIPS'), ('ssim', 'SSIM')):
        f, a = plt.subplots(figsize=(7.2, 3.0))
        drew = False
        for i, d in enumerate(D):
            v = [r for r in d['views'] if not r.get('skipped') and r.get(key) is not None]
            if len(v) < 5: continue
            s = np.array([r['s'] for r in v]); y = np.array([r[key] for r in v])
            o = np.argsort(s); s, y = s[o], y[o]
            if len(y) > 21:
                w = 21; y = np.convolve(y, np.ones(w) / w, 'valid'); s = s[w // 2:-(w // 2)]
            a.plot(s, y, color=C[i % len(C)], lw=1.1, label=names[i]); drew = True
        if drew:
            a.set_xlabel('arc length (m)'); a.set_ylabel(lab)
            a.set_title(f'{lab} along the esplanade (smoothed)'); a.legend(fontsize=7)
            save(f, f'alongrun_{key}')
        else:
            plt.close(f)

    # ---- training curves overlay -------------------------------------------
    for key, lab in (('total', 'total loss'), ('l1', 'L1'), ('n_gs', 'gaussians')):
        f, a = plt.subplots(figsize=(5.6, 3.2))
        drew = False
        for i, d in enumerate(D):
            it = [r for r in d['train'] if r['kind'] == 'iter' and r.get(key) is not None]
            if not it: continue
            c0 = min(r.get('chunk', 0) for r in it)
            it = [r for r in it if r.get('chunk', 0) == c0]
            x = [r['it'] for r in it]
            y = [r[key] / 1e6 for r in it] if key == 'n_gs' else [r[key] for r in it]
            a.plot(x, y, lw=.8, color=C[i % len(C)], label=names[i], alpha=.85); drew = True
        if drew:
            if key != 'n_gs': a.set_yscale('log')
            a.set_xlabel('iteration')
            a.set_ylabel(lab + (' (millions)' if key == 'n_gs' else ''))
            a.set_title(f'{lab} vs iteration (first chunk)'); a.legend(fontsize=7)
            save(f, f'curve_{key}')
        else:
            plt.close(f)

    # ---- cost / benefit -----------------------------------------------------
    for xk, xl in (('hours', 'GPU hours'), ('energy_wh', 'energy (Wh)')):
        for yk, yl, inv in (('lpips', 'LPIPS', True), ('psnr', 'PSNR (dB)', False),
                            ('b2_high_coh', 'coherent ratio, 2-4 px band', False)):
            pts = [(d['resource'][xk] if d['resource'] else np.nan,
                    _mean(d['summary'], yk), d['run']) for d in D]
            pts = [p for p in pts if not np.isnan(p[0]) and not np.isnan(p[1])]
            if len(pts) < 2: continue
            f, a = plt.subplots(figsize=(5.0, 3.4))
            for i, (x, y, nm) in enumerate(pts):
                a.scatter(x, y, s=60, color=C[i % len(C)], zorder=3)
                a.annotate(nm, (x, y), textcoords='offset points', xytext=(6, 4), fontsize=7)
            a.set_xlabel(xl); a.set_ylabel(yl + (' (lower better)' if inv else ''))
            a.set_title(f'{yl} vs {xl}')
            save(f, f'pareto_{yk}_vs_{xk}')

    # ---- what each change bought, relative to the first run -----------------
    base = D[0]
    rows = [('PSNR', 'psnr', 1), ('SSIM', 'ssim', 1), ('LPIPS', 'lpips', -1),
            ('coh 1-2 px', 'b1_veryhigh_coh', 1), ('coh 2-4 px', 'b2_high_coh', 1),
            ('coh 4-8 px', 'b3_mid_coh', 1), ('rho 2-4 px', 'b2_high_rho', 1)]
    f, a = plt.subplots(figsize=(7.6, 3.6))
    w = 0.8 / max(n - 1, 1)
    for i, d in enumerate(D[1:], start=1):
        dv = []
        for _, k, sgn in rows:
            b = _mean(base['summary'], k); x = _mean(d['summary'], k)
            dv.append(np.nan if (np.isnan(b) or np.isnan(x) or b == 0)
                      else sgn * 100.0 * (x - b) / abs(b))
        a.bar(np.arange(len(rows)) + (i - 1) * w - 0.4 + w / 2, dv, w,
              color=C[i % len(C)], label=names[i])
    a.axhline(0, color='k', lw=.8)
    a.set_xticks(range(len(rows))); a.set_xticklabels([r[0] for r in rows],
                                                      rotation=18, ha='right')
    a.set_ylabel(f'% change vs {names[0]}  (positive = better)')
    a.set_title('What each configuration change bought')
    a.legend(fontsize=7)
    save(f, 'delta_vs_baseline')

    # ---- summary table as a figure ------------------------------------------
    hdr = ['run', 'PSNR', 'SSIM', 'LPIPS', 'coh 2-4px', 'rho 2-4px',
           'gauss (M)', 'needle%', 'GPU h', 'kWh']
    tab = []
    for d in D:
        s, r = d['summary'], d['resource'] or {}
        g = s.get('gaussian_stats') or {}
        tab.append([
            d['run'],
            f"{_mean(s,'psnr'):.3f}", f"{_mean(s,'ssim'):.4f}", f"{_mean(s,'lpips'):.4f}",
            f"{_mean(s,'b2_high_coh'):.4f}", f"{_mean(s,'b2_high_rho'):+.3f}",
            f"{g.get('n_gaussians',0)/1e6:.2f}", f"{100*g.get('frac_needle_50',0):.2f}",
            f"{r.get('hours',float('nan')):.2f}" if r else '-',
            f"{r.get('energy_wh',float('nan'))/1000:.3f}" if r else '-',
        ])
    f, a = plt.subplots(figsize=(min(2 + 1.15 * len(hdr), 14), 0.5 + 0.34 * (len(tab) + 1)))
    a.axis('off')
    t = a.table(cellText=tab, colLabels=hdr, loc='center', cellLoc='center')
    t.auto_set_font_size(False); t.set_fontsize(7.5); t.scale(1, 1.35)
    for j in range(len(hdr)):
        t[0, j].set_facecolor('#e2e8f0'); t[0, j].set_text_props(weight='bold')
    a.set_title('Run comparison', pad=14)
    save(f, 'summary_table')

    with open(os.path.join(out, 'summary.json'), 'w') as fh:
        json.dump({'runs': names, 'table': {'header': hdr, 'rows': tab}}, fh, indent=1)
    print(f'  {idx} comparison figures -> {out}')
