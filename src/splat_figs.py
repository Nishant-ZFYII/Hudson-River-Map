#!/usr/bin/env python3
"""Figure generation for Hudson splat runs.

Reads whatever exists for a run and draws every figure it has data for:

    runs/<RUN>/train.jsonl   training dynamics   (written from inside the loop)
    runs/<RUN>/gpu.jsonl     device telemetry    (1 Hz daemon)
    runs/<RUN>/views.jsonl   per-view quality    (post-hoc, splat_eval.py)
    runs/<RUN>/summary.json  aggregates + spectra

    ./splatenv/bin/python splat_figs.py --run R5_full15k
    ./splatenv/bin/python splat_figs.py --compare R1_baseline,R3_iterations,R5_full15k

Every figure is written as BOTH .png (300 dpi, for reading) and .pdf (vector, for
a paper). Missing inputs are skipped with a note rather than crashing, so this can
be run against a half-finished run to watch it progress.
"""
import argparse, json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

RUNS = '/home/asas_labs/hudson/runs'

plt.rcParams.update({
    'figure.dpi': 110, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
    'legend.fontsize': 8, 'axes.grid': True, 'grid.alpha': 0.25,
    'axes.spines.top': False, 'axes.spines.right': False,
    'figure.facecolor': 'white', 'axes.axisbelow': True,
})
C = ['#2b6cb0', '#c05621', '#2f855a', '#b83280', '#6b46c1', '#b7791f', '#4a5568']


def jl(path):
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass            # a torn final line after kill -9; everything before is good
    return out


class Fig:
    def __init__(self, outdir, idx=0):
        self.d = outdir
        os.makedirs(outdir, exist_ok=True)
        self.n = idx
        self.made = []

    def save(self, fig, name, title=None):
        self.n += 1
        stem = f'{self.n:03d}_{name}'
        for ext in ('png', 'pdf'):
            fig.savefig(os.path.join(self.d, f'{stem}.{ext}'))
        plt.close(fig)
        self.made.append(stem)
        return stem


def ax_new(w=5.2, h=3.2):
    f, a = plt.subplots(figsize=(w, h))
    return f, a


# ----------------------------------------------------------- training --
def training_figs(F, recs, run):
    it = [r for r in recs if r['kind'] == 'iter']
    if not it:
        return
    chunks = sorted({r.get('chunk', 0) for r in it})
    g = lambda rs, k: np.array([r[k] for r in rs if r.get(k) is not None], float)

    # global iteration index so multi-chunk runs read as one timeline
    for r in it:
        r['_gi'] = chunks.index(r.get('chunk', 0)) * 1e6 + r['it']

    # 1-4 loss components
    for key, lab in (('l1', 'L1'), ('dssim', 'D-SSIM'), ('depth', 'depth'),
                     ('total', 'total loss')):
        rs = [r for r in it if r.get(key) is not None and r[key] > 0]
        if not rs:
            continue
        f, a = ax_new()
        for i, c in enumerate(chunks):
            s = [r for r in rs if r.get('chunk') == c]
            if s:
                a.plot([r['it'] for r in s], [r[key] for r in s], lw=.7,
                       color=C[i % len(C)], alpha=.8,
                       label=f'chunk {c}' if len(chunks) <= 8 else None)
        a.set_xlabel('iteration'); a.set_ylabel(lab); a.set_yscale('log')
        a.set_title(f'{run}: {lab} vs iteration')
        if 1 < len(chunks) <= 8:
            a.legend(ncol=2)
        F.save(f, f'loss_{key}')

    # 5 all components together, one chunk
    c0 = chunks[0]
    rs = [r for r in it if r.get('chunk') == c0]
    if rs:
        f, a = ax_new()
        for i, (key, lab) in enumerate((('l1', 'L1'), ('dssim', 'D-SSIM'),
                                        ('depth', 'depth'), ('total', 'total'))):
            v = [r.get(key) for r in rs]
            if any(x is not None for x in v):
                a.plot([r['it'] for r in rs], v, lw=.8, color=C[i], label=lab, alpha=.85)
        a.set_yscale('log'); a.set_xlabel('iteration'); a.set_ylabel('loss')
        a.set_title(f'{run}: loss components (chunk {c0})'); a.legend()
        F.save(f, 'loss_components')

    # 6 gaussian count
    f, a = ax_new()
    for i, c in enumerate(chunks):
        s = [r for r in it if r.get('chunk') == c]
        if s:
            a.plot([r['it'] for r in s], [r['n_gs'] / 1e6 for r in s], lw=1.1,
                   color=C[i % len(C)], label=f'chunk {c}' if len(chunks) <= 8 else None)
    a.set_xlabel('iteration'); a.set_ylabel('gaussians (millions)')
    a.set_title(f'{run}: model size vs iteration')
    if 1 < len(chunks) <= 8:
        a.legend(ncol=2)
    F.save(f, 'n_gaussians')

    # 7 throughput
    f, a = ax_new()
    for i, c in enumerate(chunks):
        s = [r for r in it if r.get('chunk') == c and r.get('wall')]
        if len(s) > 20:
            w = np.array([r['wall'] for r in s]); i_ = np.array([r['it'] for r in s])
            k = 50
            d = (i_[k:] - i_[:-k]) / np.maximum(w[k:] - w[:-k], 1e-9)
            a.plot(i_[k:], d, lw=.8, color=C[i % len(C)])
    a.set_xlabel('iteration'); a.set_ylabel('iterations / s')
    a.set_title(f'{run}: training throughput')
    F.save(f, 'throughput')

    # 8-9 densification
    gr = [r for r in recs if r['kind'] == 'refine_grow']
    pr = [r for r in recs if r['kind'] == 'refine_prune']
    if gr:
        f, a = ax_new()
        x = [r['it'] for r in gr]
        a.bar(x, [r['n_dupli'] for r in gr], width=60, color=C[0], label='duplicated')
        a.bar(x, [r['n_split'] for r in gr], width=60,
              bottom=[r['n_dupli'] for r in gr], color=C[1], label='split')
        if pr:
            a.bar([r['it'] for r in pr], [-r['n_prune'] for r in pr], width=60,
                  color=C[3], label='pruned')
        a.axhline(0, color='k', lw=.6)
        a.set_xlabel('iteration'); a.set_ylabel('gaussians')
        a.set_title(f'{run}: densification events')
        a.legend()
        F.save(f, 'densification_events')

        f, a = ax_new()
        a.plot(x, np.cumsum([r['n_dupli'] for r in gr]), color=C[0], label='cum. duplicated')
        a.plot(x, np.cumsum([r['n_split'] for r in gr]), color=C[1], label='cum. split')
        if pr:
            a.plot([r['it'] for r in pr], np.cumsum([r['n_prune'] for r in pr]),
                   color=C[3], label='cum. pruned')
        a.set_xlabel('iteration'); a.set_ylabel('cumulative gaussians')
        a.set_title(f'{run}: cumulative densification'); a.legend()
        F.save(f, 'densification_cumulative')

    # 10-14 distributions over time
    ds = [r for r in recs if r['kind'] == 'dist']
    if ds:
        q = [1, 5, 25, 50, 75, 95, 99, 99.9]
        for key, lab, logy in (('opacity_pct', 'opacity', False),
                               ('scale_max_pct', 'largest axis (m)', True),
                               ('aniso_pct', 'anisotropy (max/min axis)', True)):
            if key not in ds[0]:
                continue
            f, a = ax_new()
            X = [r['it'] for r in ds]
            P = np.array([r[key] for r in ds])
            for j in range(P.shape[1]):
                a.plot(X, P[:, j], lw=.9, color=plt.cm.viridis(j / (P.shape[1] - 1)),
                       label=f'p{q[j]}')
            if logy:
                a.set_yscale('log')
            a.set_xlabel('iteration'); a.set_ylabel(lab)
            a.set_title(f'{run}: {lab} percentiles'); a.legend(ncol=2, fontsize=7)
            F.save(f, f'dist_{key}')

        f, a = ax_new()
        for i, (key, lab) in enumerate((('frac_needle_50', 'aspect > 50:1'),
                                        ('frac_needle_100', 'aspect > 100:1'),
                                        ('frac_faint_0p3', 'opacity < 0.3'),
                                        ('frac_solid_0p7', 'opacity > 0.7'))):
            if key in ds[0]:
                a.plot([r['it'] for r in ds], [100 * r[key] for r in ds],
                       color=C[i], lw=1.1, label=lab)
        a.set_xlabel('iteration'); a.set_ylabel('% of gaussians')
        a.set_title(f'{run}: artifact populations'); a.legend()
        F.save(f, 'artifact_populations')

        # histogram evolution as a heatmap
        for key, lab, ext in (('aniso_hist', 'log10 anisotropy', (0, 4)),
                              ('opacity_hist', 'opacity', (0, 1)),
                              ('scale_max_hist', 'log10 largest axis (m)', (-4, 0))):
            if key not in ds[0]:
                continue
            M = np.array([r[key] for r in ds], float)
            M = M / np.maximum(M.sum(1, keepdims=True), 1)
            f, a = ax_new(5.6, 3.2)
            im = a.imshow(M.T, aspect='auto', origin='lower', cmap='magma',
                          extent=[ds[0]['it'], ds[-1]['it'], ext[0], ext[1]],
                          norm=matplotlib.colors.LogNorm(vmin=1e-5, vmax=M.max()))
            f.colorbar(im, ax=a, label='fraction')
            a.set_xlabel('iteration'); a.set_ylabel(lab); a.grid(False)
            a.set_title(f'{run}: {lab} distribution over training')
            F.save(f, f'heat_{key}')

    # 15 gradient norms
    gd = [r for r in recs if r['kind'] == 'grad']
    if gd:
        keys = [k for k in gd[0] if k.startswith('gnorm_')]
        f, a = ax_new()
        for i, k in enumerate(keys):
            a.plot([r['it'] for r in gd], [r.get(k) for r in gd], lw=.9,
                   color=C[i % len(C)], label=k.replace('gnorm_', ''))
        a.set_yscale('log'); a.set_xlabel('iteration'); a.set_ylabel('gradient L2 norm')
        a.set_title(f'{run}: gradient norms by parameter group'); a.legend(ncol=2)
        F.save(f, 'gradient_norms')

    # 16 memory
    mm = [r for r in recs if r['kind'] == 'mem']
    if mm:
        f, a = ax_new()
        a.plot([r['it'] for r in mm], [r['alloc_mib'] / 1024 for r in mm],
               color=C[0], label='allocated')
        a.plot([r['it'] for r in mm], [r['reserved_mib'] / 1024 for r in mm],
               color=C[1], label='reserved')
        a.plot([r['it'] for r in mm], [r['max_alloc_mib'] / 1024 for r in mm],
               color=C[2], ls='--', label='peak allocated')
        a.set_xlabel('iteration'); a.set_ylabel('GiB')
        a.set_title(f'{run}: torch CUDA memory'); a.legend()
        F.save(f, 'torch_memory')

    # 17 wall time per chunk
    ce = [r for r in recs if r['kind'] == 'chunk_end']
    if len(ce) > 1:
        f, a = ax_new()
        a.bar([r['chunk'] for r in ce], [r['dur'] / 60 for r in ce], color=C[0])
        a.set_xlabel('chunk'); a.set_ylabel('minutes')
        a.set_title(f'{run}: training time per chunk')
        a.xaxis.set_major_locator(MaxNLocator(integer=True))
        F.save(f, 'time_per_chunk')

        f, a = ax_new()
        a.bar([r['chunk'] for r in ce], [r['n_exported'] / 1e6 for r in ce],
              color=C[0], label='exported')
        a.bar([r['chunk'] for r in ce],
              [(r['n_total'] - r['n_exported']) / 1e6 for r in ce],
              bottom=[r['n_exported'] / 1e6 for r in ce], color='#cbd5e0',
              label='trained but outside core')
        a.set_xlabel('chunk'); a.set_ylabel('gaussians (millions)')
        a.set_title(f'{run}: exported vs trained per chunk'); a.legend()
        a.xaxis.set_major_locator(MaxNLocator(integer=True))
        F.save(f, 'gaussians_per_chunk')

    # 18 chunk scene statistics
    cs = [r for r in recs if r['kind'] == 'chunk_start']
    if len(cs) > 1:
        f, a = ax_new()
        a.bar([r['chunk'] for r in cs], [100 * r['support'] for r in cs], color=C[2])
        a.set_xlabel('chunk'); a.set_ylabel('% of pixels supervised')
        a.set_title(f'{run}: support-mask coverage per chunk')
        a.xaxis.set_major_locator(MaxNLocator(integer=True))
        F.save(f, 'support_per_chunk')

        f, a = ax_new()
        a2 = a.twinx()
        a.bar([r['chunk'] for r in cs], [r['n_views'] for r in cs], color=C[0], alpha=.8)
        a2.plot([r['chunk'] for r in cs], [r['n_seeds'] / 1e6 for r in cs],
                color=C[1], marker='o', ms=3)
        a.set_xlabel('chunk'); a.set_ylabel('views', color=C[0])
        a2.set_ylabel('seed gaussians (M)', color=C[1]); a2.grid(False)
        a.set_title(f'{run}: views and seeds per chunk')
        F.save(f, 'views_seeds_per_chunk')

    # probe curves: quality as a function of iteration, train vs held out.
    # These are the only figures that can answer "did 15,000 iterations need
    # 15,000?", and the gap between the two curves is the over-fitting signal.
    for metric, lab in (('psnr', 'probe PSNR (dB)'), ('b1_coh', 'coherent ratio 1-2 px'),
                        ('b2_coh', 'coherent ratio 2-4 px'), ('coverage', 'alpha coverage')):
        f, a = ax_new(5.6, 3.2)
        drew = False
        for i, tag in enumerate(('train', 'trainpm', 'holdout', 'block')):
            pr = [r for r in recs if r['kind'] == f'probe_{tag}'
                  and r.get(metric) is not None]
            if not pr:
                continue
            for j, c in enumerate(sorted({r.get('chunk', 0) for r in pr})):
                sub = [r for r in pr if r.get('chunk', 0) == c]
                a.plot([r['it'] for r in sub], [r[metric] for r in sub],
                       color=C[i], lw=1.0, alpha=.85 if j == 0 else .35,
                       label=tag if j == 0 else None)
                drew = True
        if not drew:
            plt.close(f); continue
        a.set_xlabel('iteration'); a.set_ylabel(lab)
        a.set_title(f'{run}: {lab} vs iteration'); a.legend()
        F.save(f, f'probe_{metric}')

    # The gap MUST be trainpm (not train) vs holdout: probe_train is scored on
    # the support mask with refined poses and fitted exposure, probe_holdout on
    # the raw mask with raw poses and none. Differencing those measures the
    # conventions, not generalisation, and the bias grows with training.
    pt = [r for r in recs if r['kind'] == 'probe_trainpm'] or \
         [r for r in recs if r['kind'] == 'probe_train']
    ph = [r for r in recs if r['kind'] == 'probe_holdout']
    if pt and ph:
        f, a = ax_new(5.6, 3.0)
        for c in sorted({r.get('chunk', 0) for r in pt}):
            A = {r['it']: r['psnr'] for r in pt if r.get('chunk', 0) == c}
            B = {r['it']: r['psnr'] for r in ph if r.get('chunk', 0) == c}
            xs = sorted(set(A) & set(B))
            if len(xs) > 1:
                a.plot(xs, [A[x] - B[x] for x in xs], lw=1.0, color=C[0], alpha=.7)
        a.axhline(0, color='k', lw=.7)
        a.set_xlabel('iteration'); a.set_ylabel('train PSNR - held-out PSNR (dB)')
        a.set_title(f'{run}: generalisation gap vs iteration')
        F.save(f, 'probe_generalisation_gap')

    # bloom lives in the pixels every masked metric discards, so measure it there
    ao = [r for r in recs if r['kind'] in ('probe_train', 'probe_holdout')
          and r.get('alpha_outside_support') is not None]
    if ao:
        f, a = ax_new(5.6, 3.0)
        for i, tag in enumerate(('trainpm', 'holdout', 'block')):
            sub = [r for r in ao if r['kind'] == f'probe_{tag}']
            if sub:
                a.plot([r['it'] for r in sub],
                       [r['alpha_outside_support'] for r in sub],
                       color=C[i], lw=1.0, label=tag)
        a.set_xlabel('iteration'); a.set_ylabel('mean alpha outside support mask')
        a.set_title(f'{run}: haze/bloom outside supervised pixels'); a.legend()
        F.save(f, 'alpha_outside_support')

    # 19 opacity resets
    rr = [r for r in recs if r['kind'] == 'opacity_reset']
    if rr and ds:
        f, a = ax_new()
        a.plot([r['it'] for r in ds], [100 * r['frac_faint_0p3'] for r in ds],
               color=C[0], label='opacity < 0.3')
        for r in rr:
            a.axvline(r['it'], color=C[3], ls='--', lw=.8, alpha=.7)
        a.plot([], [], color=C[3], ls='--', lw=.8, label='opacity reset')
        a.set_xlabel('iteration'); a.set_ylabel('% of gaussians')
        a.set_title(f'{run}: effect of opacity reset on faint population'); a.legend()
        F.save(f, 'opacity_reset_effect')


# ---------------------------------------------------------- telemetry --
def telemetry_figs(F, tel, run, own_pid=None):
    g = [r for r in tel if r.get('kind') == 'gpu']
    if not g:
        return None
    t = np.array([r['t'] for r in g]); t = (t - t[0]) / 3600.0

    # EXCLUSIVITY. GPU power, utilisation, temperature and clocks are DEVICE-WIDE
    # counters -- nvidia-smi can attribute memory per process but not these. If a
    # second job shared the card, every one of those numbers is a sum over jobs and
    # is meaningless for this run. Each sample records which pids held the GPU, so
    # we can recover exactly which stretches were exclusive, shade the rest, and
    # integrate energy over the clean stretches only.
    pids = [set(pp.get('pid') for pp in (r.get('procs') or [])) for r in g]
    if own_pid is not None:
        excl = np.array([p == {own_pid} for p in pids])
    else:
        excl = np.array([len(p) <= 1 for p in pids])
    frac_excl = float(excl.mean())
    def shade(a):
        """Mark non-exclusive spans so a contaminated figure cannot be misread."""
        if excl.all():
            return
        d = np.diff(np.r_[0, (~excl).astype(int), 0])
        for a0, a1 in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            a.axvspan(t[max(a0 - 1, 0)], t[min(a1, len(t) - 1)],
                      color='#e53e3e', alpha=0.10, lw=0)
        a.plot([], [], color='#e53e3e', alpha=.35, lw=6,
               label='GPU shared -- not attributable')
        a.legend(fontsize=7)
    def col(k):
        return np.array([r.get(k) if r.get(k) is not None else np.nan for r in g], float)
    pw, ut, mu, tp = col('power.draw'), col('utilization.gpu'), col('memory.used'), col('temperature.gpu')
    sm = col('clocks.sm')

    for v, lab, name, c in ((pw, 'power (W)', 'gpu_power', 0),
                            (ut, 'utilisation (%)', 'gpu_util', 1),
                            (mu / 1024, 'memory used (GiB)', 'gpu_memory', 2),
                            (tp, 'temperature (C)', 'gpu_temp', 3),
                            (sm, 'SM clock (MHz)', 'gpu_clock', 4)):
        if np.all(np.isnan(v)):
            continue
        f, a = ax_new(6.0, 2.6)
        a.plot(t, v, lw=.5, color=C[c])
        shade(a)
        a.set_xlabel('hours since start'); a.set_ylabel(lab)
        a.set_title(f'{run}: GPU {lab}'
                    + ('' if frac_excl > 0.999
                       else f'   ({100*frac_excl:.0f}% exclusive)'))
        F.save(f, name)

    # energy: trapezoid over the ACTUAL dt, with restart gaps excluded rather
    # than silently bridged (a gap would otherwise integrate idle time at load)
    dt = np.diff(t) * 3600.0
    seq = np.array([r.get('seq', -1) for r in g])
    gap = (np.diff(seq) != 1) | (dt > 10.0)
    p2 = 0.5 * (pw[1:] + pw[:-1])
    both = excl[1:] & excl[:-1]
    e_all = np.where(gap | np.isnan(p2), 0.0, p2 * dt)
    e_cln = np.where(gap | np.isnan(p2) | ~both, 0.0, p2 * dt)
    wh_all = np.cumsum(e_all) / 3600.0
    wh_cln = np.cumsum(e_cln) / 3600.0
    # extrapolate the clean-only integral to the full elapsed time, which is the
    # only defensible per-run energy figure when the card was ever shared
    h_cln = float(np.where(both, dt, 0.0).sum() / 3600.0)
    est = wh_cln[-1] * (t[-1] / h_cln) if h_cln > 1e-9 else float('nan')
    f, a = ax_new(6.0, 2.8)
    a.plot(t[1:], wh_all, color='#a0aec0', lw=1.0,
           label=f'device total {wh_all[-1]:.0f} Wh (all jobs)')
    a.plot(t[1:], wh_cln, color=C[0], lw=1.4,
           label=f'exclusive only {wh_cln[-1]:.0f} Wh over {h_cln:.2f} h')
    shade(a)
    a.set_xlabel('hours since start'); a.set_ylabel('energy (Wh)')
    ttl = f'{run}: cumulative GPU energy'
    if frac_excl < 0.999:
        ttl += f'   [{100*frac_excl:.0f}% exclusive, run estimate {est:.0f} Wh]'
    else:
        ttl += f'   (total {wh_all[-1]:.0f} Wh = {wh_all[-1]/1000:.2f} kWh)'
    a.set_title(ttl, fontsize=9)
    a.legend(fontsize=7)
    F.save(f, 'gpu_energy')

    f, a = ax_new()
    a.hist(pw[~np.isnan(pw)], bins=60, color=C[0])
    a.set_xlabel('power (W)'); a.set_ylabel('samples')
    a.set_title(f'{run}: GPU power distribution')
    F.save(f, 'gpu_power_hist')

    thr = {}
    for k in ('clocks_event_reasons.sw_power_cap',
              'clocks_event_reasons.hw_thermal_slowdown',
              'clocks_event_reasons.sw_thermal_slowdown',
              'clocks_event_reasons.hw_power_brake_slowdown'):
        v = [str(r.get(k, '')).strip().lower() for r in g]
        thr[k.split('.')[-1]] = 100.0 * np.mean([x == 'active' for x in v]) if v else 0.0
    if thr:
        f, a = ax_new()
        a.bar(list(thr.keys()), list(thr.values()), color=C[1])
        a.set_ylabel('% of samples active'); a.set_title(f'{run}: throttling')
        plt.setp(a.get_xticklabels(), rotation=20, ha='right')
        F.save(f, 'gpu_throttle')
    pw_excl = pw[excl]
    return {'energy_wh': float(est if frac_excl < 0.999 else wh_all[-1]),
            'energy_wh_device_total': float(wh_all[-1]),
            'energy_wh_exclusive_measured': float(wh_cln[-1]),
            'hours': float(t[-1]), 'hours_exclusive': h_cln,
            'frac_exclusive': frac_excl,
            'mean_power': float(np.nanmean(pw_excl)) if len(pw_excl) else float('nan'),
            'mean_power_device': float(np.nanmean(pw)),
            'peak_mem_gib': float(np.nanmax(mu) / 1024)}


# ------------------------------------------------------------ quality --
def quality_figs(F, views, summ, run):
    if not views:
        return
    v = [r for r in views if not r.get('skipped')]
    if not v:
        return
    s = np.array([r['s'] for r in v])
    o = np.argsort(s); s = s[o]
    def col(k):
        a = np.array([r.get(k, np.nan) if r.get(k) is not None else np.nan for r in v], float)
        return a[o]

    for k, lab in (('psnr', 'PSNR (dB)'), ('ssim', 'SSIM'), ('lpips', 'LPIPS (lower better)'),
                   ('coverage_own', 'alpha coverage'), ('mae', 'mean abs error')):
        y = col(k)
        if np.all(np.isnan(y)):
            continue
        f, a = ax_new(6.0, 2.6)
        a.plot(s, y, lw=.7, color=C[0])
        if len(y) > 30:
            w = 21
            k_ = np.ones(w) / w
            a.plot(s[w//2:-(w//2)] if len(y) > w else s,
                   np.convolve(y, k_, 'valid'), lw=1.4, color=C[1], label='smoothed')
            a.legend()
        a.set_xlabel('arc length along esplanade (m)'); a.set_ylabel(lab)
        a.set_title(f'{run}: {lab} along the run')
        F.save(f, f'perview_{k}')

        f, a = ax_new(3.6, 2.8)
        yy = y[~np.isnan(y)]
        a.hist(yy, bins=40, color=C[0], alpha=.85)
        a.axvline(np.median(yy), color=C[3], ls='--', label=f'median {np.median(yy):.3f}')
        a.set_xlabel(lab); a.set_ylabel('views'); a.legend()
        a.set_title(f'{run}: {lab}')
        F.save(f, f'hist_{k}')

    for tag, lab in (('coh', 'coherent power ratio'), ('rho', 'band correlation rho'),
                     ('pow', 'raw power ratio')):
        f, a = ax_new(6.0, 2.8)
        any_ = False
        for i, b in enumerate(['b1_veryhigh', 'b2_high', 'b3_mid', 'b4_low']):
            y = col(f'{b}_{tag}')
            if np.all(np.isnan(y)):
                continue
            any_ = True
            a.plot(s, y, lw=.7, color=C[i], alpha=.85, label=b.split('_')[1])
        if not any_:
            plt.close(f); continue
        a.set_xlabel('arc length (m)'); a.set_ylabel(lab)
        a.set_title(f'{run}: {lab} by spatial band'); a.legend(ncol=4)
        F.save(f, f'band_{tag}')

    f, a = ax_new()
    y = col('coverage_own'); p = col('psnr')
    m = ~np.isnan(y) & ~np.isnan(p)
    if m.sum() > 5:
        a.scatter(100 * y[m], p[m], s=6, alpha=.5, color=C[0])
        a.set_xlabel('alpha coverage (%)'); a.set_ylabel('PSNR (dB)')
        a.set_title(f'{run}: quality vs how much of the frame is modelled')
        F.save(f, 'psnr_vs_coverage')
    else:
        plt.close(f)

    if summ and 'spectrum_render' in summ:
        R = np.array(summ['spectrum_render']); P = np.array(summ['spectrum_photo'])
        k = np.arange(len(R)) / len(R)
        f, a = ax_new()
        a.loglog(k[1:], P[1:], color=C[1], lw=1.3, label='photograph')
        a.loglog(k[1:], R[1:], color=C[0], lw=1.3, label='render')
        a.set_xlabel('normalised spatial frequency'); a.set_ylabel('power')
        a.set_title(f'{run}: radially averaged power spectrum'); a.legend()
        F.save(f, 'spectrum')

        f, a = ax_new()
        a.semilogx(k[1:], (R / np.maximum(P, 1e-30))[1:], color=C[0], lw=1.3)
        a.axhline(1.0, color='k', lw=.7, ls='--')
        a.set_ylim(0, 1.6)
        a.set_xlabel('normalised spatial frequency'); a.set_ylabel('render / photo')
        a.set_title(f'{run}: spectral power ratio')
        F.save(f, 'spectrum_ratio')

    gs = (summ or {}).get('gaussian_stats')
    if gs:
        for key, lab, ext, logy in (('aniso_hist', 'log10 anisotropy', (0, 4), True),
                                    ('opacity_hist', 'opacity', (0, 1), True),
                                    ('scale_max_hist', 'log10 largest axis (m)', (-4, 0), True)):
            if key not in gs:
                continue
            h = np.array(gs[key], float)
            x = np.linspace(ext[0], ext[1], len(h))
            f, a = ax_new()
            a.bar(x, h / h.sum(), width=(ext[1] - ext[0]) / len(h), color=C[0])
            if logy:
                a.set_yscale('log')
            a.set_xlabel(lab); a.set_ylabel('fraction of gaussians')
            a.set_title(f'{run}: final {lab} distribution')
            F.save(f, f'final_{key}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='')
    ap.add_argument('--compare', default='')
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    if a.run:
        d = os.path.join(RUNS, a.run)
        out = a.out or os.path.join(d, 'figs')
        F = Fig(out)
        recs = jl(os.path.join(d, 'train.jsonl'))
        tel = jl(os.path.join(d, 'gpu.jsonl'))
        views = jl(os.path.join(d, 'views.jsonl'))
        sp = os.path.join(d, 'summary.json')
        summ = json.load(open(sp)) if os.path.exists(sp) else None
        print(f'  {a.run}: {len(recs)} train, {len(tel)} telemetry, {len(views)} views')
        training_figs(F, recs, a.run)
        own = None
        import glob as _g
        for mp in _g.glob(os.path.join(d, 'manifest_*.json')):
            try:
                own = json.load(open(mp)).get('pid')
            except Exception:
                pass
        res = telemetry_figs(F, tel, a.run, own_pid=own)
        quality_figs(F, views, summ, a.run)
        if res:
            with open(os.path.join(d, 'resource.json'), 'w') as f:
                json.dump(res, f, indent=1)
        print(f'  {len(F.made)} figures -> {out}')
    elif a.compare:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from splat_compare import compare
        compare([x.strip() for x in a.compare.split(',') if x.strip()], a.out)
    else:
        ap.error('need --run or --compare')


if __name__ == '__main__':
    main()
