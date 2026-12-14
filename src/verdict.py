#!/usr/bin/env python3
"""Turn the campaign's results into a verdict, with effect sizes and a
saturation test, so the conclusion follows from the data rather than from
whichever number was looked at last.

    ./splatenv/bin/python verdict.py
"""
import glob, json, os
import numpy as np

RUNS = '/home/asas_labs/hudson/runs'
CONTROL = 'S0_outside000'
SHIPPED = 'N3_best50'   # phase-2 arms are measured against the best known config

# arm -> (what it changes, which arm is its control)
ARMS = {
    'S1_outside005':   ('supervise outside support @0.05', CONTROL),
    'S2_outside020':   ('supervise outside support @0.20', CONTROL),
    'A1_antialiased':  ('Mip-Splatting antialiasing',      CONTROL),
    'A2_aa_outside005':('antialiasing + sky @0.05',        CONTROL),
    'L1_lrdecay':      ('position LR decay 100x',          CONTROL),
    'L2_aa_lrdecay':   ('antialiasing + LR decay',         CONTROL),
    'M1_ssimmasked':   ('masked D-SSIM',                   CONTROL),
    'M2_all_winners':  ('masked D-SSIM + LR decay + AA',   CONTROL),
    'G1_appgrid8':     ('8x8 spatial appearance field',    CONTROL),
    'N1_aa_aniso50':   ('antialiasing + aniso clamp 50:1',  CONTROL),
    'N2_aa_aniso20':   ('antialiasing + aniso clamp 20:1',  CONTROL),
    'N3_best50':       ('masked SSIM + AA + aniso 50:1',   CONTROL),
    'N4_best20':       ('masked SSIM + AA + aniso 20:1',   CONTROL),
    # Phase 2: increments on the SHIPPED config, so the control is N3, not S0.
    'P1_sh3':          ('+ SH degree 3 (view-dependent)',   SHIPPED),
    'P2_aniso75':      ('+ aniso bound 75:1 instead of 50', SHIPPED),
    'P3_depth04':      ('+ depth weight 0.04 (was 0.08)',   SHIPPED),
    'P4_depth16':      ('+ depth weight 0.16 (was 0.08)',   SHIPPED),
    'Q1_disc03':       ('+ silhouette cull @0.3 m',        SHIPPED),
    'Q2_disc10':       ('+ silhouette cull @1.0 m',        SHIPPED),
    'Q3_dilate5':      ('+ support dilate 5 (was 15)',     SHIPPED),
    'Q4_expopa15':     ('+ export opacity 0.15 (was .05)', SHIPPED),
    'P5_depth32':      ('+ depth weight 0.32 (curve not turned)', SHIPPED),
    'P6_depth64':      ('+ depth weight 0.64 (find the turn)', SHIPPED),
    'W1_stacked':      ('+ P1+P4+Q4 stacked = shipped config', SHIPPED),
    'D1_grow4e4':      ('+ densify threshold 4e-4 (was 8e-4)', SHIPPED),
    'D2_grow2e4':      ('+ densify threshold 2e-4 (gsplat dflt)', SHIPPED),
    'V1_poselr0':      ('+ pose refinement OFF', SHIPPED),
    'V2_poselr1e4':    ('+ pose lr 1e-4 (5x faster)', SHIPPED),
    'Z0_control':      ('run2 alone, merged holdout intervals', None),
    'Z1_merged':       ('+ run1 merged in (1.76x views)', 'Z0_control'),
    'E2_eps2d01':      ('+ eps2d 0.1 (was 0.3, never varied)', SHIPPED),
    'E3_eps2d02':      ('+ eps2d 0.2 (was 0.3, never varied)', SHIPPED),
}
# the metric that matters: coherent high-frequency power on HELD-OUT views.
# PSNR is demonstrably blind to sharpness here and the raw power ratio cannot
# tell real texture from needle artifacts.
PRIMARY = 'b2_high_coh'


def load(run):
    p = f'{RUNS}/{run}/summary.json'
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    r = f'{RUNS}/{run}/resource.json'
    if os.path.exists(r):
        d['_res'] = json.load(open(r))
    return d


def m(d, k):
    v = d.get(k)
    return v['mean'] if isinstance(v, dict) else (v if isinstance(v, (int, float)) else np.nan)


def per_view_delta(run, ctrl, key):
    """Paired per-view difference, so the comparison is not one mean vs another.

    The arms share views, so pairing removes between-view variance -- which is
    far larger than the effects we are chasing -- and gives a t-like ratio that
    says whether a 2% change is real or noise.
    """
    def rows(r):
        p = f'{RUNS}/{r}/views.jsonl'
        if not os.path.exists(p):
            return {}
        out = {}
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
    A, B = rows(run), rows(ctrl)
    both = sorted(set(A) & set(B))
    if len(both) < 8:
        return None
    d = np.array([A[v] - B[v] for v in both])
    se = d.std(ddof=1) / np.sqrt(len(d))
    return dict(n=len(d), mean=float(d.mean()), se=float(se),
                t=float(d.mean() / se) if se > 0 else np.nan)


def saturation(run='X1_sat30k'):
    p = f'{RUNS}/{run}/train.jsonl'
    if not os.path.exists(p):
        return None
    rows = []
    for line in open(p):
        line = line.strip()
        if not line:
            continue
        try:
            j = json.loads(line)
        except json.JSONDecodeError:
            continue
        if j['kind'] == 'probe_holdout' and j.get('b2_coh') is not None:
            rows.append((j['it'], j['b2_coh'], j['psnr']))
    if len(rows) < 10:
        return None
    rows.sort()
    it = np.array([r[0] for r in rows], float)
    coh = np.array([r[1] for r in rows], float)
    # compare the last quarter against the preceding quarter
    q = len(rows) // 4
    early, late = coh[-2 * q:-q], coh[-q:]
    gain = (late.mean() - early.mean()) / max(early.mean(), 1e-9)
    # fit coh = a - b/it over the last half; extrapolate the remaining headroom
    half = len(it) // 2
    x = 1.0 / np.maximum(it[half:], 1)
    A = np.vstack([np.ones_like(x), x]).T
    sol, *_ = np.linalg.lstsq(A, coh[half:], rcond=None)
    asymptote = float(sol[0])
    headroom = (asymptote - coh[-1]) / max(coh[-1], 1e-9)
    return dict(n=len(rows), it_max=float(it[-1]), coh_final=float(coh[-1]),
                last_quarter_gain=float(gain), asymptote=asymptote,
                headroom_frac=float(headroom))


def main():
    c = load(CONTROL)
    print('=' * 74)
    print('CAMPAIGN VERDICT')
    print('=' * 74)
    if c is None:
        print('  control not evaluated yet'); return
    print(f"\n  CONTROL {CONTROL}:  PSNR {m(c,'psnr'):.3f}  LPIPS {m(c,'lpips'):.4f}  "
          f"{PRIMARY} {m(c,PRIMARY):.4f}")
    print(f"\n  Primary metric: {PRIMARY} on HELD-OUT views.")
    print('  Paired per-view deltas; |t| > 2 is a real effect, below that is noise.\n')
    _nd = (load(CONTROL).get('gaussian_stats') or {}).get('frac_needle_50')
    print(f"  control needles >50:1 = {100*_nd:.2f}%  (lower is better)"
          if _nd is not None else '')
    print(f"  {'arm':20s} {'change':34s} {'d%':>7s} {'t':>7s} {'needl':>6s} {'lpips%':>6s}  verdict")
    print('  ' + '-' * 92)
    done = 0
    for run, (what, ctrl) in ARMS.items():
        d = load(run)
        if d is None:
            print(f'  {run:20s} {what:34s} {"":>7s} {"":>7s}  not run yet')
            continue
        done += 1
        pv = per_view_delta(run, ctrl, PRIMARY)
        base = m(load(ctrl), PRIMARY)
        pct = 100 * (m(d, PRIMARY) - base) / abs(base)
        t = pv['t'] if pv else np.nan
        gs = d.get('gaussian_stats') or {}
        gsc = (load(ctrl).get('gaussian_stats') or {})
        ndl = gs.get('frac_needle_50')
        ndl0 = gsc.get('frac_needle_50')
        ndl_s = ('%5.2f%%' % (100 * ndl)) if ndl is not None else '    -'
        lp = per_view_delta(run, ctrl, 'lpips')
        if np.isnan(t):
            v = '?'
        elif abs(t) < 2:
            v = 'no effect'
        elif t > 0:
            v = 'BETTER'
        else:
            v = 'worse'
        # percent of the arm's OWN control's LPIPS -- phase-2 arms are measured
        # against N3, whose LPIPS differs from S0's, so a hardcoded denominator
        # would misscale them.
        _lpb = m(load(ctrl), 'lpips')
        lp_s = ('%+6.2f' % (100 * lp['mean'] / _lpb)) if lp and _lpb else '     -'
        print(f'  {run:20s} {what:34s} {pct:+7.2f} {t:+7.2f} {ndl_s} {lp_s}  {v}')
    print(f'\n  {done}/{len(ARMS)} arms evaluated')

    print('\n  CLOSED WITHOUT MEASUREMENT:')
    print('    E1_eval3d  3D gaussian evaluation -- gsplat\'s world-space kernel')
    print('               asserts channels == 3; we render RGB+ED (4) because the')
    print('               4th channel carries the LiDAR depth supervision that')
    print('               anchors the geometry. Not droppable to satisfy the kernel.')

    s = saturation()
    print('\n' + '=' * 74)
    print('SATURATION: is COMPUTE the limit on this device?')
    print('=' * 74)
    if s is None:
        print('  X1_sat30k has not produced enough probe points yet.')
    else:
        print(f"  {s['n']} probe points to iteration {s['it_max']:.0f}")
        print(f"  held-out b2 coherence at the end: {s['coh_final']:.4f}")
        print(f"  gain over the final quarter:      {100*s['last_quarter_gain']:+.2f}%")
        print(f"  fitted asymptote:                 {s['asymptote']:.4f}")
        print(f"  remaining headroom to asymptote:  {100*s['headroom_frac']:+.2f}%")
        if abs(s['last_quarter_gain']) < 0.01 and abs(s['headroom_frac']) < 0.03:
            print('\n  -> SATURATED. More iterations cannot help; compute is NOT the limit.')
        else:
            print('\n  -> STILL CLIMBING. More compute would help; the device IS a limit.')
    print()


if __name__ == '__main__':
    main()
