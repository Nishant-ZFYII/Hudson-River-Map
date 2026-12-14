#!/usr/bin/env python3
"""Pick --depth_w from the measured curve and write it into winner.args.

depth_w was constant at 0.08 for the whole project. P3/P4/P5 showed the curve
is monotone and had not turned: 0.04 worse, 0.16 better, 0.32 better again.
P6 tests 0.64. Rather than hardcode whichever value happened to win last, this
reads the arms and edits winner.args, so W1 (the stacking check), X2 (the
saturation curve) and R5 all train with the same decided value.

Chosen on LPIPS, paired per-view against the 0.08 control, because that is the
perceptual metric and the deliverable is something people look at. Guarded on
needles: a depth weight that buys perceptual quality by growing the needle
artifact is not a win -- that is the P2 lesson.

Measured on GENUINELY HELD-OUT views. `ablate` evaluates with a stride over the
path and no split filter, so the default view set is ~85% training views (s37).
That set flatters anything fitting the training set harder, and it already
produced one withdrawn claim -- P5's SSIM advantage over P4, which was t=+4.96
on the mixed set and t=-0.47 held-out. A decision that sets the config for a
46-hour run should not rest on it. Any arm missing a held-out evaluation gets
one generated here, so every arm in the comparison is measured the same way.
"""
import json, os, re, subprocess, sys
import numpy as np

HERE = '/home/asas_labs/hudson/present'
RUNS = '/home/asas_labs/hudson/runs'
HOLD = f'{RUNS}/_holdout'
SPLIT = f'{HERE}/splat2/split.json'
WARGS = '/home/asas_labs/hudson/experiments/winner.args'
CTRL = 'N3_best50'
ARMS = [(0.04, 'P3_depth04'), (0.08, CTRL), (0.16, 'P4_depth16'),
        (0.32, 'P5_depth32'), (0.64, 'P6_depth64')]
NEEDLE_CEIL = 0.040      # 4.0%; control sits at 2.17%, P2 was rejected at 6.62%


def ensure_holdout(run):
    """Generate a held-out evaluation for `run` if one does not exist."""
    out = f'{HOLD}/{run}'
    if os.path.exists(f'{out}/views.jsonl'):
        return True
    model = f'{HERE}/splat_{run}'
    if not os.path.isdir(model):
        print(f'  {run}: no model directory, cannot evaluate held-out')
        return False
    # every depth arm carries N3's flags, so antialiased is correct for all of
    # them; S0-era classic runs are not in this comparison
    os.makedirs(out, exist_ok=True)
    cmd = [f'{HERE}/splatenv/bin/python', f'{HERE}/splat_eval.py',
           '--model', model, '--tag', run, '--out', out,
           '--s0', '120', '--s1', '180', '--stride', '1',
           '--split_test', SPLIT, '--rasterize_mode', 'antialiased']
    print(f'  {run}: generating held-out evaluation ...')
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
    if r.returncode != 0:
        print(f'  {run}: held-out eval FAILED\n{r.stderr[-400:]}')
        return False
    return os.path.exists(f'{out}/views.jsonl')


def views(run, key):
    p = f'{HOLD}/{run}/views.jsonl'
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


def main():
    print('  depth_w selection on HELD-OUT views, by PAIRED delta (s37, s47)')
    print(f"  {'depth_w':>8s} {'lpips':>8s} {'d vs .08':>10s} {'t':>7s} {'needle':>8s}")
    best, best_lp = None, None
    for w, run in ARMS:
        if not os.path.exists(f'{RUNS}/{run}/summary.json'):
            print(f'  {w:8.2f}   (not run)')
            continue
        if not ensure_holdout(run):
            print(f'  {w:8.2f}   (no held-out evaluation -- skipped)')
            continue
        A, B = views(run, 'lpips'), views(CTRL, 'lpips')
        both = sorted(set(A) & set(B))
        if len(both) < 8:
            continue
        lp = float(np.mean([A[v] for v in both]))
        d = np.array([A[v] - B[v] for v in both])
        se = d.std(ddof=1) / np.sqrt(len(d))
        t = d.mean() / se if se > 0 else 0.0
        # SELECT ON THE PAIRED DELTA, NOT THE RAW MEAN.
        # Each arm intersects the control on its OWN view set, so the raw means
        # are computed over different views and are not comparable across rows.
        # Selecting on them picked depth_w 0.64, whose raw LPIPS was lowest
        # (0.6185) while its PAIRED delta was +0.00402 -- i.e. worse than the
        # control on the views they actually share. Only the delta is a
        # like-for-like comparison.
        score = float(d.mean())
        gs = (json.load(open(f'{RUNS}/{run}/summary.json')).get('gaussian_stats')
              or {})
        ndl = gs.get('frac_needle_50') or 0.0
        flag = '' if ndl <= NEEDLE_CEIL else '  REJECTED: needles'
        print(f'  {w:8.2f} {lp:8.4f} {d.mean():+10.5f} {t:+7.2f} {100*ndl:7.2f}%{flag}')
        if ndl <= NEEDLE_CEIL and (best_lp is None or score < best_lp):
            best, best_lp = w, score
    if best is None:
        print('  no arm qualified -- leaving winner.args untouched')
        return
    s = open(WARGS).read()
    cur = re.search(r'--depth_w\s+([0-9.]+)', s.splitlines()[-1])
    curv = float(cur.group(1)) if cur else None
    if curv == best:
        print(f'  -> depth_w stays {best} (already in winner.args)')
        return
    lines = s.splitlines()
    lines[-1] = re.sub(r'(--depth_w\s+)[0-9.]+', rf'\g<1>{best}', lines[-1])
    open(WARGS, 'w').write('\n'.join(lines) + '\n')
    print(f'  -> depth_w {curv} -> {best}, written to winner.args')


if __name__ == '__main__':
    main()
