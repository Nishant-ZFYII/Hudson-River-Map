#!/usr/bin/env python3
"""Z1 (merged) against Z0 (run2 alone), on identical held-out views.

Earlier attempts to compare Z1 against N3 failed for a reason worth keeping:
the two hold out different views -- arc-length slabs versus every 8th view --
and their intersection in chunk 02 is TWO views. Z1's own probe set is also 39%
run1 views, whose LiDAR support is 54% against run2's 68%, so it is harder by
construction regardless of model quality.

Z0 removes all of it. It trains run2 ALONE using the merged set's own held-out
intervals, so:

    Z0: 149 run2 training views
    Z1: the same 149, plus 121 run1 views

Same chunk, same intervals, same flags, same seeds to within 0.7%. The held-out
run2 views are identical for both. The only variable is whether run1 is in the
training set -- which is exactly the question s41/s42 left open: does adding
views from a second line 3.15 m away move fine-scale generalisation?

Both models are rendered from run2's cameras so the comparison measures what
the extra views did to the MODEL, not a change of viewpoint. run1 views are
excluded from scoring: they exist only in the merged camera set and Z0 cannot
render them.
"""
import argparse, json, os, subprocess, sys
import numpy as np

HERE = '/home/asas_labs/hudson/present'
RUNS = '/home/asas_labs/hudson/runs'
OUT = f'{RUNS}/_mergecmp'


def held_out_views():
    """run2 view ids held out by the merged set's intervals (both models)."""
    sm = json.load(open(f'{HERE}/splat2/split_matched.json'))
    V2 = json.load(open(f'{HERE}/splat2/cameras.json'))['views']
    ids = set()
    for p in sm['test']:
        p = int(p)
        if 0 <= p < len(V2):
            ids.add(int(V2[p]['i']))
    return sorted(ids)


def run_eval(model, tag, s0, s1, views_file):
    d = f'{OUT}/{tag}'
    os.makedirs(d, exist_ok=True)
    if os.path.exists(f'{d}/views.jsonl'):
        return d
    cmd = [f'{HERE}/splatenv/bin/python', f'{HERE}/splat_eval.py',
           '--model', f'{HERE}/{model}', '--tag', tag, '--out', d,
           '--dir', 'splat2',            # SAME cameras for both models
           '--s0', str(s0), '--s1', str(s1), '--stride', '1',
           '--only_views', views_file,
           '--rasterize_mode', 'antialiased']
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
    if r.returncode != 0:
        print(r.stdout[-1500:]); print(r.stderr[-1500:])
        sys.exit(f'  eval failed for {tag}')
    return d


def rows(d, key):
    out = {}
    for line in open(f'{d}/views.jsonl'):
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
    ap = argparse.ArgumentParser()
    ap.add_argument('--s0', type=float, default=143.0,
                    help='run1 begins at s=143 m; below this the merge adds nothing')
    ap.add_argument('--s1', type=float, default=180.0)
    ap.add_argument('--a', default='splat_Z1_merged')
    ap.add_argument('--b', default='splat_Z0_control')
    a = ap.parse_args()

    both = held_out_views()
    meta = json.load(open(f'{HERE}/splat2/cameras.json'))
    s_of = {v['i']: v['s'] for v in meta['views']}
    sel = [i for i in both if a.s0 <= s_of.get(i, -1) < a.s1]
    print(f'  run2 views held out by the shared intervals: {len(both)}')
    print(f'  of those, inside s {a.s0:.0f}-{a.s1:.0f} m: {len(sel)}')
    if len(sel) < 5:
        print('  TOO FEW shared held-out views for a paired test.')
        print('  Widen --s0/--s1, or accept that this chunk cannot answer it.')
        return
    os.makedirs(OUT, exist_ok=True)
    vf = f'{OUT}/views.txt'
    open(vf, 'w').write('\n'.join(str(i) for i in sel))
    da = run_eval(a.a, 'merged', a.s0, a.s1, vf)
    db = run_eval(a.b, 'run2only', a.s0, a.s1, vf)
    print(f"\n  {'metric':16s} {'Z0 run2':>10s} {'Z1 merged':>10s} {'delta':>10s} {'t':>7s}")
    print('  ' + '-' * 58)
    for k in ['b1_veryhigh_coh', 'b2_high_coh', 'b3_mid_coh', 'b4_low_coh',
              'psnr', 'ssim', 'lpips']:
        A, B = rows(da, k), rows(db, k)
        sh = sorted(set(A) & set(B))
        if len(sh) < 5:
            continue
        d = np.array([A[v] - B[v] for v in sh])
        se = d.std(ddof=1) / np.sqrt(len(d))
        print(f'  {k:16s} {np.mean([B[v] for v in sh]):10.4f} '
              f'{np.mean([A[v] for v in sh]):10.4f} {d.mean():+10.5f} '
              f'{d.mean()/se if se > 0 else 0:+7.2f}')
    print(f'\n  n = {len(sel)} views held out by both splits, same cameras for both models')


if __name__ == '__main__':
    main()
