#!/usr/bin/env python3
"""Build a merged run1+run2 view set, with an arc-length split that cannot leak.

TWO THINGS THIS HAS TO GET RIGHT

1. ARC LENGTH. Chunks are defined by arc length along run2's camera path. A run1
   view needs a position in that SAME parameterisation or it lands in the wrong
   chunk, so each run1 camera centre is projected onto run2's camera polyline and
   takes the arc length of its nearest run2 camera.

2. THE SPLIT MUST BE SPATIAL, NOT PER-VIEW. For a single run, holding out every
   8th view works because the neighbours are 0.5 m away and the test view is a
   genuine interpolation target. Merge a second run and that breaks: a run1 view
   can sit 20 cm from a held-out run2 view, so the "held-out" content is in the
   training set after all and every R6 number would be optimistic. Here the split
   is therefore defined on INTERVALS of arc length, and every view from EITHER run
   inside a held-out interval is held out.

    ./splatenv/bin/python make_merged.py --r1 splat_r1 --r2 splat2 \
        --spacing 1.0 --out splat_m10
"""
import argparse, hashlib, json, os, sys
import numpy as np
from scipy.spatial import cKDTree

HERE = '/home/asas_labs/hudson/present'


def thin(views, spacing):
    """Keep views at roughly `spacing` metres of their own arc length."""
    if spacing <= 0:
        return list(range(len(views)))
    c = np.array([v['c'] for v in views])
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    keep, nxt = [], 0.0
    for i, si in enumerate(s):
        if si >= nxt:
            keep.append(i); nxt = si + spacing
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--r1', default='splat_r1')
    ap.add_argument('--r2', default='splat2')
    ap.add_argument('--out', required=True)
    ap.add_argument('--spacing', type=float, default=1.0,
                    help='metres between kept views WITHIN each run. 1.0 gives a '
                         'merged set the same size as run2 alone at 0.5 m, which '
                         'isolates angular diversity from view count.')
    ap.add_argument('--spacing1', type=float, default=-1,
                    help='override spacing for run1 (default: same as --spacing)')
    ap.add_argument('--test_frac', type=float, default=0.12)
    ap.add_argument('--n_blocks', type=int, default=11)
    ap.add_argument('--seed', type=int, default=20261209)
    a = ap.parse_args()

    M2 = json.load(open(f'{HERE}/{a.r2}/cameras.json'))
    V2 = M2['views']
    c2 = np.array([v['c'] for v in V2])
    s2 = np.array([v['s'] for v in V2], float)
    tree2 = cKDTree(c2)

    M1 = json.load(open(f'{HERE}/{a.r1}/cameras.json'))
    V1 = M1['views']

    k2 = thin(V2, a.spacing)
    k1 = thin(V1, a.spacing1 if a.spacing1 > 0 else a.spacing)
    print(f'  run2 {len(V2)} -> {len(k2)} at {a.spacing} m')
    print(f'  run1 {len(V1)} -> {len(k1)} at '
          f'{a.spacing1 if a.spacing1 > 0 else a.spacing} m')

    out = []
    for i in k2:
        v = dict(V2[i]); v['run'] = 2; v['src'] = a.r2
        out.append(v)
    d1, j1 = tree2.query(np.array([V1[i]['c'] for i in k1]), k=1)
    for n, i in enumerate(k1):
        v = dict(V1[i]); v['run'] = 1; v['src'] = a.r1
        # Renumber run1 views out of run2's range. The trainer loads images by
        # `i`, so leaving run1 view 57 as 57 would make it load run2's view 57.
        v['src_i'] = int(v['i'])
        v['i'] = 10000 + int(v['i'])
        # arc length in RUN2's parameterisation -- this is what chunking uses
        v['s'] = float(s2[j1[n]])
        v['dist_to_run2_path'] = float(d1[n])
        out.append(v)
    out.sort(key=lambda v: v['s'])
    print(f'  merged {len(out)} views, arc {out[0]["s"]:.0f}..{out[-1]["s"]:.0f} m')
    print(f'  run1 cameras sit {np.median(d1):.2f} m from the run2 path '
          f'(p95 {np.percentile(d1,95):.2f} m)')

    # ---- spatial split ------------------------------------------------------
    s = np.array([v['s'] for v in out])
    lo, hi = s.min(), s.max()
    rng = np.random.default_rng(a.seed)
    # extrapolation blocks of 2/5/10 m, evenly spread, away from the ends
    widths = [2.0, 5.0, 10.0]
    centres = np.linspace(lo + 40, hi - 40, a.n_blocks + 2)[1:-1]
    block_iv = [(c - widths[k % 3] / 2, c + widths[k % 3] / 2)
                for k, c in enumerate(centres)]
    # interleaved test intervals: thin slabs taken at regular arc length
    step = (hi - lo) / max(int((hi - lo) * a.test_frac / 0.6), 1)
    test_iv = []
    x = lo + step / 2
    while x < hi:
        if not any(b0 <= x <= b1 for b0, b1 in block_iv):
            test_iv.append((x - 0.3, x + 0.3))
        x += step
    def inside(si, ivs):
        return any(b0 <= si < b1 for b0, b1 in ivs)
    train, test, block = [], [], []
    for i, si in enumerate(s):
        if inside(si, block_iv):
            block.append(i)
        elif inside(si, test_iv):
            test.append(i)
        else:
            train.append(i)
    print(f'  split: train {len(train)}  test {len(test)}  block {len(block)}')
    for tag, ids in (('test', test), ('block', block)):
        r1 = sum(1 for i in ids if out[i]['run'] == 1)
        print(f'    {tag}: {r1} from run1, {len(ids)-r1} from run2')

    os.makedirs(f'{HERE}/{a.out}', exist_ok=True)
    meta = {'K': M2['K'], 'w': M2['w'], 'h': M2['h'], 'views': out,
            'merged_from': [a.r1, a.r2], 'spacing': a.spacing}
    json.dump(meta, open(f'{HERE}/{a.out}/cameras.json', 'w'))
    split = {'dir': a.out, 'n_views': len(out), 'spatial': True,
             'train': train, 'test': test, 'block_test': block,
             'test_intervals': test_iv, 'block_intervals': block_iv,
             'counts': {'train': len(train), 'test': len(test),
                        'block_test': len(block)}}
    split['sha256_16'] = hashlib.sha256(
        json.dumps(split, sort_keys=True).encode()).hexdigest()[:16]
    json.dump(split, open(f'{HERE}/{a.out}/split.json', 'w'), indent=1)
    # images/masks are referenced per view by the source dir
    for sub in ('images', 'masks'):
        d = f'{HERE}/{a.out}/{sub}'
        os.makedirs(d, exist_ok=True)
        for v in out:
            ext = 'png' if sub == 'masks' else 'jpg'
            si = v.get('src_i', v['i'])
            src = f'{HERE}/{v["src"]}/{sub}/{si:05d}.{ext}'
            dst = f'{d}/{v["i"]:05d}.{ext}'
            if os.path.exists(src) and not os.path.exists(dst):
                os.symlink(src, dst)
    print(f'  wrote {HERE}/{a.out}/  (cameras.json, split.json, image links)')
    print(f'  split sha {split["sha256_16"]}')


if __name__ == '__main__':
    main()
