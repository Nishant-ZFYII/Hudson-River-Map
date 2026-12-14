#!/usr/bin/env python3
"""Build the train / test / probe split for the view set. Run ONCE, before R5.

WHY THIS CANNOT WAIT
Every number we have reported so far is a TRAINING metric: splat_prep harvested
2,281 views and splat_train used all of them. A model evaluated on views it was
fitted to cannot tell over-fitting from reconstruction, and no amount of later
analysis can manufacture a held-out set for a model that already saw everything.
The split must exist before R5 starts, and R5 must honour it.

THREE KINDS OF HELD-OUT VIEW, because they answer different questions:

  test       every 8th view. Interleaved, so a test view is ~0.5 m from two training
             views. This measures interpolation quality -- the regime a fly-through
             actually renders in.

  block_test contiguous 2 m, 5 m and 10 m gaps cut out of the training set at
             intervals. This measures EXTRAPOLATION across a hole, which is the
             honest test of whether geometry was learned or merely memorised, and
             it is the only one that can expose the single-pass parallax problem.

  probe      a fixed, small set (24 train-side + 8 held-out) rendered every 500
             iterations during training to give quality-vs-iteration curves. Small
             and fixed so the cost is bounded and the curves are comparable across
             runs; stratified along arc length so it is not a local sample.

    ./splatenv/bin/python make_split.py --dir splat2 --out splat2/split.json
"""
import argparse, hashlib, json, os
import numpy as np

HERE = '/home/asas_labs/hudson/present'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='splat2')
    ap.add_argument('--out', default='')
    ap.add_argument('--test_every', type=int, default=8)
    ap.add_argument('--probe_train', type=int, default=24)
    ap.add_argument('--probe_hold', type=int, default=8)
    ap.add_argument('--seed', type=int, default=20261209)
    a = ap.parse_args()

    meta = json.load(open(f'{HERE}/{a.dir}/cameras.json'))
    V = meta['views']
    n = len(V)
    s = np.array([v['s'] for v in V], float)
    idx = np.arange(n)

    # ---- interleaved test set ---------------------------------------------
    test = set(idx[a.test_every // 2::a.test_every].tolist())

    # ---- extrapolation blocks ---------------------------------------------
    # Placed at even arc-length intervals, avoiding the first and last 40 m so a
    # block never coincides with the ends of the map where coverage is already thin.
    rng = np.random.default_rng(a.seed)
    block = set()
    blocks = []
    lo, hi = s[0] + 40.0, s[-1] - 40.0
    widths = [2.0, 5.0, 10.0]
    centres = np.linspace(lo, hi, 13)[1:-1]          # 11 blocks
    for k, c in enumerate(centres):
        w = widths[k % len(widths)]
        m = (s >= c - w / 2) & (s < c + w / 2)
        ids = idx[m].tolist()
        ids = [i for i in ids if i not in test]
        if not ids:
            continue
        block.update(ids)
        blocks.append({'centre_m': float(c), 'width_m': float(w),
                       'n_views': len(ids), 'views': ids})

    train = [int(i) for i in idx if i not in test and i not in block]
    test = sorted(int(i) for i in test)
    block = sorted(int(i) for i in block)

    # ---- probes: stratified along arc length ------------------------------
    def stratify(pool, k):
        pool = np.array(sorted(pool))
        if len(pool) <= k:
            return pool.tolist()
        sp = s[pool]
        edges = np.linspace(sp.min(), sp.max(), k + 1)
        out = []
        for j in range(k):
            m = (sp >= edges[j]) & (sp <= edges[j + 1])
            if m.any():
                cand = pool[m]
                out.append(int(cand[len(cand) // 2]))
        return sorted(set(out))

    probe_train = stratify(train, a.probe_train)
    probe_hold = stratify(test, a.probe_hold)

    split = {
        'dir': a.dir, 'n_views': n, 'seed': a.seed,
        'test_every': a.test_every,
        'train': train, 'test': test, 'block_test': block,
        'blocks': blocks,
        'probe_train': probe_train, 'probe_holdout': probe_hold,
        'counts': {'train': len(train), 'test': len(test),
                   'block_test': len(block),
                   'probe_train': len(probe_train),
                   'probe_holdout': len(probe_hold)},
        'view_ids': {'train': [int(V[i]['i']) for i in train[:0]]},   # ids resolved at use
    }
    body = json.dumps(split, sort_keys=True).encode()
    split['sha256_16'] = hashlib.sha256(body).hexdigest()[:16]

    out = a.out or f'{HERE}/{a.dir}/split.json'
    with open(out, 'w') as f:
        json.dump(split, f, indent=1)
    print(f'  {n} views -> train {len(train)}  test {len(test)}  '
          f'block_test {len(block)} in {len(blocks)} blocks')
    print(f'  probes: {len(probe_train)} train-side + {len(probe_hold)} held-out')
    print(f'  sha256_16 {split["sha256_16"]}')
    print(f'  wrote {out}')


if __name__ == '__main__':
    main()
