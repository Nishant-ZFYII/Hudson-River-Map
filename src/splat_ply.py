#!/usr/bin/env python3
"""Merge the trained chunks into one 3DGS .ply that standard splat viewers open.

Field layout is the one the original Inria 3DGS writes, which SuperSplat,
PlayCanvas, Polycam and the antimatter15 viewer all read:
    x y z  nx ny nz  f_dc_0..2  f_rest_0..{3(K-1)-1}  opacity  scale_0..2  rot_0..3
f_rest is channel-major (all K-1 coefficients of red, then green, then blue),
which is what 3DGS's .transpose(1,2).flatten() produces -- getting this wrong
shows up as colour fringing that only appears off-axis.

    ./splatenv/bin/python splat_ply.py --out hudson_splat.ply
    ./splatenv/bin/python splat_ply.py --sh 0 --max 12 --out hudson_splat_web.ply
"""
import argparse, glob, os, sys, time
import numpy as np

HERE = '/home/asas_labs/hudson/present'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='splat_out')
    ap.add_argument('--out', default='hudson_splat.ply')
    ap.add_argument('--sh', type=int, default=-1,
                    help='spherical-harmonic degree to keep (-1 = as trained, '
                         '0 = flat colour, much smaller)')
    ap.add_argument('--min_opa', type=float, default=0.03)
    ap.add_argument('--max', type=float, default=0.0,
                    help='cap at N million gaussians, keeping the most opaque')
    a = ap.parse_args()

    files = sorted(glob.glob(f'{HERE}/{a.model}/chunk_*.npz'))
    if not files:
        sys.exit(f'no chunks in {a.model}')
    M, S, Q, O, D, R = [], [], [], [], [], []
    shd_in = 0
    for f in files:
        d = np.load(f)
        if len(d['means']) == 0:
            continue
        shd_in = int(d['sh_degree'])
        op = d['opacities'].astype(np.float32)
        keep = 1 / (1 + np.exp(-op)) > a.min_opa
        M.append(d['means'][keep]); S.append(d['scales'].astype(np.float32)[keep])
        Q.append(d['quats'].astype(np.float32)[keep]); O.append(op[keep])
        D.append(d['sh0'].astype(np.float32)[keep])
        R.append(d['shN'].astype(np.float32)[keep])
    means = np.concatenate(M); scales = np.concatenate(S)
    quats = np.concatenate(Q); opa = np.concatenate(O)
    dc = np.concatenate(D)[:, 0, :]                 # [N,3]
    rest = np.concatenate(R)                        # [N,K-1,3]
    n = len(means)
    print(f'  {len(files)} chunks -> {n:,} gaussians above opacity {a.min_opa}')

    if a.max and n > a.max * 1e6:
        k = int(a.max * 1e6)
        idx = np.argpartition(-opa, k)[:k]
        idx.sort()
        means, scales, quats, opa = means[idx], scales[idx], quats[idx], opa[idx]
        dc, rest = dc[idx], rest[idx]
        n = k
        print(f'  capped to the {n:,} most opaque')

    shd = shd_in if a.sh < 0 else min(a.sh, shd_in)
    Kkeep = (shd + 1) ** 2 - 1
    rest = rest[:, :Kkeep, :]
    # [N,K-1,3] -> channel-major [N,3*(K-1)]
    rest = np.ascontiguousarray(rest.transpose(0, 2, 1)).reshape(n, -1)
    print(f'  sh degree {shd}  ({rest.shape[1]} f_rest values per gaussian)')

    names = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2']
    names += [f'f_rest_{i}' for i in range(rest.shape[1])]
    names += ['opacity', 'scale_0', 'scale_1', 'scale_2',
              'rot_0', 'rot_1', 'rot_2', 'rot_3']
    hdr = ('ply\nformat binary_little_endian 1.0\n'
           f'element vertex {n}\n'
           + ''.join(f'property float {x}\n' for x in names)
           + 'end_header\n')

    out = os.path.join(HERE, a.out)
    t0 = time.time()
    with open(out, 'wb') as f:
        f.write(hdr.encode('ascii'))
        B = 1_000_000
        for i in range(0, n, B):
            sl = slice(i, min(i + B, n))
            k = sl.stop - sl.start
            blk = np.empty((k, len(names)), np.float32)
            blk[:, 0:3] = means[sl]
            blk[:, 3:6] = 0.0                       # viewers ignore normals
            blk[:, 6:9] = dc[sl]
            blk[:, 9:9 + rest.shape[1]] = rest[sl]
            o = 9 + rest.shape[1]
            blk[:, o] = opa[sl]
            blk[:, o + 1:o + 4] = scales[sl]
            blk[:, o + 4:o + 8] = quats[sl]
            f.write(blk.tobytes())
    sz = os.path.getsize(out)
    print(f'  wrote {out}  ({sz/1e9:.2f} GB, {time.time()-t0:.0f}s)')
    # the header's vertex count must match the body exactly or viewers truncate
    assert sz == len(hdr) + n * len(names) * 4, 'size mismatch -- file is corrupt'
    print(f'  verified: {n:,} vertices x {len(names)} floats + {len(hdr)} B header')


if __name__ == '__main__':
    main()
