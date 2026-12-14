#!/usr/bin/env python3
"""Independent verification of a run1->run2 correction field.

DELIBERATELY INDEPENDENT OF THE SOLVER. reloc2.py reports inlier RMSE: the residual
among points that found a correspondence inside a threshold, on a planarity-filtered
subset. A transform that has slid down the corridor still finds *a* plane to sit on,
so that number stayed at 6.2 cm while the alignment was in fact getting worse. This
script therefore uses ALL points, no planarity filter, no correspondence threshold,
and symmetric statistics.

    ./splatenv/bin/python verify_reloc.py --reloc run1_reloc.npz
"""
import argparse, sys
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, '/home/asas_labs/hudson/present')
from reloc2 import load_xyz
from apply_reloc import build_field, T_at
import calib_io as C

R1 = '/home/asas_labs/hudson/maps/run1_M5/pointcloud_map.pcd'
R2 = '/home/asas_labs/hudson/present/hudson_run2_clean3.pcd'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reloc', default='run1_reloc.npz')
    ap.add_argument('--bin', type=float, default=2.0, help='arc-length bin, metres')
    ap.add_argument('--sample', type=int, default=60000)
    ap.add_argument('--tol', type=float, default=0.10, help='F-score tolerance, m')
    a = ap.parse_args()

    x1 = load_xyz(R1); x2 = load_xyz(R2)
    tr = C.PoseTrack('/home/asas_labs/hudson/liosam/run1_gps/transformations.pcd')
    seg = np.linalg.norm(np.diff(tr.xyz, axis=0), axis=1)
    sp = np.r_[0.0, np.cumsum(seg)]
    cs, slerp, trs = build_field(f'/home/asas_labs/hudson/present/{a.reloc}')

    k2 = cKDTree(x2)
    kpose = cKDTree(tr.xyz)
    rng = np.random.default_rng(0)

    print('\n   s (m)     n pts   BEFORE med  AFTER med   BEFORE F   AFTER F   verdict')
    rows = []
    for s0 in np.arange(0, sp[-1], 60.0):
        c = np.array([np.interp(s0 + 30, sp, tr.xyz[:, j]) for j in range(3)])
        m = np.linalg.norm(x1[:, :2] - c[:2], axis=1) < 30.0
        if m.sum() < 20000:
            continue
        p = x1[m]
        k = rng.choice(len(p), min(a.sample, len(p)), replace=False)
        p = p[k]
        # every point gets the transform for ITS OWN arc length, binned finely.
        # Applying one transform to an arbitrary block of a shuffled array -- which
        # an earlier version of this script did -- mixes arc lengths and makes the
        # result meaningless.
        _, ip = kpose.query(p, k=1, workers=-1)
        sp_pt = sp[ip]
        q = np.empty_like(p)
        for lo in np.arange(sp_pt.min(), sp_pt.max() + a.bin, a.bin):
            sel = (sp_pt >= lo) & (sp_pt < lo + a.bin)
            if not sel.any():
                continue
            T = T_at(lo + a.bin / 2, cs, slerp, trs)
            q[sel] = p[sel] @ T[:3, :3].T + T[:3, 3]
        d0, _ = k2.query(p, k=1, workers=-1)
        d1, _ = k2.query(q, k=1, workers=-1)
        f0 = float(np.mean(d0 < a.tol)); f1 = float(np.mean(d1 < a.tol))
        v = ('BETTER' if np.median(d1) < np.median(d0) * 0.7 else
             'worse' if np.median(d1) > np.median(d0) else 'same')
        rows.append((np.median(d0), np.median(d1), f0, f1, v))
        print(f'  {s0:7.0f}  {len(p):8,d}  {np.median(d0)*100:8.1f} cm '
              f'{np.median(d1)*100:9.1f} cm  {100*f0:7.1f}%  {100*f1:7.1f}%   {v}')
    if not rows:
        sys.exit('no usable windows')
    R = np.array([[r[0], r[1], r[2], r[3]] for r in rows])
    nb = sum(1 for r in rows if r[4] == 'BETTER')
    nw = sum(1 for r in rows if r[4] == 'worse')
    print(f'\n  {nb} better, {nw} worse, of {len(rows)} windows')
    print(f'  median NN  {np.median(R[:,0])*100:.1f} cm  ->  {np.median(R[:,1])*100:.1f} cm')
    print(f'  F-score@{a.tol*100:.0f}cm  {100*np.median(R[:,2]):.1f}%  ->  '
          f'{100*np.median(R[:,3]):.1f}%')
    ok = nw == 0 and np.median(R[:, 1]) < np.median(R[:, 0]) * 0.7
    print(f'\n  VERDICT: {"PASS" if ok else "FAIL"}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
