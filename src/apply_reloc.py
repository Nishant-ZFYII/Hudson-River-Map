#!/usr/bin/env python3
"""Apply the run1->run2 correction field to run1's camera poses.

reloc2.py solves a rigid transform per 10 m window. The drift between two
independent SLAM solutions is smooth, so we interpolate between window centres
rather than snapping at boundaries: translation linearly, rotation by slerp.
A nearest-window step would put a discontinuity every 10 m, and a splat trained
across one would see the same surface in two places.

Rejected windows are not trusted: their transform is replaced by interpolation
between the nearest accepted neighbours on each side, so a local failure degrades
to "smoothly bridged" rather than "frozen at a stale value".

    ./splatenv/bin/python apply_reloc.py --views splat_r1 --out splat_r1_aligned
"""
import argparse, json, os, sys
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp

HERE = '/home/asas_labs/hudson/present'


def build_field(npz):
    d = np.load(npz, allow_pickle=True)
    c = d['centres']; T = d['T']; ok = d['ok'].astype(bool)
    if ok.sum() < 2:
        sys.exit('too few accepted windows to build a correction field')
    cs = c[ok]; Ts = T[ok]
    rots = Rot.from_matrix(Ts[:, :3, :3])
    slerp = Slerp(cs, rots)
    trs = Ts[:, :3, 3]
    print(f'  {ok.sum()}/{len(ok)} windows accepted, '
          f'arc {cs.min():.0f}..{cs.max():.0f} m')
    print(f'  correction magnitude {np.linalg.norm(trs,axis=1).min():.2f}'
          f'..{np.linalg.norm(trs,axis=1).max():.2f} m')
    return cs, slerp, trs


def T_at(s, cs, slerp, trs):
    s = float(np.clip(s, cs[0], cs[-1]))
    R = slerp([s])[0].as_matrix()
    t = np.stack([np.interp(s, cs, trs[:, i]) for i in range(3)])
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = t
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--views', required=True, help='harvested run1 view dir')
    ap.add_argument('--out', required=True, help='output dir for aligned cameras.json')
    ap.add_argument('--reloc', default=f'{HERE}/run1_reloc.npz')
    a = ap.parse_args()

    cs, slerp, trs = build_field(a.reloc)
    meta = json.load(open(f'{HERE}/{a.views}/cameras.json'))
    V = meta['views']

    # run1 arc length, measured on the harvested camera centres
    C0 = np.array([v['c'] for v in V])
    s_cam = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(C0, axis=0), axis=1))]

    moved = []
    for v, s in zip(V, s_cam):
        M = T_at(s, cs, slerp, trs)
        c = np.array(v['c']); R = np.array(v['R']); T = np.array(v['T'])
        # world points transform as p' = M p, so a camera that was
        #   p_cam = R p + T
        # becomes, in the new frame,
        #   p_cam = R M^-1 p' + T   ->   R' = R M^-1[:3,:3],  T' = T - R' M[:3,3]
        Mi = np.linalg.inv(M)
        Rn = R @ Mi[:3, :3]
        Tn = T + R @ Mi[:3, 3]
        cn = M[:3, :3] @ c + M[:3, 3]
        moved.append(float(np.linalg.norm(cn - c)))
        v['R'] = Rn.tolist(); v['T'] = Tn.tolist(); v['c'] = cn.tolist()
        v['s'] = float(s)

    os.makedirs(f'{HERE}/{a.out}', exist_ok=True)
    meta['aligned_from'] = a.views
    meta['reloc'] = os.path.basename(a.reloc)
    json.dump(meta, open(f'{HERE}/{a.out}/cameras.json', 'w'))
    for sub in ('images', 'masks'):
        src = f'{HERE}/{a.views}/{sub}'
        dst = f'{HERE}/{a.out}/{sub}'
        if os.path.exists(src) and not os.path.exists(dst):
            os.symlink(src, dst)
    print(f'  moved cameras by {np.mean(moved):.2f} m mean, '
          f'{np.min(moved):.2f}..{np.max(moved):.2f} m')
    print(f'  wrote {HERE}/{a.out}/cameras.json  ({len(V)} views)')


if __name__ == '__main__':
    main()
