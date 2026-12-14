#!/usr/bin/env python3
"""Project the clean LiDAR cloud into the harvested views using the stored poses.

If the pose chain (LIO-SAM track x solved extrinsic x undistorted intrinsics) is
right, the projected cloud lands on the photo's structures. This is the one test
that has to pass before any training time is spent: every gaussian inherits
these poses.
"""
import argparse, json, os, sys
import numpy as np, cv2
sys.path.insert(0, '/home/asas_labs/hudson/present')
from view3d import load as load_pcd

HERE = '/home/asas_labs/hudson/present'

ap = argparse.ArgumentParser()
ap.add_argument('--dir', default='splat_t')
ap.add_argument('--pcd', default='hudson_run2_clean3.pcd')
ap.add_argument('--n', type=int, default=4)
ap.add_argument('--out', default='pose_check.png')
ap.add_argument('--range', type=float, default=40.0)
a = ap.parse_args()

meta = json.load(open(f'{HERE}/{a.dir}/cameras.json'))
V = meta['views']; K = np.array(meta['K']); W, H = meta['w'], meta['h']
cs = np.array([v['c'] for v in V])
ylo, yhi = cs[:, 1].min() - a.range, cs[:, 1].max() + a.range
print(f'  {len(V)} views, y {ylo:.0f}..{yhi:.0f}')
xyz, rgb = load_pcd(f'{HERE}/{a.pcd}', ylo, yhi)
print(f'\n  {len(xyz):,} cloud points in slice')

rows = []
pick = np.linspace(0, len(V) - 1, a.n).astype(int)
for j in pick:
    v = V[j]
    R = np.array(v['R']); T = np.array(v['T']); c = np.array(v['c'])
    d = np.linalg.norm(xyz - c, axis=1)
    s = d < a.range
    p = xyz[s] @ R.T + T
    good = p[:, 2] > 0.4
    p, col, dd = p[good], rgb[s][good], p[good, 2]
    u = (K[0, 0] * p[:, 0] / p[:, 2] + K[0, 2]).astype(np.int32)
    vv = (K[1, 1] * p[:, 1] / p[:, 2] + K[1, 2]).astype(np.int32)
    m = (u >= 0) & (u < W) & (vv >= 0) & (vv < H)
    u, vv, col, dd = u[m], vv[m], col[m], dd[m]
    o = np.argsort(-dd)                       # painter's algorithm, far first
    proj = np.zeros((H, W, 3), np.uint8)
    proj[vv[o], u[o]] = (col[o][:, ::-1] * 255).astype(np.uint8)
    img = cv2.imread(f'{HERE}/{a.dir}/images/{v["i"]:05d}.jpg')
    msk = cv2.imread(f'{HERE}/{a.dir}/masks/{v["i"]:05d}.png', 0)
    shown = img.copy(); shown[msk == 0] = (0, 0, 255)
    # blend: cloud over photo, where the cloud has a point
    hit = proj.any(axis=2)
    ov = img.copy(); ov[hit] = proj[hit]
    lab = np.zeros((28, W * 3, 3), np.uint8)
    cv2.putText(lab, f'view {v["i"]}  t={v["t"]-meta["views"][0]["t"]:.0f}s  '
                f'{m.sum():,} pts projected   [photo | masked red | cloud projected]',
                (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    rows.append(np.vstack([lab, np.hstack([img, shown, ov])]))
out = np.vstack(rows)
cv2.imwrite(a.out if os.path.isabs(a.out) else f'{HERE}/{a.out}', out)
print(f'  wrote {HERE}/{a.out}  ({out.shape[1]}x{out.shape[0]})')
