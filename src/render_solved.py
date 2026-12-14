#!/usr/bin/env python3
"""Overlay the scan on its photo using the solved extrinsic, for visual validation."""
import argparse, json, os, sys
import numpy as np, cv2
sys.path.insert(0, '/home/asas_labs/hudson/present')
import calib_io as C
from matplotlib import cm

ap = argparse.ArgumentParser()
ap.add_argument('--dir', default='/home/asas_labs/hudson/present/pairs2_run2')
ap.add_argument('--calib', default='/home/asas_labs/hudson/present/extrinsic_solved.json')
ap.add_argument('--idx', default='3,7,11')
ap.add_argument('--out', default='solved_overlay.png')
a = ap.parse_args()

cal = json.load(open(a.calib))
R = np.array(cal['R_cam_lidar']); t = np.array(cal['t_cam_in_lidar_m'])
print('  using R_cam_lidar + t=%s' % np.round(t, 4))

panels = []
for ix in [int(x) for x in a.idx.split(',')]:
    bgr = cv2.imread(os.path.join(a.dir, '%03d.png' % ix))
    d = np.load(os.path.join(a.dir, '%03d.npz' % ix))
    xyz = np.stack([d['x'], d['y'], d['z']], -1).astype(np.float64).reshape(-1, 3)
    rng = d['rng'].ravel()
    ok = (rng > 0) & np.isfinite(xyz).all(1)
    xyz = xyz[ok]
    pc = (xyz - t) @ R.T
    u, v, z, m = C.project(pc)
    img = bgr.copy()
    uu, vv, zz = u[m].astype(np.int32), v[m].astype(np.int32), z[m]
    o = np.argsort(-zz); uu, vv, zz = uu[o], vv[o], zz[o]
    col = (cm.turbo(np.clip((zz - 1) / 35, 0, 1))[:, :3] * 255).astype(np.uint8)[:, ::-1]
    img[vv, uu] = col
    for dy in (-1, 1):
        img[np.clip(vv + dy, 0, C.H - 1), uu] = col
    panels.append(('pair %03d  solved extrinsic  [%d pts]' % (ix, int(m.sum())), img))
    panels.append(('pair %03d  photograph' % ix, bgr))

sc = 0.5
tw, th = int(C.W * sc), int(C.H * sc)
sheet = np.full(((th + 20) * len(panels), tw, 3), 18, np.uint8)
for i, (lbl, img) in enumerate(panels):
    y = i * (th + 20)
    sheet[y + 20:y + 20 + th] = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
    cv2.putText(sheet, lbl, (6, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 245), 1, cv2.LINE_AA)
cv2.imwrite(a.out, sheet)
print('  wrote %s' % a.out)
