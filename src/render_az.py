#!/usr/bin/env python3
"""Render the scan projected into its photo at given azimuths, for visual check."""
import argparse, json, os, sys
import numpy as np, cv2
sys.path.insert(0, '/home/asas_labs/hudson/present')
import calib_io as C
from azimuth_sweep2 import R_az

ap = argparse.ArgumentParser()
ap.add_argument('--dir', default='/home/asas_labs/hudson/present/pairs2_run2')
ap.add_argument('--idx', type=int, default=3)
ap.add_argument('--az', default='150,180,210')
ap.add_argument('--out', default='render_az.png')
a = ap.parse_args()

bgr = cv2.imread(os.path.join(a.dir, '%03d.png' % a.idx))
d = np.load(os.path.join(a.dir, '%03d.npz' % a.idx))
xyz = np.stack([d['x'], d['y'], d['z']], -1).astype(np.float64).reshape(-1, 3)
rng = d['rng'].ravel()
ok = (rng > 0) & np.isfinite(xyz).all(1)
xyz = xyz[ok]
from matplotlib import cm

panels = [('photograph', bgr)]
for ph in [float(x) for x in a.az.split(',')]:
    R = R_az(np.radians(ph))
    p_c = xyz @ R.T
    u, v, z, m = C.project(p_c)
    img = bgr.copy()
    if m.sum():
        uu, vv, zz = u[m].astype(np.int32), v[m].astype(np.int32), z[m]
        o = np.argsort(-zz); uu, vv, zz = uu[o], vv[o], zz[o]
        col = (cm.turbo(np.clip((zz - 1) / 40, 0, 1))[:, :3] * 255).astype(np.uint8)[:, ::-1]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                img[np.clip(vv + dy, 0, C.H - 1), np.clip(uu + dx, 0, C.W - 1)] = col
    panels.append(('azimuth %.0f deg  [%d pts]' % (ph, int(m.sum())), img))

sc = 0.52
tw, th = int(C.W * sc), int(C.H * sc)
sheet = np.full(((th + 22) * len(panels), tw, 3), 18, np.uint8)
for i, (lbl, img) in enumerate(panels):
    y = i * (th + 22)
    sheet[y + 22:y + 22 + th] = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
    cv2.putText(sheet, lbl, (6, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 245), 1, cv2.LINE_AA)
cv2.imwrite(a.out, sheet)
print('  wrote %s' % a.out)
