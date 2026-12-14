#!/usr/bin/env python3
"""Draw projected LiDAR silhouette points on the photo. If the extrinsic is
right they trace real object boundaries: railings, posts, steps, people."""
import argparse, json, os, sys
import numpy as np, cv2
sys.path.insert(0, '/home/asas_labs/hudson/present')
import calib_io as C
from azimuth_sweep2 import sensor_edges, R_az

ap = argparse.ArgumentParser()
ap.add_argument('--dir', default='/home/asas_labs/hudson/present/pairs2_run2')
ap.add_argument('--calib', default='/home/asas_labs/hudson/present/extrinsic_solved.json')
ap.add_argument('--idx', default='3,9')
ap.add_argument('--maxrange', type=float, default=30.0)
ap.add_argument('--out', default='edges_overlay.png')
a = ap.parse_args()

cal = json.load(open(a.calib))
Rs = np.array(cal['R_cam_lidar']); ts = np.array(cal['t_cam_in_lidar_m'])
Rseed = R_az(np.radians(180.0))

panels = []
for ix in [int(x) for x in a.idx.split(',')]:
    bgr = cv2.imread(os.path.join(a.dir, '%03d.png' % ix))
    d = np.load(os.path.join(a.dir, '%03d.npz' % ix))
    em = sensor_edges(d, frac=0.10)
    pts = np.stack([d['x'], d['y'], d['z']], -1).astype(np.float64)[em]
    pts = pts[np.linalg.norm(pts, axis=1) < a.maxrange]
    for lbl, R, t in (('SEED az=180 (before refine)', Rseed, np.zeros(3)),
                      ('SOLVED (after refine)', Rs, ts)):
        pc = (pts - t) @ R.T
        u, v, z, m = C.project(pc)
        img = bgr.copy()
        uu, vv = u[m].astype(np.int32), v[m].astype(np.int32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                img[np.clip(vv+dy, 0, C.H-1), np.clip(uu+dx, 0, C.W-1)] = (40, 255, 40)
        panels.append(('pair %03d  %s  [%d edge pts]' % (ix, lbl, int(m.sum())), img))

sc = 0.5
tw, th = int(C.W*sc), int(C.H*sc)
sheet = np.full(((th+20)*len(panels), tw, 3), 18, np.uint8)
for i, (lbl, img) in enumerate(panels):
    y = i*(th+20)
    sheet[y+20:y+20+th] = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
    cv2.putText(sheet, lbl, (6, y+14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240,240,245), 1, cv2.LINE_AA)
cv2.imwrite(a.out, sheet)
print('  wrote %s' % a.out)
