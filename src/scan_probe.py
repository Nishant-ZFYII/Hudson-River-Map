#!/usr/bin/env python3
"""Project a single Ouster scan into its simultaneous photo, under each candidate
mounting. No map, no trajectory, no pose interpolation -- the scan and the image
are from the same instant, so the only unknown is the rigid extrinsic.
"""
import argparse, json, os, sys
import numpy as np
import cv2
sys.path.insert(0, '/home/asas_labs/hudson/present')
import calib_io as C


def draw(photo, p_l, inten, R, t, radius=2):
    p_c = (p_l - t) @ R.T
    u, v, z, m = C.project(p_c)
    out = photo.copy()
    if m.sum() < 10:
        return out, 0
    u, v, z = u[m].astype(np.int32), v[m].astype(np.int32), z[m]
    order = np.argsort(-z)
    u, v, z = u[order], v[order], z[order]
    from matplotlib import cm
    col = (cm.turbo(np.clip((z - 1.0) / 40.0, 0, 1))[:, :3] * 255).astype(np.uint8)[:, ::-1]
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            out[np.clip(v + dy, 0, C.H - 1), np.clip(u + dx, 0, C.W - 1)] = col
    return out, len(u)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='/home/asas_labs/hudson/present/pairs_run2')
    ap.add_argument('--idx', type=int, default=6)
    ap.add_argument('--out', default='scan_probe.png')
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.dir, 'pairs.json')))[a.idx]
    photo = cv2.imread(os.path.join(a.dir, '%03d.png' % a.idx))
    d = np.load(os.path.join(a.dir, '%03d.npz' % a.idx))
    p_l, inten = d['xyz'].astype(np.float64), d['inten']
    print('  pair %03d  dt %.3f s  %d pts  lidar=%s cam=%s' % (
        a.idx, meta['pair_dt'], len(p_l), meta['lidar_frame'], meta['cam_frame']))

    panels = [('photograph (scan/img dt %.0f ms)' % (meta['pair_dt'] * 1000), photo)]
    for name, R in C.CANDIDATES.items():
        img, n = draw(photo, p_l, inten, R, np.zeros(3))
        panels.append(('%s  [%d pts in frame]' % (name, n), img))
        print('  %-24s %6d points land in frame' % (name, n))

    sc = 0.5
    tw, th = int(C.W * sc), int(C.H * sc)
    sheet = np.full(((th + 22) * len(panels), tw, 3), 18, np.uint8)
    for i, (lbl, img) in enumerate(panels):
        y = i * (th + 22)
        sheet[y + 22:y + 22 + th] = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.putText(sheet, lbl, (6, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 240), 1, cv2.LINE_AA)
    cv2.imwrite(a.out, sheet)
    print('  wrote %s' % a.out)


if __name__ == '__main__':
    main()
