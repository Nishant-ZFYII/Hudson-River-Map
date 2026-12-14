#!/usr/bin/env python3
"""Render the cloud straight to a PNG -- no browser, no LOD, every point.

This is the ground truth: it reads the PCD and paints the nearest point per
pixel, so what you see is the data, not a Potree subsample.

    ./splatenv/bin/python look.py --y -1020            # top-down, 40 m around y
    ./splatenv/bin/python look.py --y -1020 --view side
    ./splatenv/bin/python look.py --y -500 --len 80 --res 0.01 --out foo.png
"""
import argparse, numpy as np, cv2

def load(p, ylo, yhi):
    f = open(p, 'rb'); hdr = {}
    while True:
        L = f.readline().decode().strip()
        if L.split()[0] == 'DATA': break
        hdr[L.split()[0]] = L.split()[1:]
    n = int(hdr['POINTS'][0]); ps = sum(int(x) for x in hdr['SIZE'])
    out_xyz = []; out_rgb = []
    CH = 4_000_000
    for off in range(0, n, CH):
        k = min(CH, n - off)
        b = np.frombuffer(f.read(k * ps), np.uint8).reshape(k, ps)
        y = b[:, 4:8].copy().view(np.float32).ravel()
        s = (y > ylo) & (y < yhi)
        if not s.any(): continue
        b = b[s]
        xyz = np.empty((len(b), 3), np.float32)
        for i in range(3): xyz[:, i] = b[:, 4*i:4*i+4].copy().view(np.float32).ravel()
        out_xyz.append(xyz); out_rgb.append(b[:, 12:16].copy())
    return np.vstack(out_xyz), np.vstack(out_rgb)

a = argparse.ArgumentParser()
a.add_argument('--pcd', default='/home/asas_labs/hudson/present/hudson_run2_clean.pcd')
a.add_argument('--y', type=float, required=True, help='centre along the esplanade')
a.add_argument('--len', type=float, default=40.0, help='metres of esplanade to show')
a.add_argument('--res', type=float, default=0.015, help='metres per pixel')
a.add_argument('--view', default='top', choices=['top', 'side'])
a.add_argument('--gain', type=float, default=1.0, help='brightness; 1.0 = untouched')
a.add_argument('--out', default='/home/asas_labs/hudson/present/look.png')
a = a.parse_args()

xyz, rgb = load(a.pcd, a.y - a.len/2, a.y + a.len/2)
print(f'{len(xyz):,} points in the slice')

if a.view == 'top':
    h_ax, v_ax, d_ax, flip = 0, 1, 2, True        # x across, y along, z depth
else:
    h_ax, v_ax, d_ax, flip = 1, 2, 0, False       # y along, z up, x depth

h = xyz[:, h_ax]; v = xyz[:, v_ax]; d = xyz[:, d_ax]
h0, h1 = np.percentile(h, [0.3, 99.7]); v0, v1 = np.percentile(v, [0.3, 99.7])
W = int((h1 - h0) / a.res); H = int((v1 - v0) / a.res)
W = max(min(W, 9000), 16); H = max(min(H, 14000), 16)
img = np.zeros((H, W, 3), np.uint8)
ih = ((h - h0) / (h1 - h0) * (W - 1)).astype(np.int32)
iv = (((v1 - v) if flip else (v1 - v)) / (v1 - v0) * (H - 1)).astype(np.int32)
k = (ih >= 0) & (ih < W) & (iv >= 0) & (iv < H)
ih, iv, d, c = ih[k], iv[k], d[k], rgb[k]
o = np.argsort(d)                                  # nearest painted last
img[iv[o], ih[o]] = c[o][:, :3]
if a.gain != 1.0: img = cv2.convertScaleAbs(img, alpha=a.gain)
cv2.imwrite(a.out, img)
print(f'{a.out}  {W}x{H}  {100*img.any(2).mean():.1f}% of pixels have a point'
      f'  (gain {a.gain})')
