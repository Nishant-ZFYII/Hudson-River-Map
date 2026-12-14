#!/usr/bin/env python3
"""Render a coloured PCD to images: top-down and an oblique perspective view."""
import argparse, sys
import numpy as np, cv2


def read_pcd_rgb(path):
    with open(path, 'rb') as f:
        head = b''
        while b'DATA' not in head:
            head += f.read(4096)
        hpos = head.find(b'\n', head.find(b'DATA')) + 1
        meta = {}
        for line in head[:hpos].decode('ascii', 'replace').splitlines():
            p = line.split()
            if p: meta[p[0].upper()] = p[1:]
        n = int(meta['POINTS'][0])
        f.seek(hpos)
        arr = np.frombuffer(f.read(n * 16), np.float32).reshape(-1, 4)
    xyz = arr[:, :3].astype(np.float64)
    packed = arr[:, 3].copy().view(np.uint32)
    rgb = np.stack([(packed >> 16) & 255, (packed >> 8) & 255, packed & 255], 1).astype(np.uint8)
    return xyz, rgb


def render(xyz, rgb, eye, target, up, fov_deg, W, H):
    f = np.array(target) - np.array(eye); f /= np.linalg.norm(f)
    r = np.cross(f, up); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    Rw = np.stack([r, -u, f])                      # world -> camera
    pc = (xyz - np.array(eye)) @ Rw.T
    z = pc[:, 2]
    fl = (W / 2) / np.tan(np.radians(fov_deg) / 2)
    ok = z > 0.3
    px = (fl * pc[ok, 0] / z[ok] + W / 2).astype(np.int32)
    py = (fl * pc[ok, 1] / z[ok] + H / 2).astype(np.int32)
    zz, cc = z[ok], rgb[ok]
    m = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    px, py, zz, cc = px[m], py[m], zz[m], cc[m]
    o = np.argsort(-zz)                            # painter's algorithm
    img = np.zeros((H, W, 3), np.uint8)
    img[py[o], px[o]] = cc[o][:, ::-1]             # RGB -> BGR
    return img


ap = argparse.ArgumentParser()
ap.add_argument('--pcd', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()

xyz, rgb = read_pcd_rgb(a.pcd)
print('  %d points   extent x %.1f..%.1f  y %.1f..%.1f  z %.1f..%.1f' % (
    len(xyz), xyz[:,0].min(), xyz[:,0].max(), xyz[:,1].min(), xyz[:,1].max(),
    xyz[:,2].min(), xyz[:,2].max()))
c = xyz.mean(0)
span = max(xyz[:,0].ptp(), xyz[:,1].ptp())

W, H = 1400, 900
views = [
    ('top-down', [c[0], c[1], c[2] + span * 0.95], c, [0, 1, 0], 55),
    ('oblique',  [c[0] - span*0.45, c[1] - span*0.5, c[2] + span*0.38], c, [0, 0, 1], 55),
    ('street level', [c[0], c[1] - span*0.55, c[2] + 2.0],
                     [c[0], c[1] + span*0.3, c[2] + 1.0], [0, 0, 1], 70),
]
panels = []
for lbl, eye, tgt, up, fov in views:
    img = render(xyz, rgb, eye, tgt, np.array(up, float), fov, W, H)
    cv2.putText(img, lbl, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2, cv2.LINE_AA)
    panels.append(img)
cv2.imwrite(a.out, np.vstack(panels))
print('  wrote %s' % a.out)
