#!/usr/bin/env python3
"""Dense LiDAR corridor render with Eye-Dome Lighting — no camera, no extrinsic.

A raw point cloud reads as confetti because nothing shades it: every point is
flat colour with no cue to surface orientation. Eye-Dome Lighting fixes that
using only the depth buffer. For each pixel it compares depth against its
neighbours and darkens where the discontinuity is large, so edges, kerbs, tree
trunks and railings get outlined and flat ground stays clean. The cloud then
reads as geometry rather than as dots.

This is the same trick Potree and CloudCompare use, and it needs nothing but the
LiDAR — no RGB, no camera->LiDAR calibration, no SfM.

    python3 lidar_render_edl.py --map maps/hudson_M6_merged_graded \
        --seconds 30 --out present/12_edl_flythrough.mp4
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
from matplotlib import cm

sys.path.insert(0, '/home/asas_labs/hudson')
from mapio import read_pcd_xyzi              # noqa: E402
from rerender import load_keyframe_poses     # noqa: E402


def render(pts, col, cam, look, up, W, H, fov, splat):
    """Z-buffered point render returning colour and linear depth."""
    fwd = look - cam; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up); right /= np.linalg.norm(right)
    tu = np.cross(right, fwd)
    R = np.stack([right, tu, fwd])
    rel = (pts - cam) @ R.T
    z = rel[:, 2]
    m = (z > 0.8) & (z < 140.0)
    if m.sum() < 50:
        return np.zeros((H, W, 3), np.float32), np.full((H, W), np.inf, np.float32)
    rel, z, c = rel[m], z[m], col[m]
    f = 0.5 * W / np.tan(np.radians(fov) * 0.5)
    u = (f * rel[:, 0] / z + W * 0.5).astype(np.int32)
    v = (H * 0.5 - f * rel[:, 1] / z).astype(np.int32)
    k = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, z, c = u[k], v[k], z[k], c[k]
    if not len(u):
        return np.zeros((H, W, 3), np.float32), np.full((H, W), np.inf, np.float32)
    order = np.argsort(-z)                       # far first so near overwrites
    u, v, z, c = u[order], v[order], z[order], c[order]
    zb = np.full((H, W), np.inf, np.float32)
    img = np.zeros((H, W, 3), np.float32)
    zb[v, u] = z
    img[v, u] = c
    # splat: grow each sample so near-field gaps close, keeping the nearest depth
    for _ in range(splat):
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            zs = np.roll(np.roll(zb, dy, 0), dx, 1)
            cs = np.roll(np.roll(img, dy, 0), dx, 1)
            take = zs < zb
            zb = np.where(take, zs, zb)
            img = np.where(take[..., None], cs, img)
    return img, zb


def edl(zb, strength=180.0, radius=2):
    """Eye-dome lighting from the depth buffer."""
    valid = np.isfinite(zb)
    lz = np.where(valid, np.log(np.maximum(zb, 1e-3)), 0.0)
    resp = np.zeros_like(lz)
    n = 0
    for dy, dx in ((0, radius), (0, -radius), (radius, 0), (-radius, 0),
                   (radius, radius), (-radius, -radius), (radius, -radius), (-radius, radius)):
        ls = np.roll(np.roll(lz, dy, 0), dx, 1)
        vs = np.roll(np.roll(valid, dy, 0), dx, 1)
        d = np.where(valid & vs, lz - ls, 0.0)
        resp += np.maximum(0.0, -d)              # neighbour nearer => we are behind
        n += 1
    resp /= max(n, 1)
    return np.exp(-strength * resp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', default='maps/hudson_M6_merged_graded')
    ap.add_argument('--run', default='run1')
    ap.add_argument('--seconds', type=float, default=30.0)
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--width', type=int, default=1600)
    ap.add_argument('--height', type=int, default=900)
    ap.add_argument('--fov', type=float, default=62.0)
    ap.add_argument('--eye', type=float, default=26.0)
    ap.add_argument('--back', type=float, default=34.0)
    ap.add_argument('--ahead', type=int, default=55)
    ap.add_argument('--splat', type=int, default=2)
    ap.add_argument('--strength', type=float, default=55.0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    xyz, inten = read_pcd_xyzi(f'{a.map}/pointcloud_map.pcd')
    print(f'  {len(xyz):,} points', flush=True)
    z = xyz[:, 2]
    lo, hi = np.percentile(z, [2, 97])
    # Reflectivity carries the surface detail (paving joints, markings, kerbs), so
    # drive brightness from it and use elevation only as a restrained tint. A full
    # rainbow ramp buries the detail the scan actually measured.
    r = inten.astype(np.float32)
    rl, rh = np.percentile(r, [4, 96])
    lum = np.clip((r - rl) / max(rh - rl, 1e-6), 0, 1) ** 0.7 * 0.78 + 0.22
    h = np.clip((z - lo) / max(hi - lo, 1e-6), 0, 1)
    tint = cm.cividis(h)[:, :3] * 0.55 + 0.45          # muted, keeps luminance
    col = np.clip(tint * lum[:, None] * 1.25, 0, 1).astype(np.float32)
    pts = xyz.astype(np.float32)

    t, k, _ = load_keyframe_poses(f'liosam/{a.run}_gps/transformations.pcd')
    n_frames = int(a.seconds * a.fps)
    up = np.array([0, 0, 1.0], np.float32)
    tmp = tempfile.mkdtemp(prefix='edl_')
    for i in range(n_frames):
        s = i / max(n_frames - 1, 1)
        j = int(s * (len(k) - 1))
        jj = min(j + a.ahead, len(k) - 1)
        fwd = k[jj][:2] - k[j][:2]
        nn = np.linalg.norm(fwd)
        fwd = fwd / nn if nn > 1e-3 else np.array([1.0, 0.0])
        cam = k[j].astype(np.float32).copy()
        cam[:2] -= (fwd * a.back).astype(np.float32); cam[2] += a.eye
        look = k[jj].astype(np.float32).copy(); look[2] += 1.0
        img, zb = render(pts, col, cam, look, up, a.width, a.height, a.fov, a.splat)
        sh = edl(zb, a.strength)
        out = np.clip(img * (0.30 + 0.70 * sh[..., None]) * 1.25, 0, 1)
        Image.fromarray((out * 255).astype(np.uint8)).save(f'{tmp}/{i:05d}.jpg', quality=93)
        if (i + 1) % 60 == 0:
            print(f'  {i+1}/{n_frames}', flush=True)

    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(a.fps),
                    '-i', f'{tmp}/%05d.jpg', '-c:v', 'libx264', '-preset', 'slow',
                    '-crf', '19', '-pix_fmt', 'yuv420p', a.out], check=True)
    subprocess.run(['rm', '-rf', tmp])
    print(f'  wrote {a.out}')


if __name__ == '__main__':
    sys.exit(main())
