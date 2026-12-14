#!/usr/bin/env python3
"""3D flythrough of the LiDAR map — no RGB, no SfM, no people.

Answers "can't we just reconstruct from the LiDAR alone?" — yes, and this is it.
The point cloud IS the 3D reconstruction: metrically accurate, and already
dynamic-object cleaned by visibility ray-casting (11-13% of points removed,
clustered at 1.72 m median height, i.e. pedestrians). Nothing here depends on
the camera, so nothing here contains a person.

Renders a perspective camera flown along the driven trajectory, with a z-buffer
so near surfaces occlude far ones. Colour is height, which reads well on a
projector.

    python3 lidar_flythrough.py --run run1 --seconds 30 --out present/08_flythrough.mp4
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


def render(pts, col, cam_pos, look, up, W, H, fov_deg, point_px):
    """Project points through a pinhole camera into a z-buffered image."""
    fwd = look - cam_pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up); right /= np.linalg.norm(right)
    true_up = np.cross(right, fwd)
    R = np.stack([right, true_up, fwd])          # world -> camera
    rel = (pts - cam_pos) @ R.T
    z = rel[:, 2]
    m = z > 0.6
    if not m.any():
        return np.zeros((H, W, 3), np.uint8)
    rel, z, c = rel[m], z[m], col[m]
    f = 0.5 * W / np.tan(np.radians(fov_deg) * 0.5)
    u = (f * rel[:, 0] / z + W * 0.5).astype(np.int32)
    v = (H * 0.5 - f * rel[:, 1] / z).astype(np.int32)
    m2 = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, z, c = u[m2], v[m2], z[m2], c[m2]
    if not len(u):
        return np.zeros((H, W, 3), np.uint8)
    zbuf = np.full((H, W), np.inf, np.float32)
    idx = np.full((H, W), -1, np.int64)
    order = np.argsort(-z)                       # far first, near overwrites
    zbuf[v[order], u[order]] = z[order]
    idx[v[order], u[order]] = order
    img = np.zeros((H, W, 3), np.float32)
    hit = idx >= 0
    img[hit] = c[idx[hit]]
    # fatten points so the cloud reads as a surface, not confetti
    if point_px > 1:
        out = img.copy()
        for dy in range(-point_px // 2, point_px // 2 + 1):
            for dx in range(-point_px // 2, point_px // 2 + 1):
                if dx == 0 and dy == 0:
                    continue
                out = np.maximum(out, np.roll(np.roll(img, dy, 0), dx, 1))
        img = out
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='run1')
    ap.add_argument('--map', default=None)
    ap.add_argument('--seconds', type=float, default=30.0)
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--width', type=int, default=1600)
    ap.add_argument('--height', type=int, default=900)
    ap.add_argument('--fov', type=float, default=70.0)
    ap.add_argument('--eye', type=float, default=12.0, help='camera height, m')
    ap.add_argument('--ahead', type=int, default=40, help='keyframes to look ahead')
    ap.add_argument('--back', type=float, default=14.0, help='trail behind, m')
    ap.add_argument('--point-px', type=int, default=3)
    ap.add_argument('--colour', default='height', choices=['height','reflectivity'])
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    mapdir = a.map or f'maps/{a.run}_M5'
    xyz, inten = read_pcd_xyzi(f'{mapdir}/pointcloud_map.pcd')
    print(f'  {len(xyz):,} points from {mapdir}', flush=True)
    t, k, _ = load_keyframe_poses(f'liosam/{a.run}_gps/transformations.pcd')

    if a.colour == 'height':
        z = xyz[:, 2]
        lo, hi = np.percentile(z, [2, 98])
        col = cm.viridis(np.clip((z - lo) / max(hi - lo, 1e-6), 0, 1))[:, :3].astype(np.float32)
    else:
        # Ouster reflectivity is a calibrated return-strength channel, so it reads
        # like a greyscale photograph: paving joints, line markings and signage all
        # separate from the surface around them. Real measured data -- no camera,
        # so no dependence on the extrinsic we could not recover.
        r = inten.astype(np.float32)
        lo, hi = np.percentile(r, [3, 97])
        g = np.clip((r - lo) / max(hi - lo, 1e-6), 0, 1) ** 0.75
        col = cm.bone(g)[:, :3].astype(np.float32)
    xyz = xyz.astype(np.float32)

    n_frames = int(a.seconds * a.fps)
    tmp = tempfile.mkdtemp(prefix='fly_')
    up = np.array([0, 0, 1.0], np.float32)
    for f in range(n_frames):
        s = f / max(n_frames - 1, 1)
        i = int(s * (len(k) - 1))
        j = min(i + a.ahead, len(k) - 1)         # look ahead down the path
        # chase camera: above and behind, pitched down. A ground-level camera
        # just fills the frame with pavement and reads as an abstract wash.
        fwd = k[j][:2] - k[i][:2]
        nrm = np.linalg.norm(fwd)
        fwd = fwd / nrm if nrm > 1e-3 else np.array([1.0, 0.0])
        pos = k[i].astype(np.float32).copy()
        pos[:2] -= (fwd * a.back).astype(np.float32)
        pos[2] += a.eye
        look = k[j].astype(np.float32).copy()
        if np.linalg.norm(look[:2] - pos[:2]) < 1.0:
            look = pos + np.array([1, 0, 0], np.float32)
        img = render(xyz, col, pos, look, up, a.width, a.height, a.fov, a.point_px)
        Image.fromarray(img).save(f'{tmp}/{f:05d}.jpg', quality=92)
        if (f + 1) % 60 == 0:
            print(f'  {f+1}/{n_frames}', flush=True)

    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(a.fps),
                    '-i', f'{tmp}/%05d.jpg', '-c:v', 'libx264', '-preset', 'slow',
                    '-crf', '20', '-pix_fmt', 'yuv420p', a.out], check=True)
    subprocess.run(['rm', '-rf', tmp])
    print(f'  wrote {a.out}')


if __name__ == '__main__':
    sys.exit(main())
