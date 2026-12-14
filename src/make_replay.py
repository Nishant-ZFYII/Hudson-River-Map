#!/usr/bin/env python3
"""Render a map-building replay video for the presentation.

Produces a top-down animation of the LiDAR map revealing itself along the driven
path, with the kart position and a growing trail. Entirely offline -- no ROS, no
Foxglove, no screen recording, so the output is deterministic and repeatable.

Speed is set by --seconds: a 23-minute run compressed to 40 s is ~35x.

    python3 make_replay.py --run run1 --seconds 40 --out present/run1_replay.mp4

Implementation note: revealing 3.4 M scatter points per frame is far too slow.
Instead the map is rasterised ONCE into an image, and each pixel is tagged with
the trajectory index of the nearest path point. A frame is then just a mask
compare on that raster, which is fast enough to render at full resolution.
"""
import argparse
import os
import subprocess
import sys
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
from scipy.spatial import cKDTree        # noqa: E402

sys.path.insert(0, '/home/asas_labs/hudson')
from mapio import read_pcd_xyzi          # noqa: E402
from rerender import load_keyframe_poses  # noqa: E402

TITLE = {'run1': 'Run 1 — Pier 40 → Pier 25  (southbound)',
         'run2': 'Run 2 — Pier 25 → Pier 40  (northbound)'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, choices=['run1', 'run2'])
    ap.add_argument('--map', default=None, help='defaults to <run>_M5')
    ap.add_argument('--seconds', type=float, default=40.0)
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--cell', type=float, default=0.25, help='raster cell, metres')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    mapdir = a.map or f'maps/{a.run}_M5'
    xyz, _ = read_pcd_xyzi(f'{mapdir}/pointcloud_map_view.pcd')
    t, k, _ = load_keyframe_poses(f'liosam/{a.run}_gps/transformations.pcd')
    print(f'  map {len(xyz):,} points   trajectory {len(k)} keyframes', flush=True)

    # rasterise the map once, keeping max height per cell
    x0, x1 = xyz[:, 0].min(), xyz[:, 0].max()
    y0, y1 = xyz[:, 1].min(), xyz[:, 1].max()
    nx = int((x1 - x0) / a.cell) + 1
    ny = int((y1 - y0) / a.cell) + 1
    ix = np.clip(((xyz[:, 0] - x0) / a.cell).astype(np.int32), 0, nx - 1)
    iy = np.clip(((xyz[:, 1] - y0) / a.cell).astype(np.int32), 0, ny - 1)
    height = np.full((nx, ny), -np.inf, np.float32)
    np.maximum.at(height, (ix, iy), xyz[:, 2])
    filled = np.isfinite(height)
    print(f'  raster {nx} x {ny}  ({filled.sum():,} occupied cells)', flush=True)

    # tag every occupied cell with the trajectory index that first saw it
    cx = x0 + (np.arange(nx) + 0.5) * a.cell
    cy = y0 + (np.arange(ny) + 0.5) * a.cell
    gx, gy = np.meshgrid(cx, cy, indexing='ij')
    tree = cKDTree(k[:, :2])
    _, near = tree.query(np.stack([gx[filled], gy[filled]], axis=1), workers=-1)
    reveal = np.full((nx, ny), np.iinfo(np.int32).max, np.int32)
    reveal[filled] = near.astype(np.int32)
    print('  reveal index built', flush=True)

    n_frames = int(a.seconds * a.fps)
    speed = (t[-1] - t[0]) / a.seconds
    lo, hi = np.percentile(height[filled], [2, 98])

    tmp = tempfile.mkdtemp(prefix='replay_')
    for f in range(n_frames):
        frac = (f + 1) / n_frames
        idx = int(frac * (len(k) - 1))
        vis = np.where(reveal <= idx, height, np.nan)

        fig, ax = plt.subplots(figsize=(16, 5.2))
        ax.set_facecolor('#0b0f12')
        # north on x, east on y -> landscape, fits a 16:9 slide
        ax.imshow(vis, origin='lower', cmap='viridis', vmin=lo, vmax=hi,
                  extent=[y0, y1, x0, x1], aspect='equal', interpolation='nearest')
        ax.plot(k[:idx + 1, 1], k[:idx + 1, 0], '-', color='#00e5ff', lw=1.6)
        ax.plot(k[idx, 1], k[idx, 0], 'o', ms=10, mfc='#ff2d20', mec='w', mew=1.2)
        elapsed = t[idx] - t[0]
        dist = np.linalg.norm(np.diff(k[:idx + 1, :2], axis=0), axis=1).sum()
        ax.set_title(f'{TITLE[a.run]}\n'
                     f't+{elapsed/60:5.1f} min   {dist:6.0f} m   ×{speed:.0f} speed',
                     fontsize=10, color='w', family='monospace')
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        fig.patch.set_facecolor('#0b0f12')
        fig.tight_layout()
        fig.savefig(f'{tmp}/{f:05d}.png', dpi=150, facecolor='#0b0f12')
        plt.close(fig)
        if (f + 1) % 60 == 0:
            print(f'  {f+1}/{n_frames} frames', flush=True)

    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(a.fps),
                    '-i', f'{tmp}/%05d.png', '-c:v', 'libx264', '-preset', 'slow',
                    '-crf', '18', '-pix_fmt', 'yuv420p', a.out], check=True)
    subprocess.run(['rm', '-rf', tmp])
    print(f'  wrote {a.out}  ({a.seconds:.0f} s at {speed:.0f}x)')


if __name__ == '__main__':
    sys.exit(main())
