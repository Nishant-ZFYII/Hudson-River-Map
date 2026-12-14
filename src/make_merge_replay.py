#!/usr/bin/env python3
"""Both runs revealing the map at once, converging in the middle.

Run 1 enters from Pier 40 heading south; run 2 enters from Pier 25 heading
north. Played together on one canvas they build the map inward from both ends
and meet mid-corridor. No vehicle marker and no trail -- the map drawing itself
is the whole subject.

Each raster cell is tagged with how far along EACH run it was first seen, and is
only ever claimed by a run that actually passed within `--reach` metres of it.
Without that a run would reveal ground it never observed, on the strength of a
nearest-keyframe index alone.

    python3 make_merge_replay.py --seconds 35 --out present/09_merge_replay.mp4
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', default='maps/hudson_M4_merged')
    ap.add_argument('--seconds', type=float, default=35.0)
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--cell', type=float, default=0.25)
    ap.add_argument('--reach', type=float, default=55.0,
                    help='a run may only reveal cells it passed within, metres')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    xyz, _ = read_pcd_xyzi(f'{a.map}/pointcloud_map_view.pcd')
    print(f'  map {len(xyz):,} points', flush=True)

    x0, x1 = xyz[:, 0].min(), xyz[:, 0].max()
    y0, y1 = xyz[:, 1].min(), xyz[:, 1].max()
    nx = int((x1 - x0) / a.cell) + 1
    ny = int((y1 - y0) / a.cell) + 1
    ix = np.clip(((xyz[:, 0] - x0) / a.cell).astype(np.int32), 0, nx - 1)
    iy = np.clip(((xyz[:, 1] - y0) / a.cell).astype(np.int32), 0, ny - 1)
    height = np.full((nx, ny), -np.inf, np.float32)
    np.maximum.at(height, (ix, iy), xyz[:, 2])
    filled = np.isfinite(height)
    print(f'  raster {nx}x{ny}, {filled.sum():,} cells', flush=True)

    cx = x0 + (np.arange(nx) + 0.5) * a.cell
    cy = y0 + (np.arange(ny) + 0.5) * a.cell
    gx, gy = np.meshgrid(cx, cy, indexing='ij')
    Q = np.stack([gx[filled], gy[filled]], axis=1)

    frac = {}
    for run in ('run1', 'run2'):
        _, k, _ = load_keyframe_poses(f'liosam/{run}_gps/transformations.pcd')
        d, near = cKDTree(k[:, :2]).query(Q, workers=-1)
        f = near.astype(np.float32) / max(len(k) - 1, 1)     # 0..1 along that run
        f[d > a.reach] = np.inf                              # never saw it
        frac[run] = f
        print(f'  {run}: {np.isfinite(f).sum():,} cells within {a.reach:.0f} m', flush=True)

    n_frames = int(a.seconds * a.fps)
    lo, hi = np.percentile(height[filled], [2, 98])
    vals = height[filled]
    tmp = tempfile.mkdtemp(prefix='merge_')
    for i in range(n_frames):
        s = (i + 1) / n_frames
        show = (frac['run1'] <= s) | (frac['run2'] <= s)
        img = np.full((nx, ny), np.nan, np.float32)
        sel = np.zeros((nx, ny), bool)
        sel[filled] = show
        img[sel] = vals[show]

        fig, ax = plt.subplots(figsize=(16, 5.2))
        ax.set_facecolor('#0b0f12')
        ax.imshow(img, origin='lower', cmap='viridis', vmin=lo, vmax=hi,
                  extent=[y0, y1, x0, x1], aspect='equal', interpolation='nearest')
        pct = 100.0 * show.sum() / max(len(show), 1)
        ax.set_title('Hudson River Park Esplanade — both runs building the map\n'
                     f'Pier 40 ⟶   ⟵ Pier 25      {pct:5.1f}% mapped',
                     fontsize=11, color='w', family='monospace')
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        fig.patch.set_facecolor('#0b0f12')
        fig.tight_layout()
        fig.savefig(f'{tmp}/{i:05d}.png', dpi=150, facecolor='#0b0f12')
        plt.close(fig)
        if (i + 1) % 60 == 0:
            print(f'  {i+1}/{n_frames}', flush=True)

    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(a.fps),
                    '-i', f'{tmp}/%05d.png', '-c:v', 'libx264', '-preset', 'slow',
                    '-crf', '18', '-pix_fmt', 'yuv420p', a.out], check=True)
    subprocess.run(['rm', '-rf', tmp])
    print(f'  wrote {a.out}')


if __name__ == '__main__':
    sys.exit(main())
