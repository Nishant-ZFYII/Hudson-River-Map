#!/usr/bin/env python3
"""Estimate the camera->LiDAR extrinsic by aligning projected LiDAR to imagery.

Target-free calibration. For a candidate extrinsic the LiDAR map is projected
into each camera frame using the LiDAR pose at that instant; the score is how
well the projected reflectivity image agrees with the camera image. Optimise the
six degrees of freedom to maximise agreement.

Why not SfM: COLMAP registered 305 images but the geometry is degenerate --
run 1's cameras collapsed to a single point (extent 2e-4) and run 2's path is
almost perfectly straight (collinearity 0.085). A monocular reconstruction of a
straight forward-facing drive is ill-conditioned, so those poses cannot carry a
corridor map. The LiDAR poses are metric and already solved, so the only unknown
worth recovering is the fixed sensor offset.

Prior: the Ouster is mounted BACKWARD relative to travel (measured -173.2 deg)
and the camera looks forward, so the yaw between them starts near 180 deg. The
sensor kit config independently carries yaw 3.14159 for os_lidar, which agrees.

Score is normalised mutual information between the projected reflectivity and
image luma -- robust to the fact that LiDAR reflectivity and camera brightness
are related but not proportional.

    python3 calib_lidar_cam.py --run run2 --frames 24 --out present/extrinsic_lc.json
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

sys.path.insert(0, '/home/asas_labs/hudson')
from mapio import read_pcd_xyzi              # noqa: E402
from rerender import load_keyframe_poses     # noqa: E402

WORK = os.path.expanduser('~/hudson/present/splat')
# Astra 2 colour: 1280x720. COLMAP fitted f ~ 1791 px on the raw frames, which
# is a ~39 deg horizontal FOV -- consistent with the Astra 2 colour module.
FX = FY = 1791.4
CX, CY = 640.0, 360.0


def nmi(a, b, bins=32):
    """Normalised mutual information between two images, valid pixels only."""
    m = (a > 0) & np.isfinite(b)
    if m.sum() < 500:
        return 0.0
    x, y = a[m], b[m]
    h, _, _ = np.histogram2d(x, y, bins=bins)
    p = h / h.sum()
    px, py = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    hi = -(p[nz] * np.log(p[nz])).sum()
    hx = -(px[px > 0] * np.log(px[px > 0])).sum()
    hy = -(py[py > 0] * np.log(py[py > 0])).sum()
    return 0.0 if hi <= 0 else (hx + hy) / hi


def project(P, I, T_map_cam, W, H, scale):
    """Render LiDAR reflectivity from the camera pose T_map_cam."""
    R = T_map_cam[:3, :3]; t = T_map_cam[:3, 3]
    rel = (P - t) @ R                      # world -> camera
    z = rel[:, 2]
    m = (z > 1.0) & (z < 70.0)
    if m.sum() < 200:
        return np.zeros((H, W), np.float32)
    rel, z, ii = rel[m], z[m], I[m]
    u = (FX * scale * rel[:, 0] / z + CX * scale).astype(np.int32)
    v = (FY * scale * rel[:, 1] / z + CY * scale).astype(np.int32)
    k = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, z, ii = u[k], v[k], z[k], ii[k]
    if not len(u):
        return np.zeros((H, W), np.float32)
    out = np.zeros((H, W), np.float32)
    zb = np.full((H, W), np.inf, np.float32)
    order = np.argsort(-z)
    zb[v[order], u[order]] = z[order]
    out[v[order], u[order]] = ii[order]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='run2')
    ap.add_argument('--map', default='maps/hudson_M4_merged')
    ap.add_argument('--frames', type=int, default=24)
    ap.add_argument('--scale', type=float, default=0.35, help='render at this fraction')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    xyz, inten = read_pcd_xyzi(f'{a.map}/pointcloud_map_view.pcd')
    P = xyz.astype(np.float32)
    I = np.clip(inten.astype(np.float32) / max(np.percentile(inten, 99), 1), 0, 1)
    print(f'  map {len(P):,} points', flush=True)

    t, k, q = load_keyframe_poses(f'liosam/{a.run}_gps/transformations.pcd')
    rows = list(csv.DictReader(open(os.path.join(WORK, a.run, 'frames.csv'))))
    sel = rows[::max(1, len(rows) // a.frames)][:a.frames]
    W = int(1280 * a.scale); H = int(720 * a.scale)

    obs = []
    for r in sel:
        st = float(r['stamp'])
        i = int(np.argmin(np.abs(t - st)))
        if abs(t[i] - st) > 0.4:
            continue
        img = Image.open(os.path.join(WORK, a.run, r['file'])).convert('L').resize((W, H))
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = Rotation.from_quat(q[i]).as_matrix()
        T[:3, 3] = k[i]
        obs.append((T, np.asarray(img, np.float32) / 255.0))
    print(f'  {len(obs)} frames for calibration at {W}x{H}', flush=True)

    def cost(p):
        rpy = p[:3]; tr = p[3:]
        # The camera sits ~5 cm in front of the LiDAR (measured on the vehicle),
        # so translation is effectively known. Penalise any solution that drifts
        # away from that ball rather than letting a 6-DOF fit wander -- with a
        # near-straight trajectory the translation is weakly observable and would
        # otherwise absorb rotation error.
        d = np.linalg.norm(tr)
        pen = 0.0 if d < 0.12 else 8.0 * (d - 0.12) ** 2
        Rlc = Rotation.from_euler('xyz', rpy, degrees=True).as_matrix()
        Tlc = np.eye(4, dtype=np.float32)
        Tlc[:3, :3] = Rlc; Tlc[:3, 3] = tr
        s = 0.0
        for T_map_lidar, gray in obs:
            T_map_cam = T_map_lidar @ Tlc
            proj = project(P, I, T_map_cam, W, H, a.scale)
            s += nmi(proj, gray)
        return -s / len(obs) + pen

    # Camera looks forward, LiDAR backward -> ~180 deg yaw between them. The
    # LiDAR frame is x-forward/z-up; a camera is x-right/y-down/z-forward, so the
    # base rotation also swaps axes. Seed a few plausible bases and keep the best.
    seeds = []
    for yaw in (180.0, 0.0):
        for t0 in ([-0.05, 0.0, 0.0], [0.05, 0.0, 0.0]):
            seeds.append([-90.0, 0.0, yaw - 90.0] + t0)
            seeds.append([-90.0, 0.0, yaw + 90.0] + t0)
    best = None
    for s0 in seeds:
        c = cost(np.array(s0))
        print(f'  seed rpy={s0[:3]} -> NMI {-c:.4f}', flush=True)
        if best is None or c < best[0]:
            best = (c, np.array(s0))
    print(f'  best seed NMI {-best[0]:.4f}', flush=True)

    res = minimize(cost, best[1], method='Nelder-Mead',
                   options={'maxiter': 260, 'xatol': 0.02, 'fatol': 1e-4})
    rpy, tr = res.x[:3], res.x[3:]
    print(f'\n  optimised NMI {-res.fun:.4f}  (seed {-best[0]:.4f})')
    print(f'  rpy  {rpy.round(2)} deg')
    print(f'  xyz  {tr.round(3)} m')
    gain = (-res.fun) - (-best[0])
    ok = (-res.fun) > 0.06 and gain > 0.002
    print(f'  verdict: {"plausible" if ok else "NOT converged — do not colour from this"}')
    json.dump({'rpy_deg': rpy.tolist(), 'xyz_m': tr.tolist(),
               'nmi': float(-res.fun), 'seed_nmi': float(-best[0]),
               'frames': len(obs), 'usable': bool(ok)}, open(a.out, 'w'), indent=1)
    print(f'  wrote {a.out}')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
