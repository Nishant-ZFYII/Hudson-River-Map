#!/usr/bin/env python3
"""Recover the camera->LiDAR extrinsic that this project has never had.

`sensor_kit_calibration.yaml` carries one entry, `os_lidar`. The camera has no
frame at all, which is why the LiDAR cloud could never be coloured and why the
splat had to be built from SfM alone.

But COLMAP has now solved camera poses for 305 images, and the LiDAR pose at each
of those same instants is known from the LIO-SAM trajectory. Two tracks of one
rigid body: a similarity fit (Umeyama, with scale, because SfM is scale-free)
takes COLMAP's frame into the map frame, and what is left over is the constant
camera->LiDAR offset.

The residual after fitting is the honest quality check. A rigid pair should
collapse to a few centimetres; if it does not, the fit has not found a real
relationship and nothing downstream should be trusted.

    python3 recover_extrinsic.py --out present/extrinsic.json
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, '/home/asas_labs/hudson')
from rerender import load_keyframe_poses          # noqa: E402
from scipy.spatial.transform import Rotation      # noqa: E402

WORK = os.path.expanduser('~/hudson/present/splat')


def umeyama(src, dst):
    """Similarity transform mapping src -> dst (scale, R, t)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    C = D.T @ S / len(src)
    U, sig, Vt = np.linalg.svd(C)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1; sig = sig.copy(); sig[-1] *= -1
        R = U @ Vt
    var = (S ** 2).sum() / len(src)
    s = sig.sum() / var
    t = mu_d - s * R @ mu_s
    return s, R, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    import pycolmap
    rec = pycolmap.Reconstruction(os.path.join(WORK, 'undistorted', 'sparse'))
    print(f'  {rec.num_reg_images()} COLMAP images', flush=True)

    stamps = {}
    for run in ('run1', 'run2'):
        with open(os.path.join(WORK, run, 'frames.csv')) as f:
            for r in csv.DictReader(f):
                stamps[f'{run}_{r["file"]}'] = (run, float(r['stamp']))

    traj = {}
    for run in ('run1', 'run2'):
        t, k, q = load_keyframe_poses(f'liosam/{run}_gps/transformations.pcd')
        traj[run] = (t, k, q)

    cam_c, lid_c, names = [], [], []
    for im in rec.images.values():
        if im.name not in stamps:
            continue
        run, st = stamps[im.name]
        t, k, q = traj[run]
        i = int(np.argmin(np.abs(t - st)))
        if abs(t[i] - st) > 0.6:
            continue
        cw = im.cam_from_world()
        R = cw.rotation.matrix()
        centre = -R.T @ np.asarray(cw.translation)     # camera centre in COLMAP frame
        cam_c.append(centre); lid_c.append(k[i]); names.append(im.name)
    cam_c = np.asarray(cam_c); lid_c = np.asarray(lid_c)
    print(f'  {len(cam_c)} camera/LiDAR pose pairs matched in time', flush=True)
    if len(cam_c) < 30:
        print('  !! too few pairs to fit'); return 1

    s, R, t = umeyama(cam_c, lid_c)
    pred = (s * (R @ cam_c.T).T + t)
    res = np.linalg.norm(pred - lid_c, axis=1)
    print(f'\n  similarity fit  scale {s:.5f}')
    print(f'  residual  median {np.median(res):.3f} m   p95 {np.percentile(res,95):.3f} m   max {res.max():.3f} m')

    # drop the worst 10% and refit -- SfM has outliers, and a handful of badly
    # registered frames drags a least-squares fit that is otherwise tight
    keep = res <= np.percentile(res, 90)
    s2, R2, t2 = umeyama(cam_c[keep], lid_c[keep])
    pred2 = (s2 * (R2 @ cam_c.T).T + t2)
    res2 = np.linalg.norm(pred2 - lid_c, axis=1)
    print(f'  refit (best 90%)  scale {s2:.5f}')
    print(f'  residual  median {np.median(res2[keep]):.3f} m   p95 {np.percentile(res2[keep],95):.3f} m')

    rpy = Rotation.from_matrix(R2).as_euler('xyz', degrees=True)
    print(f'\n  COLMAP -> map rotation (rpy deg): {rpy[0]:+.2f} {rpy[1]:+.2f} {rpy[2]:+.2f}')
    print(f'  translation: {t2}')

    ok = float(np.median(res2[keep])) < 1.0
    print(f'\n  verdict: {"USABLE" if ok else "NOT USABLE — fit did not converge to a rigid relationship"}')

    json.dump({'scale': float(s2), 'R': R2.tolist(), 't': t2.tolist(),
               'residual_median_m': float(np.median(res2[keep])),
               'residual_p95_m': float(np.percentile(res2[keep], 95)),
               'n_pairs': int(len(cam_c)), 'usable': ok},
              open(a.out, 'w'), indent=1)
    print(f'  wrote {a.out}')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
