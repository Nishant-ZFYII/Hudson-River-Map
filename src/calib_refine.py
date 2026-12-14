#!/usr/bin/env python3
"""Refine the full 6-DOF LiDAR->camera extrinsic from the azimuth-180 seed.

Scored by structural edge alignment (see azimuth_sweep2): LiDAR edge points,
found in the sensor's own grid and therefore independent of the extrinsic, are
projected and scored by the camera gradient magnitude underneath them.

A coarse-to-fine schedule is used because the edge score is noisy: the camera
gradient is smoothed heavily first to give a wide basin, then less so to sharpen
the optimum.
"""
import argparse, json, os, sys, time
import numpy as np
import cv2
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
sys.path.insert(0, '/home/asas_labs/hudson/present')
import calib_io as C
from azimuth_sweep2 import R_az, sensor_edges


def load(dirpath, npairs, blur):
    meta = json.load(open(os.path.join(dirpath, 'pairs.json')))[:npairs]
    out = []
    for m in meta:
        i = m['i']
        bgr = cv2.imread(os.path.join(dirpath, '%03d.png' % i))
        d = np.load(os.path.join(dirpath, '%03d.npz' % i))
        em = sensor_edges(d)
        pts = np.stack([d['x'], d['y'], d['z']], -1).astype(np.float64)[em]
        g = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), (5, 5), 0)
        ge = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, 3)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, 3))
        ge = cv2.GaussianBlur(ge, (blur, blur), 0)
        ge /= (ge.mean() + 1e-9)
        out.append((pts, ge))
    return out


class Obj:
    def __init__(self, data, seed_R):
        self.data, self.seed = data, seed_R
        self.n = 0

    def R_of(self, p):
        return Rotation.from_rotvec(p[:3]).as_matrix() @ self.seed

    def score(self, p):
        R, t = self.R_of(p), np.asarray(p[3:6], float)
        tot = cnt = 0
        for pts, ge in self.data:
            pc = (pts - t) @ R.T
            u, v, z, m = C.project(pc)
            if m.sum() < 500:
                continue
            tot += float(ge[v[m].astype(np.int32), u[m].astype(np.int32)].mean())
            cnt += 1
        return tot / max(cnt, 1)

    def neg(self, p):
        self.n += 1
        return -self.score(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='/home/asas_labs/hudson/present/pairs2_run2')
    ap.add_argument('--pairs', type=int, default=14)
    ap.add_argument('--out', default='/home/asas_labs/hudson/present/extrinsic_solved.json')
    a = ap.parse_args()

    t0 = time.time()
    seed = R_az(np.radians(180.0))
    p = np.zeros(6)
    for stage, (blur, maxfev) in enumerate([(15, 500), (9, 500), (5, 400)], 1):
        data = load(a.dir, a.pairs, blur)
        ob = Obj(data, seed)
        s_before = ob.score(p)
        r = minimize(ob.neg, p, method='Powell',
                     options=dict(maxfev=maxfev, xtol=1e-3, ftol=1e-4))
        p = r.x
        s_after = ob.score(p)
        print('  stage %d (blur %2d): %.4f -> %.4f   rot %s deg  t %s m  [%d evals]' % (
            stage, blur, s_before, s_after,
            np.round(np.degrees(p[:3]), 2), np.round(p[3:6], 3), ob.n), flush=True)

    R = Obj(load(a.dir, a.pairs, 5), seed).R_of(p)
    rpy = Rotation.from_matrix(R).as_euler('xyz', degrees=True)
    res = dict(
        convention='p_cam = R_cam_lidar @ (p_lidar - t_cam_in_lidar)',
        frames='lidar=os_lidar  camera=camera_color_optical_frame',
        seed_azimuth_deg=180.0,
        R_cam_lidar=R.tolist(),
        t_cam_in_lidar_m=p[3:6].tolist(),
        rpy_cam_lidar_deg=rpy.tolist(),
        quat_cam_lidar_xyzw=Rotation.from_matrix(R).as_quat().tolist(),
        refine_rotvec_deg=np.degrees(p[:3]).tolist(),
        intrinsics=dict(fx=C.FX, fy=C.FY, cx=C.CX, cy=C.CY, w=C.W, h=C.H,
                        distortion_plumb_bob=C.DIST.tolist()),
        note=('Target-free solve by structural edge alignment over %d '
              'scan/image pairs spanning run 2. Not a metrology-grade '
              'calibration; validate visually before trusting it.' % a.pairs),
        elapsed_s=round(time.time() - t0, 1))
    json.dump(res, open(a.out, 'w'), indent=2)
    print('  rpy_cam_lidar_deg = %s' % np.round(rpy, 3))
    print('  t_cam_in_lidar_m  = %s' % np.round(p[3:6], 4))
    print('  wrote %s  (%.1f min)' % (a.out, (time.time() - t0) / 60))


if __name__ == '__main__':
    main()
