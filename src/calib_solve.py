#!/usr/bin/env python3
"""Solve the LiDAR->camera extrinsic by edge alignment, seeded from 'cam -x'.

Target-free. For a candidate extrinsic the map is projected into each camera
frame using the LiDAR pose interpolated to that image's timestamp; a depth
buffer is built, its gradient magnitude is the "LiDAR edge image", and the score
is the normalised cross-correlation of that against the photograph's gradient
magnitude. Depth discontinuities (railing posts, lamp posts, tree trunks, the
seawall edge) land on image edges only when the extrinsic is right.

Why edges and not mutual information on reflectivity: the August attempt used
NMI and reached 1.056 against a 1.005 seed, i.e. essentially nothing -- but it
was also running fx=1791.4 against a true 835.17, so that tells us little. Edge
alignment is the better-conditioned choice for a corridor full of verticals.

Per-frame world->LiDAR is fixed, so points are transformed into the LiDAR frame
once and only the 6-DOF extrinsic varies inside the objective.

    python3 calib_solve.py --run run2 --frames 10 --out extrinsic_solved.json
"""
import argparse, csv, json, os, sys, time
import numpy as np
import cv2
from PIL import Image
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

sys.path.insert(0, '/home/asas_labs/hudson/present')
import calib_io as C

HUD = '/home/asas_labs/hudson'


def image_edges(path, blur=5):
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    im = cv2.GaussianBlur(im, (blur, blur), 0)
    gx = cv2.Sobel(im, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(im, cv2.CV_32F, 0, 1, ksize=3)
    g = np.sqrt(gx * gx + gy * gy)
    return g / (g.max() + 1e-9)


def depth_edges(u, v, z, shape, blur=5):
    """Nearest-point depth buffer -> gradient magnitude."""
    H, W = shape
    buf = np.full(H * W, np.inf, np.float32)
    idx = v * W + u
    np.minimum.at(buf, idx, z.astype(np.float32))
    buf = buf.reshape(H, W)
    filled = np.isfinite(buf)
    if filled.sum() < 500:
        return None, filled
    d = np.where(filled, buf, 0).astype(np.float32)
    # inverse depth compresses the far field so near structure dominates
    d = np.where(filled, 1.0 / np.maximum(d, 0.5), 0).astype(np.float32)
    d = cv2.GaussianBlur(d, (blur, blur), 0)
    gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3)
    g = np.sqrt(gx * gx + gy * gy)
    return g / (g.max() + 1e-9), filled


def ncc(a, b, mask):
    """Normalised cross-correlation over the region the LiDAR actually covers."""
    if mask.sum() < 500:
        return 0.0
    x = a[mask].astype(np.float64); y = b[mask].astype(np.float64)
    x = x - x.mean(); y = y - y.mean()
    den = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / den) if den > 1e-12 else 0.0


class Problem:
    def __init__(self, run, nframes, rng_m, stride, seed_name):
        sdir = os.path.join(HUD, 'present/splat', run)
        rows = list(csv.DictReader(open(os.path.join(sdir, 'frames.csv'))))
        track = C.PoseTrack(os.path.join(HUD, 'liosam', run + '_gps', 'transformations.pcd'))
        t0, t1 = track.span()
        rows = [r for r in rows if t0 <= float(r['stamp']) <= t1]
        # spread the sample across the window rather than taking a contiguous block
        pick = np.linspace(0, len(rows) - 1, nframes).astype(int)
        rows = [rows[i] for i in pick]

        mp = os.path.join(HUD, 'liosam', run + '_gps', 'GlobalMap.pcd')
        print('  loading map %s (stride %d)' % (os.path.basename(mp), stride), flush=True)
        xyz, _ = C.read_pcd_xyzi(mp, stride=stride)
        print('  %d map points' % len(xyz), flush=True)

        self.frames = []
        for r in rows:
            stamp = float(r['stamp'])
            p_lid, R_lid = track.at(stamp)
            d = np.linalg.norm(xyz - p_lid, axis=1)
            sel = d < rng_m
            if sel.sum() < 20000:
                continue
            p_l = R_lid.inv().apply(xyz[sel] - p_lid)          # world -> lidar, fixed
            edges = image_edges(os.path.join(sdir, r['file']))
            self.frames.append(dict(p_l=p_l, edges=edges, name=r['file']))
            print('    %s  %7d pts in %.0f m' % (r['file'], sel.sum(), rng_m), flush=True)
        self.seed = C.CANDIDATES[seed_name]
        self.nev = 0

    def R_of(self, p):
        return Rotation.from_rotvec(p[:3]).as_matrix() @ self.seed

    def score(self, p, detail=False):
        R = self.R_of(p); t = p[3:6]
        tot, per = 0.0, []
        for f in self.frames:
            p_c = (f['p_l'] - t) @ R.T
            u, v, z, m = C.project(p_c)
            if m.sum() < 2000:
                per.append(0.0); continue
            de, filled = depth_edges(u[m].astype(np.int32), v[m].astype(np.int32),
                                     z[m], (C.H, C.W))
            s = 0.0 if de is None else ncc(de, f['edges'], filled)
            per.append(s); tot += s
        self.nev += 1
        return (tot / max(len(self.frames), 1), per) if detail else tot / max(len(self.frames), 1)

    def neg(self, p):
        s = self.score(p)
        if self.nev % 20 == 0:
            print('    eval %4d  score %.5f  rot %s deg  t %s m' % (
                self.nev, s, np.round(np.degrees(p[:3]), 2), np.round(p[3:6], 3)), flush=True)
        return -s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='run2')
    ap.add_argument('--frames', type=int, default=10)
    ap.add_argument('--range', type=float, default=45.0)
    ap.add_argument('--stride', type=int, default=4)
    ap.add_argument('--seed', default='cam -x (lidar back)')
    ap.add_argument('--out', default='extrinsic_solved.json')
    a = ap.parse_args()

    t_start = time.time()
    pr = Problem(a.run, a.frames, a.range, a.stride, a.seed)
    print('  %d usable frames' % len(pr.frames), flush=True)

    p0 = np.zeros(6)
    s0, per0 = pr.score(p0, detail=True)
    print('  seed score %.5f  (per-frame %s)' % (s0, np.round(per0, 3)), flush=True)

    # coarse: rotation only, Powell is robust to the noisy score surface
    print('  --- stage 1: rotation only ---', flush=True)
    r1 = minimize(lambda q: pr.neg(np.r_[q, 0, 0, 0]), np.zeros(3),
                  method='Powell',
                  options=dict(maxiter=20000, maxfev=600, xtol=1e-3, ftol=1e-4))
    p1 = np.r_[r1.x, 0, 0, 0]
    s1 = pr.score(p1)
    print('  stage 1 score %.5f  rot %s deg' % (s1, np.round(np.degrees(r1.x), 3)), flush=True)

    # fine: rotation + translation
    print('  --- stage 2: rotation + translation ---', flush=True)
    r2 = minimize(pr.neg, p1, method='Powell',
                  options=dict(maxiter=20000, maxfev=900, xtol=1e-3, ftol=1e-4))
    p2 = r2.x
    s2, per2 = pr.score(p2, detail=True)
    print('  stage 2 score %.5f' % s2, flush=True)

    R = pr.R_of(p2)
    out = dict(
        run=a.run, seed=a.seed, frames=len(pr.frames), range_m=a.range, stride=a.stride,
        R_cam_lidar=R.tolist(),
        t_cam_in_lidar_m=p2[3:6].tolist(),
        rotvec_from_seed_deg=np.degrees(p2[:3]).tolist(),
        rpy_cam_lidar_deg=Rotation.from_matrix(R).as_euler('xyz', degrees=True).tolist(),
        quat_cam_lidar_xyzw=Rotation.from_matrix(R).as_quat().tolist(),
        score_seed=s0, score_rot_only=s1, score_final=s2,
        per_frame_final=per2,
        intrinsics=dict(fx=C.FX, fy=C.FY, cx=C.CX, cy=C.CY, w=C.W, h=C.H,
                        distortion_plumb_bob=C.DIST.tolist()),
        convention=('p_cam = R_cam_lidar @ (p_lidar - t_cam_in_lidar); '
                    'lidar x-fwd y-left z-up; camera x-right y-down z-fwd'),
        elapsed_s=time.time() - t_start,
    )
    json.dump(out, open(a.out, 'w'), indent=2)
    print('  wrote %s' % a.out, flush=True)
    print('  seed %.5f -> rot %.5f -> final %.5f  (%.1f min)' % (
        s0, s1, s2, (time.time() - t_start) / 60), flush=True)


if __name__ == '__main__':
    main()
