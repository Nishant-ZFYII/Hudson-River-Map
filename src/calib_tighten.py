#!/usr/bin/env python3
"""Tighten the LiDAR->camera extrinsic using every cached pair, with a held-out
test set so the improvement can be told apart from overfitting.

The first solve used 14 pairs from one directory and left roll uncertain to
about +-1.5 deg. Roll is the weak axis because it rotates about the optical
axis, so it barely moves anything near the principal point -- and the strongest
edges in this scene (the deck, the railing rails) run horizontally through the
middle of the frame. Two changes address that:

  * all 20 usable cached pairs, not 14  -> a modest 1.2x on the noise floor
  * edge points weighted by radius from the principal point, where roll
    actually shows up                    -> roll gets real leverage

The radial weighting is the substantive change here; 20 pairs is only slightly
better than 14. Beating the roll uncertainty properly needs more pairs cut from
the bag, which has to wait until the drive is free.

Reads only local NVMe (pairs_run2/, pairs2_run2/). It never touches the bag,
so it is safe to run while a map build is reading the external drive.

    ./splatenv/bin/python calib_tighten.py
"""
import argparse, json, os, sys, time
import numpy as np
import cv2
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
sys.path.insert(0, '/home/asas_labs/hudson/present')
import calib_io as C
from azimuth_sweep2 import R_az, sensor_edges

# Only pairs2_run2 is usable: pairs_run2 stores a flat (N,3) point list, and
# sensor_edges needs the organised 128x1024 grid to find range discontinuities.
DIRS = ['/home/asas_labs/hudson/present/pairs2_run2']


def load_all(blur, radial):
    out = []
    for d in DIRS:
        meta = json.load(open(os.path.join(d, 'pairs.json')))
        for m in meta:
            i = m['i']
            png = os.path.join(d, '%03d.png' % i)
            npz = os.path.join(d, '%03d.npz' % i)
            if not (os.path.exists(png) and os.path.exists(npz)):
                continue
            bgr = cv2.imread(png)
            if bgr is None:
                continue
            z = np.load(npz)
            em = sensor_edges(z)
            pts = np.stack([z['x'], z['y'], z['z']], -1).astype(np.float64)[em]
            if len(pts) < 500:
                continue
            g = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32),
                                 (5, 5), 0)
            ge = (np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, 3))
                  + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, 3)))
            ge = cv2.GaussianBlur(ge, (blur, blur), 0)
            ge /= (ge.mean() + 1e-9)
            if radial:
                yy, xx = np.mgrid[0:ge.shape[0], 0:ge.shape[1]]
                r = np.hypot(xx - C.CX, yy - C.CY)
                ge = ge * (0.35 + 0.65 * r / r.max()).astype(np.float32)
            out.append((pts, ge, d, i))
    return out


class Obj:
    def __init__(self, data, seed):
        self.data, self.seed, self.n = data, seed, 0

    def R_of(self, p):
        return Rotation.from_rotvec(p[:3]).as_matrix() @ self.seed

    def score(self, p, data=None):
        R, t = self.R_of(p), np.asarray(p[3:6], float)
        tot = cnt = 0
        for pts, ge, _, _ in (data if data is not None else self.data):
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
    ap.add_argument('--out', default='/home/asas_labs/hudson/present/extrinsic_tight.json')
    ap.add_argument('--test_frac', type=float, default=0.33)
    ap.add_argument('--no_radial', action='store_true')
    a = ap.parse_args()

    t0 = time.time()
    seed = R_az(np.radians(180.0))
    old = json.load(open('/home/asas_labs/hudson/present/extrinsic_solved.json'))
    p_old = np.r_[np.radians(old['refine_rotvec_deg']), old['t_cam_in_lidar_m']]

    probe = load_all(5, not a.no_radial)
    n = len(probe)
    rng = np.random.default_rng(0)
    idx = rng.permutation(n)
    ntest = max(4, int(round(a.test_frac * n)))
    test_i, train_i = set(idx[:ntest].tolist()), idx[ntest:].tolist()
    print(f'  {n} usable pairs  ->  {len(train_i)} train / {ntest} held out', flush=True)

    p = p_old.copy()
    for stage, (blur, maxfev) in enumerate([(11, 600), (7, 600), (5, 500), (3, 400)], 1):
        data = load_all(blur, not a.no_radial)
        tr = [data[i] for i in train_i]
        te = [data[i] for i in sorted(test_i)]
        ob = Obj(tr, seed)
        before_tr, before_te = ob.score(p), ob.score(p, te)
        r = minimize(ob.neg, p, method='Powell',
                     options=dict(maxfev=maxfev, xtol=1e-4, ftol=1e-5))
        p = r.x
        print(f'  stage {stage} (blur {blur:2d}):  train {before_tr:.4f} -> {ob.score(p):.4f}'
              f'   HELD-OUT {before_te:.4f} -> {ob.score(p, te):.4f}'
              f'   [{ob.n} evals]', flush=True)

    data = load_all(3, not a.no_radial)
    tr = [data[i] for i in train_i]; te = [data[i] for i in sorted(test_i)]
    ob = Obj(tr, seed)
    print(f'\n  held-out score   old extrinsic {ob.score(p_old, te):.4f}'
          f'   new {ob.score(p, te):.4f}', flush=True)

    # per-axis curvature -> how well each angle is actually pinned down
    print('\n  1-sigma-ish uncertainty (where held-out score drops 2%):', flush=True)
    base = ob.score(p, te)
    sig = {}
    for j, nm in enumerate(['roll (about optical axis)', 'pitch', 'yaw']):
        lim = None
        for dd in np.arange(0.1, 4.01, 0.1):
            q = p.copy(); q[j] += np.radians(dd)
            if ob.score(q, te) < base * 0.98:
                lim = dd; break
        sig[nm] = lim
        print(f'    {nm:28s} +-{lim if lim else ">4"} deg', flush=True)

    R = ob.R_of(p)
    rpy = Rotation.from_matrix(R).as_euler('xyz', degrees=True)
    json.dump(dict(
        convention='p_cam = R_cam_lidar @ (p_lidar - t_cam_in_lidar)',
        frames='lidar=os_lidar  camera=camera_color_optical_frame',
        R_cam_lidar=R.tolist(),
        t_cam_in_lidar_m=p[3:6].tolist(),
        rpy_cam_lidar_deg=rpy.tolist(),
        quat_cam_lidar_xyzw=Rotation.from_matrix(R).as_quat().tolist(),
        refine_rotvec_deg=np.degrees(p[:3]).tolist(),
        intrinsics=dict(fx=C.FX, fy=C.FY, cx=C.CX, cy=C.CY, w=C.W, h=C.H,
                        distortion_plumb_bob=C.DIST.tolist()),
        n_pairs_total=n, n_train=len(train_i), n_heldout=ntest,
        heldout_score_old=ob.score(p_old, te), heldout_score_new=ob.score(p, te),
        approx_sigma_deg=sig,
        note='Tightened on all cached pairs with a held-out split and radial '
             'edge weighting to give roll leverage. Target-free; validate '
             'visually before trusting it.',
        elapsed_s=round(time.time() - t0, 1)), open(a.out, 'w'), indent=2)
    print(f'\n  rpy_cam_lidar_deg = {np.round(rpy,3)}')
    print(f'  t_cam_in_lidar_m  = {np.round(p[3:6],4)}')
    print(f'  wrote {a.out}  ({(time.time()-t0)/60:.1f} min)')


if __name__ == '__main__':
    main()
