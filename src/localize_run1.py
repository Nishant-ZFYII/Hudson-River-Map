#!/usr/bin/env python3
"""Localise run1 cameras directly in run2's frame by image feature matching.

WHY NOT ICP (three failed attempts are in record 16/19)
A 1 km straight esplanade is rank deficient along its own axis: the ground plane
and the railings are invariant under translation down the path, so a slid solution
fits as well as the correct one. The information matrix reaches a condition number
of 1e10 and every regulariser we tried was swamped in that one direction. The
solver's own inlier residual stayed at 4-5 cm while an independent all-points check
showed the alignment getting 5x WORSE.

WHY THIS WORKS INSTEAD
Images are NOT degenerate along-track. Displace a camera one metre down the
esplanade and the picture changes obviously -- paving joints, bench ends, lamp
posts all move. So 2D-3D correspondence constrains exactly the degree of freedom
geometry cannot, and it does it per-camera, so there is no field to integrate and
nothing to accumulate.

METHOD, per run1 view:
  1. take the handful of run2 views nearest in space (the two frames already agree
     to ~1 m, so nearest-neighbour is a safe association)
  2. SIFT-match run1 image <-> run2 image, ratio test
  3. give each matched run2 keypoint a 3D position by projecting the LiDAR cloud
     into that run2 view and reading depth at the keypoint
  4. solvePnPRansac those 3D points against the run1 keypoints -> run1 camera pose
     IN RUN2's FRAME
  5. keep it only if enough RANSAC inliers survive at a tight reprojection error

Illumination differs (run1 07:57, run2 11:37). SIFT is a gradient-orientation
descriptor and tolerates that far better than photometric alignment would; the
ratio test plus RANSAC discards what it does not.

    ./splatenv/bin/python localize_run1.py --r1 splat_r1test --r2 splat2 --out run1_poses.json
"""
import argparse, json, os, sys, time
import numpy as np
import cv2

sys.path.insert(0, '/home/asas_labs/hudson/present')
HERE = '/home/asas_labs/hudson/present'


def load_cloud_once(path):
    """Read the cloud ONCE. Re-reading a 1.16 GB PCD per neighbour view would be
    150+ full passes over the file; it fits in RAM at 12 bytes a point."""
    from reloc2 import load_xyz
    return load_xyz(path)


def depth_map(xyz, K, R, T, W, H):
    """Z-buffer of the LiDAR cloud in one view, plus the world point per pixel."""
    p = xyz @ R.T + T
    z = p[:, 2]
    g = z > 0.4
    p, z, w = p[g], z[g], xyz[g]
    u = (K[0, 0] * p[:, 0] / z + K[0, 2]).astype(np.int32)
    v = (K[1, 1] * p[:, 1] / z + K[1, 2]).astype(np.int32)
    m = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, z, w = u[m], v[m], z[m], w[m]
    o = np.argsort(-z)                       # nearest wins
    D = np.full((H, W), np.inf, np.float32)
    P = np.zeros((H, W, 3), np.float32)
    D[v[o], u[o]] = z[o]
    P[v[o], u[o]] = w[o]
    return D, P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--r1', default='splat_r1test')
    ap.add_argument('--r2', default='splat2')
    ap.add_argument('--pcd', default='hudson_run2_clean3.pcd')
    ap.add_argument('--out', default='run1_poses.json')
    ap.add_argument('--neighbours', type=int, default=3)
    ap.add_argument('--ratio', type=float, default=0.80)
    ap.add_argument('--min_inliers', type=int, default=40)
    ap.add_argument('--reproj', type=float, default=3.0)
    ap.add_argument('--nfeat', type=int, default=4000)
    ap.add_argument('--patch', type=int, default=3, help='depth search radius, px')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()

    M1 = json.load(open(f'{HERE}/{a.r1}/cameras.json'))
    M2 = json.load(open(f'{HERE}/{a.r2}/cameras.json'))
    V1, V2 = M1['views'], M2['views']
    if a.limit:
        V1 = V1[:a.limit]
    K = np.array(M2['K']); W, H = M2['w'], M2['h']
    C2 = np.array([v['c'] for v in V2])
    from scipy.spatial import cKDTree
    t2 = cKDTree(C2)

    print('  loading cloud ...', flush=True)
    CLOUD = load_cloud_once(f'{HERE}/{a.pcd}')
    cy = CLOUD[:, 1]
    print(f'  {len(CLOUD):,} points', flush=True)
    sift = cv2.SIFT_create(nfeatures=a.nfeat)
    bf = cv2.BFMatcher()

    print(f'  {len(V1)} run1 views, {len(V2)} run2 views', flush=True)
    out, t0 = [], time.time()
    cache = {}
    for n, v1 in enumerate(V1):
        im1 = cv2.imread(f'{HERE}/{a.r1}/images/{v1["i"]:05d}.jpg', cv2.IMREAD_GRAYSCALE)
        if im1 is None:
            continue
        k1, d1 = sift.detectAndCompute(im1, None)
        if d1 is None or len(k1) < 50:
            continue
        c1 = np.array(v1['c'])
        _, nb = t2.query(c1, k=a.neighbours)
        P3, P2 = [], []
        for j in np.atleast_1d(nb):
            v2 = V2[int(j)]
            if int(j) not in cache:
                im2 = cv2.imread(f'{HERE}/{a.r2}/images/{v2["i"]:05d}.jpg',
                                 cv2.IMREAD_GRAYSCALE)
                if im2 is None:
                    cache[int(j)] = None
                else:
                    k2, d2 = sift.detectAndCompute(im2, None)
                    cache[int(j)] = (k2, d2) if d2 is not None else None
            if cache[int(j)] is None:
                continue
            k2, d2 = cache[int(j)]
            c2 = np.array(v2['c'])
            lo, hi = c2[1] - 60, c2[1] + 60
            key = ('pts', int(j))
            if key not in cache:
                sl = CLOUD[(cy >= lo) & (cy <= hi)]
                _, Pw = depth_map(sl, K, np.array(v2['R']), np.array(v2['T']), W, H)
                cache[key] = Pw
                del sl
            Pw = cache[key]
            mt = bf.knnMatch(d1, d2, k=2)
            for mm in mt:
                if len(mm) < 2:
                    continue
                m, s = mm
                if m.distance > a.ratio * s.distance:
                    continue
                u, vv = k2[m.trainIdx].pt
                u, vv = int(round(u)), int(round(vv))
                r = a.patch
                win = Pw[max(0, vv - r):vv + r + 1, max(0, u - r):u + r + 1]
                nz = win.reshape(-1, 3)
                nz = nz[np.any(nz != 0, axis=1)]
                if len(nz) == 0:
                    continue
                P3.append(nz.mean(0))
                P2.append(k1[m.queryIdx].pt)
        if len(P3) < a.min_inliers:
            out.append(dict(i=int(v1['i']), ok=False, n_corr=len(P3)))
            continue
        P3 = np.array(P3, np.float64); P2 = np.array(P2, np.float64)
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            P3, P2, K, None, flags=cv2.SOLVEPNP_SQPNP,
            reprojectionError=a.reproj, confidence=0.999, iterationsCount=5000)
        ninl = 0 if inl is None else len(inl)
        if not ok or ninl < a.min_inliers:
            out.append(dict(i=int(v1['i']), ok=False, n_corr=len(P3), n_inl=ninl))
            continue
        Rm, _ = cv2.Rodrigues(rvec)
        Tv = tvec.ravel()
        cw = -Rm.T @ Tv
        out.append(dict(i=int(v1['i']), ok=True, n_corr=len(P3), n_inl=int(ninl),
                        R=Rm.tolist(), T=Tv.tolist(), c=cw.tolist(),
                        moved=float(np.linalg.norm(cw - c1))))
        if n % 5 == 0:
            el = time.time() - t0
            good = sum(1 for o in out if o.get('ok'))
            sys.stdout.write(f'\r  view {n+1}/{len(V1)}  {good} localised  '
                             f'{el:.0f}s  ETA {el/(n+1)*(len(V1)-n-1):.0f}s   ')
            sys.stdout.flush()
        if len(cache) > 60:
            cache = {}
    print()
    good = [o for o in out if o.get('ok')]
    print(f'  localised {len(good)}/{len(out)}')
    if good:
        mv = np.array([o['moved'] for o in good])
        ni = np.array([o['n_inl'] for o in good])
        print(f'  camera moved  median {np.median(mv):.3f} m  '
              f'p05 {np.percentile(mv,5):.3f}  p95 {np.percentile(mv,95):.3f}')
        print(f'  RANSAC inliers median {np.median(ni):.0f}')
    json.dump({'r1': a.r1, 'r2': a.r2, 'views': out},
              open(a.out if os.path.isabs(a.out) else f'{HERE}/{a.out}', 'w'))
    print(f'  wrote {HERE}/{a.out}')


if __name__ == '__main__':
    main()
