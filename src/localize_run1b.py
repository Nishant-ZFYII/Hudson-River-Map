#!/usr/bin/env python3
"""Localise run1 cameras in run2's frame by matching each photo to a RENDER of
run2's coloured LiDAR cloud taken from that camera's approximate pose.

WHY NOT MATCH run1 PHOTOS TO run2 PHOTOS (attempt 4, failed)
run1 travels north->south and run2 south->north, so at the same place the two
cameras point in OPPOSITE directions and share almost no field of view. SIFT still
returns 130-290 ratio-test matches per pair, but they are repetitive structure --
paving joints, railing uprights -- matching anywhere, and not one of the resulting
3D points even falls in front of the run1 camera. Measured: reprojection with
run1's own pose is undefined because every point has z < 0.

WHY THIS WORKS
A point cloud has no viewing direction. Project run2's coloured cloud into run1's
APPROXIMATE pose and you get a synthetic image of the same scene from the same
side, with a known 3D position behind every pixel. Match the real photo against
that, and PnP gives run1's pose in run2's frame directly -- per camera, with no
field to integrate, and constrained along-track because image content moves
visibly when a camera slides down the path.

The approximate pose only has to be good enough for the scenes to overlap; run1
and run2 already agree to ~1 m, which is ample.

    ./splatenv/bin/python localize_run1b.py --r1 splat_r1test --limit 12
"""
import argparse, json, os, sys, time
import numpy as np
import cv2

sys.path.insert(0, '/home/asas_labs/hudson/present')
HERE = '/home/asas_labs/hudson/present'


def read_pcd_rgb(path):
    """x y z rgb, binary. Returns float32 xyz and uint8 rgb."""
    f = open(path, 'rb'); hdr = {}
    while True:
        L = f.readline().decode('ascii', 'replace').strip(); t = L.split()
        if not t: continue
        if t[0] == 'DATA':
            assert t[1] == 'binary', t[1]; break
        hdr[t[0]] = t[1:]
    n = int(hdr['POINTS'][0]); sizes = [int(x) for x in hdr['SIZE']]
    step = sum(sizes); off = {}; o = 0
    for nm, sz in zip(hdr['FIELDS'], sizes): off[nm] = o; o += sz
    xyz = np.empty((n, 3), np.float32); rgb = np.empty((n, 3), np.uint8)
    k = 0; CH = 8_000_000
    while k < n:
        m = min(CH, n - k)
        b = np.frombuffer(f.read(m * step), np.uint8).reshape(m, step)
        for i, nm in enumerate('xyz'):
            xyz[k:k + m, i] = b[:, off[nm]:off[nm] + 4].copy().view(np.float32).ravel()
        rgb[k:k + m] = b[:, off['rgb']:off['rgb'] + 3][:, ::-1]      # bgr -> rgb
        k += m
    return xyz, rgb


def render_cloud(xyz, rgb, K, R, T, W, H, rad=1):
    """Painter's-algorithm projection. Returns a BGR image and a 3D map."""
    p = xyz @ R.T + T
    z = p[:, 2]
    g = z > 0.4
    p, z, w, c = p[g], z[g], xyz[g], rgb[g]
    u = (K[0, 0] * p[:, 0] / z + K[0, 2]).astype(np.int32)
    v = (K[1, 1] * p[:, 1] / z + K[1, 2]).astype(np.int32)
    m = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, z, w, c = u[m], v[m], z[m], w[m], c[m]
    o = np.argsort(-z)                                   # near overwrites far
    u, v, w, c = u[o], v[o], w[o], c[o]
    img = np.zeros((H, W, 3), np.uint8)
    P3 = np.zeros((H, W, 3), np.float32)
    img[v, u] = c[:, ::-1]
    P3[v, u] = w
    if rad:                                              # close the speckle
        k = np.ones((2 * rad + 1, 2 * rad + 1), np.uint8)
        img = cv2.dilate(img, k)
        hole = (P3 == 0).all(2)
        for ch in range(3):
            P3[..., ch] = np.where(hole, cv2.dilate(P3[..., ch], k), P3[..., ch])
    return img, P3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--r1', default='splat_r1test')
    ap.add_argument('--pcd', default='hudson_run2_clean3.pcd')
    ap.add_argument('--out', default='run1_poses.json')
    ap.add_argument('--ratio', type=float, default=0.85)
    ap.add_argument('--min_inliers', type=int, default=25)
    ap.add_argument('--reproj', type=float, default=6.0)
    ap.add_argument('--nfeat', type=int, default=6000)
    ap.add_argument('--slab', type=float, default=70.0)
    ap.add_argument('--rad', type=int, default=1)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--dump', default='')
    a = ap.parse_args()

    M1 = json.load(open(f'{HERE}/{a.r1}/cameras.json'))
    V1 = M1['views'][:a.limit] if a.limit else M1['views']
    M2 = json.load(open(f'{HERE}/splat2/cameras.json'))
    K = np.array(M2['K']); W, H = M2['w'], M2['h']

    print('  loading coloured cloud ...', flush=True)
    xyz, rgb = read_pcd_rgb(f'{HERE}/{a.pcd}')
    cy = xyz[:, 1]
    print(f'  {len(xyz):,} points', flush=True)

    sift = cv2.SIFT_create(nfeatures=a.nfeat)
    bf = cv2.BFMatcher()
    if a.dump:
        os.makedirs(a.dump, exist_ok=True)

    out, t0 = [], time.time()
    for n, v in enumerate(V1):
        im = cv2.imread(f'{HERE}/{a.r1}/images/{v["i"]:05d}.jpg', cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        c = np.array(v['c']); R0 = np.array(v['R']); T0 = np.array(v['T'])
        sl = (cy >= c[1] - a.slab) & (cy <= c[1] + a.slab)
        syn, P3m = render_cloud(xyz[sl], rgb[sl], K, R0, T0, W, H, a.rad)
        syn_g = cv2.cvtColor(syn, cv2.COLOR_BGR2GRAY)
        k1, d1 = sift.detectAndCompute(im, None)
        k2, d2 = sift.detectAndCompute(syn_g, None)
        if d1 is None or d2 is None or len(k1) < 50 or len(k2) < 50:
            out.append(dict(i=int(v['i']), ok=False, reason='few features')); continue
        P3, P2 = [], []
        for mm in bf.knnMatch(d1, d2, k=2):
            if len(mm) < 2: continue
            m, s = mm
            if m.distance > a.ratio * s.distance: continue
            u, vv = k2[m.trainIdx].pt
            u, vv = int(round(u)), int(round(vv))
            w = P3m[vv, u]
            if not np.any(w): continue
            P3.append(w); P2.append(k1[m.queryIdx].pt)
        if len(P3) < a.min_inliers:
            out.append(dict(i=int(v['i']), ok=False, n_corr=len(P3))); continue
        P3 = np.array(P3, np.float64); P2 = np.array(P2, np.float64)
        ok, rv, tv, inl = cv2.solvePnPRansac(
            P3, P2, K, None, flags=cv2.SOLVEPNP_EPNP,
            reprojectionError=a.reproj, confidence=0.9999, iterationsCount=20000)
        ninl = 0 if inl is None else len(inl)
        if ok and ninl >= a.min_inliers:
            ok2, rv, tv = cv2.solvePnP(P3[inl.ravel()], P2[inl.ravel()], K, None,
                                       rvec=rv, tvec=tv, useExtrinsicGuess=True,
                                       flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or ninl < a.min_inliers:
            out.append(dict(i=int(v['i']), ok=False, n_corr=len(P3), n_inl=int(ninl)))
            continue
        Rm, _ = cv2.Rodrigues(rv); Tv = np.asarray(tv).ravel()
        cw = -Rm.T @ Tv
        out.append(dict(i=int(v['i']), ok=True, n_corr=len(P3), n_inl=int(ninl),
                        R=Rm.tolist(), T=Tv.tolist(), c=cw.tolist(),
                        moved=float(np.linalg.norm(cw - c))))
        if a.dump and n < 6:
            cv2.imwrite(os.path.join(a.dump, f'{v["i"]:05d}_photo.png'), im)
            cv2.imwrite(os.path.join(a.dump, f'{v["i"]:05d}_synth.png'), syn)
        if n % 2 == 0:
            el = time.time() - t0
            g = sum(1 for o in out if o.get('ok'))
            sys.stdout.write(f'\r  {n+1}/{len(V1)}  {g} localised  {el:.0f}s   ')
            sys.stdout.flush()
    print()
    good = [o for o in out if o.get('ok')]
    print(f'  localised {len(good)}/{len(out)}')
    if good:
        mv = np.array([o['moved'] for o in good])
        print(f'  camera moved  median {np.median(mv):.3f} m  '
              f'p05 {np.percentile(mv,5):.3f}  p95 {np.percentile(mv,95):.3f}')
        print(f'  inliers median {np.median([o["n_inl"] for o in good]):.0f} '
              f'of {np.median([o["n_corr"] for o in good]):.0f} correspondences')
    json.dump({'r1': a.r1, 'views': out}, open(a.out if os.path.isabs(a.out) else f'{HERE}/{a.out}', 'w'))
    print(f'  wrote {HERE}/{a.out}')


if __name__ == '__main__':
    main()
