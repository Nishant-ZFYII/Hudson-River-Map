#!/usr/bin/env python3
"""Full 360 deg azimuth sweep: where is the camera looking in the LiDAR frame?

tf_static on this rig does not connect the camera tree to the LiDAR tree at all,
so the camera's bearing is unknown and must come from the data. The Ouster
ambient channel is a passive NIR image of the same scene, so at the correct
azimuth the projected ambient values and the camera's luma should agree.

Parameterisation: the camera looks along LiDAR azimuth phi.
    cam z (forward) = ( cos phi,  sin phi, 0)
    cam x (right)   = ( sin phi, -cos phi, 0)
    cam y (down)    = ( 0,        0,      -1)
phi = 0 reproduces the 'cam +x' candidate.
"""
import argparse, json, os, sys
import numpy as np
import cv2
sys.path.insert(0, '/home/asas_labs/hudson/present')
import calib_io as C


def R_az(phi):
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[s, -c, 0], [0, 0, -1], [c, s, 0]], float)


def qbin(x, b):
    return np.digitize(x, np.quantile(x, np.linspace(0, 1, b + 1)[1:-1]))


def nmi(a, b, bins=20):
    if len(a) < 1000:
        return 0.0
    H = np.histogram2d(qbin(a, bins), qbin(b, bins), bins=[bins, bins])[0]
    P = H / H.sum()
    def ent(p):
        p = p[p > 0]
        return float(-(p * np.log(p)).sum())
    Ha, Hb, Hab = ent(P.sum(1)), ent(P.sum(0)), ent(P.ravel())
    return (Ha + Hb) / Hab if Hab > 1e-9 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='/home/asas_labs/hudson/present/pairs2_run2')
    ap.add_argument('--step', type=float, default=2.0)
    ap.add_argument('--pairs', type=int, default=10)
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.dir, 'pairs.json')))[:a.pairs]
    data = []
    for m in meta:
        i = m['i']
        bgr = cv2.imread(os.path.join(a.dir, '%03d.png' % i))
        d = np.load(os.path.join(a.dir, '%03d.npz' % i))
        xyz = np.stack([d['x'].ravel(), d['y'].ravel(), d['z'].ravel()], 1).astype(np.float64)
        amb = d['ambient'].ravel().astype(np.float64)
        rng = d['rng'].ravel()
        ok = (rng > 0) & np.isfinite(xyz).all(1)
        gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float64)
        data.append((xyz[ok], np.log1p(amb[ok]), gray))
    print('  %d pairs, %d points each (median)' % (
        len(data), int(np.median([len(d[0]) for d in data]))), flush=True)

    phis = np.arange(0, 360, a.step)
    scores = np.zeros(len(phis))
    counts = np.zeros(len(phis))
    for k, ph in enumerate(phis):
        R = R_az(np.radians(ph))
        tot, cnt = 0.0, 0
        for xyz, amb, gray in data:
            p_c = xyz @ R.T
            u, v, z, m = C.project(p_c)
            if m.sum() < 1000:
                continue
            uu, vv = u[m].astype(np.int32), v[m].astype(np.int32)
            tot += nmi(amb[m], gray[vv, uu])
            cnt += 1
        scores[k] = tot / max(cnt, 1)
        counts[k] = cnt

    lo, hi = scores.min(), scores.max()
    print('\n  azimuth sweep, ambient-NIR vs camera luma (NMI)\n')
    for ph, s in zip(phis, scores):
        if ph % 6 == 0 or s > lo + 0.75 * (hi - lo):
            n = int(56 * (s - lo) / (hi - lo + 1e-12))
            print('   %5.1f deg  %.5f  %s' % (ph, s, '#' * n))
    best = phis[scores.argmax()]
    second = np.sort(scores)[-2]
    print('\n  PEAK at %.1f deg   score %.5f' % (best, scores.max()))
    print('  mean %.5f   min %.5f   peak/mean = %.4f' % (scores.mean(), lo, scores.max() / scores.mean()))
    print('  margin over 2nd best: %.5f' % (scores.max() - second))
    np.savez('/home/asas_labs/hudson/present/azimuth_sweep.npz', phis=phis, scores=scores)


if __name__ == '__main__':
    main()
