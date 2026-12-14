#!/usr/bin/env python3
"""Azimuth sweep scored by STRUCTURE, not brightness (Levinson-Thrun style).

Intensity-based matching between the Ouster's NIR ambient channel and a colour
camera is unreliable here because NIR and visible are anti-correlated over
vegetation, and this scene is mostly trees. Edges survive that inversion.

Edge strength is computed in the sensor's own 128x1024 grid -- from range
discontinuities and ambient gradients -- so it does not depend on the extrinsic
being searched. Those edge points are then projected, and the score is the mean
camera gradient magnitude underneath them. Silhouettes land on image edges only
when the bearing is right.
"""
import argparse, json, os, sys
import numpy as np
import cv2
sys.path.insert(0, '/home/asas_labs/hudson/present')
import calib_io as C


def R_az(phi):
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[s, -c, 0], [0, 0, -1], [c, s, 0]], float)


def sensor_edges(d, frac=0.12):
    """Edge-ness per point from the organised grid; extrinsic-independent."""
    rng = d['rng'].astype(np.float32)          # mm
    amb = np.log1p(d['ambient'].astype(np.float32))
    valid = rng > 0
    r = np.where(valid, rng, np.nan)
    # range discontinuity: max absolute jump to the 4 neighbours
    jumps = []
    for ax, sh in ((1, 1), (1, -1), (0, 1), (0, -1)):
        jumps.append(np.abs(r - np.roll(r, sh, axis=ax)))
    dr = np.nanmax(np.stack(jumps), axis=0)
    dr = np.nan_to_num(dr) / 1000.0            # metres
    # ambient gradient
    ag = np.abs(cv2.Sobel(amb, cv2.CV_32F, 1, 0, 3)) + np.abs(cv2.Sobel(amb, cv2.CV_32F, 0, 1, 3))
    score = np.where(valid, dr / (dr.std() + 1e-9) + ag / (ag.std() + 1e-9), 0.0)
    thr = np.quantile(score[valid], 1 - frac) if valid.any() else 0.0
    return (score >= thr) & valid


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
        em = sensor_edges(d)
        xyz = np.stack([d['x'], d['y'], d['z']], -1).astype(np.float64)
        pts = xyz[em]
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        g = cv2.GaussianBlur(g, (5, 5), 0)
        ge = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, 3)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, 3))
        ge = cv2.GaussianBlur(ge, (9, 9), 0)        # widen the basin of attraction
        ge /= (ge.mean() + 1e-9)                    # per-image normalisation
        data.append((pts, ge))
    print('  %d pairs, %d edge points each (median)' % (
        len(data), int(np.median([len(d[0]) for d in data]))), flush=True)

    phis = np.arange(0, 360, a.step)
    scores = np.zeros(len(phis))
    for k, ph in enumerate(phis):
        R = R_az(np.radians(ph))
        tot, cnt = 0.0, 0
        for pts, ge in data:
            p_c = pts @ R.T
            u, v, z, m = C.project(p_c)
            if m.sum() < 500:
                continue
            tot += float(ge[v[m].astype(np.int32), u[m].astype(np.int32)].mean())
            cnt += 1
        scores[k] = tot / max(cnt, 1)

    lo, hi = scores.min(), scores.max()
    print('\n  azimuth sweep, projected LiDAR edges vs camera edges\n')
    for ph, s in zip(phis, scores):
        if ph % 6 == 0 or s > lo + 0.8 * (hi - lo):
            n = int(56 * (s - lo) / (hi - lo + 1e-12))
            print('   %5.1f deg  %.4f  %s' % (ph, s, '#' * n))
    best = phis[int(scores.argmax())]
    srt = np.sort(scores)
    print('\n  PEAK at %.1f deg   score %.4f' % (best, scores.max()))
    print('  mean %.4f  min %.4f   peak/mean %.4f   peak/2nd %.4f' % (
        scores.mean(), lo, scores.max() / scores.mean(), scores.max() / srt[-2]))
    np.savez('/home/asas_labs/hudson/present/azimuth_sweep2.npz', phis=phis, scores=scores)


if __name__ == '__main__':
    main()
