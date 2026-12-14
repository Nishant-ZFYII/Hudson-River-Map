#!/usr/bin/env python3
"""Scoring for LiDAR->camera extrinsic search, plus a sweep to validate it.

The objective is normalised mutual information between projected LiDAR
reflectivity and image luma. Reflectivity tracks surface albedo, and this scene
is ideal for it: the esplanade pavement is a black-and-white checkerboard, so
there is a strong albedo signal for the two channels to agree on.

Quantile binning is used because Ouster reflectivity is heavily skewed
(median 9 of a 1-255 range); uniform bins would put almost everything in one bin.

Run directly to sweep one axis and check the objective peaks at the seed:
    python3 calib_objective.py --axis yaw --span 25 --steps 21
"""
import argparse, csv, os, sys
import numpy as np
import cv2
from scipy.spatial.transform import Rotation

sys.path.insert(0, '/home/asas_labs/hudson/present')
import calib_io as C

HUD = '/home/asas_labs/hudson'
AXES = {'rx': 0, 'ry': 1, 'rz': 2}


def qbin(x, bins):
    """Quantile binning -> robust to the skewed reflectivity distribution."""
    edges = np.quantile(x, np.linspace(0, 1, bins + 1)[1:-1])
    return np.digitize(x, edges)


def nmi(a, b, bins=24):
    if len(a) < 2000:
        return 0.0
    ja, jb = qbin(a, bins), qbin(b, bins)
    Hj = np.histogram2d(ja, jb, bins=[bins, bins])[0]
    P = Hj / Hj.sum()
    def ent(p):
        p = p[p > 0]
        return float(-(p * np.log(p)).sum())
    Ha, Hb, Hab = ent(P.sum(1)), ent(P.sum(0)), ent(P.ravel())
    return (Ha + Hb) / Hab if Hab > 1e-9 else 0.0


def project_buffer(p_l, inten, R, t):
    """Project LiDAR-frame points; return nearest-point reflectivity buffer + mask."""
    p_c = (p_l - t) @ R.T
    u, v, z, m = C.project(p_c)
    if m.sum() < 2000:
        return None, None
    u, v, z, ii = u[m].astype(np.int32), v[m].astype(np.int32), z[m], inten[m]
    order = np.argsort(-z)                       # far first; near overwrites
    idx = v[order] * C.W + u[order]
    buf = np.zeros(C.H * C.W, np.float32)
    seen = np.zeros(C.H * C.W, bool)
    buf[idx] = ii[order]
    seen[idx] = True
    return buf.reshape(C.H, C.W), seen.reshape(C.H, C.W)


class Frames:
    def __init__(self, run, nframes, rng_m, stride):
        sdir = os.path.join(HUD, 'present/splat', run)
        rows = list(csv.DictReader(open(os.path.join(sdir, 'frames.csv'))))
        track = C.PoseTrack(os.path.join(HUD, 'liosam', run + '_gps', 'transformations.pcd'))
        t0, t1 = track.span()
        rows = [r for r in rows if t0 <= float(r['stamp']) <= t1]
        rows = [rows[i] for i in np.linspace(0, len(rows) - 1, nframes).astype(int)]
        xyz, inten = C.read_pcd_xyzi(
            os.path.join(HUD, 'liosam', run + '_gps', 'GlobalMap.pcd'), stride=stride)
        self.items = []
        for r in rows:
            stamp = float(r['stamp'])
            p_lid, R_lid = track.at(stamp)
            sel = np.linalg.norm(xyz - p_lid, axis=1) < rng_m
            if sel.sum() < 20000:
                continue
            gray = cv2.imread(os.path.join(sdir, r['file']), cv2.IMREAD_GRAYSCALE)
            self.items.append(dict(
                p_l=R_lid.inv().apply(xyz[sel] - p_lid),
                inten=np.log1p(inten[sel]),
                gray=cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32),
                name=r['file']))
        self.seed = C.CANDIDATES['cam -x (lidar back)']

    def R_of(self, p):
        return Rotation.from_rotvec(p[:3]).as_matrix() @ self.seed

    def score(self, p, detail=False):
        R, t = self.R_of(p), np.asarray(p[3:6], float)
        per = []
        for f in self.items:
            buf, seen = project_buffer(f['p_l'], f['inten'], R, t)
            per.append(0.0 if buf is None else nmi(buf[seen], f['gray'][seen]))
        s = float(np.mean(per)) if per else 0.0
        return (s, per) if detail else s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='run2')
    ap.add_argument('--frames', type=int, default=4)
    ap.add_argument('--range', type=float, default=40.0)
    ap.add_argument('--stride', type=int, default=6)
    ap.add_argument('--axis', default='rz')
    ap.add_argument('--span', type=float, default=25.0)
    ap.add_argument('--steps', type=int, default=21)
    a = ap.parse_args()

    print('  building frames ...', flush=True)
    F = Frames(a.run, a.frames, a.range, a.stride)
    print('  %d frames, %s' % (len(F.items), [f['name'] for f in F.items]), flush=True)

    k = AXES[a.axis]
    offs = np.linspace(-a.span, a.span, a.steps)
    scores = []
    for o in offs:
        p = np.zeros(6); p[k] = np.radians(o)
        scores.append(F.score(p))
    scores = np.array(scores)
    lo, hi = scores.min(), scores.max()
    print('\n  sweep of %s about the seed  (NMI; higher is better)' % a.axis)
    for o, s in zip(offs, scores):
        n = int(60 * (s - lo) / (hi - lo + 1e-12))
        mark = '  <== seed' if abs(o) < 1e-9 else ''
        print('   %+7.2f deg  %.4f  %s%s' % (o, s, '#' * n, mark))
    best = offs[scores.argmax()]
    print('\n  peak at %+.2f deg (seed is 0.00)  score %.4f vs seed %.4f' % (
        best, scores.max(), scores[np.argmin(np.abs(offs))]))
    print('  contrast peak/min = %.4f' % (hi / (lo + 1e-12)))


if __name__ == '__main__':
    main()
