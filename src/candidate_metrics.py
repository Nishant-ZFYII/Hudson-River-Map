#!/usr/bin/env python3
"""Score each candidate mounting over all extracted scan/image pairs.

Three independent measures, so no single flaky objective decides it:

  sky%   fraction of projected points landing on sky pixels. LiDAR returns
         essentially nothing from open sky, so a correct extrinsic puts few
         points there. Physically grounded and hard to fool.
  nmi    normalised mutual information, scan reflectivity vs image luma.
  ncc    normalised cross-correlation, projected depth-edges vs image edges.

A candidate that wins on all three is the mounting.
"""
import argparse, json, os, sys
import numpy as np
import cv2
sys.path.insert(0, '/home/asas_labs/hudson/present')
import calib_io as C


def sky_mask(bgr):
    """Bright, desaturated, upper-image pixels -> sky."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s, v = hsv[:, :, 1].astype(np.float32), hsv[:, :, 2].astype(np.float32)
    m = (v > 160) & (s < 60)
    m[int(0.75 * C.H):, :] = False          # never call the bottom quarter sky
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN,
                            np.ones((7, 7), np.uint8)).astype(bool)


def qbin(x, bins):
    e = np.quantile(x, np.linspace(0, 1, bins + 1)[1:-1])
    return np.digitize(x, e)


def nmi(a, b, bins=16):
    if len(a) < 500:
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
    ap.add_argument('--dir', default='/home/asas_labs/hudson/present/pairs_run2')
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.dir, 'pairs.json')))
    names = list(C.CANDIDATES.keys())
    acc = {n: dict(sky=[], nmi=[], ncc=[], npix=[]) for n in names}

    for m in meta:
        i = m['i']
        bgr = cv2.imread(os.path.join(a.dir, '%03d.png' % i))
        if bgr is None:
            continue
        d = np.load(os.path.join(a.dir, '%03d.npz' % i))
        p_l, inten = d['xyz'].astype(np.float64), d['inten'].astype(np.float64)
        gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, 3); gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, 3)
        ge = np.sqrt(gx * gx + gy * gy); ge /= (ge.max() + 1e-9)
        sky = sky_mask(bgr)

        for n in names:
            R = C.CANDIDATES[n]
            p_c = (p_l) @ R.T
            u, v, z, msk = C.project(p_c)
            if msk.sum() < 300:
                continue
            uu, vv, zz = u[msk].astype(np.int32), v[msk].astype(np.int32), z[msk]
            ii = np.log1p(inten[msk])
            acc[n]['npix'].append(int(msk.sum()))
            acc[n]['sky'].append(float(sky[vv, uu].mean()))
            acc[n]['nmi'].append(nmi(ii, gray[vv, uu].astype(np.float64)))
            # depth-edge vs image-edge, sampled only where points exist
            buf = np.zeros(C.H * C.W, np.float32); seen = np.zeros(C.H * C.W, bool)
            o = np.argsort(-zz); idx = vv[o] * C.W + uu[o]
            buf[idx] = 1.0 / np.maximum(zz[o], 0.5); seen[idx] = True
            buf = buf.reshape(C.H, C.W); seen = seen.reshape(C.H, C.W)
            bx = cv2.Sobel(buf, cv2.CV_32F, 1, 0, 3); by = cv2.Sobel(buf, cv2.CV_32F, 0, 1, 3)
            be = np.sqrt(bx * bx + by * by); be /= (be.max() + 1e-9)
            x = be[seen].astype(np.float64); y = ge[seen].astype(np.float64)
            x -= x.mean(); y -= y.mean()
            den = np.sqrt((x * x).sum() * (y * y).sum())
            acc[n]['ncc'].append(float((x * y).sum() / den) if den > 1e-12 else 0.0)

    print('\n  %d pairs scored\n' % len(meta))
    print('  %-24s %8s %9s %8s %8s' % ('candidate', 'pts/frm', 'sky%(lo)', 'nmi(hi)', 'ncc(hi)'))
    print('  ' + '-' * 62)
    rows = []
    for n in names:
        if not acc[n]['sky']:
            print('  %-24s   (no valid projections)' % n); continue
        s = 100 * float(np.mean(acc[n]['sky']))
        mi = float(np.mean(acc[n]['nmi']))
        nc = float(np.mean(acc[n]['ncc']))
        npx = float(np.mean(acc[n]['npix']))
        rows.append((n, npx, s, mi, nc))
        print('  %-24s %8.0f %8.1f%% %8.4f %8.4f' % (n, npx, s, mi, nc))
    if rows:
        print()
        print('  lowest sky%%  : %s' % min(rows, key=lambda r: r[2])[0])
        print('  highest nmi  : %s' % max(rows, key=lambda r: r[3])[0])
        print('  highest ncc  : %s' % max(rows, key=lambda r: r[4])[0])


if __name__ == '__main__':
    main()
