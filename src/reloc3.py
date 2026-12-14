#!/usr/bin/env python3
"""Register run1 to run2 by BRUTE-FORCE correlation of vertical-structure maps.

WHY EVERY PREVIOUS ATTEMPT FAILED (five of them, see record 16)
All of them were gradient descent -- ICP variants -- on a 1 km straight corridor.
The ground plane and the railings are invariant under translation along the path,
so the normal equations are rank deficient in exactly that direction (condition
number up to 1.4e10) and the solution slides down the corridor at no cost in
residual. No regulariser fixed it and no residual-based test could even detect it:
inlier RMSE sat at 4-5 cm while the true alignment degraded fivefold.

THE CHANGE OF METHOD
Do not descend a gradient at all. Within a window:

  1. Reduce each cloud to the centres of VERTICAL COLUMNS -- cells whose points
     span >2 m in z inside a <0.8 m footprint. Lamp posts, sign posts, trunks,
     railing uprights, bollards. These are sparse and, crucially, IRREGULARLY
     SPACED along the path, so unlike the ground they are not invariant under
     along-track translation.
  2. Rasterise both sets into a plan-view grid and blur them.
  3. Cross-correlate over the whole plausible shift range exhaustively.

The peak is the global optimum inside the search box by construction, so there is
no local minimum to slide into. It also yields an honest confidence measure for
free: the ratio of the best peak to the best value outside a small exclusion
radius. A flat correlation surface means the data cannot determine the shift, and
we can then decline to correct rather than invent a number -- which is what every
earlier attempt did.

    ./splatenv/bin/python reloc3.py --step 20 --win 40 --search 2.5
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, '/home/asas_labs/hudson/present')
from reloc2 import load_xyz
import calib_io as C

HERE = '/home/asas_labs/hudson/present'
R1 = '/home/asas_labs/hudson/maps/run1_M5/pointcloud_map.pcd'
R2 = '/home/asas_labs/hudson/maps/run2_M5/pointcloud_map.pcd'  # RAW, to match run1_M5
# (clean3 has vegetation and pedestrians removed, giving 10x fewer vertical
#  columns than run1's raw map -- correlating those two is meaningless)


def columns(P, cell=0.25, span=3.0, zlo=0.4, zhi=7.0, min_pts=25,
            max_cells=4):
    """Isolated POST-like structures: connected clusters of tall cells whose
    footprint is at most `max_cells` cells.

    Detecting tall CELLS rather than tall OBJECTS was the earlier mistake: dense
    foliage yields 8,000-14,000 adjacent tall cells per window, which is a texture
    and cross-correlates into a flat maximum. A per-cell footprint test cannot
    separate them because a 0.25 m cell always passes. Clustering first and then
    rejecting large footprints keeps lamp posts, sign posts and bollards (1-4
    cells) and discards tree canopy and hedges (tens to hundreds).
    """
    import cv2
    m = (P[:, 2] > zlo) & (P[:, 2] < zhi)
    Q = P[m]
    if len(Q) < 200:
        return np.zeros((0, 2), np.float32)
    lo = Q[:, :2].min(0)
    k = np.floor((Q[:, :2] - lo) / cell).astype(np.int64)
    nx, ny = int(k[:, 0].max()) + 2, int(k[:, 1].max()) + 2
    if nx * ny > 40_000_000:
        return np.zeros((0, 2), np.float32)
    zmin = np.full((ny, nx), np.inf, np.float32)
    zmax = np.full((ny, nx), -np.inf, np.float32)
    cnt = np.zeros((ny, nx), np.int32)
    np.minimum.at(zmin, (k[:, 1], k[:, 0]), Q[:, 2])
    np.maximum.at(zmax, (k[:, 1], k[:, 0]), Q[:, 2])
    np.add.at(cnt, (k[:, 1], k[:, 0]), 1)
    tall = ((zmax - zmin) >= span) & (cnt >= min_pts)
    if not tall.any():
        return np.zeros((0, 2), np.float32)
    n_lab, lab = cv2.connectedComponents(tall.astype(np.uint8), connectivity=8)
    out = []
    if n_lab > 1:
        sizes = np.bincount(lab.ravel())
        for L in range(1, n_lab):
            if sizes[L] > max_cells:
                continue
            yy, xx = np.nonzero(lab == L)
            out.append([lo[0] + (xx.mean() + 0.5) * cell,
                        lo[1] + (yy.mean() + 0.5) * cell])
    return np.array(out, np.float32) if out else np.zeros((0, 2), np.float32)


def grid(pts, lo, res, n, sigma_cells):
    import cv2
    G = np.zeros((n, n), np.float32)
    if len(pts) == 0:
        return G
    ij = np.floor((pts - lo) / res).astype(np.int64)
    m = (ij[:, 0] >= 0) & (ij[:, 0] < n) & (ij[:, 1] >= 0) & (ij[:, 1] < n)
    ij = ij[m]
    np.add.at(G, (ij[:, 1], ij[:, 0]), 1.0)
    return cv2.GaussianBlur(G, (0, 0), sigma_cells)


def correlate(A, B, maxshift_cells):
    """Exhaustive normalised cross-correlation of A shifted over B."""
    s = maxshift_cells
    best, surf = None, np.full((2 * s + 1, 2 * s + 1), -1.0, np.float32)
    An = A - A.mean()
    for dy in range(-s, s + 1):
        for dx in range(-s, s + 1):
            Bs = np.roll(np.roll(B, dy, 0), dx, 1)
            Bn = Bs - Bs.mean()
            d = np.sqrt((An * An).sum() * (Bn * Bn).sum())
            c = float((An * Bn).sum() / d) if d > 0 else -1.0
            surf[dy + s, dx + s] = c
            if best is None or c > best[0]:
                best = (c, dx, dy)
    return best, surf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--step', type=float, default=20.0)
    ap.add_argument('--win', type=float, default=40.0)
    ap.add_argument('--res', type=float, default=0.10, help='grid cell, metres')
    ap.add_argument('--search', type=float, default=2.5, help='max shift, metres')
    ap.add_argument('--sigma', type=float, default=0.30, help='blur, metres')
    ap.add_argument('--min_cols', type=int, default=60)
    ap.add_argument('--min_peak', type=float, default=0.30)
    ap.add_argument('--min_ratio', type=float, default=1.15,
                    help='peak / best-outside-exclusion; below this the surface is '
                         'too flat to determine the shift and we decline')
    ap.add_argument('--out', default='run1_reloc3.npz')
    a = ap.parse_args()

    print('loading clouds ...', flush=True)
    x1 = load_xyz(R1); x2 = load_xyz(R2)
    print(f'  run1 {len(x1):,}  run2 {len(x2):,}', flush=True)
    tr = C.PoseTrack('/home/asas_labs/hudson/liosam/run1_gps/transformations.pcd')
    seg = np.linalg.norm(np.diff(tr.xyz, axis=0), axis=1)
    sp = np.r_[0.0, np.cumsum(seg)]
    centres = np.arange(0, sp[-1] + a.step, a.step)
    n = int(2 * a.win / a.res)
    s_cells = int(round(a.search / a.res))
    print(f'  {len(centres)} windows, grid {n}x{n} @ {a.res} m, '
          f'search +/-{a.search} m = {2*s_cells+1}^2 shifts', flush=True)

    y1, y2 = x1[:, 1], x2[:, 1]
    res = []
    t0 = time.time()
    for i, s in enumerate(centres):
        c = np.array([np.interp(s, sp, tr.xyz[:, j]) for j in range(3)])
        A = x1[(y1 > c[1] - a.win) & (y1 < c[1] + a.win)]
        B = x2[(y2 > c[1] - a.win) & (y2 < c[1] + a.win)]
        if len(A) < 50000 or len(B) < 50000:
            res.append(dict(s=float(s), ok=False, why='few points')); continue
        ca, cb = columns(A), columns(B)
        if len(ca) < a.min_cols or len(cb) < a.min_cols:
            res.append(dict(s=float(s), ok=False, why='few columns',
                            n1=len(ca), n2=len(cb))); continue
        lo = np.array([c[0] - a.win, c[1] - a.win], np.float32)
        GA = grid(ca, lo, a.res, n, a.sigma / a.res)
        GB = grid(cb, lo, a.res, n, a.sigma / a.res)
        (pk, dx, dy), surf = correlate(GA, GB, s_cells)
        # how sharp is the peak? mask a small disc around it and take the best left
        yy, xx = np.mgrid[0:surf.shape[0], 0:surf.shape[1]]
        far = np.hypot(yy - (dy + s_cells), xx - (dx + s_cells)) > (0.8 / a.res)
        second = float(surf[far].max()) if far.any() else 0.0
        ratio = pk / max(second, 1e-6)
        # dz from the difference in ground height
        za = np.percentile(A[:, 2], 5); zb = np.percentile(B[:, 2], 5)
        ok = pk >= a.min_peak and ratio >= a.min_ratio
        r = dict(s=float(s), ok=bool(ok), peak=float(pk), second=second,
                 ratio=float(ratio), dx=float(-dx * a.res), dy=float(-dy * a.res),
                 dz=float(zb - za), n1=int(len(ca)), n2=int(len(cb)))
        res.append(r)
        print(f'  [{i+1:3d}/{len(centres)}] s={s:7.1f}  shift '
              f'({r["dx"]:+5.2f},{r["dy"]:+5.2f},{r["dz"]:+5.2f}) m  peak {pk:.3f}  '
              f'ratio {ratio:.2f}  cols {len(ca)}/{len(cb)}  '
              f'{"ok" if ok else "DECLINE"}', flush=True)
    good = [r for r in res if r.get('ok')]
    print(f'\n  {len(good)}/{len(res)} windows determined  ({time.time()-t0:.0f}s)')
    if good:
        d = np.array([[r['dx'], r['dy'], r['dz']] for r in good])
        print(f'  shift  x {d[:,0].min():+.2f}..{d[:,0].max():+.2f}  '
              f'y {d[:,1].min():+.2f}..{d[:,1].max():+.2f}  '
              f'z {d[:,2].min():+.2f}..{d[:,2].max():+.2f} m')
        print(f'  median |shift| {np.median(np.linalg.norm(d[:,:2],axis=1)):.2f} m')
    np.savez(a.out if os.path.isabs(a.out) else f'{HERE}/{a.out}', res=json.dumps(res), s_pose=sp, xyz=tr.xyz)
    print(f'  wrote {HERE}/{a.out}')


if __name__ == '__main__':
    main()
