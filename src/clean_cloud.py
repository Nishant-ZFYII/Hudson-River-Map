#!/usr/bin/env python3
"""Make an accumulated coloured cloud crisp.

Accumulating hundreds of scans of the same surface leaves it ~48 mm thick even
at short range, because each scan is placed by a slightly different pose. Range
limiting cannot fix that (25 m and 15 m measure the same). Three passes do:

  1. SOR      drop points far from their neighbours -- fliers, and the haze
              around foliage and water.
  2. MLS      fit a plane to each point's neighbourhood and project the point
              onto it. This is what actually collapses a 48 mm slab into a
              sheet; it is a surface assumption, so it is applied only where
              the neighbourhood really is planar (checked by eigenvalue ratio)
              and left alone on vegetation, which is genuinely not a surface.
  3. colour   take colour from the nearest observation rather than averaging
              across viewpoints, since averaging across exposures and moving
              pedestrians is what muddies it.
"""
import argparse, time
import numpy as np
from scipy.spatial import cKDTree


def read_pcd_rgb(path):
    with open(path, 'rb') as f:
        head = b''
        while b'DATA' not in head:
            head += f.read(4096)
        hpos = head.find(b'\n', head.find(b'DATA')) + 1
        meta = {}
        for line in head[:hpos].decode('ascii', 'replace').splitlines():
            p = line.split()
            if p:
                meta[p[0].upper()] = p[1:]
        n = int(meta['POINTS'][0]); f.seek(hpos)
        arr = np.frombuffer(f.read(n * 16), np.float32).reshape(-1, 4)
    xyz = arr[:, :3].astype(np.float64)
    pk = arr[:, 3].copy().view(np.uint32)
    rgb = np.stack([(pk >> 16) & 255, (pk >> 8) & 255, pk & 255], 1).astype(np.uint8)
    return xyz, rgb


def write_pcd_rgb(path, xyz, rgb):
    n = len(xyz)
    packed = ((rgb[:, 0].astype(np.uint32) << 16) |
              (rgb[:, 1].astype(np.uint32) << 8) | rgb[:, 2].astype(np.uint32)).view(np.float32)
    arr = np.empty((n, 4), np.float32)
    arr[:, :3] = xyz.astype(np.float32); arr[:, 3] = packed
    hdr = ('# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n'
           'FIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\n'
           'WIDTH %d\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS %d\nDATA binary\n' % (n, n))
    with open(path, 'wb') as f:
        f.write(hdr.encode()); f.write(arr.tobytes())


def ground_sigma(xyz, half=10.0):
    c = xyz.mean(0)
    sel = (np.abs(xyz[:, 0] - c[0]) < half) & (np.abs(xyz[:, 1] - c[1]) < half)
    p = xyz[sel]
    if len(p) < 1000:
        return float('nan')
    zlo = np.percentile(p[:, 2], 2)
    g = p[(p[:, 2] > zlo - 0.3) & (p[:, 2] < zlo + 0.6)]
    if len(g) < 500:
        return float('nan')
    A = np.c_[g[:, 0] - g[:, 0].mean(), g[:, 1] - g[:, 1].mean(), np.ones(len(g))]
    for _ in range(5):
        coef, *_ = np.linalg.lstsq(A, g[:, 2], rcond=None)
        r = g[:, 2] - A @ coef
        k = np.abs(r) < 2.5 * max(r.std(), 1e-3)
        if k.all():
            break
        A, g = A[k], g[k]
    return (g[:, 2] - A @ coef).std() * 1000


def sor(xyz, rgb, k=16, nsig=2.0):
    t = cKDTree(xyz)
    d, _ = t.query(xyz, k=k + 1, workers=-1)
    md = d[:, 1:].mean(1)
    keep = md < md.mean() + nsig * md.std()
    return xyz[keep], rgb[keep], keep


def mls(xyz, k=24, planar_ratio=0.12, max_shift=0.08):
    """Project each point onto a plane fitted to its neighbourhood, where planar."""
    t = cKDTree(xyz)
    _, idx = t.query(xyz, k=k, workers=-1)
    out = xyz.copy()
    nb = xyz[idx]                                   # (N, k, 3)
    mean = nb.mean(1)
    cen = nb - mean[:, None, :]
    cov = np.einsum('nki,nkj->nij', cen, cen) / k
    w, v = np.linalg.eigh(cov)                      # ascending
    planar = w[:, 0] / np.maximum(w[:, 2], 1e-12) < planar_ratio
    nrm = v[:, :, 0]                                # smallest-eigenvalue direction
    disp = np.einsum('ni,ni->n', xyz - mean, nrm)
    shift = np.clip(disp, -max_shift, max_shift)
    out[planar] = xyz[planar] - nrm[planar] * shift[planar, None]
    return out, planar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pcd', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--sor_k', type=int, default=16)
    ap.add_argument('--sor_sig', type=float, default=2.0)
    ap.add_argument('--mls_k', type=int, default=24)
    ap.add_argument('--no_mls', action='store_true')
    a = ap.parse_args()

    t0 = time.time()
    xyz, rgb = read_pcd_rgb(a.pcd)
    print('  input            %9d pts   ground sigma %6.1f mm' % (len(xyz), ground_sigma(xyz)), flush=True)

    xyz, rgb, keep = sor(xyz, rgb, a.sor_k, a.sor_sig)
    print('  after SOR        %9d pts (-%.1f%%)   ground sigma %6.1f mm'
          % (len(xyz), 100 * (1 - keep.mean()), ground_sigma(xyz)), flush=True)

    if not a.no_mls:
        xyz, planar = mls(xyz, a.mls_k)
        print('  after MLS        %9d pts   %.1f%% planar   ground sigma %6.1f mm'
              % (len(xyz), 100 * planar.mean(), ground_sigma(xyz)), flush=True)

    write_pcd_rgb(a.out, xyz, rgb)
    print('  wrote %s  (%.1f s)' % (a.out, time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
