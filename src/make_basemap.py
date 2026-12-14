#!/usr/bin/env python3
"""Georeferenced OpenStreetMap ground plane for the 3D viewer.

`01_map_vs_osm.png` proved the map sits where it should. This is the same idea in
three dimensions: a basemap laid flat under the point cloud so you can see which
stretch of the esplanade you are looking at without recognising it by shape.

The tiles arrive in Web Mercator and the survey is a local ENU tangent plane, so
the mosaic is resampled onto a regular ENU grid rather than merely stretched to
the bounding box. Over 1.2 km the two disagree by enough to be visible against a
3.7 cm map.

    python3 make_basemap.py --zoom 18 --out present/potree/full_site/basemap
"""
import argparse
import math
import os
import sys

import numpy as np
import yaml
from PIL import Image

sys.path.insert(0, '/home/asas_labs/hudson')
sys.path.insert(0, '/home/asas_labs/hudson/present')
from make_lanelet import enu_to_geodetic   # noqa: E402
from mapio import read_pcd_xyzi            # noqa: E402
from overlay_osm import deg2num, fetch_basemap, TILE   # noqa: E402


def deg2num_np(lat, lon, z):
    """Vectorised deg2num -- overlay_osm's uses math and takes scalars only."""
    la = np.radians(np.asarray(lat, float))
    n = 2.0 ** z
    return ((np.asarray(lon, float) + 180.0) / 360.0 * n,
            (1.0 - np.arcsinh(np.tan(la)) / np.pi) / 2.0 * n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', default='maps/hudson_M4_merged')
    ap.add_argument('--zoom', type=int, default=18)
    ap.add_argument('--res', type=float, default=0.30, help='metres per pixel')
    ap.add_argument('--pad', type=float, default=40.0, help='metres beyond the cloud')
    ap.add_argument('--cell', type=float, default=4.0,
                    help='ground heightfield cell, metres')
    ap.add_argument('--drop', type=float, default=0.35,
                    help='sink the drape this far below the ground, metres')
    ap.add_argument('--out', required=True, help='basename; writes .jpg and .json')
    a = ap.parse_args()

    o = yaml.safe_load(open('enu_origin.yaml'))
    lat0, lon0, h0 = o['latitude'], o['longitude'], o['altitude']

    xyz, _ = read_pcd_xyzi(f'{a.map}/pointcloud_map_view.pcd')
    x0, x1 = xyz[:, 0].min() - a.pad, xyz[:, 0].max() + a.pad
    y0, y1 = xyz[:, 1].min() - a.pad, xyz[:, 1].max() + a.pad
    zg = float(np.percentile(xyz[:, 2], 2)) - 0.25
    print(f'  ENU extent  x {x0:.0f}..{x1:.0f}   y {y0:.0f}..{y1:.0f}   ground z {zg:.2f}')

    # geodetic bounds of the ENU rectangle's corners, padded for reprojection slack
    cx = np.array([x0, x1, x0, x1]); cy = np.array([y0, y0, y1, y1])
    cla, clo, _ = enu_to_geodetic(cx, cy, np.full(4, zg), lat0, lon0, h0)
    mosaic, (mlo0, mlo1, mla0, mla1) = fetch_basemap(
        cla.min() - 0.0008, cla.max() + 0.0008,
        clo.min() - 0.0008, clo.max() + 0.0008, a.zoom)
    mos = np.asarray(mosaic)
    MH, MW = mos.shape[:2]

    W = int((x1 - x0) / a.res); H = int((y1 - y0) / a.res)
    print(f'  resampling {MW}x{MH} mosaic -> {W}x{H} ENU-aligned', flush=True)

    # ENU grid -> geodetic -> mercator tile coords -> mosaic pixel
    gx = x0 + (np.arange(W) + 0.5) * a.res
    gy = y1 - (np.arange(H) + 0.5) * a.res            # image row 0 is north
    GX, GY = np.meshgrid(gx, gy)
    la, lo, _ = enu_to_geodetic(GX.ravel(), GY.ravel(),
                                np.full(GX.size, zg), lat0, lon0, h0)
    tx, ty = deg2num_np(la, lo, a.zoom)
    tx0f, ty0f = deg2num(mla1, mlo0, a.zoom)          # mosaic top-left tile origin
    px = np.clip(((tx - math.floor(tx0f)) * TILE).astype(np.int32), 0, MW - 1)
    py = np.clip(((ty - math.floor(ty0f)) * TILE).astype(np.int32), 0, MH - 1)
    out = mos[py, px].reshape(H, W, 3)

    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    Image.fromarray(out).save(a.out + '.jpg', quality=88)
    # A single flat plane cannot work here: the esplanade climbs 5.6 m end to end,
    # so a plane tucked under the low end floats metres below the high end and
    # buries anything under the piers. Drape it instead -- a coarse heightfield
    # taken from the cloud's own ground returns, which the viewer applies to the
    # mesh vertices.
    nx = int((x1 - x0) / a.cell) + 1
    ny = int((y1 - y0) / a.cell) + 1
    ix = np.clip(((xyz[:, 0] - x0) / a.cell).astype(np.int32), 0, nx - 1)
    iy = np.clip(((y1 - xyz[:, 1]) / a.cell).astype(np.int32), 0, ny - 1)   # row 0 = north
    flat = iy.astype(np.int64) * nx + ix
    order = np.lexsort((xyz[:, 2], flat))
    fs, zs = flat[order], xyz[order, 2]
    first = np.ones(len(fs), bool)
    first[1:] = fs[1:] != fs[:-1]
    # low quantile per cell, not the minimum -- a single stray return under a
    # pier would otherwise drag the whole cell down
    idx = np.flatnonzero(first)
    cnt = np.diff(np.append(idx, len(fs)))
    take = idx + (cnt * 0.05).astype(np.int64)
    H = np.full(nx * ny, np.nan, np.float32)
    H[fs[idx]] = zs[take]
    H = H.reshape(ny, nx)

    filled = np.isfinite(H)
    print(f'  heightfield {nx}x{ny} at {a.cell:g} m, {filled.mean()*100:.0f}% of cells have ground')

    # A cell holding only tree canopy has no ground return at all, so its low
    # quantile is the canopy -- that is what put the first drape 12 m up. Pull
    # each cell down to the lowest ground within 20 m, and do it BEFORE filling
    # the empty cells, or a canopy value becomes the nearest neighbour for a
    # whole empty region and no later filter can reach it. The corridor climbs
    # 5.6 m over 1090 m, so a 20 m window costs about 0.1 m of fidelity.
    from scipy.ndimage import minimum_filter, uniform_filter
    Hm = minimum_filter(np.where(filled, H, np.inf).astype(np.float32),
                        size=5, mode='nearest')
    H = np.where(filled & np.isfinite(Hm), Hm, np.nan)

    ok = np.isfinite(H)
    if not ok.all():                          # river and gaps: nearest ground cell
        from scipy.spatial import cKDTree
        gy, gx = np.nonzero(ok)
        qy, qx = np.nonzero(~ok)
        _, nn = cKDTree(np.stack([gy, gx], 1)).query(np.stack([qy, qx], 1), workers=-1)
        H[qy, qx] = H[gy[nn], gx[nn]]
    H = uniform_filter(H.astype(np.float32), size=5, mode='nearest') - a.drop
    print(f'  drape z  min {H.min():.2f}  max {H.max():.2f}  (spread {H.max()-H.min():.2f} m)')

    import json
    json.dump({'x0': float(x0), 'x1': float(x1), 'y0': float(y0), 'y1': float(y1),
               'z': zg, 'res': a.res, 'zoom': a.zoom,
               'cell': a.cell, 'nx': int(nx), 'ny': int(ny),
               'heights': [round(float(v), 2) for v in H.ravel()],
               'attribution': '(c) OpenStreetMap contributors'},
              open(a.out + '.json', 'w'))
    print(f'  wrote {a.out}.jpg ({os.path.getsize(a.out + ".jpg")/1e6:.1f} MB) and {a.out}.json')


if __name__ == '__main__':
    sys.exit(main())
