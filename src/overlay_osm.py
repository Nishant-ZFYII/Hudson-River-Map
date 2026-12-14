#!/usr/bin/env python3
"""Overlay the LiDAR map and both driven runs on a real OpenStreetMap basemap.

The deliverable for "show them our map against the real Hudson River Park".
The map is georeferenced (LocalCartesian on a frozen ENU origin), so this is a
true overlay, not a hand alignment.

Caveat worth stating on the slide: absolute position is only good to about
+/-2.5 m, because every fix was single-point GNSS -- no RTK. Relative geometry
within the map is far better than that (7.9 cm median localization).

    python3 overlay_osm.py --out present/overlay.png [--zoom 17]
"""
import argparse
import io
import math
import os
import sys
import time
import urllib.request

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import yaml                              # noqa: E402
from PIL import Image                    # noqa: E402

sys.path.insert(0, '/home/asas_labs/hudson')
from make_lanelet import enu_to_geodetic  # noqa: E402
from mapio import read_pcd_xyzi           # noqa: E402
from rerender import load_keyframe_poses  # noqa: E402

TILE = 256
UA = 'hudson-river-park-mapping/1.0 (research; contact via ASAS Labs)'


def deg2num(lat, lon, z):
    la = math.radians(lat)
    n = 2.0 ** z
    return ((lon + 180.0) / 360.0 * n,
            (1.0 - math.asinh(math.tan(la)) / math.pi) / 2.0 * n)


def num2deg(x, y, z):
    n = 2.0 ** z
    lon = x / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    return lat, lon


def fetch_basemap(lat0, lat1, lon0, lon1, z, cache='present/.tiles'):
    os.makedirs(cache, exist_ok=True)
    x0, y0 = deg2num(lat1, lon0, z)          # top-left
    x1, y1 = deg2num(lat0, lon1, z)          # bottom-right
    tx0, ty0, tx1, ty1 = int(x0), int(y0), int(x1), int(y1)
    w = (tx1 - tx0 + 1) * TILE
    h = (ty1 - ty0 + 1) * TILE
    canvas = Image.new('RGB', (w, h), (240, 240, 235))
    n = 0
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            p = f'{cache}/{z}_{tx}_{ty}.png'
            if not os.path.exists(p):
                url = f'https://tile.openstreetmap.org/{z}/{tx}/{ty}.png'
                req = urllib.request.Request(url, headers={'User-Agent': UA})
                try:
                    with urllib.request.urlopen(req, timeout=30) as r:
                        open(p, 'wb').write(r.read())
                    time.sleep(0.12)          # be polite to the tile server
                except Exception as e:
                    print(f'  tile {z}/{tx}/{ty} failed: {e}')
                    continue
            try:
                canvas.paste(Image.open(p).convert('RGB'),
                             ((tx - tx0) * TILE, (ty - ty0) * TILE))
                n += 1
            except Exception:
                pass
    lat_tl, lon_tl = num2deg(tx0, ty0, z)
    lat_br, lon_br = num2deg(tx1 + 1, ty1 + 1, z)
    print(f'  basemap {w}x{h} from {n} tiles at zoom {z}')
    return canvas, (lon_tl, lon_br, lat_br, lat_tl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', default='maps/hudson_M4_merged')
    ap.add_argument('--file', default='pointcloud_map_view.pcd')
    ap.add_argument('--zoom', type=int, default=17)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    o = yaml.safe_load(open('enu_origin.yaml'))
    lat0, lon0, h0 = o['latitude'], o['longitude'], o['altitude']

    runs = {}
    for r in ('run1', 'run2'):
        _, k, _ = load_keyframe_poses(f'liosam/{r}_gps/transformations.pcd')
        la, lo, _ = enu_to_geodetic(k[:, 0], k[:, 1], k[:, 2], lat0, lon0, h0)
        runs[r] = (la, lo)

    xyz, _ = read_pcd_xyzi(f'{a.map}/{a.file}')
    mla, mlo, _ = enu_to_geodetic(xyz[:, 0], xyz[:, 1], xyz[:, 2], lat0, lon0, h0)
    print(f'  map cloud {len(xyz):,} points')

    pad = 0.0012
    la_lo = min(mla.min(), *[runs[r][0].min() for r in runs]) - pad
    la_hi = max(mla.max(), *[runs[r][0].max() for r in runs]) + pad
    lo_lo = min(mlo.min(), *[runs[r][1].min() for r in runs]) - pad
    lo_hi = max(mlo.max(), *[runs[r][1].max() for r in runs]) + pad

    base, extent = fetch_basemap(la_lo, la_hi, lo_lo, lo_hi, a.zoom)

    fig, axes = plt.subplots(1, 2, figsize=(17, 13))
    for ax, show_cloud, title in (
            (axes[0], False, 'Hudson River Park — driven route'),
            (axes[1], True, 'LiDAR map overlaid on OpenStreetMap')):
        ax.imshow(np.asarray(base), extent=extent, aspect='auto', zorder=0)
        if show_cloud:
            ax.scatter(mlo, mla, s=0.05, c='#00e5ff', alpha=0.35,
                       linewidths=0, zorder=1, rasterized=True)
        ax.plot(runs['run1'][1], runs['run1'][0], '-', color='#ff2d20', lw=2.4,
                zorder=2, label='Run 1 — Pier 40 → Pier 25 (southbound)')
        ax.plot(runs['run2'][1], runs['run2'][0], '-', color='#ffd400', lw=1.6,
                zorder=3, label='Run 2 — Pier 25 → Pier 40 (northbound)')
        ax.plot(runs['run1'][1][0], runs['run1'][0][0], 'o', ms=11,
                mfc='#39ff14', mec='k', zorder=4, label='Pier 40 (start)')
        ax.plot(runs['run1'][1][-1], runs['run1'][0][-1], 's', ms=11,
                mfc='#ff2d20', mec='k', zorder=4, label='Pier 25 (turnaround)')
        ax.set_xlim(lo_lo, lo_hi); ax.set_ylim(la_lo, la_hi)
        ax.set_title(title, fontsize=13, weight='bold')
        ax.set_xlabel('longitude'); ax.set_ylabel('latitude')
        ax.tick_params(labelsize=7)
        ax.legend(loc='lower left', fontsize=8, framealpha=0.9)
    fig.suptitle('ASAS Labs — Hudson River Park Esplanade, Tribeca / Hudson Square\n'
                 'georeferenced LiDAR map vs OpenStreetMap  ·  '
                 'absolute accuracy ±2.5 m (single-point GNSS, no RTK)',
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(a.out, dpi=150, bbox_inches='tight')
    print(f'  wrote {a.out}')
    print('  © OpenStreetMap contributors — credit this on the slide')


if __name__ == '__main__':
    sys.exit(main())
