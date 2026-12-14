#!/usr/bin/env python3
"""Convert a Hudson map PCD to LAS so PotreeConverter can index it.

PotreeConverter reads LAS/LAZ, not PCD. LAS also carries intensity natively and
has room for RGB, so the octree ends up exposing three colour modes in the
viewer: RGB (baked here), intensity (raw reflectivity) and elevation (from Z).

The baked RGB is the same treatment as the EDL flythrough -- reflectivity drives
luminance because that is what carries paving joints, kerbs and markings, and
elevation only tints. A full rainbow ramp on Z looks striking in a screenshot and
buries the detail the scan actually measured.

    python3 pcd_to_las.py --pcd maps/hudson_M6_merged_graded/pointcloud_map.pcd \
        --out present/potree/hudson.las
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, '/home/asas_labs/hudson')
from mapio import read_pcd_xyzi          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pcd', required=True)
    ap.add_argument('--chunks', type=int, default=1,
                    help='split along the corridor into N LAS files')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    import laspy
    from matplotlib import cm

    xyz, inten = read_pcd_xyzi(a.pcd)
    n = len(xyz)
    print(f'  {n:,} points', flush=True)

    z = xyz[:, 2].astype(np.float32)
    lo, hi = np.percentile(z, [2, 97])
    r = inten.astype(np.float32)
    rl, rh = np.percentile(r, [4, 96])
    lum = np.clip((r - rl) / max(rh - rl, 1e-6), 0, 1) ** 0.7 * 0.78 + 0.22
    h = np.clip((z - lo) / max(hi - lo, 1e-6), 0, 1)
    tint = cm.cividis(h)[:, :3] * 0.55 + 0.45
    rgb = np.clip(tint * lum[:, None] * 1.25, 0, 1)
    del tint, h

    iu16 = (np.clip((r - rl) / max(rh - rl, 1e-6), 0, 1) * 65535).astype(np.uint16)
    rgb16 = (rgb * 65535).astype(np.uint16)
    del rgb

    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)

    def emit(sel, path):
        hdr = laspy.LasHeader(point_format=3, version='1.2')   # fmt 3 = xyz+intensity+rgb
        hdr.scales = np.array([0.001, 0.001, 0.001])           # 1 mm, ample for a 0.037 m cloud
        hdr.offsets = np.floor(xyz[sel].min(axis=0))
        las = laspy.LasData(hdr)
        las.x, las.y, las.z = xyz[sel, 0], xyz[sel, 1], xyz[sel, 2]
        las.intensity = iu16[sel]
        las.red, las.green, las.blue = rgb16[sel, 0], rgb16[sel, 1], rgb16[sel, 2]
        las.write(path)
        return os.path.getsize(path)

    if a.chunks <= 1:
        sz = emit(slice(None), a.out)
        print(f'  wrote {a.out}  ({sz/1e9:.2f} GB)')
        return

    # Cut along the corridor's long axis on equal point counts, so no segment's
    # octree ends up oversized. GitHub rejects any file above 100 MB, and each
    # segment carries its own octree.bin.
    order = np.argsort(xyz[:, 1])                     # ENU north-south
    bounds = np.linspace(0, n, a.chunks + 1).astype(int)
    base, ext = os.path.splitext(a.out)
    for i in range(a.chunks):
        sel = order[bounds[i]:bounds[i + 1]]
        fn = f'{base}_{i:02d}{ext}'
        sz = emit(np.sort(sel), fn)
        print(f'  segment {i}  {len(sel):>10,} pts  {sz/1e9:5.2f} GB  {fn}', flush=True)


if __name__ == '__main__':
    sys.exit(main())
