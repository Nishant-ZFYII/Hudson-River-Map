#!/usr/bin/env python3
"""Export the Hudson map as a single self-contained .glb point cloud.

Why a GLB and not a streaming octree: an octree wins on a 100 M point cloud but
pays for it on first paint -- hierarchy fetch, shader compile, then progressive
refinement. A single GLB is one request and one upload to the GPU, so it draws
in about as long as it takes to download, which is what "opens instantly" means
in practice. The cost is that the whole cloud has to fit in a sane file, so the
map is decimated -- but graded, not flat, so the corridor you actually look at
keeps its detail and the far field pays for it.

glTF is Y-up and the map is Z-up ENU, so axes are swapped on the way out and the
cloud is centred on its own median, otherwise a viewer's orbit control starts
1 km from the geometry.

    python3 map_to_glb.py --map maps/hudson_M6_merged_graded \
        --grade "0.12:8,0.30:25,0.60:inf" --out present/web/hudson.glb
"""
import argparse
import json
import os
import struct
import sys

import numpy as np

sys.path.insert(0, '/home/asas_labs/hudson')
from mapio import read_pcd_xyzi                        # noqa: E402
from rerender import GradedVoxel, load_keyframe_poses  # noqa: E402


def pad4(b, fill=b'\x00'):
    return b + fill * ((4 - len(b) % 4) % 4)


def write_glb(path, pos, col):
    """POSITION float32 VEC3 + COLOR_0 uint8-normalised VEC4, primitive mode POINTS."""
    n = len(pos)
    pbuf = pos.astype('<f4').tobytes()
    cbuf = col.astype(np.uint8).tobytes()
    bin_blob = pad4(pbuf) + pad4(cbuf)
    off_c = len(pad4(pbuf))

    gltf = {
        'asset': {'version': '2.0', 'generator': 'ASAS Labs Hudson survey'},
        'scene': 0,
        'scenes': [{'nodes': [0]}],
        'nodes': [{'mesh': 0, 'name': 'Hudson River Park Esplanade'}],
        'meshes': [{'primitives': [{'attributes': {'POSITION': 0, 'COLOR_0': 1},
                                    'mode': 0}]}],          # 0 = POINTS
        'buffers': [{'byteLength': len(bin_blob)}],
        'bufferViews': [
            {'buffer': 0, 'byteOffset': 0, 'byteLength': len(pbuf), 'target': 34962},
            {'buffer': 0, 'byteOffset': off_c, 'byteLength': len(cbuf), 'target': 34962},
        ],
        'accessors': [
            {'bufferView': 0, 'componentType': 5126, 'count': n, 'type': 'VEC3',
             'min': pos.min(axis=0).astype(float).round(4).tolist(),
             'max': pos.max(axis=0).astype(float).round(4).tolist()},
            {'bufferView': 1, 'componentType': 5121, 'normalized': True,
             'count': n, 'type': 'VEC4'},
        ],
    }
    jbuf = pad4(json.dumps(gltf, separators=(',', ':')).encode(), b' ')
    total = 12 + 8 + len(jbuf) + 8 + len(bin_blob)
    with open(path, 'wb') as f:
        f.write(struct.pack('<III', 0x46546C67, 2, total))
        f.write(struct.pack('<II', len(jbuf), 0x4E4F534A)); f.write(jbuf)
        f.write(struct.pack('<II', len(bin_blob), 0x004E4942)); f.write(bin_blob)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', default='maps/hudson_M6_merged_graded')
    ap.add_argument('--grade', default='0.12:8,0.30:25,0.60:inf')
    ap.add_argument('--runs', default='run1,run2')
    ap.add_argument('--colour', choices=('height', 'surface'), default='height',
                    help='height = rainbow over the elevation band (reads like '
                         'the viewer); surface = muted reflectivity')
    ap.add_argument('--chunks', type=int, default=1,
                    help='split along the corridor into N tiles that stream in')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    from matplotlib import cm

    xyz, inten = read_pcd_xyzi(f'{a.map}/pointcloud_map.pcd')
    print(f'  source {len(xyz):,} points', flush=True)

    paths = [load_keyframe_poses(f'liosam/{r}_gps/transformations.pcd')[1][:, :2]
             for r in a.runs.split(',')]
    gv = GradedVoxel(paths, a.grade)
    print(f'  grade  {gv.describe()}', flush=True)
    xyz, inten = gv(xyz, inten)
    n = len(xyz)
    print(f'  kept   {n:,} points  ({n * 16 / 1e6:.0f} MB of buffers)', flush=True)

    z = xyz[:, 2].astype(np.float32)
    if a.colour == 'height':
        # Same band the Potree viewer uses: ground sits at 1-3 m and canopy and
        # lamp posts run to 11-17 m, so -1..12 m separates them. Reflectivity
        # colouring lets the dense ground floor dominate and sends tree canopy,
        # which returns weakly, to black.
        rgb = cm.jet(np.clip((z + 1.0) / 13.0, 0, 1))[:, :3]
    else:
        lo, hi = np.percentile(z, [2, 97])
        r = inten.astype(np.float32)
        rl, rh = np.percentile(r, [4, 96])
        lum = np.clip((r - rl) / max(rh - rl, 1e-6), 0, 1) ** 0.7 * 0.78 + 0.22
        h = np.clip((z - lo) / max(hi - lo, 1e-6), 0, 1)
        tint = cm.cividis(h)[:, :3] * 0.55 + 0.45
        rgb = np.clip(tint * lum[:, None] * 1.25, 0, 1)
    col = np.empty((n, 4), np.uint8)
    col[:, :3] = (rgb * 255).astype(np.uint8)
    col[:, 3] = 255

    c = np.median(xyz, axis=0)
    p = np.empty((n, 3), np.float32)
    p[:, 0] = xyz[:, 0] - c[0]          # ENU east  -> glTF +X
    p[:, 1] = xyz[:, 2] - c[2]          # ENU up    -> glTF +Y
    p[:, 2] = -(xyz[:, 1] - c[1])       # ENU north -> glTF -Z

    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    if a.chunks <= 1:
        write_glb(a.out, p, col)
        print(f'  wrote {a.out}  ({os.path.getsize(a.out)/1e6:.1f} MB)')
        return

    # Tile along the corridor (glTF -Z is north here) so each file is a
    # contiguous stretch of esplanade. The viewer draws each one as it lands,
    # so first paint costs one tile rather than the whole map. Tiles are cut on
    # equal point counts, not equal length, so no single file is oversized.
    order = np.argsort(p[:, 2])
    p, col = p[order], col[order]
    bounds = np.linspace(0, n, a.chunks + 1).astype(int)
    base, ext = os.path.splitext(a.out)
    files, total = [], 0
    for i in range(a.chunks):
        s, e = bounds[i], bounds[i + 1]
        fn = f'{base}_{i:02d}{ext}'
        write_glb(fn, p[s:e], col[s:e])
        sz = os.path.getsize(fn)
        total += sz
        files.append(os.path.basename(fn))
        print(f'  tile {i}  {e-s:>9,} pts  {sz/1e6:6.1f} MB  {fn}', flush=True)
    man = os.path.join(os.path.dirname(a.out) or '.', 'manifest.json')
    json.dump({'points': int(n), 'tiles': files,
               'grade': a.grade, 'source_points': None}, open(man, 'w'), indent=1)
    print(f'  wrote {man}  --  {n:,} points across {a.chunks} tiles, {total/1e6:.0f} MB')


if __name__ == '__main__':
    sys.exit(main())
