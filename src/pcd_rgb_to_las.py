#!/usr/bin/env python3
"""Binary PCD with packed float rgb -> LAS point format 2 (which carries RGB).

LAS stores colour as 16-bit per channel, so the 8-bit camera values are scaled
by 257 (not 256) so that 255 maps exactly to 65535.
"""
import argparse
import numpy as np
import laspy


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
        n = int(meta['POINTS'][0])
        f.seek(hpos)
        arr = np.frombuffer(f.read(n * 16), np.float32).reshape(-1, 4)
    xyz = arr[:, :3].astype(np.float64)
    pk = arr[:, 3].copy().view(np.uint32)
    rgb = np.stack([(pk >> 16) & 255, (pk >> 8) & 255, pk & 255], 1).astype(np.uint16)
    return xyz, rgb


ap = argparse.ArgumentParser()
ap.add_argument('--pcd', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()

xyz, rgb = read_pcd_rgb(a.pcd)
hdr = laspy.LasHeader(point_format=2, version='1.2')
hdr.offsets = xyz.min(0)
hdr.scales = np.array([0.001, 0.001, 0.001])
las = laspy.LasData(hdr)
las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
las.red, las.green, las.blue = rgb[:, 0] * 257, rgb[:, 1] * 257, rgb[:, 2] * 257
las.write(a.out)
print('  %d points -> %s' % (len(xyz), a.out))
print('  extent x %.1f..%.1f  y %.1f..%.1f  z %.1f..%.1f' % (
    xyz[:, 0].min(), xyz[:, 0].max(), xyz[:, 1].min(), xyz[:, 1].max(),
    xyz[:, 2].min(), xyz[:, 2].max()))
