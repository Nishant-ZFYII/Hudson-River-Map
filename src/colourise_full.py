#!/usr/bin/env python3
"""Colourise a whole run. Streams the bag with incremental voxel accumulation.

The segment version held every coloured point in RAM and voxelised at the end.
A full run is ~25x larger (19,937 scans) and that would be ~180M points before
reduction, so here the accumulator merges into a fixed global voxel grid every
few hundred pairs and memory stays bounded.

Per-point motion compensation is on (see colourise2.py).
"""
import argparse, os, sys, time
import numpy as np
import cv2
sys.path.insert(0, '/home/asas_labs/hudson/present')
import calib_io as C
from extract_pairs import decode_pointcloud2, decode_image
from colourise2 import write_pcd_rgb, scan_arrays
import json

OFF = 1 << 20
def vkey(ijk):
    return ((ijk[:, 0] + OFF).astype(np.int64) << 42) | \
           ((ijk[:, 1] + OFF).astype(np.int64) << 21) | \
            (ijk[:, 2] + OFF).astype(np.int64)


class VoxelAcc:
    """Fixed global grid; sums and counts merged periodically."""
    def __init__(self, voxel):
        self.v = voxel
        self.k = np.zeros(0, np.int64)
        self.sx = np.zeros((0, 3), np.float64)
        self.sc = np.zeros((0, 3), np.float64)
        self.n = np.zeros(0, np.int64)
        self.pend_x, self.pend_c = [], []
        self.pending = 0

    def add(self, xyz, rgb):
        self.pend_x.append(xyz); self.pend_c.append(rgb)
        self.pending += len(xyz)
        if self.pending > 6_000_000:
            self.flush()

    def flush(self):
        if not self.pend_x:
            return
        x = np.concatenate(self.pend_x).astype(np.float64)
        c = np.concatenate(self.pend_c).astype(np.float64)
        self.pend_x, self.pend_c, self.pending = [], [], 0
        k = vkey(np.floor(x / self.v).astype(np.int64))
        k = np.concatenate([self.k, k])
        sx = np.concatenate([self.sx, x])
        sc = np.concatenate([self.sc, c])
        n = np.concatenate([self.n, np.ones(len(x), np.int64)])
        o = np.argsort(k, kind='stable')
        k, sx, sc, n = k[o], sx[o], sc[o], n[o]
        b = np.r_[0, np.flatnonzero(np.diff(k)) + 1, len(k)]
        self.k = k[b[:-1]]
        self.sx = np.add.reduceat(sx, b[:-1], axis=0)
        self.sc = np.add.reduceat(sc, b[:-1], axis=0)
        self.n = np.add.reduceat(n, b[:-1])

    def result(self):
        self.flush()
        return self.sx / self.n[:, None], np.clip(self.sc / self.n[:, None], 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bag', required=True)
    ap.add_argument('--run', default='run2')
    ap.add_argument('--calib', default='/home/asas_labs/hudson/present/extrinsic_solved.json')
    ap.add_argument('--scan_stride', type=int, default=1)
    ap.add_argument('--max_pair_dt', type=float, default=0.04)
    ap.add_argument('--max_range', type=float, default=25.0)
    ap.add_argument('--voxel', type=float, default=0.03)
    ap.add_argument('--tbins', type=int, default=64)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    cal = json.load(open(a.calib))
    R = np.array(cal['R_cam_lidar']); t_c = np.array(cal['t_cam_in_lidar_m'])
    track = C.PoseTrack('/home/asas_labs/hudson/liosam/%s_gps/transformations.pcd' % a.run)
    pt0, pt1 = track.span()
    acc = VoxelAcc(a.voxel)

    from mcap.reader import make_reader
    t0 = time.time()
    nscan = npair = nraw = 0
    with open(a.bag, 'rb') as f:
        reader = make_reader(f)
        imgs = []
        for sch, chan, msg in reader.iter_messages(
                topics=['/ouster/points', '/camera/color/image_raw']):
            if chan.topic == '/camera/color/image_raw':
                im = decode_image(msg.data)
                imgs.append((im['stamp'], im))
                if len(imgs) > 24:
                    imgs.pop(0)
                continue
            nscan += 1
            if nscan % a.scan_stride or not imgs:
                continue
            pc = decode_pointcloud2(msg.data)
            st = pc['stamp']
            k = int(np.argmin([abs(s - st) for s, _ in imgs]))
            if abs(imgs[k][0] - st) > a.max_pair_dt or not (pt0 <= st <= pt1):
                continue
            im = imgs[k][1]
            arr = im['img']
            bgr = arr[:, :, ::-1] if im['enc'].lower().startswith('rgb') else arr

            xyz, tns, rng = scan_arrays(pc)
            ok = (rng > 0) & np.isfinite(xyz).all(1) & (np.linalg.norm(xyz, axis=1) < a.max_range)
            xyz, tns = xyz[ok], tns[ok]
            if len(xyz) < 100:
                continue
            p_c = (xyz - t_c) @ R.T
            u, v, z, m = C.project(p_c)
            if m.sum() < 100:
                continue
            col = bgr[v[m].astype(np.int32), u[m].astype(np.int32)][:, ::-1]
            pts, ptime = xyz[m], tns[m]

            tt = st + ptime / 1e9
            lo, hi = tt.min(), tt.max()
            if hi - lo < 1e-4:
                p_lid, R_lid = track.at(st)
                world = R_lid.apply(pts) + p_lid
            else:
                edges = np.linspace(lo, hi, a.tbins + 1)
                ctr = np.clip(0.5 * (edges[:-1] + edges[1:]), pt0, pt1)
                rots = track.slerp(ctr)
                px = np.interp(ctr, track.t, track.xyz[:, 0])
                py = np.interp(ctr, track.t, track.xyz[:, 1])
                pz = np.interp(ctr, track.t, track.xyz[:, 2])
                bi = np.clip(np.searchsorted(edges, tt, 'right') - 1, 0, a.tbins - 1)
                world = np.empty_like(pts)
                for b in np.unique(bi):
                    s = bi == b
                    world[s] = rots[b].apply(pts[s]) + np.array([px[b], py[b], pz[b]])

            acc.add(world.astype(np.float32), col.astype(np.uint8))
            nraw += len(world); npair += 1
            if npair % 500 == 0:
                el = time.time() - t0
                print('    %5d pairs  %10d raw pts  %8d voxels  %5.1f min'
                      % (npair, nraw, len(acc.k), el / 60), flush=True)

    xyz, rgb = acc.result()
    write_pcd_rgb(a.out, xyz, rgb)
    print('  DONE  %d pairs, %d raw pts -> %d voxels at %.0f cm' % (npair, nraw, len(xyz), a.voxel * 100), flush=True)
    print('  %s  (%.1f MB, %.1f min)' % (a.out, os.path.getsize(a.out) / 1e6, (time.time() - t0) / 60), flush=True)


if __name__ == '__main__':
    main()
