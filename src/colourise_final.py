#!/usr/bin/env python3
"""Full-run colourised map with dynamic-object (people) removal.

Two grids are accumulated in ONE pass over the bag:
  fine   (3 cm)  position + colour, the map geometry
  coarse (10 cm) count of DISTINCT SCANS that hit the cell

A voxel is kept only if its coarse parent was hit in >= min_scans separate
scans. A bench or railing is struck on dozens of sweeps as the cart drives
past; a jogger occupies a cell for a sweep or two and moves on.

Two details this depends on:
  * counts are per SCAN, not per point -- several adjacent beams from one
    sweep in the same cell must count once, or a single-scan hit looks
    persistent.
  * the counting grid must be COARSER than the registration spread (~5 cm).
    At 3 cm a static surface lands in a different cell each pass and scores
    as low as a pedestrian, which defeats the whole test.
"""
import argparse, os, sys, time
import numpy as np
import cv2
sys.path.insert(0, '/home/asas_labs/hudson/present')
import calib_io as C
from extract_pairs import decode_pointcloud2, decode_image
from colourise2 import write_pcd_rgb, scan_arrays
from colourise_full import VoxelAcc, vkey
import json

OFF = 1 << 20
def lin_of(xyz, v):
    k = np.floor(xyz / v).astype(np.int64)
    return ((k[:, 0] + OFF) << 42) | ((k[:, 1] + OFF) << 21) | (k[:, 2] + OFF)


class Counter:
    """Distinct-scan hit count on a coarse grid."""
    def __init__(self, v):
        self.v = v; self.k = np.zeros(0, np.int64); self.n = np.zeros(0, np.int64)
        self.pend = []; self.pending = 0
    def add_scan(self, xyz):
        u = np.unique(lin_of(xyz, self.v))         # one vote per scan per cell
        self.pend.append(u); self.pending += len(u)
        if self.pending > 8_000_000: self.flush()
    def flush(self):
        if not self.pend: return
        k = np.concatenate([self.k] + self.pend)
        n = np.concatenate([self.n, np.ones(self.pending, np.int64)])
        self.pend = []; self.pending = 0
        o = np.argsort(k, kind='stable'); k, n = k[o], n[o]
        b = np.r_[0, np.flatnonzero(np.diff(k)) + 1, len(k)]
        self.k = k[b[:-1]]; self.n = np.add.reduceat(n, b[:-1])
    def lookup(self, xyz):
        self.flush()
        f = lin_of(xyz, self.v)
        pos = np.clip(np.searchsorted(self.k, f), 0, max(len(self.k) - 1, 0))
        return np.where(self.k[pos] == f, self.n[pos], 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bag', required=True)
    ap.add_argument('--run', default='run2')
    ap.add_argument('--max_range', type=float, default=25.0)
    ap.add_argument('--voxel', type=float, default=0.03)
    ap.add_argument('--count_voxel', type=float, default=0.10)
    ap.add_argument('--min_scans', type=int, default=8)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    cal = json.load(open('/home/asas_labs/hudson/present/extrinsic_solved.json'))
    R = np.array(cal['R_cam_lidar']); t_c = np.array(cal['t_cam_in_lidar_m'])
    track = C.PoseTrack('/home/asas_labs/hudson/liosam/%s_gps/transformations.pcd' % a.run)
    pt0, pt1 = track.span()
    acc = VoxelAcc(a.voxel); cnt = Counter(a.count_voxel)

    from mcap.reader import make_reader
    t0 = time.time(); npair = 0
    with open(a.bag, 'rb') as f:
        reader = make_reader(f)
        imgs = []
        for sch, chan, msg in reader.iter_messages(
                topics=['/ouster/points', '/camera/color/image_raw']):
            if chan.topic == '/camera/color/image_raw':
                im = decode_image(msg.data); imgs.append((im['stamp'], im))
                if len(imgs) > 24: imgs.pop(0)
                continue
            if not imgs: continue
            pc = decode_pointcloud2(msg.data); st = pc['stamp']
            k = int(np.argmin([abs(s - st) for s, _ in imgs]))
            if abs(imgs[k][0] - st) > 0.04 or not (pt0 <= st <= pt1): continue
            im = imgs[k][1]; arr = im['img']
            bgr = arr[:, :, ::-1] if im['enc'].lower().startswith('rgb') else arr
            xyz, tns, rng = scan_arrays(pc)
            ok = (rng > 0) & np.isfinite(xyz).all(1) & (np.linalg.norm(xyz, axis=1) < a.max_range)
            xyz, tns = xyz[ok], tns[ok]
            if len(xyz) < 100: continue

            tt = st + tns / 1e9
            edges = np.linspace(tt.min(), tt.max(), 65)
            ctr = np.clip(0.5 * (edges[:-1] + edges[1:]), pt0, pt1)
            rots = track.slerp(ctr)
            px = np.interp(ctr, track.t, track.xyz[:, 0])
            py = np.interp(ctr, track.t, track.xyz[:, 1])
            pz = np.interp(ctr, track.t, track.xyz[:, 2])
            bi = np.clip(np.searchsorted(edges, tt, 'right') - 1, 0, 63)
            world = np.empty_like(xyz)
            for b in np.unique(bi):
                s = bi == b
                world[s] = rots[b].apply(xyz[s]) + np.array([px[b], py[b], pz[b]])

            # persistence vote uses the WHOLE scan (360 deg), not just what the
            # camera happened to see -- otherwise structure outside the camera
            # frustum never accumulates evidence.
            cnt.add_scan(world)

            p_c = (xyz - t_c) @ R.T
            u, v, z, m = C.project(p_c)
            if m.sum() < 100: continue
            col = bgr[v[m].astype(np.int32), u[m].astype(np.int32)][:, ::-1]
            acc.add(world[m].astype(np.float32), col.astype(np.uint8))
            npair += 1
            if npair % 1000 == 0:
                print('    %5d pairs  %8d fine  %8d coarse  %.1f min'
                      % (npair, len(acc.k), len(cnt.k), (time.time() - t0) / 60), flush=True)

    xyz, rgb = acc.result()
    print('  accumulated %d fine voxels, %d coarse cells' % (len(xyz), len(cnt.k)), flush=True)
    hits = cnt.lookup(xyz)
    keep = hits >= a.min_scans
    print('  persistence >= %d scans: %d -> %d voxels (%.1f%% kept, %.1f%% dropped)'
          % (a.min_scans, len(xyz), keep.sum(), 100 * keep.mean(), 100 * (1 - keep.mean())), flush=True)
    write_pcd_rgb(a.out, xyz[keep], rgb[keep])
    print('  wrote %s  (%.1f MB, %.1f min)'
          % (a.out, os.path.getsize(a.out) / 1e6, (time.time() - t0) / 60), flush=True)


if __name__ == '__main__':
    main()
