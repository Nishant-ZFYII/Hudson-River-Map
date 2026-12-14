#!/usr/bin/env python3
"""Colourise the LiDAR map by projecting each scan into its simultaneous photo.

Per-scan rather than per-map: the extrinsic was solved and validated on raw
scans, so it is applied where it is known to hold. The trajectory pose is used
only to place already-coloured points into the world frame, so pose error moves
points but never mis-assigns colour.

The camera covers 74.9 deg of the LiDAR's 360 deg, so roughly a fifth of each
scan gets colour; coverage fills in as the vehicle travels.

    python3 colourise.py --bag <mcap> --run run2 --t0 0 --dur 300 --out cloud.pcd
"""
import argparse, os, sys, time
import numpy as np
import cv2
sys.path.insert(0, '/home/asas_labs/hudson/present')
import calib_io as C
from extract_pairs import decode_pointcloud2, decode_image
from extract_pairs2 import organised
import json


def write_pcd_rgb(path, xyz, rgb):
    """Binary PCD with packed float RGB -- what CloudCompare/PCL/Potree expect."""
    n = len(xyz)
    packed = ((rgb[:, 0].astype(np.uint32) << 16) |
              (rgb[:, 1].astype(np.uint32) << 8) |
              rgb[:, 2].astype(np.uint32)).view(np.float32)
    arr = np.empty((n, 4), np.float32)
    arr[:, :3] = xyz.astype(np.float32)
    arr[:, 3] = packed
    hdr = ('# .PCD v0.7 - Point Cloud Data file format\n'
           'VERSION 0.7\nFIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F F\n'
           'COUNT 1 1 1 1\nWIDTH %d\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\n'
           'POINTS %d\nDATA binary\n' % (n, n))
    with open(path, 'wb') as f:
        f.write(hdr.encode()); f.write(arr.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bag', required=True)
    ap.add_argument('--run', default='run2')
    ap.add_argument('--calib', default='/home/asas_labs/hudson/present/extrinsic_solved.json')
    ap.add_argument('--t0', type=float, default=0.0, help='seconds into the bag')
    ap.add_argument('--dur', type=float, default=300.0)
    ap.add_argument('--scan_stride', type=int, default=3)
    ap.add_argument('--max_pair_dt', type=float, default=0.04)
    ap.add_argument('--max_range', type=float, default=40.0)
    ap.add_argument('--voxel', type=float, default=0.05)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    cal = json.load(open(a.calib))
    R = np.array(cal['R_cam_lidar']); t_c = np.array(cal['t_cam_in_lidar_m'])
    track = C.PoseTrack('/home/asas_labs/hudson/liosam/%s_gps/transformations.pcd' % a.run)
    pt0, pt1 = track.span()
    print('  pose span %.3f .. %.3f' % (pt0, pt1), flush=True)

    from mcap.reader import make_reader
    t_start = time.time()
    acc_xyz, acc_rgb = [], []
    nscan = npair = 0
    with open(a.bag, 'rb') as f:
        reader = make_reader(f)
        summary = reader.get_summary()
        tb0 = min(ci.message_start_time for ci in summary.chunk_indexes)
        s_ns = int(tb0 + a.t0 * 1e9)
        e_ns = int(s_ns + a.dur * 1e9)
        print('  reading %.0f s window ...' % a.dur, flush=True)

        imgs = []          # rolling buffer of recent images
        for sch, chan, msg in reader.iter_messages(
                topics=['/ouster/points', '/camera/color/image_raw'],
                start_time=s_ns, end_time=e_ns):
            if chan.topic == '/camera/color/image_raw':
                im = decode_image(msg.data)
                imgs.append((im['stamp'], im))
                if len(imgs) > 40:
                    imgs.pop(0)
                continue
            nscan += 1
            if nscan % a.scan_stride:
                continue
            if not imgs:
                continue
            pc = decode_pointcloud2(msg.data)
            st = pc['stamp']
            k = int(np.argmin([abs(s - st) for s, _ in imgs]))
            if abs(imgs[k][0] - st) > a.max_pair_dt:
                continue
            if not (pt0 <= st <= pt1):
                continue
            im = imgs[k][1]
            arr = im['img']
            bgr = arr[:, :, ::-1] if im['enc'].lower().startswith('rgb') else arr

            o = organised(pc)
            xyz = np.stack([o['x'], o['y'], o['z']], -1).astype(np.float64).reshape(-1, 3)
            valid = (o['rng'].ravel() > 0) & np.isfinite(xyz).all(1)
            xyz = xyz[valid]
            d = np.linalg.norm(xyz, axis=1)
            xyz = xyz[d < a.max_range]
            if len(xyz) < 100:
                continue

            p_c = (xyz - t_c) @ R.T
            u, v, z, m = C.project(p_c)
            if m.sum() < 100:
                continue
            uu, vv = u[m].astype(np.int32), v[m].astype(np.int32)
            col = bgr[vv, uu][:, ::-1]                    # BGR -> RGB
            pts = xyz[m]

            p_lid, R_lid = track.at(st)
            world = R_lid.apply(pts) + p_lid
            acc_xyz.append(world.astype(np.float32))
            acc_rgb.append(col.astype(np.uint8))
            npair += 1
            if npair % 50 == 0:
                tot = sum(len(x) for x in acc_xyz)
                print('    %4d pairs  %9d coloured pts  %.0f s elapsed'
                      % (npair, tot, time.time() - t_start), flush=True)

    if not acc_xyz:
        print('  no coloured points produced'); sys.exit(1)
    xyz = np.concatenate(acc_xyz); rgb = np.concatenate(acc_rgb)
    print('  %d raw coloured points from %d pairs' % (len(xyz), npair), flush=True)

    # voxel downsample, averaging colour per cell
    key = np.floor(xyz / a.voxel).astype(np.int64)
    key -= key.min(0)
    mx = key.max(0) + 1
    lin = key[:, 0] * (mx[1] * mx[2]) + key[:, 1] * mx[2] + key[:, 2]
    order = np.argsort(lin, kind='stable')
    lin_s, xyz_s, rgb_s = lin[order], xyz[order], rgb[order].astype(np.float64)
    bnd = np.r_[0, np.flatnonzero(np.diff(lin_s)) + 1, len(lin_s)]
    cnt = np.diff(bnd)
    sx = np.add.reduceat(xyz_s, bnd[:-1], axis=0) / cnt[:, None]
    sc = np.add.reduceat(rgb_s, bnd[:-1], axis=0) / cnt[:, None]
    print('  %d voxels at %.0f cm' % (len(sx), a.voxel * 100), flush=True)

    write_pcd_rgb(a.out, sx, np.clip(sc, 0, 255).astype(np.uint8))
    print('  wrote %s  (%.1f MB, %.1f min)'
          % (a.out, os.path.getsize(a.out) / 1e6, (time.time() - t_start) / 60), flush=True)


if __name__ == '__main__':
    main()
