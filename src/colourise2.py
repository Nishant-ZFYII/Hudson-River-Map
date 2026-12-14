#!/usr/bin/env python3
"""Colourise the LiDAR map, with per-point motion compensation.

The Ouster sweeps for 99.9 ms per revolution while the vehicle keeps moving, so
stamping every point in a scan with one pose smears it by v*0.1 s -- 84 mm at the
0.84 m/s this survey ran at. That is the whole of the ~48 mm surface-thickness
floor that range limiting and MLS could not touch.

Each point carries a `t` field giving its nanosecond offset within the sweep.
Points are binned by that offset and each bin gets its own interpolated pose.

Colour still comes from the single paired photograph, which is one instant and
needs no deskewing.
"""
import argparse, os, sys, time
import numpy as np
import cv2
sys.path.insert(0, '/home/asas_labs/hudson/present')
import calib_io as C
from extract_pairs import decode_pointcloud2, decode_image
import json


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


def scan_arrays(pc):
    ps, h, w = pc['point_step'], pc['h'], pc['w']
    raw = pc['data'][:h * w * ps].reshape(h * w, ps)
    xyz = np.stack([raw[:, 0:4].copy().view(np.float32).ravel(),
                    raw[:, 4:8].copy().view(np.float32).ravel(),
                    raw[:, 8:12].copy().view(np.float32).ravel()], 1).astype(np.float64)
    tns = raw[:, 20:24].copy().view(np.uint32).ravel().astype(np.float64)
    rng = raw[:, 32:36].copy().view(np.uint32).ravel()
    return xyz, tns, rng


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bag', required=True)
    ap.add_argument('--run', default='run2')
    ap.add_argument('--calib', default='/home/asas_labs/hudson/present/extrinsic_solved.json')
    ap.add_argument('--t0', type=float, default=0.0)
    ap.add_argument('--dur', type=float, default=180.0)
    ap.add_argument('--scan_stride', type=int, default=2)
    ap.add_argument('--max_pair_dt', type=float, default=0.04)
    ap.add_argument('--max_range', type=float, default=25.0)
    ap.add_argument('--voxel', type=float, default=0.03)
    ap.add_argument('--tbins', type=int, default=64, help='pose bins across the 100 ms sweep')
    ap.add_argument('--no_deskew', action='store_true')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    cal = json.load(open(a.calib))
    R = np.array(cal['R_cam_lidar']); t_c = np.array(cal['t_cam_in_lidar_m'])
    track = C.PoseTrack('/home/asas_labs/hudson/liosam/%s_gps/transformations.pcd' % a.run)
    pt0, pt1 = track.span()

    from mcap.reader import make_reader
    t_start = time.time()
    acc_xyz, acc_rgb = [], []
    nscan = npair = 0
    with open(a.bag, 'rb') as f:
        reader = make_reader(f)
        summary = reader.get_summary()
        tb0 = min(ci.message_start_time for ci in summary.chunk_indexes)
        s_ns = int(tb0 + a.t0 * 1e9); e_ns = int(s_ns + a.dur * 1e9)
        imgs = []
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

            # colour first: the extrinsic is in the sensor frame, pre-deskew
            p_c = (xyz - t_c) @ R.T
            u, v, z, m = C.project(p_c)
            if m.sum() < 100:
                continue
            uu, vv = u[m].astype(np.int32), v[m].astype(np.int32)
            col = bgr[vv, uu][:, ::-1]
            pts, ptime = xyz[m], tns[m]

            if a.no_deskew:
                p_lid, R_lid = track.at(st)
                world = R_lid.apply(pts) + p_lid
            else:
                # bin by sweep offset; one interpolated pose per bin
                tt = st + ptime / 1e9
                lo, hi = tt.min(), tt.max()
                if hi - lo < 1e-4:
                    p_lid, R_lid = track.at(st)
                    world = R_lid.apply(pts) + p_lid
                else:
                    edges = np.linspace(lo, hi, a.tbins + 1)
                    centres = np.clip(0.5 * (edges[:-1] + edges[1:]), pt0, pt1)
                    rots = track.slerp(centres)
                    px = np.interp(centres, track.t, track.xyz[:, 0])
                    py = np.interp(centres, track.t, track.xyz[:, 1])
                    pz = np.interp(centres, track.t, track.xyz[:, 2])
                    bi = np.clip(np.searchsorted(edges, tt, 'right') - 1, 0, a.tbins - 1)
                    world = np.empty_like(pts)
                    for b in np.unique(bi):
                        s = bi == b
                        world[s] = rots[b].apply(pts[s]) + np.array([px[b], py[b], pz[b]])

            acc_xyz.append(world.astype(np.float32))
            acc_rgb.append(col.astype(np.uint8))
            npair += 1
            if npair % 100 == 0:
                print('    %4d pairs  %9d pts  %.0f s' % (
                    npair, sum(len(x) for x in acc_xyz), time.time() - t_start), flush=True)

    xyz = np.concatenate(acc_xyz); rgb = np.concatenate(acc_rgb)
    print('  %d raw coloured points from %d pairs%s' % (
        len(xyz), npair, '' if not a.no_deskew else '  (NO deskew)'), flush=True)

    key = np.floor(xyz / a.voxel).astype(np.int64); key -= key.min(0)
    mx = key.max(0) + 1
    lin = key[:, 0] * (mx[1] * mx[2]) + key[:, 1] * mx[2] + key[:, 2]
    o = np.argsort(lin, kind='stable')
    lin_s, xyz_s, rgb_s = lin[o], xyz[o], rgb[o].astype(np.float64)
    bnd = np.r_[0, np.flatnonzero(np.diff(lin_s)) + 1, len(lin_s)]
    cnt = np.diff(bnd)
    sx = np.add.reduceat(xyz_s, bnd[:-1], axis=0) / cnt[:, None]
    sc = np.add.reduceat(rgb_s, bnd[:-1], axis=0) / cnt[:, None]
    write_pcd_rgb(a.out, sx, np.clip(sc, 0, 255).astype(np.uint8))
    print('  %d voxels at %.0f cm -> %s  (%.1f min)' % (
        len(sx), a.voxel * 100, a.out, (time.time() - t_start) / 60), flush=True)


if __name__ == '__main__':
    main()
