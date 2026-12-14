#!/usr/bin/env python3
"""Colourise a segment, keeping the per-voxel observation count.

A static surface is struck by many scans over a pass; a pedestrian occupies a
given voxel only briefly and then moves on, so its ghost accumulates few hits.
The count is therefore a direct, physically-motivated discriminator between
world and transient -- no learned detector needed.
Writes an .npz with xyz, rgb and n so the threshold can be explored after.
"""
import argparse, sys, time
import numpy as np
import cv2
sys.path.insert(0, '/home/asas_labs/hudson/present')
import calib_io as C
from extract_pairs import decode_pointcloud2, decode_image
from colourise2 import scan_arrays
from colourise_full import VoxelAcc
import json

ap = argparse.ArgumentParser()
ap.add_argument('--bag', required=True)
ap.add_argument('--run', default='run2')
ap.add_argument('--t0', type=float, default=60.0)
ap.add_argument('--dur', type=float, default=180.0)
ap.add_argument('--max_range', type=float, default=25.0)
ap.add_argument('--voxel', type=float, default=0.03)
ap.add_argument('--out', required=True)
a = ap.parse_args()

cal = json.load(open('/home/asas_labs/hudson/present/extrinsic_solved.json'))
R = np.array(cal['R_cam_lidar']); t_c = np.array(cal['t_cam_in_lidar_m'])
track = C.PoseTrack('/home/asas_labs/hudson/liosam/%s_gps/transformations.pcd' % a.run)
pt0, pt1 = track.span()
acc = VoxelAcc(a.voxel)

from mcap.reader import make_reader
t0 = time.time(); npair = 0
with open(a.bag, 'rb') as f:
    reader = make_reader(f)
    tb0 = min(ci.message_start_time for ci in reader.get_summary().chunk_indexes)
    s_ns = int(tb0 + a.t0 * 1e9); e_ns = int(s_ns + a.dur * 1e9)
    imgs = []
    for sch, chan, msg in reader.iter_messages(
            topics=['/ouster/points', '/camera/color/image_raw'],
            start_time=s_ns, end_time=e_ns):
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
        p_c = (xyz - t_c) @ R.T
        u, v, z, m = C.project(p_c)
        if m.sum() < 100: continue
        col = bgr[v[m].astype(np.int32), u[m].astype(np.int32)][:, ::-1]
        pts, ptime = xyz[m], tns[m]
        tt = st + ptime / 1e9
        lo, hi = tt.min(), tt.max()
        edges = np.linspace(lo, hi, 65)
        ctr = np.clip(0.5 * (edges[:-1] + edges[1:]), pt0, pt1)
        rots = track.slerp(ctr)
        px = np.interp(ctr, track.t, track.xyz[:, 0])
        py = np.interp(ctr, track.t, track.xyz[:, 1])
        pz = np.interp(ctr, track.t, track.xyz[:, 2])
        bi = np.clip(np.searchsorted(edges, tt, 'right') - 1, 0, 63)
        world = np.empty_like(pts)
        for b in np.unique(bi):
            s = bi == b
            world[s] = rots[b].apply(pts[s]) + np.array([px[b], py[b], pz[b]])
        # Count SCANS, not points. Several adjacent beams from one sweep can
        # land in the same voxel; without this dedup a single-scan hit looks as
        # persistent as a surface seen on many passes, which is exactly the
        # distinction the filter depends on.
        kk = np.floor(world / a.voxel).astype(np.int64)
        lin = ((kk[:,0] + (1<<20)) << 42) | ((kk[:,1] + (1<<20)) << 21) | (kk[:,2] + (1<<20))
        _, first = np.unique(lin, return_index=True)
        acc.add(world[first].astype(np.float32), col[first].astype(np.uint8))
        npair += 1

acc.flush()
xyz = acc.sx / acc.n[:, None]
rgb = np.clip(acc.sc / acc.n[:, None], 0, 255).astype(np.uint8)
np.savez_compressed(a.out, xyz=xyz.astype(np.float32), rgb=rgb, n=acc.n.astype(np.int32))
print('  %d pairs -> %d voxels, counts written to %s (%.1f min)'
      % (npair, len(xyz), a.out, (time.time() - t0) / 60), flush=True)
print('  observation count per voxel: median %d  p10 %d  p90 %d  max %d'
      % (np.median(acc.n), np.percentile(acc.n, 10), np.percentile(acc.n, 90), acc.n.max()))
