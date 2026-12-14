#!/usr/bin/env python3
"""Segment map with semantic masking + TIME-SPAN persistence.

Two changes from the earlier attempt, both from Dimos#4779's reply:

1. Semantic masks, applied PER SCAN before accumulating. Mask R-CNN instance
   masks for person/bicycle/dog/etc, dilated 15 px to cover calibration error
   and the scan/frame offset. Every point in this map has a known source pixel,
   so this is exact rather than statistical.

2. Persistence by TIME SPAN, not hit count. A raw count fails on 10 Hz data:
   a walker at 1.4 m/s covers only 14 cm per sweep and can hit the same 10 cm
   voxel 2-3 times, so ">= 3 scans" keeps them. But static structure is
   observed for TENS OF SECONDS as the cart approaches and passes, while a
   pedestrian's voxel is occupied for a fraction of a second. Requiring
   last_hit - first_hit >= span_s separates them on that basis instead.
"""
import argparse, json, os, sys, time
import numpy as np
import cv2, torch
sys.path.insert(0, '/home/asas_labs/hudson/present')
import calib_io as C
from extract_pairs import decode_pointcloud2, decode_image
from colourise2 import write_pcd_rgb, scan_arrays
from colourise_full import VoxelAcc

OFF = 1 << 20
def lin_of(xyz, v):
    k = np.floor(xyz / v).astype(np.int64)
    return ((k[:, 0] + OFF) << 42) | ((k[:, 1] + OFF) << 21) | (k[:, 2] + OFF)


class SpanTracker:
    """First and last observation time per coarse voxel."""
    def __init__(self, v):
        self.v = v; self.k = np.zeros(0, np.int64)
        self.t0 = np.zeros(0); self.t1 = np.zeros(0)
        self.pk = []; self.pt = []; self.n = 0
    def add_scan(self, xyz, t):
        u = np.unique(lin_of(xyz, self.v))
        self.pk.append(u); self.pt.append(np.full(len(u), t)); self.n += len(u)
        if self.n > 8_000_000: self.flush()
    def flush(self):
        if not self.pk: return
        k = np.concatenate([self.k] + self.pk)
        a = np.concatenate([self.t0] + self.pt)
        b = np.concatenate([self.t1] + self.pt)
        self.pk = []; self.pt = []; self.n = 0
        o = np.argsort(k, kind='stable'); k, a, b = k[o], a[o], b[o]
        br = np.r_[0, np.flatnonzero(np.diff(k)) + 1, len(k)]
        self.k = k[br[:-1]]
        self.t0 = np.minimum.reduceat(a, br[:-1])
        self.t1 = np.maximum.reduceat(b, br[:-1])
    def span_of(self, xyz):
        self.flush()
        f = lin_of(xyz, self.v)
        pos = np.clip(np.searchsorted(self.k, f), 0, max(len(self.k) - 1, 0))
        hit = self.k[pos] == f
        return np.where(hit, self.t1[pos] - self.t0[pos], -1.0)


ap = argparse.ArgumentParser()
ap.add_argument('--bag', required=True)
ap.add_argument('--run', default='run2')
ap.add_argument('--t0', type=float, default=60.0)
ap.add_argument('--dur', type=float, default=180.0)
ap.add_argument('--max_range', type=float, default=25.0)
ap.add_argument('--min_range', type=float, default=1.0)
ap.add_argument('--voxel', type=float, default=0.03)
ap.add_argument('--span_voxel', type=float, default=0.10)
ap.add_argument('--span_s', type=float, default=2.0)
ap.add_argument('--no_semantic', action='store_true')
ap.add_argument('--out', required=True)
a = ap.parse_args()

cal = json.load(open('/home/asas_labs/hudson/present/extrinsic_solved.json'))
R = np.array(cal['R_cam_lidar']); t_c = np.array(cal['t_cam_in_lidar_m'])
track = C.PoseTrack('/home/asas_labs/hudson/liosam/%s_gps/transformations.pcd' % a.run)
pt0, pt1 = track.span()

model = CATS = DYN = None
if not a.no_semantic:
    from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights
    w = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = maskrcnn_resnet50_fpn_v2(weights=w).eval().cuda()
    CATS = w.meta['categories']
    DYN = {CATS.index(n) for n in ('person','bicycle','dog','motorcycle','skateboard',
                                   'backpack','handbag','umbrella','suitcase','car')}

acc = VoxelAcc(a.voxel); span = SpanTracker(a.span_voxel)
from mcap.reader import make_reader
t_start = time.time(); npair = 0; ndrop = 0; ntot = 0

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
        if abs(imgs[k][0] - st) > 0.08 or not (pt0 <= st <= pt1): continue
        im = imgs[k][1]; arr = im['img']
        bgr = arr[:, :, ::-1] if im['enc'].lower().startswith('rgb') else arr

        xyz, tns, rng = scan_arrays(pc)
        d = np.linalg.norm(xyz, axis=1)
        ok = (rng > 0) & np.isfinite(xyz).all(1) & (d < a.max_range) & (d > a.min_range)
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

        p_c = (xyz - t_c) @ R.T
        u, v, z, m = C.project(p_c)
        if m.sum() < 100: continue
        uu, vv = u[m].astype(np.int32), v[m].astype(np.int32)

        drop = np.zeros(m.sum(), bool)
        if model is not None:
            x = torch.from_numpy(bgr[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255).cuda()
            with torch.no_grad(): out = model([x])[0]
            sc = out['scores'].cpu().numpy(); lb = out['labels'].cpu().numpy()
            sel = (sc > 0.5) & np.isin(lb, list(DYN))
            if sel.any():
                mk = (out['masks'][:, 0].cpu().numpy()[sel] > 0.5).any(0)
                mk = cv2.dilate(mk.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
                drop = mk[vv, uu]
        ntot += len(drop); ndrop += int(drop.sum())

        keep = ~drop
        # vote with the FULL scan minus the masked points (360 deg coverage)
        span.add_scan(world, st)
        acc.add(world[m][keep].astype(np.float32),
                bgr[vv[keep], uu[keep]][:, ::-1].astype(np.uint8))
        npair += 1

xyz, rgb = acc.result()
sp = span.span_of(xyz)
keep = sp >= a.span_s
print('  %d pairs; semantic dropped %d of %d projected points (%.2f%%)'
      % (npair, ndrop, ntot, 100 * ndrop / max(ntot, 1)))
print('  time-span >= %.1f s: %d -> %d voxels (%.1f%% kept)'
      % (a.span_s, len(xyz), keep.sum(), 100 * keep.mean()))
np.savez_compressed(a.out, xyz=xyz[keep].astype(np.float32), rgb=rgb[keep],
                    xyz_all=xyz.astype(np.float32), rgb_all=rgb, span=sp.astype(np.float32))
print('  wrote %s (%.1f min)' % (a.out, (time.time() - t_start) / 60))
