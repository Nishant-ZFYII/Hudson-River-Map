#!/usr/bin/env python3
"""Extract simultaneous (organised Ouster scan, RGB image) pairs.

Keeps the full 128x1024 structure plus the range / reflectivity / ambient
channels. The ambient channel is the sensor's passive near-infrared image and
looks photographic, so it correlates with camera luma far better than
reflectivity -- that is what makes a target-free solve viable here. The
organised grid also gives depth discontinuities computed in sensor space, which
are independent of the extrinsic being searched for.
"""
import argparse, json, os, sys
import numpy as np
import cv2
sys.path.insert(0, '/home/asas_labs/hudson/present')
from extract_pairs import decode_pointcloud2, decode_image


def organised(pc):
    ps, h, w = pc['point_step'], pc['h'], pc['w']
    raw = pc['data'][:h * w * ps].reshape(h * w, ps)
    def fld(off, t):
        sz = np.dtype(t).itemsize
        return raw[:, off:off + sz].copy().view(t).reshape(h, w)
    return dict(
        x=fld(0, np.float32), y=fld(4, np.float32), z=fld(8, np.float32),
        reflect=fld(24, np.uint16).astype(np.float32),
        ambient=fld(28, np.uint16).astype(np.float32),
        rng=fld(32, np.uint32).astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bag', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=24)
    ap.add_argument('--max_pair_dt', type=float, default=0.03)
    a = ap.parse_args()

    from mcap.reader import make_reader
    os.makedirs(a.out, exist_ok=True)
    want = ['/ouster/points', '/camera/color/image_raw']
    scans, imgs = [], []
    with open(a.bag, 'rb') as f:
        reader = make_reader(f)
        summary = reader.get_summary()
        starts = [ci.message_start_time for ci in summary.chunk_indexes]
        ends = [ci.message_end_time for ci in summary.chunk_indexes]
        tb0, tb1 = min(starts), max(ends)
        margin = int(0.03 * (tb1 - tb0))
        centres = np.linspace(tb0 + margin, tb1 - margin, a.n).astype(np.int64)
        for c in centres:
            gs = gi = 0
            for sch, chan, msg in reader.iter_messages(
                    topics=want, start_time=int(c - 0.6e9), end_time=int(c + 0.6e9)):
                if chan.topic == '/ouster/points' and gs < 2:
                    scans.append((msg.log_time / 1e9, msg.data)); gs += 1
                elif chan.topic == '/camera/color/image_raw' and gi < 14:
                    imgs.append((msg.log_time / 1e9, msg.data)); gi += 1
                if gs >= 2 and gi >= 14:
                    break
    print('  %d scans, %d images over %.0f s' % (len(scans), len(imgs), (tb1 - tb0) / 1e9), flush=True)

    it = np.array([t for t, _ in imgs])
    meta, used, k = [], set(), 0
    for st, sdata in scans:
        j = int(np.argmin(np.abs(it - st)))
        if j in used or abs(it[j] - st) > a.max_pair_dt:
            continue
        used.add(j)
        pc = decode_pointcloud2(sdata)
        o = organised(pc)
        im = decode_image(imgs[j][1])
        arr = im['img']
        if arr.shape[2] == 3 and im['enc'].lower().startswith('rgb'):
            arr = arr[:, :, ::-1]
        cv2.imwrite(os.path.join(a.out, '%03d.png' % k), arr)
        np.savez_compressed(os.path.join(a.out, '%03d.npz' % k), **o)
        meta.append(dict(i=k, scan_stamp=st, img_stamp=imgs[j][0],
                         pair_dt=abs(it[j] - st), h=pc['h'], w=pc['w'],
                         lidar_frame=pc['frame'], cam_frame=im['frame']))
        k += 1
        if k >= a.n:
            break
    json.dump(meta, open(os.path.join(a.out, 'pairs.json'), 'w'), indent=2)
    print('  wrote %d organised pairs to %s' % (len(meta), a.out), flush=True)


if __name__ == '__main__':
    main()
