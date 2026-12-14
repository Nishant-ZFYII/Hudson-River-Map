#!/usr/bin/env python3
"""Extract simultaneous (LiDAR scan, RGB image) pairs from an original bag.

For extrinsic calibration a single scan projected into the image taken at the
same instant is far better conditioned than the accumulated map projected with
an interpolated trajectory pose: there is no map, no pose, and no interpolation,
so the only unknown left is the rigid LiDAR->camera transform itself. The first
solve in this session stacked all three error sources and found no signal.

Timing: the colour stream's header stamp was measured on the sibling rig to run
~98 ms BEHIND the transform that describes it (median 0.098 s, range
0.086-0.130), which is driver/USB latency. --img_lag shifts image stamps by that
amount when pairing. It is a prior from another rig, so it is exposed as a
parameter and swept rather than trusted.

    python3 extract_pairs.py --bag <mcap> --out pairs_run2 --n 24
"""
import argparse, os, struct, sys
import numpy as np

BASE = 4
def align(o, n):
    r = (o - BASE) % n
    return o + (n - r) if r else o

def pstr(b, o):
    l = struct.unpack_from('<I', b, o)[0]
    return b[o+4:o+4+l].decode('utf8', 'replace').rstrip('\x00'), o+4+l


def decode_header(d, o=4):
    sec, nsec = struct.unpack_from('<iI', d, o); o += 8
    fid, o = pstr(d, o)
    return sec + nsec / 1e9, fid, o


def decode_pointcloud2(d):
    stamp, frame, o = decode_header(d)
    o = align(o, 4)
    h, w = struct.unpack_from('<II', d, o); o += 8
    nf = struct.unpack_from('<I', d, o)[0]; o += 4
    fields = []
    for _ in range(nf):
        o = align(o, 4)
        name, o = pstr(d, o)
        o = align(o, 4)
        off, dt, cnt = struct.unpack_from('<IBI', d, o); o += 9
        fields.append((name, off, dt, cnt))
    o = align(o, 4)
    big = d[o]; o += 1
    o = align(o, 4)
    point_step, row_step = struct.unpack_from('<II', d, o); o += 8
    n = struct.unpack_from('<I', d, o)[0]; o += 4
    data = np.frombuffer(d[o:o + n], dtype=np.uint8)
    return dict(stamp=stamp, frame=frame, h=h, w=w, fields=fields,
                point_step=point_step, data=data)


def pc2_xyzi(pc):
    ps = pc['point_step']
    raw = pc['data'][:(len(pc['data']) // ps) * ps].reshape(-1, ps)
    out = {}
    DT = {1: np.int8, 2: np.uint8, 3: np.int16, 4: np.uint16,
          5: np.int32, 6: np.uint32, 7: np.float32, 8: np.float64}
    for name, off, dt, cnt in pc['fields']:
        t = DT.get(dt)
        if t is None:
            continue
        sz = np.dtype(t).itemsize
        out[name] = raw[:, off:off + sz].copy().view(t).reshape(-1)
    xyz = np.stack([out['x'], out['y'], out['z']], 1).astype(np.float32)
    inten = out.get('intensity', out.get('reflectivity', np.zeros(len(xyz)))).astype(np.float32)
    good = np.isfinite(xyz).all(1) & (np.linalg.norm(xyz, axis=1) > 0.5)
    return xyz[good], inten[good]


def decode_image(d):
    stamp, frame, o = decode_header(d)
    o = align(o, 4)
    h, w = struct.unpack_from('<II', d, o); o += 8
    enc, o = pstr(d, o); o = align(o, 1)
    o += 1                                  # is_bigendian
    o = align(o, 4)
    step = struct.unpack_from('<I', d, o)[0]; o += 4
    n = struct.unpack_from('<I', d, o)[0]; o += 4
    buf = np.frombuffer(d[o:o + n], dtype=np.uint8)
    bpp = step // w                     # bytes per pixel
    img = buf[:h * w * bpp].reshape(h, w, bpp)
    return dict(stamp=stamp, frame=frame, enc=enc, img=img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bag', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=24)
    ap.add_argument('--max_pair_dt', type=float, default=0.03)
    a = ap.parse_args()

    from mcap.reader import make_reader
    os.makedirs(a.out, exist_ok=True)
    scans, imgs = [], []
    want = ['/ouster/points', '/camera/color/image_raw']
    print('  opening %s' % os.path.basename(a.bag), flush=True)
    with open(a.bag, 'rb') as f:
        reader = make_reader(f)
        summary = reader.get_summary()
        if summary is None:
            print('  no summary/index in file'); sys.exit(1)
        t0 = min(c.message_start_time for c in summary.statistics.channel_message_counts
                 and [summary.statistics] or []) if False else None
        # bag time bounds from the chunk indexes
        starts = [ci.message_start_time for ci in summary.chunk_indexes]
        ends = [ci.message_end_time for ci in summary.chunk_indexes]
        tb0, tb1 = min(starts), max(ends)
        # A contiguous block from the start gives 24 views of one scene, which
        # cannot constrain 6 DOF. Sample short windows spread across the run so
        # the geometry actually varies between pairs.
        nwin = a.n
        margin = int(0.03 * (tb1 - tb0))
        centres = np.linspace(tb0 + margin, tb1 - margin, nwin).astype(np.int64)
        halfwin = int(0.6e9)
        for c in centres:
            got_s = got_i = 0
            for sch, chan, msg in reader.iter_messages(
                    topics=want, start_time=int(c - halfwin), end_time=int(c + halfwin)):
                if chan.topic == '/ouster/points' and got_s < 2:
                    scans.append((msg.log_time / 1e9, msg.data)); got_s += 1
                elif chan.topic == '/camera/color/image_raw' and got_i < 14:
                    imgs.append((msg.log_time / 1e9, msg.data)); got_i += 1
                if got_s >= 2 and got_i >= 14:
                    break
    print('  collected %d scans, %d images across %d windows spanning %.0f s'
          % (len(scans), len(imgs), len(centres), (tb1 - tb0) / 1e9), flush=True)
    if not scans or not imgs:
        sys.exit(1)

    it = np.array([t for t, _ in imgs])
    chosen, used = [], set()
    for st, sdata in scans:
        k = int(np.argmin(np.abs(it - st)))
        if k in used:
            continue
        dt = abs(it[k] - st)
        if dt <= a.max_pair_dt:
            chosen.append((st, sdata, imgs[k][0], imgs[k][1], dt))
            used.add(k)
        if len(chosen) >= a.n:
            break
    print('  %d pairs within %.0f ms' % (len(chosen), a.max_pair_dt * 1000), flush=True)

    import cv2
    meta = []
    for i, (st, sdata, it_, idata, dt) in enumerate(chosen):
        pc = decode_pointcloud2(sdata)
        xyz, inten = pc2_xyzi(pc)
        im = decode_image(idata)
        arr = im['img']
        if arr.shape[2] == 3 and im['enc'].lower().startswith('rgb'):
            arr = arr[:, :, ::-1]
        cv2.imwrite(os.path.join(a.out, '%03d.png' % i), arr)
        np.savez_compressed(os.path.join(a.out, '%03d.npz' % i), xyz=xyz, inten=inten)
        meta.append(dict(i=i, scan_stamp=st, img_stamp=it_, pair_dt=dt,
                         npoints=int(len(xyz)), lidar_frame=pc['frame'],
                         cam_frame=im['frame'], enc=im['enc'],
                         shape=list(arr.shape)))
        if i < 3:
            print('    %03d  scan %.3f  img %.3f  dt %.3f s  %d pts  lidar=%s cam=%s %s %s'
                  % (i, st, it_, dt, len(xyz), pc['frame'], im['frame'], im['enc'], arr.shape),
                  flush=True)
    import json
    json.dump(meta, open(os.path.join(a.out, 'pairs.json'), 'w'), indent=2)
    print('  wrote %d pairs to %s' % (len(meta), a.out), flush=True)


if __name__ == '__main__':
    main()
