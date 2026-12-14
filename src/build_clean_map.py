#!/usr/bin/env python3
"""Build the full true-colour HRP map with dynamic objects removed.

Colour comes from the camera pixel that saw each LiDAR point, via the
extrinsic solved in extrinsic_solved.json. Moving things (people, bicycles,
dogs -- including the robodog -- boats, cars) are removed with Mask R-CNN
instance masks applied PER SCAN before accumulation, which is exact here
because every point in this map has a known source pixel.

Usage:
    cd ~/hudson/present
    ./splatenv/bin/python build_clean_map.py --run run2

Everything after the scan pass (LAS, Potree octree, install into the viewer)
runs automatically. Safe to Ctrl-C; nothing is overwritten until it finishes.
"""
import argparse, json, os, shutil, subprocess, sys, time
import numpy as np
import cv2, torch
sys.path.insert(0, '/home/asas_labs/hudson/present')
import calib_io as C
from extract_pairs import decode_pointcloud2, decode_image
from colourise2 import write_pcd_rgb, scan_arrays
from colourise_full import VoxelAcc
from voxel_best import BestVoteAcc

HERE = '/home/asas_labs/hudson/present'
BAGS = '/media/asas_labs/One Touch/bags/Hudson Piers Data Collection/08152026'
BAG = {'run1': f'{BAGS}/lot_run_1_20260814_075753/lot_run_1_20260814_075753_0.mcap',
       'run2': f'{BAGS}/lot_run_2_20260814_113703/lot_run_2_20260814_113703_0.mcap'}


def hms(s):
    s = int(max(s, 0))
    return f'{s//3600:d}h{(s%3600)//60:02d}m{s%60:02d}s' if s >= 3600 else f'{s//60:d}m{s%60:02d}s'


def bar(frac, w=34):
    n = int(w * min(max(frac, 0), 1))
    return '[' + '#' * n + '.' * (w - n) + ']'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='run2', choices=['run1', 'run2'])
    ap.add_argument('--max_range', type=float, default=25.0)
    ap.add_argument('--min_range', type=float, default=1.0)
    ap.add_argument('--voxel', type=float, default=0.015)
    ap.add_argument('--conf', type=float, default=0.5)
    ap.add_argument('--dilate', type=int, default=15)
    ap.add_argument('--no_semantic', action='store_true')
    ap.add_argument('--intensity', action='store_true',
                    help='also build a reflectivity-shaded cloud (off by default)')
    ap.add_argument('--y0', type=float, default=None,
                    help='only rebuild where the robot was between y0 and y1 '
                         '(metres along the esplanade; run2 spans -1076 .. +17). '
                         'Turns an hour into minutes for iterating.')
    ap.add_argument('--y1', type=float, default=None)
    ap.add_argument('--t0', type=float, default=None,
                    help='seconds from the start of the run; with --t1 restricts '
                         'to one pass, which tests whether blur comes from pose '
                         'drift between passes rather than from calibration')
    ap.add_argument('--t1', type=float, default=None)
    ap.add_argument('--colour', choices=['mean', 'best'], default='mean',
                    help="'best' keeps the single nearest/most-axial view of each "
                         "voxel instead of averaging every view. Averaging blurs "
                         "because passes differ in exposure, sun and registration.")
    ap.add_argument('--min_votes', type=int, default=0,
                    help='require this many DISTINCT sensor positions (0.5 m bins) '
                         'to have seen a voxel. 3 removes convoy/parked objects such '
                         'as the robodog. 0 disables. Counting scans does NOT work: '
                         'a parked sensor yields many scans from one viewpoint.')
    ap.add_argument('--pos_bin', type=float, default=0.5)
    ap.add_argument('--vote_voxel', type=float, default=0.10,
                    help='grid the votes are counted on; must be coarser '
                         'than --voxel or real surfaces get voted out')
    ap.add_argument('--tag', default='clean')
    ap.add_argument('--no_octree', action='store_true',
                    help='stop after the PCD -- skip LAS and Potree')
    a = ap.parse_args()

    t_start = time.time()
    out_pcd = f'{HERE}/hudson_{a.run}_{a.tag}.pcd'
    out_las = f'{HERE}/hudson_{a.run}_{a.tag}.las'
    out_oct = f'{HERE}/potree_{a.run}_{a.tag}'

    cal = json.load(open(f'{HERE}/extrinsic_solved.json'))
    R = np.array(cal['R_cam_lidar']); t_c = np.array(cal['t_cam_in_lidar_m'])
    track = C.PoseTrack(f'/home/asas_labs/hudson/liosam/{a.run}_gps/transformations.pcd')
    pt0, pt1 = track.span()
    ivals = None            # list of (t_start, t_end) the robot spends in the window
    ywin = None
    if a.y0 is not None or a.y1 is not None:
        y0 = a.y0 if a.y0 is not None else -1e9
        y1 = a.y1 if a.y1 is not None else 1e9
        if y0 > y1: y0, y1 = y1, y0
        ywin = (y0, y1)
        sel = (track.xyz[:, 1] >= y0) & (track.xyz[:, 1] <= y1)
        if not sel.any():
            sys.exit(f'no pose between y={y0} and y={y1}; run2 spans '
                     f'{track.xyz[:,1].min():.0f} .. {track.xyz[:,1].max():.0f}')
        # The robot can enter the window more than once. Taking min..max would
        # swallow the whole excursion in between, which is most of the run.
        idx = np.flatnonzero(sel)
        cuts = np.flatnonzero(np.diff(idx) > 1)
        groups = np.split(idx, cuts + 1)
        ivals = []
        for g in groups:
            lo, hi = track.t[g[0]] - 3.0, track.t[g[-1]] + 3.0
            if ivals and lo - ivals[-1][1] < 10.0:      # merge near-adjacent visits
                ivals[-1] = (ivals[-1][0], hi)
            else:
                ivals.append((lo, hi))
        tot = sum(b - aa for aa, b in ivals)
        full = track.t[-1] - track.t[0]
        print(f'  window y {y0:.0f}..{y1:.0f}  ->  {len(ivals)} visit(s), {tot:.0f}s '
              f'({100*tot/full:.1f}% of the run)', flush=True)
        pt0, pt1 = max(pt0, min(i[0] for i in ivals)), min(pt1, max(i[1] for i in ivals))
    if a.t0 is not None or a.t1 is not None:
        base = track.t[0]
        lo = base + (a.t0 if a.t0 is not None else 0.0)
        hi = base + (a.t1 if a.t1 is not None else (track.t[-1] - base))
        ivals = [(lo, hi)] if ivals is None else [
            (max(l, lo), min(h, hi)) for l, h in ivals if min(h, hi) > max(l, lo)]
        if not ivals: sys.exit('--t0/--t1 leaves nothing inside the y window')
        pt0, pt1 = max(pt0, lo), min(pt1, hi)
        print(f'  time slice  t {a.t0} .. {a.t1} s  ->  '
              f'{sum(h-l for l,h in ivals):.0f}s kept', flush=True)

    model = DYN = None
    if not a.no_semantic:
        from torchvision.models.detection import (maskrcnn_resnet50_fpn_v2,
                                                  MaskRCNN_ResNet50_FPN_V2_Weights)
        w = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        model = maskrcnn_resnet50_fpn_v2(weights=w).eval().cuda()
        CATS = w.meta['categories']
        # things that move. 'dog' covers the robodog (detected at 0.88-0.94).
        # the other quadrupeds are a safety net for it being mislabelled;
        # 'boat' because the river traffic is dynamic too.
        names = ('person', 'bicycle', 'motorcycle', 'car', 'bus', 'truck', 'boat',
                 'dog', 'cat', 'horse', 'sheep', 'cow', 'bear',
                 'backpack', 'handbag', 'suitcase', 'umbrella', 'skateboard')
        DYN = {CATS.index(n) for n in names if n in CATS}
        print(f'  dynamic classes: {len(DYN)} ({", ".join(names)})', flush=True)
        print(f'  GPU: {torch.cuda.get_device_name(0)}', flush=True)

    use_new = (a.colour == 'best') or (a.min_votes > 1)
    if use_new:
        acc = BestVoteAcc(a.voxel, min_votes=a.min_votes, vote_voxel=a.vote_voxel)
    else:
        acc = VoxelAcc(a.voxel)
    _vb = (' (distinct sensor positions, %.2f m bins)' % a.pos_bin) if a.min_votes > 1 else ''
    print(f'  colour = {a.colour};  min_votes = {a.min_votes}{_vb}', flush=True)
    acc_i = VoxelAcc(a.voxel) if a.intensity else None   # reflectivity cloud, opt-in.
    # Intensity needs no calibration -- it comes from the same beam as the
    # range -- so it carries none of the colour map's extrinsic residual or
    # exposure variation. Both are produced from one read of the bag.
    from mcap.reader import make_reader
    npair = ndrop = ntot = 0
    print(f'  reading {os.path.basename(BAG[a.run])}', flush=True)

    with open(BAG[a.run], 'rb') as f:
        reader = make_reader(f)
        ci = reader.get_summary().chunk_indexes
        tb0 = min(c.message_start_time for c in ci); tb1 = max(c.message_end_time for c in ci)
        span_ns = max(tb1 - tb0, 1)
        imgs = []; last_print = 0.0
        if ivals is not None:
            tb0 = int(min(i[0] for i in ivals) * 1e9)
            tb1 = int(max(i[1] for i in ivals) * 1e9)
            span_ns = max(tb1 - tb0, 1)
            windows = [dict(start_time=int(lo * 1e9), end_time=int(hi * 1e9))
                       for lo, hi in ivals]
        else:
            windows = [{}]
        TOPICS = ['/ouster/points', '/camera/color/image_raw']
        stream = (m for kw in windows
                  for m in reader.iter_messages(topics=TOPICS, **kw))
        for sch, chan, msg in stream:
            if chan.topic == '/camera/color/image_raw':
                im = decode_image(msg.data); imgs.append((im['stamp'], im))
                if len(imgs) > 24: imgs.pop(0)
                continue
            now = time.time()
            if now - last_print > 1.0:
                frac = (msg.log_time - tb0) / span_ns
                el = now - t_start
                eta = el / frac - el if frac > 1e-3 else 0
                sys.stdout.write(f'\r  {bar(frac)} {100*frac:5.1f}%  {npair:6d} pairs  '
                                 f'elapsed {hms(el)}  ETA {hms(eta)}   ')
                sys.stdout.flush(); last_print = now
            if not imgs: continue
            if ywin is not None:
                # cheap gate on log_time: skip the decode and the segmentation
                # entirely for scans taken outside the window.
                yr = np.interp(msg.log_time / 1e9, track.t, track.xyz[:, 1])
                if not (ywin[0] - 30.0 <= yr <= ywin[1] + 30.0):
                    continue
            pc = decode_pointcloud2(msg.data); st = pc['stamp']
            k = int(np.argmin([abs(s - st) for s, _ in imgs]))
            if abs(imgs[k][0] - st) > 0.08 or not (pt0 <= st <= pt1): continue
            im = imgs[k][1]; arr = im['img']
            bgr = arr[:, :, ::-1] if im['enc'].lower().startswith('rgb') else arr

            xyz, tns, rng = scan_arrays(pc)
            ps_ = pc['point_step']
            raw_ = pc['data'][:pc['h']*pc['w']*ps_].reshape(-1, ps_)
            refl = raw_[:, 24:26].copy().view(np.uint16).ravel().astype(np.float32)
            d = np.linalg.norm(xyz, axis=1)
            ok = (rng > 0) & np.isfinite(xyz).all(1) & (d < a.max_range) & (d > a.min_range)
            xyz, tns, refl = xyz[ok], tns[ok], refl[ok]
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

            drop = np.zeros(int(m.sum()), bool)
            if model is not None:
                x = torch.from_numpy(bgr[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255).cuda()
                with torch.no_grad(): o = model([x])[0]
                sel = (o['scores'] > a.conf).cpu().numpy() & np.isin(o['labels'].cpu().numpy(), list(DYN))
                if sel.any():
                    mk = (o['masks'][:, 0].cpu().numpy()[sel] > 0.5).any(0)
                    mk = cv2.dilate(mk.astype(np.uint8), np.ones((a.dilate, a.dilate), np.uint8)).astype(bool)
                    drop = mk[vv, uu]
            ntot += len(drop); ndrop += int(drop.sum())
            keep = ~drop
            wk = world[m][keep].astype(np.float32)
            ck = bgr[vv[keep], uu[keep]][:, ::-1].astype(np.uint8)
            if use_new:
                # view quality: near beats far, and near the optical axis beats
                # the frame edge (more distortion, more extrinsic residual there).
                dk = np.linalg.norm(xyz[m][keep], axis=1).astype(np.float32)
                rpx = np.hypot(uu[keep] - C.CX, vv[keep] - C.CY).astype(np.float32)
                score = -(dk + 0.002 * rpx)
                # one bin id per scan, from where the sensor actually was
                sxp, syp = float(np.mean(px)), float(np.mean(py))
                pb = (int(np.floor(sxp / a.pos_bin)) * 100003
                      + int(np.floor(syp / a.pos_bin)))
                acc.add(wk, ck, score, pb)
            else:
                acc.add(wk, ck)
            if acc_i is not None:
                # reflectivity for the whole kept scan, not just the camera's view
                rk = refl[m][keep]
                # reflectivity is heavily skewed (median 11, p99 143, max 255).
                # A fixed divisor clips the bright half to one colour; a log
                # stretch spreads the mid-tones where the detail actually is.
                rr = np.clip(np.log1p(rk) / np.log1p(160.0), 0, 1)
                from matplotlib import cm as _cm
                acc_i.add(world[m][keep].astype(np.float32),
                          (_cm.turbo(rr)[:, :3] * 255).astype(np.uint8))
            npair += 1

    sys.stdout.write('\r' + ' ' * 100 + '\r')
    xyz, rgb = acc.result()
    if acc_i is not None:
        xyz_i, rgb_i = acc_i.result()
    print(f'  scan pass done in {hms(time.time()-t_start)}', flush=True)
    print(f'  {npair} pairs; dynamic masks dropped {ndrop:,} of {ntot:,} '
          f'projected points ({100*ndrop/max(ntot,1):.2f}%)', flush=True)
    if getattr(acc, 'dropped_by_votes', 0):
        print(f'  vote filter removed {acc.dropped_by_votes:,} voxels seen from '
              f'fewer than {a.min_votes} distinct sensor positions', flush=True)
    print(f'  {len(xyz):,} voxels at {a.voxel*100:.1f} cm', flush=True)

    write_pcd_rgb(out_pcd, xyz, rgb)
    if acc_i is not None:
        write_pcd_rgb(out_pcd.replace('.pcd', '_intensity.pcd'), xyz_i, rgb_i)
    print(f'  wrote {out_pcd} ({os.path.getsize(out_pcd)/1e6:.0f} MB)', flush=True)

    if a.no_octree:
        print(f'\n  TOTAL {hms(time.time()-t_start)}', flush=True)
        print(f'  view it:  ./splatenv/bin/python view3d.py --pcd {os.path.basename(out_pcd)} '
              f'--all', flush=True)
        return
    print('  converting to LAS ...', flush=True)
    subprocess.run([f'{HERE}/splatenv/bin/python', f'{HERE}/pcd_rgb_to_las.py',
                    '--pcd', out_pcd, '--out', out_las], check=True)
    print('  building Potree octree ...', flush=True)
    shutil.rmtree(out_oct, ignore_errors=True)
    subprocess.run([os.path.expanduser('~/potree_build/PotreeConverter/build/PotreeConverter'),
                    out_las, '-o', out_oct, '--encoding', 'BROTLI', '-m', 'poisson'],
                   check=True, stdout=subprocess.DEVNULL)
    dst = f'{HERE}/viewer/pointclouds/{a.run}_{a.tag}'
    os.makedirs(dst, exist_ok=True)
    shutil.copy(f'{out_oct}/metadata.json', dst)
    shutil.copy(f'{out_oct}/octree.bin', f'{dst}/octree.bin.png')
    shutil.copy(f'{out_oct}/hierarchy.bin', f'{dst}/hierarchy.bin.png')
    print(f'  installed into viewer as pointclouds/{a.run}_{a.tag}', flush=True)
    print(f'\n  TOTAL {hms(time.time()-t_start)}', flush=True)
    print(f'  open  http://127.0.0.1:8777/index.html', flush=True)


if __name__ == '__main__':
    main()
