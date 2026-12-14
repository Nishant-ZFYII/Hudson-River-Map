#!/usr/bin/env python3
"""Stage A of the Gaussian-splat build: harvest posed, undistorted, masked views.

Camera poses come from the LIO-SAM track composed with the solved LiDAR->camera
extrinsic -- NOT from COLMAP. The old build_splat.py used COLMAP because no
extrinsic existed yet; it does now (extrinsic_solved.json), and SfM over 1.1 km
of forward-only monocular would be both slow and fragile.

Views are picked at even ARC LENGTH along the path, not even time. The kart
stops a lot: 1142 m of path over 2033 s. Even time sampling would pile hundreds
of near-identical views on the stops and starve the moving stretches.

    ./splatenv/bin/python splat_prep.py --spacing 0.5
"""
import argparse, json, os, sys, time
import numpy as np
import cv2, torch
sys.path.insert(0, '/home/asas_labs/hudson/present')
import calib_io as C
from extract_pairs import decode_image

HERE = '/home/asas_labs/hudson/present'
BAGS = '/media/asas_labs/One Touch/bags/Hudson Piers Data Collection/08152026'
BAG = {'run1': f'{BAGS}/lot_run_1_20260814_075753/lot_run_1_20260814_075753_0.mcap',
       'run2': f'{BAGS}/lot_run_2_20260814_113703/lot_run_2_20260814_113703_0.mcap'}
TOPIC = '/camera/color/image_raw'


def hms(s):
    s = int(max(s, 0))
    return f'{s//3600:d}h{(s%3600)//60:02d}m{s%60:02d}s' if s >= 3600 else f'{s//60:d}m{s%60:02d}s'


def bar(frac, w=34):
    n = int(w * min(max(frac, 0), 1))
    return '[' + '#' * n + '.' * (w - n) + ']'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='run2', choices=['run1', 'run2'])
    ap.add_argument('--out', default='splat2')
    ap.add_argument('--spacing', type=float, default=0.5,
                    help='metres of travel between training views')
    ap.add_argument('--conf', type=float, default=0.35)
    ap.add_argument('--dilate', type=int, default=21,
                    help='mask dilation px. The loss mask need not be as brutal '
                         'as the geometry mask: gaussians are seeded from the '
                         'already-clean cloud, and no loss means no densification.')
    ap.add_argument('--img_lag', type=float, default=0.0,
                    help='seconds the image header stamp trails true capture. '
                         'extract_pairs.py measured ~0.098 s on a sibling rig but '
                         'never applied it; the colour map was built at 0 and looks '
                         'right, so 0 is the default and pose refinement in stage B '
                         'absorbs the residual.')
    ap.add_argument('--window', type=float, default=0.10,
                    help='half-width of the bag seek window per view')
    ap.add_argument('--pub_lag', type=float, default=0.073,
                    help='log_time minus header stamp for this topic, measured on '
                         'this bag. iter_messages windows on log_time but we match '
                         'on the header stamp, so the window has to be shifted by '
                         'it or the search returns whatever happens to fall inside '
                         'rather than the nearest frame.')
    ap.add_argument('--t0', type=float, default=None)
    ap.add_argument('--t1', type=float, default=None)
    ap.add_argument('--limit', type=int, default=0, help='stop after N views (test)')
    ap.add_argument('--no_semantic', action='store_true')
    ap.add_argument('--batch', type=int, default=6, help='Mask R-CNN batch size')
    a = ap.parse_args()

    t_start = time.time()
    out = os.path.join(HERE, a.out)
    os.makedirs(f'{out}/images', exist_ok=True)
    os.makedirs(f'{out}/masks', exist_ok=True)

    cal = json.load(open(f'{HERE}/extrinsic_solved.json'))
    R_cl = np.array(cal['R_cam_lidar'])
    t_cl = np.array(cal['t_cam_in_lidar_m'])
    track = C.PoseTrack(f'/home/asas_labs/hudson/liosam/{a.run}_gps/transformations.pcd')

    # ---- pick target times at even arc length -----------------------------
    seg = np.linalg.norm(np.diff(track.xyz, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    lo_t = track.t[0] + (a.t0 or 0.0)
    hi_t = track.t[0] + (a.t1 if a.t1 is not None else track.t[-1] - track.t[0])
    lo_t, hi_t = max(lo_t, track.t[0]), min(hi_t, track.t[-1])
    s_lo, s_hi = np.interp([lo_t, hi_t], track.t, s)
    targets_s = np.arange(s_lo, s_hi, a.spacing)
    targets_t = np.interp(targets_s, s, track.t)
    if a.limit:
        targets_t = targets_t[:a.limit]
        targets_s = targets_s[:a.limit]
    print(f'  path {s[-1]:.0f} m over {track.t[-1]-track.t[0]:.0f} s', flush=True)
    print(f'  {len(targets_t)} views at {a.spacing:g} m spacing', flush=True)

    # ---- undistortion map (shared: one camera, fixed intrinsics) ----------
    K = np.array([[C.FX, 0, C.CX], [0, C.FY, C.CY], [0, 0, 1]], np.float64)
    newK, _ = cv2.getOptimalNewCameraMatrix(K, C.DIST, (C.W, C.H), 0.0)
    m1, m2 = cv2.initUndistortRectifyMap(K, C.DIST, None, newK, (C.W, C.H), cv2.CV_16SC2)
    print(f'  undistorted pinhole  fx {newK[0,0]:.1f}  fy {newK[1,1]:.1f}  '
          f'cx {newK[0,2]:.1f}  cy {newK[1,2]:.1f}', flush=True)

    model = DYN = None
    if not a.no_semantic:
        from torchvision.models.detection import (maskrcnn_resnet50_fpn_v2,
                                                  MaskRCNN_ResNet50_FPN_V2_Weights)
        w = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        model = maskrcnn_resnet50_fpn_v2(weights=w).eval().cuda()
        CATS = w.meta['categories']
        names = ('person', 'bicycle', 'motorcycle', 'car', 'bus', 'truck', 'boat',
                 'dog', 'cat', 'horse', 'sheep', 'cow', 'bear',
                 'backpack', 'handbag', 'suitcase', 'umbrella', 'skateboard')
        DYN = {CATS.index(n) for n in names if n in CATS}
        print(f'  dynamic classes: {len(DYN)}', flush=True)

    # ---- harvest ----------------------------------------------------------
    from mcap.reader import make_reader
    kept, pend = [], []          # pend: (idx, bgr, pose_t)
    nmiss = 0
    last_print = 0.0
    ker = np.ones((a.dilate, a.dilate), np.uint8)

    def flush(pend):
        """Mask a batch and write it out."""
        if not pend:
            return
        if model is None:
            for i, bgr, pt in pend:
                cv2.imwrite(f'{out}/images/{i:05d}.jpg', bgr,
                            [cv2.IMWRITE_JPEG_QUALITY, 94])
                cv2.imwrite(f'{out}/masks/{i:05d}.png',
                            np.full(bgr.shape[:2], 255, np.uint8))
            return
        xs = [torch.from_numpy(p[1][:, :, ::-1].copy()).permute(2, 0, 1)
              .float().div(255).cuda() for p in pend]
        with torch.no_grad():
            outs = model(xs)
        for (i, bgr, pt), o in zip(pend, outs):
            sel = ((o['scores'] > a.conf).cpu().numpy()
                   & np.isin(o['labels'].cpu().numpy(), list(DYN)))
            mk = np.zeros(bgr.shape[:2], bool)
            if sel.any():
                mk = (o['masks'][:, 0].cpu().numpy()[sel] > 0.5).any(0)
                mk = cv2.dilate(mk.astype(np.uint8), ker).astype(bool)
            cv2.imwrite(f'{out}/images/{i:05d}.jpg', bgr,
                        [cv2.IMWRITE_JPEG_QUALITY, 94])
            cv2.imwrite(f'{out}/masks/{i:05d}.png',
                        np.where(mk, 0, 255).astype(np.uint8))
            kept[i]['masked_frac'] = float(mk.mean())

    with open(BAG[a.run], 'rb') as f:
        reader = make_reader(f)
        for n, tt in enumerate(targets_t):
            want = tt + a.img_lag           # stamp of the image that saw pose time tt
            best = None
            for _, _, msg in reader.iter_messages(
                    topics=[TOPIC],
                    start_time=int((want + a.pub_lag - a.window) * 1e9),
                    end_time=int((want + a.pub_lag + a.window) * 1e9)):
                im = decode_image(msg.data)
                d = abs(im['stamp'] - want)
                if best is None or d < best[0]:
                    best = (d, im)
            if best is None:
                nmiss += 1
                continue
            im = best[1]
            arr = im['img']
            bgr = arr[:, :, ::-1] if im['enc'].lower().startswith('rgb') else arr
            bgr = cv2.remap(np.ascontiguousarray(bgr), m1, m2, cv2.INTER_LINEAR)

            pose_t = im['stamp'] - a.img_lag
            rot = track.slerp([np.clip(pose_t, track.t[0], track.t[-1])])[0]
            pos = np.array([np.interp(pose_t, track.t, track.xyz[:, k])
                            for k in range(3)])
            M = R_cl @ rot.as_matrix().T                  # world -> cam rotation
            T = -M @ pos - R_cl @ t_cl                    # world -> cam translation
            idx = len(kept)
            kept.append(dict(i=idx, t=float(pose_t), s=float(targets_s[n]),
                             dt=float(best[0]), R=M.tolist(), T=T.tolist(),
                             c=(pos + rot.apply(t_cl)).tolist(), masked_frac=0.0))
            pend.append((idx, bgr, pose_t))
            if len(pend) >= a.batch:
                flush(pend); pend = []

            now = time.time()
            if now - last_print > 1.0:
                frac = (n + 1) / len(targets_t)
                el = now - t_start
                sys.stdout.write(f'\r  {bar(frac)} {100*frac:5.1f}%  {len(kept):5d} views  '
                                 f'elapsed {hms(el)}  ETA {hms(el/frac - el)}   ')
                sys.stdout.flush(); last_print = now
        flush(pend)

    sys.stdout.write('\r' + ' ' * 100 + '\r')
    meta = dict(run=a.run, spacing=a.spacing, img_lag=a.img_lag,
                w=C.W, h=C.H, K=newK.tolist(),
                convention='p_cam = R @ p_world + T ; c = camera centre in world',
                extrinsic=cal['R_cam_lidar'], views=kept)
    json.dump(meta, open(f'{out}/cameras.json', 'w'))
    dts = np.array([k['dt'] for k in kept])
    mf = np.array([k['masked_frac'] for k in kept])
    print(f'  {len(kept)} views written, {nmiss} targets had no image in window')
    print(f'  pose/image dt: median {np.median(dts)*1e3:.1f} ms, p95 '
          f'{np.percentile(dts,95)*1e3:.1f} ms, max {dts.max()*1e3:.1f} ms')
    print(f'  masked pixels: mean {100*mf.mean():.2f}%, p95 {100*np.percentile(mf,95):.2f}%, '
          f'{int((mf>0).sum())} of {len(mf)} views contain something dynamic')
    print(f'  -> {out}/  ({hms(time.time()-t_start)})')


if __name__ == '__main__':
    main()
