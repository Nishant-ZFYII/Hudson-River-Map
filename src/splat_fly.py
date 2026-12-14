#!/usr/bin/env python3
"""Stage C: fly the real trajectory through the gaussian splat and write an mp4.

Same camera path as flythrough.py (LIO-SAM pose x solved extrinsic, smoothed,
aimed along the path), so the result is directly comparable to the point-cloud
video -- same route, same field of view, same speed.

Chunks are concatenated in path order, which makes "the gaussians near the
camera" a contiguous slice rather than a gather, so windowing costs nothing.

    ./splatenv/bin/python splat_fly.py --out splat_fly.mp4
    ./splatenv/bin/python splat_fly.py --t0 196 --t1 290 --speed 5 --out pierhead_splat.mp4
    ./splatenv/bin/python splat_fly.py --stills 8 --out stills.png
"""
import argparse, glob, json, os, subprocess, sys, time
import numpy as np, torch, cv2
sys.path.insert(0, '/home/asas_labs/hudson/present')
import calib_io as C

HERE = '/home/asas_labs/hudson/present'

def _P(x):
    """Resolve a path that may be absolute or relative to HERE.

    Every path in this file was written as f'{HERE}/{x}', which silently
    produces HERE + '/' + '/abs/path' when x is already absolute -- a nested
    directory tree that looks like it worked (savez creates it) but that nothing
    downstream can find. The campaign passes absolute --out paths, so S0 trained
    4,000 iterations and exported into
    present/home/asas_labs/hudson/present/splat_S0_outside000/.
    """
    import os as _os
    return x if _os.path.isabs(x) else _os.path.join(HERE, x)



def smooth(a, win):
    if win < 3: return a
    k = np.ones(win) / win; pad = win // 2
    out = np.empty_like(a)
    for j in range(a.shape[1]):
        p = np.r_[np.full(pad, a[0, j]), a[:, j], np.full(pad, a[-1, j])]
        out[:, j] = np.convolve(p, k, 'valid')[:len(a)]
    return out


def load_chunks(out_dir, dev, verbose=True, min_opa=0.0):
    files = sorted(glob.glob(f'{_P(out_dir)}/chunk_*.npz'))
    if not files:
        sys.exit(f'no chunks in {out_dir}')
    M, S, Q, O, H0, HN, bounds = [], [], [], [], [], [], []
    n = 0
    shd = 0
    for f in files:
        d = np.load(f)
        op = d['opacities'].astype(np.float32)
        sel = 1 / (1 + np.exp(-op)) >= min_opa if min_opa > 0 else slice(None)
        k = int(np.sum(sel)) if min_opa > 0 else len(d['means'])
        if k == 0: continue
        M.append(d['means'][sel]); S.append(d['scales'].astype(np.float32)[sel])
        Q.append(d['quats'].astype(np.float32)[sel]); O.append(op[sel])
        H0.append(d['sh0'].astype(np.float32)[sel]); HN.append(d['shN'].astype(np.float32)[sel])
        bounds.append((float(d['c0']), float(d['c1']), n, n + k))
        shd = int(d['sh_degree']); n += k
    if verbose:
        print(f'  {len(bounds)} chunks, {n:,} gaussians, sh degree {shd}', flush=True)
    g = dict(
        means=torch.from_numpy(np.concatenate(M)).to(dev),
        scales=torch.from_numpy(np.concatenate(S)).to(dev),
        quats=torch.from_numpy(np.concatenate(Q)).to(dev),
        opacities=torch.from_numpy(np.concatenate(O)).to(dev),
        sh=torch.from_numpy(np.concatenate([np.concatenate(H0, 0),
                                            np.concatenate(HN, 0)], 1)).to(dev))
    return g, bounds, shd


class BgProfile:
    """Measured backdrop: colour as a function of (image row, path position).

    Interpolates linearly between bin centres so the sky does not step as the
    camera travels; rows are resampled to whatever height we rasterise at.
    """

    def __init__(self, path, dev):
        d = np.load(path)
        self.prof = d['prof'].astype(np.float32)      # (bins, H, 3)
        e = d['edges'].astype(np.float64)
        self.centres = 0.5 * (e[:-1] + e[1:])
        self.dev = dev
        self._cache = {}

    def at(self, s, h, w):
        key = (round(float(s), 1), h, w)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        c = self.centres
        if len(c) == 1:
            rows = self.prof[0]
        else:
            j = int(np.clip(np.searchsorted(c, s) - 1, 0, len(c) - 2))
            t = float(np.clip((s - c[j]) / max(c[j + 1] - c[j], 1e-9), 0.0, 1.0))
            rows = (1 - t) * self.prof[j] + t * self.prof[j + 1]
        if rows.shape[0] != h:
            rows = cv2.resize(rows, (3, h), interpolation=cv2.INTER_LINEAR)
        t_ = torch.from_numpy(np.ascontiguousarray(rows)).to(self.dev)[:, None, :]
        out = t_.expand(h, w, 3).contiguous()
        if len(self._cache) > 64:
            self._cache.clear()
        self._cache[key] = out
        return out


def sky_bg(h, w, dev):
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    top = np.array([0.62, 0.72, 0.84], np.float32)
    bot = np.array([0.80, 0.84, 0.88], np.float32)
    bg = top[None] * (1 - t)[..., None] + bot[None] * t[..., None]
    return torch.from_numpy(np.repeat(bg, w, axis=1)).to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='splat_out')
    ap.add_argument('--dir', default='splat2')
    ap.add_argument('--run', default='run2')
    ap.add_argument('--out', default='splat_fly.mp4')
    ap.add_argument('--t0', type=float, default=None)
    ap.add_argument('--t1', type=float, default=None)
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--speed', type=float, default=15.0)
    ap.add_argument('--w', type=int, default=1280)
    ap.add_argument('--h', type=int, default=720)
    ap.add_argument('--orient', choices=['smooth', 'path', 'real'],
                    default='smooth')
    ap.add_argument('--smooth', type=float, default=1.5)
    ap.add_argument('--lift', type=float, default=0.0)
    ap.add_argument('--win', type=float, default=140.0, help='metres of path to draw')
    ap.add_argument('--far', type=float, default=120.0)
    ap.add_argument('--near', type=float, default=0.2,
                    help='metres. Gaussians centred closer than this are culled. '
                         'The ground does not enter the frame until 5.4 m ahead '
                         '(camera 2.33 m up, 23.3 deg half-FOV), so raising this '
                         'to ~1.5 removes the smeared foreground railings and '
                         'canopy without touching anything the viewer can see.')
    ap.add_argument('--min_opa', type=float, default=0.0,
                    help='drop gaussians below this opacity at load; the '
                         'feathery spikes are the faint ones')
    ap.add_argument('--frames', type=int, default=0)
    ap.add_argument('--eval3d', type=int, default=0,
                    help='gsplat with_eval3d: evaluate the gaussian response in 3D\n'
                         'world space instead of the 2D image-space affine\n'
                         'approximation. Removes projection error that grows toward\n'
                         'the frame edges (37.5 deg half-FOV here). Must match\n'
                         'between training and rendering.')
    ap.add_argument('--bg_profile', default='',
                    help='npz from bg_profile.py: the backdrop colour measured '
                         'off the photographs, per image row and per position '
                         'along the path. Replaces the hardcoded two-colour '
                         'ramp, which is wrong by ~74/255 over the ~40-55%% of '
                         'each frame that carries no LiDAR support (sky, river, '
                         'skyline). Nothing is trained -- this only fixes the '
                         'colour of a backdrop that is painted either way.')
    ap.add_argument('--mblur', type=int, default=1,
                    help='sub-frames averaged per output frame (motion blur). '
                         'Our frames are instantaneous samples; a real camera '
                         'integrates over the shutter. At --speed 15 and 60 fps '
                         'the camera travels 0.25 m per frame, which on a 10 m '
                         'subject is roughly 18 px of smear in real footage and '
                         'zero in ours -- strobing of exactly the kind that '
                         'reads as CG. 1 disables it. Costs mblur x render time '
                         'on top of --ss.')
    ap.add_argument('--shutter', type=float, default=0.5,
                    help='shutter angle as a fraction of the frame interval. '
                         '0.5 is a 180-degree shutter, the film convention.')
    ap.add_argument('--ss', type=int, default=1,
                    help='supersampling factor for the final video. The '
                         'renderer takes ONE sample per output pixel, so thin '
                         'high-contrast structure (railings, foliage, wires) '
                         'aliases -- and under camera motion that aliasing '
                         'CRAWLS between frames, which is among the strongest '
                         '"this is CG" cues a viewer gets. --ss 2 rasterises at '
                         '2x and area-averages down (4 samples/pixel). Costs 4x '
                         'render time; changes nothing about the model.')
    ap.add_argument('--rasterize_mode', default='classic',
                    choices=['classic', 'antialiased'],
                    help='must match the mode the model was TRAINED with')
    ap.add_argument('--crf', type=int, default=19,
                    help='x264 quality; lower is better, 14 is visually lossless')
    ap.add_argument('--preset', default='medium')
    ap.add_argument('--pix_fmt', default='yuv420p',
                    help='yuv444p keeps full chroma but many players reject it')
    ap.add_argument('--stills', type=int, default=0,
                    help='instead of video, render N training views beside the photo')
    a = ap.parse_args()
    dev = 'cuda'
    from gsplat import rasterization

    meta = json.load(open(f'{HERE}/{a.dir}/cameras.json'))
    V = meta['views']
    K0 = np.array(meta['K'])
    g, bounds, shd = load_chunks(a.model, dev, min_opa=a.min_opa)

    # ---------------------------------------------------- stills (QA) ------
    if a.stills:
        from scipy.spatial import cKDTree
        cs = np.array([v['c'] for v in V])
        s_cam = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(cs, axis=0), axis=1))]
        s_lo = min(b[0] for b in bounds); s_hi = max(b[1] for b in bounds)
        inr = np.flatnonzero((s_cam >= s_lo) & (s_cam < s_hi))
        if len(inr) == 0: inr = np.arange(len(V))
        pick = inr[np.linspace(0, len(inr) - 1, min(a.stills, len(inr))).astype(int)]
        rows = []
        for j in pick:
            v = V[j]
            vm = torch.eye(4, device=dev)[None].clone()
            vm[0, :3, :3] = torch.tensor(v['R'], dtype=torch.float32)
            vm[0, :3, 3] = torch.tensor(v['T'], dtype=torch.float32)
            s = s_cam[j]
            lo = min((b[2] for b in bounds if b[1] > s - a.win), default=0)
            hi = max((b[3] for b in bounds if b[0] < s + a.win), default=len(g['means']))
            with torch.no_grad():
                out, al, _ = rasterization(
                    g['means'][lo:hi], g['quats'][lo:hi], torch.exp(g['scales'][lo:hi]),
                    torch.sigmoid(g['opacities'][lo:hi]), g['sh'][lo:hi], vm,
                    torch.tensor(K0, dtype=torch.float32, device=dev)[None],
                    meta['w'], meta['h'], sh_degree=shd, near_plane=a.near,
                    far_plane=a.far, packed=True,
                    rasterize_mode=a.rasterize_mode,
                    with_eval3d=bool(a.eval3d))
            bg = sky_bg(meta['h'], meta['w'], dev)
            im = (out[0, ..., :3] + (1 - al[0]) * bg).clamp(0, 1)
            ren = (im.cpu().numpy() * 255).astype(np.uint8)[:, :, ::-1]
            gt = cv2.imread(f'{HERE}/{a.dir}/images/{v["i"]:05d}.jpg')
            lab = np.zeros((26, meta['w'] * 2, 3), np.uint8)
            cv2.putText(lab, f'view {v["i"]}  s={s:.0f} m   [ photo | splat ]',
                        (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
            rows.append(np.vstack([lab, np.hstack([gt, ren])]))
        o = np.vstack(rows)
        cv2.imwrite(_P(a.out), o)
        print(f'  wrote {HERE}/{a.out}  ({o.shape[1]}x{o.shape[0]})')
        return

    # ---------------------------------------------------- video -----------
    cal = json.load(open(f'{HERE}/extrinsic_solved.json'))
    R_cl = np.array(cal['R_cam_lidar']); t_cl = np.array(cal['t_cam_in_lidar_m'])
    track = C.PoseTrack(f'/home/asas_labs/hudson/liosam/{a.run}_gps/transformations.pcd')
    tb = track.t[0]
    lo_t = max(tb + (a.t0 or 0.0), track.t[0])
    hi_t = min(tb + (a.t1 if a.t1 is not None else track.t[-1] - tb), track.t[-1])
    dur = (hi_t - lo_t) / a.speed
    nfr = max(int(dur * a.fps), 2)
    if a.frames: nfr = min(nfr, a.frames)
    ts = np.linspace(lo_t, hi_t, nfr)
    print(f'  {hi_t-lo_t:.0f}s of run at {a.speed:g}x -> {dur:.0f}s of video, {nfr} frames',
          flush=True)

    rots = track.slerp(ts)
    pos = np.stack([np.interp(ts, track.t, track.xyz[:, i]) for i in range(3)], 1)
    cam_w = np.array([r.apply(t_cl) for r in rots]) + pos
    win = max(int(a.smooth * a.fps), 1)
    cam_s = smooth(cam_w, win); cam_s[:, 2] += a.lift
    up = np.array([0.0, 0.0, 1.0])
    if a.orient == 'real':
        R_list = [R_cl @ r.as_matrix().T for r in rots]
    else:
        if a.orient == 'path':
            # direction of travel. Useless wherever the kart is slow: over the
            # first 190 s it covers 10 m, so the gradient of position is noise
            # and the camera swings about.
            d = smooth(np.gradient(cam_s, axis=0), win)
        else:
            # 'smooth' (default): the RECORDED heading, which is well defined
            # even at a standstill, low-pass filtered and with roll removed by
            # rebuilding the frame against world up.
            Rr = [R_cl @ r.as_matrix().T for r in rots]
            d = smooth(np.array([M.T @ np.array([0.0, 0.0, 1.0]) for M in Rr]), win)
        R_list = []
        for i in range(nfr):
            f = d[i]; n = np.linalg.norm(f)
            f = f / n if n > 1e-9 else np.array([1.0, 0, 0])
            rgt = np.cross(f, up); rn = np.linalg.norm(rgt)
            if rn < 1e-6: rgt = np.array([0.0, -1.0, 0.0]); rn = 1.0
            rgt /= rn
            dwn = np.cross(f, rgt)
            R_list.append(np.stack([rgt, dwn, f]))
    print(f'  camera height {cam_s[:,2].mean():.2f} m (mean), orient = {a.orient}',
          flush=True)

    from scipy.spatial import cKDTree
    cs = np.array([v['c'] for v in V])
    # Same hazard as splat_train: a cumulative sum over consecutive camera
    # centres is only an arc length when the views trace ONE path in order. A
    # merged run1+run2 set interleaves two lines 3.15 m apart and inflates it
    # 6.39x. As invoked from _post.sh this reads splat2 (a single run) and is
    # safe, but --dir is a flag and nothing stops a merged set being passed.
    if all('s' in v for v in V):
        s_cam = np.array([float(v['s']) for v in V], dtype=float)
    else:
        s_cam = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(cs, axis=0), axis=1))]
    tree = cKDTree(cs)
    _, nn = tree.query(cam_s, k=1, workers=-1)
    s_fr = s_cam[nn]

    # scale K to the output size
    SS = max(1, int(a.ss))
    RW, RH = a.w * SS, a.h * SS
    K = K0.copy(); K[0] *= RW / meta['w']; K[1] *= RH / meta['h']
    Kt = torch.tensor(K, dtype=torch.float32, device=dev)[None]
    if SS > 1:
        print(f'  supersampling {SS}x -> rasterising {RW}x{RH} per frame, '
              f'{SS*SS} samples per output pixel')
    # Background must be built at the RASTERISED size, not the output size:
    # with --ss it is composited against o/al before the downsample, so a
    # bg at (a.h, a.w) would fail to broadcast against a (RH, RW) render.
    bgp = None
    if a.bg_profile:
        bgp = BgProfile(_P(a.bg_profile), dev)
        print(f'  backdrop from {a.bg_profile} (measured from the photographs)')
    bg = sky_bg(RH, RW, dev)

    out_p = os.path.join(HERE, a.out)
    ff = subprocess.Popen(
        ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
         '-s', f'{a.w}x{a.h}', '-r', str(a.fps), '-i', '-',
         '-c:v', 'libx264', '-preset', a.preset, '-crf', str(a.crf),
         '-pix_fmt', a.pix_fmt, '-movflags', '+faststart',
         out_p], stdin=subprocess.PIPE)

    t0 = time.time()
    MB = max(1, int(a.mblur))
    if MB > 1:
        print(f'  motion blur: {MB} sub-frames over a '
              f'{360*a.shutter:.0f}-degree shutter')

    def pose_at(i, frac):
        """Camera at fractional frame index i+frac, for shutter integration.

        Position interpolates linearly. Rotation is lerped then re-orthonormalised
        via SVD -- over a fraction of one frame the two bases are nearly
        identical, so a lerp is well inside the error a slerp would correct, and
        the SVD guarantees the result is still a rotation.
        """
        if frac <= 0 or i + 1 >= nfr:
            return R_list[i], cam_s[i]
        j = i + 1
        c = (1 - frac) * cam_s[i] + frac * cam_s[j]
        M = (1 - frac) * R_list[i] + frac * R_list[j]
        U, _, Vt = np.linalg.svd(M)
        R = U @ Vt
        if np.linalg.det(R) < 0:
            U[:, -1] *= -1
            R = U @ Vt
        return R, c

    for i in range(nfr):
        s = s_fr[i]
        lo = min((b[2] for b in bounds if b[1] > s - a.win), default=0)
        hi = max((b[3] for b in bounds if b[0] < s + a.win), default=len(g['means']))
        accum = None
        for sub in range(MB):
            frac = (sub / MB) * a.shutter if MB > 1 else 0.0
            Rs, cs_ = pose_at(i, frac)
            E = np.eye(4); E[:3, :3] = Rs; E[:3, 3] = -Rs @ cs_
            vm = torch.tensor(E, dtype=torch.float32, device=dev)[None]
            with torch.no_grad():
                o, al, _ = rasterization(
                    g['means'][lo:hi], g['quats'][lo:hi],
                    torch.exp(g['scales'][lo:hi]),
                    torch.sigmoid(g['opacities'][lo:hi]), g['sh'][lo:hi], vm, Kt,
                    RW, RH, sh_degree=shd, near_plane=a.near, far_plane=a.far,
                    packed=True, rasterize_mode=a.rasterize_mode,
                    with_eval3d=bool(a.eval3d))
                bgf = bgp.at(s, RH, RW) if bgp is not None else bg
                sub_im = (o[0, ..., :3] + (1 - al[0]) * bgf).clamp(0, 1)
                accum = sub_im if accum is None else accum + sub_im
        with torch.no_grad():
            im = accum / MB
            if SS > 1:
                # Average the ss*ss samples that fall in each output pixel.
                # Done on the GPU as an average-pool so the downsample does not
                # become the bottleneck at 4x the pixel count per frame.
                im = torch.nn.functional.avg_pool2d(
                    im.permute(2, 0, 1)[None], SS)[0].permute(1, 2, 0)
            fr = (im * 255).to(torch.uint8).cpu().numpy()
        ff.stdin.write(fr.tobytes())
        if i % 25 == 0 or i == nfr - 1:
            el = time.time() - t0
            sys.stdout.write(f'\r  frame {i+1}/{nfr}  {hi-lo:,} gs  {el:.0f}s  '
                             f'ETA {el/(i+1)*(nfr-i-1):.0f}s   '); sys.stdout.flush()
    ff.stdin.close(); ff.wait()
    print(f'\n  wrote {out_p}  ({os.path.getsize(out_p)/1e6:.0f} MB, '
          f'{time.time()-t0:.0f}s)')


if __name__ == '__main__':
    main()
