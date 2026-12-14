#!/usr/bin/env python3
"""Post-hoc evaluation of a trained splat model. Writes per-view JSONL + summary JSON.

Everything here is recomputable from saved .npz models plus the photographs, so the
three runs that were trained before instrumentation existed can still be measured
without spending GPU-hours retraining them.

WHY BAND COHERENCE AND NOT JUST A POWER RATIO
---------------------------------------------
We originally judged sharpness by the ratio of radially averaged power spectra,
render/photo. That number is blind to WHERE the energy came from: a 1200:1 needle
artifact deposits high-frequency power exactly like a sharp paving edge does. Measured
on chunk 2, the 15k-iteration model scored 0.264 against the baseline's 0.168 while
simultaneously growing its >50:1-anisotropy population from 2.76% to 20.21%. Optimising
the power ratio alone therefore rewards the very defect we are trying to remove.

So for each spatial band we also compute the PEARSON CORRELATION rho between the
band-passed render and the band-passed photograph, and report

    coherent_ratio = rho^2 * var(render_band) / var(photo_band)

which is the share of the photograph's band energy the render reproduces IN THE RIGHT
PLACE. Uncorrelated artifact energy drives rho to zero and cannot inflate it.

    ./splatenv/bin/python splat_eval.py --model splat_out --out /home/asas_labs/hudson/runs/R1
    ./splatenv/bin/python splat_eval.py --model splat_c1 --s0 120 --s1 180 --out .../R_c1
"""
import argparse, glob, json, os, sys, time
import numpy as np
import cv2
import torch

sys.path.insert(0, '/home/asas_labs/hudson/present')
HERE = '/home/asas_labs/hudson/present'

# bands are (sigma_inner, sigma_outer) in pixels; a difference of gaussians
BANDS = [('b1_veryhigh', 1.0, 2.0), ('b2_high', 2.0, 4.0),
         ('b3_mid', 4.0, 8.0), ('b4_low', 8.0, 16.0)]


def dog(img, s1, s2):
    return cv2.GaussianBlur(img, (0, 0), s1) - cv2.GaussianBlur(img, (0, 0), s2)


def radial_spectrum(lum, box):
    y0, y1, x0, x1 = box
    L = lum[y0:y1, x0:x1].astype(np.float64)
    h = min(L.shape)
    if h < 64:
        return None
    L = L[:h, :h]
    L = (L - L.mean()) * (np.hanning(h)[:, None] * np.hanning(h)[None, :])
    F = np.abs(np.fft.fftshift(np.fft.fft2(L))) ** 2
    c = h // 2
    yy, xx = np.mgrid[0:h, 0:h]
    rr = np.hypot(yy - c, xx - c).astype(int)
    cnt = np.bincount(rr.ravel())
    return np.bincount(rr.ravel(), F.ravel()) / np.maximum(cnt, 1)


def gaussian_stats(g):
    """Shape/opacity statistics of the model itself -- no images needed."""
    s = torch.exp(g['scales']).float().cpu().numpy()
    o = torch.sigmoid(g['opacities']).float().cpu().numpy().ravel()
    srt = np.sort(s, 1)
    aniso = srt[:, 2] / np.maximum(srt[:, 0], 1e-9)
    flat = srt[:, 1] / np.maximum(srt[:, 0], 1e-9)
    vol = srt.prod(1)
    q = [1, 5, 25, 50, 75, 95, 99, 99.9]
    return {
        'n_gaussians': int(len(s)),
        'scale_min_pct': {str(p): float(np.percentile(srt[:, 0], p)) for p in q},
        'scale_max_pct': {str(p): float(np.percentile(srt[:, 2], p)) for p in q},
        'aniso_pct': {str(p): float(np.percentile(aniso, p)) for p in q},
        'flatness_pct': {str(p): float(np.percentile(flat, p)) for p in q},
        'opacity_pct': {str(p): float(np.percentile(o, p)) for p in q},
        'volume_pct': {str(p): float(np.percentile(vol, p)) for p in q},
        'frac_needle_50': float(np.mean(aniso > 50)),
        'frac_needle_100': float(np.mean(aniso > 100)),
        'frac_needle_500': float(np.mean(aniso > 500)),
        'frac_faint_0p1': float(np.mean(o < 0.1)),
        'frac_faint_0p3': float(np.mean(o < 0.3)),
        'frac_solid_0p7': float(np.mean(o > 0.7)),
        'mean_opacity': float(o.mean()),
        'total_volume_m3': float(vol.sum()),
        'aniso_hist': np.histogram(np.log10(np.clip(aniso, 1, 1e4)), bins=60,
                                   range=(0, 4))[0].tolist(),
        'opacity_hist': np.histogram(o, bins=50, range=(0, 1))[0].tolist(),
        'scale_max_hist': np.histogram(np.log10(np.clip(srt[:, 2], 1e-4, 1)), bins=60,
                                       range=(-4, 0))[0].tolist(),
    }



def _srgb_to_lin(x):
    """sRGB electro-optical transfer function (IEC 61966-2-1), vectorised."""
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _lin_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1 / 2.4)) - 0.055)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--dir', default='splat2', help='view set to evaluate against')
    ap.add_argument('--out', required=True, help='output directory')
    ap.add_argument('--tag', default='', help='run id written into every record')
    ap.add_argument('--s0', type=float, default=-1e9)
    ap.add_argument('--s1', type=float, default=1e9)
    ap.add_argument('--stride', type=int, default=1, help='evaluate every Nth view')
    ap.add_argument('--min_opa', type=float, default=0.0)
    ap.add_argument('--near', type=float, default=0.2)
    ap.add_argument('--far', type=float, default=150.0)
    ap.add_argument('--alpha_thresh', type=float, default=0.9)
    ap.add_argument('--common_mask_dir', default='',
                    help='directory of per-view .png coverage masks shared across '
                         'models, so a model with LESS coverage cannot score higher '
                         'merely by declining to render the hard pixels')
    ap.add_argument('--eval3d', type=int, default=0,
                    help='gsplat with_eval3d: evaluate the gaussian response in 3D\n'
                         'world space instead of the 2D image-space affine\n'
                         'approximation. Removes projection error that grows toward\n'
                         'the frame edges (37.5 deg half-FOV here). Must match\n'
                         'between training and rendering.')
    ap.add_argument('--only_views', default='',
                    help='file with one view id per line; evaluate exactly those. '
                         'Used to score two models on an IDENTICAL view set when '
                         'their own splits disagree about what is held out -- '
                         'the merged set uses arc-length intervals, run2 uses '
                         'every 8th view, so neither split alone gives a fair '
                         'comparison (s42a).')
    ap.add_argument('--split_test', default='',
                    help="path to split.json; restricts evaluation to the "
                         "HELD-OUT test views. splat_eval selects purely by "
                         "path position and stride, so the default view set is "
                         "~85%% training views -- fine for ranking arms against "
                         "each other (they all share it) but NOT a held-out "
                         "measurement, and it flatters anything that fits the "
                         "training set harder.")
    ap.add_argument('--eps2d', type=float, default=0.3,
                    help='must MATCH the value the model was trained with -- '
                         'opacities are fitted to that dilation')
    ap.add_argument('--ss', type=int, default=1,
                    help='supersampling factor. The renderer takes ONE sample '
                         'per output pixel; a photograph integrates over the '
                         'sensor cell, so thin high-contrast structure (railings, '
                         'foliage) aliases in the render and does not in the '
                         'photo. --ss 2 rasterises at 2x and area-averages back '
                         'down, giving 4 samples per output pixel. Costs 4x '
                         'rasterisation, changes nothing about the model.')
    ap.add_argument('--ss_linear', type=int, default=0,
                    help='when supersampling, average the samples in LINEAR '
                         'light instead of in the sRGB-encoded values the model '
                         'emits. A sensor integrates linear light over the cell '
                         'and encodes afterwards; averaging encoded values makes '
                         'high-contrast edges too dark (0 and 1 average to 0.50 '
                         'encoded, but to 0.73 encoded if done correctly). That '
                         'is exactly the bright-sky-against-dark-foliage case.')
    ap.add_argument('--rasterize_mode', default='classic',
                    choices=['classic', 'antialiased'],
                    help='must match the mode the model was TRAINED with')
    ap.add_argument('--lpips', type=int, default=1)
    ap.add_argument('--save_masks', default='', help='write this model alpha masks here')
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    dev = 'cuda'
    from splat_fly import load_chunks
    from gsplat import rasterization

    meta = json.load(open(f'{HERE}/{a.dir}/cameras.json'))
    V = [v for v in meta['views'] if a.s0 <= v['s'] < a.s1][::a.stride]
    if a.only_views:
        _want = set(int(x) for x in open(a.only_views).read().split() if x.strip())
        V = [v for v in V if int(v['i']) in _want]
        print(f'  restricted to {len(V)} explicitly listed views')
    if a.split_test:
        _sp = json.load(open(a.split_test))
        _te = set(_sp['test'])
        V = [v for v in V if int(v['i']) in _te]
        print(f'  restricted to {len(V)} HELD-OUT test views')
    K0 = np.array(meta['K'])
    K = torch.tensor(K0, dtype=torch.float32, device=dev)[None]
    W, H = meta['w'], meta['h']
    # Supersampling: rasterise at ss*(W,H) with intrinsics scaled to match, then
    # area-average back. fx, fy, cx, cy all scale linearly; skew stays zero.
    SS = max(1, int(a.ss))
    if SS > 1:
        K = K.clone()
        K[0, :2, :] *= float(SS)
        print(f'  supersampling {SS}x -> rasterising {W*SS}x{H*SS}, '
              f'{SS*SS} samples per output pixel')
    RW, RH = W * SS, H * SS

    g, bounds, shd = load_chunks(a.model, dev, min_opa=a.min_opa, verbose=True)
    gs = gaussian_stats(g)
    print(f'  {gs["n_gaussians"]:,} gaussians | needles>50 {100*gs["frac_needle_50"]:.2f}% '
          f'| faint<0.3 {100*gs["frac_faint_0p3"]:.2f}%', flush=True)

    lp = None
    if a.lpips:
        import warnings; warnings.filterwarnings('ignore')
        import lpips as _l
        lp = _l.LPIPS(net='alex').to(dev)

    from skimage.metrics import structural_similarity as ssim_fn

    if a.save_masks:
        os.makedirs(a.save_masks, exist_ok=True)

    jpath = os.path.join(a.out, 'views.jsonl')
    jf = open(jpath, 'a', buffering=1)
    specR, specP = [], []
    t0 = time.time()
    n_eval = 0
    for n, v in enumerate(V):
        vm = torch.eye(4, device=dev)[None].clone()
        vm[0, :3, :3] = torch.tensor(v['R'], dtype=torch.float32)
        vm[0, :3, 3] = torch.tensor(v['T'], dtype=torch.float32)
        with torch.no_grad():
            out, al, _ = rasterization(
                g['means'], g['quats'], torch.exp(g['scales']),
                torch.sigmoid(g['opacities']), g['sh'], vm, K, RW, RH,
                sh_degree=shd, near_plane=a.near, far_plane=a.far,
                packed=not bool(a.eval3d),   # UT is incompatible with packed mode
                rasterize_mode=a.rasterize_mode, eps2d=float(a.eps2d),
                with_eval3d=bool(a.eval3d))
        ren = out[0, ..., :3].clamp(0, 1).float().cpu().numpy()
        alp = al[0, ..., 0].float().cpu().numpy()
        if SS > 1:
            # INTER_AREA is the correct downsampler here: it averages the
            # contributing samples, which is what a sensor cell does. Bilinear
            # would discard most of them and defeat the point.
            if a.ss_linear:
                ren = _srgb_to_lin(ren)
            ren = cv2.resize(ren, (W, H), interpolation=cv2.INTER_AREA)
            if a.ss_linear:
                ren = _lin_to_srgb(ren)
            alp = cv2.resize(alp, (W, H), interpolation=cv2.INTER_AREA)
        gt = cv2.imread(f'{HERE}/{a.dir}/images/{v["i"]:05d}.jpg')[:, :, ::-1]
        gt = gt.astype(np.float32) / 255.0
        mk = cv2.imread(f'{HERE}/{a.dir}/masks/{v["i"]:05d}.png', 0)
        own = (alp > a.alpha_thresh) & (mk > 127)
        if a.save_masks:
            cv2.imwrite(os.path.join(a.save_masks, f'{v["i"]:05d}.png'),
                        (own * 255).astype(np.uint8))
        m = own
        if a.common_mask_dir:
            cm = cv2.imread(os.path.join(a.common_mask_dir, f'{v["i"]:05d}.png'), 0)
            if cm is not None:
                m = own & (cm > 127)
        rec = {'run': a.tag, 'view': int(v['i']), 's': float(v['s']),
               'coverage_own': float(own.mean()), 'coverage_eval': float(m.mean())}
        if m.sum() < 20000:
            rec['skipped'] = True
            jf.write(json.dumps(rec) + '\n'); continue

        err = ((ren - gt) ** 2)[m]
        rec['psnr'] = float(10 * np.log10(1.0 / max(float(err.mean()), 1e-12)))
        rec['mae'] = float(np.abs(ren - gt)[m].mean())

        ys, xs = np.where(m)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        rc, gc = ren[y0:y1, x0:x1], gt[y0:y1, x0:x1]
        try:
            rec['ssim'] = float(ssim_fn(gc, rc, channel_axis=2, data_range=1.0))
        except Exception:
            rec['ssim'] = None
        if lp is not None:
            with torch.no_grad():
                ta = torch.tensor(rc.transpose(2, 0, 1)[None], device=dev) * 2 - 1
                tb = torch.tensor(gc.transpose(2, 0, 1)[None], device=dev) * 2 - 1
                rec['lpips'] = float(lp(ta, tb).item())

        lr = ren @ np.array([0.299, 0.587, 0.114], np.float32)
        lg = gt @ np.array([0.299, 0.587, 0.114], np.float32)
        for name, s1, s2 in BANDS:
            br, bg = dog(lr, s1, s2)[m], dog(lg, s1, s2)[m]
            vr, vg = float(br.var()), float(bg.var())
            if vg < 1e-12 or vr < 1e-12:
                rec[f'{name}_rho'] = None; rec[f'{name}_coh'] = None
                rec[f'{name}_pow'] = None; continue
            rho = float(np.corrcoef(br, bg)[0, 1])
            rec[f'{name}_rho'] = rho
            rec[f'{name}_pow'] = vr / vg
            rec[f'{name}_coh'] = rho * rho * vr / vg
        sr = radial_spectrum(lr, (y0, y1, x0, x1))
        sp = radial_spectrum(lg, (y0, y1, x0, x1))
        if sr is not None and sp is not None:
            k = min(len(sr), len(sp)); specR.append(sr[:k]); specP.append(sp[:k])
        jf.write(json.dumps(rec) + '\n')
        n_eval += 1
        if n % 25 == 0:
            el = time.time() - t0
            sys.stdout.write(f'\r  view {n+1}/{len(V)}  {el:.0f}s  '
                             f'ETA {el/(n+1)*(len(V)-n-1):.0f}s   ')
            sys.stdout.flush()
    jf.close()
    print()

    summ = {'run': a.tag, 'model': a.model, 'view_dir': a.dir,
            'n_views_eval': n_eval, 'gaussian_stats': gs,
            's0': a.s0, 's1': a.s1, 'stride': a.stride,
            'common_mask_dir': a.common_mask_dir, 'alpha_thresh': a.alpha_thresh}
    if specR:
        k = min(len(x) for x in specR)
        R = np.stack([x[:k] for x in specR]).mean(0)
        P = np.stack([x[:k] for x in specP]).mean(0)
        summ['spectrum_render'] = R.tolist()
        summ['spectrum_photo'] = P.tolist()
        summ['spectrum_ratio'] = (R / np.maximum(P, 1e-30)).tolist()
    rows = [json.loads(l) for l in open(jpath) if l.strip()]
    rows = [r for r in rows if r.get('run') == a.tag and not r.get('skipped')]
    for key in (['psnr', 'ssim', 'lpips', 'mae', 'coverage_own', 'coverage_eval'] +
                [f'{n}_{t}' for n, _, _ in BANDS for t in ('rho', 'coh', 'pow')]):
        vals = [r[key] for r in rows if r.get(key) is not None]
        if vals:
            summ[key] = {'mean': float(np.mean(vals)), 'median': float(np.median(vals)),
                         'std': float(np.std(vals)), 'n': len(vals),
                         'p05': float(np.percentile(vals, 5)),
                         'p95': float(np.percentile(vals, 95))}
    with open(os.path.join(a.out, 'summary.json'), 'w') as f:
        json.dump(summ, f, indent=1)
    print(f'  PSNR {summ.get("psnr",{}).get("mean",float("nan")):.3f}  '
          f'SSIM {summ.get("ssim",{}).get("mean",float("nan")):.4f}  '
          f'LPIPS {summ.get("lpips",{}).get("mean",float("nan")):.4f}')
    for name, _, _ in BANDS:
        print(f'  {name:12s} rho {summ.get(name+"_rho",{}).get("mean",float("nan")):+.3f}  '
              f'power {summ.get(name+"_pow",{}).get("mean",float("nan")):.3f}  '
              f'coherent {summ.get(name+"_coh",{}).get("mean",float("nan")):.4f}')
    print(f'  -> {a.out}')


if __name__ == '__main__':
    main()
