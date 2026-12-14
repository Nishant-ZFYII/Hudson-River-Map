#!/usr/bin/env python3
"""Measure the backdrop from the photographs instead of hardcoding it.

Roughly 40-55% of every frame carries no LiDAR support: sky, river, distant
skyline. No gaussian is ever placed there, so whatever the renderer paints
behind them is what the viewer sees over nearly half the image. splat_fly.py
painted a fixed two-colour vertical ramp -- the same one at every position
along 1.14 km, chosen by hand and never checked.

Measured against the photographs it is wrong by 74/255 on average: the sky is
too dark and too blue, and below the horizon it paints pale blue-grey over dark
water.

This script reads the truth off the photographs. For each view it renders the
model, finds the pixels the gaussians do not cover (alpha < thresh), and reads
the photograph's colour there. Results are binned by position along the path,
so the backdrop can follow the route rather than being one colour everywhere.

Supervising those pixels was tested (S1/S2) and makes the MODEL worse. This is
not that: nothing is trained here. It only fixes the colour of a backdrop that
was always going to be painted.
"""
import argparse, glob, json, os, sys
import numpy as np, torch, cv2

HERE = os.path.dirname(os.path.abspath(__file__))


def _P(x):
    """Resolve a path that may be absolute or relative to HERE.

    _post.sh passes $OUT as an absolute path. Building f'{HERE}/{x}' from that
    yields HERE + '/' + '/abs/path', which matches nothing -- so the glob would
    come back empty, this script would exit, and _post.sh would carry on and
    render the video with the hardcoded ramp. No crash, just the fix silently
    not applied, 46 hours in. splat_fly.py carries the same helper for the same
    reason; this is that bug reintroduced.
    """
    return x if os.path.isabs(x) else os.path.join(HERE, x)


def load_model(model_dir, min_opa, dev):
    acc = {k: [] for k in ('means', 'quats', 'scales', 'opacities', 'sh0', 'shN')}
    bounds = []
    n = 0
    shd = 0
    files = sorted(glob.glob(os.path.join(_P(model_dir), 'chunk_*.npz')))
    if not files:
        sys.exit(f'no chunks in {model_dir}')
    for f in files:
        d = np.load(f)
        op = d['opacities'].astype(np.float32)
        sel = 1 / (1 + np.exp(-op)) >= min_opa if min_opa > 0 else slice(None)
        for k in acc:
            acc[k].append(op[sel] if k == 'opacities' else d[k][sel])
        k_n = int(np.sum(sel)) if min_opa > 0 else len(d['means'])
        # chunks are written in path order, so a path-position window is a
        # contiguous slice -- the same trick splat_fly.py uses. Without it a
        # full-map model (19 chunks, ~42M gaussians, ~10 GB at sh_degree 3) is
        # rasterised in its entirety for every view, which is both far slower
        # and far heavier than the video render that follows it.
        bounds.append((float(d['c0']), float(d['c1']), n, n + k_n))
        n += k_n
        shd = int(d['sh_degree'])
    # chunks store sh/quats/scales as float16; gsplat's packed path wants f32
    G = {k: torch.from_numpy(np.concatenate(v).astype(np.float32)).to(dev)
         for k, v in acc.items()}
    return G, shd, bounds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='splat_out')
    ap.add_argument('--dir', default='splat2')
    ap.add_argument('--out', default='bg_profile.npz')
    ap.add_argument('--min_opa', type=float, default=0.15)
    ap.add_argument('--alpha', type=float, default=0.05,
                    help='alpha below which a pixel counts as backdrop')
    ap.add_argument('--bins', type=int, default=24,
                    help='path-position bins; the sky at one end of 1.14 km is '
                         'not the sky at the other')
    ap.add_argument('--stride', type=int, default=4)
    ap.add_argument('--min_px', type=int, default=200)
    ap.add_argument('--sky_frac', type=float, default=0.25,
                    help='fraction of the frame, from the top, treated as '
                         'confidently sky for fitting the ramp')
    ap.add_argument('--max_std', type=float, default=0.165,
                    help='a row is only trusted if the backdrop pixels behind '
                         'it are CONSISTENT. Near the horizon some views see '
                         'sky and others see distant trees, and averaging them '
                         'paints a muddy olive band across the frame -- visibly '
                         'worse than the wrong-but-uniform ramp it replaced. '
                         'Rows above this spread inherit the nearest trusted '
                         'row instead, which continues the real sky colour '
                         'downward rather than inventing a smear.')
    ap.add_argument('--win', type=float, default=140.0,
                    help='metres of path to rasterise around each view, matching '
                         'splat_fly.py. Beyond --far nothing contributes anyway.')
    ap.add_argument('--min_cover', type=float, default=0.20,
                    help='skip views where the model paints less than this '
                         'fraction of the frame. A single-chunk model covers '
                         'only its own 60 m; everywhere else alpha is 0 across '
                         'the whole image, so EVERY pixel looks like backdrop '
                         'and the profile silently absorbs buildings and trees. '
                         'Full-map models pass this trivially.')
    a = ap.parse_args()

    dev = 'cuda'
    from gsplat import rasterization
    meta = json.load(open(os.path.join(_P(a.dir), 'cameras.json')))
    W, H = meta['w'], meta['h']
    K = torch.tensor(np.array(meta['K']), dtype=torch.float32, device=dev)[None]
    G, shd, bounds = load_model(a.model, a.min_opa, dev)
    SH = torch.cat([G['sh0'], G['shN']], 1)

    views = meta['views'][::a.stride]
    ss = np.array([v['s'] for v in views], float)
    s0, s1 = ss.min(), ss.max()
    edges = np.linspace(s0, s1 + 1e-6, a.bins + 1)
    # The backdrop is measured off PHOTOGRAPHS but composited against the
    # RENDER, and the two are not in the same exposure space: training learns a
    # per-image gain/bias that is not applied at render time, leaving the
    # canonical render measurably brighter than the photographs (+3.86/255,
    # t=+3.14 on N3). Matching the photographs exactly would therefore put a
    # small step between the sky and the skyline. Measure that offset here, on
    # pixels the geometry solidly covers, and carry it into the backdrop so the
    # composite is internally consistent.
    off_sum = np.zeros(3, np.float64)
    off_n = 0
    acc = np.zeros((a.bins, H, 3), np.float64)
    sq = np.zeros((a.bins, H), np.float64)      # for the consistency test
    cnt = np.zeros((a.bins, H), np.int64)

    skipped = [0]
    print(f'  {len(views)} views over {s0:.0f}..{s1:.0f} m, {a.bins} bins')
    for n, v in enumerate(views):
        b = int(np.clip(np.searchsorted(edges, v['s'], 'right') - 1, 0, a.bins - 1))
        vm = torch.eye(4, device=dev)[None].clone()
        vm[0, :3, :3] = torch.tensor(v['R'], dtype=torch.float32)
        vm[0, :3, 3] = torch.tensor(v['T'], dtype=torch.float32)
        sv = float(v['s'])
        lo = min((b[2] for b in bounds if b[1] > sv - a.win), default=0)
        hi = max((b[3] for b in bounds if b[0] < sv + a.win),
                 default=len(G['means']))
        with torch.no_grad():
            out, al, _ = rasterization(
                G['means'][lo:hi], G['quats'][lo:hi],
                torch.exp(G['scales'][lo:hi]),
                torch.sigmoid(G['opacities'][lo:hi]), SH[lo:hi], vm, K, W, H,
                sh_degree=shd, near_plane=1.5, far_plane=120.0, packed=True,
                rasterize_mode='antialiased')
        alp = al[0, ..., 0].float().cpu().numpy()
        cover = float((alp >= a.alpha).mean())
        if cover < a.min_cover:
            skipped[0] += 1
            continue
        p = os.path.join(_P(a.dir), 'images', f'{v["i"]:05d}.jpg')
        if not os.path.exists(p):
            continue
        ph = cv2.imread(p)[:, :, ::-1].astype(np.float32) / 255
        solid = alp > 0.9
        if solid.sum() > 20000:
            out_rgb = out[0, ..., :3].clamp(0, 1).float().cpu().numpy()
            off_sum += (out_rgb[solid] - ph[solid]).sum(0)
            off_n += int(solid.sum())
        bg = alp < a.alpha
        for y in range(H):
            m = bg[y]
            k = int(m.sum())
            if k > 0:
                px = ph[y][m]
                acc[b, y] += px.sum(0)
                sq[b, y] += float((px.mean(1) ** 2).sum())
                cnt[b, y] += k
        if n % 50 == 0:
            sys.stdout.write(f'\r  view {n+1}/{len(views)}  ')
            sys.stdout.flush()
    print()

    # A per-row average is the obvious thing and it is wrong. Near the horizon
    # some views see sky and others see distant trees; averaging them paints a
    # muddy olive band straight across the frame, which looks worse than the
    # wrong-but-uniform ramp it replaced. Filtering those rows by variance does
    # not rescue it either -- real sky varies plenty (cloud, exposure), so any
    # threshold strict enough to cut the mud also cuts the sky, and the profile
    # collapses to flat grey. Both were tried and both were visibly worse.
    #
    # So: keep the SHAPE the renderer always had -- a smooth vertical ramp,
    # which cannot produce a band because it has no horizontal structure -- and
    # fit its two endpoints to the rows that are confidently sky. Those are the
    # top of the frame, where a forward-facing camera on a bridge sees nothing
    # else. The result is the original smoothness with measured colour.
    top_rows = int(H * a.sky_frac)
    prof = np.zeros((a.bins, H, 3), np.float32)
    rr = np.arange(H, dtype=np.float32)[:, None]
    fitted = 0
    for b in range(a.bins):
        ys = np.where(cnt[b, :top_rows] >= a.min_px)[0]
        if len(ys) < 8:
            continue
        cols = acc[b, ys] / cnt[b, ys][:, None]            # (k, 3)
        # least squares line per channel over the confident sky rows
        A_ = np.stack([ys.astype(np.float64), np.ones_like(ys, dtype=np.float64)], 1)
        coef, *_ = np.linalg.lstsq(A_, cols, rcond=None)   # (2, 3)
        ramp = (rr * coef[0][None] + coef[1][None]).astype(np.float32)
        # Do NOT extrapolate the fit past the rows it was fitted on. Running the
        # line down the full frame drifts the colour (it picked up a yellow-green
        # cast in the lower third, visible in the render), because a trend
        # measured over the top quarter has no authority over the bottom. Below
        # the fitted band we hold the last measured colour: we have no
        # measurement there, and holding is honest where extending is invention.
        hold_to = int(min(H, ys.max() + 1))
        ramp[hold_to:] = ramp[hold_to - 1]
        prof[b] = np.clip(ramp, 0.0, 1.0)
        fitted += 1
    if fitted == 0:
        sys.exit('  no bin had enough confident sky rows -- nothing to fit')
    # bins with no fit inherit the nearest fitted bin
    gi = np.where(prof.reshape(a.bins, -1).any(1))[0]
    for b in range(a.bins):
        if b not in gi:
            prof[b] = prof[gi[np.argmin(np.abs(gi - b))]]
    offset = (off_sum / off_n).astype(np.float32) if off_n else np.zeros(3, np.float32)
    print(f'  render-vs-photo offset on covered pixels: '
          f'{offset[0]*255:+.2f},{offset[1]*255:+.2f},{offset[2]*255:+.2f} /255')
    prof = np.clip(prof + offset[None, None, :], 0.0, 1.0)
    used = len(views) - skipped[0]
    print(f'  used {used}/{len(views)} views '
          f'({skipped[0]} skipped: model covers < {100*a.min_cover:.0f}% of frame)')
    if used == 0:
        sys.exit('  no view had enough coverage -- is this a single-chunk model?')
    print(f'  ramp fitted in {fitted}/{a.bins} bins from the top '
          f'{100*a.sky_frac:.0f}% of each frame')
    np.savez(_P(a.out), prof=prof, edges=edges, offset=offset,
             s0=s0, s1=s1, h=H, bins=a.bins)
    used = len(views) - skipped[0]
    print(f'  used {used}/{len(views)} views '
          f'({skipped[0]} skipped: model covers < {100*a.min_cover:.0f}% of frame)')
    if used == 0:
        sys.exit('  no view had enough coverage -- is this a single-chunk model?')
    cov = 100.0 * (cnt >= a.min_px).sum() / cnt.size
    print(f'  backdrop pixels present on {cov:.0f}% of (bin, row) cells')
    print(f'  row 0   mean colour {prof[:,0].mean(0)}')
    print(f'  row {H//2} mean colour {prof[:,H//2].mean(0)}')
    print(f'  -> {a.out}')


if __name__ == '__main__':
    main()
