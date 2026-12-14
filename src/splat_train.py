#!/usr/bin/env python3
"""Stage B: train a 3D Gaussian Splat of the whole esplanade, in chunks.

Why chunks: the scene is a 1142 m corridor. One monolithic model would need
tens of millions of gaussians resident with Adam state, and every view would
rasterise the whole kilometre. Splitting the path into overlapping segments
keeps each solve small; each chunk exports only its CORE so the pieces tile the
space without double-covering a surface.

Three things make this work on a SINGLE forward pass, which has almost no
baseline for triangulation:

  LiDAR init   every gaussian starts on a measured surface, so the optimiser
               fits appearance instead of inventing geometry.
  depth loss   the rendered depth is held to the LiDAR depth, which is what
               stops gaussians sliding along the view ray.
  support mask only pixels with LiDAR behind them contribute to the loss. The
               cloud stops at 25 m, so sky, river and the Jersey skyline carry
               no gradient at all and cannot spawn floaters.

Camera poses are refined per view (a learnable se(3) delta). That absorbs
LIO-SAM drift, the extrinsic residual, and the ~98 ms image timestamp lag that
extract_pairs.py documented but never applied.

    ./splatenv/bin/python splat_train.py --only 12          # one chunk, to look at
    ./splatenv/bin/python splat_train.py                    # all of them
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch, torch.nn.functional as F
import cv2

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

# the probe renderer is a module-level helper, so the chosen rasterize
# mode is published here rather than threaded through every call
RMODE = ['classic']
E3D = [0]
# gsplat refuses with_eval3d together with packed mode:
#   assert packed is False, "Packed mode is not supported with UT."
# 3D evaluation uses an unscented transform, which needs the dense [C, N] layout.
# So --eval3d implies packed=False. This MUST stay consistent across all three
# call sites -- the two rasterization calls and the strategy's step_post_backward,
# which uses `packed` to decide how to read the gradients out of `info`. Flipping
# the rasterizer without the strategy would not crash; it would silently
# misattribute every gradient and densify against noise.
PACKED = [True]
# eps2d is read inside _probe_render, which does not receive `a`. Using a.eps2d
# there raised NameError, log.safe swallowed it, and the held-out probe silently
# stopped recording -- same module-level-holder pattern as RMODE/PACKED/E3D.
EPS2D = [0.3]
sys.path.insert(0, HERE)


def hms(s):
    s = int(max(s, 0))
    return f'{s//3600:d}h{(s%3600)//60:02d}m{s%60:02d}s' if s >= 3600 else f'{s//60:d}m{s%60:02d}s'


# ---------------------------------------------------------------- geometry --
def path_arclen(cs):
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(cs, axis=0), axis=1))]
    return d


def project_to_path(pts, cs, s_of, tree=None):
    """Arc length of the nearest camera, and distance to it, for each point.

    Nearest CAMERA rather than nearest point on the polyline: the cameras sit
    0.5 m apart, so the two agree to within a few centimetres, and a KD-tree
    query is four orders of magnitude cheaper than looping 2,283 segments over
    72.7 M points.
    """
    from scipy.spatial import cKDTree
    if tree is None:
        tree = cKDTree(cs)
    d, i = tree.query(pts, k=1, workers=-1)
    return s_of[i].astype(np.float32), d.astype(np.float32)


def voxel_down(xyz, rgb, v):
    k = np.floor(xyz / v).astype(np.int64)
    key = (k[:, 0] * 73856093) ^ (k[:, 1] * 19349663) ^ (k[:, 2] * 83492791)
    _, idx = np.unique(key, return_index=True)
    return xyz[idx], rgb[idx]


# ------------------------------------------------------------------- se(3) --
def se3_delta(rv, tv):
    """[B,3] rotvec + [B,3] translation -> [B,4,4], via Rodrigues."""
    th = rv.norm(dim=1, keepdim=True).clamp(min=1e-12)
    k = rv / th
    K = torch.zeros(len(rv), 3, 3, device=rv.device, dtype=rv.dtype)
    K[:, 0, 1] = -k[:, 2]; K[:, 0, 2] = k[:, 1]
    K[:, 1, 0] = k[:, 2];  K[:, 1, 2] = -k[:, 0]
    K[:, 2, 0] = -k[:, 1]; K[:, 2, 1] = k[:, 0]
    I = torch.eye(3, device=rv.device, dtype=rv.dtype).expand(len(rv), 3, 3)
    s, c = th[:, :, None].sin(), th[:, :, None].cos()
    R = I + s * K + (1 - c) * (K @ K)
    M = torch.zeros(len(rv), 4, 4, device=rv.device, dtype=rv.dtype)
    M[:, :3, :3] = R; M[:, :3, 3] = tv; M[:, 3, 3] = 1
    return M


def ssim(a, b, valid=None):
    """a,b: [1,3,H,W] in 0..1. 11x11 uniform window is close enough for a loss.

    `valid`: optional [1,1,H,W] mask. WITHOUT it the caller's usual idiom

        ssim(pred * mask, gt * mask)

    silently corrupts the loss. Where both images are zeroed, ma=mb=0 and
    va=vb=vab=0, so the expression reduces to (C1*C2)/(C1*C2) = EXACTLY 1 --
    a perfect structural score reported for pixels carrying no information.
    Averaged over the frame that scales the D-SSIM term by the mask coverage:
    at 0.678 support the effective weight is 0.2 x 0.678 = 0.136, not 0.2.
    Worse, support varies 45-77% across the map, so some regions receive 70%
    more structural supervision than others.

    Passing `valid` averages only over supervised pixels, and erodes by the
    window half-width first so no window straddles the boundary and mixes real
    pixels with zeroed ones.
    """
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    mu = lambda x: F.avg_pool2d(x, 11, 1, 5)
    ma, mb = mu(a), mu(b)
    va = mu(a * a) - ma * ma; vb = mu(b * b) - mb * mb; vab = mu(a * b) - ma * mb
    smap = (((2 * ma * mb + C1) * (2 * vab + C2)) /
            ((ma * ma + mb * mb + C1) * (va + vb + C2)))
    if valid is None:
        return smap.mean()
    v = valid.float()
    v = -F.max_pool2d(-v, 11, 1, 5)          # erode by the window half-width
    w = v.expand_as(smap)
    return (smap * w).sum() / w.sum().clamp(min=1)


# ------------------------------------------------------------------ chunk ---
def _probe_render(params, vm, Kt, W, H, shd, far, gain=None, bias=None):
    from gsplat import rasterization
    with torch.no_grad():
        cols = torch.cat([params['sh0'], params['shN']], 1)
        out, alpha, _ = rasterization(
            params['means'], F.normalize(params['quats'], dim=-1),
            torch.exp(params['scales']), torch.sigmoid(params['opacities']),
            cols, vm, Kt, W, H, sh_degree=shd, render_mode='RGB+ED',
            packed=PACKED[0], near_plane=0.2, far_plane=far,
            rasterize_mode=RMODE[0], eps2d=EPS2D[0], with_eval3d=bool(E3D[0]))
        rgb = out[..., :3]
        if gain is not None:
            g = gain if gain.dim() == 3 else gain.view(gain.shape[0], 1, 1)
            b = bias if bias.dim() == 3 else bias.view(bias.shape[0], 1, 1)
            if g.shape[-1] != W or g.shape[-2] != H:
                g = F.interpolate(g[None], size=(H, W), mode='bilinear',
                                  align_corners=False)[0]
                b = F.interpolate(b[None], size=(H, W), mode='bilinear',
                                  align_corners=False)[0]
            rgb = rgb * torch.exp(g).permute(1, 2, 0)[None] \
                + b.permute(1, 2, 0)[None]
        return (rgb[0].clamp(0, 1).float().cpu().numpy(),
                alpha[0, ..., 0].float().cpu().numpy())


def _run_probes(log, probe, ci, it, params, Kt, W, H, vm0, p_rot, p_tr,
                a_gain, a_bias, gts, msks, pmsks, probe_sets, a, dev):
    """Render the fixed probe views and log quality. Train-side and held-out are
    kept separate: their difference IS the over-fitting signal."""
    shd = min(a.sh_degree, it // max(a.sh_every, 1))
    tr = probe_sets.get('train', [])
    if tr:
        def rend(k):
            vm = se3_delta(p_rot[k:k + 1], p_tr[k:k + 1]) @ vm0[k:k + 1]
            return _probe_render(params, vm, Kt, W, H, shd, a.far,
                                 a_gain[k], a_bias[k])  # grid-aware inside
        probe.run('train', ci, it, tr, rend,
                  lambda k: gts[k].float().div(255).permute(1, 2, 0).numpy(),
                  lambda k: msks[k].cpu().numpy().astype(bool))

        def rend_pm(k):      # raw pose, no exposure: the holdout convention
            return _probe_render(params, vm0[k:k + 1], Kt, W, H, shd, a.far)
        probe.run('trainpm', ci, it, tr, rend_pm,
                  lambda k: gts[k].float().div(255).permute(1, 2, 0).numpy(),
                  lambda k: pmsks[k].cpu().numpy().astype(bool))
    for tag in ('holdout', 'block'):
        ho = probe_sets.get(tag, [])
        if not ho:
            continue
        views = [(k, v[3]) for k, v in enumerate(ho)]
        probe.run(tag, ci, it, views,
                  lambda k, _h=ho: _probe_render(params, _h[k][0], Kt, W, H, shd, a.far),
                  lambda k, _h=ho: _h[k][1], lambda k, _h=ho: _h[k][2])


def _pose_delta(log, ci, it, p_tr, p_rot, run_of):
    """How far has each run's cameras moved from their initial pose?

    For a merged run1+run2 chunk this is the registration readout: run1 starts
    ~1 m off and should converge toward run2's frame, while run2 cameras should
    barely move. If run1's deltas plateau well above run2's, the renderer could
    not finish the registration and the merged model will ghost.
    """
    with torch.no_grad():
        t = p_tr.detach().float().norm(dim=-1).cpu().numpy()
        r = p_rot.detach().float().norm(dim=-1).cpu().numpy()
    rec = {}
    for tag, m in (('r1', run_of == 1), ('r2', run_of == 2)):
        if not m.any():
            continue
        rec[f'{tag}_n'] = int(m.sum())
        rec[f'{tag}_t_med'] = float(np.median(t[m]))
        rec[f'{tag}_t_p95'] = float(np.percentile(t[m], 95))
        rec[f'{tag}_rot_med_deg'] = float(np.degrees(np.median(r[m])))
    if rec:
        log.write('pose_delta', chunk=ci, it=int(it), **rec)


def _reset_rec(log, ci, it, params, strat, pre, above):
    """Opacity reset is the whole basis of the canopy-bloom claim, so record what
    it actually did rather than merely that it fired."""
    with torch.no_grad():
        o = torch.sigmoid(params['opacities']).detach().float().reshape(-1)
        q = torch.tensor([.05, .25, .5, .75, .95], device=o.device)
        post = torch.quantile(o[::max(1, o.numel() // 4_000_000)], q).cpu().numpy().tolist()
    log.write('opacity_reset', chunk=ci, it=int(it + 1),
              n_gs=int(len(params['means'])), value=float(strat.prune_opa * 2.0),
              opacity_pct_pre=pre, opacity_pct_post=post, frac_clipped=above)


def train_chunk(a, ci, c0, c1, V, cs, s_cam_all, cloud, spheres, dev, log=None):
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy
    from gsplat.strategy.ops import reset_opa

    sel_all = np.flatnonzero((s_cam_all >= c0 - a.overlap) & (s_cam_all < c1 + a.overlap))
    # Hold out the test and extrapolation-block views. Without this every metric
    # we report is a TRAINING metric and cannot separate reconstruction from
    # memorisation -- and a held-out set cannot be created after the fact for a
    # model that has already seen every view.
    split = getattr(a, '_split', None)
    if split:
        held = set(split['test']) | set(split['block_test'])
        sel = np.array([i for i in sel_all if int(i) not in held], dtype=sel_all.dtype)
        sel_held = np.array([i for i in sel_all if int(i) in held], dtype=sel_all.dtype)
    else:
        sel, sel_held = sel_all, np.array([], dtype=sel_all.dtype)
    ncore = int(((s_cam_all >= c0) & (s_cam_all < c1)).sum())
    if ncore < a.min_core:
        print(f'  chunk {ci:02d}  only {ncore} core views -- skipped', flush=True)
        return None
    if len(sel) < a.min_views:
        print(f'  chunk {ci:02d}  only {len(sel)} views -- skipped', flush=True)
        return None
    K = np.array(V[0]['_K'])
    W, H = a.width, a.height
    sx, sy = W / V[0]['_W'], H / V[0]['_H']
    K = K.copy(); K[0] *= sx; K[1] *= sy

    # ---- seeds -------------------------------------------------------------
    xyz, rgb, s_pt, d_pt = cloud
    keep = (s_pt >= c0 - a.overlap * 0.5) & (s_pt < c1 + a.overlap * 0.5) & (d_pt < a.radius)
    P, Cl = xyz[keep], rgb[keep]
    if len(P) < 5000:
        print(f'  chunk {ci:02d}  only {len(P)} seed points -- skipped', flush=True)
        return None
    P, Cl = voxel_down(P, Cl, a.seed_voxel)
    if a.max_seed and len(P) > a.max_seed:
        k = np.random.default_rng(0).choice(len(P), a.max_seed, replace=False)
        P, Cl = P[k], Cl[k]

    from scipy.spatial import cKDTree
    from splat_seed import surfel_init
    tree = cKDTree(P)
    ndog = 0
    if spheres is not None:
        ctr, rad, gz = spheres
        # only the spheres that could touch this chunk
        nb = np.flatnonzero((ctr[:, 0] > P[:, 0].min() - 2) & (ctr[:, 0] < P[:, 0].max() + 2)
                            & (ctr[:, 1] > P[:, 1].min() - 2) & (ctr[:, 1] < P[:, 1].max() + 2))
        drop = np.zeros(len(P), bool)
        for j in nb:
            idx = np.array(tree.query_ball_point(ctr[j], rad[j]), dtype=np.int64)
            if len(idx):
                # the pavement under the dog stays: only what stands on it goes
                drop[idx[P[idx, 2] > gz[j]]] = True
        ndog = int(drop.sum())
        if ndog:
            P, Cl = P[~drop], Cl[~drop]
            tree = cKDTree(P)

    # Flat, surface-aligned gaussians rather than spheres. A sphere of radius r
    # at range d blurs over 2*f*r/d pixels; a disk lying in the pavement does not.
    sc_np, qu_np = surfel_init(P.astype(np.float32), k=a.knn, thin=a.thin,
                               lo=a.seed_voxel * 0.35, hi=a.seed_voxel * 5, tree=tree)
    N = len(P)
    means = torch.tensor(P, dtype=torch.float32, device=dev)
    scales = torch.tensor(sc_np, device=dev)
    quats = torch.tensor(qu_np, device=dev)
    opac = torch.logit(torch.full((N,), a.init_opa, device=dev))
    C0 = 0.28209479177387814
    sh0 = ((torch.tensor(Cl, dtype=torch.float32, device=dev) - 0.5) / C0)[:, None, :]
    Ksh = (a.sh_degree + 1) ** 2
    shN = torch.zeros(N, Ksh - 1, 3, device=dev)

    params = torch.nn.ParameterDict({
        'means': torch.nn.Parameter(means), 'scales': torch.nn.Parameter(scales),
        'quats': torch.nn.Parameter(quats), 'opacities': torch.nn.Parameter(opac),
        'sh0': torch.nn.Parameter(sh0), 'shN': torch.nn.Parameter(shN)}).to(dev)
    scene_scale = float(max(np.ptp(P, axis=0).max() * 0.5, 1.0))
    # means LR is ABSOLUTE, not scaled by scene extent as stock 3DGS does. On a
    # 75 m chunk that convention gives ~5e-3 m/step, which would walk gaussians
    # right off the surfaces the LiDAR measured. The geometry is the one thing
    # here that is already correct.
    LR = {'means': a.lr_means, 'scales': 5e-3, 'quats': 1e-3,
          'opacities': 5e-2, 'sh0': 2.5e-3, 'shN': 2.5e-3 / 20}
    optz = {k: torch.optim.Adam([{'params': params[k], 'lr': LR[k], 'name': k}], eps=1e-15)
            for k in params}
    # POSITION LEARNING-RATE DECAY. Stock 3DGS decays the means learning rate
    # exponentially (typically 100x over a run) so gaussians SETTLE. Without it
    # a gaussian is pushed just as hard at iteration 15,000 as at 500 and keeps
    # oscillating about its optimum -- which renders as a smear, i.e. exactly the
    # high-frequency loss we are trying to remove. --lr_decay 1.0 reproduces the
    # old constant-rate behaviour.
    sched = None
    if a.lr_decay < 1.0:
        gamma = a.lr_decay ** (1.0 / max(a.iters - 1, 1))
        sched = torch.optim.lr_scheduler.ExponentialLR(optz['means'], gamma=gamma)

    # ---- cameras -----------------------------------------------------------
    vm0 = torch.zeros(len(sel), 4, 4, device=dev)
    for i, j in enumerate(sel):
        vm0[i, :3, :3] = torch.tensor(V[j]['R'], dtype=torch.float32)
        vm0[i, :3, 3] = torch.tensor(V[j]['T'], dtype=torch.float32)
        vm0[i, 3, 3] = 1
    p_rot = torch.nn.Parameter(torch.zeros(len(sel), 3, device=dev))
    p_tr = torch.nn.Parameter(torch.zeros(len(sel), 3, device=dev))
    # Per-image appearance. A single gain and bias per image cannot represent a
    # SHADOW MOVING ACROSS THE FRAME, which is what a 34-minute traverse under a
    # moving sun actually produces -- and the photo-to-photo ceiling measurement
    # showed inter-image consistency is only ~19 dB, with illumination a named
    # cause. --app_grid G replaces the scalars with a GxG field, bilinearly
    # upsampled, so brightness can vary across the frame. G=1 reproduces the old
    # behaviour exactly. Kept coarse on purpose: a fine grid would start
    # explaining away genuine geometry error as appearance.
    _G = max(int(a.app_grid), 1)
    a_gain = torch.nn.Parameter(torch.zeros(len(sel), 3, _G, _G, device=dev))
    a_bias = torch.nn.Parameter(torch.zeros(len(sel), 3, _G, _G, device=dev))
    # Which capture run does each view come from? A merged run1+run2 set tags
    # every view; a single-run set has no tag and defaults to run 2.
    run_of = np.array([int(V[j].get('run', 2)) for j in sel])
    is_r1 = torch.tensor(run_of == 1, device=dev)
    n_r1 = int(is_r1.sum())
    # run1's poses carry residual registration error -- six attempts to remove it
    # beforehand all failed, because point-cloud alignment on a 1 km corridor is
    # rank deficient along the path. Photometric error is NOT degenerate in that
    # direction, so we let the renderer finish the job: give run1 cameras a much
    # larger pose learning rate and, optionally, a pose-only prewarm in which the
    # gaussians are frozen and only the cameras move.
    lr_rot = torch.full((len(sel),), a.pose_lr, device=dev)
    lr_tr = torch.full((len(sel),), a.pose_lr * 3, device=dev)
    if n_r1:
        lr_rot[is_r1] = a.pose_lr_run1
        lr_tr[is_r1] = a.pose_lr_run1 * 3
    opt_pose = torch.optim.Adam([{'params': [p_rot], 'lr': a.pose_lr},
                                 {'params': [p_tr], 'lr': a.pose_lr * 3}], eps=1e-15)
    _lr_scale = (lr_rot / max(a.pose_lr, 1e-12),
                 lr_tr / max(a.pose_lr * 3, 1e-12))
    opt_app = torch.optim.Adam([a_gain, a_bias], lr=a.app_lr, eps=1e-15)
    Kt = torch.tensor(K, dtype=torch.float32, device=dev)[None]

    # ---- ground truth + LiDAR support, precomputed -------------------------
    gts, msks, deps, pmsks, omsks = [], [], [], [], []
    hitfrac, supfrac, skyfrac, badfrac = [], [], [], []
    seedt = torch.tensor(P, dtype=torch.float32, device=dev)
    dil = a.support_dilate
    for i, j in enumerate(sel):
        v = V[j]
        img = cv2.imread(f'{HERE}/{a.dir}/images/{v["i"]:05d}.jpg')
        mk = cv2.imread(f'{HERE}/{a.dir}/masks/{v["i"]:05d}.png', 0)
        if W != v['_W']:
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
            mk = cv2.resize(mk, (W, H), interpolation=cv2.INTER_NEAREST)
        gts.append(torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1)
                   .contiguous().to(torch.uint8))
        # LiDAR depth buffer for this view
        with torch.no_grad():
            p = seedt @ vm0[i, :3, :3].T + vm0[i, :3, 3]
            z = p[:, 2]
            g = z > 0.4
            u = (Kt[0, 0, 0] * p[g, 0] / z[g] + Kt[0, 0, 2]).long()
            vv = (Kt[0, 1, 1] * p[g, 1] / z[g] + Kt[0, 1, 2]).long()
            ok = (u >= 0) & (u < W) & (vv >= 0) & (vv < H)
            lin = (vv[ok] * W + u[ok])
            buf = torch.full((H * W,), 1e9, device=dev)
            buf.scatter_reduce_(0, lin, z[g][ok], reduce='amin')
            db = buf.view(H, W)
        dnp = db.cpu().numpy()
        dvalid = dnp < 1e8
        hit = dvalid.astype(np.uint8)
        sup = cv2.dilate(hit, np.ones((dil, dil), np.uint8))
        sup = cv2.erode(sup, np.ones((5, 5), np.uint8))
        # Silhouettes. Dilating the LiDAR hits to fill interior gaps also spills
        # the support mask a few pixels past a tree or railing into open sky.
        # Those pixels have sky colour but only foreground gaussians can reach
        # them, so the foreground stretches out to fit -- which is exactly the
        # feathery spikes. Two cuts:
        #   big empty areas (sky, open river) grown back over the fringe
        #   windows holding both a near and a far surface (railing over water)
        kb = np.ones((a.band, a.band), np.uint8)
        # "genuinely empty" must be judged on the DILATED support, not the raw
        # hits. Raw LiDAR hits cover only ~21% of pixels, so the near-field
        # ground is speckled with 15x15 all-empty windows that are just sampling
        # gaps -- eroding the raw mask calls those sky and deletes real ground.
        nosup = (sup == 0).astype(np.uint8)
        big = cv2.erode(nosup, np.ones((9, 9), np.uint8))
        skyband = cv2.dilate(big, kb) > 0
        # The jump test has to use a SMALL window. Pavement seen at a grazing
        # angle legitimately changes depth by more than a metre across 15 px,
        # so a wide window flags the entire ground plane as a silhouette and
        # throws away half the supervision. A real silhouette jumps across 1-2 px.
        kj = np.ones((a.jump_win, a.jump_win), np.uint8)
        near = cv2.erode(np.where(dvalid, dnp, 1e9).astype(np.float32), kj)
        far = cv2.dilate(np.where(dvalid, dnp, 0).astype(np.float32), kj)
        # tolerance grows with range: the same pixel window spans more metres
        # far away, and the LiDAR is noisier there too
        tol = np.maximum(a.disc, a.disc_rel * near)
        jump = (near < 1e8) & ((far - near) > tol)
        bad = cv2.dilate(jump.astype(np.uint8), kb) > 0
        hitfrac.append(hit.mean()); supfrac.append((sup > 0).mean())
        _s = (sup > 0)
        skyfrac.append((_s & skyband).mean()); badfrac.append((_s & ~skyband & bad).mean())
        keepm = (mk > 127) & (sup > 0) & ~skyband & ~bad
        msks.append(torch.from_numpy(keepm.astype(np.uint8)))
        # B2. The held-out probe scores against the raw dynamic-object mask, with
        # the un-refined pose and no learned exposure. The train probe scored
        # against the SUPPORT mask, with refined pose and fitted gain/bias. Their
        # difference was therefore a mixture of over-fitting, mask definition
        # (coverage 0.34 vs 0.50), exposure fitting and pose refinement -- and
        # because the extra pixels carry no gradient the bias GROWS with training,
        # which is exactly the shape a generalisation gap has. Keep a second,
        # convention-matched train series so the comparison is like-for-like.
        pmsks.append(torch.from_numpy((mk > 127).astype(np.uint8)))
        # Pixels that are NOT dynamic-masked but have no LiDAR behind them: sky,
        # river, the Jersey skyline, anything past ~25 m laterally. They are 40-55%
        # of every frame and currently receive NO gradient at all, which is why the
        # fly-through renders a synthetic gradient where the photograph has a city.
        # The support mask exists because unsupervised regions spawn floaters -- but
        # "none" and "full" are not the only options, and --outside_w supervises
        # them photometrically (never with depth, which does not exist there).
        omsks.append(torch.from_numpy(((mk > 127) & ~keepm).astype(np.uint8)))
        dd = db.clone(); dd[dd > 1e8] = 0
        deps.append(dd.cpu().to(torch.float16))
    # B3. The view window is +/-overlap (15 m) but the SEED window is only
    # +/-overlap/2 (7.5 m), so cameras at the leading edge look into unseeded
    # space: no LiDAR depth -> sup is empty -> the sky band covers the frame ->
    # keepm is empty. nval then clamps to 1 and l1/dssim/depth are all exactly
    # 0, and because the SSIM term multiplies by the mask the gradient is
    # identically zero. Measured on C3: 173 of 1670 logged iterations (10.4%)
    # had l1 == 0, from 19 views past that chunk's seed edge. Those iterations
    # consume wall-clock and an optimiser step while teaching the model nothing,
    # so a nominal 15,000 iterations was really ~13,400. Train only on views
    # that can actually produce a gradient.
    live = [i for i in range(len(sel)) if int(msks[i].sum()) > 0]
    if not live:
        print(f'  chunk {ci:02d}  no view has LiDAR support -- skipped', flush=True)
        return None
    cov = float(np.mean([msks[i].float().mean().item() for i in live]))
    print(f'  chunk {ci:02d}  mask: raw-hit {100*np.mean(hitfrac):.0f}%  '
          f'dilated {100*np.mean(supfrac):.0f}%  -sky {100*np.mean(skyfrac):.0f}%  '
          f'-silhouette {100*np.mean(badfrac):.0f}%  final {100*cov:.0f}%', flush=True)

    nreset = 0
    if log is not None:
        log.write('chunk_start', chunk=ci, c0=float(c0),
                  c1=(float(c1) if np.isfinite(c1) else None),
                  n_views=int(len(sel)), n_views_live=int(len(live)),
                  n_views_held=int(len(sel_held)),
                  n_views_all=int(len(sel_all)), n_core_views=int(ncore),
                  n_seeds=int(len(params['means'])),
                  support=float(cov), iters=int(a.iters),
                  n_run1=int(n_r1), n_run2=int(len(sel) - n_r1),
                  pose_lr_run1=float(a.pose_lr_run1),
                  pose_prewarm=int(a.pose_prewarm),
                  scene_scale=float(scene_scale),
                  # these make the iteration count interpretable: 15,000 steps
                  # over 182 views is 82 passes, over 400 views it is 37
                  epochs_per_chunk=float(a.iters / max(len(live), 1)),
                  grad_steps_per_view=float(a.iters / max(len(live), 1)),
                  raw_hit=float(np.mean(hitfrac)), dilated=float(np.mean(supfrac)),
                  sky=float(np.mean(skyfrac)), silhouette=float(np.mean(badfrac)),
                  max_scale=float(a.max_scale), seed_voxel=float(a.seed_voxel),
                  outside_w=float(a.outside_w), grow_scale3d=float(a.grow_scale3d),
                  rasterize_mode=a.rasterize_mode, eps2d=float(a.eps2d), lr_decay=float(a.lr_decay),
                  eval3d=int(a.eval3d), ssim_masked=int(a.ssim_masked),
                  app_grid=int(a.app_grid),
                  reset_every=int(a.reset_every), export_opa=float(a.export_opa))
        log.phase_start(f'train_{ci:03d}', chunk=ci)
    strat = DefaultStrategy(verbose=False, absgrad=True, grow_grad2d=float(a.grow_grad2d),
                            # gsplat splits a gaussian only when its largest axis
                            # exceeds grow_scale3d * scene_scale. Here scene_scale
                            # is ~45 m, so the default 0.01 demands 0.45 m -- while
                            # we clamp every scale to --max_scale (0.07 m). Splitting
                            # was therefore IMPOSSIBLE by construction, which is why
                            # every refinement logged n_split = 0 and densification
                            # was clone-only: gaussians multiplied but never
                            # subdivided to resolve finer detail.
                            grow_scale3d=a.grow_scale3d,
                            refine_start_iter=500,
                            # Pinned 2026-12-11. This was int(a.iters*0.75),
                            # which makes the densification WINDOW scale with
                            # iteration count: at 60,000 iters it kept cloning to
                            # 45,000 and the model reached 12.6M gaussians, which
                            # OOM'd a 31.4 GiB card mid-chunk-00 (R5, 2026-12-10
                            # 23:27). Extra iterations must buy CONVERGENCE, not
                            # capacity. 11,250 is 0.75*15,000 -- the exact value
                            # every measured arm used -- so runs at <=15,000 iters
                            # are bit-identical and nothing already measured moves.
                            refine_stop_iter=min(int(a.iters * 0.75), 11250),
                            # Opacity reset: stock 3DGS resets periodically to kill
                            # semi-transparent floaters. We had it OFF because the LiDAR
                            # init places gaussians correctly -- but "correctly placed"
                            # does not mean "opaque". Nothing else in the pipeline removes
                            # the faint gaussians that fit a canopy silhouette by blending
                            # foliage into sky, which is the bloom around trees, or the
                            # feathery spikes on railings. Set --reset_every to re-enable.
                            reset_every=(a.reset_every if a.reset_every > 0
                                         else a.iters + 1),
                            refine_every=100)
    probe = None
    probe_sets = {}
    if log is not None:
        from splat_metrics import instrument_strategy, Probe
        _chunk_ref = [ci]
        instrument_strategy(strat, log, _chunk_ref)
        if split:
            # Probe views are chosen WITHIN this chunk, evenly spaced along it.
            # A globally stratified probe set puts only one or two views in any
            # 60 m chunk, which is far too few for a stable curve. Even spacing
            # over a deterministic `sel` is reproducible across runs, which is
            # what comparability actually requires.
            def _even(n_pool, k):
                if n_pool == 0:
                    return []
                k = min(k, n_pool)
                return sorted(set(np.linspace(0, n_pool - 1, k).astype(int).tolist()))
            pin = _even(len(sel), a.probe_n)
            probe_sets['train'] = [(k, V[sel[k]]) for k in pin]
            # held-out probes need their own images: they are deliberately absent
            # from gts, which only covers the training views
            # B4. test views (interleaved, ~0.5 m from two training views) and
            # block views (inside a 2/5/10 m hole) measure INTERPOLATION and
            # EXTRAPOLATION respectively. Averaging them gives a number whose
            # meaning changes chunk to chunk as the mix varies, so keep them apart.
            tset, bset = set(split['test']), set(split['block_test'])
            h_t = [int(i) for i in sel_held if int(i) in tset]
            h_b = [int(i) for i in sel_held if int(i) in bset]
            groups = {'holdout': [h_t[k] for k in _even(len(h_t), a.probe_n)],
                      'block':   [h_b[k] for k in _even(len(h_b), a.probe_n)]}
            hold = []
            for j in hold:
                v = V[j]
                im = cv2.imread(f'{HERE}/{a.dir}/images/{v["i"]:05d}.jpg')
                mkh = cv2.imread(f'{HERE}/{a.dir}/masks/{v["i"]:05d}.png', 0)
                if im is None:
                    continue
                if W != v['_W']:
                    im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
                    mkh = cv2.resize(mkh, (W, H), interpolation=cv2.INTER_NEAREST)
                E = torch.eye(4, device=dev)
                E[:3, :3] = torch.tensor(v['R'], dtype=torch.float32)
                E[:3, 3] = torch.tensor(v['T'], dtype=torch.float32)
                pass
            for _gname, _gids in groups.items():
                _acc = []
                for j in _gids:
                    v = V[j]
                    im = cv2.imread(f'{HERE}/{a.dir}/images/{v["i"]:05d}.jpg')
                    mkh = cv2.imread(f'{HERE}/{a.dir}/masks/{v["i"]:05d}.png', 0)
                    if im is None:
                        continue
                    if W != v['_W']:
                        im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
                        mkh = cv2.resize(mkh, (W, H), interpolation=cv2.INTER_NEAREST)
                    E = torch.eye(4, device=dev)
                    E[:3, :3] = torch.tensor(v['R'], dtype=torch.float32)
                    E[:3, 3] = torch.tensor(v['T'], dtype=torch.float32)
                    _acc.append((E[None], im[:, :, ::-1].astype(np.float32) / 255.0,
                                 (mkh > 127), v))
                probe_sets[_gname] = _acc
        probe = Probe(log, dev, Kt, W, H,
                      dump_dir=(os.path.join(a.metrics_dir, 'probe_png')
                                if a.probe_png else None))
    strat.check_sanity(params, optz)
    st = strat.initialize_state(scene_scale=scene_scale)

    print(f'  chunk {ci:02d}  s {c0:6.0f}..{c1:6.0f} m   {len(sel):4d} views   '
          f'{N:8,d} seeds (dog -{ndog:,})   support {100*cov:.0f}%', flush=True)

    # ---- mid-chunk resume --------------------------------------------------
    # Chunk-level resume alone costs a whole chunk on a crash: 1.3 h for R5,
    # potentially 3 h for R6b. Restore the full optimiser state -- Adam moments
    # included -- or the run silently restarts cold and the loss curve shows a
    # discontinuity that is easy to mistake for a real effect.
    it_start = 0
    ck_stem = f'{_P(a.out)}/ckpt_{ci:03d}'
    ck_slot = 'a'
    fp = None
    if a.ckpt_every > 0:
        from splat_metrics import config_fingerprint, load_checkpoint, save_checkpoint
        fp = config_fingerprint(a, {'c0': float(c0),
                                    'c1': (float(c1) if np.isfinite(c1) else None),
                                    'n_sel': int(len(sel))})
        got = load_checkpoint(ck_stem, fp)
        if got is not None:
            blob, path = got
            with torch.no_grad():
                for k, v in blob['params'].items():
                    params[k].data = v.to(dev)
            for k in optz:
                if k in blob['opt']:
                    optz[k].load_state_dict(blob['opt'][k])
            opt_pose.load_state_dict(blob['opt_pose'])
            opt_app.load_state_dict(blob['opt_app'])
            with torch.no_grad():
                for k, v in blob['extra'].items():
                    if k == 'p_rot': p_rot.data = v.to(dev)
                    elif k == 'p_tr': p_tr.data = v.to(dev)
                    elif k == 'a_gain': a_gain.data = v.to(dev)
                    elif k == 'a_bias': a_bias.data = v.to(dev)
            for k, v in blob['strategy'].items():
                if k in st:
                    st[k] = v.to(dev) if hasattr(v, 'to') else v
            try:
                torch.set_rng_state(blob['rng_torch'])
                if blob.get('rng_cuda') is not None:
                    torch.cuda.set_rng_state_all(blob['rng_cuda'])
            except Exception:
                pass
            it_start = int(blob['it']) + 1
            print(f'  chunk {ci:02d}  RESUMED from {os.path.basename(path)} '
                  f'at iteration {it_start}/{a.iters}', flush=True)
            if log is not None:
                log.write('resume', chunk=ci, it=it_start, path=path,
                          fingerprint=fp)

    t0 = time.time()
    live_a = np.asarray(live)
    order = live_a[np.random.default_rng(ci).permutation(len(live_a))]
    for it in range(it_start, a.iters):
        i = int(order[it % len(order)])
        if it % len(order) == 0 and it:
            order = live_a[np.random.default_rng(ci + it).permutation(len(live_a))]
        gt = gts[i].to(dev, non_blocking=True).float().div(255)[None]
        mk = msks[i].to(dev, non_blocking=True).bool()[None, None]
        om = (omsks[i].to(dev, non_blocking=True).bool()[None, None]
              if a.outside_w > 0 else None)
        dp = deps[i].to(dev, non_blocking=True).float()[None]

        vm = se3_delta(p_rot[i:i + 1], p_tr[i:i + 1]) @ vm0[i:i + 1]
        shd = min(a.sh_degree, it // max(a.sh_every, 1))
        cols = torch.cat([params['sh0'], params['shN']], 1)
        out, alpha, info = rasterization(
            params['means'], F.normalize(params['quats'], dim=-1),
            torch.exp(params['scales']), torch.sigmoid(params['opacities']),
            cols, vm, Kt, W, H, sh_degree=shd, render_mode='RGB+ED',
            packed=PACKED[0], absgrad=True, near_plane=0.2, far_plane=a.far,
            rasterize_mode=a.rasterize_mode, eps2d=float(a.eps2d),
            with_eval3d=bool(a.eval3d))
        strat.step_pre_backward(params, optz, st, it, info)
        rgbp = out[..., :3].permute(0, 3, 1, 2)
        dpt = out[..., 3]
        # One path for every grid size: interpolating a 1x1 grid IS a constant,
        # so G=1 reproduces the original global gain/bias exactly. A special case
        # for G=1 only invites the shape bug it caused the first time.
        _g = F.interpolate(a_gain[i:i + 1], size=(H, W), mode='bilinear',
                           align_corners=False)
        _b = F.interpolate(a_bias[i:i + 1], size=(H, W), mode='bilinear',
                           align_corners=False)
        rgbp = rgbp * torch.exp(_g) + _b

        m3 = mk.expand(-1, 3, -1, -1)
        nval = m3.sum().clamp(min=1)
        l1 = ((rgbp - gt).abs() * m3).sum() / nval
        lss = 1 - ssim(rgbp * m3, gt * m3,
                       valid=mk.float() if a.ssim_masked else None)
        dm = (dp > 0.1) & mk[:, 0]
        ld = ((dpt - dp).abs() * dm).sum() / dm.sum().clamp(min=1)
        l1o = torch.zeros((), device=dev)
        if om is not None:
            o3 = om.expand(-1, 3, -1, -1)
            nout = o3.sum().clamp(min=1)
            l1o = ((rgbp - gt).abs() * o3).sum() / nout
        loss = (1 - a.ssim_w) * l1 + a.ssim_w * lss + a.depth_w * ld \
            + a.outside_w * l1o \
            + a.app_reg * (a_gain[i].pow(2).mean() + a_bias[i].pow(2).mean())

        loss.backward()
        prewarm = it < a.pose_prewarm
        if log is not None and (it + 1) % a.grad_every == 0:
            log.grads(ci, it, params)
        for o in optz.values():
            if not prewarm:
                o.step()
            o.zero_grad(set_to_none=True)
        if sched is not None and not prewarm:
            sched.step()
        with torch.no_grad():
            # Needles. A gaussian stretched over metres shows up as a starburst
            # across the frame; nothing real here is bigger than a paving slab,
            # and gsplat's own prune_scale3d threshold (0.1 x scene_scale =
            # ~3.7 m on a 60 m chunk) is far too loose to catch them.
            params['scales'].data.clamp_(max=math.log(a.max_scale))
            # --max_scale bounds only the LARGEST axis, so it cannot catch a
            # needle, which is made by the SMALLEST axis collapsing. A1 showed
            # this directly: antialiasing halved the 1st-percentile minor axis
            # (0.000376 -> 0.000200 m) and more than doubled the >50:1
            # population (3.00% -> 6.84%), while every max axis stayed legally
            # under 0.07 m. Bound the RATIO per gaussian instead of imposing a
            # global floor -- a floor at max_scale/50 would move more than half
            # of all gaussians, since the median minor axis is 0.0013 m.
            # Surfel init starts every gaussian at 1/--thin = 10:1, so any
            # ratio above ~10 leaves the initialisation untouched.
            if a.max_aniso > 0:
                _s = params['scales'].data
                _mx = _s.max(dim=1, keepdim=True).values
                _s.clamp_(min=_mx - math.log(a.max_aniso))
        if n_r1 and p_rot.grad is not None:
            # one Adam group, two effective rates: scale the gradient per view
            p_rot.grad.mul_(_lr_scale[0][:, None])
            p_tr.grad.mul_(_lr_scale[1][:, None])
        if it >= a.pose_warmup or it < a.pose_prewarm:
            opt_pose.step(); opt_app.step()
        opt_pose.zero_grad(set_to_none=True); opt_app.zero_grad(set_to_none=True)
        if not prewarm:
            strat.step_post_backward(params, optz, st, it, info,
                                     packed=PACKED[0])
        # gsplat 1.5.3 can never run its own opacity reset. Its guard reads
        #     if step % self.reset_every == 0 & step > 0:
        # and `&` binds tighter than `==` in Python, so it parses as the chained
        # comparison (step % reset_every) == (0 & step) > 0. `0 & step` is always 0,
        # so the whole thing reduces to (step % reset_every == 0) and (0 > 0) --
        # identically False. Verified by enumeration: reset_every=1500 fires at []
        # where it should fire at [1500, 3000, 4500]. So we do the reset ourselves.
        if (a.reset_every > 0 and it > 0 and (it + 1) % a.reset_every == 0
                and (it + 1) < int(a.iters * 0.75)):
            if log is not None:
                with torch.no_grad():
                    _o = torch.sigmoid(params['opacities']).detach().float().reshape(-1)
                    _q = torch.tensor([.05, .25, .5, .75, .95], device=_o.device)
                    _pre = torch.quantile(_o[::max(1, _o.numel() // 4_000_000)],
                                          _q).cpu().numpy().tolist()
                    _above = float((_o > strat.prune_opa * 2.0).float().mean())
            reset_opa(params=params, optimizers=optz, state=st,
                      value=strat.prune_opa * 2.0)
            nreset += 1
            if log is not None:
                log.safe('opacity_reset', lambda: _reset_rec(
                    log, ci, it, params, strat, _pre, _above))

        if probe is not None and (it % a.probe_every == 0 or it == a.iters - 1):
            log.safe('probe', _run_probes, log, probe, ci, it, params, Kt, W, H,
                     vm0, p_rot, p_tr, a_gain, a_bias, gts, msks, pmsks,
                     probe_sets, a, dev)

        if log is not None:
            # Kept on the GPU and transferred once per flush: one sync per
            # metrics_every iterations instead of one per iteration, so the
            # measurement does not distort the timing it is measuring.
            log.iter_push(it, torch.stack([
                l1.detach(), lss.detach(), ld.detach(), loss.detach(),
                torch.tensor(float(len(params['means'])), device=dev),
                l1o.detach(),
            ]), {'chunk': ci, 'view': int(sel[i]), 'wall': time.time() - t0})
            if (it + 1) % a.metrics_every == 0 or it == a.iters - 1:
                log.iter_flush(['l1', 'dssim', 'depth', 'total', 'n_gs', 'l1_outside'])
            if (it + 1) % a.dist_every == 0 or it == a.iters - 1:
                log.distributions(ci, it, params)
                log.memory(ci, it)
                log.safe('posedelta', _pose_delta, log, ci, it,
                         p_tr, p_rot, run_of)
                log.safe('lr', log.write, 'lr', chunk=ci, it=int(it),
                         lr_means=float(optz['means'].param_groups[0]['lr']))

        if a.ckpt_every > 0 and (it + 1) % a.ckpt_every == 0 and it < a.iters - 1:
            _, _dt = save_checkpoint(
                ck_stem, ck_slot, it, ci, params, optz, opt_pose, opt_app,
                {'p_rot': p_rot, 'p_tr': p_tr, 'a_gain': a_gain, 'a_bias': a_bias},
                st, fp, log)
            ck_slot = 'b' if ck_slot == 'a' else 'a'   # alternate, never clobber
            t0 += _dt                                   # do not bill checkpoint time

        if (it + 1) % a.log_every == 0 or it == a.iters - 1:
            el = time.time() - t0
            print(f'    {it+1:6d}/{a.iters}  L1 {l1.item():.4f}  D {ld.item():.3f}  '
                  f'{len(params["means"]):8,d} gs  {el:5.0f}s  '
                  f'ETA {hms(el/(it+1)*(a.iters-it-1))}', flush=True)

    # ---- export: core only, so chunks tile without overlapping -------------
    with torch.no_grad():
        mu = params['means'].detach().cpu().numpy()
        s_g, _ = project_to_path(mu.astype(np.float64), cs, s_cam_all)
        core = (s_g >= c0) & (s_g < c1)
        op = torch.sigmoid(params['opacities']).detach().cpu().numpy()
        core &= op > a.export_opa
        out = dict(
            means=mu[core].astype(np.float32),
            scales=params['scales'].detach().cpu().numpy()[core].astype(np.float16),
            quats=F.normalize(params['quats'], dim=-1).detach().cpu().numpy()[core].astype(np.float16),
            opacities=params['opacities'].detach().cpu().numpy()[core].astype(np.float16),
            sh0=params['sh0'].detach().cpu().numpy()[core].astype(np.float16),
            shN=params['shN'].detach().cpu().numpy()[core].astype(np.float16),
            c0=c0, c1=c1, sh_degree=a.sh_degree)
        np.savez(f'{_P(a.out)}/chunk_{ci:03d}.npz', **out)
    if log is not None:
        log.iter_flush(['l1', 'dssim', 'depth', 'total', 'n_gs'])
        log.phase_end(f'train_{ci:03d}', chunk=ci)
        log.write('chunk_end', chunk=ci, n_exported=int(core.sum()),
                  n_total=int(len(mu)), n_resets=int(nreset),
                  dur=float(time.time() - t0))
    for _sl in ('a', 'b'):
        _cp = f'{ck_stem}_{_sl}.pt'
        if os.path.exists(_cp):
            os.remove(_cp)
    print(f'    exported {int(core.sum()):,} of {len(mu):,} gaussians '
          f'(core {c0:.0f}..{c1:.0f} m)  [{hms(time.time()-t0)}]', flush=True)
    # refined poses are worth keeping: they say how far off the track was
    # a_gain / a_bias were learned and then discarded, which made it impossible
    # to reproduce a training-time image post hoc: any later render omits the
    # per-image exposure the model was fitted under. Keep them.
    np.savez(f'{_P(a.out)}/pose_{ci:03d}.npz',
             views=sel, rot=p_rot.detach().cpu().numpy(),
             tr=p_tr.detach().cpu().numpy(),
             a_gain=a_gain.detach().cpu().numpy(),
             a_bias=a_bias.detach().cpu().numpy(),
             views_held=sel_held)
    del params, optz, gts, msks, deps
    torch.cuda.empty_cache()
    return int(core.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='splat2')
    ap.add_argument('--pcd', default='hudson_run2_clean3.pcd')
    ap.add_argument('--out', default='splat_out')
    ap.add_argument('--chunk', type=float, default=60.0)
    ap.add_argument('--overlap', type=float, default=15.0)
    ap.add_argument('--radius', type=float, default=30.0, help='seed dist from path')
    ap.add_argument('--seed_voxel', type=float, default=0.022)
    ap.add_argument('--max_seed', type=int, default=4_000_000)
    ap.add_argument('--iters', type=int, default=5000)
    ap.add_argument('--sh_degree', type=int, default=2)
    ap.add_argument('--sh_every', type=int, default=1200)
    ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--height', type=int, default=720)
    ap.add_argument('--ssim_w', type=float, default=0.2)
    ap.add_argument('--depth_w', type=float, default=0.08)
    ap.add_argument('--lr_means', type=float, default=5e-5)
    ap.add_argument('--knn', type=int, default=9)
    ap.add_argument('--thin', type=float, default=0.12)
    ap.add_argument('--init_opa', type=float, default=0.8)
    ap.add_argument('--pose_lr', type=float, default=2e-5)
    ap.add_argument('--pose_warmup', type=int, default=800)
    ap.add_argument('--app_lr', type=float, default=1e-3)
    ap.add_argument('--app_reg', type=float, default=1e-3)
    ap.add_argument('--support_dilate', type=int, default=15)
    ap.add_argument('--jump_win', type=int, default=5)
    ap.add_argument('--disc_rel', type=float, default=0.06)
    ap.add_argument('--band', type=int, default=25,
                    help='px cut back from a silhouette or sky edge')
    ap.add_argument('--disc', type=float, default=100.0,
                    help='metres of depth jump that counts as a silhouette')
    ap.add_argument('--export_opa', type=float, default=0.02)
    ap.add_argument('--reset_every', type=int, default=0,
                    help='iterations between opacity resets; 0 = never')
    ap.add_argument('--far', type=float, default=120.0)
    ap.add_argument('--min_views', type=int, default=12)
    ap.add_argument('--min_core', type=int, default=10)
    ap.add_argument('--max_scale', type=float, default=0.15)
    ap.add_argument('--max_aniso', type=float, default=0.0,
                    help='cap each gaussian max_axis/min_axis at this ratio. 0 '
                         'disables (the previous behaviour). --max_scale bounds '
                         'only the largest axis and so cannot stop a needle.')
    ap.add_argument('--only', type=int, default=-1)
    ap.add_argument('--first', type=int, default=-1)
    ap.add_argument('--log_every', type=int, default=500)
    ap.add_argument('--metrics_dir', default='',
                    help='write crash-safe JSONL metrics here; empty = no metrics')
    ap.add_argument('--run_id', default='', help='run id stamped into every record')
    ap.add_argument('--metrics_every', type=int, default=10,
                    help='flush buffered per-iteration scalars every N iterations')
    ap.add_argument('--dist_every', type=int, default=250,
                    help='opacity/scale/anisotropy distribution snapshot cadence')
    ap.add_argument('--eval3d', type=int, default=0,
                    help='gsplat with_eval3d: evaluate the gaussian response in 3D\n'
                         'world space instead of the 2D image-space affine\n'
                         'approximation. Removes projection error that grows toward\n'
                         'the frame edges (37.5 deg half-FOV here). Must match\n'
                         'between training and rendering.')
    ap.add_argument('--app_grid', type=int, default=1,
                    help='per-image appearance as a GxG spatial field instead of '
                         'one gain/bias for the whole frame. 1 = current '
                         'behaviour. 8 lets a moving shadow be absorbed as '
                         'appearance rather than fought as geometry.')
    ap.add_argument('--ssim_masked', type=int, default=0,
                    help='average D-SSIM only over supervised pixels. Without '
                         'this, masked pixels score exactly 1.0 and scale the '
                         'effective D-SSIM weight by the support coverage '
                         '(0.136 instead of 0.20), unevenly across the map.')
    ap.add_argument('--ckpt_every', type=int, default=0,
                    help='write a resumable mid-chunk checkpoint every N '
                         'iterations (0 = off). ~1.7 GiB each, two rotating '
                         'slots, temp-then-rename so a crash mid-write leaves '
                         'the previous one intact. Only resumed by a run whose '
                         'configuration fingerprint matches.')
    ap.add_argument('--lr_decay', type=float, default=1.0,
                    help='final/initial ratio for the MEANS learning rate, decayed '
                         'exponentially over the run. 1.0 = constant (what every '
                         'run so far used). 0.01 is the stock 3DGS 100x decay.')
    ap.add_argument('--rasterize_mode', default='classic',
                    choices=['classic', 'antialiased'],
                    help="gsplat dilates every projected gaussian by eps2d=0.3. "
                         "'classic' does not compensate, so small gaussians render "
                         "larger than they are -- a render-time blur sitting on top "
                         "of the high-frequency deficit we are trying to fix. "
                         "'antialiased' applies Mip-Splatting's opacity "
                         "compensation rho=sqrt(detS/det(S+eps I)). Must match "
                         "between training and rendering.")
    ap.add_argument('--outside_w', type=float, default=0.0,
                    help='weight on a photometric L1 term for pixels OUTSIDE the '
                         'LiDAR support mask (sky, river, skyline). 0 reproduces '
                         'the current behaviour, where 40-55%% of every frame '
                         'carries no gradient and renders as a synthetic gradient.')
    ap.add_argument('--eps2d', type=float, default=0.3,
                    help="gsplat dilates every projected gaussian's 2D covariance "
                         "by this many pixels for numerical stability, and it is a "
                         "HARD FLOOR on how sharp any gaussian can render. The "
                         "campaign fixed the COMPENSATION for it (--rasterize_mode "
                         "antialiased, +13.13%%) but never questioned the amount. "
                         "0.3 is gsplat's default and has never been varied here. "
                         "Lower = sharper, at some risk of instability and aliasing; "
                         "the antialiased opacity compensation rho = "
                         "sqrt(detS/det(S+eps I)) adapts to whatever value is used.")
    ap.add_argument('--grow_grad2d', type=float, default=8e-4,
                    help="image-plane gradient above which a gaussian is cloned. "
                         "gsplat's default is 2e-4, but that is for absgrad=False; "
                         "with absgrad=True (which we use) gsplat recommends raising "
                         "it, and 8e-4 sits at the top of the recommended band. "
                         "Never varied in this project despite being the primary "
                         "control over WHERE detail gets added. Lower = densify more "
                         "aggressively where the render disagrees with the photo.")
    ap.add_argument('--grow_scale3d', type=float, default=0.01,
                    help='split a gaussian whose largest axis exceeds this times '
                         'scene_scale (~45 m here). The 0.01 default means 0.45 m, '
                         'which --max_scale makes unreachable, so splitting never '
                         'fires. 0.0005 gives a 2.25 cm threshold.')
    ap.add_argument('--pose_lr_run1', type=float, default=2e-4,
                    help='pose learning rate for views tagged run=1, which carry '
                         'residual registration error; 10x the run2 rate by default')
    ap.add_argument('--pose_prewarm', type=int, default=0,
                    help='iterations of POSE-ONLY optimisation at the start of a '
                         'chunk: gaussians and densification frozen, only cameras '
                         'move. Lets run1 cameras settle before they can drag the '
                         'geometry with them.')
    ap.add_argument('--probe_every', type=int, default=500,
                    help='render the fixed probe views every N iterations; this is '
                         'the only source of quality-vs-iteration curves')
    ap.add_argument('--probe_n', type=int, default=8)
    ap.add_argument('--probe_png', type=int, default=1,
                    help='also dump probe renders as PNG so the iteration axis '
                         'has pixels on it, not only scalars')
    ap.add_argument('--split', default='',
                    help='path to split.json from make_split.py; without it every '
                         'metric is a training metric')
    ap.add_argument('--grad_every', type=int, default=100,
                    help='gradient-norm snapshot cadence')
    ap.add_argument('--no_dog', action='store_true', help='skip robodog removal')
    a = ap.parse_args()

    a._split = None
    if a.split:
        a._split = json.load(open(a.split))
        print(f"  split: train {a._split['counts']['train']}  "
              f"test {a._split['counts']['test']}  "
              f"block {a._split['counts']['block_test']}  "
              f"(sha {a._split.get('sha256_16','?')})", flush=True)

    RMODE[0] = a.rasterize_mode
    E3D[0] = int(a.eval3d)
    PACKED[0] = not int(a.eval3d)
    EPS2D[0] = float(a.eps2d)

    log = None
    if a.metrics_dir:
        from splat_metrics import MetricLogger
        log = MetricLogger(a.metrics_dir, a.run_id or os.path.basename(a.out))
        log.manifest(a)
        print(f'  metrics -> {a.metrics_dir}/train.jsonl  '
              f'(session {log.session})', flush=True)

    os.makedirs(f'{_P(a.out)}', exist_ok=True)
    dev = 'cuda'
    meta = json.load(open(f'{HERE}/{a.dir}/cameras.json'))
    V = meta['views']
    for v in V:
        v['_K'] = meta['K']; v['_W'] = meta['w']; v['_H'] = meta['h']
    cs = np.array([v['c'] for v in V])
    # Arc length defines the chunks. Deriving it from consecutive camera centres
    # is only valid when the views trace ONE path in order. A merged run1+run2
    # set is sorted by arc length, so consecutive views alternate between two
    # lines 3.15 m apart, and the cumulative sum adds that lateral hop at every
    # step: measured 7301 m for a 1142 m path, a 6.39x inflation. The trainer
    # would then cut ~121 chunks of 9.4 real metres instead of 19 of 60 m, and
    # R6a/R6b would each have burned 23-46 h producing that.
    # cameras.json already carries the correct arc length per view -- make_merged
    # projects every run1 camera onto run2's polyline and stores run2's `s` --
    # so prefer it, and fall back only if it is absent.
    if all('s' in v for v in V):
        s_cam = np.array([float(v['s']) for v in V], dtype=float)
        if np.any(np.diff(s_cam) < 0):
            order = np.argsort(s_cam, kind='stable')
            V = [V[i] for i in order]
            cs = cs[order]
            s_cam = s_cam[order]
        _derived = path_arclen(cs)[-1]
        if _derived > 1.5 * max(s_cam[-1], 1e-9):
            print(f'  NOTE: centre-derived arc length {_derived:.0f} m vs '
                  f'{s_cam[-1]:.0f} m from cameras.json -- using the file '
                  f'(multi-path view set)', flush=True)
    else:
        s_cam = path_arclen(cs)
    total = s_cam[-1]
    print(f'  {len(V)} views over {total:.0f} m', flush=True)

    sph = None
    sp = f'{HERE}/{a.dir}/dog_spheres.json'
    if os.path.exists(sp) and not a.no_dog:
        S = json.load(open(sp))
        sph = (np.array([s['c'] for s in S]), np.array([s['r'] for s in S]),
               np.array([s['gz'] for s in S]))
        print(f'  {len(S)} robodog spheres will be cut from the seeds', flush=True)

    print('  loading cloud ...', flush=True)
    from view3d import load as load_pcd
    xyz, rgb = load_pcd(f'{HERE}/{a.pcd}', -1e9, 1e9)
    print(f'\n  {len(xyz):,} points; projecting onto the path ...', flush=True)
    if log is not None:
        log.phase_start('project_cloud')
    t0 = time.time()
    s_pt, d_pt = project_to_path(xyz.astype(np.float64), cs, s_cam)
    if log is not None:
        log.phase_end('project_cloud', n_points=int(len(xyz)))
    print(f'  done ({hms(time.time()-t0)})', flush=True)
    cloud = (xyz, rgb, s_pt, d_pt)

    edges = np.arange(0, total + a.chunk, a.chunk).astype(float)
    # The last camera almost never lands on a chunk boundary, so the final bin
    # holds a handful of views, falls under --min_core, and is skipped. That
    # leaves every gaussian past the last trained core owned by NOBODY: export
    # keeps only c0 <= s_g < c1, so geometry ahead of the final camera is
    # dropped by every chunk and the tail of the fly-through renders as empty
    # sky. Merge the short tail back into the previous chunk, then let that
    # chunk own everything to the end of the scene.
    while (len(edges) > 2 and
           int(((s_cam >= edges[-2]) & (s_cam < edges[-1])).sum()) < a.min_core):
        edges = np.delete(edges, -2)
    edges[-1] = np.inf
    tt = time.time(); ntot = 0
    for ci in range(len(edges) - 1):
        if a.only >= 0 and ci != a.only:
            continue
        if a.first >= 0 and ci >= a.first:
            break
        if os.path.exists(f'{_P(a.out)}/chunk_{ci:03d}.npz'):
            print(f'  chunk {ci:02d}  already done -- skipped', flush=True)
            continue
        n = train_chunk(a, ci, float(edges[ci]), float(edges[ci + 1]),
                        V, cs, s_cam, cloud, sph, dev, log=log)
        ntot += n or 0
        print(f'  == {ntot:,} gaussians so far, {hms(time.time()-tt)} elapsed ==\n',
              flush=True)
    if log is not None:
        log.write('run_end', total_gaussians=int(ntot),
                  dur=float(time.time() - tt))
        log.close()
    print(f'  TOTAL {ntot:,} gaussians in {hms(time.time()-tt)}', flush=True)


if __name__ == '__main__':
    main()
