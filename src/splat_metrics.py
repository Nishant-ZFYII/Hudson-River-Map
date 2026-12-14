#!/usr/bin/env python3
"""Crash-safe, append-only metric logging for long splat training runs.

DESIGN CONSTRAINTS
  - A run is 23-50 hours. It must survive a kill -9 with zero loss of prior records,
    so everything is line-delimited JSON appended and periodically fsynced. A partial
    final line is the only possible damage and the reader tolerates it.
  - The trainer is resumable (it skips chunks whose .npz already exists). Metrics must
    therefore never be double counted. Every record carries a monotonically increasing
    `seq` and a `session` id, so a resume starts a new session and analysis can either
    concatenate sessions or keep the last one per chunk.
  - Logging must not distort the thing it measures. Per-iteration scalars live on the
    GPU in a small buffer and are transferred ONCE per flush, so we pay one
    synchronisation per `every` iterations rather than one per iteration.
"""
import functools, json, os, socket, subprocess, sys, time
import traceback

import numpy as np
import torch


def _sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True,
                              timeout=20).stdout.strip()
    except Exception:
        return ''


class MetricLogger:
    def __init__(self, out_dir, run, session=None, flush_every=50):
        os.makedirs(out_dir, exist_ok=True)
        self.dir = out_dir
        self.run = run
        self.session = session or f'{int(time.time())}_{os.getpid()}'
        self.seq = 0
        self.flush_every = flush_every
        self._n = 0
        self.f = open(os.path.join(out_dir, 'train.jsonl'), 'a', buffering=1)
        self.buf = []          # list of (it, tensor_stack, extras)
        self._phase_t = {}
        self.fails = {}        # site -> count; logging must never kill the run

    # ------------------------------------------------------------ failsafe --
    def safe(self, site, fn, *args, **kw):
        """Run an instrumentation call; never let it propagate.

        A 23-50 hour run must not die because a metric raised. torch.quantile,
        for instance, refuses tensors above ~16 M elements -- reachable here --
        and a single unguarded call would end the run at hour 19.
        """
        try:
            return fn(*args, **kw)
        except Exception as e:
            n = self.fails.get(site, 0) + 1
            self.fails[site] = n
            if n <= 3:
                try:
                    self.write('instr_fail', site=site, count=n,
                               err=repr(e)[:300],
                               tb=traceback.format_exc()[-600:])
                except Exception:
                    pass
            return None

    # ---------------------------------------------------------------- core --
    def write(self, kind, **kw):
        rec = {'kind': kind, 'seq': self.seq, 'run': self.run,
               'session': self.session, 't': time.time(),
               'tm': time.monotonic()}
        rec.update(kw)
        self.f.write(json.dumps(rec, default=_j) + '\n')
        self.seq += 1
        self._n += 1
        if self._n % self.flush_every == 0:
            self.f.flush()
            os.fsync(self.f.fileno())
        return rec

    def close(self):
        try:
            self.f.flush(); os.fsync(self.f.fileno()); self.f.close()
        except Exception:
            pass

    # ------------------------------------------------------------ manifest --
    def manifest(self, args, extra=None):
        """Everything needed to reproduce this run, captured once at start."""
        try:
            import gsplat
            gsv = getattr(gsplat, '__version__', '?')
        except Exception:
            gsv = '?'
        m = {
            'run': self.run, 'session': self.session,
            'argv': sys.argv, 'args': vars(args) if hasattr(args, '__dict__') else {},
            'cwd': os.getcwd(), 'host': socket.gethostname(), 'pid': os.getpid(),
            't_start': time.time(),
            'python': sys.version.split()[0],
            'torch': torch.__version__,
            'cuda': torch.version.cuda,
            'numpy': np.__version__,
            'gsplat': gsv,
            'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else '',
            'gpu_uuid': _sh("nvidia-smi --query-gpu=uuid --format=csv,noheader"),
            'driver': _sh("nvidia-smi --query-gpu=driver_version --format=csv,noheader"),
            'nvidia_smi': _sh('nvidia-smi -L'),
            'git_describe': _sh('git -C /home/asas_labs/hudson describe --always --dirty 2>/dev/null'),
            'script_sha': _sh("sha256sum /home/asas_labs/hudson/present/splat_train.py | cut -c1-16"),
        }
        if extra:
            m.update(extra)
        p = os.path.join(self.dir, f'manifest_{self.session}.json')
        with open(p, 'w') as f:
            json.dump(m, f, indent=1, default=_j)
        self.write('run_start', manifest=p, **{k: m[k] for k in
                                               ('gpu_name', 'driver', 'gsplat', 'torch')})
        return m

    # --------------------------------------------------------------- phase --
    def phase_start(self, name, **kw):
        self._phase_t[name] = time.time()
        self.write('phase_start', phase=name, **kw)

    def phase_end(self, name, **kw):
        t0 = self._phase_t.pop(name, None)
        self.write('phase_end', phase=name,
                   dur=(time.time() - t0) if t0 else None, **kw)

    # ----------------------------------------------------------- iteration --
    def iter_push(self, it, scalars, extras=None):
        """scalars: 1-D cuda tensor. Kept on device; transferred on flush only."""
        self.buf.append((it, scalars, extras or {}))

    def iter_flush(self, names):
        if not self.buf:
            return
        its = [b[0] for b in self.buf]
        stack = torch.stack([b[1] for b in self.buf]).detach().float().cpu().numpy()
        for k, (it, _, ex) in enumerate(self.buf):
            rec = {names[j]: float(stack[k, j]) for j in range(len(names))}
            rec.update(ex)
            self.write('iter', it=int(it), **rec)
        self.buf = []

    # ------------------------------------------------------- distributions --
    def distributions(self, chunk, it, params):
        with torch.no_grad():
            s = torch.exp(params['scales']).float()
            o = torch.sigmoid(params['opacities']).float().reshape(-1)
            srt, _ = torch.sort(s, dim=1)
            aniso = srt[:, 2] / srt[:, 0].clamp(min=1e-9)
            q = torch.tensor([.01, .05, .25, .5, .75, .95, .99, .999], device=s.device)
            LIM = 8_000_000      # torch.quantile refuses ~16M+; stay well clear

            def pct(x):
                x = x.float().reshape(-1)
                if x.numel() > LIM:
                    # deterministic stride subsample: percentiles of a 1-in-k
                    # sample of 4.7 M gaussians are accurate to far better than
                    # the precision we report, and this cannot raise.
                    x = x[::(x.numel() // LIM) + 1]
                return torch.quantile(x, q).cpu().numpy().tolist()
            # histograms give the full shape, not just order statistics
            ah = torch.histc(torch.log10(aniso.clamp(1, 1e4)), 60, 0, 4).cpu().numpy()
            oh = torch.histc(o, 50, 0, 1).cpu().numpy()
            sh = torch.histc(torch.log10(srt[:, 2].clamp(1e-4, 1)), 60, -4, 0).cpu().numpy()
            qn = params['quats'].detach().float().norm(dim=-1)
            self.write('dist', chunk=chunk, it=int(it), n_gs=int(s.shape[0]),
                       quat_norm_pct=pct(qn),
                       frac_quat_degenerate=float((qn < 1e-3).float().mean()),
                       n_nonfinite_means=int((~torch.isfinite(
                           params['means'].detach())).any(1).sum()),
                       opacity_pct=pct(o), scale_min_pct=pct(srt[:, 0]),
                       scale_max_pct=pct(srt[:, 2]), aniso_pct=pct(aniso),
                       frac_needle_50=float((aniso > 50).float().mean()),
                       frac_needle_100=float((aniso > 100).float().mean()),
                       frac_faint_0p1=float((o < 0.1).float().mean()),
                       frac_faint_0p3=float((o < 0.3).float().mean()),
                       frac_solid_0p7=float((o > 0.7).float().mean()),
                       mean_opacity=float(o.mean()),
                       aniso_hist=ah.tolist(), opacity_hist=oh.tolist(),
                       scale_max_hist=sh.tolist())

    # ------------------------------------------------------------ gradient --
    def grads(self, chunk, it, params):
        with torch.no_grad():
            g = {}
            for k, v in params.items():
                if v.grad is not None:
                    g[f'gnorm_{k}'] = float(v.grad.detach().float().norm())
            if g:
                self.write('grad', chunk=chunk, it=int(it), **g)

    # -------------------------------------------------------------- memory --
    def memory(self, chunk, it):
        if not torch.cuda.is_available():
            return
        self.write('mem', chunk=chunk, it=int(it),
                   alloc_mib=torch.cuda.memory_allocated() / 2**20,
                   reserved_mib=torch.cuda.memory_reserved() / 2**20,
                   max_alloc_mib=torch.cuda.max_memory_allocated() / 2**20,
                   max_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)


def _j(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, torch.Tensor): return o.detach().cpu().tolist()
    return str(o)


def instrument_strategy(strat, log, chunk_ref):
    """Wrap gsplat's grow/prune so we record EXACT densification counts.

    DefaultStrategy.step_post_backward computes n_dupli/n_split/n_prune and then
    discards them unless verbose printing is on. Counting the change in gaussian
    count cannot separate the three, and the three tell very different stories:
    clone = under-reconstruction, split = over-reconstruction, prune = cleanup.
    """
    grow, prune = strat._grow_gs, strat._prune_gs

    def grow_wrapped(params, optimizers, state, step):
        before = len(params['means'])
        nd, ns = grow(params, optimizers, state, step)
        log.write('refine_grow', chunk=chunk_ref[0], it=int(step),
                  n_dupli=int(nd), n_split=int(ns),
                  n_before=int(before), n_after=int(len(params['means'])))
        return nd, ns

    def prune_wrapped(params, optimizers, state, step):
        before = len(params['means'])
        np_ = prune(params, optimizers, state, step)
        log.write('refine_prune', chunk=chunk_ref[0], it=int(step),
                  n_prune=int(np_), n_before=int(before),
                  n_after=int(len(params['means'])))
        return np_

    strat._grow_gs = grow_wrapped
    strat._prune_gs = prune_wrapped
    return strat


class Probe:
    """Fixed-view quality probe, evaluated periodically DURING training.

    This is the only way to get quality-as-a-function-of-iteration. Everything
    computed after a run finishes is a single point; the convergence question --
    "did 15,000 iterations actually need 15,000?" -- cannot be answered from end
    points, and re-running at 2k/4k/8k to find out costs more GPU than probing.

    Two disjoint sets are probed: views the chunk TRAINS on, and views held out
    of it. The gap between the two curves is the over-fitting signal, and it is
    the number that says whether more iterations are still buying generalisation
    or merely memorising.

    Probe time is measured and reported separately so it can be subtracted from
    the training timer -- otherwise the probe inflates the very cost figures the
    run exists to produce.
    """

    def __init__(self, log, dev, K, W, H, dump_dir=None, max_dump=8):
        self.log, self.dev, self.K, self.W, self.H = log, dev, K, W, H
        self.dump_dir = dump_dir
        self.max_dump = max_dump
        self.total_s = 0.0
        self.n_calls = 0

    def run(self, tag, chunk, it, views, render_fn, gt_fn, mask_fn=None):
        """views: list of (local_index, view_dict). render_fn(idx)->(rgb,alpha)."""
        if not views:
            return None
        t0 = time.time()
        import numpy as _np
        ps, ss, b1, b2, cov, alpha_out = [], [], [], [], [], []
        dumped = 0
        for k, (li, v) in enumerate(views):
            try:
                ren, alp = render_fn(li)
            except Exception:
                continue
            gt = gt_fn(li)
            if ren is None or gt is None:
                continue
            m = mask_fn(li) if mask_fn else None
            valid = (alp > 0.9)
            if m is not None:
                # alpha OUTSIDE the support mask is the only falsifiable bloom
                # metric: bloom lives precisely in the pixels every masked
                # metric throws away.
                outside = (~m) & (alp > 0.05)
                alpha_out.append(float(alp[~m].mean()) if (~m).any() else 0.0)
                valid = valid & m
            if valid.sum() < 5000:
                continue
            e = ((ren - gt) ** 2)[valid]
            ps.append(float(10 * _np.log10(1.0 / max(float(e.mean()), 1e-12))))
            cov.append(float(valid.mean()))
            lr = ren @ _np.array([0.299, 0.587, 0.114], _np.float32)
            lg = gt @ _np.array([0.299, 0.587, 0.114], _np.float32)
            import cv2 as _cv
            for sig, acc in ((1.0, b1), (2.0, b2)):
                br = (_cv.GaussianBlur(lr, (0, 0), sig)
                      - _cv.GaussianBlur(lr, (0, 0), sig * 2))[valid]
                bg = (_cv.GaussianBlur(lg, (0, 0), sig)
                      - _cv.GaussianBlur(lg, (0, 0), sig * 2))[valid]
                vr, vg = float(br.var()), float(bg.var())
                if vg > 1e-12 and vr > 1e-12:
                    rho = float(_np.corrcoef(br, bg)[0, 1])
                    acc.append(rho * rho * vr / vg)
            if self.dump_dir and dumped < self.max_dump:
                import os as _os
                d = _os.path.join(self.dump_dir, f'{tag}_c{chunk:03d}_it{it:06d}')
                _os.makedirs(d, exist_ok=True)
                _cv.imwrite(_os.path.join(d, f'{int(v["i"]):05d}.png'),
                            (_np.clip(ren, 0, 1) * 255).astype('uint8')[:, :, ::-1],
                            [int(_cv.IMWRITE_PNG_COMPRESSION), 3])
                dumped += 1
        dt = time.time() - t0
        self.total_s += dt
        self.n_calls += 1
        if not ps:
            return None
        rec = dict(kind=f'probe_{tag}', chunk=chunk, it=int(it), n=len(ps),
                   psnr=float(_np.mean(ps)), psnr_med=float(_np.median(ps)),
                   coverage=float(_np.mean(cov)),
                   b1_coh=float(_np.mean(b1)) if b1 else None,
                   b2_coh=float(_np.mean(b2)) if b2 else None,
                   alpha_outside_support=float(_np.mean(alpha_out)) if alpha_out else None,
                   probe_s=dt, probe_total_s=self.total_s, n_dumped=dumped)
        self.log.write(**{k: v for k, v in rec.items() if k != 'kind'},
                       kind=rec['kind'])
        return rec


# ---------------------------------------------------------------- checkpoints --
def config_fingerprint(a, extra=None):
    """Hash the settings that change what training DOES.

    A checkpoint may only be resumed by a run whose logic is identical. Things
    that affect the trajectory (iterations, learning rates, densification
    thresholds, loss weights, the view split) are included; things that only
    affect observation (metrics cadence, probe settings, output paths) are not,
    so changing how often we log does not invalidate hours of GPU time.
    """
    import hashlib
    keys = ('chunk', 'overlap', 'radius', 'seed_voxel', 'max_seed', 'iters',
            'sh_degree', 'sh_every', 'depth_w', 'ssim_w', 'lr_means', 'lr_decay',
            'pose_lr', 'pose_lr_run1', 'pose_warmup', 'pose_prewarm',
            'support_dilate', 'band', 'jump_win', 'disc', 'disc_rel',
            'max_scale', 'init_opa', 'thin', 'knn', 'export_opa', 'reset_every',
            'grow_scale3d', 'outside_w', 'rasterize_mode', 'eval3d', 'far',
            'app_lr', 'app_reg', 'dir', 'split', 'min_core', 'min_views',
            # Added 2026-12-10. These four change the training trajectory and
            # were NOT hashed: a checkpoint written by a run with masked D-SSIM
            # or the anisotropy clamp could be silently resumed by a run
            # without them. ssim_masked and max_aniso are two of the three
            # flags the shipped config is built on, so the omission covered
            # exactly the settings most likely to differ between restarts --
            # and R5 checkpoints every 1000 iterations across ~46 hours.
            'ssim_masked', 'max_aniso', 'app_grid', 'grow_grad2d')
    d = {k: getattr(a, k, None) for k in keys}
    if extra:
        d.update(extra)
    return hashlib.sha256(
        json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:16]


def save_checkpoint(path_stem, slot, it, chunk, params, optz, opt_pose, opt_app,
                    extra_tensors, strategy_state, fingerprint, log=None):
    """Write a resumable checkpoint to one of two rotating slots.

    Temp-then-rename: a crash mid-write leaves the PREVIOUS slot intact, so
    there is always at least one good checkpoint. Writing to alternating slots
    means even a crash during the rename cannot destroy both.
    """
    import torch as _t
    p = f'{path_stem}_{slot}.pt'
    tmp = p + '.tmp'
    blob = {
        'it': int(it), 'chunk': int(chunk), 'fingerprint': fingerprint,
        'params': {k: v.detach().cpu() for k, v in params.items()},
        'opt': {k: optz[k].state_dict() for k in optz},
        'opt_pose': opt_pose.state_dict(), 'opt_app': opt_app.state_dict(),
        'extra': {k: v.detach().cpu() for k, v in extra_tensors.items()},
        'strategy': {k: (v.detach().cpu() if hasattr(v, 'detach') else v)
                     for k, v in strategy_state.items()},
        'rng_torch': _t.get_rng_state(),
        'rng_cuda': _t.cuda.get_rng_state_all() if _t.cuda.is_available() else None,
        't': time.time(),
    }
    t0 = time.time()
    _t.save(blob, tmp)
    os.replace(tmp, p)
    dt = time.time() - t0
    if log is not None:
        log.write('checkpoint', chunk=int(chunk), it=int(it), slot=slot, path=p,
                  bytes=os.path.getsize(p), write_s=dt, fingerprint=fingerprint)
    return p, dt


def load_checkpoint(path_stem, fingerprint):
    """Return the newest valid checkpoint for this configuration, or None.

    A checkpoint from a DIFFERENT configuration is ignored rather than loaded:
    resuming an 8,000-iteration run from a 15,000-iteration one, or one trained
    with a different loss, would silently produce a model whose provenance is a
    lie.
    """
    import torch as _t
    best = None
    for slot in ('a', 'b'):
        p = f'{path_stem}_{slot}.pt'
        if not os.path.exists(p):
            continue
        try:
            blob = _t.load(p, map_location='cpu', weights_only=False)
        except Exception:
            continue                      # torn or corrupt: the other slot stands
        if blob.get('fingerprint') != fingerprint:
            continue
        if best is None or blob['it'] > best[0]['it']:
            best = (blob, p)
    return best
