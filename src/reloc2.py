#!/usr/bin/env python3
"""Register run1 into run2's frame with a DEGENERACY-AWARE point-to-plane solve.

WHY THE OBVIOUS APPROACH FAILS
------------------------------
run1 and run2 are each internally consistent -- run1's cloud projects into run1's
photographs exactly -- but the two LIO-SAM solutions do not share a frame. Measured
nearest-neighbour distance from run1 to run2 is 0.66-1.52 m against run2's own
0.0129 m point spacing, and the error does not grow with distance, so it is not simple
odometry drift that a single transform can absorb (global ICP gives 4.278 m / 2.445 deg
and buys almost nothing).

Piecewise local ICP then failed in a specific, instructive way: windows produced
"corrections" of 10-58 m while keeping inlier RMSE at 0.067 m. A 1 km straight
esplanade is nearly RANK DEFICIENT along its own axis -- the ground plane and the
railings are invariant under translation down the path, so sliding a window costs
almost nothing in residual. Neither RMSE nor ICP fitness can detect it, because a slid
solution genuinely fits as well as the correct one.

THE FIX
-------
Three things, all necessary:

1. ANISOTROPIC TIKHONOV PRIOR. We solve (J'WJ + Lambda) xi = J'Wr with Lambda built in
   a basis aligned to the local path direction, penalising translation ALONG the path
   far more than lateral/vertical. That is the only direction the data cannot
   constrain, so it is the only direction where the prior should dominate.

2. CONSTANT-VELOCITY PREDICTION. Window centres are 10 m apart and the drift field is
   smooth, so the previous two solutions predict the next to within centimetres. The
   prior pulls toward that prediction, not toward identity.

3. HUBER IRLS. Vegetation moved, pedestrians differ, and the two runs are 4 hours
   apart in sun angle. A least-squares fit would chase those; a robust one does not.

We also record the EIGENVALUE SPECTRUM of J'WJ per window. Its smallest eigenvalue,
and the direction of the corresponding eigenvector relative to the path, is a direct
measurement of the degeneracy -- and makes the failure diagnosable rather than
mysterious.

    ./splatenv/bin/python reloc2.py --step 10 --win 40 --out run1_reloc.npz
"""
import argparse, json, os, sys, time
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, '/home/asas_labs/hudson/present')
import calib_io as C

HERE = '/home/asas_labs/hudson/present'
R1 = '/home/asas_labs/hudson/maps/run1_M5/pointcloud_map.pcd'
R2 = f'{HERE}/hudson_run2_clean3.pcd'


def load_xyz(path):
    f = open(path, 'rb'); hdr = {}
    while True:
        L = f.readline().decode('ascii', 'replace').strip(); t = L.split()
        if not t: continue
        if t[0] == 'DATA':
            assert t[1] == 'binary', t[1]; break
        hdr[t[0]] = t[1:]
    n = int(hdr['POINTS'][0]); sizes = [int(x) for x in hdr['SIZE']]
    step = sum(sizes); off = {}; o = 0
    for nm, s in zip(hdr['FIELDS'], sizes): off[nm] = o; o += s
    out = np.empty((n, 3), np.float32); k = 0; CH = 8_000_000
    while k < n:
        m = min(CH, n - k)
        b = np.frombuffer(f.read(m * step), np.uint8).reshape(m, step)
        for i, nm in enumerate('xyz'):
            out[k:k + m, i] = b[:, off[nm]:off[nm] + 4].copy().view(np.float32).ravel()
        k += m
    return out


def voxel(p, v):
    k = np.floor(p / v).astype(np.int64)
    _, idx = np.unique(k[:, 0] * 73856093 ^ k[:, 1] * 19349663 ^ k[:, 2] * 83492791,
                       return_index=True)
    return p[idx]


def normals(p, k=16):
    tree = cKDTree(p)
    _, idx = tree.query(p, k=k, workers=-1)
    nb = p[idx] - p[idx].mean(1, keepdims=True)
    cov = np.einsum('nki,nkj->nij', nb, nb) / (k - 1)
    w, v = np.linalg.eigh(cov)
    n = v[:, :, 0]
    # planarity: how much the local patch really is a surface
    plan = (w[:, 1] - w[:, 0]) / np.maximum(w[:, 2], 1e-12)
    return n, plan, tree


def so3_exp(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    a = w / th
    Kx = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * (Kx @ Kx)


def solve_window(A, B, Bn, Bplan, Btree, T_init, T_anchor, e_path,
                 lam_along, lam_lat, lam_rot, thr_list, iters, huber,
                 min_plan=0.25, w_dir=8.0):
    """Robust point-to-plane with an anisotropic prior anchored at T_anchor."""
    # basis with e1 along the path
    e1 = e_path / max(np.linalg.norm(e_path), 1e-12)
    tmp = np.array([0.0, 0.0, 1.0])
    e2 = np.cross(e1, tmp); n2 = np.linalg.norm(e2)
    e2 = e2 / n2 if n2 > 1e-9 else np.array([0.0, 1.0, 0.0])
    e3 = np.cross(e1, e2)
    Rb = np.stack([e1, e2, e3], 1)                       # columns = basis vectors
    Lam_t = Rb @ np.diag([lam_along, lam_lat, lam_lat]) @ Rb.T
    Lam = np.zeros((6, 6))
    Lam[:3, :3] = lam_rot * np.eye(3)
    Lam[3:, 3:] = Lam_t

    T = T_init.copy()
    info = {}
    for thr in thr_list:
        for _ in range(iters):
            P = A @ T[:3, :3].T + T[:3, 3]
            d, idx = Btree.query(P, k=1, distance_upper_bound=thr, workers=-1)
            m = np.isfinite(d) & (idx < len(B))
            if m.sum() < 500:
                break
            keep = m.copy()
            keep[m] &= Bplan[idx[m]] > min_plan        # only real surfaces
            if keep.sum() < 500:
                keep = m
            p = P[keep]; q = B[idx[keep]]; nq = Bn[idx[keep]]
            r = -np.einsum('ij,ij->i', nq, p - q)
            J = np.hstack([np.cross(p, nq), nq])
            # Huber IRLS
            hs = np.maximum(huber, 1e-6)
            w = np.where(np.abs(r) <= hs, 1.0, hs / np.maximum(np.abs(r), 1e-9))
            # DIRECTIONAL WEIGHTING. A correspondence constrains the along-track
            # DOF in proportion to |n . e_path|. The ground and the railings --
            # most of the points -- have normals perpendicular to the path and
            # contribute nothing to it, so that DOF is estimated from a small
            # minority of transverse surfaces (bench backs, step risers, lamp
            # posts, building faces) and has enormous variance. Up-weighting
            # those improves the signal-to-noise of the only direction that
            # needs it, without biasing the directions already well determined.
            w = w * (1.0 + w_dir * np.abs(nq @ e1))
            JW = J * w[:, None]
            H = J.T @ JW
            b = JW.T @ r
            # ANCHOR the prior to a FIXED reference, not to the previous window.
            # Penalising only the CHANGE between adjacent windows leaves the
            # absolute along-track offset entirely unconstrained: the solution
            # random-walks down the corridor, each window inheriting the last and
            # adding its own noise, with no restoring force. That is why the
            # correction reached 23 m on attempt one and was still growing
            # (0.40 -> 1.64 m over 60 m) on attempt two. Anchoring to identity --
            # measured to be within ~1 m of the truth everywhere -- gives the
            # degenerate direction something to hold onto.
            dt = T[:3, 3] - T_anchor[:3, 3]
            dR = T[:3, :3] @ T_anchor[:3, :3].T
            ang = np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))
            if ang > 1e-9:
                axis = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0],
                                 dR[1, 0] - dR[0, 1]]) / (2 * np.sin(ang))
                dw = axis * ang
            else:
                dw = np.zeros(3)
            prior = np.concatenate([dw, dt])
            xi = np.linalg.solve(H + Lam, b - Lam @ prior)
            xi = np.clip(xi, -0.5, 0.5)
            dT = np.eye(4); dT[:3, :3] = so3_exp(xi[:3]); dT[:3, 3] = xi[3:]
            T = dT @ T
            if np.linalg.norm(xi) < 1e-6:
                break
        info['n_corr'] = int(keep.sum()) if 'keep' in dir() else 0
    # final diagnostics
    P = A @ T[:3, :3].T + T[:3, 3]
    d, idx = Btree.query(P, k=1, distance_upper_bound=thr_list[-1], workers=-1)
    m = np.isfinite(d) & (idx < len(B))
    if m.sum() > 500:
        p = P[m]; q = B[idx[m]]; nq = Bn[idx[m]]
        r = np.einsum('ij,ij->i', nq, p - q)
        J = np.hstack([np.cross(p, nq), nq])
        H = J.T @ J
        ev = np.linalg.eigvalsh(H)
        ev = np.maximum(ev, 1e-12)
        # which direction is worst constrained, and how aligned is it with the path?
        w_, v_ = np.linalg.eigh(H)
        worst_t = v_[3:, 0]
        info.update(
            rmse_p2pl=float(np.sqrt((r ** 2).mean())),
            rmse_p2p=float(np.sqrt((d[m] ** 2).mean())),
            median_nn=float(np.median(d[m])),
            inliers=int(m.sum()), frac_inlier=float(m.mean()),
            cond=float(ev[-1] / ev[0]),
            eig=ev.tolist(),
            worst_dir_along=float(abs(np.dot(worst_t / max(np.linalg.norm(worst_t), 1e-12), e1))),
        )
    return T, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--step', type=float, default=10.0)
    ap.add_argument('--win', type=float, default=40.0)
    ap.add_argument('--voxel', type=float, default=0.06)
    ap.add_argument('--lam_along', type=float, default=3e6,
                    help='prior weight on translation ALONG the path (degenerate)')
    ap.add_argument('--lam_lat', type=float, default=3e2)
    ap.add_argument('--lam_rot', type=float, default=3e4)
    ap.add_argument('--huber', type=float, default=0.10)
    ap.add_argument('--iters', type=int, default=25)
    ap.add_argument('--max_rmse', type=float, default=0.12)
    ap.add_argument('--w_dir', type=float, default=8.0,
                    help='extra weight on correspondences whose normal has an '
                         'along-track component; the only ones that constrain '
                         'the degenerate direction')
    ap.add_argument('--max_shift', type=float, default=2.5,
                    help='hard cap on total correction magnitude, metres')
    ap.add_argument('--max_jump', type=float, default=0.60,
                    help='max change in correction between 10 m windows')
    ap.add_argument('--out', default='run1_reloc.npz')
    ap.add_argument('--log', default='reloc2.jsonl')
    a = ap.parse_args()

    print('loading clouds ...', flush=True)
    t0 = time.time()
    x1 = load_xyz(R1); x2 = load_xyz(R2)
    print(f'  run1 {len(x1):,}   run2 {len(x2):,}  ({time.time()-t0:.0f}s)', flush=True)

    tr = C.PoseTrack('/home/asas_labs/hudson/liosam/run1_gps/transformations.pcd')
    seg = np.linalg.norm(np.diff(tr.xyz, axis=0), axis=1)
    sp = np.r_[0.0, np.cumsum(seg)]
    total = sp[-1]
    centres = np.arange(0, total + a.step, a.step)
    print(f'  run1 path {total:.1f} m -> {len(centres)} windows', flush=True)

    k1 = cKDTree(x1[:, :2]); k2 = cKDTree(x2[:, :2])
    # SEED FROM IDENTITY, not from the global ICP.
    # Measured directly, run1 and run2 clouds sit only 0.7-1.5 m apart everywhere,
    # so the true correction is of order one metre. The global ICP's 4.28 m was
    # itself a slid solution, and seeding from it started every window already
    # wrong; constant-velocity extrapolation then compounded that window over
    # window until the correction reached 23 m and the alignment was worse than
    # doing nothing. An independent all-points nearest-neighbour check caught it;
    # the solver's own inlier RMSE did not, because a slid transform still finds
    # a plane to sit on.
    T0 = np.eye(4)
    print('  seeded from identity (clouds are already within ~1 m)', flush=True)

    jf = open(a.log if os.path.isabs(a.log) else f'{HERE}/{a.log}', 'w', buffering=1)
    Ts, ok, infos = [], [], []
    hist = []
    Tprev = T0.copy()
    for i, s in enumerate(centres):
        c = np.array([np.interp(s, sp, tr.xyz[:, j]) for j in range(3)])
        c2 = np.array([np.interp(min(s + 5.0, total), sp, tr.xyz[:, j]) for j in range(3)])
        e_path = c2 - c
        if np.linalg.norm(e_path) < 1e-6:
            e_path = np.array([1.0, 0.0, 0.0])
        i1 = k1.query_ball_point(c[:2], a.win)
        i2 = k2.query_ball_point(c[:2], a.win + 12.0)
        if len(i1) < 30000 or len(i2) < 30000:
            Ts.append(Tprev.copy()); ok.append(False); infos.append({})
            print(f'  [{i+1:3d}/{len(centres)}] s={s:7.1f}  too few points -- hold', flush=True)
            continue
        A = voxel(x1[i1], a.voxel)
        B = voxel(x2[i2], a.voxel)
        Bn, Bplan, Btree = normals(B)
        # NO velocity extrapolation. It compounds: each window inherits the
        # previous error and adds to it, which is precisely how the correction
        # ran away to 23 m. Predict the next window as the previous solution and
        # let the data move it.
        Tpred = Tprev.copy()
        # initialise from the previous solution (good starting point) but anchor
        # the prior at identity so nothing accumulates
        T, info = solve_window(A, B, Bn, Bplan, Btree, Tpred, np.eye(4), e_path,
                               a.lam_along, a.lam_lat, a.lam_rot,
                               (0.50, 0.25, 0.12), a.iters, a.huber,
                               w_dir=a.w_dir)
        jump = float(np.linalg.norm(T[:3, 3] - Tprev[:3, 3]))
        # Window 0 is measured against the GLOBAL seed, not a previous local
        # solution, so its "jump" is meaningless -- judge it on residual alone.
        # Rejecting it froze Tprev at the seed, so every later window was then
        # compared against a reference that never updated, and the whole run was
        # rejected even though the solves were converging consistently.
        # Bound the TOTAL correction, not just the step. The true offset is of
        # order a metre; anything beyond --max_shift is the corridor degeneracy
        # walking, no matter how good the inlier residual looks.
        shift_m = float(np.linalg.norm(T[:3, 3]))
        good = (info.get('rmse_p2pl', 9.9) < a.max_rmse
                and shift_m < a.max_shift
                and (i == 0 or jump < a.max_jump))
        if good:
            Tprev = T.copy(); hist.append(T.copy())
        else:
            T = Tprev.copy()
        Ts.append(T); ok.append(good); infos.append(info)
        rec = dict(i=i, s=float(s), shift=float(np.linalg.norm(T[:3, 3])), jump=jump,
                   good=bool(good), nA=int(len(A)), nB=int(len(B)), **info)
        rec.pop('eig', None)
        jf.write(json.dumps(rec) + '\n')
        print(f'  [{i+1:3d}/{len(centres)}] s={s:7.1f}  shift {np.linalg.norm(T[:3,3]):5.2f} m  '
              f'jump {jump:5.3f}  rmse {info.get("rmse_p2pl",9.9):6.4f}  '
              f'nn {info.get("median_nn",9.9):6.4f}  cond {info.get("cond",0):8.1f}  '
              f'along {info.get("worst_dir_along",0):.2f}  {"ok" if good else "REJECT"}',
              flush=True)
    jf.close()
    Ts = np.array(Ts); ok = np.array(ok)
    print(f'\n  {ok.sum()}/{len(ok)} windows accepted', flush=True)
    np.savez(a.out if os.path.isabs(a.out) else f'{HERE}/{a.out}', centres=centres, T=Ts, ok=ok,
             s_pose=sp, xyz=tr.xyz, t=tr.t,
             infos=json.dumps([{k: v for k, v in d.items() if k != 'eig'} for d in infos]))
    print(f'  wrote {HERE}/{a.out}', flush=True)


if __name__ == '__main__':
    main()
