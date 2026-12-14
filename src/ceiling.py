#!/usr/bin/env python3
"""Measure the ACHIEVABLE ceiling for this capture, not an imagined perfect score.

Every quality number so far has been implicitly compared against 1.0 -- perfect
agreement with the photograph. That is the wrong yardstick. Even a flawless
reconstruction cannot reproduce a photograph better than a NEIGHBOURING
PHOTOGRAPH of the same surfaces can, because the residual contains everything
that is genuinely view-dependent or time-varying: specular response, moving
pedestrians, the auto-exposure of a rolling camera, and the parallax of
occluding geometry.

So: take view j, back-project its pixels to 3D with the LiDAR depth, project
them into view i, and sample. The result is "what view i would look like if
reconstructed perfectly from view j's texture". Compare that to view i's real
photograph with exactly the same band-coherence metric used everywhere else.

That number is the ceiling. Our models should be judged as a FRACTION of it.

    ./splatenv/bin/python ceiling.py --n 40 --gap 1
"""
import argparse, json, sys
import numpy as np
import cv2

sys.path.insert(0, '/home/asas_labs/hudson/present')
HERE = '/home/asas_labs/hudson/present'
BANDS = [('b1_veryhigh', 1.0, 2.0), ('b2_high', 2.0, 4.0),
         ('b3_mid', 4.0, 8.0), ('b4_low', 8.0, 16.0)]


def dog(img, s1, s2):
    return cv2.GaussianBlur(img, (0, 0), s1) - cv2.GaussianBlur(img, (0, 0), s2)


def band_stats(ren, gt, m):
    lr = ren @ np.array([0.299, 0.587, 0.114], np.float32)
    lg = gt @ np.array([0.299, 0.587, 0.114], np.float32)
    out = {}
    for name, s1, s2 in BANDS:
        br, bg = dog(lr, s1, s2)[m], dog(lg, s1, s2)[m]
        vr, vg = float(br.var()), float(bg.var())
        if vg < 1e-12 or vr < 1e-12:
            continue
        rho = float(np.corrcoef(br, bg)[0, 1])
        out[name] = (rho, rho * rho * vr / vg)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='splat2')
    ap.add_argument('--pcd', default='hudson_run2_clean3.pcd')
    ap.add_argument('--n', type=int, default=40, help='view pairs to test')
    ap.add_argument('--gap', type=int, default=1, help='neighbour offset in views')
    ap.add_argument('--nsrc', type=int, default=1,
                    help='number of source views to warp and MEDIAN together. '
                         'A single source inherits that photo noise, its '
                         'exposure and its pedestrians; the splat averages ~150 '
                         'views, so a one-source warp understates the ceiling.')
    ap.add_argument('--split_test', default='',
                    help='restrict TARGET views to the held-out test set. The '
                         'warp does not train, so its score is split-agnostic -- '
                         'but the MODEL it is compared against is not (it scores '
                         '4x better on training views), so the two must be read '
                         'on the same view population or the comparison inverts.')
    ap.add_argument('--s0', type=float, default=None)
    ap.add_argument('--s1', type=float, default=None)
    ap.add_argument('--out', default='ceiling.json')
    a = ap.parse_args()

    meta = json.load(open(f'{HERE}/{a.dir}/cameras.json'))
    V = meta['views']; K = np.array(meta['K']); W, H = meta['w'], meta['h']
    from view3d import load as load_pcd

    pool = list(range(len(V) - a.gap))
    if a.s0 is not None:
        pool = [i for i in pool if a.s0 <= V[i]['s'] < a.s1]
    if a.split_test:
        _te = set(json.load(open(a.split_test))['test'])
        pool = [i for i in pool if int(V[i]['i']) in _te]
        print(f'  restricted to {len(pool)} held-out target views')
    if not pool:
        sys.exit('  no target views after filtering')
    sel = np.linspace(0, len(pool) - 1, min(a.n, len(pool))).astype(int)
    idx = np.array([pool[k] for k in sorted(set(sel.tolist()))])
    acc = {}
    psnrs, done = [], 0
    for n, i in enumerate(idx):
        vi = V[int(i)]
        srcs = [int(i) + a.gap * (k + 1) for k in range(a.nsrc)]
        srcs = [j for j in srcs if 0 <= j < len(V)]
        if not srcs:
            continue
        vj = V[srcs[0]]
        ci = np.array(vi['c'])
        xyz, _ = load_pcd(f'{HERE}/{a.pcd}', ci[1] - 60, ci[1] + 60)
        Ri, Ti = np.array(vi['R']), np.array(vi['T'])
        Rj, Tj = np.array(vj['R']), np.array(vj['T'])
        # LiDAR depth + world point per pixel of view i
        p = xyz @ Ri.T + Ti
        z = p[:, 2]; g = z > 0.4
        p, z, w = p[g], z[g], xyz[g]
        u = (K[0, 0] * p[:, 0] / z + K[0, 2]).astype(np.int32)
        v = (K[1, 1] * p[:, 1] / z + K[1, 2]).astype(np.int32)
        m = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        u, v, z, w = u[m], v[m], z[m], w[m]
        o = np.argsort(-z)
        P3 = np.zeros((H, W, 3), np.float32)
        D = np.zeros((H, W), np.float32)
        P3[v[o], u[o]] = w[o]; D[v[o], u[o]] = z[o]
        valid = D > 0
        # project those world points into view j and sample its image
        q = P3.reshape(-1, 3) @ Rj.T + Tj
        zz = q[:, 2]
        uu = np.where(zz > 0.4, K[0, 0] * q[:, 0] / np.maximum(zz, 1e-6) + K[0, 2], -1)
        vv = np.where(zz > 0.4, K[1, 1] * q[:, 1] / np.maximum(zz, 1e-6) + K[1, 2], -1)
        stack, inb_any = [], np.zeros((H, W), bool)
        for jj in srcs:
            vjj = V[jj]
            Rj, Tj = np.array(vjj['R']), np.array(vjj['T'])
            q = P3.reshape(-1, 3) @ Rj.T + Tj
            zz = q[:, 2]
            uu = np.where(zz > 0.4, K[0, 0] * q[:, 0] / np.maximum(zz, 1e-6) + K[0, 2], -1)
            vv = np.where(zz > 0.4, K[1, 1] * q[:, 1] / np.maximum(zz, 1e-6) + K[1, 2], -1)
            imj = cv2.imread(f'{HERE}/{a.dir}/images/{vjj["i"]:05d}.jpg')[:, :, ::-1]
            imj = imj.astype(np.float32) / 255.0
            wj = cv2.remap(imj, uu.reshape(H, W).astype(np.float32),
                           vv.reshape(H, W).astype(np.float32),
                           cv2.INTER_LINEAR, borderValue=0)
            stack.append(wj)
            inb_any |= (uu.reshape(H, W) >= 0) & (vv.reshape(H, W) >= 0)
        st = np.stack(stack)
        hit = (st.sum(3) > 0)
        warped = np.where(hit.sum(0)[..., None] > 0,
                          np.median(np.where(hit[..., None], st, np.nan), axis=0),
                          0.0)
        warped = np.nan_to_num(warped)
        inb = inb_any
        imi = cv2.imread(f'{HERE}/{a.dir}/images/{vi["i"]:05d}.jpg')[:, :, ::-1]
        imi = imi.astype(np.float32) / 255.0
        mki = cv2.imread(f'{HERE}/{a.dir}/masks/{vi["i"]:05d}.png', 0) > 127
        mkj = cv2.imread(f'{HERE}/{a.dir}/masks/{vj["i"]:05d}.png', 0) > 127
        ok = valid & mki & inb & (warped.sum(2) > 0)
        if ok.sum() < 20000:
            continue
        e = ((warped - imi) ** 2)[ok]
        psnrs.append(10 * np.log10(1.0 / max(float(e.mean()), 1e-12)))
        for k, (rho, coh) in band_stats(warped, imi, ok).items():
            acc.setdefault(k, []).append((rho, coh))
        done += 1
        if n % 5 == 0:
            sys.stdout.write(f'\r  pair {n+1}/{len(idx)}  ({done} usable)   ')
            sys.stdout.flush()
    print()
    res = {'n_pairs': done, 'gap': a.gap, 'nsrc': a.nsrc,
           'psnr': float(np.mean(psnrs)) if psnrs else None}
    print(f'  CEILING from {done} warps, {a.nsrc} source view(s) median-fused:')
    print(f'    PSNR {res["psnr"]:.3f} dB')
    for k in [b[0] for b in BANDS]:
        if k in acc:
            r = np.array(acc[k])
            res[k] = {'rho': float(r[:, 0].mean()), 'coh': float(r[:, 1].mean())}
            print(f'    {k:12s} rho {res[k]["rho"]:+.3f}   coherent {res[k]["coh"]:.4f}')
    json.dump(res, open(f'{HERE}/{a.out}', 'w'), indent=1)
    print(f'  wrote {HERE}/{a.out}')


if __name__ == '__main__':
    main()
