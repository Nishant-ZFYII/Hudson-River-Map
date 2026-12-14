#!/usr/bin/env python3
"""Quantify bloom: white haze spilling past a silhouette into empty background.

Needed because bloom is now the most visible defect but nothing measures it.
Band coherence and PSNR average it away -- section 23 showed the 20 px rind
inside the silhouette gains nothing from any campaign win while being 4x worse
than the interior. Q1-Q4 are aimed at that rind, so they need a number to be
judged by, decided BEFORE their results exist.

Definition. In the rind just inside the painted silhouette, bloom is render
luminance exceeding the photograph's by more than `--thr`. That is the physical
signature: a faint, large gaussian blended over a canopy edge adds light where
the photograph has dark leaves or bright-but-textureless sky behind.
Reported as the fraction of rind pixels blooming and the mean excess luminance.
Runs on probe dumps already on disk -- no GPU.
"""
import argparse, os
import numpy as np, cv2

RUNS = '/home/asas_labs/hudson/runs'
IMGS = '/home/asas_labs/hudson/present/splat2/images'
MASKS = '/home/asas_labs/hudson/present/splat2/masks'
LUM = np.array([0.299, 0.587, 0.114], np.float32)


def rgb(p):
    im = cv2.imread(p, cv2.IMREAD_COLOR)
    return None if im is None else im[:, :, ::-1].astype(np.float32) / 255.0


def bloom(run, tag, rind, thr):
    d = os.path.join(RUNS, run, 'probe_png', tag)
    if not os.path.isdir(d):
        return None
    fr, ex, n = [], [], 0
    for f in sorted(os.listdir(d)):
        r = rgb(os.path.join(d, f))
        ph = rgb(os.path.join(IMGS, f[:-4] + '.jpg'))
        if r is None or ph is None:
            continue
        if ph.shape != r.shape:
            ph = cv2.resize(ph, (r.shape[1], r.shape[0]))
        painted = (r.max(2) > 0.01).astype(np.uint8)
        if painted.mean() < 0.05:
            continue
        dist = cv2.distanceTransform(painted, cv2.DIST_L2, 5)
        m = (dist > 0) & (dist <= rind)
        # Exclude dynamic objects. They are masked out of training but still
        # present in the photograph, so a pedestrian the model correctly did not
        # build reads as "render brighter than photo" -- bloom's exact signature
        # with none of its cause. 14% of pixels, so this is not a rounding
        # detail. Trainer convention: mask > 127 is KEEP.
        mk = cv2.imread(os.path.join(MASKS, f[:-4] + '.png'), cv2.IMREAD_GRAYSCALE)
        if mk is not None:
            if mk.shape != m.shape:
                mk = cv2.resize(mk, (m.shape[1], m.shape[0]),
                                interpolation=cv2.INTER_NEAREST)
            m &= (mk > 127)
        if m.sum() < 500:
            continue
        exc = (r @ LUM)[m] - (ph @ LUM)[m]
        fr.append(float((exc > thr).mean()))
        ex.append(float(exc[exc > thr].mean()) if (exc > thr).any() else 0.0)
        n += 1
    if not n:
        return None
    return dict(n=n, frac=float(np.mean(fr)), excess=float(np.mean(ex)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='S0_outside000,A1_antialiased,M1_ssimmasked,'
                                      'N1_aa_aniso50,N3_best50,N4_best20,G1_appgrid8')
    ap.add_argument('--tag', default='holdout_c002_it003999')
    ap.add_argument('--rind', type=int, default=20)
    ap.add_argument('--thr', type=float, default=0.15)
    a = ap.parse_args()
    print(f'  bloom = render luminance exceeding the photo by >{a.thr} within '
          f'{a.rind} px inside the silhouette\n')
    print('%-20s %5s %12s %12s' % ('run', 'n', 'bloom frac', 'mean excess'))
    print('  ' + '-' * 50)
    rows = []
    for r in [x.strip() for x in a.runs.split(',') if x.strip()]:
        b = bloom(r, a.tag, a.rind, a.thr)
        if b is None:
            print('%-20s  --  not available' % r); continue
        rows.append((r, b))
        print('%-20s %5d %11.2f%% %12.4f' % (r, b['n'], 100 * b['frac'], b['excess']))
    if len(rows) > 1:
        base = rows[0][1]['frac']
        print('\n  relative to %s:' % rows[0][0])
        for r, b in rows[1:]:
            print('    %-18s %+7.1f%%' % (r, 100 * (b['frac'] - base) / base))


if __name__ == '__main__':
    main()
