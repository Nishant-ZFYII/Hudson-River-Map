#!/usr/bin/env python3
"""Side-by-side photo / control / candidate on the SAME held-out views.

The campaign's numbers are band statistics; the complaint that started the work
was visual ("you can see all the railing noise, a lot of blobs"). This renders
the comparison a person can actually judge, from probe dumps already on disk --
no GPU, so it runs alongside a training job.

Crops are placed automatically where the two models differ most in the 2-4 px
band, rather than somewhere chosen by eye, so the zoom cannot be accused of
being picked to flatter one side.
"""
import argparse, json, os
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RUNS = '/home/asas_labs/hudson/runs'
HERE = os.path.dirname(os.path.abspath(__file__))
LUM = np.array([0.299, 0.587, 0.114], np.float32)


def dog(x, s1, s2):
    return cv2.GaussianBlur(x, (0, 0), s1) - cv2.GaussianBlur(x, (0, 0), s2)


def load_rgb(p):
    im = cv2.imread(p, cv2.IMREAD_COLOR)
    return None if im is None else im[:, :, ::-1].astype(np.float32) / 255.0


def best_crop(a, b, size, mask=None):
    """Window where the two renders differ most in the 2-4 px band."""
    d = np.abs(dog((a @ LUM), 2.0, 4.0) - dog((b @ LUM), 2.0, 4.0))
    if mask is not None:
        d = d * mask
    k = cv2.boxFilter(d, -1, (size, size), normalize=True)
    h, w = k.shape
    m = size // 2
    k[:m, :] = 0; k[h - m:, :] = 0; k[:, :m] = 0; k[:, w - m:] = 0
    y, x = np.unravel_index(int(np.argmax(k)), k.shape)
    return max(0, y - m), max(0, x - m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ctrl', default='S0_outside000')
    ap.add_argument('--cand', default='N3_best50')
    ap.add_argument('--tag', default='holdout_c002_it003999')
    ap.add_argument('--imgs', default=os.path.join(HERE, 'splat2/images'))
    ap.add_argument('--crop', type=int, default=200)
    ap.add_argument('--n', type=int, default=4)
    ap.add_argument('--out', default=os.path.join(RUNS, '_visual'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    dc = os.path.join(RUNS, a.ctrl, 'probe_png', a.tag)
    dn = os.path.join(RUNS, a.cand, 'probe_png', a.tag)
    ids = sorted(set(os.listdir(dc)) & set(os.listdir(dn)))[:a.n]
    if not ids:
        print('  no common probe views'); return

    rows = []
    for f in ids:
        vid = f[:-4]
        ph = load_rgb(os.path.join(a.imgs, vid + '.jpg'))
        rc = load_rgb(os.path.join(dc, f))
        rn = load_rgb(os.path.join(dn, f))
        if ph is None or rc is None or rn is None:
            continue
        if ph.shape != rc.shape:
            ph = cv2.resize(ph, (rc.shape[1], rc.shape[0]))
        # only consider pixels the models actually painted
        painted = ((rc.max(2) > 0.01) & (rn.max(2) > 0.01)).astype(np.float32)
        y, x = best_crop(rc, rn, a.crop, painted)
        rows.append((vid, ph, rc, rn, y, x))

    # ---- full frames, three columns
    f, ax = plt.subplots(len(rows), 3, figsize=(13.5, 2.6 * len(rows)))
    ax = np.atleast_2d(ax)
    for i, (vid, ph, rc, rn, y, x) in enumerate(rows):
        for j, (img, lab) in enumerate(((ph, 'photograph'), (rc, a.ctrl), (rn, a.cand))):
            ax[i, j].imshow(np.clip(img, 0, 1)); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            if i == 0:
                ax[i, j].set_title(lab, fontsize=10)
            if j == 0:
                ax[i, j].set_ylabel(f'view {vid}', fontsize=8)
            if j:   # mark the crop window on the renders
                ax[i, j].add_patch(plt.Rectangle((x, y), a.crop, a.crop,
                                                 fill=False, ec='#e53e3e', lw=1.2))
    f.suptitle(f'Held-out views, {a.tag} -- boxes mark the 200 px window where '
               f'the two models differ most (2-4 px band)', fontsize=9)
    f.tight_layout(rect=(0, 0, 1, 0.97))
    f.savefig(os.path.join(a.out, f'full_{a.ctrl}_vs_{a.cand}.png'), dpi=135)
    plt.close(f)

    # ---- the crops, magnified
    f, ax = plt.subplots(len(rows), 3, figsize=(10.5, 3.5 * len(rows)))
    ax = np.atleast_2d(ax)
    for i, (vid, ph, rc, rn, y, x) in enumerate(rows):
        c = a.crop
        for j, (img, lab) in enumerate(((ph, 'photograph'), (rc, a.ctrl), (rn, a.cand))):
            z = np.clip(img[y:y + c, x:x + c], 0, 1)
            ax[i, j].imshow(z, interpolation='nearest')
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            if i == 0:
                ax[i, j].set_title(lab, fontsize=10)
            if j == 0:
                ax[i, j].set_ylabel(f'view {vid}', fontsize=8)
        # per-crop band coherence, so the panel carries a number not just a picture
        for j, img in ((1, rc), (2, rn)):
            br = dog(img[y:y+c, x:x+c] @ LUM, 2.0, 4.0).ravel()
            bg = dog(ph[y:y+c, x:x+c] @ LUM, 2.0, 4.0).ravel()
            if br.var() > 1e-12 and bg.var() > 1e-12:
                rho = float(np.corrcoef(br, bg)[0, 1])
                ax[i, j].set_xlabel(f'rho {rho:+.3f}   coh {rho*rho*br.var()/bg.var():.3f}',
                                    fontsize=8)
    f.suptitle('Same windows, magnified. Lower-right numbers are 2-4 px band '
               'correlation against the photograph.', fontsize=9)
    f.tight_layout(rect=(0, 0, 1, 0.97))
    f.savefig(os.path.join(a.out, f'crop_{a.ctrl}_vs_{a.cand}.png'), dpi=150)
    plt.close(f)
    print(f'  {len(rows)} views -> {a.out}/full_{a.ctrl}_vs_{a.cand}.png')
    print(f'  {len(rows)} views -> {a.out}/crop_{a.ctrl}_vs_{a.cand}.png')


if __name__ == '__main__':
    main()
