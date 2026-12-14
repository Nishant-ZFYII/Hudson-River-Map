#!/usr/bin/env python3
"""Find and erase the robodog -- the one dynamic object the rest of the pipeline misses.

Mask R-CNN sees it only ~47% of frames (it fires as 'dog', 'horse', 'sheep' or
'chair' depending on pose, and often not at all), and viewpoint voting keeps it
because it stands still while the KART moves, so its voxels do collect votes
from three distinct sensor positions. OWLv2 prompted with "a robot dog" finds it
in ~85% of frames with boxes that move smoothly, which makes the remaining gaps
interpolable.

Two things get erased, because masking only one leaves the dog in the result:
  loss masks  -- so no gradient ever fits it and no gaussian densifies onto it
  seed cloud  -- so the gaussians it was initialised with are gone

    ./splatenv/bin/python splat_dog.py --stage detect
    ./splatenv/bin/python splat_dog.py --stage apply
"""
import argparse, json, os, sys, time
import numpy as np, cv2

HERE = '/home/asas_labs/hudson/present'
PROMPTS = ["a robot dog", "a quadruped robot", "a four-legged robot",
           "a robot walking on four legs"]


def hms(s):
    s = int(max(s, 0))
    return f'{s//3600:d}h{(s%3600)//60:02d}m{s%60:02d}s' if s >= 3600 else f'{s//60:d}m{s%60:02d}s'


def stage_detect(a):
    import torch
    from PIL import Image
    from transformers import Owlv2Processor, Owlv2ForObjectDetection
    meta = json.load(open(f'{HERE}/{a.dir}/cameras.json'))
    V = meta['views']
    proc = Owlv2Processor.from_pretrained('google/owlv2-base-patch16-ensemble')
    mdl = Owlv2ForObjectDetection.from_pretrained(
        'google/owlv2-base-patch16-ensemble').eval().cuda()
    det = [None] * len(V)
    t0 = time.time()
    for i in range(0, len(V), a.batch):
        ch = V[i:i + a.batch]
        ims = [Image.open(f'{HERE}/{a.dir}/images/{v["i"]:05d}.jpg').convert('RGB')
               for v in ch]
        inp = proc(text=[PROMPTS] * len(ims), images=ims, return_tensors='pt').to('cuda')
        with torch.no_grad():
            out = mdl(**inp)
        res = proc.post_process_grounded_object_detection(
            out, threshold=a.conf,
            target_sizes=torch.tensor([im.size[::-1] for im in ims]).cuda())
        for v, r in zip(ch, res):
            sc = r['scores'].cpu().numpy()
            if len(sc):
                j = int(np.argmax(sc))
                b = r['boxes'].cpu().numpy()[j].tolist()
                det[v['i']] = dict(box=b, score=float(sc[j]), src='owl')
        if i % (a.batch * 20) == 0:
            el = time.time() - t0; f = (i + len(ch)) / len(V)
            sys.stdout.write(f'\r  {100*f:5.1f}%  {sum(d is not None for d in det):5d} hits  '
                             f'ETA {hms(el/max(f,1e-6) - el)}   '); sys.stdout.flush()
    print()

    # ---- temporal gap fill -------------------------------------------------
    # Views are ordered along the path, so a miss flanked by two similar boxes
    # is the detector blinking, not the dog leaving. Long gaps are left alone:
    # the dog really is absent for stretches of the run.
    have = [i for i, d in enumerate(det) if d]
    nfill = 0
    for k in range(len(have) - 1):
        i, j = have[k], have[k + 1]
        if j - i < 2 or j - i - 1 > a.gap:
            continue
        b0, b1 = np.array(det[i]['box']), np.array(det[j]['box'])
        c0, c1 = (b0[:2] + b0[2:]) / 2, (b1[:2] + b1[2:]) / 2
        s0, s1 = b0[2:] - b0[:2], b1[2:] - b1[:2]
        if np.linalg.norm(c1 - c0) > a.jump:
            continue
        if not (0.5 < (s1[0] * s1[1]) / max(s0[0] * s0[1], 1) < 2.0):
            continue
        for m in range(i + 1, j):
            w = (m - i) / (j - i)
            det[m] = dict(box=(b0 * (1 - w) + b1 * w).tolist(),
                          score=-1.0, src='interp')
            nfill += 1
    n = sum(d is not None for d in det)
    print(f'  {n}/{len(V)} views carry a robodog box  ({100*n/len(V):.0f}%), '
          f'{nfill} filled by interpolation')
    json.dump(det, open(f'{HERE}/{a.dir}/dog.json', 'w'))
    print(f'  -> {a.dir}/dog.json')


def stage_apply(a):
    """Burn boxes into the masks and solve for the dog's 3D position per view."""
    sys.path.insert(0, HERE)
    from view3d import load as load_pcd
    meta = json.load(open(f'{HERE}/{a.dir}/cameras.json'))
    V = meta['views']; K = np.array(meta['K']); W, H = meta['w'], meta['h']
    det = json.load(open(f'{HERE}/{a.dir}/dog.json'))

    # ---- masks -------------------------------------------------------------
    npx = 0
    for v in V:
        d = det[v['i']]
        if not d:
            continue
        mp = f'{HERE}/{a.dir}/masks/{v["i"]:05d}.png'
        mk = cv2.imread(mp, 0)
        x0, y0, x1, y1 = d['box']
        x0 = max(int(x0) - a.pad, 0); y0 = max(int(y0) - a.pad, 0)
        x1 = min(int(x1) + a.pad, W); y1 = min(int(y1) + a.pad, H)
        npx += (y1 - y0) * (x1 - x0)
        mk[y0:y1, x0:x1] = 0
        cv2.imwrite(mp, mk)
    nd = sum(1 for d in det if d)
    print(f'  burned {nd} robodog boxes into the loss masks '
          f'({npx/max(nd,1)/(W*H)*100:.1f}% of a frame each)')

    # ---- 3D position per detection ----------------------------------------
    print('  loading the seed cloud to solve the dog\'s 3D track ...', flush=True)
    xyz, _ = load_pcd(f'{HERE}/{a.pcd}', -1e9, 1e9)
    print(f'\n  {len(xyz):,} points', flush=True)
    # coarse 2D bucket index so each view only touches nearby points
    CELL = 4.0
    gx = np.floor(xyz[:, 0] / CELL).astype(np.int32)
    gy = np.floor(xyz[:, 1] / CELL).astype(np.int32)
    key = gx.astype(np.int64) * 1000003 + gy
    order = np.argsort(key, kind='stable')
    key_s = key[order]
    uk, start = np.unique(key_s, return_index=True)
    end = np.r_[start[1:], len(key_s)]
    lut = {int(k): (int(s), int(e)) for k, s, e in zip(uk, start, end)}

    def near(c, rad):
        i0, i1 = int(np.floor((c[0] - rad) / CELL)), int(np.floor((c[0] + rad) / CELL))
        j0, j1 = int(np.floor((c[1] - rad) / CELL)), int(np.floor((c[1] + rad) / CELL))
        out = []
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1):
                r = lut.get(i * 1000003 + j)
                if r:
                    out.append(order[r[0]:r[1]])
        return np.concatenate(out) if out else np.empty(0, np.int64)

    spheres, nfail = [], 0
    t0 = time.time()
    for v in V:
        d = det[v['i']]
        if not d:
            continue
        R = np.array(v['R']); T = np.array(v['T']); c = np.array(v['c'])
        cand = near(c, a.reach)
        if len(cand) < 200:
            nfail += 1; continue
        p = xyz[cand] @ R.T + T
        g = p[:, 2] > 0.4
        cand, p = cand[g], p[g]
        u = K[0, 0] * p[:, 0] / p[:, 2] + K[0, 2]
        vv = K[1, 1] * p[:, 1] / p[:, 2] + K[1, 2]
        x0, y0, x1, y1 = d['box']
        # the middle of the box: avoids ground in front of the feet and sky above
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        hw, hh = (x1 - x0) * 0.25, (y1 - y0) * 0.25
        m = ((u > mx - hw) & (u < mx + hw) & (vv > my - hh) & (vv < my + hh)
             & (p[:, 2] < a.reach))
        if m.sum() < 30:
            nfail += 1; continue
        dep = float(np.median(p[m, 2]))
        # ray through the box centre, in world
        ray_c = np.array([(mx - K[0, 2]) / K[0, 0], (my - K[1, 2]) / K[1, 1], 1.0])
        ctr = c + (R.T @ ray_c) * dep / np.linalg.norm(R.T @ ray_c) * np.linalg.norm(ray_c)
        rad = float(np.clip(dep * (x1 - x0) / K[0, 0] * 0.6, 0.30, 1.00))
        # local ground, so the pavement under the dog survives: without this a
        # 1 m wide strip of deck gets deleted the whole length of its walk
        nb = near(ctr, rad + 1.0)
        hz = xyz[nb][np.linalg.norm(xyz[nb][:, :2] - ctr[:2], axis=1) < rad + 1.0, 2]
        gz = float(np.percentile(hz, 8)) if len(hz) > 50 else float(ctr[2] - 0.5)
        spheres.append(dict(c=ctr.tolist(), r=rad, gz=gz + a.ground,
                            t=v['t'], view=v['i']))
    print(f'  solved {len(spheres)} robodog positions, {nfail} unsolved  '
          f'({hms(time.time()-t0)})')
    if spheres:
        cc = np.array([s['c'] for s in spheres])
        print(f'  dog track spans y {cc[:,1].min():.0f} .. {cc[:,1].max():.0f} m, '
              f'median radius {np.median([s["r"] for s in spheres]):.2f} m')
    json.dump(spheres, open(f'{HERE}/{a.dir}/dog_spheres.json', 'w'))
    print(f'  -> {a.dir}/dog_spheres.json')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['detect', 'apply'])
    ap.add_argument('--dir', default='splat2')
    ap.add_argument('--pcd', default='hudson_run2_clean3.pcd')
    ap.add_argument('--conf', type=float, default=0.15)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--gap', type=int, default=4, help='max consecutive views to interpolate')
    ap.add_argument('--jump', type=float, default=260.0, help='max box-centre move, px')
    ap.add_argument('--pad', type=int, default=12, help='box padding, px')
    ap.add_argument('--reach', type=float, default=18.0, help='max dog distance, m')
    ap.add_argument('--ground', type=float, default=0.08,
                    help='keep points within this height of local ground')
    a = ap.parse_args()
    (stage_detect if a.stage == 'detect' else stage_apply)(a)


if __name__ == '__main__':
    main()
