#!/usr/bin/env python3
"""Build a 3D Gaussian Splat of the Pier 26/25 plaza from the kart's camera.

Pipeline: COLMAP SfM (poses + sparse cloud) -> gsplat training -> renders.

Why SfM and not the LiDAR poses: there is no camera->LiDAR extrinsic anywhere in
this project (`sensor_kit_calibration.yaml` has a single entry, `os_lidar`, and
the camera has no frame at all). The LiDAR pose is the camera pose composed with
an unknown constant offset applied in the camera's own frame, which does not
cancel globally, so it cannot stand in for a camera pose. COLMAP recovers real
poses from the images alone.

Scope, deliberately: ~150 m of plaza that BOTH runs cross in opposite
directions. A single forward-facing pass gives poor triangulation baseline;
two opposing passes over the same ground give far better geometry.

    python3 build_splat.py --stage sfm
    python3 build_splat.py --stage train --iters 7000
"""
import argparse
import os
import shutil
import sys
import time

WORK = os.path.expanduser('~/hudson/present/splat')


def stage_sfm(a):
    import pycolmap
    img_dir = os.path.join(WORK, 'images')
    os.makedirs(img_dir, exist_ok=True)
    if not os.listdir(img_dir):
        n = 0
        for run in ('run1', 'run2'):
            src = os.path.join(WORK, run)
            files = sorted(f for f in os.listdir(src) if f.endswith('.jpg'))
            for i, f in enumerate(files):
                if i % a.every:
                    continue
                shutil.copy(os.path.join(src, f), os.path.join(img_dir, f'{run}_{f}'))
                n += 1
        print(f'  staged {n} images (every {a.every} frame from each run)', flush=True)
    n_img = len(os.listdir(img_dir))
    db = os.path.join(WORK, 'colmap.db')
    if os.path.exists(db):
        os.remove(db)

    t0 = time.time()
    print(f'  [1/3] feature extraction on {n_img} images', flush=True)
    pycolmap.extract_features(db, img_dir)
    print(f'        {time.time()-t0:.0f}s', flush=True)

    t0 = time.time()
    print('  [2/3] exhaustive matching', flush=True)
    pycolmap.match_exhaustive(db)
    print(f'        {time.time()-t0:.0f}s', flush=True)

    t0 = time.time()
    print('  [3/3] incremental mapping', flush=True)
    out = os.path.join(WORK, 'sparse')
    os.makedirs(out, exist_ok=True)
    recs = pycolmap.incremental_mapping(db, img_dir, out)
    print(f'        {time.time()-t0:.0f}s', flush=True)
    for i, r in recs.items():
        print(f'  reconstruction {i}: {r.num_reg_images()} images registered '
              f'of {n_img}, {r.num_points3D():,} sparse points', flush=True)
    if not recs:
        print('  !! SfM produced no reconstruction')
        return 1
    return 0


def stage_train(a):
    """Train a splat from the COLMAP reconstruction using gsplat."""
    import numpy as np
    import torch
    import pycolmap
    from PIL import Image
    from gsplat import rasterization

    # COLMAP fitted SIMPLE_RADIAL with k1 = 0.71 -- strong distortion. gsplat
    # rasterises a pinhole camera, so undistort first or every gaussian is fitted
    # to bent pixels and the geometry bends with them.
    undist = os.path.join(WORK, 'undistorted')
    if not os.path.isdir(os.path.join(undist, 'sparse')):
        print('  undistorting to a pinhole model', flush=True)
        pycolmap.undistort_images(undist, os.path.join(WORK, 'sparse', '0'),
                                  os.path.join(WORK, 'images'))
    rec = pycolmap.Reconstruction(os.path.join(undist, 'sparse'))
    img_root = os.path.join(undist, 'images')
    print(f'  {rec.num_reg_images()} posed images, {rec.num_points3D():,} points',
          flush=True)
    dev = 'cuda'

    pts = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float32)
    cols = np.array([p.color for p in rec.points3D.values()], dtype=np.float32) / 255.0
    from scipy.spatial import cKDTree
    d, _ = cKDTree(pts).query(pts, k=4)
    nn = np.clip(d[:, 1:].mean(axis=1, keepdims=True), 1e-3, None)
    print(f'  {len(pts):,} gaussians seeded from the sparse cloud', flush=True)

    means = torch.tensor(pts, device=dev).requires_grad_(True)
    scales = torch.tensor(np.log(nn.repeat(3, 1)), dtype=torch.float32,
                          device=dev).requires_grad_(True)
    q = torch.zeros((len(pts), 4), device=dev); q[:, 0] = 1.0
    quats = q.requires_grad_(True)
    opac = torch.logit(torch.full((len(pts),), 0.25, device=dev)).requires_grad_(True)
    rgbs = torch.logit(torch.tensor(cols, device=dev).clamp(1e-4, 1 - 1e-4)).requires_grad_(True)
    opt = torch.optim.Adam([
        {'params': [means], 'lr': 3e-4}, {'params': [scales], 'lr': 5e-3},
        {'params': [quats], 'lr': 1e-3}, {'params': [opac], 'lr': 5e-2},
        {'params': [rgbs], 'lr': 5e-3}])

    mask_dir = os.path.join(WORK, 'masks')
    views, n_masked = [], 0
    for im in rec.images.values():
        cam = rec.cameras[im.camera_id]
        p = os.path.join(img_root, im.name)
        if not os.path.exists(p):
            continue
        cw = im.cam_from_world()                      # a method in pycolmap 4.x
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = cw.rotation.matrix()
        w2c[:3, 3] = cw.translation
        pr = list(cam.params)
        if cam.model.name == 'PINHOLE':
            fx, fy, cx, cy = pr[0], pr[1], pr[2], pr[3]
        else:                                          # SIMPLE_PINHOLE / SIMPLE_RADIAL
            fx = fy = pr[0]; cx, cy = pr[1], pr[2]
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
        mp = os.path.join(mask_dir, os.path.splitext(im.name)[0] + '.png')
        if os.path.exists(mp):
            n_masked += 1
        views.append((p, w2c, K, cam.width, cam.height, mp))
    print(f'  {len(views)} training views, {n_masked} with person masks', flush=True)
    if not views:
        print('  !! no usable views'); return 1

    cache = {}
    t0 = time.time()
    for it in range(a.iters):
        p, w2c, K, W, H, mp = views[np.random.randint(len(views))]
        if p not in cache:
            img = np.asarray(Image.open(p).convert('RGB'), dtype=np.float32) / 255.0
            m = None
            if os.path.exists(mp):
                mk = np.asarray(Image.open(mp).convert('L').resize((img.shape[1], img.shape[0])),
                                dtype=np.float32) / 255.0
                m = torch.tensor(mk, device=dev)[..., None]
            cache[p] = (torch.tensor(img, device=dev), m)
        gt, m = cache[p]
        out, _, _ = rasterization(
            means, torch.nn.functional.normalize(quats, dim=-1), torch.exp(scales),
            torch.sigmoid(opac), torch.sigmoid(rgbs),
            torch.tensor(w2c, device=dev)[None], torch.tensor(K, device=dev)[None],
            int(W), int(H))
        diff = (out[0] - gt).abs()
        # people are masked OUT of the loss, so they are never fitted. Both runs
        # cross this ground at different times, so what a person occludes in one
        # pass is visible in the other.
        loss = (diff * m).sum() / m.sum().clamp(min=1) / 3 if m is not None else diff.mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if (it + 1) % 500 == 0:
            print(f'  iter {it+1:5d}/{a.iters}  L1 {loss.item():.4f}  '
                  f'{time.time()-t0:.0f}s', flush=True)

    od = os.path.join(WORK, 'out'); os.makedirs(od, exist_ok=True)
    torch.save({'means': means.detach().cpu(), 'scales': scales.detach().cpu(),
                'quats': quats.detach().cpu(), 'opacities': opac.detach().cpu(),
                'colors': rgbs.detach().cpu()}, os.path.join(od, 'splat.pt'))
    with torch.no_grad():
        step = max(1, len(views) // 8)
        for n, j in enumerate(range(0, len(views), step)):
            p, w2c, K, W, H, mp = views[j]
            out, _, _ = rasterization(
                means, torch.nn.functional.normalize(quats, dim=-1), torch.exp(scales),
                torch.sigmoid(opac), torch.sigmoid(rgbs),
                torch.tensor(w2c, device=dev)[None], torch.tensor(K, device=dev)[None],
                int(W), int(H))
            arr = (out[0].clamp(0, 1).cpu().numpy() * 255).astype('uint8')
            Image.fromarray(arr).save(os.path.join(od, f'render_{n:02d}.jpg'), quality=92)
            Image.open(p).save(os.path.join(od, f'gt_{n:02d}.jpg'), quality=92)
    print(f'  wrote {od}/splat.pt and render_*.jpg / gt_*.jpg', flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['sfm', 'train'])
    ap.add_argument('--every', type=int, default=2, help='use every Nth frame')
    ap.add_argument('--iters', type=int, default=7000)
    a = ap.parse_args()
    return stage_sfm(a) if a.stage == 'sfm' else stage_train(a)


if __name__ == '__main__':
    sys.exit(main())
