#!/usr/bin/env python3
"""Mask out people (and other movers) before splat training.

The LiDAR map had its dynamic objects removed by visibility ray-casting -- 11-13%
of points, clustered at 1.72 m median height. That pass never touched the camera
images, so the RGB frames still contain every pedestrian, cyclist and dog on the
Pier 25/26 plaza. Training a splat on them reconstructs people as smears that
float in the scene and corrupt the geometry behind them.

This writes a binary mask per frame: 255 = use this pixel, 0 = ignore. The splat
loss then simply skips masked pixels, so the people are never fitted. Because
both runs cross the same ground in opposite directions at different times, the
static structure behind a person in one pass is visible in the other.

Mask R-CNN, COCO classes. Dilated, because a tight mask leaves a halo of
person-coloured pixels that the splat will happily reconstruct.

    python3 make_person_masks.py --dir present/splat/images --out present/splat/masks
"""
import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image
from torchvision.models.detection import (MaskRCNN_ResNet50_FPN_V2_Weights,
                                          maskrcnn_resnet50_fpn_v2)

# COCO ids that move and should never be baked into a static scene
MOVERS = {1: 'person', 2: 'bicycle', 3: 'car', 4: 'motorcycle', 6: 'bus',
          8: 'truck', 17: 'cat', 18: 'dog', 16: 'bird'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--score', type=float, default=0.5)
    ap.add_argument('--dilate', type=int, default=13, help='pixels, odd')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    w = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = maskrcnn_resnet50_fpn_v2(weights=w).eval().to(dev)
    tf = w.transforms()
    print(f'  Mask R-CNN on {dev}', flush=True)

    files = sorted(f for f in os.listdir(a.dir) if f.lower().endswith(('.jpg', '.png')))
    k = a.dilate
    pool = torch.nn.MaxPool2d(k, stride=1, padding=k // 2)
    tot_cov, n_mov = 0.0, 0
    for i, f in enumerate(files):
        img = Image.open(os.path.join(a.dir, f)).convert('RGB')
        x = tf(img).to(dev)
        with torch.no_grad():
            out = model([x])[0]
        H, W = img.height, img.width
        bad = torch.zeros((1, 1, H, W), device=dev)
        for lbl, sc, m in zip(out['labels'], out['scores'], out['masks']):
            if int(lbl) in MOVERS and float(sc) >= a.score:
                bad = torch.maximum(bad, (m[None] > 0.5).float())
        if bad.any():
            n_mov += 1
        bad = pool(bad)                       # dilate: kill the halo too
        keep = (1.0 - bad)[0, 0].cpu().numpy()
        cov = 100.0 * (1.0 - keep.mean())
        tot_cov += cov
        Image.fromarray((keep * 255).astype(np.uint8)).save(
            os.path.join(a.out, os.path.splitext(f)[0] + '.png'))
        if (i + 1) % 50 == 0:
            print(f'  {i+1}/{len(files)}  mean masked {tot_cov/(i+1):.1f}%', flush=True)

    print(f'  {len(files)} masks written to {a.out}')
    print(f'  frames containing movers: {n_mov}/{len(files)}')
    print(f'  mean masked area: {tot_cov/max(len(files),1):.1f}%')
    return 0


if __name__ == '__main__':
    sys.exit(main())
