#!/usr/bin/env python3
"""Does the LiDAR project onto the photograph? Contact sheet of candidate extrinsics.

The camera->LiDAR extrinsic has never been measured for this vehicle, which is
why the map has no colour. Earlier attempts to recover it optimised with
fx=1791.4 fitted by COLMAP; /camera/color/camera_info says fx=835.17. That is a
39 deg field of view assumed for a ~75 deg lens, so those attempts were fitting a
geometrically impossible camera and could not have converged.

This does not optimise anything. It projects the map into one real frame under a
handful of physically plausible mountings and renders them beside the photo, so
the question "is any of these close?" gets answered by looking.

    python3 project_test.py --run run2 --frame 120 --out present/project_test.png
"""
import argparse
import csv
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, '/home/asas_labs/hudson')
from mapio import read_pcd_xyzi                        # noqa: E402
from rerender import load_keyframe_poses               # noqa: E402
from scipy.spatial.transform import Rotation           # noqa: E402

# straight from /camera/color/camera_info on run2_review
FX, FY, CX, CY = 835.17, 835.21, 639.37, 363.18
W, H = 1280, 720

# LiDAR frame is x-forward, y-left, z-up. A camera optical frame is x-right,
# y-down, z-forward. Each candidate is "which LiDAR axis does the camera look
# along", which is the only thing really in doubt -- the Ouster is mounted
# backward relative to travel and the camera faces forward.
CANDIDATES = {
    'cam +x (lidar fwd)':  [[0, -1, 0], [0, 0, -1], [1, 0, 0]],
    'cam -x (lidar back)': [[0, 1, 0], [0, 0, -1], [-1, 0, 0]],
    'cam +y (lidar left)': [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
    'cam -y (lidar right)': [[-1, 0, 0], [0, 0, -1], [0, -1, 0]],
}


def project(P, I, R_map_cam, t_cam):
    rel = (P - t_cam) @ R_map_cam            # world -> camera (R^T applied)
    z = rel[:, 2]
    m = (z > 1.0) & (z < 80.0)
    rel, z, ii = rel[m], z[m], I[m]
    u = (FX * rel[:, 0] / z + CX).astype(np.int32)
    v = (FY * rel[:, 1] / z + CY).astype(np.int32)
    k = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, z, ii = u[k], v[k], z[k], ii[k]
    img = np.zeros((H, W, 3), np.float32)
    if not len(u):
        return img, 0.0
    order = np.argsort(-z)
    u, v, z, ii = u[order], v[order], z[order], ii[order]
    from matplotlib import cm
    c = cm.jet(np.clip((z - 1.0) / 40.0, 0, 1))[:, :3]
    img[v, u] = c
    for dy, dx in ((0, 1), (1, 0), (1, 1)):
        img[np.clip(v + dy, 0, H - 1), np.clip(u + dx, 0, W - 1)] = c
    return img, 100.0 * len(u) / (W * H)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='run2')
    ap.add_argument('--frame', type=int, default=120)
    ap.add_argument('--map', default='maps/hudson_M4_merged')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    xyz, inten = read_pcd_xyzi(f'{a.map}/pointcloud_map_view.pcd')
    P = xyz.astype(np.float32)
    I = inten.astype(np.float32)
    print(f'  map {len(P):,} points', flush=True)

    rows = list(csv.DictReader(open(f'present/splat/{a.run}/frames.csv')))
    r = rows[a.frame]
    st = float(r['stamp'])
    t, k, q = load_keyframe_poses(f'liosam/{a.run}_gps/transformations.pcd')
    i = int(np.argmin(np.abs(t - st)))
    print(f'  frame {r["file"]}  stamp {st:.3f}  pose dt {t[i]-st:+.3f} s', flush=True)

    R_map_lidar = Rotation.from_quat(q[i]).as_matrix()
    t_lidar = k[i].astype(np.float32)

    photo = Image.open(f'present/splat/{a.run}/{r["file"]}').convert('RGB').resize((W, H))
    tiles = [(np.asarray(photo, np.float32) / 255.0, f'PHOTO  {r["file"]}')]
    for name, R_cl in CANDIDATES.items():
        R_lc = np.asarray(R_cl, np.float32).T          # camera -> lidar
        R_map_cam = R_map_lidar @ R_lc
        t_cam = t_lidar + R_map_lidar @ np.array([0.05, 0, 0], np.float32)
        img, cov = project(P, I, R_map_cam, t_cam)
        tiles.append((img, f'{name}   {cov:.1f}% of frame'))
        print(f'  {name:22s} covers {cov:5.1f}% of the frame', flush=True)

    # contact sheet, photo first
    from PIL import ImageDraw
    cols, rowsn = 2, (len(tiles) + 1) // 2
    sheet = Image.new('RGB', (W * cols // 2, H * rowsn // 2), (10, 12, 15))
    for n, (img, label) in enumerate(tiles):
        im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((W // 2, H // 2))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, W // 2, 16], fill=(0, 0, 0))
        d.text((5, 3), label, fill=(255, 220, 90))
        sheet.paste(im, ((n % cols) * W // 2, (n // cols) * H // 2))
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    sheet.save(a.out)
    print(f'  wrote {a.out}')


if __name__ == '__main__':
    sys.exit(main())
