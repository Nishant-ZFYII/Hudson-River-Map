#!/usr/bin/env python3
"""Does the LiDAR project onto the photograph? Contact sheet of candidate mountings.

Unlike the August attempt this uses the intrinsics actually reported by
/camera/color/camera_info (fx=835.17, 74.9 deg FOV) and applies the plumb_bob
distortion coefficients. The earlier run optimised fx=1791.4 -- a 39 deg FOV --
so it was fitting a geometrically impossible camera and could not converge.

Nothing is optimised here. The map is projected into one real frame under four
physically plausible mountings and rendered beside the photo, so "is any of these
close?" is answered by looking.

    python3 calib_probe.py --run run2 --frame 150 --out calib_probe_run2.png
"""
import argparse, csv, os, sys
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, '/home/asas_labs/hudson/present')
import calib_io as C

HUD = '/home/asas_labs/hudson'


def colourise_depth(z, lo=1.0, hi=45.0):
    from matplotlib import cm
    return (cm.turbo(np.clip((z - lo) / (hi - lo), 0, 1))[:, :3] * 255).astype(np.uint8)


def render(photo, xyz, inten, p_lid, R_lid, R_cam_lidar, t_cam_in_lidar, radius=1):
    """Project world points into the camera and draw them over the photo."""
    # world -> lidar
    p_l = R_lid.inv().apply(xyz - p_lid)
    # lidar -> camera
    p_c = (p_l - t_cam_in_lidar) @ R_cam_lidar.T
    u, v, z, m = C.project(p_c)
    u, v, z = u[m].astype(np.int32), v[m].astype(np.int32), z[m]
    out = np.array(photo).copy()
    if not len(u):
        return out, 0
    order = np.argsort(-z)                      # far first so near overwrites
    u, v, z = u[order], v[order], z[order]
    col = colourise_depth(z)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            uu = np.clip(u + dx, 0, C.W - 1); vv = np.clip(v + dy, 0, C.H - 1)
            out[vv, uu] = col
    return out, len(u)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='run2')
    ap.add_argument('--frame', type=int, default=150)
    ap.add_argument('--stride', type=int, default=3)
    ap.add_argument('--range', type=float, default=60.0)
    ap.add_argument('--out', default='calib_probe.png')
    a = ap.parse_args()

    sdir = os.path.join(HUD, 'present/splat', a.run)
    rows = list(csv.DictReader(open(os.path.join(sdir, 'frames.csv'))))
    row = rows[a.frame]
    stamp = float(row['stamp'])
    photo = Image.open(os.path.join(sdir, row['file'])).convert('RGB')
    print('  frame %s  stamp %.3f  (csv pose_dt %.3f s)' % (row['file'], stamp, float(row['pose_dt_s'])))

    track = C.PoseTrack(os.path.join(HUD, 'liosam', a.run + '_gps', 'transformations.pcd'))
    t0, t1 = track.span()
    if not (t0 <= stamp <= t1):
        print('  WARNING stamp outside pose span %.3f..%.3f' % (t0, t1))
    p_lid, R_lid = track.at(stamp)
    print('  interpolated pose xyz=%s rpy_deg=%s' % (
        np.round(p_lid, 3), np.round(R_lid.as_euler('xyz', degrees=True), 2)))

    mp = os.path.join(HUD, 'liosam', a.run + '_gps', 'GlobalMap.pcd')
    print('  loading %s (stride %d) ...' % (os.path.basename(mp), a.stride))
    xyz, inten = C.read_pcd_xyzi(mp, stride=a.stride)
    print('  %d points loaded' % len(xyz))
    d = np.linalg.norm(xyz - p_lid, axis=1)
    near = d < a.range
    xyz, inten = xyz[near], inten[near]
    print('  %d points within %.0f m of the camera' % (len(xyz), a.range))

    panels = [('photograph', np.array(photo))]
    for name, Rcl in C.CANDIDATES.items():
        img, n = render(photo, xyz, inten, p_lid, R_lid, Rcl, np.zeros(3))
        panels.append(('%s  [%d px]' % (name, n), img))
        print('  %-24s %7d points land in frame' % (name, n))

    cols, scale = 1, 0.5
    tw, th = int(C.W * scale), int(C.H * scale)
    sheet = Image.new('RGB', (tw, th * len(panels) + 22 * len(panels)), (16, 16, 18))
    dr = ImageDraw.Draw(sheet)
    for i, (lbl, img) in enumerate(panels):
        y = i * (th + 22)
        sheet.paste(Image.fromarray(img).resize((tw, th), Image.LANCZOS), (0, y + 22))
        dr.text((6, y + 5), lbl, fill=(235, 235, 240))
    sheet.save(a.out)
    print('  wrote %s  (%dx%d)' % (a.out, sheet.width, sheet.height))


if __name__ == '__main__':
    main()
