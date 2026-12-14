#!/usr/bin/env python3
"""Extract posed-ish camera frames for a Gaussian-splat reconstruction.

Pulls a time window of /camera/color/image_raw out of an original (un-slimmed)
bag and writes JPEGs, plus a CSV of the LIO-SAM pose nearest each frame.

Important caveat on the poses. There is NO camera->LiDAR extrinsic anywhere in
this project (`sensor_kit_calibration.yaml` has one entry, `os_lidar`, and the
camera has no frame at all). So the LiDAR pose is NOT the camera pose -- it is
the camera pose composed with an unknown constant rigid offset, applied in the
camera's own frame, which does not cancel out globally. The CSV is therefore an
INITIALISATION HINT and a sanity reference, not ground truth. Real camera poses
have to come from SfM (COLMAP/GLOMAP) over these images.

    python3 extract_frames.py --bag <dir> --t0 <unix> --t1 <unix> \
                              --poses liosam/run1_gps/transformations.pcd \
                              --out present/splat/run1 --hz 4
"""
import argparse
import csv
import os
import sys

import numpy as np
import rosbag2_py
from PIL import Image
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

sys.path.insert(0, '/home/asas_labs/hudson')
from rerender import load_keyframe_poses          # noqa: E402
from scipy.spatial.transform import Rotation      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bag', required=True)
    ap.add_argument('--t0', type=float, required=True)
    ap.add_argument('--t1', type=float, required=True)
    ap.add_argument('--poses', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--hz', type=float, default=4.0)
    ap.add_argument('--topic', default='/camera/color/image_raw')
    ap.add_argument('--quality', type=int, default=95)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    kt, kxyz, kq = load_keyframe_poses(a.poses)
    yaw = Rotation.from_quat(kq).as_euler('xyz')[:, 2]

    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=a.bag, storage_id='mcap'),
           rosbag2_py.ConverterOptions('', ''))
    types = {x.name: x.type for x in r.get_all_topics_and_types()}
    if a.topic not in types:
        print(f'!!! {a.topic} not in bag'); return 1
    r.set_filter(rosbag2_py.StorageFilter(topics=[a.topic]))
    r.seek(int(a.t0 * 1e9))                      # index seek, no full scan
    msg_t = get_message(types[a.topic])

    rows, n_seen, n_kept = [], 0, 0
    min_dt = 1.0 / a.hz
    last = -1e18
    while r.has_next():
        _, data, tns = r.read_next()
        t = tns * 1e-9
        if t > a.t1:
            break
        n_seen += 1
        if t - last < min_dt:
            continue
        last = t
        m = deserialize_message(data, msg_t)
        img = np.frombuffer(m.data, dtype=np.uint8).reshape(m.height, m.width, 3)
        if m.encoding == 'bgr8':
            img = img[:, :, ::-1]
        name = f'{n_kept:05d}.jpg'
        Image.fromarray(img).save(os.path.join(a.out, name), quality=a.quality)
        i = int(np.argmin(np.abs(kt - t)))
        rows.append([name, f'{t:.6f}', f'{kxyz[i,0]:.4f}', f'{kxyz[i,1]:.4f}',
                     f'{kxyz[i,2]:.4f}', f'{np.degrees(yaw[i]):.3f}',
                     f'{abs(kt[i]-t):.3f}'])
        n_kept += 1
        if n_kept % 50 == 0:
            print(f'  {n_kept} frames', flush=True)

    with open(os.path.join(a.out, 'frames.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['file', 'stamp', 'lidar_x', 'lidar_y', 'lidar_z',
                    'lidar_yaw_deg', 'pose_dt_s'])
        w.writerows(rows)
    print(f'  {n_kept} frames written from {n_seen} in window -> {a.out}')
    print('  frames.csv holds the nearest LiDAR pose per frame (hint, not truth)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
