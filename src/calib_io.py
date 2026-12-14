#!/usr/bin/env python3
"""ROS-free readers for LIO-SAM poses and binary PCD maps, plus pinhole+plumb_bob
projection. rerender.py and mapio.py both import rosbag2_py at module scope and
ROS 2 is not installed on this machine any more, so the pieces needed for
lidar->camera work are reimplemented here.

Intrinsics below are decoded from /camera/color/camera_info in the ORIGINAL
(un-slimmed) run 1 bag -- not from review_bags, and not COLMAP's fitted value.
An earlier attempt in this project optimised with fx=1791.4, a 39 deg FOV on a
74.9 deg lens, and therefore could not converge.
"""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

# /camera/color/camera_info, original run 1 bag, frame camera_color_optical_frame
FX, FY = 835.1669, 835.2072
CX, CY = 639.3729, 363.1763
W, H = 1280, 720
# plumb_bob, OpenCV order k1 k2 p1 p2 k3
DIST = np.array([0.113033, -0.324241, -0.000173, -0.000237, 0.250058])


def load_keyframe_poses(path):
    """transformations.pcd -> (t, xyz, Rotation). LIO-SAM cloudKeyPoses6D.

    Record is x y z intensity roll pitch yaw as 7 float32 then time as float64.
    Post-loop-closure, same frame as GlobalMap.pcd.
    """
    d = open(path, 'rb').read()
    i = d.find(b'DATA binary\n') + len(b'DATA binary\n')
    body, rec = d[i:], 36
    n = len(body) // rec
    arr = np.zeros((n, 8))
    flo = np.frombuffer(body[:n * rec], dtype=np.uint8).reshape(n, rec)
    arr[:, :7] = flo[:, :28].copy().view(np.float32).reshape(n, 7)
    arr[:, 7] = flo[:, 28:36].copy().view(np.float64).reshape(n)
    arr = arr[arr[:, 7].argsort()]
    keep = np.r_[True, np.diff(arr[:, 7]) > 1e-6]      # Slerp needs strict increase
    dropped = int((~keep).sum())
    arr = arr[keep]
    return arr[:, 7], arr[:, 0:3], Rotation.from_euler('xyz', arr[:, 4:7]), dropped


class PoseTrack:
    """Interpolates the LiDAR pose to an arbitrary timestamp.

    Nearest-keyframe lookup has a median error of 0.15-0.21 s on these frames,
    which is metres of vehicle motion. Slerp + linear interpolation removes that
    and makes every extracted frame usable instead of only the tightly synced few.
    """

    def __init__(self, path):
        self.t, self.xyz, self.rot, self.dropped = load_keyframe_poses(path)
        self.slerp = Slerp(self.t, self.rot)

    def span(self):
        return self.t[0], self.t[-1]

    def at(self, ts):
        ts = np.clip(ts, self.t[0], self.t[-1])
        p = np.empty(3)
        for k in range(3):
            p[k] = np.interp(ts, self.t, self.xyz[:, k])
        return p, self.slerp([ts])[0]


def read_pcd_xyzi(path, max_points=None, stride=None):
    """Binary PCD with FIELDS x y z intensity, TYPE F, SIZE 4 -> (xyz, intensity)."""
    with open(path, 'rb') as f:
        head = b''
        while b'DATA' not in head:
            chunk = f.read(4096)
            if not chunk:
                raise ValueError('no DATA header in %s' % path)
            head += chunk
        hpos = head.find(b'\n', head.find(b'DATA')) + 1
        txt = head[:hpos].decode('ascii', 'replace')
        meta = {}
        for line in txt.splitlines():
            parts = line.split()
            if parts:
                meta[parts[0].upper()] = parts[1:]
        if 'binary' not in ' '.join(meta.get('DATA', [])):
            raise ValueError('only DATA binary supported, got %r' % meta.get('DATA'))
        fields = [x.lower() for x in meta['FIELDS']]
        sizes = [int(x) for x in meta['SIZE']]
        npts = int(meta['POINTS'][0])
        rec = sum(sizes)
        f.seek(hpos)
        raw = np.frombuffer(f.read(npts * rec), dtype=np.uint8)
    raw = raw[:(len(raw) // rec) * rec].reshape(-1, rec)
    if stride and stride > 1:
        raw = raw[::stride]
    off, cols = 0, {}
    for name, sz in zip(fields, sizes):
        cols[name] = raw[:, off:off + sz].copy().view(np.float32).reshape(-1)
        off += sz
    xyz = np.stack([cols['x'], cols['y'], cols['z']], axis=1).astype(np.float64)
    inten = cols.get('intensity', np.zeros(len(xyz), np.float32)).astype(np.float64)
    if max_points and len(xyz) > max_points:
        sel = np.random.default_rng(0).choice(len(xyz), max_points, replace=False)
        xyz, inten = xyz[sel], inten[sel]
    return xyz, inten


def project(p_cam, dist=DIST):
    """Camera-frame points (x right, y down, z forward) -> pixels, plumb_bob applied.

    Returns (u, v, z, mask) where mask selects points in front of the camera and
    inside the image.
    """
    z = p_cam[:, 2]
    good = z > 0.3
    xn = np.zeros(len(z)); yn = np.zeros(len(z))
    xn[good] = p_cam[good, 0] / z[good]
    yn[good] = p_cam[good, 1] / z[good]
    k1, k2, p1, p2, k3 = dist
    r2 = xn * xn + yn * yn
    rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = xn * rad + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn)
    yd = yn * rad + p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn
    u = FX * xd + CX
    v = FY * yd + CY
    m = good & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return u, v, z, m


# Which LiDAR axis does the camera look along? Rows are the camera axes
# (x right, y down, z forward) expressed in the LiDAR frame (x fwd, y left, z up).
# The Ouster is mounted backward relative to travel and the camera faces forward,
# so 'cam -x' is the physically expected one.
CANDIDATES = {
    'cam +x (lidar fwd)':   np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float),
    'cam -x (lidar back)':  np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]], float),
    'cam +y (lidar left)':  np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float),
    'cam -y (lidar right)': np.array([[-1, 0, 0], [0, 0, -1], [0, -1, 0]], float),
}
