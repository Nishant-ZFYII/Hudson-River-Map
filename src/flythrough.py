#!/usr/bin/env python3
"""Fly the real trajectory through the point cloud and write an mp4.

The virtual camera is placed where the real camera was: LIO-SAM pose track
composed with the solved LiDAR->camera extrinsic, rendered with the real
intrinsics (f = 835 px, 1280x720) so the field of view matches the footage.

    ./splatenv/bin/python flythrough.py --pcd hudson_run2_clean3.pcd
    ./splatenv/bin/python flythrough.py --pcd hudson_run2_clean3.pcd \
        --t0 196 --t1 510 --speed 4 --out pier.mp4

--orient path  (default) aims the camera along the smoothed path: steady, the
               way a dashcam looks. --orient real uses the recorded attitude,
               which is faithful but wobbles.
"""
import argparse, json, os, subprocess, sys, time
import numpy as np
sys.path.insert(0, '/home/asas_labs/hudson/present')
import calib_io as C
from view3d import load as load_pcd

HERE = '/home/asas_labs/hudson/present'


def smooth(a, win):
    if win < 3: return a
    k = np.ones(win) / win
    pad = win // 2
    out = np.empty_like(a)
    for j in range(a.shape[1]):
        p = np.r_[np.full(pad, a[0, j]), a[:, j], np.full(pad, a[-1, j])]
        out[:, j] = np.convolve(p, k, 'valid')[:len(a)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pcd', default='hudson_run2_clean3.pcd')
    ap.add_argument('--run', default='run2')
    ap.add_argument('--out', default='flythrough.mp4')
    ap.add_argument('--t0', type=float, default=None, help='seconds into the run')
    ap.add_argument('--t1', type=float, default=None)
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--speed', type=float, default=12.0, help='x real time')
    ap.add_argument('--max', type=float, default=25.0, help='million points to draw')
    ap.add_argument('--w', type=int, default=1280)
    ap.add_argument('--h', type=int, default=720)
    ap.add_argument('--size', type=float, default=2.5, help='point size')
    ap.add_argument('--orient', choices=['path', 'real'], default='path')
    ap.add_argument('--smooth', type=float, default=1.5, help='seconds of smoothing')
    ap.add_argument('--lift', type=float, default=0.0, help='raise camera by N m')
    ap.add_argument('--frames', type=int, default=0, help='stop after N frames (test)')
    ap.add_argument('--znear', type=float, default=0.15)
    ap.add_argument('--zfar', type=float, default=150.0)
    a = ap.parse_args()

    cal = json.load(open(f'{HERE}/extrinsic_solved.json'))
    R_cl = np.array(cal['R_cam_lidar']); t_cl = np.array(cal['t_cam_in_lidar_m'])
    track = C.PoseTrack(f'/home/asas_labs/hudson/liosam/{a.run}_gps/transformations.pcd')
    t_base = track.t[0]
    lo = t_base + (a.t0 if a.t0 is not None else 0.0)
    hi = t_base + (a.t1 if a.t1 is not None else track.t[-1] - t_base)
    lo, hi = max(lo, track.t[0]), min(hi, track.t[-1])
    dur = (hi - lo) / a.speed
    nfr = max(int(dur * a.fps), 2)
    if a.frames: nfr = min(nfr, a.frames)
    ts = np.linspace(lo, hi, nfr)
    print(f'  {hi-lo:.0f}s of run at {a.speed:g}x -> {dur:.0f}s of video, {nfr} frames')

    # camera centre in world = lidar pose applied to the camera's offset
    rots = track.slerp(ts)
    pos = np.stack([np.interp(ts, track.t, track.xyz[:, i]) for i in range(3)], 1)
    cam_w = np.array([r.apply(t_cl) for r in rots]) + pos
    win = max(int(a.smooth * a.fps), 1)
    cam_s = smooth(cam_w, win)
    cam_s[:, 2] += a.lift

    R_list = []
    if a.orient == 'real':
        for r in rots:
            R_list.append(R_cl @ r.as_matrix().T)        # world -> cam
    else:
        d = np.gradient(cam_s, axis=0)
        d = smooth(d, win)
        up = np.array([0.0, 0.0, 1.0])
        for i in range(nfr):
            f = d[i]
            n = np.linalg.norm(f)
            f = f / n if n > 1e-9 else np.array([1.0, 0, 0])
            rgt = np.cross(f, up); rn = np.linalg.norm(rgt)
            if rn < 1e-6: rgt = np.array([0.0, -1.0, 0.0]); rn = 1.0
            rgt /= rn
            dwn = np.cross(f, rgt)
            R_list.append(np.stack([rgt, dwn, f]))        # rows = world->cam
    print(f'  camera height {cam_s[:,2].mean():.2f} m (mean), orient = {a.orient}')

    xyz, rgb = load_pcd(os.path.join(HERE, a.pcd), -1e9, 1e9)
    cap = int(a.max * 1e6)
    if len(xyz) > cap:
        k = np.random.default_rng(0).choice(len(xyz), cap, replace=False); k.sort()
        xyz, rgb = xyz[k], rgb[k]
        print(f'  drawing {cap:,} of the cloud (raise with --max)')

    import open3d as o3d
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
    pc.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64))
    del xyz, rgb

    vis = o3d.visualization.Visualizer()
    vis.create_window('flythrough', a.w, a.h, visible=True)
    vis.add_geometry(pc)
    ro = vis.get_render_option()
    ro.background_color = np.array([0.02, 0.03, 0.04])
    ro.point_size = a.size
    ro.light_on = False
    vc = vis.get_view_control()
    # Open3D derives its near plane from the scene extent. The cloud spans
    # 1093 m, so everything within several metres of the camera gets clipped
    # away -- which empties the bottom of the frame where the ground should be.
    vc.set_constant_z_near(a.znear)
    vc.set_constant_z_far(a.zfar)

    intr = o3d.camera.PinholeCameraIntrinsic()
    f = C.FX * (a.w / C.W)                      # keep the real field of view
    intr.set_intrinsics(a.w, a.h, f, f, a.w / 2 - 0.5, a.h / 2 - 0.5)
    par = o3d.camera.PinholeCameraParameters()
    par.intrinsic = intr

    out = os.path.join(HERE, a.out)
    ff = subprocess.Popen(
        ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
         '-s', f'{a.w}x{a.h}', '-r', str(a.fps), '-i', '-',
         '-c:v', 'libx264', '-preset', 'medium', '-crf', '20',
         '-pix_fmt', 'yuv420p', out], stdin=subprocess.PIPE)

    t0 = time.time()
    for i in range(nfr):
        E = np.eye(4); E[:3, :3] = R_list[i]; E[:3, 3] = -R_list[i] @ cam_s[i]
        par.extrinsic = E
        try:
            vc.convert_from_pinhole_camera_parameters(par, allow_arbitrary=True)
        except TypeError:
            vc.convert_from_pinhole_camera_parameters(par)
        vis.poll_events(); vis.update_renderer()
        img = (np.asarray(vis.capture_screen_float_buffer(do_render=True)) * 255
               ).astype(np.uint8)
        ff.stdin.write(img.tobytes())
        if i % 20 == 0 or i == nfr - 1:
            el = time.time() - t0
            eta = el / (i + 1) * (nfr - i - 1)
            sys.stdout.write(f'\r  frame {i+1}/{nfr}  {el:.0f}s elapsed  ETA {eta:.0f}s   ')
            sys.stdout.flush()
    ff.stdin.close(); ff.wait()
    vis.destroy_window()
    print(f'\n  wrote {out}  ({os.path.getsize(out)/1e6:.0f} MB, {time.time()-t0:.0f}s)')


if __name__ == '__main__':
    main()
