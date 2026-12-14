#!/usr/bin/env python3
"""Register run1 into run2's map frame, piecewise along the path.

run1 and run2 are each internally consistent -- run1's cloud projects into
run1's photographs exactly -- but the two LIO-SAM solutions do not share a
frame. Measured nearest-neighbour distance from run1 to run2 is 0.66-1.52 m
against run2's own 0.0129 m point spacing, and a single rigid transform does
not fix it (global ICP leaves the error essentially unchanged), because each
run carries its own drift.

So we solve a LOCAL rigid transform in a window sliding along run1's path and
interpolate between window centres. Over 30 m the drift inside either run is
small, so a rigid fit is a good model there.

Point-to-plane ICP, not point-to-point: a 1 km esplanade is nearly degenerate
along its own axis under point-to-point, which is how the first attempt at
this slid windows 10-35 m down the corridor. Normals from the reference make
the vertical structure (railings, benches, lamp posts, walls) carry the
along-track constraint.

    ./splatenv/bin/python reloc_run1.py --step 10 --win 30
"""
import argparse, json, sys, time
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
sys.path.insert(0, '/home/asas_labs/hudson/present')
import calib_io as C

HERE = '/home/asas_labs/hudson/present'
R1 = '/home/asas_labs/hudson/maps/run1_M5/pointcloud_map.pcd'
R2 = f'{HERE}/hudson_run2_clean3.pcd'


def load_xyz(path):
    f = open(path, 'rb'); hdr = {}
    while True:
        L = f.readline().decode('ascii', 'replace').strip(); t = L.split()
        if not t: continue
        if t[0] == 'DATA':
            assert t[1] == 'binary', t[1]; break
        hdr[t[0]] = t[1:]
    n = int(hdr['POINTS'][0]); sizes = [int(x) for x in hdr['SIZE']]
    step = sum(sizes); off = {}; o = 0
    for nm, s in zip(hdr['FIELDS'], sizes): off[nm] = o; o += s
    out = np.empty((n, 3), np.float32); k = 0; CH = 8_000_000
    while k < n:
        m = min(CH, n - k)
        b = np.frombuffer(f.read(m * step), np.uint8).reshape(m, step)
        for i, nm in enumerate('xyz'):
            out[k:k + m, i] = b[:, off[nm]:off[nm] + 4].copy().view(np.float32).ravel()
        k += m
    return out


def pc(a, voxel=None, normals=False):
    p = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(a.astype(np.float64)))
    if voxel: p = p.voxel_down_sample(voxel)
    if normals:
        p.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.4, max_nn=30))
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--step', type=float, default=10.0, help='m between window centres')
    ap.add_argument('--win', type=float, default=30.0, help='m half-width of a window')
    ap.add_argument('--voxel', type=float, default=0.05)
    ap.add_argument('--min_fit', type=float, default=0.10)
    ap.add_argument('--max_rmse', type=float, default=0.12)
    ap.add_argument('--max_jump', type=float, default=0.5,
                    help='reject a window whose correction differs from the\n'
                         'previous accepted one by more than this, in metres')
    ap.add_argument('--out', default='run1_reloc.npz')
    a = ap.parse_args()

    print('loading clouds ...', flush=True)
    t0 = time.time()
    x1 = load_xyz(R1); x2 = load_xyz(R2)
    print(f'  run1 {len(x1):,}   run2 {len(x2):,}   ({time.time()-t0:.0f}s)', flush=True)

    tr = C.PoseTrack('/home/asas_labs/hudson/liosam/run1_gps/transformations.pcd')
    seg = np.linalg.norm(np.diff(tr.xyz, axis=0), axis=1)
    s_pose = np.r_[0.0, np.cumsum(seg)]
    total = s_pose[-1]
    centres = np.arange(0, total + a.step, a.step)
    print(f'  run1 path {total:.1f} m -> {len(centres)} windows', flush=True)

    k1 = cKDTree(x1[:, :2]); k2 = cKDTree(x2[:, :2])
    Ts, ok, info, hist = [], [], [], []
    # Seed from the global ICP solution so window 0 does not have to travel the
    # whole 4.3 m offset in one go, and so its "jump" is measured against a
    # sensible prior rather than identity.
    try:
        Tprev = np.load(f'{HERE}/run1_to_run2_T.npy')
        print(f'  seeded from global ICP: {np.linalg.norm(Tprev[:3,3]):.2f} m', flush=True)
    except Exception:
        Tprev = np.eye(4)
    for i, s in enumerate(centres):
        c = np.array([np.interp(s, s_pose, tr.xyz[:, j]) for j in range(3)])
        i1 = k1.query_ball_point(c[:2], a.win)
        i2 = k2.query_ball_point(c[:2], a.win + 10.0)
        if len(i1) < 40000 or len(i2) < 40000:
            Ts.append(Tprev.copy()); ok.append(False); info.append((0.0, 9.9))
            print(f'  [{i+1:3d}/{len(centres)}] s={s:7.1f}  too few points -- hold',
                  flush=True)
            continue
        A = pc(x1[i1], a.voxel)
        B = pc(x2[i2], a.voxel, normals=True)
        # START FROM THE PREVIOUS WINDOW, not identity. Centres are 10 m apart
        # and their corrections differ by centimetres, so this keeps every solve
        # inside ICP's basin. Starting from identity is what let windows slide
        # 10-58 m down the corridor on the first attempt: the esplanade is
        # nearly degenerate along its own axis and ICP happily walks along it.
        # Predict this window from the last two: the drift field is smooth, so a
        # constant-velocity extrapolation lands within centimetres and ICP only
        # has to polish.
        T = Tprev.copy()
        if len(hist) >= 2:
            T[:3, 3] = Tprev[:3, 3] + (hist[-1][:3, 3] - hist[-2][:3, 3])
        # TIGHT ladder. The init is good to ~2 cm, so a 1.0 m correspondence
        # distance only buys ICP room to walk along the corridor -- which is
        # exactly how windows 37+ slid 5 m while keeping a 0.067 m RMSE. A slid
        # solution on a 1 km esplanade fits just as well as the right one, so
        # RMSE cannot detect it; the only defence is to deny the search space.
        for thr in (0.40, 0.25, 0.12):
            r = o3d.pipelines.registration.registration_icp(
                A, B, thr, T,
                o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=60))
            T = r.transformation
        e = o3d.pipelines.registration.evaluate_registration(A, B, 0.15, T)
        jump = float(np.linalg.norm(T[:3, 3] - Tprev[:3, 3]))
        # Accept on inlier RMSE, not fitness. run1_M5 is the raw map and run2 is
        # the CLEANED cloud -- pedestrians and far field were removed from run2 --
        # so a large share of run1 points have no counterpart by construction and
        # fitness is low even for a perfect fit. RMSE among the points that DO
        # correspond is the honest measure of alignment.
        good = (e.inlier_rmse < a.max_rmse and e.fitness >= a.min_fit
                and (i == 0 or jump < a.max_jump))
        if good:
            Tprev = T.copy(); hist.append(T.copy())
        else:
            T = Tprev.copy()              # hold the last good one; filled later
        Ts.append(T); ok.append(good); info.append((e.fitness, e.inlier_rmse))
        print(f'  [{i+1:3d}/{len(centres)}] s={s:7.1f}  shift {np.linalg.norm(T[:3,3]):5.2f} m  '
              f'jump {jump:5.3f} m  fitness {e.fitness:.3f}  rmse {e.inlier_rmse:.4f} m  '
              f'{"ok" if good else "REJECT"}', flush=True)
    Ts = np.array(Ts); ok = np.array(ok); info = np.array(info)
    print(f'\n  {ok.sum()}/{len(ok)} windows accepted', flush=True)
    np.savez(a.out if os.path.isabs(a.out) else f'{HERE}/{a.out}', centres=centres, T=Ts, ok=ok, info=info,
             s_pose=s_pose, xyz=tr.xyz, t=tr.t)
    print(f'  wrote {HERE}/{a.out}')


if __name__ == '__main__':
    main()
