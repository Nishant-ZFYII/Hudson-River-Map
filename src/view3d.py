#!/usr/bin/env python3
"""Interactive 3D viewer for the Hudson cloud -- no browser, no Potree, no LOD.

Every point you ask for is uploaded to the GPU and drawn. What you see is the
data, so this is the reference to judge the map by.

    ./splatenv/bin/python view3d.py                     # pier head, 80 m
    ./splatenv/bin/python view3d.py --y -500 --len 120  # mid-esplanade
    ./splatenv/bin/python view3d.py --all               # whole 1.1 km (80.7 M)
    ./splatenv/bin/python view3d.py --pcd hudson_run2_full.pcd   # the old one

Mouse:  drag = rotate | scroll = zoom | ctrl+drag or middle-drag = pan
Keys:   +/- point size | R reset view | H full key list in the terminal
        Q or Esc to quit
"""
import argparse, os, sys, time
import numpy as np


def load(path, ylo, yhi):
    """Read a binary PCD with x y z rgb, keeping only a slice along y."""
    f = open(path, 'rb'); hdr = {}
    while True:
        line = f.readline()
        if not line:
            sys.exit(f'{path}: no DATA header found')
        L = line.decode('ascii', 'replace').strip()
        tok = L.split()
        if not tok: continue
        if tok[0] == 'DATA':
            if tok[1] != 'binary':
                sys.exit(f'{path}: DATA is {tok[1]}, this reader needs binary')
            break
        hdr[tok[0]] = tok[1:]
    n = int(hdr['POINTS'][0])
    step = sum(int(x) for x in hdr['SIZE'])
    off = {}; o = 0
    for nm, s in zip(hdr['FIELDS'], (int(x) for x in hdr['SIZE'])):
        off[nm] = o; o += s
    for need in ('x', 'y', 'z', 'rgb'):
        if need not in off: sys.exit(f'{path}: no "{need}" field')

    xs, cs = [], []
    CH = 4_000_000
    kept = 0
    for start in range(0, n, CH):
        k = min(CH, n - start)
        b = np.frombuffer(f.read(k * step), np.uint8).reshape(k, step)
        y = b[:, off['y']:off['y'] + 4].copy().view(np.float32).ravel()
        m = (y >= ylo) & (y <= yhi)
        if not m.any(): continue
        b = b[m]
        p = np.empty((len(b), 3), np.float32)
        for i, nm in enumerate('xyz'):
            p[:, i] = b[:, off[nm]:off[nm] + 4].copy().view(np.float32).ravel()
        # PCD packs rgb as 4 bytes in b,g,r,a order
        c = b[:, off['rgb']:off['rgb'] + 3][:, ::-1].astype(np.float32) / 255.0
        xs.append(p); cs.append(c); kept += len(b)
        sys.stdout.write(f'\r  read {min(start+k, n):,}/{n:,}  kept {kept:,}')
        sys.stdout.flush()
    print()
    if not xs: sys.exit('nothing in that y range -- the run spans -1076 .. +17')
    return np.vstack(xs), np.vstack(cs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pcd', default='hudson_run2_clean.pcd')
    ap.add_argument('--y', type=float, default=-1020.0,
                    help='centre along the esplanade (run spans -1076 .. +17)')
    ap.add_argument('--len', type=float, default=80.0, help='metres to load')
    ap.add_argument('--all', action='store_true', help='load the whole run')
    ap.add_argument('--max', type=float, default=90.0,
                    help='million points before it starts thinning')
    ap.add_argument('--size', type=float, default=1.5, help='initial point size')
    ap.add_argument('--front', default='0,0.3,1', help='view direction x,y,z')
    ap.add_argument('--zoom', type=float, default=0.25)
    ap.add_argument('--dry', action='store_true', help='load only, no window')
    ap.add_argument('--shot', default=None,
                    help='render one frame to this PNG and exit (no interaction)')
    a = ap.parse_args()

    path = a.pcd if os.path.isabs(a.pcd) else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), a.pcd)
    if not os.path.exists(path): sys.exit(f'no such file: {path}')

    lo, hi = (-1e9, 1e9) if a.all else (a.y - a.len / 2, a.y + a.len / 2)
    print(f'loading {os.path.basename(path)}'
          + ('  (whole run)' if a.all else f'  y {lo:.0f} .. {hi:.0f}'))
    t = time.time()
    xyz, rgb = load(path, lo, hi)
    print(f'  {len(xyz):,} points in {time.time()-t:.0f}s')

    cap = int(a.max * 1e6)
    if len(xyz) > cap:
        keep = np.random.default_rng(0).choice(len(xyz), cap, replace=False)
        keep.sort(); xyz, rgb = xyz[keep], rgb[keep]
        print(f'  thinned to {cap:,} to stay inside the GPU (raise with --max)')

    ctr = xyz.mean(0)
    print(f'  extent  x {xyz[:,0].min():.1f}..{xyz[:,0].max():.1f}'
          f'  y {xyz[:,1].min():.1f}..{xyz[:,1].max():.1f}'
          f'  z {xyz[:,2].min():.1f}..{xyz[:,2].max():.1f}')
    if a.dry:
        print('  --dry: not opening a window'); return

    import open3d as o3d
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
    pc.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64))
    del xyz, rgb

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window('Hudson Esplanade  -  ' + os.path.basename(path), 1600, 950)
    vis.add_geometry(pc)
    ro = vis.get_render_option()
    ro.background_color = np.array([0.02, 0.03, 0.04])
    ro.point_size = a.size
    ro.light_on = False                  # raw colour, no shading on top of it
    vc = vis.get_view_control()
    vc.set_lookat(ctr)
    vc.set_front([float(v) for v in a.front.split(',')])
    vc.set_up([0.0, 1.0, 0.0])
    vc.set_zoom(a.zoom)
    if a.shot:
        for _ in range(12):
            vis.poll_events(); vis.update_renderer()
        vis.capture_screen_image(a.shot, do_render=True)
        vis.destroy_window(); print(f'  wrote {a.shot}'); return
    print('\n  drag rotate | scroll zoom | ctrl+drag pan | +/- point size | Q quit')
    vis.run()
    vis.destroy_window()


if __name__ == '__main__':
    main()
