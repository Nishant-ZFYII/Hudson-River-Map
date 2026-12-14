#!/usr/bin/env python3
"""Convert our binary x/y/z/rgb PCD to a binary PLY.

CloudCompare's Ubuntu package ships no LAS plugin and no qPCL, so it can read
neither our .las nor our .pcd. PLY is in its core and always works.

    ./splatenv/bin/python pcd_to_ply.py --pcd hudson_run2_clean2.pcd
"""
import argparse, os, sys, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--pcd', required=True)
ap.add_argument('--out', default=None)
ap.add_argument('--stride', type=int, default=1,
                help='keep every Nth point (for a lighter file)')
a = ap.parse_args()
src = a.pcd if os.path.isabs(a.pcd) else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), a.pcd)
out = a.out or src.rsplit('.', 1)[0] + '.ply'

f = open(src, 'rb'); hdr = {}
while True:
    line = f.readline()
    if not line: sys.exit('no DATA header')
    t = line.decode('ascii', 'replace').strip().split()
    if not t: continue
    if t[0] == 'DATA':
        if t[1] != 'binary': sys.exit(f'DATA is {t[1]}, need binary')
        break
    hdr[t[0]] = t[1:]
n = int(hdr['POINTS'][0])
step = sum(int(x) for x in hdr['SIZE'])
off = {}; o = 0
for nm, s in zip(hdr['FIELDS'], (int(x) for x in hdr['SIZE'])):
    off[nm] = o; o += s
for need in ('x', 'y', 'z', 'rgb'):
    if need not in off: sys.exit(f'no "{need}" field')

kept = n // a.stride + (1 if n % a.stride else 0)
rec = np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),
                ('red','u1'),('green','u1'),('blue','u1')])
g = open(out, 'wb')
g.write(("ply\nformat binary_little_endian 1.0\n"
         f"element vertex {kept}\n"
         "property float x\nproperty float y\nproperty float z\n"
         "property uchar red\nproperty uchar green\nproperty uchar blue\n"
         "end_header\n").encode())
t0 = time.time(); done = 0; written = 0
CH = 4_000_000
while done < n:
    k = min(CH, n - done)
    b = np.frombuffer(f.read(k * step), np.uint8).reshape(k, step)
    if a.stride > 1:
        start = (-done) % a.stride
        b = b[start::a.stride]
    r = np.empty(len(b), rec)
    for nm in 'xyz':
        r[nm] = b[:, off[nm]:off[nm]+4].copy().view(np.float32).ravel()
    c = b[:, off['rgb']:off['rgb']+3]           # stored b,g,r
    r['blue'], r['green'], r['red'] = c[:, 0], c[:, 1], c[:, 2]
    g.write(r.tobytes()); written += len(r); done += k
    sys.stdout.write(f'\r  {done:,}/{n:,}'); sys.stdout.flush()
g.close(); f.close()
if written != kept:                              # header must match exactly
    with open(out, 'r+b') as h:
        data = h.read(400); h.seek(0)
        h.write(data.replace(f'element vertex {kept}'.encode(),
                             f'element vertex {written}'.encode(), 1))
print(f'\n  {written:,} points -> {out} '
      f'({os.path.getsize(out)/1e9:.2f} GB, {time.time()-t0:.0f}s)')
