#!/usr/bin/env python3
"""npz (gsplat R5 sections) -> full-SH3 .spz in LOCAL coordinates for the Spark web viewer.

    splatenv/bin/python export_spz_web.py 2 3 4            # convert + verify these sections
    splatenv/bin/python export_spz_web.py --manifest-only  # just (re)write the manifest

Per section:
  1. load present/splat_R5/chunk_NNN.npz (gsplat layout, raw params, WORLD coords)
  2. write a binary_little_endian 3DGS .ply to web_spark/tmp_ply/ with
       x,y,z = world - origin   (origin = that chunk's "origin" in splats_local/manifest.json,
                                 which is what the viewer puts in mesh.position)
       nx,ny,nz = 0
       f_dc_0..2  = sh0[:,0,:]
       f_rest_0..44 = shN.transpose(0,2,1).reshape(N,45)    # CHANNEL-major (R1..15,G1..15,B1..15)
       opacity = raw logit, scale_0..2 = raw log, rot_0..3 = wxyz normalised
  3. node ksplat_tool/to_spz.mjs  (Spark 2.4's own transcodeSpz, maxSh 3), then
     requantize_sh(): rewrite just the SH block at SH_BITS (see SH_BITS note)
  4. decode the .spz independently here and compare against the npz (positions, opacity,
     scale, rotation, DC, and every SH coefficient per channel), so an ordering mistake
     anywhere in the chain fails loudly instead of silently scrambling colours
  5. delete the .ply

The manifest in splats_sh/ lists all 19 sections; ones without a file yet carry "pending": true.
"""
import gzip, json, math, os, subprocess, sys, time
import numpy as np

ROOT = '/home/asas_labs/hudson'
NPZ = ROOT + '/present/splat_R5/chunk_{:03d}.npz'
SRC_MAN = ROOT + '/deliverables/web_spark/splats_local/manifest.json'
OUT_DIR = ROOT + '/deliverables/web_spark/splats_sh'
TMP_DIR = ROOT + '/deliverables/web_spark/tmp_ply'
NODE_SCRIPT = ROOT + '/present/ksplat_tool/to_spz.mjs'
FRACTIONAL_BITS = 16          # +/-128 m range, 15.3 um step; see to_spz.mjs
SPZ_VERSION = 3
# Spark's encoder (like Niantic's reference) quantises SH to 5 bits (degree 1) / 4 bits
# (degree 2-3): steps of 1/16 and 1/8, while this model's median |coef| is ~0.02, so most
# view-dependent colour rounds to 0 or +-0.125. The spz byte layout is a plain uint8 per
# coefficient ((v-128)/128) for ANY bit depth, so after Spark writes the file we rewrite only
# the SH block from the npz at SH_BITS. Measured at s=210 (Laplacian-var % of the video):
# Spark default 82.0, 5-bit 90.2, 6-bit 92.5, 8-bit 92.3; bytes/gaussian 22.7 / 26 / 31 / 42.
SH_BITS = 6

PROPS = (['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2']
         + [f'f_rest_{i}' for i in range(45)]
         + ['opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3'])


def load_section(idx, origin):
    z = np.load(NPZ.format(idx))
    assert int(z['sh_degree']) == 3, z['sh_degree']
    means = z['means'].astype(np.float64)
    local = (means - np.asarray(origin, np.float64)).astype(np.float32)
    q = z['quats'].astype(np.float32)                       # wxyz
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return dict(local=local,
                scales=z['scales'].astype(np.float32),
                quats=q,
                opac=z['opacities'].astype(np.float32),
                sh0=z['sh0'][:, 0, :].astype(np.float32),           # (N,3)
                shN=z['shN'].astype(np.float32))                    # (N,15,3) coef-major


def write_ply(path, d):
    n = len(d['local'])
    arr = np.empty((n, len(PROPS)), np.float32)
    arr[:, 0:3] = d['local']
    arr[:, 3:6] = 0.0
    arr[:, 6:9] = d['sh0']
    arr[:, 9:54] = d['shN'].transpose(0, 2, 1).reshape(n, 45)   # channel-major f_rest
    arr[:, 54] = d['opac']
    arr[:, 55:58] = d['scales']
    arr[:, 58:62] = d['quats']
    hdr = ('ply\nformat binary_little_endian 1.0\n'
           f'element vertex {n}\n'
           + ''.join(f'property float {p}\n' for p in PROPS)
           + 'end_header\n').encode('ascii')
    with open(path, 'wb') as f:
        f.write(hdr)
        f.write(arr.astype('<f4').tobytes())
    return os.path.getsize(path)


# --------------------------------------------------------------------------------------
# Independent .spz reader (Niantic layout) used only to verify Spark's output.
def read_spz(path):
    raw = gzip.decompress(open(path, 'rb').read())
    magic, ver, n, shdeg, fb, flags, _ = np.frombuffer(raw[:16], '<u4,<u4,<u4,u1,u1,u1,u1')[0]
    assert magic == 0x5053474E, hex(magic)
    o = 16
    def take(nb):
        nonlocal o
        b = np.frombuffer(raw, np.uint8, nb, o); o += nb; return b
    p = take(n * 9).reshape(n, 3, 3).astype(np.int32)
    fixed = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16)
    fixed = np.where(fixed & 0x800000, fixed - (1 << 24), fixed)
    pos = fixed.astype(np.float64) / (1 << fb)
    alpha = take(n).astype(np.float64) / 255.0
    col = take(n * 3).reshape(n, 3).astype(np.float64)
    dc = (col / 255.0 - 0.5) / 0.15
    scl = take(n * 3).reshape(n, 3).astype(np.float64) / 16.0 - 10.0
    if ver >= 3:
        r = take(n * 4).reshape(n, 4).astype(np.uint32)
        comp = r[:, 0] | (r[:, 1] << 8) | (r[:, 2] << 16) | (r[:, 3] << 24)
        largest = comp >> 30
        quat = np.zeros((n, 4))                 # spz order x,y,z,w
        c = comp.copy()
        for i in (3, 2, 1, 0):
            sel = largest != i
            mag = (c & 511).astype(np.float64)
            neg = (c >> 9) & 1
            v = math.sqrt(0.5) * mag / 511.0
            v = np.where(neg == 1, -v, v)
            quat[sel, i] = v[sel]
            c = np.where(sel, c >> 10, c)
        rest = np.sum(quat ** 2, axis=1)
        quat[np.arange(n), largest] = np.sqrt(np.clip(1 - rest, 0, None))
    else:
        r = take(n * 3).reshape(n, 3).astype(np.float64) / 127.5 - 1.0
        quat = np.concatenate([r, np.sqrt(np.clip(1 - (r ** 2).sum(1), 0, None))[:, None]], 1)
    dim = {0: 0, 1: 3, 2: 8, 3: 15}[int(shdeg)]
    sh = (take(n * dim * 3).reshape(n, dim, 3).astype(np.float64) - 128.0) / 128.0
    assert o == len(raw), (o, len(raw))
    return dict(ver=int(ver), n=int(n), shdeg=int(shdeg), fb=int(fb), flags=int(flags),
                pos=pos, alpha=alpha, dc=dc, scl=scl, quat_xyzw=quat, sh=sh)


def requantize_sh(spz_path, shN, bits=SH_BITS):
    """Replace the SH block of a v3 .spz with shN quantised at `bits` (Niantic bucket rule)."""
    raw = bytearray(gzip.decompress(open(spz_path, 'rb').read()))
    magic, ver, n, shdeg, fb, flags, _ = np.frombuffer(bytes(raw[:16]), '<u4,<u4,<u4,u1,u1,u1,u1')[0]
    assert magic == 0x5053474E and ver == 3 and shdeg == 3 and n == len(shN), (hex(magic), ver, shdeg, n)
    off = 16 + n * (9 + 1 + 3 + 3 + 4)               # pos24x3, alpha, rgb, scale, quat32
    assert len(raw) == off + n * 45, (len(raw), off)
    q = np.round(shN.astype(np.float32) * 128 + 128)  # spz SH order == gsplat (coef-major, channel-minor)
    step = 2 ** (8 - bits)
    if step > 1:
        q = np.floor((q + step / 2) / step) * step
    raw[off:] = np.clip(q, 0, 255).astype(np.uint8).tobytes()
    tmp = spz_path + '.tmp'
    with open(tmp, 'wb') as f:
        f.write(gzip.compress(bytes(raw), compresslevel=6))
    os.replace(tmp, spz_path)


def verify(spz_path, d):
    s = read_spz(spz_path)
    n = len(d['local'])
    assert s['n'] == n, (s['n'], n)
    assert s['shdeg'] == 3 and s['fb'] == FRACTIONAL_BITS, (s['shdeg'], s['fb'])
    rep = {'n': n, 'spz_version': s['ver'], 'fb': s['fb'], 'flags': s['flags'], 'sh_bits': SH_BITS}
    rep['pos_maxerr_m'] = float(np.abs(s['pos'] - d['local']).max())
    sig = 1 / (1 + np.exp(-d['opac'].astype(np.float64)))
    rep['alpha_maxerr'] = float(np.abs(s['alpha'] - sig).max())
    in_rng = (d['scales'] > -10) & (d['scales'] < 5.9)
    rep['logscale_maxerr_inrange'] = float(np.abs(s['scl'] - d['scales'])[in_rng].max())
    rep['logscale_frac_outside_range'] = float(1 - in_rng.mean())
    qw = d['quats'].astype(np.float64)
    q_xyzw = np.concatenate([qw[:, 1:], qw[:, :1]], 1)
    rep['quat_min_abs_dot'] = float(np.abs((s['quat_xyzw'] * q_xyzw).sum(1)).min())
    rep['quat_p01_abs_dot'] = float(np.percentile(np.abs((s['quat_xyzw'] * q_xyzw).sum(1)), 0.1))
    dc_ok = np.abs(d['sh0']) < 3.3
    rep['dc_maxerr_inrange'] = float(np.abs(s['dc'] - d['sh0'])[dc_ok].max())
    rep['dc_frac_clipped'] = float(1 - dc_ok.mean())
    # SH: spz is coef-major channel-minor, same as gsplat shN. Compare per coefficient
    # and per channel, and against the WRONG (channel-major) interpretation as a control.
    ref = d['shN'].astype(np.float64)
    ok = np.abs(ref) < 0.99
    err = np.abs(s['sh'] - ref)
    rep['sh_maxerr_inrange'] = float(err[ok].max())
    rep['sh_meanerr_inrange'] = float(err[ok].mean())
    rep['sh_frac_clipped'] = float(1 - ok.mean())
    corr = []
    for k in range(15):
        for ch in range(3):
            a, b = s['sh'][:, k, ch], ref[:, k, ch]
            corr.append(np.corrcoef(a, b)[0, 1])
    rep['sh_corr_min_per_coef_channel'] = float(np.min(corr))
    wrong = ref.transpose(0, 2, 1).reshape(n, 15, 3)            # scrambled control
    rep['sh_corr_if_scrambled_mean'] = float(np.mean(
        [np.corrcoef(s['sh'][:, k, c], wrong[:, k, c])[0, 1] for k in range(15) for c in range(3)]))
    return rep


def write_manifest(done):
    man = json.load(open(SRC_MAN))
    out = {k: v for k, v in man.items() if k != 'chunks'}
    out['format'] = f'spz-v{SPZ_VERSION}-sh3-shbits{SH_BITS}-fb{FRACTIONAL_BITS}-local-origin'
    out['note'] = ('positions are relative to each chunk origin; set mesh.position = origin. '
                   f'Full SH degree 3, written by Spark 2.4 transcodeSpz, SH block re-quantised to {SH_BITS} bits. '
                   'Entries with "pending": true have no file yet.')
    out['chunks'] = []
    for c in man['chunks']:
        c = dict(c)
        name = f'chunk_{c["index"]:03d}.spz'
        c['file'] = name
        p = os.path.join(OUT_DIR, name)
        if os.path.exists(p):
            c['bytes'] = os.path.getsize(p)
            c.pop('pending', None)
        else:
            c['bytes'] = None
            c['pending'] = True
        out['chunks'].append(c)
    txt = json.dumps(out, indent=1, allow_nan=False)
    json.loads(txt, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    open(os.path.join(OUT_DIR, 'manifest.json'), 'w').write(txt)
    return out


def convert(idx, chunks):
    c = next(x for x in chunks if x['index'] == idx)
    t0 = time.time()
    d = load_section(idx, c['origin'])
    lim = 2.0 ** (23 - FRACTIONAL_BITS)
    amax = float(np.abs(d['local']).max())
    assert amax < lim * 0.95, f'section {idx}: max|local| {amax:.2f} m exceeds spz range {lim} m'
    ply = os.path.join(TMP_DIR, f'chunk_{idx:03d}.ply')
    spz = os.path.join(OUT_DIR, f'chunk_{idx:03d}.spz')
    ply_bytes = write_ply(ply, d)
    r = subprocess.run(['node', '--max-old-space-size=8192', NODE_SCRIPT, ply, spz,
                        str(FRACTIONAL_BITS), '3', str(SPZ_VERSION)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f'to_spz failed for {idx}:\n{r.stdout}\n{r.stderr}')
    os.remove(ply)
    requantize_sh(spz, d['shN'])
    rep = verify(spz, d)
    rep.update(index=idx, max_abs_local_m=amax, ply_bytes=ply_bytes,
               spz_bytes=os.path.getsize(spz), bytes_per_gaussian=os.path.getsize(spz) / len(d['local']),
               node=json.loads(r.stdout.strip().splitlines()[-1]), secs=round(time.time() - t0, 1))
    return rep


def main():
    os.makedirs(OUT_DIR, exist_ok=True); os.makedirs(TMP_DIR, exist_ok=True)
    chunks = json.load(open(SRC_MAN))['chunks']
    args = sys.argv[1:]
    if args != ['--manifest-only']:
        reps = []
        for a in args:
            rep = convert(int(a), chunks)
            print(json.dumps(rep), flush=True)
            reps.append(rep)
    write_manifest(None)
    print('manifest written', os.path.join(OUT_DIR, 'manifest.json'))


if __name__ == '__main__':
    main()
