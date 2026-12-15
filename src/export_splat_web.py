#!/usr/bin/env python3
"""Convert R5 chunk_NNN.npz into browser-loadable .splat/.ksplat files + a manifest.

The .splat format (antimatter15) is 32 bytes per gaussian:
    float32[3] position
    float32[3] scale        (LINEAR -- our npz stores log scale)
    uint8[4]   colour RGBA  (RGB from the SH DC term, A from sigmoid opacity)
    uint8[4]   rotation     (normalised quaternion, w x y z, mapped to 0..255)

It carries no view-dependent colour: SH degrees 1-3 are dropped. That is a real
quality loss relative to the rendered video, and it is the price of a format a
browser can stream. It is stated in the viewer UI rather than hidden.

Decimation: a browser renders roughly 1-2M gaussians smoothly, and the viewer
holds 2-3 chunks at once, so each chunk is capped. Gaussians are ranked by
alpha * mean_linear_scale -- the ones that cover the most screen with the most
opacity -- and the top N kept.

Pass --ksplat to emit the viewer library's native quantised format instead; see
the KSPLAT_TOOL block below for why it exists and what it measures.
"""
import argparse, json, os, shutil, subprocess, sys
import numpy as np

C0 = 0.28209479177387814
NEEDLE_SOFT = 20.0   # anisotropy above which a gaussian is demoted in selection

# Keeping a fraction f of a splat model does NOT give you the same surface at
# lower detail -- a 3DGS surface is built from OVERLAPPING gaussians, and at
# f = 0.11 the survivors no longer touch, so each renders as an isolated flake.
# Inflating the two tangential axes restores coverage: area scales as s^2, so
# full compensation is 1/sqrt(f), which for f = 0.11 is 3.0 and far too blurry.
# INFLATE is the dial between "sliver soup" and "mush"; measure, do not guess.

# --- .ksplat ---------------------------------------------------------------
# Why a second format exists at all.
#
# .splat is raw float32: 32 bytes per gaussian, so a 500k fine section is a flat
# 15.3 MB on the wire. It does not compress -- measured gzip is 15.3 -> 12.4 MB,
# only 19% -- and Hugging Face serves no content-encoding anyway, so the browser
# pulls the whole 15.3 MB per section. On top of that the viewer library has to
# convert every .splat it receives into its own SplatBuffer at load time, on the
# main thread, before anything renders.
#
# .ksplat is that SplatBuffer, serialised. Compression level 1 is 24 bytes per
# gaussian: position as uint16 offsets from a 5 m bucket centre, scale and
# quaternion as float16, RGBA as uint8. Measured on chunk 000:
#     .splat                      16,000,000 B
#     .ksplat level 0 (raw)       22,005,120 B   -- larger; level 0 is 44 B/splat
#     .ksplat level 1             12,029,224 B   -- 24.8% smaller than .splat
#     .ksplat level 2             12,029,224 B   -- identical: level 2 differs
#         from level 1 only in spherical-harmonics width, and we carry no SH
# so level 1 is the choice. Position error from the quantiser is 3.8e-5 m, which
# is the half-step of 2.5 m / 32767 and is far below anything visible here.
#
# The encoding is NOT reimplemented in Python. It shells out to Node and drives
# the viewer library's own SplatBufferGenerator, so the bytes are by construction
# what the browser expects. See ksplat_tool/README.md.
KSPLAT_TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ksplat_tool')


def to_ksplat(splat_path, level, tool_dir, node='node'):
    """Re-encode one .splat as .ksplat via the library's own encoder. Returns the path."""
    out_path = os.path.splitext(splat_path)[0] + '.ksplat'
    script = os.path.join(tool_dir, 'tosplat.mjs')
    if not os.path.exists(script):
        sys.exit(f'--ksplat: no encoder at {script}')
    # cwd must be the tool dir so Node resolves @mkkellogg/gaussian-splats-3d and three.
    r = subprocess.run([node, '--max-old-space-size=6144', 'tosplat.mjs',
                        os.path.abspath(splat_path), os.path.abspath(out_path), str(level)],
                       cwd=tool_dir, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f'--ksplat: encoder failed on {splat_path}\n'
                 f'  stdout: {r.stdout.strip()}\n  stderr: {r.stderr.strip()}')
    return out_path


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def convert(npz_path, cap, inflate=1.0):
    d = np.load(npz_path)
    mu = d['means'].astype(np.float32)
    sc = np.exp(d['scales'].astype(np.float32))          # log -> linear
    qt = d['quats'].astype(np.float32)
    al = sigmoid(d['opacities'].astype(np.float32))
    sh = d['sh0'].astype(np.float32).reshape(len(mu), 3)

    n = len(mu)
    if cap and n > cap:
        # Selection rule. The first version here ranked by alpha * mean_scale --
        # "biggest and most opaque wins" -- which is exactly backwards, because a
        # NEEDLE is a gaussian with one huge axis, so a large mean scale is what a
        # needle has. Measured on chunk 00: the whole population is 6.2% needles
        # (anisotropy > 50:1) at median aniso 25.5, but that rule kept a subset
        # that was 10.1% needles at median aniso 44.1. It selected FOR the very
        # artifact the campaign spent its effort removing (6.84% -> 2.17%).
        #
        # Demote anything past NEEDLE_SOFT hard, so compact gaussians win the
        # budget and needles are only taken if nothing else is left. Same budget,
        # 0.0% needles, median aniso 10.4.
        aniso = sc.max(1) / np.maximum(sc.min(1), 1e-9)
        score = al * sc.mean(1)
        score = np.where(aniso > NEEDLE_SOFT, score * 0.02, score)
        keep = np.argpartition(-score, cap)[:cap]
        keep.sort()
        mu, sc, qt, al, sh = mu[keep], sc[keep], qt[keep], al[keep], sh[keep]

    m = len(mu)
    if inflate != 1.0:
        # inflate the two LARGEST axes only; the smallest axis is the surface
        # normal and thickening it turns flakes into blobs
        order = np.argsort(sc, axis=1)
        rows = np.arange(m)[:, None]
        sc[rows, order[:, 1:]] *= inflate
    buf = np.zeros((m, 32), dtype=np.uint8)
    buf[:, 0:12] = mu.view(np.uint8).reshape(m, 12)
    buf[:, 12:24] = sc.view(np.uint8).reshape(m, 12)

    rgb = np.clip((0.5 + C0 * sh) * 255.0, 0, 255).astype(np.uint8)
    buf[:, 24:27] = rgb
    buf[:, 27] = np.clip(al * 255.0, 0, 255).astype(np.uint8)

    q = qt / np.maximum(np.linalg.norm(qt, axis=1, keepdims=True), 1e-9)
    buf[:, 28:32] = np.clip(q * 128.0 + 128.0, 0, 255).astype(np.uint8)

    return buf.tobytes(), m, n, mu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cap', type=int, default=500_000,
                    help='fine tier: streamed for nearby sections')
    ap.add_argument('--inflate', type=float, default=1.0,
                    help='scale the two tangential axes to restore surface coverage lost to decimation')
    ap.add_argument('--coarse', type=int, default=40_000,
                    help='coarse tier: all sections held resident as a horizon')
    ap.add_argument('--ksplat', action='store_true',
                    help='also emit .ksplat (library-native, ~25%% smaller, no browser-side '
                         'conversion) and point the manifest at it; see KSPLAT_TOOL above')
    ap.add_argument('--ksplat-level', type=int, default=1, choices=(0, 1, 2),
                    help='0 raw (larger than .splat), 1 quantised, 2 == 1 without SH')
    ap.add_argument('--ksplat-tool', default=KSPLAT_TOOL,
                    help='Node project holding tosplat.mjs + node_modules')
    ap.add_argument('--keep-splat', action='store_true',
                    help='with --ksplat, keep the intermediate .splat files too')
    a = ap.parse_args()

    if a.ksplat and shutil.which('node') is None:
        sys.exit('--ksplat needs node on PATH (the library build is ESM; v12 cannot run it)')

    os.makedirs(a.out, exist_ok=True)
    chunks, total_in, total_out = [], 0, 0

    files = sorted(f for f in os.listdir(a.model)
                   if f.startswith('chunk_') and f.endswith('.npz'))
    if not files:
        sys.exit(f'no chunk_*.npz in {a.model}')

    for f in files:
        idx = int(f[6:9])
        d = np.load(os.path.join(a.model, f))
        blob, kept, orig, mu = convert(os.path.join(a.model, f), a.cap, a.inflate)
        name = f'chunk_{idx:03d}.splat'
        with open(os.path.join(a.out, name), 'wb') as fh:
            fh.write(blob)
        # Coarse tier. Every section at this size stays resident, so the route
        # has a horizon instead of ending a few metres ahead. 19 x coarse is the
        # permanent cost; the fine tier is only ever 2-3 sections.
        cblob, ckept, _, _ = convert(os.path.join(a.model, f), a.coarse, a.inflate)
        cname = f'chunk_{idx:03d}_lod.splat'
        with open(os.path.join(a.out, cname), 'wb') as fh:
            fh.write(cblob)
        fine_bytes, coarse_bytes = len(blob), len(cblob)
        if a.ksplat:
            for src in (name, cname):
                ks = to_ksplat(os.path.join(a.out, src), a.ksplat_level, a.ksplat_tool)
                if not a.keep_splat:
                    os.remove(os.path.join(a.out, src))
                if src == name:
                    name, fine_bytes = os.path.basename(ks), os.path.getsize(ks)
                else:
                    cname, coarse_bytes = os.path.basename(ks), os.path.getsize(ks)
        lo, hi = mu.min(0).tolist(), mu.max(0).tolist()
        # json.dump writes float('inf') as the bare token `Infinity`, which is a
        # Python extension -- JSON.parse in a browser REJECTS it. The final
        # chunk's c1 is np.inf (the trainer sets edges[-1]=inf so the last
        # chunk owns everything to the end of the route), so this must be
        # sanitised or the manifest is unparseable in the viewer.
        fin = lambda v: (float(v) if np.isfinite(v) else None)
        chunks.append(dict(
            index=idx, file=name, count=kept, count_full=orig,
            file_lod=cname, count_lod=ckept,
            s0=fin(d['c0']), s1=fin(d['c1']),
            centre=[(lo[i] + hi[i]) / 2 for i in range(3)],
            bbox_min=lo, bbox_max=hi, bytes=fine_bytes, bytes_lod=coarse_bytes))
        total_in += orig
        total_out += kept
        print(f'  chunk {idx:02d}  {orig:>9,} -> {kept:>9,} (+{ckept:,} lod)  '
              f'({fine_bytes/1048576:6.1f} MB)  s {d["c0"]:.0f}..{d["c1"]:.0f} m',
              flush=True)

    allmin = np.min([c['bbox_min'] for c in chunks], axis=0).tolist()
    allmax = np.max([c['bbox_max'] for c in chunks], axis=0).tolist()
    man = dict(name='Hudson Esplanade -- R5', chunks=chunks, lod=True,
               total_count=total_out, total_count_full=total_in,
               bbox_min=allmin, bbox_max=allmax,
               format=(f'ksplat-v0.1-level{a.ksplat_level}' if a.ksplat else 'splat-v1-32byte'),
               note='SH degrees 1-3 dropped; per-chunk decimated by alpha*scale'
                    + ('; re-encoded to .ksplat compression level '
                       f'{a.ksplat_level} by the viewer library\'s own SplatBufferGenerator'
                       if a.ksplat else ''))
    with open(os.path.join(a.out, 'manifest.json'), 'w') as fh:
        json.dump(man, fh, indent=1, allow_nan=False)  # fail loudly, never emit Infinity/NaN
    print(f'\n  {len(chunks)} chunks  {total_in:,} -> {total_out:,} gaussians '
          f'({100*total_out/total_in:.1f}%)')
    print(f'  -> {a.out}')


if __name__ == '__main__':
    main()
