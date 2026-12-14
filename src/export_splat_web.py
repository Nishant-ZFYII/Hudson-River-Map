#!/usr/bin/env python3
"""Convert R5 chunk_NNN.npz into browser-loadable .splat files + a manifest.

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
"""
import argparse, json, os, sys
import numpy as np

C0 = 0.28209479177387814


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def convert(npz_path, cap):
    d = np.load(npz_path)
    mu = d['means'].astype(np.float32)
    sc = np.exp(d['scales'].astype(np.float32))          # log -> linear
    qt = d['quats'].astype(np.float32)
    al = sigmoid(d['opacities'].astype(np.float32))
    sh = d['sh0'].astype(np.float32).reshape(len(mu), 3)

    n = len(mu)
    if cap and n > cap:
        score = al * sc.mean(1)
        keep = np.argpartition(-score, cap)[:cap]
        keep.sort()
        mu, sc, qt, al, sh = mu[keep], sc[keep], qt[keep], al[keep], sh[keep]

    m = len(mu)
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
    ap.add_argument('--cap', type=int, default=900_000)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    chunks, total_in, total_out = [], 0, 0

    files = sorted(f for f in os.listdir(a.model)
                   if f.startswith('chunk_') and f.endswith('.npz'))
    if not files:
        sys.exit(f'no chunk_*.npz in {a.model}')

    for f in files:
        idx = int(f[6:9])
        d = np.load(os.path.join(a.model, f))
        blob, kept, orig, mu = convert(os.path.join(a.model, f), a.cap)
        name = f'chunk_{idx:03d}.splat'
        with open(os.path.join(a.out, name), 'wb') as fh:
            fh.write(blob)
        lo, hi = mu.min(0).tolist(), mu.max(0).tolist()
        chunks.append(dict(
            index=idx, file=name, count=kept, count_full=orig,
            s0=float(d['c0']), s1=float(d['c1']),
            centre=[(lo[i] + hi[i]) / 2 for i in range(3)],
            bbox_min=lo, bbox_max=hi, bytes=len(blob)))
        total_in += orig
        total_out += kept
        print(f'  chunk {idx:02d}  {orig:>9,} -> {kept:>9,}  '
              f'({len(blob)/1048576:6.1f} MB)  s {d["c0"]:.0f}..{d["c1"]:.0f} m',
              flush=True)

    allmin = np.min([c['bbox_min'] for c in chunks], axis=0).tolist()
    allmax = np.max([c['bbox_max'] for c in chunks], axis=0).tolist()
    man = dict(name='Hudson Esplanade -- R5', chunks=chunks,
               total_count=total_out, total_count_full=total_in,
               bbox_min=allmin, bbox_max=allmax, format='splat-v1-32byte',
               note='SH degrees 1-3 dropped; per-chunk decimated by alpha*scale')
    with open(os.path.join(a.out, 'manifest.json'), 'w') as fh:
        json.dump(man, fh, indent=1)
    print(f'\n  {len(chunks)} chunks  {total_in:,} -> {total_out:,} gaussians '
          f'({100*total_out/total_in:.1f}%)')
    print(f'  -> {a.out}')


if __name__ == '__main__':
    main()
