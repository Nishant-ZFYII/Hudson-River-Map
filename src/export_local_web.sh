#!/usr/bin/env bash
# Full-resolution web export with PER-SECTION LOCAL ORIGINS.
#
# Spark stores splat centres as float16. This scene sits ~1,040 m from the world
# origin, where float16 represents only every 1.0 m in y (0.125 m in x), so every
# gaussian snapped onto a 1-metre plane of constant y. Those planes run along the
# view direction, which is the fan of dark bands that survived every other fix.
# Reproduced offline by rounding gsplat's centres to float16, and removed by
# measuring each section from its own bbox centre (|local| <= 34 m -> 3 cm step
# worst case, 1.6 cm and 0.4 cm on the other axes). The viewer puts each section
# back with mesh.position, which three.js carries in float64/float32 matrices.
set -u
P=/home/asas_labs/hudson/present
OUT=/home/asas_labs/hudson/deliverables/web_spark/splats_local
TOOL=$P/ksplat_tool
mkdir -p "$OUT"
cd $P
$P/splatenv/bin/python -I - "$OUT" <<'PY'
import sys, os, json, importlib.util, numpy as np
out = sys.argv[1]
spec = importlib.util.spec_from_file_location('e', 'export_splat_web.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
chunks = []
for f in sorted(x for x in os.listdir('splat_R5') if x.startswith('chunk_') and x.endswith('.npz')):
    idx = int(f[6:9])
    blob, kept, orig, mu = m.convert(f'splat_R5/{f}', 0, 1.0)
    rec = np.frombuffer(blob, np.uint8).reshape(kept, 32).copy()
    pos = rec[:, 0:12].view(np.float32).reshape(kept, 3).astype(np.float64)
    lo, hi = pos.min(0), pos.max(0)
    origin = (lo + hi) / 2
    local = (pos - origin).astype(np.float32)
    rec[:, 0:12] = local.view(np.uint8).reshape(kept, 12)
    rec.tofile(f'{out}/chunk_{idx:03d}.splat')
    d = np.load(f'splat_R5/{f}'); c1 = float(d['c1'])
    chunks.append(dict(index=idx, file=f'chunk_{idx:03d}.ksplat', count=kept,
        s0=float(d['c0']), s1=(c1 if np.isfinite(c1) else None),
        origin=origin.tolist(), centre=origin.tolist(),
        bbox_min=lo.tolist(), bbox_max=hi.tolist(),
        local_extent=float(np.abs(local).max())))
    print(f'  chunk {idx:02d}  {kept:>9,}  origin {origin.round(1).tolist()}  '
          f'|local|max {np.abs(local).max():5.1f} m', flush=True)
man = dict(chunks=chunks, length=1142.0, total=sum(c['count'] for c in chunks),
           format='ksplat-level1-local-origin',
           note='positions are relative to each chunk origin; set mesh.position = origin')
s = json.dumps(man, indent=1, allow_nan=False)
assert 'Infinity' not in s and 'NaN' not in s
open(f'{out}/manifest.json', 'w').write(s)
print('manifest written:', len(chunks), 'chunks,', f"{man['total']:,}", 'gaussians')
PY
for f in "$OUT"/chunk_*.splat; do
  b=$(basename "$f" .splat)
  node $TOOL/tosplat.mjs "$f" "$OUT/$b.ksplat" 1 >/dev/null 2>&1 \
    && { echo "  -> $b.ksplat $(stat -c%s "$OUT/$b.ksplat" | awk '{printf "%.0f MB",$1/1048576}')"; rm -f "$f"; } \
    || echo "  !! $b FAILED"
done
for f in "$OUT"/*.ksplat; do
  python3 -I -c "
import json,os,sys
p='$OUT/manifest.json'; d=json.load(open(p))
for c in d['chunks']:
    fp=os.path.join('$OUT',c['file'])
    if os.path.exists(fp): c['bytes']=os.path.getsize(fp)
open(p,'w').write(json.dumps(d,indent=1,allow_nan=False))"
  break
done
echo "DONE $(ls "$OUT"/*.ksplat | wc -l) sections $(du -sh "$OUT" | cut -f1)"
