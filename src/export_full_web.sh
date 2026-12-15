#!/usr/bin/env bash
# Full-resolution web export: all 56,368,764 gaussians, no decimation.
# Everything before this assumed a ~3M splat/s ceiling, which turned out to be
# llvmpipe software rasterisation. On the actual GPU one 4.54M section renders
# at 60 FPS, so the decimation, the horizon tier and the inflation hack all go.
set -u
P=/home/asas_labs/hudson/present
OUT=/home/asas_labs/hudson/deliverables/web_spark/splats_full
TOOL=$P/ksplat_tool
mkdir -p "$OUT"
cd $P
$P/splatenv/bin/python -I - "$OUT" <<'PY'
import sys, os, json, importlib.util
out = sys.argv[1]
spec = importlib.util.spec_from_file_location('e', 'export_splat_web.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
import numpy as np
chunks = []
for f in sorted(x for x in os.listdir('splat_R5') if x.startswith('chunk_') and x.endswith('.npz')):
    idx = int(f[6:9])
    tmp = f'{out}/chunk_{idx:03d}.splat'
    if os.path.exists(f'{out}/chunk_{idx:03d}.ksplat'):
        print(f'  chunk {idx:02d} already converted', flush=True); continue
    blob, kept, orig, mu = m.convert(f'splat_R5/{f}', 0, 1.0)   # cap 0 = keep everything
    open(tmp,'wb').write(blob)
    d = np.load(f'splat_R5/{f}')
    lo, hi = mu.min(0).tolist(), mu.max(0).tolist()
    c1 = float(d['c1'])
    chunks.append(dict(index=idx, file=f'chunk_{idx:03d}.ksplat', count=kept,
        s0=float(d['c0']), s1=(c1 if np.isfinite(c1) else None),
        centre=[(lo[i]+hi[i])/2 for i in range(3)], bbox_min=lo, bbox_max=hi))
    print(f'  chunk {idx:02d}  {kept:,} gaussians  {len(blob)/1048576:.0f} MB splat', flush=True)
json.dump(dict(chunks=chunks, format='ksplat-level1-fullres',
               total=sum(c['count'] for c in chunks)),
          open(f'{out}/manifest_partial.json','w'), indent=1, allow_nan=False)
PY
for f in "$OUT"/chunk_*.splat; do
  [ -f "$f" ] || continue
  b=$(basename "$f" .splat)
  [ -f "$OUT/$b.ksplat" ] && { rm -f "$f"; continue; }
  node $TOOL/tosplat.mjs "$f" "$OUT/$b.ksplat" 1 >/dev/null 2>&1 \
    && { echo "  -> $b.ksplat $(stat -c%s "$OUT/$b.ksplat" | awk '{printf "%.0f MB",$1/1048576}')"; rm -f "$f"; } \
    || echo "  !! $b conversion FAILED"
done
echo "DONE  $(ls "$OUT"/*.ksplat 2>/dev/null | wc -l) sections  $(du -sh "$OUT" | cut -f1)"
