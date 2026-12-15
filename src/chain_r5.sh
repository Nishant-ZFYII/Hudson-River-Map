#!/bin/bash
# Waits for C1/C2 to finish, picks the winner on LPIPS, then launches R5.
# Written because the session ended before the config decision landed.
set -u
P=/home/asas_labs/hudson/present; R=/home/asas_labs/hudson/runs; PY=$P/splatenv/bin/python
cd $P
echo "$(date '+%F %T')  waiting for C1 and C2 ..."
until grep -q exported expc1.log 2>/dev/null && grep -q exported expc2.log 2>/dev/null; do sleep 120; done
echo "$(date '+%F %T')  both done; evaluating"
for pair in "C1_clamp:splat_c1" "C2_clamp_reset:splat_c2"; do
  t=${pair%%:*}; m=${pair##*:}
  [ -d "$m" ] || continue
  rm -rf "${R:?}"/"${t:?}"
  $PY splat_eval.py --model "$m" --tag "$t" --out "$R/$t" --s0 120 --s1 180 --stride 4 \
      > "$R/${t}_eval.log" 2>&1
done
L1=$($PY -c "import json;print(json.load(open('$R/C1_clamp/summary.json'))['lpips']['mean'])" 2>/dev/null || echo 9)
L2=$($PY -c "import json;print(json.load(open('$R/C2_clamp_reset/summary.json'))['lpips']['mean'])" 2>/dev/null || echo 9)
echo "  C1 LPIPS=$L1   C2 LPIPS=$L2  (lower is better)"
if $PY -c "import sys;sys.exit(0 if $L2 < $L1 else 1)"; then
  export RESET_EVERY=3000; echo "  -> opacity reset ON"
else
  export RESET_EVERY=0;    echo "  -> opacity reset OFF"
fi
export MAX_SCALE=0.07
echo "$(date '+%F %T')  launching R5 (RESET_EVERY=$RESET_EVERY)"
bash /home/asas_labs/hudson/experiments/R5_full15k.sh
