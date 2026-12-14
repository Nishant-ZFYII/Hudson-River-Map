#!/usr/bin/env bash
# Starts R5 once the GPU is genuinely free. Written 2026-12-11 after the
# 60,000-iter run OOM'd (see refine_stop_iter in splat_train.py).
#
# RETRY, not one-shot. The campaign's own backfill loop (campaign_LIVE.sh:706)
# still has R2_capacity and R3_iterations to run, and each calls wait_gpu then
# starts. If it wins the race for the free card, R5_full15k.sh hits
# guard_exclusive and exits 3 -- and a one-shot launcher would treat that as
# "done", leaving R5 never run at all. A fast non-zero exit therefore means
# "card was taken", and we go back to waiting.
#
# To stop this cleanly: kill $(cat /home/asas_labs/hudson/runs/R5_launcher.pid)
# Do NOT pkill -f on its name -- the pattern matches the killing shell's own
# argv and takes that shell down with it (exit 144).
LOG=/home/asas_labs/hudson/runs/R5_launcher.log
exec 0</dev/null
echo $$ > /home/asas_labs/hudson/runs/R5_launcher.pid
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[$(date '+%F %T')] launcher up (pid $$); R5 starts on an empty card" >> $LOG

card_free() {
  pgrep -f 'splatenv/bin/python .*splat_(train|eval|fly|metrics)\.py' >/dev/null 2>&1 && return 1
  local used
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
  [ "${used:-99999}" -le 2000 ]
}

for attempt in $(seq 1 200); do
  until card_free; do sleep 60; done
  sleep 45                      # let the previous job's teardown release memory
  card_free || continue         # someone grabbed it during the pause
  echo "[$(date '+%F %T')] attempt $attempt -- starting R5 at $(cat /home/asas_labs/hudson/experiments/R5_iters.conf) iters" >> $LOG
  started=$(date +%s)
  bash /home/asas_labs/hudson/experiments/R5_full15k.sh >> $LOG 2>&1
  rc=$?; elapsed=$(( $(date +%s) - started ))
  echo "[$(date '+%F %T')] R5 script returned $rc after ${elapsed}s" >> $LOG
  # A real run lasts many hours. Under 5 minutes means a guard refusal or an
  # immediate crash -- retry. A long run that returns has genuinely finished.
  if [ "$rc" -eq 0 ] || [ "$elapsed" -gt 300 ]; then
    echo "[$(date '+%F %T')] launcher done" >> $LOG; exit $rc
  fi
  sleep 120
done
