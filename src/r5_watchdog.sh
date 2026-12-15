#!/bin/bash
# Watchdog v2 -- 2026-12-11. v1 had two defects that together hid the OOM for 9h:
#
#  1. `pgrep -f 'splat_train.py.*R5_full15k'` also matched the SHELL that created
#     the watchdog, because that shell's argv contains the heredoc text with the
#     pattern in it. So `alive` was never empty: when the trainer really died the
#     watchdog reported "STALLED ... (pid 4051028 alive)" -- pid 4051028 being the
#     creating shell -- instead of "TRAINER GONE", and never exited.
#  2. The alert was rewritten with `>` every cycle, so its timestamp always read
#     "just now". A failure at 23:27 still displayed 08:58.
#
# v2 confirms a match is a real python process via /proc/PID/comm, scans the log
# for tracebacks rather than only for silence, and never overwrites a first alert.
LOG=/home/asas_labs/hudson/runs/R5_full15k/train.log
JSONL=/home/asas_labs/hudson/runs/R5_full15k/train.jsonl
ALERT=/home/asas_labs/hudson/runs/R5_ALERT.txt
STALL=1800

note() {  # first detection wins; later cycles only append
  if [ -s "$ALERT" ]; then echo "  (still true at $(date '+%F %T'))" >> "$ALERT"
  else echo "$1" > "$ALERT"; fi
}

trainer_pid() {
  for pid in $(pgrep -f 'splat_train\.py' 2>/dev/null); do
    [ "$pid" = "$$" ] && continue
    comm=$(cat /proc/$pid/comm 2>/dev/null)
    case "$comm" in python*|pt_main*) ;; *) continue;; esac
    grep -qa 'R5_full15k' /proc/$pid/cmdline 2>/dev/null && { echo "$pid"; return; }
  done
}

# Don't alarm before the run exists -- the launcher may still be waiting on the GPU.
for _ in $(seq 1 480); do [ -n "$(trainer_pid)" ] && break; sleep 60; done

while :; do
  sleep 600
  if grep -q '"kind": "run_end"' "$JSONL" 2>/dev/null; then
    echo "R5 FINISHED CLEANLY at $(date '+%F %T')" > "$ALERT"; exit 0
  fi
  if tail -c 20000 "$LOG" 2>/dev/null | grep -qE 'OutOfMemoryError|Traceback \(most recent'; then
    note "R5 CRASHED at $(date '+%F %T') -- exception in train.log; run: tail -30 $LOG"
    exit 1
  fi
  pid=$(trainer_pid)
  age=$(( $(date +%s) - $(stat -c %Y "$LOG" 2>/dev/null || echo 0) ))
  if [ -z "$pid" ]; then
    note "R5 TRAINER GONE at $(date '+%F %T') -- last log write ${age}s ago"
    exit 1
  fi
  [ "$age" -gt "$STALL" ] && note "R5 STALLED at $(date '+%F %T') -- no log write for ${age}s (pid $pid alive)"
done
