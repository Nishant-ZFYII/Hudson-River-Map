#!/bin/bash
# Live dashboard, refreshes every N seconds (default 5). Ctrl-C to quit.
#   bash ~/hudson/present/watch.sh          # local
#   bash ~/hudson/present/watch.sh 2        # faster refresh
#   ssh -t asas_labs@10.20.46.71 'bash /home/asas_labs/hudson/present/watch.sh'
N=${1:-5}
trap 'tput cnorm 2>/dev/null; echo; exit 0' INT TERM
tput civis 2>/dev/null
while :; do
  out=$(bash /home/asas_labs/hudson/present/progress.sh 2>&1)
  clear
  printf '%s\n' "$out"
  printf '\n(refreshing every %ss - Ctrl-C to quit)\n' "$N"
  sleep "$N"
done
