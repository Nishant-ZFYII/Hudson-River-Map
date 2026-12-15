#!/bin/bash
# Swap the live campaign between arms (never under a running one).
set -u
P=/home/asas_labs/hudson/present; E=/home/asas_labs/hudson/experiments
while pgrep -f "splatenv/bin/python -u .*splat_train.py" > /dev/null; do sleep 45; done
sleep 15
ps -eo pid,cmd | grep "[c]ampaign_LIVE.sh" | awk '{print $1}' | while read p; do kill "$p" 2>/dev/null; done
sleep 5
cp "$E/campaign_RUNNING.sh" "$E/campaign_LIVE.sh"
nohup bash "$E/campaign_LIVE.sh" >> "$P/campaign.log" 2>&1 &
echo "[$(date '+%F %T')] campaign swapped in, $(grep -c '^ablate' $E/campaign_LIVE.sh) ablate arms + X1 saturation"
