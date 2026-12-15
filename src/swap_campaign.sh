#!/bin/bash
# Swap the live campaign for the updated source, BETWEEN arms.
# Editing a script bash is executing desynchronises its byte offset; this waits
# for the current arm to complete, then kills and relaunches from a fresh copy.
# The campaign skips arms whose model already exists, so nothing is repeated.
set -u
P=/home/asas_labs/hudson/present; E=/home/asas_labs/hudson/experiments
echo "[$(date '+%F %T')] waiting for the current arm to finish ..."
while pgrep -f "splatenv/bin/python -u .*splat_train.py" > /dev/null; do sleep 60; done
sleep 20
echo "[$(date '+%F %T')] swapping campaign"
ps -eo pid,cmd | grep "[c]ampaign_LIVE.sh" | awk '{print $1}' | while read p; do kill "$p" 2>/dev/null; done
sleep 5
cp "$E/campaign_RUNNING.sh" "$E/campaign_LIVE.sh"
nohup bash "$E/campaign_LIVE.sh" >> "$P/campaign.log" 2>&1 &
echo "[$(date '+%F %T')] relaunched (pid $!)"
