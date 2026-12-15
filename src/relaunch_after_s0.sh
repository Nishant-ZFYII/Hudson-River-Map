#!/bin/bash
# The running campaign had its script edited underneath it, so bash's byte offset
# is desynchronised and the command it reads AFTER the current arm will be
# garbage. Let the current arm finish completely (model + eval + figures), then
# replace the campaign with a clean launch, which skips completed arms.
set -u
P=/home/asas_labs/hudson/present
E=/home/asas_labs/hudson/experiments
RUNS=/home/asas_labs/hudson/runs
echo "[$(date '+%F %T')] waiting for S0 post-processing to finish ..."
until [ -s "$RUNS/S0_outside000/summary.json" ]; do sleep 60; done
echo "[$(date '+%F %T')] S0 complete; replacing campaign"
ps -eo pid,cmd | grep "[c]ampaign_RUNNING.sh" | awk '{print $1}' | while read p; do kill "$p" 2>/dev/null; done
sleep 5
cp "$E/campaign_RUNNING.sh" "$E/campaign_LIVE.sh"
nohup bash "$E/campaign_LIVE.sh" >> "$P/campaign.log" 2>&1 &
echo "[$(date '+%F %T')] relaunched as campaign_LIVE.sh (pid $!)"
