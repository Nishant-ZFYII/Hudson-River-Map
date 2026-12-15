#!/bin/bash
# Campaign dashboard. Compact by design: the whole thing must fit one screen,
# because the previous version printed 26 lines of per-run figure counts and
# pushed "what is running right now" off the top of the terminal.
#   bash ~/hudson/present/watch.sh        # live, 5 s
#   bash ~/hudson/present/progress.sh     # one shot
#   bash ~/hudson/present/progress.sh -v  # + per-run figure counts
cd /home/asas_labs/hudson/present || exit 1
RUNS=/home/asas_labs/hudson/runs
# The supervisor's stdout goes wherever the relaunch redirected it, so
# campaign.log goes stale after a restart. Track the most recently written
# campaign log instead of assuming the original name.
LOG=$(ls -t /home/asas_labs/hudson/present/campaign*.log 2>/dev/null | head -1)
[ -n "$LOG" ] || LOG=/home/asas_labs/hudson/present/campaign.log
VERBOSE=0; [ "$1" = "-v" ] && VERBOSE=1
L(){ printf '%s\n' "--------------------------------------------------------------------"; }
tr2(){ tr '\r' '\n' < "$1" 2>/dev/null; }

# Ordered queue. Keep in sync with experiments/campaign_LIVE.sh.
PHASE1="S0_outside000 S1_outside005 S2_outside020 X1_sat30k A1_antialiased \
A2_aa_outside005 L1_lrdecay L2_aa_lrdecay M1_ssimmasked M2_all_winners \
G1_appgrid8 N1_aa_aniso50 N2_aa_aniso20 N3_best50 N4_best20"
PHASE2="P1_sh3 P2_aniso75 P3_depth04 P4_depth16"
PHASE3="Q1_disc03 Q2_disc10 Q3_dilate5 Q4_expopa15"
PHASE4="P5_depth32 P6_depth64 W1_stacked"
PHASE6="V1_poselr0 V2_poselr1e4"
PHASE5="D1_grow4e4 D2_grow2e4"
ARMS="$PHASE1 $PHASE2 $PHASE3 P5_depth32 $PHASE5 P6_depth64 $PHASE6 W1_stacked"

done_arm(){ [ -f "$RUNS/$1/summary.json" ]; }

# What is running is taken from the LIVE TRAINER PROCESS, not from the log.
# An aborted run leaves a START with no matching DONE in campaign.log forever,
# so log-parsing alone reports a job that was killed hours ago as "running".
# argv[0] is the reliable discriminator; --run_id names the arm.
cur=""; curnote=""
for pid in $(pgrep -f 'splat_train.py' 2>/dev/null); do
  [ -r "/proc/$pid/cmdline" ] || continue
  # self-match guard: only count a process whose argv[0] is the interpreter
  a0=$(tr '\0' '\n' < "/proc/$pid/cmdline" 2>/dev/null | head -1)
  case "$a0" in *python*) ;; *) continue ;; esac
  cur=$(tr '\0' '\n' < "/proc/$pid/cmdline" 2>/dev/null | grep -A1 -x -- '--run_id' | tail -1)
  [ -n "$cur" ] && break
done
# fall back to the log only when no trainer is alive
if [ -z "$cur" ]; then
  cur=$(grep -oE 'START [A-Za-z0-9_]+' "$LOG" 2>/dev/null | tail -1 | awk '{print $2}')
  if [ -n "$cur" ] && grep -q "DONE $cur " "$LOG" 2>/dev/null; then cur=""; fi
  # keep the note SEPARATE from the run id: it is used downstream as a
  # filename (exp_<id>.log), so appending prose to it breaks the lookup
  [ -n "$cur" ] && curnote=" (not running -- aborted, or in post-processing)"
fi

echo "asaslabs  $(date '+%F %T')"
L
# ---- what is running now -------------------------------------------------
if [ -n "$cur" ]; then
  lg="exp_${cur}.log"
  line=$(tr2 "$lg" | grep -E '^ +[0-9]+/[0-9]+ ' | tail -1)
  st=$(grep -E "START $cur " "$LOG" | tail -1 | sed 's/^\[\([^]]*\)\].*/\1/')
  if [ -n "$line" ]; then
    pct=$(printf '%s' "$line" | awk '{split($1,a,"/"); if(a[2]>0) printf "%.0f", 100*a[1]/a[2]}')
    printf '  NOW   %-16s %s\n' "$cur$curnote" "$line"
    printf '        %-16s %s%% of this arm   started %s\n' "" "${pct:-?}" "$st"
  else
    if [ -n "$curnote" ]; then
      printf '  NOW   %s%s\n' "$cur" "$curnote"
    else
      printf '  NOW   %-16s starting up (loading cloud / chunking)\n' "$cur"
    fi
  fi
else
  printf '  NOW   (no arm running -- between jobs, or campaign finished)\n'
fi

# ---- queue ahead ---------------------------------------------------------
nxt=""; seen=0
for a in $ARMS; do
  if [ "$a" = "$cur" ]; then seen=1; continue; fi
  if [ $seen -eq 1 ] || { [ -z "$cur" ] && ! done_arm "$a"; }; then
    done_arm "$a" || nxt="$nxt $a"
  fi
done
[ -n "$nxt" ] && printf '  NEXT %s\n' "$(printf '%s' "$nxt" | tr ' ' '\n' | grep -v '^$' | head -5 | tr '\n' ' ')"
L
# ---- arm tally -----------------------------------------------------------
nd=0; nt=0
for a in $ARMS; do nt=$((nt+1)); done_arm "$a" && nd=$((nd+1)); done
bar=""; filled=$(( nd * 28 / nt ))
for i in $(seq 1 28); do [ $i -le $filled ] && bar="$bar#" || bar="$bar."; done
printf 'GPU JOBS %2d/%2d [%s]\n' "$nd" "$nt" "$bar"
echo "  (S0 is the control, X1 the saturation test -- neither is scored as an arm)"
for ph in "phase1:$PHASE1" "phase2:$PHASE2" "phase3:$PHASE3" "phase4:$PHASE4" "phase5:$PHASE5" "phase6:$PHASE6"; do
  name=${ph%%:*}; list=${ph#*:}; d=0; t=0; marks=""
  for a in $list; do t=$((t+1))
    if done_arm "$a"; then d=$((d+1)); marks="$marks ${a%%_*}+"
    elif [ "$a" = "$cur" ]; then marks="$marks ${a%%_*}*"
    else marks="$marks ${a%%_*}-"; fi
  done
  printf '  %-7s %2d/%2d %s\n' "$name" "$d" "$t" "$marks"
done
echo "          + done   * running   - queued"
L
# ---- full-map runs -------------------------------------------------------
echo "FULL-MAP RUNS  (each ~19 chunks; R5 is the deliverable)"
for r in "R5_full15k:19" "R6a_controlled:19" "R6b_maxq:19" \
         "R1_baseline:19" "R2_capacity:1" "R3_iterations:1" "R4_artifact:1"; do
  id=${r%%:*}; nc=${r#*:}
  if [ -f "$RUNS/$id/summary.json" ]; then s="DONE"
  else s=$(python3 /home/asas_labs/hudson/present/runstat.py "$id" "$nc" 2>/dev/null); fi
  printf '  %-17s %s\n' "$id" "${s:-queued}"
done
L
# ---- figures -------------------------------------------------------------
tot=0; nruns=0
for d in $RUNS/*/figs $RUNS/_compare $RUNS/_compare_ablations; do
  [ -d "$d" ] || continue
  n=$(ls "$d"/*.png 2>/dev/null | wc -l); tot=$((tot+n)); nruns=$((nruns+1))
  [ $VERBOSE -eq 1 ] && printf '   %4d  %s\n' "$n" "${d#$RUNS/}"
done
printf 'FIGURES  %d png across %d dirs   (progress.sh -v to list)\n' "$tot" "$nruns"
printf 'CAMPAIGN %s\n' "$(grep -E '^\[' "$LOG" 2>/dev/null | tail -1)"
L
# ---- GPU -----------------------------------------------------------------
echo "GPU"
# Blackwell reports temperature as HEADROOM ("T.Limit"), not an absolute ceiling:
# temperature.gpu.tlimit is how many degrees remain before the throttle point, so
# the implied limit is current + headroom. Slowdown begins 2 C past it, shutdown 5 C.
nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,power.limit,temperature.gpu,temperature.gpu.tlimit,clocks.sm,fan.speed \
  --format=csv,noheader,nounits | awk -F', ' '{
    lim = $7 + $8
    printf "  util %3d %%   mem %4.1f/%4.1f GiB (%2.0f %%)   pwr %3d/%3d W (%2.0f %%)\n", $1, $3/1024, $4/1024, 100*$3/$4, $5, $6, 100*$5/$6
    printf "  temp  %2d/%2d C  (%d C headroom)   sm %4d MHz   fan %d %%\n", $7, lim, $8, $9, $10
  }'
# "Not Active" contains "Active", so test each field exactly rather than substring
nvidia-smi --query-gpu=clocks_event_reasons.sw_power_cap,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_power_brake_slowdown \
  --format=csv,noheader 2>/dev/null | awk -F', ' '{
    n=0; name[1]="sw_power_cap"; name[2]="hw_thermal"; name[3]="sw_thermal"; name[4]="hw_power_brake"
    out=""
    for(i=1;i<=4;i++){ gsub(/^ +| +$/,"",$i); if($i=="Active"){ out=out" "name[i]; n++ } }
    if(n) printf "  THROTTLING:%s\n", out; else print "  throttling none"
  }'
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | sed 's/^/  proc /'
