#!/bin/bash
# Full campaign, STRICTLY SERIAL on the GPU.
#
# GPU power, utilisation, temperature and clocks are device-wide counters that
# nvidia-smi cannot attribute per process, so two trainers sharing the card make
# both runs' cost figures meaningless. Every GPU job here therefore waits for an
# exclusive card. CPU-only steps (merging view sets, generating figures) run
# without waiting.
#
# Resumable: a job whose output directory already holds chunk_000.npz is skipped,
# so this can be killed and restarted at any point.
#
#   nohup bash ~/hudson/experiments/campaign.sh > ~/hudson/present/campaign.log 2>&1 &
#   bash ~/hudson/present/progress.sh
set -u
P=/home/asas_labs/hudson/present
E=/home/asas_labs/hudson/experiments
RUNS=/home/asas_labs/hudson/runs
PY=$P/splatenv/bin/python
export SHARED=0

log(){ printf '\n[%s] %s\n' "$(date '+%F %T')" "$*"; }

wait_gpu(){
  local first=1
  while pgrep -f "splatenv/bin/python -u .*splat_train.py" > /dev/null; do
    [ $first = 1 ] && log "waiting for exclusive GPU ..." && first=0
    sleep 120
  done
  sleep 10
}

done_already(){ [ -f "$1/chunk_000.npz" ] || [ -f "$1/chunk_002.npz" ]; }

# ---- a single-chunk ablation on chunk 2 --------------------------------------
ablate(){  # $1=run id  $2.. = extra args
  local R=$1; shift
  local OUT=$P/splat_$R
  if done_already "$OUT"; then log "$R already done -- skip"; return 0; fi
  wait_gpu
  log "START $R  $*"
  mkdir -p "$OUT" "$RUNS/$R"
  nohup $PY $P/gpu_telemetry.py --out "$RUNS/$R/gpu.jsonl" --hz 1 --run "$R" \
      > "$RUNS/$R/telemetry.log" 2>&1 &
  local TP=$!
  cd $P && $PY -u $P/splat_train.py --out "$OUT" --only 2 --dir splat2 \
    --split $P/splat2/split.json \
    --chunk 60 --overlap 15 --radius 30 --seed_voxel 0.022 --max_seed 4000000 \
    --iters 4000 --sh_degree 2 --depth_w 0.08 \
    --lr_means 5e-5 --pose_lr 2e-5 --pose_warmup 800 \
    --support_dilate 15 --band 25 --jump_win 5 --disc 100.0 --disc_rel 0.06 \
    --max_scale 0.07 --init_opa 0.8 --thin 0.10 --knn 9 \
    --export_opa 0.05 --reset_every 0 --min_core 10 \
    --metrics_dir "$RUNS/$R" --run_id "$R" \
    --probe_every 250 --probe_n 8 \
    --metrics_every 10 --dist_every 200 --grad_every 100 \
    "$@" > "$P/exp_$R.log" 2>&1
  kill -TERM $TP 2>/dev/null; sleep 2
  # A model trained under one rasterize mode MUST be evaluated under the same one:
  # its opacities are fitted to whatever 2D dilation compensation was in force.
  local RM=classic E3=0 ARGS=("$@") k
  for k in "${!ARGS[@]}"; do
    [ "${ARGS[$k]}" = "--rasterize_mode" ] && RM="${ARGS[$((k+1))]}"
    [ "${ARGS[$k]}" = "--eval3d" ] && E3="${ARGS[$((k+1))]}"
  done
  $PY $P/splat_eval.py --model "splat_$R" --tag "$R" --out "$RUNS/$R" \
      --s0 120 --s1 180 --stride 3 --rasterize_mode "$RM" --eval3d "$E3" \
      >> "$P/exp_$R.log" 2>&1
  $PY $P/splat_figs.py --run "$R" >> "$P/exp_$R.log" 2>&1
  log "DONE $R"
}

# ==============================================================================
log "CAMPAIGN START"

# 1. sky supervision: does supervising the 40-55% of pixels with no LiDAR behind
#    them give us a real skyline instead of a synthetic gradient, without
#    licensing floaters? Three arms, otherwise identical.
ablate S0_outside000 --outside_w 0.0
ablate S1_outside005 --outside_w 0.05
ablate S2_outside020 --outside_w 0.20

# 1b. ANTIALIASING. gsplat dilates every projected gaussian by eps2d=0.3 and
#     'classic' mode never compensates, so small gaussians render larger than they
#     are -- a render-time blur sitting on top of the high-frequency deficit we
#     are trying to remove. Mip-Splatting's opacity compensation
#     rho = sqrt(detS / det(S + eps I)) is one argument away.
#     Rendering a classic-TRAINED model in antialiased mode already lifts band
#     power +21% / +32%, but ruins PSNR because its opacities were fitted under
#     the dilation. The honest test trains and evaluates in the same mode.
#     S0_outside000 is the matched classic control.
ablate A1_antialiased   --rasterize_mode antialiased
ablate A2_aa_outside005 --rasterize_mode antialiased --outside_w 0.05

# 1c. POSITION LEARNING-RATE DECAY. There is no schedule anywhere in this
#     trainer: every parameter group runs at a constant rate for all 15,000
#     iterations. Stock 3DGS decays the means rate ~100x over a run so gaussians
#     SETTLE; without it a gaussian is pushed as hard at iteration 15,000 as at
#     500 and keeps oscillating about its optimum, which renders as a smear --
#     indistinguishable from the blur we keep measuring.
ablate L1_lrdecay       --lr_decay 0.01
# 1d. every apparent winner, together
ablate L2_aa_lrdecay    --lr_decay 0.01 --rasterize_mode antialiased

# 1e. 3D EVALUATION. Standard 3DGS projects each gaussian with an affine
#     approximation whose error grows toward the frame edges; our camera has a
#     37.5 deg horizontal half-FOV, so that is not negligible. gsplat can evaluate
#     the gaussian response in 3D world space instead (3DGUT-style). Off by
#     default, never used here.
ablate E1_eval3d --eval3d 1

# 2. run1 harvest + merged view sets (GPU for the semantic masking, then CPU)
if [ ! -f $P/splat_r1/cameras.json ]; then
  wait_gpu
  log "harvesting run1 views at 0.5 m"
  cd $P && $PY -u $P/splat_prep.py --run run1 --out splat_r1 --spacing 0.5 \
      > $P/harvest_run1.log 2>&1
fi
[ -f $P/splat_m10/cameras.json ] || { log "merge 1.0 m"; cd $P && \
  $PY $P/make_merged.py --r1 splat_r1 --r2 splat2 --spacing 1.0 --out splat_m10 \
  >> $P/harvest_run1.log 2>&1; }
[ -f $P/splat_m05/cameras.json ] || { log "merge 0.5 m"; cd $P && \
  $PY $P/make_merged.py --r1 splat_r1 --r2 splat2 --spacing 0.5 --out splat_m05 \
  >> $P/harvest_run1.log 2>&1; }

# 3. the merged full-map runs
if ! done_already $P/splat_R6a; then wait_gpu; log "START R6a"; bash $E/R6a_merged_controlled.sh; fi
# 4. backfill the early ablations so every run has the SAME figure set
for s in R1_baseline R4_artifact R2_capacity R3_iterations; do
  out=$P/splat_${s%%_*}
  if ! done_already "$out"; then wait_gpu; log "START $s (backfill)"; bash $E/$s.sh; fi
done
if ! done_already $P/splat_R6b; then wait_gpu; log "START R6b"; bash $E/R6b_merged_maxq.sh; fi

# 5. regenerate every figure with one code version, then cross-compare
log "regenerating all figures"
for d in $RUNS/*/; do
  r=$(basename "$d")
  case "$r" in _*) continue;; esac
  [ -f "$d/train.jsonl" ] || [ -f "$d/views.jsonl" ] || continue
  $PY $P/splat_figs.py --run "$r" >> $P/figs_all.log 2>&1
done
$PY $P/splat_figs.py --compare \
  R1_baseline,R2_capacity,R3_iterations,R4_artifact,R5_full15k,R6a_controlled,R6b_maxq \
  >> $P/figs_all.log 2>&1
log "CAMPAIGN COMPLETE"
