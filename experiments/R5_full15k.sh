#!/bin/bash
# R5  THE 23-HOUR RUN -- full 19-chunk map at 15,000 iterations with the
# artifact controls that R3/R4 showed are needed together.
#
# R3 proved 15k iterations is the real quality lever (LPIPS -9.7%, band
# correlation rho up in every band) and ALSO that it grows railing needles
# 7.3-fold. R4 proved the scale clamp controls needles without costing
# sharpness at matched iterations. R5 is the combination, over the whole map.
#
# Resumable: skips any chunk whose .npz already exists, so a crash or a kill
# costs at most one chunk. Metrics are append-only and carry a session id, so a
# resume neither loses nor double-counts records.
#
# Expect ~23 h at 15,000 iters (19 chunks x 15,000 x ~0.29 s/step = 82,650 s),
# ~46 h at 30,000. The count comes from R5_iters.conf; see decide_r5_iters.py.
source "$(dirname "$0")/common.sh"
RUN=R5_full15k; OUT=$P/splat_R5
load_winner_args

# Iteration count is DECIDED from X2's measured saturation curve by
# decide_r5_iters.py, not hardcoded. 15000 is the fallback if that never ran.
R5_ITERS=$(cat /home/asas_labs/hudson/experiments/R5_iters.conf 2>/dev/null | tr -dc '0-9')
[ -n "$R5_ITERS" ] || R5_ITERS=15000
echo "  R5 iterations: $R5_ITERS"
banner "$RUN"; guard_exclusive; start_telemetry $RUN
cd $P && $PY -u $P/splat_train.py --out $OUT \
  --chunk 60 --overlap 15 --radius 30 \
  --seed_voxel 0.022 --max_seed 4000000 \
  --iters $R5_ITERS --sh_degree 2 --depth_w 0.08 \
  --lr_means 5e-5 --pose_lr 2e-5 --pose_warmup 800 \
  --support_dilate 15 --band 25 --jump_win 5 --disc 100.0 --disc_rel 0.06 \
  --max_scale ${MAX_SCALE:-0.07} --init_opa 0.8 --thin 0.10 --knn 9 \
  --export_opa 0.05 --reset_every ${RESET_EVERY:-0} --min_core 10 \
  --split $P/splat2/split.json \
  --ckpt_every ${CKPT_EVERY:-1000} \
  --metrics_dir $RUNS/$RUN --run_id $RUN \
  --metrics_every 10 --dist_every 250 --grad_every 100  $WARGS \
  2>&1 | tee -a $RUNS/$RUN/train.log
stop_telemetry $RUN
bash "$(dirname "$0")/_post.sh" $RUN $OUT
