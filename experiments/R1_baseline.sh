#!/bin/bash
# R1  BASELINE -- the full 19-chunk map at 5,000 iterations.
# This is the configuration that produced splat_fly.mp4 / fullrun comparison.
# Originally run WITHOUT instrumentation; this script reproduces it WITH.
#   wall time when first run, unshared: 7h37m17s, 44,810,719 gaussians
source "$(dirname "$0")/common.sh"
RUN=R1_baseline; OUT=$P/splat_R1
banner "$RUN"; guard_exclusive; start_telemetry $RUN
cd $P && $PY -u $P/splat_train.py --out $OUT \
  --chunk 60 --overlap 15 --radius 30 \
  --seed_voxel 0.022 --max_seed 4000000 \
  --iters 5000 --sh_degree 2 --depth_w 0.08 \
  --lr_means 5e-5 --pose_lr 2e-5 --pose_warmup 800 \
  --support_dilate 15 --band 25 --jump_win 5 --disc 100.0 --disc_rel 0.06 \
  --max_scale 0.15 --init_opa 0.8 --thin 0.12 --knn 9 \
  --export_opa 0.02 --reset_every 0 --min_core 10 \
  --ckpt_every ${CKPT_EVERY:-1000} \
  --metrics_dir $RUNS/$RUN --run_id $RUN \
  --metrics_every 10 --dist_every 250 --grad_every 100 \
  2>&1 | tee $RUNS/$RUN/train.log
stop_telemetry $RUN
bash "$(dirname "$0")/_post.sh" $RUN $OUT
