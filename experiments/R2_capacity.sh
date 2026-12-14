#!/bin/bash
# R2  CAPACITY -- finer seeding. Chunk 2 only (s=120-180 m).
# Tests whether gaussian DENSITY is the binding constraint.
# Result when first run: +0.07 dB, +7% rel sharpness, for +38% gaussians.
# REJECTED: the cloud's own median point spacing is 0.0129 m, so a 0.014 m voxel
# is already AT the LiDAR resolution -- halving it gave +44% seeds, not +150%.
source "$(dirname "$0")/common.sh"
RUN=R2_capacity; OUT=$P/splat_R2
banner "$RUN"; guard_exclusive; start_telemetry $RUN
cd $P && $PY -u $P/splat_train.py --out $OUT --only 2 \
  --chunk 60 --overlap 15 --radius 30 \
  --seed_voxel 0.014 --max_seed 8000000 \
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
bash "$(dirname "$0")/_post.sh" $RUN $OUT 120 180
