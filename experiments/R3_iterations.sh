#!/bin/bash
# R3  ITERATIONS -- 5,000 -> 15,000. Chunk 2 only.
# Tests whether OPTIMISATION LENGTH is the binding constraint. At 5k with
# refine_stop at 75%, densification gets 33 events against stock 3DGS's 145.
# Result when first run: PSNR flat (+0.003 dB) but hi-freq ratio 0.168 -> 0.264
# and LPIPS 0.5824 -> 0.5261. ACCEPTED as the real lever -- but it also grew the
# >50:1-anisotropy population from 2.76% to 20.21% (railing needles), which is
# why R4 exists.
source "$(dirname "$0")/common.sh"
RUN=R3_iterations; OUT=$P/splat_R3
banner "$RUN"; guard_exclusive; start_telemetry $RUN
cd $P && $PY -u $P/splat_train.py --out $OUT --only 2 \
  --chunk 60 --overlap 15 --radius 30 \
  --seed_voxel 0.022 --max_seed 4000000 \
  --iters 15000 --sh_degree 2 --depth_w 0.08 \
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
