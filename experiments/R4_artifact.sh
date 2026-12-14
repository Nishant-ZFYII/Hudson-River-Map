#!/bin/bash
# R4  ARTIFACT CONTROL -- needle clamp + opacity reset. Chunk 2 only.
#   max_scale  0.15 -> 0.07   caps gaussian elongation (railing needles)
#   thin       0.12 -> 0.10   flatter surfel initialisation
#   export_opa 0.02 -> 0.05   drops the faintest gaussians at export
#   reset_every   0 -> 3000   opacity reset, which gsplat 1.5.3 CANNOT do itself:
#       its guard reads `if step % self.reset_every == 0 & step > 0:` and `&`
#       binds tighter than `==`, so it reduces to `and (0 > 0)` -- always False.
#       splat_train.py performs the reset itself and logs every occurrence.
source "$(dirname "$0")/common.sh"
RUN=R4_artifact; OUT=$P/splat_R4
banner "$RUN"; guard_exclusive; start_telemetry $RUN
cd $P && $PY -u $P/splat_train.py --out $OUT --only 2 \
  --chunk 60 --overlap 15 --radius 30 \
  --seed_voxel 0.022 --max_seed 4000000 \
  --iters 5000 --sh_degree 2 --depth_w 0.08 \
  --lr_means 5e-5 --pose_lr 2e-5 --pose_warmup 800 \
  --support_dilate 15 --band 25 --jump_win 5 --disc 100.0 --disc_rel 0.06 \
  --max_scale 0.07 --init_opa 0.8 --thin 0.10 --knn 9 \
  --export_opa 0.05 --reset_every 3000 --min_core 10 \
  --ckpt_every ${CKPT_EVERY:-1000} \
  --metrics_dir $RUNS/$RUN --run_id $RUN \
  --metrics_every 10 --dist_every 250 --grad_every 100 \
  2>&1 | tee $RUNS/$RUN/train.log
stop_telemetry $RUN
bash "$(dirname "$0")/_post.sh" $RUN $OUT 120 180
