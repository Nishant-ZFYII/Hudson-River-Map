#!/bin/bash
# R6a  MERGED run1+run2, CONTROLLED. Both runs sampled at 1.0 m so the merged set
# has about the same view count as R5 -- which isolates ANGULAR DIVERSITY (two
# opposing traverses) from mere view count.
#
# run1's poses carry 0.66-1.52 m of residual registration error. Six attempts to
# remove it beforehand all failed: point-cloud alignment on a 1 km straight
# corridor is rank deficient along the path (condition number to 1.4e10) and
# every method either slid or declined. Photometric error is NOT degenerate in
# that direction, so the renderer does the registration: run1 cameras get a 10x
# pose learning rate and a pose-only prewarm with the gaussians frozen.
# Watch the pose_delta records -- if run1's deltas plateau far above run2's,
# the registration did not converge and the model will ghost.
source "$(dirname "$0")/common.sh"
RUN=R6a_controlled; OUT=$P/splat_R6a; DIR=${DIR:-splat_m10}
load_winner_args

# Iteration count must MATCH R5's, or the comparison that decides the
# deliverable (run2 alone vs merged) confounds the view set with the training
# budget. R5 takes its count from X2's measured saturation curve via
# R5_iters.conf; these read the same file. 15000 is the shared fallback.
# GATE (2026-12-10, s46). The merged set carries ~2x the views of run2 alone.
# Run at R5's iteration count, each view gets HALF the gradient steps, and the
# measured result is a worse model: every coherence band down (t -3.4 to -5.2)
# and LPIPS up with t=+23.8, the largest effect against any arm in the campaign.
# Launching this at R5's budget would burn 23-46 h to produce a deliverable
# worse than the one we already have.
#
# So the iteration count must be set DELIBERATELY, in R6_iters.conf, after Z2
# reports whether the merge helps when epochs per view are matched. There is no
# safe default here, so there is no fallback -- this exits instead.
R6_CONF=/home/asas_labs/hudson/experiments/R6_iters.conf
R5_ITERS=$(cat "$R6_CONF" 2>/dev/null | tr -dc '0-9')
if [ -z "$R5_ITERS" ]; then
  echo "  SKIPPING $RUN: $R6_CONF absent."
  echo "  The merged set needs its own iteration budget -- see 18_ablations.md s46."
  echo "  Write the chosen count into that file to enable this run."
  exit 0
fi
echo "  iterations: $R5_ITERS (from R6_iters.conf -- merged set, set deliberately)"
banner "$RUN"; guard_exclusive; start_telemetry $RUN
cd $P && $PY -u $P/splat_train.py --out $OUT --dir $DIR \
  --chunk 60 --overlap 15 --radius 30 \
  --seed_voxel 0.022 --max_seed 4000000 \
  --iters $R5_ITERS --sh_degree 2 --depth_w 0.08 \
  --lr_means 5e-5 --pose_lr 2e-5 --pose_warmup 800 \
  --pose_lr_run1 ${POSE_LR_R1:-2e-4} --pose_prewarm ${PREWARM:-1500} \
  --support_dilate 15 --band 25 --jump_win 5 --disc 100.0 --disc_rel 0.06 \
  --max_scale 0.07 --init_opa 0.8 --thin 0.10 --knn 9 \
  --export_opa 0.05 --reset_every 0 --min_core 10 \
  --split $P/$DIR/split.json \
  --ckpt_every ${CKPT_EVERY:-1000} \
  --metrics_dir $RUNS/$RUN --run_id $RUN \
  --metrics_every 10 --dist_every 250 --grad_every 100  $WARGS \
  2>&1 | tee -a $RUNS/$RUN/train.log
stop_telemetry $RUN
bash "$(dirname "$0")/_post.sh" $RUN $OUT
