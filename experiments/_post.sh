#!/bin/bash
# Shared post-processing: evaluate, render, graph. $1=RUN $2=OUT [$3=s0 $4=s1]
source "$(dirname "$0")/common.sh"
RUN=$1; OUT=$2; S0=${3:--1000000}; S1=${4:-1000000}
banner "POST $RUN"

# 1. quality metrics vs the photographs (writes views.jsonl + summary.json)
# A model trained under one rasterize mode MUST be scored and rendered under the
# same one -- its opacities are fitted to that mode's 2D dilation compensation.
# RMODE/E3D come from load_winner_args in the calling arm script; unset means
# classic, which is correct for every pre-campaign run.
RMODE=${RMODE:-classic}; E3D=${E3D:-0}
echo "  post mode: rasterize=$RMODE eval3d=$E3D"
cd $P && $PY $P/splat_eval.py --model "$OUT" --tag "$RUN" \
    --out "$RUNS/$RUN" --s0 "$S0" --s1 "$S1" --stride 1 \
    --rasterize_mode "$RMODE" --eval3d "$E3D" \
    --save_masks "$RUNS/$RUN/masks" 2>&1 | tail -12

# 1b. the SAME evaluation restricted to the held-out test views.
# splat_eval selects by path position and stride only, so the set above is
# ~85% TRAINING views. That is fine for ranking arms against each other -- they
# all share it -- but it is not a held-out measurement, and it flatters anything
# that fits the training set harder. Checked on the campaign: the headline
# +22.78% holds at +22.15% (t=+3.93) on true held-out views, but the SSIM gain
# attributed to the depth weight does NOT survive. Both are reported from here
# on; the mixed set stays so earlier runs remain comparable.
mkdir -p "$RUNS/$RUN/holdout"
$PY $P/splat_eval.py --model "$OUT" --tag "$RUN" \
    --out "$RUNS/$RUN/holdout" --s0 "$S0" --s1 "$S1" --stride 1 \
    --split_test $P/splat2/split.json \
    --rasterize_mode "$RMODE" --eval3d "$E3D" 2>&1 | tail -6

# 2. video. Single-chunk runs get the 60 m comparison clip at 4x so the stretch
#    is long enough to judge; full-map runs get the whole 1.14 km at 15x.
if [ "$S0" = "-1000000" ]; then
  # --ss 2: the renderer takes one sample per output pixel, so thin structure
  # (railings, foliage, wires) aliases -- and under camera motion that aliasing
  # CRAWLS frame to frame, which no still-frame metric scores and which reads
  # immediately as CG. Measured on N3, 40 paired held-out views:
  #   b1 (1-2 px) coherence +11.50%  t=+8.11
  #   b2 (2-4 px) coherence  +4.78%  t=+10.04
  #   LPIPS                  -2.83%  t=-28.82   (the largest effect measured
  #                                              anywhere in this campaign)
  #   PSNR -0.53%, SSIM -1.53% -- see 18_ablations.md s27 for why those fall.
  # ss=3/4 add only ~1 more point of b1 for 2.25x/4x the render time. Rendering
  # is cheap and repeatable (no retraining), so 2 is the default and a higher
  # factor can be re-run on the finished model if wanted.
  #
  # --crf 10 (was 14). Measured against a lossless (crf 0, yuv444p) encode of
  # the identical frames, 24 frames at 1920x1080:
  #   crf 10  41.04 dB  high-frequency energy lost 0.32%   7.9 MB
  #   crf 14  39.60 dB                             3.33%   5.5 MB
  #   crf 18  37.79 dB                             9.75%   3.7 MB
  # Supersampling buys ~55% more high-frequency energy; crf 14 was handing 3.3%
  # of it straight back to the encoder. crf 10 is near-transparent and costs
  # only disk -- no compute, no retraining. Expect roughly 2.5-3 GB for the
  # full 1.14 km; transcode down afterwards if it needs to be shared.
  #
  # pix_fmt stays yuv420p. At crf 14, yuv444p gave +1.14 dB at the SAME file
  # size -- genuinely free -- but H.264 High 4:4:4 Predictive is not decodable
  # on many devices and browsers, and this is a file meant to be shared. The
  # loss is chroma-only: luma high-frequency detail is unaffected (3.43% vs
  # 3.33%), which is why it does not show up in the HF column.
  # Backdrop. ~40-55% of every frame has no LiDAR support (sky, river,
  # skyline) and no gaussian is ever placed there, so the renderer's painted
  # background IS what the viewer sees over nearly half the image. It was a
  # hardcoded two-colour ramp, the same at every point along 1.14 km, measured
  # against the photographs as wrong by ~74/255. bg_profile.py fits the ramp to
  # the actual sky, per position along the path. Needs a full-map model, which
  # is why it only runs on this branch.
  $PY $P/bg_profile.py --model "$OUT" --out "bg_${RUN}.npz" --bins 24 \
      2>&1 | tail -3
  BGARG=""
  [ -f "$P/bg_${RUN}.npz" ] && BGARG="--bg_profile bg_${RUN}.npz"
  $PY $P/splat_fly.py --model "$OUT" --orient smooth --min_opa 0.15 --near 1.5 \
      --speed 15 --fps 60 --w 1920 --h 1080 --crf 10 --preset slow --ss 2 $BGARG \
      --rasterize_mode "$RMODE" --eval3d "$E3D" \
      --out "$RUNS/$RUN/$RUN.mp4" 2>&1 | tail -2
else
  $PY $P/splat_fly.py --model "$OUT" --orient smooth --min_opa 0.15 --near 1.5 \
      --speed 4 --fps 30 --w 1280 --h 720 --crf 16 --preset slow \
      --rasterize_mode "$RMODE" --eval3d "$E3D" \
      --t0 601.5 --t1 667.1 --out "$RUNS/$RUN/$RUN.mp4" 2>&1 | tail -2
fi

# 3. figures for this run
$PY $P/splat_figs.py --run "$RUN" 2>&1 | tail -3
echo "  -> $RUNS/$RUN"
