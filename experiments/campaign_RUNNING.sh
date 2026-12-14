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

# ---- trainer detection -------------------------------------------------------
# A trainer is identified by argv[0], never by a substring of the whole command
# line. Two failed attempts are recorded here because each failure mode is
# different and both are easy to reintroduce:
#   1. `pgrep -f ".*splat_train.py"` matches any SHELL whose command line merely
#      mentions that path. A helper script containing the pattern in a heredoc
#      left such a shell alive and the campaign idled 31 minutes on a free GPU.
#   2. Filtering on /proc/PID/exe does not work either: a venv's bin/python is a
#      symlink, so exe resolves to /usr/bin/python3.10 and the venv path never
#      appears. That version detected NOTHING -- a false negative, which is worse,
#      because wait_gpu would never wait and two runs could share the GPU.
# argv[0] is the interpreter actually invoked ('.../splatenv/bin/python'), while a
# shell's argv[0] is bash whatever its script text contains. The script path is
# then matched with `grep -x` against individual NUL-separated arguments, so a
# line of script text that merely ends in the same name cannot match.
trainer_pids(){
  local d a0
  for d in /proc/[0-9]*; do
    [ -r "$d/cmdline" ] || continue
    a0=$(tr '\0' '\n' < "$d/cmdline" 2>/dev/null | head -1)
    case "$a0" in */splatenv/bin/python) ;; *) continue ;; esac
    if tr '\0' '\n' < "$d/cmdline" 2>/dev/null | grep -qx '.*/splat_train\.py'; then
      basename "$d"
    fi
  done
}
trainer_running(){ [ -n "$(trainer_pids)" ]; }

wait_gpu(){
  local first=1
  while trainer_running; do
    [ $first = 1 ] && log "waiting for exclusive GPU ..." && first=0
    sleep 120
  done
  sleep 10
}

done_already(){ [ -f "$1/chunk_000.npz" ] || [ -f "$1/chunk_002.npz" ]; }

# done_already() is right for a single-chunk ablation but WRONG for a full-map
# run: chunk_000.npz exists once the FIRST of 19 chunks is written, so a restart
# would mark a 23-hour run complete at 1/19 and skip the remaining 18. The
# number of chunks is not known in advance either -- the tail-merge loop in
# splat_train.py can drop the last edge -- so no chunk filename is a safe
# sentinel. The trainer writes a run_end record only after the whole chunk loop
# finishes, so that record is the signal. Metrics are append-only per session,
# so a resumed run still ends with exactly one run_end.
done_full(){ [ -f "$RUNS/$1/train.jsonl" ] && grep -q '"kind": "run_end"' "$RUNS/$1/train.jsonl"; }

# ---- an ablation layered on the SHIPPED config (N3), not on bare S0 ----------
# Same machinery as ablate(), with N3's three winning flags prepended so the
# extra argument is measured as an increment on the best known configuration.
ablate_on_n3(){
  local R=$1; shift
  ablate "$R" --ssim_masked 1 --rasterize_mode antialiased --max_aniso 50 "$@"
}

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
    --ckpt_every ${CKPT_EVERY:-1000} \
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
  verify_arm "$R" "$OUT"
}

# A run that SILENTLY produces nothing is worse than one that crashes. S0 trained
# 4,000 iterations, logged chunk_end and run_end, printed a gaussian count and
# exited 0 -- while writing its model into a nested path nothing downstream could
# find. Exit status proved nothing. Check the artefacts themselves.
verify_arm(){  # $1=run id  $2=model dir
  local R=$1 OUT=$2 bad=0
  [ -s "$OUT/chunk_002.npz" ]            || { log "VERIFY $R: NO MODEL in $OUT"; bad=1; }
  [ -s "$RUNS/$R/train.jsonl" ]          || { log "VERIFY $R: no train.jsonl"; bad=1; }
  [ -s "$RUNS/$R/gpu.jsonl" ]            || { log "VERIFY $R: no telemetry"; bad=1; }
  [ -s "$RUNS/$R/summary.json" ]         || { log "VERIFY $R: NO EVALUATION"; bad=1; }
  local nf; nf=$(ls "$RUNS/$R/figs"/*.png 2>/dev/null | wc -l)
  [ "$nf" -ge 40 ]                       || { log "VERIFY $R: only $nf figures (expected >=40)"; bad=1; }
  if [ "$bad" = 0 ]; then
    log "DONE $R  (model + metrics + telemetry + eval + $nf figures)"
  else
    log "DONE $R  ** INCOMPLETE -- see above **"
  fi
}

# ==============================================================================
log "CAMPAIGN START"

# 1. sky supervision: does supervising the 40-55% of pixels with no LiDAR behind
#    them give us a real skyline instead of a synthetic gradient, without
#    licensing floaters? Three arms, otherwise identical.
ablate S0_outside000 --outside_w 0.0
ablate S1_outside005 --outside_w 0.05
ablate S2_outside020 --outside_w 0.20

# 1h. SATURATION TEST -- the experiment that decides whether the DEVICE is the
#     limit at all. Everything else measures which setting is best at a FIXED
#     budget; this asks whether quality is still improving when we stop. 30,000
#     iterations, probes every 500, on the chunk every other arm uses. If
#     held-out coherence plateaus well before 30k, more compute cannot help and
#     the binding constraint is the data. If it is still climbing at 30k, then
#     compute genuinely is a limit and the answer to "is this the best this
#     device can do" is no.
if ! done_already $P/splat_X1_sat30k; then
  wait_gpu
  log "START X1_sat30k  (30,000 iterations, saturation test)"
  mkdir -p $P/splat_X1_sat30k $RUNS/X1_sat30k
  nohup $PY $P/gpu_telemetry.py --out "$RUNS/X1_sat30k/gpu.jsonl" --hz 1 \
      --run X1_sat30k > "$RUNS/X1_sat30k/telemetry.log" 2>&1 &
  TPX=$!
  cd $P && $PY -u $P/splat_train.py --out $P/splat_X1_sat30k --only 2 --dir splat2 \
    --split $P/splat2/split.json \
    --chunk 60 --overlap 15 --radius 30 --seed_voxel 0.022 --max_seed 4000000 \
    --iters 30000 --sh_degree 2 --depth_w 0.08 \
    --lr_means 5e-5 --pose_lr 2e-5 --pose_warmup 800 \
    --support_dilate 15 --band 25 --jump_win 5 --disc 100.0 --disc_rel 0.06 \
    --max_scale 0.07 --init_opa 0.8 --thin 0.10 --knn 9 \
    --export_opa 0.05 --reset_every 0 --min_core 10 --ckpt_every 2000 \
    --metrics_dir $RUNS/X1_sat30k --run_id X1_sat30k \
    --probe_every 500 --probe_n 8 \
    --metrics_every 10 --dist_every 500 --grad_every 250 \
    > $P/exp_X1_sat30k.log 2>&1
  kill -TERM $TPX 2>/dev/null; sleep 2
  $PY $P/splat_eval.py --model splat_X1_sat30k --tag X1_sat30k \
      --out $RUNS/X1_sat30k --s0 120 --s1 180 --stride 3 >> $P/exp_X1_sat30k.log 2>&1
  $PY $P/splat_figs.py --run X1_sat30k >> $P/exp_X1_sat30k.log 2>&1
  verify_arm X1_sat30k $P/splat_X1_sat30k
fi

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
# CLOSED, NOT MEASURED. The packed-mode conflict was fixable; the next one is
# not. gsplat's world-space 3DGS kernel asserts `channels == 3`:
#   Rasterization.cpp:744 ... Assertion `channels == 3' failed.
# This trainer renders 'RGB+ED' -- 4 channels -- because the 4th carries the
# expected depth that --depth_w supervises against the LiDAR cloud. That depth
# term is the geometric anchor of the whole method, not a tunable extra, so it
# cannot be dropped to satisfy the kernel. Testing eval3d would need either a
# second rasterization pass for depth (~1.4x per-iteration cost, and a colour
# gradient computed under a different projection than the depth gradient) or a
# patched CUDA kernel. Screening it with --depth_w 0 would compare two models
# that have lost their geometry anchor, so a win there would not transfer.
# Recorded as closed by library limitation rather than by measurement.
# ablate E1_eval3d --eval3d 1

# 1f. MASKED D-SSIM. `ssim(pred*mask, gt*mask)` averaged over the whole frame
#     scores masked pixels as EXACTLY 1.0 -- where both images are zero the
#     expression reduces to (C1*C2)/(C1*C2). At 0.678 support that makes the
#     effective D-SSIM weight 0.136 instead of 0.20, and because support varies
#     45-77% across the map, some regions get 70% more structural supervision
#     than others. D-SSIM is the term most responsible for structure.
ablate M1_ssimmasked      --ssim_masked 1
ablate M2_all_winners     --ssim_masked 1 --lr_decay 0.01 --rasterize_mode antialiased

# 1g. SPATIAL APPEARANCE FIELD. Per-image appearance is currently ONE gain and
#     ONE bias for the whole frame, which cannot represent a shadow moving across
#     the pavement -- and the photo-to-photo ceiling measurement put inter-image
#     agreement at only ~19 dB with illumination a named cause (34-minute
#     traverse, moving sun, auto-exposure). An 8x8 bilinearly-upsampled field
#     lets that be absorbed as appearance instead of fought as geometry. Kept
#     coarse deliberately: a fine grid would start explaining away real geometry
#     error.
ablate G1_appgrid8        --app_grid 8

# 1g2. NEEDLE CONTROL FOR ANTIALIASING. A1 is the largest single win in the
#      campaign (+13.1% held-out b2 coherence, t=+8.11, with PSNR/SSIM/rho all
#      up too) but it is the only arm whose cost is visible in the frames the
#      user objected to: it more than doubles the >50:1 needle population
#      (3.00% -> 6.84%) and quadruples >100:1 (0.62% -> 2.36%). LPIPS -- alone
#      among the four metrics -- gets worse in lockstep across every arm
#      (L1 3.84% needles/+0.0092 LPIPS, A1 6.84%/+0.0155, L2 7.71%/+0.0248),
#      so LPIPS is seeing the artifact that band coherence and PSNR average away.
#      Cause: --max_scale clamps only the LARGEST axis, so it cannot stop a
#      needle, which forms when the SMALLEST axis collapses. Antialiasing's
#      opacity compensation makes those sub-millimetre minor axes viable, and
#      A1's 1st-percentile minor axis is half S0's.
#      --max_aniso bounds max_axis/min_axis per gaussian. Surfel init starts at
#      1/--thin = 10:1, so 50 and 20 both leave initialisation untouched.
#      The question: does the +13% survive without the needles?
ablate N1_aa_aniso50 --rasterize_mode antialiased --max_aniso 50
ablate N2_aa_aniso20 --rasterize_mode antialiased --max_aniso 20

# 1g3. THE SHIP CANDIDATE. M1 (masked D-SSIM) is the cleanest result in the
#      campaign: +11.42% coherence, t=+7.92, and it *lowers* the needle
#      population (3.00% -> 2.86%) with LPIPS flat (+0.19%). A1 (antialiasing)
#      is the largest single win, +13.13%, but supplies all of the needles.
#      They stack close to additively -- M2 combined both plus LR decay for
#      +20.74%, the biggest effect measured -- but M2 also carries 7.41%
#      needles and the worst LPIPS (+4.55%), and L1 proved LR decay is not a
#      win at all (-1.36%, t=-1.83) while still adding needles. So M2 is not
#      the configuration to ship; it was specified before L1 was known.
#      These two arms are the real candidate: both wins, no LR decay, needles
#      bounded. Whichever wins decides R5's config.
ablate N3_best50 --ssim_masked 1 --rasterize_mode antialiased --max_aniso 50
ablate N4_best20 --ssim_masked 1 --rasterize_mode antialiased --max_aniso 20

# 1h. R5 -- THE FULL MAP AT 15,000 ITERATIONS.
#     splat_compare.py at the end of this script lists R5_full15k, and R5_full15k.sh
#     has existed since 19:32, but NOTHING in the queue ever invoked it: the
#     cross-run comparison was going to be assembled with one of its seven runs
#     missing. The ask was the same figure set on R1-R6, so this is a hole.
#     Its config is not under test -- R3 settled iterations (15k), R4 settled the
#     scale clamp (0.07 m) -- so it depends on none of the ablations above.
#     It runs BEFORE the merged work for two reasons: R6a is defined as "matched
#     to R5's view count", which makes R5 the baseline R6a is measured against;
#     and R5 introduces no new dependency, whereas the run1 harvest, the merge
#     and the photometric pose registration that follow are the only untested
#     steps left in the campaign. ~23 h, resumable one chunk at a time.
# ---------------------------------------------------------------------------
# ORDERING. The P/Q arms were originally queued AFTER R5 so the deliverable
# would not be delayed. That was wrong. R5 is 23+ hours and trains with
# whatever winner.args holds at launch; these eight arms cost 3.3 hours in
# total and can change winner.args. Running R5 first risks producing the
# headline full-map model with a configuration that is superseded 3 hours
# later -- and silhouette culling (Q1/Q2) targets the bloom that is now the
# most visible defect, so the chance of that is not small. Arms first, then
# R5 once, with everything known.
# ---------------------------------------------------------------------------

# PHASE 2 ABLATIONS -- increments on top of the SHIPPED configuration.
# Phase 1 measured each lever against the bare S0 control, which was right for
# finding them. These four are different: N3 is now the best known config
# (+22.78%), so the question is what each change buys ON TOP of it, and the
# control is N3, not S0. verdict.py is configured accordingly.
# Placed after R5 so the full-map deliverable is not delayed, and before the
# merged runs so R6a/R6b can inherit anything that wins. ~25 min each.
#
# P1. SPHERICAL HARMONIC DEGREE. Every run so far has used --sh_degree 2, i.e. 9
#     coefficients per channel, while gsplat supports 3 (16 per channel). Degree
#     is what carries VIEW-DEPENDENT appearance: sun glint on the river, sheen on
#     the painted railings, the sky's angular gradient. Those are exactly the
#     cues that read as "photograph" rather than "model", and they are the one
#     category of realism the band metrics are blind to -- a view-independent
#     model can match a single photo's texture perfectly and still look like
#     matte plastic when the camera moves. Costs ~78% more SH memory.
ablate_on_n3 P1_sh3       --sh_degree 3
# P2. ANISOTROPY BOUND 75:1. N1 vs N2 showed the cost curve is steep below 50
#     (+11.51% at 50:1, +5.26% at 20:1). 75 was recorded as an open option: it
#     should recover coherence while letting part of the >100:1 tail back. This
#     measures that trade instead of assuming it, which is what section 20 said
#     it was declining to do.
ablate_on_n3 P2_aniso75   --max_aniso 75
# P3/P4. DEPTH SUPERVISION WEIGHT. --depth_w 0.08 has never been varied, in any
#     run, ever. It is the term that ties the gaussians to the LiDAR surface, so
#     it trades geometric truth against photometric sharpness directly: too high
#     and it pins gaussians to a cloud with its own centimetre errors, too low
#     and the geometry anchor that makes this method work starts to let go. Both
#     directions, because the sign of the error is not predictable from theory.
ablate_on_n3 P3_depth04   --depth_w 0.04
ablate_on_n3 P4_depth16   --depth_w 0.16

# PHASE 3 -- THE BOUNDARY RIND, where the remaining visible defect lives.
# Zone analysis on held-out views (scratch/zones.py) split each render by
# distance inside the painted silhouette and scored the 2-4 px band separately:
#
#     zone                    S0       N3      change
#     interior (>40px in)   0.0558   0.0679   +21.6%
#     near edge (<=20px in) 0.0140   0.0144    +2.4%
#
# N3's entire win lands in the interior. The 20 px rind just inside the
# silhouette gains nothing and is 4x worse in absolute terms -- and that rind is
# where the white bloom at tree/sky boundaries sits, which is now the most
# visible artifact left in the frames.
#
# Q1/Q2. SILHOUETTE CULLING HAS NEVER RUN. The mask builder computes
#        tol = max(--disc, --disc_rel * near) and flags a silhouette where the
#        depth jump across --jump_win exceeds tol. --disc defaults to 100.0
#        METRES. Chunks are 60 m long with a 30 m radius, so (far - near) cannot
#        reach 100 and the test never fires -- every mask line in every log in
#        this project reads "-silhouette 0%". The relative term alone would give
#        0.6 m at 10 m range, which is a real silhouette threshold; --disc was
#        meant as a floor and at 100 it is a ceiling that disables the feature.
#        This is the mechanism that cuts supervision back from exactly the
#        tree-against-sky edges that bloom. Eighth disabled mechanism found.
ablate_on_n3 Q1_disc03     --disc 0.3
ablate_on_n3 Q2_disc10     --disc 1.0
# Q3. SUPPORT DILATION. --support_dilate 15 grows the LiDAR hit mask by 15 px to
#     cover sampling gaps, which also means up to 15 px of genuinely
#     unsupported fringe gets supervised with no geometry behind it. S1/S2
#     showed supervising unsupported pixels HURTS; this is the same error in
#     miniature, all around every silhouette.
ablate_on_n3 Q3_dilate5    --support_dilate 5
# Q4. EXPORT OPACITY. --export_opa 0.05 keeps every gaussian above 0.05 alpha,
#     and 24-27% of them sit below 0.3. Faint, large, low-opacity gaussians
#     blended across a canopy edge are precisely what bloom is made of. Raising
#     the export threshold removes them from the rendered output without
#     touching training.
ablate_on_n3 Q4_expopa15   --export_opa 0.15

# ---------------------------------------------------------------------------
# PHASE 4: finish the depth curve, and verify the winners STACK
# ---------------------------------------------------------------------------
# Added 2026-12-10 08:30, after phase 2/3 results, BEFORE R5 commits 23 hours.
#
# P5. The depth-weight curve is monotonic so far and has not turned over:
#     0.04 WORSE (-1.48%), 0.08 baseline, 0.16 BETTER photometrically
#     (PSNR t=+5.58, SSIM t=+4.48, LPIPS t=-6.09, coherence flat).
#     0.08 was not merely untested, it was mis-set. 0.32 finds the turn or
#     shows there is more to take. 25 minutes against a 23-hour run.
ablate_on_n3 P5_depth32    --depth_w 0.32


# ---------------------------------------------------------------------------
# ORDERING, revised 2026-12-10 09:58. Phase 7 (the merge test) was staged after
# the remaining cheap arms and has been moved ahead of them. Reason: s41 showed
# retention -- the share of a model's quality that survives a viewpoint change
# -- is invariant to EVERY model lever measured. P6, V1 and V2 vary model
# levers; on that evidence none of them can move it. Z1 varies the DATA, and it
# is the only queued arm that can. It also decides which full-map run is the
# deliverable (R5 on run2 alone, or R6b on the merged set), which is a 23-46 h
# commitment either way. The cheap arms still run, just after it.
# ---------------------------------------------------------------------------
# PHASE 7: does halving the view spacing help? (s41, s42)
# ---------------------------------------------------------------------------
# Added 2026-12-10 09:50. s41 found retention -- how much of a model's quality
# survives a half-metre camera move -- is INVARIANT across a 78% change in SH
# capacity, a 32% change in gaussian count, a 2.5x change in the anisotropy
# bound and a 4x change in the depth weight. Every lever changes how good the
# model is; none changes how much of it transfers. s42 then showed coherence
# falls steeply with distance from the nearest training view (0.0709 at 0.50 m,
# 0.0323 at 0.75 m on N3's own probes).
#
# Taken together: the limit is the capture geometry, and the only intervention
# left that should move it is MORE VIEWS. run1 traverses the same 1.14 km, so
# merging it roughly halves the spacing.
#
# This is tested on ONE CHUNK first, with the same machinery as every other
# arm, because the alternative is committing 23-46 h to a full-map run on a
# hypothesis. It also decides which run is the deliverable: if merging helps
# materially, R6b (merged full map) is the deliverable and R5 (run2 alone) is
# the control, which inverts how this campaign has treated them.
if [ ! -f $P/splat_r1/cameras.json ]; then
  wait_gpu
  log "harvesting run1 views at 0.5 m (prerequisite for the merge test)"
  cd $P && $PY -u $P/splat_prep.py --run run1 --out splat_r1 --spacing 0.5 \
      > $P/harvest_run1.log 2>&1 || log "run1 harvest FAILED -- see harvest_run1.log"
fi
[ -f $P/splat_m05/cameras.json ] || { log "merge 0.5 m"; cd $P && \
  $PY $P/make_merged.py --r1 splat_r1 --r2 splat2 --spacing 0.5 --out splat_m05 \
  >> $P/harvest_run1.log 2>&1 || log "merge FAILED"; }

# The merged ablation. Same chunk, same iterations, same flags as N3 -- the one
# difference is the view set it trains and is scored against.
if [ -f $P/splat_m05/cameras.json ] && ! done_already $P/splat_Z1_merged; then
  wait_gpu
  log "START Z1_merged  (N3 config on the MERGED view set)"
  mkdir -p $P/splat_Z1_merged $RUNS/Z1_merged
  nohup $PY $P/gpu_telemetry.py --out "$RUNS/Z1_merged/gpu.jsonl" --hz 1 \
      --run Z1_merged > "$RUNS/Z1_merged/telemetry.log" 2>&1 &
  TPZ=$!
  cd $P && $PY -u $P/splat_train.py --out $P/splat_Z1_merged --only 2 --dir splat_m05 \
    --split $P/splat_m05/split.json \
    --chunk 60 --overlap 15 --radius 30 --seed_voxel 0.022 --max_seed 4000000 \
    --iters 4000 --sh_degree 2 --depth_w 0.08 \
    --lr_means 5e-5 --pose_lr 2e-5 --pose_warmup 800 --pose_lr_run1 2e-4 \
    --support_dilate 15 --band 25 --jump_win 5 --disc 100.0 --disc_rel 0.06 \
    --max_scale 0.07 --init_opa 0.8 --thin 0.10 --knn 9 \
    --export_opa 0.05 --reset_every 0 --min_core 10 \
    --metrics_dir $RUNS/Z1_merged --run_id Z1_merged \
    --probe_every 250 --probe_n 8 \
    --metrics_every 10 --dist_every 500 --grad_every 250 \
    --ssim_masked 1 --rasterize_mode antialiased --max_aniso 50 \
    > $P/exp_Z1_merged.log 2>&1
  kill -TERM $TPZ 2>/dev/null; sleep 2
  # COMPARABILITY WARNING -- read before using this number.
  # Z1 trains on the MERGED view set and is scored against it; N3 trains on
  # run2 and is scored against run2. The two evaluations therefore sample
  # different camera sets, and make_merged.py deliberately uses a SPATIAL
  # (arc-length interval) split rather than every-8th, because with two runs on
  # the same path a per-view split leaks -- a run1 camera can sit 20 cm from a
  # held-out run2 view. So Z1's held-out views are NOT 0.5 m from training
  # views the way N3's are; they are whole intervals.
  #
  # A raw Z1-vs-N3 comparison is therefore meaningless in BOTH directions:
  # Z1 is flattered by denser training coverage and penalised by a harder
  # held-out definition. The valid comparison evaluates BOTH models on the
  # views held out by BOTH splits. That intersection is computed by hand once
  # splat_m05 exists; this eval exists only to produce the figures and a
  # sanity-check number.
  $PY $P/splat_eval.py --model splat_Z1_merged --tag Z1_merged \
      --out $RUNS/Z1_merged --dir splat_m05 --s0 120 --s1 180 --stride 3 \
      --rasterize_mode antialiased >> $P/exp_Z1_merged.log 2>&1
  $PY $P/splat_figs.py --run Z1_merged >> $P/exp_Z1_merged.log 2>&1
fi

# Z0. THE MATCHED CONTROL. Z1 against N3 is not a clean comparison: they hold
#     out different views (arc-length slabs vs every 8th), their intersection
#     in chunk 02 is TWO views, and Z1's probe set is 39% run1 views whose
#     LiDAR support is 54% against run2's 68%. Z0 removes all of it by training
#     run2 ALONE with the merged set's own held-out intervals
#     (split_matched.json, built by make_matched_split.py).
#
#     Z0: 149 run2 training views.           Z1: the same 149, plus 121 run1.
#     Same chunk, same intervals, same flags. One variable.
if [ -f $P/splat2/split_matched.json ] && ! done_already $P/splat_Z0_control; then
  wait_gpu
  log "START Z0_control  (run2 only, merged set's held-out intervals)"
  mkdir -p $P/splat_Z0_control $RUNS/Z0_control
  nohup $PY $P/gpu_telemetry.py --out "$RUNS/Z0_control/gpu.jsonl" --hz 1 \
      --run Z0_control > "$RUNS/Z0_control/telemetry.log" 2>&1 &
  TPZ0=$!
  cd $P && $PY -u $P/splat_train.py --out $P/splat_Z0_control --only 2 --dir splat2 \
    --split $P/splat2/split_matched.json \
    --chunk 60 --overlap 15 --radius 30 --seed_voxel 0.022 --max_seed 4000000 \
    --iters 4000 --sh_degree 2 --depth_w 0.08 \
    --lr_means 5e-5 --pose_lr 2e-5 --pose_warmup 800 \
    --support_dilate 15 --band 25 --jump_win 5 --disc 100.0 --disc_rel 0.06 \
    --max_scale 0.07 --init_opa 0.8 --thin 0.10 --knn 9 \
    --export_opa 0.05 --reset_every 0 --min_core 10 \
    --metrics_dir $RUNS/Z0_control --run_id Z0_control \
    --probe_every 250 --probe_n 8 \
    --metrics_every 10 --dist_every 500 --grad_every 250 \
    --ssim_masked 1 --rasterize_mode antialiased --max_aniso 50 \
    > $P/exp_Z0_control.log 2>&1
  kill -TERM $TPZ0 2>/dev/null; sleep 2
  $PY $P/splat_eval.py --model splat_Z0_control --tag Z0_control \
      --out $RUNS/Z0_control --dir splat2 --s0 120 --s1 180 --stride 3 \
      --rasterize_mode antialiased >> $P/exp_Z0_control.log 2>&1
  $PY $P/splat_figs.py --run Z0_control >> $P/exp_Z0_control.log 2>&1
fi

# Z2. THE SAME TEST WITH MATCHED OPTIMISATION. Z1 vs Z0 at 4,000 iterations
#     gave Z1 15.8 gradient steps per view against Z0's 30.3 -- the merged set
#     has ~2x the views and got the same iteration budget, so each view was
#     optimised half as much. Z1 lost on every coherence band and badly on
#     LPIPS (t=+23.8), but that result answers "are more views worth it at a
#     FIXED budget", not "do more views help".
#
#     Z2 repeats Z1 with the iteration count scaled to match epochs per view:
#     4000 * 253/132 = 7667. If Z2 still loses to Z0, view density genuinely
#     does not help here and the merge is dead. If Z2 wins, the merge helps but
#     costs proportional compute -- which matters for R6b, since it would then
#     need ~2x R5's iterations to be worth running at all.
if [ -f $P/splat_m05/cameras.json ] && ! done_already $P/splat_Z2_matched; then
  wait_gpu
  log "START Z2_matched  (merged, 7667 iters = epochs matched to Z0)"
  mkdir -p $P/splat_Z2_matched $RUNS/Z2_matched
  nohup $PY $P/gpu_telemetry.py --out "$RUNS/Z2_matched/gpu.jsonl" --hz 1 \
      --run Z2_matched > "$RUNS/Z2_matched/telemetry.log" 2>&1 &
  TPZ2=$!
  cd $P && $PY -u $P/splat_train.py --out $P/splat_Z2_matched --only 2 --dir splat_m05 \
    --split $P/splat_m05/split.json \
    --chunk 60 --overlap 15 --radius 30 --seed_voxel 0.022 --max_seed 4000000 \
    --iters 7667 --sh_degree 2 --depth_w 0.08 \
    --lr_means 5e-5 --pose_lr 2e-5 --pose_warmup 800 --pose_lr_run1 2e-4 \
    --support_dilate 15 --band 25 --jump_win 5 --disc 100.0 --disc_rel 0.06 \
    --max_scale 0.07 --init_opa 0.8 --thin 0.10 --knn 9 \
    --export_opa 0.05 --reset_every 0 --min_core 10 \
    --metrics_dir $RUNS/Z2_matched --run_id Z2_matched \
    --probe_every 250 --probe_n 8 \
    --metrics_every 10 --dist_every 500 --grad_every 250 \
    --ssim_masked 1 --rasterize_mode antialiased --max_aniso 50 \
    > $P/exp_Z2_matched.log 2>&1
  kill -TERM $TPZ2 2>/dev/null; sleep 2
  $PY $P/splat_eval.py --model splat_Z2_matched --tag Z2_matched \
      --out $RUNS/Z2_matched --dir splat_m05 --s0 120 --s1 180 --stride 3 \
      --rasterize_mode antialiased >> $P/exp_Z2_matched.log 2>&1
  $PY $P/splat_figs.py --run Z2_matched >> $P/exp_Z2_matched.log 2>&1
fi

# ---------------------------------------------------------------------------
# PHASE 5: adaptive densification -- the last never-varied lever with a
# mechanism that bears directly on photorealism
# ---------------------------------------------------------------------------
# Added 2026-12-10 08:45. grow_grad2d was HARDCODED at 8e-4 in the
# DefaultStrategy constructor and never exposed, so no arm has ever moved it.
# It is the threshold on image-plane gradient above which a gaussian is cloned
# -- i.e. it decides WHERE new capacity is spent, and it spends it exactly
# where the render disagrees with the photograph at high frequency.
#
# 8e-4 is not obviously wrong: gsplat's 2e-4 default is for absgrad=False, and
# with absgrad=True (which we use) gsplat recommends raising it. 8e-4 sits at
# the top of the recommended band. But "defensible default" is what we said
# about --depth_w 0.08, and P4 showed that one was mis-set.
#
# These run BEFORE X2 deliberately. X2 measures the saturation curve of the
# SHIPPED config; if a D arm changes that config, running X2 first would repeat
# the X1 mistake of measuring a model we no longer ship.
#
# VRAM is not the constraint: the shipped config peaks at 9.7 GiB of 32.
ablate_on_n3 D1_grow4e4    --grow_grad2d 4e-4
ablate_on_n3 D2_grow2e4    --grow_grad2d 2e-4

# P6. The depth curve STILL has not turned. 0.04 worse, 0.08 baseline, 0.16
#     better, 0.32 better again (vs 0.16: b1 t=+3.64, SSIM t=+4.96,
#     LPIPS t=-4.81). Gains are shrinking and needles are creeping up
#     (2.17 -> 2.35 -> 2.64%), so the turn should be near. 0.64 finds it.
ablate_on_n3 P6_depth64    --depth_w 0.64

# ---------------------------------------------------------------------------
# PHASE 6: pose refinement -- the other geometric lever, never ablated
# ---------------------------------------------------------------------------
# Added 2026-12-10 09:40, after s39. Splitting the evaluation by train/held-out
# showed fine-scale structure retains 5% of its training-view quality at 1-2 px
# and 22% at 2-4 px, while coarse structure retains 82%. That frequency profile
# is what sub-pixel GEOMETRIC error looks like, and the model demonstrably can
# represent 1-2 px detail (it beats a warped photograph 3x on training views).
# So the binding constraint is geometric accuracy, not capacity or resolution.
#
# Camera pose is half of that geometry and --pose_lr 2e-5 has never been
# ablated. s35 measured the cameras still moving when training stops (2.8 mm,
# 0.059 deg at 4k, roughly 0.8 px of apparent motion -- squarely in the band
# where retention has collapsed).
#
# V1 turns refinement OFF. This is the control the project has never had, and
#    it tests the failure mode the trainer's own comments warn about: cameras
#    absorbing model error instead of correcting calibration error. If V1 wins,
#    refinement is HURTING generalisation and R5 must not use it.
# V2 runs it 5x faster, testing the opposite -- that 4,000 iterations is simply
#    too few for 2e-5 to reach the optimum.
#
# These run BEFORE W1 and X2 so the stacking check and the saturation curve both
# measure whatever configuration actually ships.
ablate_on_n3 V1_poselr0    --pose_lr 0 --pose_lr_run1 0
ablate_on_n3 V2_poselr1e4  --pose_lr 1e-4

# Pick depth_w from the measured curve and write it into winner.args, so the
# stacking check, the saturation run and R5 all use the same decided value
# instead of whichever number was hardcoded when the script was written.
log "deciding depth_w from the P3/N3/P4/P5/P6 curve"
$PY $P/decide_depth.py 2>&1 || true

. $E/common.sh
load_winner_args

# W1. THE STACKING CHECK, run on exactly what ships. P1, P4/P5 and Q4 were each
#     measured against N3 ALONE; their combination was never measured. P1
#     trades SSIM/LPIPS down while the depth arms trade them up, so they may
#     partially cancel. This trains with $WARGS verbatim -- the same string R5
#     gets -- so it measures the config that actually ships rather than a
#     hand-copied approximation of it.
if ! done_already $P/splat_W1_stacked; then
  ablate W1_stacked $WARGS
fi

# ---------------------------------------------------------------------------
# PHASE 8: the dilation itself, never questioned
# ---------------------------------------------------------------------------
# Added 2026-12-10 13:52. s50 showed the campaign's whole value came from
# mechanisms that were switched off (+22.15%), not from parameter tuning
# (b1 +0.001, PSNR +0.18 for five sweeps). So the highest-value remaining
# search is for defaults nobody has questioned.
#
# gsplat dilates every projected gaussian's 2D covariance by `eps2d` pixels for
# numerical stability. A1 found that NOT COMPENSATING for that dilation cost
# 13.13% -- the single largest training-side win in the project. But the
# dilation AMOUNT has never been touched: eps2d = 0.3 px, gsplat's default, in
# every run this project has ever done.
#
# 0.3 px is a hard floor on how sharp any gaussian can render, and s38 puts us
# at 0.15x the warp ceiling in the 1-2 px band -- exactly where a 0.3 px floor
# would bind. The antialiased opacity compensation adapts to whatever value is
# used, so lowering it is self-consistent.
ablate_on_n3 E2_eps2d01    --eps2d 0.1
ablate_on_n3 E3_eps2d02    --eps2d 0.2

# X2 and R5 both need the winning flags. campaign_RUNNING.sh does NOT source
# common.sh (the ablate helpers are defined inline), so $WARGS/$RMODE/$E3D are
# unset here -- without this line X2 would train the BARE config and measure
# saturation for the one model we are not shipping, silently.
# X2. SATURATION ON THE CONFIG WE ACTUALLY SHIP.
#     Added 2026-12-10 08:35. X1 answered "is compute the limit?" with
#     --sh_degree 2 --depth_w 0.08 --export_opa 0.05 and NONE of masked D-SSIM,
#     antialiasing or the anisotropy clamp. That configuration is 22.78% worse
#     than what ships, so both the "STILL CLIMBING / +11.58% headroom" verdict
#     and the measured +13.14% from 15k->30k describe a model we abandoned.
#     A better-conditioned model can saturate EARLIER (less left to learn) or
#     LATER (it can now represent detail it previously could not); the sign is
#     not predictable, and R5's iteration count is a 23h-vs-46h decision that
#     currently rests on the obsolete curve. 3 hours to measure it properly.
if ! done_already $P/splat_X2_sat30k_win; then
  wait_gpu
  log "START X2_sat30k_win  (30,000 iters, saturation on the SHIPPED config)"
  mkdir -p $P/splat_X2_sat30k_win $RUNS/X2_sat30k_win
  nohup $PY $P/gpu_telemetry.py --out "$RUNS/X2_sat30k_win/gpu.jsonl" --hz 1 \
      --run X2_sat30k_win > "$RUNS/X2_sat30k_win/telemetry.log" 2>&1 &
  TPX2=$!
  cd $P && $PY -u $P/splat_train.py --out $P/splat_X2_sat30k_win --only 2 --dir splat2 \
    --split $P/splat2/split.json \
    --chunk 60 --overlap 15 --radius 30 --seed_voxel 0.022 --max_seed 4000000 \
    --iters 30000 --sh_degree 2 --depth_w 0.08 \
    --lr_means 5e-5 --pose_lr 2e-5 --pose_warmup 800 \
    --support_dilate 15 --band 25 --jump_win 5 --disc 100.0 --disc_rel 0.06 \
    --max_scale 0.07 --init_opa 0.8 --thin 0.10 --knn 9 \
    --export_opa 0.05 --reset_every 0 --min_core 10 --ckpt_every 2000 \
    --metrics_dir $RUNS/X2_sat30k_win --run_id X2_sat30k_win \
    --probe_every 500 --probe_n 8 \
    --metrics_every 10 --dist_every 500 --grad_every 250 \
    $WARGS \
    > $P/exp_X2_sat30k_win.log 2>&1
  kill -TERM $TPX2 2>/dev/null; sleep 2
  $PY $P/splat_eval.py --model splat_X2_sat30k_win --tag X2_sat30k_win \
      --out $RUNS/X2_sat30k_win --s0 120 --s1 180 --stride 3 \
      --rasterize_mode "$RMODE" --eval3d "$E3D" >> $P/exp_X2_sat30k_win.log 2>&1
  $PY $P/splat_figs.py --run X2_sat30k_win >> $P/exp_X2_sat30k_win.log 2>&1
  verify_arm X2_sat30k_win $P/splat_X2_sat30k_win
fi

# R5's --iters comes from X2's measured curve. Decided automatically so the
# queue never stalls waiting for a human; the rationale lands in campaign.log.
log "deciding R5 iteration count from X2 saturation curve"
$PY $P/decide_r5_iters.py X2_sat30k_win 2>&1 || true


if ! done_full R5_full15k; then wait_gpu; log "START R5_full15k"; bash $E/R5_full15k.sh; fi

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
if ! done_full R6a_controlled; then wait_gpu; log "START R6a"; bash $E/R6a_merged_controlled.sh; fi
# 4. backfill the early ablations so every run has the SAME figure set
# R1 is the only backfill that is a FULL 19-chunk map (it reproduces the config
# behind splat_fly.mp4 at 5,000 iterations); R2/R3/R4 are chunk-2 ablations. The
# model-dir guard would have skipped R1 after its first chunk, so all four use
# the run_end guard, which is correct for either shape.
for s in R1_baseline R4_artifact R2_capacity R3_iterations; do
  if ! done_full "$s"; then wait_gpu; log "START $s (backfill)"; bash $E/$s.sh; fi
done
if ! done_full R6b_maxq; then wait_gpu; log "START R6b"; bash $E/R6b_merged_maxq.sh; fi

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
# the ablation-effect figures (paired effects, spectra, ceiling, depth curve)
# regenerate from whatever arms exist, so this picks up the final data
$PY $P/ablation_figs.py >> $P/figs_all.log 2>&1 || true
$PY $P/verdict.py > $RUNS/_verdict_final.txt 2>&1 || true
log "CAMPAIGN COMPLETE"
