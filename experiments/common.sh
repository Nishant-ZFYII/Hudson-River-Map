#!/bin/bash
# Shared harness for every Hudson splat experiment.
#
# Every run follows the same five steps so that all six runs are directly
# comparable and so that nothing is measured by hand:
#     1  start the GPU telemetry daemon   (device-wide power/util/mem/temp @ 1 Hz)
#     2  train, with crash-safe JSONL metrics written from inside the loop
#     3  stop telemetry
#     4  post-hoc evaluation against the photographs (PSNR/SSIM/LPIPS/coherence)
#     5  render video + generate figures
#
# Telemetry is device-wide: GPU power and utilisation CANNOT be attributed per
# process. Runs that are meant to be compared on cost must therefore run ALONE.
# Set SHARED=1 to acknowledge that a run shares the GPU, which stamps the
# manifest so the energy figures can be marked unreliable rather than silently
# wrong.
set -u
P=/home/asas_labs/hudson/present
RUNS=/home/asas_labs/hudson/runs
PY=$P/splatenv/bin/python
SHARED=${SHARED:-0}

start_telemetry() {   # $1 = run id
  mkdir -p "$RUNS/$1"
  nohup $PY $P/gpu_telemetry.py --out "$RUNS/$1/gpu.jsonl" --hz 1 --run "$1" \
      > "$RUNS/$1/telemetry.log" 2>&1 &
  echo $! > "$RUNS/$1/telemetry.pid"
  echo "  telemetry pid $(cat "$RUNS/$1/telemetry.pid") -> $RUNS/$1/gpu.jsonl"
}

stop_telemetry() {    # $1 = run id
  local f="$RUNS/$1/telemetry.pid"
  [ -f "$f" ] || return 0
  kill -TERM "$(cat "$f")" 2>/dev/null
  sleep 2
  rm -f "$f"
  echo "  telemetry stopped"
}

# ---- winning configuration ---------------------------------------------------
# Sets WARGS (extra trainer args) and, crucially, RMODE/E3D so that POST-
# PROCESSING renders in the SAME mode the model was trained in. A model's
# opacities are fitted to whatever 2D dilation compensation was in force:
# evaluating an antialiased-trained model in classic mode understates it, and
# rendering the VIDEO in the wrong mode would throw away the sharpness the run
# was configured to gain. _post.sh reads RMODE/E3D from the environment and
# defaults to classic, so R1-R4 (which never call this) are unaffected.
load_winner_args(){
  WARGS=""; RMODE=classic; E3D=0
  local f="$(dirname "${BASH_SOURCE[0]}")/winner.args"
  [ -f "$f" ] || { echo "  winner.args absent -- pre-campaign config"; return 0; }
  WARGS=$(grep -v '^#' "$f" | grep -v '^[[:space:]]*$' | tr '\n' ' ')
  set -- $WARGS
  while [ $# -gt 0 ]; do
    case "$1" in
      --rasterize_mode) RMODE="$2"; shift 2 ;;
      --eval3d)         E3D="$2";   shift 2 ;;
      *)                shift ;;
    esac
  done
  export RMODE E3D
  echo "  winner args: $WARGS"
  echo "  post-processing mode: rasterize=$RMODE eval3d=$E3D"
}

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

guard_exclusive() {   # refuse to start a cost-measured run while another trains
  if [ "$SHARED" = "1" ]; then
    echo "  WARNING: SHARED=1, GPU power/util figures for this run are NOT valid"
    return 0
  fi
  if trainer_running; then
    echo "REFUSING TO START: another trainer is on the GPU."
    echo "Device-wide power and utilisation cannot be attributed per process, so"
    echo "sharing would corrupt the cost measurements this run exists to produce."
    echo "Wait for it, or re-run with SHARED=1 to proceed and mark the data unreliable."
    exit 3
  fi
}

banner() { echo; echo "=============== $* ==============="; date '+%F %T'; }
