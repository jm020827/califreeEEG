#!/usr/bin/env bash
# One bounded foreground job, suitable for tmux. No GPU is selected by default.
set -eu
cd "$(dirname "$0")/.."
source scripts/env_server.sh >/dev/null
set -o pipefail
export CFEG_V7_ROOT="${CFEG_V7_ROOT:-$CFEG_EXPERIMENT_ROOT/20261215/embodiment_v7}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export WANDB_MODE=online WANDB_SILENT=true WANDB_DISABLE_CODE=true
export CUDA_VISIBLE_DEVICES="${V7_GPU_UUID:-}"
export PYTHONUNBUFFERED=1
job="$1"
shift
[[ "$job" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
mkdir -p "$CFEG_V7_ROOT/logs"
logfile="$CFEG_V7_ROOT/logs/$job"
exec >> "$logfile.log" 2>&1
trap 'rc=$?; echo "$rc" > "$logfile.exit"' EXIT
date -Is
timeout --signal=TERM --kill-after=45s "${V7_LIMIT:-6h}" nice -n 7 .venv/bin/python "$@"
date -Is
