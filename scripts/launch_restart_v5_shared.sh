#!/usr/bin/env bash
# Explicit user authorization permits sharing GPU5; keep the experiment foreground.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/env_server.sh >/dev/null
[[ "${CUDA_VISIBLE_DEVICES:-}" == GPU-a818abb2-72c6-c028-c1c5-d827821348c0 ]] || exit 2
root=/mnt/ssd3/jm020827/califreeEEG/experiments/20261208/restart_v5
cache=/home/jm020827/califreeEEG-data/experiments/20261027/calibration_transfer_v4/ssvep/cache
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=online
export WANDB_DIR="$root/wandb" TMPDIR="$root/tmp" CFEG_WANDB_GROUP=20261208_restart_v5
export CFEG_NEW_STORAGE_ROOT="$root" CFEG_NEW_STORAGE_MAX_GB=8 CFEG_NEW_STORAGE_MIN_FREE_GB=80
mkdir -p "$WANDB_DIR" "$TMPDIR"
exec 9>"$root/study.lock"
flock -n 9 || { echo 'This EEG queue is already running'; exit 2; }
.venv/bin/python -u scripts/run_restart_shared.py --memory-gb 12 -- scripts/prepare_restart_v5.py \
  --root "$root" --cache "$cache" --source-cache "$CFEG_EXPERIMENT_ROOT/20260906/decoder_diagnostics_v1/cache"
.venv/bin/python -u scripts/run_restart_shared.py --memory-gb 12 -- scripts/run_restart_v5.py \
  --root "$root" --cache "$cache"
