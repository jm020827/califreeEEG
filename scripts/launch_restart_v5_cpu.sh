#!/usr/bin/env bash
# Actual matched B0/B1 training while the requested GPU is unavailable.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/env_server.sh >/dev/null
root=/mnt/ssd3/jm020827/califreeEEG/experiments/20261208/restart_v5
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=online
export WANDB_DIR="$root/wandb" TMPDIR="$root/tmp" CFEG_WANDB_GROUP=20261208_restart_v5
export CFEG_NEW_STORAGE_ROOT="$root" CFEG_NEW_STORAGE_MAX_GB=8 CFEG_NEW_STORAGE_MIN_FREE_GB=80
mkdir -p "$WANDB_DIR" "$TMPDIR"
exec timeout --signal=TERM --kill-after=30s 90m .venv/bin/python -u scripts/run_restart_v5.py \
  --root "$root" --cache /home/jm020827/califreeEEG-data/experiments/20261027/calibration_transfer_v4/ssvep/cache \
  --device cpu --train-only --seeds 42 --methods B0_raw_supervised B1_raw_episodic
