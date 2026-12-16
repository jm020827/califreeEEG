#!/usr/bin/env bash
# Foreground stages supervised by the bounded tmux GPU reservation helper.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/env_server.sh >/dev/null
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=online
export CFEG_NEW_STORAGE_ROOT=/home/jm020827/califreeEEG-data
export CFEG_NEW_STORAGE_MAX_GB=200 CFEG_NEW_STORAGE_MIN_FREE_GB=100
root="$CFEG_NEW_STORAGE_ROOT/experiments/20261027/calibration_transfer_v4"
additional="$CFEG_NEW_STORAGE_ROOT/data_20261027"
export WANDB_DIR="$root/wandb" TMPDIR="$root/tmp"
export CFEG_WANDB_GROUP=20261027_calibration_transfer_v4
mkdir -p "$WANDB_DIR" "$TMPDIR"
[[ "${CUDA_VISIBLE_DEVICES:-}" == GPU-a52b67f1-cc3d-eab5-b73b-503ca09d35f5 ]] || { echo 'Only assigned physical GPU2 is permitted'; exit 2; }
exec 9>"$root/study.lock"
flock -n 9 || { echo 'This queue is already active'; exit 2; }
trap 'exit_code=$?; .venv/bin/python scripts/summarize_calibration_v4.py --root "$root" --exit-code "$exit_code" || true' EXIT
[[ -f "$additional/processed/lee2019_ssvep/complete.json" ]] || { echo 'Full Lee preparation missing'; exit 2; }
.venv/bin/python -u scripts/prepare_transfer_v4_features.py --root "$root/ssvep" \
    --source-cache "$CFEG_EXPERIMENT_ROOT/20260906/decoder_diagnostics_v1/cache" \
    --additional "$additional" --batch-size 64
.venv/bin/python -u scripts/run_calibration_transfer_v4.py --root "$root/ssvep"
.venv/bin/python scripts/summarize_calibration_v4.py --root "$root" --exit-code 0
.venv/bin/python -u scripts/run_reve_task_adaptation.py --root "$root/tasks" \
    --corpus "$EEG_DATA_ROOT/spera_corpus" \
    --bnci "$CFEG_NEW_STORAGE_ROOT/data_20261021/processed/bnci2014_001"
