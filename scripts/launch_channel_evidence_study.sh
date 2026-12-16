#!/usr/bin/env bash
# Launch from a detached tmux session; do not run multiple GPUs for this study.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/env_server.sh
gpu_index="${1:-1}"
study_root="${CFEG_EXPERIMENT_ROOT}/20261003/channel_evidence_v2"
mkdir -p "$study_root" "$CFEG_TMP_ROOT"
gpu_uuid="$(nvidia-smi -i "$gpu_index" --query-gpu=uuid --format=csv,noheader)"
# Cooperative lock for this project's launchers, not a cluster-wide reservation.
exec 8>"${CFEG_TMP_ROOT}/${gpu_uuid}.lock"
flock -n 8 || { echo 'GPU already held by another cooperating study'; exit 1; }
exec 9>"$study_root/queue.lock"
flock -n 9 || { echo 'Study already running'; exit 1; }
if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | rg -F -q "$gpu_uuid"; then
    echo "GPU $gpu_index has an existing compute process; refusing to share it"
    exit 1
fi
gpu_memory="$(nvidia-smi -i "$gpu_index" --query-gpu=memory.used --format=csv,noheader,nounits)"
gpu_util="$(nvidia-smi -i "$gpu_index" --query-gpu=utilization.gpu --format=csv,noheader,nounits)"
if (( gpu_memory > 512 || gpu_util > 5 )); then
    echo "GPU $gpu_index is not idle; refusing to start"
    exit 1
fi
export CUDA_VISIBLE_DEVICES="$gpu_uuid"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export WANDB_MODE=online
exec > >(tee -a "$study_root/queue.log") 2>&1
trap 'code=$?; printf "exit_code=%s\nfinished_at=%s\n" "$code" "$(TZ=Asia/Seoul date --iso-8601=seconds)" > "$study_root/queue_status.txt"' EXIT
printf 'started_at=%s\nphysical_gpu=%s\ngpu_uuid=%s\n' \
    "$(TZ=Asia/Seoul date --iso-8601=seconds)" "$gpu_index" "$gpu_uuid" > "$study_root/queue_status.txt"
printf 'Starting channel evidence study on physical GPU %s (%s)\n' "$gpu_index" "$gpu_uuid"
# Safety cap; the suite normally finishes well before this. Exit 124 is not success.
timeout --signal=TERM --kill-after=90s 6h .venv/bin/python scripts/run_channel_evidence_study.py \
    --root "$study_root" \
    --source-cache "${CFEG_EXPERIMENT_ROOT}/20260906/decoder_diagnostics_v1/cache" \
    --seeds 42 123 456 --protocols wang_to_beta pooled --epochs 60 --patience 12
