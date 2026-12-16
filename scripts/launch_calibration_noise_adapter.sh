#!/usr/bin/env bash
# One-GPU pretrained REVE plus channel-evidence adapter, detached by tmux holder.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/env_server.sh >/dev/null
: "${CUDA_VISIBLE_DEVICES:?Use the explicit GPU6 preparation handoff}"
expected_gpu="$(nvidia-smi -i 6 --query-gpu=uuid --format=csv,noheader)"
[[ "$CUDA_VISIBLE_DEVICES" == "$expected_gpu" ]] || { echo 'This queue is restricted to GPU 6'; exit 2; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=online
study_root="$CFEG_EXPERIMENT_ROOT/20261013/calibration_noise_adapter_v1"
mkdir -p "$study_root"
exec 9>"$study_root/queue.lock"
flock -n 9 || { echo 'Study already running'; exit 1; }
trap 'code=$?; printf "exit_code=%s\nfinished_at=%s\n" "$code" "$(date -Is)" > "$study_root/queue_status.txt"' EXIT
printf 'started_at=%s\ngpu_uuid=%s\n' "$(date -Is)" "$CUDA_VISIBLE_DEVICES" > "$study_root/queue_status.txt"
timeout --signal=TERM --kill-after=90s 6h .venv/bin/python -u scripts/prepare_calibration_noise_cache.py \
    --root "$study_root" \
    --source-cache "$CFEG_EXPERIMENT_ROOT/20260906/decoder_diagnostics_v1/cache" \
    --clean-cache "$CFEG_EXPERIMENT_ROOT/20261003/channel_evidence_v2/cache"
timeout --signal=TERM --kill-after=90s 4h .venv/bin/python -u scripts/run_calibration_noise_adapter.py \
    --root "$study_root" --seeds 42 123 456 --protocols pooled wang_to_beta --epochs 60 --patience 12
