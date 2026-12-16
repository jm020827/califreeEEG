#!/usr/bin/env bash
# Run in the installed reservation skill's tmux supervisor, in the foreground.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/env_server.sh >/dev/null
gpu_uuid="$(nvidia-smi -i 6 --query-gpu=uuid --format=csv,noheader)"
[[ "${CUDA_VISIBLE_DEVICES:-}" == "$gpu_uuid" ]] || { echo 'Only the explicitly held GPU 6 is allowed'; exit 2; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 WANDB_MODE=online
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
root="${CFEG_MULTI_STUDY_ROOT:-$CFEG_EXPERIMENT_ROOT/20261013/multidataset_calibration_v2}"
additional="$EEG_DATA_ROOT/ssvep_transfer"
[[ -f "$additional/collection_complete.json" ]] || { echo 'Additional dataset preparation is incomplete'; exit 1; }
mkdir -p "$root"
exec 9>"$root/queue.lock"
flock -n 9 || { echo 'This experiment queue already runs'; exit 1; }
trap 'code=$?; printf "exit_code=%s\nfinished_at=%s\n" "$code" "$(date -Is)" > "$root/queue_status.txt"' EXIT
printf 'started_at=%s\ngpu_uuid=%s\n' "$(date -Is)" "$gpu_uuid" > "$root/queue_status.txt"
.venv/bin/python -u scripts/prepare_multidataset_features.py --root "$root" \
    --source-cache "$CFEG_EXPERIMENT_ROOT/20260906/decoder_diagnostics_v1/cache" \
    --additional "$additional" --new-datasets nakanishi2015 lee2019_ssvep
.venv/bin/python -u scripts/run_multidataset_calibration.py --root "$root" \
    --seeds 42 123 456 --epochs 60 --patience 12
.venv/bin/python scripts/summarize_multidataset_calibration.py --root "$root"
