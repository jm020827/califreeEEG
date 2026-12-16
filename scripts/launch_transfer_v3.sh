#!/usr/bin/env bash
# Foreground job for the installed bounded tmux GPU supervisor.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/env_server.sh >/dev/null
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1 WANDB_MODE=online TOKENIZERS_PARALLELISM=false
storage=/home/jm020827/califreeEEG-data
export CFEG_NEW_STORAGE_ROOT="$storage" CFEG_NEW_STORAGE_MAX_GB=200 CFEG_NEW_STORAGE_MIN_FREE_GB=100
root="$storage/experiments/20261021/transfer_v3"
additional="$storage/data_20261021"
old_additional="$EEG_DATA_ROOT/ssvep_transfer"
source_cache="$CFEG_EXPERIMENT_ROOT/20260906/decoder_diagnostics_v1/cache"
export WANDB_DIR="$root/wandb" TMPDIR="$root/tmp"
mkdir -p "$WANDB_DIR" "$TMPDIR"
gpu_uuid="$(nvidia-smi -i 6 --query-gpu=uuid --format=csv,noheader)"
[[ "${CUDA_VISIBLE_DEVICES:-}" == "$gpu_uuid" ]] || { echo 'Only GPU6 is permitted'; exit 2; }
exec 9>"$root/study.lock"
flock -n 9 || { echo 'Queue already active'; exit 1; }
deadline=$(( $(date +%s) + 10800 ))
until [[ -f "$additional/processed/dong2023/complete.json" && -f "$additional/processed/kalunga2016/complete.json" ]]; do
    if (( $(date +%s) >= deadline )); then echo 'New-data preparation timeout; no training claimed'; exit 124; fi
    sleep 20
done

run_stage() {
    local stage="$1"
    local input_root="$2"
    export CFEG_WANDB_GROUP="20261021_transfer_v3_${stage}"
    .venv/bin/python -u scripts/prepare_multidataset_features.py --root "$root/$stage" \
        --source-cache "$source_cache" --additional "$input_root" \
        --keep-full-reve --batch-size 128 --new-datasets nakanishi2015 lee2019_ssvep dong2023 kalunga2016
    .venv/bin/python -u scripts/run_frequency_transfer.py --root "$root/$stage" \
        --seeds 42 123 456 --epochs 40 --patience 10 --steps-per-epoch 32 --batch-size 128
    .venv/bin/python scripts/summarize_frequency_transfer.py --root "$root/$stage"
}

pilot_sources="$root/pilot_sources/processed"
mkdir -p "$pilot_sources"
for name in nakanishi2015 lee2019_ssvep; do
    [[ -e "$pilot_sources/$name" ]] || ln -s "$old_additional/processed/$name" "$pilot_sources/$name"
done
for name in dong2023 kalunga2016; do
    [[ -e "$pilot_sources/$name" ]] || ln -s "$additional/processed/$name" "$pilot_sources/$name"
done
run_stage pilot "$root/pilot_sources"
# Larger Lee download continues independently; do not silently call the subset full.
deadline=$(( $(date +%s) + 14400 ))
until [[ -f "$additional/processed/lee2019_ssvep/complete.json" ]]; do
    if [[ -f "$additional/lee2019_ssvep_failure.json" ]] || (( $(date +%s) >= deadline )); then
        echo 'Expanded stage not started: full Lee download incomplete'
        exit 1
    fi
    sleep 30
done
# This waiting CPU supervisor is not an exclusive scheduler reservation.
# Refuse to interfere if another CUDA user acquired GPU6 during the wait.
foreign="$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | awk -F, -v gpu="$gpu_uuid" '$1==gpu {print $2}')"
[[ -z "$foreign" ]] || { echo 'GPU6 became busy; expanded stage deferred'; exit 3; }
# Nakanishi is immutable and already complete; reuse without copying raw EEG.
mkdir -p "$additional/processed"
if [[ ! -e "$additional/processed/nakanishi2015" ]]; then
    ln -s "$old_additional/processed/nakanishi2015" "$additional/processed/nakanishi2015"
fi
run_stage expanded "$additional"
