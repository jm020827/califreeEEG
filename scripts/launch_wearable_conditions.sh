#!/usr/bin/env bash
# A separate original-plan study; follows V5 sequentially on the same shared GPU5.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/env_server.sh >/dev/null
root=/mnt/ssd3/jm020827/califreeEEG/experiments/20261208/wearable_conditions_v1
raw=/mnt/ssd3/jm020827/califreeEEG/eeg_data/raw/wearable_zhu2021
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export WANDB_DIR="$root/wandb" TMPDIR="$root/tmp" WANDB_MODE=online
export CFEG_NEW_STORAGE_ROOT="$root" CFEG_NEW_STORAGE_MAX_GB=6 CFEG_NEW_STORAGE_MIN_FREE_GB=80
mkdir -p "$WANDB_DIR" "$TMPDIR"
exec 9>"$root/study.lock"
flock -n 9 || { echo 'This wearable queue is already active'; exit 2; }
.venv/bin/python -u scripts/wearable_condition_study.py --root "$root" --raw "$raw" --prepare-only
.venv/bin/python - <<'PY'
from pathlib import Path
import json,time
root=Path('/mnt/ssd3/jm020827/califreeEEG/experiments/20261208/restart_v5')
until=time.monotonic()+3*3600
while time.monotonic()<until:
    p=root/'execution_shared/status.json'
    state=json.loads(p.read_text()) if p.exists() else {}
    if state.get('state')=='completed':
        if not (root/'finished.json').exists():raise RuntimeError('V5 did not complete its planned comparisons')
        break
    if state.get('state') in ['failed','cancelled']:raise RuntimeError('Earlier comparison failed; do not silently continue')
    time.sleep(10)
else:raise RuntimeError('Preceding-study wait expired')
PY
.venv/bin/python -u scripts/run_restart_shared.py --memory-gb 12 -- scripts/wearable_condition_study.py \
  --root "$root" --raw "$raw"
