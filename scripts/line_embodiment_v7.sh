#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env_server.sh >/dev/null
export CFEG_V7_ROOT="${CFEG_V7_ROOT:-$CFEG_EXPERIMENT_ROOT/20261215/embodiment_v7}/line"
if [[ ! -e "$CFEG_V7_ROOT/prepared/ready.json" ]]; then
    bash scripts/launch_embodiment_v7.sh prepare scripts/prepare_embodiment_v7.py
fi
bash scripts/launch_embodiment_v7.sh classic scripts/run_embodiment_baselines.py
bash scripts/launch_embodiment_v7.sh tokens scripts/embodiment_tokens.py
