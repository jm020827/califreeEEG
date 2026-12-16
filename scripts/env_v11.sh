#!/usr/bin/env bash
# Source in Bash. Keep the host's existing HF and W&B login locations.
_cfeg_v11_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$_cfeg_v11_repo/.venv-v11/bin/activate" || return 1
export CFEG_V11_HOME="${CFEG_V11_HOME:-$_cfeg_v11_repo/artifacts}"
export CFEG_V11_MODELS="$CFEG_V11_HOME/califreeEEG_v11_20261215/models"
export CFEG_EXPERIMENT_ROOT="$CFEG_V11_HOME/experiments"
export CFEG_V7_ROOT="$CFEG_EXPERIMENT_ROOT/20261215/embodiment_v7/line"
unset _cfeg_v11_repo
