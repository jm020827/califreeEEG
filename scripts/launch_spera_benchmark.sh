#!/usr/bin/env bash
# Compatibility handoff from the GPU6 holder. Scratch and pretraining cancelled.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ "${1:-reve}" != reve ]]; then
    echo 'SPERA scratch/pretraining and GPU7 queue were cancelled by the user.'
    exit 2
fi
exec bash scripts/launch_calibration_noise_adapter.sh
