#!/usr/bin/env bash
# Consume a validated E23 replay and the corresponding native frame.
set -euo pipefail
if [[ $# != 4 ]]; then
    echo "Usage: bash replay.sh E22_INPUTS AXIS E23_WORK NEW_DIRECTORY" >&2
    exit 2
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
src=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$src:$src/../connectivity:$src/.."
for stage in experiment24 controls24 audit24; do
    python "$src/$stage.py" "$@"
done
for stage in extra24 view24 viewer24; do
    python "$src/$stage.py" "$1" "$2" "$4"
done
