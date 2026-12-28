#!/bin/sh
# Replay with the joint and accepted patches, CT crop folder, and output directory.
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
src=$(dirname "$0")
python "$src/fibre.py" "$1" "$2" "$3" "$4"
python "$src/validate.py" "$3" "$4"
python "$src/hotspots.py" "$1" "$2" "$4"
python "$src/sites.py" "$1" "$2" "$3" "$4"
