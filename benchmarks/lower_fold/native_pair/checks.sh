#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sh build.sh
python test_pair.py
python test_stream.py
python test_budget.py
(cd measure/grid; python -m unittest test_measure_grid)
if [ "$#" -gt 0 ]; then
    python test_runner.py --cli "$1"
fi
