#!/bin/sh
# R is E26 R2, S holds stitch-AB*.npz and stitch-AB*.json. E27 holds topology.py.
set -eu
: "${R:?}" "${S:?}" "${E27:?}" "${1:?supply a new output directory}"
mkdir "$1"
cp "$(dirname "$0")"/*.py "$1"/
cd "$1"
export PYTHONPATH="$R/code:$E27" TMPDIR="$PWD" RUFF_CACHE_DIR="$PWD/ruffcache"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python assembled27.py
python separate27.py
python audit.py
python sensitivity.py
python audit.py --sensitivity
python pixels.py
python -m pytest -q -p no:cacheprovider test_separate27.py
ruff check *.py
ruff format --check *.py
