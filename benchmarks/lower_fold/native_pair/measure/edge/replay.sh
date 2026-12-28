#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
if [[ $# != 2 ]]; then
    echo "Usage: bash replay.sh native25-directory smokeactual-cache" >&2
    exit 1
fi
root=$(realpath "$1")
cache=$(realpath "$2")
cd "$(dirname "$0")"
python stage.py "$root" "$cache"
cd full
g++ -O3 -fPIC -shared -std=c++20 recto_rays.cpp -o rays.so
for block in D 100;do
  for k in 90 91;do
     python full.py "$root" "$block" "$k"
     python three.py "$root" "$block" "$k"
  done
done
