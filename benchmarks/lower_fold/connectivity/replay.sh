#!/usr/bin/env bash
# Offline experiment, except for the additional pinned CT and field crop.
set -euo pipefail
if [[ $# != 5 ]]; then
    echo "Usage: bash replay.sh E22_REPLAY E22_INPUTS E22_BASE AXIS NEW_WORK" >&2
    exit 2
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
src=$(cd "$(dirname "$0")" && pwd)
replay=$1
inputs=$2
base=$3
axis=$4
work=$5
extra=$work/additional
mkdir "$work"
python "$src/extra/extend.py" "$src/.." "$inputs" "$extra"
python "$src/extra/anchors.py" "$src/.." "$base" "$replay/out" "$extra"
python "$src/audit_crossings.py" --refs "$replay/jointout" --volumes "$inputs" --axis "$axis" --output "$work/raw"
python "$src/audit_crossings.py" --refs "$replay/jointout" --volumes "$inputs" --axis "$axis" --patch "$replay/out" --output "$work/e22"
python "$src/crossing_profiles.py" --volumes "$inputs" --axis "$axis" --pairs "$work/e22.npz" --result "$work/paired_profiles.json"
sh "$src/trace/run.sh" "$replay/jointout" "$replay/out" "$inputs" "$work/baseline"
python "$src/bridges.py" "$inputs" "$replay" "$work/bridges.json"
python "$src/solve.py" "$inputs" "$replay" "$axis" "$work/contact" --site contact
python "$src/solve.py" "$extra" "$extra" "$axis" "$work/edge" --site edge
for pad in 4 12 24; do
    python "$src/solve.py" "$inputs" "$replay" "$axis" "$work/residual$pad" --site residual --pad "$pad"
    test -s "$work/residual$pad/rejected.json"
done
python "$src/paired.py" "$inputs" "$replay" "$axis" "$work/e22.npz" "$work/pair3" --left 11 27 .15 3 --right 15 18 .15 3
python "$src/separate.py" "$replay/jointout" "$work/core" --original "$replay/out" --patches "$work/contact" --patches "$work/pair3"
python "$src/separate.py" "$extra/jointout" "$work/outer" --patches "$work/edge"
bash "$src/check.sh" "$replay" "$inputs" "$extra" "$axis" "$work"
python "$src/unioncheck.py" "$work" "$replay" "$inputs"
python "$src/confirm.py" "$work" "$inputs" "$axis"
sh "$src/trace/run.sh" "$replay/jointout" "$work/screen" "$inputs" "$work/screen/trace"
python "$src/assemble.py" "$work" "$replay" "$base" "$inputs" "$extra"
python "$src/relax_uv.py" "$work/delivery"
python "$src/paths.py" "$work" "$inputs" "$extra" "$work/baseline"
python "$src/witness.py" "$work" "$inputs" "$extra"
python "$src/surface.py" "$work"
python "$src/stability.py" "$work" "$inputs" "$extra"
python "$src/traces_plot.py" "$work" "$inputs" "$extra"
python "$src/sections.py" "$work" "$inputs" "$extra"
python "$src/flattened.py" "$work"
python "$src/verify_artifact.py" "$work"
