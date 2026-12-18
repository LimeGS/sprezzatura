#!/bin/bash
set -eu
bin=$(realpath "$1")
build=$(realpath "$2")
work=$(mktemp -d "$bin/bench-workflow-XXXXXX")
trap 'rm -rf "$work"' EXIT
export TMPDIR="$work" CUDA_VISIBLE_DEVICES='' SPREZZATURA_NVML='' WF_FIELD_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

"$build/engine/tests/workflow_winding_import_test" --reduced-fixture "$work/observations"
"$bin/fields" --build "$build" --source "$work/observations/source.json" --chunk 16 --repeats 2 >"$work/fields.json"
jq -e '.rtol as $tol | (.workflow.runs_s | length) == 2 and
    (.grid_only | keys) == ["coarse_subsample","cpu_schwarz","fine"] and
    all(.grid_only[]; (.runs_s | length) == 2 and .median_s == (.runs_s | add / 2) and
        (.cpu_relative_residual | type == "number" and . >= 0 and . <= $tol))' "$work/fields.json"

for role in reference candidate; do
    "$bin/tiles_e2" "$build/sprezzatura-native" "$work/$role" --audit "$role"
    jq -e --arg role "$role" '.role == $role and
        (.identity.generations | length) == .identity.sweeps + 1' "$work/$role/restart.json"
done
