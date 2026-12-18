#!/bin/bash
set -eu
bin=$(realpath "$1")
build=$(realpath "$2")
work=$(mktemp -d "$bin/bench-workflow-XXXXXX")
trap 'rm -rf "$work"' EXIT
export TMPDIR="$work" CUDA_VISIBLE_DEVICES='' SPREZZATURA_NVML='' WF_FIELD_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

PATH="$work" "$bin/bench" --exe "$build/sprezzatura" --output "$work/stage" --stages coarse \
    --coarse-device cpu --device cpu --coarse-dtype float64 --coarse-nodes 12 --coarse-iterations 5 --keep
jq -e '.stages.coarse | .iterations == 5 and .node_iterations_per_second > 0' "$work/stage/bench.json"
jq '.solver.mode="session" | del(.solver.rtol)' "$work/stage/coarse/recipe.json" >"$work/stage/coarse/session.json"
PATH="$work" "$bin/bench" --mode real --exe "$build/sprezzatura" --output "$work/session" --stages coarse \
    --coarse-recipe "$work/stage/coarse/session.json" --coarse-iterations 2 --device cpu --coarse-device cpu
jq -e '.stages.coarse | .iterations == 2 and .note == "iteration budget exhausted"' "$work/session/bench.json"

"$build/engine/tests/workflow_winding_import_test" --reduced-fixture "$work/observations"
"$bin/fields" --build "$build" --source "$work/observations/source.json" --chunk 16 --repeats 2 >"$work/fields.json"
jq -e '.rtol as $tol | (.workflow.runs_s | length) == 2 and
    (.grid_only | keys) == ["coarse_subsample","cpu_schwarz","fine"] and
    all(.grid_only[]; (.runs_s | length) == 2 and .median_s == (.runs_s | add / 2) and
        (.cpu_relative_residual | type == "number" and . >= 0 and . <= $tol))' "$work/fields.json"

mkdir "$work/fault"
ln -s "$build/sprezzatura" "$work/fault/sprezzatura"
ln -s "$bin/bench_fault.so" "$work/fault/libwf_solver.so"
for fault in partial residual; do
    if BENCH_SOLVER="$build/libwf_solver.so" BENCH_FAULT="$fault" "$bin/fields" \
        --build "$work/fault" --source "$work/observations/source.json" --repeats 2 \
        >"$work/$fault.json" 2>"$work/$fault.err"; then
        echo "accepted $fault field" >&2
        exit 1
    fi
    test ! -s "$work/$fault.json"
    if [ "$fault" = partial ]; then
        grep -F 'invalid field or anchor' "$work/$fault.err"
    else
        grep -F 'field did not converge' "$work/$fault.err"
    fi
done

for role in reference candidate; do
    "$bin/tiles_e2" "$build/sprezzatura-native" "$work/$role" --audit "$role"
    jq -e --arg role "$role" '.role == $role and
        (.identity.generations | length) == .identity.sweeps + 1' "$work/$role/restart.json"
done
jq -e '.status == "COMPLETE" and .result.anchors == ["coarse","coarse"]' "$work/candidate/merge.stdout"
