#!/bin/bash
# Re-run both audits, with crossing identities matched by the original pixel grids.
set -eu
src=$(dirname "$0")
replay=$1
inputs=$2
extra=$3
axis=$4
work=$5
python "$src/join.py" "$replay" "$extra" "$work"
mkdir "$work/verify"
for scope in core outer; do
    original=()
    baseline=()
    if [ "$scope" = core ]; then
        refs="$replay/jointout"
        vol="$inputs"
        original=(--patch "$replay/out")
        baseline=(--base-patch "$replay/out")
    else
        refs="$extra/jointout"
        vol="$extra"
    fi
    dir=$work/verify/$scope
    mkdir "$dir"
    python "$src/audit_crossings.py" --volumes "$vol" --axis "$axis" --refs "$refs" "${original[@]}" --output "$dir/before"
    python "$src/audit_crossings.py" --volumes "$vol" --axis "$axis" --refs "$refs" "${original[@]}" --patch "$work/aligned/$scope" --output "$dir/after"
    python "$src/self_crossings.py" --refs "$refs" "${baseline[@]}" --patch "$work/aligned/$scope" --output "$dir/self"
    if [ "$scope" = core ]; then
        python "$src/extra/clearance.py" "$refs" "$work/aligned/$scope" "$dir/clearance.json" --baseline "$replay/out"
    else
        python "$src/extra/clearance.py" "$refs" "$work/aligned/$scope" "$dir/clearance.json"
    fi
done
for stage in before after; do
    python "$src/extra/extent.py" "$work/verify/core/$stage.npz" "$work/verify/outer/$stage.npz" "$work/verify/$stage.json"
done
