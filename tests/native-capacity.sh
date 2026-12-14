#!/usr/bin/env bash
# Linux release builds only. Requires 340 MiB of free temporary space.
set -euo pipefail
build=$(realpath "$1")
fixture=$build/engine/src/workflow/workflow_sweeps_test
t=$(mktemp -d "${2:-/tmp}/sweep-capacity-XXXXXXXX")
trap 'rm -rf -- "$t"' EXIT
"$fixture" --capacity "$t/input"
run() (
    ulimit -Sv 131072
    export PATH=/nonexistent
    exec "$build/sprezzatura" scroll solve --config "$t/input/grid.json" --output "$t/grid" --sweeps "$1"
)
run 0 | grep -q '"status":"PAUSED"'
run 1 >"$t/first"
grep -q '"global_converged":true' "$t/first"
grep -q '"windows":216' "$t/first"
run 1 >"$t/replay"
cmp "$t/first" "$t/replay"
cat "$t/first"
"$fixture" --check-capacity "$t/grid/sweep-1/field.npy"
