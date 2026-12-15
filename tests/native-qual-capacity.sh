#!/usr/bin/env bash
# Linux release build. Allow 450 MiB of free temporary space.
set -euo pipefail
build=$(realpath "$1")
fixture=$build/engine/src/workflow/workflow_qual_test
t=$(mktemp -d "${2:-/tmp}/qual-capacity-XXXXXXXX")
trap 'rm -rf -- "$t"' EXIT
export TMPDIR="$t"
(
    ulimit -Sv 131072
    export PATH=/nonexistent OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    exec "$fixture" --lattice
)
"$fixture" --capacity "$t/input"
(
    ulimit -Sv 131072
    export PATH=/nonexistent OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    exec "$fixture" --count-pages "$t/input"
)
run() (
    ulimit -Sv 131072
    export PATH=/nonexistent OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    exec "$build/sprezzatura" scroll solve --config "$t/input/grid.json" --output "$t/grid" --sweeps 0
)
run >"$t/first"
grep -q '"global_converged":true' "$t/first"
grep -q '"residual":0,' "$t/first"
grep -q '"observed_nodes":16842752,' "$t/first"
grep -q '"windows":576' "$t/first"
grep -q '"stencil_rows":12166,' "$t/first"
run | cmp - "$t/first"
cat "$t/first"
