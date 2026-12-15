#!/usr/bin/env bash
# Linux release builds only. Requires 520 MiB of free temporary space.
set -euo pipefail
build=$(realpath "$1")
fixture=$build/engine/src/workflow/workflow_sweeps_test
t=$(mktemp -d "${2:-/tmp}/sweep-capacity-XXXXXXXX")
trap 'rm -rf -- "$t"' EXIT
(
    ulimit -Sv 131072
    export TMPDIR="$t" OPENBLAS_NUM_THREADS=1
    exec "$fixture" --row-capacity
)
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
grep -q '"stencil_rows":524288' "$t/first"
run 1 >"$t/replay"
cmp "$t/first" "$t/replay"
cat "$t/first"
"$fixture" --check-capacity "$t/grid/sweep-1/field.npy"

# Use a second target larger than the address-space limit. The known
# starting field is already stationary. Test the global check and both
# complete surface products under the same limit as the iterative case.
rm -rf -- "$t/input" "$t/grid"
"$fixture" --multi-capacity "$t/levels"
volume() (
    ulimit -Sv 131072
    export PATH=/nonexistent
    exec "$build/sprezzatura" scroll run --config "$t/levels/volume.json" --output "$t/out"
)
volume >"$t/volume"
grep -q '"global_converged":true' "$t/volume"
grep -q '"relative":0,' "$t/volume"
volume | cmp - "$t/volume"
# Both NPY files contain 8192 * 16 * 48 FP64 values with a 128-byte header.
cmp -i 128 "$t/levels/initial.npy" "$t/out/solve/sweep-0/field.npy"
for sheet in 0000 0001; do
    product="$t/out/products/sheet-$sheet"
    height=123.25
    if [[ $sheet == 0001 ]]; then height=8000.75; fi
    awk -v z="$height" '
        $1=="v" {
            v++
            if ($4 != z || $2 < 0 || $2 > 47 || $3 < 0 || $3 > 15) bad=1
            if ($2 == 0) left++
            if ($2 == 47) right++
            if ($3 == 0) top++
            if ($3 == 15) bottom++
        }
        $1=="f" { f++ }
        END { exit (bad || v!=95*31 || f!=2*94*30 || left!=31 || right!=31 || top!=95 || bottom!=95) }
    ' "$product/mesh/data/mesh.obj"
    "$build/sprezzatura" verify-tifxyz --source "$product/render/data/tifxyz" | grep -q PASS
done
cat "$t/volume"

# A deep stack exceeds the old 64,000,000 sample ceiling. Verify the last
# tile after several geometry batches under a smaller address-space limit.
(
    ulimit -Sv 65536
    exec "$build/engine/src/workflow/workflow_render_test" --deep "$t/deep"
)
