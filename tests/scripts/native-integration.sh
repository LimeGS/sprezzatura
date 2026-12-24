#!/usr/bin/env bash
set -euo pipefail
bin=$(realpath "$1")
t=$(mktemp -d "$5/native-e2e-XXXXXXXX")
trap 'rm -rf -- "$t"' EXIT
mkdir "$t/empty"
invoke() {
    env -i PATH="$t/empty" LC_ALL=C HOME="$t" ASAN_OPTIONS="${ASAN_OPTIONS-}" \
        UBSAN_OPTIONS="${UBSAN_OPTIONS-}" "$bin" "$@"
}
reject() {
    local code=0
    invoke "$@" >"$t/rejected" 2>&1 || code=$?
    if [[ $code != 1 ]]; then cat "$t/rejected"; echo "expected rejection: $*"; exit 1; fi
}

"$2" --fixture "$t/input"
input=$t/input/recipe.json
invoke run --config "$input" --output "$t/control" | grep -q COMPLETE
invoke run --config "$input" --output "$t/split" --iterations 0 | grep -q iteration_limit
invoke resume --output "$t/split" | grep -q COMPLETE
for stage in prepare field mesh flatten render; do
    diff -r "$t/control/$stage/data" "$t/split/$stage/data"
done
invoke verify --output "$t/split" | grep -q COMPLETE
for chunk in 3 8; do
    invoke verify --output "$t/split" --chunk "$chunk" | grep -q '"global_converged":true'
done
reject verify --output "$t/split" --chunk 0
reject verify --output "$t/split" --chunk 65537
invoke verify-tifxyz --source "$t/split/render/data/tifxyz" | grep -q PASS
mv "$t/input/tiles/left.npz" "$t/left"
reject verify --output "$t/split"
cp "$t/left" "$t/input/tiles/left.npz"
printf 'tampered' >>"$t/input/tiles/left.npz"
reject run --config "$input" --output "$t/invalid"
mv "$t/left" "$t/input/tiles/left.npz"

# Provider invocation is explicit. The receipt and outputs must be reusable
# after both the provider and checkpoint have been removed.
sed 's/"winding_manifest":"winding_tiles.json",//' "$input" >"$t/input/ct.json"
cp "$4" "$t/provider with spaces"
request=(infer --config "$t/input/ct.json" --checkpoint "$t/weights" --model winding-surface --output "$t/frozen")
echo ok >"$t/weights"
reject "${request[@]}"
reject "${request[@]}" --provider "$t/absent"
request+=(--provider "$t/provider with spaces")
reject "${request[@]}" --device cuda:-1
for mode in fail invalid partial extra; do
    echo "$mode" >"$t/weights"
    reject "${request[@]}"
    test ! -e "$t/frozen"
done
echo ok >"$t/weights"
invoke "${request[@]}" | grep -q PREDICTED
reject "${request[@]}"
sed 's/synthetic\/planar/synthetic\/other/' "$t/frozen/recipe.json" >"$t/frozen/bad.json"
reject plan --config "$t/frozen/bad.json"
receipt=$t/frozen/PREDICTION.json
cp "$receipt" "$t/original.json"
original=$(sha256sum "$receipt" | cut -d' ' -f1)
for device in null 1 '"cuda:01"' '"cuda:0"'; do
    sed "s/\"device\":\"cpu\"/\"device\":$device/" "$t/original.json" >"$receipt"
    pin=$(sha256sum "$receipt" | cut -d' ' -f1)
    test "$pin" != "$original"
    sed "s/$original/$pin/" "$t/frozen/recipe.json" >"$t/frozen/repinned.json"
    if [[ $device == '"cuda:0"' ]]; then
        invoke plan --config "$t/frozen/repinned.json" >/dev/null
    else
        reject plan --config "$t/frozen/repinned.json"
        grep -q 'prediction_receipt.device:' "$t/rejected"
    fi
done
cp "$t/original.json" "$receipt"
rm "$t/provider with spaces" "$t/weights"
invoke run --config "$t/frozen/recipe.json" --output "$t/offline" | grep -q COMPLETE
invoke verify --output "$t/offline" --chunk 4 | grep -q global_converged
printf 'tampered' >>"$t/frozen/PREDICTION.json"
reject verify --output "$t/offline"

"$3" --fixture "$t/spiral"
invoke run --config "$t/spiral/recipe.json" --output "$t/turn" | grep -q COMPLETE
invoke verify-tifxyz --source "$t/turn/render/data/tifxyz" | grep -q PASS
sed 's/"turn":/"recover_cut":{"tail":true,"tolerance_um":0.2},"turn":/' \
    "$t/spiral/recipe.json" >"$t/spiral/recover.json"
invoke run --config "$t/spiral/recover.json" --output "$t/recovered" | grep -q COMPLETE
grep -q '"recovered_nodes":20' "$t/recovered/flatten/receipt.json"
invoke sheets --config "$t/spiral/sheets.json" --output "$t/batch" | grep -q COMPLETE

sed 's/"surface":/"stitch":{"tolerance_um":0.2},"surface":/' "$t/spiral/sheets.json" >"$t/spiral/join.json"
sed 's/"z_step":1/"z_step":2/' "$t/spiral/join.json" >"$t/spiral/wrong.json"
reject sheets --config "$t/spiral/wrong.json" --output "$t/wrong"
test ! -e "$t/wrong"
invoke sheets --config "$t/spiral/join.json" --output "$t/joined" | grep -q seam_faces
invoke sheets --config "$t/spiral/join.json" --output "$t/joined" | grep -q stitched_sha256
invoke verify-tifxyz --source "$t/joined/complete/stitched/tifxyz" | grep -q PASS
printf 'tampered' >>"$t/joined/complete/stitched/mesh.obj"
reject sheets --config "$t/spiral/join.json" --output "$t/joined"

invoke demo --output "$t/demo" >/dev/null
cat >"$t/demo/plan.json" <<'JSON'
{"schema":"sprezzatura-scroll-v1","shape_zyx":[6,8,32],"origin_xyz":[0,0,0],
 "level_spacing_um":1,"field_spacing_um":1,"tile_nodes":64,"overlap_nodes":16,
 "frame":"synthetic/planar","calibration":"four voxels per period","sheet_step":1,
 "ct":"ct.npy","solver":{"mode":"session","maxiter":1000}}
JSON
invoke scroll plan --config "$t/demo/plan.json" >"$t/plan"
invoke scroll tiles --config "$t/demo/plan.json" --output "$t/tiles" --iterations 0 | grep -q PAUSED
invoke scroll tiles --config "$t/demo/plan.json" --output "$t/tiles" | grep -q COMPLETE
invoke scroll tiles --config "$t/demo/plan.json" --output "$t/tiles" | grep -q COMPLETE

# Exercise the same frozen observations through both global solvers.
cat >"$t/observations.json" <<'JSON'
{"schema":"sprezzatura-scroll-v1","shape_zyx":[6,8,24],"origin_xyz":[10,20,30],
 "level_spacing_um":2,"field_spacing_um":2,"tile_nodes":64,"overlap_nodes":16,
 "frame":"synthetic/planar","calibration":"four voxels per period","sheet_step":1,
 "observations":{"target":"control/prepare/data/target.npy","weights":"control/prepare/data/weights.npy",
                 "observed":"control/prepare/data/observed.npy"},
 "refine":true,"solver":{"rtol":1e-6}}
JSON
invoke scroll tiles --config "$t/observations.json" --output "$t/refined" | grep -q COMPLETE
invoke scroll verify --output "$t/refined" --chunk 4 | grep -q '"global_converged":true'
reject scroll verify --output "$t/tiles" --chunk 4

cat >"$t/grid.json" <<'JSON'
{"schema":"sprezzatura-native-v1","frame":"synthetic/planar",
 "calibration":"four voxels per period","sheet_step":1,
 "grid":{"shape_zyx":[6,8,24],"origin_xyz":[10,20,30],"spacing_xyz":[2,3,4]},
 "observations":{"target":"control/prepare/data/target.npy","weights":"control/prepare/data/weights.npy",
                 "observed":"control/prepare/data/observed.npy"},
 "solver":{"method":"schwarz","rtol":1e-8,"chunk":32}}
JSON
invoke scroll solve --config "$t/grid.json" --output "$t/sweep" --sweeps 0 | grep -q PAUSED
audit=(scroll verify --config "$t/grid.json" --output "$t/sweep")
code=0
invoke "${audit[@]}" >"$t/report" || code=$?
test "$code" = 3
grep -q '"status":"PAUSED"' "$t/report"
test ! -e "$t/sweep/complete"
test ! -e "$t/sweep/sweep-1"
reject scroll verify --config "$t/grid.json" --output "$t/refined"
reject "${audit[@]}" --chunk 32
invoke scroll solve --config "$t/grid.json" --output "$t/sweep" | grep -q '"global_converged":true'
invoke scroll solve --config "$t/grid.json" --output "$t/sweep" | grep -q COMPLETE
invoke "${audit[@]}" >"$t/report"
cmp "$t/report" "$t/sweep/complete/receipt.json"
grep -q '"field":"sweep-1/field.npy"' "$t/report"
reject scroll verify --output "$t/sweep"
printf 'changed' >>"$t/sweep/sweep-1/field.npy"
reject "${audit[@]}"
reject scroll solve --config "$t/grid.json" --output "$t/sweep"
# A sweep killed before publication leaves a hidden copy that the next solve
# removes. --keep-sweeps drops old fields and keeps the receipt chain.
invoke scroll solve --config "$t/grid.json" --output "$t/kept" --sweeps 0 | grep -q PAUSED
mkdir "$t/kept/.sweep-Ab12Cd"
printf 'partial' >"$t/kept/.sweep-Ab12Cd/field.npy"
reject scroll solve --config "$t/grid.json" --output "$t/kept" --keep-sweeps 0
invoke scroll solve --config "$t/grid.json" --output "$t/kept" --sweeps 1 --keep-sweeps 1 >/dev/null
test ! -e "$t/kept/.sweep-Ab12Cd"
test -f "$t/kept/sweep-0/PRUNED" && test ! -e "$t/kept/sweep-0/field.npy"
test -f "$t/kept/sweep-1/field.npy"
invoke scroll solve --config "$t/grid.json" --output "$t/kept" | grep -q '"global_converged":true'
rm "$t/kept/sweep-0/PRUNED"
reject scroll solve --config "$t/grid.json" --output "$t/kept"
