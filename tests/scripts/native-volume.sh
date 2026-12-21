#!/usr/bin/env bash
set -euo pipefail
bin=$(realpath "$1")
t=$(mktemp -d "$5/volume-XXXXXXXX")
t=$(realpath "$t")
trap 'rm -rf -- "$t"' EXIT
mkdir "$t/empty"
slim_library=
invoke() {
    env -i PATH="$t/empty" LC_ALL=C HOME="$t" ASAN_OPTIONS="${ASAN_OPTIONS-}" \
        UBSAN_OPTIONS="${UBSAN_OPTIONS-}" WF_SLIM_LIBRARY="$slim_library" \
        ${SPREZZATURA_NVML+SPREZZATURA_NVML="$SPREZZATURA_NVML"} "$bin" "$@"
}
reject() {
    local code=0
    invoke "$@" >"$t/rejected" 2>&1 || code=$?
    if [[ $code != 1 ]]; then cat "$t/rejected"; echo "expected rejection: $*"; exit 1; fi
}

# Recover one continuous multi-turn product directly from an external field.
"$2" --fixture "$t/spiral"
sed 's/"surface":/"stitch":{"tolerance_um":0.2},"surface":/' "$t/spiral/sheets.json" >"$t/spiral/resident.json"
sed 's/"levels":/"slab_cells":1,"levels":/' "$t/spiral/resident.json" >"$t/spiral/disk.json"
for mode in resident disk; do
    invoke sheets --config "$t/spiral/$mode.json" --output "$t/$mode" | grep -q '"seam_faces":8'
done
diff -r "$t/resident/complete/stitched" "$t/disk/complete/stitched"
test ! -e "$t/disk/source/field"
# Simulate cancellation after every per-level product is committed.
mv "$t/disk/complete" "$t/first-complete"
touch "$t/disk/STOP"
invoke sheets --config "$t/spiral/disk.json" --output "$t/disk" | grep -q '"workspace":"stitch"'
test ! -e "$t/disk/complete"
rm "$t/disk/STOP"
invoke sheets --config "$t/spiral/disk.json" --output "$t/disk" | grep -q COMPLETE
sed 's/"slab_cells":1/"slab_cells":5/' "$t/spiral/disk.json" >"$t/spiral/bad.json"
reject sheets --config "$t/spiral/bad.json" --output "$t/too_big"

# Check calibrated resampling and reject a lattice beyond source coverage.
"$3" --fixture "$t/maps"
invoke run --config "$t/maps/recipe.json" --output "$t/resampled" --until prepare | grep -q lasagna
sed 's/11.75/1.75/' "$t/maps/recipe.json" >"$t/maps/wrong.json"
reject plan --config "$t/maps/wrong.json"
invoke demo --output "$t/scan" >/dev/null
cat >"$t/scan/source.json" <<'JSON'
{"schema":"sprezzatura-native-v1","frame":"synthetic/planar",
 "calibration":"two bright and two dark samples","sheet_step":1,
 "grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1.5,2.75,3.75],"shape_zyx":[6,8,32]},
 "ct":"ct.npy","solver":{"chunk":32,"rtol":1e-8,"local_rtol":1e-12,"maxiter":2}}
JSON
cat >"$t/scan/volume.json" <<'JSON'
{"schema":"sprezzatura-volume-v1","source":"source.json",
 "surface":{"slab_cells":2,"level":2.15,"pitch_um":1,"offsets_um":[-1.5,0,1.5]}}
JSON
for bad in '"halo":2' '"preconditioner":"other"' '"dtype":"float32"' '"chunk":0' '"maxiter":1000001' '"rtol":1' '"local_rtol":0' '"local_maxiter":0'; do
    sed "s/\"solver\":{.*}}/\"solver\":{$bad}}/" "$t/scan/source.json" >"$t/scan/invalid-solver.json"
    reject scroll prepare --config "$t/scan/invalid-solver.json" --output "$t/invalid-solver"
    test ! -e "$t/invalid-solver"
done
# Direct SLIM is opt-in. A pinned, deliberately unloadable file lets a CPU
# host check preflight, resume identity and failure at the projection boundary.
printf abc >"$t/invalid.so"
digest=ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad
sed "s/\"slab_cells\"/\"flattening\":\"cuda-slim\",\"cudss\":\"$digest\",\"slab_cells\"/" \
    "$t/scan/volume.json" >"$t/scan/cuda.json"
gpu=(scroll run --config "$t/scan/cuda.json" --output "$t/gpu")
reject "${gpu[@]}"
grep -q 'WF_SLIM_LIBRARY' "$t/rejected"
slim_library="$t/scan/ct.npy" reject "${gpu[@]}"
grep -q 'library hash mismatch' "$t/rejected"
test ! -e "$t/gpu"
slim_library="$t/invalid.so" invoke "${gpu[@]}" --sweeps 0 | grep -q PAUSED
grep -Fq "$t/invalid.so" "$t/gpu/VOLUME.json"
cp "$t/invalid.so" "$t/other.so"
slim_library="$t/other.so" reject "${gpu[@]}"
grep -q 'volume identity changed' "$t/rejected"
test ! -e "$t/gpu/products"
slim_library="$t/invalid.so" reject "${gpu[@]}"
grep -q 'invalid.so' "$t/rejected"
test -f "$t/gpu/solve/complete/receipt.json"
test -f "$t/gpu/products/mesh/receipt.json"
test ! -e "$t/gpu/products/flatten"
test ! -e "$t/gpu/complete"
bash "$(dirname "$0")/native-slim-volume.sh" "$bin" --cpu-only "$t/slim"
for invalid in '"ct_grid":{"origin_xyz":[0,0,0]}' \
    '"ct_grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1.5,2.75,0]}' \
    '"ct_grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1]}'; do
    sed "s/\"surface\":/$invalid,\"surface\":/" "$t/scan/volume.json" >"$t/scan/invalid.json"
    reject scroll run --config "$t/scan/invalid.json" --output "$t/invalid"
    test ! -e "$t/invalid"
done
for invalid in '"levels":[]' '"levels":[2,2]' '"pitch_um":1' '"levels":[3,2,5]'; do
    sed "s/\"level\":2.15/$invalid/" "$t/scan/volume.json" >"$t/scan/invalid.json"
    reject scroll run --config "$t/scan/invalid.json" --output "$t/invalid"
    test ! -e "$t/invalid"
done
volume=(scroll run --config "$t/scan/volume.json" --output "$t/v")
reject "${volume[@]}" --keep-sweeps 0
test ! -e "$t/v"
invoke "${volume[@]}" --sweeps 0 --keep-sweeps 2 | grep -q PAUSED
test ! -e "$t/v/products"
invoke "${volume[@]}" --keep-sweeps 1 | grep -q '"global_converged":true'
test -f "$t/v/solve/sweep-0/PRUNED" && test ! -e "$t/v/solve/sweep-0/field.npy"
invoke "${volume[@]}" >"$t/verified"
grep -q COMPLETE "$t/verified"
invoke verify-tifxyz --source "$t/v/products/render/data/tifxyz" | grep -q PASS
test ! -e "$t/v/products/field"
# The same solved inputs work standalone and do not need re-preparation.
cat >"$t/prepared.json" <<'JSON'
{"schema":"sprezzatura-volume-v1","source":"v/prepare/complete/solve.json","ct":"scan/ct.npy",
 "surface":{"slab_cells":1,"level":2.15,"pitch_um":1,"offsets_um":[-1.5,0,1.5]}}
JSON
invoke scroll run --config "$t/prepared.json" --output "$t/prepared" | grep -q COMPLETE
diff -r "$t/v/products/render/data" "$t/prepared/products/render/data"
test ! -e "$t/prepared/prepare"
cp "$t/v/prepare/complete/receipt.json" "$t/original"
printf ' ' >>"$t/v/prepare/complete/receipt.json"
reject "${volume[@]}"
mv "$t/original" "$t/v/prepare/complete/receipt.json"
invoke "${volume[@]}" | cmp - "$t/verified"
printf 'corrupt' >>"$t/v/products/mesh/data/mesh.obj"
reject "${volume[@]}"
printf 'corrupt' >>"$t/scan/ct.npy"
reject scroll run --config "$t/prepared.json" --output "$t/prepared"

"$4" --fixture "$t/winding"
sed 's/"grid":/"grid":{"shape_zyx":[3,4,12],"origin_xyz":[10,20,30],"spacing_xyz":[4,6,8]},"map_grid":/' \
    "$t/winding/recipe.json" >"$t/winding/coarse.json"
invoke run --config "$t/winding/coarse.json" --output "$t/coarse" | grep -q COMPLETE
invoke verify --output "$t/coarse" --chunk 3 | grep -q '"global_converged":true'

# A fibre crosses an inference window boundary. Verify that the disk
# objective sees every supported row, both levels share the same solution,
# and a change to the inferred fibres invalidates the complete volume.
"$6" --qual-fixture "$t/tiles"
cd "$t/tiles/straight/complete"
sed 's/^{/{"solver":{"chunk":64,"local_rtol":1e-10},/' prepare.json >source.json
cat >volume.json <<'JSON'
{"schema":"sprezzatura-volume-v1","source":"source.json","ct":"../../straight.npy",
 "surface":{"slab_cells":4,"levels":[2.15,3.15],"pitch_um":1,"offsets_um":[-1,0,1]}}
JSON
sed "s|../../straight.npy|$t/scan/ct.npy|" volume.json >misregistered.json
reject scroll run --config misregistered.json --output "$t/misregistered"
test ! -e "$t/misregistered"
batch=(scroll run --config volume.json --output "$t/qual")
invoke "${batch[@]}" >"$t/result"
grep -q '"global_converged":true' "$t/result"
grep -q '"stencil_rows":152' "$t/result"
invoke "${batch[@]}" | cmp - "$t/result"
for sheet in 0000 0001; do
    product="$t/qual/products/sheet-$sheet"
    test ! -e "$product/field"
    invoke verify-tifxyz --source "$product/render/data/tifxyz" | grep -q PASS
done
printf 'corrupt' >> qual.npy
reject "${batch[@]}"
