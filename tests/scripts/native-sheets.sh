#!/usr/bin/env bash
set -euo pipefail
exe=$1
root=$(mktemp -d "$2/native-sheets.XXXXXX")
trap 'rm -rf -- "$root"' EXIT

sheets() {
    "$exe" sheets --config "$1" --output "$2" "${@:3}"
}
reject() {
    if "$@" > "$root/unexpected" 2>&1; then
        cat "$root/unexpected" >&2
        echo "sheets accepted an invalid input" >&2
        exit 1
    fi
}

# The executable supplies its own calibrated, CPU-solvable synthetic scan.
"$exe" demo --output "$root/demo" > "$root/demo-result"
cat > "$root/config.json" <<'JSON'
{
  "schema":"sprezzatura-native-v1",
  "frame":"synthetic/planar",
  "calibration":"Two bright and two dark samples per period",
  "sheet_step":1,
  "grid":{"shape_zyx":[6,8,32],"origin_xyz":[0,0,0],"spacing_xyz":[1.5,2.75,3.75]},
  "ct":"demo/ct.npy",
  "solver":{"mode":"session","maxiter":1000},
  "surface":{"levels":[2.15,3.15],"pitch_um":1,"offsets_um":[-1.5,0,1.5]}
}
JSON
for levels in '[]' '[1,1.0]' '[3,1,2]' '[1,"2"]'; do
    sed "s/\[2.15,3.15\]/$levels/" "$root/config.json" > "$root/bad.json"
    reject sheets "$root/bad.json" "$root/bad"
    test ! -e "$root/bad"
done
sed 's/"levels":/"level":1,"levels":/' "$root/config.json" > "$root/bad.json"
reject sheets "$root/bad.json" "$root/bad"
test ! -e "$root/bad"
mkdir "$root/existing"
reject sheets "$root/config.json" "$root/existing"
test ! -e "$root/existing/SHEETS.json"

out="$root/output"
sheets "$root/config.json" "$out" --iterations 1 > "$root/limited" || test "$?" = 3
grep -q '"status":"PAUSED"' "$root/limited"
grep -q '"reason":"iteration_limit"' "$root/limited"
test ! -e "$out/sheet-0000"
reject sheets "$root/config.json" "$out" --iterations 0
SPREZZATURA_SHEET_WORKERS=1 sheets "$root/config.json" "$out" --iterations 1000 > "$root/first"
cmp "$root/first" "$out/complete/receipt.json"
SPREZZATURA_SHEET_WORKERS=2 sheets "$root/config.json" "$root/concurrent" --iterations 1000 > "$root/parallel"
for sheet in sheet-0000 sheet-0001; do
    diff -qr "$out/$sheet/render/data" "$root/concurrent/$sheet/render/data"
done
SPREZZATURA_SHEET_WORKERS=1 sheets "$root/config.json" "$root/concurrent" > "$root/reopened"
cmp "$root/parallel" "$root/reopened"
sed 's/"levels":/"flattening":"slim","levels":/' "$root/config.json" > "$root/slim.json"
SPREZZATURA_SHEET_WORKERS=1 sheets "$root/slim.json" "$root/serial-slim" > "$root/one"
SPREZZATURA_SHEET_WORKERS=auto sheets "$root/slim.json" "$root/parallel-slim" > "$root/many"
for sheet in sheet-0000 sheet-0001; do
    diff -qr "$root/serial-slim/$sheet/flatten/data" "$root/parallel-slim/$sheet/flatten/data"
    diff -qr "$root/serial-slim/$sheet/render/data" "$root/parallel-slim/$sheet/render/data"
done
test -f "$out/source/prepare/receipt.json"
for sheet in sheet-0000 sheet-0001; do
    test ! -e "$out/$sheet/prepare"
    grep -q '"method":"import"' "$out/$sheet/field/receipt.json"
    cmp "$out/source/field/data/field.npy" "$out/$sheet/field/data/field.npy"
    "$exe" verify-tifxyz --source "$out/$sheet/render/data/tifxyz" > "$root/verified"
done
sheets "$root/config.json" "$out" > "$root/again"
cmp "$root/first" "$root/again"
mkdir "$out/sheet-0002"
reject sheets "$root/config.json" "$out"
rmdir "$out/sheet-0002"
sed 's/2.15,3.15/3.15,2.15/' "$root/config.json" > "$root/reverse.json"
reject sheets "$root/reverse.json" "$out"
cmp "$root/first" "$out/complete/receipt.json"
mv "$out/sheet-0000" "$root/swap"
mv "$out/sheet-0001" "$out/sheet-0000"
mv "$root/swap" "$out/sheet-0001"
reject sheets "$root/config.json" "$out"
mv "$out/sheet-0000" "$root/swap"
mv "$out/sheet-0001" "$out/sheet-0000"
mv "$root/swap" "$out/sheet-0001"

# A sealed batch rejects missing data. Simulate the same state before its
# terminal receipt to exercise a paused batch and resuming only the last stage.
mv "$out/sheet-0001/render" "$root/previous-render"
reject sheets "$root/config.json" "$out"
test ! -e "$out/sheet-0001/render"
mv "$out/complete" "$root/previous-complete"
touch "$out/STOP"
sheets "$root/config.json" "$out" > "$root/stopped" || test "$?" = 3
grep -q '"status":"PAUSED"' "$root/stopped"
test ! -e "$out/complete"
rm "$out/STOP"
sheets "$root/config.json" "$out" > "$root/resumed"
cmp "$root/first" "$root/resumed"

# Reuse an already computed field with explicit support, in descending order.
sed 's|"solver":.*|"field":"demo/run/field/data/field.npy","mask":"demo/run/field/data/observed.npy",|' \
    "$root/reverse.json" > "$root/import.json"
reject sheets "$root/import.json" "$root/reused" --iterations 20
test ! -e "$root/reused"
sheets "$root/import.json" "$root/reused" > "$root/from-field"
test ! -e "$root/reused/source/prepare"
cmp "$root/reused/sheet-0000/render/data/tifxyz/VERIFIED.json" \
    "$out/sheet-0001/render/data/tifxyz/VERIFIED.json"
printf x >> "$root/reused/sheet-0000/render/data/tifxyz/layers/0000.tif"
reject sheets "$root/import.json" "$root/reused"
printf x >> "$root/demo/ct.npy"
reject sheets "$root/config.json" "$out"
cmp "$root/first" "$out/complete/receipt.json"
