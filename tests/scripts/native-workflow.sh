#!/usr/bin/env bash
set -euo pipefail
binary=$(realpath "$1")
temp=$(mktemp -d "$2/workflow-XXXXXXXX")
trap 'rm -rf -- "$temp"' EXIT
mkdir "$temp/empty"

# Only the harness uses system utilities. No interpreter or command
# discovery is available on the PATH passed to the executable.
invoke() {
    env -i PATH="$temp/empty" HOME="$temp" LC_ALL=C \
        ASAN_OPTIONS="${ASAN_OPTIONS-}" UBSAN_OPTIONS="${UBSAN_OPTIONS-}" "$binary" "$@"
}
reject() {
    local rc=0
    invoke "$@" >"$temp/out" 2>"$temp/err" || rc=$?
    if [[ $rc != 1 ]]; then echo "expected rejection: $* (got $rc)" >&2; exit 1; fi
}
invoke doctor | grep -q '"python_required":false'
invoke wfrows --help >"$temp/help"
invoke wfrows -h >"$temp/short-help"
cmp "$temp/help" "$temp/short-help"
# The terminal wrapper owns diagnostics and events. An unconverged
# checkpoint remains readable and has the prepared solver's exit code 2.
ramp=$(dirname "$0")/../../engine/tests/ramp.rows
reject wfrows --events solve "$temp/missing" "$temp/rows" 8
test ! -s "$temp/out"
grep -q '^open:' "$temp/err"
invoke wfrows --events solve "$ramp" "$temp/rows" 1 >"$temp/checkpoint" 2>"$temp/event"
grep -q '"event":"IterationCommitted","iterations":1,' "$temp/event"
code=0
invoke wfrows verify "$ramp" "$temp/rows" >"$temp/verified" || code=$?
test "$code" = 2
cmp "$temp/checkpoint" "$temp/verified"
invoke wfrows resume "$ramp" "$temp/rows" 8 | grep -q '"converged":true'
invoke demo --output "$temp/demo" | grep -q '"status":"COMPLETE"'
d=$temp/demo
cat >"$d/square.obj" <<'OBJ'
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
f 1 2 3
f 1 3 4
OBJ
echo '{"schema":"sprezzatura-chart-v1","mesh":"square.obj","method":"mvc"}' >"$d/chart.json"
invoke prepare-chart --config "$d/chart.json" --output "$d/chart" | grep -q '"physical_acceptance":false'
test -s "$d/chart/parent.npy"
test -s "$d/chart/boundary.npy"
for bad in 's/chart-v1/chart-v2/' 's/mvc/bad/'; do
    sed "$bad" "$d/chart.json" >"$d/bad.json"
    reject prepare-chart --config "$d/bad.json" --output "$d/invalid"
done
cat >"$d/seed.json" <<'JSON'
{
  "schema":"sprezzatura-native-v1","frame":"synthetic/plane",
  "calibration":"Unit square","sheet_step":1,
  "grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1],"shape_zyx":[2,2,2]},
  "mesh":"square.obj","surface":{"flattening":"slim","seed":"mvc","pitch_um":0.5}
}
JSON
invoke run --config "$d/seed.json" --output "$d/seed" >"$temp/result"
invoke verify --output "$d/seed" >"$temp/result"
sed 's/"slim"/"lscm"/' "$d/seed.json" >"$d/bad.json"
reject plan --config "$d/bad.json"
original=$d/run
cat >"$d/audit.json" <<'JSON'
{
  "schema":"sprezzatura-surface-audit-v1",
  "tifxyz":"run/render/data/tifxyz",
  "ct":"ct.npy",
  "field":"run/field/data/field.npy",
  "mask":"run/field/data/observed.npy",
  "grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1.5,2.75,3.75]},
  "level":2.15,"sheet_step":1,"pitch_um":1,
  "max_error_sheets":0.001,"max_stretch":1.01
}
JSON
invoke audit-surface --config "$d/audit.json" --output "$d/audit" >"$temp/audit"
test -s "$temp/audit"
for operation in spiral-quality audit-surface recover-field extract-range join-ranges cut-range; do
    reject "$operation" --config "$d/audit.json" --output "$d/rejected" --unknown
    test ! -e "$d/rejected"
done

# Exercise the public field interfaces with an empty PATH. The explicit
# axis tests the configuration and turn handoff on a small planar volume.
cat >"$d/calibration.json" <<'JSON'
{"field":"run/field/data/field.npy","spacing_xyz_um":[1.5,2.75,3.75],
 "umbilicus":[[0,0,0],[0,0,18.75]],"sheet_step":1,"h":1}
JSON
invoke calibrate-spiral --config "$d/calibration.json" --output "$d/calibrated" >"$temp/calibration"
test -s "$d/calibrated/turn.json"
grep -q 'winding-native-spiral-calibration-v1' "$temp/calibration"
cat >"$d/crossings.json" <<'JSON'
{"schema":"sprezzatura-native-crossings-v1","field":"run/field/data/field.npy",
 "grid":{"shape_zyx":[6,8,32],"origin_xyz":[0,0,0],"spacing_xyz":[1.5,2.75,3.75]},
 "sheet_step":1,"fit_voxel_um":1,"seed_spacing":4,"max_ray_um":80,"edge_trim":0}
JSON
invoke export-spiral-crossings --config "$d/crossings.json" --output "$d/crossings" >"$temp/rays"
grep -q '"rays":64' "$temp/rays"
grep -q '"crossings":384' "$temp/rays"
invoke --help >"$temp/help"
invoke -h | cmp - "$temp/help"
invoke --version | grep -q sprezzatura-sdk-catalogue-v1
invoke prepared resume --help | grep -q -- --until
invoke scroll run -h | grep -q -- --keep-sweeps
invoke scroll merge --help >"$temp/merge-help"
if grep -Eq -- '--(source|iterations)' "$temp/merge-help"; then exit 1; fi
reject scroll merge --config "$d/recipe.json" --output "$temp/bad-merge" --iterations 0
test ! -e "$temp/bad-merge"
for tool in export-uvw correct-field calibrate-spiral export-spiral-crossings; do
    grep -q "$tool" "$temp/help"
    reject "$tool" --config "$d/calibration.json" --output "$d/bad" --unknown 3
    reject scroll "$tool" --config "$d/calibration.json" --output "$d/bad"
    test ! -e "$d/bad"
done
config=$d/recipe.json
invoke inspect --source "$d/ct.npy" | grep -Fq '[6,8,32]'
invoke plan --config "$config" | grep -Fq '["prepare","field","mesh","flatten","render"]'
invoke verify-tifxyz --source "$original/render/data/tifxyz" | grep -q '"status":"PASS"'
invoke verify --output "$original" | grep -q '"physical_review":"unassessed"'
invoke hash --source "$d/ct.npy" | grep -q "$(sha256sum "$d/ct.npy" | cut -d' ' -f1)"
reject run --output "$original" --config "$config"
reject run --config "$config" --output "$temp/no" --until unknown
reject run --output "$temp/no" --config "$config" --iterations 1 --native-iterations 2
reject run --output "$temp/no" --config "$config" --unknown 3
test ! -e "$temp/no"

cursor=$temp/cursor
invoke run --config "$config" --output "$cursor" --iterations 0 | grep -q '"reason":"iteration_limit"'
result=0
invoke verify --output "$cursor" > "$temp/paused" || result=$?
test "$result" = 3
grep -q '"status":"PAUSED"' "$temp/paused"
mv "$cursor/state/CURRENT" "$temp/good"
printf invalid >"$cursor/state/CURRENT"
reject verify --output "$cursor"
mv "$temp/good" "$cursor/state/CURRENT"
touch "$cursor/STOP"
invoke resume --output "$cursor" | grep -q '"reason":"stop"'
rm "$cursor/STOP"
invoke resume --output "$cursor" --until field | grep -q '"last_stage":"field"'
invoke resume --output "$cursor" --until prepare | grep -q '"status":"PAUSED"'
test ! -e "$cursor/mesh"
invoke resume --output "$cursor" | grep -q '"status":"COMPLETE"'
invoke status --output "$cursor" | grep -q '"last_stage":"render"'
cmp "$original/field/data/field.npy" "$cursor/field/data/field.npy"
cmp "$original/render/receipt.json" "$cursor/render/receipt.json"

mv "$cursor/PLAN.json" "$temp/plan"
echo '{"stages":[]}' >"$cursor/PLAN.json"
reject status --output "$cursor"
reject resume --output "$cursor"
mv "$temp/plan" "$cursor/PLAN.json"
mv "$cursor/render/receipt.json" "$temp/receipt"
sed 's/-1\.5/-1.6/' "$temp/receipt" >"$cursor/render/receipt.json"
reject verify --output "$cursor"
mv "$temp/receipt" "$cursor/render/receipt.json"
printf tampered >> "$cursor/field/data/field.npy"
reject verify --output "$cursor"
reject resume --output "$cursor"
invoke field --source "$d/ct.npy" --voxel-um 1 --sheet-step 1 --frame test \
    --calibration synthetic --output "$temp/direct" | grep -q '"converged":true'
cat >"$d/inline.json" <<'EOF'
{"schema":"sprezzatura-inline-v1","source":"ct.npy","voxel-um":1,
 "sheet-step":1,"frame":"test","calibration":"synthetic"}
EOF
invoke run --config "$d/inline.json" --output "$temp/inline" | grep -q '"converged":true'
cmp "$temp/direct/field/data/field.npy" "$temp/inline/field/data/field.npy"
sed 's/1,"frame"/1,"unrecognized":0,"frame"/' "$d/inline.json" > "$d/invalid.json"
reject plan --config "$d/invalid.json"
printf tampered >> "$d/ct.npy"
reject verify --output "$original"
reject resume --output "$original"
