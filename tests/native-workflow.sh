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
invoke demo --output "$temp/demo" | grep -q '"status":"COMPLETE"'
d=$temp/demo
original=$d/run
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
printf tampered >> "$d/ct.npy"
reject verify --output "$original"
reject resume --output "$original"
