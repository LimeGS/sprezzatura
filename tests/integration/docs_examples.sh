#!/usr/bin/env bash
# Run the trusted tutorial sources against the current Linux build.
set -euo pipefail
repo=$PWD
python=$(command -v "${PYTHON:-python3.12}")
[[ $python == /* ]] || python="$repo/$python"
build=$(realpath "${1:-build/cpp}")
page=$repo/docs/developers/first-workflow.md
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cmake --install "$build" --component cpp-sdk --prefix "$work/sdk" >/dev/null
export SPREZZATURA_LIBRARY="$work/sdk/lib/libsprezzatura.so"
export PYTHONPATH="$repo/python/sprezzatura/src"
cd "$work"
extract() {
    awk -v tag="\x60\x60\x60$1" '
        $0 == tag {inside=1; blocks++; next}
        /^\x60\x60\x60$/ {inside=0}
        inside {print}
        END {if (blocks!=1 || inside) exit 1}
    ' "$page" > "demo.$2"
}
extract python py
extract c c
extract cpp cpp
cc -std=c11 -I"$work/sdk/include" demo.c -L"$work/sdk/lib" -Wl,-rpath,"$work/sdk/lib" -lsprezzatura -o demo-c
c++ -std=c++20 -I"$work/sdk/include" demo.cpp -L"$work/sdk/lib" -Wl,-rpath,"$work/sdk/lib" -lsprezzatura -o demo-cpp
ln -s "$build" "$work/build"
# Use the actual CLI tutorial block. Keep its working directory private.
awk '/^## CLI$/ {cli=1; next} /^## / {cli=0} cli' "$page" > cli.md
page=cli.md
extract sh sh
work="$work" bash -eu demo.sh > cli.json
exe=$build/sprezzatura
"$python" "$repo/python/sprezzatura/tests/native_help_checks.py" "$exe"
# The demo log belongs to the outer output, not its nested run directory.
"$python" - <<'PYLOG'
from sprezzatura import commands

for flags in ({}, {"json": True, "heartbeats": True}):
    result = commands.logs(output="cli-scan", **flags)
    if result.code != 0:
        raise SystemExit(f"logs failed: {result.code}")
PYLOG
"$python" demo.py > py.json
./demo-c > c.json
./demo-cpp > cpp.json
for client in cli py c cpp; do
    jq -se 'map(.status) == ["COMPLETE","COMPLETE","PASS"]' "$client.json" >/dev/null
    for file in mask.tif layers/0001.tif layers/0001-mask.tif; do
        cmp "cli-scan/run/render/data/tifxyz/$file" "$client-scan/run/render/data/tifxyz/$file"
    done
done
if ./demo-c >repeat.json 2>repeat.log; then echo "unexpected overwrite" >&2; exit 1; fi
"$exe" verify-tifxyz --source c-scan/run/render/data/tifxyz | jq -e '.status=="PASS"'
echo 'Verified the CLI, Python, C and C++ tutorial and the existing-directory refusal.'
# The operator tutorial deliberately pauses a session before resuming it.
"$exe" run --config cli-scan/recipe.json --output replay --iterations 0 | jq -e '.status=="PAUSED"'
"$exe" status --output replay | jq -e '.status=="PAUSED"'
"$exe" resume --output replay | jq -e '.status=="COMPLETE"'
"$exe" verify --output replay | jq -e '.status=="COMPLETE"'
