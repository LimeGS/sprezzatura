#!/usr/bin/env bash
# Invoke a specific build or installation even with a competing SDK in PATH.
set -euo pipefail
export LC_ALL=C
binary=${1:?expected absolute path to sprezzatura}
[[ "$binary" == /* && -f "$binary" && -x "$binary" ]] || {
    echo "expected an absolute executable path" >&2
    exit 1
}
parent=$(cd "${2:?expected test directory}" && pwd -P)
tmp=$(mktemp -d "$parent/isolated.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
mkdir "$tmp/shims"
for name in sprezzatura winding-field python python3; do
    cat > "$tmp/shims/$name" <<'SHIM'
#!/bin/sh
echo "$0" >> "$WF_SHIM_LOG"
exit 126
SHIM
    chmod +x "$tmp/shims/$name"
done

# Only the harness can discover host tools. Preserve sanitizer configuration.
invoke() {
    env -i LC_ALL=C HOME="$tmp" PATH="$tmp/shims" WF_SHIM_LOG="$tmp/called" \
        ASAN_OPTIONS="${ASAN_OPTIONS-}" UBSAN_OPTIONS="${UBSAN_OPTIONS-}" \
        "$binary" "$@"
}
fail() {
    echo "native-isolation: $*" >&2
    exit 1
}
reject() {
    local result=0
    invoke "$@" > "$tmp/out" 2> "$tmp/error" || result=$?
    [[ $result == 1 && -s "$tmp/error" ]] || fail "unexpected exit $result for $*"
}

# Self-test the trap before relying on it for a negative assertion.
result=0
env -i PATH="$tmp/shims" WF_SHIM_LOG="$tmp/probe" sprezzatura doctor || result=$?
[[ $result == 126 && -s "$tmp/probe" ]] || fail "the SDK shadow command did not run"

if command -v sha256sum >/dev/null; then
    digest=$(sha256sum < "$binary")
else
    digest=$(shasum -a 256 < "$binary")
fi
digest=${digest%% *}
invoke doctor > "$tmp/doctor"
grep -Fq '"python_required":false' "$tmp/doctor"
grep -Fq "\"binary_sha256\":\"$digest\"" "$tmp/doctor"
invoke demo --output "$tmp/scan" > "$tmp/demo"
grep -Fq '"status":"COMPLETE"' "$tmp/demo"
config="$tmp/scan/recipe.json"
run="$tmp/scan/replay"
reject run --config "$config" --output "$run" --unsupported-option 1
[[ ! -e "$run" ]] || fail "unknown option created output"
sed 's/sprezzatura-native-v1/unsupported-schema/' "$config" > "$tmp/scan/invalid.json"
reject run --config "$tmp/scan/invalid.json" --output "$run"
[[ ! -e "$run" ]] || fail "invalid recipe created output"
invoke run --config "$config" --output "$run" --iterations 0 > "$tmp/pause"
grep -Fq '"status":"PAUSED"' "$tmp/pause"
invoke resume --output "$run" > "$tmp/resumed"
invoke verify --output "$run" > "$tmp/verified"
grep -Fq '"status":"COMPLETE"' "$tmp/verified"
cmp "$tmp/scan/run/field/data/field.npy" "$run/field/data/field.npy"
cmp "$tmp/scan/run/render/receipt.json" "$run/render/receipt.json"

invoke mcp --root "$tmp/scan" > "$tmp/answers" <<'MCP'
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","clientInfo":{"name":"isolation","version":"1"},"capabilities":{}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"verify","arguments":{"output":"replay"}}}
MCP
grep -Fq '2025-06-18' "$tmp/answers"
grep -Fq 'COMPLETE' "$tmp/answers"
[[ ! -e "$tmp/called" ]] || fail "unexpected subprocess $(cat "$tmp/called")"
echo "Verified isolated CLI and MCP at $digest"
