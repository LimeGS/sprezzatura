#!/usr/bin/env bash
set -euo pipefail

binary=${1:?expected path to sprezzatura}
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
parent=$(cd "$temp" && pwd -P)
root=$parent/work
"$binary" demo --output "$root" > /dev/null
ln -s "$root" "$parent/link"
ln -s "$root/recipe.json" "$root/link.json"
ln -s "$parent" "$root/out"
cp "$root/recipe.json" "$parent/outside.json"
if "$binary" mcp --root "$parent/link" < /dev/null > /dev/null 2>&1; then
    echo "MCP followed symlink root" >&2
    exit 1
fi

initialize='{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","clientInfo":{"name":"test","version":"1"},"capabilities":{}}}'
initialized='{"jsonrpc":"2.0","method":"notifications/initialized"}'
"$binary" mcp --root "$root" > "$parent/answers" <<EOF
{"jsonrpc":"2.0","id":0,"method":"tools/list"}
$initialize
$initialized
{"jsonrpc":"2.0","id":"test","method":"ping"}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"doctor"}}
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"plan","arguments":{"config":"recipe.json"}}}
{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"run","arguments":{"config":"recipe.json","output":"second","until":"prepare"}}}
{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"status","arguments":{"output":"second"}}}
{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"resume","arguments":{"output":"second","iterations":1000}}}
{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"verify","arguments":{"output":"second","chunk":3}}}
EOF
check() {
    if [[ "$1" != *"$2"* ]]; then
        printf 'Expected %s, got %s\n' "$2" "$1" >&2
        exit 1
    fi
}
read_answers() {
    answers=()
    while IFS= read -r response; do answers+=("$response"); done < "$parent/answers"
}
read_answers
[[ ${#answers[@]} == 10 ]]
check "${answers[0]}" '"code":-32600'
check "${answers[1]}" '"protocolVersion":"2025-06-18"'
check "${answers[2]}" '"id":"test"'
for tool in plan run resume verify status doctor resources-inspect logs monitor report extract-sheet multi-turn reconstruct benchmark; do
    check "${answers[3]}" "\"name\":\"$tool\""
done
check "${answers[4]}" 'C++20'
check "${answers[5]}" PLANNED
check "${answers[6]}" PAUSED
check "${answers[7]}" PAUSED
check "${answers[8]}" COMPLETE
check "${answers[9]}" COMPLETE
check "${answers[9]}" global_converged
[[ -d "$root/second/render/data/tifxyz" ]]

mkdir "$root/bad"
printf '{"base":"%s","recipe":{}}\n' "$parent" > "$root/bad/RUN.json"
printf '{"merge":{"tiles":[{"field":{"path":"%s"}}]}}\n' "$parent/outside.json" > "$root/escape.json"
printf '{"ct":"out/outside.json"}\n' > "$root/symlink.json"
printf '{"solver":{"device":"cuda:0"}}\n' > "$root/gpu.json"
"$binary" mcp --root "$root" > "$parent/answers" <<EOF
$initialize
$initialized
invalid
{"jsonrpc":"2.0","id":1,"id":2,"method":"ping"}
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"fetch-zarr"}}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"plan","arguments":{"config":"../outside.json"}}}
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"plan","arguments":{"config":"link.json"}}}
{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"plan","arguments":{"config":"escape.json"}}}
{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"plan","arguments":{"config":"symlink.json"}}}
{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"plan","arguments":{"config":"gpu.json"}}}
{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"run","arguments":{"config":"recipe.json","output":"out/sibling"}}}
{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"resume","arguments":{"output":"bad"}}}
{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"status","arguments":{"output":"second","iterations":0}}}
{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"run","arguments":{"config":"recipe.json","output":"$parent/sibling"}}}
{"jsonrpc":"2.0","method":"tools/call","params":{"name":"run","arguments":{"config":"recipe.json","output":"notification"}}}
{"jsonrpc":"2.0","id":12,"method":"ping"}
EOF
read_answers
[[ ${#answers[@]} == 14 && ! -e "$root/notification" && ! -e "$parent/sibling" ]]
check "${answers[1]}" '-32700'
check "${answers[2]}" '-32700'
check "${answers[3]}" '-32602'
for i in {4..12}; do check "${answers[i]}" '"isError":true'; done
check "${answers[6]}" 'path outside MCP root'
check "${answers[7]}" 'symlink'
check "${answers[8]}" 'requires CPU'
check "${answers[10]}" 'path outside MCP root'
check "${answers[13]}" '"result":{}'

# Validate a nested pair descriptor before parsing or hashing the recipe.
printf '{"fibres":{"fibre_pairs":{"path":"%s"}}}\n' "$parent/outside.json" > "$root/pairs.json"
"$binary" mcp --root "$root" > "$parent/answers" <<EOF
$initialize
$initialized
{"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"plan","arguments":{"config":"pairs.json"}}}
EOF
read_answers
check "${answers[1]}" 'path outside MCP root'

# Verify newly exposed local offline MCP tools and tightened surface_cuda/online preflight.
printf '{"schema":"sprezzatura-sheet-extract-v1","surface_cuda":"/tmp/evil.so"}\n' > "$root/surf_cuda.json"
printf '{"schema":"sprezzatura-sheet-extract-v1","online":true}\n' > "$root/online_es.json"
"$binary" mcp --root "$root" > "$parent/answers" <<EOF
$initialize
$initialized
{"jsonrpc":"2.0","id":14,"method":"tools/call","params":{"name":"resources-inspect"}}
{"jsonrpc":"2.0","id":15,"method":"tools/call","params":{"name":"hash","arguments":{"source":"ct.npy"}}}
{"jsonrpc":"2.0","id":16,"method":"tools/call","params":{"name":"extract-sheet","arguments":{"config":"surf_cuda.json","output":"es_gpu"}}}
{"jsonrpc":"2.0","id":17,"method":"tools/call","params":{"name":"extract-sheet","arguments":{"config":"online_es.json","output":"es_online"}}}
EOF
read_answers
[[ ${#answers[@]} == 5 ]]
check "${answers[1]}" '"isError":false'
check "${answers[1]}" 'threads'
check "${answers[2]}" '"isError":false'
check "${answers[2]}" 'sha256'
check "${answers[3]}" '"isError":true'
check "${answers[3]}" 'CUDA'
check "${answers[4]}" '"isError":true'
check "${answers[4]}" 'offline'

# An oversized message is discarded exactly once and the next request works.
{
    printf '%1048577s\n' x
    printf '%s\n' '{"jsonrpc":"2.0","id":5,"method":"ping"}'
} | "$binary" mcp --root "$root" > "$parent/answers"
read_answers
[[ ${#answers[@]} == 2 ]]
check "${answers[0]}" 'Message too large'
check "${answers[1]}" '"id":5'
