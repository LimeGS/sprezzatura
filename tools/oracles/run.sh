#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
out="$root/build/oracles"
cmake -S "$root/tools/oracles" -B "$out" >&2
cmake --build "$out" --target "$1" --parallel 1 >&2
exec "$out/$1" "${@:2}"
