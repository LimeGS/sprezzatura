#!/usr/bin/env bash
# Build and run an independent native oracle.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
out="$root/build/oracles"
case ${1-} in
    oracle|schwarz_oracle|oracle_test|amg_oracle|tiles_oracle|tile_probe) ;;
    *) echo "unknown oracle target" >&2; exit 2 ;;
esac
cmake -S "$root/tools/oracles" -B "$out" >&2
cmake --build "$out" --target "$1" --parallel 1 >&2
exec "$out/$1" "${@:2}"
