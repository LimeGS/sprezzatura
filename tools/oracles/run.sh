#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
out="$root/build/oracles"
case ${1-} in
    oracle|schwarz_oracle)
        for arg in "${@:2}"; do
            if [[ "$arg" == --core || "$arg" == --core=* ]]; then
                exec "${CORE_PYTHON:-python3.12}" -I -B "$root/tools/oracles/$1.py" "${@:2}"
            fi
        done ;;
    oracle_test|amg_oracle|tiles_oracle|tile_probe|oracle_adapter) ;;
    *) echo "unknown oracle target" >&2; exit 2 ;;
esac
cmake -S "$root/tools/oracles" -B "$out" >&2
cmake --build "$out" --target "$1" --parallel 1 >&2
if [[ "$1" == oracle_adapter ]]; then
    printf '%s\n' "$out/liboracle_adapter.so"
    exit
fi
exec "$out/$1" "${@:2}"
