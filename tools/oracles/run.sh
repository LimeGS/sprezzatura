#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
out="$root/build/oracles"
case ${1-} in
    oracle|schwarz_oracle|oracle_test|amg_oracle|tiles_oracle|tile_probe) ;;
    *) echo "unknown oracle target" >&2; exit 2 ;;
esac
cmake -S "$root/tools/oracles" -B "$out" >&2
cmake --build "$out" --target "$1" --parallel 1 >&2
if [[ $1 == oracle || $1 == schwarz_oracle ]]; then
    native=()
    args=("${@:2}")
    for ((i=0; i<${#args[@]}; ++i)); do
        case ${args[i]} in
            --core) ((++i)); [[ -n ${args[i]-} ]] || exit 2 ;;
            --core=*) ;;
            *) native+=("${args[i]}") ;;
        esac
    done
    if (( ${#native[@]} != ${#args[@]} )); then
        "$out/$1" "${native[@]}" >/dev/null
        export ORACLE_PYTHON=${ORACLE_PYTHON:-${CORE_PYTHON:-python3.12}}
        exec bash "$root/tools/oracles/replay.sh" "$@"
    fi
fi
exec "$out/$1" "${@:2}"
