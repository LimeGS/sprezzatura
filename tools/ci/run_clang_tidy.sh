#!/usr/bin/env bash
# Audit the selected translation units without executing compilation database text.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd -P)
build='' scope=hardened tidy=''
jobs=$(getconf _NPROCESSORS_ONLN)
if ((jobs > 4)); then jobs=4; fi
files=()
usage='run_clang_tidy.sh --build DIR [--jobs N] [--clang-tidy EXE] [--scope hardened|all] [--files PATH ...]'
while (($#)); do
    case $1 in
        --build=*|--jobs=*|--scope=*|--clang-tidy=*|--files=*)
            set -- "${1%%=*}" "${1#*=}" "${@:2}" ;;
    esac
    case $1 in
        --build) build=${2:?}; shift 2 ;;
        --jobs) jobs=${2:?}; shift 2 ;;
        --scope) scope=${2:?}; shift 2 ;;
        --clang-tidy) tidy=${2:?}; shift 2 ;;
        --files)
            shift
            while (($#)) && [[ $1 != -* ]]; do files+=("$1"); shift; done ;;
        --help|-h) echo "$usage"; exit ;;
        *) echo "$usage" >&2; exit 2 ;;
    esac
done
if [[ -z $build || ! $jobs =~ ^-?[0-9]{1,9}$ || ! $scope =~ ^(all|hardened)$ ]]; then
    echo "$usage" >&2
    exit 2
fi
if [[ $jobs == -* ]] || ((10#$jobs == 0)); then jobs=1; else jobs=$((10#$jobs)); fi
config=$root/.clang-tidy
db=$build/compile_commands.json
[[ -f $config ]] || { echo "Missing $config" >&2; exit 1; }
[[ -f $db ]] || { echo "Missing $db (configure CMake with -DCMAKE_EXPORT_COMPILE_COMMANDS=ON)" >&2; exit 1; }
candidates=(clang-tidy clang-tidy-18 clang-tidy-19 clang-tidy-17)
if [[ -n $tidy ]]; then candidates=("$tidy"); fi
for bin in "${candidates[@]}"; do
    if tidy=$(type -P -- "$bin"); then break; fi
done
[[ -n $tidy ]] || { echo "clang-tidy executable not found in PATH" >&2; exit 1; }
if [[ $tidy != /* ]]; then tidy=$PWD/$tidy; fi
tmp=$(mktemp -d "${TMPDIR:-/tmp}/spz-tidy-XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
tmp=$(realpath "$tmp")
c++ -std=c++20 "$root/tools/ci/compile_commands.cpp" -o "$tmp/prepare"
"$tmp/prepare" "$root" "$db" "$tmp/compile_commands.json" "$scope" "${files[@]}" > "$tmp/targets"
mapfile -d '' -t targets < "$tmp/targets"
total=$((${#targets[@]} / 2))
((total > 0)) || { echo "No audited C++ translation units matched in compile_commands.json" >&2; exit 1; }

cd "$root"
declare -A active=()
declare -a failures=()
done_count=0
finish_one() {
    local pid rc index label
    if wait -n -p pid; then rc=0; else rc=$?; fi
    index=${active[$pid]}
    unset 'active[$pid]'
    label=${targets[2*index]}
    ((++done_count))
    if ((rc)); then
        failures[index]=$rc
        echo "[$done_count/$total] FAIL $label"
    elif ((done_count % 10 == 0 || done_count == total)); then
        echo "[$done_count/$total] clean ($label)"
    fi
}
for ((i=0; i<total; ++i)); do
    "$tidy" -p "$tmp" "--config-file=$config" '--warnings-as-errors=*' --quiet \
        --extra-arg=-Wno-unknown-warning-option --extra-arg=-Wno-float-conversion \
        --extra-arg=-Wno-overlength-strings "${targets[2*i+1]}" > "$tmp/log.$i" 2>&1 &
    active[$!]=$i
    if ((${#active[@]} >= jobs)); then finish_one; fi
done
while ((${#active[@]})); do finish_one; done
if ((${#failures[@]})); then
    for i in "${!failures[@]}"; do
        echo "[FAIL] ${targets[2*i]} (exit ${failures[i]})" >&2
        cat "$tmp/log.$i" >&2
    done
    echo "clang-tidy failed on ${#failures[@]}/$total translation units" >&2
    exit 1
fi
echo "[PASS] clang-tidy checked $total translation units (0 diagnostics)"
