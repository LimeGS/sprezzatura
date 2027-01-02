#!/usr/bin/env bash
# Collect GCC gcov line coverage across engine/ and apps/native/.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd -P)
build='' gcov='' output='' minimum=0
usage='run_coverage.sh --build DIR [--gcov EXE] [--min-line-coverage PERCENT] [--json-out PATH]'
while (($#)); do
    case $1 in
        --build=*|--gcov=*|--json-out=*|--min-line-coverage=*)
            set -- "${1%%=*}" "${1#*=}" "${@:2}" ;;
    esac
    case $1 in
        --build) build=${2:?}; shift 2 ;;
        --gcov) gcov=${2:?}; shift 2 ;;
        --json-out) output=${2:?}; shift 2 ;;
        --min-line-coverage) minimum=${2:?}; shift 2 ;;
        --help|-h) echo "$usage"; exit ;;
        *) echo "$usage" >&2; exit 2 ;;
    esac
done
[[ -n $build ]] || { echo "$usage" >&2; exit 2; }
build=$(realpath -- "$build")
tmp=$(mktemp -d "${TMPDIR:-/tmp}/spz-coverage-XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
tmp=$(realpath "$tmp")
find "$build" -type f -name '*.gcda' ! -path '*engine/tests*' ! -path '*engine/fuzz*' \
    -print0 | LC_ALL=C sort -z > "$tmp/objects"
mapfile -d '' -t objects < "$tmp/objects"
if ((${#objects[@]} == 0)); then
    echo "No .gcda execution data found under $build; run CTest before coverage report" >&2
    exit 1
fi
candidates=(gcov gcov-13 gcov-12)
if [[ -n $gcov ]]; then candidates=("$gcov"); fi
for bin in "${candidates[@]}"; do
    if gcov=$(type -P -- "$bin"); then break; fi
done
[[ -n $gcov ]] || { echo "gcov executable not found in PATH" >&2; exit 1; }
if [[ $gcov != /* ]]; then gcov=$PWD/$gcov; fi
c++ -std=c++20 "$root/tools/ci/coverage.cpp" -o "$tmp/coverage"

# Keep one frame per object, including empty coverage units. Reject a truncated stream.
(
    cd "$build"
    for object in "${objects[@]}"; do
        "$gcov" --json-format --stdout "$object"
        printf '\0'
    done
) | "$tmp/coverage" "$root" "${gcov##*/}" "${#objects[@]}" "$minimum" "$output"
