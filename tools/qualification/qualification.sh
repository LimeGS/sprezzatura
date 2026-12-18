#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd -P)
case ${1:-} in
    check-matrix)
        (( $# <= 2 )) || exit 2
        exec bash "$root/tools/qualification/check_matrix.sh" "${2-$root/records}"
        ;;
    installed-proof)
        shift
        exec bash "$root/tools/qualification/installed_proof.sh" "$@"
        ;;
esac
build=$(realpath -m -- "${QUALIFICATION_BUILD:-$root/build/qualification}")
# Keep OUT separate from the build directory and all files the build creates.
output=
for ((i=1; i<=$#; i++)); do
    case ${!i} in
        --output) i=$((i+1)); output=${!i-} ;;
        --output=*) output=${!i#*=} ;;
    esac
done
if [[ -n $output ]]; then
    output=$(realpath -m -- "$output")
    if [[ $build == "$output" || $build == "$output/"* || $output == "$build/"* ]]; then
        build=$(mktemp -d)
        trap 'rm -rf -- "$build"' EXIT
    fi
fi
make -s -j1 -C "$root" -f tools/qualification/qualification.mk BUILD="$build" all >&2
if [[ ${1:-} == compare-gpus ]]; then
    (( $# == 1 )) || exit 2
    work=$(mktemp -d)
    trap 'rm -rf -- "$work"' EXIT
    "$build/qualification" "$root" compare-gpus "$work"
    exit
fi
"$build/qualification" "$root" "$@"
