#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd -P)
case ${1:-} in
    check-matrix)
        (( $# <= 2 )) || exit 2
        exec bash "$root/tools/qualification/check_matrix.sh" "${2-$root/records}"
        ;;
    installed-proof|compare-gpus)
        # These probes exercise the installed Python verifier and historical Torch solver.
        exec "${PYTHON:-python3}" -I "$root/tools/qualification/qualification.py" "$@"
        ;;
esac
build=${QUALIFICATION_BUILD:-"$root/build/qualification"}
if [[ $build != /* ]]; then build=$PWD/$build; fi
make -s -j1 -C "$root" -f tools/qualification/qualification.mk BUILD="$build" all >&2
exec "$build/qualification" "$root" "$@"
