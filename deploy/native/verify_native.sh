#!/bin/sh
# Run in the offline Linux image. Never execute a file to establish its identity.
set -eu

fail() {
    echo "unexpected $*" >&2
    exit 1
}

variant=$1
prefix=$2
receipts=$3

verify() {
    file=$prefix/$1
    receipt=$receipts/$2.sha256
    [ -f "$file" ] && [ "$(/usr/bin/realpath -e -- "$file")" = "$file" ] ||
        fail "native file: $file"
    [ -f "$receipt" ] && [ ! -L "$receipt" ] || fail "receipt: $receipt"
    actual=$(/usr/bin/sha256sum -- "$file")
    expected=$(/usr/bin/cat "$receipt")
    if [ "$variant" = worker ]; then
        [ "$expected  $file" = "$actual" ] || fail "worker digest: $file"
        printf '%s\n' "$actual"
    else
        [ "$expected" = "$actual" ] || fail "native digest: $file"
        printf '%s\n' "${actual%% *}"
    fi
}

case "$variant" in
    worker)
        [ -x "$prefix/bin/sprezzatura" ] || fail "worker executable"
        verify bin/sprezzatura engine
        exit 0 ;;
    cpu|cuda) ;;
    *) fail "runtime variant" ;;
esac

[ "$(command -v sprezzatura-native)" = "$prefix/bin/sprezzatura-native" ] &&
    [ -x "$prefix/bin/sprezzatura-native" ] || fail "native executable"
verify bin/sprezzatura-native sprezzatura-native
[ "${WF_SOLVER_LIBRARY:-}" = "$prefix/lib/libwf_solver.so" ] || fail "WF_SOLVER_LIBRARY"
verify lib/libwf_solver.so libwf_solver
verify lib/libwf_ct.so libwf_ct
if [ "$variant" = cuda ]; then
    [ "${WF_CUDA_LIBRARY:-}" = "$prefix/lib/libwf_cuda.so" ] || fail "WF_CUDA_LIBRARY"
    verify lib/libwf_cuda.so libwf_cuda
fi
