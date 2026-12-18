#!/usr/bin/env bash
# OPS-095. Inspect constructor events, including those after control transfer.
set -euo pipefail
source tools/qualification/native_profiles.sh
binary=/demo/sprezzatura
trace=$'  31:\tcalling init: /lib/libc.so.6\n  31:\ttransferring control: /demo/sprezzatura\n'
search=$'  31:\tfile=libpython.so [0]; needed by missing\n'
late=$'  31:\tcalling init: /lib/libzstd.so.1\n'
objects=$(initialized "$binary" reconstruction <<< "$trace$search$late$late")
[[ $objects == '["libc.so.6","libzstd.so.1"]' ]]

reject() {
    local error
    if error=$(initialized "$binary" "$1" <<< "$2" 2>&1); then
        echo "accepted invalid loader trace: $2" >&2
        exit 1
    fi
    [[ $error == *"$3"* ]]
}

for invalid in "" "$trace$trace" "${trace/demo/other}" "${trace/libc/libm}"; do
    reject solver "$invalid" 'missing or unexpected dynamic loader trace'
done
for lib in libpython3.12.so libtorch_cpu.so libc10.so libcupy.so libONNXRuntime.so; do
    for profile in solver reconstruction nn; do
        reject "$profile" "${trace}calling init: /lib/$lib" 'unexpected dependency'
    done
done
for lib in libcuda.so.1 libcudart.so.13 libcudnn.so libcublas.so libcudss.so libnvrtc.so libcusparse.so; do
    gpu="${trace}calling init: /lib/$lib"
    reject solver "$gpu" 'unexpected dependency'
    reject reconstruction "$gpu" 'unexpected dependency'
    objects=$(initialized "$binary" nn <<< "$gpu")
    [[ $objects == "[\"libc.so.6\",\"$lib\"]" ]]
done

if getconf GNU_LIBC_VERSION >/dev/null 2>&1; then
    work=$(mktemp -d)
    trap 'rm -rf -- "$work"' EXIT
    cd "$work"
    binary=/bin/bash
    profile=reconstruction
    run --noprofile --norc -c '[[ -v SPREZZATURA_NVML && -z $SPREZZATURA_NVML ]]'
fi
