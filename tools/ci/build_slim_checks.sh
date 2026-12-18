#!/usr/bin/env bash
# Linux, LP64 LAPACK. No CUDA headers, device discovery or Python environment.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=${1:?usage: build_slim_checks.sh BUILD_DIRECTORY}
src=engine/backends/cuda/slim
sha256sum --check --strict <<EOF
5049cd17b41c22314fe96cffd3604ba06e7696ff73ae5e2a047a7c59b9ecdd86  $src/slim_cuda.cu
1143e72ec1e22bb08f4b69d8e2ea6981928177ec3ed44eabe88f2b02acb1b484  $src/reduce.cu
EOF
mkdir -p "$out"
compiler=("${CXX:-c++}" -std=c++20 -O2 -fno-fast-math -ffp-contract=off -pthread
          -Wall -Wextra -Wpedantic -Werror -I"$src")
objects=()
for file in tools/oracles/common.cpp tools/ci/{direct_slim,bench_slim_direct,check_cudss_direct,check_slim_cuda}.cpp; do
    object="$out/${file##*/}.o"
    "${compiler[@]}" -c "$file" -o "$object"
    objects+=("$object")
done
libs=("${objects[@]}" -lcrypto -l:liblapack.so.3 -ldl)
"${compiler[@]}" tools/ci/slim_main.cpp "${libs[@]}" -o "$out/slim-check"
"${compiler[@]}" tests/unit/slim_cuda_check_test.cpp tests/integration/cudss_host.cpp \
    "$src/solver.cpp" "${libs[@]}" -o "$out/slim-test"
TMPDIR="$out" OPENBLAS_NUM_THREADS=1 "$out/slim-test"
# These guards must fail before discovery or loading a plugin, even on a GPU host.
if error=$(WINDING_SLIM_BACKEND=cuda "$out/slim-check" planar --candidate /missing --candidate-sha256 bad); then
    exit 1
fi
[[ $error == *"unset WINDING_SLIM_BACKEND"* ]]
if error=$("$out/slim-check" profile --candidate /missing); then exit 1; fi
[[ $error == *"missing path or digest"* ]]
