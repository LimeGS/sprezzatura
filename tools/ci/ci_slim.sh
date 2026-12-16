#!/usr/bin/env bash
# Reuse the pinned kernel sources and wheel layout of the direct SLIM oracle.
set -euo pipefail
build=${1:?build directory}
prefix=${2:?CUDA 12.8 wheel root}
src=engine/backends/cuda/slim
kernel=components/cli/src/winding_field/flattening/slim_cuda.cu
sha256sum --check --strict <<EOF
5049cd17b41c22314fe96cffd3604ba06e7696ff73ae5e2a047a7c59b9ecdd86  $kernel
1143e72ec1e22bb08f4b69d8e2ea6981928177ec3ed44eabe88f2b02acb1b484  $src/reduce.cu
EOF
{
    printf 'constexpr char wf_slim_kernels[] = R"wf_probe('
    cat "$kernel"
    printf '\n'
    cat "$src/reduce.cu"
    printf ')wf_probe";\n'
} > "$build/wf_slim_kernels.h"
c++ -std=c++20 -O2 -fno-fast-math -ffp-contract=off -fPIC -shared \
    -I"$build" -I"$prefix/cuda_runtime/include" -I"$prefix/cuda_nvcc/include" \
    -I"$prefix/cuda_nvrtc/include" -I"$prefix/cu12/include" \
    "$src"/{step,solver,factor}.cpp "$prefix/cu12/lib/libcudss.so.1" \
    "$prefix/cuda_nvrtc/lib/libnvrtc.so.12" "$prefix/cuda_runtime/lib/libcudart.so.12" \
    -l:libcuda.so.1 -Wl,-z,defs -o "$build/libwf_cudss.so"
sha256sum "$build/libwf_cudss.so"
"$build/engine/tests/workflow_slim_cpu_test" --cudss "$build/libwf_cudss.so"
# Exercise the exact plugin just tested through the native volume CLI. The
# extended runner retains this log, while the large products stay in scratch.
volume=$(mktemp -d "$build/slim-replay.XXXXXXXX")
bash tests/scripts/native-slim-volume.sh "$build/sprezzatura" "$build/libwf_cudss.so" "$volume/products"
for sheet in sheet-0000 sheet-0001; do
    cat "$volume/products/run/products/$sheet/flatten/receipt.json"
    cat "$volume/products/fresh/products/$sheet/flatten/receipt.json"
    cat "$volume/products/run/products/$sheet/render/receipt.json"
    cat "$volume/products/fresh/products/$sheet/render/receipt.json"
    cat "$volume/products/$sheet.json"
done
cat "$volume/products/verified.json"
cat "$volume/products/fresh.json"
