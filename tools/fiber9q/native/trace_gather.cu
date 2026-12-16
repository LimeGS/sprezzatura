// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace f9trace {
namespace {

__global__ void gather(const float* logits, std::size_t volume, const float* indices,
                       std::size_t count, float* sampled) {
    const auto i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= count) return;
    const auto index = __float_as_uint(indices[i]);
    for (unsigned c = 0; c < 13; ++c) sampled[c*count+i] = logits[(c+3)*volume+index];
}

} // namespace

void gather_gpu(const float* logits, std::size_t volume, const float* indices,
                std::size_t count, float* sampled) {
    gather<<<unsigned((count+255)/256),256>>>(logits,volume,indices,count,sampled);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("CUDA auxiliary gather: ")+cudaGetErrorString(status));
}

} // namespace f9trace
