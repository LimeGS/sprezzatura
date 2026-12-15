// Compile one of the worker's shared numerical operations on both sides
// of an NVCC translation unit. A host flag passed to the driver fails here.
#include "../src/nn/kernels.hpp"

#ifdef __FAST_MATH__
#error "The worker requires strict floating-point semantics"
#endif

__global__ void encode_worker_sample(float value, std::uint16_t* result) {
    *result = wf::nn::op::to_bf16(value);
}

std::uint16_t encode_host_sample(float value) {
    return wf::nn::op::to_bf16(value);
}
