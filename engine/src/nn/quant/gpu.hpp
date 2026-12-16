#pragma once
#include "tensor.hpp"

namespace wf::nn::gpu {
// Call after selecting the CUDA backend. Weights include the SmoothQuant multiplier.
// An empty handle or output selects the caller's emulated path.
std::shared_ptr<void> prepare(const Array& weight, const std::string& format, float weight_clip,
                              float activation_clip, const std::vector<float>& smooth);
Tensor apply(const std::shared_ptr<void>& packed, const Layer& layer, const Tensor& x);
} // namespace wf::nn::gpu
