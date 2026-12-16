#pragma once
#include "tensor.hpp"

namespace wf::nn::gpu {
// [peak, current] bytes of the CUDA pool associated with a CUDA convolution.
std::array<std::size_t,2> pool_usage(const Layer& layer);
// Call after selecting the CUDA backend. Weights include the SmoothQuant multiplier.
// An empty handle or output selects the caller's emulated path.
std::shared_ptr<void> prepare(const Array& weight, const std::string& format, float weight_clip,
                              float activation_clip, const std::vector<float>& smooth);
/// Attach pre-encoded, bias-free weights to a fresh layer. Borrow the stem's
/// CUDA allocator without allocating a second BF16 copy or a fallback filter.
std::shared_ptr<void> prepare_codes(Layer& layer, const Layer& stem, bool four, float clip,
                                    const std::vector<std::uint8_t>& codes, const std::vector<float>& factor,
                                    const std::vector<float>& smooth, const std::vector<std::uint8_t>& sf);
Tensor apply(const std::shared_ptr<void>& packed, const Layer& layer, const Tensor& x);
} // namespace wf::nn::gpu
