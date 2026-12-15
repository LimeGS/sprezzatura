#pragma once
/// @file
/// @brief Layers shared by the winding-surface networks and the loader of their weights.
#include "tensor.hpp"

#include <map>

namespace wf::nn {

/// A convolution and the parameters of its normalisation.
struct Normed {
    Layer conv;
    Buffer weight, bias;
};

/// Decoder block: two normalised 3x3x3 convolutions and a skip, projected when the widths differ.
struct ResBlock {
    Normed first, second;
    Layer skip;
    bool project = false;
};

/// Reads layers by name from the tensors of a checkpoint.
class Loader {
public:
    Loader(Backend& backend, const std::map<std::string, Array>& weights, std::string model);
    Backend& b;
    void check(bool ok, const std::string& what) const;
    bool has(const std::string& name) const { return weights.count(name) > 0; }
    const Array& get(const std::string& name) const;
    Buffer vector(const std::string& name, std::size_t count) const;
    /// A convolution with an odd kernel and "same" padding.
    Layer conv(const std::string& name, std::array<int, 3> stride = {1, 1, 1}, int dilation = 1) const;
    /// A transposed convolution with kernel and stride two.
    Layer up(const std::string& name) const;
    /// A linear layer as a convolution over the token axis.
    Layer linear(const std::string& name) const;
    Normed normed(const std::string& convolution, const std::string& norm,
                  std::array<int, 3> stride = {1, 1, 1}) const;
    /// `name`.first, .norm_first, .second, .norm_second and the optional .skip.
    ResBlock block(const std::string& name) const;
    /// The weight [out, in] and the optional bias of a 1x1x1 convolution, for Backend::project.
    std::pair<Buffer, Buffer> projection(const std::string& name, std::size_t in, std::size_t out) const;

private:
    const std::map<std::string, Array>& weights;
    std::string model;
};

/// Convolution, group normalisation over eight groups and SiLU.
Tensor conv_norm_silu(Backend& b, const Normed& unit, const Tensor& x);
/// silu(norm(conv(silu(norm(conv(x))))) + skip(x))
Tensor residual(Backend& b, const ResBlock& block, const Tensor& x);

} // namespace wf::nn
