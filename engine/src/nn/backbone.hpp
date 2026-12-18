#pragma once
/// @file
/// @brief DINOvol backbone of the winding-surface networks: convolutional patch embedding and transformer.
#include "layers.hpp"

namespace wf::nn {

/// Output of the backbone for a batch of standardised windows.
struct Features {
    Tensor tokens;              ///< Normalised patch tokens as a grid [n, width, d/8, h/8, w/8].
    std::vector<Tensor> skips;  ///< Embedding features at full, half and quarter resolution.
};

class Backbone {
public:
    /// `prefix` is the name of the backbone in the checkpoint, with its final dot.
    Backbone(const Loader& load, const std::string& prefix, bool v3);
    /// One entry of the Compass rotary mixing matrix, in the checkpoint's precision.
    static double hartley(std::size_t pairs, std::size_t row, std::size_t column, bool v3);
    /// `x` is [n, 1, d, h, w], standardised, with sides that are multiples of 8.
    Features forward(const Tensor& x) const;
    std::size_t width() const { return final_proj.out; }
    /// Channels of the skips at full, half and quarter resolution.
    std::array<std::size_t, 3> skip_channels() const { return skip_widths; }

private:
    struct Residual {
        Normed first, second, skip;
        std::array<int, 3> pool{1, 1, 1};
        bool project = false;
    };
    struct Transformer {
        Buffer norm1_weight, norm1_bias, norm2_weight, norm2_bias, q_weight, k_weight, gamma1, gamma2;
        Layer qkv, proj, fc1, fc2;
        Rotary rotary;
    };
    Backend& b;
    Normed stem;
    std::vector<std::vector<Residual>> embed;
    Layer final_proj;
    Buffer prefix_values, norm_weight, norm_bias;
    std::size_t prefix_tokens = 0;
    std::array<std::size_t, 3> skip_widths{};
    std::vector<Transformer> blocks;

    Tensor embed_unit(const Normed& unit, const Tensor& x, Act act) const;
};

} // namespace wf::nn
