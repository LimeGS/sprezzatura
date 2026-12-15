#pragma once
/// @file
/// @brief Winding-surface network (atlas-mini-h backbone, U-Net decoder, winding heads).
#include "tensor.hpp"

namespace wf::nn {

/// Model maps of a batch of windows, on the backend.
struct WindingMaps {
    Tensor band;       ///< Surface logits [n, 1, d, h, w].
    Tensor normal;     ///< Surface normal [n, 3, d, h, w], not normalised.
    Tensor phase;      ///< Winding phase [n, 1, d, h, w].
    Tensor embedding;  ///< Same-winding embedding [n, c, ...] at the resolution of its head, not normalised.
};

class AtlasNet {
public:
    /// `weights` are the tensors of the winding model, with the "winding." and
    /// "_orig_mod." prefixes removed. `dilations` are the token refinement dilations of the checkpoint.
    AtlasNet(Backend& backend, const std::map<std::string, Array>& weights, const std::vector<int>& dilations);
    /// CT [n, 1, d, h, w] with sides that are multiples of 8; standardised here.
    WindingMaps forward(Tensor ct) const;
    std::size_t embedding_channels() const { return embed_out.out; }
    bool half_resolution_heads() const { return half_heads; }

private:
    struct Normed {  // convolution and a normalisation
        Layer conv;
        Buffer weight, bias;
    };
    struct Residual {  // dinovol embedding block
        Normed first, second, skip;
        std::array<int, 3> pool{1, 1, 1};
        bool project = false;
    };
    struct Block {  // decoder block
        Normed first, second;
        Layer skip;
        bool project = false;
    };
    struct Refine {
        Buffer weight1, bias1, weight2, bias2;
        Layer first, second;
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
    Buffer prefix, norm_weight, norm_bias;
    std::size_t prefix_tokens = 0, heads = 0;
    std::vector<Transformer> blocks;
    std::vector<Refine> refine;
    Normed tokens, skip2, skip1, skip0, token_ctx, normal_first;
    Layer up2, up1, up0, band, normal_out, embed_out, phase_out;
    Block bottom, block2, block1, block0, refine_block, embed_block, phase_block1, phase_block2;
    bool half_heads = false;

    Tensor embed_unit(const Normed& unit, const Tensor& x, Act act) const;
    Tensor reduce(const Normed& unit, const Tensor& x) const;
    Tensor block(const Block& block, const Tensor& x) const;
};

} // namespace wf::nn
