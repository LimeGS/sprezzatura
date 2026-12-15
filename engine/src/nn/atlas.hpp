#pragma once
/// @file
/// @brief Winding-surface network (atlas-mini-h backbone, U-Net decoder, winding heads).
#include "backbone.hpp"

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
    AtlasNet(const Loader& load, const std::vector<int>& dilations);
    /// CT [n, 1, d, h, w] with sides that are multiples of 8; standardised here.
    WindingMaps forward(Tensor ct) const;
    std::size_t embedding_channels() const { return embed_out.out; }
    bool half_resolution_heads() const { return half_heads; }

private:
    struct Refine {
        Buffer weight1, bias1, weight2, bias2;
        Layer first, second;
    };
    Backend& b;
    Backbone backbone;
    std::vector<Refine> refine;
    Normed tokens, skip2, skip1, skip0, token_ctx, normal_first;
    Layer up2, up1, up0, band, normal_out, embed_out, phase_out;
    ResBlock bottom, block2, block1, block0, refine_block, embed_block, phase_block1, phase_block2;
    bool half_heads = false;
};

} // namespace wf::nn
