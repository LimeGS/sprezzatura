#pragma once
/// @file
/// @brief Winding-surface network ("Atlas Surface"): DINOvol backbone, trilinear decoder,
/// band and orientation heads, coarse-to-fine phase and its pooled phasor refinement.
///
/// Guide: docs/guides/field/native-networks.md
#include "backbone.hpp"
#include "quant/surface_input.hpp"

#include <numeric>

namespace wf::nn {

/// Model maps of a batch of cubes. Every map is float32.
struct SurfaceMaps {
    Tensor band;         ///< Surface logits [n, 1, s, s, s].
    Tensor orientation;  ///< Orientation tensor [n, 5, s, s, s]: q_zz, q_yy, q_zy, q_zx, q_yx.
    Tensor phase;        ///< Refined winding phase in turns [n, 1, s, s, s]; sheets lie at its integers.
    Tensor coarse;       ///< Aligned phase before the refinement, at half resolution.
};

class SurfaceNet {
public:
    /// `load` reads the weights of the model on the backend of the activations.
    /// `exact` is a float32 backend on the same device for the phase refinement;
    /// it may be the backend of `load`. `grid` and `turns` come from the checkpoint record.
    SurfaceNet(const Loader& load, Backend& exact, const std::map<std::string, Array>& weights, std::size_t grid,
               float turns, quant::SurfaceInput input);
    /// `ct` holds raw CT values [n, 1, s, s, s] of cubes with a side that is a multiple of
    /// `multiple()` and at least `least()`. Keep the original CT for the foreground mask.
    SurfaceMaps forward(const Tensor& ct) const;
    std::size_t multiple() const { return std::lcm(grid, std::size_t(8)); }
    std::size_t least() const { return 2*grid; }

private:
    struct Projection {
        Buffer weight, bias;
    };
    Backend &b, &fine;
    quant::SurfaceInput scale;
    Backbone backbone;
    Normed tokens, proj24, skip2, proj48, skip1, proj96, skip0, orientation_first;
    ResBlock bottom1, bottom2, block48, block96, block192, e0, e1, u0;
    Projection band, orientation, phi24, delta48, delta96, knots;
    std::vector<float> cue_weight, cue_bias;  // projection of the decoder features to the learned cues
    Buffer cue_weight_dev, cue_bias_dev;
    std::size_t grid, cues = 0;
    float turns;

    std::vector<float> refinement_input(const std::vector<float>& pooled, const std::vector<float>& coarse,
                                        std::size_t samples, std::size_t channels) const;
};

} // namespace wf::nn
