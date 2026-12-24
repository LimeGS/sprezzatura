#pragma once
/// @file
/// @brief Tensors and the operations a network backend provides.
///
/// Guide: docs/guides/field/native-networks.md

#include "pth.hpp"
#include "wf/ridge.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace wf::nn {

/// Samples, channels and three spatial sizes. Tokens are a tensor with d = h = 1.
struct Shape {
    std::size_t n = 1, c = 1, d = 1, h = 1, w = 1;
    std::size_t voxels() const { return d*h*w; }
    std::size_t count() const { return n*c*voxels(); }
    bool operator==(const Shape&) const = default;
};

enum class Act { none, relu, leaky, silu };

/// Activations on the backend. `half` marks bfloat16 storage and `last` the
/// channel-last order. Graph code treats both as opaque.
struct Tensor {
    Shape shape;
    std::shared_ptr<void> data;
    bool half = false, last = false;
};

/// A plain float32 or float64 buffer on the backend, in C order.
struct Buffer {
    std::shared_ptr<void> data;
    std::size_t count = 0;
};

/// A convolution or a transposed convolution with its weights on the backend.
struct Layer {
    std::shared_ptr<void> state;
    std::size_t in = 0, out = 0;
    std::array<int, 3> kernel{1, 1, 1}, stride{1, 1, 1}, pad{0, 0, 0}, dilation{1, 1, 1};
    bool transposed = false;
    // Checkpoint path, without group prefix or trailing .weight.
    std::string precision_name;
};

/// The rotary position code of one attention layer: mixed frequencies
/// [heads, pairs, 3] in D, H, W order of the token grid.
struct Rotary {
    Buffer frequencies;
    std::size_t heads = 0, pairs = 0, prefix = 0;
    std::array<std::size_t, 3> grid{1, 1, 1};
};

/// Limits of the ridge node measurement. Lengths are samples.
struct RidgeMeasure {
    float smooth = 1, tangent_sigma = 2, slab_sigma = 6, slab_ratio = 2, min_strength = .25f;
    float contact = 5.2f, bump = .12f, fused = 1.5f;
    bool weak_normal = true;  ///< Keep nodes whose slab tensor fails the ratio, with that weak normal.
    double* margin_risk = nullptr;  ///< Optional window risk on the host, measured alongside the ridge nodes.
};

/// Field-node arrays of one winding-surface window. Arrays are in Z, Y, X order.
struct WindingNodes {
    std::array<std::size_t, 3> nodes{};
    std::vector<float> surface_prob, normal_xyz, phase;
    std::vector<double> grad_phi_xyz;
    std::vector<std::uint16_t> embedding;  ///< float16 bits, [Z, Y, X, C]
    std::size_t channels = 0;
    bool finite = true;
};

class Backend {
public:
    virtual ~Backend() = default;
    // Optional named operation hook for calibration and precision profiles.
    std::function<Tensor(const Layer&, const Tensor&)> benchmark_dispatch;
    Tensor benchmark_apply(const Layer& layer, const Tensor& x) {
        if (benchmark_dispatch) return benchmark_dispatch(layer, x);
        return apply(layer, x);
    }
    virtual std::string describe() const = 0;

    // Parameters.
    virtual Layer convolution(const Array& weight, const Array* bias, std::array<int, 3> stride,
                              std::array<int, 3> pad, bool transposed, std::array<int, 3> dilation = {1, 1, 1}) = 0;
    virtual Buffer floats(const std::vector<float>& values) = 0;

    // Data in and out.
    virtual Tensor bytes(Shape shape, const std::uint8_t* data) = 0;  ///< uint8 samples, c == 1
    virtual Tensor upload(Shape shape, const float* data) = 0;        ///< NCDHW float32
    virtual std::vector<float> download(const Tensor& x) = 0;         ///< NCDHW float32
    /// NCDHW float32 values kept as float32 and channel-first in every storage mode.
    virtual Tensor exact(Shape shape, const float* data) = 0;

    // Network operations.
    virtual Tensor apply(const Layer& layer, const Tensor& x) = 0;
    /// Subtracts the mean of each sample and divides by its unbiased deviation, at least `floor`.
    virtual void standardise(Tensor& x, float floor) = 0;
    /// WSM v3: population statistics of nonzero CT per cube. Padding stays zero.
    virtual void zscore_nonzero(Tensor& x) = 0;
    /// Group normalisation with an affine map and an activation. One group per channel is instance normalisation.
    /// With `residual`, x = act(normalised x + residual) in one pass; `residual` has the shape and storage of x.
    virtual void group_norm(Tensor& x, std::size_t groups, const Buffer& weight, const Buffer& bias, float eps,
                            Act act, float slope = 0, const Tensor* residual = nullptr) = 0;
    /// Normalisation over the channels of each position, with an optional residual as in `group_norm`.
    virtual void channel_norm(Tensor& x, const Buffer& weight, const Buffer& bias, float eps, Act act,
                              const Tensor* residual = nullptr) = 0;
    /// Qual stores the affine result in the activation precision before adding the skip.
    virtual void instance_norm_add(Tensor& x, const Buffer& weight, const Buffer& bias, float eps,
                                   const Tensor& skip, float slope) {
        group_norm(x, x.shape.c, weight, bias, eps, Act::none);
        add(x, skip, {}, Act::leaky, slope);
    }
    /// Normalise a copy of the transformer input. Keep the original for the skip connection.
    virtual Tensor normalised_copy(const Tensor& x, const Buffer& weight, const Buffer& bias, float eps) {
        auto y = concatenate({x});
        channel_norm(y, weight, bias, eps, Act::none);
        return y;
    }
    virtual void activate(Tensor& x, Act act, float slope = 0) = 0;
    /// a = act(a + scale * b). `scale` holds one factor per channel or is empty.
    virtual void add(Tensor& a, const Tensor& b, const Buffer& scale, Act act, float slope = 0) = 0;
    virtual Tensor average_pool(const Tensor& x, std::array<int, 3> stride) = 0;
    virtual Tensor concatenate(const std::vector<Tensor>& parts) = 0;
    /// Independent copy of `x` (avoids concat overhead for single tensors).
    virtual Tensor clone(const Tensor& x) { return concatenate({x}); }
    /// [n, c, d, h, w] to tokens [n, c, 1, 1, prefix + d*h*w]; `prefix` holds [prefix tokens, c].
    virtual Tensor tokens(const Tensor& x, const Buffer& prefix, std::size_t count) = 0;
    /// Drops `prefix` tokens and restores the grid.
    virtual Tensor grid(const Tensor& tokens, std::size_t prefix, std::array<std::size_t, 3> size) = 0;
    /// silu(first half of the channels) * second half.
    virtual Tensor gated(const Tensor& x) = 0;
    /// Scaled dot product attention of fused query, key and value channels with
    /// RMS normalised and rotated queries and keys.
    virtual Tensor attention(const Tensor& qkv, const Buffer& q_weight, const Buffer& k_weight, float eps,
                             const Rotary& rotary) = 0;
    /// Trilinear resize, pixel centres aligned (align_corners false). The result keeps the storage of `x`.
    virtual Tensor resize(const Tensor& x, std::array<std::size_t, 3> size) = 0;
    /// A linear map over the channels of each position: y[o] = bias[o] + sum of weight[o, c] x[c].
    /// The result is float32 and channel-first in every storage mode. `bias` may be empty.
    virtual Tensor project(const Tensor& x, const Buffer& weight, const Buffer& bias) = 0;
    /// Mean over the positions of each sample and channel, as [n, c].
    virtual std::vector<float> means(const Tensor& x) = 0;
    /// Subtracts one value per sample (n values) or per sample and channel (n*c values).
    virtual void shift(Tensor& x, const std::vector<float>& values) = 0;
    /// Subtract per-sample/per-channel mean in place without host round-trip when supported.
    virtual void center_mean(Tensor& x) {
        auto m = means(x);
        shift(x, m);
    }
    /// Circularly align `full_phase` and `coarse_phase` using `band` ridge weights without host round-trip.
    virtual void align_phase_circular(Tensor& full_phase, Tensor& coarse_phase, const Tensor& band) {
        const auto sums = phase_sums(full_phase, band);
        std::vector<float> offset(full_phase.shape.n, 0.f);
        for (std::size_t n = 0; n < full_phase.shape.n; ++n)
            if (sums[n][2] > 1e-4) offset[n] = float(std::atan2(sums[n][0], sums[n][1])/6.283185307179586);
        shift(full_phase, offset);
        shift(coarse_phase, offset);
    }
    /// Build [n, 20 + 3*cues, g, g, g] refinement input on device; returns empty tensor on host fallback.
    virtual Tensor build_refinement_input(const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                                          const Tensor&, const Tensor&, std::size_t, const Buffer&,
                                          const Buffer&, std::size_t) { return {}; }
    /// Apply turns*tanh, 3-pass cubic B-spline and two-stage resize on device; returns empty tensor on host fallback.
    virtual Tensor refine_knots_bspline(const Tensor&, float, std::array<std::size_t, 3>,
                                        std::array<std::size_t, 3>) { return {}; }
    /// Mean over the boxes of adaptive average pooling, as [n, c, size] on the host.
    virtual std::vector<float> area_pool(const Tensor& x, std::array<std::size_t, 3> size) = 0;

    // Fibre outputs.
    /// Softmax over the channels in float32; keeps channels 1 and 2 as [n, 2, d, h, w].
    virtual Tensor fibre_probabilities(const Tensor& logits) = 0;
    /// Reply bytes of one batch: for each sample the optional unpooled core and
    /// the core pooled by two, both scaled to uint8. False if a value is not finite.
    virtual bool fibre_bytes(const Tensor& probabilities, std::size_t border, bool both,
                             std::vector<std::uint8_t>& reply) = 0;
    /// Ridge nodes of both families of one sample.
    virtual std::array<std::vector<flow::RidgeNode>, 2> ridge_nodes(const Tensor& probabilities, std::size_t sample,
                                                                    std::size_t border, const RidgeMeasure& options) = 0;

    // Winding-surface outputs.
    /// Field nodes of sample `sample`. `band`, `phase` are [n, 1, ...], `normal` [n, 3, ...],
    /// `embedding` [n, c, ...] at its own resolution; all cover the padded window.
    virtual WindingNodes winding_nodes(const Tensor& band, const Tensor& normal, const Tensor& phase,
                                       const Tensor& embedding, std::size_t sample,
                                       std::array<std::size_t, 3> shape, const std::uint8_t* ct, std::size_t ratio,
                                       double spacing, int invalid) = 0;
    /// Optional overload reusing an already-resident CT batch tensor when unpadded.
    virtual WindingNodes winding_nodes_resident(const Tensor& band, const Tensor& normal, const Tensor& phase,
                                                const Tensor& embedding, std::size_t sample,
                                                std::array<std::size_t, 3> shape, const std::uint8_t* ct,
                                                const Tensor*, std::size_t ratio, double spacing, int invalid) {
        return winding_nodes(band, normal, phase, embedding, sample, shape, ct, ratio, spacing, invalid);
    }

    // Surface model outputs (winding-surface v2).
    /// For each sample the sums of w sin(2 pi phase), w cos(2 pi phase) and w,
    /// with w = max(sigmoid(band) - 1/2, 0)^2.
    virtual std::vector<std::array<double, 3>> phase_sums(const Tensor& phase, const Tensor& band) = 0;
    /// Phasor statistics pooled on grid^3 cells of a cube, as [n, 13 + 2c, grid^3] on the host:
    /// real part, imaginary part and mean of four cues (ridge weight, band probability, `ct`, one)
    /// against the carrier of `base` in turns, the share of `raw` above zero, then the real and the
    /// imaginary part of each of the c channels of `features`.
    virtual std::vector<float> phasor_pool(const Tensor& features, const Tensor& ct, const Tensor& raw,
                                           const Tensor& base, const Tensor& band, std::size_t grid) = 0;
    /// The unit main axis of the orientation tensor [n, 5, ...] (q_zz, q_yy, q_zy, q_zx, q_yx) as a
    /// float32 normal [n, 3, ...] in X, Y, Z order.
    virtual Tensor orientation_normal(const Tensor& q) = 0;

    /// Waits for queued device work. Timers call it at stage boundaries.
    virtual void wait() = 0;
};

/// `device` is "cpu" or "cuda:N". `precision` is "fp32" or "bf16"; `layout` is
/// "first" or "last" (channel order of the activations).
std::unique_ptr<Backend> make_backend(const std::string& device, const std::string& precision,
                                      const std::string& layout);
std::unique_ptr<Backend> make_cpu_backend(const std::string& precision, const std::string& layout);
#ifdef WF_NN_CUDA
std::unique_ptr<Backend> make_cuda_backend(int device, const std::string& precision, const std::string& layout);
#endif

} // namespace wf::nn
