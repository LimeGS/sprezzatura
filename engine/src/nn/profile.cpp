// A backend wrapper that times each operation. SPREZZATURA_NN_PROFILE=1 turns it on.
#include "log.hpp"
#include "tensor.hpp"

#include <chrono>
#include <cstdio>
#include <map>
#include <set>
#include <utility>

namespace wf::nn {
namespace {

class Profiled final : public Backend {
    std::unique_ptr<Backend> inner_;
    std::map<std::string, std::pair<double, std::size_t>> times_;
    std::set<std::pair<const void*, std::size_t>> seen_;

    // The device finishes its queue before and after each operation, so the time belongs to the operation.
    template<class F> auto timed(const char* name, F&& f) {
        inner_->wait();
        const auto start = std::chrono::steady_clock::now();
        auto result = f();
        inner_->wait();
        auto& entry = times_[name];
        entry.first += std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        ++entry.second;
        return result;
    }

public:
    explicit Profiled(std::unique_ptr<Backend> inner) : inner_(std::move(inner)) {}
    Profiled(const Profiled&) = delete;
    Profiled& operator=(const Profiled&) = delete;
    ~Profiled() override {
        double total = 0;
        for (const auto& [name, entry] : times_) total += entry.first;
        char line[256];
        std::snprintf(line, sizeof line, "sprezzatura-nn profile of %s: %.3f s in device operations",
                      inner_->describe().c_str(), total);
        log_msg(LogLevel::info, "nn.profile", line);
        for (const auto& [name, entry] : times_) {
            std::snprintf(line, sizeof line, "  %-20s %9.3f s %5.1f %% %8zu calls", name.c_str(), entry.first,
                          total > 0 ? 100*entry.first/total : 0.0, entry.second);
            log_msg(LogLevel::info, "nn.profile", line);
        }
    }
    std::string describe() const override { return inner_->describe() + ", profiled"; }

    Layer convolution(const Array& weight, const Array* bias, std::array<int, 3> stride, std::array<int, 3> pad,
                      bool transposed, std::array<int, 3> dilation) override {
        return inner_->convolution(weight, bias, stride, pad, transposed, dilation);
    }
    Buffer floats(const std::vector<float>& values) override { return inner_->floats(values); }
    Tensor bytes(Shape shape, const std::uint8_t* data) override {
        return timed("bytes", [&] { return inner_->bytes(shape, data); });
    }
    Tensor upload(Shape shape, const float* data) override {
        return timed("upload", [&] { return inner_->upload(shape, data); });
    }
    std::vector<float> download(const Tensor& x) override {
        return timed("download", [&] { return inner_->download(x); });
    }
    Tensor exact(Shape shape, const float* data) override {
        return timed("exact", [&] { return inner_->exact(shape, data); });
    }
    Tensor apply(const Layer& layer, const Tensor& x) override {
        const bool large = x.shape.voxels() >= 96*96*96;
        const char* name = layer.transposed ? "transposed conv" : layer.kernel[0] == 1
            ? (large ? "conv 1 large" : "conv 1 small") : (large ? "conv 3+ large" : "conv 3+ small");
        // The first call of a layer on a shape holds the algorithm search of cuDNN.
        const bool fresh = seen_.insert({layer.state.get(), x.shape.count()}).second;
        return timed(fresh ? "conv first calls" : name, [&] { return inner_->apply(layer, x); });
    }
    void standardise(Tensor& x, float floor) override {
        timed("standardise", [&] { inner_->standardise(x, floor); return 0; });
    }
    void zscore_nonzero(Tensor& x) override {
        timed("zscore_nonzero", [&] { inner_->zscore_nonzero(x); return 0; });
    }
    void group_norm(Tensor& x, std::size_t groups, const Buffer& weight, const Buffer& bias, float eps, Act act,
                    float slope, const Tensor* residual) override {
        timed("group norm", [&] { inner_->group_norm(x, groups, weight, bias, eps, act, slope, residual); return 0; });
    }
    void channel_norm(Tensor& x, const Buffer& weight, const Buffer& bias, float eps, Act act,
                      const Tensor* residual) override {
        timed("channel norm", [&] { inner_->channel_norm(x, weight, bias, eps, act, residual); return 0; });
    }
    void instance_norm_add(Tensor& x, const Buffer& weight, const Buffer& bias, float eps,
                           const Tensor& skip, float slope) override {
        timed("instance norm + add", [&] { inner_->instance_norm_add(x, weight, bias, eps, skip, slope); return 0; });
    }
    Tensor normalised_copy(const Tensor& x, const Buffer& weight, const Buffer& bias, float eps) override {
        return timed("channel norm copy", [&] { return inner_->normalised_copy(x, weight, bias, eps); });
    }
    void activate(Tensor& x, Act act, float slope) override {
        timed("activate", [&] { inner_->activate(x, act, slope); return 0; });
    }
    void add(Tensor& a, const Tensor& b, const Buffer& scale, Act act, float slope) override {
        timed("add", [&] { inner_->add(a, b, scale, act, slope); return 0; });
    }
    Tensor average_pool(const Tensor& x, std::array<int, 3> stride) override {
        return timed("average pool", [&] { return inner_->average_pool(x, stride); });
    }
    Tensor concatenate(const std::vector<Tensor>& parts) override {
        return timed("concatenate", [&] { return inner_->concatenate(parts); });
    }
    Tensor clone(const Tensor& x) override {
        return timed("clone", [&] { return inner_->clone(x); });
    }
    void center_mean(Tensor& x) override {
        timed("center mean", [&] { inner_->center_mean(x); return 0; });
    }
    void align_phase_circular(Tensor& full_phase, Tensor& coarse_phase, const Tensor& band) override {
        timed("align phase", [&] { inner_->align_phase_circular(full_phase, coarse_phase, band); return 0; });
    }
    Tensor build_refinement_input(const Tensor& features, const Tensor& ct, const Tensor& raw,
                                  const Tensor& base, const Tensor& band, const Tensor& coarse,
                                  std::size_t grid, const Buffer& cue_weight, const Buffer& cue_bias,
                                  std::size_t cues) override {
        return timed("refinement input", [&] {
            return inner_->build_refinement_input(features, ct, raw, base, band, coarse, grid,
                                                  cue_weight, cue_bias, cues);
        });
    }
    Tensor refine_knots_bspline(const Tensor& raw_knots, float turns, std::array<std::size_t, 3> half,
                                std::array<std::size_t, 3> full) override {
        return timed("refine knots", [&] { return inner_->refine_knots_bspline(raw_knots, turns, half, full); });
    }
    WindingNodes winding_nodes_resident(const Tensor& band, const Tensor& normal, const Tensor& phase,
                                        const Tensor& embedding, std::size_t sample,
                                        std::array<std::size_t, 3> shape, const std::uint8_t* ct,
                                        const Tensor* ct_dev, std::size_t ratio, double spacing,
                                        int invalid) override {
        return timed("winding nodes", [&] {
            return inner_->winding_nodes_resident(band, normal, phase, embedding, sample, shape, ct,
                                                  ct_dev, ratio, spacing, invalid);
        });
    }
    Tensor tokens(const Tensor& x, const Buffer& prefix, std::size_t count) override {
        return timed("tokens", [&] { return inner_->tokens(x, prefix, count); });
    }
    Tensor grid(const Tensor& tokens, std::size_t prefix, std::array<std::size_t, 3> size) override {
        return timed("grid", [&] { return inner_->grid(tokens, prefix, size); });
    }
    Tensor gated(const Tensor& x) override {
        return timed("gated", [&] { return inner_->gated(x); });
    }
    Tensor attention(const Tensor& qkv, const Buffer& q_weight, const Buffer& k_weight, float eps,
                     const Rotary& rotary) override {
        return timed("attention", [&] { return inner_->attention(qkv, q_weight, k_weight, eps, rotary); });
    }
    Tensor resize(const Tensor& x, std::array<std::size_t, 3> size) override {
        return timed("resize", [&] { return inner_->resize(x, size); });
    }
    Tensor project(const Tensor& x, const Buffer& weight, const Buffer& bias) override {
        return timed("project", [&] { return inner_->project(x, weight, bias); });
    }
    std::vector<float> means(const Tensor& x) override {
        return timed("means", [&] { return inner_->means(x); });
    }
    void shift(Tensor& x, const std::vector<float>& values) override {
        timed("shift", [&] { inner_->shift(x, values); return 0; });
    }
    std::vector<float> area_pool(const Tensor& x, std::array<std::size_t, 3> size) override {
        return timed("area pool", [&] { return inner_->area_pool(x, size); });
    }
    Tensor fibre_probabilities(const Tensor& logits) override {
        return timed("fibre probabilities", [&] { return inner_->fibre_probabilities(logits); });
    }
    bool fibre_bytes(const Tensor& probabilities, std::size_t border, bool both,
                     std::vector<std::uint8_t>& reply) override {
        return timed("fibre bytes", [&] { return inner_->fibre_bytes(probabilities, border, both, reply); });
    }
    std::array<std::vector<flow::RidgeNode>, 2> ridge_nodes(const Tensor& probabilities, std::size_t sample,
                                                            std::size_t border, const RidgeMeasure& options) override {
        return timed("ridge nodes", [&] { return inner_->ridge_nodes(probabilities, sample, border, options); });
    }
    WindingNodes winding_nodes(const Tensor& band, const Tensor& normal, const Tensor& phase, const Tensor& embedding,
                               std::size_t sample, std::array<std::size_t, 3> shape, const std::uint8_t* ct,
                               std::size_t ratio, double spacing, int invalid) override {
        return timed("winding nodes", [&] {
            return inner_->winding_nodes(band, normal, phase, embedding, sample, shape, ct, ratio, spacing, invalid);
        });
    }
    std::vector<std::array<double, 3>> phase_sums(const Tensor& phase, const Tensor& band) override {
        return timed("phase sums", [&] { return inner_->phase_sums(phase, band); });
    }
    std::vector<float> phasor_pool(const Tensor& features, const Tensor& ct, const Tensor& raw, const Tensor& base,
                                   const Tensor& band, std::size_t grid) override {
        return timed("phasor pool", [&] { return inner_->phasor_pool(features, ct, raw, base, band, grid); });
    }
    Tensor orientation_normal(const Tensor& q) override {
        return timed("orientation normal", [&] { return inner_->orientation_normal(q); });
    }
    void wait() override { inner_->wait(); }

};

} // namespace

std::unique_ptr<Backend> profiled(std::unique_ptr<Backend> inner) { return std::make_unique<Profiled>(std::move(inner)); }

} // namespace wf::nn
