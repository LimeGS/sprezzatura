#pragma once
// The backend operations in terms of an executor. An executor allocates
// memory, runs a kernel for every item, copies between host and device and
// provides the convolution and the matrix product. See cpu.cpp and cuda.cu.
#include "kernels.hpp"

#include <algorithm>
#include <stdexcept>

namespace wf::nn {

inline void need(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("network: ") + what);
}

template<class Exec> class Engine : public Backend {
protected:
    Exec exec;
    bool half, last;
    bool fused = true;          // fused attention in bfloat16 storage, until the device has none
    bool fused_bf16 = true;     // native bfloat16 SDPA, until refused
    bool narrow_scores = true;  // float16 attention scores in bfloat16 storage, until the device refuses them
    using Size = std::size_t;

    Tensor make(Shape shape) {
        return {shape, exec.allocate(shape.count()*(half ? 2 : 4)), half, last};
    }
    template<class T> T* raw(const std::shared_ptr<void>& p) const { return static_cast<T*>(p.get()); }
    op::Span span(const Tensor& x) const { return {x.data.get(), x.half}; }
    op::Map map(const Tensor& x) const { return {x.shape.c, x.shape.voxels(), x.last}; }
    template<class T> Buffer buffer(Size count) { return {exec.allocate(count*sizeof(T)), count}; }
    template<class T> std::vector<T> fetch(const Buffer& b, Size count) {
        std::vector<T> out(count);
        if (count) exec.read(out.data(), b.data.get(), count*sizeof(T));
        return out;
    }
    template<class T> Buffer store(const std::vector<T>& values) {
        auto b = buffer<T>(std::max<Size>(values.size(), 1));
        if (!values.empty()) exec.write(b.data.get(), values.data(), values.size()*sizeof(T));
        b.count = values.size();
        return b;
    }
    // Mean and reciprocal deviation of each group of each sample.
    std::pair<Buffer, Buffer> deviation(const Tensor& x, Size groups, double eps, double floor, bool unbiased) {
        const auto& s = x.shape;
        need(groups && s.c%groups == 0, "invalid normalisation groups");
        const Size width = s.c/groups;
        Size length = std::max<Size>(1, 4096/width), chunks = (s.voxels()+length-1)/length;
        Buffer partial;
        if constexpr (requires { exec.moment_chunks(Size{}); }) {
            // Coalesced block reductions over the contiguous elements of each group.
            chunks = exec.moment_chunks(width*s.voxels());
            partial = buffer<double>(2*s.n*groups*chunks);
            exec.moments(span(x), map(x), s.n, groups, chunks, raw<double>(partial.data));
        } else {
            partial = buffer<double>(2*s.n*groups*chunks);
            exec.run(s.n*groups*chunks, op::Moments{span(x), map(x), groups, chunks, length, raw<double>(partial.data)});
        }
        auto mean = buffer<float>(s.n*groups), scale = buffer<float>(s.n*groups);
        exec.run(s.n*groups, op::Deviation{raw<double>(partial.data), chunks, double(width*s.voxels()), eps, floor,
                                           unbiased, raw<float>(mean.data), raw<float>(scale.data)});
        return {mean, scale};
    }

public:
    template<class... A> Engine(bool half_storage, bool channel_last, A&&... args)
        : exec(std::forward<A>(args)...), half(half_storage), last(channel_last) {}

    std::string describe() const override {
        return exec.describe() + (half ? " bf16" : " fp32") + (last ? " channel-last" : " channel-first");
    }
    void wait() override { exec.wait(); }

    Layer convolution(const Array& weight, const Array* bias, std::array<int, 3> stride, std::array<int, 3> pad,
                      bool transposed, std::array<int, 3> dilation) override {
        need(weight.shape.size() == 5, "a convolution weight needs five axes");
        Layer layer;
        layer.transposed = transposed;
        layer.in = weight.shape[transposed ? 0 : 1];
        layer.out = weight.shape[transposed ? 1 : 0];
        for (std::size_t a = 0; a < 3; ++a) layer.kernel[a] = int(weight.shape[2+a]);
        layer.stride = stride;
        layer.pad = pad;
        layer.dilation = dilation;
        need(!bias || (bias->shape.size() == 1 && bias->data.size() == layer.out), "invalid convolution bias");
        for (std::size_t a = 0; a < 3; ++a) {
            need(stride[a] >= 1 && pad[a] >= 0 && layer.kernel[a] >= 1 && dilation[a] >= 1,
                 "invalid convolution geometry");
            need(!transposed || (layer.kernel[a] == stride[a] && !pad[a] && dilation[a] == 1),
                 "a transposed convolution needs a kernel equal to its stride");
        }
        layer.state = exec.convolution(layer, weight, bias, half, last);
        return layer;
    }
    Buffer floats(const std::vector<float>& values) override { return store(values); }

    Tensor bytes(Shape shape, const std::uint8_t* data) override {
        need(shape.c == 1, "byte input has one channel");
        auto staged = buffer<std::uint8_t>(shape.count());
        exec.write(staged.data.get(), data, shape.count());
        auto x = make(shape);
        exec.run(shape.count(), op::FromBytes{raw<std::uint8_t>(staged.data), span(x)});
        return x;
    }
    void pack(const float* source, Tensor& x) {
        if (x.half && !x.last)
            exec.run(x.shape.count(), op::PackBF16{source, raw<std::uint16_t>(x.data)});
        else
            exec.run(x.shape.count(), op::Pack{source, span(x), map(x)});
    }
    Tensor upload(Shape shape, const float* data) override {
        if (!half && !last) return exact(shape, data);
        auto staged = buffer<float>(shape.count());
        exec.write(staged.data.get(), data, shape.count()*4);
        auto x = make(shape);
        pack(raw<float>(staged.data), x);
        return x;
    }
    Buffer plain(const Tensor& x) {
        if (!x.half && !x.last) return {x.data, x.shape.count()};
        auto out = buffer<float>(x.shape.count());
        if (!x.last)
            exec.run(x.shape.count(), op::UnpackBF16{raw<std::uint16_t>(x.data), raw<float>(out.data)});
        else
            exec.run(x.shape.count(), op::Unpack{span(x), map(x), raw<float>(out.data)});
        return out;
    }
    std::vector<float> download(const Tensor& x) override { return fetch<float>(plain(x), x.shape.count()); }

    Tensor apply(const Layer& layer, const Tensor& x) override {
        const auto& s = x.shape;
        need(s.c == layer.in, "convolution input channels differ");
        const Size in[3]{s.d, s.h, s.w};
        Size out[3];
        for (std::size_t a = 0; a < 3; ++a) {
            if (layer.transposed) out[a] = in[a]*Size(layer.stride[a]);
            else {
                const Size reach = Size(layer.dilation[a])*Size(layer.kernel[a]-1)+1;
                need(in[a]+2*Size(layer.pad[a]) >= reach, "convolution input too small");
                out[a] = (in[a]+2*Size(layer.pad[a])-reach)/Size(layer.stride[a])+1;
            }
        }
        auto y = make({s.n, layer.out, out[0], out[1], out[2]});
        if constexpr (Exec::native_convolution) exec.convolve(layer, x, y);
        else {
            const auto source = plain(x);
            if (!y.half && !y.last) {
                exec.convolve(layer, raw<float>(source.data), s, raw<float>(y.data), y.shape);
            } else {
                auto target = buffer<float>(y.shape.count());
                exec.convolve(layer, raw<float>(source.data), s, raw<float>(target.data), y.shape);
                pack(raw<float>(target.data), y);
            }
        }
        return y;
    }
    void standardise(Tensor& x, float floor) override {
        const auto [mean, scale] = deviation(x, 1, 0, floor, true);
        exec.run(x.shape.count(), op::Normalise{span(x), map(x), 1, raw<float>(mean.data), raw<float>(scale.data),
                                                nullptr, nullptr, Act::none, 0});
    }
    op::Span residual_span(const Tensor& x, const Tensor* residual) const {
        if (!residual) return {nullptr, false};
        need(residual->shape == x.shape && residual->half == x.half && residual->last == x.last,
             "the residual differs from the normalised tensor");
        return span(*residual);
    }
    void normalise(Tensor& x, Size groups, const Buffer& weight, const Buffer& bias, float eps, Act act,
                   float slope, const Tensor* residual, bool round_before_add) {
        need(weight.count == x.shape.c && bias.count == x.shape.c, "normalisation parameters differ");
        const auto [mean, scale] = deviation(x, groups, eps, 0, false);
        exec.run(x.shape.count(), op::Normalise{span(x), map(x), groups, raw<float>(mean.data),
                                                raw<float>(scale.data), raw<float>(weight.data),
                                                raw<float>(bias.data), act, slope, residual_span(x, residual),
                                                round_before_add});
    }
    void group_norm(Tensor& x, Size groups, const Buffer& weight, const Buffer& bias, float eps, Act act,
                    float slope, const Tensor* residual) override {
        normalise(x, groups, weight, bias, eps, act, slope, residual, false);
    }
    void instance_norm_add(Tensor& x, const Buffer& weight, const Buffer& bias, float eps,
                           const Tensor& skip, float slope) override {
        if (x.data == skip.data) return Backend::instance_norm_add(x, weight, bias, eps, skip, slope);
        normalise(x, x.shape.c, weight, bias, eps, Act::leaky, slope, &skip, true);
    }
    void channel_norm(Tensor& x, const Buffer& weight, const Buffer& bias, float eps, Act act,
                      const Tensor* residual) override {
        need(weight.count == x.shape.c && bias.count == x.shape.c, "normalisation parameters differ");
        exec.run(x.shape.n*x.shape.voxels(),
                 op::ChannelNorm{span(x), span(x), map(x), raw<float>(weight.data), raw<float>(bias.data), eps, act,
                                 residual_span(x, residual)});
    }
    Tensor normalised_copy(const Tensor& x, const Buffer& weight, const Buffer& bias, float eps) override {
        if (x.half != half || x.last != last) return Backend::normalised_copy(x, weight, bias, eps);
        need(weight.count == x.shape.c && bias.count == x.shape.c, "normalisation parameters differ");
        auto y = make(x.shape);
        exec.run(x.shape.n*x.shape.voxels(),
                 op::ChannelNorm{span(x), span(y), map(x), raw<float>(weight.data), raw<float>(bias.data), eps,
                                 Act::none});
        return y;
    }
    void activate(Tensor& x, Act act, float slope) override {
        exec.run(x.shape.count(), op::Activate{span(x), act, slope});
    }
    void add(Tensor& a, const Tensor& b, const Buffer& scale, Act act, float slope) override {
        need(a.shape == b.shape && a.last == b.last && (!scale.count || scale.count == a.shape.c), "sum operands differ");
        exec.run(a.shape.count(),
                 op::Add{span(a), span(b), map(a), scale.count ? raw<float>(scale.data) : nullptr, act, slope});
    }
    Tensor average_pool(const Tensor& x, std::array<int, 3> stride) override {
        const auto& s = x.shape;
        const Size sd = Size(stride[0]), sh = Size(stride[1]), sw = Size(stride[2]);
        need(sd && sh && sw && s.d%sd == 0 && s.h%sh == 0 && s.w%sw == 0, "pooling needs whole boxes");
        auto y = make({s.n, s.c, s.d/sd, s.h/sh, s.w/sw});
        exec.run(y.shape.count(), op::AveragePool{span(x), span(y), map(x), map(y), s.h, s.w, y.shape.h, y.shape.w,
                                                  sd, sh, sw});
        return y;
    }
    Tensor concatenate(const std::vector<Tensor>& parts) override {
        need(!parts.empty(), "nothing to concatenate");
        Shape shape = parts[0].shape;
        shape.c = 0;
        for (const auto& part : parts) {
            const auto& s = part.shape;
            need(s.n == shape.n && s.d == shape.d && s.h == shape.h && s.w == shape.w, "concatenated shapes differ");
            shape.c += s.c;
        }
        auto y = make(shape);
        Size offset = 0;
        for (const auto& part : parts) {
            exec.run(part.shape.count(), op::CopyChannels{span(part), span(y), map(part), map(y), offset});
            offset += part.shape.c;
        }
        return y;
    }
    Tensor clone(const Tensor& x) override {
        if (x.half != half || x.last != last) return concatenate({x});
        auto y = make(x.shape);
        if constexpr (requires { exec.copy_device(y.data.get(), x.data.get(), Size{}); }) {
            exec.copy_device(y.data.get(), x.data.get(), x.shape.count() * (x.half ? 2 : 4));
        } else {
            exec.run(x.shape.count(), op::CopyChannels{span(x), span(y), map(x), map(y), 0});
        }
        return y;
    }

    Tensor fibre_probabilities(const Tensor& logits) override {
        const auto& s = logits.shape;
        need(s.c >= 3, "fibre logits need three or more channels");
        Tensor out{{s.n, 2, s.d, s.h, s.w}, exec.allocate(s.n*2*s.voxels()*4), false, false};
        exec.run(s.n*s.voxels(), op::FibreSoftmax{span(logits), map(logits), raw<float>(out.data)});
        return out;
    }
    bool finite(const float* values, Size count) {
        const Size length = 4096, chunks = (count+length-1)/length;
        auto flags = buffer<std::uint8_t>(chunks);
        exec.run(chunks, op::NotFinite{values, count, length, raw<std::uint8_t>(flags.data)});
        const auto host = fetch<std::uint8_t>(flags, chunks);
        return std::none_of(host.begin(), host.end(), [](std::uint8_t f) { return f; });
    }
    bool fibre_bytes(const Tensor& p, Size border, bool both, std::vector<std::uint8_t>& reply) override {
        const auto& s = p.shape;
        need(s.c == 2 && s.d == s.h && s.h == s.w && 2*border < s.w && (s.w-2*border)%2 == 0 && !p.half && !p.last,
             "invalid fibre probabilities");
        const Size core = s.w-2*border, half_core = core/2;
        const Size each = (both ? 2*core*core*core : 0) + 2*half_core*half_core*half_core;
        auto out = buffer<std::uint8_t>(s.n*each);
        exec.run(s.n*each, op::FibreBytes{raw<float>(p.data), s.w, border, core, both, raw<std::uint8_t>(out.data)});
        const bool ok = finite(raw<float>(p.data), s.count());
        reply.resize(s.n*each);
        exec.read(reply.data(), out.data.get(), reply.size());
        return ok;
    }

    Tensor tokens(const Tensor& x, const Buffer& prefix, Size count) override;
    Tensor grid(const Tensor& tokens, Size prefix, std::array<Size, 3> size) override;
    Tensor gated(const Tensor& x) override;
    Tensor attend(const Tensor& qkv, const Buffer& q_weight, const Buffer& k_weight, float eps, const Rotary& rotary,
                  bool narrow);
    Tensor attention(const Tensor& qkv, const Buffer& q_weight, const Buffer& k_weight, float eps,
                     const Rotary& rotary) override;
    Tensor resize(const Tensor& x, std::array<Size, 3> size) override;
    Tensor exact(Shape shape, const float* data) override;
    Tensor project(const Tensor& x, const Buffer& weight, const Buffer& bias) override;
    std::vector<float> means(const Tensor& x) override;
    void zscore_nonzero(Tensor& x) override;
    void shift(Tensor& x, const std::vector<float>& values) override;
    std::vector<float> area_pool(const Tensor& x, std::array<Size, 3> size) override;
    std::vector<std::array<double, 3>> phase_sums(const Tensor& phase, const Tensor& band) override;
    std::vector<float> phasor_pool(const Tensor& features, const Tensor& ct, const Tensor& raw, const Tensor& base,
                                   const Tensor& band, Size grid) override;
    Tensor orientation_normal(const Tensor& q) override;
    std::array<std::vector<flow::RidgeNode>, 2> ridge_nodes(const Tensor& probabilities, Size sample, Size border,
                                                            const RidgeMeasure& options) override;
    void center_mean(Tensor& x) override;
    void align_phase_circular(Tensor& full_phase, Tensor& coarse_phase, const Tensor& band) override;
    Tensor build_refinement_input(const Tensor& features, const Tensor& ct, const Tensor& raw,
                                  const Tensor& base, const Tensor& band, const Tensor& coarse,
                                  Size grid, const Buffer& cue_weight, const Buffer& cue_bias,
                                  Size cues) override;
    Tensor refine_knots_bspline(const Tensor& raw_knots, float turns, std::array<Size, 3> half,
                                std::array<Size, 3> full) override;
    WindingNodes winding_nodes(const Tensor& band, const Tensor& normal, const Tensor& phase, const Tensor& embedding,
                               Size sample, std::array<Size, 3> shape, const std::uint8_t* ct, Size ratio,
                               double spacing, int invalid) override;
    WindingNodes winding_nodes_resident(const Tensor& band, const Tensor& normal, const Tensor& phase,
                                        const Tensor& embedding, Size sample, std::array<Size, 3> shape,
                                        const std::uint8_t* ct, const Tensor* ct_dev, Size ratio,
                                        double spacing, int invalid) override;
};

} // namespace wf::nn

#include "engine_ridge.hpp"
#include "engine_tokens.hpp"
#include "engine_winding.hpp"
#include "engine_surface.hpp"
