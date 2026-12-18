#include "backbone.hpp"

#include <cmath>
#include <stdexcept>

namespace wf::nn {
namespace {
constexpr float EMBED_EPS = 1e-5f, TOKEN_EPS = 1e-5f, QK_EPS = 1e-6f;
} // namespace

double Backbone::hartley(std::size_t pairs, std::size_t row, std::size_t column, bool v3) {
    constexpr double pi = 3.14159265358979323846;
    if (v3) {
        // DINOvol builds the two FP32 tables separately. Rounding the angle after both products changes phase.
        const float angle = float(2*pi/double(pairs))*float(row)*float(column);
        const float norm = std::sqrt(float(pairs));
        return std::cos(angle)/norm + std::sin(angle)/norm;
    }
    const double angle = 2*pi/double(pairs)*double(row)*double(column);
    return (std::cos(angle)+std::sin(angle))/std::sqrt(double(pairs));
}

Backbone::Backbone(const Loader& load, const std::string& name, bool v3) : b(load.b) {
    const auto has = [&](const std::string& key) { return load.has(key); };
    const auto check = [&](bool ok, const std::string& what) { load.check(ok, what); };

    // Convolutional patch embedding.
    const std::string e = name + "down_projection.";
    stem = load.normed(e + "stem.convs.0.conv", e + "stem.convs.0.norm");
    check(stem.conv.in == 1, "the network takes one channel");
    std::size_t channels = stem.conv.out, total = 1;
    std::vector<std::size_t> widths;
    for (std::size_t s = 0; has(e + "stages." + std::to_string(s) + ".blocks.0.conv1.conv.weight"); ++s) {
        check(s < 8, "too many embedding stages");
        embed.emplace_back();
        for (std::size_t k = 0;; ++k) {
            const std::string unit = e + "stages." + std::to_string(s) + ".blocks." + std::to_string(k);
            if (!has(unit + ".conv1.conv.weight")) break;
            check(k < 16, "too many embedding blocks");
            Residual r;
            // The published embedding halves the resolution at the first block of every stage but the first.
            const int step = k == 0 && s > 0 ? 2 : 1;
            r.pool = {step, step, step};
            r.first = load.normed(unit + ".conv1.conv", unit + ".conv1.norm", r.pool);
            r.second = load.normed(unit + ".conv2.conv", unit + ".conv2.norm");
            check(r.first.conv.in == channels, unit + " channels differ");
            for (const char* at : {".skip.0", ".skip.1"})
                if (has(unit + at + ".conv.weight")) {
                    r.skip = load.normed(unit + at + ".conv", unit + at + ".norm");
                    r.project = true;
                }
            check(r.project || (channels == r.second.conv.out && step == 1), unit + " needs a skip projection");
            channels = r.second.conv.out;
            total *= std::size_t(step);
            embed.back().push_back(std::move(r));
        }
        widths.push_back(channels);
    }
    check(embed.size() == 4 && total == 8, "the embedding must reduce the resolution by eight in four stages");
    skip_widths = {widths[0], widths[1], widths[2]};
    final_proj = load.conv(e + "final_proj");
    const std::size_t dim = final_proj.out;

    // Prefix tokens: the class token, then the register tokens.
    std::vector<float> values = load.get(name + "cls_token").data;
    const auto& registers = load.get(name + "reg_token").data;
    values.insert(values.end(), registers.begin(), registers.end());
    check(values.size()%dim == 0, "prefix tokens differ");
    prefix_tokens = values.size()/dim;
    prefix_values = b.floats(values);
    check(!has(name + "pos_embed"), "absolute position embeddings are not supported");

    for (std::size_t i = 0;; ++i) {
        const std::string unit = name + "blocks." + std::to_string(i);
        if (!has(unit + ".attn.qkv.weight")) break;
        check(i < 64, "too many transformer blocks");
        check(!has(unit + ".attn.q_bias") && !has(unit + ".axial_norms.0.weight"), "unsupported attention variant");
        Transformer t;
        t.norm1_weight = load.vector(unit + ".norm1.weight", dim);
        t.norm1_bias = load.vector(unit + ".norm1.bias", dim);
        t.norm2_weight = load.vector(unit + ".norm2.weight", dim);
        t.norm2_bias = load.vector(unit + ".norm2.bias", dim);
        t.qkv = load.linear(unit + ".attn.qkv");
        t.proj = load.linear(unit + ".attn.proj");
        t.fc1 = load.linear(unit + ".mlp.fc1");
        t.fc2 = load.linear(unit + ".mlp.fc2");
        check(t.qkv.out == 3*dim && t.proj.in == dim && t.fc1.out == 2*t.fc2.in, unit + " widths differ");
        if (has(unit + ".gamma_1")) t.gamma1 = load.vector(unit + ".gamma_1", dim);
        if (has(unit + ".gamma_2")) t.gamma2 = load.vector(unit + ".gamma_2", dim);
        // Compass rotary code: radii and spherical angles per head and pair, mixed by a Hartley transform.
        const auto& radii = load.get(unit + ".rope_embed.radii");
        const auto& angles = load.get(unit + ".rope_embed.angles");
        check(radii.shape.size() == 2 && angles.shape.size() == 3 && angles.shape[2] == 2 &&
              angles.shape[0] == radii.shape[0] && angles.shape[1] == radii.shape[1], unit + " rotary code differs");
        const std::size_t h = radii.shape[0], pairs = radii.shape[1];
        check(h && pairs && dim == h*2*pairs, unit + " heads differ");
        t.q_weight = load.vector(unit + ".attn.q_norm.weight", 2*pairs);
        t.k_weight = load.vector(unit + ".attn.k_norm.weight", 2*pairs);
        std::vector<float> frequencies(h*pairs*3);
        for (std::size_t head = 0; head < h; ++head) {
            std::vector<double> base(pairs*3);
            for (std::size_t p = 0; p < pairs; ++p) {
                const double radius = radii.data[head*pairs+p], azimuth = angles.data[(head*pairs+p)*2];
                const double polar = angles.data[(head*pairs+p)*2+1];
                base[p*3] = radius*std::sin(polar)*std::cos(azimuth);
                base[p*3+1] = radius*std::sin(polar)*std::sin(azimuth);
                base[p*3+2] = radius*std::cos(polar);
            }
            for (std::size_t p = 0; p < pairs; ++p)
                for (int a = 0; a < 3; ++a) {
                    double sum = 0;
                    for (std::size_t q = 0; q < pairs; ++q)
                        sum += hartley(pairs, p, q, v3)*base[q*3+std::size_t(a)];
                    frequencies[(head*pairs+p)*3+std::size_t(a)] = float(sum);
                }
        }
        t.rotary.frequencies = b.floats(frequencies);
        t.rotary.heads = h;
        t.rotary.pairs = pairs;
        t.rotary.prefix = prefix_tokens;
        blocks.push_back(std::move(t));
    }
    check(!blocks.empty(), "no transformer blocks");
    norm_weight = load.vector(name + "norm.weight", dim);
    norm_bias = load.vector(name + "norm.bias", dim);
}

Tensor Backbone::embed_unit(const Normed& unit, const Tensor& x, Act act) const {
    auto y = b.benchmark_apply(unit.conv, x);
    b.channel_norm(y, unit.weight, unit.bias, EMBED_EPS, act);
    return y;
}

Features Backbone::forward(const Tensor& input) const {
    const auto s = input.shape;
    if (s.c != 1 || s.d%8 || s.h%8 || s.w%8 || !s.d || !s.h || !s.w)
        throw std::runtime_error("winding-surface input sides must be multiples of 8");
    Features out;
    // Embedding with its skips at full, half and quarter resolution.
    auto x = embed_unit(stem, input, Act::relu);
    for (const auto& stage : embed) {
        for (const auto& r : stage) {
            auto y = b.benchmark_apply(r.second.conv, embed_unit(r.first, x, Act::relu));
            Tensor residual = x;
            if (r.pool[0] > 1) residual = b.average_pool(residual, r.pool);
            if (r.project) residual = embed_unit(r.skip, residual, Act::none);
            // relu(normalised y + residual) in one pass over y.
            b.channel_norm(y, r.second.weight, r.second.bias, EMBED_EPS, Act::relu, &residual);
            x = std::move(y);
        }
        out.skips.push_back(x);
    }
    out.skips.pop_back();  // the last stage only feeds the projection to tokens
    const std::array<std::size_t, 3> cells{s.d/8, s.h/8, s.w/8};
    x = b.tokens(b.benchmark_apply(final_proj, x), prefix_values, prefix_tokens);
    for (const auto& t : blocks) {
        Tensor y = b.benchmark_apply(t.qkv, b.normalised_copy(x, t.norm1_weight, t.norm1_bias, TOKEN_EPS));
        auto rotary = t.rotary;
        rotary.grid = cells;
        y = b.benchmark_apply(t.proj, b.attention(y, t.q_weight, t.k_weight, QK_EPS, rotary));
        b.add(x, y, t.gamma1, Act::none);
        y = b.normalised_copy(x, t.norm2_weight, t.norm2_bias, TOKEN_EPS);
        y = b.benchmark_apply(t.fc2, b.gated(b.benchmark_apply(t.fc1, y)));
        b.add(x, y, t.gamma2, Act::none);
    }
    b.channel_norm(x, norm_weight, norm_bias, TOKEN_EPS, Act::none);
    out.tokens = b.grid(x, prefix_tokens, cells);
    return out;
}

} // namespace wf::nn
