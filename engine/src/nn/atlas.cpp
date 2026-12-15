#include "atlas.hpp"

#include <cmath>
#include <stdexcept>

namespace wf::nn {
namespace {
constexpr float EMBED_EPS = 1e-5f, GROUP_EPS = 1e-5f, TOKEN_EPS = 1e-5f, QK_EPS = 1e-6f;
constexpr std::size_t GROUPS = 8;

void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error("winding-surface weights: " + what);
}
} // namespace

AtlasNet::AtlasNet(Backend& backend, const std::map<std::string, Array>& weights, const std::vector<int>& dilations)
    : b(backend) {
    const auto has = [&](const std::string& name) { return weights.count(name) > 0; };
    const auto get = [&](const std::string& name) -> const Array& {
        const auto it = weights.find(name);
        check(it != weights.end(), name + " is missing");
        return it->second;
    };
    const auto vector = [&](const std::string& name, std::size_t count) {
        const auto& a = get(name);
        check(a.data.size() == count, name + " has an unexpected size");
        return b.floats(a.data);
    };
    const auto conv = [&](const std::string& name, std::array<int, 3> stride = {1, 1, 1}, int dilation = 1) {
        const auto& weight = get(name + ".weight");
        check(weight.shape.size() == 5, name + " is not a 3D convolution");
        std::array<int, 3> pad;
        for (int a = 0; a < 3; ++a) {
            check(weight.shape[2+a]%2 == 1, name + " has an even kernel");
            pad[a] = int(weight.shape[2+a]/2)*dilation;
        }
        return b.convolution(weight, has(name + ".bias") ? &get(name + ".bias") : nullptr, stride, pad, false,
                             {dilation, dilation, dilation});
    };
    const auto up = [&](const std::string& name) {
        const auto& weight = get(name + ".weight");
        check(weight.shape.size() == 5 && weight.shape[2] == 2 && weight.shape[3] == 2 && weight.shape[4] == 2,
              name + " is not a stride two transposed convolution");
        return b.convolution(weight, has(name + ".bias") ? &get(name + ".bias") : nullptr, {2, 2, 2}, {0, 0, 0}, true);
    };
    // A linear layer is a convolution over the token axis.
    const auto linear = [&](const std::string& name) {
        Array weight = get(name + ".weight");
        check(weight.shape.size() == 2, name + " is not a linear layer");
        weight.shape = {weight.shape[0], weight.shape[1], 1, 1, 1};
        return b.convolution(weight, has(name + ".bias") ? &get(name + ".bias") : nullptr, {1, 1, 1}, {0, 0, 0}, false);
    };
    const auto normed = [&](const std::string& convolution, const std::string& norm,
                            std::array<int, 3> stride = {1, 1, 1}) {
        Normed u;
        u.conv = conv(convolution, stride);
        u.weight = vector(norm + ".weight", u.conv.out);
        u.bias = vector(norm + ".bias", u.conv.out);
        return u;
    };

    // Convolutional patch embedding.
    const std::string e = "atlas.backbone.down_projection.";
    stem = normed(e + "stem.convs.0.conv", e + "stem.convs.0.norm");
    check(stem.conv.in == 1, "the network takes one channel");
    std::size_t channels = stem.conv.out, total = 1;
    for (std::size_t s = 0; has(e + "stages." + std::to_string(s) + ".blocks.0.conv1.conv.weight"); ++s) {
        check(s < 8, "too many embedding stages");
        embed.emplace_back();
        for (std::size_t k = 0;; ++k) {
            const std::string name = e + "stages." + std::to_string(s) + ".blocks." + std::to_string(k);
            if (!has(name + ".conv1.conv.weight")) break;
            check(k < 16, "too many embedding blocks");
            Residual r;
            // The published embedding halves the resolution at the first block of every stage but the first.
            const int step = k == 0 && s > 0 ? 2 : 1;
            r.pool = {step, step, step};
            r.first = normed(name + ".conv1.conv", name + ".conv1.norm", r.pool);
            r.second = normed(name + ".conv2.conv", name + ".conv2.norm");
            check(r.first.conv.in == channels, name + " channels differ");
            for (const char* at : {".skip.0", ".skip.1"})
                if (has(name + at + ".conv.weight")) {
                    r.skip = normed(name + at + ".conv", name + at + ".norm");
                    r.project = true;
                }
            check(r.project || (channels == r.second.conv.out && step == 1), name + " needs a skip projection");
            channels = r.second.conv.out;
            total *= std::size_t(step);
            embed.back().push_back(std::move(r));
        }
    }
    check(embed.size() == 4 && total == 8, "the embedding must reduce the resolution by eight in four stages");
    final_proj = conv(e + "final_proj");
    const std::size_t dim = final_proj.out;

    // Prefix tokens: the class token, then the register tokens.
    std::vector<float> prefix_values = get("atlas.backbone.cls_token").data;
    const auto& registers = get("atlas.backbone.reg_token").data;
    prefix_values.insert(prefix_values.end(), registers.begin(), registers.end());
    check(prefix_values.size()%dim == 0, "prefix tokens differ");
    prefix_tokens = prefix_values.size()/dim;
    prefix = b.floats(prefix_values);
    check(!has("atlas.backbone.pos_embed"), "absolute position embeddings are not supported");

    for (std::size_t i = 0;; ++i) {
        const std::string name = "atlas.backbone.blocks." + std::to_string(i);
        if (!has(name + ".attn.qkv.weight")) break;
        check(i < 64, "too many transformer blocks");
        check(!has(name + ".attn.q_bias") && !has(name + ".axial_norms.0.weight"), "unsupported attention variant");
        Transformer t;
        t.norm1_weight = vector(name + ".norm1.weight", dim);
        t.norm1_bias = vector(name + ".norm1.bias", dim);
        t.norm2_weight = vector(name + ".norm2.weight", dim);
        t.norm2_bias = vector(name + ".norm2.bias", dim);
        t.qkv = linear(name + ".attn.qkv");
        t.proj = linear(name + ".attn.proj");
        t.fc1 = linear(name + ".mlp.fc1");
        t.fc2 = linear(name + ".mlp.fc2");
        check(t.qkv.out == 3*dim && t.proj.in == dim && t.fc1.out == 2*t.fc2.in, name + " widths differ");
        if (has(name + ".gamma_1")) t.gamma1 = vector(name + ".gamma_1", dim);
        if (has(name + ".gamma_2")) t.gamma2 = vector(name + ".gamma_2", dim);
        // Compass rotary code: radii and spherical angles per head and pair, mixed by a Hartley transform.
        const auto& radii = get(name + ".rope_embed.radii");
        const auto& angles = get(name + ".rope_embed.angles");
        check(radii.shape.size() == 2 && angles.shape.size() == 3 && angles.shape[2] == 2 &&
              angles.shape[0] == radii.shape[0] && angles.shape[1] == radii.shape[1], name + " rotary code differs");
        const std::size_t h = radii.shape[0], pairs = radii.shape[1];
        check(h && pairs && dim == h*2*pairs, name + " heads differ");
        heads = h;
        t.q_weight = vector(name + ".attn.q_norm.weight", 2*pairs);
        t.k_weight = vector(name + ".attn.k_norm.weight", 2*pairs);
        std::vector<float> frequencies(h*pairs*3);
        const double pi = 3.14159265358979323846;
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
                    for (std::size_t q = 0; q < pairs; ++q) {
                        const double angle = 2*pi/double(pairs)*double(p)*double(q);
                        sum += (std::cos(angle)+std::sin(angle))/std::sqrt(double(pairs))*base[q*3+std::size_t(a)];
                    }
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
    norm_weight = vector("atlas.backbone.norm.weight", dim);
    norm_bias = vector("atlas.backbone.norm.bias", dim);

    // Token refinement, decoder and heads.
    for (std::size_t i = 0; has("token_refine." + std::to_string(i) + ".net.2.weight"); ++i) {
        check(i < dilations.size(), "the checkpoint does not record its token refinement dilations");
        const std::string name = "token_refine." + std::to_string(i) + ".net.";
        Refine r;
        r.weight1 = vector(name + "0.weight", dim);
        r.bias1 = vector(name + "0.bias", dim);
        r.first = conv(name + "2", {1, 1, 1}, dilations[i]);
        r.weight2 = vector(name + "3.weight", dim);
        r.bias2 = vector(name + "3.bias", dim);
        r.second = conv(name + "5");
        refine.push_back(std::move(r));
    }
    check(refine.size() == dilations.size(), "token refinement differs from the checkpoint record");
    const auto decoder_block = [&](const std::string& name) {
        Block k;
        k.first = normed(name + ".first", name + ".norm_first");
        k.second = normed(name + ".second", name + ".norm_second");
        if (has(name + ".skip.weight")) {
            k.skip = conv(name + ".skip");
            k.project = true;
        }
        check(k.project || k.first.conv.in == k.second.conv.out, name + " needs a skip projection");
        return k;
    };
    const std::string d = "atlas.decoder.";
    tokens = normed(d + "tokens.0", d + "tokens.1");
    bottom = decoder_block(d + "bottom");
    skip2 = normed(d + "skip2.0", d + "skip2.1");
    skip1 = normed(d + "skip1.0", d + "skip1.1");
    skip0 = normed(d + "skip0.0", d + "skip0.1");
    up2 = up(d + "up2");
    up1 = up(d + "up1");
    up0 = up(d + "up0");
    block2 = decoder_block(d + "block2");
    block1 = decoder_block(d + "block1");
    block0 = decoder_block(d + "block0");
    refine_block = decoder_block(d + "refine");
    band = conv(d + "band");
    normal_first = normed(d + "normal.0", d + "normal.1");
    normal_out = conv(d + "normal.3");
    token_ctx = normed("token_ctx.0", "token_ctx.1");
    embed_block = decoder_block("embed_head.0");
    embed_out = conv("embed_head.1");
    phase_block1 = decoder_block("phase_head.0");
    phase_block2 = decoder_block("phase_head.1");
    phase_out = conv("phase_head.2");
    const std::size_t head_in = embed_block.first.conv.in, context = token_ctx.conv.out;
    if (head_in == block1.second.conv.out + context) half_heads = true;
    else check(head_in == refine_block.second.conv.out + context, "winding head input differs");
    check(band.out == 1 && normal_out.out == 3 && phase_out.out == 1 && block0.first.conv.in == 2*up0.out+1,
          "decoder outputs differ");
}

Tensor AtlasNet::embed_unit(const Normed& unit, const Tensor& x, Act act) const {
    auto y = b.apply(unit.conv, x);
    b.channel_norm(y, unit.weight, unit.bias, EMBED_EPS, act);
    return y;
}

Tensor AtlasNet::reduce(const Normed& unit, const Tensor& x) const {
    auto y = b.apply(unit.conv, x);
    b.group_norm(y, GROUPS, unit.weight, unit.bias, GROUP_EPS, Act::silu);
    return y;
}

Tensor AtlasNet::block(const Block& k, const Tensor& x) const {
    auto y = reduce(k.first, x);
    auto z = b.apply(k.second.conv, y);
    y = {};
    b.group_norm(z, GROUPS, k.second.weight, k.second.bias, GROUP_EPS, Act::none);
    b.add(z, k.project ? b.apply(k.skip, x) : x, {}, Act::silu);
    return z;
}

WindingMaps AtlasNet::forward(Tensor ct) const {
    const auto s = ct.shape;
    if (s.c != 1 || s.d%8 || s.h%8 || s.w%8 || !s.d || !s.h || !s.w)
        throw std::runtime_error("winding-surface input sides must be multiples of 8");
    b.standardise(ct, 1);
    // Embedding with its skips at full, half and quarter resolution.
    auto x = embed_unit(stem, ct, Act::relu);
    std::vector<Tensor> skips;
    for (const auto& stage : embed) {
        for (const auto& r : stage) {
            auto y = embed_unit(r.second, embed_unit(r.first, x, Act::relu), Act::none);
            Tensor residual = x;
            if (r.pool[0] > 1) residual = b.average_pool(residual, r.pool);
            if (r.project) residual = embed_unit(r.skip, residual, Act::none);
            b.add(y, residual, {}, Act::relu);
            x = std::move(y);
        }
        skips.push_back(x);
    }
    skips.pop_back();  // the last stage only feeds the projection to tokens
    const std::array<std::size_t, 3> cells{s.d/8, s.h/8, s.w/8};
    x = b.tokens(b.apply(final_proj, x), prefix, prefix_tokens);
    for (const auto& t : blocks) {
        Tensor y = b.apply(t.qkv, [&] {
            auto normed = b.concatenate({x});
            b.channel_norm(normed, t.norm1_weight, t.norm1_bias, TOKEN_EPS, Act::none);
            return normed;
        }());
        auto rotary = t.rotary;
        rotary.grid = cells;
        y = b.apply(t.proj, b.attention(y, t.q_weight, t.k_weight, QK_EPS, rotary));
        b.add(x, y, t.gamma1, Act::none);
        y = b.concatenate({x});
        b.channel_norm(y, t.norm2_weight, t.norm2_bias, TOKEN_EPS, Act::none);
        y = b.apply(t.fc2, b.gated(b.apply(t.fc1, y)));
        b.add(x, y, t.gamma2, Act::none);
    }
    b.channel_norm(x, norm_weight, norm_bias, TOKEN_EPS, Act::none);
    auto grid = b.grid(x, prefix_tokens, cells);
    x = {};
    for (const auto& r : refine) {
        auto h = b.concatenate({grid});
        b.group_norm(h, GROUPS, r.weight1, r.bias1, GROUP_EPS, Act::silu);
        h = b.apply(r.first, h);
        b.group_norm(h, GROUPS, r.weight2, r.bias2, GROUP_EPS, Act::silu);
        b.add(grid, b.apply(r.second, h), {}, Act::none);
    }
    // Decoder.
    auto y = block(bottom, reduce(tokens, grid));
    y = block(block2, b.concatenate({b.apply(up2, y), reduce(skip2, skips[2])}));
    skips[2] = {};
    auto half = block(block1, b.concatenate({b.apply(up1, y), reduce(skip1, skips[1])}));
    skips[1] = {};
    y = block(block0, b.concatenate({b.apply(up0, half), reduce(skip0, skips[0]), ct}));
    skips.clear();
    ct = {};
    auto feat = block(refine_block, y);
    y = {};
    WindingMaps out;
    out.band = b.apply(band, feat);
    out.normal = b.apply(normal_out, reduce(normal_first, feat));
    // Winding heads on decoder features and upsampled token context.
    auto context = reduce(token_ctx, grid);
    grid = {};
    Tensor fused;
    if (half_heads) {
        fused = b.concatenate({half, b.resize(context, {s.d/2, s.h/2, s.w/2})});
    } else {
        fused = b.concatenate({feat, b.resize(context, {s.d, s.h, s.w})});
    }
    half = {};
    feat = {};
    context = {};
    out.embedding = b.apply(embed_out, block(embed_block, fused));
    out.phase = b.apply(phase_out, block(phase_block2, block(phase_block1, fused)));
    if (half_heads) out.phase = b.resize(out.phase, {s.d, s.h, s.w});
    return out;
}

} // namespace wf::nn
