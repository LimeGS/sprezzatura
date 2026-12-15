#include "atlas.hpp"

#include <cmath>
#include <stdexcept>

namespace wf::nn {
namespace {
constexpr float GROUP_EPS = 1e-5f;
constexpr std::size_t GROUPS = 8;
} // namespace

AtlasNet::AtlasNet(const Loader& load, const std::vector<int>& dilations)
    : b(load.b), backbone(load, "atlas.backbone.") {
    const auto has = [&](const std::string& name) { return load.has(name); };
    const auto check = [&](bool ok, const std::string& what) { load.check(ok, what); };
    const auto vector = [&](const std::string& name, std::size_t count) { return load.vector(name, count); };
    const auto conv = [&](const std::string& name, std::array<int, 3> stride = {1, 1, 1}, int dilation = 1) {
        return load.conv(name, stride, dilation);
    };
    const auto up = [&](const std::string& name) { return load.up(name); };
    const auto normed = [&](const std::string& convolution, const std::string& norm) {
        return load.normed(convolution, norm);
    };
    const std::size_t dim = backbone.width();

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
    const auto decoder_block = [&](const std::string& name) { return load.block(name); };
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

WindingMaps AtlasNet::forward(Tensor ct) const {
    const auto s = ct.shape;
    b.standardise(ct, 1);
    auto features = backbone.forward(ct);
    auto grid = std::move(features.tokens);
    auto skips = std::move(features.skips);
    for (const auto& r : refine) {
        auto h = b.concatenate({grid});
        b.group_norm(h, GROUPS, r.weight1, r.bias1, GROUP_EPS, Act::silu);
        h = b.apply(r.first, h);
        b.group_norm(h, GROUPS, r.weight2, r.bias2, GROUP_EPS, Act::silu);
        b.add(grid, b.apply(r.second, h), {}, Act::none);
    }
    const auto reduce = [&](const Normed& unit, const Tensor& x) { return conv_norm_silu(b, unit, x); };
    const auto block = [&](const ResBlock& k, const Tensor& x) { return residual(b, k, x); };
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
