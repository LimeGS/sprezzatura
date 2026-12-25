#include "surface.hpp"

#include <cmath>
#include <stdexcept>

namespace wf::nn {

SurfaceNet::SurfaceNet(const Loader& load, Backend& exact, const std::map<std::string, Array>& weights,
                       std::size_t cells, float max_turns, quant::SurfaceInput input)
    : b(load.b), fine(exact), scale(input), backbone(load, "backbone.", input == quant::SurfaceInput::zscore_nonzero),
      grid(cells), turns(max_turns) {
    const auto check = [&](bool ok, const std::string& what) { load.check(ok, what); };
    const auto normed = [&](const std::string& name) { return load.normed(name + ".0", name + ".1"); };
    const auto projection = [&](const std::string& name, std::size_t in, std::size_t out) {
        const auto [weight, bias] = load.projection(name, in, out);
        return Projection{weight, bias};
    };
    check(load.has("decoder.proj_96.0.weight") && load.has("heads.band.weight"),
          "the half resolution decoder variant is not supported");
    check(load.has("heads.phasor.out_proj.weight") && grid >= 4 && grid%2 == 0 && grid <= 64 && turns > 0 &&
          std::isfinite(turns), "the checkpoint has no pooled phasor head");
    const std::string d = "decoder.";
    tokens = normed(d + "tokens_proj");
    bottom1 = load.block(d + "bottom1");
    bottom2 = load.block(d + "bottom2");
    proj24 = normed(d + "proj_24");
    skip2 = normed(d + "skip2_proj");
    block48 = load.block(d + "block_48");
    proj48 = normed(d + "proj_48");
    skip1 = normed(d + "skip1_proj");
    block96 = load.block(d + "block_96");
    proj96 = normed(d + "proj_96");
    skip0 = normed(d + "skip0_proj");
    block192 = load.block(d + "block_192");
    const auto skips = backbone.skip_channels();
    const std::size_t c3 = bottom2.second.conv.out, c2 = block48.second.conv.out, c1 = block96.second.conv.out;
    const std::size_t c0 = block192.second.conv.out;
    check(tokens.conv.in == backbone.width() && skip2.conv.in == skips[2] && skip1.conv.in == skips[1] &&
          skip0.conv.in == skips[0]+1 && block48.first.conv.in == proj24.conv.out+skip2.conv.out &&
          block96.first.conv.in == proj48.conv.out+skip1.conv.out &&
          block192.first.conv.in == proj96.conv.out+skip0.conv.out && proj24.conv.in == c3 &&
          proj48.conv.in == c2 && proj96.conv.in == c1, "decoder widths differ");
    band = projection("heads.band", c0, 1);
    orientation_first = normed("heads.Q");
    orientation = projection("heads.Q.3", orientation_first.conv.out, 5);
    check(orientation_first.conv.in == c0, "orientation head differs");
    phi24 = projection("heads.phi_24", c3, 1);
    delta48 = projection("heads.delta_phi_48", c2, 1);
    delta96 = projection("heads.delta_phi_96", c1, 1);
    // The refinement runs in float32 on its own backend.
    const Loader exact_load(fine, weights, "winding-surface v2");
    const std::string p = "heads.phasor.";
    e0 = exact_load.block(p + "e0");
    e1 = exact_load.block(p + "e1");
    u0 = exact_load.block(p + "u0");
    const auto& cue = load.get(p + "ev_proj.weight");
    check(cue.shape.size() == 5 && cue.shape[1] == c0 && cue.data.size() == cue.shape[0]*c0, "phasor cues differ");
    cues = cue.shape[0];
    cue_weight = cue.data;
    cue_bias = load.get(p + "ev_proj.bias").data;
    check(cue_bias.size() == cues && e0.first.conv.in == 20+3*cues && e1.first.conv.in == e0.second.conv.out &&
          u0.first.conv.in == e1.second.conv.out+e0.second.conv.out, "phasor widths differ");
    cue_weight_dev = b.floats(cue_weight);
    cue_bias_dev = b.floats(cue_bias);
    const auto [weight, bias] = exact_load.projection(p + "out_proj", u0.second.conv.out, 1);
    knots = {weight, bias};
}

// The input of the refinement network on the coarse lattice, as [n, 20 + 3 cues, grid^3].
std::vector<float> SurfaceNet::refinement_input(const std::vector<float>& pooled, const std::vector<float>& coarse,
                                                std::size_t samples, std::size_t channels) const {
    const std::size_t g = grid, cells = g*g*g, quantities = 13+2*channels, width = 20+3*cues;
    std::vector<float> x(samples*width*cells);
    std::vector<float> real(cues), imaginary(cues);
    for (std::size_t n = 0; n < samples; ++n) {
        const float* in = pooled.data() + n*quantities*cells;
        float* out = x.data() + n*width*cells;
        const float* phase = coarse.data() + n*cells;
        for (std::size_t cell = 0; cell < cells; ++cell) {
            const auto at = [&](std::size_t q) { return in[q*cells+cell]; };
            const auto put = [&](std::size_t channel, float value) { out[channel*cells+cell] = value; };
            // Fixed cues: unit phasor and its length.
            for (std::size_t k = 0; k < 4; ++k) {
                const float re = at(k), im = at(4+k), length = std::sqrt(re*re + im*im + 1e-6f);
                put(k, re/(length+.05f));
                put(4+k, im/(length+.05f));
                put(8+k, length);
                put(12+3*cues+k, at(8+k));
            }
            // Learned cues: a projection of the pooled decoder features.
            for (std::size_t k = 0; k < cues; ++k) {
                float re = cue_bias[k]*at(3), im = cue_bias[k]*at(7);
                const float* row = cue_weight.data() + k*channels;
                for (std::size_t c = 0; c < channels; ++c) {
                    re += row[c]*at(13+c);
                    im += row[c]*at(13+channels+c);
                }
                const float length = std::sqrt(re*re + im*im + 1e-6f);
                put(12+k, re/(length+.05f));
                put(12+cues+k, im/(length+.05f));
                put(12+2*cues+k, length);
            }
            // Gradient of the pooled coarse phase: central differences, one-sided on the faces.
            const std::size_t zyx[3]{cell/(g*g), cell/g%g, cell%g}, strides[3]{g*g, g, 1};
            for (std::size_t a = 0; a < 3; ++a) {
                const std::size_t low = zyx[a] ? cell-strides[a] : cell, high = zyx[a]+1 < g ? cell+strides[a] : cell;
                const float span = zyx[a] && zyx[a]+1 < g ? 2.f : 1.f;
                put(16+3*cues+a, (phase[high]-phase[low])/span*(float(g)/24));
            }
            put(19+3*cues, at(12));
        }
    }
    return x;
}

SurfaceMaps SurfaceNet::forward(const Tensor& ct) const {
    const auto s = ct.shape;
    if (s.c != 1 || s.d != s.h || s.h != s.w || s.d%multiple() || s.d < least())
        throw std::runtime_error("winding-surface input must be a cube with a side that is a multiple of " +
                                 std::to_string(multiple()) + " and at least " + std::to_string(least()));
    const std::array<std::size_t, 3> full{s.d, s.h, s.w}, half{s.d/2, s.h/2, s.w/2}, quarter{s.d/4, s.h/4, s.w/4};
    auto x = b.clone(ct);
    if (scale == quant::SurfaceInput::zscore_nonzero) b.zscore_nonzero(x);
    else b.standardise(x, quant::input_floor(scale));
    auto features = backbone.forward(x);
    const auto reduce = [&](const Normed& unit, const Tensor& y) { return conv_norm_silu(b, unit, y); };
    const auto block = [&](const ResBlock& k, const Tensor& y) { return residual(b, k, y); };
    // Decoder: project, resize and join the embedding skip of each resolution.
    auto y24 = block(bottom2, block(bottom1, reduce(tokens, features.tokens)));
    features.tokens = {};
    auto y48 = block(block48, b.concatenate({b.resize(reduce(proj24, y24), quarter), reduce(skip2, features.skips[2])}));
    features.skips[2] = {};
    auto y96 = block(block96, b.concatenate({b.resize(reduce(proj48, y48), half), reduce(skip1, features.skips[1])}));
    features.skips[1] = {};
    auto feat = block(block192, b.concatenate({b.resize(reduce(proj96, y96), full),
                                               reduce(skip0, b.concatenate({features.skips[0], x}))}));
    features.skips.clear();

    SurfaceMaps out;
    out.band = b.project(feat, band.weight, band.bias);
    out.orientation = b.project(reduce(orientation_first, feat), orientation.weight, orientation.bias);
    // Float32 phase: a coarse level and two residuals.
    auto phase48 = b.resize(b.project(y24, phi24.weight, phi24.bias), quarter);
    y24 = {};
    b.add(phase48, b.project(y48, delta48.weight, delta48.bias), {}, Act::none);
    y48 = {};
    auto phase96 = b.resize(phase48, half);
    phase48 = {};
    b.add(phase96, b.project(y96, delta96.weight, delta96.bias), {}, Act::none);
    y96 = {};
    b.center_mean(phase96);
    // Circular alignment of each cube on its sheets: the band-weighted mean phase becomes an integer.
    auto base = b.resize(phase96, full);
    b.align_phase_circular(base, phase96, out.band);
    // Refinement: phasors of the cues against the base phase, pooled on a coarse lattice, give a
    // smooth correction through a small network and a cubic B-spline.
    const std::size_t g = grid, cells = g*g*g;
    auto refined_in = b.build_refinement_input(feat, x, ct, base, out.band, phase96, g,
                                               cue_weight_dev, cue_bias_dev, cues);
    if (refined_in.data && &fine != &b) b.wait();
    if (!refined_in.data) {
        const auto input = refinement_input(b.phasor_pool(feat, x, ct, base, out.band, g),
                                            b.area_pool(phase96, {g, g, g}), s.n, feat.shape.c);
        refined_in = fine.upload({s.n, 20+3*cues, g, g, g}, input.data());
    }
    feat = {};
    x = {};
    auto h0 = residual(fine, e0, refined_in);
    auto h1 = residual(fine, e1, fine.average_pool(h0, {2, 2, 2}));
    fine.center_mean(h1);  // every cell sees the mean of the lattice
    const auto u = residual(fine, u0, fine.concatenate({fine.resize(h1, {g, g, g}), h0}));
    const auto raw_knots = fine.project(u, knots.weight, knots.bias);
    auto delta = fine.refine_knots_bspline(raw_knots, turns, half, full);
    if (!delta.data) {
        auto values = fine.download(raw_knots);
        for (auto& value : values) value = turns*std::tanh(value);
        // Cardinal cubic B-spline at the lattice sites, with the end values repeated.
        std::vector<float> smooth(values.size());
        const std::size_t strides[3]{g*g, g, 1};
        for (std::size_t a = 0; a < 3; ++a) {
            for (std::size_t i = 0; i < values.size(); ++i) {
                const std::size_t k = i%cells/strides[a]%g;
                const float low = values[k ? i-strides[a] : i], high = values[k+1 < g ? i+strides[a] : i];
                smooth[i] = (low + 4*values[i] + high)/6;
            }
            values.swap(smooth);
        }
        delta = fine.resize(fine.resize(fine.exact({s.n, 1, g, g, g}, values.data()), half), full);
    }
    if (&fine != &b) fine.wait();
    b.add(base, delta, {}, Act::none);
    if (&fine != &b) b.wait();
    out.phase = std::move(base);
    out.coarse = std::move(phase96);
    return out;
}

} // namespace wf::nn
