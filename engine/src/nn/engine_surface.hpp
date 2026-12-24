#pragma once
#include "kernels_surface.hpp"

namespace wf::nn {

template<class Exec> void Engine<Exec>::zscore_nonzero(Tensor& x) {
    const auto& s = x.shape;
    need(s.c == 1, "expected single-channel CT");
    const Size length = 256, chunks = (s.voxels()+length-1)/length;
    auto partial = buffer<double>(3*s.n*chunks), stats = buffer<double>(2*s.n);
    exec.run(s.n*chunks, op::NonzeroMoments{span(x), s.voxels(), chunks, length, raw<double>(partial.data)});
    exec.run(s.n, op::NonzeroStats{raw<double>(partial.data), chunks, raw<double>(stats.data)});
    exec.run(s.count(), op::NonzeroZscore{span(x), s.voxels(), raw<double>(stats.data)});
}

template<class Exec> Tensor Engine<Exec>::exact(Shape shape, const float* data) {
    Tensor x{shape, exec.allocate(shape.count()*4), false, false};
    exec.write(x.data.get(), data, shape.count()*4);
    return x;
}

template<class Exec> Tensor Engine<Exec>::project(const Tensor& x, const Buffer& weight, const Buffer& bias) {
    const auto& s = x.shape;
    need(s.c && weight.count && weight.count%s.c == 0, "projection weights differ");
    const Size out = weight.count/s.c;
    need(!bias.count || bias.count == out, "projection bias differs");
    Tensor y{{s.n, out, s.d, s.h, s.w}, exec.allocate(s.n*out*s.voxels()*4), false, false};
    if constexpr (requires { exec.project_gemm(x, static_cast<const float*>(nullptr), static_cast<const float*>(nullptr), out, y); }) {
        if (exec.project_gemm(x, raw<float>(weight.data), bias.count ? raw<float>(bias.data) : nullptr, out, y))
            return y;
    }
    exec.run(y.shape.count(), op::Project{span(x), map(x), raw<float>(weight.data),
                                          bias.count ? raw<float>(bias.data) : nullptr, out, raw<float>(y.data)});
    return y;
}

template<class Exec> void Engine<Exec>::center_mean(Tensor& x) {
    const auto& s = x.shape;
    const auto [mean, scale] = deviation(x, s.c, 0, 0, false);
    (void)scale;
    exec.run(s.count(), op::Shift{span(x), map(x), raw<float>(mean.data), true});
}

template<class Exec> void Engine<Exec>::align_phase_circular(Tensor& full_phase, Tensor& coarse_phase, const Tensor& band) {
    if constexpr (requires { exec.align_phase_gpu(full_phase, coarse_phase, band); }) {
        exec.align_phase_gpu(full_phase, coarse_phase, band);
        return;
    }
    const auto sums = phase_sums(full_phase, band);
    std::vector<float> offset(full_phase.shape.n, 0.f);
    for (Size n = 0; n < full_phase.shape.n; ++n)
        if (sums[n][2] > 1e-4) offset[n] = float(std::atan2(sums[n][0], sums[n][1])/6.283185307179586);
    shift(full_phase, offset);
    shift(coarse_phase, offset);
}

template<class Exec>
Tensor Engine<Exec>::build_refinement_input(const Tensor& features, const Tensor& ct, const Tensor& raw_ct,
                                            const Tensor& base, const Tensor& band, const Tensor& coarse,
                                            Size grid, const Buffer& cue_weight, const Buffer& cue_bias,
                                            Size cues) {
    if constexpr (requires { exec.refinement_input_gpu(features, ct, raw_ct, base, band, coarse, grid, cue_weight, cue_bias, cues); }) {
        return exec.refinement_input_gpu(features, ct, raw_ct, base, band, coarse, grid, cue_weight, cue_bias, cues);
    }
    (void)features; (void)ct; (void)raw_ct; (void)base; (void)band; (void)coarse;
    (void)grid; (void)cue_weight; (void)cue_bias; (void)cues;
    return {};
}

template<class Exec>
Tensor Engine<Exec>::refine_knots_bspline(const Tensor& raw_knots, float turns, std::array<Size, 3> half_sz,
                                          std::array<Size, 3> full_sz) {
    if constexpr (requires { exec.refine_knots_gpu(raw_knots, turns, half_sz, full_sz); }) {
        return exec.refine_knots_gpu(raw_knots, turns, half_sz, full_sz);
    }
    (void)raw_knots; (void)turns; (void)half_sz; (void)full_sz;
    return {};
}

template<class Exec> std::vector<float> Engine<Exec>::means(const Tensor& x) {
    const auto [mean, scale] = deviation(x, x.shape.c, 0, 0, false);
    return fetch<float>(mean, x.shape.n*x.shape.c);
}

template<class Exec> void Engine<Exec>::shift(Tensor& x, const std::vector<float>& values) {
    const auto& s = x.shape;
    need(values.size() == s.n || values.size() == s.n*s.c, "one shift per sample or per channel");
    const auto device = store(values);
    exec.run(s.count(), op::Shift{span(x), map(x), raw<float>(device.data), values.size() != s.n});
}

template<class Exec> std::vector<float> Engine<Exec>::area_pool(const Tensor& x, std::array<Size, 3> size) {
    const auto& s = x.shape;
    need(size[0] && size[1] && size[2] && size[0] <= s.d && size[1] <= s.h && size[2] <= s.w, "invalid pooled size");
    const Size count = s.n*s.c*size[0]*size[1]*size[2];
    auto out = buffer<float>(count);
    exec.run(count, op::AreaPool{span(x), map(x), s.d, s.h, s.w, size[0], size[1], size[2], raw<float>(out.data)});
    return fetch<float>(out, count);
}

template<class Exec>
std::vector<std::array<double, 3>> Engine<Exec>::phase_sums(const Tensor& phase, const Tensor& band) {
    const auto& s = phase.shape;
    need(s.c == 1 && band.shape.c == 1 && band.shape.n == s.n && band.shape.voxels() == s.voxels(),
         "phase and band differ");
    const Size length = 4096, chunks = (s.voxels()+length-1)/length;
    auto partial = buffer<double>(3*s.n*chunks);
    exec.run(s.n*chunks, op::PhaseSums{span(phase), span(band), map(phase), map(band), chunks, length,
                                       raw<double>(partial.data)});
    const auto host = fetch<double>(partial, 3*s.n*chunks);
    std::vector<std::array<double, 3>> sums(s.n, {0., 0., 0.});
    for (Size n = 0; n < s.n; ++n)
        for (Size k = 0; k < chunks; ++k)
            for (Size a = 0; a < 3; ++a) sums[n][a] += host[3*(n*chunks+k)+a];
    return sums;
}

template<class Exec>
std::vector<float> Engine<Exec>::phasor_pool(const Tensor& features, const Tensor& ct, const Tensor& raw_ct,
                                             const Tensor& base, const Tensor& band, Size grid) {
    const auto& s = features.shape;
    const auto same = [&](const Tensor& x) {
        return x.shape.c == 1 && x.shape.n == s.n && x.shape.d == s.d && x.shape.h == s.h && x.shape.w == s.w;
    };
    need(grid && s.d == s.h && s.h == s.w && s.d%grid == 0 && same(ct) && same(raw_ct) && same(base) && same(band),
         "invalid phasor inputs");
    const Size v = s.voxels(), quantities = 13 + 2*s.c, count = s.n*quantities*grid*grid*grid;
    auto cosine = buffer<float>(s.n*v), sine = buffer<float>(s.n*v);
    exec.run(s.n*v, op::Carrier{span(base), map(base), raw<float>(cosine.data), raw<float>(sine.data)});
    auto out = buffer<float>(count);
    exec.run(count, op::PhasorPool{span(features), span(ct), span(raw_ct), span(band), map(features), map(ct),
                                   map(raw_ct), map(band), raw<float>(cosine.data), raw<float>(sine.data), s.d,
                                   grid, raw<float>(out.data)});
    return fetch<float>(out, count);
}

template<class Exec> Tensor Engine<Exec>::orientation_normal(const Tensor& q) {
    const auto& s = q.shape;
    need(s.c == 5, "the orientation tensor has five channels");
    Tensor y{{s.n, 3, s.d, s.h, s.w}, exec.allocate(s.n*3*s.voxels()*4), false, false};
    exec.run(s.n*s.voxels(), op::OrientationNormal{span(q), map(q), raw<float>(y.data)});
    return y;
}

} // namespace wf::nn
