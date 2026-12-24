#pragma once
#include "kernels_winding.hpp"

namespace wf::nn {

template<class Exec>
WindingNodes Engine<Exec>::winding_nodes(const Tensor& band, const Tensor& normal, const Tensor& phase,
                                         const Tensor& embedding, Size sample, std::array<Size, 3> shape,
                                         const std::uint8_t* ct, Size ratio, double spacing, int invalid) {
    return winding_nodes_resident(band, normal, phase, embedding, sample, shape, ct, nullptr, ratio, spacing, invalid);
}

template<class Exec>
WindingNodes Engine<Exec>::winding_nodes_resident(const Tensor& band, const Tensor& normal, const Tensor& phase,
                                                  const Tensor& embedding, Size sample, std::array<Size, 3> shape,
                                                  const std::uint8_t* ct, const Tensor* ct_dev, Size ratio,
                                                  double spacing, int invalid) {
    const auto& p = band.shape;
    need(band.shape.c == 1 && normal.shape.c == 3 && phase.shape.c == 1 && sample < p.n && ratio >= 1 &&
         normal.shape.n == p.n && phase.shape.n == p.n && embedding.shape.n == p.n &&
         normal.shape.voxels() == p.voxels() && phase.shape.voxels() == p.voxels() && shape[0] >= 2 &&
         shape[1] >= 2 && shape[2] >= 2 && shape[0] <= p.d && shape[1] <= p.h && shape[2] <= p.w && spacing > 0,
         "invalid winding maps");
    const Size v = shape[0]*shape[1]*shape[2];
    const op::Window win{sample, shape[0], shape[1], shape[2], p.h, p.w};
    if constexpr (requires { exec.winding_nodes_gpu(band, normal, phase, embedding, sample, shape, ct, ct_dev, ratio, spacing, invalid); }) {
        return exec.winding_nodes_gpu(band, normal, phase, embedding, sample, shape, ct, ct_dev, ratio, spacing, invalid);
    }
    Buffer bytes;
    const bool masked = invalid >= 0 && ct;
    if (masked) {
        bytes = buffer<std::uint8_t>(v);
        exec.write(bytes.data.get(), ct, v);
    }
    const std::uint8_t* mask = masked ? raw<std::uint8_t>(bytes.data) : nullptr;
    auto gradient = buffer<double>(3*v);
    exec.run(v, op::PhaseGradient{span(phase), map(phase), win, spacing, spacing, spacing, raw<double>(gradient.data)});
    // scipy.ndimage.gaussian_filter(sigma=1, mode="nearest")
    std::vector<double> kernel(9);
    double sum = 0;
    for (std::size_t idx = 0; idx < 9; ++idx) {
        const int k = static_cast<int>(idx) - 4;
        sum += kernel[idx] = std::exp(-.5*double(k)*double(k));
    }
    for (auto& value : kernel) value /= sum;
    const auto weights = store(kernel);
    auto smooth = buffer<double>(3*v), scratch = buffer<double>(3*v);
    exec.run(3*v, op::Filter<double>{raw<double>(gradient.data), raw<double>(smooth.data), shape[0], shape[1], shape[2], 0, 4, raw<double>(weights.data), true});
    exec.run(3*v, op::Filter<double>{raw<double>(smooth.data), raw<double>(scratch.data), shape[0], shape[1], shape[2], 1, 4, raw<double>(weights.data), true});
    exec.run(3*v, op::Filter<double>{raw<double>(scratch.data), raw<double>(smooth.data), shape[0], shape[1], shape[2], 2, 4, raw<double>(weights.data), true});
    scratch = {};
    const Size length = 4096, chunks = (v+length-1)/length;
    auto partial = buffer<double>(chunks);
    exec.run(chunks, op::Agreement{span(band), span(normal), map(band), map(normal), win, mask, invalid,
                                   raw<double>(smooth.data), length, raw<double>(partial.data)});
    double agreement = 0;
    for (const double part : fetch<double>(partial, chunks)) agreement += part;
    WindingNodes out;
    for (int a = 0; a < 3; ++a) out.nodes[std::size_t(a)] = (shape[std::size_t(a)]+ratio-1)/ratio;
    const Size nodes = out.nodes[0]*out.nodes[1]*out.nodes[2], channels = embedding.shape.c;
    out.channels = channels;
    auto probability = buffer<float>(nodes), aligned = buffer<float>(3*nodes), node_phase = buffer<float>(nodes);
    auto node_gradient = buffer<double>(3*nodes);
    auto node_embedding = buffer<std::uint16_t>(nodes*channels);
    exec.run(nodes, op::FieldNode{span(band), span(normal), span(phase), span(embedding), map(band), map(normal),
                                  map(phase), map(embedding), win, mask, invalid, raw<double>(gradient.data),
                                  raw<double>(smooth.data), agreement >= 0 ? 1. : -1., ratio, out.nodes[1],
                                  out.nodes[2], embedding.shape.d, embedding.shape.h, embedding.shape.w, p.d,
                                  raw<float>(probability.data), raw<float>(aligned.data), raw<float>(node_phase.data),
                                  raw<double>(node_gradient.data), raw<std::uint16_t>(node_embedding.data)});
    out.surface_prob = fetch<float>(probability, nodes);
    out.normal_xyz = fetch<float>(aligned, 3*nodes);
    out.phase = fetch<float>(node_phase, nodes);
    out.grad_phi_xyz = fetch<double>(node_gradient, 3*nodes);
    out.embedding = fetch<std::uint16_t>(node_embedding, nodes*channels);
    const auto finite32 = [](const std::vector<float>& values) {
        return std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); });
    };
    out.finite = finite32(out.surface_prob) && finite32(out.normal_xyz) && finite32(out.phase) &&
                 std::all_of(out.grad_phi_xyz.begin(), out.grad_phi_xyz.end(), [](double x) { return std::isfinite(x); }) &&
                 std::none_of(out.embedding.begin(), out.embedding.end(),
                              [](std::uint16_t h) { return (h & 0x7c00) == 0x7c00; });
    return out;
}

} // namespace wf::nn
