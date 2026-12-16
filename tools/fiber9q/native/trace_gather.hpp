// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "trace_aux.hpp"
#include "tensor.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace f9trace {

#ifdef WF_NN_CUDA
void gather_gpu(const float* logits, std::size_t volume, const float* indices,
                std::size_t count, float* sampled);
#endif

inline Aux decode_aux(const float* row, std::size_t stride) {
    for (std::size_t c = 0; c < 13; ++c)
        if (!std::isfinite(row[c*stride])) throw std::runtime_error("nonfinite auxiliary logit");
    auto sigmoid = [](float x) {
        const float t = std::exp(-std::abs(x));
        return (x < 0 ? t : 1.f)/(1.f+t);
    };
    Aux a{};
    a.centre = sigmoid(row[0]);
    for (std::size_t j = 0; j < 3; ++j) {
        a.direction[j] = row[(1+j)*stride];
        a.offset[j] = .5f*std::tanh(row[(4+j)*stride]);
    }
    for (std::size_t j = 0; j < 6; ++j) a.affinity[j] = sigmoid(row[(7+j)*stride]);
    return a;
}

// After ridge extraction, the two probability planes become scratch space.
// Transfer only a flat index and 13 logits per node. The GPU receives raw
// uint32 bits in exact float storage (384^3 exceeds float's exact integers).
inline AuxRows gather_aux(wf::nn::Backend* gpu, const wf::nn::Tensor& logits, wf::nn::Tensor scratch,
                          const std::array<std::vector<wf::flow::RidgeNode>, 2>& nodes) {
    const auto side = logits.shape.w, volume = logits.shape.voxels();
    if (side < 2 || side > 384 || logits.shape != wf::nn::Shape{1,16,side,side,side} ||
        logits.half || logits.last || !logits.data)
        throw std::runtime_error("invalid auxiliary layout");
    const auto* data = static_cast<const float*>(logits.data.get());
    std::vector<float> indices;
    indices.reserve(nodes[0].size()+nodes[1].size());
    for (const auto& family : nodes) for (const auto& node : family) {
        std::size_t index = 0;
        for (int i = 2; i >= 0; --i) {
            const auto v = std::round(node.position[i]);
            if (!(v >= 0 && v < float(side))) throw std::runtime_error("invalid auxiliary position");
            index = index*side + std::size_t(v);
        }
        indices.push_back(std::bit_cast<float>(std::uint32_t(index)));
    }
    AuxRows out;
    for (std::size_t f = 0; f < 2; ++f) out[f].reserve(nodes[f].size());
    auto append = [&](Aux a) { out[out[0].size()==nodes[0].size()].push_back(a); };
    if (!gpu) {
        for (auto i : indices) append(decode_aux(data+3*volume+std::bit_cast<std::uint32_t>(i),volume));
        return out;
    }
#ifdef WF_NN_CUDA
    if (scratch.shape != wf::nn::Shape{1,2,side,side,side} || scratch.half || scratch.last || !scratch.data)
        throw std::runtime_error("invalid auxiliary scratch");
    for (std::size_t start = 0; start < indices.size();) {
        const auto n = std::min(2*volume/13,indices.size()-start);
        auto positions = gpu->exact({1,1,1,1,n},indices.data()+start);
        scratch.shape = {1,13,1,1,n};
        gather_gpu(data,volume,static_cast<const float*>(positions.data.get()),n,
                   static_cast<float*>(scratch.data.get()));
        auto sampled = gpu->download(scratch);
        for (std::size_t i = 0; i < n; ++i) append(decode_aux(sampled.data()+i,n));
        start += n;
    }
    return out;
#else
    (void)scratch;
    throw std::runtime_error("CUDA unavailable for auxiliary gathering");
#endif
}

} // namespace f9trace
