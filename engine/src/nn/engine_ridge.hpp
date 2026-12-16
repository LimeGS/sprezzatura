#pragma once
#include "kernels_ridge.hpp"

namespace wf::nn {

template<class Exec>
std::array<std::vector<flow::RidgeNode>, 2> Engine<Exec>::ridge_nodes(const Tensor& p, Size sample, Size border,
                                                                      const RidgeMeasure& o) {
    const auto& shape = p.shape;
    need(shape.c == 2 && shape.d == shape.h && shape.h == shape.w && sample < shape.n && !p.half && !p.last &&
         border >= 8 && 2*border < shape.w && shape.w <= 1024, "invalid ridge input");
    const Size width = shape.w, v = width*width*width;
    const float* probability = raw<float>(p.data) + sample*2*v;
    // A normalised Gaussian filter of `count` stacked volumes; samples outside are zero.
    const auto blur = [&](const float* source, Size count, float sigma, long radius) {
        std::vector<float> kernel(std::size_t(2*radius+1));
        float sum = 0;
        for (long k = -radius; k <= radius; ++k) sum += kernel[std::size_t(k+radius)] = std::exp(-.5f*(float(k)/sigma)*(float(k)/sigma));
        for (auto& value : kernel) value /= sum;
        const auto weights = store(kernel);
        auto a = buffer<float>(count*v), b = buffer<float>(count*v);
        exec.run(count*v, op::Filter<float>{source, raw<float>(a.data), width, width, width, 0, radius, raw<float>(weights.data), false});
        exec.run(count*v, op::Filter<float>{raw<float>(a.data), raw<float>(b.data), width, width, width, 1, radius, raw<float>(weights.data), false});
        exec.run(count*v, op::Filter<float>{raw<float>(b.data), raw<float>(a.data), width, width, width, 2, radius, raw<float>(weights.data), false});
        return a;
    };
    const auto products = [&](const float* volume, float sigma, long radius) {
        auto raw_products = buffer<float>(6*v);
        exec.run(v, op::GradientProducts{volume, raw<float>(raw_products.data), width, width, width});
        return blur(raw<float>(raw_products.data), 6, sigma, radius);
    };
    const auto s = blur(probability, 2, o.smooth, 3);
    const float* family[2]{raw<float>(s.data), raw<float>(s.data)+v};
    const long slab_radius = std::max<long>(2, std::min<long>(long(2*o.slab_sigma), long(border)-4));
    Buffer slab;
    {
        auto signed_volume = buffer<float>(v);
        exec.run(v, op::Difference{family[0], family[1], raw<float>(signed_volume.data)});
        slab = products(raw<float>(signed_volume.data), o.slab_sigma, slab_radius);
    }
    std::array<std::vector<flow::RidgeNode>, 2> out;
    double exposure[2]{};
    for (int f = 0; f < 2; ++f) {
        auto mask = buffer<std::uint8_t>(v);
        exec.run(v, op::Candidate{family[f], width, border, o.min_strength, raw<std::uint8_t>(mask.data)});
        const auto marked = fetch<std::uint8_t>(mask, v);
        std::vector<std::uint32_t> at;
        for (Size i = 0; i < v; ++i)
            if (marked[i]) at.push_back(std::uint32_t(i));
        if (at.empty()) continue;
        const auto tangent = products(family[f], o.tangent_sigma, 4);
        const auto candidates = store(at);
        auto records = buffer<float>(12*at.size());
        auto keep = buffer<std::uint8_t>(at.size());
        Buffer margins;
        if (o.margin_risk) margins = buffer<float>(at.size());
        exec.run(at.size(), op::MeasureRidge{family[f], family[1-f], raw<float>(tangent.data), raw<float>(slab.data),
                                             raw<std::uint32_t>(candidates.data), width, o.slab_ratio, o.contact,
                                             o.bump, raw<float>(records.data), raw<std::uint8_t>(keep.data),
                                             raw<float>(margins.data)});
        if (o.margin_risk) {
            // A near tie has unit weight. A gap of 0.0001 has half weight.
            // This is a ranking statistic, never an epsilon in peak selection.
            for (const float gap : fetch<float>(margins, at.size())) {
                if (gap == 2.f) continue;
                const double distance = double(gap)*1e4;
                exposure[f] += 1./(1.+distance*distance);
            }
        }
        const auto kept_flags = fetch<std::uint8_t>(keep, at.size());
        std::vector<std::uint32_t> kept;
        for (Size i = 0; i < at.size(); ++i)
            if (kept_flags[i]) kept.push_back(std::uint32_t(i));
        if (kept.empty()) continue;
        const auto index = store(kept);
        auto gathered = buffer<float>(12*kept.size());
        exec.run(kept.size(), op::GatherRecords{raw<float>(records.data), raw<std::uint32_t>(index.data), 12,
                                                raw<float>(gathered.data)});
        const auto nodes = fetch<float>(gathered, 12*kept.size());
        // The usual width is the lower median over the nodes without a contact.
        std::vector<float> clear;
        for (Size i = 0; i < kept.size(); ++i)
            if (!(int(nodes[12*i+11]) & 1)) clear.push_back(nodes[12*i+10]);
        float reference = 0;
        if (!clear.empty()) {
            const auto middle = clear.begin() + std::ptrdiff_t((clear.size()-1)/2);
            std::nth_element(clear.begin(), middle, clear.end());
            reference = *middle;
        }
        for (Size i = 0; i < kept.size(); ++i) {
            const float* r = &nodes[12*i];
            if (int(r[11]) || r[10] > o.fused*reference) continue;
            flow::RidgeNode node;
            for (int k = 0; k < 3; ++k) {
                node.position[k] = r[k];
                node.direction[k] = r[3+k];
                node.normal[k] = r[6+k];
            }
            node.strength = r[9];
            out[std::size_t(f)].push_back(node);
        }
    }
    if (o.margin_risk) {
        double risk = 0;
        for (Size f = 0; f < 2; ++f) {
            const double count = double(std::max<Size>(1, out[f].size()));
            risk = std::max(risk, exposure[f]/(count+exposure[f]));
        }
        *o.margin_risk = std::nearbyint(risk*1e6)/1e6;
    }
    return out;
}

} // namespace wf::nn
