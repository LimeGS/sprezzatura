#pragma once
#include "kernels_ridge.hpp"

#include <array>
#include <cmath>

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
    struct CandidateNode {
        flow::RidgeNode node{};
        bool weak = false;
        float ratio = 0.f;
    };
    std::array<std::vector<CandidateNode>, 2> candidates_out;
    bool any_weak = false;
    double exposure[2]{};
    for (int f = 0; f < 2; ++f) {
        auto mask = buffer<std::uint8_t>(v);
        exec.run(v, op::Candidate{family[f], width, border, o.min_strength, raw<std::uint8_t>(mask.data)});
        Buffer candidates;
        Size n_at = 0;
        if constexpr (requires { exec.compact_u8(static_cast<const std::uint8_t*>(nullptr), v, candidates, n_at); }) {
            exec.compact_u8(raw<std::uint8_t>(mask.data), v, candidates, n_at);
            if (n_at == 0) continue;
        } else {
            const auto marked = fetch<std::uint8_t>(mask, v);
            std::vector<std::uint32_t> at;
            for (Size i = 0; i < v; ++i)
                if (marked[i]) at.push_back(std::uint32_t(i));
            if (at.empty()) continue;
            n_at = at.size();
            candidates = store(at);
        }
        const auto tangent = products(family[f], o.tangent_sigma, 4);
        auto records = buffer<float>(13*n_at);
        auto keep = buffer<std::uint8_t>(n_at);
        Buffer margins;
        if (o.margin_risk) margins = buffer<float>(n_at);
        exec.run(n_at, op::MeasureRidge{probability+Size(f)*v, border, family[f], family[1-f], raw<float>(tangent.data), raw<float>(slab.data),
                                        raw<std::uint32_t>(candidates.data), width, o.slab_ratio, o.contact,
                                        o.bump, raw<float>(records.data), raw<std::uint8_t>(keep.data),
                                        raw<float>(margins.data)});
        if (o.margin_risk) {
            // A near tie has unit weight. A gap of 0.0001 has half weight.
            // This is a ranking statistic, never an epsilon in peak selection.
            for (const float gap : fetch<float>(margins, n_at)) {
                if (gap == 2.f) continue;
                const double distance = double(gap)*1e4;
                exposure[f] += 1./(1.+distance*distance);
            }
        }
        Buffer index;
        Size n_kept = 0;
        if constexpr (requires { exec.compact_u8(static_cast<const std::uint8_t*>(nullptr), n_at, index, n_kept); }) {
            exec.compact_u8(raw<std::uint8_t>(keep.data), n_at, index, n_kept);
            if (n_kept == 0) continue;
        } else {
            const auto kept_flags = fetch<std::uint8_t>(keep, n_at);
            std::vector<std::uint32_t> kept;
            for (Size i = 0; i < n_at; ++i)
                if (kept_flags[i]) kept.push_back(std::uint32_t(i));
            if (kept.empty()) continue;
            n_kept = kept.size();
            index = store(kept);
        }
        auto gathered = buffer<float>(13*n_kept);
        exec.run(n_kept, op::GatherRecords{raw<float>(records.data), raw<std::uint32_t>(index.data), 13,
                                           raw<float>(gathered.data)});
        const auto nodes = fetch<float>(gathered, 13*n_kept);
        // The usual width is the lower median over the nodes without a contact or weak normal.
        std::vector<float> clear;
        for (Size i = 0; i < n_kept; ++i)
            if (!(int(nodes[13*i+11]) & 9)) clear.push_back(nodes[13*i+10]);
        float reference = 0;
        if (!clear.empty()) {
            const auto middle = clear.begin() + std::ptrdiff_t((clear.size()-1)/2);
            std::nth_element(clear.begin(), middle, clear.end());
            reference = *middle;
        }
        for (Size i = 0; i < n_kept; ++i) {
            const float* r = &nodes[13*i];
            const int code = int(r[11]) + (r[10] > o.fused*reference ? 4 : 0);
            // A weak normal (flag 8) is kept when weak_normal is set and regularised below.
            if (code && !(code == 8 && o.weak_normal)) continue;
            CandidateNode item;
            for (int k = 0; k < 3; ++k) {
                item.node.position[k] = r[k];
                item.node.direction[k] = r[3+k];
                item.node.normal[k] = r[6+k];
            }
            item.node.strength = r[9];
            item.weak = (code == 8);
            item.ratio = r[12];
            any_weak = any_weak || item.weak;
            candidates_out[std::size_t(f)].push_back(item);
        }
    }
    if (o.weak_normal && any_weak) {
        // Propagate reliable sheet normals across both families into weak-normal patches
        // via a smoothed coarse 3D orientation tensor grid (pitch 8 samples).
        constexpr Size cell = 8;
        const Size gw = (width + cell - 1) / cell;
        const Size gv = gw * gw * gw;
        std::vector<double> grid(7 * gv, 0.0);
        for (int f = 0; f < 2; ++f) {
            for (const auto& cn : candidates_out[std::size_t(f)]) {
                const float* pos = cn.node.position;
                const Size gx = std::min(Size(std::max(0.f, pos[0])) / cell, gw - 1);
                const Size gy = std::min(Size(std::max(0.f, pos[1])) / cell, gw - 1);
                const Size gz = std::min(Size(std::max(0.f, pos[2])) / cell, gw - 1);
                const Size cell_idx = (gz * gw + gy) * gw + gx;
                const double w = double(cn.node.strength) *
                    (!cn.weak ? std::clamp(double(cn.ratio) - 1.0, 0.5, 4.0) : 0.02);
                const float* n = cn.node.normal;
                Size k = 0;
                for (int a = 0; a < 3; ++a)
                    for (int b = a; b < 3; ++b)
                        grid[k++ * gv + cell_idx] += w * double(n[a]) * double(n[b]);
                grid[6 * gv + cell_idx] += w;
            }
        }
        constexpr long blur_r = 3;
        constexpr double blur_sigma = 1.5;
        std::array<double, 2 * blur_r + 1> kernel{};
        double ksum = 0.0;
        for (long k = -blur_r; k <= blur_r; ++k) {
            const double d = double(k) / blur_sigma;
            kernel[std::size_t(k + blur_r)] = std::exp(-0.5 * d * d);
            ksum += kernel[std::size_t(k + blur_r)];
        }
        for (double& kv : kernel) kv /= ksum;
        std::vector<double> tmp(7 * gv, 0.0);
        for (int axis = 0; axis < 3; ++axis) {
            const long stride = axis == 0 ? long(gw * gw) : axis == 1 ? long(gw) : 1L;
            const long lim = long(gw);
            for (Size ch = 0; ch < 7; ++ch) {
                const double* src = grid.data() + ch * gv;
                double* dst = tmp.data() + ch * gv;
                for (long z = 0; z < lim; ++z) {
                    for (long y = 0; y < lim; ++y) {
                        for (long x = 0; x < lim; ++x) {
                            const long coord = axis == 0 ? z : axis == 1 ? y : x;
                            const long base_idx = (z * lim + y) * lim + x - coord * stride;
                            double acc = 0.0;
                            for (long k = -blur_r; k <= blur_r; ++k) {
                                const long p_coord = coord + k;
                                if (p_coord >= 0 && p_coord < lim)
                                    acc += kernel[std::size_t(k + blur_r)] * src[Size(base_idx + p_coord * stride)];
                            }
                            dst[(Size(z) * gw + Size(y)) * gw + Size(x)] = acc;
                        }
                    }
                }
            }
            grid.swap(tmp);
        }
        const auto sample_grid = [&](Size ch, double fx, double fy, double fz) {
            if (gw == 1) return grid[ch * gv];
            const double top = double(gw - 1);
            const double px = std::clamp(fx, 0.0, top);
            const double py = std::clamp(fy, 0.0, top);
            const double pz = std::clamp(fz, 0.0, top);
            const long bx = std::min(long(std::floor(px)), long(gw) - 2);
            const long by = std::min(long(std::floor(py)), long(gw) - 2);
            const long bz = std::min(long(std::floor(pz)), long(gw) - 2);
            const double ux = px - double(bx), uy = py - double(by), uz = pz - double(bz);
            const double* vol = grid.data() + ch * gv;
            double acc = 0.0;
            for (int dz = 0; dz < 2; ++dz)
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx) {
                        const double wt = (dx ? ux : 1.0 - ux) * (dy ? uy : 1.0 - uy) * (dz ? uz : 1.0 - uz);
                        acc += wt * vol[(Size(bz + dz) * gw + Size(by + dy)) * gw + Size(bx + dx)];
                    }
            return acc;
        };
        for (int f = 0; f < 2; ++f) {
            for (auto& cn : candidates_out[std::size_t(f)]) {
                if (!cn.weak) continue;
                const double fx = double(cn.node.position[0]) / double(cell) - 0.5;
                const double fy = double(cn.node.position[1]) / double(cell) - 0.5;
                const double fz = double(cn.node.position[2]) / double(cell) - 0.5;
                const double w_interp = sample_grid(6, fx, fy, fz);
                if (!(w_interp > 0.05)) continue;
                double t_mat[6]{};
                for (Size k = 0; k < 6; ++k) t_mat[k] = sample_grid(k, fx, fy, fz);
                double evals[3]{}, evec[3]{};
                op::eigenvalues3(t_mat, evals);
                op::eigenvector3(t_mat, evals[2], evec);
                const float* t = cn.node.direction;
                const double along = evec[0]*double(t[0]) + evec[1]*double(t[1]) + evec[2]*double(t[2]);
                double n_proj[3]{evec[0] - along*double(t[0]), evec[1] - along*double(t[1]), evec[2] - along*double(t[2])};
                const double plen = std::sqrt(n_proj[0]*n_proj[0] + n_proj[1]*n_proj[1] + n_proj[2]*n_proj[2]);
                if (plen > 0.3) {
                    for (int k = 0; k < 3; ++k) cn.node.normal[k] = float(n_proj[k] / plen);
                }
            }
        }
    }
    std::array<std::vector<flow::RidgeNode>, 2> out;
    for (int f = 0; f < 2; ++f) {
        out[std::size_t(f)].reserve(candidates_out[std::size_t(f)].size());
        for (const auto& cn : candidates_out[std::size_t(f)])
            out[std::size_t(f)].push_back(cn.node);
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
