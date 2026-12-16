// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "afv_detail.hpp"
#include "wf/afv.hpp"
#include "wf/sampling.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <span>
#include <vector>

namespace wf::flow::winding_cut_detail {
using afv_detail::Index;
using wf::Stencil;
using afv_detail::checked;
using afv_detail::require;

struct TileView {
    const AfvTile& tile;
    PhysicalGrid grid{};
    Vec lo_xyz{}, hi_xyz{};

    TileView(const AfvTile& input, Shape shape) : tile(input) {
        const auto& dims = tile.probability.shape;
        require(dims.size() == 3 && dims == tile.phase.shape, "invalid AFV winding tile shape");
        Index n = 1;
        for (Index k = 0; k < 3; ++k) {
            require(dims[k] >= 2 && dims[k] <= shape[k] &&
                    tile.offset_zyx[k] <= shape[k] - dims[k], "AFV winding tile outside grid");
            n *= dims[k];
            grid.shape[k] = dims[k];
            grid.origin[2 - k] = double(tile.offset_zyx[k]);
            grid.spacing[2 - k] = 1;
            lo_xyz[2 - k] = grid.origin[2 - k];
            hi_xyz[2 - k] = grid.origin[2 - k] + double(dims[k] - 1);
        }
        require(tile.probability.data.size() == n && tile.phase.data.size() == n,
                "invalid AFV winding tile data");
        for (auto p : tile.probability.data) require(p >= 0 && p <= 1, "invalid AFV surface probability");
        for (auto p : tile.phase.data) checked(p);
        if (auto f = tile.feather) {
            require(f->shape == dims && f->data.size() == n, "invalid AFV feather shape");
            for (auto v : f->data) require(checked(v) >= 0, "negative AFV feather");
        }
        if (auto e = tile.embedding) {
            require(!tile.embedding_at, "duplicate AFV embedding sources");
            require(e->shape.size() == 4 && std::equal(dims.begin(), dims.end(), e->shape.begin())
                    && e->shape[3] && e->data.size() / n == e->shape[3] && e->data.size() % n == 0,
                    "invalid AFV embedding shape");
            for (double v : e->data) checked(v);
        }
    }

    bool contains(Vec p) const {
        for (Index k = 0; k < 3; ++k)
            if (!(p[k] >= lo_xyz[k] && p[k] <= hi_xyz[k])) return false;
        return true;
    }
};

inline double sample(const Array& array, const Stencil& stencil, Index channel = 0, Index width = 1) {
    double result = 0;
    for (auto [id, w] : stencil) result += w * array.data[id * width + channel];
    return checked(result);
}

inline std::vector<double> sample_embedding(const AfvTile& tile, const Stencil& stencil) {
    std::vector<double> values;
    if (auto e = tile.embedding) {
        values.resize(e->shape.back());
        for (Index k = 0; k < values.size(); ++k)
            values[k] = sample(*e, stencil, k, values.size());
    } else {
        for (auto [id, w] : stencil) {
            if (!w) continue;
            const auto vector = tile.embedding_at(id);
            if (values.empty()) values.resize(vector.size());
            require(!values.empty() && vector.size() == values.size(), "invalid sampled embedding");
            for (Index k = 0; k < values.size(); ++k) values[k] += w * checked(vector[k]);
        }
    }
    return values;
}

inline double eval_factor(const AfvTile& tile, const Stencil& left, const Stencil& right,
                          double cut_phase_turns, double cut_min_cosine,
                          double soft_phase_turns = 0.0) {
    if (sample(tile.probability, left) < 0.3 || sample(tile.probability, right) < 0.3)
        return 1.0;
    const double delta = std::abs(checked(sample(tile.phase, left) - sample(tile.phase, right)));
    if (delta >= cut_phase_turns) return 0.0;
    if ((tile.embedding || tile.embedding_at) && delta >= 0.25) {
        const auto l = sample_embedding(tile, left), r = sample_embedding(tile, right);
        require(l.size() == r.size(), "inconsistent sampled embeddings");
        double aa = 0.0, bb = 0.0, ab = 0.0;
        for (Index k = 0; k < l.size(); ++k) {
            const double lx = l[k], ry = r[k];
            aa += lx * lx;
            bb += ry * ry;
            ab += lx * ry;
        }
        const double nx = std::sqrt(checked(aa)), ny = std::sqrt(checked(bb));
        if (nx > 1e-6 && ny > 1e-6 && checked(ab) / nx / ny < cut_min_cosine)
            return 0.0;
    }
    if (soft_phase_turns > 0.0 && delta > soft_phase_turns) {
        const double t = std::clamp((delta - soft_phase_turns) / (cut_phase_turns - soft_phase_turns), 0.0, 1.0);
        return 0.5 * (1.0 + std::cos(std::numbers::pi * t));
    }
    return 1.0;
}

struct TileHit {
    bool covered = false;
    double strength = -1.0;
    double factor = 1.0;
};

// Evaluate one winding tile only if it improves on `min_strength`, avoiding
// phase and embedding interpolation on dominated or disjoint tiles.
inline TileHit evaluate_tile(const TileView& view, Vec a, Vec b, double min_strength,
                             double cut_phase_turns, double cut_min_cosine,
                             double soft_phase_turns = 0.0) {
    if (!view.contains(a) || !view.contains(b)) return {};
    if (!view.tile.feather && 1.0 <= min_strength) return {};
    const auto x = view.grid.point_stencil(a), y = view.grid.point_stencil(b);
    if (!x || !y) return {};
    const auto* f = view.tile.feather;
    const double strength = f ? std::min(sample(*f, *x), sample(*f, *y)) : 1.0;
    if (strength <= min_strength) return {};
    return {true, strength, eval_factor(view.tile, *x, *y, cut_phase_turns, cut_min_cosine, soft_phase_turns)};
}

// Choose a single prediction tile for both endpoints. Differences within a
// tile are insensitive to the component's global sign and level.
inline double pair_factor(Vec a, Vec b, std::span<const TileView> tiles,
                          double cut_phase_turns, double cut_min_cosine,
                          double soft_phase_turns = 0.0) {
    const AfvTile* best = nullptr;
    double score = -1.0;
    Stencil left{}, right{};
    for (const auto& view : tiles) {
        if (!view.contains(a) || !view.contains(b)) continue;
        const auto x = view.grid.point_stencil(a), y = view.grid.point_stencil(b);
        if (!x || !y) continue;
        const auto* f = view.tile.feather;
        const double strength = f ? std::min(sample(*f, *x), sample(*f, *y)) : 1.0;
        if (strength <= score) continue;
        best = &view.tile;
        score = strength;
        left = *x;
        right = *y;
    }
    if (!best) return 1.0;
    return eval_factor(*best, left, right, cut_phase_turns, cut_min_cosine, soft_phase_turns);
}

inline bool jump(Vec a, Vec b, std::span<const TileView> tiles,
                 double cut_phase_turns, double cut_min_cosine) {
    return pair_factor(a, b, tiles, cut_phase_turns, cut_min_cosine, 0.0) == 0.0;
}

} // namespace wf::flow::winding_cut_detail
