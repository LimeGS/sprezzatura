#pragma once

#include "turn_metric.hpp"
#include <stdexcept>

namespace wf::flow::material_fit {
using turn_metric::cross3;
using turn_metric::diff;
using turn_metric::dot3;
using turn_metric::Index;
using turn_metric::xyz;

struct Options {
    Index iterations = 32;
    double radius = 0.5; // Units of output pitch, around the uncorrected material point.
    double tether = 0.025;
    double normal_weight = 0.12;
};
inline Vec scale3(Vec a, double s) {
    for (double &x : a)
        x *= s;
    return a;
}
inline Vec add3(Vec a, Vec b) {
    for (Index k = 0; k < 3; ++k)
        a[k] += b[k];
    return a;
}
inline Vec project(Vec a, double radius) {
    const double norm2 = dot3(a, a);
    return norm2 > radius * radius ? scale3(a, radius / std::sqrt(norm2)) : a;
}

// One vertex moves at a time in a triangle. Derivatives u and v are normalized
// by pitch. Their differential in the free coordinate is (du I, dv I).
struct Corner {
    Vec u, v, n;
    double du, dv;
    bool positive;
    double energy(Vec delta, double nw, Vec *gradient) const {
        const Vec a = add3(u, scale3(delta, du)), b = add3(v, scale3(delta, dv));
        const Vec normal = cross3(a, b);
        const double area2 = dot3(normal, normal);
        if (positive && dot3(normal, n) <= 0)
            return std::numeric_limits<double>::infinity();
        constexpr double eps = 1e-7;
        const double x = dot3(a, a), y = dot3(a, b), z = dot3(b, b);
        const double determinant = area2 + eps * (x + z + eps);
        const double inv00 = (z + eps) / determinant, inv11 = (x + eps) / determinant, inv01 = -y / determinant;
        const double an = dot3(a, n), bn = dot3(b, n);
        if (gradient) {
            // d tr(G + (G+eps I)^-1) / dG = I - (G+eps I)^-2
            const double p = 1 - inv00 * inv00 - inv01 * inv01;
            const double q = -inv01 * (inv00 + inv11);
            const double r = 1 - inv11 * inv11 - inv01 * inv01;
            for (Index k = 0; k < 3; ++k)
                (*gradient)[k] +=
                    2 * ((du * p + dv * q) * a[k] + (du * q + dv * r) * b[k] + nw * (du * an + dv * bn) * n[k]);
        }
        return x + z + inv00 + inv11 - 4 + nw * (an * an + bn * bn);
    }
};

// The only mutable quantities are material XYZ. Both the CT sampling points
// and the normal used for CT rendering stay outside this optimization.
inline void solve(Grid &grid, double pitch, const Options &opt) {
    if (!opt.iterations || opt.radius == 0)
        return;
    const Index h = grid.mask.shape.at(0), w = grid.mask.shape.at(1);
    if (h < 2 || w < 2)
        return;
    const Array anchor = grid.xyz;
    const auto &mask = grid.mask.data;
    auto update = [&](Index row, Index col) {
        const Index j = row * w + col;
        if (!mask[j])
            return;
        std::array<Corner, 6> ring;
        Index count = 0;
        const Vec current = xyz(grid.xyz, j);
        const Vec displacement = scale3(diff(current, xyz(anchor, j)), 1 / pitch);
        auto triangle = [&](Index i, Index b, Index c) {
            if (i != j && b != j && c != j)
                return;
            const Vec a = xyz(grid.xyz, i);
            const Vec u = scale3(diff(xyz(grid.xyz, b), a), 1 / pitch);
            const Vec v = scale3(diff(xyz(grid.xyz, c), a), 1 / pitch);
            const Vec n = scale3(add3(xyz(grid.normals, i), add3(xyz(grid.normals, b), xyz(grid.normals, c))), 1. / 3);
            ring[count++] = {
                u, v, n, double(b == j) - double(i == j), double(c == j) - double(i == j), dot3(cross3(u, v), n) > 0};
        };
        for (Index y = row ? row - 1 : 0; y <= row && y + 1 < h; ++y)
            for (Index x = col ? col - 1 : 0; x <= col && x + 1 < w; ++x) {
                const Index i = y * w + x;
                if (mask[i] && mask[i + 1] && mask[i + w] && mask[i + w + 1]) {
                    triangle(i, i + 1, i + w);
                    triangle(i + w + 1, i + w, i + 1);
                }
            }
        if (!count)
            return;
        const double tether = opt.tether * double(count);
        Vec grad = scale3(displacement, 2 * tether);
        double e0 = tether * dot3(displacement, displacement);
        for (Index f = 0; f < count; ++f)
            e0 += ring[f].energy({}, opt.normal_weight, &grad);
        Vec step = project(scale3(grad, -0.105 / double(count)), 0.125);
        for (Index ls = 0; ls < 12; ++ls) {
            const Vec candidate = project(add3(displacement, step), opt.radius);
            const Vec delta = diff(candidate, displacement);
            if (dot3(delta, delta) < 1.e-20)
                return;
            double test = tether * dot3(candidate, candidate);
            for (Index f = 0; f < count; ++f)
                test += ring[f].energy(delta, opt.normal_weight, nullptr);
            if (std::isfinite(test) && test < e0) {
                for (Index k = 0; k < 3; ++k)
                    grid.xyz.data[3 * j + k] = anchor.data[3 * j + k] + pitch * candidate[k];
                return;
            }
            step = scale3(step, 0.5);
        }
    };
    // Four colors ensure that no two active vertices read or write the
    // same quad, even for very thin grids and along worker boundaries.
    for (Index k = 0; k < opt.iterations; ++k)
        for (Index phase = 0; phase < 4; ++phase) {
            const Index color = (k % 2 ? 3 - phase : phase);
            detail::parallel_chunks((h + 1) / 2, 16, [&](Index, Index, Index first, Index last) {
                for (Index y = 2 * first + (color >> 1); y < 2 * last && y < h; y += 2)
                    for (Index x = color & 1; x < w; x += 2)
                        update(y, x);
            });
        }
}
} // namespace wf::flow::material_fit
