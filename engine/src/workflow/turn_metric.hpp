#pragma once
// Final turn metric. Units are raster pixels in UV and micrometres in XYZ.
// Both triangles use the NE-SW diagonal. Do not sample or trim the tail.
#include "surface_pool.hpp"
#include "wf/workflow.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace wf::flow::turn_metric {
using Index = std::size_t;
struct Point {
    double x{}, y{};
    Point operator+(Point q) const { return {x + q.x, y + q.y}; }
    Point operator-(Point q) const { return {x - q.x, y - q.y}; }
    Point operator*(double s) const { return {x * s, y * s}; }
};
inline double det(Point u, Point v) {
    return u.x * v.y - u.y * v.x;
}
inline Vec diff(Vec p, Vec q) {
    return {p[0] - q[0], p[1] - q[1], p[2] - q[2]};
}
inline double dot3(Vec u, Vec v) {
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
}
inline Vec cross3(Vec u, Vec v) {
    return {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
}
inline Vec xyz(const Array &a, Index i) {
    return {a.data[3 * i], a.data[3 * i + 1], a.data[3 * i + 2]};
}
struct Stats {
    Index triangles{}, singular{}, over{}, worst{}, normal_disagreements{};
    double peak{}, expansion{}, compression{}, squared{};
    void add(double lo, double hi, double limit, Index id) {
        ++triangles;
        if (lo > hi)
            std::swap(lo, hi);
        if (!(lo > 0 && std::isfinite(hi))) {
            ++singular;
            ++over;
            return;
        }
        expansion = std::max(expansion, hi - 1);
        compression = std::max(compression, 1 - lo);
        const double e = std::max(hi - 1, 1 - lo);
        if (e > peak || triangles == 1) {
            peak = e;
            worst = id;
        }
        if (e > limit)
            ++over;
        squared += e * e;
    }
    void merge(const Stats &s) {
        if (s.peak > peak || !triangles) {
            peak = s.peak;
            worst = s.worst;
        }
        expansion = std::max(expansion, s.expansion);
        compression = std::max(compression, s.compression);
        normal_disagreements += s.normal_disagreements;
        triangles += s.triangles;
        singular += s.singular;
        over += s.over;
        squared += s.squared;
    }
    bool passes() const { return triangles && !over && !normal_disagreements; }
};
// Singular values of the map XYZ -> UV. Use area for the smaller scale
// to avoid catastrophic subtraction for almost collinear triangles.
inline void measure(Stats &s, Vec u, Vec v, double pitch, double limit, Index id) {
    const double a = dot3(u, u), b = dot3(u, v), c = dot3(v, v);
    const Vec n = cross3(u, v);
    const double hi = std::sqrt(0.5 * (a + c + std::hypot(a - c, 2 * b)));
    const double area = std::sqrt(dot3(n, n));
    if (!(area > 0 && hi > 0))
        s.add(0, 0, limit, id);
    else
        s.add(pitch / hi, pitch * hi / area, limit, id);
}
inline bool disagrees(Vec a, Vec b, Vec c, Vec n0, Vec n1, Vec n2, double normal_sign = 1.0) {
    const Vec n = cross3(diff(b, a), diff(c, a));
    return !(normal_sign * (dot3(n, n0) + dot3(n, n1) + dot3(n, n2)) > 0);
}
template <class Fn> void cells(const Grid &g, Index r0, Index c0, Index h, Index w, Fn fn) {
    const Index stride = g.mask.shape[1];
    const auto &m = g.mask.data;
    for (Index y = 0; y + 1 < h; ++y)
        for (Index x = 0; x + 1 < w; ++x) {
            const Index j = (r0 + y) * stride + c0 + x;
            if (m[j] && m[j + 1] && m[j + stride] && m[j + stride + 1])
                fn(y * w + x, j);
        }
}
// The optional geometry reproduces render.cpp's float32 TIFXYZ encoding.
// Compute the origin per exported tile, including when it precedes the CT.
inline Stats audit(const Grid &g, double pitch, double limit, const Geometry *ct = nullptr,
                   double normal_sign = 1.0) {
    const Index w = g.mask.shape[1], h = g.mask.shape[0];
    Vec origin{};
    double unit = 1;
    if (ct) {
        origin = ct->origin;
        unit = *std::min_element(ct->spacing.begin(), ct->spacing.end());
        for (Index i = 0; i < w * h; ++i)
            if (g.mask.data[i])
                for (Index k = 0; k < 3; ++k)
                    origin[k] = std::min(origin[k], g.xyz.data[3 * i + k]);
    }
    auto point = [&](Index i) {
        Vec p = xyz(g.xyz, i);
        if (ct)
            for (Index k = 0; k < 3; ++k)
                p[k] = static_cast<double>(static_cast<float>((p[k] - origin[k]) / unit)) * unit;
        return p;
    };
    std::vector<Stats> rows(h);
    detail::parallel_chunks(h, 32, [&](Index, Index, Index first, Index last) {
        for (Index y = first; y < last && y + 1 < h; ++y) {
            cells(g, y, 0, 2, w, [&](Index, Index i) {
                const auto a = point(i), b = point(i + 1), c = point(i + w), d = point(i + w + 1);
                auto n = [&](Index k) {
                    Vec normal = xyz(g.normals, k);
                    if (ct)
                        for (double &v : normal)
                            v = static_cast<double>(static_cast<float>(v));
                    return normal;
                };
                rows[y].normal_disagreements += disagrees(a, b, c, n(i), n(i + 1), n(i + w), normal_sign);
                rows[y].normal_disagreements += disagrees(d, c, b, n(i + w + 1), n(i + w), n(i + 1), normal_sign);
                measure(rows[y], diff(b, a), diff(c, a), pitch, limit, 2 * i);
                measure(rows[y], diff(c, d), diff(b, d), pitch, limit, 2 * i + 1);
            });
        }
    });
    Stats s;
    for (const auto &row : rows)
        s.merge(row);
    return s;
}
struct Options {
    Index iterations = 96;
    double limit = 0.01;
    bool strict = false;
};
struct Report {
    Stats before, material, after, tif;
    Index blocks{}, changed{}, steps{};
    double pinned_lower_bound{};
    bool passed() const {
        return material.triangles == before.triangles && after.triangles == before.triangles &&
               material.passes() && after.passes() && (!tif.triangles || tif.passes());
    }
};
// Inverse QR factor of a 3D triangle in units of pitch.
struct Face {
    Index a, b, c;
    double x, y, z, weight;
    Point col0(Point ab) const { return ab * x; }
    Point col1(Point ab, Point ac) const { return ab * y + ac * z; }
};
struct Sample {
    Vec p, n;
    bool filled = false;
};
struct Block {
    const Grid &g;
    Index row, col, h, w, stride;
    double pitch;
    Options opt;
    std::vector<Face> faces;
    Stats input;
    std::vector<Point> uv, grad, trial;
    std::vector<double> diag;
    std::vector<unsigned char> incident;
    Index global(Index i) const { return (row + i / w) * stride + col + i % w; }
    Point pixel(Index i) const { return {static_cast<double>(i % w), static_cast<double>(i / w)}; }

    Block(const Grid &grid, Index r, Index c, Index height, Index width, double p, Options o)
        : g(grid), row(r), col(c), h(height), w(width), stride(g.mask.shape[1]), pitch(p), opt(o), uv(h * w),
          grad(h * w), trial(h * w), diag(h * w), incident(h * w) {
        for (Index i = 0; i < h * w; ++i)
            uv[i] = pixel(i);
        cells(g, row, col, h, w, [&](Index i, Index) {
            make(i, i + 1, i + w);
            make(i + w + 1, i + w, i + 1);
        });
    }
    void make(Index a, Index b, Index c) {
        const Vec p = xyz(g.xyz, global(a));
        const Vec u = diff(xyz(g.xyz, global(b)), p), v = diff(xyz(g.xyz, global(c)), p);
        const Index id = 2 * global(a > b ? a - w - 1 : a) + (a > b);
        measure(input, u, v, pitch, opt.limit, id);
        input.normal_disagreements +=
            disagrees(p, xyz(g.xyz, global(b)), xyz(g.xyz, global(c)), xyz(g.normals, global(a)),
                      xyz(g.normals, global(b)), xyz(g.normals, global(c)));
        const Vec n = cross3(u, v);
        const double len = std::sqrt(dot3(u, u)), area = std::sqrt(dot3(n, n));
        if (!(area > 1e-12 * pitch * pitch && len > 0))
            return;
        const double x = pitch / len, y = -x * dot3(u, v) / area, z = pitch * len / area;
        const double weight = std::clamp(area / (pitch * pitch), 0.25, 4.0);
        faces.push_back({a, b, c, x, y, z, weight});
        ++incident[a];
        ++incident[b];
        ++incident[c];
    }
    // Minimize distance to the closest rotation, with optional reweighting
    // towards the worst faces. Diagonal preconditioning bounds the update.
    bool step(double tail) {
        std::fill(grad.begin(), grad.end(), Point{});
        std::fill(diag.begin(), diag.end(), 0.0);
        for (const auto &f : faces) {
            const Point u = uv[f.b] - uv[f.a], v = uv[f.c] - uv[f.a];
            const Point a = f.col0(u), b = f.col1(u, v);
            const double co = a.x + b.y, si = a.y - b.x, norm = std::sqrt(co * co + si * si);
            if (!(norm > 0))
                return false;
            const Point da = a - Point{co / norm, si / norm}, db = b - Point{-si / norm, co / norm};
            const double loss = da.x * da.x + da.y * da.y + db.x * db.x + db.y * db.y;
            const double weight = f.weight * (1.0 + tail * std::min(loss, 4.0));
            const Point gb = (da * f.x + db * f.y) * weight, gc = db * (f.z * weight);
            grad[f.a] = grad[f.a] - gb - gc;
            grad[f.b] = grad[f.b] + gb;
            grad[f.c] = grad[f.c] + gc;
            diag[f.a] += weight * (f.x * f.x + (f.y + f.z) * (f.y + f.z));
            diag[f.b] += weight * (f.x * f.x + f.y * f.y);
            diag[f.c] += weight * f.z * f.z;
        }
        for (Index i = 0; i < h * w; ++i) {
            // Each free vertex has a complete six-triangle fan. Every rim,
            // hole and tile interface stays pointwise fixed.
            trial[i] = incident[i] == 6 ? uv[i] - grad[i] * (0.72 / diag[i]) : uv[i];
        }
        // Backtrack locally. A positive orientation on every face and the
        // unchanged boundary give degree one on each original grid domain.
        for (int k = 0; k < 20; ++k) {
            bool feasible = true;
            for (const auto &f : faces) {
                if (det(trial[f.b] - trial[f.a], trial[f.c] - trial[f.a]) > 0.001)
                    continue;
                feasible = false;
                for (Index i : {f.a, f.b, f.c})
                    trial[i] = (trial[i] + uv[i]) * 0.5;
            }
            if (feasible) {
                uv.swap(trial);
                return true;
            }
        }
        return false;
    }
    Stats material() const {
        Stats s;
        for (const auto &f : faces) {
            const Point u = uv[f.b] - uv[f.a], v = uv[f.c] - uv[f.a];
            const Point a = f.col0(u), b = f.col1(u, v);
            const double hi = 0.5 * (std::hypot(a.x + b.y, a.y - b.x) + std::hypot(a.x - b.y, a.y + b.x));
            s.add(hi > 0 ? det(a, b) / hi : 0, hi, opt.limit,
                  2 * global(f.a > f.b ? f.a - w - 1 : f.a) + (f.a > f.b));
        }
        return s;
    }
    // Evaluate the inverse piecewise affine map at the original pixel centres.
    // Interpolate XYZ and normals on a single face. Never inpaint a missing cell.
    bool raster(std::vector<Sample> &out, const Array *paired, std::vector<Vec> &mapped) const {
        if (paired) mapped.resize(h * w);
        out.assign(h * w, {});
        for (Index i = 0; i < h * w; ++i)
            if (incident[i] != 6)
                out[i] = {xyz(g.xyz, global(i)), xyz(g.normals, global(i)), true};
        for (const auto &f : faces) {
            const Point p = uv[f.a], q = uv[f.b], r = uv[f.c], u = q - p, v = r - p;
            const double d = det(u, v);
            if (!(d > 0.001) || std::min({p.x, q.x, r.x, p.y, q.y, r.y}) < 0 ||
                std::max({p.x, q.x, r.x}) >= static_cast<double>(w) ||
                std::max({p.y, q.y, r.y}) >= static_cast<double>(h))
                return false;
            const Index x0 = static_cast<Index>(std::ceil(std::min({p.x, q.x, r.x})));
            const Index y0 = static_cast<Index>(std::ceil(std::min({p.y, q.y, r.y})));
            const Index x1 = static_cast<Index>(std::floor(std::max({p.x, q.x, r.x})));
            const Index y1 = static_cast<Index>(std::floor(std::max({p.y, q.y, r.y})));
            if (x1 >= w || y1 >= h)
                return false;
            for (Index y = y0; y <= y1; ++y)
                for (Index x = x0; x <= x1; ++x) {
                    const Index i = y * w + x;
                    if (out[i].filled)
                        continue;
                    const Point t = pixel(i) - p;
                    const double b = det(t, v) / d, c = det(u, t) / d, a = 1 - b - c;
                    if (std::min({a, b, c}) < -1e-10)
                        continue;
                    auto blend = [&](const Array &ar) {
                        Vec value{};
                        for (Index k = 0; k < 3; ++k)
                            value[k] = a * ar.data[3 * global(f.a) + k] + b * ar.data[3 * global(f.b) + k] +
                                       c * ar.data[3 * global(f.c) + k];
                        return value;
                    };
                    Vec n = blend(g.normals);
                    const double len = std::sqrt(dot3(n, n));
                    if (!(len > 1e-8))
                        return false;
                    for (double &val : n)
                        val /= len;
                    out[i] = {blend(g.xyz), n, true};
                    if (paired) mapped[i] = blend(*paired);
                }
        }
        return std::all_of(out.begin(), out.end(), [](const Sample &s) { return s.filled; });
    }
    Stats sampled(const std::vector<Sample> &v) const {
        Stats s;
        cells(g, row, col, h, w, [&](Index i, Index j) {
            const Vec a = v[i].p, b = v[i + 1].p, c = v[i + w].p, d = v[i + w + 1].p;
            s.normal_disagreements += disagrees(a, b, c, v[i].n, v[i + 1].n, v[i + w].n);
            s.normal_disagreements += disagrees(d, c, b, v[i + w + 1].n, v[i + w].n, v[i + 1].n);
            measure(s, diff(b, a), diff(c, a), pitch, opt.limit, 2 * j);
            measure(s, diff(c, d), diff(b, d), pitch, opt.limit, 2 * j + 1);
        });
        return s;
    }
    void solve(Grid &dst, Report &report, Array *paired) {
        const Stats &base = input;
        report.material = base;
        report.material.normal_disagreements = 0;
        if (base.singular || base.triangles != faces.size() || !base.triangles)
            return;
        // Every vertex of these triangles is fixed by the support boundary.
        // No feasible UV iterate can reduce their principal error.
        Stats pinned;
        for (const auto &f : faces)
            if (incident[f.a] != 6 && incident[f.b] != 6 && incident[f.c] != 6) {
                const Vec p = xyz(g.xyz, global(f.a));
                measure(pinned, diff(xyz(g.xyz, global(f.b)), p), diff(xyz(g.xyz, global(f.c)), p), pitch,
                        opt.limit, 0);
            }
        report.pinned_lower_bound = pinned.peak;
        if (base.passes())
            return;
        std::vector<Sample> candidate, best;
        std::vector<Vec> mapped, paired_best;
        double peak = base.peak, energy = base.squared;
        for (Index it = 1; it <= opt.iterations; ++it) {
            if (!step(it <= 2 * opt.iterations / 3 ? 0.0 : 8.0))
                break;
            report.steps = it;
            if (it > 2 && it % 4 && it != opt.iterations)
                continue;
            const Stats m = material();
            if (m.singular || m.peak > base.peak || m.squared > base.squared || !raster(candidate, paired, mapped))
                continue;
            const Stats s = sampled(candidate);
            if (s.normal_disagreements > base.normal_disagreements || s.singular || s.peak > peak ||
                s.squared > base.squared || (s.peak == peak && s.squared >= energy))
                continue;
            peak = s.peak;
            energy = s.squared;
            report.material = m;
            best.swap(candidate);
            paired_best.swap(mapped);
            if (s.passes() && m.passes())
                break;
        }
        if (best.empty())
            return;
        report.changed = 1;
        for (Index i = 0; i < h * w; ++i)
            if (incident[i] == 6) {
                for (Index k = 0; k < 3; ++k) {
                    dst.xyz.data[3 * global(i) + k] = best[i].p[k];
                    if (paired) paired->data[3 * global(i) + k] = paired_best[i][k];
                    dst.normals.data[3 * global(i) + k] = best[i].n[k];
                }
            }
    }
};
inline Report refine(Grid &g, double pitch, Options opt, Array *paired = nullptr) {
    Report r;
    r.before = audit(g, pitch, opt.limit);
    r.material = r.after = r.before;
    if (!opt.iterations || r.before.passes() || !r.before.triangles)
        return r;
    constexpr Index side = 256;
    const Index h = g.mask.shape[0], w = g.mask.shape[1];
    const Index nr = (h - 2) / side + 1, nc = (w - 2) / side + 1;
    std::vector<Report> blocks(nr * nc);
    detail::parallel_chunks(blocks.size(), 1, [&](Index, Index, Index first, Index last) {
        for (Index i = first; i < last; ++i) {
            const Index row = (i / nc) * side, col = (i % nc) * side;
            Block b(g, row, col, std::min(h - row, side + 1), std::min(w - col, side + 1), pitch, opt);
            b.solve(g, blocks[i], paired);
        }
    });
    r.blocks = blocks.size();
    r.material = {};
    for (const Report &b : blocks) {
        r.pinned_lower_bound = std::max(r.pinned_lower_bound, b.pinned_lower_bound);
        r.material.merge(b.material);
        r.changed += b.changed;
        r.steps = std::max(r.steps, b.steps);
    }
    r.after = audit(g, pitch, opt.limit);
    return r;
}
} // namespace wf::flow::turn_metric
