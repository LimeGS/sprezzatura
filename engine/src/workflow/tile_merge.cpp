#include "wf/tile_merge.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace wf::flow {
namespace {
using Index = std::size_t;
using Values = std::vector<double>;
using Coeff = std::array<double, 4>;
constexpr Index max_nodes = 64U << 20, step = 4, min_samples = 16;
constexpr double tilt_penalty = 0.1, ridge = 1e-9;

void require(bool valid, const char* message) {
    if (!valid) throw std::invalid_argument(message);
}
double checked(double value) {
    require(std::isfinite(value), "nonfinite tile arithmetic");
    return value;
}
Index volume(Shape s) {
    Index n = 1;
    for (auto d : s) {
        require(d && n <= max_nodes / d, "empty or oversized tile grid");
        n *= d;
    }
    return n;
}
void check_geometry(const Geometry& g, Shape s) {
    for (Index i = 0; i < 3; ++i) {
        require(std::isfinite(g.spacing[i]) && g.spacing[i] > 0 &&
                std::isfinite(g.origin[i] + g.spacing[i] * (s[2 - i] - 1)),
                "invalid tile geometry");
    }
}
Shape dimensions(const Array& a) {
    require(a.shape.size() == 3, "expected a ZYX array");
    Shape s{a.shape[0], a.shape[1], a.shape[2]};
    require(volume(s) == a.data.size(), "invalid tile buffer length");
    return s;
}
bool absent(const Array& a) { return a.data.empty() && a.shape.empty(); }
Index flat(Shape p, Shape s) { return (p[0] * s[1] + p[1]) * s[2] + p[2]; }

struct Box {
    Shape lo, hi; // half-open
};
template<class F> void visit(Box box, F f, Index stride = 1) {
    for (auto& x : box.lo) x += (stride - x % stride) % stride;
    for (auto z = box.lo[0]; z < box.hi[0]; z += stride)
        for (auto y = box.lo[1]; y < box.hi[1]; y += stride)
            for (auto x = box.lo[2]; x < box.hi[2]; x += stride)
                f(Shape{z, y, x});
}
Box intersection(Box a, Box b) {
    for (Index k = 0; k < 3; ++k) {
        a.lo[k] = std::max(a.lo[k], b.lo[k]);
        a.hi[k] = std::min(a.hi[k], b.hi[k]);
    }
    return a;
}

struct View {
    const Tile& tile;
    Shape size;
    Box box;
    explicit View(const Tile& t, Shape full) : tile(t), size(dimensions(t.field)), box{t.lo, {}} {
        for (Index k = 0; k < 3; ++k) {
            require(t.lo[k] < full[k] && size[k] <= full[k] - t.lo[k], "tile outside grid");
            box.hi[k] = t.lo[k] + size[k];
        }
        const bool masked = !absent(t.mask);
        require(!masked || dimensions(t.mask) == size, "mask shape mismatch");
        for (Index i = 0; i < t.field.data.size(); ++i) {
            double v = t.field.data[i];
            double m = masked ? t.mask.data[i] : 1;
            require((m == 0 || m == 1) && (std::isfinite(v) || (!m && std::isnan(v))),
                    "invalid tile field or mask");
        }
    }
    Shape local(Shape p) const {
        for (Index k = 0; k < 3; ++k) p[k] -= box.lo[k];
        return p;
    }
    double at(Shape p) const { return tile.field.data[flat(local(p), size)]; }
    bool seen(Shape p) const {
        return tile.mask.data.empty() || tile.mask.data[flat(local(p), size)] != 0;
    }
    Coeff basis(Shape p) const {
        Coeff d{1};
        auto q = local(p);
        for (Index k = 0; k < 3; ++k) {
            double half = 0.5 * (size[k] - 1);
            d[k + 1] = (q[k] - half) / std::max(1.0, half);
        }
        return d;
    }
};

double dot(Vec a, Vec b) { return checked(a[0]*b[0] + a[1]*b[1] + a[2]*b[2]); }
bool normalize(Vec& v) {
    auto norm = checked(std::hypot(v[0], v[1], v[2]));
    if (norm <= 1e-9) return false;
    for (auto& val : v) val /= norm;
    return true;
}

// Use central differences where both neighbors are observed, otherwise an
// observed one-sided difference. Pair stencils stay inside the intersection.
bool gradient(const View& v, Shape p, Box box, const Geometry& g, Vec& unit,
              bool* stencil = nullptr) {
    if (!v.seen(p)) return false;
    for (Index k = 0; k < 3; ++k) {
        auto lo = p, hi = p;
        if (p[k] > box.lo[k]) {
            --lo[k];
            if (!v.seen(lo)) ++lo[k];
        }
        if (p[k] + 1 < box.hi[k]) {
            ++hi[k];
            if (!v.seen(hi)) --hi[k];
        }
        if (lo[k] == hi[k]) return false;
        unit[2-k] = checked((v.at(hi)-v.at(lo)) / ((hi[k]-lo[k]) * g.spacing[2-k]));
    }
    if (stencil) *stencil = true;
    return normalize(unit);
}

// Trilinear interpolation with all eight corners required. The correction
// grid clamps at the edge, whereas prior sampling rejects exterior points.
double interpolate(const Values& a, Shape shape, Vec xyz, bool clamp) {
    Shape lo{}, hi{};
    Vec t{};
    for (Index k = 0; k < 3; ++k) {
        double x = checked(xyz[2-k]), high = shape[k] - 1;
        if (!clamp && (x < 0 || x > high)) return NAN;
        x = std::clamp(x, 0.0, high);
        lo[k] = std::min<Index>(static_cast<Index>(x), shape[k] > 1 ? shape[k] - 2 : 0);
        hi[k] = std::min(lo[k] + 1, shape[k] - 1);
        t[k] = x - lo[k];
    }
    double sum = 0;
    for (Index corner = 0; corner < 8; ++corner) {
        Shape p{};
        double w = 1;
        for (Index k = 0; k < 3; ++k) {
            bool upper = corner & (4U >> k);
            p[k] = upper ? hi[k] : lo[k];
            w *= upper ? t[k] : 1 - t[k];
        }
        auto sample = a[flat(p, shape)];
        if (std::isnan(sample)) return NAN;
        sum += w * sample;
    }
    return checked(sum);
}

struct Prior {
    const Array& field;
    Shape size;
    Geometry source, target;
    Vec point(Shape p) const {
        Vec xyz{};
        for (Index k = 0; k < 3; ++k)
            xyz[k] = checked((target.origin[k] - source.origin[k] +
                              p[2-k] * target.spacing[k]) / source.spacing[k]);
        return xyz;
    }
    bool direction(Shape p, Vec& unit) const {
        if (field.data.empty()) return false;
        Vec at = point(p);
        for (Index k = 0; k < 3; ++k) {
            auto lo = at, hi = at;
            --lo[k];
            ++hi[k];
            double a = interpolate(field.data, size, lo, false);
            double b = interpolate(field.data, size, hi, false);
            if (std::isnan(a) || std::isnan(b)) return false;
            unit[k] = checked(0.5 * (b - a) / source.spacing[k]);
        }
        return normalize(unit);
    }
};

// Mirror the 64^3 storage chunks and deterministic coarse probe stride. The
// stride counts valid stencils before excluding zero-length gradients.
double anchor_score(const View& v, const Geometry& geom, const Prior& prior) {
    if (prior.field.data.empty()) return 0;
    double score = 0;
    std::vector<std::pair<Shape,Vec>> sample;
    visit({{},v.size}, [&](Shape start) {
        auto chunk = v.box;
        for (Index k = 0; k < 3; ++k) {
            chunk.lo[k] += start[k];
            chunk.hi[k] = std::min(chunk.hi[k], chunk.lo[k] + 64);
        }
        sample.clear();
        visit(chunk, [&](Shape p) {
            Vec unit{};
            bool stencil = false;
            bool valid = gradient(v, p, v.box, geom, unit, &stencil);
            if (stencil) sample.emplace_back(p, valid ? unit : Vec{});
        });
        auto stride = std::max<Index>(1, sample.size() / 2048);
        double partial = 0;
        for (Index i = 0; i < sample.size(); i += stride) {
            const auto& [p, unit] = sample[i];
            Vec u{};
            if (unit != Vec{} && prior.direction(p, u))
                partial += std::clamp(dot(unit, u), -1.0, 1.0);
        }
        score += partial * stride;
    }, 64);
    return score;
}

struct Forest {
    std::vector<Index> parent;
    explicit Forest(Index n) : parent(n) { std::iota(parent.begin(), parent.end(), 0); }
    Index root(Index a) {
        while (parent[a] != a) a = parent[a] = parent[parent[a]];
        return a;
    }
    bool link(Index a, Index b) {
        a = root(a);
        b = root(b);
        if (a == b) return false;
        parent[b] = a;
        return true;
    }
};

struct Link {
    Index a, b;
    double affinity;
};

struct Stats {
    Vec direction{};
    double xy{}, xyz{}, anchor{};
    Index count{};
};

void orient(const std::vector<View>& v, Shape shape, const Geometry& geom,
            const Prior& prior, const std::vector<Link>& pairs, Merged& out) {
    const Index n = v.size();
    std::vector<Link> edges;
    for (auto edge : pairs) {
        const auto& a = v[edge.a];
        const auto& b = v[edge.b];
        auto box = intersection(a.box, b.box);
        visit(box, [&](Shape p) {
            Vec u{}, w{};
            if (gradient(a, p, box, geom, u) && gradient(b, p, box, geom, w))
                edge.affinity += std::clamp(dot(u,w), -1.0, 1.0);
        });
        if (std::abs(edge.affinity) > 1e-9) edges.push_back(edge);
    }
    std::sort(edges.begin(), edges.end(), [](Link x, Link y) {
        return std::tuple{-std::abs(x.affinity), x.a, x.b} <
               std::tuple{-std::abs(y.affinity), y.a, y.b};
    });

    // A maximum spanning forest seeds each sign component. Balanced
    // components already reach the maximum possible energy.
    Forest forest(n);
    std::vector<std::vector<std::pair<Index,int>>> tree(n);
    Values degree(n);
    for (auto [a,b,w] : edges) {
        degree[a] += std::abs(w);
        degree[b] += std::abs(w);
        if (forest.link(a,b)) {
            tree[a].emplace_back(b, w < 0 ? -1 : 1);
            tree[b].emplace_back(a, w < 0 ? -1 : 1);
        }
    }
    std::vector<std::vector<Index>> groups(n);
    std::vector<std::vector<Link>> local(n);
    for (Index i = 0; i < n; ++i) groups[forest.root(i)].push_back(i);
    for (auto edge : edges) local[forest.root(edge.a)].push_back(edge);
    out.signs.assign(n, 0);
    auto& sign = out.signs;
    Values x(n), y(n);
    for (Index root = 0; root < n; ++root) {
        const auto& nodes = groups[root];
        if (nodes.empty()) continue;
        ++out.components;
        std::vector<Index> stack{nodes.front()};
        sign[nodes.front()] = 1;
        while (!stack.empty()) {
            Index i = stack.back();
            stack.pop_back();
            for (auto [j,s] : tree[i]) if (!sign[j]) {
                sign[j] = sign[i] * s;
                stack.push_back(j);
            }
        }
        const auto& links = local[root];
        if (std::all_of(links.begin(), links.end(), [&](Link l) {
            return l.affinity * sign[l.a] * sign[l.b] > 0;
        })) continue;

        // Shifted power iteration on the normalized signed adjacency, using
        // the sparse variant for all component sizes. No dense tile matrix.
        for (auto i : nodes) x[i] = sign[i] / std::sqrt(double(nodes.size()));
        for (int iter = 0; iter < 64; ++iter) {
            for (auto i : nodes) y[i] = x[i];
            for (auto [a,b,w] : links) {
                auto factor = w / std::sqrt(degree[a] * degree[b]);
                y[a] += factor * x[b];
                y[b] += factor * x[a];
            }
            double sum = 0;
            for (auto i : nodes) sum += y[i] * y[i];
            double norm = std::sqrt(sum);
            if (norm <= 1e-15) break;
            for (auto i : nodes) x[i] = y[i] / norm;
        }
        for (auto i : nodes) x[i] = x[i] < 0 ? -1 : 1;
        double gain = 0;
        for (auto [a,b,w] : links) gain += w * (x[a]*x[b] - sign[a]*sign[b]);
        if (gain > 0) for (auto i : nodes) sign[i] = static_cast<int>(x[i]);

        for (auto i : nodes) y[i] = 0;
        for (auto [a,b,w] : links) {
            y[a] += w * sign[b];
            y[b] += w * sign[a];
        }
        for (Index iter = 0;; ++iter) {
            Index best = nodes.front();
            double change = 1e-12;
            for (auto i : nodes) {
                auto delta = -2 * sign[i] * y[i];
                if (delta > change) { change = delta; best = i; }
            }
            if (change <= 1e-12) break;
            require(iter < 64 * nodes.size(), "tile sign correction did not converge");
            sign[best] *= -1;
            for (auto [a,b,w] : links) {
                if (best == a) y[b] += 2 * w * sign[a];
                if (best == b) y[a] += 2 * w * sign[b];
            }
        }
    }
    for (auto [a,b,w] : edges) out.frustrated += sign[a] * sign[b] * w < 0;

    std::vector<Stats> stats(n);
    Vec center{};
    Index count = 0;
    for (Index i = 0; i < n; ++i) {
        Stats& s = stats[i];
        s.anchor = anchor_score(v[i], geom, prior);
        visit(v[i].box, [&](Shape p) {
            Vec u{}, r{};
            if (!gradient(v[i], p, v[i].box, geom, u)) return;
            for (Index k = 0; k < 3; ++k) {
                r[k] = (p[2-k] - 0.5 * (shape[2-k] - 1)) * geom.spacing[k];
                center[k] = checked(center[k] + r[k]);
                s.direction[k] += u[k];
            }
            ++s.count;
            ++count;
            s.xy = checked(s.xy + u[0]*r[0] + u[1]*r[1]);
            s.xyz = checked(s.xyz + dot(u,r));
        });
    }
    if (count) for (auto& c : center) c /= double(count);
    for (const auto& nodes : groups) if (!nodes.empty()) {
        double score = 0, xy = 0, xyz = 0;
        Vec direction{};
        Index samples = 0;
        for (auto i : nodes) {
            const auto& s = stats[i];
            samples += s.count;
            score += sign[i] * s.anchor;
            xy += sign[i] * (s.xy - center[0]*s.direction[0] - center[1]*s.direction[1]);
            xyz += sign[i] * (s.xyz - dot(center, s.direction));
            for (Index k = 0; k < 3; ++k) direction[k] += sign[i] * s.direction[k];
        }
        const auto tol = 1e-3 * samples * *std::min_element(geom.spacing.begin(), geom.spacing.end());
        std::string anchor = "coarse";
        if (std::abs(score) <= 1e-9) {
            if (std::abs(checked(xy)) > tol) { anchor = "radial_xy"; score = xy; }
            else if (std::abs(checked(xyz)) > tol) { anchor = "radial_3d"; score = xyz; }
            else if (std::hypot(direction[0],direction[1],direction[2]) > 1e-6 * samples) {
                anchor = "planar_axis";
                score = *std::max_element(direction.begin(), direction.end(),
                    [](double a, double b) { return std::abs(a) < std::abs(b); });
            } else { anchor = "canonical"; score = sign[nodes.front()]; }
        }
        for (auto i : nodes) {
            sign[i] *= score < 0 ? -1 : 1;
            out.anchors[i] = anchor;
        }
    }
}

struct Moment {
    std::array<Index,8> indices{};
    std::array<std::array<double,8>,8> gram{};
    std::array<double,8> rhs{};
    double square{};
    Index count{};
};

Moment moment(const View& a, const View& b, Index i, Index j, const Merged& result) {
    Moment m;
    std::iota(m.indices.begin(), m.indices.begin() + 4, 4*i);
    std::iota(m.indices.begin() + 4, m.indices.end(), 4*j);
    visit(intersection(a.box,b.box), [&](Shape p) {
        if (!a.seen(p) || !b.seen(p)) return;
        auto u = a.basis(p), v = b.basis(p);
        double target = checked(result.signs[i]*a.at(p) - result.signs[j]*b.at(p));
        double row[8]{1, u[1], u[2], u[3], -1, -v[1], -v[2], -v[3]};
        for (Index k = 0; k < 8; ++k) {
            m.rhs[k] = checked(m.rhs[k] + row[k] * target);
            for (Index l = 0; l < 8; ++l) m.gram[k][l] += row[k] * row[l];
        }
        ++m.count;
        m.square = checked(m.square + target * target);
    }, step);
    return m;
}

double product(const Values& a, const Values& b) {
    return checked(std::inner_product(a.begin(), a.end(), b.begin(), 0.0));
}

// Solve the four unknowns per tile using sparse 8x8 contributions. The design
// is invariant to adding one common level per connected fit component.
// Projecting those modes out removes the ill-conditioning from a tiny ridge
// without changing its minimizer (the optimum has zero mean in each group).
Values solve_affine(Index n, const std::vector<Moment>& moments) {
    const Index size = 4*n;
    Values rhs(size), diagonal(size), penalty(size);
    Forest components(n);
    for (const auto& m : moments) {
        components.link(m.indices[0]/4, m.indices[4]/4);
        for (Index k = 0; k < 8; ++k) {
            diagonal[m.indices[k]] += m.gram[k][k];
            rhs[m.indices[k]] = checked(rhs[m.indices[k]] + m.rhs[k]);
        }
    }
    std::vector<Index> owner(n), counts(n);
    double max_shared = 0;
    for (Index i = 0; i < n; ++i) {
        max_shared = std::max(max_shared, diagonal[4*i]);
        owner[i] = components.root(i);
        ++counts[owner[i]];
    }
    for (Index i = 0; i < size; ++i)
        penalty[i] = ridge * max_shared + (i % 4 ? tilt_penalty * diagonal[i - i%4] : 0);

    Values sums(n);
    auto project = [&](Values& x) {
        std::fill(sums.begin(), sums.end(), 0);
        for (Index i = 0; i < n; ++i) sums[owner[i]] += x[4*i];
        for (Index i = 0; i < n; ++i) x[4*i] -= sums[owner[i]] / counts[owner[i]];
    };
    auto multiply = [&](const Values& x, Values& y) {
        for (Index i = 0; i < size; ++i) y[i] = penalty[i] * x[i];
        for (const auto& m : moments) {
            double q[8];
            for (Index k = 0; k < 8; ++k) q[k] = x[m.indices[k]];
            for (Index k = 0; k < 8; ++k)
                y[m.indices[k]] += std::inner_product(m.gram[k].begin(), m.gram[k].end(), q, 0.0);
        }
    };

    Values x(size), r(rhs), z(size), p(size), ap(size);
    auto threshold = product(rhs, rhs) * 1e-24;
    double previous = 0;
    for (Index iter = 0; iter <= std::min<Index>(size * 4 + 32, 20000); ++iter) {
        // Recheck the *assembled* residual before accepting a recursive stop.
        if (product(r, r) <= threshold || iter % 1024 == 0) {
            project(x);
            multiply(x, ap);
            for (Index i = 0; i < size; ++i) r[i] = rhs[i] - ap[i];
            if (product(r, r) <= threshold) return x;
            previous = 0;
        }
        project(r);
        for (Index i = 0; i < size; ++i) z[i] = r[i] / (diagonal[i] + penalty[i]);
        project(z);
        double rho = product(r, z);
        require(rho > 0, "tile affine fit lost descent");
        double beta = previous ? rho / previous : 0;
        for (Index i = 0; i < size; ++i) p[i] = z[i] + beta * p[i];
        multiply(p, ap);
        auto curvature = product(p, ap);
        require(curvature > 0, "tile affine fit lost positive curvature");
        auto alpha = checked(rho / curvature);
        for (Index i = 0; i < size; ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        previous = rho;
    }
    throw std::runtime_error("tile affine fit did not converge");
}

void fit(const std::vector<View>& tiles, const std::vector<Link>& links, Merged& out) {
    std::vector<Moment> moments;
    for (auto [i,j,w] : links) {
        auto m = moment(tiles[i], tiles[j], i, j, out);
        if (m.count >= min_samples) moments.push_back(m);
    }
    if (moments.empty()) return;
    out.pairs = moments.size();
    auto solution = solve_affine(tiles.size(), moments);
    for (Index i = 0; i < tiles.size(); ++i)
        std::copy_n(solution.begin() + 4*i, 4, out.affine[i].begin());
    for (const auto& m : moments) {
        double square = m.square;
        for (Index k = 0; k < 8; ++k) {
            auto xk = solution[m.indices[k]];
            square -= 2 * xk * m.rhs[k];
            for (Index l = 0; l < 8; ++l) square += xk * m.gram[k][l] * solution[m.indices[l]];
        }
        out.worst_rms_before = std::max(out.worst_rms_before, std::sqrt(m.square / m.count));
        out.worst_rms_after = std::max(out.worst_rms_after,
                                       std::sqrt(std::max(0.0, checked(square)) / m.count));
    }
}

// Separable Gaussian convolution on the factor-four reduced grid. Prefix
// sums for the repeated endpoint taps avoid looping far beyond short axes.
void blur(Values& data, Shape size, const Geometry& g, double sigma_mm) {
    Values copy(data.size());
    Index stride = data.size();
    for (Index k = 0; k < 3; ++k) {
        stride /= size[k];
        double sigma = checked(sigma_mm * 1000.0 / g.spacing[2-k] / step);
        require(sigma <= 65536, "coarse smoothing kernel too wide");
        auto radius = static_cast<Index>(4.0*sigma + 0.5);
        if (!radius || size[k] == 1) continue;
        Values kernel(radius + 1), tail(radius + 2);
        for (Index d = 0; d <= radius; ++d) {
            double t = d / sigma;
            kernel[d] = std::exp(-0.5*t*t);
        }
        double sum = 1 + 2*std::accumulate(kernel.begin()+1, kernel.end(), 0.0);
        for (Index d = radius + 1; d-- > 0;) {
            kernel[d] /= sum;
            tail[d] = kernel[d] + tail[d+1];
        }
        for (Index i = 0; i < data.size(); ++i) {
            Index left = (i / stride) % size[k], right = size[k] - 1 - left;
            double value = kernel[0] * data[i];
            for (Index d = 1; d <= std::min(radius, left); ++d)
                value += kernel[d] * data[i-d*stride];
            for (Index d = 1; d <= std::min(radius, right); ++d)
                value += kernel[d] * data[i+d*stride];
            if (left < radius) value += tail[left+1] * data[i-left*stride];
            if (right < radius) value += tail[right+1] * data[i+right*stride];
            copy[i] = checked(value);
        }
        copy.swap(data);
    }
}

struct LowPass {
    Shape size{};
    Values data;
    double at(Shape local) const {
        Vec point{};
        for (Index k = 0; k < 3; ++k) point[2-k] = (local[k] - 0.5*(step-1)) / step;
        return interpolate(data, size, point, true);
    }
};

LowPass coarse(const View& v, const Prior& prior, double sigma_mm) {
    LowPass low;
    for (Index k = 0; k < 3; ++k) low.size[k] = (v.size[k] + step - 1) / step;
    low.data.resize(volume(low.size));
    Values weight(low.data.size());
    visit(v.box, [&](Shape p) {
        double value = v.at(p);
        if (std::isnan(value)) return;
        double ref = interpolate(prior.field.data, prior.size, prior.point(p), false);
        if (std::isnan(ref)) return;
        Shape cell = v.local(p);
        for (auto& i : cell) i /= step;
        auto idx = flat(cell, low.size);
        low.data[idx] = checked(low.data[idx] + (value - ref));
        ++weight[idx];
    });
    blur(weight, low.size, prior.target, sigma_mm);
    blur(low.data, low.size, prior.target, sigma_mm);
    for (Index i = 0; i < weight.size(); ++i)
        low.data[i] = weight[i] < 1e-9 ? 0 : checked(low.data[i] / weight[i]);
    return low;
}

double corrected(const View& v, Shape p, Index i, const Merged& out,
                 const std::vector<LowPass>& low) {
    double raw = v.at(p);
    if (std::isnan(raw)) return raw;
    auto basis = v.basis(p);
    double offset = low.empty()
        ? std::inner_product(basis.begin(), basis.end(), out.affine[i].begin(), 0.0)
        : low[i].at(v.local(p));
    return checked(out.signs[i] * raw - offset);
}

double ramp(Shape p, Box box, Shape shape, double width) {
    double weight = 1;
    for (Index k = 0; k < 3; ++k) {
        double w = 1;
        if (box.lo[k] > 0) w = std::min(w, (p[k] - box.lo[k] + 0.5) / width);
        if (box.hi[k] < shape[k]) w = std::min(w, (box.hi[k] - p[k] - 0.5) / width);
        weight *= w;
    }
    return std::max(1e-12, weight);
}

void blend(const std::vector<View>& tiles, Shape size, Index overlap, Merged& out,
           const std::vector<LowPass>& low) {
    Values weight(volume(size));
    out.field.shape.assign(size.begin(), size.end());
    out.field.data.resize(weight.size());
    out.mask.shape = out.field.shape;
    out.mask.dtype = "|b1";
    out.mask.data.resize(weight.size());
    for (Index i = 0; i < tiles.size(); ++i) {
        const auto& v = tiles[i];
        visit(v.box, [&](Shape p) {
            double value = corrected(v, p, i, out, low);
            if (std::isnan(value)) return;
            double w = ramp(p, v.box, size, 2.0 * overlap + 1);
            auto j = flat(p, size);
            weight[j] += w;
            out.field.data[j] = checked(out.field.data[j] + w * value);
            if (v.seen(p)) out.mask.data[j] = 1;
        });
    }
    for (Index i = 0; i < weight.size(); ++i) {
        if (weight[i] > 0) {
            out.field.data[i] = checked(out.field.data[i] / weight[i]);
            ++out.stored;
        }
        if (out.mask.data[i]) ++out.observed;
    }
    require(out.stored, "no stored tile values to blend");
}

void seams(const std::vector<View>& tiles, const std::vector<Link>& links,
           const std::vector<LowPass>& low, Merged& out) {
    std::array<double,1004> bins{};
    for (Index i = 0; i <= 1000; ++i) bins[i] = 0.001 * i;
    bins[1001] = 2;
    bins[1002] = 4;
    bins[1003] = std::numeric_limits<double>::infinity();
    for (auto [a,b,w] : links) {
        TileSeam seam{a, b};
        std::array<Index,1003> histogram{};
        visit(intersection(tiles[a].box, tiles[b].box), [&](Shape p) {
            double x = corrected(tiles[a], p, a, out, low);
            double y = corrected(tiles[b], p, b, out, low);
            if (std::isnan(x) || std::isnan(y)) return;
            auto err = std::abs(checked(x-y));
            auto upper = std::upper_bound(bins.begin(), bins.end(), err);
            ++histogram[(upper-bins.begin())-1];
            ++seam.nodes;
            seam.over_half += err >= 0.5;
            seam.over_four += err >= 4.0;
        });
        if (!seam.nodes) continue;
        std::partial_sum(histogram.begin(), histogram.end(), histogram.begin());
        auto quantile = [&](double fraction) {
            auto it = std::lower_bound(histogram.begin(), histogram.end(), fraction * seam.nodes);
            return std::min(4.0, bins[(it - histogram.begin()) + 1]);
        };
        seam.median = quantile(0.5);
        seam.p95 = quantile(0.95);
        out.worst_p95_abs_dW = std::max(out.worst_p95_abs_dW, seam.p95);
        out.seams.push_back(seam);
    }
}

void calibrate(const Array& phase, Merged& out) {
    std::complex<double> circular{};
    double weight = 0, low = INFINITY, high = -INFINITY;
    constexpr double period = 2 * std::numbers::pi;
    for (Index i = 0; i < out.field.data.size(); ++i) {
        if (!out.mask.data[i]) continue;
        double f = out.field.data[i];
        circular += std::polar(phase.data[i], checked(period*f));
        weight += phase.data[i];
        low = std::min(low, f);
        high = std::max(high, f);
    }
    if (weight <= 0) return;
    out.concentration = std::abs(circular) / std::max(1e-12, weight);
    if (high - low <= 1e-6) return;
    double phase_offset = std::arg(circular) / period;
    if (phase_offset < 0) phase_offset += 1;
    out.phase_offset = phase_offset;
    auto first = std::ceil(low - phase_offset + 1e-6), last = std::floor(high - phase_offset - 1e-6);
    require(last - first < 1000000 && std::max(std::abs(first),std::abs(last)) < 0x1p52,
            "tile phase level range too large");
    for (auto i = first; i <= last; ++i) out.levels.push_back(i + phase_offset);
}
} // namespace

Merged merge_tiles(const std::vector<Tile>& tiles, Shape shape, const Geometry& geometry,
                   const Array& prior, Index overlap, const MergeOptions& options) {
    require(!tiles.empty() && tiles.size() <= 65536, "invalid tile count");
    require(overlap <= max_nodes, "tile overlap too large");
    volume(shape);
    check_geometry(geometry, shape);
    require(options.join == "none" || options.join == "overlap" || options.join == "coarse",
            "unknown tile join");
    require(std::isfinite(options.coarse_sigma_mm) && options.coarse_sigma_mm >= 0,
            "invalid tile smoothing sigma");
    require(!absent(prior) || (options.join != "coarse" && !options.prior_geometry),
            "missing coarse tile prior");
    Prior ref{prior, {}, options.prior_geometry.value_or(geometry), geometry};
    if (!absent(prior)) {
        ref.size = dimensions(prior);
        require(ref.size == shape || options.prior_geometry, "different prior needs explicit geometry");
        check_geometry(ref.source, ref.size);
        for (double v : prior.data) require(!std::isinf(v), "infinite tile prior");
    }
    if (auto phase = options.phase) {
        require(dimensions(*phase) == shape, "tile phase shape mismatch");
        for (double x : phase->data) require(x >= 0 && x <= 1, "invalid tile phase weight");
    }

    Merged out;
    const auto n = tiles.size();
    std::vector<View> views;
    views.reserve(n);
    for (const auto& t : tiles) views.emplace_back(t, shape);
    std::vector<Link> links;
    // Sweep the widest global axis to avoid a quadratic scan of disjoint boxes.
    Index axis = std::max_element(shape.begin(), shape.end()) - shape.begin();
    std::vector<Index> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](Index i, Index j) {
        return views[i].box.lo[axis] < views[j].box.lo[axis];
    });
    for (Index a = 0; a < n; ++a) {
        auto i = order[a];
        for (Index b = a+1; b < n; ++b) {
            auto j = order[b];
            if (views[j].box.lo[axis] >= views[i].box.hi[axis]) break;
            auto [lo,hi] = intersection(views[i].box, views[j].box);
            if (lo[0] < hi[0] && lo[1] < hi[1] && lo[2] < hi[2]) {
                require(links.size() < 262144, "too many tile overlaps");
                links.push_back({std::min(i,j), std::max(i,j), 0});
            }
        }
    }
    std::sort(links.begin(), links.end(), [](Link a, Link b) {
        return std::tie(a.a,a.b) < std::tie(b.a,b.b);
    });
    out.signs.assign(n, 1);
    out.anchors.assign(n, "provided");
    out.affine.resize(n);
    std::vector<LowPass> low;
    if (options.join == "overlap") {
        if (options.align_signs) orient(views, shape, geometry, ref, links, out);
        fit(views, links, out);
    } else if (options.join == "coarse" && options.coarse_sigma_mm > 0) {
        for (auto& v : views) low.push_back(coarse(v, ref, options.coarse_sigma_mm));
    }
    blend(views, shape, overlap, out, low);
    seams(views, links, low, out);
    if (options.phase) calibrate(*options.phase, out);
    return out;
}
} // namespace wf::flow
