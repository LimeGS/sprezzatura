// Bounded-distortion E15 atlas on the complete cells of a fixed XYZ grid.
// Both faces of a cell always stay together. Constant UV units are micrometres.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using I = std::int64_t;
struct V {
    double x, y;
    V operator+(V b) const { return {x + b.x, y + b.y}; }
    V operator-(V b) const { return {x - b.x, y - b.y}; }
    V operator*(double t) const { return {x * t, y * t}; }
    V operator*(V b) const { return {x * b.x - y * b.y, y * b.x + x * b.y}; }
    V conj() const { return {x, -y}; }
    double len() const { return std::hypot(x, y); }
};
struct X {
    double x, y, z;
    X operator-(X b) const { return {x - b.x, y - b.y, z - b.z}; }
    X cross(X b) const { return {y * b.z - z * b.y, z * b.x - x * b.z, x * b.y - y * b.x}; }
    double dot(X b) const { return x * b.x + y * b.y + z * b.z; }
    double len() const { return std::sqrt(dot(*this)); }
};
struct Face {
    std::array<I, 3> id;
    double a, b, c;
    Face(I i, I j, I k, const X *xyz) : id{i, j, k} {
        X u = xyz[j] - xyz[i], v = xyz[k] - xyz[i];
        a = u.len();
        b = u.dot(v) / a;
        c = u.cross(v).len() / a;
        if (!(a > 0 && c > 0 && std::isfinite(a + b + c)))
            throw std::invalid_argument("singular source");
    }
    // In complex coordinates J(z)=p*z+q*conj(z). Its two oriented
    // stretches are |p| +/- |q|. Project them to a slightly smaller box.
    double evaluate(V *uv, double tolerance, bool project) const {
        const auto [i, j, k] = id;
        V A = uv[i], B = uv[j], C = uv[k], u = (B - A) * (1 / a), v = (C - A - u * b) * (1 / c);
        V p = (u + V{v.y, -v.x}) * 0.5, q = u - p;
        double r = std::sqrt(p.x * p.x + p.y * p.y), s = std::sqrt(q.x * q.x + q.y * q.y);
        double error = std::abs(r - 1) + s;
        if (project && error > tolerance) {
            double lo = std::clamp(r - s, 1 - tolerance, 1 + tolerance);
            double hi = std::clamp(r + s, 1 - tolerance, 1 + tolerance);
            p = r > 0 ? p * ((hi + lo) / (2 * r)) : V{1, 0};
            q = s > 0 ? q * ((hi - lo) / (2 * s)) : V{0, 0};
            V uu = p + q, vv = {q.y - p.y, p.x - q.x}, d = uu * a, e = uu * b + vv * c;
            uv[i] = (A + B + C - d - e) * (1. / 3);
            uv[j] = uv[i] + d;
            uv[k] = uv[i] + e;
        }
        return std::isfinite(error) ? error : std::numeric_limits<double>::infinity();
    }
};
using Tri = std::array<V, 3>;
using UV = std::array<V, 4>;
static_assert(sizeof(UV) == 8 * sizeof(double) && sizeof(X) == 3 * sizeof(double));
long double side(V a, V b, V c) {
    return (static_cast<long double>(b.x) - a.x) * (static_cast<long double>(c.y) - a.y) -
           (static_cast<long double>(b.y) - a.y) * (static_cast<long double>(c.x) - a.x);
}
// A separating edge exists in at least one of two interior-disjoint CCW triangles.
template <class Side> bool separates(const Tri &a, const Tri &b, Side side) {
    for (int i = 0; i < 3; ++i) {
        V u = a[i], v = a[(i + 1) % 3];
        if (side(u, v, b[0]) <= 0 && side(u, v, b[1]) <= 0 && side(u, v, b[2]) <= 0)
            return true;
    }
    return false;
}
struct Box {
    Tri t;
    double x0, x1, y0, y1;
    explicit Box(Tri v)
        : t(v), x0(std::min({v[0].x, v[1].x, v[2].x})), x1(std::max({v[0].x, v[1].x, v[2].x})),
          y0(std::min({v[0].y, v[1].y, v[2].y})), y1(std::max({v[0].y, v[1].y, v[2].y})) {}
};
template <class Side> bool embedding(std::vector<Box> &boxes, Side side) {
    for (auto &a : boxes)
        if (!(side(a.t[0], a.t[1], a.t[2]) > 0))
            return false;
    std::sort(boxes.begin(), boxes.end(), [](const Box &a, const Box &b) { return a.x0 < b.x0; });
    for (auto i = boxes.begin(); i != boxes.end(); ++i) {
        for (auto j = i + 1; j != boxes.end() && j->x0 < i->x1; ++j) {
            if (j->y0 < i->y1 && j->y1 > i->y0 && !separates(i->t, j->t, side) &&
                !separates(j->t, i->t, side))
                return false;
        }
    }
    return true;
}
struct Cell {
    std::array<I, 4> id;
    std::array<Face, 2> faces;
    std::array<I, 4> nbr;
    Cell(I i, I width, const X *x)
        : id{i, i + 1, i + width, i + width + 1},
          faces{Face(i, i + 1, i + width, x), Face(i + width + 1, i + width, i + 1, x)}, nbr{-1, -1, -1, -1} {
    }
    UV unfold(const X *xyz) const {
        // Build the two faces independently on opposite sides of their shared diagonal.
        auto [i, j, k, l] = id;
        X edge = xyz[k] - xyz[j];
        double len = edge.len();
        auto map = [&](I u, double sign) {
            X d = xyz[u] - xyz[j];
            return V{edge.dot(d) / len, sign * edge.cross(d).len() / len};
        };
        return {map(i, 1), V{0, 0}, V{len, 0}, map(l, -1)};
    }
};
using Cells = std::vector<I>;
struct Chart {
    Cells cells;
    double perimeter = 4;
};
class Atlas {
    std::vector<Cell> cell;
    std::vector<Chart> chart;
    std::vector<I> label, mark, count;
    std::vector<V> point;
    std::vector<double> angle_min, angle_max;
    double limit;
    UV *corners;
    I rounds = 0;
    bool merge(I l, I r, I shared) {
        if (chart[l].cells.size() < chart[r].cells.size())
            std::swap(l, r);
        auto &left = chart[l].cells;
        auto &right = chart[r].cells;
        // Rigid least-squares registration of all common vertices.
        ++rounds;
        for (I h : left)
            for (int j = 0; j < 4; ++j) {
                I i = cell[h].id[j];
                point[i] = corners[h][j];
                mark[i] = rounds;
                count[i] = 0;
            }
        V a{}, b{}, prod{};
        double n = 0;
        for (I h : right)
            for (int j = 0; j < 4; ++j) {
                I i = cell[h].id[j];
                if (mark[i] == rounds) {
                    V q = corners[h][j];
                    a = a + point[i];
                    b = b + q;
                    prod = prod + point[i] * q.conj();
                    n += 1;
                } else
                    count[i] = 0;
            }
        if (n < 2)
            return false;
        prod = prod - (a * b.conj()) * (1 / n);
        if (!(prod.len() > 0))
            return false;
        V rot = prod * (1 / prod.len()), off = (a - rot * b) * (1 / n);
        for (I h : right)
            for (int j = 0; j < 4; ++j) {
                I i = cell[h].id[j];
                V p = off + rot * corners[h][j];
                if (mark[i] == rounds) {
                    p = (p + point[i]) * .5;
                    mark[i] = 0;
                }
                if (mark[i] != -rounds)
                    point[i] = p;
                mark[i] = -rounds;
            }
        Cells both = left;
        both.insert(both.end(), right.begin(), right.end());
        for (I h : both)
            for (I i : cell[h].id) {
                if (++count[i] == 4 && (angle_max[i] < 6.28318530717 || angle_min[i] > 6.28318530719))
                    return false;
            }
        auto sweep = [&](bool project, bool reverse) {
            double peak = 0;
            for (std::size_t j = 0; j < both.size(); ++j) {
                const auto &ff = cell[both[reverse ? both.size() - j - 1 : j]].faces;
                for (int k = 0; k < 2; ++k)
                    peak =
                        std::max(peak, ff[reverse ? 1 - k : k].evaluate(point.data(), limit * .80, project));
            }
            return peak;
        };
        bool feasible = false;
        for (int it = 0; it <= 48; ++it) {
            if (it % 4 == 0 && sweep(false, false) < limit * (1. - 1e-8)) {
                feasible = true;
                break;
            }
            sweep(true, it % 2 == 1);
        }
        if (!feasible)
            return false;
        std::vector<Box> boxes;
        boxes.reserve(2 * both.size());
        for (I h : both)
            for (auto &f : cell[h].faces) {
                auto [i, j, k] = f.id;
                boxes.emplace_back(Tri{point[i], point[j], point[k]});
            }
        if (!embedding(boxes, side))
            return false;
        chart[l].perimeter += chart[r].perimeter - 2. * double(shared);
        for (I h : both) {
            label[h] = l;
            for (int k = 0; k < 4; ++k)
                corners[h][k] = point[cell[h].id[k]];
        }
        left = std::move(both);
        right.clear();
        return true;
    }

  public:
    Atlas(I w, I n, I m, const I *top, const X *x, double bound, UV *uv)
        : chart(m), label(m), mark(n), count(n), point(n), angle_min(n), angle_max(n), limit(bound),
          corners(uv) {
        std::vector<I> lookup(n, -1);
        double ratio = (1 + bound) / (1 - bound);
        for (I h = 0; h < m; ++h) {
            I idx = top[h];
            if (idx < 0 || idx + w + 1 >= n || idx % w == w - 1 || lookup[idx] != -1)
                throw std::invalid_argument("cell index");
            lookup[idx] = h;
            auto &q = cell.emplace_back(idx, w, x);
            corners[h] = q.unfold(x);
            for (auto &f : q.faces)
                for (int k = 0; k < 3; ++k) {
                    I i = f.id[k];
                    X u = x[f.id[(k + 1) % 3]] - x[i], v = x[f.id[(k + 2) % 3]] - x[i];
                    double tan_half = std::tan(.5 * std::atan2(u.cross(v).len(), u.dot(v)));
                    angle_min[i] += 2 * std::atan(tan_half / ratio);
                    angle_max[i] += 2 * std::atan(tan_half * ratio);
                }
            chart[h].cells.push_back(h);
            label[h] = h;
        }
        for (auto &q : cell) {
            I i = q.id[0];
            q.nbr = {i % w ? lookup[i - 1] : -1, lookup[i + 1], i >= w ? lookup[i - w] : -1, lookup[i + w]};
        }
    }
    void grow(I *out) {
        // Prefer long shared seams and balanced, compact patches. A failed
        // registration may become feasible after another merge changes a chart.
        for (;;) {
            std::map<std::pair<I, I>, I> contacts;
            for (I h = 0; h < I(cell.size()); ++h)
                for (I k : cell[h].nbr)
                    if (k >= 0 && label[h] < label[k])
                        ++contacts[{label[h], label[k]}];
            struct Pair {
                I i, j, w;
                double cost;
            };
            std::vector<Pair> pq;
            for (auto [ids, k] : contacts) {
                auto [i, j] = ids;
                auto &a = chart[i];
                auto &b = chart[j];
                double p = a.perimeter + b.perimeter - 2 * double(k);
                pq.push_back({i, j, k, p * p / (double(a.cells.size() + b.cells.size()) * double(k))});
            }
            std::sort(pq.begin(), pq.end(), [](const Pair &a, const Pair &b) {
                if (a.cost != b.cost)
                    return a.cost < b.cost;
                return std::pair(a.i, a.j) < std::pair(b.i, b.j);
            });
            std::vector<bool> used(chart.size());
            bool changed = false;
            for (auto [i, j, k, c] : pq) {
                if (!used[i] && !used[j] && merge(i, j, k)) {
                    used[i] = used[j] = true;
                    changed = true;
                }
            }
            if (!changed)
                break;
        }
        std::copy(label.begin(), label.end(), out);
    }
};
} // namespace
extern "C" int atlas_build(I width, I points, I n, const I *top, const X *xyz, double bound, I *out, UV *uv) {
    try {
        if (width <= 1 || points <= 0 || points % width || n < 1 || !(bound > 0 && bound < 1))
            return -1;
        Atlas(width, points, n, top, xyz, bound, uv).grow(out);
        return 0;
    } catch (...) {
        return -1;
    }
}
extern "C" int atlas_check(I n, const I *sorted_label, const UV *uv) {
    try {
        std::vector<Box> boxes;
        for (I h = 0; h < n; ++h) {
            const auto &q = uv[h];
            boxes.emplace_back(Tri{q[0], q[1], q[2]});
            boxes.emplace_back(Tri{q[3], q[2], q[1]});
            if (h + 1 == n || sorted_label[h] != sorted_label[h + 1]) {
                // The Python wrapper verifies all coordinates as multiples of
                // 2^-34 with scaled magnitude at most 2^52. The resulting
                // 2 by 2 determinant needs at most 108 signed bits.
                auto exact = [](V a, V b, V c) {
                    auto scaled = [](double v) { return static_cast<__int128_t>(std::ldexp(v, 34)); };
                    return (scaled(b.x) - scaled(a.x)) * (scaled(c.y) - scaled(a.y)) -
                           (scaled(b.y) - scaled(a.y)) * (scaled(c.x) - scaled(a.x));
                };
                if (!embedding(boxes, exact))
                    return -1;
                boxes.clear();
            }
        }
        return 0;
    } catch (...) {
        return -1;
    }
}
