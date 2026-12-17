// SPDX-License-Identifier: Apache-2.0
// C++20 adaptation of Qualzz/AVF_SPLINE_GENERATOR core.py and prepare.py at 3c8b736.
// Paged input, one seed per transaction, and deferred windowed coverage.
// See THIRD_PARTY.md and licenses/qual-Apache-2.0.txt for provenance.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <new>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
using U8 = std::uint8_t;
using U16 = std::uint16_t;
using I64 = std::int64_t;

enum Status { ok, invalid, load_failed, capacity, exhausted, internal };
constexpr double turn_cosine = 0.5735764363510462;
constexpr int half_limit = 32768;

// Strict IEEE arithmetic, without contraction. The reference stores vertices,
// tangents, cumulative lengths and interpolation fractions in binary32.
template <class T>
struct Vec {
    T x, y, z;
    Vec operator+(Vec b) const { return {x + b.x, y + b.y, z + b.z}; }
    Vec operator-(Vec b) const { return {x - b.x, y - b.y, z - b.z}; }
    Vec operator-() const { return {-x, -y, -z}; }
    Vec operator*(T s) const { return {x * s, y * s, z * s}; }
    Vec operator/(T s) const { return {x / s, y / s, z / s}; }
    T dot(Vec b) const { return x * b.x + y * b.y + z * b.z; }
    T length() const { return std::sqrt(dot(*this)); }
    Vec unit() const {
        const auto n = length();
        if (!(n > 0)) throw invalid;
        return *this / n;
    }
    template <class S> Vec<S> as() const {
        return {static_cast<S>(x), static_cast<S>(y), static_cast<S>(z)};
    }
};
using D = Vec<double>;
using F = Vec<float>;
using I = Vec<int>;
F point(const float *p) { return {p[0], p[1], p[2]}; }
void write(float *p, F v) { p[0] = v.x; p[1] = v.y; p[2] = v.z; }
I nearest(D p) { return (p + D{.5, .5, .5}).as<int>(); }
bool inside(I p, I shape) {
    return p.x >= 0 && p.x < shape.x && p.y >= 0 && p.y < shape.y &&
           p.z >= 0 && p.z < shape.z;
}
bool interior(D p, I shape, double lo, double margin) {
    return p.x >= lo && p.x < shape.x - margin && p.y >= lo && p.y < shape.y - margin &&
           p.z >= lo && p.z < shape.z - margin;
}
std::size_t flat(I p, I shape) {
    return (std::size_t(p.z) * shape.y + p.y) * shape.x + p.x;
}
I dimensions(const int *zyx) {
    if (!zyx) throw invalid;
    for (int i = 0; i < 3; ++i)
        if (zyx[i] < 2 || zyx[i] > 16'777'216) throw invalid;
    return {zyx[2], zyx[1], zyx[0]};
}

// The Python owner holds the tile reference until the next call on this view.
// Each nested invocation (including coverage replay) owns independent views.
using Load = const void *(*)(int z, int y, int x);
struct Source {
    const void *dense;
    Load load;
    int chunk;
};

template <class T>
class Field {
    Source source;
    I shape, origin{}, extent{};
    const T *data = nullptr;

public:
    Field(I size, Source src) : source(src), shape(size) {
        if (src.dense) {
            data = static_cast<const T *>(src.dense);
            extent = size;
        } else if (!src.load || src.chunk < 1) {
            throw invalid;
        }
    }
    T operator()(I p) {
        if (!inside(p, shape)) throw invalid;
        if (!inside(p - origin, extent)) {
            const int n = source.chunk;
            origin = (p / n) * n;
            extent = {std::min(n, shape.x - origin.x), std::min(n, shape.y - origin.y),
                      std::min(n, shape.z - origin.z)};
            data = static_cast<const T *>(source.load(origin.z, origin.y, origin.x));
            if (!data) throw load_failed;
        }
        return data[flat(p - origin, extent)];
    }
};

struct Cell {
    I base;
    D fraction;
    Cell(D p, I shape) {
        auto clip = [](double v, int n) -> double {
            if (!std::isfinite(v)) throw invalid;
            if (v < 0) return 0;
            // Keep both interpolation corners valid even when float(n-1.001)
            // would round to the final sample on a very long axis.
            if (v > n - 1.001) return std::min(double(float(n - 1.001)), double(n - 1));
            return v;
        };
        p = {clip(p.x, shape.x), clip(p.y, shape.y), clip(p.z, shape.z)};
        base = {std::min(int(p.x), shape.x - 2), std::min(int(p.y), shape.y - 2),
                std::min(int(p.z), shape.z - 2)};
        fraction = (p - base.as<double>()).as<float>().as<double>();
    }
    template <typename T> double interpolate(Field<T> &field) const {
        const auto [fx, fy, fz] = fraction;
        auto row = [&](int y, int z) {
            const I a = base + I{0, y, z};
            // Numba promotes 1.0-fx to double. Its right product rounds
            // to binary32 for uint8 presence and binary64 for uint16 centrality.
            using Right = std::conditional_t<std::is_same_v<T, U8>, float, double>;
            return (1 - fx) * field(a) + Right(fx) * field(a + I{1, 0, 0});
        };
        auto plane = [&](int z) { return (1 - fy) * row(0, z) + fy * row(1, z); };
        return (1 - fz) * plane(0) + fz * plane(1);
    }
};

D decode(U8 nx, U8 ny) {
    const double x = (nx - 128.) / 127., y = (ny - 128.) / 127.;
    const double r2 = x * x + y * y;
    return r2 > 1 ? D{x, y, 0} * (1 / std::sqrt(r2)) : D{x, y, std::sqrt(1 - r2)};
}
std::pair<D, D> plane_basis(D t) {
    const D a = (std::abs(t.z) < .85 ? D{-t.y, t.x, 0} : D{0, -t.z, t.y}).unit();
    return {a, {t.y*a.z - t.z*a.y, t.z*a.x - t.x*a.z, t.x*a.y - t.y*a.x}};
}

struct Geometry {
    I shape;
    Field<U16> cent;
    Field<U8> presence, nx, ny;

    Geometry(I size, const Source *src)
        : shape(size), cent(size, src[0]), presence(size, src[1]), nx(size, src[2]),
          ny(size, src[3]) {}
    D axis(I p) { return decode(nx(p), ny(p)); }
    double strength(D p) { return .01f * Cell(p, shape).interpolate(cent); }
    double probability(D p) { return Cell(p, shape).interpolate(presence); }
    D aligned(D p, D t) {
        const Cell cell(p, shape);
        const auto [fx, fy, fz] = cell.fraction;
        D sum{};
        for (int z = 0; z <= 1; ++z)
            for (int y = 0; y <= 1; ++y)
                for (int x = 0; x <= 1; ++x) {
                    const I q = cell.base + I{x, y, z};
                    const double w = (z ? fz : 1-fz) * (y ? fy : 1-fy) * (x ? fx : 1-fx);
                    const D u = axis(q);
                    sum = sum + (u.dot(t) < 0 ? -u : u) * (w * (presence(q) + 10.));
                }
        const double n = sum.length();
        return n > 1e-8 ? sum / n : sum;
    }
    D recenter(D original, D t, double radius, int iterations) {
        constexpr float a[] = {0, .55f, 0, -.55f, 0, 1.15f, .81317f, 0, -.81317f,
                               -1.15f, -.81317f, 0, .81317f};
        constexpr float b[] = {0, 0, .55f, 0, -.55f, 0, .81317f, 1.15f, .81317f,
                               0, -.81317f, -1.15f, -.81317f};
        const auto [e, f] = plane_basis(t);
        D center = original;
        for (int k = 0; k < iterations; ++k) {
            std::array<float, 13> values{};
            for (int i = 0; i < 13; ++i) {
                const D q = center + e * a[i] + f * b[i];
                if (!interior(q, shape, 0, 1.001)) continue;
                const double alignment = std::abs(axis(nearest(q)).dot(t));
                if (alignment >= .82) values[i] = float(strength(q) * alignment);
            }
            const auto [low, high] = std::minmax_element(values.begin(), values.end());
            if (*high - *low < .5) break;
            double total = 0, du = 0, dv = 0;
            for (int i = 0; i < 13; ++i) {
                const float excess = values[i] - *low;
                const double weight = excess * excess * std::exp(-.5 * (a[i]*a[i] + b[i]*b[i]));
                total += weight;
                du += weight * a[i];
                dv += weight * b[i];
            }
            if (total > 1e-6) center = center + (e * (du / total) + f * (dv / total));
        }
        const D shift = center - original;
        const double n = shift.length();
        return n > radius ? original + shift * (radius / n) : center;
    }
};

void ridges(Geometry &g, U16 *cent, U8 *seed) {
    constexpr float c[] = {1, .70710678f, 0, -.70710678f, -1, -.70710678f, 0, .70710678f};
    constexpr float s[] = {0, .70710678f, 1, .70710678f, 0, -.70710678f, -1, -.70710678f};
    constexpr double radii[] = {1, 1.8, 2.7, 3.6}, weights[] = {.5, .28, .14, .06};
    const I n = g.shape;
    for (int pass = 0; pass < 2; ++pass)
        for (int z = pass; z < n.z - pass; ++z)
            for (int y = pass; y < n.y - pass; ++y)
                for (int x = pass; x < n.x - pass; ++x) {
                    const I ij{x, y, z};
                    const auto id = flat(ij, n);
                    const int value = g.presence(ij);
                    if (value < 64 || (pass && (value < 79 || ((x + y + z) & 1)))) continue;
                    const D p = ij.as<double>(), t = g.axis(ij);
                    const auto [e, f] = plane_basis(t);
                    if (!pass) {
                        const double along = .5 * value + .25 * g.probability(p + t)
                                             + .25 * g.probability(p - t);
                        double sum = 0;
                        for (int k = 0; k < 8; ++k) {
                            const D direction = e * c[k] + f * s[k];
                            for (int j = 0; j < 4; ++j) {
                                D q = p + direction * radii[j];
                                q = {std::clamp(q.x, 0., n.x - 1.001),
                                     std::clamp(q.y, 0., n.y - 1.001),
                                     std::clamp(q.z, 0., n.z - 1.001)};
                                const double alignment = std::abs(t.dot(g.axis(nearest(q))));
                                if (alignment > .85)
                                    sum += weights[j] / 8 * g.probability(q) * ((alignment - .85) / .15);
                            }
                        }
                        cent[id] = U16(std::clamp((along + sum) * 100 + .5, 0., 65535.));
                    } else {
                        const float level = cent[id] * .01f;
                        int maxima = 0;
                        for (int k = 0; k < 4; ++k) {
                            const D v = e * c[k] + f * s[k];
                            if (level >= g.strength(p + v * 1.15) && level >= g.strength(p - v * 1.15)
                                && level >= .5 * (g.strength(p + v * 2) + g.strength(p - v * 2)) + 2)
                                ++maxima;
                        }
                        seed[id] = maxima == 4 ? 2 : (maxima == 3 && level >= 185 ? 1 : 0);
                    }
                }
}

struct Coverage {
    I shape;
    Field<U8> count, nx, ny;
    Coverage(I n, const Source *src)
        : shape(n), count(n, src[0]), nx(n, src[1]), ny(n, src[2]) {}
    bool blocked(D p, D t) {
        const I ij = nearest(p);
        if (!inside(ij, shape)) return false;
        const U8 mark = count(ij);
        return mark > 1 || (mark && std::abs(decode(nx(ij), ny(ij)).dot(t)) > .86);
    }
};

// A restart replays the committed curves in order. Only the requested window
// is writable, while every centrality read stays in global coordinates.
void mark(Geometry &g, I lo, I size, U8 *output, const float *points,
          const float *tangents, int count) {
    const auto cells = std::size_t(size.x) * size.y * size.z;
    U8 *nx = output + cells, *ny = nx + cells;
    for (int i = 0; i < count; ++i) {
        const D p = point(points + 3*i).as<double>();
        const D t = point(tangents + 3*i).as<double>();
        if (!interior(p, g.shape, -1, -1) || !std::isfinite(t.length())) throw invalid;
        const I center = nearest(p);
        const double c0 = g.strength(p);
        auto encode = [&](double u) {
            return U8(std::clamp((t.z < 0 ? -u : u) * 127. + 128.5, 1., 255.));
        };
        for (int z = -3; z <= 3; ++z)
            for (int y = -3; y <= 3; ++y)
                for (int x = -3; x <= 3; ++x) {
                    const I ij = center + I{x, y, z};
                    if (!inside(ij - lo, size)) continue;
                    const D q = ij.as<double>(), delta = q - p;
                    const double along = delta.dot(t);
                    const double normal2 = delta.dot(delta) - along * along;
                    if (std::abs(along) > .9 || normal2 > 12.25 ||
                        std::abs(g.axis(ij).dot(t)) <= .85) continue;
                    if (normal2 > float(2.05 * 2.05)) {
                        const double a = g.strength(p * .6 + q * .4);
                        const double b = g.strength(p * .35 + q * .65);
                        if (c0 + 2 < a || a + 3 < b || b + 3 < g.cent(ij) * .01f) continue;
                    }
                    const auto id = flat(ij - lo, size);
                    if (!output[id]) {
                        output[id] = 1;
                        nx[id] = encode(t.x);
                        ny[id] = encode(t.y);
                    } else if (std::abs(decode(nx[id], ny[id]).dot(t)) <= .85) {
                        output[id] = 2;
                    }
                }
    }
}

struct Vertex { F p, t; };
using Path = std::vector<Vertex>;
using Section = std::span<const Vertex>;

bool sharp_turn(Section history, D origin, D initial, D candidate, D delta) {
    const int n = int(history.size());
    auto before = [&](int offset) { return history[n-offset].p; };
    const D chord = candidate - (n < 4 ? origin : before(4).as<double>());
    const auto length = chord.length();
    if (length > 1e-5 && chord.dot(n < 4 ? initial : delta) / length < turn_cosine)
        return true;
    for (auto [near, far] : {std::pair{4, 9}, std::pair{9, 19}}) {
        if (n < near) break;
        const D a = n < far ? before(near).as<double>() - origin
                             : (before(near) - before(far)).as<double>();
        const D b = candidate - before(near).as<double>();
        const double al = a.length(), bl = b.length();
        if (al > 1e-5 && bl > 1e-5 && a.dot(b) / (al * bl) < turn_cosine) return true;
    }
    return false;
}

Path follow(Geometry &g, Coverage &coverage, D origin, D initial) {
    Path path;
    D p = origin, t = initial;
    int weak = 0, covered = 0;
    auto valid = [&](D q) { return interior(q, g.shape, .25, 1.25); };
    while (path.size() < half_limit) {
        const D mid = p + t * .375;
        if (!valid(mid)) break;
        D u = g.aligned(mid, t), proposed, q;
        if (u.dot(t) < turn_cosine) {
            bool bridge = false;
            for (double distance : {1.5, 2.2}) {
                const D look = p + t * distance;
                if (valid(look) && g.probability(look) >= 72.5 &&
                    g.aligned(look, t).dot(t) >= turn_cosine) {
                    bridge = true;
                    break;
                }
            }
            if (!bridge) break;
            u = proposed = t;
            q = p + t * .75;
        } else {
            proposed = (t * .45 + u * .55).unit();
            q = p + proposed * .75;
            if (!valid(q)) break;
            q = g.recenter(q, proposed, .42, 2);
        }
        const double distance = (q - p).length();
        if (distance < .25 || distance > 1.45) break;
        const D delta = (q - p) / distance;
        if (delta.dot(t) < turn_cosine || sharp_turn(path, origin, initial, q, delta)) break;
        const double level = std::min(g.probability(q), g.probability((p + q) * .5));
        weak = level < 76.5 ? weak + 1 : 0;
        if (level < 52.5 || weak > 3) break;
        covered = coverage.blocked(q, proposed) ? covered + 1 : 0;
        if (covered >= 2) break;
        bool loop = false;
        for (std::size_t j = 0; j + 5 < path.size(); ++j) {
            const D d = q - path[j].p.as<double>();
            if (d.dot(d) < 9) { loop = true; break; }
        }
        if (loop) break;
        t = (proposed * .5 + delta * .3 + u * .2).unit();
        p = q;
        path.push_back({p.as<float>(), t.as<float>()});
    }
    // Tail trimming must never turn an exhausted buffer into a natural endpoint.
    if (path.size() == half_limit) throw capacity;
    while (covered-- > 0 && !path.empty()) path.pop_back();
    while (!path.empty() && g.probability(path.back().p.as<double>()) < 76.5)
        path.pop_back();
    return path;
}

// Splits share a vertex. Preserve the reference's first offending pair,
// including the cross-seed loop rule after the local shape checks.
int split_at(Section part, int seed) {
    const int n = int(part.size());
    for (int i = 0; i < n; ++i)
        for (int j = i + 7; j < n; ++j) {
            const auto d = part[j].p - part[i].p;
            if (d.dot(d) < 10.24) return (i + j) / 2;
        }
    for (int spacing : {1, 5, 10})
        for (int i = spacing; i < n - spacing; ++i) {
            const F a = part[i].p - part[i-spacing].p;
            const F b = part[i+spacing].p - part[i].p;
            const float al = a.length(), bl = b.length();
            if (al > 1e-5 && bl > 1e-5 && a.dot(b) / (al * bl) < turn_cosine)
                return i;
        }
    if (n > 24) {
        std::vector<float> cumulative(n);
        for (int i = 1; i < n; ++i)
            cumulative[i] = cumulative[i-1] + (part[i].p - part[i-1].p).length();
        for (int i = 0; i < n - 24; ++i) {
            const float arc = cumulative[i+24] - cumulative[i];
            if (arc > 1 && (part[i+24].p - part[i].p).length() < .78 * arc)
                return i + 12;
        }
    }
    if (seed > 0 && seed < n - 1)
        for (int j = 0; j < seed; ++j)
            for (int k = std::max(seed + 1, j + 6); k < n; ++k) {
                const F d = part[j].p - part[k].p;
                if (d.dot(d) < 9) return (j + k) / 2;
            }
    return -1;
}

void trace(Geometry &g, Coverage &coverage, I seed, int priority, float *points,
           float *tangents, I64 *offsets, int &count) {
    count = 0;
    offsets[0] = 0;
    if (!inside(seed, g.shape) || (priority != 1 && priority != 2)) throw invalid;
    if (priority == 1 && coverage.count(seed)) return;
    D t = g.axis(seed);
    if (coverage.blocked(seed.as<double>(), t)) return;
    const D origin = g.recenter(seed.as<double>(), t, 1.5, 4);
    if (coverage.blocked(origin, t) || g.probability(origin) < 76.5) return;
    t = g.aligned(origin, t);
    const Path forward = follow(g, coverage, origin, t);
    D reverse = -t;
    if (forward.size() >= 3) {
        const auto index = std::min<std::size_t>(3, forward.size() - 1);
        const D departure = forward[index].p.as<double>() - origin;
        if (departure.length() > 1e-5)
            reverse = -(departure.unit() * .55 + t * .45).unit();
    }
    Path path = follow(g, coverage, origin, reverse);
    const int center = int(path.size());
    std::reverse(path.begin(), path.end());
    for (Vertex &v : path) v.t = -v.t;
    path.push_back({origin.as<float>(), t.as<float>()});
    path.insert(path.end(), forward.begin(), forward.end());
    std::vector<std::pair<int,int>> todo{{0, int(path.size())}};
    int cursor = 0;
    while (!todo.empty()) {
        const auto [a,b] = todo.back();
        todo.pop_back();
        if (b-a < 8) continue;
        const auto section = Section(path).subspan(a, b-a);
        const int split = split_at(section, center - a);
        if (split >= 0) {
            if (split <= 0 || split >= b-a-1) throw internal;
            todo.emplace_back(a+split, b);
            todo.emplace_back(a, a+split+1);
            continue;
        }
        float arc = 0;
        for (int i = a+1; i < b; ++i) arc += (path[i].p - path[i-1].p).length();
        if (arc < (priority == 2 ? 7.5 : 16.)) continue;
        if (cursor + b-a > 4 * half_limit + 2 || count >= 2 * half_limit) throw capacity;
        for (Vertex v : section) {
            write(points + 3 * cursor, v.p);
            write(tangents + 3 * cursor, v.t);
            ++cursor;
        }
        offsets[++count] = cursor;
    }
}

// Fit one family-valid piece, in order. The update is deliberately in place.
int fit(Field<U8> &presence, I shape, const float *raw, int count, float *out, int limit) {
    if (count < 4) return 0;
    std::vector<F> p(count);
    for (int i = 0; i < count; ++i) p[i] = point(raw + 3*i);
    auto score = [&](D v) { return Cell(v, shape).interpolate(presence); };
    for (int k = 0; k < 10; ++k)
        for (int i = 1; i < count - 1; ++i) {
            const D left = p[i-1].as<double>(), right = p[i+1].as<double>();
            const D center = p[i].as<double>();
            D proposal;
            if (i == 1 || i == count - 2) {
                proposal = left * .25 + center * .5 + right * .25;
            } else {
                const D lap = (p[i-1] + p[i+1]).as<double>() * .5;
                const D bih = (-p[i-2].as<double>() + left * 4 + right * 4
                               - p[i+2].as<double>()) / 6;
                proposal = center * .5 + lap * .3 + bih * .2;
            }
            const F original = point(raw + 3*i);
            const D reference = original.as<double>(), shift = proposal - reference;
            const double n = shift.length();
            if (n > .3) proposal = reference + shift * (.3 / n);
            const double before = score(reference);
            if (before >= 76.5 && score(proposal) < std::max(77., before - 6))
                proposal = (original + p[i]).as<double>() * .5;
            p[i] = proposal.as<float>();
        }
    std::vector<float> arc(count);
    for (int i = 1; i < count; ++i)
        arc[i] = arc[i-1] + (p[i] - p[i-1]).length();
    const auto steps = arc.back() / .8 + .5;
    if (!std::isfinite(steps) || steps >= limit || limit < 2) throw capacity;
    const int samples = std::max(2, int(steps) + 1);
    write(out, p.front());
    write(out + 3 * (samples-1), p.back());
    int i = 0;
    for (int j = 1; j < samples-1; ++j) {
        const float s = float(j) / float(samples-1) * arc.back();
        while (i < count-2 && arc[i+1] < s) ++i;
        const float u = (s - arc[i]) / std::max(arc[i+1] - arc[i], 1e-6f);
        const float u2 = u*u, u3 = u2*u;
        const D v = p[std::max(i-1, 0)].as<double>() * (-.5*u3 + u2 - .5*u)
                  + p[i].as<double>() * (1.5*u3 - 2.5*u2 + 1.)
                  + p[i+1].as<double>() * (-1.5*u3 + 2.*u2 + .5*u)
                  + p[std::min(i+2, count-1)].as<double>() * (.5*u3 - .5*u2);
        write(out + 3*j, F{float(std::clamp(v.x, 0., shape.x-1.)),
                            float(std::clamp(v.y, 0., shape.y-1.)),
                            float(std::clamp(v.z, 0., shape.z-1.))});
    }
    return samples;
}

// Family validation samples the actual boundary voxel, unlike ridge scoring.
template <class T>
void sample(I shape, const Source &src, const double *xyz, int count, float *out) {
    Field<T> field(shape, src);
    for (int i = 0; i < count; ++i) {
        const double *point = xyz + 3*i;
        auto clip = [](double x, int n) {
            if (!std::isfinite(x)) throw invalid;
            return std::clamp(x, 0., n - 1.);
        };
        const D p{clip(point[0], shape.x), clip(point[1], shape.y), clip(point[2], shape.z)};
        const I base = p.as<int>();
        const auto [fx, fy, fz] = p - base.as<double>();
        double value = 0.;
        for (int z = 0; z <= 1; ++z)
            for (int y = 0; y <= 1; ++y)
                for (int x = 0; x <= 1; ++x) {
                    const double w = (z ? fz : 1-fz) * (y ? fy : 1-fy) * (x ? fx : 1-fx);
                    if (w != 0) value += w * field(base + I{x, y, z});
                }
        if (!std::isfinite(value)) throw invalid;
        out[i] = float(value);
    }
}

// Qual pools in z,y,x offset order. Binary32 summation, including the
// operation order before nearest-even quantization, affects seed priority.
void pool(I n, const float *input, int factor, U8 *output) {
    if (!input || !output || (factor != 2 && factor != 4) ||
        n.x > 256 || n.y > 256 || n.z > 256 ||
        n.x % factor || n.y % factor || n.z % factor) throw invalid;
    const float count = float(factor * factor * factor);
    for (int family = 0; family < 2; ++family) {
        for (int z = 0; z < n.z; z += factor)
            for (int y = 0; y < n.y; y += factor)
                for (int x = 0; x < n.x; x += factor) {
                    float sum = 0;
                    for (int dz = 0; dz < factor; ++dz)
                        for (int dy = 0; dy < factor; ++dy) {
                            const float *row = input + flat({x, y + dy, z + dz}, n);
                            for (int dx = 0; dx < factor; ++dx) {
                                if (!(row[dx] >= 0 && row[dx] <= 1)) throw invalid;
                                sum += row[dx];
                            }
                        }
                    *output++ = static_cast<U8>(std::nearbyint(sum / count * 255.0f));
                }
        input += n.x * n.y * n.z;
    }
}

// Half-sample reflection includes the boundary sample. Several reflections
// can be needed on axes shorter than the stencil radius.
int reflect(int x, int n) {
    while (x < 0 || x >= n) x = x < 0 ? -1 - x : 2 * n - 1 - x;
    return x;
}

// Rounded binary64 exp(-x*x/(2*sigma*sigma))/sum over [-r,r], from
// the outer tap to the centre. r = round(4*sigma). Freeze the two kernels
// used by prepare.tensor_axes so platform libm does not perturb ties.
constexpr std::array pre_blur{
    0x1.7dff10d1ee066p-16, 0x1.c138a6b624c17p-10, 0x1.336a4e8e9e375p-5,
    0x1.e9aeb020a6f44p-3, 0x1.c5e85af5bea50p-2}; // sigma 0.9
constexpr std::array tensor_blur{
    0x1.7638649a0fcd1p-14, 0x1.0d891ab53680ap-10, 0x1.f1e741f80c9b8p-8,
    0x1.26dd9e7a284e1p-5, 0x1.bfdc88289323cp-4, 0x1.b42851d1c8a96p-3,
    0x1.1058ef29a59d7p-2}; // sigma 1.5

template <std::size_t taps>
void gaussian(I n, std::vector<float> &data, std::vector<float> &scratch,
              const std::array<double, taps> &weights) {
    const int size = n.z * n.y * n.x;
    int stride = size;
    for (const int width : {n.z, n.y, n.x}) {
        stride /= width;
        // Preserve the symmetric pair sum in binary64, centre first, then
        // outside-in, and round back to float after each one-dimensional pass.
        std::array<std::array<int, taps - 1>, 128> left, right;
        for (int p = 0; p < width; ++p)
            for (int j = 0; j < int(taps) - 1; ++j) {
                const int d = int(taps) - 1 - j;
                left[p][j] = (reflect(p - d, width) - p) * stride;
                right[p][j] = (reflect(p + d, width) - p) * stride;
            }
        for (int base = 0; base < size; base += stride * width)
            for (int p = 0; p < width; ++p) {
                const int first = base + p * stride;
                for (int i = first; i < first + stride; ++i) {
                    double sum = weights.back() * data[i];
                    for (int j = 0; j < int(taps) - 1; ++j)
                        sum += weights[j] * (double(data[i + left[p][j]]) + data[i + right[p][j]]);
                    scratch[i] = float(sum);
                }
            }
        data.swap(scratch);
    }
}

void tensors(I n, const U8 *input, const int *ids, int count, float *output) {
    if (n.x > 128 || n.y > 128 || n.z > 128 || !input || !ids || !output) throw invalid;
    const int size = n.z * n.y * n.x;
    if (count < 0 || count > size) throw invalid;
    for (int i = 0; i < count; ++i)
        if (ids[i] < 0 || ids[i] >= size) throw invalid;
    std::vector<float> data(size), scratch(size);
    for (int i = 0; i < size; ++i) data[i] = input[i] / 255.0f;
    gaussian(n, data, scratch, pre_blur);
    std::array<std::vector<float>, 3> gradient;
    int stride = size;
    int axis = 0;
    for (const int width : {n.z, n.y, n.x}) {
        auto &g = gradient[axis++];
        g.resize(size);
        stride /= width;
        for (int base = 0; base < size; base += stride * width)
            for (int p = 0; p < width; ++p) {
                const int left = p ? stride : 0, right = p + 1 < width ? stride : 0;
                const float scale = left && right ? 0.5f : 1.0f;
                const int first = base + p * stride;
                for (int i = first; i < first + stride; ++i)
                    g[i] = (data[i + right] - data[i - left]) * scale;
            }
    }
    for (int u = 0; u < 3; ++u)
        for (int v = u; v < 3; ++v) {
            for (int i = 0; i < size; ++i) data[i] = gradient[u][i] * gradient[v][i];
            gaussian(n, data, scratch, tensor_blur);
            for (int i = 0; i < count; ++i)
                output[9 * i + 3 * u + v] = output[9 * i + 3 * v + u] = data[ids[i]];
        }
}

template <typename Work> int checked(Work work) noexcept {
    try {
        work();
        return ok;
    } catch (Status status) {
        return status;
    } catch (const std::bad_alloc &) {
        return exhausted;
    } catch (...) {
        return internal;
    }
}
} // namespace

// The versioned private bridge is used only by qual_native.py. Arrays are
// C-contiguous, shapes and seeds use ZYX, point coordinates use XYZ.
extern "C" int wf_qual_abi() noexcept { return 2; }

extern "C" int wf_qual_pool(const int *shape, const float *input, int factor, U8 *output) noexcept {
    return checked([&] { pool(dimensions(shape), input, factor, output); });
}

extern "C" int wf_qual_tensors(const int *shape, const U8 *input, const int *ids, int count,
                               float *output) noexcept {
    return checked([&] { tensors(dimensions(shape), input, ids, count, output); });
}

extern "C" int wf_qual_ridges(const int *shape, const Source *src, U16 *cent, U8 *seeds) noexcept {
    return checked([&] {
        if (!src || !cent || !seeds || src[0].dense != cent) throw invalid;
        Geometry g(dimensions(shape), src);
        ridges(g, cent, seeds);
    });
}

extern "C" int wf_qual_mark(const int *shape, const Source *src, const int *low,
                            const int *size, U8 *output, const float *points,
                            const float *tangents, int count) noexcept {
    return checked([&] {
        if (!src || !low || !size || !output || !points || !tangents ||
            count < 0 || count > 2*half_limit+1) throw invalid;
        Geometry g(dimensions(shape), src);
        for (int i = 0; i < 3; ++i)
            if (low[i] < 0 || low[i] >= shape[i] || size[i] < 1 || size[i] > shape[i] - low[i])
                throw invalid;
        mark(g, {low[2], low[1], low[0]}, {size[2], size[1], size[0]},
             output, points, tangents, count);
    });
}

extern "C" int wf_qual_trace(const int *shape, const Source *src, const int *seed,
                             int priority, float *points, float *tangents,
                             I64 *offsets, int *count) noexcept {
    return checked([&] {
        if (!src || !seed || !points || !tangents || !offsets || !count) throw invalid;
        Geometry g(dimensions(shape), src);
        Coverage covered(g.shape, src + 4);
        trace(g, covered, {seed[2], seed[1], seed[0]}, priority, points, tangents, offsets, *count);
    });
}

extern "C" int wf_qual_fit(const int *shape, const Source *src, const float *points,
                           int count, float *out, int limit, int *samples) noexcept {
    return checked([&] {
        if (!src || !points || !out || !samples || count < 0 || count > 2*half_limit+1 ||
            limit < 0 || limit > std::numeric_limits<int>::max() / 3) throw invalid;
        const I n = dimensions(shape);
        Field<U8> presence(n, *src);
        *samples = fit(presence, n, points, count, out, limit);
    });
}

extern "C" int wf_qual_sample(const int *shape, const Source *src, int width, const double *points,
                              int count, float *out) noexcept {
    return checked([&] {
        if (!src || !points || !out || count < 0 || count > std::numeric_limits<int>::max() / 3)
            throw invalid;
        if (width == 1) sample<U8>(dimensions(shape), *src, points, count, out);
        else if (width == 4) sample<float>(dimensions(shape), *src, points, count, out);
        else throw invalid;
    });
}
