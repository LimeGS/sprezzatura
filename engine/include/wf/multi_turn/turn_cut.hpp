#pragma once
// Search internal cuts of an audited atlas (or a post-tracking filtered mask).
// The physical turn numbers, source W, XYZ and calibrated phase stay in the +X convention.
#include "wf/arrays.hpp"
#include "wf/render.hpp"
#include "wf/json.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <numbers>
#include <set>
#include <stdexcept>
#include <vector>

namespace turn_cut {
using namespace wf::flow;
using Id = std::int64_t;
using Index = std::size_t;

struct Sample {
    Vec xyz{};
    Id turn = 0;
    double degrees = NAN, support = 0, stretch = NAN, residual = 0;
    bool fixed = false, incident = false;

    bool valid() const { return std::isfinite(degrees); }
    // The label changes once as the signed cut moves from -180 to +180.
    int transition() const { return static_cast<int>(std::floor(degrees)) + (degrees >= 180 ? -359 : 1); }
};

inline Vec difference(Vec a, Vec b) {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
inline double length(Vec v) { return std::hypot(v[0], v[1], v[2]); }

inline double angle_deg(Vec u, Vec v) {
    const double den = length(u) * length(v);
    if (!(den > 0.0)) return NAN;
    const double c = std::clamp((u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / den, -1.0, 1.0);
    return std::acos(c) * 180.0 / std::numbers::pi;
}

// Compute crossing bend angle including the actual crossing segment (r - l) so
// parallel sideways step-jumps cannot produce a 0-degree bend reading.
inline double crossing_bend_deg(const Sample& l, const Sample& r,
                                const Sample* before, const Sample* after) {
    const Vec w = difference(r.xyz, l.xyz);
    double best = NAN;
    auto acc = [&](double a) {
        if (std::isfinite(a)) best = std::isfinite(best) ? std::max(best, a) : a;
    };
    const bool has_b = before && before->valid();
    const bool has_a = after && after->valid();
    if (has_b) acc(angle_deg(difference(l.xyz, before->xyz), w));
    if (has_a) acc(angle_deg(w, difference(after->xyz, r.xyz)));
    if (has_b && has_a) acc(angle_deg(difference(l.xyz, before->xyz), difference(after->xyz, r.xyz)));
    return best;
}

struct Axis {
    Id first, last, h;
    double pitch;
    std::vector<Vec> points;
    explicit Axis(const Json& m)
        : first(m.at("level").integer()),
          last(m.at("turn_end").integer()),
          h(m.at("turn").at("h").integer()),
          pitch(m.at("pitch_um").number()) {
        for (const auto& p : m.at("turn").at("umbilicus").array())
            points.push_back({p.array().at(0).number(), p.array().at(1).number(), p.array().at(2).number()});
        if (points.size() < 2 || (h != 1 && h != -1) || !(pitch > 0))
            throw std::runtime_error("Invalid cut geometry");
    }
    double angle_turns(Vec p) const {
        const auto hi = std::upper_bound(points.begin(), points.end(), p[2],
                                         [](double z, Vec c) { return z < c[2]; });
        auto c = hi == points.begin() ? points.front() : *(hi - 1);
        if (hi != points.begin() && hi != points.end()) {
            const double t = (p[2] - c[2]) / ((*hi)[2] - c[2]);
            for (Index d : {0, 1}) c[d] = std::lerp(c[d], (*hi)[d], t);
        }
        const double theta = std::atan2(p[1] - c[1], p[0] - c[0]) / (2 * std::numbers::pi);
        return theta < 0 ? theta + 1 : theta;
    }
    Sample sample(Id k, const Grid& grid, Index i) const {
        const Vec p{grid.xyz.data[3 * i], grid.xyz.data[3 * i + 1], grid.xyz.data[3 * i + 2]};
        return {p, k, std::min(angle_turns(p) * 360, std::nextafter(360., 0.))};
    }
    Id piece(const Sample& p, int angle) const {
        const auto shift = int(p.degrees >= 180) - int(angle >= p.transition());
        return std::clamp(p.turn + h * shift, first, last);
    }
    double error(const Sample& l, const Sample& r) const {
        return std::abs(length(difference(r.xyz, l.xyz)) / pitch - 1);
    }
};

struct Edge {
    Index row;
    double support, bend, stretch, step;
    Id direction;
};
struct Metrics {
    Index count = 0, observed = 0, rows = 0, gaps = 0, bends = 0;
    double support = 0, bend = 0, stretch = 0, step = 0, peak = 0, score = 0;
    Id direction = 0;
    bool consistent = true;
};

inline Metrics measure(std::vector<Edge>& edges) {
    Metrics m;
    if (edges.empty()) return m;
    std::sort(edges.begin(), edges.end(), [](auto a, auto b) { return a.row < b.row; });
    m.count = edges.size();
    m.direction = edges.front().direction;
    std::vector<double> bends, stretch, steps;
    Index prev = SIZE_MAX;
    for (const auto& e : edges) {
        m.consistent = m.consistent && e.direction == m.direction;
        if (e.row != prev) ++m.rows;
        prev = e.row;
        m.observed += e.support == 1;
        m.support += e.support;
        if (std::isfinite(e.bend)) bends.push_back(e.bend);
        if (std::isfinite(e.stretch)) stretch.push_back(e.stretch);
        steps.push_back(e.step);
        m.peak = std::max(m.peak, e.step);
    }
    m.gaps = edges.back().row - edges.front().row + 1 - m.rows;
    m.support /= m.count;
    auto p95 = [](auto& x) {
        std::sort(x.begin(), x.end());
        return x[(x.size() * 95 - 1) / 100];
    };
    m.bends = bends.size();
    m.bend = bends.empty() ? 180 : p95(bends);
    m.stretch = stretch.empty() ? 0 : p95(stretch);
    m.step = p95(steps);
    m.score = .35 * m.support + .25 * double(m.observed) / m.count + .15 / (1 + m.bend / 10)
              + .15 / (1 + m.stretch / .02) + .10 / (1 + m.step / .02);
    return m;
}

struct Span {
    Index start = SIZE_MAX, stop = 0;
    void include(Span b) {
        start = std::min(start, b.start);
        stop = std::max(stop, b.stop);
    }
};

struct Trial {
    std::map<Id, Span> spans;
    Index common(Id k) const {
        if (!spans.contains(k) || !spans.contains(k + 1)) return 0;
        const auto a = spans.at(k), b = spans.at(k + 1);
        const auto start = std::max(a.start, b.start), stop = std::min(a.stop, b.stop);
        return stop > start ? stop - start : 0;
    }
    std::map<Id, std::vector<Edge>> edges;
    std::map<Id, Metrics> joins;
    bool valid = true;
    double score = 0;

    void finish(const Axis& axis, const Trial* reference) {
        double sum = 0, worst = 1;
        Id direction = 0;
        for (auto& [k, values] : edges) {
            const auto m = measure(values);
            joins.emplace(k, m);
            if (!direction) direction = m.direction;
            valid = valid && m.consistent && m.direction == direction && !m.gaps && m.rows == m.count &&
                    m.rows >= 2 && 10 * m.bends >= 9 * m.count && m.step < .02 && m.peak < .10;
            if (reference && reference->joins.contains(k)) {
                const auto& base = reference->joins.at(k);
                // Never buy a higher score by dropping any crossing row or sacrificing support.
                if (reference->common(k) == base.rows && m.rows != common(k)) valid = false;
                valid = valid && m.rows >= base.rows && m.support >= base.support &&
                        m.observed * base.count >= base.observed * m.count && m.score >= base.score;
            }
            sum += m.score;
            worst = std::min(worst, m.score);
        }
        edges.clear();
        const auto pairs = static_cast<Index>(axis.last - axis.first);
        if (joins.size() != pairs) {
            valid = false;
            worst = 0;
        }
        score = .5 * (sum / pairs + worst);
    }
};

struct Search {
    Axis axis;
    Index width, height;
    bool automatic;
    std::map<int, Trial> trials;
    struct Ranges { std::array<Span, 361> prefix, suffix; };
    std::map<Id, Ranges> ranges;
    std::map<Index, Sample> rim;
    std::set<Index> pending;
    int selected = 0;
    Index eligible = 0;

    Search(const Json& m, bool optimize)
        : axis(m),
          width(m.at("grid_shape").array()[1].size_value()),
          height(m.at("grid_shape").array()[0].size_value()),
          automatic(optimize) {
        for (int i = automatic ? -180 : 0; i <= (automatic ? 180 : 0); ++i) trials.try_emplace(i);
    }

    // Evaluate only the angular intervals where the two labels differ.
    void edge(const Sample& l, const Sample& r, Index row, double limit,
              const Sample* before = nullptr, const Sample* after = nullptr) {
        const bool horizontal = before != nullptr;
        const double delta = double(r.turn - l.turn) + axis.h * (r.degrees - l.degrees) / 360;
        const bool safe = std::abs(delta) < .5 && std::max(l.residual, r.residual) <= limit &&
                          std::isfinite(l.stretch) && std::isfinite(r.stretch) &&
                          (!horizontal || l.incident || r.incident);
        std::array<int, 4> bounds{-180, l.transition(), r.transition(), 181};
        if (bounds[2] < bounds[1]) std::swap(bounds[1], bounds[2]);
        for (Index b = 1; b < bounds.size(); ++b) {
            const int start = automatic ? bounds[b - 1] : 0, end = automatic ? bounds[b] : 1;
            if (!automatic && b != 1) break;
            if (start == end) continue;
            const Id from = axis.piece(l, start), to = axis.piece(r, start);
            if (from == to) continue;
            double bend = NAN;
            if (horizontal) bend = crossing_bend_deg(l, r, before, after);
            for (int a = start; a < end; ++a) {
                auto& trial = trials.at(a);
                if (!safe || std::abs(to - from) != 1) trial.valid = false;
                if (!horizontal || (a == 0 && !r.fixed) || std::abs(to - from) != 1) continue;
                trial.edges[std::min(from, to)].push_back({row, std::min(l.support, r.support), bend,
                                                           std::max(l.stretch, r.stretch),
                                                           axis.error(l, r), to - from});
            }
        }
    }

    void tile(const Path& atlas, const Json& t, double tolerance) {
        const Path dir = t.at("tag").str();
        const auto grid = read_tifxyz(atlas / t.at("tifxyz").str());
        const auto owner = load_array(dir / "turn_index.npy"), support = load_array(dir / "support.npy"),
                   distortion = load_array(dir / "distortion.npy"), residual = load_array(dir / "field_error.npy"),
                   fixed = load_array(dir / "seam_error_px.npy");
        const auto x = t.at("col_range").array()[0].size_value(), y = t.at("row_range").array()[0].size_value();
        const auto dy = owner.shape.at(0), dx = owner.shape.at(1);
        for (const auto* a : {&support, &distortion, &residual, &fixed, &grid.mask})
            if (a->shape != owner.shape) throw std::runtime_error("Cut map shape mismatch");
        if (x + dx > width || y + dy > height) throw std::runtime_error("Invalid tile placement");
        std::vector<Sample> prev(dx), line(dx);
        for (Index r = 0; r < dy; ++r) {
            const bool sharedRow = (y && !r) || (r + 1 == dy && y + dy < height);
            for (Index c = 0; c < dx; ++c) {
                const auto i = r * dx + c, key = (r + y) * width + x + c;
                auto& p = line[c];
                p = Sample{};
                const double v = owner.data[i];
                if (bool(grid.mask.data[i]) != std::isfinite(v)) throw std::runtime_error("Cut mask mismatch");
                if (!std::isfinite(v)) continue;
                if (v < axis.first || v > axis.last || v != std::round(v))
                    throw std::runtime_error("Invalid cut label");
                p = axis.sample(static_cast<Id>(v), grid, i);
                p.support = support.data[i];
                p.stretch = distortion.data[i];
                p.residual = residual.data[i];
                p.fixed = std::isfinite(fixed.data[i]);
                p.incident = (r && grid.mask.data[i - dx]) || (r + 1 < dy && grid.mask.data[i + dx]);
                const Span row{r + y, r + y + 1};
                if (automatic) {
                    const auto next = static_cast<Index>(p.transition() + 180);
                    ranges[axis.piece(p, -180)].prefix[next - 1].include(row);
                    ranges[axis.piece(p, 180)].suffix[next].include(row);
                } else {
                    trials.at(0).spans[p.turn].include(row);
                }
                if (r && prev[c].valid() && (!x || c)) edge(prev[c], p, r + y, tolerance);
                if (sharedRow || (x && c < 3) || (x + dx < width && c + 3 >= dx)) {
                    auto [it, fresh] = rim.emplace(key, p);
                    if (!fresh) {
                        auto& q = it->second;
                        if (q.turn != p.turn || q.xyz != p.xyz || q.support != p.support)
                            throw std::runtime_error("Inconsistent cut halo");
                        q.stretch = std::fmax(q.stretch, p.stretch);
                        q.incident |= p.incident;
                        if (!(y && !r) && !(x && !c)) q.fixed = p.fixed;
                    }
                }
            }
            for (Index c = 1; c < dx; ++c) {
                if (!line[c - 1].valid() || !line[c].valid()) continue;
                if (sharedRow || (x && c == 1) || (x + dx < width && c + 1 == dx)) {
                    pending.insert((r + y) * width + x + c);
                    continue;
                }
                const Sample empty;
                edge(line[c - 1], line[c], r + y, tolerance, c >= 2 ? &line[c - 2] : &empty,
                     c + 1 < dx ? &line[c + 1] : &empty);
            }
            line.swap(prev);
        }
    }

    void finish(double tolerance) {
        const Sample empty;
        for (auto i : pending)
            edge(rim.at(i - 1), rim.at(i), i / width, tolerance,
                 i % width >= 2 && rim.contains(i - 2) ? &rim.at(i - 2) : &empty,
                 i % width + 1 < width && rim.contains(i + 1) ? &rim.at(i + 1) : &empty);
        pending.clear();
        rim.clear();
        for (const auto& [k, range] : ranges) {
            Span left, right;
            for (int i = 0; i <= 360; ++i) {
                left.include(range.prefix[360 - i]);
                right.include(range.suffix[i]);
                trials.at(180 - i).spans[k].include(left);
                trials.at(i - 180).spans[k].include(right);
            }
        }
        ranges.clear();
        auto& base = trials.at(0);
        base.finish(axis, nullptr);
        for (auto& [angle, candidate] : trials) {
            if (angle) candidate.finish(axis, &base);
            if (!candidate.valid) continue;
            ++eligible;
            if (!angle || (base.valid && candidate.score < base.score + .01)) continue;
            const auto& best = trials.at(selected);
            if ((!selected && !base.valid) || candidate.score > best.score ||
                (candidate.score == best.score && std::abs(angle) < std::abs(selected)))
                selected = angle;
        }
    }
};

// Re-evaluate cut angles directly on a post-tracking / final filtered raster mask
// using triangle-connected components so cuts cannot silently drop a join.
struct PostTrackCut {
    int selected_angle = 0;
    bool has_valid_cut = false;
    bool single_component_bridges_all = false;
    Index spanning_components = 0;
    std::map<Id, Index> joined_rows;
    std::map<Id, Index> common_rows;
    double worst_step_p95 = NAN;
};

inline PostTrackCut evaluate_on_final_mask(const Json& m, const Array& xyz, const Array& code,
                                           const Array& turn_index_global) {
    const Axis axis(m);
    const Index rows = code.shape.at(0), cols = code.shape.at(1), n = rows * cols;
    const Index pairs = static_cast<Index>(axis.last - axis.first);

    // Build triangle-connected components on the delivered raster (matching save_distortion).
    std::vector<Index> parent(n);
    std::vector<bool> in_face(n, false);
    for (Index i = 0; i < n; ++i) parent[i] = i;
    auto find_r = [&](Index x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    auto unite = [&](Index a, Index b) {
        a = find_r(a);
        b = find_r(b);
        if (a != b) parent[b] = a;
    };
    auto add_tri = [&](Index i, Index j, Index k) {
        if (code.data[i] != 1 || code.data[j] != 1 || code.data[k] != 1) return;
        in_face[i] = in_face[j] = in_face[k] = true;
        unite(i, j);
        unite(j, k);
    };
    for (Index r = 0; r + 1 < rows; ++r) {
        for (Index c = 0; c + 1 < cols; ++c) {
            const Index a = r * cols + c, b = a + 1, d = a + cols, e = d + 1;
            if (code.data[a] == 1 && code.data[e] == 1) {
                add_tri(b, a, e);
                add_tri(d, a, e);
            } else {
                add_tri(a, b, d);
                add_tri(e, b, d);
            }
        }
    }

    std::vector<Sample> samples(n);
    for (Index i = 0; i < n; ++i) {
        if (!in_face[i] || !std::isfinite(turn_index_global.data[i])) continue;
        const Vec p{xyz.data[3 * i], xyz.data[3 * i + 1], xyz.data[3 * i + 2]};
        if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) continue;
        samples[i] = {p, static_cast<Id>(std::llround(turn_index_global.data[i])),
                      std::min(axis.angle_turns(p) * 360.0, std::nextafter(360.0, 0.0))};
    }

    PostTrackCut best;
    double best_key = -1.0;
    for (int angle = -180; angle <= 180; ++angle) {
        std::map<Id, Span> spans;
        std::map<Id, std::set<Index>> join_rows_map;
        std::map<Id, std::vector<double>> join_steps;
        std::map<Index, std::map<Id, std::set<Index>>> comp_join_rows;
        bool bad_jump = false;
        for (Index r = 0; r < rows && !bad_jump; ++r) {
            for (Index c = 0; c < cols; ++c) {
                const Index i = r * cols + c;
                if (!samples[i].valid()) continue;
                const Id pc = axis.piece(samples[i], angle);
                spans[pc].include({r, r + 1});
                if (c > 0 && samples[i - 1].valid() && find_r(i) == find_r(i - 1)) {
                    const Id pl = axis.piece(samples[i - 1], angle);
                    const Id diff = std::abs(pc - pl);
                    if (diff > 1) {
                        bad_jump = true;
                        break;
                    }
                    if (diff == 1) {
                        const Id pair_k = std::min(pl, pc);
                        join_rows_map[pair_k].insert(r);
                        join_steps[pair_k].push_back(axis.error(samples[i - 1], samples[i]));
                        comp_join_rows[find_r(i)][pair_k].insert(r);
                    }
                }
                if (r > 0 && samples[i - cols].valid() && find_r(i) == find_r(i - cols)) {
                    const Id pu = axis.piece(samples[i - cols], angle);
                    if (std::abs(pc - pu) > 1) {
                        bad_jump = true;
                        break;
                    }
                }
            }
        }
        if (bad_jump) continue;
        bool all_present = (join_rows_map.size() == pairs);
        Index min_rows = SIZE_MAX;
        double worst_p95 = 0.0;
        for (Id k = axis.first; k < axis.last; ++k) {
            const Index jr = join_rows_map.contains(k) ? join_rows_map[k].size() : 0;
            min_rows = std::min(min_rows, jr);
            if (jr < 2) all_present = false;
            if (join_steps.contains(k) && !join_steps[k].empty()) {
                auto& v = join_steps[k];
                std::sort(v.begin(), v.end());
                worst_p95 = std::max(worst_p95, v[(v.size() * 95 - 1) / 100]);
            }
        }
        if (!all_present || worst_p95 >= 0.02) continue;
        // Criterion 7 + P1-E: require at least ONE single triangulated component that
        // spans ALL turn joins with >= 2 crossing rows per join within that component.
        Index bridging_comps = 0;
        for (const auto& [cid, jmap] : comp_join_rows) {
            if (jmap.size() != pairs) continue;
            bool ok_comp = true;
            for (Id k = axis.first; k < axis.last; ++k) {
                const auto it = jmap.find(k);
                if (it == jmap.end() || it->second.size() < 2) {
                    ok_comp = false;
                    break;
                }
            }
            if (ok_comp) ++bridging_comps;
        }
        if (bridging_comps == 0) continue;
        // Prioritize: (1) more spanning components, (2) min joined rows, (3) lower step error.
        const double key = double(bridging_comps) * 1e6 + double(min_rows) * 100.0 - worst_p95 * 1000.0 -
                           std::abs(angle) * 1e-4;
        if (!best.has_valid_cut || key > best_key) {
            best_key = key;
            best.has_valid_cut = true;
            best.selected_angle = angle;
            best.single_component_bridges_all = (bridging_comps > 0);
            best.spanning_components = bridging_comps;
            best.worst_step_p95 = worst_p95;
            best.joined_rows.clear();
            best.common_rows.clear();
            for (Id k = axis.first; k < axis.last; ++k) {
                best.joined_rows[k] = join_rows_map[k].size();
                if (spans.contains(k) && spans.contains(k + 1)) {
                    const Index s0 = std::max(spans[k].start, spans[k + 1].start);
                    const Index s1 = std::min(spans[k].stop, spans[k + 1].stop);
                    best.common_rows[k] = s1 > s0 ? s1 - s0 : 0;
                } else {
                    best.common_rows[k] = 0;
                }
            }
        }
    }
    return best;
}
} // namespace turn_cut
