#pragma once
#include "wf/multi_turn/track_3d.hpp"

// Build the material graph before loading any winding data or raster.
namespace ct_surfaces {
using namespace track_3d;
using Key = unsigned;
struct Sample {
    Key parent;
    int lo, hi;
    Key edge[4]{}; // negative/positive longitudinal and vertical links
    float center;
    unsigned char support = 0;
    bool collision = false;
    bool core = false;
    Key patch = 0;
    double mid() const { return .5 * (lo + hi); }
    int width() const { return hi - lo + 1; }
};
struct Chart {
    int u, v;
    Key w, h, depth;
    std::vector<Key> start;
    Chart(const Volume& ct, int along)
        : u(along), v(1 - along), w(ct.grid.shape[2 - u]), h(ct.grid.shape[0]),
          depth(ct.grid.shape[2 - v]), start(Index(w) * h + 1) {}
    Vec local(double x, double z, double y) const { return u ? Vec{y, x, z} : Vec{x, y, z}; }
};
struct Surface {
    const Volume& ct;
    double pitch, floor;
    std::array<Chart, 2> charts;
    std::vector<Sample> nodes{{}};
    Index bridges = 0;
    Key root(Key i) {
        while (nodes[i].parent != i) {
            nodes[i].parent = nodes[nodes[i].parent].parent;
            i = nodes[i].parent;
        }
        return i;
    }
    void join(Key i, Key j) {
        i = root(i);
        j = root(j);
        if (i == j) return;
        if (i > j) std::swap(i, j);
        nodes[j].parent = i;
        nodes[i].support |= nodes[j].support;
        nodes[i].collision |= nodes[j].collision;
    }
    Vec physical(Vec p) const {
        for (int k = 0; k < 3; ++k) p[k] = ct.grid.origin[k] + p[k] * pitch;
        return p;
    }
    Vec local(Vec p) const {
        for (int k = 0; k < 3; ++k) p[k] = (p[k] - ct.grid.origin[k]) / pitch;
        return p;
    }
    static bool overlap(const Sample& a, const Sample& b) {
        return std::min(a.hi, b.hi) - std::max(a.lo, b.lo) >= 1;
    }
    static bool consistent(const Sample& a, const Sample& b) {
        return overlap(a, b) && std::abs(a.mid() - b.mid()) <= 2 &&
               std::abs(a.lo - b.lo) <= 3 && std::abs(a.hi - b.hi) <= 3 &&
               std::max(a.width(), b.width()) <= 2 * std::min(a.width(), b.width());
    }
    void build(Chart& c) {
        const auto& data = ct.values.data;
        for (Key z = 0; z < c.h; ++z)
            for (Key x = 0; x < c.w; ++x) {
                const Key p = z * c.w + x;
                c.start[p] = nodes.size();
                int lo = -1;
                bool bounded = false;
                for (Key y = 0; y < c.depth; ++y) {
                    const Index idx = Index(z) * c.w * c.depth + (c.u ? Index(x) * c.depth + y : Index(y) * c.w + x);
                    const double value = data[idx];
                    if (value >= floor) {
                        if (lo < 0 && bounded) lo = int(y);
                        continue;
                    }
                    if (lo > 0 && std::isfinite(value) && int(y) - lo >= 3 && int(y) - lo <= 36) {
                        check(nodes.size() < 8'000'000, "Crop the CT for material extraction");
                        nodes.push_back({Key(nodes.size()), lo, int(y) - 1, {}, float(.5 * (lo + int(y) - 1))});
                    }
                    lo = -1;
                    bounded = std::isfinite(value);
                }
                c.start[p + 1] = nodes.size();
                for (int d : {0, 2}) {
                    if (d ? !z : !x) continue;
                    const Key q = p - (d ? c.w : 1);
                    Key j = c.start[q];
                    for (Key i = c.start[p]; i < c.start[p + 1]; ++i) {
                        auto& a = nodes[i];
                        while (j < c.start[q + 1] && nodes[j].hi <= a.lo) ++j;
                        if (j == c.start[q + 1]) break;
                        auto& b = nodes[j];
                        if (!consistent(a, b) || (j + 1 < c.start[q + 1] && overlap(a, nodes[j + 1])) ||
                            (i > c.start[p] && overlap(nodes[i - 1], b)) ||
                            (i + 1 < c.start[p + 1] && overlap(nodes[i + 1], b)))
                            continue;
                        a.edge[d] = j;
                        b.edge[d + 1] = i;
                    }
                }
            }
        std::vector<float> next(c.start.back() - c.start.front());
        for (int pass = 0; pass < 32; ++pass) {
            for (Key i = c.start.front(); i < c.start.back(); ++i) {
                const auto& a = nodes[i];
                double sum = .08 * a.mid() + a.center, weight = 1.08;
                for (auto j : a.edge)
                    if (j) {
                        sum += nodes[j].center;
                        ++weight;
                    }
                next[i - c.start.front()] = float(std::clamp(sum / weight, double(a.lo) + .5, double(a.hi) - .5));
            }
            for (Key i = c.start.front(); i < c.start.back(); ++i) nodes[i].center = next[i - c.start.front()];
        }
        for (Key p = 0; p < c.w * c.h; ++p)
            for (Key i = c.start[p]; i < c.start[p + 1]; ++i) {
                auto& a = nodes[i];
                for (int d : {0, 2})
                    if (const Key j = a.edge[d]) {
                        const Key q = p - (d ? c.w : 1);
                        const auto u = physical(c.local(p % c.w, p / c.w, a.center));
                        const auto v = physical(c.local(q % c.w, q / c.w, nodes[j].center));
                        if (std::abs(a.center - nodes[j].center) > 2 || !ct.material(u, v, floor)) {
                            a.edge[d] = 0;
                            nodes[j].edge[d + 1] = 0;
                        }
                    }
            }
        const Key first = c.start.front();
        struct Members { Key count = 1, last = 0, next = 0, profile = 0; };
        std::vector<Members> member(c.start.back() - first);
        auto list = [&](Key i) -> Members& { return member[i - first]; };
        for (Key p = 0; p < c.w * c.h; ++p)
            for (Key i = c.start[p]; i < c.start[p + 1]; ++i) {
                list(i).profile = p;
                list(i).last = i;
                auto& a = nodes[i];
                a.core = true;
                for (int x : {0, 1})
                    for (int z : {2, 3}) {
                        Key b = a.edge[x], d = a.edge[z];
                        if (!b || !d || !nodes[b].edge[z] || nodes[b].edge[z] != nodes[d].edge[x]) a.core = false;
                    }
            }
        auto merge = [&](Key a, Key b) {
            if (a == b) return;
            if (list(a).count < list(b).count) std::swap(a, b);
            for (Key i = b; i; i = list(i).next) {
                const Key p = list(i).profile;
                for (Key j = c.start[p]; j < c.start[p + 1]; ++j)
                    if (root(j) == a) return;
            }
            list(list(a).last).next = b;
            list(a).last = list(b).last;
            list(a).count += list(b).count;
            nodes[b].parent = a;
        };
        for (int pass = 0; pass <= 5; ++pass)
            for (Key i = first; i < c.start.back(); ++i) {
                const auto& a = nodes[i];
                for (int d : {0, 2})
                    if (const Key j = a.edge[d]) {
                        const auto& b = nodes[j];
                        const int score = (!a.core) + (!b.core) + (std::abs(a.center - b.center) > .75) +
                                          (std::abs(a.width() - b.width()) >= 3) +
                                          (std::abs(a.center - b.center) > 1.5);
                        if (score == pass) merge(root(i), root(j));
                    }
            }
        for (Key i = c.start.front(); i < c.start.back(); ++i) {
            for (auto& e : nodes[i].edge)
                if (e && root(i) != root(e)) e = 0;
        }
        mark_collisions(c);
    }

    // Re-check per-profile depth collisions on chart c (called both after build and after connect, P1-3).
    void mark_collisions(const Chart& c) {
        std::vector<Key> seen(nodes.size(), 0);
        for (Key p = 0; p < c.w * c.h; ++p)
            for (Key i = c.start[p]; i < c.start[p + 1]; ++i) {
                const Key id = root(i);
                if (seen[id] == p + 1) nodes[id].collision = true;
                seen[id] = p + 1;
            }
    }

    Key find(const Chart& c, int x, int z, double depth) const {
        if (x < 0 || z < 0 || x >= int(c.w) || z >= int(c.h)) return 0;
        const Key p = Key(z) * c.w + Key(x);
        for (Key i = c.start[p]; i < c.start[p + 1]; ++i) {
            if (depth < nodes[i].lo - .49) break;
            if (depth <= nodes[i].hi + .49) return i;
        }
        return 0;
    }

    // Connect perpendicular charts, then re-verify depth collisions across BOTH charts (P1-3)
    // so two distinct sheets at the same (x,z) can never silently merge via a bridge.
    void connect() {
        const auto& a = charts[0];
        const auto& b = charts[1];
        std::map<std::pair<Key, Key>, unsigned> hits;
        for (Key p = 0; p < a.w * a.h; ++p)
            for (Key i = a.start[p]; i < a.start[p + 1]; ++i) {
                const auto& u = nodes[i];
                if (!u.edge[0] || !u.edge[1] || nodes[root(i)].collision) continue;
                const double dx = .5 * (nodes[u.edge[1]].center - nodes[u.edge[0]].center);
                if (std::abs(dx) < .45) continue;
                const int x = p % a.w, y = std::lround(u.center), z = p / a.w;
                const Key j = find(b, y, z, x);
                if (!j || nodes[root(j)].collision) continue;
                const auto& v = nodes[j];
                if (!v.edge[0] || !v.edge[1] || std::abs(v.center - x) > 1) continue;
                const double dy = .5 * (nodes[v.edge[1]].center - nodes[v.edge[0]].center);
                if (dx * dy <= 0 || std::abs(dx + dy) < .94 * std::hypot(1., dx) * std::hypot(1., dy)) continue;
                if (ct.material(physical(a.local(x, z, u.center)), physical(b.local(y, z, v.center)), floor))
                    ++hits[{root(i), root(j)}];
            }
        for (auto [pair, count] : hits) {
            if (count < 8) continue;
            const Key r1 = root(pair.first), r2 = root(pair.second);
            if (r1 == r2) continue;
            join(r1, r2);
            ++bridges;
        }
        for (const auto& c : charts) mark_collisions(c);
    }

    void fibres(const Fibres& hv) {
        struct FamVec { Vec sum{}; Index cnt = 0; };
        std::unordered_map<Key, std::array<FamVec, 2>> tangents;
        for (const auto& c : charts) {
            std::map<std::pair<Index, Index>, std::pair<Key, const Fibres::Sample*>> near;
            for (const auto& bin : hv.bins)
                for (const auto& s : bin.second) {
                    const auto p = local(s.p);
                    const int x = std::lround(p[c.u]), z = std::lround(p[2]);
                    const Key i = find(c, x, z, p[c.v]);
                    if (!i || nodes[root(i)].collision) continue;
                    const auto& n = nodes[i];
                    if (!n.edge[0] || !n.edge[1] || !n.edge[2] || !n.edge[3]) continue;
                    const auto normal = c.local(.5 * (nodes[n.edge[0]].center - nodes[n.edge[1]].center),
                                                .5 * (nodes[n.edge[2]].center - nodes[n.edge[3]].center), 1);
                    if (std::abs(dot(s.t, normal)) > .5 * length(normal)) continue;
                    const auto center = physical(c.local(x, z, n.center));
                    if (length(difference(center, s.p)) > 4 * pitch || !ct.material(center, s.p, floor)) continue;
                    near[{s.line, s.vertex}] = {root(i), &s};
                }
            for (auto it = near.begin(); it != near.end(); ++it) {
                auto j = std::next(it);
                if (j == near.end()) break;
                const auto [id, s] = it->second;
                const auto [other, t] = j->second;
                if (id == other && s->line == t->line && s->vertex + 1 == t->vertex &&
                    dot(s->t, t->t) >= .8 && length(difference(s->p, t->p)) > 0 && ct.material(s->p, t->p, floor)) {
                    nodes[id].support |= 1 << s->family;
                    auto& fv = tangents[id][s->family];
                    const double sgn = (fv.cnt > 0 && dot(fv.sum, s->t) < 0) ? -1.0 : 1.0;
                    for (Index d = 0; d < 3; ++d) fv.sum[d] += sgn * s->t[d];
                    ++fv.cnt;
                }
            }
        }
        // Veto dual-family support on any component whose H and V tangents are collinear (P1-08).
        for (const auto& [id, fvs] : tangents) {
            if (nodes[id].support != 3 || !fvs[0].cnt || !fvs[1].cnt) continue;
            const double l0 = length(fvs[0].sum), l1 = length(fvs[1].sum);
            if (l0 > 0 && l1 > 0 && std::abs(dot(fvs[0].sum, fvs[1].sum)) / (l0 * l1) > kMaxCollinearCos) {
                nodes[id].support = 1;
            }
        }
    }
    Surface(const Volume& volume, const Fibres& hv, double threshold)
        : ct(volume), pitch(ct.grid.spacing[0]), floor(threshold), charts{Chart(ct, 0), Chart(ct, 1)} {
        for (double d : ct.grid.spacing) check(pitch > 0 && std::abs(d / pitch - 1) < 1e-6, "CT must be isotropic");
        check(floor > 0 && std::isfinite(floor), "Invalid CT threshold");
        for (auto& c : charts) build(c);
        for (Key i = 1; i < nodes.size(); ++i) nodes[i].patch = root(i);
        connect();
        fibres(hv);
    }
    bool supported(Key i) { return i && nodes[root(i)].support == 3 && !nodes[root(i)].collision; }
};
} // namespace ct_surfaces
