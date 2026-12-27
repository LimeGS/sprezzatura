#pragma once
// Included in track_3d after the single-surface checks. Nodes represent
// adjacent CT runs on one normal. An edge always moves BOTH surfaces.
namespace paired {
struct Run {
    int lo, hi;
    double center() const { return .5 * (lo + hi); }
    bool contains(double d) const { return d >= lo && d <= hi; }
};
struct Node {
    Index pixel;
    Run band[2];
    std::array<unsigned, 4> edge{}; // neighbor id + 1, left/right/up/down
    unsigned group = 0;
    unsigned reach = 0;
    static constexpr unsigned seed = 4;
    bool from_flanks() const { return (reach & 3) == 3; }
    bool can_leave(unsigned bit) const { return (reach & (seed | bit)) != 0; }
    double separation() const { return band[1].center() - band[0].center(); }
    int role() const { return band[0].contains(0) ? 1 : band[1].contains(0) ? 2 : 0; }
};

inline bool transition(const Node& a, const Node& b, const std::vector<Ray>& rays,
                       const Volume& ct, double pitch, double floor) {
    const Ray& u = rays[a.pixel];
    const Ray& v = rays[b.pixel];
    if (std::abs(a.separation() - b.separation()) > 2.5 || dot(u.n, v.n) < .94 * pitch * pitch) return false;
    for (int k : {0, 1}) {
        const auto p = u.point(a.band[k].center()), q = v.point(b.band[k].center());
        if (length(difference(p, q)) > 3 * pitch || !ct.material(p, q, floor)) return false;
    }
    return true;
}

using Votes = std::array<const Fibres::Sample*, 4>;
inline void attach(Votes& votes, int k, const Fibres& fibres, const Volume& ct,
                   Vec p, const Ray& ray, double pitch) {
    const auto [x, y, z] = fibres.key(p);
    // Use true 3D surface normal when available instead of XY-projected normal (P3).
    const double n3_len = length(ray.n3);
    const Vec unit_n = (n3_len > 1e-6) ? Vec{ray.n3[0] / n3_len, ray.n3[1] / n3_len, ray.n3[2] / n3_len}
                                       : Vec{ray.n[0] / pitch, ray.n[1] / pitch, 0.0};
    double best[] = {fibres.scale, fibres.scale};
    for (long a = x - 1; a <= x + 1; ++a)
        for (long b = y - 1; b <= y + 1; ++b)
            for (long c = z - 1; c <= z + 1; ++c) {
                const auto it = fibres.bins.find({a, b, c});
                if (it == fibres.bins.end()) continue;
                for (const auto& s : it->second) {
                    const double d = length(difference(p, s.p));
                    if (d > best[s.family] || std::abs(dot(s.t, unit_n)) > .5 ||
                        !ct.material(p, s.p, fibres.floor))
                        continue;
                    votes[2 * k + s.family] = &s;
                    best[s.family] = d;
                }
            }
}
inline unsigned continuation(const Votes& a, const Votes& b, const Volume& ct, double floor) {
    unsigned result = 0;
    for (int i = 0; i < 4; ++i) {
        if (!a[i] || !b[i] || a[i] == b[i] || a[i]->line != b[i]->line ||
            std::max(a[i]->vertex, b[i]->vertex) - std::min(a[i]->vertex, b[i]->vertex) != 1 ||
            !ct.material(a[i]->p, b[i]->p, floor) ||
            dot(a[i]->t, b[i]->t) < .8 || length(difference(a[i]->p, b[i]->p)) == 0)
            continue;
        result |= 1u << i;
    }
    return result;
}
struct Group {
    unsigned support = 0, roles = 0;
    Index first = std::numeric_limits<Index>::max(), last = 0;
    bool folded = false;
    std::array<Index, 2> role_votes{0, 0};
    bool supported() const { return !folded && support == 15; }
    // Robust role assignment (P1-4): accept pure single-role groups OR strong >=80% majority
    // with >=4 anchors (preventing 1 single noisy anchor from wiping out a clean group),
    // while still rejecting genuinely ambiguous/mixed groups (e.g. direct struct {15, 3, 0, 10}).
    unsigned dominant_role() const {
        if (roles == 1 || roles == 2) return roles;
        const Index total = role_votes[0] + role_votes[1];
        if (total >= 5) {
            if (role_votes[0] * 5 >= total * 4 && role_votes[1] <= 1) return 1;
            if (role_votes[1] * 5 >= total * 4 && role_votes[0] <= 1) return 2;
        }
        return 0;
    }
    bool assigned() const { return supported() && dominant_role() != 0 && first < last; }
};
struct Graph {
    std::vector<Node> nodes;
    std::vector<Group> groups{Group{}};
    std::vector<Index> start;
    Index links = 0;
    Graph(const std::vector<Ray>& rays, Index cols, const Volume& ct, const Fibres& fibres,
          double pitch, int extent = 64)
        : start(rays.size() + 1) {
        for (Index i = 0; i < rays.size(); ++i) {
            start[i] = nodes.size();
            const Ray& ray = rays[i];
            if (!ray.valid) continue;
            std::optional<Run> previous;
            int lo = 0;
            bool inside = false;
            for (int d = -extent; d <= extent; ++d) {
                const double value = ct(ray.point(d));
                if (!std::isfinite(value)) {
                    previous.reset();
                    inside = false;
                    continue;
                }
                if (value >= fibres.floor) {
                    if (!inside) lo = d;
                    inside = true;
                    continue;
                }
                if (!inside) continue;
                inside = false;
                const Run next{lo, d - 1};
                if (d - lo < 3 || lo == -extent || !std::isfinite(ct(ray.point(lo - 1)))) {
                    previous.reset();
                    continue;
                }
                if (previous && next.lo - previous->hi >= 3 && next.center() - previous->center() >= 6) {
                    check(nodes.size() < 4'000'000, "Crop the atlas for paired tracking");
                    nodes.push_back(Node{i, {*previous, next}});
                }
                previous = next;
            }
        }
        start.back() = nodes.size();
        std::vector<Votes> votes(nodes.size(), Votes{});
        for (Index u = 0; u < nodes.size(); ++u) {
            auto& a = nodes[u];
            const Index i = a.pixel;
            for (int k : {0, 1}) {
                const auto p = rays[i].point(a.band[k].center());
                if (ct(p) >= fibres.floor) attach(votes[u], k, fibres, ct, p, rays[i], pitch);
            }
            for (int dir : {0, 2}) {
                if (dir ? i < cols : !(i % cols)) continue;
                const Index j = i - (dir ? cols : 1);
                for (Index v = start[j]; v < start[j + 1]; ++v) {
                    auto& b = nodes[v];
                    if (!transition(a, b, rays, ct, pitch, fibres.floor)) continue;
                    auto mark = [](unsigned& id, Index other) {
                        id = id ? std::numeric_limits<unsigned>::max() : unsigned(other + 1);
                    };
                    mark(a.edge[dir], v);
                    mark(b.edge[dir + 1], u);
                }
            }
        }
        std::vector<unsigned> seen(rays.size());
        std::vector<Index> queue;
        for (Index root = 0; root < nodes.size(); ++root) {
            if (nodes[root].group) continue;
            const unsigned id = groups.size();
            groups.emplace_back();
            auto& g = groups.back();
            nodes[root].group = id;
            queue.assign(1, root);
            for (Index pos = 0; pos < queue.size(); ++pos) {
                const Index u = queue[pos];
                auto& a = nodes[u];
                const Index i = a.pixel;
                if (seen[i] == id) g.folded = true;
                seen[i] = id;
                if (a.role() && rays[i].anchors &&
                    ct.material(rays[i].p, rays[i].point(a.band[a.role() - 1].center()), fibres.floor)) {
                    a.reach = Node::seed;
                    g.roles |= a.role();
                    ++g.role_votes[a.role() - 1];
                    g.first = std::min(g.first, i % cols);
                    g.last = std::max(g.last, i % cols);
                }
                for (int dir = 0; dir < 4; ++dir) {
                    auto& e = a.edge[dir];
                    if (!e || e > nodes.size() || nodes[e - 1].edge[dir ^ 1] != u + 1) {
                        e = 0;
                        continue;
                    }
                    auto& b = nodes[e - 1];
                    if (u < e - 1) {
                        ++links;
                        g.support |= continuation(votes[u], votes[e - 1], ct, fibres.floor);
                    }
                    if (b.group) continue;
                    b.group = id;
                    queue.push_back(e - 1);
                }
            }
        }
        // Clear seed bits on minority outlier anchors that contradicted a strong majority role.
        for (auto& a : nodes) {
            const auto dom = groups[a.group].dominant_role();
            if (a.reach == Node::seed && dom && a.role() && a.role() != int(dom)) a.reach = 0;
        }
        for (unsigned bit : {1u, 2u})
            for (Index t = 0; t < cols; ++t) {
                const Index c = bit == 1 ? t : cols - 1 - t;
                queue.clear();
                for (Index i = c; i < rays.size(); i += cols) {
                    for (Index j = start[i]; j < start[i + 1]; ++j) {
                        auto& a = nodes[j];
                        if (!groups[a.group].assigned()) continue;
                        const auto edge = a.edge[bit - 1];
                        if (edge && nodes[edge - 1].can_leave(bit)) a.reach |= bit;
                        if (a.reach & bit) queue.push_back(j);
                    }
                }
                for (Index j = 0; j < queue.size(); ++j)
                    for (int dir : {2, 3}) {
                        const auto e = nodes[queue[j]].edge[dir];
                        if (!e || (nodes[e - 1].reach & bit)) continue;
                        nodes[e - 1].reach |= bit;
                        queue.push_back(e - 1);
                    }
            }
    }
};
struct Stats {
    Index supported = 0, assigned = 0, added = 0, links = 0;
};
inline Stats extend(Array& code, Array& offset, Array& risk, Array& prior, const Array& flags,
                    const Array& left, const Array& right, const std::vector<Ray>& rays,
                    const Volume& ct, const Fibres& fibres, const Volume& field,
                    const turn_cut::Axis& axis, double step, double phase, double limit) {
    const Index n = rays.size(), cols = code.shape[1];
    Graph graph(rays, cols, ct, fibres, axis.pitch);
    Stats stats;
    stats.links = graph.links;
    Array group{code.shape, std::vector<double>(n, 0)}, role = group, added = group;
    Array centers{{code.shape[0], cols, 2}, std::vector<double>(2 * n, NAN)};
    Array live = code;
    std::vector<double> winding(n, NAN);
    std::vector<Index> candidates;
    for (Index i = 0; i < n; ++i) {
        const Ray& ray = rays[i];
        const double reason = code.data[i];
        if (reason == 1) winding[i] = field(ray.point(offset.data[i])) / step;
        const Node* best = nullptr;
        bool assigned = false;
        for (Index j = graph.start[i]; j < graph.start[i + 1]; ++j) {
            const auto& a = graph.nodes[j];
            const auto& g = graph.groups[a.group];
            if (!g.supported() || a.band[0].lo > 0 || a.band[1].hi < 0) continue;
            const auto dom = g.dominant_role();
            const bool matches = g.assigned() && a.from_flanks() && i % cols >= g.first && i % cols <= g.last &&
                                 (!a.role() || (a.role() == int(dom) &&
                                                ct.material(ray.p, ray.point(a.band[a.role() - 1].center()), fibres.floor)));
            if (!best || (matches && !assigned) || (matches == assigned && a.separation() < best->separation())) {
                best = &a;
                assigned = matches;
            }
        }
        if (!best) continue;
        ++stats.supported;
        group.data[i] = best->group;
        for (int k : {0, 1}) centers.data[2 * i + k] = best->band[k].center();
        if (!assigned) continue;
        const auto slot = graph.groups[best->group].dominant_role();
        role.data[i] = slot;
        ++stats.assigned;
        if (reason != 2 && reason != 6 && reason != 7 && reason != 8) continue;
        const auto bits = static_cast<unsigned>(flags.data[i]);
        if (bits & (competing | diverged | alternative | between_bands)) continue;
        const auto& band = best->band[slot - 1];
        const double l = left.data[i], r = right.data[i];
        if (!best->role() && (!band.contains(l) || !band.contains(r) || std::abs(l - r) > 2)) continue;
        const double d = best->role() ? 0. : (l + r) / 2;
        const auto p = ray.point(d);
        if ((ct(ray.p) >= fibres.floor && d != 0) || !same_turn(field, ray, p, axis, step, phase) ||
            !ct.material(p, ray.point(band.center()), fibres.floor))
            continue;
        auto agrees = [&](double x) {
            return !std::isfinite(x) || (band.contains(x) && ct.material(p, ray.point(x), fibres.floor));
        };
        if (!agrees(l) || !agrees(r)) continue;
        offset.data[i] = d;
        winding[i] = field(p) / step;
        candidates.push_back(i);
    }
    for (Index i : candidates)
        if (compatible(i, live, offset, rays, winding, axis, phase, ct, fibres.floor, axis.pitch, limit))
            live.data[i] = 1;
    prune(live, rays, &code);
    for (Index i = 0; i < n; ++i) {
        if (code.data[i] == 1) {
            check(live.data[i] == 1, "Paired tracking lost an accepted sample");
        } else if (live.data[i] == 1) {
            added.data[i] = prior.data[i] = code.data[i];
            code.data[i] = 1;
            risk.data[i] = rays[i].anchors ? 0. : .75;
            ++stats.added;
        }
    }
    save_array("track_pair_group.npy", group, "<f8");
    save_array("track_pair_role.npy", role, "|u1");
    save_array("track_pair_centers.npy", centers, "<f4");
    save_array("track_pair_added.npy", added, "|u1");
    return stats;
}
} // namespace paired
