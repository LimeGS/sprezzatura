#include "ridge_cost.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace wf::flow {
namespace {

using Index = std::uint32_t;
constexpr Index none = std::numeric_limits<Index>::max();

bool less_pos3(const std::array<double, 3>& a, const std::array<double, 3>& b) {
    if (a[0] != b[0]) return a[0] < b[0];
    if (a[1] != b[1]) return a[1] < b[1];
    return a[2] < b[2];
}

// Flat open-addressed spatial hash of uniform cubic cells for cache-friendly 27-cell queries.
class FlatGrid {
    double inv_cell = 1.0;
    std::vector<std::uint64_t> keys;
    std::vector<std::uint32_t> counts;
    std::vector<std::uint32_t> offsets;
    std::vector<std::uint32_t> items;
    std::size_t mask = 0;

    static std::uint64_t key(std::int64_t x, std::int64_t y, std::int64_t z) {
        const auto part = [](std::int64_t v) { return std::uint64_t(v + (1 << 20)) & 0x1fffffULL; };
        return (part(x) << 42) | (part(y) << 21) | part(z);
    }

    static std::size_t mix(std::uint64_t k) {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        return std::size_t(k);
    }

    template <class T>
    std::array<std::int64_t, 3> at(const T* p) const {
        return {std::int64_t(std::floor(double(p[0]) * inv_cell)),
                std::int64_t(std::floor(double(p[1]) * inv_cell)),
                std::int64_t(std::floor(double(p[2]) * inv_cell))};
    }

    std::size_t find_slot(std::uint64_t k) const {
        if (mask == 0) return 0;
        std::size_t s = mix(k) & mask;
        while (counts[s] != 0 && keys[s] != k) s = (s + 1) & mask;
        return s;
    }

public:
    FlatGrid() = default;

    template <class CoordFn>
    void build(std::size_t n, double cell, CoordFn&& coord_at) {
        inv_cell = cell > 0.0 ? 1.0 / cell : 1.0;
        struct Entry {
            std::uint64_t k;
            std::uint32_t id;
        };
        std::vector<Entry> entries;
        entries.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            std::array<double, 3> p{};
            if (!coord_at(i, p)) continue;
            const auto c = at(p.data());
            entries.push_back({key(c[0], c[1], c[2]), static_cast<std::uint32_t>(i)});
        }
        items.resize(entries.size());
        if (entries.empty()) {
            mask = 0;
            keys.clear();
            counts.clear();
            offsets.clear();
            return;
        }
        std::size_t cap = 64;
        while (cap < entries.size() * 2 + 16) cap <<= 1;
        mask = cap - 1;
        keys.assign(cap, 0);
        counts.assign(cap, 0);
        offsets.assign(cap, 0);
        for (const auto& e : entries) {
            std::size_t s = mix(e.k) & mask;
            while (counts[s] != 0 && keys[s] != e.k) s = (s + 1) & mask;
            if (counts[s] == 0) keys[s] = e.k;
            ++counts[s];
        }
        std::uint32_t total = 0;
        for (std::size_t s = 0; s < cap; ++s) {
            offsets[s] = total;
            total += counts[s];
        }
        std::vector<std::uint32_t> cursor = offsets;
        for (const auto& e : entries) {
            const std::size_t s = find_slot(e.k);
            items[cursor[s]++] = e.id;
        }
    }

    template <class T, class Visit>
    void near(const T* p, Visit&& visit) const {
        if (mask == 0) return;
        const auto c = at(p);
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dz = -1; dz <= 1; ++dz) {
                    const std::uint64_t k = key(c[0] + dx, c[1] + dy, c[2] + dz);
                    const std::size_t s = find_slot(k);
                    const std::uint32_t cnt = counts[s];
                    if (cnt == 0) continue;
                    const std::uint32_t off = offsets[s];
                    for (std::uint32_t idx = 0; idx < cnt; ++idx) visit(items[off + idx]);
                }
    }
};

// Uniform cells of one reach. A query visits the 27 cells around a point.
class NodeGrid {
    FlatGrid grid;

public:
    NodeGrid(std::span<const RidgeNode> nodes, const std::vector<char>& kept, double size) {
        grid.build(nodes.size(), size, [&](std::size_t i, std::array<double, 3>& p) {
            if (!kept[i]) return false;
            p = {double(nodes[i].position[0]), double(nodes[i].position[1]), double(nodes[i].position[2])};
            return true;
        });
    }

    template <class Visit>
    void near(const float* p, Visit&& visit) const {
        grid.near(p, [&](std::uint32_t j) { visit(static_cast<Index>(j)); });
    }
};

double dot(const double* a, const float* b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
double dot(const float* a, const float* b) {
    return double(a[0])*b[0] + double(a[1])*b[1] + double(a[2])*b[2];
}

int cmp_pos(const float* a, const float* b) {
    if (a[0] != b[0]) return a[0] < b[0] ? -1 : 1;
    if (a[1] != b[1]) return a[1] < b[1] ? -1 : 1;
    if (a[2] != b[2]) return a[2] < b[2] ? -1 : 1;
    return 0;
}

// Joins chain ends across gaps. Each end has a position, an outward direction
// from the last `bridge_tail` samples of arc and the normal of its node. Both
// ends must admit the bridge. A greedy matching takes the cheapest bridges first
// and writes the bridge confidence into `node_trust`.
std::vector<std::vector<Index>> bridge(std::span<const RidgeNode> nodes, std::vector<std::vector<Index>> chains,
                                       const RidgeOptions& o, std::vector<float>& node_trust) {
    struct End {
        double p[3]{};
        double t[3]{};
        const float* n = nullptr;
    };
    const std::size_t count = chains.size();
    std::vector<End> ends(2 * count);
    for (std::size_t c = 0; c < count; ++c) {
        for (int e = 0; e < 2; ++e) {
            const auto& chain = chains[c];
            const std::size_t m = chain.size();
            const auto at = [&](std::size_t k) { return nodes[chain[e ? m - 1 - k : k]].position; };
            End& end = ends[2 * c + std::size_t(e)];
            for (int k = 0; k < 3; ++k) end.p[k] = at(0)[k];
            end.n = nodes[chain[e ? m - 1 : 0]].normal;
            std::size_t k = 1;
            for (double arc = 0.0; k + 1 < m; ++k) {
                double step = 0.0;
                for (int d = 0; d < 3; ++d) {
                    const double delta = double(at(k)[d]) - double(at(k - 1)[d]);
                    step += delta * delta;
                }
                arc += std::sqrt(step);
                if (arc >= o.bridge_tail) break;
            }
            double size = 0.0;
            for (int d = 0; d < 3; ++d) {
                end.t[d] = end.p[d] - double(at(k)[d]);
                size += end.t[d] * end.t[d];
            }
            size = std::sqrt(size);
            for (int d = 0; d < 3; ++d) end.t[d] = size > 0.0 ? end.t[d] / size : 0.0;
        }
    }
    FlatGrid end_grid;
    end_grid.build(ends.size(), o.bridge_reach, [&](std::size_t idx, std::array<double, 3>& p) {
        p = {ends[idx].p[0], ends[idx].p[1], ends[idx].p[2]};
        return true;
    });
    const double turn = std::cos(o.bridge_turn_degrees * std::numbers::pi / 180.0);
    const double tilt = std::cos(o.bridge_normal_degrees * std::numbers::pi / 180.0);
    const double kink = std::cos(o.bridge_kink_degrees * std::numbers::pi / 180.0);
    // One side of a bridge: the gap seen from end a towards q in the bisector sheet frame.
    const auto side = [&](const End& a, const double* q, const double* sheet_n, double& share) {
        double d[3]{};
        double square = 0.0;
        for (int k = 0; k < 3; ++k) {
            d[k] = q[k] - a.p[k];
            square += d[k] * d[k];
        }
        const double gap = std::sqrt(square);
        double along = 0.0, off = 0.0;
        for (int k = 0; k < 3; ++k) {
            along += d[k] * a.t[k];
            off += d[k] * sheet_n[k];
        }
        if (along <= 0.0 || (gap > 1.5 && along < kink * gap)) return false;
        const double bx = a.t[1] * double(a.n[2]) - a.t[2] * double(a.n[1]);
        const double by = a.t[2] * double(a.n[0]) - a.t[0] * double(a.n[2]);
        const double bz = a.t[0] * double(a.n[1]) - a.t[1] * double(a.n[0]);
        const double b_sz = std::hypot(bx, by, bz);
        const double lateral = b_sz > 1e-6
            ? std::abs(d[0] * bx + d[1] * by + d[2] * bz) / b_sz
            : std::sqrt(std::max(0.0, square - along * along - off * off));
        const double off_limit = o.bridge_off_plane * gap + o.bridge_slack;
        const double lateral_limit = o.bridge_lateral * gap + o.bridge_slack;
        if (std::abs(off) > off_limit || lateral > lateral_limit) return false;
        const double off_share = off_limit > 0.0 ? 1.0 - std::abs(off) / off_limit : 1.0;
        const double lat_share = lateral_limit > 0.0 ? 1.0 - lateral / lateral_limit : 1.0;
        const double kink_share = (gap > 1.5 && kink < 1.0) ? (along / gap - kink) / (1.0 - kink) : 1.0;
        share = std::min({off_share, lat_share, kink_share});
        return true;
    };
    struct Link {
        double cost = 0.0;
        std::size_t a = 0;
        std::size_t b = 0;
        float trust = 1.0f;
    };
    std::vector<Link> links;
    for (std::size_t a = 0; a < ends.size(); ++a) {
        end_grid.near(ends[a].p, [&](std::uint32_t bid) {
            const std::size_t b = std::size_t(bid);
            if (b <= a || b / 2 == a / 2) return;
            const End &x = ends[a], &y = ends[b];
            double square = 0.0, facing = 0.0, normals = 0.0;
            for (int k = 0; k < 3; ++k) {
                const double diff = y.p[k] - x.p[k];
                square += diff * diff;
                facing -= x.t[k] * y.t[k];
                normals += double(x.n[k]) * double(y.n[k]);
            }
            if (square > o.bridge_reach * o.bridge_reach || facing < turn || std::abs(normals) < tilt) return;
            const double gap = std::sqrt(square);
            const double inv_gap = 1.0 / std::max(gap, 1e-12);
            double cu_x = 0.0, cu_y = 0.0;
            for (int k = 0; k < 3; ++k) {
                const double uk = (y.p[k] - x.p[k]) * inv_gap;
                cu_x += x.t[k] * uk;
                cu_y -= y.t[k] * uk;
            }
            const double arc_match = 2.0 * cu_x * cu_y - facing;
            if (gap > 1.5 && arc_match < turn) return;
            const double n_sign = normals >= 0.0 ? 1.0 : -1.0;
            double n_mid[3]{
                double(x.n[0]) + n_sign * double(y.n[0]),
                double(x.n[1]) + n_sign * double(y.n[1]),
                double(x.n[2]) + n_sign * double(y.n[2]),
            };
            const double n_mid_sz = std::hypot(n_mid[0], n_mid[1], n_mid[2]);
            if (n_mid_sz > 1e-9) {
                for (double& v : n_mid) v /= n_mid_sz;
            } else {
                for (int k = 0; k < 3; ++k) n_mid[k] = double(x.n[k]);
            }
            double sa = 0.0, sb = 0.0;
            if (!side(x, y.p, n_mid, sa) || !side(y, x.p, n_mid, sb)) return;
            const double share = std::min({
                sa,
                sb,
                turn < 1.0 ? (facing - turn) / (1.0 - turn) : 1.0,
                (gap > 1.5 && turn < 1.0) ? (arc_match - turn) / (1.0 - turn) : 1.0,
            });
            const double normal_share = tilt < 1.0 ? (std::abs(normals) - tilt) / (1.0 - tilt) : 1.0;
            const float link_trust =
                float(std::clamp(std::min({share, normal_share, 1.0 - 0.5 * gap / o.bridge_reach}), 0.0, 1.0));
            links.push_back({gap * (2.0 - share), a, b, link_trust});
        });
    }
    std::sort(links.begin(), links.end(), [&](const Link& x, const Link& y) {
        if (x.cost != y.cost) return x.cost < y.cost;
        const auto canon = [&](std::size_t i, std::size_t j) {
            std::array<double, 3> pa{ends[i].p[0], ends[i].p[1], ends[i].p[2]};
            std::array<double, 3> pb{ends[j].p[0], ends[j].p[1], ends[j].p[2]};
            if (less_pos3(pb, pa)) std::swap(pa, pb);
            return std::pair<std::array<double, 3>, std::array<double, 3>>{pa, pb};
        };
        const auto cx = canon(x.a, x.b);
        const auto cy = canon(y.a, y.b);
        if (cx.first != cy.first) return less_pos3(cx.first, cy.first);
        if (cx.second != cy.second) return less_pos3(cx.second, cy.second);
        return x.a != y.a ? x.a < y.a : x.b < y.b;
    });
    // Union-find over chains rejects a bridge that would close a loop.
    std::vector<std::size_t> root(count);
    for (std::size_t c = 0; c < count; ++c) root[c] = c;
    const auto find = [&](std::size_t c) {
        while (root[c] != c) c = root[c] = root[root[c]];
        return c;
    };
    std::vector<std::size_t> joined(2 * count, std::numeric_limits<std::size_t>::max());
    for (const auto& l : links) {
        if (joined[l.a] != std::numeric_limits<std::size_t>::max() ||
            joined[l.b] != std::numeric_limits<std::size_t>::max())
            continue;
        const auto ra = find(l.a / 2), rb = find(l.b / 2);
        if (ra == rb) continue;
        root[ra] = rb;
        joined[l.a] = l.b;
        joined[l.b] = l.a;
        const auto& ca = chains[l.a / 2];
        const Index na = (l.a % 2) ? ca.back() : ca.front();
        const auto& cb = chains[l.b / 2];
        const Index nb = (l.b % 2) ? cb.back() : cb.front();
        node_trust[na] = std::min(node_trust[na], l.trust);
        node_trust[nb] = std::min(node_trust[nb], l.trust);
    }
    std::vector<char> used(count, 0);
    std::vector<std::vector<Index>> out;
    for (std::size_t c = 0; c < count; ++c) {
        if (used[c]) continue;
        // Walk to one free end of this group, then collect it from there.
        std::size_t chain = c, entry = 0; // entry: the end at which the walk enters `chain`
        for (std::size_t steps = 0; steps < count; ++steps) {
            const auto other = joined[2 * chain + entry];
            if (other == std::numeric_limits<std::size_t>::max()) break;
            chain = other / 2;
            entry = 1 - other % 2;
        }
        std::vector<Index> merged;
        for (;;) {
            used[chain] = 1;
            const auto& part = chains[chain];
            if (entry == 0) merged.insert(merged.end(), part.begin(), part.end());
            else merged.insert(merged.end(), part.rbegin(), part.rend());
            const auto other = joined[2 * chain + (1 - entry)];
            if (other == std::numeric_limits<std::size_t>::max()) break;
            chain = other / 2;
            entry = other % 2;
        }
        out.push_back(std::move(merged));
    }
    return out;
}

// Longest chains first. A co-directional intra-sheet duplicate node within `radius`
// (and `min(1.0, 0.55 * radius)` along the sheet normal) of a kept longer chain is removed,
// excluding collinear forward continuations beyond chain tips and isolated 1-node blips.
std::vector<std::vector<Index>> dedup(std::span<const RidgeNode> nodes, std::vector<std::vector<Index>> chains,
                                      const RidgeOptions& o) {
    const double radius = o.dedup;
    const double cos_turn = std::cos(o.turn_degrees * std::numbers::pi / 180.0);
    const double max_norm_off = std::min(1.0, 0.55 * radius);
    std::vector<double> length(chains.size(), 0.0);
    std::size_t total_nodes = 0;
    for (std::size_t c = 0; c < chains.size(); ++c) {
        total_nodes += chains[c].size();
        for (std::size_t k = 1; k < chains[c].size(); ++k) {
            double square = 0.0;
            for (int d = 0; d < 3; ++d) {
                const double v = double(nodes[chains[c][k]].position[d]) - double(nodes[chains[c][k - 1]].position[d]);
                square += v * v;
            }
            length[c] += std::sqrt(square);
        }
    }
    std::vector<std::size_t> order(chains.size());
    for (std::size_t c = 0; c < order.size(); ++c) order[c] = c;
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        if (length[a] != length[b]) return length[a] > length[b];
        const auto ends_pos = [&](std::size_t c) {
            const float* p0 = nodes[chains[c].front()].position;
            const float* p1 = nodes[chains[c].back()].position;
            return cmp_pos(p0, p1) <= 0 ? std::pair<const float*, const float*>{p0, p1}
                                        : std::pair<const float*, const float*>{p1, p0};
        };
        const auto ea = ends_pos(a);
        const auto eb = ends_pos(b);
        if (const int c0 = cmp_pos(ea.first, eb.first); c0 != 0) return c0 < 0;
        if (const int c1 = cmp_pos(ea.second, eb.second); c1 != 0) return c1 < 0;
        return a < b;
    });
    const double inv_cell = 1.0 / radius;
    const auto cell_key = [](std::int64_t x, std::int64_t y, std::int64_t z) {
        const auto part = [](std::int64_t v) { return std::uint64_t(v + (1 << 20)) & 0x1fffffULL; };
        return (part(x) << 42) | (part(y) << 21) | part(z);
    };
    const auto mix = [](std::uint64_t k) {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        return std::size_t(k);
    };
    std::size_t cap = 64;
    while (cap < total_nodes * 2 + 16) cap <<= 1;
    const std::size_t mask = cap - 1;
    std::vector<std::uint64_t> hash_keys(cap, 0);
    std::vector<std::int32_t> head(cap, -1);
    struct KeptEntry {
        Index node_idx = 0;
        bool is_end = false;
        std::array<double, 3> out_t{};
    };
    std::vector<KeptEntry> entries;
    entries.reserve(total_nodes);
    std::vector<std::int32_t> next(total_nodes, -1);
    const auto insert_entry = [&](const KeptEntry& entry) {
        const float* p = nodes[entry.node_idx].position;
        const std::uint64_t k = cell_key(std::int64_t(std::floor(double(p[0]) * inv_cell)),
                                         std::int64_t(std::floor(double(p[1]) * inv_cell)),
                                         std::int64_t(std::floor(double(p[2]) * inv_cell)));
        std::size_t s = mix(k) & mask;
        while (head[s] != -1 && hash_keys[s] != k) s = (s + 1) & mask;
        hash_keys[s] = k;
        entries.push_back(entry);
        const std::int32_t id = static_cast<std::int32_t>(entries.size() - 1);
        next[std::size_t(id)] = head[s];
        head[s] = id;
    };
    const auto near = [&](Index i) {
        const float* p = nodes[i].position;
        const std::int64_t cx = std::int64_t(std::floor(double(p[0]) * inv_cell));
        const std::int64_t cy = std::int64_t(std::floor(double(p[1]) * inv_cell));
        const std::int64_t cz = std::int64_t(std::floor(double(p[2]) * inv_cell));
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dz = -1; dz <= 1; ++dz) {
                    const std::uint64_t k = cell_key(cx + dx, cy + dy, cz + dz);
                    std::size_t s = mix(k) & mask;
                    while (head[s] != -1 && hash_keys[s] != k) s = (s + 1) & mask;
                    for (std::int32_t id = head[s]; id != -1; id = next[std::size_t(id)]) {
                        const KeptEntry& e = entries[std::size_t(id)];
                        const Index j = e.node_idx;
                        double d[3]{};
                        double square = 0.0;
                        for (int dim = 0; dim < 3; ++dim) {
                            d[dim] = double(p[dim]) - double(nodes[j].position[dim]);
                            square += d[dim] * d[dim];
                        }
                        if (square > radius * radius) continue;
                        if (std::abs(dot(nodes[i].direction, nodes[j].direction)) < cos_turn) continue;
                        if (std::abs(dot(d, nodes[j].normal)) > max_norm_off ||
                            std::abs(dot(d, nodes[i].normal)) > max_norm_off)
                            continue;
                        if (e.is_end &&
                            (d[0] * e.out_t[0] + d[1] * e.out_t[1] + d[2] * e.out_t[2]) > 0.5)
                            continue;
                        return true;
                    }
                }
        return false;
    };
    std::vector<std::vector<Index>> out;
    for (const auto c : order) {
        const auto& chain = chains[c];
        const std::size_t m = chain.size();
        std::vector<char> hit(m, 0);
        for (std::size_t k = 0; k < m; ++k)
            if (near(chain[k])) hit[k] = 1;
        for (std::size_t k = 1; k + 1 < m; ++k)
            if (hit[k] && !hit[k - 1] && !hit[k + 1]) hit[k] = 0;
        std::vector<Index> piece;
        std::vector<std::vector<Index>> pieces;
        for (std::size_t k = 0; k < m; ++k) {
            if (hit[k]) {
                if (piece.size() >= 2) pieces.push_back(std::move(piece));
                piece.clear();
            } else {
                piece.push_back(chain[k]);
            }
        }
        if (piece.size() >= 2) pieces.push_back(std::move(piece));
        for (auto& kept : pieces) {
            const std::size_t km = kept.size();
            const auto unit_out = [&](Index a, Index b) {
                std::array<double, 3> t{};
                double sz = 0.0;
                for (int d = 0; d < 3; ++d) {
                    t[std::size_t(d)] = double(nodes[a].position[d]) - double(nodes[b].position[d]);
                    sz += t[std::size_t(d)] * t[std::size_t(d)];
                }
                sz = std::sqrt(sz);
                if (sz > 0.0)
                    for (double& v : t) v /= sz;
                return t;
            };
            for (std::size_t k = 0; k < km; ++k) {
                KeptEntry entry;
                entry.node_idx = kept[k];
                if (k == 0) {
                    entry.is_end = true;
                    entry.out_t = unit_out(kept[0], kept[1]);
                } else if (k + 1 == km) {
                    entry.is_end = true;
                    entry.out_t = unit_out(kept[km - 1], kept[km - 2]);
                }
                insert_entry(entry);
            }
            out.push_back(std::move(kept));
        }
    }
    return out;
}

struct RidgeEdge {
    double cost = 0.0;
    Index i = 0;
    Index j = 0;
    int si = 0;
    int sj = 0;
    float share = 0.0f;

    Index port_i() const { return 2 * i + Index(si); }
    Index port_j() const { return 2 * j + Index(sj); }
};

// A port is one side of one node. Signs of local tangents are arbitrary, so
// the two sides do not determine a consistent bipartition across a component.
// Union by rank bounds the recursion depth. flip stores parity to the parent.
struct PortSet {
    Index parent = none;
    unsigned char rank = 0;
    bool flip = false;
};

Index root(std::vector<PortSet>& sets, Index x) {
    auto& s = sets[x];
    if (s.parent == none) return x;
    const auto p = s.parent;
    s.parent = root(sets, p);
    s.flip ^= sets[p].flip;
    return s.parent;
}

std::vector<bool> auction(std::span<const RidgeNode> nodes, const std::vector<RidgeEdge>& edges, double reach) {
    if (nodes.size() > none / 2 || edges.size() >= none || !(reach <= 1e9))
        throw std::invalid_argument("ridge assignment exceeds supported size");
    constexpr double epsilon = .01; // samples
    const double reward = 2 * reach;
    const auto ports = nodes.size() * 2;
    struct Offer {
        Index bidder = none, item = none, next = none;
    };
    struct Market {
        Index first = none, winning_edge = none;
        double price = 0.;
    };
    std::vector<Offer> offers(edges.size());
    std::vector<Market> market(ports);
    {
        std::vector<PortSet> sets(ports);
        // Process cheapest edges first. A cycle with odd parity has no valid
        // colouring. Its last edge joins ports of the same colour and drops out.
        for (const auto& e : edges) {
            if (e.cost >= reward) break;
            const Index a = e.port_i(), b = e.port_j();
            Index x = root(sets, a), y = root(sets, b);
            if (x == y) continue;
            if (sets[x].rank < sets[y].rank ||
                (sets[x].rank == sets[y].rank && cmp_pos(nodes[e.i].position, nodes[e.j].position) > 0))
                std::swap(x, y);
            if (sets[x].rank == sets[y].rank) ++sets[x].rank;
            sets[y].parent = x;
            sets[y].flip = sets[a].flip == sets[b].flip;
        }
        // Prepend to each sparse adjacency list in reverse cost order. The
        // same stable geometric tie break applies to both bidding and linking.
        for (Index k = Index(edges.size()); k > 0;) {
            --k;
            const auto& e = edges[k];
            if (e.cost >= reward) continue;
            Index a = e.port_i(), b = e.port_j();
            root(sets, a);
            root(sets, b);
            if (sets[a].flip == sets[b].flip) continue;
            if (sets[a].flip) std::swap(a, b);
            offers[k] = {a, b, market[a].first};
            market[a].first = k;
        }
    }
    // Sparse auction with a private unmatched alternative of value zero.
    // Each bid raises the price by at least epsilon. A displaced bidder tries
    // all its alternatives again, allowing changes across an entire component.
    for (Index first = 0; first < edges.size(); ++first) {
        Index bidder = offers[first].bidder;
        if (bidder == none || market[bidder].first != first) continue;
        while (bidder != none) {
            Index best = none;
            double gain = 0., second = 0.;
            for (Index k = market[bidder].first; k != none; k = offers[k].next) {
                const double value = reward - edges[k].cost - market[offers[k].item].price;
                if (value > gain) {
                    second = gain;
                    gain = value;
                    best = k;
                } else {
                    second = std::max(second, value);
                }
            }
            if (best == none) break;
            auto& item = market[offers[best].item];
            item.price += gain - second + epsilon;
            bidder = item.winning_edge == none ? none : offers[item.winning_edge].bidder;
            item.winning_edge = best;
        }
    }
    std::vector<bool> selected(edges.size());
    for (const auto& port : market)
        if (port.winning_edge != none) selected[port.winning_edge] = true;
    return selected;
}

std::vector<std::vector<Index>> ridge_chains_impl(std::span<const RidgeNode> nodes, const RidgeOptions& o,
                                                  std::vector<std::vector<float>>* trust,
                                                  const RidgePenalty* penalty, bool global = false) {
    if (nodes.size() >= none) throw std::invalid_argument("too many ridge nodes");
    if (!(o.thin >= 0 && o.reach > 0 && o.thin < o.reach && o.lateral >= 0 && o.off_plane >= 0 &&
          o.slack >= 0 && o.turn_degrees > 0 && o.turn_degrees < 90 && o.normal_degrees > 0 &&
          o.normal_degrees < 90 && o.thin_lateral >= 0 && o.dedup >= 0 && o.bridge_reach >= 0 &&
          (o.bridge_reach == 0 ||
           (o.bridge_turn_degrees > 0 && o.bridge_turn_degrees < 90 && o.bridge_lateral >= 0 &&
            o.bridge_off_plane >= 0 && o.bridge_slack >= 0 && o.bridge_tail > 0 &&
            o.bridge_normal_degrees > 0 && o.bridge_normal_degrees < 90 && o.bridge_kink_degrees > 0 &&
            o.bridge_kink_degrees <= 90))))
        throw std::invalid_argument("invalid ridge options");
    for (const auto& node : nodes)
        for (int d = 0; d < 3; ++d)
            if (!std::isfinite(node.position[d]) || std::abs(node.position[d]) > 1e9f ||
                !std::isfinite(node.direction[d]) || !std::isfinite(node.normal[d]) ||
                !std::isfinite(node.strength))
                throw std::invalid_argument("invalid ridge node");
    const auto better_node = [&](Index a, Index b) {
        if (nodes[a].strength != nodes[b].strength) return nodes[a].strength > nodes[b].strength;
        const int c = cmp_pos(nodes[a].position, nodes[b].position);
        return c != 0 ? c < 0 : a < b;
    };
    const Index count = Index(nodes.size());
    std::vector<char> kept(count, 1);
    {
        // Thin: one node per stretch of fibre keeps the order along it stable.
        const NodeGrid all(nodes, kept, o.reach);
        std::vector<char> next(count, 1);
        for (Index i = 0; i < count; ++i)
            all.near(nodes[i].position, [&](Index j) {
                if (j == i) return;
                double d[3]{};
                for (int k = 0; k < 3; ++k) d[k] = double(nodes[j].position[k]) - double(nodes[i].position[k]);
                if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > o.thin * o.thin) return;
                if (better_node(j, i)) next[i] = 0;
            });
        kept.swap(next);
    }
    if (o.thin_lateral > 0) {
        // Lateral thinning keeps the strongest of parallel nodes across one fibre.
        const NodeGrid all(nodes, kept, std::max(o.reach, o.thin_lateral));
        const double parallel = std::cos(o.turn_degrees * std::numbers::pi / 180.0);
        std::vector<char> next = kept;
        for (Index i = 0; i < count; ++i) {
            if (!kept[i]) continue;
            all.near(nodes[i].position, [&](Index j) {
                if (j == i || !next[i]) return;
                if (!better_node(j, i)) return;
                double d[3]{};
                for (int k = 0; k < 3; ++k) d[k] = double(nodes[j].position[k]) - double(nodes[i].position[k]);
                const double along = dot(d, nodes[i].direction);
                if (std::abs(along) > .5) return;
                const double lateral = std::sqrt(std::max(0.0, d[0] * d[0] + d[1] * d[1] + d[2] * d[2] - along * along));
                if (lateral > o.thin_lateral || std::abs(dot(nodes[i].direction, nodes[j].direction)) < parallel) return;
                next[i] = 0;
            });
        }
        kept.swap(next);
    }
    const NodeGrid grid(nodes, kept, o.reach);
    const double turn = std::cos(o.turn_degrees * std::numbers::pi / 180.0);
    const double tilt = std::cos(o.normal_degrees * std::numbers::pi / 180.0);
    // Whether node a admits a link to b: the side of a and the remaining share of the limits.
    const auto admit = [&](const RidgeNode& a, const RidgeNode& b, int& side, float& share) {
        double d[3]{};
        for (int k = 0; k < 3; ++k) d[k] = double(b.position[k]) - double(a.position[k]);
        const double square = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if (square > o.reach * o.reach) return false;
        const double along = dot(d, a.direction), off = dot(d, a.normal), advance = std::abs(along);
        const double lateral = std::sqrt(std::max(0.0, square - along * along - off * off));
        if (advance < .3 || std::abs(off) > o.off_plane * advance + o.slack ||
            lateral > o.lateral * advance + o.slack ||
            std::abs(dot(a.direction, b.direction)) < turn || std::abs(dot(a.normal, b.normal)) < tilt)
            return false;
        side = along > 0;
        const double left = std::min({1.0 - std::abs(off) / (o.off_plane * advance + o.slack),
                                      1.0 - lateral / (o.lateral * advance + o.slack),
                                      (std::abs(dot(a.direction, b.direction)) - turn) / (1.0 - turn),
                                      (std::abs(dot(a.normal, b.normal)) - tilt) / (1.0 - tilt)});
        share = float(std::clamp(left, 0.0, 1.0));
        return true;
    };
    std::vector<Index> partner(2 * std::size_t(count), none);
    std::vector<float> node_trust(count, 1.0f);
    if (o.greedy) {
        // Every link that both nodes admit, cheapest first.
        std::vector<RidgeEdge> edges;
        for (Index i = 0; i < count; ++i) {
            if (!kept[i]) continue;
            grid.near(nodes[i].position, [&](Index j) {
                if (j <= i) return;
                int si = 0, sj = 0;
                float a = 0.0f, b = 0.0f;
                if (!admit(nodes[i], nodes[j], si, a) || !admit(nodes[j], nodes[i], sj, b)) return;
                double square = 0.0;
                for (int k = 0; k < 3; ++k) {
                    const double d = double(nodes[j].position[k]) - double(nodes[i].position[k]);
                    square += d * d;
                }
                const float share = std::min(a, b);
                double cost = std::sqrt(square) * (2.0 - double(share));
                if (penalty) {
                    const double extra = (*penalty)(i, j);
                    if (!std::isfinite(extra) || extra < 0) throw std::invalid_argument("invalid ridge penalty");
                    cost += extra;
                }
                edges.push_back({cost, i, j, si, sj, share});
            });
        }
        std::sort(edges.begin(), edges.end(), [&](const RidgeEdge& x, const RidgeEdge& y) {
            if (x.cost != y.cost) return x.cost < y.cost;
            const auto ordered_pair = [&](Index i, Index j) {
                const int c = cmp_pos(nodes[i].position, nodes[j].position);
                return c <= 0 ? std::pair<const float*, const float*>{nodes[i].position, nodes[j].position}
                              : std::pair<const float*, const float*>{nodes[j].position, nodes[i].position};
            };
            const auto px = ordered_pair(x.i, x.j);
            const auto py = ordered_pair(y.i, y.j);
            if (const int c0 = cmp_pos(px.first, py.first); c0 != 0) return c0 < 0;
            if (const int c1 = cmp_pos(px.second, py.second); c1 != 0) return c1 < 0;
            return x.i != y.i ? x.i < y.i : x.j < y.j;
        });
        const auto selected = global ? auction(nodes, edges, o.reach) : std::vector<bool>{};
        for (std::size_t k = 0; k < edges.size(); ++k) {
            if (global && !selected[k]) continue;
            const auto& e = edges[k];
            auto& a = partner[2 * std::size_t(e.i) + std::size_t(e.si)];
            auto& b = partner[2 * std::size_t(e.j) + std::size_t(e.sj)];
            if (a != none || b != none) continue;
            a = e.j;
            b = e.i;
            node_trust[e.i] = std::min(node_trust[e.i], e.share);
            node_trust[e.j] = std::min(node_trust[e.j], e.share);
        }
    } else {
        // pick[2*i+side]: the nearest admissible node behind (0) or ahead (1) of node i.
        std::vector<Index> pick(2 * std::size_t(count), none);
        std::vector<float> margin(2 * std::size_t(count), 0.0f);
        for (Index i = 0; i < count; ++i) {
            if (!kept[i]) continue;
            const auto& a = nodes[i];
            double best[2]{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
            grid.near(a.position, [&](Index j) {
                if (j == i) return;
                int side = 0;
                float share = 0.0f;
                if (!admit(a, nodes[j], side, share)) return;
                double square = 0.0;
                for (int k = 0; k < 3; ++k) {
                    const double d = double(nodes[j].position[k]) - double(a.position[k]);
                    square += d * d;
                }
                auto& chosen = pick[2 * std::size_t(i) + std::size_t(side)];
                bool closer = square < best[side];
                if (!closer && square == best[side] && chosen != none) {
                    const int c = cmp_pos(nodes[j].position, nodes[chosen].position);
                    closer = c != 0 ? c < 0 : j < chosen;
                }
                if (closer) {
                    best[side] = square;
                    chosen = j;
                    margin[2 * std::size_t(i) + std::size_t(side)] = share;
                }
            });
        }
        // A link needs both picks.
        for (Index i = 0; i < count; ++i)
            for (int side = 0; side < 2; ++side) {
                const auto j = pick[2 * std::size_t(i) + std::size_t(side)];
                if (j == none) continue;
                for (int back = 0; back < 2; ++back)
                    if (pick[2 * std::size_t(j) + std::size_t(back)] == i) {
                        partner[2 * std::size_t(i) + std::size_t(side)] = j;
                        node_trust[i] = std::min({node_trust[i], margin[2 * std::size_t(i) + std::size_t(side)],
                                                  margin[2 * std::size_t(j) + std::size_t(back)]});
                        break;
                    }
            }
    }
    std::vector<char> seen(count, 0);
    std::vector<std::vector<Index>> out;
    const auto walk = [&](Index start) {
        std::vector<Index> chain{start};
        seen[start] = 1;
        for (Index previous = none, current = start;;) {
            const auto first = partner[2 * std::size_t(current)], second = partner[2 * std::size_t(current) + 1];
            const auto next = first != none && first != previous ? first : second != previous ? second : none;
            if (next == none || seen[next]) break;
            chain.push_back(next);
            seen[next] = 1;
            previous = current;
            current = next;
        }
        if (chain.size() >= 2) out.push_back(std::move(chain));
    };
    for (Index start = 0; start < count; ++start) {
        const auto a = partner[2 * std::size_t(start)], b = partner[2 * std::size_t(start) + 1];
        if (seen[start] || (a == none) == (b == none)) continue; // chain ends have one link
        walk(start);
    }
    if (o.greedy) {
        // A closed loop has no end. Open it at its smallest 3D node position and step toward the smaller neighbour.
        for (Index start = 0; start < count; ++start) {
            if (seen[start] || partner[2 * std::size_t(start)] == none) continue;
            std::vector<Index> cycle;
            Index prev = none, cur = start;
            while (cur != none && !seen[cur]) {
                seen[cur] = 1;
                cycle.push_back(cur);
                const auto first = partner[2 * std::size_t(cur)];
                const auto second = partner[2 * std::size_t(cur) + 1];
                const auto next = first != none && first != prev ? first : second != prev ? second : none;
                prev = cur;
                cur = next;
            }
            for (const Index u : cycle) seen[u] = 0;
            Index best = cycle[0];
            for (const Index u : cycle)
                if (cmp_pos(nodes[u].position, nodes[best].position) < 0) best = u;
            const Index first = partner[2 * std::size_t(best)];
            const Index second = partner[2 * std::size_t(best) + 1];
            seen[best] = 1;
            std::vector<Index> chain{best};
            Index step = first;
            if (second != none && (first == none || cmp_pos(nodes[second].position, nodes[first].position) < 0))
                step = second;
            Index cprev = best, ccur = step;
            while (ccur != none && !seen[ccur]) {
                seen[ccur] = 1;
                chain.push_back(ccur);
                const auto a = partner[2 * std::size_t(ccur)];
                const auto b = partner[2 * std::size_t(ccur) + 1];
                const auto next = a != none && a != cprev ? a : b != cprev ? b : none;
                cprev = ccur;
                ccur = next;
            }
            if (chain.size() >= 2) out.push_back(std::move(chain));
        }
    }
    if (o.dedup > 0 && out.size() > 1) out = dedup(nodes, std::move(out), o);
    if (o.bridge_reach > 0 && out.size() > 1) out = bridge(nodes, std::move(out), o, node_trust);
    if (trust) {
        trust->clear();
        for (const auto& chain : out) {
            auto& values = trust->emplace_back();
            for (const auto i : chain) values.push_back(node_trust[i]);
        }
    }
    return out;
}

} // namespace

std::vector<std::vector<std::uint32_t>> ridge_chains(std::span<const RidgeNode> nodes,
                                                     const RidgeOptions& o,
                                                     std::vector<std::vector<float>>* trust) {
    return ridge_chains_impl(nodes, o, trust, nullptr);
}

std::vector<std::vector<std::uint32_t>> ridge_chains_cost(std::span<const RidgeNode> nodes,
                                                         const RidgeOptions& o,
                                                         const RidgePenalty& penalty) {
    if (!o.greedy || !penalty) throw std::invalid_argument("expected greedy linking with a ridge penalty");
    return ridge_chains_impl(nodes, o, nullptr, &penalty);
}

std::vector<std::vector<std::uint32_t>> ridge_chains_global(std::span<const RidgeNode> nodes,
                                                           const RidgeOptions& o,
                                                           const RidgePenalty& penalty) {
    if (!o.greedy || !penalty) throw std::invalid_argument("expected both-sided linking with a ridge penalty");
    return ridge_chains_impl(nodes, o, nullptr, &penalty, true);
}

std::size_t ridge_kink_cut(std::vector<QualCurve>& curves, double flank, double degrees, double min_length) {
    if (!(flank > 0 && degrees > 0 && degrees < 180)) throw std::invalid_argument("invalid kink options");
    const double limit = std::cos(degrees*std::numbers::pi/180);
    std::vector<QualCurve> out;
    std::size_t cuts = 0;
    const auto keep = [&](QualCurve piece) {
        double length = 0;
        for (std::size_t i = 1; i < piece.points.size(); ++i)
            length += std::hypot(piece.points[i][0]-piece.points[i-1][0], piece.points[i][1]-piece.points[i-1][1],
                                 piece.points[i][2]-piece.points[i-1][2]);
        if (piece.points.size() >= 2 && length >= min_length) out.push_back(std::move(piece));
    };
    for (auto& curve : curves) {
        const auto& q = curve.points;
        const std::size_t n = q.size();
        std::vector<double> arc(n, 0.);
        for (std::size_t i = 1; i < n; ++i)
            arc[i] = arc[i-1]+std::hypot(q[i][0]-q[i-1][0], q[i][1]-q[i-1][1], q[i][2]-q[i-1][2]);
        if (n < 3 || arc.back() < 2*flank) {
            out.push_back(std::move(curve));
            continue;
        }
        // The point at arc length a, on the polyline.
        const auto at = [&](double a) {
            const std::size_t k = std::min<std::size_t>(std::max<std::ptrdiff_t>(
                std::lower_bound(arc.begin(), arc.end(), a)-arc.begin(), 1), n-1);
            const double span = arc[k]-arc[k-1], u = span > 0 ? (a-arc[k-1])/span : 0.;
            Vec p;
            for (int d = 0; d < 3; ++d) p[d] = q[k-1][d]+u*(q[k][d]-q[k-1][d]);
            return p;
        };
        std::vector<double> turn(n, 1.);
        for (std::size_t i = 0; i < n; ++i) {
            if (arc[i] < flank || arc[i]+flank > arc.back()) continue;
            const Vec a = at(arc[i]-flank), b = at(arc[i]+flank);
            double u[3], v[3], uu = 0, vv = 0, uv = 0;
            for (int d = 0; d < 3; ++d) {
                u[d] = q[i][d]-a[d];
                v[d] = b[d]-q[i][d];
                uu += u[d]*u[d];
                vv += v[d]*v[d];
                uv += u[d]*v[d];
            }
            turn[i] = uv/std::max(std::sqrt(uu*vv), 1e-12);
        }
        std::vector<std::size_t> cut;
        for (std::size_t i = 0; i < n;) {
            if (!(turn[i] < limit)) {
                ++i;
                continue;
            }
            std::size_t j = i, sharpest = i;
            while (j+1 < n && turn[j+1] < limit) {
                ++j;
                if (turn[j] < turn[sharpest]) sharpest = j;
            }
            cut.push_back(sharpest);
            i = j+1;
        }
        if (cut.empty()) {
            out.push_back(std::move(curve));
            continue;
        }
        cuts += cut.size();
        std::size_t begin = 0;
        for (const auto k : cut) {
            QualCurve piece{curve.family, std::vector<Vec>(q.begin()+std::ptrdiff_t(begin), q.begin()+std::ptrdiff_t(k))};
            keep(std::move(piece));
            begin = k+1;
        }
        keep(QualCurve{curve.family, std::vector<Vec>(q.begin()+std::ptrdiff_t(begin), q.end())});
    }
    curves = std::move(out);
    return cuts;
}

namespace {

std::array<double, 3> principal_axis3(const double m[6]) {
    const double tr = m[0] + m[3] + m[5];
    const double p1 = m[1] * m[1] + m[2] * m[2] + m[4] * m[4];
    const auto fallback = [&] {
        std::array<double, 3> ax{
            m[0] >= m[3] && m[0] >= m[5] ? 1.0 : 0.0,
            m[3] > m[0] && m[3] >= m[5] ? 1.0 : 0.0,
            m[5] > m[0] && m[5] > m[3] ? 1.0 : 0.0,
        };
        for (int it = 0; it < 24; ++it) {
            const std::array<double, 3> w{
                m[0] * ax[0] + m[1] * ax[1] + m[2] * ax[2],
                m[1] * ax[0] + m[3] * ax[1] + m[4] * ax[2],
                m[2] * ax[0] + m[4] * ax[1] + m[5] * ax[2],
            };
            const double sz = std::hypot(w[0], w[1], w[2]);
            if (!(sz > 0.0)) break;
            for (int d = 0; d < 3; ++d) ax[std::size_t(d)] = w[std::size_t(d)] / sz;
        }
        return ax;
    };
    if (p1 <= 1e-24 * tr * tr) {
        return {
            m[0] >= m[3] && m[0] >= m[5] ? 1.0 : 0.0,
            m[3] > m[0] && m[3] >= m[5] ? 1.0 : 0.0,
            m[5] > m[0] && m[5] > m[3] ? 1.0 : 0.0,
        };
    }
    const double q = tr / 3.0;
    const double b00 = m[0] - q, b11 = m[3] - q, b22 = m[5] - q;
    const double p2 = b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * p1;
    const double p = std::sqrt(p2 / 6.0);
    if (!(p > 0.0)) return fallback();
    const double ip = 1.0 / p;
    const double k00 = b00 * ip, k11 = b11 * ip, k22 = b22 * ip;
    const double k01 = m[1] * ip, k02 = m[2] * ip, k12 = m[4] * ip;
    const double detB = k00 * (k11 * k22 - k12 * k12) - k01 * (k01 * k22 - k12 * k02) +
                        k02 * (k01 * k12 - k11 * k02);
    const double r = std::clamp(0.5 * detB, -1.0, 1.0);
    const double phi = std::acos(r) / 3.0;
    const double lmax = q + 2.0 * p * std::cos(phi);
    const std::array<double, 3> c0{m[0] - lmax, m[1], m[2]};
    const std::array<double, 3> c1{m[1], m[3] - lmax, m[4]};
    const std::array<double, 3> c2{m[2], m[4], m[5] - lmax};
    const auto cross3 = [](const std::array<double, 3>& a, const std::array<double, 3>& b) {
        return std::array<double, 3>{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
    };
    const std::array<std::array<double, 3>, 3> prods{cross3(c0, c1), cross3(c0, c2), cross3(c1, c2)};
    double best_n2 = 0.0;
    std::array<double, 3> best{};
    for (const auto& v : prods) {
        const double n2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        if (n2 > best_n2) {
            best_n2 = n2;
            best = v;
        }
    }
    if (best_n2 > 1e-18 * p2 * p2) {
        const double inv = 1.0 / std::sqrt(best_n2);
        for (double& v : best) v *= inv;
        return best;
    }
    return fallback();
}

} // namespace

std::size_t ridge_consensus_cut(std::vector<QualCurve>& curves, const RidgeConsensus& o) {
    if (!(o.spacing > 0)) return 0;
    if (!(o.radius > 0 && o.window > 0 && o.step > 0 && o.threshold > 0 && o.sustain >= 0 &&
          o.cross_degrees > 0 && o.cross_degrees < 90 && o.min_common >= 1 && o.passes >= 0 && o.drop >= 0))
        throw std::invalid_argument("invalid ridge consensus options");
    const double radius = o.radius * o.spacing;
    const double radius_sq = radius * radius;
    const double window = o.window * o.spacing;
    const double step = o.step * o.spacing;
    const double slab_half = std::max(1.5 * step, 0.25 * o.spacing);
    const double cross = std::cos(o.cross_degrees * std::numbers::pi / 180.0);
    std::size_t total = 0;
    using P = std::array<double, 3>;

    const auto ortho_unit = [](const P& v, const P& t, const P& fallback_n) {
        const double proj = v[0] * t[0] + v[1] * t[1] + v[2] * t[2];
        P out{v[0] - proj * t[0], v[1] - proj * t[1], v[2] - proj * t[2]};
        const double sz = std::hypot(out[0], out[1], out[2]);
        if (sz > 1e-9) {
            const double inv = 1.0 / sz;
            for (double& u : out) u *= inv;
            return out;
        }
        return fallback_n;
    };

    struct OffPair {
        std::uint32_t curve = 0;
        double off = 0.0;
    };

    for (int pass = 0; pass < o.passes; ++pass) {
        // Canonical samples every `step` of arc, plus whether each curve was traversed in reverse.
        struct Line {
            std::vector<P> p, t;
            std::vector<double> arc;
            bool flipped = false;
        };
        std::vector<Line> lines(curves.size());
        std::vector<P> cloud, tangent;
        std::vector<std::uint32_t> owner;
        std::vector<double> arc_scratch;
        for (std::size_t c = 0; c < curves.size(); ++c) {
            const auto& q = curves[c].points;
            auto& l = lines[c];
            const std::size_t qn = q.size();
            if (qn < 2) continue;
            l.flipped = less_pos3(q.back(), q.front());
            const auto q_at = [&](std::size_t idx) -> const P& { return q[l.flipped ? qn - 1 - idx : idx]; };
            arc_scratch.assign(qn, 0.0);
            for (std::size_t i = 1; i < qn; ++i) {
                const P& a = q_at(i - 1);
                const P& b = q_at(i);
                arc_scratch[i] = arc_scratch[i - 1] + std::hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
            }
            if (!(arc_scratch.back() > 0.0)) continue;
            const std::size_t n = std::max<std::size_t>(std::size_t(std::ceil(arc_scratch.back() / step)), 1);
            l.p.reserve(n + 1);
            l.arc.reserve(n + 1);
            std::size_t seg = 1;
            for (std::size_t k = 0; k <= n; ++k) {
                const double a = arc_scratch.back() * double(k) / double(n);
                while (seg + 1 < qn && arc_scratch[seg] < a) ++seg;
                const double span = arc_scratch[seg] - arc_scratch[seg - 1];
                const double u = span > 0.0 ? (a - arc_scratch[seg - 1]) / span : 0.0;
                const P& pa = q_at(seg - 1);
                const P& pb = q_at(seg);
                l.p.push_back({pa[0] + u * (pb[0] - pa[0]), pa[1] + u * (pb[1] - pa[1]), pa[2] + u * (pb[2] - pa[2])});
                l.arc.push_back(a);
            }
            const std::size_t m = l.p.size();
            l.t.resize(m);
            for (std::size_t k = 0; k < m; ++k) {
                const auto& a = l.p[k == 0 ? 0 : k - 1];
                const auto& b = l.p[k + 1 == m ? m - 1 : k + 1];
                P t{b[0] - a[0], b[1] - a[1], b[2] - a[2]};
                const double size = std::max(std::hypot(t[0], t[1], t[2]), 1e-12);
                for (double& v : t) v /= size;
                l.t[k] = m >= 2 ? t : P{0.0, 0.0, 0.0};
            }
            for (std::size_t k = 0; k < m; ++k) {
                cloud.push_back(l.p[k]);
                tangent.push_back(l.t[k]);
                owner.push_back(std::uint32_t(c));
            }
        }
        FlatGrid grid;
        grid.build(cloud.size(), radius, [&](std::size_t j, P& out_p) {
            out_p = cloud[j];
            return true;
        });

        // Hoisted scratch buffers across all curves of this pass.
        std::vector<P> raw_nrm, fwd_nrm, bwd_nrm, base_nrm, normals;
        std::vector<char> has;
        std::vector<std::uint32_t> flat_hits, flat_head;
        std::vector<OffPair> off_data;
        std::vector<std::uint32_t> off_head;
        std::vector<std::uint32_t> seen_stamp(curves.size(), 0);
        std::vector<double> best_score(curves.size(), 0.0), best_off(curves.size(), 0.0);
        std::vector<std::uint32_t> touched;
        std::vector<double> diff;
        std::uint32_t cur_stamp = 0;
        std::vector<std::vector<std::size_t>> cuts(curves.size());

        for (std::size_t c = 0; c < curves.size(); ++c) {
            const auto& l = lines[c];
            const std::size_t n = l.p.size();
            if (n < 3) continue;

            raw_nrm.resize(n);
            has.assign(n, 0);
            flat_hits.clear();
            flat_head.assign(n + 1, 0);
            std::size_t first_valid = n;

            // Phase 1: Single grid lookup per sample for raw crossing normal + slab hits.
            for (std::size_t i = 0; i < n; ++i) {
                flat_head[i] = static_cast<std::uint32_t>(flat_hits.size());
                double m[6]{};
                int crossing = 0;
                const P& pi = l.p[i];
                const P& ti = l.t[i];
                grid.near(pi.data(), [&](std::uint32_t j) {
                    if (owner[j] == c) return;
                    const P d{cloud[j][0] - pi[0], cloud[j][1] - pi[1], cloud[j][2] - pi[2]};
                    const double dist_sq = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    if (dist_sq > radius_sq) return;
                    const double along_t = std::abs(d[0] * ti[0] + d[1] * ti[1] + d[2] * ti[2]);
                    if (along_t <= slab_half) flat_hits.push_back(j);
                    const P& tj = tangent[j];
                    if (!(std::abs(tj[0] * ti[0] + tj[1] * ti[1] + tj[2] * ti[2]) < cross)) return;
                    m[0] += tj[0] * tj[0];
                    m[1] += tj[0] * tj[1];
                    m[2] += tj[0] * tj[2];
                    m[3] += tj[1] * tj[1];
                    m[4] += tj[1] * tj[2];
                    m[5] += tj[2] * tj[2];
                    ++crossing;
                });
                if (!crossing) continue;
                const P axis = principal_axis3(m);
                P nrm{ti[1] * axis[2] - ti[2] * axis[1],
                      ti[2] * axis[0] - ti[0] * axis[2],
                      ti[0] * axis[1] - ti[1] * axis[0]};
                const double size = std::hypot(nrm[0], nrm[1], nrm[2]);
                if (size < 1e-6) continue;
                const double inv = 1.0 / size;
                for (double& v : nrm) v *= inv;
                raw_nrm[i] = nrm;
                has[i] = 1;
                if (first_valid == n) first_valid = i;
            }
            flat_head[n] = static_cast<std::uint32_t>(flat_hits.size());
            if (first_valid == n) continue;

            // Phase 2: Parallel-transported continuous normal frame, gap fill, and 5-tap Gaussian smooth.
            fwd_nrm.resize(n);
            fwd_nrm[first_valid] = raw_nrm[first_valid];
            for (std::size_t i = first_valid; i > 0; --i)
                fwd_nrm[i - 1] = ortho_unit(fwd_nrm[i], l.t[i - 1], fwd_nrm[i]);
            for (std::size_t i = first_valid + 1; i < n; ++i) {
                const P tr = ortho_unit(fwd_nrm[i - 1], l.t[i], fwd_nrm[i - 1]);
                if (has[i]) {
                    P cur = raw_nrm[i];
                    if (cur[0] * tr[0] + cur[1] * tr[1] + cur[2] * tr[2] < 0.0)
                        for (double& v : cur) v = -v;
                    fwd_nrm[i] = cur;
                } else {
                    fwd_nrm[i] = tr;
                }
            }
            base_nrm = fwd_nrm;
            std::size_t last_valid = n;
            for (std::size_t rev = n; rev > 0; --rev) {
                const std::size_t i = rev - 1;
                if (has[i]) {
                    last_valid = i;
                    break;
                }
            }
            bwd_nrm.resize(n);
            bwd_nrm[last_valid] = fwd_nrm[last_valid];
            for (std::size_t rev = last_valid; rev > 0; --rev) {
                const std::size_t i = rev - 1;
                if (has[i]) bwd_nrm[i] = fwd_nrm[i];
                else bwd_nrm[i] = ortho_unit(bwd_nrm[i + 1], l.t[i], bwd_nrm[i + 1]);
            }
            for (std::size_t i = first_valid; i <= last_valid;) {
                if (has[i]) {
                    ++i;
                    continue;
                }
                const std::size_t gap_start = i - 1;
                while (i <= last_valid && !has[i]) ++i;
                const std::size_t gap_end = i;
                const double span = l.arc[gap_end] - l.arc[gap_start];
                for (std::size_t k = gap_start + 1; k < gap_end; ++k) {
                    const double u = span > 0.0 ? (l.arc[k] - l.arc[gap_start]) / span : 0.5;
                    P blend{
                        (1.0 - u) * fwd_nrm[k][0] + u * bwd_nrm[k][0],
                        (1.0 - u) * fwd_nrm[k][1] + u * bwd_nrm[k][1],
                        (1.0 - u) * fwd_nrm[k][2] + u * bwd_nrm[k][2],
                    };
                    base_nrm[k] = ortho_unit(blend, l.t[k], fwd_nrm[k]);
                }
            }
            static constexpr double kGauss5[5]{0.15, 0.25, 0.20, 0.25, 0.15};
            normals.resize(n);
            for (std::size_t i = 0; i < n; ++i) {
                P sum{0.0, 0.0, 0.0};
                for (int off = -2; off <= 2; ++off) {
                    const std::size_t idx =
                        static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(std::ptrdiff_t(i) + off, 0, std::ptrdiff_t(n) - 1));
                    const double wt = kGauss5[off + 2];
                    for (int d = 0; d < 3; ++d) sum[std::size_t(d)] += wt * base_nrm[idx][std::size_t(d)];
                }
                normals[i] = ortho_unit(sum, l.t[i], base_nrm[i]);
            }

            // Phase 3: Cross-sectional slab neighbour offsets stored contiguously in CSR arrays.
            off_data.clear();
            off_head.assign(n + 1, 0);
            for (std::size_t i = 0; i < n; ++i) {
                off_head[i] = static_cast<std::uint32_t>(off_data.size());
                if (++cur_stamp == std::numeric_limits<std::uint32_t>::max()) {
                    std::fill(seen_stamp.begin(), seen_stamp.end(), 0);
                    cur_stamp = 1;
                }
                touched.clear();
                const P& pi = l.p[i];
                const P& ti = l.t[i];
                const P& ni = normals[i];
                for (std::uint32_t hi = flat_head[i]; hi < flat_head[i + 1]; ++hi) {
                    const std::uint32_t j = flat_hits[hi];
                    const std::uint32_t o_id = owner[j];
                    const P d{cloud[j][0] - pi[0], cloud[j][1] - pi[1], cloud[j][2] - pi[2]};
                    const double dist_sq = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    const double along_t = d[0] * ti[0] + d[1] * ti[1] + d[2] * ti[2];
                    const double score = along_t * along_t + 0.25 * dist_sq;
                    const double off = d[0] * ni[0] + d[1] * ni[1] + d[2] * ni[2];
                    if (seen_stamp[o_id] != cur_stamp) {
                        seen_stamp[o_id] = cur_stamp;
                        best_score[o_id] = score;
                        best_off[o_id] = off;
                        touched.push_back(o_id);
                    } else if (score < best_score[o_id]) {
                        best_score[o_id] = score;
                        best_off[o_id] = off;
                    }
                }
                std::sort(touched.begin(), touched.end());
                for (const std::uint32_t o_id : touched) off_data.push_back({o_id, best_off[o_id]});
            }
            off_head[n] = static_cast<std::uint32_t>(off_data.size());

            // Phase 4: Shift between samples a and b using continuous parallel-transported frame.
            const auto shift = [&](std::size_t a, std::size_t b, double& out) {
                if (a == b) return false;
                diff.clear();
                auto x = off_data.begin() + std::ptrdiff_t(off_head[a]);
                const auto x_end = off_data.begin() + std::ptrdiff_t(off_head[a + 1]);
                auto y = off_data.begin() + std::ptrdiff_t(off_head[b]);
                const auto y_end = off_data.begin() + std::ptrdiff_t(off_head[b + 1]);
                while (x != x_end && y != y_end) {
                    if (x->curve < y->curve) ++x;
                    else if (y->curve < x->curve) ++y;
                    else diff.push_back((y++)->off - (x++)->off);
                }
                if (int(diff.size()) < o.min_common) return false;
                const auto mid = diff.begin() + std::ptrdiff_t(diff.size() / 2);
                std::nth_element(diff.begin(), mid, diff.end());
                double median = *mid;
                if (diff.size() % 2 == 0) {
                    const double lower = *std::max_element(diff.begin(), mid);
                    median = 0.5 * (median + lower);
                }
                out = -median / o.spacing;
                return true;
            };

            // Phase 5: Symmetric bidirectional window check (back and ahead) in one pass.
            std::vector<std::size_t> back(n, 0), ahead(n, 0);
            std::vector<double> level_b(n, std::numeric_limits<double>::quiet_NaN());
            std::vector<double> level_a(n, std::numeric_limits<double>::quiet_NaN());
            for (std::size_t i = 0; i < n; ++i) {
                back[i] = static_cast<std::size_t>(std::lower_bound(l.arc.begin(), l.arc.end(), l.arc[i] - window) -
                                                   l.arc.begin());
                ahead[i] = static_cast<std::size_t>(std::upper_bound(l.arc.begin(), l.arc.end(), l.arc[i] + window) -
                                                    l.arc.begin() - 1);
                double v = 0.0;
                if (shift(back[i], i, v)) level_b[i] = v;
                if (shift(i, ahead[i], v)) level_a[i] = v;
            }
            const std::size_t h = 2;
            const double sustain_arc = o.sustain * o.spacing;
            for (std::size_t i = 0; i < n;) {
                if (!(std::abs(level_b[i]) > o.threshold)) {
                    ++i;
                    continue;
                }
                std::size_t j = i;
                while (j + 1 < n && std::abs(level_b[j + 1]) > o.threshold) ++j;
                if (l.arc[j] - l.arc[i] >= sustain_arc) {
                    const std::size_t hi = std::min(n - 1, std::max(i, back[j]));
                    std::size_t where = (back[i] + hi) / 2;
                    double most = -1.0;
                    for (std::size_t k = back[i]; k <= hi; ++k) {
                        double v = 0.0;
                        if (k >= h && k + h < n && shift(k - h, k + h, v) && std::abs(v) > most) {
                            most = std::abs(v);
                            where = k;
                        }
                    }
                    cuts[c].push_back(where);
                }
                i = j + 1;
            }
            for (std::size_t i = 0; i < n;) {
                if (!(std::abs(level_a[i]) > o.threshold)) {
                    ++i;
                    continue;
                }
                std::size_t j = i;
                while (j + 1 < n && std::abs(level_a[j + 1]) > o.threshold) ++j;
                if (l.arc[j] - l.arc[i] >= sustain_arc) {
                    const std::size_t lo = std::min(j, ahead[i]);
                    std::size_t where = (lo + ahead[j]) / 2;
                    double most = -1.0;
                    for (std::size_t k = ahead[j] + 1; k > lo; --k) {
                        const std::size_t idx = k - 1;
                        double v = 0.0;
                        if (idx >= h && idx + h < n && shift(idx - h, idx + h, v) && std::abs(v) > most) {
                            most = std::abs(v);
                            where = idx;
                        }
                    }
                    cuts[c].push_back(where);
                }
                i = j + 1;
            }
            std::sort(cuts[c].begin(), cuts[c].end());
            const double merge_arc = std::max(2.0 * step, std::max(sustain_arc, o.spacing));
            std::vector<std::size_t> merged;
            for (const auto k : cuts[c])
                if (merged.empty() || l.arc[k] - l.arc[merged.back()] > merge_arc) merged.push_back(k);
            cuts[c] = std::move(merged);
        }

        std::vector<QualCurve> out;
        std::size_t made = 0;
        for (std::size_t c = 0; c < curves.size(); ++c) {
            if (cuts[c].empty()) {
                out.push_back(std::move(curves[c]));
                continue;
            }
            const auto& l = lines[c];
            const auto& q = curves[c].points;
            const std::size_t qn = q.size();
            made += cuts[c].size();
            std::vector<double> arc(qn, 0.0);
            for (std::size_t i = 1; i < qn; ++i)
                arc[i] = arc[i - 1] + std::hypot(q[i][0] - q[i - 1][0], q[i][1] - q[i - 1][1], q[i][2] - q[i - 1][2]);
            std::vector<char> removed(qn, 0);
            std::vector<char> split_after(qn, 0);
            const double drop_reach = o.drop * step;
            for (const auto k : cuts[c]) {
                const double a = l.flipped ? (l.arc.back() - l.arc[k]) : l.arc[k];
                if (drop_reach > 0.0) {
                    for (std::size_t i = 0; i < qn; ++i)
                        if (std::abs(arc[i] - a) <= drop_reach) removed[i] = 1;
                }
                std::size_t seg =
                    static_cast<std::size_t>(std::upper_bound(arc.begin(), arc.end(), a + 1e-12) - arc.begin());
                if (seg > 0) --seg;
                seg = std::min(seg, qn - 2);
                if (!removed[seg] && !removed[seg + 1]) split_after[seg] = 1;
            }
            QualCurve piece{curves[c].family, {}};
            const auto flush = [&] {
                double length = 0.0;
                for (std::size_t i = 1; i < piece.points.size(); ++i)
                    length += std::hypot(piece.points[i][0] - piece.points[i - 1][0],
                                         piece.points[i][1] - piece.points[i - 1][1],
                                         piece.points[i][2] - piece.points[i - 1][2]);
                if (piece.points.size() >= 2 && length >= o.min_length) out.push_back(piece);
                piece.points.clear();
            };
            for (std::size_t i = 0; i < qn; ++i) {
                if (removed[i]) {
                    flush();
                } else {
                    piece.points.push_back(q[i]);
                    if (split_after[i]) flush();
                }
            }
            flush();
        }
        curves = std::move(out);
        total += made;
        if (!made) break;
    }
    return total;
}

} // namespace wf::flow
