#include "wf/ridge.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <unordered_map>

namespace wf::flow {
namespace {

using Index = std::uint32_t;
constexpr Index none = std::numeric_limits<Index>::max();

// Uniform cells of one reach. A query visits the 27 cells around a point.
class NodeGrid {
    double cell;
    std::unordered_map<std::uint64_t, std::vector<Index>> cells;
    static std::uint64_t key(std::int64_t x, std::int64_t y, std::int64_t z) {
        const auto part = [](std::int64_t v) { return std::uint64_t(v + (1 << 20)) & 0x1fffff; };
        return part(x) << 42 | part(y) << 21 | part(z);
    }
    std::array<std::int64_t,3> at(const float* p) const {
        return {std::int64_t(std::floor(p[0]/cell)), std::int64_t(std::floor(p[1]/cell)),
                std::int64_t(std::floor(p[2]/cell))};
    }
public:
    NodeGrid(std::span<const RidgeNode> nodes, const std::vector<char>& kept, double size) : cell(size) {
        for (Index i = 0; i < nodes.size(); ++i)
            if (kept[i]) {
                const auto c = at(nodes[i].position);
                cells[key(c[0], c[1], c[2])].push_back(i);
            }
    }
    template<class Visit> void near(const float* p, Visit&& visit) const {
        const auto c = at(p);
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dz = -1; dz <= 1; ++dz) {
                    const auto found = cells.find(key(c[0]+dx, c[1]+dy, c[2]+dz));
                    if (found == cells.end()) continue;
                    for (const auto j : found->second) visit(j);
                }
    }
};

double dot(const double* a, const float* b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
double dot(const float* a, const float* b) {
    return double(a[0])*b[0] + double(a[1])*b[1] + double(a[2])*b[2];
}

// Joins chain ends across gaps. Each end has a position, an outward direction
// from the last `bridge_tail` samples of arc and the normal of its node. Both
// ends must admit the bridge. A greedy matching takes the cheapest bridges first.
std::vector<std::vector<Index>> bridge(std::span<const RidgeNode> nodes, std::vector<std::vector<Index>> chains,
                                       const RidgeOptions& o) {
    struct End { double p[3], t[3]; const float* n; };
    const std::size_t count = chains.size();
    std::vector<End> ends(2*count);
    for (std::size_t c = 0; c < count; ++c)
        for (int e = 0; e < 2; ++e) {
            const auto& chain = chains[c];
            const std::size_t m = chain.size();
            const auto at = [&](std::size_t k) { return nodes[chain[e ? m-1-k : k]].position; };
            End& end = ends[2*c+e];
            for (int k = 0; k < 3; ++k) end.p[k] = at(0)[k];
            end.n = nodes[chain[e ? m-1 : 0]].normal;
            std::size_t k = 1;
            for (double arc = 0; k+1 < m; ++k) {
                double step = 0;
                for (int d = 0; d < 3; ++d) step += (double(at(k)[d])-at(k-1)[d])*(double(at(k)[d])-at(k-1)[d]);
                arc += std::sqrt(step);
                if (arc >= o.bridge_tail) break;
            }
            double size = 0;
            for (int d = 0; d < 3; ++d) {
                end.t[d] = end.p[d]-at(k)[d];
                size += end.t[d]*end.t[d];
            }
            size = std::sqrt(size);
            for (int d = 0; d < 3; ++d) end.t[d] = size > 0 ? end.t[d]/size : 0;
        }
    const double cell = o.bridge_reach;
    std::unordered_map<std::uint64_t, std::vector<std::size_t>> grid;
    const auto key = [&](const double* p, int dx, int dy, int dz) {
        const auto part = [&](double v, int s) { return std::uint64_t(std::int64_t(std::floor(v/cell))+s+(1 << 20)) & 0x1fffff; };
        return part(p[0], dx) << 42 | part(p[1], dy) << 21 | part(p[2], dz);
    };
    for (std::size_t e = 0; e < ends.size(); ++e) grid[key(ends[e].p, 0, 0, 0)].push_back(e);
    const double turn = std::cos(o.bridge_turn_degrees*std::numbers::pi/180);
    const double tilt = std::cos(o.bridge_normal_degrees*std::numbers::pi/180);
    const double kink = std::cos(o.bridge_kink_degrees*std::numbers::pi/180);
    // One side of a bridge: the gap seen from end a towards the point q.
    const auto side = [&](const End& a, const double* q, double& share) {
        double d[3], square = 0;
        for (int k = 0; k < 3; ++k) {
            d[k] = q[k]-a.p[k];
            square += d[k]*d[k];
        }
        const double gap = std::sqrt(square);
        double along = 0, off = 0;
        for (int k = 0; k < 3; ++k) {
            along += d[k]*a.t[k];
            off += d[k]*a.n[k];
        }
        if (along <= 0 || (gap > 1.5 && along < kink*gap)) return false;
        const double lateral = std::sqrt(std::max(0., square-along*along-off*off));
        const double off_limit = o.bridge_off_plane*gap+o.bridge_slack, lateral_limit = o.bridge_lateral*gap+o.bridge_slack;
        if (std::abs(off) > off_limit || lateral > lateral_limit) return false;
        share = std::min(1-std::abs(off)/off_limit, 1-lateral/lateral_limit);
        return true;
    };
    struct Link { double cost; std::size_t a, b; };
    std::vector<Link> links;
    for (std::size_t a = 0; a < ends.size(); ++a)
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dz = -1; dz <= 1; ++dz) {
                    const auto found = grid.find(key(ends[a].p, dx, dy, dz));
                    if (found == grid.end()) continue;
                    for (const auto b : found->second) {
                        if (b <= a || b/2 == a/2) continue;
                        const End &x = ends[a], &y = ends[b];
                        double square = 0, facing = 0, normals = 0;
                        for (int k = 0; k < 3; ++k) {
                            square += (y.p[k]-x.p[k])*(y.p[k]-x.p[k]);
                            facing -= x.t[k]*y.t[k];
                            normals += double(x.n[k])*y.n[k];
                        }
                        if (square > o.bridge_reach*o.bridge_reach || facing < turn || std::abs(normals) < tilt) continue;
                        double sa, sb;
                        if (!side(x, y.p, sa) || !side(y, x.p, sb)) continue;
                        const double share = std::min({sa, sb, (facing-turn)/(1-turn)});
                        links.push_back({std::sqrt(square)*(2.-share), a, b});
                    }
                }
    std::sort(links.begin(), links.end(), [](const Link& x, const Link& y) {
        return x.cost != y.cost ? x.cost < y.cost : x.a != y.a ? x.a < y.a : x.b < y.b;
    });
    // Union-find over chains rejects a bridge that would close a loop.
    std::vector<std::size_t> root(count);
    for (std::size_t c = 0; c < count; ++c) root[c] = c;
    const auto find = [&](std::size_t c) {
        while (root[c] != c) c = root[c] = root[root[c]];
        return c;
    };
    std::vector<std::size_t> joined(2*count, std::numeric_limits<std::size_t>::max());
    for (const auto& l : links) {
        if (joined[l.a] != std::numeric_limits<std::size_t>::max() || joined[l.b] != std::numeric_limits<std::size_t>::max()) continue;
        const auto ra = find(l.a/2), rb = find(l.b/2);
        if (ra == rb) continue;
        root[ra] = rb;
        joined[l.a] = l.b;
        joined[l.b] = l.a;
    }
    std::vector<char> used(count, 0);
    std::vector<std::vector<Index>> out;
    for (std::size_t c = 0; c < count; ++c) {
        if (used[c]) continue;
        // Walk to one free end of this group, then collect it from there.
        std::size_t chain = c, entry = 0; // entry: the end at which the walk enters `chain`
        for (std::size_t steps = 0; steps < count; ++steps) {
            const auto other = joined[2*chain+entry];
            if (other == std::numeric_limits<std::size_t>::max()) break;
            chain = other/2;
            entry = 1-other%2;
        }
        std::vector<Index> merged;
        for (;;) {
            used[chain] = 1;
            const auto& part = chains[chain];
            if (entry == 0) merged.insert(merged.end(), part.begin(), part.end());
            else merged.insert(merged.end(), part.rbegin(), part.rend());
            const auto other = joined[2*chain+(1-entry)];
            if (other == std::numeric_limits<std::size_t>::max()) break;
            chain = other/2;
            entry = other%2;
        }
        out.push_back(std::move(merged));
    }
    return out;
}

// Longest chains first. A node within `radius` of a kept longer chain is removed,
// which splits its chain. Pieces of one node vanish.
std::vector<std::vector<Index>> dedup(std::span<const RidgeNode> nodes, std::vector<std::vector<Index>> chains,
                                      double radius) {
    std::vector<double> length(chains.size(), 0);
    for (std::size_t c = 0; c < chains.size(); ++c)
        for (std::size_t k = 1; k < chains[c].size(); ++k) {
            double square = 0;
            for (int d = 0; d < 3; ++d) {
                const double v = double(nodes[chains[c][k]].position[d])-nodes[chains[c][k-1]].position[d];
                square += v*v;
            }
            length[c] += std::sqrt(square);
        }
    std::vector<std::size_t> order(chains.size());
    for (std::size_t c = 0; c < order.size(); ++c) order[c] = c;
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return length[a] > length[b]; });
    std::unordered_map<std::uint64_t, std::vector<Index>> grid;
    const auto key = [&](const float* p, int dx, int dy, int dz) {
        const auto part = [&](float v, int s) { return std::uint64_t(std::int64_t(std::floor(v/radius))+s+(1 << 20)) & 0x1fffff; };
        return part(p[0], dx) << 42 | part(p[1], dy) << 21 | part(p[2], dz);
    };
    const auto near = [&](Index i) {
        const float* p = nodes[i].position;
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dz = -1; dz <= 1; ++dz) {
                    const auto found = grid.find(key(p, dx, dy, dz));
                    if (found == grid.end()) continue;
                    for (const auto j : found->second) {
                        double square = 0;
                        for (int d = 0; d < 3; ++d) square += (double(nodes[j].position[d])-p[d])*(double(nodes[j].position[d])-p[d]);
                        if (square <= radius*radius) return true;
                    }
                }
        return false;
    };
    std::vector<std::vector<Index>> out;
    for (const auto c : order) {
        std::vector<Index> piece;
        std::vector<std::vector<Index>> pieces;
        for (const auto i : chains[c]) {
            if (near(i)) {
                if (piece.size() >= 2) pieces.push_back(piece);
                piece.clear();
            } else piece.push_back(i);
        }
        if (piece.size() >= 2) pieces.push_back(piece);
        for (auto& kept : pieces) {
            for (const auto i : kept) grid[key(nodes[i].position, 0, 0, 0)].push_back(i);
            out.push_back(std::move(kept));
        }
    }
    return out;
}

} // namespace

std::vector<std::vector<std::uint32_t>> ridge_chains(std::span<const RidgeNode> nodes,
                                                     const RidgeOptions& o,
                                                     std::vector<std::vector<float>>* trust) {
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
    const Index count = Index(nodes.size());
    std::vector<char> kept(count, 1);
    {
        // Thin: one node per stretch of fibre keeps the order along it stable.
        const NodeGrid all(nodes, kept, o.reach);
        std::vector<char> next(count, 1);
        for (Index i = 0; i < count; ++i)
            all.near(nodes[i].position, [&](Index j) {
                if (j == i) return;
                double d[3];
                for (int k = 0; k < 3; ++k) d[k] = double(nodes[j].position[k])-nodes[i].position[k];
                if (d[0]*d[0]+d[1]*d[1]+d[2]*d[2] > o.thin*o.thin) return;
                if (nodes[j].strength > nodes[i].strength ||
                    (nodes[j].strength == nodes[i].strength && j < i)) next[i] = 0;
            });
        kept.swap(next);
    }
    if (o.thin_lateral > 0) {
        // Lateral thinning keeps the strongest of parallel nodes across one fibre.
        const NodeGrid all(nodes, kept, std::max(o.reach, o.thin_lateral));
        const double parallel = std::cos(o.turn_degrees*std::numbers::pi/180);
        std::vector<char> next = kept;
        for (Index i = 0; i < count; ++i) {
            if (!kept[i]) continue;
            all.near(nodes[i].position, [&](Index j) {
                if (j == i || !next[i]) return;
                if (!(nodes[j].strength > nodes[i].strength || (nodes[j].strength == nodes[i].strength && j < i))) return;
                double d[3];
                for (int k = 0; k < 3; ++k) d[k] = double(nodes[j].position[k])-nodes[i].position[k];
                const double along = dot(d, nodes[i].direction);
                if (std::abs(along) > .5) return;
                const double lateral = std::sqrt(std::max(0., d[0]*d[0]+d[1]*d[1]+d[2]*d[2]-along*along));
                if (lateral > o.thin_lateral || std::abs(dot(nodes[i].direction, nodes[j].direction)) < parallel) return;
                next[i] = 0;
            });
        }
        kept.swap(next);
    }
    const NodeGrid grid(nodes, kept, o.reach);
    const double turn = std::cos(o.turn_degrees*std::numbers::pi/180);
    const double tilt = std::cos(o.normal_degrees*std::numbers::pi/180);
    // Whether node a admits a link to b: the side of a and the remaining share of the limits.
    const auto admit = [&](const RidgeNode& a, const RidgeNode& b, int& side, float& share) {
        double d[3];
        for (int k = 0; k < 3; ++k) d[k] = double(b.position[k])-a.position[k];
        const double square = d[0]*d[0]+d[1]*d[1]+d[2]*d[2];
        if (square > o.reach*o.reach) return false;
        const double along = dot(d, a.direction), off = dot(d, a.normal), advance = std::abs(along);
        const double lateral = std::sqrt(std::max(0., square-along*along-off*off));
        if (advance < .3 || std::abs(off) > o.off_plane*advance+o.slack ||
            lateral > o.lateral*advance+o.slack ||
            std::abs(dot(a.direction, b.direction)) < turn || std::abs(dot(a.normal, b.normal)) < tilt)
            return false;
        side = along > 0;
        const double left = std::min({1-std::abs(off)/(o.off_plane*advance+o.slack),
                                      1-lateral/(o.lateral*advance+o.slack),
                                      (std::abs(dot(a.direction, b.direction))-turn)/(1-turn),
                                      (std::abs(dot(a.normal, b.normal))-tilt)/(1-tilt)});
        share = float(std::clamp(left, 0., 1.));
        return true;
    };
    std::vector<Index> partner(2*std::size_t(count), none);
    std::vector<float> node_trust(count, 1);
    if (o.greedy) {
        // Every link that both nodes admit, cheapest first. A side takes its first link.
        struct Edge { double cost; Index i, j; int si, sj; float share; };
        std::vector<Edge> edges;
        for (Index i = 0; i < count; ++i) {
            if (!kept[i]) continue;
            grid.near(nodes[i].position, [&](Index j) {
                if (j <= i) return;
                int si, sj;
                float a, b;
                if (!admit(nodes[i], nodes[j], si, a) || !admit(nodes[j], nodes[i], sj, b)) return;
                double square = 0;
                for (int k = 0; k < 3; ++k) {
                    const double d = double(nodes[j].position[k])-nodes[i].position[k];
                    square += d*d;
                }
                const float share = std::min(a, b);
                edges.push_back({std::sqrt(square)*(2.-share), i, j, si, sj, share});
            });
        }
        std::sort(edges.begin(), edges.end(), [](const Edge& x, const Edge& y) {
            return x.cost != y.cost ? x.cost < y.cost : x.i != y.i ? x.i < y.i : x.j < y.j;
        });
        for (const auto& e : edges) {
            auto& a = partner[2*std::size_t(e.i)+e.si];
            auto& b = partner[2*std::size_t(e.j)+e.sj];
            if (a != none || b != none) continue;
            a = e.j;
            b = e.i;
            node_trust[e.i] = std::min(node_trust[e.i], e.share);
            node_trust[e.j] = std::min(node_trust[e.j], e.share);
        }
    } else {
        // pick[2*i+side]: the nearest admissible node behind (0) or ahead (1) of node i.
        std::vector<Index> pick(2*std::size_t(count), none);
        std::vector<float> margin(2*std::size_t(count), 0);
        for (Index i = 0; i < count; ++i) {
            if (!kept[i]) continue;
            const auto& a = nodes[i];
            double best[2]{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
            grid.near(a.position, [&](Index j) {
                if (j == i) return;
                int side;
                float share;
                if (!admit(a, nodes[j], side, share)) return;
                double square = 0;
                for (int k = 0; k < 3; ++k) {
                    const double d = double(nodes[j].position[k])-a.position[k];
                    square += d*d;
                }
                auto& chosen = pick[2*std::size_t(i)+side];
                if (square < best[side] || (square == best[side] && j < chosen)) {
                    best[side] = square;
                    chosen = j;
                    margin[2*std::size_t(i)+side] = share;
                }
            });
        }
        // A link needs both picks.
        for (Index i = 0; i < count; ++i)
            for (int side = 0; side < 2; ++side) {
                const auto j = pick[2*std::size_t(i)+side];
                if (j == none) continue;
                for (int back = 0; back < 2; ++back)
                    if (pick[2*std::size_t(j)+back] == i) {
                        partner[2*std::size_t(i)+side] = j;
                        node_trust[i] = std::min({node_trust[i], margin[2*std::size_t(i)+side],
                                                  margin[2*std::size_t(j)+back]});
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
            const auto first = partner[2*std::size_t(current)], second = partner[2*std::size_t(current)+1];
            const auto next = first != none && first != previous ? first
                            : second != previous ? second : none;
            if (next == none || seen[next]) break;
            chain.push_back(next);
            seen[next] = 1;
            previous = current;
            current = next;
        }
        if (chain.size() >= 2) out.push_back(std::move(chain));
    };
    for (Index start = 0; start < count; ++start) {
        const auto a = partner[2*std::size_t(start)], b = partner[2*std::size_t(start)+1];
        if (seen[start] || (a == none) == (b == none)) continue; // chain ends have one link
        walk(start);
    }
    if (o.greedy) // A closed loop has no end. Open it at its first node.
        for (Index start = 0; start < count; ++start)
            if (!seen[start] && partner[2*std::size_t(start)] != none) walk(start);
    if (o.dedup > 0 && out.size() > 1) out = dedup(nodes, std::move(out), o.dedup);
    if (o.bridge_reach > 0 && out.size() > 1) out = bridge(nodes, std::move(out), o);
    if (trust) {
        trust->clear();
        for (const auto& chain : out) {
            auto& values = trust->emplace_back();
            for (const auto i : chain) values.push_back(node_trust[i]);
        }
    }
    return out;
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

std::size_t ridge_consensus_cut(std::vector<QualCurve>& curves, const RidgeConsensus& o) {
    if (!(o.spacing > 0)) return 0;
    if (!(o.radius > 0 && o.window > 0 && o.step > 0 && o.threshold > 0 && o.sustain >= 0 &&
          o.cross_degrees > 0 && o.cross_degrees < 90 && o.min_common >= 1 && o.passes >= 0 && o.drop >= 0))
        throw std::invalid_argument("invalid ridge consensus options");
    const double radius = o.radius*o.spacing, window = o.window*o.spacing, step = o.step*o.spacing;
    const double cross = std::cos(o.cross_degrees*std::numbers::pi/180);
    std::size_t total = 0;
    using P = std::array<double,3>;
    for (int pass = 0; pass < o.passes; ++pass) {
        // Samples every `step` of arc, with the index of the curve point before each.
        struct Line { std::vector<P> p, t; std::vector<double> arc; std::vector<std::size_t> at; };
        std::vector<Line> lines(curves.size());
        std::vector<P> cloud, tangent;
        std::vector<std::uint32_t> owner;
        for (std::size_t c = 0; c < curves.size(); ++c) {
            const auto& q = curves[c].points;
            auto& l = lines[c];
            if (q.size() < 2) continue;
            std::vector<double> arc(q.size(), 0.);
            for (std::size_t i = 1; i < q.size(); ++i)
                arc[i] = arc[i-1]+std::hypot(q[i][0]-q[i-1][0], q[i][1]-q[i-1][1], q[i][2]-q[i-1][2]);
            if (!(arc.back() > 0)) continue;
            const std::size_t n = std::max<std::size_t>(std::size_t(std::ceil(arc.back()/step)), 1);
            std::size_t seg = 1;
            for (std::size_t k = 0; k <= n; ++k) {
                const double a = arc.back()*double(k)/double(n);
                while (seg+1 < q.size() && arc[seg] < a) ++seg;
                const double span = arc[seg]-arc[seg-1], u = span > 0 ? (a-arc[seg-1])/span : 0.;
                P x;
                for (int d = 0; d < 3; ++d) x[d] = q[seg-1][d]+u*(q[seg][d]-q[seg-1][d]);
                l.p.push_back(x);
                l.arc.push_back(a);
                l.at.push_back(seg-1);
            }
            const std::size_t m = l.p.size();
            l.t.resize(m);
            for (std::size_t k = 0; k < m; ++k) {
                const auto& a = l.p[k == 0 ? 0 : k-1];
                const auto& b = l.p[k+1 == m ? m-1 : k+1];
                P t{b[0]-a[0], b[1]-a[1], b[2]-a[2]};
                const double size = std::max(std::hypot(t[0], t[1], t[2]), 1e-12);
                for (auto& v : t) v /= size;
                l.t[k] = m > 2 ? t : P{0, 0, 0};
            }
            for (std::size_t k = 0; k < m; ++k) {
                cloud.push_back(l.p[k]);
                tangent.push_back(l.t[k]);
                owner.push_back(std::uint32_t(c));
            }
        }
        std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> grid;
        const auto key = [&](const P& x, int dx, int dy, int dz) {
            const auto part = [&](double v, int s) { return std::uint64_t(std::int64_t(std::floor(v/radius))+s+(1 << 20)) & 0x1fffff; };
            return part(x[0], dx) << 42 | part(x[1], dy) << 21 | part(x[2], dz);
        };
        for (std::uint32_t j = 0; j < cloud.size(); ++j) grid[key(cloud[j], 0, 0, 0)].push_back(j);
        std::vector<std::vector<std::size_t>> cuts(curves.size());
        // Sheet changes along one direction of a line; `found` gets the cut samples.
        const auto detect = [&](const Line& l, std::size_t c, std::vector<std::size_t>& found) {
            const std::size_t n = l.p.size();
            if (n < 3) return;
            // Offsets of the nearest sample of each neighbour along the normal, sorted by neighbour.
            std::vector<std::vector<std::pair<std::uint32_t,double>>> offsets(n);
            std::vector<P> normals(n);
            std::vector<char> has(n, 0);
            for (std::size_t i = 0; i < n; ++i) {
                std::vector<std::uint32_t> hits;
                for (int dx = -1; dx <= 1; ++dx)
                    for (int dy = -1; dy <= 1; ++dy)
                        for (int dz = -1; dz <= 1; ++dz) {
                            const auto found = grid.find(key(l.p[i], dx, dy, dz));
                            if (found == grid.end()) continue;
                            for (const auto j : found->second) {
                                if (owner[j] == c) continue;
                                const double d = std::hypot(cloud[j][0]-l.p[i][0], cloud[j][1]-l.p[i][1], cloud[j][2]-l.p[i][2]);
                                if (d <= radius) hits.push_back(j);
                            }
                        }
                if (hits.empty()) continue;
                std::sort(hits.begin(), hits.end());
                // The main axis of the crossing directions, independent of their order and signs.
                double m[6]{};
                int crossing = 0;
                for (const auto j : hits) {
                    const auto& t = tangent[j];
                    if (!(std::abs(t[0]*l.t[i][0]+t[1]*l.t[i][1]+t[2]*l.t[i][2]) < cross)) continue;
                    m[0] += t[0]*t[0]; m[1] += t[0]*t[1]; m[2] += t[0]*t[2];
                    m[3] += t[1]*t[1]; m[4] += t[1]*t[2]; m[5] += t[2]*t[2];
                    ++crossing;
                }
                if (!crossing) continue;
                P axis{m[0] >= m[3] && m[0] >= m[5] ? 1. : 0., m[3] > m[0] && m[3] >= m[5] ? 1. : 0.,
                       m[5] > m[0] && m[5] > m[3] ? 1. : 0.};
                for (int it = 0; it < 48; ++it) {
                    const P w{m[0]*axis[0]+m[1]*axis[1]+m[2]*axis[2], m[1]*axis[0]+m[3]*axis[1]+m[4]*axis[2],
                              m[2]*axis[0]+m[4]*axis[1]+m[5]*axis[2]};
                    const double size = std::hypot(w[0], w[1], w[2]);
                    if (!(size > 0)) break;
                    for (int d = 0; d < 3; ++d) axis[d] = w[d]/size;
                }
                P nrm{l.t[i][1]*axis[2]-l.t[i][2]*axis[1], l.t[i][2]*axis[0]-l.t[i][0]*axis[2],
                      l.t[i][0]*axis[1]-l.t[i][1]*axis[0]};
                const double size = std::hypot(nrm[0], nrm[1], nrm[2]);
                if (size < 1e-6) continue;
                for (auto& v : nrm) v /= size;
                if (i && has[i-1] && nrm[0]*normals[i-1][0]+nrm[1]*normals[i-1][1]+nrm[2]*normals[i-1][2] < 0)
                    for (auto& v : nrm) v = -v;
                normals[i] = nrm;
                has[i] = 1;
                std::vector<double> nearest;
                for (const auto j : hits) {
                    const P d{cloud[j][0]-l.p[i][0], cloud[j][1]-l.p[i][1], cloud[j][2]-l.p[i][2]};
                    const double dist = std::hypot(d[0], d[1], d[2]), along = d[0]*nrm[0]+d[1]*nrm[1]+d[2]*nrm[2];
                    if (offsets[i].empty() || offsets[i].back().first != owner[j]) {
                        offsets[i].push_back({owner[j], along});
                        nearest.push_back(dist);
                    } else if (dist < nearest.back()) {
                        nearest.back() = dist;
                        offsets[i].back().second = along;
                    }
                }
            }
            // Median shift of the common neighbours between samples a and b.
            std::vector<double> diff;
            const auto shift = [&](std::size_t a, std::size_t b, double& out) {
                if (a == b) return false;
                diff.clear();
                const double sign = has[a] && has[b] &&
                    normals[a][0]*normals[b][0]+normals[a][1]*normals[b][1]+normals[a][2]*normals[b][2] < 0 ? -1. : 1.;
                auto x = offsets[a].begin(), y = offsets[b].begin();
                while (x != offsets[a].end() && y != offsets[b].end()) {
                    if (x->first < y->first) ++x;
                    else if (y->first < x->first) ++y;
                    else diff.push_back(sign*(y++)->second-(x++)->second);
                }
                if (int(diff.size()) < o.min_common) return false;
                const auto mid = diff.begin()+std::ptrdiff_t(diff.size()/2);
                std::nth_element(diff.begin(), mid, diff.end());
                double median = *mid;
                if (diff.size()%2 == 0) {
                    const double lower = *std::max_element(diff.begin(), mid);
                    median = .5*(median+lower);
                }
                out = -median/o.spacing;
                return true;
            };
            std::vector<double> level(n, std::numeric_limits<double>::quiet_NaN());
            std::vector<std::size_t> back(n);
            for (std::size_t i = 0; i < n; ++i) {
                back[i] = std::size_t(std::lower_bound(l.arc.begin(), l.arc.end(), l.arc[i]-window)-l.arc.begin());
                double v;
                if (shift(back[i], i, v)) level[i] = v;
            }
            for (std::size_t i = 0; i < n;) {
                if (!(std::abs(level[i]) > o.threshold)) {
                    ++i;
                    continue;
                }
                std::size_t j = i;
                while (j+1 < n && std::abs(level[j+1]) > o.threshold) ++j;
                if (l.arc[j]-l.arc[i] >= o.sustain*o.spacing) {
                    // The cut: the largest short shift between back[i] and i.
                    const std::size_t h = 2;
                    std::size_t where = (back[i]+i)/2;
                    double most = -1;
                    for (std::size_t k = back[i]; k <= i; ++k) {
                        double v;
                        if (k >= h && k+h < n && shift(k-h, k+h, v) && std::abs(v) > most) {
                            most = std::abs(v);
                            where = k;
                        }
                    }
                    found.push_back(where);
                }
                i = j+1;
            }
        };
        // Both directions of each line: the windows look back along the line.
        for (std::size_t c = 0; c < curves.size(); ++c) {
            const auto& l = lines[c];
            const std::size_t n = l.p.size();
            if (n < 3) continue;
            detect(l, c, cuts[c]);
            Line r;
            r.p.assign(l.p.rbegin(), l.p.rend());
            r.t.resize(n);
            r.arc.resize(n);
            for (std::size_t k = 0; k < n; ++k) {
                for (int d = 0; d < 3; ++d) r.t[k][d] = -l.t[n-1-k][d];
                r.arc[k] = l.arc.back()-l.arc[n-1-k];
            }
            std::vector<std::size_t> reverse;
            detect(r, c, reverse);
            for (const auto k : reverse) cuts[c].push_back(n-1-k);
            // One cut for cuts within two samples of each other.
            std::sort(cuts[c].begin(), cuts[c].end());
            std::vector<std::size_t> merged;
            for (const auto k : cuts[c])
                if (merged.empty() || k > merged.back()+2) merged.push_back(k);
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
            std::sort(cuts[c].begin(), cuts[c].end());
            made += cuts[c].size();
            // Remove the curve points within `drop` steps of each cut sample.
            std::vector<char> removed(q.size(), 0);
            for (const auto k : cuts[c]) {
                const double a = l.arc[k], reach = std::max(o.drop*step, 1e-9);
                double arc = 0;
                for (std::size_t i = 0; i < q.size(); ++i) {
                    if (i) arc += std::hypot(q[i][0]-q[i-1][0], q[i][1]-q[i-1][1], q[i][2]-q[i-1][2]);
                    if (std::abs(arc-a) <= reach) removed[i] = 1;
                }
                // Always split the segment that holds the cut.
                removed[std::min(l.at[k]+1, q.size()-1)] = 1;
            }
            QualCurve piece{curves[c].family, {}};
            const auto flush = [&] {
                double length = 0;
                for (std::size_t i = 1; i < piece.points.size(); ++i)
                    length += std::hypot(piece.points[i][0]-piece.points[i-1][0], piece.points[i][1]-piece.points[i-1][1],
                                         piece.points[i][2]-piece.points[i-1][2]);
                if (piece.points.size() >= 2 && length >= o.min_length) out.push_back(piece);
                piece.points.clear();
            };
            for (std::size_t i = 0; i < q.size(); ++i) {
                if (removed[i]) flush();
                else piece.points.push_back(q[i]);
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
