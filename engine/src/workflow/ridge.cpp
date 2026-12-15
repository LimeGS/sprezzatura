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
class Grid {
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
    Grid(std::span<const RidgeNode> nodes, const std::vector<char>& kept, double size) : cell(size) {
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

} // namespace

std::vector<std::vector<std::uint32_t>> ridge_chains(std::span<const RidgeNode> nodes,
                                                     const RidgeOptions& o,
                                                     std::vector<std::vector<float>>* trust) {
    if (nodes.size() >= none) throw std::invalid_argument("too many ridge nodes");
    if (!(o.thin >= 0 && o.reach > 0 && o.thin < o.reach && o.lateral >= 0 && o.off_plane >= 0 &&
          o.slack >= 0 && o.turn_degrees > 0 && o.turn_degrees < 90 && o.normal_degrees > 0 &&
          o.normal_degrees < 90))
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
        const Grid all(nodes, kept, o.reach);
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
    const Grid grid(nodes, kept, o.reach);
    const double turn = std::cos(o.turn_degrees*std::numbers::pi/180);
    const double tilt = std::cos(o.normal_degrees*std::numbers::pi/180);
    // pick[2*i+side]: the nearest admissible node behind (0) or ahead (1) of node i.
    std::vector<Index> pick(2*std::size_t(count), none);
    std::vector<float> margin(2*std::size_t(count), 0);
    for (Index i = 0; i < count; ++i) {
        if (!kept[i]) continue;
        const auto& a = nodes[i];
        double best[2]{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
        grid.near(a.position, [&](Index j) {
            if (j == i) return;
            const auto& b = nodes[j];
            double d[3];
            for (int k = 0; k < 3; ++k) d[k] = double(b.position[k])-a.position[k];
            const double square = d[0]*d[0]+d[1]*d[1]+d[2]*d[2];
            if (square > o.reach*o.reach) return;
            const double along = dot(d, a.direction), off = dot(d, a.normal), advance = std::abs(along);
            const double lateral = std::sqrt(std::max(0., square-along*along-off*off));
            if (advance < .3 || std::abs(off) > o.off_plane*advance+o.slack ||
                lateral > o.lateral*advance+o.slack ||
                std::abs(dot(a.direction, b.direction)) < turn || std::abs(dot(a.normal, b.normal)) < tilt)
                return;
            const int side = along > 0;
            auto& chosen = pick[2*std::size_t(i)+side];
            if (square < best[side] || (square == best[side] && j < chosen)) {
                best[side] = square;
                chosen = j;
                const double left = std::min({1-std::abs(off)/(o.off_plane*advance+o.slack),
                                              1-lateral/(o.lateral*advance+o.slack),
                                              (std::abs(dot(a.direction, b.direction))-turn)/(1-turn),
                                              (std::abs(dot(a.normal, b.normal))-tilt)/(1-tilt)});
                margin[2*std::size_t(i)+side] = float(std::clamp(left, 0., 1.));
            }
        });
    }
    // A link needs both picks.
    std::vector<Index> partner(2*std::size_t(count), none);
    std::vector<float> node_trust(count, 1);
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
    if (trust) trust->clear();
    std::vector<char> seen(count, 0);
    std::vector<std::vector<Index>> out;
    for (Index start = 0; start < count; ++start) {
        const auto a = partner[2*std::size_t(start)], b = partner[2*std::size_t(start)+1];
        if (seen[start] || (a == none) == (b == none)) continue; // chain ends have one link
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
        if (chain.size() < 2) continue;
        if (trust) {
            auto& values = trust->emplace_back();
            for (const auto i : chain) values.push_back(node_trust[i]);
        }
        out.push_back(std::move(chain));
    }
    return out;
}

} // namespace wf::flow
