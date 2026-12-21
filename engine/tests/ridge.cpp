#include "wf/ridge.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <numbers>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace wf::flow;

namespace {

void check(bool ok, const std::string& text) {
    if (!ok) throw std::runtime_error(text);
}

// A node on a fibre along X in a sheet with normal Z.
RidgeNode node(double x, double y, double z, float strength = 1) {
    return {{float(x), float(y), float(z)}, {1, 0, 0}, {0, 0, 1}, strength};
}

std::vector<RidgeNode> line(double y, double z, int first, int last) {
    std::vector<RidgeNode> out;
    for (int x = first; x < last; ++x) out.push_back(node(x, y, z));
    return out;
}

// Chains as sorted sets of rounded positions, so that the node order does not matter.
std::set<std::vector<std::array<int,3>>> shape(const std::vector<RidgeNode>& nodes,
                                               const std::vector<std::vector<std::uint32_t>>& chains) {
    std::set<std::vector<std::array<int,3>>> out;
    for (const auto& chain : chains) {
        std::vector<std::array<int,3>> points;
        for (const auto i : chain)
            points.push_back({int(std::lround(4*nodes[i].position[0])), int(std::lround(4*nodes[i].position[1])),
                              int(std::lround(4*nodes[i].position[2]))});
        std::sort(points.begin(), points.end());
        out.insert(points);
    }
    return out;
}

template<class Call> void reject(Call&& call) {
    try { call(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid request accepted");
}

void run() {
    const auto canonical = [](std::vector<std::vector<std::uint32_t>> chains) {
        for (auto& chain : chains)
            if (chain.front() > chain.back()) std::reverse(chain.begin(),chain.end());
        std::sort(chains.begin(),chains.end());
        return chains;
    };
    // One fibre gives one chain in order.
    {
        const auto nodes = line(0, 0, 0, 40);
        const auto chains = ridge_chains(nodes);
        check(chains.size() == 1 && chains[0].size() == 40, "single fibre");
        for (std::size_t i = 1; i < chains[0].size(); ++i)
            check(std::abs(int(chains[0][i])-int(chains[0][i-1])) == 1, "chain order");
    }
    // A straight fibre has full confidence. A small step lowers it only at its two nodes.
    {
        auto nodes = line(0, 0, 0, 40);
        std::vector<std::vector<float>> trust;
        auto chains = ridge_chains(nodes, {}, &trust);
        check(trust.size() == 1 && trust[0].size() == 40, "trust shape");
        for (const float value : trust[0]) check(value == 1, "straight trust");
        for (int x = 20; x < 40; ++x) nodes[x].position[2] = .1f;
        chains = ridge_chains(nodes, {}, &trust);
        check(chains.size() == 1 && chains[0].size() == 40 && trust.size() == 1, "stepped fibre");
        for (std::size_t k = 0; k < 40; ++k) {
            const bool at_step = chains[0][k] == 19 || chains[0][k] == 20;
            check(at_step ? trust[0][k] > .4f && trust[0][k] < .6f : trust[0][k] == 1, "step trust");
        }
    }
    // Fibres on neighbouring sheets and neighbouring lanes never link.
    {
        auto nodes = line(0, 0, 0, 40);
        for (const auto& extra : {line(0, 1.5, 0, 40), line(2, 0, 0, 40), line(0, -1.5, 3, 37)})
            nodes.insert(nodes.end(), extra.begin(), extra.end());
        const auto chains = ridge_chains(nodes);
        check(chains.size() == 4, "neighbouring fibres");
        std::vector<std::vector<std::uint32_t>> expected;
        std::uint32_t first = 0;
        for (auto length : {40u,40u,40u,34u}) {
            auto& chain = expected.emplace_back(length);
            std::iota(chain.begin(),chain.end(),first);
            first += length;
        }
        check(canonical(chains)==expected, "incomplete neighbouring fibres");
        for (const auto& chain : chains)
            for (const auto i : chain)
                check(nodes[i].position[1] == nodes[chain[0]].position[1] &&
                      nodes[i].position[2] == nodes[chain[0]].position[2], "link between fibres");
    }
    for (bool greedy : {false,true}) {
        RidgeOptions o;
        o.greedy = greedy;
        o.thin = 0;
        o.reach = 1;
        // After the central pair matches, only greedy selection reconsiders the outer pair.
        const std::vector<RidgeNode> competitors{node(0,0,0), node(1,0,0), node(0,.2,0), node(1,-.2,0)};
        RidgeOptions competition = o;
        competition.reach = 1.5;
        std::vector<std::vector<std::uint32_t>> expected{{0,1}};
        if (greedy) expected.push_back({2,3});
        check(canonical(ridge_chains(competitors,competition))==expected, "asymmetric picks");
        if (!greedy) {
            std::array<int,3> order{0,1,2};
            const RidgeNode points[]{node(0,0,0),node(1,0,0),node(1,-0x1p-28,0)};
            do {
                const RidgeNode permuted[]{points[order[0]],points[order[1]],points[order[2]]};
                const auto links = ridge_chains(permuted,competition);
                check(links.size()==1 && links[0].size()==2 &&
                      order[links[0][0]]+order[links[0][1]]==1, "rounded nearest neighbour");
            } while (std::next_permutation(order.begin(),order.end()));
        }
        competition.turn_degrees = competition.normal_degrees = .01;
        for (float sign : {-1.f,1.f}) {
            auto bridge = competition;
            bridge.bridge_reach = 5;
            bridge.bridge_turn_degrees = bridge.bridge_kink_degrees = 1e-7;
            std::vector<RidgeNode> parts;
            for (int v : {0,1,4,5}) {
                auto n = node(v,v,0);
                n.direction[0] = n.direction[1] = .70710677f * (v < 4 ? 1.f : sign);
                parts.push_back(n);
            }
            for (int order=0;order<2;++order) {
                std::vector<std::vector<float>> trust;
                const auto links = ridge_chains(parts,bridge,&trust);
                const float weight = float(1 - std::sqrt(18.)/10);
                check(links.size()==1 && links[0].size()==4 &&
                      trust==std::vector<std::vector<float>>{{1,weight,weight,1}},
                      "straight diagonal bridge confidence");
                std::reverse(parts.begin(),parts.end());
            }
            parts[2].position[1] += .001f;
            parts[3].position[1] += .001f;
            auto wide = bridge;
            wide.bridge_turn_degrees = 45;
            check(ridge_chains(parts,wide).size()==2, "excessive bridge kink accepted");
            wide.bridge_kink_degrees = 40;
            check(ridge_chains(parts,wide).size()==1, "valid oblique bridge rejected");
            wide.bridge_turn_degrees = 1e-7;
            check(ridge_chains(parts,wide).size()==2, "excessive chord mismatch accepted");
            parts[2].position[1] = 4;
            check(ridge_chains(parts,wide).size()==2, "excessive bridge turn accepted");
            const float eps = 0x1p-60f;
            parts[0].position[0] = parts[0].position[1] = -1;
            parts[1].position[0] = eps;
            parts[1].position[1] = 0;
            parts[3].position[1] = 5;
            wide.bridge_reach = 6;
            for (int order=0;order<2;++order) {
                wide.bridge_turn_degrees = 1e-18;
                check(ridge_chains(parts,wide).size()==2, "lost sub-ulp bridge turn");
                // Relative to the diagonal the tail turns clockwise and the chord counterclockwise.
                const long double arc = std::atan2(eps,2.L+eps) + 2*std::atan2(eps,8.L-eps);
                for (double degrees : {5e-17,1e-15}) {
                    wide.bridge_turn_degrees = degrees;
                    const auto ratio = std::sin(arc/2)/std::sin(degrees*std::numbers::pi_v<long double>/360);
                    const float expected_weight = float(std::min(1-ratio*ratio,1-std::sqrt(32.L)/12));
                    std::vector<std::vector<float>> trust;
                    const auto links = ridge_chains(parts,wide,&trust);
                    check(links.size()==1 && links[0].size()==4 &&
                          trust==std::vector<std::vector<float>>{{1,expected_weight,expected_weight,1}},
                          "sub-ulp bridge confidence");
                }
                std::reverse(parts.begin(),parts.end());
            }
        }
        {
            auto bridge = o;
            bridge.reach = 1.1;
            bridge.bridge_reach = 2;
            const float dy = 0x1p-30f;
            std::vector<RidgeNode> parts{node(-1,0,0),node(0,0,0),node(1.5,dy,0),node(2.5,dy,0)};
            for (int order=0;order<2;++order) {
                bridge.bridge_kink_degrees = 1e-10;
                check(ridge_chains(parts,bridge).size()==2, "rounded long gap suppresses kink");
                for (double degrees : {4e-8,1e-6}) {
                    bridge.bridge_kink_degrees = degrees;
                    const auto ratio = std::sin(std::atan2(dy,1.5L)/2) /
                                       std::sin(degrees*std::numbers::pi_v<long double>/360);
                    const float weight = float(std::min(1-ratio*ratio,.625L));
                    std::vector<std::vector<float>> trust;
                    const auto links = ridge_chains(parts,bridge,&trust);
                    check(links.size()==1 && trust==std::vector<std::vector<float>>{{1,weight,weight,1}},
                          "rounded long gap confidence");
                }
                bridge.bridge_turn_degrees = 1e-10;
                check(ridge_chains(parts,bridge).size()==2, "rounded long gap suppresses arc");
                bridge.bridge_turn_degrees = o.bridge_turn_degrees;
                std::reverse(parts.begin(),parts.end());
            }
            parts[0].position[1] = -dy;
            parts[2].position[1] = 0;
            bridge.bridge_kink_degrees = bridge.bridge_turn_degrees = 1e-10;
            check(ridge_chains(parts,bridge).size()==1, "exact short gap rejected");
        }
        for (bool normal : {false,true}) for (float sign : {-1.f,1.f}) {
            auto pair = line(0,0,0,2);
            if (!normal) pair[1].position[1] = 1;
            for (auto& item : pair) {
                if (normal) item.normal[1] = item.normal[2] = .70710677f;
                else item.direction[0] = item.direction[1] = .70710677f;
            }
            auto* axis = normal ? pair[1].normal : pair[1].direction;
            for (int k=0;k<3;++k) axis[k] *= sign;
            for (int order=0;order<2;++order) {
                std::vector<std::vector<float>> trust;
                const auto links = ridge_chains(pair,competition,&trust);
                check(links.size()==1 && links[0].size()==2 &&
                      trust==std::vector<std::vector<float>>{{1,1}}, "straight diagonal confidence");
                std::reverse(pair.begin(),pair.end());
            }
            axis[1] += .001f;
            check(ridge_chains(pair,competition).empty(), "excessive angle accepted");
        }
        for (double dy : {0.,0x1p-28}) {
            std::vector<RidgeNode> nodes{node(0,0,0), node(1,dy,0)};
            auto parts = line(0,0,0,3);
            const auto rest = line(dy,0,6,9);
            parts.insert(parts.end(), rest.begin(), rest.end());
            auto bridges = o;
            bridges.bridge_reach = 4;
            for (int order=0; order<2; ++order) {
                check(ridge_chains(nodes,o).size()==(dy==0 ? 1u : 0u), "exact ridge reach");
                check(ridge_chains(parts,bridges).size()==(dy==0 ? 1u : 2u), "exact bridge reach");
                std::reverse(nodes.begin(), nodes.end());
                std::reverse(parts.begin(), parts.end());
            }
        }
    }
    // A gap wider than the reach ends the fibre. No link bridges it.
    {
        auto nodes = line(0, 0, 0, 20);
        const auto rest = line(0, 0, 23, 40);
        nodes.insert(nodes.end(), rest.begin(), rest.end());
        const auto chains = ridge_chains(nodes);
        check(chains.size() == 2 && chains[0].size()+chains[1].size() == 37, "gap");
    }
    // A fibre that leaves the sheet plane ends there: 0.5 samples along the normal in one step.
    {
        auto nodes = line(0, 0, 0, 20);
        for (int x = 20; x < 40; ++x) nodes.push_back(node(x, 0, .5));
        check(ridge_chains(nodes).size() == 2, "off-plane step");
        // A slope of 0.05 per sample stays one fibre.
        std::vector<RidgeNode> slope;
        for (int x = 0; x < 40; ++x) slope.push_back(node(x, 0, .05*x));
        check(ridge_chains(slope).size() == 1, "gentle slope");
    }
    // A turn of the direction or of the normal beyond its limit ends the fibre.
    {
        auto nodes = line(0, 0, 0, 40);
        for (int x = 20; x < 40; ++x) {
            nodes[x].normal[0] = 0; nodes[x].normal[1] = float(std::sin(.5)); nodes[x].normal[2] = float(std::cos(.5));
        }
        check(ridge_chains(nodes).size() == 2, "normal turn");
    }
    // Thinning keeps the stronger of two nodes that nearly coincide.
    {
        auto nodes = line(0, 0, 0, 40);
        nodes.push_back(node(10.2, .1, 0, .5f));
        const auto chains = ridge_chains(nodes);
        check(chains.size() == 1 && chains[0].size() == 40, "thinning");
        for (const auto i : chains[0]) check(i != 40, "weaker node kept");
    }
    // The chains do not depend on the order of the nodes. Signs of the axes are arbitrary.
    {
        std::vector<RidgeNode> nodes;
        std::mt19937 random(7);
        std::uniform_real_distribution<double> jitter(-.05, .05);
        for (int lane = 0; lane < 6; ++lane)
            for (int layer = 0; layer < 4; ++layer)
                for (int x = 0; x < 60; ++x)
                    if ((x+7*lane+3*layer)%23 > 2) // gaps of three nodes
                        nodes.push_back(node(x+jitter(random), 3*lane+jitter(random), 2.5*layer+jitter(random),
                                             float(1+jitter(random))));
        const auto expected = shape(nodes, ridge_chains(nodes));
        check(expected.size() > 24, "fixture chains");
        auto mixed = nodes;
        std::shuffle(mixed.begin(), mixed.end(), random);
        for (std::size_t i = 0; i < mixed.size(); i += 2)
            for (int d = 0; d < 3; ++d) {
                mixed[i].direction[d] *= -1;
                if (i%3 == 0) mixed[i].normal[d] *= -1;
            }
        check(shape(mixed, ridge_chains(mixed)) == expected, "node order changes the chains");
    }
    // The tuned options of the fibre stream: greedy links, lateral thinning, dedup and bridges.
    RidgeOptions tuned;
    tuned.greedy = true;
    tuned.reach = 3.5;
    tuned.lateral = .5;
    tuned.off_plane = .2;
    tuned.turn_degrees = 35;
    tuned.normal_degrees = 30;
    tuned.thin_lateral = 1.5;
    tuned.dedup = 2;
    tuned.bridge_reach = 24;
    tuned.bridge_turn_degrees = 45;
    tuned.bridge_lateral = .6;
    tuned.bridge_off_plane = .3;
    tuned.bridge_slack = 2;
    tuned.bridge_tail = 12;
    tuned.bridge_normal_degrees = 89;
    // Greedy links follow one fibre in order, as the mutual picks do.
    {
        RidgeOptions o;
        o.greedy = true;
        const auto nodes = line(0, 0, 0, 40);
        const auto chains = ridge_chains(nodes, o);
        check(chains.size() == 1 && chains[0].size() == 40, "greedy single fibre");
    }
    // An exact offset limit must not hide a smaller angular margin.
    for (bool greedy : {false, true}) {
        auto nodes = line(0, 0, 0, 2);
        nodes[1].normal[1] = .28f;
        nodes[1].normal[2] = .96f;
        RidgeOptions o;
        o.greedy = greedy;
        o.slack = o.off_plane = o.lateral = 0;
        std::vector<std::vector<float>> trust;
        const auto chains = ridge_chains(nodes, o, &trust);
        check(chains.size() == 1 && trust.size() == 1 && trust.front().size() == 2 &&
              trust[0][0] > .33f && trust[0][0] < .34f && trust[0][1] == trust[0][0],
              "exact offset limits lost angular confidence");
        nodes = line(0, 0, 0, 2);
        nodes[1].position[1] = 1;
        for (auto& n : nodes) n.direction[0] = n.direction[1] = .70710677f;
        const auto diagonal = ridge_chains(nodes, o, &trust);
        check(diagonal.size() == 1 && diagonal[0].size() == 2 && trust.size() == 1 &&
              trust[0].size() == 2 && std::isfinite(trust[0][0]) && std::isfinite(trust[0][1]),
              "exact diagonal rejected at zero lateral limit");
        nodes[1].position[1] = std::nextafter(1.f, 2.f);
        check(ridge_chains(nodes, o).empty(), "lateral displacement accepted at zero limit");
        nodes[1].position[1] = 1;
        nodes[0].position[0] = 0x1p-60f;
        for (bool normal : {false, true}) {
            if (normal) for (auto& n : nodes) {
                n.normal[0] = .70710677f;
                n.normal[1] = -.70710677f;
                n.normal[2] = 0;
            }
            for (double slack : {0., 0x1p-62, 0x1p-58, 0x1p-44}) {
                o.slack = slack;
                for (int order = 0; order < 2; ++order) {
                    const auto links = ridge_chains(nodes, o, &trust);
                    check(links.size() == (slack > 0x1p-60 ? 1u : 0u), "incorrect diagonal link margin");
                    if (!normal && !links.empty()) {
                        const float expected = float(1 - 0x1p-60 / slack / std::sqrt(2.));
                        check(trust == std::vector<std::vector<float>>{{expected, expected}},
                              "lost diagonal lateral confidence");
                    }
                    std::swap(nodes[0], nodes[1]);
                }
            }
        }
    }
    // The small endpoint disappears from the rounded diagonal difference.
    for (bool greedy : {false, true}) {
        constexpr float c = .70710677f;
        std::vector<RidgeNode> nodes{{{0x1p-60f, 0, 0}, {c, c, 0}, {c, -c, 0}, 1},
                                     {{1, 1, 0}, {c, c, 0}, {c, -c, 0}, 1}};
        RidgeOptions o;
        o.greedy = greedy;
        o.off_plane = o.lateral = 0;
        for (double factor : {1., 2.}) {
            o.slack = double(c) * 0x1p-60 * factor;
            for (int order = 0; order < 2; ++order) {
                std::vector<std::vector<float>> trust;
                const auto chains = ridge_chains(nodes, o, &trust);
                const float expected = factor == 1 ? 0.f : .5f;
                check(chains.size() == 1 && trust == std::vector<std::vector<float>>{{expected, expected}},
                      "lost diagonal normal confidence");
                std::swap(nodes[0], nodes[1]);
            }
        }
    }
    // The weak node lies 0.4625 along and 0.98125 across the stronger one.
    for (double shift : {0., .125}) {
        RidgeOptions o;
        o.reach = o.thin_lateral = 1;
        o.thin = 0;
        std::vector<RidgeNode> nodes{node(.96875+shift, 2, 1, .5f),
                                     node(.5+shift, 1.375, 1),
                                     node(2.03125+shift, 1.78125, 1)};
        for (auto& n : nodes) {
            n.direction[0] = .6f;
            n.direction[1] = .8f;
        }
        check(ridge_chains(std::span(nodes).first(2), o).size() == 1, "unlinked thinning control");
        check(ridge_chains(nodes, o).empty(), "lateral thinning depends on grid translation");
    }
    // A parallel track 0.6 samples beside a fibre is thinned away laterally: one chain.
    {
        auto nodes = line(0, 0, 0, 40);
        for (int x = 0; x < 40; ++x) nodes.push_back(node(x+.3, .6, 0, .9f));
        RidgeOptions o;
        o.greedy = true;
        o.thin_lateral = 1;
        const auto chains = ridge_chains(nodes, o);
        check(chains.size() == 1 && chains[0].size() == 40, "lateral thinning");
        for (const auto i : chains[0]) check(i < 40, "weaker track kept");
    }
    for (bool greedy : {false, true}) {
        auto o = tuned;
        o.greedy = greedy;
        o.bridge_slack = o.bridge_lateral = o.bridge_off_plane = 0;
        auto nodes = line(0, 0, -10, 1);
        auto right = line(0, 0, 6, 17);
        nodes.insert(nodes.end(), right.begin(), right.end());
        for (auto& n : nodes) {
            n.position[1] = n.position[0];
            n.direction[0] = n.direction[1] = .70710677f;
        }
        check(ridge_chains(nodes, o).size() == 1, "exact diagonal bridge rejected");
        nodes[10].position[0] = 0x1p-60f;
        const auto check_margin = [&](bool normal) {
            for (double slack : {0., 0x1p-62, 0x1p-58, 0x1p-44}) {
                o.bridge_reach = slack == 0x1p-44 ? 1e6 : tuned.bridge_reach;
                o.bridge_slack = slack;
                for (int order = 0; order < 2; ++order) {
                    std::vector<std::vector<float>> trust;
                    const auto chains = ridge_chains(nodes, o, &trust);
                    check(chains.size() == (slack > 0x1p-60 ? 1u : 2u), "incorrect diagonal bridge margin");
                    if (chains.size() == 1) {
                        // The left tangent spans nine diagonal steps and the gap spans six.
                        const double scale = normal ? 1. : 1. + 6. / 9.;
                        const float expected = float(1 - scale * 0x1p-60 / slack / std::sqrt(2.));
                        check(trust.size() == 1 && trust[0].size() == 22 && trust[0][10] == expected &&
                              trust[0][11] == expected, "lost diagonal bridge confidence");
                    }
                    std::reverse(nodes.begin(), nodes.end());
                }
            }
            o.bridge_slack = 0;
        };
        check_margin(false);
        for (auto& n : nodes) {
            n.normal[0] = .70710677f;
            n.normal[1] = -.70710677f;
            n.normal[2] = 0;
        }
        check_margin(true);
        nodes[10].position[0] = 0;
        check(ridge_chains(nodes, o).size() == 1, "exact in-plane bridge rejected");
    }
    // The exact displacement can straddle the limit even when both round to the same double.
    for (bool greedy : {false, true}) for (int axis : {1, 2}) {
        auto o = tuned;
        o.greedy = greedy;
        o.bridge_reach = 8;
        o.lateral = o.off_plane = o.bridge_lateral = o.bridge_off_plane = 0;
        for (float slack : {0x1p-62f, 0x1p-58f}) for (float delta : {-0x1p-120f, 0.f, 0x1p-120f}) {
            o.slack = o.bridge_slack = slack;
            auto link = line(0, 0, 0, 2);
            link[0].position[axis] = delta;
            link[1].position[axis] = slack;
            auto left = line(0, 0, -9, 2);
            auto right = line(0, 0, 7, 18);
            for (auto& n : left) n.position[axis] = delta;
            for (auto& n : right) n.position[axis] = slack;
            left.insert(left.end(), right.begin(), right.end());
            for (int order = 0; order < 2; ++order) {
                std::vector<std::vector<float>> trust;
                const auto links = ridge_chains(link, o, &trust);
                check(links.size() == (delta < 0 ? 0u : 1u), "rounded link boundary");
                const float expected = delta / slack;
                if (delta >= 0)
                    check(trust == std::vector<std::vector<float>>{{expected, expected}}, "rounded link confidence");
                const auto bridges = ridge_chains(left, o, &trust);
                check(bridges.size() == (delta < 0 ? 2u : 1u), "rounded bridge boundary");
                if (delta >= 0)
                    check(trust.size() == 1 && trust[0].size() == 22 && trust[0][10] == expected &&
                          trust[0][11] == expected, "rounded bridge confidence");
                std::reverse(link.begin(), link.end());
                std::reverse(left.begin(), left.end());
            }
        }
    }
    // The slope product, slack and endpoint differences can all round away at the boundary.
    for (bool greedy : {false, true}) for (int axis : {1, 2}) {
        RidgeOptions o;
        o.greedy = greedy;
        o.lateral = o.off_plane = .25;
        o.slack = 0x1p-58;
        o.bridge_reach = 8;
        o.bridge_turn_degrees = 80;
        o.bridge_lateral = o.bridge_off_plane = .6;
        o.bridge_slack = 0x1p-53; // Binary64 .6 times 5 is exactly 3 - 2^-53 before rounding.
        for (bool axial : {false, true}) for (float delta : {-0x1p-59f, 0.f, 0x1p-59f}) {
            auto link = line(0, 0, 0, 2);
            link[0].position[axis] = -0x1p-58f + (axial ? 0.f : delta);
            link[0].position[0] = axial ? -delta : 0.f;
            link[1].position[axis] = .25f;
            auto left = line(0, 0, -10, 1);
            auto right = line(0, 0, 4, 15);
            if (axial) left.back().position[0] = -delta;
            else for (auto& n : left) n.position[axis] = delta;
            for (auto& n : right) n.position[axis] = 3;
            left.insert(left.end(), right.begin(), right.end());
            for (int order = 0; order < 2; ++order) {
                std::vector<std::vector<float>> trust;
                check(ridge_chains(link, o, &trust).size() == (delta < 0 ? 0u : 1u), "link slope boundary");
                const float expected = axial ? delta : 4 * delta;
                if (delta >= 0)
                    check(trust == std::vector<std::vector<float>>{{expected, expected}}, "link slope confidence");
                check(ridge_chains(left, o, &trust).size() == (delta < 0 ? 2u : 1u), "bridge slope boundary");
                // At (4,3), the gap derivatives are 4/5 and 3/5. Higher orders are below a float ulp.
                const float bridge_share = float((axial ? .48 : .64) * delta / 3);
                if (delta >= 0)
                    check(trust.size() == 1 && trust[0].size() == 22 && trust[0][10] == bridge_share &&
                          trust[0][11] == bridge_share, "bridge slope confidence");
                std::reverse(link.begin(), link.end());
                std::reverse(left.begin(), left.end());
            }
        }
    }
    // A bridge joins two collinear pieces across a gap of 9 samples, not across one sheet.
    {
        auto nodes = line(0, 0, 0, 20);
        const auto rest = line(0, 0, 28, 50);
        nodes.insert(nodes.end(), rest.begin(), rest.end());
        auto chains = ridge_chains(nodes, tuned);
        check(chains.size() == 1 && chains[0].size() == 42, "bridge across a gap");
        for (std::size_t k = 1; k < chains[0].size(); ++k)
            check(std::abs(nodes[chains[0][k]].position[0]-nodes[chains[0][k-1]].position[0]) <= 9.01f, "bridge order");
        auto sheets = line(0, 0, 0, 20);
        const auto above = line(0, 11, 28, 50);  // next sheet along the normal Z
        sheets.insert(sheets.end(), above.begin(), above.end());
        check(ridge_chains(sheets, tuned).size() == 2, "bridge across a sheet");
        auto beside = line(0, 0, 0, 20);
        const auto lane = line(14, 0, 28, 50);  // a lane 14 samples aside, beyond 0.6 of the gap plus 2
        beside.insert(beside.end(), lane.begin(), lane.end());
        check(ridge_chains(beside, tuned).size() == 2, "bridge across lanes");
    }
    // Dedup splits a duplicate track that overlaps a longer chain, and a bridge joins what is left.
    {
        auto nodes = line(0, 0, 0, 60);
        for (int x = 40; x < 90; ++x) nodes.push_back(node(x, 3, 0));  // overlaps x 40..59 three samples aside
        RidgeOptions o = tuned;
        o.bridge_reach = 0;
        o.dedup = 4;
        const auto chains = ridge_chains(nodes, o);
        std::size_t covered = 0;
        for (const auto& chain : chains) covered += chain.size();
        check(chains.size() == 2 && covered < 110, "dedup");
    }
    // The tuned chains do not depend on the order of the nodes or the signs of the axes.
    {
        std::vector<RidgeNode> nodes;
        std::mt19937 random(11);
        std::uniform_real_distribution<double> jitter(-.05, .05);
        for (int lane = 0; lane < 6; ++lane)
            for (int layer = 0; layer < 4; ++layer)
                for (int x = 0; x < 60; ++x)
                    if ((x+7*lane+3*layer)%23 > 2)
                        nodes.push_back(node(x+jitter(random), 7*lane+jitter(random), 11*layer+jitter(random),
                                             float(1+jitter(random))));
        const auto expected = shape(nodes, ridge_chains(nodes, tuned));
        check(expected.size() == 24, "tuned fixture chains");
        auto mixed = nodes;
        std::shuffle(mixed.begin(), mixed.end(), random);
        for (std::size_t i = 0; i < mixed.size(); i += 2)
            for (int d = 0; d < 3; ++d) {
                mixed[i].direction[d] *= -1;
                if (i%3 == 0) mixed[i].normal[d] *= -1;
            }
        check(shape(mixed, ridge_chains(mixed, tuned)) == expected, "node order changes the tuned chains");
    }
    // The kink cut splits an L-shaped curve once and leaves a straight one.
    {
        std::vector<QualCurve> curves(2);
        for (int x = 0; x <= 100; ++x) curves[0].points.push_back({double(x), 0, 0});
        for (int y = 1; y <= 100; ++y) curves[0].points.push_back({100, double(y), 0});
        for (int x = 0; x <= 200; ++x) curves[1].points.push_back({double(x), 50, 0});
        auto tracked = curves;
        std::vector<std::size_t> offsets{0,201};
        check(ridge_kink_cut(curves, 10, 50) == 1 && curves.size() == 3, "kink cut");
        check(detail::ridge_kink_cut(tracked, 10, 50, 0, offsets)==1 &&
              offsets==std::vector<std::size_t>{0,101,201}, "kink cut point offsets");
    }
    // The consensus cut: fibres on sheets 11 apart with crossing fibres. A fibre that moves
    // to the next sheet halfway is cut there. Without the move nothing is cut.
    {
        const auto scene = [](bool jump) {
            std::vector<QualCurve> curves;
            for (int sheet = 0; sheet < 4; ++sheet) {
                for (int lane = 0; lane < 6; ++lane) {
                    QualCurve along{0, {}};
                    for (int t = 0; t <= 200; ++t) along.points.push_back({double(t), 8.*lane, 11.*sheet});
                    curves.push_back(along);
                }
                for (int lane = 0; lane < 25; ++lane) {
                    QualCurve across{1, {}};
                    for (int t = -10; t <= 50; ++t) across.points.push_back({8.*lane+4, double(t), 11.*sheet+3});
                    curves.push_back(across);
                }
            }
            if (jump) {
                QualCurve jumper{0, {}};
                for (int t = 0; t <= 200; ++t) jumper.points.push_back({double(t), 20, t < 100 ? 11. : 22.});
                curves.push_back(jumper);
            }
            return curves;
        };
        RidgeConsensus o;
        o.spacing = 11;
        auto clean = scene(false);
        check(ridge_consensus_cut(clean, o) == 0, "consensus cut on clean sheets");
        auto jumped = scene(true);
        auto tracked = jumped;
        std::vector<Vec> original;
        std::vector<std::size_t> offsets;
        for (const auto& curve : tracked) {
            offsets.push_back(original.size());
            original.insert(original.end(), curve.points.begin(), curve.points.end());
        }
        check(detail::ridge_consensus_cut(tracked, o, offsets)==1 && offsets.size()==tracked.size(),
              "consensus cut offsets");
        for (std::size_t c=0; c<tracked.size(); ++c)
            for (std::size_t i=0; i<tracked[c].points.size(); ++i)
                check(tracked[c].points[i]==original.at(offsets[c]+i), "consensus point offset");
        check(ridge_consensus_cut(jumped, o) == 1, "consensus cut misses a sheet jump");
        // The cut does not depend on the order of the curves or their direction.
        auto mixed = scene(true);
        std::reverse(mixed.begin(), mixed.end());
        for (std::size_t c = 0; c < mixed.size(); c += 2) std::reverse(mixed[c].points.begin(), mixed[c].points.end());
        check(ridge_consensus_cut(mixed, o) == 1, "consensus cut depends on the curve order");
        bool split = true;
        for (const auto& curve : jumped)
            if (curve.family == 0 && curve.points.front()[1] == 20 && curve.points.front()[2] != curve.points.back()[2])
                split = false;
        check(split, "jumper not split");

        // Zero drop splits a jumped curve cleanly without deleting any vertices.
        auto zero_drop = scene(true);
        RidgeConsensus zd = o;
        zd.drop = 0;
        check(ridge_consensus_cut(zero_drop, zd) == 1, "consensus zero-drop cuts");
        std::size_t jumper_pts = 0;
        for (const auto& curve : zero_drop)
            if (curve.family == 0 && curve.points.front()[1] == 20) jumper_pts += curve.points.size();
        check(jumper_pts == 201, "zero-drop consensus deleted points");
    }
    // Curved concentric scroll consensus: >90 deg inner-core bend with fragmented neighbours has 0 false cuts.
    {
        const auto curved_scene = [](bool with_jump) {
            std::vector<QualCurve> curves;
            const double radii[4]{13., 24., 35., 46.};
            for (int si = 0; si < 4; ++si) {
                const double r = radii[si];
                const double rh = r + 2.0;
                const int npts = int(std::ceil(3.1 * rh));
                for (int zi = 0; zi < 9; ++zi) {
                    const double zv = 10. + zi * 12.5;
                    const std::vector<std::pair<int, int>> segs = (zi % 2 == 1)
                        ? std::vector<std::pair<int, int>>{{0, npts / 2 - 4}, {npts / 2 + 4, npts}}
                        : std::vector<std::pair<int, int>>{{0, npts}};
                    for (const auto& [a, b] : segs) {
                        QualCurve h{1, {}};
                        for (int k = a; k < b; ++k) {
                            const double th = 3.1 * double(k) / double(npts - 1);
                            h.points.push_back({rh * std::cos(th), rh * std::sin(th), zv});
                        }
                        curves.push_back(std::move(h));
                    }
                }
                for (int ti = 0; ti < 16; ++ti) {
                    const double tv = 0.1 + ti * 2.9 / 15.;
                    QualCurve v{0, {}};
                    for (int z = 4; z <= 116; ++z)
                        v.points.push_back({r * std::cos(tv), r * std::sin(tv), double(z)});
                    curves.push_back(std::move(v));
                }
            }
            if (with_jump) {
                QualCurve j{1, {}};
                for (int k = 0; k < 80; ++k) {
                    const double th = 3.1 * double(k) / 79.;
                    const double r = 26. + 11. * std::clamp((th - 1.35) / 0.35, 0., 1.);
                    j.points.push_back({r * std::cos(th), r * std::sin(th), 60.});
                }
                curves.push_back(std::move(j));
            }
            return curves;
        };
        RidgeConsensus o;
        o.spacing = 11.;
        o.passes = 3;
        auto clean = curved_scene(false);
        check(ridge_consensus_cut(clean, o) == 0, "curved inner-core false consensus cuts");
        auto jumped = curved_scene(true);
        check(ridge_consensus_cut(jumped, o) == 1, "curved inner-core consensus misses jump");
    }
    // Equal-strength closed greedy loop is invariant to node permutation and rotation.
    {
        std::vector<RidgeNode> loop;
        for (int k = 0; k < 24; ++k) {
            const double th = 2.0 * std::numbers::pi * double(k) / 24.0;
            loop.push_back({{float(10.0 * std::cos(th)), float(10.0 * std::sin(th)), 0.f},
                            {float(-std::sin(th)), float(std::cos(th)), 0.f},
                            {0.f, 0.f, 1.f},
                            1.0f});
        }
        RidgeOptions o = tuned;
        const auto base = shape(loop, ridge_chains(loop, o));
        check(base.size() == 1, "closed loop chain");
        auto perm = loop;
        std::reverse(perm.begin(), perm.end());
        std::rotate(perm.begin(), perm.begin() + 7, perm.end());
        check(shape(perm, ridge_chains(perm, o)) == base, "greedy loop order invariance");
    }
    // Bridge propagates confidence into trust, accepts Darboux circular arcs, and rejects sheet jumps.
    {
        std::vector<RidgeNode> arc;
        const double R = 42.0;
        for (int k = 0; k < 56; ++k) {
            if (k >= 20 && k < 36) continue; // ~16-sample curved gap on R=42 (chord sagitta ~3.05 samples)
            const double th = double(k) / R;
            arc.push_back({{float(R * std::cos(th)), float(R * std::sin(th)), 20.f},
                           {float(-std::sin(th)), float(std::cos(th)), 0.f},
                           {float(std::cos(th)), float(std::sin(th)), 0.f},
                           1.0f});
        }
        RidgeOptions o;
        o.greedy = true;
        o.reach = 3.5;
        o.lateral = .5;
        o.off_plane = .2;
        o.turn_degrees = 35;
        o.normal_degrees = 30;
        o.bridge_reach = 24;
        o.bridge_turn_degrees = 45;
        o.bridge_lateral = .35;
        o.bridge_off_plane = .15;
        o.bridge_slack = 1.2;
        o.bridge_tail = 8;
        o.bridge_normal_degrees = 55;
        o.bridge_kink_degrees = 40;
        std::vector<std::vector<float>> trust;
        const auto ch = ridge_chains(arc, o, &trust);
        check(ch.size() == 1 && !trust.empty(), "Darboux curved bridge");
        float min_t = 1.0f;
        for (float v : trust[0]) min_t = std::min(min_t, v);
        check(min_t > 0.f && min_t < 1.f, "bridge trust propagation");
        // Adding a +11 radial sheet step across the same gap must fail bridge admission.
        auto cross_sheet = arc;
        for (std::size_t i = 20; i < cross_sheet.size(); ++i) {
            const double th = double(i + 16) / R;
            cross_sheet[i].position[0] = float((R + 11.0) * std::cos(th));
            cross_sheet[i].position[1] = float((R + 11.0) * std::sin(th));
        }
        check(ridge_chains(cross_sheet, o).size() == 2, "Darboux cross-sheet bridge reject");
    }
    // Anisotropic dedup preserves adjacent compressed sheets and collinear continuations across gaps.
    {
        RidgeOptions o;
        o.greedy = true;
        o.reach = 3.5;
        o.lateral = .5;
        o.off_plane = .2;
        o.turn_degrees = 35;
        o.normal_degrees = 30;
        o.thin_lateral = 1.5;
        o.dedup = 2.0;
        o.bridge_reach = 20;
        o.bridge_turn_degrees = 40;
        o.bridge_tail = 8;
        o.bridge_normal_degrees = 45;
        auto compressed = line(0, 0, 0, 25);
        for (int x = 0; x < 25; ++x)
            compressed.push_back(node(x, 0, 1.6f, 0.8f)); // adjacent sheet 1.6 samples along normal (> thin_lateral 1.5)
        check(ridge_chains(compressed, o).size() == 2, "anisotropic dedup preserves adjacent sheet");

        // Collinear track across a 5-sample gap (less than reach=3.5 won't auto-link; bridged across dedup boundary)
        std::vector<RidgeNode> collinear;
        for (int x = 0; x < 20; ++x) collinear.push_back(node(x, 0, 0, 1.f));
        for (int x = 25; x < 45; ++x) collinear.push_back(node(x, 0, 0, 0.9f));
        check(ridge_chains(collinear, o).size() == 1, "collinear tips bridged cleanly");
    }
    check(ridge_chains({}).empty(), "empty input");
    reject([] { RidgeOptions o; o.bridge_reach = 10; o.bridge_turn_degrees = 95; ridge_chains(std::vector<RidgeNode>{}, o); });
    reject([] { RidgeOptions o; o.reach = 0; ridge_chains(std::vector<RidgeNode>{}, o); });
    reject([] { RidgeOptions o; o.thin = 3; ridge_chains(std::vector<RidgeNode>{}, o); });
    reject([] {
        auto nodes = line(0, 0, 0, 3);
        nodes[1].position[0] = std::nanf("");
        ridge_chains(nodes);
    });
}

} // namespace

int main() try {
    run();
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
