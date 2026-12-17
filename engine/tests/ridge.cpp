#include "wf/ridge.hpp"
#include "../src/workflow/ridge_cost.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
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
        for (const auto& chain : chains)
            for (const auto i : chain)
                check(nodes[i].position[1] == nodes[chain[0]].position[1] &&
                      nodes[i].position[2] == nodes[chain[0]].position[2], "link between fibres");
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
    // Two admissible links compete for the same side. The fourth node is off the sheet.
    {
        RidgeOptions o;
        o.greedy = true;
        const std::vector<RidgeNode> nodes{node(0, 0, 0), node(1.2, -.3, 0), node(1.2, .4, 0), node(1.2, 0, 1)};
        const auto base = ridge_chains(nodes, o);
        check(base == std::vector<std::vector<std::uint32_t>>{{0, 1}}, "greedy fork");
        const auto penalize_first = [&](double extra) {
            int calls = 0;
            auto chains = ridge_chains_cost(nodes, o, [&](std::uint32_t i, std::uint32_t j) {
                check(i == 0 && (j == 1 || j == 2), "penalty on an inadmissible link");
                ++calls;
                return j == 1 ? extra : 0.;
            });
            check(calls == 2, "expected one penalty per admissible link");
            return chains;
        };
        check(penalize_first(0) == base, "zero penalty changed greedy links");
        check(penalize_first(.01) == base, "penalty replaced geometric cost");
        check(penalize_first(1) == std::vector<std::vector<std::uint32_t>>{{0, 2}}, "fork penalty ignored");
        for (double x : {-1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
            reject([&] { penalize_first(x); });
        reject([&] { ridge_chains_cost(nodes, o, {}); });
        o.greedy = false;
        reject([&] { penalize_first(0); });
    }
    // The shortest link blocks two disjoint alternatives on the same two sides.
    // At reward 2*reach=5.2 the pair of alternatives has greater total benefit.
    {
        RidgeOptions o;
        o.greedy = true;
        o.thin = .2;
        const std::vector<RidgeNode> nodes{node(0, 0, 0), node(0, -.5, 0), node(2, 0, 0), node(2, .5, 0)};
        using Chains = std::vector<std::vector<std::uint32_t>>;
        const auto zero = [](auto, auto) { return 0.; };
        check(ridge_chains_cost(nodes, o, zero) == Chains{{0, 2}}, "expected one greedy link");
        const auto best = ridge_chains_global(nodes, o, zero);
        check(best == Chains{{0, 3}, {1, 2}}, "auction failed to reassign the cheapest link");
        int calls = 0;
        const auto penalized = ridge_chains_global(nodes, o, [&](auto i, auto j) {
            check(i < 2 && j >= 2 && !(i == 1 && j == 3), "auction considered an inadmissible link");
            ++calls;
            return i == 0 && j == 2 ? 0. : .75;
        });
        check(calls == 3 && penalized == Chains{{0, 2}}, "auction ignored link penalties");
        check(ridge_chains_global(nodes, o, [](auto, auto) { return 6.; }).empty(), "negative benefit link");
        auto shuffled = nodes;
        std::reverse(shuffled.begin(), shuffled.end());
        shuffled[0].direction[0] = shuffled[2].direction[0] = -1;
        check(shape(shuffled, ridge_chains_global(shuffled, o, zero)) == shape(nodes, best), "auction signs or order");
        reject([&] { ridge_chains_global(nodes, o, {}); });
        reject([&] { ridge_chains_global(nodes, o, [](auto, auto) { return -1.; }); });
        o.greedy = false;
        reject([&] { ridge_chains_global(nodes, o, zero); });
    }
    // Inward-facing ports form a triangle. A single edge is possible.
    {
        RidgeOptions o;
        o.greedy = true;
        o.turn_degrees = 70;
        o.lateral = 1.;
        const float h = std::sqrt(.75f);
        const std::vector<RidgeNode> nodes{
            {{0, 0, 0}, {h, .5f, 0}, {0, 0, 1}, 1},
            {{1, 0, 0}, {-h, .5f, 0}, {0, 0, 1}, 1},
            {{.5f, h, 0}, {0, -1, 0}, {0, 0, 1}, 1}};
        int calls = 0;
        const auto result = ridge_chains_global(nodes, o, [&](auto, auto j) {
            ++calls;
            return j == 2 ? .5 : 0.;
        });
        check(calls == 3 && result == std::vector<std::vector<std::uint32_t>>{{0, 1}}, "auction odd cycle");
    }
    // Compare a four-by-four assignment with all 24 bijections. The graph
    // is complete with positive benefits, so a perfect assignment is optimal.
    {
        RidgeOptions o;
        o.greedy = true;
        o.thin = .01;
        std::vector<RidgeNode> nodes;
        for (int side : {0, 2})
            for (int k = 0; k < 4; ++k) nodes.push_back(node(side, .0625 * k, 0));
        std::mt19937 random(137);
        for (int trial = 0; trial < 64; ++trial) {
            double extra[4][4];
            for (auto& row : extra)
                for (auto& x : row) x = (random() % 1501) / 1000.;
            const auto penalty = [&](unsigned i, unsigned j) { return extra[i][j-4]; };
            const auto cost = [&](unsigned i, unsigned j) {
                const double lateral = std::abs(nodes[i].position[1]-nodes[j].position[1]);
                return std::hypot(2., lateral) * (1. + lateral / (.1 + 2 * o.lateral)) + penalty(i, j);
            };
            std::array<unsigned, 4> p{4,5,6,7};
            double optimum = std::numeric_limits<double>::infinity();
            do {
                double total = 0;
                for (unsigned i = 0; i < 4; ++i) total += cost(i, p[i]);
                optimum = std::min(optimum, total);
            } while (std::next_permutation(p.begin(), p.end()));
            const auto result = ridge_chains_global(nodes, o, penalty);
            check(result.size() == 4, "auction lost a positive-benefit match");
            double total = 0;
            for (const auto& chain : result) {
                check(chain.size() == 2 && chain[0] < 4 && chain[1] >= 4, "auction port capacity");
                total += cost(chain[0], chain[1]);
            }
            check(total <= optimum + 4 * .01 + 1e-5, "auction exceeded epsilon error bound");
        }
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
    // A bridge joins two collinear pieces across a gap of 9 samples, not across one sheet.
    {
        auto nodes = line(0, 0, 0, 20);
        const auto rest = line(0, 0, 28, 50);
        nodes.insert(nodes.end(), rest.begin(), rest.end());
        auto chains = ridge_chains(nodes, tuned);
        check(chains.size() == 1 && chains[0].size() == 42, "bridge across a gap");
        check(ridge_chains_cost(nodes, tuned, [](auto, auto) { return 0.; }) == chains, "zero penalty bridge");
        check(ridge_chains_global(nodes, tuned, [](auto, auto) { return 0.; }) == chains, "auction bridge");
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
        check(ridge_chains_global(nodes, o, [](auto, auto) { return 0.; }) == chains, "auction dedup");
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
        check(ridge_kink_cut(curves, 10, 50) == 1 && curves.size() == 3, "kink cut");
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
