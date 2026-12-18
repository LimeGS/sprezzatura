#include "index.hpp"

#include <set>

namespace fq {
namespace {
// Count a sample once per neighbouring tree, including paths split by cropping.
std::vector<size_t> identities(const Curves& curves, const Index& ref, double radius) {
    std::map<std::string, size_t> names;
    std::vector<size_t> ids;
    for (const auto& c : curves)
        ids.push_back(names.emplace(c.tree.value_or(c.id), names.size()).first->second);
    std::vector<size_t> parent(names.size()), total(names.size());
    std::iota(parent.begin(), parent.end(), size_t{0});
    auto root = [&](size_t i) {
        while (parent[i] != i) i = parent[i] = parent[parent[i]];
        return i;
    };
    std::map<std::pair<size_t,size_t>, size_t> overlap;
    for (size_t i = 0; i < ref.xyz.size(); ++i) {
        const size_t a = ids[ref.owner[i]];
        ++total[a];
        std::set<size_t> seen;
        ref.near(ref.xyz[i], radius + 1e-9, [&](size_t j, double d2) {
            const size_t b = ids[ref.owner[j]];
            if (a != b && std::sqrt(d2) <= radius) seen.insert(b);
        });
        for (size_t b : seen) ++overlap[{a,b}];
    }
    for (const auto& [pair, hits] : overlap) {
        auto [a, b] = pair;
        if (hits * 2 >= total[a]) parent[root(a)] = root(b);
    }
    for (auto& id : ids) id = root(id);
    return ids;
}

double total_length(const Index& ref) {
    return std::accumulate(ref.weight.begin(), ref.weight.end(), 0.0);
}

double covered(const Index& ref, const Index& pred, double radius) {
    double length = 0;
    const double limit = radius + 1e-9;
    for (size_t i = 0; i < ref.xyz.size(); ++i) {
        bool hit = false;
        pred.near(ref.xyz[i], limit, [&](size_t, double d2) { hit |= d2 < limit*limit; });
        if (hit) length += ref.weight[i];
    }
    return length;
}
} // namespace

double coverage(const Curves& refs, const Curves& curves, RefParams p) {
    Index ref(refs, p.step);
    const double total = total_length(ref);
    return total ? covered(ref, Index(curves, p.step), p.radius) / total : 0;
}

Row score(const Curves& refs, const Curves& curves, RefParams p) {
    Index ref(refs, p.step), pred(curves, p.step);
    const double total = total_length(ref);
    const bool can_score = total > 0 && !pred.xyz.empty();
    double on_ref = 0, ambiguous = 0, support = 0, continuity = 0, fragments = 0, cov = 0;
    size_t switches = 0, restarts = 0;
    if (can_score) {
        cov = covered(ref, pred, p.radius) / total;
        const auto ids = identities(refs, ref, p.radius);
        for (size_t k = 0; k < curves.size(); ++k) {
            const size_t unknown = refs.size();
            size_t run = unknown, previous = unknown;
            double length = 0;
            auto finish = [&] {
                if (run != unknown && length >= p.support) {
                    support += length;
                    if (previous != unknown && previous != run) ++switches;
                    previous = run;
                }
                length = 0;
            };
            for (size_t i = pred.starts[k]; i < pred.starts[k+1]; ++i) {
                double first = INFINITY, second = INFINITY;
                size_t nearest = unknown;
                ref.near(pred.xyz[i], p.radius + p.margin + p.step, [&](size_t j, double d2) {
                    const size_t t = ids[ref.owner[j]];
                    const double d = std::sqrt(d2);
                    if (d < first) {
                        if (nearest != t) second = first;
                        first = d;
                        nearest = t;
                    } else if (nearest != t) second = std::min(second, d);
                });
                if (first > p.radius) nearest = unknown;
                else {
                    on_ref += pred.weight[i];
                    if (second - first < p.margin) {
                        ambiguous += pred.weight[i];
                        nearest = unknown;
                    }
                }
                if (nearest != run) {
                    finish();
                    run = nearest;
                }
                length += pred.weight[i];
            }
            finish();
        }

        for (size_t r = 0; r < refs.size(); ++r) {
            std::map<size_t,double> runs;
            std::set<size_t> encountered;
            std::optional<size_t> active;
            double best = 0;
            for (size_t i = ref.starts[r]; i < ref.starts[r+1]; ++i) {
                std::map<size_t,double> next;
                std::pair<double,size_t> closest{INFINITY, 0};
                bool follows = false;
                pred.near(ref.xyz[i], std::max(p.radius, p.restart), [&](size_t j, double d2) {
                    const auto c = pred.owner[j];
                    if (c == active && d2 <= p.restart*p.restart) follows = true;
                    if (d2 > p.radius*p.radius) return;
                    closest = std::min(closest, std::pair{d2,c});
                    if (next.emplace(c, 0).second) {
                        encountered.insert(c);
                        next[c] = runs[c] + ref.weight[i];
                        best = std::max(best, next[c]);
                    }
                });
                runs.swap(next);
                if (active && !follows) {
                    ++restarts;
                    active.reset();
                }
                if (!active && !runs.empty()) active = closest.second;
            }
            continuity += best;
            fragments += encountered.size();
        }
    }
    return {{"reference_length_vox", number(total)}, {"reference_fibres", number(refs.size())},
            {"coverage", number(cov)}, {"on_reference_length_vox", number(on_ref)},
            {"ambiguous_length_vox", number(ambiguous)}, {"reference_switches", number(switches)},
            {"sustained_support_vox", number(support)}, {"reference_switches_per_1000_vox", rate(switches, support)},
            {"same_chain_continuity", number(can_score ? continuity/total : 0)},
            {"mean_chains_per_reference_fibre", number(can_score ? fragments/refs.size() : 0)},
            {"restarts", number(restarts)}, {"restarts_per_1000_vox_reference", can_score ? rate(restarts,total) : Json{}}};
}

Curves matched_prefix(const Curves& refs, Curves order, double target, RefParams p) {
    if (order.empty()) return order;
    std::stable_sort(order.begin(), order.end(), [](const Curve& a, const Curve& b) {
        return a.length() > b.length();
    });
    Index ref(refs, p.step), pred(order, p.step);
    const double total = total_length(ref);
    if (!total || pred.xyz.empty()) return order;
    Values weight(order.size());
    for (size_t i = 0; i < ref.xyz.size(); ++i) {
        size_t rank = order.size();
        pred.near(ref.xyz[i], p.radius + 1e-9, [&](size_t j, double) { rank = std::min(rank, pred.owner[j]); });
        if (rank < order.size()) weight[rank] += ref.weight[i];
    }
    double covered_weight = 0;
    for (size_t k = 0; k < order.size(); ++k) {
        covered_weight += weight[k];
        if (covered_weight/total >= target) {
            order.resize(k+1);
            break;
        }
    }
    return order;
}
} // namespace fq
