#include "surface_solver.hpp"
#include "surface_pool.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace wf::flow::detail {
namespace {

constexpr std::uint32_t kAbsent32 = std::numeric_limits<std::uint32_t>::max();
constexpr std::size_t kAbsentSz = std::numeric_limits<std::size_t>::max();
constexpr std::size_t kMaxSupernodeWidth = 24;
constexpr std::size_t kMaxEntryBudget = std::size_t{1} << 27;

struct CsrGraph {
    std::size_t n = 0;
    std::vector<std::uint32_t> ptr;
    std::vector<std::uint32_t> idx;
};

CsrGraph build_undirected_csr(std::size_t n, std::span<const std::array<std::size_t, 2>> edges) {
    CsrGraph g;
    g.n = n;
    g.ptr.assign(n + 1, 0);
    if (n == 0) return g;
    for (const auto& e : edges) {
        if (e[0] >= n || e[1] >= n || e[0] == e[1]) continue;
        ++g.ptr[e[0] + 1];
        ++g.ptr[e[1] + 1];
    }
    for (std::size_t i = 0; i < n; ++i) g.ptr[i + 1] += g.ptr[i];
    g.idx.resize(g.ptr[n]);
    std::vector<std::uint32_t> cur = g.ptr;
    for (const auto& e : edges) {
        if (e[0] >= n || e[1] >= n || e[0] == e[1]) continue;
        const auto u = static_cast<std::uint32_t>(e[0]);
        const auto v = static_cast<std::uint32_t>(e[1]);
        g.idx[cur[u]++] = v;
        g.idx[cur[v]++] = u;
    }
    std::vector<std::uint32_t> dedup;
    dedup.reserve(g.idx.size());
    std::uint32_t write_pos = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint32_t b = g.ptr[i];
        const std::uint32_t e = g.ptr[i + 1];
        std::sort(g.idx.begin() + b, g.idx.begin() + e);
        g.ptr[i] = write_pos;
        std::uint32_t prev = kAbsent32;
        for (std::uint32_t k = b; k < e; ++k) {
            if (g.idx[k] != prev) {
                prev = g.idx[k];
                dedup.push_back(prev);
                ++write_pos;
            }
        }
    }
    g.ptr[n] = write_pos;
    g.idx.swap(dedup);
    return g;
}

class NestedDissector {
public:
    explicit NestedDissector(const CsrGraph& graph)
        : g_(graph),
          in_sub_(graph.n, 0),
          seen_(graph.n, 0),
          seed_seen_(graph.n, 0),
          dist_(graph.n, 0),
          side_(graph.n, 0) {}

    void order(std::span<std::uint32_t> nodes) {
        if (nodes.size() <= 1) return;
        if (nodes.size() <= 48) {
            order_small_rcm(nodes);
            return;
        }

        const std::uint32_t sub_tag = ++sub_mark_;
        for (std::uint32_t u : nodes) in_sub_[u] = sub_tag;

        // Discover connected components within this subgraph.
        std::vector<std::uint32_t> all_comps;
        std::vector<std::size_t> comp_offsets{0};
        all_comps.reserve(nodes.size());
        const std::uint32_t comp_seen = ++bfs_mark_;
        for (std::uint32_t start : nodes) {
            if (seen_[start] == comp_seen) continue;
            const std::size_t begin = all_comps.size();
            seen_[start] = comp_seen;
            all_comps.push_back(start);
            for (std::size_t q = begin; q < all_comps.size(); ++q) {
                const std::uint32_t u = all_comps[q];
                for (std::uint32_t p = g_.ptr[u]; p < g_.ptr[u + 1]; ++p) {
                    const std::uint32_t v = g_.idx[p];
                    if (in_sub_[v] == sub_tag && seen_[v] != comp_seen) {
                        seen_[v] = comp_seen;
                        all_comps.push_back(v);
                    }
                }
            }
            comp_offsets.push_back(all_comps.size());
        }

        if (comp_offsets.size() > 2) {
            std::copy(all_comps.begin(), all_comps.end(), nodes.begin());
            for (std::size_t c = 0; c + 1 < comp_offsets.size(); ++c) {
                const std::size_t off = comp_offsets[c];
                const std::size_t len = comp_offsets[c + 1] - off;
                order(nodes.subspan(off, len));
            }
            return;
        }

        // Single connected component with size > 48: 3-sweep pseudo-peripheral BFS.
        std::uint32_t seed = nodes.front();
        std::uint32_t best_deg = g_.ptr[seed + 1] - g_.ptr[seed];
        for (std::uint32_t u : nodes) {
            const std::uint32_t d = g_.ptr[u + 1] - g_.ptr[u];
            if (d < best_deg) {
                best_deg = d;
                seed = u;
            }
        }
        std::uint32_t max_depth = 0;
        std::vector<std::uint32_t> bfs_order;
        bfs_order.reserve(nodes.size());
        for (int sweep = 0; sweep < 3; ++sweep) {
            const std::uint32_t tag = ++bfs_mark_;
            bfs_order.clear();
            bfs_order.push_back(seed);
            seen_[seed] = tag;
            dist_[seed] = 0;
            for (std::size_t q = 0; q < bfs_order.size(); ++q) {
                const std::uint32_t u = bfs_order[q];
                const std::uint32_t next_d = dist_[u] + 1;
                for (std::uint32_t p = g_.ptr[u]; p < g_.ptr[u + 1]; ++p) {
                    const std::uint32_t v = g_.idx[p];
                    if (in_sub_[v] == sub_tag && seen_[v] != tag) {
                        seen_[v] = tag;
                        dist_[v] = next_d;
                        bfs_order.push_back(v);
                    }
                }
            }
            const std::uint32_t depth = dist_[bfs_order.back()];
            if (depth <= max_depth && sweep > 0) break;
            max_depth = depth;
            seed = bfs_order.back();
        }
        // Final BFS from chosen pseudo-peripheral endpoint to populate dist_ cleanly.
        {
            const std::uint32_t tag = ++bfs_mark_;
            bfs_order.clear();
            bfs_order.push_back(seed);
            seen_[seed] = tag;
            dist_[seed] = 0;
            for (std::size_t q = 0; q < bfs_order.size(); ++q) {
                const std::uint32_t u = bfs_order[q];
                const std::uint32_t next_d = dist_[u] + 1;
                for (std::uint32_t p = g_.ptr[u]; p < g_.ptr[u + 1]; ++p) {
                    const std::uint32_t v = g_.idx[p];
                    if (in_sub_[v] == sub_tag && seen_[v] != tag) {
                        seen_[v] = tag;
                        dist_[v] = next_d;
                        bfs_order.push_back(v);
                    }
                }
            }
        }
        max_depth = dist_[bfs_order.back()];
        if (max_depth <= 1) {
            order_small_rcm(nodes);
            return;
        }
        std::uint32_t cut_lvl = dist_[bfs_order[bfs_order.size() / 2]];
        if (cut_lvl == 0) cut_lvl = 1;
        if (cut_lvl == max_depth && max_depth >= 2) cut_lvl = max_depth - 1;

        std::vector<std::uint32_t> part_a;
        std::vector<std::uint32_t> part_b;
        std::vector<std::uint32_t> sep;
        part_a.reserve(nodes.size() / 2 + 8);
        part_b.reserve(nodes.size() / 2 + 8);
        for (std::uint32_t u : bfs_order) {
            if (dist_[u] < cut_lvl) {
                side_[u] = 1;
                part_a.push_back(u);
            } else if (dist_[u] > cut_lvl) {
                side_[u] = 2;
                part_b.push_back(u);
            } else {
                side_[u] = 3;
                sep.push_back(u);
            }
        }
        if (part_a.empty() || part_b.empty()) {
            order_small_rcm(nodes);
            return;
        }
        // Thin the separator: move separator vertices with no neighbor in B (side == 2) or Sep (side == 3) into A,
        // preserving zero edges between A and B.
        std::vector<std::uint32_t> sep_kept;
        sep_kept.reserve(sep.size());
        for (std::uint32_t u : sep) {
            bool touches_b = false;
            for (std::uint32_t p = g_.ptr[u]; p < g_.ptr[u + 1]; ++p) {
                const std::uint32_t v = g_.idx[p];
                if (in_sub_[v] == sub_tag && side_[v] == 2) {
                    touches_b = true;
                    break;
                }
            }
            if (!touches_b) {
                bool safe_for_a = true;
                for (std::uint32_t p = g_.ptr[u]; p < g_.ptr[u + 1]; ++p) {
                    const std::uint32_t v = g_.idx[p];
                    if (in_sub_[v] == sub_tag && side_[v] == 3) {
                        // A neighbor staying in sep could itself be moved; only move if neighbor is strictly in side 1.
                        safe_for_a = false;
                        break;
                    }
                }
                if (safe_for_a) {
                    side_[u] = 1;
                    part_a.push_back(u);
                    continue;
                }
            }
            sep_kept.push_back(u);
        }

        const std::size_t na = part_a.size();
        const std::size_t nb = part_b.size();
        const std::size_t ns = sep_kept.size();
        std::copy(part_a.begin(), part_a.end(), nodes.begin());
        std::copy(part_b.begin(), part_b.end(), nodes.begin() + static_cast<std::ptrdiff_t>(na));
        std::copy(sep_kept.begin(), sep_kept.end(), nodes.begin() + static_cast<std::ptrdiff_t>(na + nb));

        order(nodes.subspan(0, na));
        order(nodes.subspan(na, nb));
        order_small_rcm(nodes.subspan(na + nb, ns));
    }

private:
    void order_small_rcm(std::span<std::uint32_t> nodes) {
        if (nodes.size() <= 2) return;
        const std::uint32_t sub_tag = ++sub_mark_;
        for (std::uint32_t u : nodes) in_sub_[u] = sub_tag;

        std::vector<std::uint32_t> q;
        std::vector<std::uint32_t> out;
        q.reserve(nodes.size());
        out.reserve(nodes.size());
        const std::uint32_t bfs_tag = ++bfs_mark_;
        // Order vertices in induced subgraph by RCM per component.
        for (std::uint32_t start : nodes) {
            if (seen_[start] == bfs_tag) continue;
            // Find min-degree seed in this local piece using a temporary pass.
            std::uint32_t seed = start;
            std::uint32_t best_deg = g_.ptr[seed + 1] - g_.ptr[seed];
            const std::uint32_t pre_tag = ++seed_mark_;
            q.clear();
            q.push_back(start);
            seed_seen_[start] = pre_tag;
            for (std::size_t h = 0; h < q.size(); ++h) {
                const std::uint32_t u = q[h];
                const std::uint32_t d = g_.ptr[u + 1] - g_.ptr[u];
                if (d < best_deg) {
                    best_deg = d;
                    seed = u;
                }
                for (std::uint32_t p = g_.ptr[u]; p < g_.ptr[u + 1]; ++p) {
                    const std::uint32_t v = g_.idx[p];
                    if (in_sub_[v] == sub_tag && seen_[v] != bfs_tag && seed_seen_[v] != pre_tag) {
                        seed_seen_[v] = pre_tag;
                        q.push_back(v);
                    }
                }
            }
            const std::size_t comp_begin = out.size();
            seen_[seed] = bfs_tag;
            out.push_back(seed);
            for (std::size_t h = comp_begin; h < out.size(); ++h) {
                const std::uint32_t u = out[h];
                const std::size_t nbr_begin = out.size();
                for (std::uint32_t p = g_.ptr[u]; p < g_.ptr[u + 1]; ++p) {
                    const std::uint32_t v = g_.idx[p];
                    if (in_sub_[v] == sub_tag && seen_[v] != bfs_tag) {
                        seen_[v] = bfs_tag;
                        out.push_back(v);
                    }
                }
                std::sort(out.begin() + static_cast<std::ptrdiff_t>(nbr_begin), out.end(),
                          [this](std::uint32_t a, std::uint32_t b) {
                              return (g_.ptr[a + 1] - g_.ptr[a]) < (g_.ptr[b + 1] - g_.ptr[b]);
                          });
            }
            std::reverse(out.begin() + static_cast<std::ptrdiff_t>(comp_begin), out.end());
        }
        std::copy(out.begin(), out.end(), nodes.begin());
    }

    const CsrGraph& g_;
    std::vector<std::uint32_t> in_sub_;
    std::vector<std::uint32_t> seen_;
    std::vector<std::uint32_t> seed_seen_;
    std::vector<std::uint32_t> dist_;
    std::vector<std::uint8_t> side_;
    std::uint32_t sub_mark_ = 0;
    std::uint32_t bfs_mark_ = 0;
    std::uint32_t seed_mark_ = 0;
};

std::vector<std::uint32_t> compute_etree(std::size_t n,
                                         std::span<const std::uint32_t> upper_ptr,
                                         std::span<const std::uint32_t> upper_idx) {
    std::vector<std::uint32_t> parent(n, kAbsent32);
    std::vector<std::uint32_t> ancestor(n, kAbsent32);
    for (std::size_t k = 0; k < n; ++k) {
        const auto ku = static_cast<std::uint32_t>(k);
        for (std::uint32_t p = upper_ptr[k]; p < upper_ptr[k + 1]; ++p) {
            std::uint32_t i = upper_idx[p];
            while (i != kAbsent32 && i != ku) {
                const std::uint32_t next = ancestor[i];
                ancestor[i] = ku;
                if (next == kAbsent32) parent[i] = ku;
                i = next;
            }
        }
    }
    return parent;
}

std::vector<std::uint32_t> postorder_etree(std::size_t n, std::span<const std::uint32_t> parent) {
    std::vector<std::uint32_t> head(n, kAbsent32);
    std::vector<std::uint32_t> next(n, kAbsent32);
    for (std::size_t j = n; j-- > 0;) {
        const std::uint32_t p = parent[j];
        if (p == kAbsent32) continue;
        next[j] = head[p];
        head[p] = static_cast<std::uint32_t>(j);
    }
    std::vector<std::uint32_t> post;
    post.reserve(n);
    std::vector<std::uint32_t> stack;
    stack.reserve(256);
    for (std::size_t j = 0; j < n; ++j) {
        if (parent[j] != kAbsent32) continue;
        stack.push_back(static_cast<std::uint32_t>(j));
        while (!stack.empty()) {
            const std::uint32_t u = stack.back();
            if (head[u] == kAbsent32) {
                stack.pop_back();
                post.push_back(u);
            } else {
                const std::uint32_t c = head[u];
                head[u] = next[c];
                stack.push_back(c);
            }
        }
    }
    return post;
}

void build_permuted_triangles(std::size_t n, const CsrGraph& g,
                              std::span<const std::uint32_t> inv_perm,
                              std::vector<std::uint32_t>& upper_ptr,
                              std::vector<std::uint32_t>& upper_idx,
                              std::vector<std::uint32_t>& lower_ptr,
                              std::vector<std::uint32_t>& lower_idx) {
    upper_ptr.assign(n + 1, 0);
    lower_ptr.assign(n + 1, 0);
    for (std::size_t old_u = 0; old_u < n; ++old_u) {
        const std::uint32_t u = inv_perm[old_u];
        for (std::uint32_t p = g.ptr[old_u]; p < g.ptr[old_u + 1]; ++p) {
            const std::uint32_t v = inv_perm[g.idx[p]];
            if (v < u) ++upper_ptr[u + 1];
            else if (v > u) ++lower_ptr[u + 1];
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        upper_ptr[i + 1] += upper_ptr[i];
        lower_ptr[i + 1] += lower_ptr[i];
    }
    upper_idx.resize(upper_ptr[n]);
    lower_idx.resize(lower_ptr[n]);
    std::vector<std::uint32_t> ucur = upper_ptr;
    std::vector<std::uint32_t> lcur = lower_ptr;
    for (std::size_t old_u = 0; old_u < n; ++old_u) {
        const std::uint32_t u = inv_perm[old_u];
        for (std::uint32_t p = g.ptr[old_u]; p < g.ptr[old_u + 1]; ++p) {
            const std::uint32_t v = inv_perm[g.idx[p]];
            if (v < u) upper_idx[ucur[u]++] = v;
            else if (v > u) lower_idx[lcur[u]++] = v;
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        std::sort(upper_idx.begin() + upper_ptr[i], upper_idx.begin() + upper_ptr[i + 1]);
        std::sort(lower_idx.begin() + lower_ptr[i], lower_idx.begin() + lower_ptr[i + 1]);
    }
}

void build_parallel_buckets(SymbolicCholesky& sym) {
    sym.leaf_buckets.clear();
    sym.tail_begin = static_cast<std::uint32_t>(sym.num_sup);
    if (sym.num_sup == 0) return;

    const std::size_t hw = surface_max_threads(16);
    if (hw <= 1 || sym.n < 2048 || sym.num_sup < 32) {
        sym.tail_begin = 0;
        return;
    }

    // In postordered supernodes, identify the parent supernode of each supernode d:
    // the minimum src target sup > d appearing in sym.row_idx(d) beyond its width.
    std::vector<std::uint32_t> sup_parent(sym.num_sup, kAbsent32);
    for (std::size_t d = 0; d < sym.num_sup; ++d) {
        const std::uint32_t w = sym.sup_start[d + 1] - sym.sup_start[d];
        const std::size_t rb = sym.row_ptr[d] + w;
        const std::size_t re = sym.row_ptr[d + 1];
        if (rb < re) sup_parent[d] = sym.sup_of[sym.row_idx[rb]];
    }

    // Any subtree rooted at supernode r covers a contiguous postorder span [first_desc[r], r] if
    // the supernode parent relationship respects postorder intervals. Compute exact contiguous ranges
    // bottom-up and verify zero incoming updates cross subtree boundaries.
    std::vector<std::uint32_t> first_desc(sym.num_sup);
    std::vector<std::uint64_t> sub_cost(sym.num_sup, 0);
    std::vector<std::vector<std::uint32_t>> children(sym.num_sup);
    for (std::size_t s = 0; s < sym.num_sup; ++s) {
        first_desc[s] = static_cast<std::uint32_t>(s);
        const std::uint64_t w = sym.sup_start[s + 1] - sym.sup_start[s];
        const std::uint64_t m = sym.row_ptr[s + 1] - sym.row_ptr[s];
        sub_cost[s] = m * w * w + w;
        const std::uint32_t p = sup_parent[s];
        if (p != kAbsent32) children[p].push_back(static_cast<std::uint32_t>(s));
    }
    for (std::size_t s = 0; s < sym.num_sup; ++s) {
        const std::uint32_t p = sup_parent[s];
        if (p != kAbsent32) {
            first_desc[p] = std::min(first_desc[p], first_desc[s]);
            sub_cost[p] += sub_cost[s];
        }
    }

    // Pick roots whose subtrees are top-level or level-1/level-2 branches covering substantial work.
    std::uint64_t total_cost = 0;
    std::vector<std::uint32_t> frontier;
    for (std::size_t s = 0; s < sym.num_sup; ++s) {
        if (sup_parent[s] == kAbsent32) {
            frontier.push_back(static_cast<std::uint32_t>(s));
            total_cost += sub_cost[s];
        }
    }
    const std::size_t target_buckets = hw * 2;
    while (frontier.size() < target_buckets) {
        // Find the heaviest node in frontier that has children.
        auto best_it = frontier.end();
        std::uint64_t best_c = 0;
        for (auto it = frontier.begin(); it != frontier.end(); ++it) {
            if (!children[*it].empty() && sub_cost[*it] > best_c) {
                best_c = sub_cost[*it];
                best_it = it;
            }
        }
        if (best_it == frontier.end() || best_c * target_buckets < total_cost / 4) break;
        const std::uint32_t root = *best_it;
        frontier.erase(best_it);
        for (std::uint32_t c : children[root]) frontier.push_back(c);
    }

    // Convert frontier into sorted intervals and keep only strictly non-overlapping bottom-level contiguous blocks
    // where ALL updates inside [b.begin, b.end) originate from within [b.begin, b.end).
    if (frontier.size() < 2) {
        sym.tail_begin = 0;
        return;
    }
    std::vector<SymbolicCholesky::BucketRange> candidates;
    candidates.reserve(frontier.size());
    for (std::uint32_t r : frontier) candidates.push_back({first_desc[r], r + 1});
    std::sort(candidates.begin(), candidates.end(),
              [](const auto& a, const auto& b) { return a.begin < b.begin; });

    // Only accept prefix of disjoint contiguous intervals ending at tail_begin such that every supernode >= tail_begin
    // comes strictly after all intervals, and inside each bucket all update sources lie inside [b.begin, b.end).
    std::uint32_t min_tail = static_cast<std::uint32_t>(sym.num_sup);
    for (std::size_t i = 0; i + 1 < candidates.size(); ++i) {
        if (candidates[i].end > candidates[i + 1].begin) {
            min_tail = 0;
            break;
        }
    }
    if (min_tail == 0) {
        sym.tail_begin = 0;
        return;
    }
    // Any supernode skipped between candidates[i].end and candidates[i+1].begin (or >= candidates.back().end)
    // Explicitly verify that every candidate bucket [b.begin, b.end) has zero external source dependencies:
    bool valid = true;
    for (const auto& b : candidates) {
        for (std::uint32_t s = b.begin; s < b.end; ++s) {
            for (std::size_t u = sym.upd_ptr[s]; u < sym.upd_ptr[s + 1]; ++u) {
                const std::uint32_t src = sym.updates[u].src_sup;
                if (src < b.begin || src >= b.end) {
                    valid = false;
                    break;
                }
            }
            if (!valid) break;
        }
        if (!valid) break;
    }
    if (valid && candidates.size() >= 2) {
        sym.leaf_buckets = std::move(candidates);
        sym.tail_begin = 0; // unused when leaf_buckets is populated; callers iterate all !in_bucket in ascending order
    } else {
        sym.leaf_buckets.clear();
        sym.tail_begin = 0;
    }
}

} // namespace

void SymbolicCholesky::analyze(std::size_t num_vertices,
                               std::span<const std::array<std::size_t, 2>> edges) {
    *this = SymbolicCholesky{};
    n = num_vertices;
    if (n == 0) return;

    const CsrGraph g = build_undirected_csr(n, edges);
    std::vector<std::uint32_t> nd_perm(n);
    std::iota(nd_perm.begin(), nd_perm.end(), std::uint32_t{0});
    NestedDissector dissector(g);
    dissector.order(nd_perm);

    std::vector<std::uint32_t> nd_inv(n);
    for (std::size_t i = 0; i < n; ++i) nd_inv[nd_perm[i]] = static_cast<std::uint32_t>(i);

    std::vector<std::uint32_t> up_ptr;
    std::vector<std::uint32_t> up_idx;
    std::vector<std::uint32_t> lo_ptr;
    std::vector<std::uint32_t> lo_idx;
    build_permuted_triangles(n, g, nd_inv, up_ptr, up_idx, lo_ptr, lo_idx);

    const std::vector<std::uint32_t> etree_pre = compute_etree(n, up_ptr, up_idx);
    const std::vector<std::uint32_t> post = postorder_etree(n, etree_pre);

    perm.resize(n);
    inv_perm.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        perm[i] = nd_perm[post[i]];
        inv_perm[perm[i]] = static_cast<std::uint32_t>(i);
    }

    build_permuted_triangles(n, g, inv_perm, up_ptr, up_idx, lo_ptr, lo_idx);
    const std::vector<std::uint32_t> parent = compute_etree(n, up_ptr, up_idx);

    // Exact column structure sweep to detect fundamental (and unary-chain) supernodes.
    std::vector<std::uint32_t> child_head(n, kAbsent32);
    std::vector<std::uint32_t> child_next(n, kAbsent32);
    std::vector<std::uint32_t> n_children(n, 0);
    for (std::size_t j = 0; j < n; ++j) {
        const std::uint32_t p = parent[j];
        if (p != kAbsent32) {
            child_next[j] = child_head[p];
            child_head[p] = static_cast<std::uint32_t>(j);
            ++n_children[p];
        }
    }

    std::vector<std::vector<std::uint32_t>> l_col(n);
    std::vector<std::uint32_t> stamp(n, kAbsent32);
    std::vector<std::uint32_t> col_count(n, 0);
    std::size_t total_nnz = 0;

    for (std::size_t j = 0; j < n; ++j) {
        const auto ju = static_cast<std::uint32_t>(j);
        auto& col = l_col[j];
        for (std::uint32_t p = lo_ptr[j]; p < lo_ptr[j + 1]; ++p) {
            const std::uint32_t i = lo_idx[p];
            if (stamp[i] != ju) {
                stamp[i] = ju;
                col.push_back(i);
            }
        }
        for (std::uint32_t c = child_head[j]; c != kAbsent32; c = child_next[c]) {
            for (std::uint32_t i : l_col[c]) {
                if (i > ju && stamp[i] != ju) {
                    stamp[i] = ju;
                    col.push_back(i);
                }
            }
            std::vector<std::uint32_t>{}.swap(l_col[c]);
        }
        std::sort(col.begin(), col.end());
        col_count[j] = static_cast<std::uint32_t>(col.size());
        total_nnz += col.size();
        if (total_nnz > kMaxEntryBudget) {
            throw std::invalid_argument("sparse factor fill limit exceeded");
        }
    }

    // Form supernodes along unary postorder chains (guarantees 100% subtree isolation!).
    sup_start.push_back(0);
    sup_of.resize(n);
    for (std::size_t j = 1; j < n; ++j) {
        const std::size_t cur_s = sup_start.back();
        const bool same_chain = (parent[j - 1] == j) && (n_children[j] == 1) &&
                                ((j - cur_s) < kMaxSupernodeWidth) &&
                                (col_count[j - 1] <= col_count[j] + 5);
        if (!same_chain) sup_start.push_back(static_cast<std::uint32_t>(j));
    }
    sup_start.push_back(static_cast<std::uint32_t>(n));
    num_sup = sup_start.size() - 1;
    for (std::size_t s = 0; s < num_sup; ++s) {
        for (std::uint32_t c = sup_start[s]; c < sup_start[s + 1]; ++c) {
            sup_of[c] = static_cast<std::uint32_t>(s);
        }
    }

    // Build closed supernodal row sets R[s] and exact left-looking UpdateDesc DAG bottom-up.
    std::vector<std::vector<std::uint32_t>> r_lists(num_sup);
    std::vector<std::vector<UpdateDesc>> upd_lists(num_sup);
    std::fill(stamp.begin(), stamp.end(), kAbsent32);
    row_ptr.resize(num_sup + 1, 0);
    panel_off.resize(num_sup + 1, 0);

    for (std::size_t s = 0; s < num_sup; ++s) {
        const auto su = static_cast<std::uint32_t>(s);
        const std::uint32_t c0 = sup_start[s];
        const std::uint32_t c1 = sup_start[s + 1];
        const std::uint32_t w = c1 - c0;
        auto& r = r_lists[s];

        for (std::uint32_t c = c0; c < c1; ++c) {
            stamp[c] = su;
            r.push_back(c);
        }
        for (std::uint32_t c = c0; c < c1; ++c) {
            for (std::uint32_t p = lo_ptr[c]; p < lo_ptr[c + 1]; ++p) {
                const std::uint32_t row = lo_idx[p];
                if (row >= c1 && stamp[row] != su) {
                    stamp[row] = su;
                    r.push_back(row);
                }
            }
        }
        for (const auto& desc : upd_lists[s]) {
            const auto& rd = r_lists[desc.src_sup];
            for (std::size_t p = desc.k_end; p < rd.size(); ++p) {
                const std::uint32_t row = rd[p];
                if (stamp[row] != su) {
                    stamp[row] = su;
                    r.push_back(row);
                }
            }
        }
        std::sort(r.begin() + w, r.end());

        row_ptr[s + 1] = row_ptr[s] + r.size();
        panel_off[s + 1] = panel_off[s] + r.size() * w;
        if (panel_off[s + 1] > kMaxEntryBudget) {
            throw std::invalid_argument("supernode panel budget exceeded");
        }

        // Group off-diagonal rows >= c1 by destination supernode and push UpdateDesc.
        std::size_t p = w;
        while (p < r.size()) {
            const std::uint32_t target = sup_of[r[p]];
            const std::uint32_t t_end = sup_start[target + 1];
            std::size_t q = p + 1;
            while (q < r.size() && r[q] < t_end) ++q;
            upd_lists[target].push_back({su, static_cast<std::uint32_t>(p), static_cast<std::uint32_t>(q)});
            p = q;
        }
    }

    entry_count = panel_off[num_sup];
    row_idx.reserve(row_ptr[num_sup]);
    upd_ptr.resize(num_sup + 1, 0);
    for (std::size_t s = 0; s < num_sup; ++s) {
        row_idx.insert(row_idx.end(), r_lists[s].begin(), r_lists[s].end());
        upd_ptr[s + 1] = upd_ptr[s] + upd_lists[s].size();
    }
    updates.reserve(upd_ptr[num_sup]);
    for (std::size_t s = 0; s < num_sup; ++s) {
        updates.insert(updates.end(), upd_lists[s].begin(), upd_lists[s].end());
    }

    build_parallel_buckets(*this);
}

std::size_t SymbolicCholesky::lower_slot(std::uint32_t new_row, std::uint32_t new_col) const noexcept {
    if (new_row < new_col) return kAbsentSz;
    const std::uint32_t s = sup_of[new_col];
    const std::uint32_t w = sup_start[s + 1] - sup_start[s];
    const std::uint32_t local_col = new_col - sup_start[s];
    const std::size_t rb = row_ptr[s];
    const std::size_t re = row_ptr[s + 1];
    const std::size_t m = re - rb;
    if (new_row < sup_start[s + 1]) {
        const std::size_t local_row = new_row - sup_start[s];
        return panel_off[s] + local_col * m + local_row;
    }
    const auto* beg = row_idx.data() + rb + w;
    const auto* end = row_idx.data() + re;
    const auto* it = std::lower_bound(beg, end, new_row);
    const std::size_t local_row = static_cast<std::size_t>(it - (row_idx.data() + rb));
    return panel_off[s] + local_col * m + local_row;
}

namespace {

template <class ApplyBucket>
bool run_symbolic_schedule(const SymbolicCholesky& sym, ApplyBucket&& factor_supernode) {
    const std::size_t max_t = surface_max_threads(16);
    if (sym.leaf_buckets.empty() || max_t <= 1) {
        for (std::size_t s = 0; s < sym.num_sup; ++s) {
            if (!factor_supernode(s, 0)) return false;
        }
        return true;
    }
    const std::size_t n_buckets = sym.leaf_buckets.size();
    const std::size_t nt = std::min<std::size_t>(n_buckets, max_t);
    std::vector<std::uint8_t> ok_flags(nt, 1);
    std::vector<std::uint8_t> in_bucket(sym.num_sup, 0);
    for (const auto& b : sym.leaf_buckets) {
        for (std::uint32_t s = b.begin; s < b.end; ++s) in_bucket[s] = 1;
    }

    {
        ScopedPool pool(nt);
        pool.run(nt, [&](std::size_t tid, std::size_t active) {
            for (std::size_t bi = tid; bi < n_buckets; bi += active) {
                const auto& b = sym.leaf_buckets[bi];
                for (std::uint32_t s = b.begin; s < b.end; ++s) {
                    if (!factor_supernode(s, tid)) {
                        ok_flags[tid] = 0;
                        return;
                    }
                }
            }
        });
    }
    for (std::uint8_t f : ok_flags) {
        if (!f) return false;
    }
    for (std::size_t s = 0; s < sym.num_sup; ++s) {
        if (in_bucket[s]) continue;
        if (!factor_supernode(s, 0)) return false;
    }
    return true;
}

} // namespace

// -----------------------------------------------------------------------------
// RealCholesky (scalar double L D L^T)
// -----------------------------------------------------------------------------

void RealCholesky::prepare(const SymbolicCholesky& sym) {
    sym_ = &sym;
    l_vals_.assign(sym.entry_count, 0.0);
    diag_.assign(sym.n, 0.0);
    work0_.resize(sym.n);
    work1_.resize(sym.n);
}

void RealCholesky::clear_values() {
    std::fill(l_vals_.begin(), l_vals_.end(), 0.0);
    std::fill(diag_.begin(), diag_.end(), 0.0);
}

void RealCholesky::scatter_symmetric(std::size_t old_i, std::size_t old_j, double value) {
    const std::uint32_t ni = sym_->inv_perm[old_i];
    const std::uint32_t nj = sym_->inv_perm[old_j];
    const std::uint32_t row = std::max(ni, nj);
    const std::uint32_t col = std::min(ni, nj);
    const std::size_t slot = sym_->lower_slot(row, col);
    l_vals_[slot] += value;
}

void RealCholesky::add_diagonal(std::size_t old_i, double value) {
    const std::uint32_t ni = sym_->inv_perm[old_i];
    const std::size_t slot = sym_->lower_slot(ni, ni);
    l_vals_[slot] += value;
}

bool RealCholesky::factor() {
    if (!sym_ || sym_->n == 0) return true;
    const SymbolicCholesky& sym = *sym_;
    const std::size_t max_t = surface_max_threads(16);
    const std::size_t nt = (sym.leaf_buckets.empty() || max_t <= 1)
        ? 1
        : std::min<std::size_t>(sym.leaf_buckets.size(), max_t);
    std::vector<std::vector<std::uint32_t>> maps(nt, std::vector<std::uint32_t>(sym.n, kAbsent32));

    auto factor_one = [&](std::size_t s, std::size_t tid) -> bool {
        auto& row_map = maps[tid];
        const std::uint32_t c0 = sym.sup_start[s];
        const std::uint32_t w = sym.sup_start[s + 1] - c0;
        const std::size_t rb = sym.row_ptr[s];
        const std::size_t m = sym.row_ptr[s + 1] - rb;
        const std::uint32_t* rows_s = sym.row_idx.data() + rb;
        double* pan_s = l_vals_.data() + sym.panel_off[s];

        const std::size_t ub = sym.upd_ptr[s];
        const std::size_t ue = sym.upd_ptr[s + 1];
        if (ub < ue) {
            for (std::size_t r = 0; r < m; ++r) row_map[rows_s[r]] = static_cast<std::uint32_t>(r);
            for (std::size_t u = ub; u < ue; ++u) {
                const auto& desc = sym.updates[u];
                const std::uint32_t dc0 = sym.sup_start[desc.src_sup];
                const std::uint32_t dw = sym.sup_start[desc.src_sup + 1] - dc0;
                const std::size_t drb = sym.row_ptr[desc.src_sup];
                const std::size_t dm = sym.row_ptr[desc.src_sup + 1] - drb;
                const std::uint32_t* rows_d = sym.row_idx.data() + drb;
                const double* pan_d = l_vals_.data() + sym.panel_off[desc.src_sup];
                const double* d_diag = diag_.data() + dc0;

                for (std::uint32_t kc = 0; kc < dw; ++kc) {
                    const double dk = d_diag[kc];
                    const double* dcol = pan_d + static_cast<std::size_t>(kc) * dm;
                    for (std::uint32_t kp = desc.k_beg; kp < desc.k_end; ++kp) {
                        const std::uint32_t target_col = rows_d[kp] - c0;
                        const double scale = dcol[kp] * dk;
                        if (scale == 0.0) continue;
                        double* dst_col = pan_s + static_cast<std::size_t>(target_col) * m;
                        for (std::size_t ip = kp; ip < dm; ++ip) {
                            dst_col[row_map[rows_d[ip]]] -= dcol[ip] * scale;
                        }
                    }
                }
            }
            for (std::size_t r = 0; r < m; ++r) row_map[rows_s[r]] = kAbsent32;
        }

        // Dense panel LDL^T inside supernode s
        for (std::uint32_t jc = 0; jc < w; ++jc) {
            double* col_j = pan_s + static_cast<std::size_t>(jc) * m;
            for (std::uint32_t kc = 0; kc < jc; ++kc) {
                const double* col_k = pan_s + static_cast<std::size_t>(kc) * m;
                const double factor = col_k[jc] * diag_[c0 + kc];
                if (factor == 0.0) continue;
                for (std::size_t ic = jc; ic < m; ++ic) {
                    col_j[ic] -= col_k[ic] * factor;
                }
            }
            const double piv = col_j[jc];
            if (!(piv > 0.0 && std::isfinite(piv))) return false;
            diag_[c0 + jc] = piv;
            col_j[jc] = 1.0;
            const double inv_piv = 1.0 / piv;
            for (std::size_t ic = jc + 1; ic < m; ++ic) col_j[ic] *= inv_piv;
        }
        return true;
    };

    return run_symbolic_schedule(sym, factor_one);
}

void RealCholesky::solve_into(std::span<const double> rhs_old, std::span<double> out_old) const {
    if (!sym_ || sym_->n == 0) return;
    const SymbolicCholesky& sym = *sym_;
    for (std::size_t i = 0; i < sym.n; ++i) work0_[i] = rhs_old[sym.perm[i]];

    for (std::size_t s = 0; s < sym.num_sup; ++s) {
        const std::uint32_t c0 = sym.sup_start[s];
        const std::uint32_t w = sym.sup_start[s + 1] - c0;
        const std::size_t rb = sym.row_ptr[s];
        const std::size_t m = sym.row_ptr[s + 1] - rb;
        const std::uint32_t* rows_s = sym.row_idx.data() + rb;
        const double* pan_s = l_vals_.data() + sym.panel_off[s];
        for (std::uint32_t jc = 0; jc < w; ++jc) {
            const double xj = work0_[c0 + jc];
            if (xj == 0.0) continue;
            const double* col_j = pan_s + static_cast<std::size_t>(jc) * m;
            for (std::size_t ic = jc + 1; ic < m; ++ic) work0_[rows_s[ic]] -= col_j[ic] * xj;
        }
    }
    for (std::size_t i = 0; i < sym.n; ++i) work0_[i] /= diag_[i];
    for (std::size_t s = sym.num_sup; s-- > 0;) {
        const std::uint32_t c0 = sym.sup_start[s];
        const std::uint32_t w = sym.sup_start[s + 1] - c0;
        const std::size_t rb = sym.row_ptr[s];
        const std::size_t m = sym.row_ptr[s + 1] - rb;
        const std::uint32_t* rows_s = sym.row_idx.data() + rb;
        const double* pan_s = l_vals_.data() + sym.panel_off[s];
        for (std::uint32_t jc = w; jc-- > 0;) {
            const double* col_j = pan_s + static_cast<std::size_t>(jc) * m;
            double xj = work0_[c0 + jc];
            for (std::size_t ic = jc + 1; ic < m; ++ic) xj -= col_j[ic] * work0_[rows_s[ic]];
            work0_[c0 + jc] = xj;
        }
    }
    for (std::size_t i = 0; i < sym.n; ++i) out_old[sym.perm[i]] = work0_[i];
}

void RealCholesky::solve2_into(std::span<const double> rhs0_old, std::span<const double> rhs1_old,
                               std::span<double> out0_old, std::span<double> out1_old) const {
    if (!sym_ || sym_->n == 0) return;
    const SymbolicCholesky& sym = *sym_;
    for (std::size_t i = 0; i < sym.n; ++i) {
        const std::uint32_t old_i = sym.perm[i];
        work0_[i] = rhs0_old[old_i];
        work1_[i] = rhs1_old[old_i];
    }
    for (std::size_t s = 0; s < sym.num_sup; ++s) {
        const std::uint32_t c0 = sym.sup_start[s];
        const std::uint32_t w = sym.sup_start[s + 1] - c0;
        const std::size_t rb = sym.row_ptr[s];
        const std::size_t m = sym.row_ptr[s + 1] - rb;
        const std::uint32_t* rows_s = sym.row_idx.data() + rb;
        const double* pan_s = l_vals_.data() + sym.panel_off[s];
        for (std::uint32_t jc = 0; jc < w; ++jc) {
            const double a = work0_[c0 + jc];
            const double b = work1_[c0 + jc];
            const double* col_j = pan_s + static_cast<std::size_t>(jc) * m;
            for (std::size_t ic = jc + 1; ic < m; ++ic) {
                const double lval = col_j[ic];
                const std::uint32_t row = rows_s[ic];
                work0_[row] -= lval * a;
                work1_[row] -= lval * b;
            }
        }
    }
    for (std::size_t i = 0; i < sym.n; ++i) {
        const double inv_d = 1.0 / diag_[i];
        work0_[i] *= inv_d;
        work1_[i] *= inv_d;
    }
    for (std::size_t s = sym.num_sup; s-- > 0;) {
        const std::uint32_t c0 = sym.sup_start[s];
        const std::uint32_t w = sym.sup_start[s + 1] - c0;
        const std::size_t rb = sym.row_ptr[s];
        const std::size_t m = sym.row_ptr[s + 1] - rb;
        const std::uint32_t* rows_s = sym.row_idx.data() + rb;
        const double* pan_s = l_vals_.data() + sym.panel_off[s];
        for (std::uint32_t jc = w; jc-- > 0;) {
            const double* col_j = pan_s + static_cast<std::size_t>(jc) * m;
            double a = work0_[c0 + jc];
            double b = work1_[c0 + jc];
            for (std::size_t ic = jc + 1; ic < m; ++ic) {
                const double lval = col_j[ic];
                const std::uint32_t row = rows_s[ic];
                a -= lval * work0_[row];
                b -= lval * work1_[row];
            }
            work0_[c0 + jc] = a;
            work1_[c0 + jc] = b;
        }
    }
    for (std::size_t i = 0; i < sym.n; ++i) {
        const std::uint32_t old_i = sym.perm[i];
        out0_old[old_i] = work0_[i];
        out1_old[old_i] = work1_[i];
    }
}

// -----------------------------------------------------------------------------
// HermitianCholesky (complex L D L* for LSCM)
// -----------------------------------------------------------------------------

void HermitianCholesky::prepare(const SymbolicCholesky& sym) {
    sym_ = &sym;
    l_vals_.assign(sym.entry_count, std::complex<double>{0.0, 0.0});
    diag_.assign(sym.n, 0.0);
    work_.resize(sym.n);
}

void HermitianCholesky::clear_values() {
    std::fill(l_vals_.begin(), l_vals_.end(), std::complex<double>{0.0, 0.0});
    std::fill(diag_.begin(), diag_.end(), 0.0);
}

void HermitianCholesky::scatter_hermitian(std::size_t old_i, std::size_t old_j, std::complex<double> value) {
    const std::uint32_t ni = sym_->inv_perm[old_i];
    const std::uint32_t nj = sym_->inv_perm[old_j];
    if (ni < nj) return; // lower triangle only; conjugate symmetry constructs upper half implicitly
    const std::size_t slot = sym_->lower_slot(ni, nj);
    l_vals_[slot] += value;
}

void HermitianCholesky::add_diagonal(std::size_t old_i, double value) {
    const std::uint32_t ni = sym_->inv_perm[old_i];
    const std::size_t slot = sym_->lower_slot(ni, ni);
    l_vals_[slot] += std::complex<double>{value, 0.0};
}

bool HermitianCholesky::factor() {
    if (!sym_ || sym_->n == 0) return true;
    const SymbolicCholesky& sym = *sym_;
    const std::size_t max_t = surface_max_threads(16);
    const std::size_t nt = (sym.leaf_buckets.empty() || max_t <= 1)
        ? 1
        : std::min<std::size_t>(sym.leaf_buckets.size(), max_t);
    std::vector<std::vector<std::uint32_t>> maps(nt, std::vector<std::uint32_t>(sym.n, kAbsent32));

    auto factor_one = [&](std::size_t s, std::size_t tid) -> bool {
        auto& row_map = maps[tid];
        const std::uint32_t c0 = sym.sup_start[s];
        const std::uint32_t w = sym.sup_start[s + 1] - c0;
        const std::size_t rb = sym.row_ptr[s];
        const std::size_t m = sym.row_ptr[s + 1] - rb;
        const std::uint32_t* rows_s = sym.row_idx.data() + rb;
        std::complex<double>* pan_s = l_vals_.data() + sym.panel_off[s];

        const std::size_t ub = sym.upd_ptr[s];
        const std::size_t ue = sym.upd_ptr[s + 1];
        if (ub < ue) {
            for (std::size_t r = 0; r < m; ++r) row_map[rows_s[r]] = static_cast<std::uint32_t>(r);
            for (std::size_t u = ub; u < ue; ++u) {
                const auto& desc = sym.updates[u];
                const std::uint32_t dc0 = sym.sup_start[desc.src_sup];
                const std::uint32_t dw = sym.sup_start[desc.src_sup + 1] - dc0;
                const std::size_t drb = sym.row_ptr[desc.src_sup];
                const std::size_t dm = sym.row_ptr[desc.src_sup + 1] - drb;
                const std::uint32_t* rows_d = sym.row_idx.data() + drb;
                const std::complex<double>* pan_d = l_vals_.data() + sym.panel_off[desc.src_sup];
                const double* d_diag = diag_.data() + dc0;

                for (std::uint32_t kc = 0; kc < dw; ++kc) {
                    const double dk = d_diag[kc];
                    const std::complex<double>* dcol = pan_d + static_cast<std::size_t>(kc) * dm;
                    for (std::uint32_t kp = desc.k_beg; kp < desc.k_end; ++kp) {
                        const std::uint32_t target_col = rows_d[kp] - c0;
                        const std::complex<double> cj = dcol[kp];
                        const double sr = cj.real() * dk;
                        const double si = -cj.imag() * dk; // conj(L[k, c]) * D[c]
                        if (sr == 0.0 && si == 0.0) continue;
                        std::complex<double>* dst_col = pan_s + static_cast<std::size_t>(target_col) * m;
                        for (std::size_t ip = kp; ip < dm; ++ip) {
                            const std::complex<double> li = dcol[ip];
                            dst_col[row_map[rows_d[ip]]] -= std::complex<double>{
                                li.real() * sr - li.imag() * si,
                                li.real() * si + li.imag() * sr};
                        }
                    }
                }
            }
            for (std::size_t r = 0; r < m; ++r) row_map[rows_s[r]] = kAbsent32;
        }

        // Dense Hermitian L D L* inside supernode s
        for (std::uint32_t jc = 0; jc < w; ++jc) {
            std::complex<double>* col_j = pan_s + static_cast<std::size_t>(jc) * m;
            for (std::uint32_t kc = 0; kc < jc; ++kc) {
                const std::complex<double>* col_k = pan_s + static_cast<std::size_t>(kc) * m;
                const std::complex<double> cj = col_k[jc];
                const double dk = diag_[c0 + kc];
                const double sr = cj.real() * dk;
                const double si = -cj.imag() * dk;
                if (sr == 0.0 && si == 0.0) continue;
                for (std::size_t ic = jc; ic < m; ++ic) {
                    const std::complex<double> li = col_k[ic];
                    col_j[ic] -= std::complex<double>{
                        li.real() * sr - li.imag() * si,
                        li.real() * si + li.imag() * sr};
                }
            }
            const double piv = col_j[jc].real();
            if (!(piv > 0.0 && std::isfinite(piv))) return false;
            diag_[c0 + jc] = piv;
            col_j[jc] = std::complex<double>{1.0, 0.0};
            const double inv_piv = 1.0 / piv;
            for (std::size_t ic = jc + 1; ic < m; ++ic) {
                col_j[ic] = std::complex<double>{col_j[ic].real() * inv_piv, col_j[ic].imag() * inv_piv};
            }
        }
        return true;
    };

    return run_symbolic_schedule(sym, factor_one);
}

void HermitianCholesky::solve_into(std::span<const std::complex<double>> rhs_old,
                                   std::span<std::complex<double>> out_old) const {
    if (!sym_ || sym_->n == 0) return;
    const SymbolicCholesky& sym = *sym_;
    for (std::size_t i = 0; i < sym.n; ++i) work_[i] = rhs_old[sym.perm[i]];

    for (std::size_t s = 0; s < sym.num_sup; ++s) {
        const std::uint32_t c0 = sym.sup_start[s];
        const std::uint32_t w = sym.sup_start[s + 1] - c0;
        const std::size_t rb = sym.row_ptr[s];
        const std::size_t m = sym.row_ptr[s + 1] - rb;
        const std::uint32_t* rows_s = sym.row_idx.data() + rb;
        const std::complex<double>* pan_s = l_vals_.data() + sym.panel_off[s];
        for (std::uint32_t jc = 0; jc < w; ++jc) {
            const std::complex<double> xj = work_[c0 + jc];
            if (xj.real() == 0.0 && xj.imag() == 0.0) continue;
            const std::complex<double>* col_j = pan_s + static_cast<std::size_t>(jc) * m;
            for (std::size_t ic = jc + 1; ic < m; ++ic) {
                work_[rows_s[ic]] -= col_j[ic] * xj;
            }
        }
    }
    for (std::size_t i = 0; i < sym.n; ++i) {
        const double inv_d = 1.0 / diag_[i];
        work_[i] = std::complex<double>{work_[i].real() * inv_d, work_[i].imag() * inv_d};
    }
    for (std::size_t s = sym.num_sup; s-- > 0;) {
        const std::uint32_t c0 = sym.sup_start[s];
        const std::uint32_t w = sym.sup_start[s + 1] - c0;
        const std::size_t rb = sym.row_ptr[s];
        const std::size_t m = sym.row_ptr[s + 1] - rb;
        const std::uint32_t* rows_s = sym.row_idx.data() + rb;
        const std::complex<double>* pan_s = l_vals_.data() + sym.panel_off[s];
        for (std::uint32_t jc = w; jc-- > 0;) {
            const std::complex<double>* col_j = pan_s + static_cast<std::size_t>(jc) * m;
            double xr = work_[c0 + jc].real();
            double xi = work_[c0 + jc].imag();
            for (std::size_t ic = jc + 1; ic < m; ++ic) {
                const std::complex<double> lval = col_j[ic];
                const std::complex<double> y = work_[rows_s[ic]];
                // minus conj(lval) * y
                xr -= (lval.real() * y.real() + lval.imag() * y.imag());
                xi -= (lval.real() * y.imag() - lval.imag() * y.real());
            }
            work_[c0 + jc] = std::complex<double>{xr, xi};
        }
    }
    for (std::size_t i = 0; i < sym.n; ++i) out_old[sym.perm[i]] = work_[i];
}

// -----------------------------------------------------------------------------
// Block2x2Cholesky (real 2x2-block symmetric L D L^T for CPU SLIM)
// -----------------------------------------------------------------------------

void Block2x2Cholesky::prepare(const SymbolicCholesky& sym) {
    sym_ = &sym;
    l_vals_.assign(sym.entry_count, Mat2{});
    diag_.assign(sym.n, std::array<double, 3>{});
    inv_diag_.assign(sym.n, std::array<double, 3>{});
    work_.resize(sym.n);
}

void Block2x2Cholesky::clear_values() {
    std::fill(l_vals_.begin(), l_vals_.end(), Mat2{});
    std::fill(diag_.begin(), diag_.end(), std::array<double, 3>{});
    std::fill(inv_diag_.begin(), inv_diag_.end(), std::array<double, 3>{});
}

std::size_t Block2x2Cholesky::slot_index(std::size_t old_i, std::size_t old_j) const noexcept {
    const std::uint32_t ni = sym_->inv_perm[old_i];
    const std::uint32_t nj = sym_->inv_perm[old_j];
    const std::uint32_t row = std::max(ni, nj);
    const std::uint32_t col = std::min(ni, nj);
    return sym_->lower_slot(row, col);
}

void Block2x2Cholesky::add_diagonal_shift(double shift) noexcept {
    if (!sym_) return;
    const SymbolicCholesky& sym = *sym_;
    for (std::size_t s = 0; s < sym.num_sup; ++s) {
        const std::uint32_t w = sym.sup_start[s + 1] - sym.sup_start[s];
        const std::size_t m = sym.row_ptr[s + 1] - sym.row_ptr[s];
        Mat2* pan = l_vals_.data() + sym.panel_off[s];
        for (std::uint32_t jc = 0; jc < w; ++jc) {
            Mat2& d = pan[static_cast<std::size_t>(jc) * m + jc];
            d.m00 += shift;
            d.m11 += shift;
        }
    }
}

bool Block2x2Cholesky::factor() {
    if (!sym_ || sym_->n == 0) return true;
    const SymbolicCholesky& sym = *sym_;
    const std::size_t max_t = surface_max_threads(16);
    const std::size_t nt = (sym.leaf_buckets.empty() || max_t <= 1)
        ? 1
        : std::min<std::size_t>(sym.leaf_buckets.size(), max_t);
    std::vector<std::vector<std::uint32_t>> maps(nt, std::vector<std::uint32_t>(sym.n, kAbsent32));

    auto factor_one = [&](std::size_t s, std::size_t tid) -> bool {
        auto& row_map = maps[tid];
        const std::uint32_t c0 = sym.sup_start[s];
        const std::uint32_t w = sym.sup_start[s + 1] - c0;
        const std::size_t rb = sym.row_ptr[s];
        const std::size_t m = sym.row_ptr[s + 1] - rb;
        const std::uint32_t* rows_s = sym.row_idx.data() + rb;
        Mat2* pan_s = l_vals_.data() + sym.panel_off[s];

        const std::size_t ub = sym.upd_ptr[s];
        const std::size_t ue = sym.upd_ptr[s + 1];
        if (ub < ue) {
            for (std::size_t r = 0; r < m; ++r) row_map[rows_s[r]] = static_cast<std::uint32_t>(r);
            for (std::size_t u = ub; u < ue; ++u) {
                const auto& desc = sym.updates[u];
                const std::uint32_t dc0 = sym.sup_start[desc.src_sup];
                const std::uint32_t dw = sym.sup_start[desc.src_sup + 1] - dc0;
                const std::size_t drb = sym.row_ptr[desc.src_sup];
                const std::size_t dm = sym.row_ptr[desc.src_sup + 1] - drb;
                const std::uint32_t* rows_d = sym.row_idx.data() + drb;
                const Mat2* pan_d = l_vals_.data() + sym.panel_off[desc.src_sup];

                for (std::uint32_t kc = 0; kc < dw; ++kc) {
                    const Mat2* dcol = pan_d + static_cast<std::size_t>(kc) * dm;
                    const auto [d00, d01, d11] = diag_[dc0 + kc];

                    for (std::uint32_t kp = desc.k_beg; kp < desc.k_end; ++kp) {
                        const std::uint32_t target_col = rows_d[kp] - c0;
                        const Mat2& lk = dcol[kp];
                        // F = D_c * lk^T (symmetric D_c times transpose of 2x2 lk)
                        const double f00 = d00 * lk.m00 + d01 * lk.m01;
                        const double f01 = d00 * lk.m10 + d01 * lk.m11;
                        const double f10 = d01 * lk.m00 + d11 * lk.m01;
                        const double f11 = d01 * lk.m10 + d11 * lk.m11;
                        Mat2* dst_col = pan_s + static_cast<std::size_t>(target_col) * m;
                        for (std::size_t ip = kp; ip < dm; ++ip) {
                            const Mat2& li = dcol[ip];
                            Mat2& out = dst_col[row_map[rows_d[ip]]];
                            out.m00 -= li.m00 * f00 + li.m01 * f10;
                            out.m01 -= li.m00 * f01 + li.m01 * f11;
                            out.m10 -= li.m10 * f00 + li.m11 * f10;
                            out.m11 -= li.m10 * f01 + li.m11 * f11;
                        }
                    }
                }
            }
            for (std::size_t r = 0; r < m; ++r) row_map[rows_s[r]] = kAbsent32;
        }

        // Dense 2x2 block L D L^T inside supernode s
        for (std::uint32_t jc = 0; jc < w; ++jc) {
            Mat2* col_j = pan_s + static_cast<std::size_t>(jc) * m;
            for (std::uint32_t kc = 0; kc < jc; ++kc) {
                const Mat2* col_k = pan_s + static_cast<std::size_t>(kc) * m;
                const auto [d00, d01, d11] = diag_[c0 + kc];
                const Mat2& lk = col_k[jc];
                const double f00 = d00 * lk.m00 + d01 * lk.m01;
                const double f01 = d00 * lk.m10 + d01 * lk.m11;
                const double f10 = d01 * lk.m00 + d11 * lk.m01;
                const double f11 = d01 * lk.m10 + d11 * lk.m11;
                for (std::size_t ic = jc; ic < m; ++ic) {
                    const Mat2& li = col_k[ic];
                    Mat2& out = col_j[ic];
                    out.m00 -= li.m00 * f00 + li.m01 * f10;
                    out.m01 -= li.m00 * f01 + li.m01 * f11;
                    out.m10 -= li.m10 * f00 + li.m11 * f10;
                    out.m11 -= li.m10 * f01 + li.m11 * f11;
                }
            }
            const Mat2& piv = col_j[jc];
            const double p00 = piv.m00;
            const double p11 = piv.m11;
            const double p01 = 0.5 * (piv.m01 + piv.m10);
            const double det = p00 * p11 - p01 * p01;
            if (!(p00 > 0.0 && det > 0.0 && std::isfinite(det))) return false;
            const double inv00 = p11 / det;
            const double inv01 = -p01 / det;
            const double inv11 = p00 / det;
            if (!(std::isfinite(inv00) && std::isfinite(inv01) && std::isfinite(inv11))) return false;
            diag_[c0 + jc] = {p00, p01, p11};
            inv_diag_[c0 + jc] = {inv00, inv01, inv11};
            col_j[jc] = Mat2{1.0, 0.0, 0.0, 1.0};
            for (std::size_t ic = jc + 1; ic < m; ++ic) {
                const Mat2& a = col_j[ic];
                col_j[ic] = Mat2{
                    a.m00 * inv00 + a.m01 * inv01,
                    a.m00 * inv01 + a.m01 * inv11,
                    a.m10 * inv00 + a.m11 * inv01,
                    a.m10 * inv01 + a.m11 * inv11};
            }
        }
        return true;
    };

    return run_symbolic_schedule(sym, factor_one);
}

void Block2x2Cholesky::solve_into(std::span<const std::array<double, 2>> rhs_old,
                                  std::span<std::array<double, 2>> out_old) const {
    if (!sym_ || sym_->n == 0) return;
    const SymbolicCholesky& sym = *sym_;
    for (std::size_t i = 0; i < sym.n; ++i) work_[i] = rhs_old[sym.perm[i]];

    for (std::size_t s = 0; s < sym.num_sup; ++s) {
        const std::uint32_t c0 = sym.sup_start[s];
        const std::uint32_t w = sym.sup_start[s + 1] - c0;
        const std::size_t rb = sym.row_ptr[s];
        const std::size_t m = sym.row_ptr[s + 1] - rb;
        const std::uint32_t* rows_s = sym.row_idx.data() + rb;
        const Mat2* pan_s = l_vals_.data() + sym.panel_off[s];
        for (std::uint32_t jc = 0; jc < w; ++jc) {
            const double x0 = work_[c0 + jc][0];
            const double x1 = work_[c0 + jc][1];
            const Mat2* col_j = pan_s + static_cast<std::size_t>(jc) * m;
            for (std::size_t ic = jc + 1; ic < m; ++ic) {
                const Mat2& lval = col_j[ic];
                auto& dst = work_[rows_s[ic]];
                dst[0] -= lval.m00 * x0 + lval.m01 * x1;
                dst[1] -= lval.m10 * x0 + lval.m11 * x1;
            }
        }
    }
    for (std::size_t i = 0; i < sym.n; ++i) {
        const auto [i00, i01, i11] = inv_diag_[i];
        const double y0 = work_[i][0];
        const double y1 = work_[i][1];
        work_[i] = {i00 * y0 + i01 * y1, i01 * y0 + i11 * y1};
    }
    for (std::size_t s = sym.num_sup; s-- > 0;) {
        const std::uint32_t c0 = sym.sup_start[s];
        const std::uint32_t w = sym.sup_start[s + 1] - c0;
        const std::size_t rb = sym.row_ptr[s];
        const std::size_t m = sym.row_ptr[s + 1] - rb;
        const std::uint32_t* rows_s = sym.row_idx.data() + rb;
        const Mat2* pan_s = l_vals_.data() + sym.panel_off[s];
        for (std::uint32_t jc = w; jc-- > 0;) {
            const Mat2* col_j = pan_s + static_cast<std::size_t>(jc) * m;
            double x0 = work_[c0 + jc][0];
            double x1 = work_[c0 + jc][1];
            for (std::size_t ic = jc + 1; ic < m; ++ic) {
                const Mat2& lval = col_j[ic];
                const auto& y = work_[rows_s[ic]];
                // L^T uses transpose of lval!
                x0 -= lval.m00 * y[0] + lval.m10 * y[1];
                x1 -= lval.m01 * y[0] + lval.m11 * y[1];
            }
            work_[c0 + jc] = {x0, x1};
        }
    }
    for (std::size_t i = 0; i < sym.n; ++i) out_old[sym.perm[i]] = work_[i];
}

} // namespace wf::flow::detail
