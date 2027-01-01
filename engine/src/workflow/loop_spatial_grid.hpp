#pragma once

#include "surface_pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_set>
#include <vector>

namespace wf::flow::detail {

using LoopUV = std::array<double, 2>;
inline constexpr std::size_t kLoopSpatialQueryGrain = 256;

inline double signed_loop_area2_2d(const std::vector<std::size_t>& loop,
                                   const std::vector<LoopUV>& uv) noexcept {
    const std::size_t m = loop.size();
    if (m < 3) return 0.0;
    long double a = 0.0L;
    for (std::size_t i = 0; i < m; ++i) {
        const LoopUV& p0 = uv[loop[i]];
        const LoopUV& p1 = uv[loop[(i + 1) % m]];
        a += static_cast<long double>(p0[0]) * static_cast<long double>(p1[1]) -
             static_cast<long double>(p1[0]) * static_cast<long double>(p0[1]);
    }
    return static_cast<double>(a);
}

struct LoopEdgeGrid2D {
    static constexpr std::size_t kMinCells = 16;
    static constexpr std::size_t kMaxCells = 16384;
    static constexpr std::size_t kMaxEdgeCells = 64;

    struct EdgeEntry {
        double x0 = 0.0;
        double y0 = 0.0;
        double x1 = 0.0;
        double y1 = 0.0;
        std::size_t va = 0;
        std::size_t vb = 0;
        std::uint32_t lid = 0;
        std::uint32_t eid = 0;
        double dhat = 0.0;
    };

    std::vector<EdgeEntry> edges;
    std::vector<std::uint32_t> ptr;
    std::vector<std::uint32_t> cur;
    std::vector<std::uint32_t> idx;
    std::vector<std::uint32_t> overflow;
    int gx = 0;
    int gy = 0;
    double gx0 = 0.0;
    double gy0 = 0.0;
    double gx1 = 0.0;
    double gy1 = 0.0;
    double inv_dx = 1.0;
    double inv_dy = 1.0;

    void reserve_for(std::size_t max_edges) {
        if (ptr.capacity() < kMaxCells + 1) ptr.reserve(kMaxCells + 1);
        if (cur.capacity() < kMaxCells) cur.reserve(kMaxCells);
        if (edges.capacity() < max_edges) edges.reserve(max_edges);
        const std::size_t target_idx = std::max<std::size_t>(max_edges * 16, 64);
        if (idx.capacity() < target_idx) idx.reserve(target_idx);
        const std::size_t target_ovf = std::max<std::size_t>(max_edges, 64);
        if (overflow.capacity() < target_ovf) overflow.reserve(target_ovf);
    }

    void build(std::size_t max_edge_cells = kMaxEdgeCells) {
        idx.clear();
        overflow.clear();
        gx = 0;
        gy = 0;
        if (edges.empty()) {
            ptr.assign(1, 0);
            return;
        }
        gx0 = std::numeric_limits<double>::infinity();
        gy0 = std::numeric_limits<double>::infinity();
        gx1 = -gx0;
        gy1 = -gy0;
        for (const auto& e : edges) {
            if (!std::isfinite(e.x0) || !std::isfinite(e.y0) ||
                !std::isfinite(e.x1) || !std::isfinite(e.y1)) {
                edges.clear();
                ptr.assign(1, 0);
                return;
            }
            gx0 = std::min(gx0, e.x0);
            gy0 = std::min(gy0, e.y0);
            gx1 = std::max(gx1, e.x1);
            gy1 = std::max(gy1, e.y1);
        }
        const double span_x = gx1 - gx0;
        const double span_y = gy1 - gy0;
        if (!std::isfinite(gx0) || !std::isfinite(gy0) ||
            !std::isfinite(span_x) || !std::isfinite(span_y)) {
            edges.clear();
            ptr.assign(1, 0);
            return;
        }

        const std::size_t target_cells =
            std::clamp<std::size_t>(edges.size() * 2, kMinCells, kMaxCells);
        const double sx = std::max(span_x, 1e-12);
        const double sy = std::max(span_y, 1e-12);
        const double tc_d = static_cast<double>(target_cells);
        const double aspect = std::clamp(sx / sy, 1.0 / tc_d, tc_d);
        int new_gx = static_cast<int>(std::lround(std::sqrt(tc_d * aspect)));
        new_gx = std::clamp(new_gx, 1, static_cast<int>(target_cells));
        int new_gy = static_cast<int>(std::lround(tc_d / static_cast<double>(new_gx)));
        new_gy = std::clamp(new_gy, 1, static_cast<int>(target_cells / static_cast<std::size_t>(new_gx)));
        gx = new_gx;
        gy = new_gy;
        const std::size_t cells = static_cast<std::size_t>(gx) * static_cast<std::size_t>(gy);

        inv_dx = static_cast<double>(gx) / sx;
        inv_dy = static_cast<double>(gy) / sy;
        auto cell_x = [&](double x) noexcept -> int {
            const double fx = (x - gx0) * inv_dx;
            if (!std::isfinite(fx) || fx <= 0.0) return 0;
            if (fx >= static_cast<double>(gx - 1)) return gx - 1;
            return static_cast<int>(fx);
        };
        auto cell_y = [&](double y) noexcept -> int {
            const double fy = (y - gy0) * inv_dy;
            if (!std::isfinite(fy) || fy <= 0.0) return 0;
            if (fy >= static_cast<double>(gy - 1)) return gy - 1;
            return static_cast<int>(fy);
        };

        ptr.assign(cells + 1, 0);
        const std::size_t n_edges = edges.size();
        for (std::size_t ei = 0; ei < n_edges; ++ei) {
            const auto& e = edges[ei];
            const int cx0 = cell_x(e.x0), cx1 = cell_x(e.x1);
            const int cy0 = cell_y(e.y0), cy1 = cell_y(e.y1);
            const std::size_t span_cells =
                static_cast<std::size_t>(cx1 - cx0 + 1) * static_cast<std::size_t>(cy1 - cy0 + 1);
            if (max_edge_cells > 0 && span_cells > max_edge_cells) {
                overflow.push_back(static_cast<std::uint32_t>(ei));
                continue;
            }
            for (int cy = cy0; cy <= cy1; ++cy) {
                const std::size_t row = static_cast<std::size_t>(cy) * static_cast<std::size_t>(gx);
                for (int cx = cx0; cx <= cx1; ++cx) {
                    ++ptr[row + static_cast<std::size_t>(cx) + 1];
                }
            }
        }
        for (std::size_t c = 0; c < cells; ++c) ptr[c + 1] += ptr[c];
        cur.resize(cells);
        std::copy(ptr.begin(), ptr.begin() + static_cast<std::ptrdiff_t>(cells), cur.begin());
        idx.resize(ptr[cells]);
        for (std::uint32_t ei = 0; ei < static_cast<std::uint32_t>(n_edges); ++ei) {
            const auto& e = edges[ei];
            const int cx0 = cell_x(e.x0), cx1 = cell_x(e.x1);
            const int cy0 = cell_y(e.y0), cy1 = cell_y(e.y1);
            const std::size_t span_cells =
                static_cast<std::size_t>(cx1 - cx0 + 1) * static_cast<std::size_t>(cy1 - cy0 + 1);
            if (max_edge_cells > 0 && span_cells > max_edge_cells) continue;
            for (int cy = cy0; cy <= cy1; ++cy) {
                const std::size_t row = static_cast<std::size_t>(cy) * static_cast<std::size_t>(gx);
                for (int cx = cx0; cx <= cx1; ++cx) {
                    idx[cur[row + static_cast<std::size_t>(cx)]++] = ei;
                }
            }
        }
    }

    template <typename Fn>
    void query(double qx0, double qy0, double qx1, double qy1,
               std::vector<std::uint32_t>& seen, std::uint32_t& stamp, Fn&& fn) const {
        if (edges.empty() || gx <= 0 || gy <= 0 ||
            !std::isfinite(qx0) || !std::isfinite(qy0) ||
            !std::isfinite(qx1) || !std::isfinite(qy1) ||
            qx1 < gx0 || qx0 > gx1 || qy1 < gy0 || qy0 > gy1) {
            return;
        }
        auto to_cell = [](double val, double origin, double inv_d, int dim) noexcept -> int {
            const double f = (val - origin) * inv_d;
            if (!std::isfinite(f) || f <= 0.0) return 0;
            if (f >= static_cast<double>(dim - 1)) return dim - 1;
            return static_cast<int>(f);
        };
        const int cx0 = to_cell(qx0, gx0, inv_dx, gx);
        const int cx1 = to_cell(qx1, gx0, inv_dx, gx);
        const int cy0 = to_cell(qy0, gy0, inv_dy, gy);
        const int cy1 = to_cell(qy1, gy0, inv_dy, gy);
        if (cx0 == cx1 && cy0 == cy1) {
            const std::size_t cell =
                static_cast<std::size_t>(cy0) * static_cast<std::size_t>(gx) +
                static_cast<std::size_t>(cx0);
            for (std::uint32_t p = ptr[cell]; p < ptr[cell + 1]; ++p) {
                fn(idx[p]);
            }
        } else {
            if (seen.size() < edges.size()) {
                seen.assign(edges.size(), 0);
                stamp = 0;
            }
            if (++stamp == 0) {
                std::fill(seen.begin(), seen.end(), std::uint32_t{0});
                stamp = 1;
            }
            for (int cy = cy0; cy <= cy1; ++cy) {
                const std::size_t row = static_cast<std::size_t>(cy) * static_cast<std::size_t>(gx);
                for (int cx = cx0; cx <= cx1; ++cx) {
                    const std::size_t cell = row + static_cast<std::size_t>(cx);
                    for (std::uint32_t p = ptr[cell]; p < ptr[cell + 1]; ++p) {
                        const std::uint32_t ei = idx[p];
                        if (seen[ei] == stamp) continue;
                        seen[ei] = stamp;
                        fn(ei);
                    }
                }
            }
        }
        for (std::uint32_t ei : overflow) {
            const auto& e = edges[ei];
            if (qx1 < e.x0 || e.x1 < qx0 || qy1 < e.y0 || e.y1 < qy0) continue;
            fn(ei);
        }
    }
};

struct LoopSpatialWorkspace {
    struct alignas(64) WorkerScratch {
        std::vector<std::uint32_t> seen;
        std::uint32_t stamp = 0;
    };

    struct BarrierScatterTerm {
        std::size_t vv = 0;
        std::size_t va = 0;
        std::size_t vb = 0;
        double t = 0.0;
        double e_term = 0.0;
        double f_mag = 0.0;
        double nx = 0.0;
        double ny = 0.0;
        double h_iso = 0.0;
    };

    LoopEdgeGrid2D grid;
    std::vector<WorkerScratch> workers;
    std::vector<std::uint8_t> worker_ok;
    std::vector<double> worker_tmax;
    std::vector<double> worker_ebar;
    std::vector<std::vector<BarrierScatterTerm>> worker_terms;

    void prepare(std::size_t max_edges, std::size_t max_workers = 1) {
        const std::size_t nw = std::max<std::size_t>(1, max_workers);
        grid.reserve_for(max_edges);
        if (workers.size() < nw) workers.resize(nw);
        if (worker_ok.size() < nw) worker_ok.resize(nw, 1);
        if (worker_tmax.size() < nw) worker_tmax.resize(nw, 1.0);
        if (worker_ebar.size() < nw) worker_ebar.resize(nw, 0.0);
        if (worker_terms.size() < nw) worker_terms.resize(nw);
        const std::size_t term_cap = std::max<std::size_t>(64, max_edges / nw);
        for (std::size_t t = 0; t < nw; ++t) {
            if (workers[t].seen.size() < max_edges) {
                workers[t].seen.assign(max_edges, 0);
                workers[t].stamp = 0;
            }
            if (worker_terms[t].capacity() < term_cap) {
                worker_terms[t].reserve(term_cap);
            }
        }
    }
};

inline bool validate_hole_loops_topology(const std::vector<std::vector<std::size_t>>& holes,
                                         std::size_t nv) noexcept {
    std::unordered_set<std::size_t> seen_v;
    for (const auto& lp : holes) {
        const std::size_t m = lp.size();
        if (m < 3) return false;
        seen_v.clear();
        seen_v.reserve(m * 2);
        for (std::size_t k = 0; k < m; ++k) {
            const std::size_t v = lp[k];
            if (v >= nv) return false;
            if (!seen_v.insert(v).second) return false;
        }
    }
    return true;
}

inline bool hole_loops_valid_2d(const std::vector<std::vector<std::size_t>>& holes,
                                const std::vector<double>& area_signs,
                                const std::vector<LoopUV>& x,
                                LoopSpatialWorkspace* ws = nullptr,
                                ScopedPool* pool = nullptr,
                                bool topology_validated = false) noexcept {
    const std::size_t nh = holes.size();
    if (nh != area_signs.size()) return false;
    auto cr = [](const LoopUV& a, const LoopUV& b, const LoopUV& c) noexcept -> double {
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    };
    auto seg_hit = [&](const LoopUV& a0, const LoopUV& a1, const LoopUV& b0, const LoopUV& b1) noexcept -> bool {
        const double ax0 = std::min(a0[0], a1[0]), ax1 = std::max(a0[0], a1[0]);
        const double ay0 = std::min(a0[1], a1[1]), ay1 = std::max(a0[1], a1[1]);
        const double bx0 = std::min(b0[0], b1[0]), bx1 = std::max(b0[0], b1[0]);
        const double by0 = std::min(b0[1], b1[1]), by1 = std::max(b0[1], b1[1]);
        if (ax1 < bx0 || bx1 < ax0 || ay1 < by0 || by1 < ay0) return false;
        const double o1 = cr(a0, a1, b0), o2 = cr(a0, a1, b1);
        const double o3 = cr(b0, b1, a0), o4 = cr(b0, b1, a1);
        return ((o1 >= 0.0 && o2 <= 0.0) || (o1 <= 0.0 && o2 >= 0.0)) &&
               ((o3 >= 0.0 && o4 <= 0.0) || (o3 <= 0.0 && o4 >= 0.0));
    };

    std::size_t total_edges = 0;
    for (const auto& lp : holes) total_edges += lp.size();
    LoopSpatialWorkspace local_ws;
    LoopSpatialWorkspace& active_ws = ws ? *ws : local_ws;
    const std::size_t pool_threads = pool ? pool->size() : 1;
    active_ws.prepare(total_edges, pool_threads);
    auto& grid = active_ws.grid;
    grid.edges.clear();

    if (!topology_validated) {
        std::unordered_set<std::size_t> seen_v;
        for (std::size_t h = 0; h < nh; ++h) {
            const auto& lp = holes[h];
            const std::size_t m = lp.size();
            if (m < 3) return false;
            seen_v.clear();
            seen_v.reserve(m * 2);
            for (std::size_t k = 0; k < m; ++k) {
                const std::size_t v = lp[k];
                if (v >= x.size() || !std::isfinite(x[v][0]) || !std::isfinite(x[v][1])) return false;
                if (!seen_v.insert(v).second) return false;
            }
        }
    } else {
        for (std::size_t h = 0; h < nh; ++h) {
            const auto& lp = holes[h];
            const std::size_t m = lp.size();
            if (m < 3) return false;
            for (std::size_t k = 0; k < m; ++k) {
                const std::size_t v = lp[k];
                if (v >= x.size() || !std::isfinite(x[v][0]) || !std::isfinite(x[v][1])) return false;
            }
        }
    }

    for (std::size_t h = 0; h < nh; ++h) {
        const auto& lp = holes[h];
        const std::size_t m = lp.size();
        const double a2 = signed_loop_area2_2d(lp, x);
        double sum_e2 = 0.0;
        for (std::size_t k = 0; k < m; ++k) {
            const LoopUV& pb = x[lp[k]];
            const LoopUV& pc = x[lp[(k + 1) % m]];
            const double ex = pc[0] - pb[0], ey = pc[1] - pb[1];
            sum_e2 += ex * ex + ey * ey;
        }
        if (!(std::isfinite(sum_e2) && sum_e2 > 0.0 &&
              std::isfinite(a2) && area_signs[h] * a2 > 1e-16 * sum_e2)) {
            return false;
        }
        for (std::size_t k = 0; k < m; ++k) {
            const std::size_t va = lp[k];
            const std::size_t vb = lp[(k + 1) % m];
            const LoopUV& pa = x[lp[(k + m - 1) % m]];
            const LoopUV& pb = x[va];
            const LoopUV& pc = x[vb];
            const double ux = pa[0] - pb[0], uy = pa[1] - pb[1];
            const double wx = pc[0] - pb[0], wy = pc[1] - pb[1];
            const double lu = std::hypot(ux, uy), lw = std::hypot(wx, wy);
            if (!(lu > 0.0 && lw > 0.0)) return false;
            if (std::abs(ux * wy - uy * wx) <= 1e-12 * lu * lw && (ux * wx + uy * wy) > 0.0) {
                return false;
            }
            grid.edges.push_back({std::min(pb[0], pc[0]), std::min(pb[1], pc[1]),
                                  std::max(pb[0], pc[0]), std::max(pb[1], pc[1]),
                                  va, vb, static_cast<std::uint32_t>(h), static_cast<std::uint32_t>(k), 0.0});
        }
    }

    grid.build();
    const std::size_t n_edges = grid.edges.size();
    if (n_edges == 0) return true;

    auto check_range = [&](std::size_t tid, std::size_t beg, std::size_t end) {
        auto& scratch = active_ws.workers[tid];
        bool loc_ok = true;
        for (std::size_t qi_s = beg; qi_s < end && loc_ok; ++qi_s) {
            const auto qi = static_cast<std::uint32_t>(qi_s);
            const auto& q = grid.edges[qi];
            grid.query(q.x0, q.y0, q.x1, q.y1, scratch.seen, scratch.stamp, [&](std::uint32_t ei) {
                if (!loc_ok || ei <= qi) return;
                const auto& e = grid.edges[ei];
                if (q.lid == e.lid) {
                    const std::size_t m = holes[q.lid].size();
                    const std::uint32_t diff = (q.eid > e.eid) ? (q.eid - e.eid) : (e.eid - q.eid);
                    if (diff == 0 || diff == 1 || diff + 1 == m) return;
                }
                if (seg_hit(x[q.va], x[q.vb], x[e.va], x[e.vb])) loc_ok = false;
            });
        }
        active_ws.worker_ok[tid] = loc_ok ? std::uint8_t{1} : std::uint8_t{0};
    };

    if (pool && pool->size() > 1 && n_edges >= 2 * kLoopSpatialQueryGrain) {
        const std::size_t max_t =
            std::clamp<std::size_t>(n_edges / kLoopSpatialQueryGrain, 1, pool->size());
        std::fill_n(active_ws.worker_ok.begin(), max_t, std::uint8_t{1});
        pool->parallel_chunks(n_edges, kLoopSpatialQueryGrain,
                              [&](std::size_t tid, std::size_t, std::size_t beg, std::size_t end) {
                                  check_range(tid, beg, end);
                              });
        for (std::size_t t = 0; t < max_t; ++t) {
            if (!active_ws.worker_ok[t]) return false;
        }
        return true;
    }

    check_range(0, 0, n_edges);
    return active_ws.worker_ok[0] != 0;
}

inline double hole_loop_ccd_step(const std::vector<std::vector<std::size_t>>& holes,
                                 const std::vector<LoopUV>& uv,
                                 const std::vector<LoopUV>& du,
                                 LoopSpatialWorkspace* ws = nullptr,
                                 ScopedPool* pool = nullptr,
                                 bool topology_validated = false) {
    const std::size_t nh = holes.size();
    if (nh == 0) return 1.0;
    for (const auto& lp : holes) {
        if (!topology_validated && lp.size() < 3) return 0.0;
        for (std::size_t v : lp) {
            if (v >= uv.size() || v >= du.size() ||
                !std::isfinite(uv[v][0]) || !std::isfinite(uv[v][1]) ||
                !std::isfinite(du[v][0]) || !std::isfinite(du[v][1])) {
                return 0.0;
            }
        }
    }
    struct Box2 {
        double x0, y0, x1, y1;
    };
    auto box_overlaps = [](const Box2& a, const Box2& b) noexcept -> bool {
        return !(a.x1 < b.x0 || b.x1 < a.x0 || a.y1 < b.y0 || b.y1 < a.y0);
    };
    auto swept_pt = [&](std::size_t v) noexcept -> Box2 {
        const double px = uv[v][0], py = uv[v][1];
        const double qx = px + du[v][0], qy = py + du[v][1];
        return {std::min(px, qx), std::min(py, qy), std::max(px, qx), std::max(py, qy)};
    };
    auto solve_orient_roots = [&](std::size_t va, std::size_t vb, std::size_t vc, auto&& cb) {
        const double e1x = uv[vb][0] - uv[va][0], e1y = uv[vb][1] - uv[va][1];
        const double e2x = uv[vc][0] - uv[va][0], e2y = uv[vc][1] - uv[va][1];
        const double d1x = du[vb][0] - du[va][0], d1y = du[vb][1] - du[va][1];
        const double d2x = du[vc][0] - du[va][0], d2y = du[vc][1] - du[va][1];
        const double c_q = e1x * e2y - e1y * e2x;
        const double b_q = (e1x * d2y - e1y * d2x) + (d1x * e2y - d1y * e2x);
        const double a_q = d1x * d2y - d1y * d2x;
        if (std::abs(a_q) <= 1e-15 * (std::abs(b_q) + std::abs(c_q))) {
            if (std::abs(b_q) > 0.0) {
                const double r = -c_q / b_q;
                if (std::isfinite(r) && r > 0.0) cb(r);
            }
        } else {
            const double disc = b_q * b_q - 4.0 * a_q * c_q;
            if (disc >= 0.0 && std::isfinite(disc)) {
                const double s = std::sqrt(disc);
                const double q_cit = -0.5 * (b_q + (b_q >= 0.0 ? s : -s));
                if (std::abs(a_q) > 0.0) {
                    const double r1 = q_cit / a_q;
                    if (std::isfinite(r1) && r1 > 0.0) cb(r1);
                }
                if (std::abs(q_cit) > 0.0) {
                    const double r2 = c_q / q_cit;
                    if (std::isfinite(r2) && r2 > 0.0) cb(r2);
                } else {
                    const double r2 = (-b_q + (b_q >= 0.0 ? s : -s)) / (2.0 * a_q);
                    if (std::isfinite(r2) && r2 > 0.0) cb(r2);
                }
            }
        }
    };

    std::size_t total_edges = 0;
    for (const auto& lp : holes) total_edges += lp.size();
    LoopSpatialWorkspace local_ws;
    LoopSpatialWorkspace& active_ws = ws ? *ws : local_ws;
    const std::size_t pool_threads = pool ? pool->size() : 1;
    active_ws.prepare(total_edges, pool_threads);
    auto& grid = active_ws.grid;
    grid.edges.clear();
    double t_max = 1.0;

    for (std::size_t h = 0; h < nh; ++h) {
        const auto& lp = holes[h];
        const std::size_t m = lp.size();
        for (std::size_t i = 0; i < m; ++i) {
            const std::size_t va = lp[i];
            const std::size_t vb = lp[(i + 1) % m];
            const Box2 ba = swept_pt(va);
            const Box2 bb = swept_pt(vb);
            grid.edges.push_back({std::min(ba.x0, bb.x0), std::min(ba.y0, bb.y0),
                                  std::max(ba.x1, bb.x1), std::max(ba.y1, bb.y1),
                                  va, vb, static_cast<std::uint32_t>(h), static_cast<std::uint32_t>(i), 0.0});

            // Edge collapse root.
            const double e0x = uv[vb][0] - uv[va][0], e0y = uv[vb][1] - uv[va][1];
            const double dex = du[vb][0] - du[va][0], dey = du[vb][1] - du[va][1];
            const double l0_2 = e0x * e0x + e0y * e0y;
            const double dde = dex * dex + dey * dey;
            if (l0_2 > 0.0 && dde > 1e-30 * l0_2) {
                const double tm = -(e0x * dex + e0y * dey) / dde;
                if (std::isfinite(tm) && tm > 0.0 && 0.8 * tm < t_max) {
                    const double ex = e0x + tm * dex, ey = e0y + tm * dey;
                    if (ex * ex + ey * ey <= 1e-18 * l0_2) {
                        t_max = std::min(t_max, 0.8 * tm);
                    }
                }
            }
        }

        // Adjacent hinge 180-degree fold root.
        for (std::size_t k = 0; k < m; ++k) {
            const std::size_t va = lp[(k + m - 1) % m];
            const std::size_t vb = lp[k];
            const std::size_t vc = lp[(k + 1) % m];
            solve_orient_roots(va, vb, vc, [&](double r) {
                if (0.8 * r >= t_max) return;
                const double ux = (uv[va][0] - uv[vb][0]) + r * (du[va][0] - du[vb][0]);
                const double uy = (uv[va][1] - uv[vb][1]) + r * (du[va][1] - du[vb][1]);
                const double wx = (uv[vc][0] - uv[vb][0]) + r * (du[vc][0] - du[vb][0]);
                const double wy = (uv[vc][1] - uv[vb][1]) + r * (du[vc][1] - du[vb][1]);
                const double lu = std::hypot(ux, uy), lw = std::hypot(wx, wy);
                if (lu == 0.0 || lw == 0.0 || (ux * wx + uy * wy) >= -1e-7 * lu * lw) {
                    t_max = std::min(t_max, 0.8 * r);
                }
            });
        }
    }

    grid.build(LoopEdgeGrid2D::kMaxEdgeCells);
    const std::size_t n_edges = grid.edges.size();
    if (n_edges == 0) return std::max(0.0, t_max);

    const double base_tmax = t_max;
    auto query_range = [&](std::size_t tid, std::size_t beg, std::size_t end) {
        auto& scratch = active_ws.workers[tid];
        double loc_tmax = base_tmax;
        for (std::size_t qi = beg; qi < end; ++qi) {
            const std::size_t vv = grid.edges[qi].va;
            const Box2 bv = swept_pt(vv);
            grid.query(bv.x0, bv.y0, bv.x1, bv.y1, scratch.seen, scratch.stamp, [&](std::uint32_t ei) {
                const auto& e = grid.edges[ei];
                if (vv == e.va || vv == e.vb) return;
                const Box2 eb{e.x0, e.y0, e.x1, e.y1};
                if (!box_overlaps(bv, eb)) return;
                const double e0x = uv[e.vb][0] - uv[e.va][0], e0y = uv[e.vb][1] - uv[e.va][1];
                const double l0_2_e = e0x * e0x + e0y * e0y;
                solve_orient_roots(e.va, e.vb, vv, [&](double r) {
                    if (0.8 * r >= loc_tmax) return;
                    const double abx = (uv[e.vb][0] - uv[e.va][0]) + r * (du[e.vb][0] - du[e.va][0]);
                    const double aby = (uv[e.vb][1] - uv[e.va][1]) + r * (du[e.vb][1] - du[e.va][1]);
                    const double avx = (uv[vv][0] - uv[e.va][0]) + r * (du[vv][0] - du[e.va][0]);
                    const double avy = (uv[vv][1] - uv[e.va][1]) + r * (du[vv][1] - du[e.va][1]);
                    const double ab2 = abx * abx + aby * aby;
                    const double dot_av = avx * abx + avy * aby;
                    if (ab2 <= 1e-18 * l0_2_e || (dot_av >= -1e-7 * ab2 && dot_av <= (1.0 + 1e-7) * ab2)) {
                        loc_tmax = std::min(loc_tmax, 0.8 * r);
                    }
                });
            });
        }
        active_ws.worker_tmax[tid] = loc_tmax;
    };

    if (pool && pool->size() > 1 && n_edges >= 2 * kLoopSpatialQueryGrain) {
        const std::size_t max_t =
            std::clamp<std::size_t>(n_edges / kLoopSpatialQueryGrain, 1, pool->size());
        std::fill_n(active_ws.worker_tmax.begin(), max_t, base_tmax);
        pool->parallel_chunks(n_edges, kLoopSpatialQueryGrain,
                              [&](std::size_t tid, std::size_t, std::size_t beg, std::size_t end) {
                                  query_range(tid, beg, end);
                              });
        for (std::size_t t = 0; t < max_t; ++t) {
            t_max = std::min(t_max, active_ws.worker_tmax[t]);
        }
    } else {
        query_range(0, 0, n_edges);
        t_max = std::min(t_max, active_ws.worker_tmax[0]);
    }
    return std::max(0.0, t_max);
}

}  // namespace wf::flow::detail
