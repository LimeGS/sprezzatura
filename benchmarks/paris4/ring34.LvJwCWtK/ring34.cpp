#include "arc.hpp"
#include <Eigen/CholmodSupport>
#include <malloc.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {
constexpr double spacing_um = 34.56;
constexpr double reg_lambda = 1e-4;
constexpr double floor_scale = 1e-10;

using Triplet = Eigen::Triplet<double, int>;
using Cholmod = Eigen::CholmodSupernodalLLT<Matrix>;

double peak_rss_mb() {
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            double kb = 0;
            iss >> kb;
            return kb / 1024.0;
        }
    }
    return 0.0;
}

double live_rss_mb() {
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            double kb = 0;
            iss >> kb;
            return kb / 1024.0;
        }
    }
    return 0.0;
}

double eval_field(const PhysicalGrid& g, const Dense& x, Vec p) {
    double v = 0;
    for (auto [i, w] : basis(g, p)) v += w * x[static_cast<Eigen::Index>(i)];
    return v;
}

// Independent long-double normal-equation residual check directly from CoherenceRows + regularizer.
double independent_residual(const PhysicalGrid& g, const CoherenceRows& cr, size_t ntraces,
                            double lambda, int order, const Dense& sol) {
    const auto [nz, ny, nx] = g.shape;
    const size_t nodes = nz * ny * nx;
    const size_t total = nodes + ntraces;
    std::vector<long double> res(total, 0.0L), rhs(total, 0.0L);

    auto add_term = [&](const std::vector<Term>& terms, double target, double w) {
        long double r = -static_cast<long double>(target);
        for (auto [i, c] : terms) r += static_cast<long double>(c) * sol[static_cast<Eigen::Index>(i)];
        for (auto [i, c] : terms) {
            if (!i) continue;
            res[i] += static_cast<long double>(w) * c * r;
            rhs[i] += static_cast<long double>(w) * c * target;
        }
    };

    const size_t plane = ny * nx;
    check(order == 2, "order 2 required");
    size_t stride = 1;
    for (size_t width : {nx, ny, nz}) {
        for (size_t i = 0; i < nodes; ++i) {
            const size_t k = (i / stride) % width;
            if (!k || k + 1 == width) continue;
            add_term({{i - stride, 1.0}, {i, -2.0}, {i + stride, 1.0}}, 0.0, lambda);
        }
        stride *= width;
    }
    const double floor_lam = floor_scale * lambda;
    for (size_t z = 0; z < nz; ++z)
        for (size_t y = 0; y < ny; ++y)
            for (size_t x = 0; x < nx; ++x) {
                const size_t i = z * plane + y * nx + x;
                if (x + 1 < nx) add_term({{i, 1.0}, {i + 1, -1.0}}, 0.0, floor_lam);
                if (y + 1 < ny) add_term({{i, 1.0}, {i + nx, -1.0}}, 0.0, floor_lam);
                if (z + 1 < nz) add_term({{i, 1.0}, {i + plane, -1.0}}, 0.0, floor_lam);
            }

    for (size_t j = 0; j < cr.rows.size(); ++j) {
        const auto& a = cr.rows[j];
        const auto group = cr.groups.at(j);
        if (group < 0) add_term(a.terms, a.target, a.weight);
        else if (size_t(group) < ntraces) {
            auto t = a.terms;
            t.push_back({nodes + size_t(group), -1.0});
            add_term(t, a.target, a.weight);
        } else {
            const auto& b = cr.rows.at(++j);
            std::map<size_t, double> diff;
            for (auto [i, w] : a.terms) diff[i] -= w;
            for (auto [i, w] : b.terms) diff[i] += w;
            std::vector<Term> t;
            for (auto [i, w] : diff) if (w) t.push_back({i, w});
            add_term(t, b.target - a.target, a.weight / 2.0);
        }
    }
    res[0] = sol[0];
    long double r2 = 0, b2 = 0;
    for (size_t i = 0; i < total; ++i) {
        r2 += res[i] * res[i];
        b2 += rhs[i] * rhs[i];
    }
    const long double scale = std::max(1.0L, std::sqrt(b2));
    return static_cast<double>(std::sqrt(r2) / scale);
}

struct BBoxXY {
    uint16_t x0, x1, y0, y1;
};

// Flat CSR storage + matrix-free Schur complement operator M_W on grid unknowns W (W[0] = 0).
struct FastOperator {
    ShapeZYX shape{};
    size_t nodes = 0, ntraces = 0;
    double lambda = 0, floor_lam = 0;

    // Direct rows (ungrouped + folded edge-increment rows).
    std::vector<size_t> dir_ptr{0};
    std::vector<uint32_t> dir_idx;
    std::vector<double> dir_val, dir_w, dir_target;
    std::vector<BBoxXY> dir_box;

    // Grouped trace rows (0 <= g < ntraces).
    std::vector<size_t> grp_ptr{0};
    std::vector<uint32_t> grp_idx, grp_trace;
    std::vector<double> grp_val, grp_w, grp_target;
    std::vector<BBoxXY> grp_box;
    std::vector<double> trace_mass;

    FastOperator(ShapeZYX sh, const CoherenceRows& cr, size_t nt, double lam)
        : shape(sh), nodes(sh[0] * sh[1] * sh[2]), ntraces(nt),
          lambda(lam), floor_lam(floor_scale * lam), trace_mass(nt, 0.0) {
        check(nodes > 0 && nodes < UINT32_MAX, "grid size overflow");
        const size_t nx = shape[2], ny = shape[1];
        check(nx < UINT16_MAX && ny < UINT16_MAX, "xy extent overflow");

        auto box_of = [&](const std::vector<Term>& terms) {
            uint16_t x0 = UINT16_MAX, x1 = 0, y0 = UINT16_MAX, y1 = 0;
            for (auto [i, c] : terms) {
                if (c == 0) continue;
                const uint16_t x = static_cast<uint16_t>(i % nx);
                const uint16_t y = static_cast<uint16_t>((i / nx) % ny);
                x0 = std::min(x0, x); x1 = std::max(x1, x);
                y0 = std::min(y0, y); y1 = std::max(y1, y);
            }
            if (x0 > x1) x0 = x1 = y0 = y1 = 0;
            return BBoxXY{x0, x1, y0, y1};
        };

        auto push_direct = [&](const std::vector<Term>& terms, double target, double w) {
            if (w == 0 || terms.empty()) return;
            for (auto [i, c] : terms) {
                if (c == 0) continue;
                dir_idx.push_back(static_cast<uint32_t>(i));
                dir_val.push_back(c);
            }
            if (dir_idx.size() == dir_ptr.back()) return;
            dir_ptr.push_back(dir_idx.size());
            dir_w.push_back(w);
            dir_target.push_back(target);
            dir_box.push_back(box_of(terms));
        };

        std::vector<std::pair<uint32_t, double>> tmp;
        for (size_t j = 0; j < cr.rows.size(); ++j) {
            const auto& a = cr.rows[j];
            const auto group = cr.groups.at(j);
            if (group < 0) {
                push_direct(a.terms, a.target, a.weight);
            } else if (size_t(group) < ntraces) {
                const size_t g = static_cast<size_t>(group);
                trace_mass[g] += a.weight;
                for (auto [i, c] : a.terms) {
                    if (c == 0) continue;
                    grp_idx.push_back(static_cast<uint32_t>(i));
                    grp_val.push_back(c);
                }
                grp_ptr.push_back(grp_idx.size());
                grp_w.push_back(a.weight);
                grp_target.push_back(a.target);
                grp_trace.push_back(static_cast<uint32_t>(g));
                grp_box.push_back(box_of(a.terms));
            } else {
                const auto& b = cr.rows.at(++j);
                check(cr.groups.at(j) == group && a.weight == b.weight, "edge pair mismatch");
                tmp.clear();
                for (auto [i, w] : a.terms) tmp.emplace_back(static_cast<uint32_t>(i), -w);
                for (auto [i, w] : b.terms) tmp.emplace_back(static_cast<uint32_t>(i), w);
                std::sort(tmp.begin(), tmp.end(), [](auto p, auto q) { return p.first < q.first; });
                std::vector<Term> t;
                for (size_t k = 0; k < tmp.size();) {
                    size_t e = k + 1;
                    double s = tmp[k].second;
                    while (e < tmp.size() && tmp[e].first == tmp[k].first) s += tmp[e++].second;
                    if (s != 0.0) t.push_back({tmp[k].first, s});
                    k = e;
                }
                push_direct(t, b.target - a.target, a.weight / 2.0);
            }
        }
    }

    Dense build_rhs() const {
        Dense b = Dense::Zero(static_cast<Eigen::Index>(nodes));
        for (size_t r = 0; r < dir_w.size(); ++r) {
            const double f = dir_w[r] * dir_target[r];
            for (size_t k = dir_ptr[r]; k < dir_ptr[r + 1]; ++k) {
                const uint32_t col = dir_idx[k];
                if (col) b[col] += dir_val[k] * f;
            }
        }
        std::vector<double> ubar(ntraces, 0.0);
        for (size_t r = 0; r < grp_w.size(); ++r)
            ubar[grp_trace[r]] += grp_w[r] * grp_target[r];
        for (size_t g = 0; g < ntraces; ++g)
            if (trace_mass[g] > 0) ubar[g] /= trace_mass[g];
        for (size_t r = 0; r < grp_w.size(); ++r) {
            const double f = grp_w[r] * (grp_target[r] - ubar[grp_trace[r]]);
            for (size_t k = grp_ptr[r]; k < grp_ptr[r + 1]; ++k) {
                const uint32_t col = grp_idx[k];
                if (col) b[col] += grp_val[k] * f;
            }
        }
        b[0] = 0.0;
        return b;
    }

    Dense recover_full_solution(const Dense& w) const {
        Dense full = Dense::Zero(static_cast<Eigen::Index>(nodes + ntraces));
        full.head(static_cast<Eigen::Index>(nodes)) = w;
        full[0] = 0.0;
        std::vector<double> acc(ntraces, 0.0);
        for (size_t r = 0; r < grp_w.size(); ++r) {
            double s = -grp_target[r];
            for (size_t k = grp_ptr[r]; k < grp_ptr[r + 1]; ++k)
                s += grp_val[k] * w[grp_idx[k]];
            acc[grp_trace[r]] += grp_w[r] * s;
        }
        for (size_t g = 0; g < ntraces; ++g)
            if (trace_mass[g] > 0)
                full[static_cast<Eigen::Index>(nodes + g)] = acc[g] / trace_mass[g];
        return full;
    }

    void matvec(const Dense& x, Dense& y, std::vector<double>& d_buf,
                std::vector<double>& g_buf, std::vector<double>& mu_buf) const {
        const size_t nz = shape[0], ny = shape[1], nx = shape[2];
        const size_t plane = ny * nx;
        const double* xp = x.data();
        double* yp = y.data();
        const double lam = lambda, fl = floor_lam;

        auto axis_1d = [lam, fl](const double* base, size_t k, size_t W, size_t S) {
            double acc = 0.0;
            const double xk = base[k * S];
            if (W >= 3) {
                if (k >= 2) acc += lam * (base[(k - 2) * S] - 2.0 * base[(k - 1) * S] + xk);
                if (k >= 1 && k + 1 < W) acc -= 2.0 * lam * (base[(k - 1) * S] - 2.0 * xk + base[(k + 1) * S]);
                if (k + 2 < W) acc += lam * (xk - 2.0 * base[(k + 1) * S] + base[(k + 2) * S]);
            }
            if (k > 0) acc += fl * (xk - base[(k - 1) * S]);
            if (k + 1 < W) acc += fl * (xk - base[(k + 1) * S]);
            return acc;
        };

        #pragma omp parallel for collapse(2) schedule(static)
        for (size_t z = 0; z < nz; ++z) {
            for (size_t y0 = 0; y0 < ny; ++y0) {
                const size_t row_base = z * plane + y0 * nx;
                for (size_t x0 = 0; x0 < nx; ++x0) {
                    const size_t i = row_base + x0;
                    if (!i) { yp[0] = 0.0; continue; }
                    double v = axis_1d(xp + row_base, x0, nx, 1);
                    v += axis_1d(xp + z * plane + x0, y0, ny, nx);
                    v += axis_1d(xp + y0 * nx + x0, z, nz, plane);
                    yp[i] = v;
                }
            }
        }

        const size_t ndir = dir_w.size(), ngrp = grp_w.size();
        d_buf.resize(ndir);
        g_buf.resize(ngrp);

        #pragma omp parallel for schedule(static)
        for (size_t r = 0; r < ndir; ++r) {
            double s = 0.0;
            for (size_t k = dir_ptr[r]; k < dir_ptr[r + 1]; ++k)
                s += dir_val[k] * xp[dir_idx[k]];
            d_buf[r] = dir_w[r] * s;
        }

        #pragma omp parallel for schedule(static)
        for (size_t r = 0; r < ngrp; ++r) {
            double s = 0.0;
            for (size_t k = grp_ptr[r]; k < grp_ptr[r + 1]; ++k)
                s += grp_val[k] * xp[grp_idx[k]];
            g_buf[r] = s;
        }

        mu_buf.assign(ntraces, 0.0);
        for (size_t r = 0; r < ngrp; ++r)
            mu_buf[grp_trace[r]] += grp_w[r] * g_buf[r];
        for (size_t g = 0; g < ntraces; ++g)
            if (trace_mass[g] > 0) mu_buf[g] /= trace_mass[g];

        // Deterministic scatter keeps PCG bit-exact across thread schedules.
        for (size_t r = 0; r < ndir; ++r) {
            const double f = d_buf[r];
            for (size_t k = dir_ptr[r]; k < dir_ptr[r + 1]; ++k) {
                const uint32_t col = dir_idx[k];
                if (col) yp[col] += dir_val[k] * f;
            }
        }
        for (size_t r = 0; r < ngrp; ++r) {
            const double f = grp_w[r] * (g_buf[r] - mu_buf[grp_trace[r]]);
            for (size_t k = grp_ptr[r]; k < grp_ptr[r + 1]; ++k) {
                const uint32_t col = grp_idx[k];
                if (col) yp[col] += grp_val[k] * f;
            }
        }
        yp[0] = 0.0;
    }

    Dense reg_diagonal() const {
        const size_t nz = shape[0], ny = shape[1], nx = shape[2];
        const size_t plane = ny * nx;
        Dense d = Dense::Ones(static_cast<Eigen::Index>(nodes));
        auto diag_1d = [&](size_t k, size_t W) {
            double v = 0.0;
            if (W >= 3) {
                if (k >= 2) v += lambda;
                if (k >= 1 && k + 1 < W) v += 4.0 * lambda;
                if (k + 2 < W) v += lambda;
            }
            if (k > 0) v += floor_lam;
            if (k + 1 < W) v += floor_lam;
            return v;
        };
        for (size_t z = 0; z < nz; ++z) {
            const double dz = diag_1d(z, nz);
            for (size_t y = 0; y < ny; ++y) {
                const double dzy = dz + diag_1d(y, ny);
                for (size_t x = 0; x < nx; ++x) {
                    const size_t i = z * plane + y * nx + x;
                    d[static_cast<Eigen::Index>(i)] = i ? (dzy + diag_1d(x, nx)) : 1.0;
                }
            }
        }
        return d;
    }
};

// Exact trilinear Galerkin coarse solver P_0^T M_W P_0 via Kronecker regularizer + sparse Schur complement.
struct CoarseSolver {
    struct Interp1D {
        size_t c0, c1;
        double w0, w1;
    };
    ShapeZYX fine_shape{}, coarse_shape{};
    size_t n_coarse = 0, n_free = 0, n_total = 0;
    std::vector<Interp1D> iz, iy, ix;
    std::unique_ptr<Cholmod> llt;

    static std::vector<size_t> build_axis(size_t n, size_t factor) {
        std::vector<size_t> ax;
        for (size_t k = 0; k < n; k += factor) ax.push_back(k);
        if (ax.back() != n - 1) ax.push_back(n - 1);
        return ax;
    }

    static std::vector<Interp1D> build_interp(size_t n, const std::vector<size_t>& ax) {
        std::vector<Interp1D> out(n);
        if (ax.size() == 1) {
            for (size_t i = 0; i < n; ++i) out[i] = {0, 0, 1.0, 0.0};
            return out;
        }
        size_t seg = 0;
        for (size_t i = 0; i < n; ++i) {
            while (seg + 2 < ax.size() && ax[seg + 1] < i) ++seg;
            const double t = double(i - ax[seg]) / double(ax[seg + 1] - ax[seg]);
            out[i] = {seg, seg + 1, 1.0 - t, t};
        }
        return out;
    }

    CoarseSolver(const FastOperator& op, size_t factor_xy) : fine_shape(op.shape) {
        const size_t nz = fine_shape[0], ny = fine_shape[1], nx = fine_shape[2];
        const size_t factor_z = nz <= 5 ? 1 : 2;
        const auto az = build_axis(nz, factor_z);
        const auto ay = build_axis(ny, factor_xy);
        const auto ax = build_axis(nx, factor_xy);
        coarse_shape = {az.size(), ay.size(), ax.size()};
        n_coarse = coarse_shape[0] * coarse_shape[1] * coarse_shape[2];
        check(n_coarse >= 2, "degenerate coarse grid");
        n_free = n_coarse - 1;  // coarse node 0 == fine node 0 is pinned to 0.
        iz = build_interp(nz, az);
        iy = build_interp(ny, ay);
        ix = build_interp(nx, ax);

        // Build 1D mass M_d = P_d^T P_d and 1D regularizer stiffness K_d = P_d^T L_d P_d.
        auto build_1d = [&](size_t n, size_t nc, const std::vector<Interp1D>& ip) {
            Mat P = Mat::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(nc));
            for (size_t i = 0; i < n; ++i) {
                P(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(ip[i].c0)) += ip[i].w0;
                if (ip[i].w1 != 0.0)
                    P(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(ip[i].c1)) += ip[i].w1;
            }
            Mat M = P.transpose() * P;
            Mat L = Mat::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
            if (n >= 3) {
                for (size_t k = 1; k + 1 < n; ++k) {
                    const Eigen::Index ik = static_cast<Eigen::Index>(k);
                    const double c[3] = {1.0, -2.0, 1.0};
                    for (int a = -1; a <= 1; ++a)
                        for (int b = -1; b <= 1; ++b)
                            L(ik + a, ik + b) += op.lambda * c[a + 1] * c[b + 1];
                }
            }
            for (size_t k = 0; k + 1 < n; ++k) {
                const Eigen::Index ik = static_cast<Eigen::Index>(k);
                L(ik, ik) += op.floor_lam;
                L(ik + 1, ik + 1) += op.floor_lam;
                L(ik, ik + 1) -= op.floor_lam;
                L(ik + 1, ik) -= op.floor_lam;
            }
            Mat K = P.transpose() * L * P;
            struct Entry { size_t j; double m, k; };
            std::vector<std::vector<Entry>> adj(nc);
            for (size_t a = 0; a < nc; ++a)
                for (size_t b = 0; b < nc; ++b) {
                    const double mv = M(static_cast<Eigen::Index>(a), static_cast<Eigen::Index>(b));
                    const double kv = K(static_cast<Eigen::Index>(a), static_cast<Eigen::Index>(b));
                    if (mv != 0.0 || kv != 0.0) adj[a].push_back({b, mv, kv});
                }
            return adj;
        };

        const auto adj_z = build_1d(nz, coarse_shape[0], iz);
        const auto adj_y = build_1d(ny, coarse_shape[1], iy);
        const auto adj_x = build_1d(nx, coarse_shape[2], ix);

        n_total = n_free + op.ntraces;
        constexpr size_t flush_limit = 4000000;
        std::vector<Triplet> trips;
        trips.reserve(flush_limit + 4096);
        Matrix A(static_cast<Eigen::Index>(n_total), static_cast<Eigen::Index>(n_total));
        auto flush_trips = [&] {
            if (trips.empty()) return;
            Matrix part(static_cast<Eigen::Index>(n_total), static_cast<Eigen::Index>(n_total));
            part.setFromTriplets(trips.begin(), trips.end());
            A += part;
            trips.clear();
        };

        const size_t nyc = coarse_shape[1], nxc = coarse_shape[2];
        for (size_t z1 = 0; z1 < coarse_shape[0]; ++z1)
            for (size_t y1 = 0; y1 < nyc; ++y1)
                for (size_t x1 = 0; x1 < nxc; ++x1) {
                    const size_t c1 = (z1 * nyc + y1) * nxc + x1;
                    if (!c1) continue;
                    const int row = static_cast<int>(c1 - 1);
                    for (auto ez : adj_z[z1])
                        for (auto ey : adj_y[y1])
                            for (auto ex : adj_x[x1]) {
                                const size_t c2 = (ez.j * nyc + ey.j) * nxc + ex.j;
                                if (!c2 || c2 > c1) continue;
                                const double val = ez.m * ey.m * ex.k + ez.m * ey.k * ex.m + ez.k * ey.m * ex.m;
                                if (val != 0.0) trips.emplace_back(row, static_cast<int>(c2 - 1), val);
                            }
                    if (trips.size() >= flush_limit) flush_trips();
                }

        const size_t plane = ny * nx;
        std::vector<std::pair<int, double>> cterms;
        cterms.reserve(64);
        auto restrict_row = [&](const uint32_t* idx, const double* val, size_t len) {
            cterms.clear();
            for (size_t t = 0; t < len; ++t) {
                const size_t f = idx[t];
                const size_t fz = f / plane, fy = (f / nx) % ny, fx = f % nx;
                const auto& pz = iz[fz];
                const auto& py = iy[fy];
                const auto& px = ix[fx];
                const size_t czs[2] = {pz.c0, pz.c1}, cys[2] = {py.c0, py.c1}, cxs[2] = {px.c0, px.c1};
                const double wzs[2] = {pz.w0, pz.w1}, wys[2] = {py.w0, py.w1}, wxs[2] = {px.w0, px.w1};
                for (int dz = 0; dz < 2; ++dz) {
                    if (wzs[dz] == 0.0) continue;
                    for (int dy = 0; dy < 2; ++dy) {
                        if (wys[dy] == 0.0) continue;
                        const double wzy = val[t] * wzs[dz] * wys[dy];
                        for (int dx = 0; dx < 2; ++dx) {
                            if (wxs[dx] == 0.0) continue;
                            const size_t c = (czs[dz] * nyc + cys[dy]) * nxc + cxs[dx];
                            if (c) cterms.emplace_back(static_cast<int>(c - 1), wzy * wxs[dx]);
                        }
                    }
                }
            }
            std::sort(cterms.begin(), cterms.end(), [](auto a, auto b) { return a.first < b.first; });
            size_t keep = 0;
            for (size_t i = 0; i < cterms.size();) {
                size_t e = i + 1;
                double s = cterms[i].second;
                while (e < cterms.size() && cterms[e].first == cterms[i].first) s += cterms[e++].second;
                if (s != 0.0) cterms[keep++] = {cterms[i].first, s};
                i = e;
            }
            cterms.resize(keep);
        };

        for (size_t r = 0; r < op.dir_w.size(); ++r) {
            const size_t a = op.dir_ptr[r], b = op.dir_ptr[r + 1];
            restrict_row(op.dir_idx.data() + a, op.dir_val.data() + a, b - a);
            const double w = op.dir_w[r];
            for (size_t i = 0; i < cterms.size(); ++i)
                for (size_t j = 0; j <= i; ++j)
                    trips.emplace_back(cterms[i].first, cterms[j].first, w * cterms[i].second * cterms[j].second);
            if (trips.size() >= flush_limit) flush_trips();
        }

        for (size_t g = 0; g < op.ntraces; ++g)
            trips.emplace_back(static_cast<int>(n_free + g), static_cast<int>(n_free + g),
                               op.trace_mass[g] > 0.0 ? op.trace_mass[g] : 1.0);

        for (size_t r = 0; r < op.grp_w.size(); ++r) {
            const size_t a = op.grp_ptr[r], b = op.grp_ptr[r + 1];
            restrict_row(op.grp_idx.data() + a, op.grp_val.data() + a, b - a);
            if (cterms.empty()) continue;
            const int aux = static_cast<int>(n_free + op.grp_trace[r]);
            const double w = op.grp_w[r];
            for (size_t i = 0; i < cterms.size(); ++i) {
                trips.emplace_back(aux, cterms[i].first, -w * cterms[i].second);
                for (size_t j = 0; j <= i; ++j)
                    trips.emplace_back(cterms[i].first, cterms[j].first, w * cterms[i].second * cterms[j].second);
            }
            if (trips.size() >= flush_limit) flush_trips();
        }
        flush_trips();
        trips.shrink_to_fit();
        A.makeCompressed();

        llt = std::make_unique<Cholmod>();
        llt->compute(A);
        check(llt->info() == Eigen::Success, "coarse cholmod factor failed");
        A.resize(0, 0);
        A.data().squeeze();
        malloc_trim(0);
    }

    Dense restrict_vec(const Dense& r) const {
        const size_t nz = fine_shape[0], ny = fine_shape[1], nx = fine_shape[2];
        const size_t nyc = coarse_shape[1], nxc = coarse_shape[2];
        const size_t plane = ny * nx;
        Dense rc = Dense::Zero(static_cast<Eigen::Index>(n_total));
        for (size_t z = 0; z < nz; ++z) {
            const auto& pz = iz[z];
            const size_t czs[2] = {pz.c0, pz.c1};
            const double wzs[2] = {pz.w0, pz.w1};
            for (size_t y = 0; y < ny; ++y) {
                const auto& py = iy[y];
                const size_t cys[2] = {py.c0, py.c1};
                const double wys[2] = {py.w0, py.w1};
                const size_t base = z * plane + y * nx;
                for (size_t x = 0; x < nx; ++x) {
                    const size_t f = base + x;
                    if (!f) continue;
                    const double val = r[static_cast<Eigen::Index>(f)];
                    if (val == 0.0) continue;
                    const auto& px = ix[x];
                    const size_t cxs[2] = {px.c0, px.c1};
                    const double wxs[2] = {px.w0, px.w1};
                    for (int dz = 0; dz < 2; ++dz) {
                        if (wzs[dz] == 0.0) continue;
                        for (int dy = 0; dy < 2; ++dy) {
                            if (wys[dy] == 0.0) continue;
                            const double vzy = val * wzs[dz] * wys[dy];
                            for (int dx = 0; dx < 2; ++dx) {
                                if (wxs[dx] == 0.0) continue;
                                const size_t c = (czs[dz] * nyc + cys[dy]) * nxc + cxs[dx];
                                if (c) rc[static_cast<Eigen::Index>(c - 1)] += vzy * wxs[dx];
                            }
                        }
                    }
                }
            }
        }
        return rc;
    }

    void prolong_add(const Dense& uc, Dense& out) const {
        const size_t nz = fine_shape[0], ny = fine_shape[1], nx = fine_shape[2];
        const size_t nyc = coarse_shape[1], nxc = coarse_shape[2];
        const size_t plane = ny * nx;
        #pragma omp parallel for collapse(2) schedule(static)
        for (size_t z = 0; z < nz; ++z) {
            for (size_t y = 0; y < ny; ++y) {
                const auto& pz = iz[z];
                const auto& py = iy[y];
                const size_t czs[2] = {pz.c0, pz.c1}, cys[2] = {py.c0, py.c1};
                const double wzs[2] = {pz.w0, pz.w1}, wys[2] = {py.w0, py.w1};
                const size_t base = z * plane + y * nx;
                for (size_t x = 0; x < nx; ++x) {
                    const size_t f = base + x;
                    if (!f) continue;
                    const auto& px = ix[x];
                    const size_t cxs[2] = {px.c0, px.c1};
                    const double wxs[2] = {px.w0, px.w1};
                    double sum = 0.0;
                    for (int dz = 0; dz < 2; ++dz) {
                        if (wzs[dz] == 0.0) continue;
                        for (int dy = 0; dy < 2; ++dy) {
                            if (wys[dy] == 0.0) continue;
                            const double wzy = wzs[dz] * wys[dy];
                            for (int dx = 0; dx < 2; ++dx) {
                                if (wxs[dx] == 0.0) continue;
                                const size_t c = (czs[dz] * nyc + cys[dy]) * nxc + cxs[dx];
                                if (c) sum += wzy * wxs[dx] * uc[static_cast<Eigen::Index>(c - 1)];
                            }
                        }
                    }
                    out[static_cast<Eigen::Index>(f)] += sum;
                }
            }
        }
        out[0] = 0.0;
    }

    void apply_add(const Dense& r, Dense& out) const {
        const Dense rc = restrict_vec(r);
        const Dense uc = llt->solve(rc);
        check(llt->info() == Eigen::Success, "coarse cholmod solve failed");
        prolong_add(uc, out);
    }
};

// Local overlapping 3D tile exact Galerkin solver R_q^T M_W R_q via supernodal CHOLMOD + sparse Schur augmentation.
struct TileSolver {
    size_t x0 = 0, x1 = 0, y0 = 0, y1 = 0;
    size_t n_free = 0, n_total = 0;
    std::vector<uint32_t> free_to_glob;
    std::unique_ptr<Cholmod> llt;

    TileSolver(const FastOperator& op, size_t bx0, size_t bx1, size_t by0, size_t by1)
        : x0(bx0), x1(bx1), y0(by0), y1(by1) {
        const size_t nz = op.shape[0], ny = op.shape[1], nx = op.shape[2];
        const size_t plane = ny * nx;
        const size_t tx = x1 - x0, ty = y1 - y0;
        const size_t box_nodes = nz * ty * tx;
        std::vector<int> box_loc(box_nodes, -1);
        free_to_glob.reserve(box_nodes);
        for (size_t z = 0; z < nz; ++z)
            for (size_t y = y0; y < y1; ++y)
                for (size_t x = x0; x < x1; ++x) {
                    const size_t g = z * plane + y * nx + x;
                    if (!g) continue;
                    box_loc[(z * ty + (y - y0)) * tx + (x - x0)] = static_cast<int>(free_to_glob.size());
                    free_to_glob.push_back(static_cast<uint32_t>(g));
                }
        n_free = free_to_glob.size();
        check(n_free > 0, "empty tile");

        auto loc_of = [&](size_t z, size_t y, size_t x) -> int {
            if (z >= nz || y < y0 || y >= y1 || x < x0 || x >= x1) return -1;
            return box_loc[(z * ty + (y - y0)) * tx + (x - x0)];
        };
        auto loc_flat = [&](size_t g) -> int {
            const size_t z = g / plane, y = (g / nx) % ny, x = g % nx;
            return loc_of(z, y, x);
        };

        std::vector<Triplet> trips;
        trips.reserve(n_free * 14);

        auto add_small = [&](const std::pair<int, double>* terms, size_t len, double w) {
            for (size_t i = 0; i < len; ++i)
                for (size_t j = 0; j <= i; ++j) {
                    const int r = std::max(terms[i].first, terms[j].first);
                    const int c = std::min(terms[i].first, terms[j].first);
                    trips.emplace_back(r, c, w * terms[i].second * terms[j].second);
                }
        };

        std::pair<int, double> st[3];
        if (nx >= 3) {
            const size_t cx_lo = std::max<size_t>(1, x0 > 0 ? x0 - 1 : 0);
            const size_t cx_hi = std::min<size_t>(nx - 2, x1);
            for (size_t z = 0; z < nz; ++z)
                for (size_t y = y0; y < y1; ++y)
                    for (size_t x = cx_lo; x <= cx_hi; ++x) {
                        size_t m = 0;
                        const double c[3] = {1.0, -2.0, 1.0};
                        for (int d = -1; d <= 1; ++d) {
                            const int l = loc_of(z, y, size_t(int(x) + d));
                            if (l >= 0) st[m++] = {l, c[d + 1]};
                        }
                        if (m) add_small(st, m, op.lambda);
                    }
        }
        if (ny >= 3) {
            const size_t cy_lo = std::max<size_t>(1, y0 > 0 ? y0 - 1 : 0);
            const size_t cy_hi = std::min<size_t>(ny - 2, y1);
            for (size_t z = 0; z < nz; ++z)
                for (size_t y = cy_lo; y <= cy_hi; ++y)
                    for (size_t x = x0; x < x1; ++x) {
                        size_t m = 0;
                        const double c[3] = {1.0, -2.0, 1.0};
                        for (int d = -1; d <= 1; ++d) {
                            const int l = loc_of(z, size_t(int(y) + d), x);
                            if (l >= 0) st[m++] = {l, c[d + 1]};
                        }
                        if (m) add_small(st, m, op.lambda);
                    }
        }
        if (nz >= 3) {
            for (size_t z = 1; z + 1 < nz; ++z)
                for (size_t y = y0; y < y1; ++y)
                    for (size_t x = x0; x < x1; ++x) {
                        size_t m = 0;
                        const double c[3] = {1.0, -2.0, 1.0};
                        for (int d = -1; d <= 1; ++d) {
                            const int l = loc_of(size_t(int(z) + d), y, x);
                            if (l >= 0) st[m++] = {l, c[d + 1]};
                        }
                        if (m) add_small(st, m, op.lambda);
                    }
        }
        if (nx >= 2) {
            const size_t ex_lo = x0 > 0 ? x0 - 1 : 0;
            const size_t ex_hi = std::min<size_t>(nx - 2, x1 - 1);
            for (size_t z = 0; z < nz; ++z)
                for (size_t y = y0; y < y1; ++y)
                    for (size_t x = ex_lo; x <= ex_hi; ++x) {
                        size_t m = 0;
                        const int l0 = loc_of(z, y, x), l1 = loc_of(z, y, x + 1);
                        if (l0 >= 0) st[m++] = {l0, 1.0};
                        if (l1 >= 0) st[m++] = {l1, -1.0};
                        if (m) add_small(st, m, op.floor_lam);
                    }
        }
        if (ny >= 2) {
            const size_t ey_lo = y0 > 0 ? y0 - 1 : 0;
            const size_t ey_hi = std::min<size_t>(ny - 2, y1 - 1);
            for (size_t z = 0; z < nz; ++z)
                for (size_t y = ey_lo; y <= ey_hi; ++y)
                    for (size_t x = x0; x < x1; ++x) {
                        size_t m = 0;
                        const int l0 = loc_of(z, y, x), l1 = loc_of(z, y + 1, x);
                        if (l0 >= 0) st[m++] = {l0, 1.0};
                        if (l1 >= 0) st[m++] = {l1, -1.0};
                        if (m) add_small(st, m, op.floor_lam);
                    }
        }
        if (nz >= 2) {
            for (size_t z = 0; z + 1 < nz; ++z)
                for (size_t y = y0; y < y1; ++y)
                    for (size_t x = x0; x < x1; ++x) {
                        size_t m = 0;
                        const int l0 = loc_of(z, y, x), l1 = loc_of(z + 1, y, x);
                        if (l0 >= 0) st[m++] = {l0, 1.0};
                        if (l1 >= 0) st[m++] = {l1, -1.0};
                        if (m) add_small(st, m, op.floor_lam);
                    }
        }

        std::vector<std::pair<int, double>> lterms;
        lterms.reserve(40);
        for (size_t r = 0; r < op.dir_w.size(); ++r) {
            const auto bx = op.dir_box[r];
            if (bx.x1 < x0 || bx.x0 >= x1 || bx.y1 < y0 || bx.y0 >= y1) continue;
            lterms.clear();
            for (size_t k = op.dir_ptr[r]; k < op.dir_ptr[r + 1]; ++k) {
                const int l = loc_flat(op.dir_idx[k]);
                if (l >= 0) lterms.emplace_back(l, op.dir_val[k]);
            }
            if (lterms.empty()) continue;
            std::sort(lterms.begin(), lterms.end(), [](auto a, auto b) { return a.first < b.first; });
            const double w = op.dir_w[r];
            for (size_t i = 0; i < lterms.size(); ++i)
                for (size_t j = 0; j <= i; ++j)
                    trips.emplace_back(lterms[i].first, lterms[j].first, w * lterms[i].second * lterms[j].second);
        }

        std::vector<int> trace_aux(op.ntraces, -1);
        int next_aux = static_cast<int>(n_free);
        for (size_t r = 0; r < op.grp_w.size(); ++r) {
            const auto bx = op.grp_box[r];
            if (bx.x1 < x0 || bx.x0 >= x1 || bx.y1 < y0 || bx.y0 >= y1) continue;
            lterms.clear();
            for (size_t k = op.grp_ptr[r]; k < op.grp_ptr[r + 1]; ++k) {
                const int l = loc_flat(op.grp_idx[k]);
                if (l >= 0) lterms.emplace_back(l, op.grp_val[k]);
            }
            if (lterms.empty()) continue;
            std::sort(lterms.begin(), lterms.end(), [](auto a, auto b) { return a.first < b.first; });
            const size_t g = op.grp_trace[r];
            if (trace_aux[g] < 0) {
                trace_aux[g] = next_aux++;
                trips.emplace_back(trace_aux[g], trace_aux[g], op.trace_mass[g]);
            }
            const int aux = trace_aux[g];
            const double w = op.grp_w[r];
            for (size_t i = 0; i < lterms.size(); ++i) {
                trips.emplace_back(aux, lterms[i].first, -w * lterms[i].second);
                for (size_t j = 0; j <= i; ++j)
                    trips.emplace_back(lterms[i].first, lterms[j].first, w * lterms[i].second * lterms[j].second);
            }
        }
        n_total = static_cast<size_t>(next_aux);

        Matrix A(static_cast<Eigen::Index>(n_total), static_cast<Eigen::Index>(n_total));
        A.setFromTriplets(trips.begin(), trips.end());
        trips.clear();
        trips.shrink_to_fit();

        llt = std::make_unique<Cholmod>();
        llt->compute(A);
        check(llt->info() == Eigen::Success, "tile cholmod factor failed");
    }

    Dense solve_local(const Dense& r) const {
        Dense rl = Dense::Zero(static_cast<Eigen::Index>(n_total));
        for (size_t i = 0; i < n_free; ++i)
            rl[static_cast<Eigen::Index>(i)] = r[static_cast<Eigen::Index>(free_to_glob[i])];
        Dense ul = llt->solve(rl);
        check(llt->info() == Eigen::Success && ul.allFinite(), "tile cholmod solve failed");
        return ul;
    }
};

struct SchwarzResult {
    Dense full_sol;
    double rel_pcg = 0;
    double rel_ind = 0;
    size_t iters = 0;
    size_t total_tiles = 0;
    size_t active_tiles = 0;
    double setup_sec = 0;
    double pcg_sec = 0;
    double verify_sec = 0;
};

SchwarzResult solve_two_level_schwarz(const PhysicalGrid& g, const CoherenceRows& cr, size_t ntraces,
                                      size_t chunk, size_t halo, size_t coarse_factor,
                                      double rtol, size_t maxiter, bool verbose) {
    const auto t0 = std::chrono::steady_clock::now();
    FastOperator op(g.shape, cr, ntraces, reg_lambda);
    CoarseSolver coarse(op, coarse_factor);

    const size_t ny = g.shape[1], nx = g.shape[2];
    const size_t ntx = (nx + chunk - 1) / chunk;
    const size_t nty = (ny + chunk - 1) / chunk;

    struct TileSpec { size_t x0, x1, y0, y1; };
    std::vector<TileSpec> active_specs;
    for (size_t ty = 0; ty < nty; ++ty) {
        for (size_t tx = 0; tx < ntx; ++tx) {
            const size_t cx0 = tx * chunk, cx1 = std::min(nx, cx0 + chunk);
            const size_t cy0 = ty * chunk, cy1 = std::min(ny, cy0 + chunk);
            const size_t bx0 = cx0 > halo ? cx0 - halo : 0;
            const size_t bx1 = std::min(nx, cx1 + halo);
            const size_t by0 = cy0 > halo ? cy0 - halo : 0;
            const size_t by1 = std::min(ny, cy1 + halo);
            bool touched = false;
            for (const auto& bx : op.grp_box) {
                if (bx.x1 >= bx0 && bx.x0 < bx1 && bx.y1 >= by0 && bx.y0 < by1) { touched = true; break; }
            }
            if (!touched) {
                for (const auto& bx : op.dir_box) {
                    if (bx.x1 >= bx0 && bx.x0 < bx1 && bx.y1 >= by0 && bx.y0 < by1) { touched = true; break; }
                }
            }
            if (touched) active_specs.push_back({bx0, bx1, by0, by1});
        }
    }
    check(!active_specs.empty(), "no active tiles");

    std::vector<std::unique_ptr<TileSolver>> tiles(active_specs.size());
    std::string tile_err;
    #pragma omp parallel for num_threads(4) schedule(dynamic, 1)
    for (size_t q = 0; q < active_specs.size(); ++q) {
        try {
            const auto sp = active_specs[q];
            tiles[q] = std::make_unique<TileSolver>(op, sp.x0, sp.x1, sp.y0, sp.y1);
        } catch (const std::exception& e) {
            #pragma omp critical
            if (tile_err.empty()) tile_err = e.what();
        }
    }
    check(tile_err.empty(), tile_err.c_str());
    malloc_trim(0);

    std::vector<uint8_t> covered(op.nodes, 0);
    covered[0] = 1;
    for (const auto& t : tiles)
        for (uint32_t idx : t->free_to_glob) covered[idx] = 1;
    const Dense reg_diag = op.reg_diagonal();

    std::vector<Dense> tile_sols(tiles.size());
    auto apply_precond = [&](const Dense& r, Dense& z) {
        z.setZero(static_cast<Eigen::Index>(op.nodes));
        coarse.apply_add(r, z);
        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t q = 0; q < tiles.size(); ++q)
            tile_sols[q] = tiles[q]->solve_local(r);
        // Deterministic tile-ordered scatter keeps PCG bit-exact.
        for (size_t q = 0; q < tiles.size(); ++q) {
            const auto& fg = tiles[q]->free_to_glob;
            const auto& ul = tile_sols[q];
            for (size_t i = 0; i < fg.size(); ++i)
                z[fg[i]] += ul[static_cast<Eigen::Index>(i)];
        }
        #pragma omp parallel for schedule(static)
        for (size_t i = 1; i < op.nodes; ++i) {
            if (!covered[i]) z[static_cast<Eigen::Index>(i)] += r[static_cast<Eigen::Index>(i)] / reg_diag[static_cast<Eigen::Index>(i)];
        }
        z[0] = 0.0;
    };

    const auto t_setup = std::chrono::steady_clock::now();
    const double setup_sec = std::chrono::duration<double>(t_setup - t0).count();

    const Dense b = op.build_rhs();
    const double b_scale = std::max(1.0, b.norm());
    Dense x = Dense::Zero(static_cast<Eigen::Index>(op.nodes));
    Dense r = b, z(static_cast<Eigen::Index>(op.nodes)), p(static_cast<Eigen::Index>(op.nodes)), ap(static_cast<Eigen::Index>(op.nodes));
    std::vector<double> d_buf, g_buf, mu_buf;

    apply_precond(r, z);
    p = z;
    double rz = r.dot(z);
    double rel = r.norm() / b_scale;
    size_t it = 0;
    for (; it < maxiter && rel > rtol; ++it) {
        op.matvec(p, ap, d_buf, g_buf, mu_buf);
        const double pap = p.dot(ap);
        check(std::isfinite(pap) && pap > 0.0, "nonpositive PCG curvature");
        const double alpha = rz / pap;
        x.noalias() += alpha * p;
        x[0] = 0.0;
        r.noalias() -= alpha * ap;
        r[0] = 0.0;
        rel = r.norm() / b_scale;
        if (verbose && ((it + 1) % 20 == 0 || rel <= rtol))
            std::cerr << "pcg iter=" << (it + 1) << " rel=" << rel
                      << " live_rss_mb=" << live_rss_mb() << " peak_rss_mb=" << peak_rss_mb() << std::endl;
        if (rel <= rtol) { ++it; break; }
        apply_precond(r, z);
        const double rz_new = r.dot(z);
        check(std::isfinite(rz_new) && rz_new > 0.0, "nonpositive preconditioned dot");
        p = z + (rz_new / rz) * p;
        p[0] = 0.0;
        rz = rz_new;
    }
    // True matrix-free residual check before freeing preconditioner factors.
    op.matvec(x, ap, d_buf, g_buf, mu_buf);
    r = b - ap;
    r[0] = 0.0;
    const double rel_true = r.norm() / b_scale;
    check(rel_true <= 1e-10, "PCG did not reach 1e-10 true residual");

    const auto t_pcg = std::chrono::steady_clock::now();
    const double pcg_sec = std::chrono::duration<double>(t_pcg - t_setup).count();

    // Free heavy CHOLMOD factors before full-solution independent long-double audit.
    tiles.clear();
    tiles.shrink_to_fit();
    coarse.llt.reset();

    Dense full = op.recover_full_solution(x);
    const double rel_ind = independent_residual(g, cr, ntraces, reg_lambda, 2, full);
    const double verify_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pcg).count();
    check(rel_ind <= 1e-10, "independent long-double residual exceeded 1e-10");

    return {std::move(full), rel_true, rel_ind, it, ntx * nty, active_specs.size(), setup_sec, pcg_sec, verify_sec};
}

void run_controls() {
    const PhysicalGrid g{{5, 25, 25}, {-12 * spacing_um, -12 * spacing_um, 0},
                         {spacing_um, spacing_um, spacing_um}};
    for (Vec p : {Vec{-200, 150, 30}, Vec{180.5, -140.2, 95.1}, Vec{0, 0, 69.12}}) {
        double sum = 0;
        Vec pos{};
        for (auto [i, w] : basis(g, p)) {
            sum += w;
            const size_t nx = g.shape[2], ny = g.shape[1];
            const size_t ix = i % nx, iy = (i / nx) % ny, iz = i / (nx * ny);
            pos[0] += w * (g.origin[0] + g.spacing[0] * ix);
            pos[1] += w * (g.origin[1] + g.spacing[1] * iy);
            pos[2] += w * (g.origin[2] + g.spacing[2] * iz);
        }
        check(std::abs(sum - 1.0) < 1e-12 && distance_mm(p, pos) < 1e-12, "34.56 affine");
    }
    const Trace ax{{0, 0, 0}, {0, 0, 4 * spacing_um}};
    auto make_traces = [&](int h) {
        std::vector<Trace> tr;
        for (int k = 0; k < 2; ++k) {
            Trace t;
            const double z = (1 + k) * spacing_um;
            for (int j = 0; j <= 16; ++j) {
                const double u = j / 32.0;
                const double r = 200.0 + 40.0 * u;
                t.push_back({r * std::cos(h * tau * u), r * std::sin(h * tau * u), z});
            }
            tr.push_back(std::move(t));
        }
        return tr;
    };
    const auto tpos = make_traces(1), tneg = make_traces(-1);
    const auto rpos = angular(g, ax, tpos, 1, 1.0);
    const auto rneg = angular(g, ax, tneg, -1, 1.0);
    const auto rwrong = angular(g, ax, tpos, -1, 1.0);

    // Algebraic unit checks on Galerkin coarse + tile Schur operators vs matrix-free M_W
    // (using floor_lam = reg_lambda on the operator copy so conditioning is O(10^3) instead of O(10^12),
    //  testing exact Galerkin + Schur identity to machine precision 1e-12).
    {
        FastOperator op(g.shape, rpos, tpos.size(), reg_lambda);
        op.floor_lam = reg_lambda;
        Dense probe = Dense::Zero(static_cast<Eigen::Index>(op.nodes));
        for (size_t i = 1; i < op.nodes; ++i) probe[static_cast<Eigen::Index>(i)] = std::sin(0.37 * double(i));
        std::vector<double> db, gb, mb;

        CoarseSolver cs(op, 4);
        Dense rc = cs.restrict_vec(probe);
        Dense uc = cs.llt->solve(rc);
        Dense puc = Dense::Zero(static_cast<Eigen::Index>(op.nodes));
        cs.prolong_add(uc, puc);
        Dense mpuc(static_cast<Eigen::Index>(op.nodes));
        op.matvec(puc, mpuc, db, gb, mb);
        Dense lhs_c = cs.restrict_vec(mpuc);
        const double err_coarse = (lhs_c.head(static_cast<Eigen::Index>(cs.n_free)) - rc.head(static_cast<Eigen::Index>(cs.n_free))).norm()
                                  / std::max(1.0, rc.head(static_cast<Eigen::Index>(cs.n_free)).norm());
        check(err_coarse < 1e-12, "coarse Galerkin Schur mismatch");

        TileSolver ts(op, 4, 20, 4, 20);
        Dense ul = ts.solve_local(probe);
        Dense rul = Dense::Zero(static_cast<Eigen::Index>(op.nodes));
        for (size_t i = 0; i < ts.n_free; ++i) rul[ts.free_to_glob[i]] = ul[static_cast<Eigen::Index>(i)];
        Dense mrul(static_cast<Eigen::Index>(op.nodes));
        op.matvec(rul, mrul, db, gb, mb);
        double diff2 = 0, ref2 = 0;
        for (size_t i = 0; i < ts.n_free; ++i) {
            const double a = mrul[ts.free_to_glob[i]], b = probe[ts.free_to_glob[i]];
            diff2 += (a - b) * (a - b);
            ref2 += b * b;
        }
        const double err_tile = std::sqrt(diff2) / std::max(1.0, std::sqrt(ref2));
        check(err_tile < 1e-12, "tile Galerkin Schur mismatch");
        std::cout << "galerkin_checks err_coarse=" << err_coarse << " err_tile=" << err_tile << "\n";
    }

    const auto fpos = solve_two_level_schwarz(g, rpos, tpos.size(), 10, 3, 4, 1e-12, 200, false);
    const auto fneg = solve_two_level_schwarz(g, rneg, tneg.size(), 10, 3, 4, 1e-12, 200, false);
    const auto fwrong = solve_two_level_schwarz(g, rwrong, tpos.size(), 10, 3, 4, 1e-12, 200, false);
    const Vec p0{200, 0, spacing_um}, p1{0, 220, spacing_um}, p1n{0, -220, spacing_um};
    const double dpos = eval_field(g, fpos.full_sol, p1) - eval_field(g, fpos.full_sol, p0);
    const double dneg = eval_field(g, fneg.full_sol, p1n) - eval_field(g, fneg.full_sol, p0);
    const double dwrong = eval_field(g, fwrong.full_sol, p1) - eval_field(g, fwrong.full_sol, p0);
    std::cout << "control order=2 iters=" << fpos.iters << "," << fneg.iters << "," << fwrong.iters
              << " rel_ind=" << fpos.rel_ind << "," << fneg.rel_ind << "," << fwrong.rel_ind
              << " dpos=" << dpos << " dneg=" << dneg << " dwrong=" << dwrong << "\n";
    check(std::abs(dpos - 0.25) < 0.02 && std::abs(dneg - 0.25) < 0.02 && std::abs(dwrong + 0.25) < 0.02, "sign control");
    std::cout << "controls=PASS\n";
}

void summarize(const char* label, std::vector<double>& vals) {
    if (vals.empty()) {
        std::cout << label << " count=0\n";
        return;
    }
    std::sort(vals.begin(), vals.end());
    const size_t n = vals.size();
    const double med = (vals[(n - 1) / 2] + vals[n / 2]) / 2.0;
    const double p95 = vals[n - 1 - n / 20];
    size_t over = 0;
    for (double v : vals) over += v > 0.1;
    std::cout << label << " count=" << n << " over_0.1=" << over
              << " med=" << med << " p95=" << p95 << " max=" << vals.back() << "\n";
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc == 1) {
        run_controls();
        return 0;
    }
    check(argc == 4, "usage: ring34 <umbilicus.json> <mode 0|1> <crop|ring|ring5>");
    const int mode = std::stoi(argv[2]);
    const std::string domain = argv[3];
    check((mode == 0 || mode == 1) && (domain == "crop" || domain == "ring" || domain == "ring5"), "args");

    const bool is_crop = (domain == "crop");
    const size_t nz = (domain == "ring") ? 3 : 5;
    const size_t half_z = nz / 2;
    const size_t chunk = is_crop ? 160 : 224;
    const size_t halo = 16;
    const size_t coarse_factor = 8;

    std::cout << std::setprecision(16) << "domain=" << domain << " mode=" << mode
              << " order=2 spacing_um=" << spacing_um << " lambda=" << reg_lambda
              << " omp_threads=" << omp_get_max_threads() << "\n";

    const auto axis = umbilicus(argv[1]);
    const double zmid = 0.5 * (lo + high);
    const double zlo = zmid - double(half_z) * spacing_um;
    const double zhi = zmid + double(half_z) * spacing_um;
    const double xlo = is_crop ? 47500.0 : -1e30;
    const double xhi = is_crop ? 57500.0 : 1e30;
    const double ylo = is_crop ? 27500.0 : -1e30;
    const double yhi = is_crop ? 37500.0 : 1e30;

    std::vector<Trace> slab_traces, raw_val_traces;
    std::vector<int> slab_fam, raw_val_fam;
    Vec minp{1e30, 1e30, 1e30}, maxp{-1e30, -1e30, -1e30};
    size_t slab_verts = 0;
    std::bitset<8> train_h_sec, train_v_sec;
    {
        std::vector<int> all_fam;
        std::vector<Source> origins;
        const auto all_rows = train(axis, mode, 1, all_fam, origins);
        for (size_t i = 0; i < all_rows.size(); ++i) {
            const bool is_val = (mix(static_cast<uint64_t>(origins[i].id)) % 5) == 0;
            Trace seg;
            auto flush = [&] {
                if (seg.size() >= 2) {
                    if (is_val) {
                        raw_val_traces.push_back(std::move(seg));
                        raw_val_fam.push_back(all_fam[i]);
                    } else {
                        slab_verts += seg.size();
                        for (auto p : seg) {
                            for (int k = 0; k < 3; ++k) {
                                minp[k] = std::min(minp[k], p[k]);
                                maxp[k] = std::max(maxp[k], p[k]);
                            }
                            const double a = paris::angle(axis, p);
                            const size_t sec = static_cast<size_t>(8 + std::floor(8.0 * a)) % 8;
                            if (all_fam[i]) train_v_sec.set(sec);
                            else train_h_sec.set(sec);
                        }
                        slab_traces.push_back(std::move(seg));
                        slab_fam.push_back(all_fam[i]);
                    }
                }
                seg.clear();
            };
            for (auto p : all_rows[i]) {
                if (p[2] >= zlo && p[2] <= zhi && p[0] >= xlo && p[0] <= xhi && p[1] >= ylo && p[1] <= yhi)
                    seg.push_back(p);
                else flush();
            }
            flush();
        }
    }
    malloc_trim(0);
    check(!slab_traces.empty(), "empty slab");

    // Bounding box strictly from training traces only.
    const double ox = std::floor(minp[0] / spacing_um) * spacing_um - 2 * spacing_um;
    const double oy = std::floor(minp[1] / spacing_um) * spacing_um - 2 * spacing_um;
    const size_t nx = size_t(std::ceil((maxp[0] - ox) / spacing_um)) + 3;
    const size_t ny = size_t(std::ceil((maxp[1] - oy) / spacing_um)) + 3;
    const PhysicalGrid g{{nz, ny, nx}, {ox, oy, zlo}, {spacing_um, spacing_um, spacing_um}};
    const size_t nodes = nz * ny * nx;
    std::cout << "shape=" << nz << "x" << ny << "x" << nx << " nodes=" << nodes
              << " train_traces=" << slab_traces.size() << " train_verts=" << slab_verts
              << " train_sectors_H=" << train_h_sec.count() << "/8 train_sectors_V=" << train_v_sec.count() << "/8"
              << std::endl;

    std::vector<bool> seen(nodes, false);
    for (const auto& t : slab_traces)
        for (auto p : t)
            for (auto [idx, w] : basis(g, p)) seen.at(idx) = true;
    size_t seen_count = 0;
    for (bool b : seen) seen_count += b;
    std::cout << "seen_coeffs=" << seen_count << " frac=" << double(seen_count) / nodes << std::endl;

    const auto cr = angular(g, axis, slab_traces, 1, 1.0);
    const auto sol = solve_two_level_schwarz(g, cr, slab_traces.size(), chunk, halo, coarse_factor, 1e-11, 600, true);
    std::cout << "solve_schwarz2 iters=" << sol.iters
              << " tiles=" << sol.active_tiles << "/" << sol.total_tiles
              << " rel_pcg=" << sol.rel_pcg << " rel_ind=" << sol.rel_ind
              << " setup_sec=" << sol.setup_sec << " pcg_sec=" << sol.pcg_sec
              << " verify_sec=" << sol.verify_sec << " live_rss_mb=" << live_rss_mb()
              << " peak_rss_mb=" << peak_rss_mb() << std::endl;

    // Filter validation traces strictly to interior of training-defined grid g.
    std::vector<Trace> val_traces;
    std::vector<int> val_fam;
    std::bitset<8> val_h_sec, val_v_sec;
    for (size_t i = 0; i < raw_val_traces.size(); ++i) {
        Trace seg;
        auto flush = [&] {
            if (seg.size() >= 2) {
                for (auto p : seg) {
                    const double a = paris::angle(axis, p);
                    const size_t sec = static_cast<size_t>(8 + std::floor(8.0 * a)) % 8;
                    if (raw_val_fam[i]) val_v_sec.set(sec);
                    else val_h_sec.set(sec);
                }
                val_traces.push_back(std::move(seg));
                val_fam.push_back(raw_val_fam[i]);
            }
            seg.clear();
        };
        for (auto p : raw_val_traces[i]) {
            const bool inside = p[0] >= ox + spacing_um && p[0] <= ox + (nx - 2) * spacing_um &&
                                p[1] >= oy + spacing_um && p[1] <= oy + (ny - 2) * spacing_um &&
                                p[2] >= zlo && p[2] <= zhi;
            if (inside) seg.push_back(p);
            else flush();
        }
        flush();
    }

    // Stratified evaluation: strict-supported vs reg-fill points and edges.
    std::vector<double> vh_all, vv_all, vh_sup_range, vh_fill_range, vv_sup_range, vv_fill_range;
    std::vector<double> vh_ratios_sup, vh_ratios_fill, vh_edge_slopes_sup, vh_edge_slopes_fill;
    size_t vh_pts = 0, vh_sup = 0, vv_pts = 0, vv_sup = 0;
    size_t vh_raw_jitter = 0, vh_raw_total = 0;
    size_t vh_nonpos_adv_all = 0, vh_adv_all = 0, vh_nonpos_adv_sup = 0, vh_adv_sup = 0;
    for (size_t i = 0; i < val_traces.size(); ++i) {
        const auto& t = val_traces[i];
        const auto u = angles(axis, t);
        const int sign = u.back() >= 0 ? 1 : -1;
        double qlo = INFINITY, qhi = -INFINITY;
        double slo = INFINITY, shi = -INFINITY, flo = INFINITY, fhi = -INFINITY;
        size_t ns = 0, nf = 0;
        double wprev = 0, w0 = 0, w1 = 0;
        bool prev_ok = false, all_ok = true;
        for (size_t j = 0; j < t.size(); ++j) {
            bool ok = true;
            double w = 0;
            for (auto [col, wt] : basis(g, t[j])) {
                w += wt * sol.full_sol[static_cast<Eigen::Index>(col)];
                ok = ok && seen.at(col);
            }
            all_ok = all_ok && ok;
            const double q = w - u[j];
            qlo = std::min(qlo, q);
            qhi = std::max(qhi, q);
            if (ok) { slo = std::min(slo, q); shi = std::max(shi, q); ++ns; }
            else { flo = std::min(flo, q); fhi = std::max(fhi, q); ++nf; }
            if (val_fam[i]) { ++vv_pts; vv_sup += ok; }
            else { ++vh_pts; vh_sup += ok; }
            if (j == 0) w0 = w;
            else if (!val_fam[i]) {
                const double du = u[j] - u[j - 1];
                ++vh_raw_total;
                if (sign * du <= 0) {
                    ++vh_raw_jitter;
                } else {
                    ++vh_adv_all;
                    vh_nonpos_adv_all += sign * (w - wprev) <= 0;
                    if (ok && prev_ok) {
                        ++vh_adv_sup;
                        vh_nonpos_adv_sup += sign * (w - wprev) <= 0;
                        if (std::abs(du) >= 1e-4) vh_edge_slopes_sup.push_back((w - wprev) / du);
                    } else if (std::abs(du) >= 1e-4) {
                        vh_edge_slopes_fill.push_back((w - wprev) / du);
                    }
                }
            }
            wprev = w;
            prev_ok = ok;
            w1 = w;
        }
        if (val_fam[i]) {
            vv_all.push_back(qhi - qlo);
            if (ns >= 2) vv_sup_range.push_back(shi - slo);
            if (nf >= 2) vv_fill_range.push_back(fhi - flo);
        } else {
            vh_all.push_back(qhi - qlo);
            if (ns >= 2) vh_sup_range.push_back(shi - slo);
            if (nf >= 2) vh_fill_range.push_back(fhi - flo);
            if (std::abs(u.back()) >= 0.02) {
                if (all_ok) vh_ratios_sup.push_back((w1 - w0) / u.back());
                else vh_ratios_fill.push_back((w1 - w0) / u.back());
            }
        }
    }
    std::cout << "val_counts H_pts=" << vh_pts << " H_sup=" << vh_sup << " H_fill=" << (vh_pts - vh_sup)
              << " V_pts=" << vv_pts << " V_sup=" << vv_sup << " V_fill=" << (vv_pts - vv_sup)
              << " val_sectors_H=" << val_h_sec.count() << "/8 val_sectors_V=" << val_v_sec.count() << "/8\n";
    std::cout << "val_H_raw_jitter=" << vh_raw_jitter << "/" << vh_raw_total
              << " val_H_nonpos_on_advancing all=" << vh_nonpos_adv_all << "/" << vh_adv_all
              << " strict_sup=" << vh_nonpos_adv_sup << "/" << vh_adv_sup << "\n";
    summarize("val_H_all", vh_all);
    summarize("val_H_strict_sup", vh_sup_range);
    summarize("val_H_reg_fill", vh_fill_range);
    summarize("val_V_all", vv_all);
    summarize("val_V_strict_sup", vv_sup_range);
    summarize("val_V_reg_fill", vv_fill_range);
    auto ratio_summary = [](const char* label, std::vector<double>& v) {
        if (v.empty()) { std::cout << label << " count=0\n"; return; }
        std::sort(v.begin(), v.end());
        const size_t n = v.size();
        std::cout << label << " count=" << n << " min=" << v.front()
                  << " p25=" << v[n / 4]
                  << " med=" << (v[(n - 1) / 2] + v[n / 2]) / 2.0
                  << " p75=" << v[(3 * n) / 4]
                  << " max=" << v.back() << "\n";
    };
    ratio_summary("val_H_secant_ratio_strict_sup(du>=0.02)", vh_ratios_sup);
    ratio_summary("val_H_secant_ratio_reg_fill(du>=0.02)", vh_ratios_fill);
    ratio_summary("val_H_edge_slope_strict_sup", vh_edge_slopes_sup);
    ratio_summary("val_H_edge_slope_reg_fill", vh_edge_slopes_fill);

    // Read-only stratified evaluation on reserved held.bin segments inside this Z-slab.
    const auto ps = probes(axis, mode);
    size_t h_segs = 0, h_pts = 0, h_sup = 0, h_nonpos_all = 0, h_steps_all = 0, h_nonpos_sup = 0, h_steps_sup = 0;
    std::vector<double> h_all_r, h_sup_r, h_fill_r, h_sec_r, h_slope_sup, h_slope_fill;
    for (size_t id = 0; id < ps.size(); ++id) {
        const auto& p = ps[id];
        Trace seg;
        Vector su;
        auto flush = [&] {
            if (seg.size() >= 2) {
                ++h_segs;
                double qlo = INFINITY, qhi = -INFINITY, slo = INFINITY, shi = -INFINITY, flo = INFINITY, fhi = -INFINITY;
                size_t ns = 0, nf = 0;
                double wprev = 0, w0 = 0, w1 = 0;
                bool prev_ok = false;
                for (size_t j = 0; j < seg.size(); ++j) {
                    bool ok = true;
                    double w = 0;
                    for (auto [col, wt] : basis(g, seg[j])) {
                        w += wt * sol.full_sol[static_cast<Eigen::Index>(col)];
                        ok = ok && seen.at(col);
                    }
                    ++h_pts;
                    h_sup += ok;
                    const double q = w - p.sign * su[j];
                    qlo = std::min(qlo, q); qhi = std::max(qhi, q);
                    if (ok) { slo = std::min(slo, q); shi = std::max(shi, q); ++ns; }
                    else { flo = std::min(flo, q); fhi = std::max(fhi, q); ++nf; }
                    if (j == 0) w0 = w;
                    else {
                        const double du = p.sign * (su[j] - su[j - 1]);
                        ++h_steps_all;
                        h_nonpos_all += p.sign * (w - wprev) <= 0;
                        if (ok && prev_ok) {
                            ++h_steps_sup;
                            h_nonpos_sup += p.sign * (w - wprev) <= 0;
                            if (std::abs(du) >= 1e-4) h_slope_sup.push_back((w - wprev) / du);
                        } else if (std::abs(du) >= 1e-4) {
                            h_slope_fill.push_back((w - wprev) / du);
                        }
                    }
                    wprev = w; prev_ok = ok; w1 = w;
                }
                h_all_r.push_back(qhi - qlo);
                if (ns >= 2) h_sup_r.push_back(shi - slo);
                if (nf >= 2) h_fill_r.push_back(fhi - flo);
                const double du = p.sign * (su.back() - su.front());
                if (std::abs(du) >= 0.02) h_sec_r.push_back((w1 - w0) / du);
            }
            seg.clear(); su.clear();
        };
        for (size_t j = 0; j < p.uniform.size(); ++j) {
            const auto pt = p.uniform[j];
            const bool inside = pt[2] >= zlo && pt[2] <= zhi &&
                                pt[0] >= ox + spacing_um && pt[0] <= ox + (nx - 2) * spacing_um &&
                                pt[1] >= oy + spacing_um && pt[1] <= oy + (ny - 2) * spacing_um;
            if (inside) { seg.push_back(pt); su.push_back(j / 256.0); }
            else flush();
        }
        flush();
    }
    const char* h_status = (h_pts == 0) ? "ABSTAIN_EMPTY" : ((h_sup == 0) ? "ABSTAIN_REG_FILL_ONLY" : "MIXED");
    std::cout << "held_slab segs=" << h_segs << " pts=" << h_pts << " strict_sup=" << h_sup
              << " reg_fill=" << (h_pts - h_sup) << " status=" << h_status
              << " all_nonpos=" << h_nonpos_all << "/" << h_steps_all
              << " strict_sup_nonpos=" << h_nonpos_sup << "/" << h_steps_sup << "\n";
    summarize("held_all_range", h_all_r);
    summarize("held_strict_sup_range", h_sup_r);
    summarize("held_reg_fill_range", h_fill_r);
    ratio_summary("held_secant_ratio(du>=0.02)", h_sec_r);
    ratio_summary("held_edge_slope_strict_sup", h_slope_sup);
    ratio_summary("held_edge_slope_reg_fill", h_slope_fill);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
