// OpenMP 3D Geometric Multigrid PCG + Huber solver for exact wf::GridOperator + SPZPAIR1.
// CPU reference counterpart to wsm_ridge_global_cuda.cu.
#include "wsm_ridge_common.hpp"

#include <Eigen/CholmodSupport>
#include <Eigen/Sparse>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using wsm_ridge::PairRec;
using wsm_ridge::PairStencil64;
using wsm_ridge::check;

struct Level {
    size_t nz = 0, ny = 0, nx = 0, plane = 0, nodes = 0;
    std::vector<float> wx, wy, wz;
    std::vector<PairStencil64> pairs;
    std::vector<double> inv_diag;
    std::vector<double> r, x, tmp;
};

void build_inv_diag(Level& L, double omega) {
    L.inv_diag.assign(L.nodes, 0.0);
    const size_t nz = L.nz, ny = L.ny, nx = L.nx, plane = L.plane;
    #pragma omp parallel for schedule(static)
    for (size_t z = 0; z < nz; ++z) {
        for (size_t y = 0; y < ny; ++y) {
            const size_t rb = z * plane + y * nx;
            for (size_t x = 0; x < nx; ++x) {
                const size_t i = rb + x;
                double d = 0.0;
                if (x + 1 < nx) d += L.wx[i];
                if (x > 0)      d += L.wx[i - 1];
                if (y + 1 < ny) d += L.wy[i];
                if (y > 0)      d += L.wy[i - nx];
                if (z + 1 < nz) d += L.wz[i];
                if (z > 0)      d += L.wz[i - plane];
                L.inv_diag[i] = d;
            }
        }
    }
    for (const auto& p : L.pairs) {
        const double w = p.w;
        for (int k = 0; k < 16; ++k) {
            const double ak = std::abs(double(p.c[k]));
            if (ak > 0.0) L.inv_diag[p.idx[k]] += 2.0 * w * ak;
        }
    }
    L.inv_diag[0] = 0.0;
    #pragma omp parallel for schedule(static)
    for (size_t i = 1; i < L.nodes; ++i) {
        L.inv_diag[i] = (L.inv_diag[i] > 0.0) ? (omega / L.inv_diag[i]) : 0.0;
    }
}

void matvec(const Level& L, const std::vector<double>& x, std::vector<double>& y) {
    const size_t nz = L.nz, ny = L.ny, nx = L.nx, plane = L.plane;
    const double* xp = x.data();
    double* yp = y.data();
    const float* wx = L.wx.data();
    const float* wy = L.wy.data();
    const float* wz = L.wz.data();
    #pragma omp parallel for schedule(static)
    for (size_t z = 0; z < nz; ++z) {
        for (size_t y0 = 0; y0 < ny; ++y0) {
            const size_t rb = z * plane + y0 * nx;
            for (size_t x0 = 0; x0 < nx; ++x0) {
                const size_t i = rb + x0;
                if (i == 0) { yp[0] = 0.0; continue; }
                const double xi = xp[i];
                double acc = 0.0;
                if (x0 + 1 < nx) acc += double(wx[i]) * (xi - xp[i + 1]);
                if (x0 > 0)      acc += double(wx[i - 1]) * (xi - xp[i - 1]);
                if (y0 + 1 < ny) acc += double(wy[i]) * (xi - xp[i + nx]);
                if (y0 > 0)      acc += double(wy[i - nx]) * (xi - xp[i - nx]);
                if (z + 1 < nz)  acc += double(wz[i]) * (xi - xp[i + plane]);
                if (z > 0)       acc += double(wz[i - plane]) * (xi - xp[i - plane]);
                yp[i] = acc;
            }
        }
    }
    if (!L.pairs.empty()) {
        const size_t np = L.pairs.size();
        const PairStencil64* pp = L.pairs.data();
        #pragma omp parallel for schedule(static)
        for (size_t pi = 0; pi < np; ++pi) {
            const auto& p = pp[pi];
            double dot = 0.0;
            for (int k = 0; k < 16; ++k) dot += double(p.c[k]) * xp[p.idx[k]];
            const double val = double(p.w) * dot;
            for (int k = 0; k < 16; ++k) {
                const uint64_t col = p.idx[k];
                if (col == 0) continue;
                const double d = val * double(p.c[k]);
                #pragma omp atomic update
                yp[col] += d;
            }
        }
    }
    yp[0] = 0.0;
}

void restrict_trilin(const Level& F, const std::vector<double>& rf, Level& C) {
    const size_t fnz = F.nz, fny = F.ny, fnx = F.nx, fpl = F.plane;
    const size_t cnz = C.nz, cny = C.ny, cnx = C.nx, cpl = C.plane;
    const double sz = (fnz > 1) ? double(cnz - 1) / double(fnz - 1) : 0.0;
    const double sy = (fny > 1) ? double(cny - 1) / double(fny - 1) : 0.0;
    const double sx = (fnx > 1) ? double(cnx - 1) / double(fnx - 1) : 0.0;
    double* cr = C.r.data();
    const double* fr = rf.data();
    #pragma omp parallel for schedule(static)
    for (size_t cz = 0; cz < cnz; ++cz) {
        double* dst = cr + cz * cpl;
        std::fill(dst, dst + cpl, 0.0);
        for (size_t fz = 0; fz < fnz; ++fz) {
            const double gz = fz * sz;
            const size_t z0 = (cnz > 1) ? std::min(cnz - 2, static_cast<size_t>(gz)) : 0;
            const size_t z1 = std::min(cnz - 1, z0 + 1);
            if (z0 != cz && z1 != cz) continue;
            const double wz = (z0 == z1) ? 1.0 : ((z0 == cz) ? (1.0 - (gz - double(z0))) : (gz - double(z0)));
            if (wz == 0.0) continue;
            for (size_t fy = 0; fy < fny; ++fy) {
                const double gy = fy * sy;
                const size_t y0 = (cny > 1) ? std::min(cny - 2, static_cast<size_t>(gy)) : 0;
                const size_t y1 = std::min(cny - 1, y0 + 1);
                const double ty = (y0 == y1) ? 0.0 : (gy - double(y0));
                const double wy0 = wz * (1.0 - ty), wy1 = wz * ty;
                const size_t frb = fz * fpl + fy * fnx;
                double* r0 = dst + y0 * cnx;
                double* r1 = dst + y1 * cnx;
                for (size_t fx = 0; fx < fnx; ++fx) {
                    const double v = fr[frb + fx];
                    if (v == 0.0) continue;
                    const double gx = fx * sx;
                    const size_t x0 = (cnx > 1) ? std::min(cnx - 2, static_cast<size_t>(gx)) : 0;
                    const size_t x1 = std::min(cnx - 1, x0 + 1);
                    const double tx = (x0 == x1) ? 0.0 : (gx - double(x0));
                    const double w0 = wy0 * v, w1 = wy1 * v;
                    r0[x0] += w0 * (1.0 - tx);
                    if (x1 != x0) r0[x1] += w0 * tx;
                    if (y1 != y0) {
                        r1[x0] += w1 * (1.0 - tx);
                        if (x1 != x0) r1[x1] += w1 * tx;
                    }
                }
            }
        }
    }
    cr[0] = 0.0;
}

void prolong_add_trilin(const Level& C, const std::vector<double>& xc, const Level& F, std::vector<double>& xf) {
    const size_t fnz = F.nz, fny = F.ny, fnx = F.nx, fpl = F.plane;
    const size_t cnz = C.nz, cny = C.ny, cnx = C.nx, cpl = C.plane;
    const double sz = (fnz > 1) ? double(cnz - 1) / double(fnz - 1) : 0.0;
    const double sy = (fny > 1) ? double(cny - 1) / double(fny - 1) : 0.0;
    const double sx = (fnx > 1) ? double(cnx - 1) / double(fnx - 1) : 0.0;
    const double* cx = xc.data();
    double* fx_p = xf.data();
    #pragma omp parallel for schedule(static)
    for (size_t fz = 0; fz < fnz; ++fz) {
        const double gz = fz * sz;
        const size_t z0 = (cnz > 1) ? std::min(cnz - 2, static_cast<size_t>(gz)) : 0;
        const size_t z1 = std::min(cnz - 1, z0 + 1);
        const double tz = (z0 == z1) ? 0.0 : (gz - double(z0));
        for (size_t fy = 0; fy < fny; ++fy) {
            const double gy = fy * sy;
            const size_t y0 = (cny > 1) ? std::min(cny - 2, static_cast<size_t>(gy)) : 0;
            const size_t y1 = std::min(cny - 1, y0 + 1);
            const double ty = (y0 == y1) ? 0.0 : (gy - double(y0));
            const size_t frb = fz * fpl + fy * fnx;
            for (size_t fx = 0; fx < fnx; ++fx) {
                const size_t fi = frb + fx;
                if (fi == 0) continue;
                const double gx = fx * sx;
                const size_t x0 = (cnx > 1) ? std::min(cnx - 2, static_cast<size_t>(gx)) : 0;
                const size_t x1 = std::min(cnx - 1, x0 + 1);
                const double tx = (x0 == x1) ? 0.0 : (gx - double(x0));
                const size_t b00 = z0 * cpl + y0 * cnx;
                const size_t b01 = z0 * cpl + y1 * cnx;
                const size_t b10 = z1 * cpl + y0 * cnx;
                const size_t b11 = z1 * cpl + y1 * cnx;
                const double v00 = (1.0 - tx) * cx[b00 + x0] + tx * cx[b00 + x1];
                const double v01 = (1.0 - tx) * cx[b01 + x0] + tx * cx[b01 + x1];
                const double v10 = (1.0 - tx) * cx[b10 + x0] + tx * cx[b10 + x1];
                const double v11 = (1.0 - tx) * cx[b11 + x0] + tx * cx[b11 + x1];
                const double v0 = (1.0 - ty) * v00 + ty * v01;
                const double v1 = (1.0 - ty) * v10 + ty * v11;
                fx_p[fi] += (1.0 - tz) * v0 + tz * v1;
            }
        }
    }
    fx_p[0] = 0.0;
}

Level coarsen_level(const Level& F, const std::vector<PairRec>& raw_pairs,
                    double src_sp, double ox, double oy, double oz,
                    double sp_x, double sp_y, double sp_z, double alpha_fib) {
    Level C;
    C.nz = std::max<size_t>(2, (F.nz + 1) / 2);
    C.ny = std::max<size_t>(2, (F.ny + 1) / 2);
    C.nx = std::max<size_t>(2, (F.nx + 1) / 2);
    C.plane = C.ny * C.nx;
    C.nodes = C.nz * C.plane;
    C.wx.assign(C.nodes, 0.0f);
    C.wy.assign(C.nodes, 0.0f);
    C.wz.assign(C.nodes, 0.0f);
    const double sz = double(F.nz - 1) / double(C.nz - 1);
    const double sy = double(F.ny - 1) / double(C.ny - 1);
    const double sx = double(F.nx - 1) / double(C.nx - 1);
    const double scale_x = (sy * sz) / sx;
    const double scale_y = (sx * sz) / sy;
    const double scale_z = (sx * sy) / sz;
    #pragma omp parallel for schedule(static)
    for (size_t cz = 0; cz < C.nz; ++cz) {
        const size_t fz0 = std::min(F.nz - 1, static_cast<size_t>(std::floor(double(cz) * sz)));
        const size_t fz1 = std::min(F.nz, std::max(fz0 + 1, static_cast<size_t>(std::ceil(double(cz + 1) * sz))));
        for (size_t cy = 0; cy < C.ny; ++cy) {
            const size_t fy0 = std::min(F.ny - 1, static_cast<size_t>(std::floor(double(cy) * sy)));
            const size_t fy1 = std::min(F.ny, std::max(fy0 + 1, static_cast<size_t>(std::ceil(double(cy + 1) * sy))));
            for (size_t cx = 0; cx < C.nx; ++cx) {
                const size_t fx0 = std::min(F.nx - 1, static_cast<size_t>(std::floor(double(cx) * sx)));
                const size_t fx1 = std::min(F.nx, std::max(fx0 + 1, static_cast<size_t>(std::ceil(double(cx + 1) * sx))));
                const size_t ci = cz * C.plane + cy * C.nx + cx;
                double swx = 0.0, swy = 0.0, swz = 0.0;
                int nx_c = 0, ny_c = 0, nz_c = 0;
                for (size_t fz = fz0; fz < fz1; ++fz)
                    for (size_t fy = fy0; fy < fy1; ++fy)
                        for (size_t fx = fx0; fx < fx1; ++fx) {
                            const size_t fi = fz * F.plane + fy * F.nx + fx;
                            if (fx + 1 < F.nx) { swx += F.wx[fi]; ++nx_c; }
                            if (fy + 1 < F.ny) { swy += F.wy[fi]; ++ny_c; }
                            if (fz + 1 < F.nz) { swz += F.wz[fi]; ++nz_c; }
                        }
                if (cx + 1 < C.nx && nx_c) C.wx[ci] = static_cast<float>(scale_x * swx / nx_c);
                if (cy + 1 < C.ny && ny_c) C.wy[ci] = static_cast<float>(scale_y * swy / ny_c);
                if (cz + 1 < C.nz && nz_c) C.wz[ci] = static_cast<float>(scale_z * swz / nz_c);
            }
        }
    }
    if (alpha_fib > 0.0 && !raw_pairs.empty()) {
        const double sp_c_x = sp_x * sx;
        const double sp_c_y = sp_y * sy;
        const double sp_c_z = sp_z * sz;
        C.pairs.reserve(raw_pairs.size());
        for (const auto& rec : raw_pairs) {
            PairStencil64 ps{};
            if (wsm_ridge::build_trilin_pair(rec, src_sp, ox, oy, oz, sp_c_x, sp_c_y, sp_c_z,
                                             C.nz, C.ny, C.nx, alpha_fib, ps))
                C.pairs.push_back(ps);
        }
    }
    C.r.resize(C.nodes);
    C.x.resize(C.nodes);
    C.tmp.resize(C.nodes);
    build_inv_diag(C, 0.8);
    return C;
}

using SpMat = Eigen::SparseMatrix<double>;
using Trip = Eigen::Triplet<double>;

void factor_coarsest(const Level& L, Eigen::CholmodSupernodalLLT<SpMat>& chol) {
    std::vector<Trip> trips;
    trips.reserve(L.nodes * 7 + L.pairs.size() * 64);
    auto add_edge = [&](size_t a, size_t b, double w) {
        if (w <= 0.0) return;
        if (a > 0) trips.emplace_back(int(a - 1), int(a - 1), w);
        if (b > 0) trips.emplace_back(int(b - 1), int(b - 1), w);
        if (a > 0 && b > 0) {
            trips.emplace_back(int(a - 1), int(b - 1), -w);
            trips.emplace_back(int(b - 1), int(a - 1), -w);
        }
    };
    for (size_t z = 0; z < L.nz; ++z)
        for (size_t y = 0; y < L.ny; ++y)
            for (size_t x = 0; x < L.nx; ++x) {
                const size_t i = z * L.plane + y * L.nx + x;
                if (x + 1 < L.nx) add_edge(i, i + 1, L.wx[i]);
                if (y + 1 < L.ny) add_edge(i, i + L.nx, L.wy[i]);
                if (z + 1 < L.nz) add_edge(i, i + L.plane, L.wz[i]);
            }
    for (const auto& p : L.pairs) {
        const double w = p.w;
        for (int a = 0; a < 16; ++a) {
            if (p.idx[a] == 0 || p.c[a] == 0.0f) continue;
            for (int b = 0; b < 16; ++b) {
                if (p.idx[b] == 0 || p.c[b] == 0.0f) continue;
                trips.emplace_back(int(p.idx[a] - 1), int(p.idx[b] - 1), w * double(p.c[a]) * double(p.c[b]));
            }
        }
    }
    SpMat A(int(L.nodes - 1), int(L.nodes - 1));
    A.setFromTriplets(trips.begin(), trips.end());
    chol.compute(A);
    check(chol.info() == Eigen::Success, "coarsest CHOLMOD failed");
}

void vcycle(size_t lv, std::vector<Level>& lvls, Eigen::CholmodSupernodalLLT<SpMat>& chol,
            const std::vector<double>& rhs, std::vector<double>& x) {
    Level& L = lvls[lv];
    if (lv + 1 == lvls.size()) {
        Eigen::VectorXd b(int(L.nodes - 1));
        for (size_t i = 1; i < L.nodes; ++i) b[int(i - 1)] = rhs[i];
        Eigen::VectorXd s = chol.solve(b);
        x[0] = 0.0;
        for (size_t i = 1; i < L.nodes; ++i) x[i] = s[int(i - 1)];
        return;
    }
    const size_t n = L.nodes;
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) x[i] = L.inv_diag[i] * rhs[i];
    matvec(L, x, L.tmp);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) x[i] += L.inv_diag[i] * (rhs[i] - L.tmp[i]);

    matvec(L, x, L.tmp);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) L.tmp[i] = rhs[i] - L.tmp[i];
    restrict_trilin(L, L.tmp, lvls[lv + 1]);

    vcycle(lv + 1, lvls, chol, lvls[lv + 1].r, lvls[lv + 1].x);

    prolong_add_trilin(lvls[lv + 1], lvls[lv + 1].x, L, x);

    for (int s = 0; s < 2; ++s) {
        matvec(L, x, L.tmp);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) x[i] += L.inv_diag[i] * (rhs[i] - L.tmp[i]);
    }
    x[0] = 0.0;
}

double dot_omp(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    const size_t n = a.size();
    #pragma omp parallel for reduction(+:s) schedule(static)
    for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

void run_solve(const wsm_ridge::SolverConfig& cfg,
               size_t nz, size_t ny, size_t nx,
               std::vector<float>& base_wx, std::vector<float>& base_wy, std::vector<float>& base_wz,
               const std::vector<float>& tx_e, const std::vector<float>& ty_e, const std::vector<float>& tz_e,
               const std::vector<PairRec>& raw_pairs,
               std::vector<double>& sol,
               std::chrono::steady_clock::time_point t0) {
    const size_t plane = ny * nx;
    const size_t nodes = nz * plane;
    std::vector<Level> lvls(1);
    Level& L0 = lvls[0];
    L0.nz = nz; L0.ny = ny; L0.nx = nx; L0.plane = plane; L0.nodes = nodes;
    L0.wx = base_wx;
    L0.wy = base_wy;
    L0.wz = base_wz;
    if (cfg.alpha_fib > 0.0) {
        L0.pairs.reserve(raw_pairs.size());
        for (const auto& rec : raw_pairs) {
            PairStencil64 ps{};
            if (wsm_ridge::build_trilin_pair(rec, cfg.src_sp, cfg.ox, cfg.oy, cfg.oz,
                                             cfg.sp, cfg.sp, cfg.sp, nz, ny, nx, cfg.alpha_fib, ps))
                L0.pairs.push_back(ps);
        }
    }
    L0.tmp.resize(nodes);
    std::cout << "loaded nodes=" << nodes << " raw_pairs=" << raw_pairs.size()
              << " active_pairs=" << L0.pairs.size() << " alpha_fib=" << cfg.alpha_fib
              << " huber_wsm=" << cfg.huber_wsm << " irls=" << cfg.irls_steps << std::endl;

    sol.assign(nodes, 0.0);
    std::vector<double> rhs(nodes, 0.0), r(nodes), zvec(nodes), p(nodes), Ap(nodes);
    const int n_outer = (cfg.huber_wsm > 0.0 || cfg.huber_pairs > 0.0) ? std::max(1, cfg.irls_steps) : 1;

    for (int outer = 0; outer < n_outer; ++outer) {
        auto t_outer = std::chrono::steady_clock::now();
        lvls.resize(1);
        Level& Lf = lvls[0];
        size_t down_cnt = 0, tot_edges = 0, down_pairs = 0;
        if (outer > 0 && cfg.huber_pairs > 0.0 && !Lf.pairs.empty()) {
            const size_t np = Lf.pairs.size();
            #pragma omp parallel for reduction(+:down_pairs) schedule(static)
            for (size_t pi = 0; pi < np; ++pi) {
                auto& pr = Lf.pairs[pi];
                double dot = 0.0;
                for (int k = 0; k < 16; ++k) dot += double(pr.c[k]) * sol[pr.idx[k]];
                const double ad = std::abs(dot);
                if (ad > cfg.huber_pairs) {
                    ++down_pairs;
                    pr.w = static_cast<float>(double(pr.base_w) * (cfg.huber_pairs / ad));
                } else {
                    pr.w = pr.base_w;
                }
            }
        }
        if (outer > 0 && cfg.huber_wsm > 0.0) {
            #pragma omp parallel for reduction(+:down_cnt,tot_edges) schedule(static)
            for (size_t z = 0; z < nz; ++z) {
                for (size_t y = 0; y < ny; ++y) {
                    const size_t rb = z * plane + y * nx;
                    for (size_t x = 0; x < nx; ++x) {
                        const size_t i = rb + x;
                        auto rw = [&](size_t j, float bw, float te, float& outw) {
                            ++tot_edges;
                            const double res = std::abs((sol[j] - sol[i]) - double(te));
                            if (res > cfg.huber_wsm) {
                                ++down_cnt;
                                outw = static_cast<float>(double(bw) * (cfg.huber_wsm / res));
                            } else {
                                outw = bw;
                            }
                        };
                        if (x + 1 < nx) rw(i + 1, base_wx[i], tx_e[i], Lf.wx[i]);
                        if (y + 1 < ny) rw(i + nx, base_wy[i], ty_e[i], Lf.wy[i]);
                        if (z + 1 < nz) rw(i + plane, base_wz[i], tz_e[i], Lf.wz[i]);
                    }
                }
            }
        }

        #pragma omp parallel for schedule(static)
        for (size_t z = 0; z < nz; ++z) {
            for (size_t y = 0; y < ny; ++y) {
                const size_t rb = z * plane + y * nx;
                for (size_t x = 0; x < nx; ++x) {
                    const size_t i = rb + x;
                    if (i == 0) { rhs[0] = 0.0; continue; }
                    double b = 0.0;
                    if (x + 1 < nx) b -= double(Lf.wx[i]) * double(tx_e[i]);
                    if (x > 0)      b += double(Lf.wx[i - 1]) * double(tx_e[i - 1]);
                    if (y + 1 < ny) b -= double(Lf.wy[i]) * double(ty_e[i]);
                    if (y > 0)      b += double(Lf.wy[i - nx]) * double(ty_e[i - nx]);
                    if (z + 1 < nz) b -= double(Lf.wz[i]) * double(tz_e[i]);
                    if (z > 0)      b += double(Lf.wz[i - plane]) * double(tz_e[i - plane]);
                    rhs[i] = b;
                }
            }
        }
        build_inv_diag(Lf, 0.8);

        double cur_spx = cfg.sp, cur_spy = cfg.sp, cur_spz = cfg.sp;
        while (lvls.back().nodes > 30000) {
            const Level& prev = lvls.back();
            Level nxt = coarsen_level(prev, raw_pairs, cfg.src_sp, cfg.ox, cfg.oy, cfg.oz,
                                      cur_spx, cur_spy, cur_spz, cfg.alpha_fib);
            cur_spx *= double(prev.nx - 1) / double(nxt.nx - 1);
            cur_spy *= double(prev.ny - 1) / double(nxt.ny - 1);
            cur_spz *= double(prev.nz - 1) / double(nxt.nz - 1);
            lvls.push_back(std::move(nxt));
        }
        Eigen::CholmodSupernodalLLT<SpMat> chol;
        factor_coarsest(lvls.back(), chol);
        const double bnorm = std::sqrt(dot_omp(rhs, rhs));
        auto t_pcg0 = std::chrono::steady_clock::now();
        matvec(lvls[0], sol, Ap);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < nodes; ++i) r[i] = rhs[i] - Ap[i];

        const double target_rtol = (outer + 1 == n_outer) ? cfg.rtol : std::max(cfg.rtol, 1e-5);
        const int max_it = (outer + 1 == n_outer) ? cfg.maxiter : std::min(cfg.maxiter, 120);
        vcycle(0, lvls, chol, r, zvec);
        p = zvec;
        double rz = dot_omp(r, zvec);
        double rel = std::sqrt(dot_omp(r, r)) / std::max(1.0, bnorm);
        int it = 0;
        for (; it < max_it && rel > target_rtol; ++it) {
            matvec(lvls[0], p, Ap);
            const double pAp = dot_omp(p, Ap);
            check(pAp > 0.0 && std::isfinite(pAp), "non-positive pAp");
            const double alpha = rz / pAp;
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < nodes; ++i) {
                sol[i] += alpha * p[i];
                r[i] -= alpha * Ap[i];
            }
            rel = std::sqrt(dot_omp(r, r)) / std::max(1.0, bnorm);
            if ((it + 1) % 20 == 0 || rel <= target_rtol) {
                std::cerr << "outer=" << outer << " it=" << (it + 1) << " rel=" << rel << std::endl;
            }
            if (rel <= target_rtol) { ++it; break; }
            vcycle(0, lvls, chol, r, zvec);
            const double rz_new = dot_omp(r, zvec);
            const double beta = rz_new / rz;
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < nodes; ++i) p[i] = zvec[i] + beta * p[i];
            rz = rz_new;
        }
        const double pcg_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pcg0).count();
        const double outer_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_outer).count();
        matvec(lvls[0], sol, Ap);
        double r2 = 0.0;
        #pragma omp parallel for reduction(+:r2) schedule(static)
        for (size_t i = 0; i < nodes; ++i) {
            const double d = rhs[i] - Ap[i];
            r2 += d * d;
        }
        const double true_rel = std::sqrt(r2) / std::max(1.0, bnorm);
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "outer=" << outer << " iters=" << it << " true_rel=" << true_rel
                  << " down_edges=" << down_cnt << "/" << tot_edges
                  << " down_pairs=" << down_pairs << "/" << lvls[0].pairs.size()
                  << " pcg_s=" << pcg_s << " outer_s=" << outer_s << " elapsed_s=" << dt << std::endl;
    }
}

}  // namespace

int main(int argc, char** argv) try {
    const auto cfg = wsm_ridge::parse_cli(argc, argv);
    if (cfg.show_help) {
        std::cout << wsm_ridge::cli_usage();
        return 0;
    }
    check(!cfg.self_test, "--self-test is provided by the CUDA binary");
    check(cfg.pin_flags() == 0u && cfg.downsample == 1,
          "--z-lo-pin/--z-hi-pin/--downsample are provided by the CUDA binary");
    check(!cfg.schwarz_bands,
          "--schwarz-bands is provided by the CUDA binary");
    check(cfg.pack_compact_dir.empty() && cfg.from_compact_dir.empty() &&
              !cfg.compact_grid_set && !cfg.align_sign &&
              cfg.stitch_out_path.empty() && cfg.stitch_mask_path.empty() && !cfg.cleanup_bands,
          "--pack-compact/--compact-grid/--align-sign/--from-compact/--stitch-out/--stitch-mask/--cleanup-bands are provided by the CUDA binary");

    const auto t0 = std::chrono::steady_clock::now();
    if (cfg.benchmark) {
        const size_t nz = cfg.bench_nz, ny = cfg.bench_ny, nx = cfg.bench_nx;
        const size_t plane = ny * nx, nodes = nz * plane;
        std::vector<float> W(nodes, 1e-4f);
        std::vector<float> base_wx(nodes, 0.0f), base_wy(nodes, 0.0f), base_wz(nodes, 0.0f);
        std::vector<float> tx_e(nodes, 0.0f), ty_e(nodes, 0.0f), tz_e(nodes, 0.0f);
        #pragma omp parallel for schedule(static)
        for (size_t z = 0; z < nz; ++z) {
            for (size_t y = 0; y < ny; ++y) {
                for (size_t x = 0; x < nx; ++x) {
                    const size_t i = z * plane + y * nx + x;
                    const double dx = double(x) - 0.5 * double(nx - 1);
                    const double dy = double(y) - 0.5 * double(ny - 1);
                    const double r = std::hypot(dx, dy);
                    const double phase = r / 7.0 + std::atan2(dy, dx) / (2.0 * 3.14159265358979323846) + 0.02 * double(z);
                    if (std::fmod(phase + 100.0, 1.0) < 0.27) W[i] = 1.0f;
                }
            }
        }
        #pragma omp parallel for schedule(static)
        for (size_t z = 0; z < nz; ++z) {
            for (size_t y = 0; y < ny; ++y) {
                for (size_t x = 0; x < nx; ++x) {
                    const size_t i = z * plane + y * nx + x;
                    const double dx = double(x) - 0.5 * double(nx - 1);
                    const double dy = double(y) - 0.5 * double(ny - 1);
                    const double r = std::max(1.0, std::hypot(dx, dy));
                    if (x + 1 < nx) {
                        base_wx[i] = 0.5f * (W[i] + W[i + 1]);
                        tx_e[i] = static_cast<float>((dx / r) * 0.16);
                    }
                    if (y + 1 < ny) {
                        base_wy[i] = 0.5f * (W[i] + W[i + nx]);
                        ty_e[i] = static_cast<float>((dy / r) * 0.16);
                    }
                    if (z + 1 < nz) {
                        base_wz[i] = 0.5f * (W[i] + W[i + plane]);
                        tz_e[i] = 0.005f;
                    }
                }
            }
        }
        std::vector<PairRec> empty_pairs;
        std::vector<double> sol;
        run_solve(cfg, nz, ny, nx, base_wx, base_wy, base_wz, tx_e, ty_e, tz_e, empty_pairs, sol, t0);
        double wmin = sol[0], wmax = sol[0];
        for (double v : sol) { wmin = std::min(wmin, v); wmax = std::max(wmax, v); }
        std::cout << "BENCH_DONE span=" << (wmax - wmin) << " [" << wmin << "," << wmax << "]" << std::endl;
        return 0;
    }

    const wsm_ridge::MappedNpy T_arr(cfg.dir + "/target.npy");
    const wsm_ridge::MappedNpy W_arr(cfg.dir + "/weights.npy");
    const wsm_ridge::MappedNpy O_arr(cfg.dir + "/observed.npy");
    check(T_arr.shape().size() == 4 && T_arr.shape()[3] == 3 && W_arr.shape().size() == 3 &&
              O_arr.shape().size() == 3,
          "bad shapes");
    const size_t nz = W_arr.shape()[0], ny = W_arr.shape()[1], nx = W_arr.shape()[2];
    check(T_arr.shape()[0] == nz && T_arr.shape()[1] == ny && T_arr.shape()[2] == nx &&
              O_arr.shape()[0] == nz && O_arr.shape()[1] == ny && O_arr.shape()[2] == nx,
          "shape mismatch between target/weights/observed");
    const size_t plane = ny * nx, nodes = nz * plane;

    std::vector<float> Tf(3 * nodes, 0.0f);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < 3 * nodes; ++i) Tf[i] = static_cast<float>(T_arr.as_double(i));

    if (cfg.inpaint_passes > 0) {
        std::vector<uint8_t> valid(nodes, 0), valid_next(nodes, 0);
        std::vector<float> Tnext(3 * nodes, 0.0f);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < nodes; ++i) valid[i] = O_arr.as_u8(i) ? 1 : 0;
        for (int pass = 0; pass < cfg.inpaint_passes; ++pass) {
            #pragma omp parallel for schedule(static)
            for (size_t z = 0; z < nz; ++z) {
                for (size_t y = 0; y < ny; ++y) {
                    const size_t rb = z * plane + y * nx;
                    for (size_t x = 0; x < nx; ++x) {
                        const size_t i = rb + x;
                        if (O_arr.as_u8(i)) {
                            Tnext[3 * i] = Tf[3 * i];
                            Tnext[3 * i + 1] = Tf[3 * i + 1];
                            Tnext[3 * i + 2] = Tf[3 * i + 2];
                            valid_next[i] = 1;
                            continue;
                        }
                        double s0 = 0.0, s1 = 0.0, s2 = 0.0;
                        int cnt = 0;
                        auto acc = [&](size_t j) {
                            if (valid[j]) {
                                s0 += Tf[3 * j];
                                s1 += Tf[3 * j + 1];
                                s2 += Tf[3 * j + 2];
                                ++cnt;
                            }
                        };
                        if (x > 0) acc(i - 1);
                        if (x + 1 < nx) acc(i + 1);
                        if (y > 0) acc(i - nx);
                        if (y + 1 < ny) acc(i + nx);
                        if (z > 0) acc(i - plane);
                        if (z + 1 < nz) acc(i + plane);
                        if (cnt > 0) {
                            const double inv = 1.0 / double(cnt);
                            Tnext[3 * i] = static_cast<float>(s0 * inv);
                            Tnext[3 * i + 1] = static_cast<float>(s1 * inv);
                            Tnext[3 * i + 2] = static_cast<float>(s2 * inv);
                            valid_next[i] = 1;
                        } else {
                            Tnext[3 * i] = 0.0f;
                            Tnext[3 * i + 1] = 0.0f;
                            Tnext[3 * i + 2] = 0.0f;
                            valid_next[i] = 0;
                        }
                    }
                }
            }
            Tf.swap(Tnext);
            valid.swap(valid_next);
        }
        size_t nval = 0;
        for (size_t i = 0; i < nodes; ++i) nval += valid[i];
        std::cout << "inpaint_target passes=" << cfg.inpaint_passes
                  << " valid_frac=" << double(nval) / double(nodes) << std::endl;
    }

    std::vector<PairRec> raw_pairs;
    if (cfg.alpha_fib > 0.0 && cfg.pairs_path != "none") {
        raw_pairs = wsm_ridge::load_pairs_bin(cfg.pairs_path, cfg.min_w, cfg.max_lag);
    }

    std::vector<float> base_wx(nodes, 0.0f), base_wy(nodes, 0.0f), base_wz(nodes, 0.0f);
    std::vector<float> tx_e(nodes, 0.0f), ty_e(nodes, 0.0f), tz_e(nodes, 0.0f);
    #pragma omp parallel for schedule(static)
    for (size_t z = 0; z < nz; ++z) {
        for (size_t y = 0; y < ny; ++y) {
            const size_t rb = z * plane + y * nx;
            for (size_t x = 0; x < nx; ++x) {
                const size_t i = rb + x;
                const double wi = W_arr.as_double(i);
                if (x + 1 < nx) {
                    base_wx[i] = static_cast<float>(0.5 * (wi + W_arr.as_double(i + 1)));
                    tx_e[i] = static_cast<float>(0.5 * (double(Tf[3 * i]) + double(Tf[3 * (i + 1)])) * cfg.sp);
                }
                if (y + 1 < ny) {
                    base_wy[i] = static_cast<float>(0.5 * (wi + W_arr.as_double(i + nx)));
                    ty_e[i] = static_cast<float>(0.5 * (double(Tf[3 * i + 1]) + double(Tf[3 * (i + nx) + 1])) * cfg.sp);
                }
                if (z + 1 < nz) {
                    base_wz[i] = static_cast<float>(0.5 * (wi + W_arr.as_double(i + plane)));
                    tz_e[i] = static_cast<float>(0.5 * (double(Tf[3 * i + 2]) + double(Tf[3 * (i + plane) + 2])) * cfg.sp);
                }
            }
        }
    }
    std::vector<float>{}.swap(Tf);

    std::vector<double> sol;
    run_solve(cfg, nz, ny, nx, base_wx, base_wy, base_wz, tx_e, ty_e, tz_e, raw_pairs, sol, t0);

    double wmin = sol[0], wmax = sol[0];
    for (double v : sol) { wmin = std::min(wmin, v); wmax = std::max(wmax, v); }
    std::cout << "DONE span=" << (wmax - wmin) << " [" << wmin << "," << wmax << "]" << std::endl;
    if (cfg.out_dtype == "fp32") {
        wsm_ridge::save_npy_f32(cfg.out_path, {nz, ny, nx}, sol.data());
    } else {
        wsm_ridge::save_npy_f64(cfg.out_path, {nz, ny, nx}, sol.data());
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << "\n";
    return 1;
}
