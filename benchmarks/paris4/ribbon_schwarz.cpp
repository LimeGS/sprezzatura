// Consolidated Paris4 34.56 um pure-fibres Ribbon-Schwarz solver.
// Builds on ring34z33's winning quadratic-XY / linear-Z B-spline order-2
// formulation with:
//   - Compact separable VertexStencil storage + SIMD branchless regularizer +
//     plane-parallel deterministic scatter + fused OpenMP PCG (Pillar A)
//   - Parallel 3D overlapping Ribbon-Tile Schwarz with multiplicity weighting
//     and conflict-free tile coloring (Pillar B)
//   - Matrix-free Hybrid Geometric + Sheet-Aggregate Multigrid (--solver mg, default)
//   - Separable 3-pass CoarseSolver supporting p1 and b2 bases (coarsest / ribbon)
//   - Configurable Z thickness (--nz), unobserved-gap first-order damping
//     (--gap-floor), and opt-in continuation Huber Semismooth Newton
//     (--huber-delta / --irls-steps).
#include "arc.hpp"
#include <Eigen/CholmodSupport>
#include <dlfcn.h>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#include <omp.h>

#include <algorithm>
#include <array>
#include <bitset>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {
constexpr double spacing_um = 34.56;
constexpr double reg_lambda = 1e-4;
constexpr double floor_scale = 1e-10;

using Triplet = Eigen::Triplet<double, int>;
using Cholmod = Eigen::CholmodSupernodalLLT<Matrix>;

void trim_heap() {
#ifdef __GLIBC__
    malloc_trim(0);
#endif
}

void par_zero(double* p, size_t n) {
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) p[i] = 0.0;
}

void par_zero_f32(float* p, size_t n) {
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) p[i] = 0.0f;
}

void compact_triplets(std::vector<Triplet>& t) {
    if (t.size() <= 1) return;
    std::sort(t.begin(), t.end(), [](const Triplet& a, const Triplet& b) {
        return (a.row() != b.row()) ? (a.row() < b.row()) : (a.col() < b.col());
    });
    size_t keep = 0;
    for (size_t i = 0; i < t.size();) {
        const int r = t[i].row(), c = t[i].col();
        double s = t[i].value();
        size_t e = i + 1;
        while (e < t.size() && t[e].row() == r && t[e].col() == c) s += t[e++].value();
        if (s != 0.0) t[keep++] = Triplet(r, c, s);
        i = e;
    }
    t.resize(keep);
}

double proc_rss_mb(const char* key) {
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind(key, 0) == 0) {
            std::istringstream iss(line.substr(std::char_traits<char>::length(key)));
            double kb = 0;
            iss >> kb;
            return kb / 1024.0;
        }
    }
    return 0.0;
}

double peak_rss_mb() { return proc_rss_mb("VmHWM:"); }
double live_rss_mb() { return proc_rss_mb("VmRSS:"); }

double eval_field(const PhysicalGrid& g, const Dense& x, Vec p) {
    double v = 0;
    for (auto [i, w] : basis(g, p)) v += w * x[static_cast<Eigen::Index>(i)];
    return v;
}

// Compact separable quadratic-XY / linear-Z B-spline vertex stencil (32 B/vert).
// Reproduces model.cpp::basis() bit-for-bit including 2^-53 rounding and
// exact partition-of-unity remainder placement on the first maximal entry.
// 64-bit packed coordinates support whole-scroll grids (> 4.29B nodes, nz up to 2^32-1).
struct VertexStencil {
    uint64_t fzyx = 0;  // bitpacked (z_base << 32) | ((y - 1) << 16) | (x - 1)
    double tx = 0.0;    // u[0] - x in [-0.5, 0.5]
    double ty = 0.0;    // u[1] - y in [-0.5, 0.5]
    double tz = 0.0;    // u[2] - z_base in [0.0, 1.0]
};
static_assert(sizeof(VertexStencil) == 32, "VertexStencil must remain 32 bytes");
inline size_t st_fz(const VertexStencil& st) { return static_cast<size_t>(st.fzyx >> 32); }
inline size_t st_fy(const VertexStencil& st) { return static_cast<size_t>((st.fzyx >> 16) & 0xFFFFu); }
inline size_t st_fx(const VertexStencil& st) { return static_cast<size_t>(st.fzyx & 0xFFFFu); }
inline size_t st_base(const VertexStencil& st, size_t nx, size_t plane) {
    return st_fz(st) * plane + st_fy(st) * nx + st_fx(st);
}

inline VertexStencil make_vertex_stencil(const PhysicalGrid& g, Vec p) {
    const auto [nz, ny, nx] = g.shape;
    Vec u;
    for (size_t k = 0; k < 3; ++k) {
        u[k] = (p[k] - g.origin[k]) / g.spacing[k];
        check(u[k] >= 0.0 && u[k] <= double(g.shape[2 - k] - 1), "outside grid");
    }
    const size_t x = static_cast<size_t>(std::floor(u[0] + 0.5));
    const size_t y = static_cast<size_t>(std::floor(u[1] + 0.5));
    check(x >= 1 && x + 1 < nx && y >= 1 && y + 1 < ny, "incomplete spline support");
    const size_t z = std::min(static_cast<size_t>(u[2]), nz - 2);
    check(z <= 0xFFFFFFFFull && (y - 1) <= 0xFFFFu && (x - 1) <= 0xFFFFu,
          "VertexStencil bitpack overflow");
    const uint64_t fzyx = (static_cast<uint64_t>(z) << 32)
                        | (static_cast<uint64_t>(y - 1) << 16)
                        | static_cast<uint64_t>(x - 1);
    return {fzyx, u[0] - double(x), u[1] - double(y), u[2] - double(z)};
}

inline size_t eval_basis_18(const VertexStencil& st, size_t nx, size_t plane,
                            uint64_t idx[18], double w[18]) {
    const double tx = st.tx, ty = st.ty, tz = st.tz;
    const double wx[3] = {0.5 * (0.5 - tx) * (0.5 - tx), 0.75 - tx * tx, 0.5 * (0.5 + tx) * (0.5 + tx)};
    const double wy[3] = {0.5 * (0.5 - ty) * (0.5 - ty), 0.75 - ty * ty, 0.5 * (0.5 + ty) * (0.5 + ty)};
    const double wz[2] = {1.0 - tz, tz};
    size_t len = 0;
    double remaining = 1.0;
    size_t max_pos = 0;
    double max_val = -std::numeric_limits<double>::infinity();
    const uint64_t b0 = static_cast<uint64_t>(st_base(st, nx, plane));
    for (size_t k = 0; k < 2; ++k) {
        const uint64_t bk = b0 + static_cast<uint64_t>(k) * static_cast<uint64_t>(plane);
        const double zk = wz[k];
        for (size_t j = 0; j < 3; ++j) {
            const uint64_t bkj = bk + static_cast<uint64_t>(j) * static_cast<uint64_t>(nx);
            const double zky = wy[j] * zk;
            for (size_t i = 0; i < 3; ++i) {
                const double weight = wx[i] * zky;
                const double rw = std::round(weight * 0x1p53) * 0x1p-53;
                if (rw != 0.0) {
                    idx[len] = bkj + static_cast<uint64_t>(i);
                    w[len] = rw;
                    if (rw > max_val) {
                        max_val = rw;
                        max_pos = len;
                    }
                    ++len;
                }
                remaining -= rw;
            }
        }
    }
    w[max_pos] += remaining;
    return len;
}

struct DSU {
    std::vector<uint32_t> p, sz;
    explicit DSU(size_t n) : p(n), sz(n, 1) { std::iota(p.begin(), p.end(), 0); }
    uint32_t find(uint32_t x) {
        while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; }
        return x;
    }
    void unite(uint32_t a, uint32_t b) {
        a = find(a); b = find(b);
        if (a == b) return;
        if (sz[a] < sz[b]) std::swap(a, b);
        p[b] = a; sz[a] += sz[b];
    }
};

std::vector<uint8_t> build_raw_seen(const PhysicalGrid& g, const std::vector<Trace>& traces) {
    const size_t nodes = g.shape[0] * g.shape[1] * g.shape[2];
    std::vector<uint8_t> seen(nodes, 0);
    for (const auto& t : traces) {
        for (auto p : t) {
            for (auto [i, w] : basis(g, p)) {
                if (w != 0.0) seen[i] = 1;
            }
        }
    }
    return seen;
}

inline long double axis_1d_ld(const double* base, size_t k, size_t W, size_t S,
                              long double lam, long double fl) {
    long double acc = 0.0L;
    const long double xk = static_cast<long double>(base[k * S]);
    if (W >= 3) {
        if (k >= 2)
            acc += lam * (static_cast<long double>(base[(k - 2) * S])
                          - 2.0L * static_cast<long double>(base[(k - 1) * S]) + xk);
        if (k >= 1 && k + 1 < W)
            acc -= 2.0L * lam * (static_cast<long double>(base[(k - 1) * S])
                                 - 2.0L * xk + static_cast<long double>(base[(k + 1) * S]));
        if (k + 2 < W)
            acc += lam * (xk - 2.0L * static_cast<long double>(base[(k + 1) * S])
                          + static_cast<long double>(base[(k + 2) * S]));
    }
    if (k > 0) acc += fl * (xk - static_cast<long double>(base[(k - 1) * S]));
    if (k + 1 < W) acc += fl * (xk - static_cast<long double>(base[(k + 1) * S]));
    return acc;
}

struct NormalField {
    size_t nz = 0, ny = 0, nx = 0;
    double ox = 0.0, oy = 0.0, oz = 0.0, cell = 400.0;
    std::vector<double> nvec;  // 3 * nz * ny * nx: outward unit 3D sheet normal (nx, ny, nz)

    static NormalField build_from_hv(const PhysicalGrid& g, const Trace& axis,
                                     const std::vector<Trace>& traces,
                                     const std::vector<int>& fam, double cell_um = 400.0) {
        NormalField nf;
        nf.cell = cell_um;
        nf.ox = g.origin[0]; nf.oy = g.origin[1]; nf.oz = g.origin[2];
        const double wx = double(g.shape[2] - 1) * g.spacing[2];
        const double wy = double(g.shape[1] - 1) * g.spacing[1];
        const double wz = double(g.shape[0] - 1) * g.spacing[0];
        nf.nx = std::max<size_t>(2, static_cast<size_t>(std::ceil(wx / cell_um)) + 1);
        nf.ny = std::max<size_t>(2, static_cast<size_t>(std::ceil(wy / cell_um)) + 1);
        nf.nz = std::max<size_t>(2, static_cast<size_t>(std::ceil(wz / cell_um)) + 1);
        const size_t ntot = nf.nz * nf.ny * nf.nx;
        std::vector<double> th(3 * ntot, 0.0), tv(3 * ntot, 0.0), wh(ntot, 0.0), wv(ntot, 0.0);
        check(traces.size() == fam.size(), "NormalField fam size mismatch");
        for (size_t tr = 0; tr < traces.size(); ++tr) {
            const auto& t = traces[tr];
            const int f = fam[tr];
            for (size_t j = 1; j < t.size(); ++j) {
                const Vec a = t[j - 1], b = t[j];
                const double dx = b[0] - a[0], dy = b[1] - a[1], dz = b[2] - a[2];
                const double len = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (len < 1e-6) continue;
                const double mx = 0.5 * (a[0] + b[0]), my = 0.5 * (a[1] + b[1]), mz = 0.5 * (a[2] + b[2]);
                const auto c = center(axis, mz);
                const double rx = mx - c[0], ry = my - c[1];
                const double rn = std::hypot(rx, ry);
                if (rn < 200.0) continue;
                const double erx = rx / rn, ery = ry / rn;
                const double etx = -ery, ety = erx;
                double trc = (dx * erx + dy * ery) / len;
                double ttc = (dx * etx + dy * ety) / len;
                double tzc = dz / len;
                if (f == 0) { if (ttc < 0.0) { trc = -trc; ttc = -ttc; tzc = -tzc; } }
                else        { if (tzc < 0.0) { trc = -trc; ttc = -ttc; tzc = -tzc; } }
                const size_t ix = std::min(nf.nx - 1, static_cast<size_t>(std::max(0.0, std::round((mx - nf.ox) / cell_um))));
                const size_t iy = std::min(nf.ny - 1, static_cast<size_t>(std::max(0.0, std::round((my - nf.oy) / cell_um))));
                const size_t iz = std::min(nf.nz - 1, static_cast<size_t>(std::max(0.0, std::round((mz - nf.oz) / cell_um))));
                const size_t id = (iz * nf.ny + iy) * nf.nx + ix;
                if (f == 0) {
                    th[3 * id] += len * trc; th[3 * id + 1] += len * ttc; th[3 * id + 2] += len * tzc; wh[id] += len;
                } else {
                    tv[3 * id] += len * trc; tv[3 * id + 1] += len * ttc; tv[3 * id + 2] += len * tzc; wv[id] += len;
                }
            }
        }
        auto smooth_pass = [&](std::vector<double>& vec, std::vector<double>& wt) {
            std::vector<double> nv(vec.size(), 0.0), nw(wt.size(), 0.0);
            for (size_t iz = 0; iz < nf.nz; ++iz)
                for (size_t iy = 0; iy < nf.ny; ++iy)
                    for (size_t ix = 0; ix < nf.nx; ++ix) {
                        double s0 = 0, s1 = 0, s2 = 0, sw = 0;
                        for (int dz = -1; dz <= 1; ++dz) {
                            const int jz = int(iz) + dz; if (jz < 0 || jz >= int(nf.nz)) continue;
                            const double kz = (dz == 0) ? 2.0 : 1.0;
                            for (int dy = -1; dy <= 1; ++dy) {
                                const int jy = int(iy) + dy; if (jy < 0 || jy >= int(nf.ny)) continue;
                                const double ky = (dy == 0) ? 2.0 : 1.0;
                                for (int dx = -1; dx <= 1; ++dx) {
                                    const int jx = int(ix) + dx; if (jx < 0 || jx >= int(nf.nx)) continue;
                                    const double kw = kz * ky * ((dx == 0) ? 2.0 : 1.0);
                                    const size_t jd = (size_t(jz) * nf.ny + size_t(jy)) * nf.nx + size_t(jx);
                                    if (wt[jd] <= 0.0) continue;
                                    s0 += kw * vec[3 * jd]; s1 += kw * vec[3 * jd + 1]; s2 += kw * vec[3 * jd + 2];
                                    sw += kw * wt[jd];
                                }
                            }
                        }
                        const size_t id = (iz * nf.ny + iy) * nf.nx + ix;
                        nv[3 * id] = s0; nv[3 * id + 1] = s1; nv[3 * id + 2] = s2; nw[id] = sw;
                    }
            vec.swap(nv); wt.swap(nw);
        };
        for (int p = 0; p < 3; ++p) { smooth_pass(th, wh); smooth_pass(tv, wv); }
        nf.nvec.assign(3 * ntot, 0.0);
        size_t n_hv = 0, n_fb = 0;
        for (size_t iz = 0; iz < nf.nz; ++iz) {
            const double mz = std::min(nf.oz + wz, nf.oz + double(iz) * cell_um);
            const auto c = center(axis, mz);
            for (size_t iy = 0; iy < nf.ny; ++iy) {
                const double my = nf.oy + double(iy) * cell_um;
                for (size_t ix = 0; ix < nf.nx; ++ix) {
                    const double mx = nf.ox + double(ix) * cell_um;
                    const size_t id = (iz * nf.ny + iy) * nf.nx + ix;
                    const double rx = mx - c[0], ry = my - c[1];
                    const double rn = std::hypot(rx, ry);
                    const double erx = (rn > 1.0) ? (rx / rn) : 1.0;
                    const double ery = (rn > 1.0) ? (ry / rn) : 0.0;
                    double nrc = 1.0, ntc = 0.0, nzc = 0.0;
                    if (wh[id] > 0.0 && wv[id] > 0.0) {
                        const double hn = std::sqrt(th[3*id]*th[3*id] + th[3*id+1]*th[3*id+1] + th[3*id+2]*th[3*id+2]);
                        const double vn = std::sqrt(tv[3*id]*tv[3*id] + tv[3*id+1]*tv[3*id+1] + tv[3*id+2]*tv[3*id+2]);
                        if (hn > 1e-12 && vn > 1e-12) {
                            const double h0 = th[3*id]/hn, h1 = th[3*id+1]/hn, h2 = th[3*id+2]/hn;
                            const double v0 = tv[3*id]/vn, v1 = tv[3*id+1]/vn, v2 = tv[3*id+2]/vn;
                            double c0 = h1*v2 - h2*v1, c1 = h2*v0 - h0*v2, c2 = h0*v1 - h1*v0;
                            const double cn = std::sqrt(c0*c0 + c1*c1 + c2*c2);
                            if (cn >= 0.25) {
                                c0 /= cn; c1 /= cn; c2 /= cn;
                                if (c0 < 0.0) { c0 = -c0; c1 = -c1; c2 = -c2; }
                                nrc = c0; ntc = c1; nzc = c2; ++n_hv;
                            } else { ++n_fb; }
                        } else { ++n_fb; }
                    } else { ++n_fb; }
                    const double etx = -ery, ety = erx;
                    nf.nvec[3 * id]     = nrc * erx + ntc * etx;
                    nf.nvec[3 * id + 1] = nrc * ery + ntc * ety;
                    nf.nvec[3 * id + 2] = nzc;
                }
            }
        }
        std::cout << "normal_field_hv grid=" << nf.nz << "x" << nf.ny << "x" << nf.nx
                  << " cell_um=" << cell_um << " hv_nodes=" << n_hv << " fallback=" << n_fb << "\n";
        return nf;
    }

    std::array<double, 3> sample(double x, double y, double z) const {
        const double fx = std::clamp((x - ox) / cell, 0.0, double(nx - 1));
        const double fy = std::clamp((y - oy) / cell, 0.0, double(ny - 1));
        const double fz = std::clamp((z - oz) / cell, 0.0, double(nz - 1));
        const size_t x0 = std::min(nx - 2, static_cast<size_t>(std::floor(fx)));
        const size_t y0 = std::min(ny - 2, static_cast<size_t>(std::floor(fy)));
        const size_t z0 = std::min(nz - 2, static_cast<size_t>(std::floor(fz)));
        const double tx = fx - double(x0), ty = fy - double(y0), tz = fz - double(z0);
        double out[3] = {0.0, 0.0, 0.0};
        for (int dz = 0; dz < 2; ++dz) {
            const double wz = dz ? tz : (1.0 - tz);
            for (int dy = 0; dy < 2; ++dy) {
                const double wy = wz * (dy ? ty : (1.0 - ty));
                for (int dx = 0; dx < 2; ++dx) {
                    const double w = wy * (dx ? tx : (1.0 - tx));
                    const size_t id = ((z0 + dz) * ny + (y0 + dy)) * nx + (x0 + dx);
                    out[0] += w * nvec[3 * id];
                    out[1] += w * nvec[3 * id + 1];
                    out[2] += w * nvec[3 * id + 2];
                }
            }
        }
        const double nm = std::sqrt(out[0]*out[0] + out[1]*out[1] + out[2]*out[2]);
        if (nm > 1e-12) return {out[0]/nm, out[1]/nm, out[2]/nm};
        return {1.0, 0.0, 0.0};
    }
};

// OpenMP-parallel independent long-double stationary gradient of the exact objective:
// angular consensus (optionally Huber-weighted with delta > 0) +
// order-2 curvature + floor_lam + gap_lam strictly on (!seen[i] && !seen[j]) edges
// + optional curl-consistent spiral-gradient edge prior (spiral_lam on XY or XYZ edges).
double independent_stationary(const PhysicalGrid& g, const Trace& axis,
                              const std::vector<Trace>& traces, int h, double step,
                              double lambda, double floor_lam, double gap_lam,
                              double huber_delta, const std::vector<uint8_t>& raw_seen,
                              const Dense& sol,
                              double spiral_lam = 0.0, double spiral_pitch_um = 0.0,
                              const NormalField* nfield = nullptr) {
    const auto [nz, ny, nx] = g.shape;
    const size_t nodes = nz * ny * nx;
    const size_t plane = ny * nx;
    const long double lam = lambda;
    const long double fl = floor_lam;
    const long double gl = gap_lam;
    const long double sp_lam = spiral_lam;
    const long double delta = huber_delta;
    const double scale = 0.5 / step;
    const long double sp_dx = g.spacing[2];
    const long double sp_h_step = static_cast<long double>(h) * static_cast<long double>(step);
    const long double ox_ld = g.origin[0], oy_ld = g.origin[1];
    std::vector<long double> acx(nz, 0.0L), acy(nz, 0.0L);
    if (sp_lam > 0.0L) {
        check(spiral_pitch_um > 0.0 && std::isfinite(spiral_pitch_um), "invalid spiral_pitch_um");
        for (size_t z = 0; z < nz; ++z) {
            const auto c = center(axis, g.origin[2] + double(z) * g.spacing[2]);
            acx[z] = c[0];
            acy[z] = c[1];
        }
    }

    // Precompute compact stencils, targets, masses, edge weights, and Z-plane buckets.
    const size_t ntraces = traces.size();
    std::vector<size_t> trace_vptr(ntraces + 1, 0);
    for (size_t tr = 0; tr < ntraces; ++tr) {
        check(traces[tr].size() >= 2, "short trace");
        trace_vptr[tr + 1] = trace_vptr[tr] + traces[tr].size();
    }
    const size_t nverts = trace_vptr.back();
    std::vector<VertexStencil> v_stencils(nverts);
    std::vector<long double> v_mass(nverts), v_target(nverts), e_w(nverts, 0.0L);

    #pragma omp parallel for schedule(dynamic, 64)
    for (size_t tr = 0; tr < ntraces; ++tr) {
        const auto& t = traces[tr];
        const size_t v0 = trace_vptr[tr];
        const size_t n = t.size();
        double last = 0.0, turns = 0.0;
        for (size_t j = 0; j < n; ++j) {
            const Vec p = t[j];
            v_stencils[v0 + j] = make_vertex_stencil(g, p);
            const auto c = center(axis, p[2]);
            const double dx = p[0] - c[0], dy = p[1] - c[1];
            check(std::hypot(dx, dy) > 0.0, "axis vertex");
            const double ang = std::atan2(dy, dx) / tau;
            if (j) {
                const double d_ang = std::remainder(ang - last, 1.0);
                check(std::abs(d_ang) <= 0.25, "angular gap");
                turns += d_ang;
            }
            last = ang;
            const double m = ((j ? distance_mm(p, t[j - 1]) : 0.0)
                            + (j + 1 < n ? distance_mm(p, t[j + 1]) : 0.0)) / 2.0;
            v_mass[v0 + j] = static_cast<long double>(m / (step * step));
            v_target[v0 + j] = static_cast<long double>(step * h * turns);
            if (j)
                e_w[v0 + j] = static_cast<long double>((scale * scale) / distance_mm(p, t[j - 1]));
        }
    }

    const size_t nbuckets = (nz >= 2) ? (nz - 1) : 1;
    std::vector<size_t> z_vptr(nbuckets + 1, 0);
    for (size_t v = 0; v < nverts; ++v) ++z_vptr[st_fz(v_stencils[v]) + 1];
    for (size_t z = 0; z < nbuckets; ++z) z_vptr[z + 1] += z_vptr[z];
    std::vector<uint32_t> z_vlist(nverts);
    {
        std::vector<size_t> cur = z_vptr;
        for (size_t v = 0; v < nverts; ++v)
            z_vlist[cur[st_fz(v_stencils[v])]++] = static_cast<uint32_t>(v);
    }

    std::vector<long double> fv_ld(nverts, 0.0L);
    const double* sp = sol.data();
    const uint8_t* seen = (gl > 0.0L) ? raw_seen.data() : nullptr;

    auto gradient_norm = [&](bool is_zero) -> long double {
        #pragma omp parallel
        {
            std::vector<long double> dvals;
            uint64_t idx[18];
            double wt[18];
            #pragma omp for schedule(dynamic, 64)
            for (size_t tr = 0; tr < ntraces; ++tr) {
                const size_t v0 = trace_vptr[tr], v1 = trace_vptr[tr + 1];
                const size_t n = v1 - v0;
                dvals.resize(n);
                long double min_d = 1e300L, max_d = -1e300L;
                long double num = 0.0L, den = 0.0L;
                for (size_t j = 0; j < n; ++j) {
                    const size_t v = v0 + j;
                    long double s = 0.0L;
                    if (!is_zero) {
                        const size_t len = eval_basis_18(v_stencils[v], nx, plane, idx, wt);
                        for (size_t k = 0; k < len; ++k)
                            s += static_cast<long double>(wt[k]) * static_cast<long double>(sp[idx[k]]);
                    }
                    dvals[j] = s - v_target[v];
                    min_d = std::min(min_d, dvals[j]);
                    max_d = std::max(max_d, dvals[j]);
                    num += v_mass[v] * dvals[j];
                    den += v_mass[v];
                }
                long double cval = 0.0L;
                if (delta > 0.0L) {
                    long double lo = min_d - delta, hi = max_d + delta;
                    for (int it = 0; it < 64; ++it) {
                        const long double mid = 0.5L * (lo + hi);
                        long double score = 0.0L;
                        for (size_t j = 0; j < n; ++j) {
                            const long double r = dvals[j] - mid;
                            score += v_mass[v0 + j] * std::max(-delta, std::min(delta, r));
                        }
                        if (score > 0.0L) lo = mid;
                        else hi = mid;
                    }
                    cval = 0.5L * (lo + hi);
                } else {
                    cval = num / den;
                }
                for (size_t j = 0; j < n; ++j) {
                    const size_t v = v0 + j;
                    const long double eps = dvals[j] - cval;
                    const long double psi = (delta > 0.0L) ? std::max(-delta, std::min(delta, eps)) : eps;
                    fv_ld[v] = v_mass[v] * psi;
                }
                for (size_t j = 1; j < n; ++j) {
                    const size_t v = v0 + j;
                    const long double r_half = 0.5L * (dvals[j] - dvals[j - 1]);
                    const long double psie = (delta > 0.0L) ? std::max(-delta, std::min(delta, r_half)) : r_half;
                    const long double fe = 2.0L * e_w[v] * psie;
                    fv_ld[v] += fe;
                    fv_ld[v - 1] -= fe;
                }
            }
        }

        long double sum2 = 0.0L;
        #pragma omp parallel reduction(+:sum2)
        {
            std::vector<long double> g_plane(plane, 0.0L);
            uint64_t idx[18];
            double wt[18];
            #pragma omp for schedule(static)
            for (size_t z = 0; z < nz; ++z) {
                std::fill(g_plane.begin(), g_plane.end(), 0.0L);
                const size_t p_lo = z * plane;
                const size_t p_hi = p_lo + plane;
                if (!is_zero) {
                    for (size_t y0 = 0; y0 < ny; ++y0) {
                        const size_t row_off = y0 * nx;
                        const size_t row_base = p_lo + row_off;
                        for (size_t x0 = 0; x0 < nx; ++x0) {
                            const size_t i = row_base + x0;
                            if (!i) continue;
                            long double v = axis_1d_ld(sp + row_base, x0, nx, 1, lam, fl);
                            v += axis_1d_ld(sp + p_lo + x0, y0, ny, nx, lam, fl);
                            v += axis_1d_ld(sp + row_off + x0, z, nz, plane, lam, fl);
                            if (seen && !seen[i]) {
                                const long double wi = static_cast<long double>(sp[i]);
                                if (x0 > 0 && !seen[i - 1]) v += gl * (wi - static_cast<long double>(sp[i - 1]));
                                if (x0 + 1 < nx && !seen[i + 1]) v += gl * (wi - static_cast<long double>(sp[i + 1]));
                                if (y0 > 0 && !seen[i - nx]) v += gl * (wi - static_cast<long double>(sp[i - nx]));
                                if (y0 + 1 < ny && !seen[i + nx]) v += gl * (wi - static_cast<long double>(sp[i + nx]));
                                if (z > 0 && !seen[i - plane]) v += gl * (wi - static_cast<long double>(sp[i - plane]));
                                if (z + 1 < nz && !seen[i + plane]) v += gl * (wi - static_cast<long double>(sp[i + plane]));
                            }
                            g_plane[row_off + x0] = v;
                        }
                    }
                }
                if (sp_lam > 0.0L) {
                    const long double inv_d = 1.0L / static_cast<long double>(spiral_pitch_um);
                    const long double inv_tau = 1.0L / 6.283185307179586476925286766559L;
                    const long double czx = acx[z], czy = acy[z];
                    auto edge_t = [&](size_t y0, size_t x0, int dir) -> long double {
                        const long double px = ox_ld + (static_cast<long double>(x0) + (dir == 0 ? 0.5L : 0.0L)) * sp_dx;
                        const long double py = oy_ld + (static_cast<long double>(y0) + (dir == 1 ? 0.5L : 0.0L)) * sp_dx;
                        const long double pz = static_cast<long double>(g.origin[2]) + (static_cast<long double>(z) + (dir == 2 ? 0.5L : 0.0L)) * sp_dx;
                        const long double rx = px - czx, ry = py - czy;
                        const long double r2 = rx * rx + ry * ry;
                        if (r2 < 40000.0L) return 0.0L;
                        const long double r = std::sqrt(r2);
                        if (nfield) {
                            const auto nv = nfield->sample(static_cast<double>(px), static_cast<double>(py), static_cast<double>(pz));
                            const long double nc = static_cast<long double>(nv[dir]);
                            const long double et = (dir == 0) ? (-ry / r) : ((dir == 1) ? (rx / r) : 0.0L);
                            return sp_h_step * ((sp_dx * inv_d) * nc + (sp_dx * inv_tau / r) * et);
                        }
                        if (dir == 2) return 0.0L;
                        const long double er = (dir == 1) ? (ry / r) : (rx / r);
                        const long double et = (dir == 1) ? (rx / r) : (-ry / r);
                        return sp_h_step * ((sp_dx * inv_d) * er + (sp_dx * inv_tau / r) * et);
                    };
                    for (size_t y0 = 0; y0 < ny; ++y0) {
                        const size_t ro = y0 * nx;
                        for (size_t x0 = 0; x0 < nx; ++x0) {
                            const size_t i = p_lo + ro + x0;
                            if (!i) continue;
                            const long double wi = is_zero ? 0.0L : static_cast<long double>(sp[i]);
                            long double v = 0.0L;
                            if (x0 > 0) {
                                const long double wj = is_zero ? 0.0L : static_cast<long double>(sp[i - 1]);
                                v += sp_lam * ((wi - wj) - edge_t(y0, x0 - 1, 0));
                            }
                            if (x0 + 1 < nx) {
                                const long double wj = is_zero ? 0.0L : static_cast<long double>(sp[i + 1]);
                                v += sp_lam * ((wi - wj) + edge_t(y0, x0, 0));
                            }
                            if (y0 > 0) {
                                const long double wj = is_zero ? 0.0L : static_cast<long double>(sp[i - nx]);
                                v += sp_lam * ((wi - wj) - edge_t(y0 - 1, x0, 1));
                            }
                            if (y0 + 1 < ny) {
                                const long double wj = is_zero ? 0.0L : static_cast<long double>(sp[i + nx]);
                                v += sp_lam * ((wi - wj) + edge_t(y0, x0, 1));
                            }
                            if (nfield) {
                                const long double px = ox_ld + static_cast<long double>(x0) * sp_dx;
                                const long double py = oy_ld + static_cast<long double>(y0) * sp_dx;
                                if (z > 0) {
                                    const long double wj = is_zero ? 0.0L : static_cast<long double>(sp[i - plane]);
                                    const long double r2 = (px - acx[z - 1]) * (px - acx[z - 1]) + (py - acy[z - 1]) * (py - acy[z - 1]);
                                    if (r2 >= 40000.0L) {
                                        const auto nv = nfield->sample(static_cast<double>(px), static_cast<double>(py),
                                                                       g.origin[2] + (double(z) - 0.5) * g.spacing[2]);
                                        v += sp_lam * ((wi - wj) - sp_h_step * sp_dx * inv_d * static_cast<long double>(nv[2]));
                                    } else {
                                        v += sp_lam * (wi - wj);
                                    }
                                }
                                if (z + 1 < nz) {
                                    const long double wj = is_zero ? 0.0L : static_cast<long double>(sp[i + plane]);
                                    const long double r2 = (px - czx) * (px - czx) + (py - czy) * (py - czy);
                                    if (r2 >= 40000.0L) {
                                        const auto nv = nfield->sample(static_cast<double>(px), static_cast<double>(py),
                                                                       g.origin[2] + (double(z) + 0.5) * g.spacing[2]);
                                        v += sp_lam * ((wi - wj) + sp_h_step * sp_dx * inv_d * static_cast<long double>(nv[2]));
                                    } else {
                                        v += sp_lam * (wi - wj);
                                    }
                                }
                            }
                            g_plane[ro + x0] += v;
                        }
                    }
                }
                auto add_bucket = [&](size_t zb) {
                    for (size_t bi = z_vptr[zb]; bi < z_vptr[zb + 1]; ++bi) {
                        const uint32_t v = z_vlist[bi];
                        const long double fv = fv_ld[v];
                        if (fv == 0.0L) continue;
                        const size_t len = eval_basis_18(v_stencils[v], nx, plane, idx, wt);
                        for (size_t k = 0; k < len; ++k) {
                            const uint64_t col = idx[k];
                            if (col >= p_lo && col < p_hi && col != 0)
                                g_plane[col - p_lo] += static_cast<long double>(wt[k]) * fv;
                        }
                    }
                };
                if (z < nbuckets) add_bucket(z);
                if (z > 0 && z - 1 < nbuckets) add_bucket(z - 1);
                const size_t start = (z == 0) ? 1 : 0;
                for (size_t r = start; r < plane; ++r) sum2 += g_plane[r] * g_plane[r];
            }
        }
        return std::sqrt(sum2);
    };

    (void)nodes;
    const long double r_sol = gradient_norm(false);
    const long double r_zero = gradient_norm(true);
    return static_cast<double>(r_sol / std::max(1.0L, r_zero));
}

struct BoxSpan {
    uint16_t z0 = 0, z1 = 0, y0 = 0, y1 = 0, x0 = 0, x1 = 0;
};

struct FastOperator {
    ShapeZYX shape{};
    size_t nodes = 0, plane = 0, ntraces = 0, nverts = 0, nbuckets = 0;
    double lambda = 0.0, floor_lam = 0.0, gap_lam = 0.0;
    double spiral_lam = 0.0, spiral_pitch_um = 0.0, spiral_ox = 0.0, spiral_oy = 0.0, spiral_oz = 0.0;
    double spiral_sp = 0.0, spiral_h_step = 0.0;
    std::vector<double> axis_cx, axis_cy;
    const NormalField* spiral_nfield = nullptr;

    void set_spiral_prior(const PhysicalGrid& g, const Trace& axis, int h, double step,
                          double w_sp, double pitch_um, const NormalField* nfield = nullptr) {
        check(w_sp >= 0.0 && std::isfinite(w_sp), "invalid spiral_w");
        spiral_lam = w_sp;
        spiral_nfield = nfield;
        if (w_sp == 0.0) return;
        check(pitch_um > 0.0 && std::isfinite(pitch_um), "invalid spiral_pitch_um");
        spiral_pitch_um = pitch_um;
        spiral_ox = g.origin[0];
        spiral_oy = g.origin[1];
        spiral_oz = g.origin[2];
        spiral_sp = g.spacing[2];
        spiral_h_step = double(h) * step;
        const size_t nz = shape[0];
        axis_cx.resize(nz);
        axis_cy.resize(nz);
        for (size_t z = 0; z < nz; ++z) {
            const auto c = center(axis, g.origin[2] + double(z) * g.spacing[2]);
            axis_cx[z] = c[0];
            axis_cy[z] = c[1];
        }
    }

    template <typename Scalar>
    void add_spiral_matvec_plane(const Scalar* xp, size_t z, double* yplane) const {
        const size_t nz = shape[0], ny = shape[1], nx = shape[2];
        const size_t p_lo = z * plane;
        const double w = spiral_lam;
        const bool has_z = (spiral_nfield != nullptr);
        for (size_t y0 = 0; y0 < ny; ++y0) {
            const size_t ro = y0 * nx;
            const size_t rb = p_lo + ro;
            for (size_t x0 = 0; x0 < nx; ++x0) {
                const size_t i = rb + x0;
                if (!i) continue;
                const double xi = double(xp[i]);
                double acc = 0.0;
                if (x0 > 0) acc += xi - double(xp[i - 1]);
                if (x0 + 1 < nx) acc += xi - double(xp[i + 1]);
                if (y0 > 0) acc += xi - double(xp[i - nx]);
                if (y0 + 1 < ny) acc += xi - double(xp[i + nx]);
                if (has_z) {
                    if (z > 0) acc += xi - double(xp[i - plane]);
                    if (z + 1 < nz) acc += xi - double(xp[i + plane]);
                }
                yplane[ro + x0] += w * acc;
            }
        }
    }

    // Adds sign * spiral_lam * (+g_out - g_in) to dst_plane (length plane):
    //   sign = +1.0 for grad = A x - b (residual_l2_to_f32)
    //   sign = -1.0 for b directly (build_rhs)
    void add_spiral_rhs_plane(size_t z, double* dst_plane, double sign) const {
        const size_t nz = shape[0], ny = shape[1], nx = shape[2];
        const double w = sign * spiral_lam;
        const double inv_d = 1.0 / spiral_pitch_um;
        constexpr double inv_tau = 1.0 / tau;
        const double sp = spiral_sp, hs = spiral_h_step;
        const double ox = spiral_ox, oy = spiral_oy, oz = spiral_oz;
        const double czx = axis_cx[z], czy = axis_cy[z];
        const double pz_c = oz + double(z) * sp;
        auto edge_t = [&](size_t y0, size_t x0, int dir) -> double {
            const double px = ox + (double(x0) + (dir == 0 ? 0.5 : 0.0)) * sp;
            const double py = oy + (double(y0) + (dir == 1 ? 0.5 : 0.0)) * sp;
            const double rx = px - czx, ry = py - czy;
            const double r2 = rx * rx + ry * ry;
            if (r2 < 40000.0) return 0.0;
            const double r = std::sqrt(r2);
            if (spiral_nfield) {
                const auto nv = spiral_nfield->sample(px, py, pz_c);
                const double et = (dir == 0) ? (-ry / r) : (rx / r);
                return hs * ((sp * inv_d) * nv[dir] + (sp * inv_tau / r) * et);
            }
            const double er = (dir == 1) ? (ry / r) : (rx / r);
            const double et = (dir == 1) ? (rx / r) : (-ry / r);
            return hs * ((sp * inv_d) * er + (sp * inv_tau / r) * et);
        };
        for (size_t y0 = 0; y0 < ny; ++y0) {
            const size_t ro = y0 * nx;
            for (size_t x0 = 0; x0 < nx; ++x0) {
                if (z == 0 && y0 == 0 && x0 == 0) continue;
                double d = 0.0;
                if (x0 > 0) d -= edge_t(y0, x0 - 1, 0);
                if (x0 + 1 < nx) d += edge_t(y0, x0, 0);
                if (y0 > 0) d -= edge_t(y0 - 1, x0, 1);
                if (y0 + 1 < ny) d += edge_t(y0, x0, 1);
                if (spiral_nfield) {
                    const double px = ox + double(x0) * sp, py = oy + double(y0) * sp;
                    if (z > 0) {
                        const double r2 = (px - axis_cx[z - 1]) * (px - axis_cx[z - 1]) + (py - axis_cy[z - 1]) * (py - axis_cy[z - 1]);
                        if (r2 >= 40000.0) {
                            const auto nv = spiral_nfield->sample(px, py, pz_c - 0.5 * sp);
                            d -= hs * sp * inv_d * nv[2];
                        }
                    }
                    if (z + 1 < nz) {
                        const double r2 = (px - czx) * (px - czx) + (py - czy) * (py - czy);
                        if (r2 >= 40000.0) {
                            const auto nv = spiral_nfield->sample(px, py, pz_c + 0.5 * sp);
                            d += hs * sp * inv_d * nv[2];
                        }
                    }
                }
                dst_plane[ro + x0] += w * d;
            }
        }
    }

    std::vector<size_t> trace_vptr{0};
    std::vector<VertexStencil> v_stencils;
    std::vector<uint32_t> v_trace;
    std::vector<double> v_mass_base, v_mass, v_target, e_w_base, e_w, trace_mass;
    std::vector<BoxSpan> trace_box;
    std::vector<size_t> z_vptr;
    std::vector<uint32_t> z_vlist;
    std::vector<uint8_t> row_uniform_unseen;
    const std::vector<uint8_t>* raw_seen_ptr = nullptr;

    FastOperator(const PhysicalGrid& g, const Trace& axis, const std::vector<Trace>& traces,
                 int h, double step, double lam, double gap_floor_scale,
                 const std::vector<uint8_t>* raw_seen)
        : shape(g.shape), nodes(g.shape[0] * g.shape[1] * g.shape[2]),
          plane(g.shape[1] * g.shape[2]), ntraces(traces.size()),
          nbuckets(g.shape[0] >= 2 ? g.shape[0] - 1 : 1),
          lambda(lam), floor_lam(floor_scale * lam), gap_lam(gap_floor_scale * lam),
          trace_mass(traces.size(), 0.0), trace_box(traces.size()), raw_seen_ptr(raw_seen) {
        check((h == 1 || h == -1) && step > 0.0 && std::isfinite(step), "invalid scale");
        check(gap_floor_scale >= 0.0 && std::isfinite(gap_floor_scale), "invalid gap_floor");
        check(nodes > 0 && nodes <= static_cast<size_t>(std::numeric_limits<Eigen::Index>::max()) - ntraces,
              "grid size overflow");
        check(shape[0] < UINT16_MAX && shape[1] < UINT16_MAX && shape[2] < UINT16_MAX,
              "grid extent exceeds uint16 BoxSpan");
        const size_t nz = shape[0], ny = shape[1], nx = shape[2];
        const double scale = 0.5 / step;

        trace_vptr.assign(ntraces + 1, 0);
        for (size_t tr = 0; tr < ntraces; ++tr) {
            check(traces[tr].size() >= 2, "short trace");
            trace_vptr[tr + 1] = trace_vptr[tr] + traces[tr].size();
        }
        nverts = trace_vptr.back();
        check(nverts <= UINT32_MAX, "nverts exceeds uint32_t");
        v_stencils.resize(nverts);
        v_mass_base.resize(nverts);
        v_target.resize(nverts);
        e_w_base.resize(nverts, 0.0);
        v_trace.resize(nverts);

        #pragma omp parallel
        {
            uint64_t idx[18];
            double wt[18];
            #pragma omp for schedule(dynamic, 64)
            for (size_t tr_id = 0; tr_id < ntraces; ++tr_id) {
                const auto& trace = traces[tr_id];
                const size_t v0 = trace_vptr[tr_id];
                double last = 0.0, turns = 0.0;
                uint16_t tz0 = UINT16_MAX, tz1 = 0;
                uint16_t ty0 = UINT16_MAX, ty1 = 0;
                uint16_t tx0 = UINT16_MAX, tx1 = 0;
                for (size_t i = 0; i < trace.size(); ++i) {
                    const auto p = trace[i];
                    const VertexStencil st = make_vertex_stencil(g, p);
                    const auto c = center(axis, p[2]);
                    const double x = p[0] - c[0], y = p[1] - c[1];
                    check(std::hypot(x, y) > 0.0, "axis vertex");
                    const double ang = std::atan2(y, x) / tau;
                    if (i) {
                        const auto prev = trace[i - 1];
                        for (auto knot : axis)
                            check((knot[2] - p[2]) * (knot[2] - prev[2]) >= 0.0, "split at axis knot");
                        const double d_ang = std::remainder(ang - last, 1.0);
                        check(std::abs(d_ang) <= 0.25, "angular gap");
                        turns += d_ang;
                    }
                    last = ang;
                    const double mass = ((i ? distance_mm(p, trace[i - 1]) : 0.0) +
                                         (i + 1 < trace.size() ? distance_mm(p, trace[i + 1]) : 0.0)) / 2.0;
                    const double rw = mass / (step * step);
                    const double rt = step * h * turns;
                    check(rw > 0.0 && std::isfinite(rw), "invalid vertex mass");
                    const size_t len = eval_basis_18(st, nx, plane, idx, wt);
                    for (size_t k = 0; k < len; ++k) {
                        const size_t col = idx[k];
                        const uint16_t zz = static_cast<uint16_t>(col / plane);
                        const size_t rem = col - size_t(zz) * plane;
                        const uint16_t yy = static_cast<uint16_t>(rem / nx);
                        const uint16_t xx = static_cast<uint16_t>(rem - size_t(yy) * nx);
                        tz0 = std::min(tz0, zz); tz1 = std::max(tz1, zz);
                        ty0 = std::min(ty0, yy); ty1 = std::max(ty1, yy);
                        tx0 = std::min(tx0, xx); tx1 = std::max(tx1, xx);
                    }
                    v_stencils[v0 + i] = st;
                    v_mass_base[v0 + i] = rw;
                    v_target[v0 + i] = rt;
                    v_trace[v0 + i] = static_cast<uint32_t>(tr_id);
                    if (i) {
                        const double ew = (scale * scale) / distance_mm(p, trace[i - 1]);
                        check(std::isfinite(ew), "degenerate edge");
                        e_w_base[v0 + i] = ew;
                    } else {
                        e_w_base[v0 + i] = 0.0;
                    }
                }
                if (tz0 > tz1) { tz0 = tz1 = 0; ty0 = ty1 = 0; tx0 = tx1 = 0; }
                trace_box[tr_id] = {tz0, tz1, ty0, ty1, tx0, tx1};
            }
        }

        // Build Z-plane vertex buckets (grouped by bitpacked z_base).
        z_vptr.assign(nbuckets + 1, 0);
        for (size_t v = 0; v < nverts; ++v) ++z_vptr[st_fz(v_stencils[v]) + 1];
        for (size_t z = 0; z < nbuckets; ++z) z_vptr[z + 1] += z_vptr[z];
        z_vlist.resize(nverts);
        {
            std::vector<size_t> cur = z_vptr;
            for (size_t v = 0; v < nverts; ++v)
                z_vlist[cur[st_fz(v_stencils[v])]++] = static_cast<uint32_t>(v);
        }

        // Precompute rows where (z,y), (z+-1,y), and (z,y+-1) are completely unseen.
        row_uniform_unseen.assign(nz * ny, 0);
        if (gap_lam > 0.0 && raw_seen_ptr && raw_seen_ptr->size() == nodes) {
            const uint8_t* seen = raw_seen_ptr->data();
            std::vector<uint8_t> row_empty(nz * ny, 1);
            #pragma omp parallel for collapse(2) schedule(static)
            for (size_t z = 0; z < nz; ++z) {
                for (size_t y = 0; y < ny; ++y) {
                    const uint8_t* r = seen + z * plane + y * nx;
                    uint8_t empty = 1;
                    for (size_t x = 0; x < nx; ++x) {
                        if (r[x]) { empty = 0; break; }
                    }
                    row_empty[z * ny + y] = empty;
                }
            }
            #pragma omp parallel for collapse(2) schedule(static)
            for (size_t z = 0; z < nz; ++z) {
                for (size_t y = 0; y < ny; ++y) {
                    bool ok = (row_empty[z * ny + y] != 0);
                    if (ok && y > 0) ok = (row_empty[z * ny + (y - 1)] != 0);
                    if (ok && y + 1 < ny) ok = (row_empty[z * ny + (y + 1)] != 0);
                    if (ok && z > 0) ok = (row_empty[(z - 1) * ny + y] != 0);
                    if (ok && z + 1 < nz) ok = (row_empty[(z + 1) * ny + y] != 0);
                    row_uniform_unseen[z * ny + y] = ok ? 1 : 0;
                }
            }
        }
        reset_unit_weights();
    }

    void reset_unit_weights() {
        v_mass = v_mass_base;
        e_w = e_w_base;
        trace_mass.assign(ntraces, 0.0);
        #pragma omp parallel for schedule(static)
        for (size_t g = 0; g < ntraces; ++g) {
            double s = 0.0;
            for (size_t v = trace_vptr[g]; v < trace_vptr[g + 1]; ++v) s += v_mass[v];
            trace_mass[g] = s;
        }
    }

    struct HuberUpdateStats {
        size_t v_down = 0, e_down = 0, e_total = 0;
        double mean_qv = 1.0, mean_qe = 1.0, weight_change = 0.0;
    };

    HuberUpdateStats update_huber_weights(const Dense& w, double delta) {
        check(delta > 0.0 && std::isfinite(delta), "invalid huber delta");
        const size_t nx = shape[2];
        const long double d = delta;
        const double* wp = w.data();
        size_t v_down = 0, e_down = 0, e_total = 0;
        double sum_qv = 0.0, sum_qe = 0.0, max_chg = 0.0;

        #pragma omp parallel reduction(+:v_down,e_down,e_total,sum_qv,sum_qe) reduction(max:max_chg)
        {
            std::vector<long double> dvals;
            uint64_t idx[18];
            double wt[18];
            #pragma omp for schedule(dynamic, 64)
            for (size_t g = 0; g < ntraces; ++g) {
                const size_t v0 = trace_vptr[g], v1 = trace_vptr[g + 1];
                const size_t n = v1 - v0;
                dvals.resize(n);
                long double min_d = 1e300L, max_d = -1e300L;
                for (size_t j = 0; j < n; ++j) {
                    const size_t v = v0 + j;
                    const size_t len = eval_basis_18(v_stencils[v], nx, plane, idx, wt);
                    long double s = 0.0L;
                    for (size_t k = 0; k < len; ++k)
                        s += static_cast<long double>(wt[k]) * static_cast<long double>(wp[idx[k]]);
                    dvals[j] = s - static_cast<long double>(v_target[v]);
                    min_d = std::min(min_d, dvals[j]);
                    max_d = std::max(max_d, dvals[j]);
                }
                long double lo = min_d - d, hi = max_d + d;
                for (int it = 0; it < 64; ++it) {
                    const long double mid = 0.5L * (lo + hi);
                    long double score = 0.0L;
                    for (size_t j = 0; j < n; ++j) {
                        const long double r = dvals[j] - mid;
                        score += static_cast<long double>(v_mass_base[v0 + j]) * std::max(-d, std::min(d, r));
                    }
                    if (score > 0.0L) lo = mid;
                    else hi = mid;
                }
                const long double cval = 0.5L * (lo + hi);
                double tm = 0.0;
                for (size_t j = 0; j < n; ++j) {
                    const size_t v = v0 + j;
                    const long double av = std::abs(dvals[j] - cval);
                    const double qv = (av > d) ? static_cast<double>(d / av) : 1.0;
                    if (av > d) ++v_down;
                    const double old_qv = v_mass[v] / v_mass_base[v];
                    max_chg = std::max(max_chg, std::abs(qv - old_qv));
                    v_mass[v] = v_mass_base[v] * qv;
                    tm += v_mass[v];
                    sum_qv += qv;
                    if (e_w_base[v] > 0.0) {
                        ++e_total;
                        const long double ae = 0.5L * std::abs(dvals[j] - dvals[j - 1]);
                        const double qe = (ae > d) ? static_cast<double>(d / ae) : 1.0;
                        if (ae > d) ++e_down;
                        const double old_qe = e_w[v] / e_w_base[v];
                        max_chg = std::max(max_chg, std::abs(qe - old_qe));
                        e_w[v] = e_w_base[v] * qe;
                        sum_qe += qe;
                    }
                }
                trace_mass[g] = tm;
            }
        }
        HuberUpdateStats st{};
        st.v_down = v_down; st.e_down = e_down; st.e_total = e_total;
        st.mean_qv = nverts ? (sum_qv / double(nverts)) : 1.0;
        st.mean_qe = e_total ? (sum_qe / double(e_total)) : 1.0;
        st.weight_change = max_chg;
        return st;
    }

    long double huber_objective(const Dense& w, double huber_delta) const {
        const size_t nz = shape[0], ny = shape[1], nx = shape[2];
        const long double lam = lambda, fl = floor_lam, gl = gap_lam, d = huber_delta;
        const long double sp_lam = spiral_lam;
        const long double sp_dx = spiral_sp;
        const long double inv_d = (spiral_lam > 0.0) ? (1.0L / static_cast<long double>(spiral_pitch_um)) : 0.0L;
        const long double inv_tau = 1.0L / 6.283185307179586476925286766559L;
        const long double sp_hs = static_cast<long double>(spiral_h_step);
        const long double ox_ld = spiral_ox, oy_ld = spiral_oy, oz_ld = spiral_oz;
        const uint8_t* seen = (gap_lam > 0.0 && raw_seen_ptr) ? raw_seen_ptr->data() : nullptr;
        const double* wp = w.data();

        long double obj_curv = 0.0L, obj_edge = 0.0L;
        #pragma omp parallel for collapse(2) schedule(static) reduction(+:obj_curv,obj_edge)
        for (size_t z = 0; z < nz; ++z) {
            for (size_t y = 0; y < ny; ++y) {
                const size_t row_base = z * plane + y * nx;
                const long double czx = (sp_lam > 0.0L) ? static_cast<long double>(axis_cx[z]) : 0.0L;
                const long double czy = (sp_lam > 0.0L) ? static_cast<long double>(axis_cy[z]) : 0.0L;
                const long double pz_c = oz_ld + static_cast<long double>(z) * sp_dx;
                auto sp_edge_t = [&](size_t y0, size_t x0, int dir) -> long double {
                    const long double px = ox_ld + (static_cast<long double>(x0) + (dir == 0 ? 0.5L : 0.0L)) * sp_dx;
                    const long double py = oy_ld + (static_cast<long double>(y0) + (dir == 1 ? 0.5L : 0.0L)) * sp_dx;
                    const long double rx = px - czx, ry = py - czy;
                    const long double r2 = rx * rx + ry * ry;
                    if (r2 < 40000.0L) return 0.0L;
                    const long double r = std::sqrt(r2);
                    if (spiral_nfield) {
                        const auto nv = spiral_nfield->sample(static_cast<double>(px), static_cast<double>(py),
                                                              static_cast<double>(pz_c));
                        const long double nc = static_cast<long double>(nv[dir]);
                        const long double et = (dir == 0) ? (-ry / r) : (rx / r);
                        return sp_hs * ((sp_dx * inv_d) * nc + (sp_dx * inv_tau / r) * et);
                    }
                    const long double er = (dir == 1) ? (ry / r) : (rx / r);
                    const long double et = (dir == 1) ? (rx / r) : (-ry / r);
                    return sp_hs * ((sp_dx * inv_d) * er + (sp_dx * inv_tau / r) * et);
                };
                for (size_t x = 0; x < nx; ++x) {
                    const size_t i = row_base + x;
                    const long double wi = static_cast<long double>(wp[i]);
                    if (nx >= 3 && x >= 1 && x + 1 < nx) {
                        const long double r = static_cast<long double>(wp[i - 1])
                                            - 2.0L * wi + static_cast<long double>(wp[i + 1]);
                        obj_curv += 0.5L * lam * r * r;
                    }
                    if (ny >= 3 && y >= 1 && y + 1 < ny) {
                        const long double r = static_cast<long double>(wp[i - nx])
                                            - 2.0L * wi + static_cast<long double>(wp[i + nx]);
                        obj_curv += 0.5L * lam * r * r;
                    }
                    if (nz >= 3 && z >= 1 && z + 1 < nz) {
                        const long double r = static_cast<long double>(wp[i - plane])
                                            - 2.0L * wi + static_cast<long double>(wp[i + plane]);
                        obj_curv += 0.5L * lam * r * r;
                    }
                    if (x + 1 < nx) {
                        const long double ew = fl + ((seen && !seen[i] && !seen[i + 1]) ? gl : 0.0L);
                        const long double diff = wi - static_cast<long double>(wp[i + 1]);
                        obj_edge += 0.5L * ew * diff * diff;
                        if (sp_lam > 0.0L) {
                            const long double sd = (static_cast<long double>(wp[i + 1]) - wi) - sp_edge_t(y, x, 0);
                            obj_edge += 0.5L * sp_lam * sd * sd;
                        }
                    }
                    if (y + 1 < ny) {
                        const long double ew = fl + ((seen && !seen[i] && !seen[i + nx]) ? gl : 0.0L);
                        const long double diff = wi - static_cast<long double>(wp[i + nx]);
                        obj_edge += 0.5L * ew * diff * diff;
                        if (sp_lam > 0.0L) {
                            const long double sd = (static_cast<long double>(wp[i + nx]) - wi) - sp_edge_t(y, x, 1);
                            obj_edge += 0.5L * sp_lam * sd * sd;
                        }
                    }
                    if (z + 1 < nz) {
                        const long double ew = fl + ((seen && !seen[i] && !seen[i + plane]) ? gl : 0.0L);
                        const long double diff = wi - static_cast<long double>(wp[i + plane]);
                        obj_edge += 0.5L * ew * diff * diff;
                        if (sp_lam > 0.0L && spiral_nfield) {
                            const long double px = ox_ld + static_cast<long double>(x) * sp_dx;
                            const long double py = oy_ld + static_cast<long double>(y) * sp_dx;
                            const long double r2 = (px - czx) * (px - czx) + (py - czy) * (py - czy);
                            long double gz = 0.0L;
                            if (r2 >= 40000.0L) {
                                const auto nv = spiral_nfield->sample(static_cast<double>(px), static_cast<double>(py),
                                                                      static_cast<double>(pz_c + 0.5L * sp_dx));
                                gz = sp_hs * sp_dx * inv_d * static_cast<long double>(nv[2]);
                            }
                            const long double sd = (static_cast<long double>(wp[i + plane]) - wi) - gz;
                            obj_edge += 0.5L * sp_lam * sd * sd;
                        }
                    }
                }
            }
        }

        auto rho_d = [d](long double r) -> long double {
            const long double ar = std::abs(r);
            if (d > 0.0L && ar > d) return d * ar - 0.5L * d * d;
            return 0.5L * r * r;
        };

        long double obj_data = 0.0L;
        #pragma omp parallel reduction(+:obj_data)
        {
            std::vector<long double> dvals;
            uint64_t idx[18];
            double wt[18];
            #pragma omp for schedule(dynamic, 64)
            for (size_t g = 0; g < ntraces; ++g) {
                const size_t v0 = trace_vptr[g], v1 = trace_vptr[g + 1];
                const size_t n = v1 - v0;
                dvals.resize(n);
                long double min_d = 1e300L, max_d = -1e300L;
                long double num = 0.0L, den = 0.0L;
                for (size_t j = 0; j < n; ++j) {
                    const size_t v = v0 + j;
                    const size_t len = eval_basis_18(v_stencils[v], nx, plane, idx, wt);
                    long double s = 0.0L;
                    for (size_t k = 0; k < len; ++k)
                        s += static_cast<long double>(wt[k]) * static_cast<long double>(wp[idx[k]]);
                    dvals[j] = s - static_cast<long double>(v_target[v]);
                    min_d = std::min(min_d, dvals[j]);
                    max_d = std::max(max_d, dvals[j]);
                    num += static_cast<long double>(v_mass_base[v]) * dvals[j];
                    den += static_cast<long double>(v_mass_base[v]);
                }
                long double cval = 0.0L;
                if (d > 0.0L) {
                    long double lo = min_d - d, hi = max_d + d;
                    for (int it = 0; it < 64; ++it) {
                        const long double mid = 0.5L * (lo + hi);
                        long double score = 0.0L;
                        for (size_t j = 0; j < n; ++j) {
                            const long double r = dvals[j] - mid;
                            score += static_cast<long double>(v_mass_base[v0 + j]) * std::max(-d, std::min(d, r));
                        }
                        if (score > 0.0L) lo = mid;
                        else hi = mid;
                    }
                    cval = 0.5L * (lo + hi);
                } else if (den > 0.0L) {
                    cval = num / den;
                }
                for (size_t j = 0; j < n; ++j) {
                    const size_t v = v0 + j;
                    obj_data += static_cast<long double>(v_mass_base[v]) * rho_d(dvals[j] - cval);
                    if (e_w_base[v] > 0.0) {
                        const long double r_half = 0.5L * (dvals[j] - dvals[j - 1]);
                        obj_data += 4.0L * static_cast<long double>(e_w_base[v]) * rho_d(r_half);
                    }
                }
            }
        }
        return obj_curv + obj_edge + obj_data;
    }

    // Parallel long-double gradient + binary active-set weights with ZERO lower_bound searches.
    HuberUpdateStats prepare_huber_newton(const Dense* w, double delta, Dense& neg_grad) {
        check(delta > 0.0 && std::isfinite(delta), "invalid huber delta");
        const size_t nz = shape[0], ny = shape[1], nx = shape[2];
        const long double lam = lambda, fl = floor_lam, gl = gap_lam, d = delta;
        const uint8_t* seen = (gap_lam > 0.0 && raw_seen_ptr) ? raw_seen_ptr->data() : nullptr;
        const double* wp = w ? w->data() : nullptr;

        neg_grad.resize(static_cast<Eigen::Index>(nodes));
        double* ngp = neg_grad.data();

        std::vector<long double> fv_ld(nverts, 0.0L);
        size_t v_down = 0, e_down = 0, e_total = 0;
        double sum_qv = 0.0, sum_qe = 0.0;

        #pragma omp parallel reduction(+:v_down,e_down,e_total,sum_qv,sum_qe)
        {
            std::vector<long double> dvals;
            uint64_t idx[18];
            double wt[18];
            #pragma omp for schedule(dynamic, 64)
            for (size_t g = 0; g < ntraces; ++g) {
                const size_t v0 = trace_vptr[g], v1 = trace_vptr[g + 1];
                const size_t n = v1 - v0;
                dvals.resize(n);
                long double min_d = 1e300L, max_d = -1e300L;
                for (size_t j = 0; j < n; ++j) {
                    const size_t v = v0 + j;
                    long double s = 0.0L;
                    if (wp) {
                        const size_t len = eval_basis_18(v_stencils[v], nx, plane, idx, wt);
                        for (size_t k = 0; k < len; ++k)
                            s += static_cast<long double>(wt[k]) * static_cast<long double>(wp[idx[k]]);
                    }
                    dvals[j] = s - static_cast<long double>(v_target[v]);
                    min_d = std::min(min_d, dvals[j]);
                    max_d = std::max(max_d, dvals[j]);
                }
                long double lo = min_d - d, hi = max_d + d;
                for (int it = 0; it < 64; ++it) {
                    const long double mid = 0.5L * (lo + hi);
                    long double score = 0.0L;
                    for (size_t j = 0; j < n; ++j) {
                        const long double r = dvals[j] - mid;
                        score += static_cast<long double>(v_mass_base[v0 + j]) * std::max(-d, std::min(d, r));
                    }
                    if (score > 0.0L) lo = mid;
                    else hi = mid;
                }
                const long double cval = 0.5L * (lo + hi);
                double m_in = 0.0;
                for (size_t j = 0; j < n; ++j) {
                    const size_t v = v0 + j;
                    const long double eps = dvals[j] - cval;
                    const long double av = std::abs(eps);
                    const long double psi = std::max(-d, std::min(d, eps));
                    fv_ld[v] = static_cast<long double>(v_mass_base[v]) * psi;
                    if (av > d) {
                        ++v_down;
                        v_mass[v] = 0.0;
                        sum_qv += static_cast<double>(d / av);
                    } else {
                        v_mass[v] = v_mass_base[v];
                        m_in += v_mass[v];
                        sum_qv += 1.0;
                    }
                }
                for (size_t j = 1; j < n; ++j) {
                    const size_t v = v0 + j;
                    if (e_w_base[v] > 0.0) {
                        ++e_total;
                        const long double r_half = 0.5L * (dvals[j] - dvals[j - 1]);
                        const long double ae = std::abs(r_half);
                        const long double psie = std::max(-d, std::min(d, r_half));
                        const long double fe = 2.0L * static_cast<long double>(e_w_base[v]) * psie;
                        fv_ld[v] += fe;
                        fv_ld[v - 1] -= fe;
                        if (ae > d) {
                            ++e_down;
                            e_w[v] = 0.0;
                            sum_qe += static_cast<double>(d / ae);
                        } else {
                            e_w[v] = e_w_base[v];
                            sum_qe += 1.0;
                        }
                    } else {
                        e_w[v] = 0.0;
                    }
                }
                if (n > 0) e_w[v0] = 0.0;
                trace_mass[g] = m_in;
            }
        }

        // Plane-parallel long-double accumulation of regularizer + trace gradients.
        #pragma omp parallel
        {
            std::vector<long double> g_plane(plane, 0.0L);
            uint64_t idx[18];
            double wt[18];
            #pragma omp for schedule(static)
            for (size_t z = 0; z < nz; ++z) {
                std::fill(g_plane.begin(), g_plane.end(), 0.0L);
                const size_t p_lo = z * plane;
                const size_t p_hi = p_lo + plane;
                if (wp) {
                    for (size_t y0 = 0; y0 < ny; ++y0) {
                        const size_t row_off = y0 * nx;
                        const size_t row_base = p_lo + row_off;
                        for (size_t x0 = 0; x0 < nx; ++x0) {
                            const size_t i = row_base + x0;
                            if (!i) continue;
                            long double v = axis_1d_ld(wp + row_base, x0, nx, 1, lam, fl);
                            v += axis_1d_ld(wp + p_lo + x0, y0, ny, nx, lam, fl);
                            v += axis_1d_ld(wp + row_off + x0, z, nz, plane, lam, fl);
                            if (seen && !seen[i]) {
                                const long double wi = static_cast<long double>(wp[i]);
                                if (x0 > 0 && !seen[i - 1]) v += gl * (wi - static_cast<long double>(wp[i - 1]));
                                if (x0 + 1 < nx && !seen[i + 1]) v += gl * (wi - static_cast<long double>(wp[i + 1]));
                                if (y0 > 0 && !seen[i - nx]) v += gl * (wi - static_cast<long double>(wp[i - nx]));
                                if (y0 + 1 < ny && !seen[i + nx]) v += gl * (wi - static_cast<long double>(wp[i + nx]));
                                if (z > 0 && !seen[i - plane]) v += gl * (wi - static_cast<long double>(wp[i - plane]));
                                if (z + 1 < nz && !seen[i + plane]) v += gl * (wi - static_cast<long double>(wp[i + plane]));
                            }
                            g_plane[row_off + x0] = v;
                        }
                    }
                }
                if (spiral_lam > 0.0) {
                    const long double sp_lam = spiral_lam;
                    const long double sp_dx = spiral_sp;
                    const long double inv_d = 1.0L / static_cast<long double>(spiral_pitch_um);
                    const long double inv_tau = 1.0L / 6.283185307179586476925286766559L;
                    const long double sp_hs = static_cast<long double>(spiral_h_step);
                    const long double ox_ld = spiral_ox, oy_ld = spiral_oy, oz_ld = spiral_oz;
                    const long double czx = axis_cx[z], czy = axis_cy[z];
                    const long double pz_c = oz_ld + static_cast<long double>(z) * sp_dx;
                    auto edge_t = [&](size_t y0, size_t x0, int dir) -> long double {
                        const long double px = ox_ld + (static_cast<long double>(x0) + (dir == 0 ? 0.5L : 0.0L)) * sp_dx;
                        const long double py = oy_ld + (static_cast<long double>(y0) + (dir == 1 ? 0.5L : 0.0L)) * sp_dx;
                        const long double rx = px - czx, ry = py - czy;
                        const long double r2 = rx * rx + ry * ry;
                        if (r2 < 40000.0L) return 0.0L;
                        const long double r = std::sqrt(r2);
                        if (spiral_nfield) {
                            const auto nv = spiral_nfield->sample(static_cast<double>(px), static_cast<double>(py),
                                                                  static_cast<double>(pz_c));
                            const long double nc = static_cast<long double>(nv[dir]);
                            const long double et = (dir == 0) ? (-ry / r) : (rx / r);
                            return sp_hs * ((sp_dx * inv_d) * nc + (sp_dx * inv_tau / r) * et);
                        }
                        const long double er = (dir == 1) ? (ry / r) : (rx / r);
                        const long double et = (dir == 1) ? (rx / r) : (-ry / r);
                        return sp_hs * ((sp_dx * inv_d) * er + (sp_dx * inv_tau / r) * et);
                    };
                    for (size_t y0 = 0; y0 < ny; ++y0) {
                        const size_t ro = y0 * nx;
                        for (size_t x0 = 0; x0 < nx; ++x0) {
                            const size_t i = p_lo + ro + x0;
                            if (!i) continue;
                            const long double wi = wp ? static_cast<long double>(wp[i]) : 0.0L;
                            long double v = 0.0L;
                            if (x0 > 0) {
                                const long double wj = wp ? static_cast<long double>(wp[i - 1]) : 0.0L;
                                v += sp_lam * ((wi - wj) - edge_t(y0, x0 - 1, 0));
                            }
                            if (x0 + 1 < nx) {
                                const long double wj = wp ? static_cast<long double>(wp[i + 1]) : 0.0L;
                                v += sp_lam * ((wi - wj) + edge_t(y0, x0, 0));
                            }
                            if (y0 > 0) {
                                const long double wj = wp ? static_cast<long double>(wp[i - nx]) : 0.0L;
                                v += sp_lam * ((wi - wj) - edge_t(y0 - 1, x0, 1));
                            }
                            if (y0 + 1 < ny) {
                                const long double wj = wp ? static_cast<long double>(wp[i + nx]) : 0.0L;
                                v += sp_lam * ((wi - wj) + edge_t(y0, x0, 1));
                            }
                            if (spiral_nfield) {
                                const long double px = ox_ld + static_cast<long double>(x0) * sp_dx;
                                const long double py = oy_ld + static_cast<long double>(y0) * sp_dx;
                                if (z > 0) {
                                    const long double wj = wp ? static_cast<long double>(wp[i - plane]) : 0.0L;
                                    const long double r2 = (px - axis_cx[z - 1]) * (px - axis_cx[z - 1]) + (py - axis_cy[z - 1]) * (py - axis_cy[z - 1]);
                                    if (r2 >= 40000.0L) {
                                        const auto nv = spiral_nfield->sample(static_cast<double>(px), static_cast<double>(py),
                                                                              static_cast<double>(pz_c - 0.5L * sp_dx));
                                        v += sp_lam * ((wi - wj) - sp_hs * sp_dx * inv_d * static_cast<long double>(nv[2]));
                                    } else {
                                        v += sp_lam * (wi - wj);
                                    }
                                }
                                if (z + 1 < nz) {
                                    const long double wj = wp ? static_cast<long double>(wp[i + plane]) : 0.0L;
                                    const long double r2 = (px - czx) * (px - czx) + (py - czy) * (py - czy);
                                    if (r2 >= 40000.0L) {
                                        const auto nv = spiral_nfield->sample(static_cast<double>(px), static_cast<double>(py),
                                                                              static_cast<double>(pz_c + 0.5L * sp_dx));
                                        v += sp_lam * ((wi - wj) + sp_hs * sp_dx * inv_d * static_cast<long double>(nv[2]));
                                    } else {
                                        v += sp_lam * (wi - wj);
                                    }
                                }
                            }
                            g_plane[ro + x0] += v;
                        }
                    }
                }
                auto add_bucket = [&](size_t zb) {
                    for (size_t bi = z_vptr[zb]; bi < z_vptr[zb + 1]; ++bi) {
                        const uint32_t v = z_vlist[bi];
                        const long double fv = fv_ld[v];
                        if (fv == 0.0L) continue;
                        const size_t len = eval_basis_18(v_stencils[v], nx, plane, idx, wt);
                        for (size_t k = 0; k < len; ++k) {
                            const uint64_t col = idx[k];
                            if (col >= p_lo && col < p_hi && col != 0)
                                g_plane[col - p_lo] += static_cast<long double>(wt[k]) * fv;
                        }
                    }
                };
                if (z < nbuckets) add_bucket(z);
                if (z > 0 && z - 1 < nbuckets) add_bucket(z - 1);
                for (size_t r = 0; r < plane; ++r)
                    ngp[p_lo + r] = static_cast<double>(-g_plane[r]);
            }
        }
        ngp[0] = 0.0;

        HuberUpdateStats st{};
        st.v_down = v_down; st.e_down = e_down; st.e_total = e_total;
        st.mean_qv = nverts ? (sum_qv / double(nverts)) : 1.0;
        st.mean_qe = e_total ? (sum_qe / double(e_total)) : 1.0;
        return st;
    }

    Dense build_rhs() const {
        const size_t nz = shape[0], nx = shape[2];
        Dense b(static_cast<Eigen::Index>(nodes));
        double* bp = b.data();
        par_zero(bp, nodes);
        std::vector<double> f(nverts, 0.0);

        #pragma omp parallel for schedule(dynamic, 64)
        for (size_t g = 0; g < ntraces; ++g) {
            const size_t v0 = trace_vptr[g], v1 = trace_vptr[g + 1];
            double num = 0.0;
            for (size_t v = v0; v < v1; ++v) num += v_mass[v] * v_target[v];
            const double ubar = (trace_mass[g] > 0.0) ? (num / trace_mass[g]) : 0.0;
            for (size_t v = v0; v < v1; ++v) f[v] = v_mass[v] * (v_target[v] - ubar);
            for (size_t v = v0 + 1; v < v1; ++v) {
                if (e_w[v] > 0.0) {
                    const double flux = e_w[v] * (v_target[v] - v_target[v - 1]);
                    f[v] += flux;
                    f[v - 1] -= flux;
                }
            }
        }

        #pragma omp parallel
        {
            uint64_t idx[18];
            double wt[18];
            #pragma omp for schedule(static)
            for (size_t z = 0; z < nz; ++z) {
                const size_t p_lo = z * plane;
                const size_t p_hi = p_lo + plane;
                auto add_bucket = [&](size_t zb) {
                    for (size_t bi = z_vptr[zb]; bi < z_vptr[zb + 1]; ++bi) {
                        const uint32_t v = z_vlist[bi];
                        const double fv = f[v];
                        if (fv == 0.0) continue;
                        const size_t len = eval_basis_18(v_stencils[v], nx, plane, idx, wt);
                        for (size_t k = 0; k < len; ++k) {
                            const uint64_t col = idx[k];
                            if (col >= p_lo && col < p_hi && col != 0) bp[col] += wt[k] * fv;
                        }
                    }
                };
                if (z < nbuckets) add_bucket(z);
                if (z > 0 && z - 1 < nbuckets) add_bucket(z - 1);
                if (spiral_lam > 0.0) add_spiral_rhs_plane(z, bp + p_lo, -1.0);
            }
        }
        bp[0] = 0.0;
        return b;
    }

    Dense recover_full_solution(const Dense& w) const {
        const size_t nx = shape[2];
        Dense full = Dense::Zero(static_cast<Eigen::Index>(nodes + ntraces));
        full.head(static_cast<Eigen::Index>(nodes)) = w;
        full[0] = 0.0;
        const double* wp = w.data();
        #pragma omp parallel
        {
            uint64_t idx[18];
            double wt[18];
            #pragma omp for schedule(dynamic, 64)
            for (size_t g = 0; g < ntraces; ++g) {
                double acc = 0.0;
                for (size_t v = trace_vptr[g]; v < trace_vptr[g + 1]; ++v) {
                    const size_t len = eval_basis_18(v_stencils[v], nx, plane, idx, wt);
                    double s = -v_target[v];
                    for (size_t k = 0; k < len; ++k) s += wt[k] * wp[idx[k]];
                    acc += v_mass[v] * s;
                }
                if (trace_mass[g] > 0.0) full[static_cast<Eigen::Index>(nodes + g)] = acc / trace_mass[g];
            }
        }
        return full;
    }

    // Regularizer cross-operator touching only the seen <-> unseen boundary:
    //   src_is_seen == false: dst[i] = (R_{SU} src)[i] on seen && i != 0
    //   src_is_seen == true:  dst[i] = (R_{US} src)[i] on !seen && i != 0
    // Exact transpose pair: R_{US} == R_{SU}^T (gap_lam never crosses seen/unseen).
    void apply_reg_cross(const Dense& src, Dense& dst, bool src_is_seen) const {
        const size_t nz = shape[0], ny = shape[1], nx = shape[2];
        const double lam = lambda, fl = floor_lam;
        const uint8_t* seen = raw_seen_ptr->data();
        const double* sp = src.data();
        double* dp = dst.data();

        auto axis_cross = [lam, fl, seen, src_is_seen](const double* sp_all, size_t i,
                                                       size_t k, size_t W, size_t S) -> double {
            auto sv = [&](size_t j) -> double {
                return (bool(seen[j]) == src_is_seen) ? sp_all[j] : 0.0;
            };
            double acc = 0.0;
            // src is zero on dst nodes, so xk = 0.
            if (W >= 3) {
                if (k >= 2) acc += lam * (sv(i - 2 * S) - 2.0 * sv(i - S));
                if (k >= 1 && k + 1 < W) acc -= 2.0 * lam * (sv(i - S) + sv(i + S));
                if (k + 2 < W) acc += lam * (-2.0 * sv(i + S) + sv(i + 2 * S));
            }
            if (k > 0) acc -= fl * sv(i - S);
            if (k + 1 < W) acc -= fl * sv(i + S);
            return acc;
        };

        const bool want_seen = !src_is_seen;
        #pragma omp parallel for collapse(2) schedule(static)
        for (size_t z = 0; z < nz; ++z) {
            for (size_t y = 0; y < ny; ++y) {
                const size_t row_base = z * plane + y * nx;
                for (size_t x = 0; x < nx; ++x) {
                    const size_t i = row_base + x;
                    if (!i || bool(seen[i]) != want_seen) {
                        dp[i] = 0.0;
                        continue;
                    }
                    // Fast skip for deep unseen nodes far from any seen node.
                    double v = axis_cross(sp, i, x, nx, 1)
                             + axis_cross(sp, i, y, ny, nx)
                             + axis_cross(sp, i, z, nz, plane);
                    dp[i] = v;
                }
            }
        }
        dp[0] = 0.0;
    }

    // Fast matvec: branchless SIMD 15-point interior regularizer + direct separable
    // gather (no std::round / no idx[18]) + plane-specific direct 9-pt scatter (zero atomics).
    // Supports double or float input/output while accumulating forces and plane scatter in double.
    template <typename Scalar>
    void matvec_impl(const Scalar* xp, Scalar* yp, std::vector<double>& f_buf) const {
        const size_t nz = shape[0], ny = shape[1], nx = shape[2];
        const double lam = lambda, fl = floor_lam, gl = gap_lam;
        const uint8_t* seen = (gl > 0.0 && raw_seen_ptr) ? raw_seen_ptr->data() : nullptr;

        // Pass 1: per-trace direct separable gather, mean elimination, and edge flux.
        f_buf.resize(nverts);
        #pragma omp parallel
        {
            std::vector<double> s_loc;
            #pragma omp for schedule(dynamic, 64)
            for (size_t g = 0; g < ntraces; ++g) {
                const size_t v0 = trace_vptr[g], v1 = trace_vptr[g + 1];
                const size_t n = v1 - v0;
                s_loc.resize(n);
                double num = 0.0;
                for (size_t j = 0; j < n; ++j) {
                    const size_t v = v0 + j;
                    const VertexStencil& st = v_stencils[v];
                    const double tx = st.tx, ty = st.ty, tz = st.tz;
                    const double wx0 = 0.5 * (0.5 - tx) * (0.5 - tx);
                    const double wx1 = 0.75 - tx * tx;
                    const double wx2 = 0.5 * (0.5 + tx) * (0.5 + tx);
                    const double wy0 = 0.5 * (0.5 - ty) * (0.5 - ty);
                    const double wy1 = 0.75 - ty * ty;
                    const double wy2 = 0.5 * (0.5 + ty) * (0.5 + ty);
                    const Scalar* p0 = xp + st_base(st, nx, plane);
                    const Scalar* p1 = p0 + plane;
                    const double s0 = wy0 * (wx0 * double(p0[0]) + wx1 * double(p0[1]) + wx2 * double(p0[2]))
                                    + wy1 * (wx0 * double(p0[nx]) + wx1 * double(p0[nx + 1]) + wx2 * double(p0[nx + 2]))
                                    + wy2 * (wx0 * double(p0[2 * nx]) + wx1 * double(p0[2 * nx + 1]) + wx2 * double(p0[2 * nx + 2]));
                    const double s1 = wy0 * (wx0 * double(p1[0]) + wx1 * double(p1[1]) + wx2 * double(p1[2]))
                                    + wy1 * (wx0 * double(p1[nx]) + wx1 * double(p1[nx + 1]) + wx2 * double(p1[nx + 2]))
                                    + wy2 * (wx0 * double(p1[2 * nx]) + wx1 * double(p1[2 * nx + 1]) + wx2 * double(p1[2 * nx + 2]));
                    const double s = (1.0 - tz) * s0 + tz * s1;
                    s_loc[j] = s;
                    num += v_mass[v] * s;
                }
                const double mu = (trace_mass[g] > 0.0) ? (num / trace_mass[g]) : 0.0;
                for (size_t j = 0; j < n; ++j)
                    f_buf[v0 + j] = v_mass[v0 + j] * (s_loc[j] - mu);
                for (size_t j = 1; j < n; ++j) {
                    const size_t v = v0 + j;
                    if (e_w[v] > 0.0) {
                        const double flux = e_w[v] * (s_loc[j] - s_loc[j - 1]);
                        f_buf[v] += flux;
                        f_buf[v - 1] -= flux;
                    }
                }
            }
        }

        auto axis_1d_b = [lam, fl](const Scalar* base, size_t k, size_t W, size_t S) {
            double acc = 0.0;
            const double xk = double(base[k * S]);
            if (W >= 3) {
                if (k >= 2) acc += lam * (double(base[(k - 2) * S]) - 2.0 * double(base[(k - 1) * S]) + xk);
                if (k >= 1 && k + 1 < W) acc -= 2.0 * lam * (double(base[(k - 1) * S]) - 2.0 * xk + double(base[(k + 1) * S]));
                if (k + 2 < W) acc += lam * (xk - 2.0 * double(base[(k + 1) * S]) + double(base[(k + 2) * S]));
            }
            if (k > 0) acc += fl * (xk - double(base[(k - 1) * S]));
            if (k + 1 < W) acc += fl * (xk - double(base[(k + 1) * S]));
            return acc;
        };

        const double c_base = 18.0 * lam + 6.0 * fl;
        const double n1_base = -4.0 * lam - fl;
        const double c_unseen = 18.0 * lam + 6.0 * (fl + gl);
        const double n1_unseen = -4.0 * lam - (fl + gl);
        const bool fast_interior = (nz >= 5 && ny >= 5 && nx >= 5);

        // Pass 2: plane-parallel regularizer + direct 9-pt plane-specific scatter.
        #pragma omp parallel
        {
            std::vector<double> y_plane_buf;
            if constexpr (!std::is_same_v<Scalar, double>) y_plane_buf.resize(plane);
            #pragma omp for schedule(static)
            for (size_t z = 0; z < nz; ++z) {
                const bool z_int = fast_interior && (z >= 2 && z + 2 < nz);
                const size_t p_lo = z * plane;
                double* yplane = nullptr;
                if constexpr (std::is_same_v<Scalar, double>) {
                    yplane = yp + p_lo;
                } else {
                    yplane = y_plane_buf.data();
                }
                for (size_t y0 = 0; y0 < ny; ++y0) {
                    const size_t row_off = y0 * nx;
                    const size_t row_base = p_lo + row_off;
                    const bool unif = (gl > 0.0 && row_uniform_unseen[z * ny + y0] != 0);
                    const bool interior_row = z_int && (y0 >= 2 && y0 + 2 < ny);
                    if (interior_row) {
                        const double c0 = unif ? c_unseen : c_base;
                        const double c1 = unif ? n1_unseen : n1_base;
                        for (size_t x0 = 2; x0 + 2 < nx; ++x0) {
                            const size_t i = row_base + x0;
                            yplane[row_off + x0] = c0 * double(xp[i])
                                + c1 * (double(xp[i - 1]) + double(xp[i + 1]) + double(xp[i - nx]) + double(xp[i + nx]) + double(xp[i - plane]) + double(xp[i + plane]))
                                + lam * (double(xp[i - 2]) + double(xp[i + 2]) + double(xp[i - 2 * nx]) + double(xp[i + 2 * nx]) + double(xp[i - 2 * plane]) + double(xp[i + 2 * plane]));
                        }
                        if (seen && !unif) {
                            for (size_t x0 = 2; x0 + 2 < nx; ++x0) {
                                const size_t i = row_base + x0;
                                if (!seen[i]) {
                                    const double xi = double(xp[i]);
                                    double v = 0.0;
                                    if (!seen[i - 1]) v += gl * (xi - double(xp[i - 1]));
                                    if (!seen[i + 1]) v += gl * (xi - double(xp[i + 1]));
                                    if (!seen[i - nx]) v += gl * (xi - double(xp[i - nx]));
                                    if (!seen[i + nx]) v += gl * (xi - double(xp[i + nx]));
                                    if (!seen[i - plane]) v += gl * (xi - double(xp[i - plane]));
                                    if (!seen[i + plane]) v += gl * (xi - double(xp[i + plane]));
                                    yplane[row_off + x0] += v;
                                }
                            }
                        }
                        for (size_t x0 : {size_t(0), size_t(1), nx - 2, nx - 1}) {
                            const size_t i = row_base + x0;
                            double v = axis_1d_b(xp + row_base, x0, nx, 1)
                                     + axis_1d_b(xp + p_lo + x0, y0, ny, nx)
                                     + axis_1d_b(xp + y0 * nx + x0, z, nz, plane);
                            if (seen && !seen[i]) {
                                const double xi = double(xp[i]);
                                if (x0 > 0 && !seen[i - 1]) v += gl * (xi - double(xp[i - 1]));
                                if (x0 + 1 < nx && !seen[i + 1]) v += gl * (xi - double(xp[i + 1]));
                                if (!seen[i - nx]) v += gl * (xi - double(xp[i - nx]));
                                if (!seen[i + nx]) v += gl * (xi - double(xp[i + nx]));
                                if (!seen[i - plane]) v += gl * (xi - double(xp[i - plane]));
                                if (!seen[i + plane]) v += gl * (xi - double(xp[i + plane]));
                            }
                            yplane[row_off + x0] = v;
                        }
                    } else {
                        for (size_t x0 = 0; x0 < nx; ++x0) {
                            const size_t i = row_base + x0;
                            if (!i) { yplane[0] = 0.0; continue; }
                            double v = axis_1d_b(xp + row_base, x0, nx, 1)
                                     + axis_1d_b(xp + p_lo + x0, y0, ny, nx)
                                     + axis_1d_b(xp + y0 * nx + x0, z, nz, plane);
                            if (unif) {
                                const double xi = double(xp[i]);
                                if (x0 > 0) v += gl * (xi - double(xp[i - 1]));
                                if (x0 + 1 < nx) v += gl * (xi - double(xp[i + 1]));
                                if (y0 > 0) v += gl * (xi - double(xp[i - nx]));
                                if (y0 + 1 < ny) v += gl * (xi - double(xp[i + nx]));
                                if (z > 0) v += gl * (xi - double(xp[i - plane]));
                                if (z + 1 < nz) v += gl * (xi - double(xp[i + plane]));
                            } else if (seen && !seen[i]) {
                                const double xi = double(xp[i]);
                                if (x0 > 0 && !seen[i - 1]) v += gl * (xi - double(xp[i - 1]));
                                if (x0 + 1 < nx && !seen[i + 1]) v += gl * (xi - double(xp[i + 1]));
                                if (y0 > 0 && !seen[i - nx]) v += gl * (xi - double(xp[i - nx]));
                                if (y0 + 1 < ny && !seen[i + nx]) v += gl * (xi - double(xp[i + nx]));
                                if (z > 0 && !seen[i - plane]) v += gl * (xi - double(xp[i - plane]));
                                if (z + 1 < nz && !seen[i + plane]) v += gl * (xi - double(xp[i + plane]));
                            }
                            yplane[row_off + x0] = v;
                        }
                    }
                }

                // Scatter vertex forces belonging directly to plane z (9 contiguous entries).
                if (spiral_lam > 0.0) add_spiral_matvec_plane<Scalar>(xp, z, yplane);
                auto scatter_bucket = [&](size_t zb, bool plane_sel) {
                    const size_t z_off = plane_sel ? plane : 0;
                    for (size_t bi = z_vptr[zb]; bi < z_vptr[zb + 1]; ++bi) {
                        const uint32_t v = z_vlist[bi];
                        const double fv = f_buf[v];
                        if (fv == 0.0) continue;
                        const VertexStencil& st = v_stencils[v];
                        const double fzw = plane_sel ? (st.tz * fv) : ((1.0 - st.tz) * fv);
                        if (fzw == 0.0) continue;
                        const double tx = st.tx, ty = st.ty;
                        const double wx0 = 0.5 * (0.5 - tx) * (0.5 - tx);
                        const double wx1 = 0.75 - tx * tx;
                        const double wx2 = 0.5 * (0.5 + tx) * (0.5 + tx);
                        const double wy0 = (0.5 * (0.5 - ty) * (0.5 - ty)) * fzw;
                        const double wy1 = (0.75 - ty * ty) * fzw;
                        const double wy2 = (0.5 * (0.5 + ty) * (0.5 + ty)) * fzw;
                        double* dst = yplane + (st_base(st, nx, plane) + z_off - p_lo);
                        dst[0] += wx0 * wy0; dst[1] += wx1 * wy0; dst[2] += wx2 * wy0;
                        dst[nx] += wx0 * wy1; dst[nx + 1] += wx1 * wy1; dst[nx + 2] += wx2 * wy1;
                        dst[2 * nx] += wx0 * wy2; dst[2 * nx + 1] += wx1 * wy2; dst[2 * nx + 2] += wx2 * wy2;
                    }
                };
                if (z < nbuckets) scatter_bucket(z, false);
                if (z > 0 && z - 1 < nbuckets) scatter_bucket(z - 1, true);
                if constexpr (std::is_same_v<Scalar, double>) {
                    if (z == 0) yplane[0] = 0.0;
                } else {
                    if (z == 0) yplane[0] = 0.0;
                    for (size_t r = 0; r < plane; ++r) yp[p_lo + r] = static_cast<float>(yplane[r]);
                }
            }
        }
        yp[0] = Scalar(0);
    }

    void matvec(const Dense& x, Dense& y, std::vector<double>& f_buf) const {
        y.resize(static_cast<Eigen::Index>(nodes));
        matvec_impl(x.data(), y.data(), f_buf);
    }

    void matvec_f32(const float* xp, float* yp, std::vector<double>& f_buf) const {
        matvec_impl(xp, yp, f_buf);
    }

    // Streaming FP64 L2 residual r = b - A x written directly to FP32 (zero double[N] buffer).
    // Returns exact FP64 ||b - A x||_2. When x_opt == nullptr, computes b directly.
    double residual_l2_to_f32(const Dense* x_opt, float* r_f, double inv_scale,
                              std::vector<double>& f_buf) const {
        const size_t nz = shape[0], ny = shape[1], nx = shape[2];
        const double* xp = x_opt ? x_opt->data() : nullptr;
        const double lam = lambda, fl = floor_lam, gl = gap_lam;
        const uint8_t* seen = (gl > 0.0 && raw_seen_ptr) ? raw_seen_ptr->data() : nullptr;

        f_buf.resize(nverts);
        #pragma omp parallel
        {
            std::vector<double> d_loc;
            #pragma omp for schedule(dynamic, 64)
            for (size_t g = 0; g < ntraces; ++g) {
                const size_t v0 = trace_vptr[g], v1 = trace_vptr[g + 1];
                const size_t n = v1 - v0;
                d_loc.resize(n);
                double num = 0.0;
                for (size_t j = 0; j < n; ++j) {
                    const size_t v = v0 + j;
                    double s = 0.0;
                    if (xp) {
                        const VertexStencil& st = v_stencils[v];
                        const double tx = st.tx, ty = st.ty, tz = st.tz;
                        const double wx0 = 0.5 * (0.5 - tx) * (0.5 - tx);
                        const double wx1 = 0.75 - tx * tx;
                        const double wx2 = 0.5 * (0.5 + tx) * (0.5 + tx);
                        const double wy0 = 0.5 * (0.5 - ty) * (0.5 - ty);
                        const double wy1 = 0.75 - ty * ty;
                        const double wy2 = 0.5 * (0.5 + ty) * (0.5 + ty);
                        const double* p0 = xp + st_base(st, nx, plane);
                        const double* p1 = p0 + plane;
                        const double s0 = wy0 * (wx0 * p0[0] + wx1 * p0[1] + wx2 * p0[2])
                                        + wy1 * (wx0 * p0[nx] + wx1 * p0[nx + 1] + wx2 * p0[nx + 2])
                                        + wy2 * (wx0 * p0[2 * nx] + wx1 * p0[2 * nx + 1] + wx2 * p0[2 * nx + 2]);
                        const double s1 = wy0 * (wx0 * p1[0] + wx1 * p1[1] + wx2 * p1[2])
                                        + wy1 * (wx0 * p1[nx] + wx1 * p1[nx + 1] + wx2 * p1[nx + 2])
                                        + wy2 * (wx0 * p1[2 * nx] + wx1 * p1[2 * nx + 1] + wx2 * p1[2 * nx + 2]);
                        s = (1.0 - tz) * s0 + tz * s1;
                    }
                    const double dv = s - v_target[v];
                    d_loc[j] = dv;
                    num += v_mass[v] * dv;
                }
                const double mu = (trace_mass[g] > 0.0) ? (num / trace_mass[g]) : 0.0;
                for (size_t j = 0; j < n; ++j)
                    f_buf[v0 + j] = v_mass[v0 + j] * (d_loc[j] - mu);
                for (size_t j = 1; j < n; ++j) {
                    const size_t v = v0 + j;
                    if (e_w[v] > 0.0) {
                        const double flux = e_w[v] * (d_loc[j] - d_loc[j - 1]);
                        f_buf[v] += flux;
                        f_buf[v - 1] -= flux;
                    }
                }
            }
        }

        auto axis_1d_b = [lam, fl](const double* base, size_t k, size_t W, size_t S) {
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
        const double c_base = 18.0 * lam + 6.0 * fl;
        const double n1_base = -4.0 * lam - fl;
        const double c_unseen = 18.0 * lam + 6.0 * (fl + gl);
        const double n1_unseen = -4.0 * lam - (fl + gl);
        const bool fast_interior = (nz >= 5 && ny >= 5 && nx >= 5);

        double s2 = 0.0;
        #pragma omp parallel reduction(+:s2)
        {
            std::vector<double> y_plane(plane, 0.0);
            #pragma omp for schedule(static)
            for (size_t z = 0; z < nz; ++z) {
                const size_t p_lo = z * plane;
                if (!xp) {
                    std::fill(y_plane.begin(), y_plane.end(), 0.0);
                } else {
                    const bool z_int = fast_interior && (z >= 2 && z + 2 < nz);
                    for (size_t y0 = 0; y0 < ny; ++y0) {
                        const size_t row_off = y0 * nx;
                        const size_t row_base = p_lo + row_off;
                        const bool unif = (gl > 0.0 && row_uniform_unseen[z * ny + y0] != 0);
                        const bool interior_row = z_int && (y0 >= 2 && y0 + 2 < ny);
                        if (interior_row) {
                            const double c0 = unif ? c_unseen : c_base;
                            const double c1 = unif ? n1_unseen : n1_base;
                            for (size_t x0 = 2; x0 + 2 < nx; ++x0) {
                                const size_t i = row_base + x0;
                                y_plane[row_off + x0] = c0 * xp[i]
                                    + c1 * (xp[i - 1] + xp[i + 1] + xp[i - nx] + xp[i + nx] + xp[i - plane] + xp[i + plane])
                                    + lam * (xp[i - 2] + xp[i + 2] + xp[i - 2 * nx] + xp[i + 2 * nx] + xp[i - 2 * plane] + xp[i + 2 * plane]);
                            }
                            if (seen && !unif) {
                                for (size_t x0 = 2; x0 + 2 < nx; ++x0) {
                                    const size_t i = row_base + x0;
                                    if (!seen[i]) {
                                        const double xi = xp[i];
                                        double v = 0.0;
                                        if (!seen[i - 1]) v += gl * (xi - xp[i - 1]);
                                        if (!seen[i + 1]) v += gl * (xi - xp[i + 1]);
                                        if (!seen[i - nx]) v += gl * (xi - xp[i - nx]);
                                        if (!seen[i + nx]) v += gl * (xi - xp[i + nx]);
                                        if (!seen[i - plane]) v += gl * (xi - xp[i - plane]);
                                        if (!seen[i + plane]) v += gl * (xi - xp[i + plane]);
                                        y_plane[row_off + x0] += v;
                                    }
                                }
                            }
                            for (size_t x0 : {size_t(0), size_t(1), nx - 2, nx - 1}) {
                                const size_t i = row_base + x0;
                                double v = axis_1d_b(xp + row_base, x0, nx, 1)
                                         + axis_1d_b(xp + p_lo + x0, y0, ny, nx)
                                         + axis_1d_b(xp + y0 * nx + x0, z, nz, plane);
                                if (seen && !seen[i]) {
                                    const double xi = xp[i];
                                    if (x0 > 0 && !seen[i - 1]) v += gl * (xi - xp[i - 1]);
                                    if (x0 + 1 < nx && !seen[i + 1]) v += gl * (xi - xp[i + 1]);
                                    if (!seen[i - nx]) v += gl * (xi - xp[i - nx]);
                                    if (!seen[i + nx]) v += gl * (xi - xp[i + nx]);
                                    if (!seen[i - plane]) v += gl * (xi - xp[i - plane]);
                                    if (!seen[i + plane]) v += gl * (xi - xp[i + plane]);
                                }
                                y_plane[row_off + x0] = v;
                            }
                        } else {
                            for (size_t x0 = 0; x0 < nx; ++x0) {
                                const size_t i = row_base + x0;
                                if (!i) { y_plane[0] = 0.0; continue; }
                                double v = axis_1d_b(xp + row_base, x0, nx, 1)
                                         + axis_1d_b(xp + p_lo + x0, y0, ny, nx)
                                         + axis_1d_b(xp + y0 * nx + x0, z, nz, plane);
                                if (unif) {
                                    const double xi = xp[i];
                                    if (x0 > 0) v += gl * (xi - xp[i - 1]);
                                    if (x0 + 1 < nx) v += gl * (xi - xp[i + 1]);
                                    if (y0 > 0) v += gl * (xi - xp[i - nx]);
                                    if (y0 + 1 < ny) v += gl * (xi - xp[i + nx]);
                                    if (z > 0) v += gl * (xi - xp[i - plane]);
                                    if (z + 1 < nz) v += gl * (xi - xp[i + plane]);
                                } else if (seen && !seen[i]) {
                                    const double xi = xp[i];
                                    if (x0 > 0 && !seen[i - 1]) v += gl * (xi - xp[i - 1]);
                                    if (x0 + 1 < nx && !seen[i + 1]) v += gl * (xi - xp[i + 1]);
                                    if (y0 > 0 && !seen[i - nx]) v += gl * (xi - xp[i - nx]);
                                    if (y0 + 1 < ny && !seen[i + nx]) v += gl * (xi - xp[i + nx]);
                                    if (z > 0 && !seen[i - plane]) v += gl * (xi - xp[i - plane]);
                                    if (z + 1 < nz && !seen[i + plane]) v += gl * (xi - xp[i + plane]);
                                }
                                y_plane[row_off + x0] = v;
                            }
                        }
                    }
                }
                if (spiral_lam > 0.0) {
                    if (xp) add_spiral_matvec_plane<double>(xp, z, y_plane.data());
                    add_spiral_rhs_plane(z, y_plane.data(), +1.0);
                }
                auto scatter_bucket = [&](size_t zb, bool plane_sel) {
                    const size_t z_off = plane_sel ? plane : 0;
                    for (size_t bi = z_vptr[zb]; bi < z_vptr[zb + 1]; ++bi) {
                        const uint32_t v = z_vlist[bi];
                        const double fv = f_buf[v];
                        if (fv == 0.0) continue;
                        const VertexStencil& st = v_stencils[v];
                        const double fzw = plane_sel ? (st.tz * fv) : ((1.0 - st.tz) * fv);
                        if (fzw == 0.0) continue;
                        const double tx = st.tx, ty = st.ty;
                        const double wx0 = 0.5 * (0.5 - tx) * (0.5 - tx);
                        const double wx1 = 0.75 - tx * tx;
                        const double wx2 = 0.5 * (0.5 + tx) * (0.5 + tx);
                        const double wy0 = (0.5 * (0.5 - ty) * (0.5 - ty)) * fzw;
                        const double wy1 = (0.75 - ty * ty) * fzw;
                        const double wy2 = (0.5 * (0.5 + ty) * (0.5 + ty)) * fzw;
                        double* dst = y_plane.data() + (st_base(st, nx, plane) + z_off - p_lo);
                        dst[0] += wx0 * wy0; dst[1] += wx1 * wy0; dst[2] += wx2 * wy0;
                        dst[nx] += wx0 * wy1; dst[nx + 1] += wx1 * wy1; dst[nx + 2] += wx2 * wy1;
                        dst[2 * nx] += wx0 * wy2; dst[2 * nx + 1] += wx1 * wy2; dst[2 * nx + 2] += wx2 * wy2;
                    }
                };
                if (z < nbuckets) scatter_bucket(z, false);
                if (z > 0 && z - 1 < nbuckets) scatter_bucket(z - 1, true);
                const size_t r0 = (z == 0) ? 1 : 0;
                if (z == 0) r_f[0] = 0.0f;
                for (size_t r = r0; r < plane; ++r) {
                    const double res = -y_plane[r];
                    s2 += res * res;
                    r_f[p_lo + r] = static_cast<float>(res * inv_scale);
                }
            }
        }
        return std::sqrt(s2);
    }

    // Streaming FP64 residual r = rhs - A x written directly to FP32 (used by Huber Newton steps).
    double residual_rhs_to_f32(const Dense& rhs, const Dense* x_opt, float* r_f, double inv_scale,
                               std::vector<double>& f_buf) const {
        const double* rhsp = rhs.data();
        if (!x_opt) {
            double s2 = 0.0;
            #pragma omp parallel for schedule(static) reduction(+:s2)
            for (size_t i = 0; i < nodes; ++i) {
                const double res = i ? rhsp[i] : 0.0;
                s2 += res * res;
                r_f[i] = static_cast<float>(res * inv_scale);
            }
            r_f[0] = 0.0f;
            return std::sqrt(s2);
        }
        const size_t nz = shape[0], ny = shape[1], nx = shape[2];
        const double* xp = x_opt->data();
        const double lam = lambda, fl = floor_lam, gl = gap_lam;
        const uint8_t* seen = (gl > 0.0 && raw_seen_ptr) ? raw_seen_ptr->data() : nullptr;

        f_buf.resize(nverts);
        #pragma omp parallel
        {
            std::vector<double> s_loc;
            #pragma omp for schedule(dynamic, 64)
            for (size_t g = 0; g < ntraces; ++g) {
                const size_t v0 = trace_vptr[g], v1 = trace_vptr[g + 1];
                const size_t n = v1 - v0;
                s_loc.resize(n);
                double num = 0.0;
                for (size_t j = 0; j < n; ++j) {
                    const size_t v = v0 + j;
                    const VertexStencil& st = v_stencils[v];
                    const double tx = st.tx, ty = st.ty, tz = st.tz;
                    const double wx0 = 0.5 * (0.5 - tx) * (0.5 - tx);
                    const double wx1 = 0.75 - tx * tx;
                    const double wx2 = 0.5 * (0.5 + tx) * (0.5 + tx);
                    const double wy0 = 0.5 * (0.5 - ty) * (0.5 - ty);
                    const double wy1 = 0.75 - ty * ty;
                    const double wy2 = 0.5 * (0.5 + ty) * (0.5 + ty);
                    const double* p0 = xp + st_base(st, nx, plane);
                    const double* p1 = p0 + plane;
                    const double s0 = wy0 * (wx0 * p0[0] + wx1 * p0[1] + wx2 * p0[2])
                                    + wy1 * (wx0 * p0[nx] + wx1 * p0[nx + 1] + wx2 * p0[nx + 2])
                                    + wy2 * (wx0 * p0[2 * nx] + wx1 * p0[2 * nx + 1] + wx2 * p0[2 * nx + 2]);
                    const double s1 = wy0 * (wx0 * p1[0] + wx1 * p1[1] + wx2 * p1[2])
                                    + wy1 * (wx0 * p1[nx] + wx1 * p1[nx + 1] + wx2 * p1[nx + 2])
                                    + wy2 * (wx0 * p1[2 * nx] + wx1 * p1[2 * nx + 1] + wx2 * p1[2 * nx + 2]);
                    const double s = (1.0 - tz) * s0 + tz * s1;
                    s_loc[j] = s;
                    num += v_mass[v] * s;
                }
                const double mu = (trace_mass[g] > 0.0) ? (num / trace_mass[g]) : 0.0;
                for (size_t j = 0; j < n; ++j)
                    f_buf[v0 + j] = v_mass[v0 + j] * (s_loc[j] - mu);
                for (size_t j = 1; j < n; ++j) {
                    const size_t v = v0 + j;
                    if (e_w[v] > 0.0) {
                        const double flux = e_w[v] * (s_loc[j] - s_loc[j - 1]);
                        f_buf[v] += flux;
                        f_buf[v - 1] -= flux;
                    }
                }
            }
        }

        auto axis_1d_b = [lam, fl](const double* base, size_t k, size_t W, size_t S) {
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
        const double c_base = 18.0 * lam + 6.0 * fl;
        const double n1_base = -4.0 * lam - fl;
        const double c_unseen = 18.0 * lam + 6.0 * (fl + gl);
        const double n1_unseen = -4.0 * lam - (fl + gl);
        const bool fast_interior = (nz >= 5 && ny >= 5 && nx >= 5);

        double s2 = 0.0;
        #pragma omp parallel reduction(+:s2)
        {
            std::vector<double> y_plane(plane, 0.0);
            #pragma omp for schedule(static)
            for (size_t z = 0; z < nz; ++z) {
                const bool z_int = fast_interior && (z >= 2 && z + 2 < nz);
                const size_t p_lo = z * plane;
                for (size_t y0 = 0; y0 < ny; ++y0) {
                    const size_t row_off = y0 * nx;
                    const size_t row_base = p_lo + row_off;
                    const bool unif = (gl > 0.0 && row_uniform_unseen[z * ny + y0] != 0);
                    const bool interior_row = z_int && (y0 >= 2 && y0 + 2 < ny);
                    if (interior_row) {
                        const double c0 = unif ? c_unseen : c_base;
                        const double c1 = unif ? n1_unseen : n1_base;
                        for (size_t x0 = 2; x0 + 2 < nx; ++x0) {
                            const size_t i = row_base + x0;
                            y_plane[row_off + x0] = c0 * xp[i]
                                + c1 * (xp[i - 1] + xp[i + 1] + xp[i - nx] + xp[i + nx] + xp[i - plane] + xp[i + plane])
                                + lam * (xp[i - 2] + xp[i + 2] + xp[i - 2 * nx] + xp[i + 2 * nx] + xp[i - 2 * plane] + xp[i + 2 * plane]);
                        }
                        if (seen && !unif) {
                            for (size_t x0 = 2; x0 + 2 < nx; ++x0) {
                                const size_t i = row_base + x0;
                                if (!seen[i]) {
                                    const double xi = xp[i];
                                    double v = 0.0;
                                    if (!seen[i - 1]) v += gl * (xi - xp[i - 1]);
                                    if (!seen[i + 1]) v += gl * (xi - xp[i + 1]);
                                    if (!seen[i - nx]) v += gl * (xi - xp[i - nx]);
                                    if (!seen[i + nx]) v += gl * (xi - xp[i + nx]);
                                    if (!seen[i - plane]) v += gl * (xi - xp[i - plane]);
                                    if (!seen[i + plane]) v += gl * (xi - xp[i + plane]);
                                    y_plane[row_off + x0] += v;
                                }
                            }
                        }
                        for (size_t x0 : {size_t(0), size_t(1), nx - 2, nx - 1}) {
                            const size_t i = row_base + x0;
                            double v = axis_1d_b(xp + row_base, x0, nx, 1)
                                     + axis_1d_b(xp + p_lo + x0, y0, ny, nx)
                                     + axis_1d_b(xp + y0 * nx + x0, z, nz, plane);
                            if (seen && !seen[i]) {
                                const double xi = xp[i];
                                if (x0 > 0 && !seen[i - 1]) v += gl * (xi - xp[i - 1]);
                                if (x0 + 1 < nx && !seen[i + 1]) v += gl * (xi - xp[i + 1]);
                                if (!seen[i - nx]) v += gl * (xi - xp[i - nx]);
                                if (!seen[i + nx]) v += gl * (xi - xp[i + nx]);
                                if (!seen[i - plane]) v += gl * (xi - xp[i - plane]);
                                if (!seen[i + plane]) v += gl * (xi - xp[i + plane]);
                            }
                            y_plane[row_off + x0] = v;
                        }
                    } else {
                        for (size_t x0 = 0; x0 < nx; ++x0) {
                            const size_t i = row_base + x0;
                            if (!i) { y_plane[0] = 0.0; continue; }
                            double v = axis_1d_b(xp + row_base, x0, nx, 1)
                                     + axis_1d_b(xp + p_lo + x0, y0, ny, nx)
                                     + axis_1d_b(xp + y0 * nx + x0, z, nz, plane);
                            if (unif) {
                                const double xi = xp[i];
                                if (x0 > 0) v += gl * (xi - xp[i - 1]);
                                if (x0 + 1 < nx) v += gl * (xi - xp[i + 1]);
                                if (y0 > 0) v += gl * (xi - xp[i - nx]);
                                if (y0 + 1 < ny) v += gl * (xi - xp[i + nx]);
                                if (z > 0) v += gl * (xi - xp[i - plane]);
                                if (z + 1 < nz) v += gl * (xi - xp[i + plane]);
                            } else if (seen && !seen[i]) {
                                const double xi = xp[i];
                                if (x0 > 0 && !seen[i - 1]) v += gl * (xi - xp[i - 1]);
                                if (x0 + 1 < nx && !seen[i + 1]) v += gl * (xi - xp[i + 1]);
                                if (y0 > 0 && !seen[i - nx]) v += gl * (xi - xp[i - nx]);
                                if (y0 + 1 < ny && !seen[i + nx]) v += gl * (xi - xp[i + nx]);
                                if (z > 0 && !seen[i - plane]) v += gl * (xi - xp[i - plane]);
                                if (z + 1 < nz && !seen[i + plane]) v += gl * (xi - xp[i + plane]);
                            }
                            y_plane[row_off + x0] = v;
                        }
                    }
                }
                if (spiral_lam > 0.0) add_spiral_matvec_plane<double>(xp, z, y_plane.data());
                auto scatter_bucket = [&](size_t zb, bool plane_sel) {
                    const size_t z_off = plane_sel ? plane : 0;
                    for (size_t bi = z_vptr[zb]; bi < z_vptr[zb + 1]; ++bi) {
                        const uint32_t v = z_vlist[bi];
                        const double fv = f_buf[v];
                        if (fv == 0.0) continue;
                        const VertexStencil& st = v_stencils[v];
                        const double fzw = plane_sel ? (st.tz * fv) : ((1.0 - st.tz) * fv);
                        if (fzw == 0.0) continue;
                        const double tx = st.tx, ty = st.ty;
                        const double wx0 = 0.5 * (0.5 - tx) * (0.5 - tx);
                        const double wx1 = 0.75 - tx * tx;
                        const double wx2 = 0.5 * (0.5 + tx) * (0.5 + tx);
                        const double wy0 = (0.5 * (0.5 - ty) * (0.5 - ty)) * fzw;
                        const double wy1 = (0.75 - ty * ty) * fzw;
                        const double wy2 = (0.5 * (0.5 + ty) * (0.5 + ty)) * fzw;
                        double* dst = y_plane.data() + (st_base(st, nx, plane) + z_off - p_lo);
                        dst[0] += wx0 * wy0; dst[1] += wx1 * wy0; dst[2] += wx2 * wy0;
                        dst[nx] += wx0 * wy1; dst[nx + 1] += wx1 * wy1; dst[nx + 2] += wx2 * wy1;
                        dst[2 * nx] += wx0 * wy2; dst[2 * nx + 1] += wx1 * wy2; dst[2 * nx + 2] += wx2 * wy2;
                    }
                };
                if (z < nbuckets) scatter_bucket(z, false);
                if (z > 0 && z - 1 < nbuckets) scatter_bucket(z - 1, true);
                const size_t r0 = (z == 0) ? 1 : 0;
                if (z == 0) r_f[0] = 0.0f;
                for (size_t r = r0; r < plane; ++r) {
                    const double res = rhsp[p_lo + r] - y_plane[r];
                    s2 += res * res;
                    r_f[p_lo + r] = static_cast<float>(res * inv_scale);
                }
            }
        }
        return std::sqrt(s2);
    }

    // Fast regularizer-only diagonal for uncovered (guaranteed unseen) nodes.
    std::vector<float> unseen_inv_diag32(const std::vector<uint8_t>& covered) const {
        const size_t nz = shape[0], ny = shape[1], nx = shape[2];
        const uint8_t* seen = (gap_lam > 0.0 && raw_seen_ptr) ? raw_seen_ptr->data() : nullptr;
        std::vector<float> inv_d(nodes, 0.0f);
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
        #pragma omp parallel for collapse(2) schedule(static)
        for (size_t z = 0; z < nz; ++z) {
            for (size_t y = 0; y < ny; ++y) {
                const double dz = diag_1d(z, nz);
                const double dzy = dz + diag_1d(y, ny);
                const size_t row_base = z * plane + y * nx;
                for (size_t x = 0; x < nx; ++x) {
                    const size_t i = row_base + x;
                    if (!i || covered[i]) continue;
                    double v = dzy + diag_1d(x, nx);
                    if (seen && !seen[i]) {
                        if (x > 0 && !seen[i - 1]) v += gap_lam;
                        if (x + 1 < nx && !seen[i + 1]) v += gap_lam;
                        if (y > 0 && !seen[i - nx]) v += gap_lam;
                        if (y + 1 < ny && !seen[i + nx]) v += gap_lam;
                        if (z > 0 && !seen[i - plane]) v += gap_lam;
                        if (z + 1 < nz && !seen[i + plane]) v += gap_lam;
                    }
                    inv_d[i] = static_cast<float>(1.0 / v);
                }
            }
        }
        return inv_d;
    }

    // Exact full Schur diagonal (used by synthetic self-controls).
    Dense full_diagonal() const {
        const size_t nz = shape[0], ny = shape[1], nx = shape[2];
        const uint8_t* seen = (gap_lam > 0.0 && raw_seen_ptr) ? raw_seen_ptr->data() : nullptr;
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
                    if (!i) { d[0] = 1.0; continue; }
                    double v = dzy + diag_1d(x, nx);
                    if (seen && !seen[i]) {
                        if (x > 0 && !seen[i - 1]) v += gap_lam;
                        if (x + 1 < nx && !seen[i + 1]) v += gap_lam;
                        if (y > 0 && !seen[i - nx]) v += gap_lam;
                        if (y + 1 < ny && !seen[i + nx]) v += gap_lam;
                        if (z > 0 && !seen[i - plane]) v += gap_lam;
                        if (z + 1 < nz && !seen[i + plane]) v += gap_lam;
                    }
                    d[static_cast<Eigen::Index>(i)] = v;
                }
            }
        }
        std::vector<std::pair<uint64_t, double>> acc, edge_tmp;
        uint64_t idx[18], pidx[18];
        double wt[18], pwt[18];
        size_t plen = 0;
        edge_tmp.reserve(40);
        for (size_t g = 0; g < ntraces; ++g) {
            const size_t v0 = trace_vptr[g], v1 = trace_vptr[g + 1];
            acc.clear();
            plen = 0;
            for (size_t v = v0; v < v1; ++v) {
                const size_t len = eval_basis_18(v_stencils[v], nx, plane, idx, wt);
                const double mw = v_mass[v];
                for (size_t k = 0; k < len; ++k) {
                    const uint64_t col = idx[k];
                    if (col) {
                        d[static_cast<Eigen::Index>(col)] += mw * wt[k] * wt[k];
                        acc.emplace_back(col, mw * wt[k]);
                    }
                }
                if (e_w[v] > 0.0) {
                    edge_tmp.clear();
                    for (size_t k = 0; k < plen; ++k)
                        if (pidx[k]) edge_tmp.emplace_back(pidx[k], -pwt[k]);
                    for (size_t k = 0; k < len; ++k)
                        if (idx[k]) edge_tmp.emplace_back(idx[k], wt[k]);
                    std::sort(edge_tmp.begin(), edge_tmp.end(), [](auto a, auto b) { return a.first < b.first; });
                    for (size_t i = 0; i < edge_tmp.size();) {
                        size_t e = i + 1;
                        double s = edge_tmp[i].second;
                        while (e < edge_tmp.size() && edge_tmp[e].first == edge_tmp[i].first) s += edge_tmp[e++].second;
                        d[edge_tmp[i].first] += e_w[v] * s * s;
                        i = e;
                    }
                }
                plen = len;
                std::copy(idx, idx + len, pidx);
                std::copy(wt, wt + len, pwt);
            }
            if (trace_mass[g] > 0.0 && !acc.empty()) {
                std::sort(acc.begin(), acc.end(), [](auto a, auto b) { return a.first < b.first; });
                const double inv_m = 1.0 / trace_mass[g];
                for (size_t i = 0; i < acc.size();) {
                    size_t e = i + 1;
                    double s = acc[i].second;
                    while (e < acc.size() && acc[e].first == acc[i].first) s += acc[e++].second;
                    d[acc[i].first] -= (s * s) * inv_m;
                    i = e;
                }
            }
        }
        d[0] = 1.0;
        for (size_t i = 1; i < nodes; ++i)
            check(d[static_cast<Eigen::Index>(i)] > 0.0, "nonpositive Schur diagonal");
        return d;
    }
};

void diff_sorted_terms(const std::vector<std::pair<int, double>>& cur,
                       const std::vector<std::pair<int, double>>& prev,
                       std::vector<std::pair<int, double>>& out) {
    out.clear();
    size_t i = 0, j = 0;
    while (i < cur.size() && j < prev.size()) {
        if (cur[i].first < prev[j].first) out.push_back(cur[i++]);
        else if (prev[j].first < cur[i].first) { out.emplace_back(prev[j].first, -prev[j].second); ++j; }
        else {
            const double s = cur[i].second - prev[j].second;
            if (s != 0.0) out.emplace_back(cur[i].first, s);
            ++i; ++j;
        }
    }
    while (i < cur.size()) out.push_back(cur[i++]);
    while (j < prev.size()) { out.emplace_back(prev[j].first, -prev[j].second); ++j; }
}

// ============================================================================
// Pillar D: Separable 3-pass CoarseSolver supporting p1 and b2 bases.
// ============================================================================
struct CoarseSolver {
    struct Interp1D {
        size_t c[3] = {0, 0, 0};
        double w[3] = {0.0, 0.0, 0.0};
        uint8_t len = 0;
    };
    ShapeZYX fine_shape{}, coarse_shape{};
    size_t n_coarse = 0, n_free = 0, n_total = 0;
    std::vector<Interp1D> iz, iy, ix;
    std::vector<std::vector<size_t>> z_src;
    std::vector<std::vector<double>> z_wt;
    std::unique_ptr<Cholmod> llt;
    mutable std::vector<double> buf_x, buf_xy;

    static std::vector<size_t> build_axis(size_t n, size_t factor) {
        std::vector<size_t> ax;
        for (size_t k = 0; k < n; k += factor) ax.push_back(k);
        if (ax.back() != n - 1) ax.push_back(n - 1);
        return ax;
    }

    static std::vector<Interp1D> build_interp_p1_coords(const std::vector<size_t>& fine_coords,
                                                        const std::vector<size_t>& coarse_coords) {
        check(!fine_coords.empty() && !coarse_coords.empty(), "empty coordinate axis");
        const size_t n = fine_coords.size();
        std::vector<Interp1D> out(n);
        if (coarse_coords.size() == 1) {
            for (size_t i = 0; i < n; ++i) { out[i].c[0] = 0; out[i].w[0] = 1.0; out[i].len = 1; }
            return out;
        }
        size_t seg = 0;
        for (size_t i = 0; i < n; ++i) {
            const size_t f = fine_coords[i];
            while (seg + 2 < coarse_coords.size() && coarse_coords[seg + 1] < f) ++seg;
            const size_t c0 = coarse_coords[seg], c1 = coarse_coords[seg + 1];
            check(f >= c0 && f <= c1 && c1 > c0, "non-nested coarse coordinates");
            const double t = double(f - c0) / double(c1 - c0);
            uint8_t l = 0;
            if (1.0 - t != 0.0) { out[i].c[l] = seg; out[i].w[l] = 1.0 - t; ++l; }
            if (t != 0.0) { out[i].c[l] = seg + 1; out[i].w[l] = t; ++l; }
            out[i].len = l;
        }
        return out;
    }

    static std::vector<Interp1D> build_interp_p1(size_t n, const std::vector<size_t>& ax) {
        std::vector<size_t> fine(n);
        std::iota(fine.begin(), fine.end(), 0);
        return build_interp_p1_coords(fine, ax);
    }

    static std::vector<Interp1D> build_interp_b2(size_t n, size_t factor, size_t& nc_out) {
        const size_t nc = (n <= 2) ? n : std::max<size_t>(2, (n - 1 + factor - 1) / factor + 1);
        nc_out = nc;
        std::vector<Interp1D> out(n);
        if (nc == n) {
            for (size_t i = 0; i < n; ++i) { out[i].c[0] = i; out[i].w[0] = 1.0; out[i].len = 1; }
            return out;
        }
        const double h = double(n - 1) / double(nc - 1);
        for (size_t i = 0; i < n; ++i) {
            if (i == 0) { out[i].c[0] = 0; out[i].w[0] = 1.0; out[i].len = 1; continue; }
            if (i + 1 == n) { out[i].c[0] = nc - 1; out[i].w[0] = 1.0; out[i].len = 1; continue; }
            const double u = double(i) / h;
            const long kc = std::clamp<long>(std::llround(u), 0, static_cast<long>(nc - 1));
            const double t = u - double(kc);
            const double ws[3] = {
                0.5 * (0.5 - t) * (0.5 - t),
                0.75 - t * t,
                0.5 * (0.5 + t) * (0.5 + t)
            };
            double sum = 0.0;
            uint8_t l = 0;
            for (int d = -1; d <= 1; ++d) {
                const long k = kc + d;
                if (k >= 0 && k < static_cast<long>(nc) && ws[d + 1] > 0.0) {
                    out[i].c[l] = static_cast<size_t>(k);
                    out[i].w[l] = ws[d + 1];
                    sum += ws[d + 1];
                    ++l;
                }
            }
            for (uint8_t m = 0; m < l; ++m) out[i].w[m] /= sum;
            out[i].len = l;
        }
        return out;
    }

    CoarseSolver(const FastOperator& op, const ShapeZYX& cshape,
                 const std::vector<Interp1D>& iz_in, const std::vector<Interp1D>& iy_in,
                 const std::vector<Interp1D>& ix_in, double coarse_fl_in)
        : fine_shape(op.shape), coarse_shape(cshape), iz(iz_in), iy(iy_in), ix(ix_in) {
        build_from_interp(op, coarse_fl_in);
    }

    CoarseSolver(const FastOperator& op, size_t factor_xy, size_t factor_z, const std::string& basis_kind = "p1")
        : fine_shape(op.shape) {
        const size_t nz = fine_shape[0], ny = fine_shape[1], nx = fine_shape[2];
        size_t nzc = 0, nyc = 0, nxc = 0;
        if (basis_kind == "b2") {
            iz = build_interp_b2(nz, factor_z, nzc);
            iy = build_interp_b2(ny, factor_xy, nyc);
            ix = build_interp_b2(nx, factor_xy, nxc);
        } else {
            check(basis_kind == "p1", "unknown coarse-basis");
            const auto az = build_axis(nz, factor_z);
            const auto ay = build_axis(ny, factor_xy);
            const auto ax = build_axis(nx, factor_xy);
            nzc = az.size(); nyc = ay.size(); nxc = ax.size();
            iz = build_interp_p1(nz, az);
            iy = build_interp_p1(ny, ay);
            ix = build_interp_p1(nx, ax);
        }
        coarse_shape = {nzc, nyc, nxc};
        build_from_interp(op, op.floor_lam + 0.5 * op.gap_lam);
    }

    void build_from_interp(const FastOperator& op, double coarse_fl) {
        const size_t nz = fine_shape[0], ny = fine_shape[1], nx = fine_shape[2];
        const size_t nzc = coarse_shape[0], nyc = coarse_shape[1], nxc = coarse_shape[2];
        n_coarse = nzc * nyc * nxc;
        check(n_coarse >= 2, "degenerate coarse grid");
        n_free = n_coarse - 1;
        z_src.assign(nzc, {});
        z_wt.assign(nzc, {});
        for (size_t z = 0; z < nz; ++z) {
            const auto& pz = iz[z];
            for (uint8_t m = 0; m < pz.len; ++m) {
                z_src[pz.c[m]].push_back(z);
                z_wt[pz.c[m]].push_back(pz.w[m]);
            }
        }
        buf_x.assign(nz * ny * nxc, 0.0);
        buf_xy.assign(nz * nyc * nxc, 0.0);

        auto build_1d = [&](size_t n, size_t nc, const std::vector<Interp1D>& ip) {
            Mat P = Mat::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(nc));
            for (size_t i = 0; i < n; ++i)
                for (uint8_t m = 0; m < ip[i].len; ++m)
                    P(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(ip[i].c[m])) += ip[i].w[m];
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
                L(ik, ik) += coarse_fl;
                L(ik + 1, ik + 1) += coarse_fl;
                L(ik, ik + 1) -= coarse_fl;
                L(ik + 1, ik) -= coarse_fl;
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

        const auto adj_z = build_1d(nz, nzc, iz);
        const auto adj_y = build_1d(ny, nyc, iy);
        const auto adj_x = build_1d(nx, nxc, ix);

        n_total = n_free + op.ntraces;
        constexpr size_t flush_limit = 4000000;
        Matrix A(static_cast<Eigen::Index>(n_total), static_cast<Eigen::Index>(n_total));
        {
            std::vector<Triplet> trips;
            trips.reserve(flush_limit + 4096);
            auto flush_trips = [&] {
                if (trips.empty()) return;
                Matrix part(static_cast<Eigen::Index>(n_total), static_cast<Eigen::Index>(n_total));
                part.setFromTriplets(trips.begin(), trips.end());
                A += part;
                trips.clear();
            };
            for (size_t z1 = 0; z1 < nzc; ++z1)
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
            for (size_t g = 0; g < op.ntraces; ++g)
                trips.emplace_back(static_cast<int>(n_free + g), static_cast<int>(n_free + g),
                                   op.trace_mass[g] > 0.0 ? op.trace_mass[g] : 1.0);
            flush_trips();
        }

        // Parallel trace restriction merging into A under critical section (avoids nthreads copies of A).
        const size_t plane = op.plane;
        #pragma omp parallel
        {
            std::vector<Triplet> tloc;
            const size_t loc_flush = 1000000;
            tloc.reserve(loc_flush + 4096);
            auto flush_loc = [&] {
                if (tloc.empty()) return;
                Matrix tmp(static_cast<Eigen::Index>(n_total), static_cast<Eigen::Index>(n_total));
                tmp.setFromTriplets(tloc.begin(), tloc.end());
                #pragma omp critical(coarse_merge)
                {
                    A += tmp;
                }
                tloc.clear();
            };

            std::vector<std::pair<int, double>> cur_c, prev_c, diff_c;
            cur_c.reserve(96); prev_c.reserve(96); diff_c.reserve(96);
            uint64_t idx[18];
            double wt[18];

            auto restrict_stencil = [&](const VertexStencil& st) {
                cur_c.clear();
                const size_t len = eval_basis_18(st, nx, plane, idx, wt);
                for (size_t t = 0; t < len; ++t) {
                    const size_t f = idx[t];
                    const size_t fz = f / plane;
                    const size_t rem = f - fz * plane;
                    const size_t fy = rem / nx;
                    const size_t fx = rem - fy * nx;
                    const auto& pz = iz[fz];
                    const auto& py = iy[fy];
                    const auto& px = ix[fx];
                    for (uint8_t dz = 0; dz < pz.len; ++dz) {
                        const double vz = wt[t] * pz.w[dz];
                        const size_t cz_off = pz.c[dz] * nyc;
                        for (uint8_t dy = 0; dy < py.len; ++dy) {
                            const double vzy = vz * py.w[dy];
                            const size_t czy_off = (cz_off + py.c[dy]) * nxc;
                            for (uint8_t dx = 0; dx < px.len; ++dx) {
                                const size_t c = czy_off + px.c[dx];
                                if (c) cur_c.emplace_back(static_cast<int>(c - 1), vzy * px.w[dx]);
                            }
                        }
                    }
                }
                std::sort(cur_c.begin(), cur_c.end(), [](auto a, auto b) { return a.first < b.first; });
                size_t keep = 0;
                for (size_t i = 0; i < cur_c.size();) {
                    size_t e = i + 1;
                    double s = cur_c[i].second;
                    while (e < cur_c.size() && cur_c[e].first == cur_c[i].first) s += cur_c[e++].second;
                    if (s != 0.0) cur_c[keep++] = {cur_c[i].first, s};
                    i = e;
                }
                cur_c.resize(keep);
            };

            #pragma omp for schedule(dynamic, 32)
            for (size_t g = 0; g < op.ntraces; ++g) {
                const int aux = static_cast<int>(n_free + g);
                prev_c.clear();
                for (size_t v = op.trace_vptr[g]; v < op.trace_vptr[g + 1]; ++v) {
                    restrict_stencil(op.v_stencils[v]);
                    if (!cur_c.empty()) {
                        const double mw = op.v_mass[v];
                        for (size_t i = 0; i < cur_c.size(); ++i) {
                            tloc.emplace_back(aux, cur_c[i].first, -mw * cur_c[i].second);
                            for (size_t j = 0; j <= i; ++j)
                                tloc.emplace_back(cur_c[i].first, cur_c[j].first, mw * cur_c[i].second * cur_c[j].second);
                        }
                    }
                    if (op.e_w[v] > 0.0) {
                        diff_sorted_terms(cur_c, prev_c, diff_c);
                        const double ew = op.e_w[v];
                        for (size_t i = 0; i < diff_c.size(); ++i)
                            for (size_t j = 0; j <= i; ++j)
                                tloc.emplace_back(diff_c[i].first, diff_c[j].first, ew * diff_c[i].second * diff_c[j].second);
                    }
                    prev_c.swap(cur_c);
                    if (tloc.size() >= loc_flush) {
                        compact_triplets(tloc);
                        if (tloc.size() >= loc_flush / 2) flush_loc();
                    }
                }
            }
            compact_triplets(tloc);
            flush_loc();
        }
        A.makeCompressed();

        llt = std::make_unique<Cholmod>();
        llt->compute(A);
        check(llt->info() == Eigen::Success, "coarse cholmod factor failed");
        A.resize(0, 0);
        A.data().squeeze();
        trim_heap();
    }

    // Separable 3-pass restriction X -> Y -> Z with zero per-iteration allocation.
    Dense restrict_vec(const Dense& r) const {
        const size_t nz = fine_shape[0], ny = fine_shape[1], nx = fine_shape[2];
        const size_t nzc = coarse_shape[0], nyc = coarse_shape[1], nxc = coarse_shape[2];
        const size_t plane = ny * nx;
        const double* rp = r.data();
        double* bx = buf_x.data();
        double* bxy = buf_xy.data();

        // Pass X: (nz, ny, nx) -> (nz, ny, nxc)
        #pragma omp parallel for collapse(2) schedule(static)
        for (size_t z = 0; z < nz; ++z) {
            for (size_t y = 0; y < ny; ++y) {
                const double* src = rp + z * plane + y * nx;
                double* dst = bx + (z * ny + y) * nxc;
                std::fill_n(dst, nxc, 0.0);
                const size_t x0 = (z == 0 && y == 0) ? 1 : 0;
                for (size_t x = x0; x < nx; ++x) {
                    const double v = src[x];
                    if (v == 0.0) continue;
                    const auto& px = ix[x];
                    for (uint8_t m = 0; m < px.len; ++m) dst[px.c[m]] += v * px.w[m];
                }
            }
        }
        // Pass Y: (nz, ny, nxc) -> (nz, nyc, nxc)
        #pragma omp parallel for schedule(static)
        for (size_t z = 0; z < nz; ++z) {
            double* dst_z = bxy + z * nyc * nxc;
            std::fill_n(dst_z, nyc * nxc, 0.0);
            const double* src_z = bx + z * ny * nxc;
            for (size_t y = 0; y < ny; ++y) {
                const double* sr = src_z + y * nxc;
                const auto& py = iy[y];
                for (uint8_t m = 0; m < py.len; ++m) {
                    double* dr = dst_z + py.c[m] * nxc;
                    const double wy = py.w[m];
                    for (size_t xc = 0; xc < nxc; ++xc) dr[xc] += sr[xc] * wy;
                }
            }
        }
        // Pass Z: (nz, nyc, nxc) -> (nzc, nyc, nxc)
        Dense rc = Dense::Zero(static_cast<Eigen::Index>(n_total));
        double* rcp = rc.data();
        #pragma omp parallel for collapse(2) schedule(static)
        for (size_t zc = 0; zc < nzc; ++zc) {
            for (size_t yc = 0; yc < nyc; ++yc) {
                const size_t base_c = (zc * nyc + yc) * nxc;
                for (size_t s = 0; s < z_src[zc].size(); ++s) {
                    const double* sr = bxy + (z_src[zc][s] * nyc + yc) * nxc;
                    const double wz = z_wt[zc][s];
                    for (size_t xc = 0; xc < nxc; ++xc) {
                        const size_t c = base_c + xc;
                        if (c) rcp[c - 1] += sr[xc] * wz;
                    }
                }
            }
        }
        return rc;
    }

    // Separable 3-pass prolongation Z -> Y -> X with zero per-iteration allocation.
    void prolong_add(const Dense& uc, Dense& out) const {
        const size_t nz = fine_shape[0], ny = fine_shape[1], nx = fine_shape[2];
        const size_t nyc = coarse_shape[1], nxc = coarse_shape[2];
        const size_t plane = ny * nx;
        const double* ucp = uc.data();
        double* bxy = buf_xy.data();
        double* bx = buf_x.data();
        double* op = out.data();

        // Pass Z: (nzc, nyc, nxc) -> (nz, nyc, nxc)
        #pragma omp parallel for collapse(2) schedule(static)
        for (size_t z = 0; z < nz; ++z) {
            for (size_t yc = 0; yc < nyc; ++yc) {
                double* dr = bxy + (z * nyc + yc) * nxc;
                const auto& pz = iz[z];
                for (size_t xc = 0; xc < nxc; ++xc) {
                    double s = 0.0;
                    for (uint8_t m = 0; m < pz.len; ++m) {
                        const size_t c = (pz.c[m] * nyc + yc) * nxc + xc;
                        if (c) s += pz.w[m] * ucp[c - 1];
                    }
                    dr[xc] = s;
                }
            }
        }
        // Pass Y: (nz, nyc, nxc) -> (nz, ny, nxc)
        #pragma omp parallel for collapse(2) schedule(static)
        for (size_t z = 0; z < nz; ++z) {
            for (size_t y = 0; y < ny; ++y) {
                double* dr = bx + (z * ny + y) * nxc;
                const auto& py = iy[y];
                const double* src_z = bxy + z * nyc * nxc;
                for (size_t xc = 0; xc < nxc; ++xc) {
                    double s = 0.0;
                    for (uint8_t m = 0; m < py.len; ++m)
                        s += py.w[m] * src_z[py.c[m] * nxc + xc];
                    dr[xc] = s;
                }
            }
        }
        // Pass X: (nz, ny, nxc) -> (nz, ny, nx) (+=)
        #pragma omp parallel for collapse(2) schedule(static)
        for (size_t z = 0; z < nz; ++z) {
            for (size_t y = 0; y < ny; ++y) {
                const double* sr = bx + (z * ny + y) * nxc;
                double* dr = op + z * plane + y * nx;
                const size_t x0 = (z == 0 && y == 0) ? 1 : 0;
                for (size_t x = x0; x < nx; ++x) {
                    const auto& px = ix[x];
                    double s = 0.0;
                    for (uint8_t m = 0; m < px.len; ++m) s += px.w[m] * sr[px.c[m]];
                    dr[x] += s;
                }
            }
        }
        op[0] = 0.0;
    }

    void apply_add(const Dense& r, Dense& out) const {
        const Dense rc = restrict_vec(r);
        const Dense uc = llt->solve(rc);
        check(llt->info() == Eigen::Success, "coarse cholmod solve failed");
        prolong_add(uc, out);
    }
};

// ============================================================================
// Pillar B: 3D Overlapping Ribbon-Tile Schwarz (SeenTileSolver).
// Generalizes SeenSlabSolver to [z0,z1) x [y0,y1) x [x0,x1) boxes with exact
// Galerkin restriction, multiplicity weighting, and parallel CHOLMOD factors.
// ============================================================================
struct SeenTileSolver {
    size_t z0 = 0, z1 = 0, y0 = 0, y1 = 0, x0 = 0, x1 = 0;
    size_t n_free = 0, n_total = 0;
    std::vector<uint64_t> free_to_glob;
    std::unique_ptr<Cholmod> llt;

    SeenTileSolver(const FastOperator& op, const std::vector<uint8_t>& raw_seen,
                   size_t sz0, size_t sz1, size_t sy0, size_t sy1, size_t sx0, size_t sx1)
        : z0(sz0), z1(sz1), y0(sy0), y1(sy1), x0(sx0), x1(sx1) {
        const size_t nz = op.shape[0], ny = op.shape[1], nx = op.shape[2];
        const size_t plane = op.plane;
        const size_t lz_n = z1 - z0, ly_n = y1 - y0, lx_n = x1 - x0;
        std::vector<int> loc(lz_n * ly_n * lx_n, -1);
        for (size_t z = z0; z < z1; ++z) {
            for (size_t y = y0; y < y1; ++y) {
                for (size_t x = x0; x < x1; ++x) {
                    const size_t g = z * plane + y * nx + x;
                    if (g && raw_seen[g]) {
                        loc[((z - z0) * ly_n + (y - y0)) * lx_n + (x - x0)] =
                            static_cast<int>(free_to_glob.size());
                        free_to_glob.push_back(static_cast<uint64_t>(g));
                    }
                }
            }
        }
        n_free = free_to_glob.size();
        if (n_free == 0) return;

        auto loc_of = [&](size_t z, size_t y, size_t x) -> int {
            if (z < z0 || z >= z1 || y < y0 || y >= y1 || x < x0 || x >= x1) return -1;
            return loc[((z - z0) * ly_n + (y - y0)) * lx_n + (x - x0)];
        };
        auto loc_flat = [&](size_t g) -> int {
            const size_t z = g / plane;
            if (z < z0 || z >= z1) return -1;
            const size_t rem = g - z * plane;
            const size_t y = rem / nx;
            if (y < y0 || y >= y1) return -1;
            const size_t x = rem - y * nx;
            if (x < x0 || x >= x1) return -1;
            return loc[((z - z0) * ly_n + (y - y0)) * lx_n + (x - x0)];
        };

        std::vector<int> active_traces;
        std::vector<int> trace_aux(op.ntraces, -1);
        int next_aux = static_cast<int>(n_free);
        uint64_t idx[18];
        double wt[18];
        for (size_t g = 0; g < op.ntraces; ++g) {
            const auto& b = op.trace_box[g];
            if (b.z1 < z0 || b.z0 >= z1 || b.y1 < y0 || b.y0 >= y1 || b.x1 < x0 || b.x0 >= x1)
                continue;
            bool any = false;
            for (size_t v = op.trace_vptr[g]; v < op.trace_vptr[g + 1] && !any; ++v) {
                const size_t len = eval_basis_18(op.v_stencils[v], nx, plane, idx, wt);
                for (size_t k = 0; k < len; ++k)
                    if (loc_flat(idx[k]) >= 0) { any = true; break; }
            }
            if (any) {
                trace_aux[g] = next_aux++;
                active_traces.push_back(static_cast<int>(g));
            }
        }
        n_total = static_cast<size_t>(next_aux);

        constexpr size_t flush_limit = 2000000;
        std::vector<Triplet> trips;
        trips.reserve(std::min<size_t>(flush_limit + 4096, n_total * 48 + 4096));
        Matrix A(static_cast<Eigen::Index>(n_total), static_cast<Eigen::Index>(n_total));
        auto flush_trips = [&] {
            if (trips.empty()) return;
            Matrix part(static_cast<Eigen::Index>(n_total), static_cast<Eigen::Index>(n_total));
            part.setFromTriplets(trips.begin(), trips.end());
            A += part;
            trips.clear();
        };
        auto add_small = [&](const std::pair<int, double>* terms, size_t len, double w) {
            for (size_t i = 0; i < len; ++i)
                for (size_t j = 0; j <= i; ++j)
                    trips.emplace_back(std::max(terms[i].first, terms[j].first),
                                       std::min(terms[i].first, terms[j].first),
                                       w * terms[i].second * terms[j].second);
            if (trips.size() >= flush_limit) flush_trips();
        };

        std::pair<int, double> st[3];
        const double cs[3] = {1.0, -2.0, 1.0};
        if (nx >= 3) {
            const size_t cx0 = std::max<size_t>(1, x0 > 0 ? x0 - 1 : 0);
            const size_t cx1 = std::min<size_t>(nx - 2, x1);
            for (size_t z = z0; z < z1; ++z)
                for (size_t y = y0; y < y1; ++y)
                    for (size_t x = cx0; x <= cx1; ++x) {
                        size_t m = 0;
                        for (int d = -1; d <= 1; ++d) {
                            const int l = loc_of(z, y, size_t(int(x) + d));
                            if (l >= 0) st[m++] = {l, cs[d + 1]};
                        }
                        if (m) add_small(st, m, op.lambda);
                    }
        }
        if (ny >= 3) {
            const size_t cy0 = std::max<size_t>(1, y0 > 0 ? y0 - 1 : 0);
            const size_t cy1 = std::min<size_t>(ny - 2, y1);
            for (size_t z = z0; z < z1; ++z)
                for (size_t y = cy0; y <= cy1; ++y)
                    for (size_t x = x0; x < x1; ++x) {
                        size_t m = 0;
                        for (int d = -1; d <= 1; ++d) {
                            const int l = loc_of(z, size_t(int(y) + d), x);
                            if (l >= 0) st[m++] = {l, cs[d + 1]};
                        }
                        if (m) add_small(st, m, op.lambda);
                    }
        }
        if (nz >= 3) {
            const size_t cz0 = std::max<size_t>(1, z0 > 0 ? z0 - 1 : 0);
            const size_t cz1 = std::min<size_t>(nz - 2, z1);
            for (size_t z = cz0; z <= cz1; ++z)
                for (size_t y = y0; y < y1; ++y)
                    for (size_t x = x0; x < x1; ++x) {
                        size_t m = 0;
                        for (int d = -1; d <= 1; ++d) {
                            const int l = loc_of(size_t(int(z) + d), y, x);
                            if (l >= 0) st[m++] = {l, cs[d + 1]};
                        }
                        if (m) add_small(st, m, op.lambda);
                    }
        }
        if (nx >= 2) {
            const size_t ex0 = x0 > 0 ? x0 - 1 : 0;
            const size_t ex1 = std::min<size_t>(nx - 2, x1 - 1);
            for (size_t z = z0; z < z1; ++z)
                for (size_t y = y0; y < y1; ++y)
                    for (size_t x = ex0; x <= ex1; ++x) {
                        size_t m = 0;
                        const int l0 = loc_of(z, y, x), l1 = loc_of(z, y, x + 1);
                        if (l0 >= 0) st[m++] = {l0, 1.0};
                        if (l1 >= 0) st[m++] = {l1, -1.0};
                        if (m) add_small(st, m, op.floor_lam);
                    }
        }
        if (ny >= 2) {
            const size_t ey0 = y0 > 0 ? y0 - 1 : 0;
            const size_t ey1 = std::min<size_t>(ny - 2, y1 - 1);
            for (size_t z = z0; z < z1; ++z)
                for (size_t y = ey0; y <= ey1; ++y)
                    for (size_t x = x0; x < x1; ++x) {
                        size_t m = 0;
                        const int l0 = loc_of(z, y, x), l1 = loc_of(z, y + 1, x);
                        if (l0 >= 0) st[m++] = {l0, 1.0};
                        if (l1 >= 0) st[m++] = {l1, -1.0};
                        if (m) add_small(st, m, op.floor_lam);
                    }
        }
        if (nz >= 2) {
            const size_t ez0 = z0 > 0 ? z0 - 1 : 0;
            const size_t ez1 = std::min<size_t>(nz - 2, z1 - 1);
            for (size_t z = ez0; z <= ez1; ++z)
                for (size_t y = y0; y < y1; ++y)
                    for (size_t x = x0; x < x1; ++x) {
                        size_t m = 0;
                        const int l0 = loc_of(z, y, x), l1 = loc_of(z + 1, y, x);
                        if (l0 >= 0) st[m++] = {l0, 1.0};
                        if (l1 >= 0) st[m++] = {l1, -1.0};
                        if (m) add_small(st, m, op.floor_lam);
                    }
        }
        for (int gi : active_traces) {
            const size_t g = static_cast<size_t>(gi);
            trips.emplace_back(trace_aux[g], trace_aux[g], op.trace_mass[g] > 0.0 ? op.trace_mass[g] : 1.0);
        }
        std::vector<std::pair<int, double>> cur_l, prev_l, diff_l;
        cur_l.reserve(24); prev_l.reserve(24); diff_l.reserve(40);
        for (int gi : active_traces) {
            const size_t g = static_cast<size_t>(gi);
            const int aux = trace_aux[g];
            prev_l.clear();
            for (size_t v = op.trace_vptr[g]; v < op.trace_vptr[g + 1]; ++v) {
                cur_l.clear();
                const size_t len = eval_basis_18(op.v_stencils[v], nx, plane, idx, wt);
                for (size_t k = 0; k < len; ++k) {
                    const int l = loc_flat(idx[k]);
                    if (l >= 0) cur_l.emplace_back(l, wt[k]);
                }
                std::sort(cur_l.begin(), cur_l.end(), [](auto a, auto b) { return a.first < b.first; });
                if (!cur_l.empty()) {
                    const double mw = op.v_mass[v];
                    for (size_t i = 0; i < cur_l.size(); ++i) {
                        trips.emplace_back(aux, cur_l[i].first, -mw * cur_l[i].second);
                        for (size_t j = 0; j <= i; ++j)
                            trips.emplace_back(cur_l[i].first, cur_l[j].first, mw * cur_l[i].second * cur_l[j].second);
                    }
                }
                if (op.e_w[v] > 0.0) {
                    diff_sorted_terms(cur_l, prev_l, diff_l);
                    const double ew = op.e_w[v];
                    for (size_t i = 0; i < diff_l.size(); ++i)
                        for (size_t j = 0; j <= i; ++j)
                            trips.emplace_back(diff_l[i].first, diff_l[j].first, ew * diff_l[i].second * diff_l[j].second);
                }
                prev_l.swap(cur_l);
                if (trips.size() >= flush_limit) flush_trips();
            }
        }
        flush_trips();
        trips.shrink_to_fit();
        loc.clear();
        loc.shrink_to_fit();
        A.makeCompressed();

        llt = std::make_unique<Cholmod>();
        llt->compute(A);
        check(llt->info() == Eigen::Success, "seen tile cholmod factor failed");
        A.resize(0, 0);
        A.data().squeeze();
    }

    bool overlaps(const SeenTileSolver& o) const {
        return z0 < o.z1 && o.z0 < z1 && y0 < o.y1 && o.y0 < y1 && x0 < o.x1 && o.x0 < x1;
    }

    Dense solve_local(const Dense& r) const {
        if (n_free == 0) return Dense();
        Dense rs = Dense::Zero(static_cast<Eigen::Index>(n_total));
        const double* rp = r.data();
        for (size_t i = 0; i < n_free; ++i)
            rs[static_cast<Eigen::Index>(i)] = rp[free_to_glob[i]];
        Dense us = llt->solve(rs);
        check(llt->info() == Eigen::Success && us.allFinite(), "seen tile cholmod solve failed");
        return us;
    }
};

// ============================================================================
// Pillar C: Lean Symmetric Unseen-Gap Chebyshev Polynomial Smoother.
// Applies B_U = Q(D^{-1} R_{UU}) D^{-1} strictly on U_0 = {i != 0 && !seen[i]}
// with K Chebyshev roots on [alpha, 4.0] (exact SPD & symmetric to ~1e-16).
// K=0 reduces to 1-step Jacobi; K=2 needs only 1 vectorized stencil pass.
// ============================================================================
struct UnseenChebSmoother {
    ShapeZYX shape{};
    size_t nz = 0, ny = 0, nx = 0, plane = 0, nodes = 0;
    double lam = 0.0, fl = 0.0, gl = 0.0;
    size_t degree = 0;
    std::vector<uint8_t> act;
    std::vector<double> inv_diag;
    std::vector<double> weights;
    mutable std::vector<double> x_buf, tmp_buf;

    static double diag_1d(size_t k, size_t W, double l, double g) {
        double v = 0.0;
        if (W >= 3) {
            if (k >= 2) v += l;
            if (k >= 1 && k + 1 < W) v += 4.0 * l;
            if (k + 2 < W) v += l;
        }
        if (k > 0) v += g;
        if (k + 1 < W) v += g;
        return v;
    }

    UnseenChebSmoother(const ShapeZYX& sh, const std::vector<uint8_t>& raw_seen,
                       double lam_in, double fl_in, double gl_in, size_t K)
        : shape(sh), nz(sh[0]), ny(sh[1]), nx(sh[2]),
          plane(sh[1] * sh[2]), nodes(sh[0] * sh[1] * sh[2]),
          lam(lam_in), fl(fl_in), gl(gl_in), degree(K) {
        const double g_tot = fl + gl;
        act.assign(nodes, 0);
        inv_diag.assign(nodes, 0.0);
        #pragma omp parallel for collapse(2) schedule(static)
        for (size_t z = 0; z < nz; ++z) {
            for (size_t y = 0; y < ny; ++y) {
                const double dz = diag_1d(z, nz, lam, g_tot);
                const double dzy = dz + diag_1d(y, ny, lam, g_tot);
                const size_t rb = z * plane + y * nx;
                for (size_t x = 0; x < nx; ++x) {
                    const size_t i = rb + x;
                    if (!i || raw_seen[i]) continue;
                    act[i] = 1;
                    const double d = dzy + diag_1d(x, nx, lam, g_tot);
                    inv_diag[i] = (d > 0.0) ? (1.0 / d) : 0.0;
                }
            }
        }
        if (degree >= 1) {
            const double beta = 4.0;
            const double alpha_frac = (degree <= 2) ? 0.08 : ((degree == 3) ? 0.04 : 0.02);
            const double alpha = alpha_frac * beta;
            constexpr double pi = 3.14159265358979323846;
            weights.resize(degree);
            for (size_t j = 0; j < degree; ++j) {
                const double th = pi * (double(j) + 0.5) / double(degree);
                const double root = 0.5 * (beta + alpha) - 0.5 * (beta - alpha) * std::cos(th);
                weights[j] = 1.0 / root;
            }
            x_buf.assign(nodes, 0.0);
            if (degree >= 2) tmp_buf.assign(nodes, 0.0);
        }
    }

    void apply_ruu(const double* xp, double* yp) const {
        const double g_tot = fl + gl;
        const double c_int = 18.0 * lam + 6.0 * g_tot;
        const double n1_int = -4.0 * lam - g_tot;
        const uint8_t* ap = act.data();
        const bool fast_int = (nz >= 5 && ny >= 5 && nx >= 5);

        auto axis_1d = [](const double* base, size_t k, size_t W, size_t S, double l, double g) {
            double acc = 0.0;
            const double xk = base[k * S];
            if (W >= 3) {
                if (k >= 2) acc += l * (base[(k - 2) * S] - 2.0 * base[(k - 1) * S] + xk);
                if (k >= 1 && k + 1 < W) acc -= 2.0 * l * (base[(k - 1) * S] - 2.0 * xk + base[(k + 1) * S]);
                if (k + 2 < W) acc += l * (xk - 2.0 * base[(k + 1) * S] + base[(k + 2) * S]);
            }
            if (k > 0) acc += g * (xk - base[(k - 1) * S]);
            if (k + 1 < W) acc += g * (xk - base[(k + 1) * S]);
            return acc;
        };

        #pragma omp parallel for collapse(2) schedule(static)
        for (size_t z = 0; z < nz; ++z) {
            for (size_t y = 0; y < ny; ++y) {
                const size_t rb = z * plane + y * nx;
                const bool int_row = fast_int && (z >= 2 && z + 2 < nz && y >= 2 && y + 2 < ny);
                if (int_row) {
                    for (size_t x = 2; x + 2 < nx; ++x) {
                        const size_t i = rb + x;
                        double v = c_int * xp[i]
                                 + n1_int * (xp[i - 1] + xp[i + 1] + xp[i - nx] + xp[i + nx] + xp[i - plane] + xp[i + plane])
                                 + lam * (xp[i - 2] + xp[i + 2] + xp[i - 2 * nx] + xp[i + 2 * nx] + xp[i - 2 * plane] + xp[i + 2 * plane]);
                        if (gl > 0.0) {
                            double adj = 0.0;
                            if (!ap[i - 1]) adj += gl;
                            if (!ap[i + 1]) adj += gl;
                            if (!ap[i - nx]) adj += gl;
                            if (!ap[i + nx]) adj += gl;
                            if (!ap[i - plane]) adj += gl;
                            if (!ap[i + plane]) adj += gl;
                            v -= adj * xp[i];
                        }
                        yp[i] = ap[i] ? v : 0.0;
                    }
                    for (size_t x : {size_t(0), size_t(1), nx - 2, nx - 1}) {
                        const size_t i = rb + x;
                        if (!ap[i]) { yp[i] = 0.0; continue; }
                        double v = axis_1d(xp + rb, x, nx, 1, lam, g_tot)
                                 + axis_1d(xp + z * plane + x, y, ny, nx, lam, g_tot)
                                 + axis_1d(xp + y * nx + x, z, nz, plane, lam, g_tot);
                        if (gl > 0.0) {
                            if (x > 0 && !ap[i - 1]) v -= gl * xp[i];
                            if (x + 1 < nx && !ap[i + 1]) v -= gl * xp[i];
                            if (!ap[i - nx]) v -= gl * xp[i];
                            if (!ap[i + nx]) v -= gl * xp[i];
                            if (!ap[i - plane]) v -= gl * xp[i];
                            if (!ap[i + plane]) v -= gl * xp[i];
                        }
                        yp[i] = v;
                    }
                } else {
                    for (size_t x = 0; x < nx; ++x) {
                        const size_t i = rb + x;
                        if (!ap[i]) { yp[i] = 0.0; continue; }
                        double v = axis_1d(xp + rb, x, nx, 1, lam, g_tot)
                                 + axis_1d(xp + z * plane + x, y, ny, nx, lam, g_tot)
                                 + axis_1d(xp + y * nx + x, z, nz, plane, lam, g_tot);
                        if (gl > 0.0) {
                            if (x > 0 && !ap[i - 1]) v -= gl * xp[i];
                            if (x + 1 < nx && !ap[i + 1]) v -= gl * xp[i];
                            if (y > 0 && !ap[i - nx]) v -= gl * xp[i];
                            if (y + 1 < ny && !ap[i + nx]) v -= gl * xp[i];
                            if (z > 0 && !ap[i - plane]) v -= gl * xp[i];
                            if (z + 1 < nz && !ap[i + plane]) v -= gl * xp[i];
                        }
                        yp[i] = v;
                    }
                }
            }
        }
    }

    void apply_set(const Dense& r, Dense& out) const {
        const double* rp = r.data();
        const double* id = inv_diag.data();
        const uint8_t* ap = act.data();
        double* xp = out.data();
        if (degree == 0) {
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < nodes; ++i) xp[i] = ap[i] ? (id[i] * rp[i]) : 0.0;
            return;
        }
        const double w0 = weights[0];
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < nodes; ++i) xp[i] = ap[i] ? (w0 * id[i] * rp[i]) : 0.0;
        for (size_t k = 1; k < degree; ++k) {
            const double wk = weights[k];
            double* tp = tmp_buf.data();
            apply_ruu(xp, tp);
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < nodes; ++i)
                if (ap[i]) xp[i] += wk * id[i] * (rp[i] - tp[i]);
        }
    }

    template <typename Scalar>
    void apply_add_ptr(const Scalar* rp, Scalar* zp) const {
        const double* id = inv_diag.data();
        const uint8_t* ap = act.data();
        if (degree == 0) {
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < nodes; ++i)
                if (ap[i]) zp[i] += static_cast<Scalar>(id[i] * double(rp[i]));
            return;
        }
        double* xp = x_buf.data();
        const double w0 = weights[0];
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < nodes; ++i) xp[i] = ap[i] ? (w0 * id[i] * double(rp[i])) : 0.0;
        for (size_t k = 1; k < degree; ++k) {
            const double wk = weights[k];
            double* tp = tmp_buf.data();
            apply_ruu(xp, tp);
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < nodes; ++i)
                if (ap[i]) xp[i] += wk * id[i] * (double(rp[i]) - tp[i]);
        }
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < nodes; ++i)
            if (ap[i]) zp[i] += static_cast<Scalar>(xp[i]);
    }

    void apply_add(const Dense& r, Dense& z_out) const {
        apply_add_ptr(r.data(), z_out.data());
    }
};

// ============================================================================
// Matrix-Free Hybrid Geometric + Sheet-Aggregate Multigrid (HybridMGPrecond).
// Replaces fine/mid CHOLMOD fill-in with O(N) memory:
//   - Levels 0..L-1: matrix-free exact Galerkin coarse operators + Cauchy-Schwarz
//     L1-diagonal Chebyshev smoother (guaranteed lambda_max(D_L1^-1 A_l) <= 1).
//   - Level L (<= mg_coarse_max nodes): exact coarsest CHOLMOD solve.
//   - SheetAggSolver (strictly on raw_seen): trace-core-respecting sheet
//     aggregation that kills relative shifts across adjacent papyrus wraps.
// ============================================================================
struct Banded1D {
    size_t n = 0;
    std::vector<double> m;   // size 3*n, offsets -1, 0, +1
    std::vector<double> k;   // size 5*n, offsets -2, -1, 0, +1, +2
    std::vector<double> m_l1;
    std::vector<double> k_l1;

    static Banded1D build(size_t n_fine, size_t n_coarse,
                          const std::vector<CoarseSolver::Interp1D>& ip,
                          double lam, double fl) {
        Banded1D out;
        out.n = n_coarse;
        out.m.assign(n_coarse * 3, 0.0);
        out.k.assign(n_coarse * 5, 0.0);
        out.m_l1.assign(n_coarse, 0.0);
        out.k_l1.assign(n_coarse, 0.0);
        // Compute M = P^T P and K = P^T L P directly from sparse rows of P (O(n_fine)).
        for (size_t i = 0; i < n_fine; ++i) {
            const auto& p = ip[i];
            for (uint8_t a = 0; a < p.len; ++a) {
                for (uint8_t b = 0; b < p.len; ++b) {
                    const long d = static_cast<long>(p.c[b]) - static_cast<long>(p.c[a]);
                    check(d >= -1 && d <= 1, "Banded1D M bandwidth overflow");
                    out.m[p.c[a] * 3 + static_cast<size_t>(d + 1)] += p.w[a] * p.w[b];
                }
            }
        }
        auto add_k = [&](size_t c1, size_t c2, double val) {
            const long d = static_cast<long>(c2) - static_cast<long>(c1);
            check(d >= -2 && d <= 2, "Banded1D K bandwidth overflow");
            out.k[c1 * 5 + static_cast<size_t>(d + 2)] += val;
        };
        if (n_fine >= 3) {
            const double cs[3] = {1.0, -2.0, 1.0};
            for (size_t mid = 1; mid + 1 < n_fine; ++mid) {
                for (int sa = -1; sa <= 1; ++sa) {
                    const auto& pa = ip[static_cast<size_t>(static_cast<long>(mid) + sa)];
                    const double va = lam * cs[sa + 1];
                    for (int sb = -1; sb <= 1; ++sb) {
                        const auto& pb = ip[static_cast<size_t>(static_cast<long>(mid) + sb)];
                        const double vab = va * cs[sb + 1];
                        for (uint8_t a = 0; a < pa.len; ++a)
                            for (uint8_t b = 0; b < pb.len; ++b)
                                add_k(pa.c[a], pb.c[b], vab * pa.w[a] * pb.w[b]);
                    }
                }
            }
        }
        for (size_t i = 0; i + 1 < n_fine; ++i) {
            const auto& p0 = ip[i];
            const auto& p1 = ip[i + 1];
            auto add_edge = [&](const CoarseSolver::Interp1D& pa,
                                const CoarseSolver::Interp1D& pb, double s) {
                for (uint8_t a = 0; a < pa.len; ++a)
                    for (uint8_t b = 0; b < pb.len; ++b)
                        add_k(pa.c[a], pb.c[b], s * fl * pa.w[a] * pb.w[b]);
            };
            add_edge(p0, p0, 1.0);
            add_edge(p1, p1, 1.0);
            add_edge(p0, p1, -1.0);
            add_edge(p1, p0, -1.0);
        }
        for (size_t c = 0; c < n_coarse; ++c) {
            double sm = 0.0, sk = 0.0;
            for (size_t d = 0; d < 3; ++d) sm += std::abs(out.m[c * 3 + d]);
            for (size_t d = 0; d < 5; ++d) sk += std::abs(out.k[c * 5 + d]);
            out.m_l1[c] = sm;
            out.k_l1[c] = sk;
        }
        return out;
    }
};

inline size_t eval_coarse_stencil(const VertexStencil& st, size_t fine_nx, size_t fine_plane,
                                  const std::vector<CoarseSolver::Interp1D>& cum_ix,
                                  const std::vector<CoarseSolver::Interp1D>& cum_iy,
                                  const std::vector<CoarseSolver::Interp1D>& cum_iz,
                                  size_t nyl, size_t nxl,
                                  uint32_t idx_out[32], double w_out[32],
                                  size_t* zc_min_out = nullptr) {
    (void)fine_nx; (void)fine_plane;
    const size_t fz = st_fz(st);
    const size_t fy = st_fy(st);
    const size_t fx = st_fx(st);
    const double tx = st.tx, ty = st.ty, tz = st.tz;
    const double wx[3] = {0.5 * (0.5 - tx) * (0.5 - tx), 0.75 - tx * tx, 0.5 * (0.5 + tx) * (0.5 + tx)};
    const double wy[3] = {0.5 * (0.5 - ty) * (0.5 - ty), 0.75 - ty * ty, 0.5 * (0.5 + ty) * (0.5 + ty)};
    const double wz[2] = {1.0 - tz, tz};

    auto collapse_1d = [](const std::vector<CoarseSolver::Interp1D>& cum, size_t start,
                          const double* wf, size_t nf, size_t c_out[4], double cw_out[4]) -> size_t {
        size_t keep = 0;
        for (size_t s = 0; s < nf; ++s) {
            if (wf[s] == 0.0) continue;
            const auto& ip = cum[start + s];
            for (uint8_t m = 0; m < ip.len; ++m) {
                const size_t c = ip.c[m];
                const double w = wf[s] * ip.w[m];
                bool found = false;
                for (size_t k = 0; k < keep; ++k) {
                    if (c_out[k] == c) { cw_out[k] += w; found = true; break; }
                }
                if (!found) {
                    check(keep < 4, "coarse 1D stencil overflow");
                    c_out[keep] = c;
                    cw_out[keep] = w;
                    ++keep;
                }
            }
        }
        size_t nz_keep = 0;
        for (size_t k = 0; k < keep; ++k) {
            if (cw_out[k] != 0.0) {
                c_out[nz_keep] = c_out[k];
                cw_out[nz_keep] = cw_out[k];
                ++nz_keep;
            }
        }
        for (size_t i = 1; i < nz_keep; ++i) {
            const size_t kc = c_out[i];
            const double kw = cw_out[i];
            size_t j = i;
            while (j > 0 && c_out[j - 1] > kc) {
                c_out[j] = c_out[j - 1];
                cw_out[j] = cw_out[j - 1];
                --j;
            }
            c_out[j] = kc;
            cw_out[j] = kw;
        }
        return nz_keep;
    };

    size_t cx[4], cy[4], cz[4];
    double cwx[4], cwy[4], cwz[4];
    const size_t nx_c = collapse_1d(cum_ix, fx, wx, 3, cx, cwx);
    const size_t ny_c = collapse_1d(cum_iy, fy, wy, 3, cy, cwy);
    const size_t nz_c = collapse_1d(cum_iz, fz, wz, 2, cz, cwz);
    check(nz_c > 0 && cz[nz_c - 1] <= cz[0] + 1, "coarse Z stencil spans > 2 planes");
    if (zc_min_out) *zc_min_out = cz[0];

    size_t len = 0;
    const size_t plane_c = nyl * nxl;
    for (size_t k = 0; k < nz_c; ++k) {
        const size_t zk = cz[k] * plane_c;
        const double wk = cwz[k];
        for (size_t j = 0; j < ny_c; ++j) {
            const size_t zkj = zk + cy[j] * nxl;
            const double wkj = wk * cwy[j];
            for (size_t i = 0; i < nx_c; ++i) {
                check(len < 32, "coarse 3D stencil overflow");
                idx_out[len] = static_cast<uint32_t>(zkj + cx[i]);
                w_out[len] = wkj * cwx[i];
                ++len;
            }
        }
    }
    return len;
}

// Compute L1 edge contribution from sorted/unsorted stencils (a_idx, a_w) and (b_idx, b_w)
// into a single Z-plane slice [p_lo, p_hi) of d_plane (zero atomics).
template <typename IdxT>
inline void add_edge_l1_to_plane(const IdxT* pidx, const double* pwt, size_t plen,
                                 const IdxT* idx, const double* wt, size_t len,
                                 double ew, size_t p_lo, size_t p_hi, double* d_plane) {
    IdxT ui[64];
    double uw[64];
    size_t nu = 0;
    for (size_t k = 0; k < plen; ++k) { ui[nu] = pidx[k]; uw[nu] = -pwt[k]; ++nu; }
    for (size_t k = 0; k < len; ++k) { ui[nu] = idx[k]; uw[nu] = wt[k]; ++nu; }
    // Merge identical column indices (insertion sort on <= 64 entries is fast and branch-light).
    for (size_t i = 1; i < nu; ++i) {
        const IdxT ki = ui[i];
        const double wi = uw[i];
        size_t j = i;
        while (j > 0 && ui[j - 1] > ki) { ui[j] = ui[j - 1]; uw[j] = uw[j - 1]; --j; }
        ui[j] = ki;
        uw[j] = wi;
    }
    size_t keep = 0;
    double s_u = 0.0;
    for (size_t i = 0; i < nu;) {
        size_t e = i + 1;
        double s = uw[i];
        while (e < nu && ui[e] == ui[i]) s += uw[e++];
        if (s != 0.0) {
            ui[keep] = ui[i];
            const double ab = std::abs(s);
            uw[keep] = ab;
            s_u += ab;
            ++keep;
        }
        i = e;
    }
    const double scale = ew * s_u;
    for (size_t k = 0; k < keep; ++k) {
        const size_t col = static_cast<size_t>(ui[k]);
        if (col >= p_lo && col < p_hi && col != 0)
            d_plane[col - p_lo] += scale * uw[k];
    }
}

struct MGLevel {
    using RowMatrix = Eigen::SparseMatrix<double, Eigen::RowMajor, int>;
    static constexpr size_t csr_node_limit = 500000;

    ShapeZYX shape{};
    ShapeZYX prev_shape{};
    size_t n_nodes = 0, plane = 0, nbuckets = 0, nthreads = 1, max_trace_len = 0;
    bool use_fibre_csr = false;
    double gamma_fib = 1.0;
    std::vector<size_t> az, ay, ax;
    std::vector<CoarseSolver::Interp1D> step_iz, step_iy, step_ix;
    std::vector<std::vector<size_t>> step_z_src;
    std::vector<std::vector<double>> step_z_wt;
    std::vector<CoarseSolver::Interp1D> cum_iz, cum_iy, cum_ix;
    Banded1D bx, by, bz;
    std::vector<size_t> cz_vptr;
    std::vector<uint32_t> cz_vlist;
    std::vector<uint32_t> v_zb;
    std::vector<double> inv_diag;
    // Exact CSR coarse fibre operator for n_nodes <= csr_node_limit.
    RowMatrix F_csr;
    std::vector<int> G_ptr, G_idx, GT_ptr, GT_idx, active_rows;
    std::vector<double> G_val, GT_val;
    mutable std::vector<double> g_alpha;
    // Preallocated zero-allocation V/W-cycle and thread-local scratch buffers.
    mutable std::vector<double> r_buf, x_buf, tmp_buf, r2_buf, dx_buf, reg_a, reg_b, buf_xy;
    mutable std::vector<double> tl_mx, tl_kx, tl_bx, tl_s_loc;

    void build_geometry(const FastOperator& op,
                        const ShapeZYX& prev_sh,
                        const std::vector<size_t>& prev_az, const std::vector<size_t>& prev_ay, const std::vector<size_t>& prev_ax,
                        const std::vector<size_t>& cur_az, const std::vector<size_t>& cur_ay, const std::vector<size_t>& cur_ax,
                        double coarse_fl) {
        prev_shape = prev_sh;
        az = cur_az; ay = cur_ay; ax = cur_ax;
        shape = {az.size(), ay.size(), ax.size()};
        const size_t nzl = shape[0], nyl = shape[1], nxl = shape[2];
        plane = nyl * nxl;
        n_nodes = nzl * plane;
        nbuckets = (nzl >= 2) ? (nzl - 1) : 1;
        nthreads = static_cast<size_t>(std::max(1, omp_get_max_threads()));
        use_fibre_csr = (n_nodes <= csr_node_limit);

        max_trace_len = 0;
        for (size_t g = 0; g < op.ntraces; ++g)
            max_trace_len = std::max(max_trace_len, op.trace_vptr[g + 1] - op.trace_vptr[g]);

        step_iz = CoarseSolver::build_interp_p1_coords(prev_az, az);
        step_iy = CoarseSolver::build_interp_p1_coords(prev_ay, ay);
        step_ix = CoarseSolver::build_interp_p1_coords(prev_ax, ax);
        step_z_src.assign(nzl, {});
        step_z_wt.assign(nzl, {});
        for (size_t z = 0; z < prev_az.size(); ++z) {
            const auto& pz = step_iz[z];
            for (uint8_t m = 0; m < pz.len; ++m) {
                step_z_src[pz.c[m]].push_back(z);
                step_z_wt[pz.c[m]].push_back(pz.w[m]);
            }
        }

        std::vector<size_t> f0z(op.shape[0]), f0y(op.shape[1]), f0x(op.shape[2]);
        std::iota(f0z.begin(), f0z.end(), 0);
        std::iota(f0y.begin(), f0y.end(), 0);
        std::iota(f0x.begin(), f0x.end(), 0);
        cum_iz = CoarseSolver::build_interp_p1_coords(f0z, az);
        cum_iy = CoarseSolver::build_interp_p1_coords(f0y, ay);
        cum_ix = CoarseSolver::build_interp_p1_coords(f0x, ax);

        bz = Banded1D::build(op.shape[0], nzl, cum_iz, op.lambda, coarse_fl);
        by = Banded1D::build(op.shape[1], nyl, cum_iy, op.lambda, coarse_fl);
        bx = Banded1D::build(op.shape[2], nxl, cum_ix, op.lambda, coarse_fl);

        // Coarse Z-plane buckets grouped by zc_min (guaranteed zc_max <= zc_min + 1).
        v_zb.resize(op.nverts, 0);
        #pragma omp parallel for schedule(static)
        for (size_t v = 0; v < op.nverts; ++v) {
            const size_t fz = st_fz(op.v_stencils[v]);
            const auto& pz = cum_iz[fz];
            size_t zmin = pz.c[0];
            if (fz + 1 < op.shape[0] && op.v_stencils[v].tz > 0.0) {
                const auto& pz1 = cum_iz[fz + 1];
                zmin = std::min(zmin, pz1.c[0]);
            }
            v_zb[v] = static_cast<uint32_t>(std::min(zmin, nbuckets - 1));
        }
        cz_vptr.assign(nbuckets + 1, 0);
        for (size_t v = 0; v < op.nverts; ++v) ++cz_vptr[v_zb[v] + 1];
        for (size_t z = 0; z < nbuckets; ++z) cz_vptr[z + 1] += cz_vptr[z];
        cz_vlist.resize(op.nverts);
        {
            std::vector<size_t> cur = cz_vptr;
            for (size_t v = 0; v < op.nverts; ++v)
                cz_vlist[cur[v_zb[v]]++] = static_cast<uint32_t>(v);
        }

        r_buf.assign(n_nodes, 0.0);
        x_buf.assign(n_nodes, 0.0);
        tmp_buf.assign(n_nodes, 0.0);
        r2_buf.assign(n_nodes, 0.0);
        dx_buf.assign(n_nodes, 0.0);
        reg_a.assign(n_nodes, 0.0);
        reg_b.assign(n_nodes, 0.0);
        buf_xy.assign(prev_shape[0] * nyl * nxl, 0.0);
        tl_mx.assign(nthreads * plane, 0.0);
        tl_kx.assign(nthreads * plane, 0.0);
        tl_bx.assign(nthreads * prev_shape[1] * nxl, 0.0);
        if (use_fibre_csr) {
            g_alpha.assign(op.ntraces, 0.0);
            build_fibre_csr(op);
        } else {
            tl_s_loc.assign(nthreads * max_trace_len, 0.0);
        }
        build_l1_inv_diag(op);
    }

    void build_fibre_csr(const FastOperator& op) {
        const size_t nyl = shape[1], nxl = shape[2];
        const size_t fnx = op.shape[2], fplane = op.plane;
        RowMatrix F_new(static_cast<int>(n_nodes), static_cast<int>(n_nodes));
        std::vector<std::vector<std::pair<int, double>>> g_rows(op.ntraces);

        #pragma omp parallel
        {
            std::vector<Triplet> tloc;
            const size_t loc_flush = 1000000;
            tloc.reserve(loc_flush + 4096);
            auto flush_loc = [&] {
                if (tloc.empty()) return;
                RowMatrix tmp(static_cast<int>(n_nodes), static_cast<int>(n_nodes));
                tmp.setFromTriplets(tloc.begin(), tloc.end());
                #pragma omp critical(mg_csr_merge)
                {
                    F_new += tmp;
                }
                tloc.clear();
            };
            std::vector<std::pair<int, double>> cur_c, prev_c, diff_c, gr;
            cur_c.reserve(40); prev_c.reserve(40); diff_c.reserve(64);
            uint32_t idx[32];
            double wt[32];

            #pragma omp for schedule(dynamic, 64)
            for (size_t g = 0; g < op.ntraces; ++g) {
                prev_c.clear();
                gr.clear();
                for (size_t v = op.trace_vptr[g]; v < op.trace_vptr[g + 1]; ++v) {
                    const size_t len = eval_coarse_stencil(
                        op.v_stencils[v], fnx, fplane, cum_ix, cum_iy, cum_iz, nyl, nxl, idx, wt);
                    cur_c.clear();
                    for (size_t k = 0; k < len; ++k) {
                        if (idx[k] != 0) cur_c.emplace_back(static_cast<int>(idx[k]), wt[k]);
                    }
                    std::sort(cur_c.begin(), cur_c.end(), [](auto a, auto b) { return a.first < b.first; });
                    const double mw = op.v_mass[v];
                    if (mw > 0.0 && !cur_c.empty()) {
                        for (size_t i = 0; i < cur_c.size(); ++i) {
                            gr.emplace_back(cur_c[i].first, mw * cur_c[i].second);
                            const int ri = cur_c[i].first;
                            const double mi = mw * cur_c[i].second;
                            tloc.emplace_back(ri, ri, mi * cur_c[i].second);
                            for (size_t j = 0; j < i; ++j) {
                                const double val = mi * cur_c[j].second;
                                tloc.emplace_back(ri, cur_c[j].first, val);
                                tloc.emplace_back(cur_c[j].first, ri, val);
                            }
                        }
                    }
                    if (op.e_w[v] > 0.0) {
                        diff_sorted_terms(cur_c, prev_c, diff_c);
                        const double ew = op.e_w[v];
                        for (size_t i = 0; i < diff_c.size(); ++i) {
                            const int ri = diff_c[i].first;
                            const double ei = ew * diff_c[i].second;
                            tloc.emplace_back(ri, ri, ei * diff_c[i].second);
                            for (size_t j = 0; j < i; ++j) {
                                const double val = ei * diff_c[j].second;
                                tloc.emplace_back(ri, diff_c[j].first, val);
                                tloc.emplace_back(diff_c[j].first, ri, val);
                            }
                        }
                    }
                    prev_c.swap(cur_c);
                    if (tloc.size() >= loc_flush) {
                        compact_triplets(tloc);
                        if (tloc.size() >= loc_flush / 2) flush_loc();
                    }
                }
                if (!gr.empty()) {
                    std::sort(gr.begin(), gr.end(), [](auto a, auto b) { return a.first < b.first; });
                    size_t keep = 0;
                    for (size_t i = 0; i < gr.size();) {
                        size_t e = i + 1;
                        double s = gr[i].second;
                        while (e < gr.size() && gr[e].first == gr[i].first) s += gr[e++].second;
                        if (s != 0.0) gr[keep++] = {gr[i].first, s};
                        i = e;
                    }
                    gr.resize(keep);
                    g_rows[g].swap(gr);
                }
            }
            compact_triplets(tloc);
            flush_loc();
        }
        F_new.makeCompressed();
        F_csr.swap(F_new);

        // Flatten G_csr (ntraces x n_nodes) and build GT_csr (n_nodes x ntraces).
        G_ptr.assign(op.ntraces + 1, 0);
        for (size_t g = 0; g < op.ntraces; ++g)
            G_ptr[g + 1] = G_ptr[g] + static_cast<int>(g_rows[g].size());
        const size_t g_nnz = static_cast<size_t>(G_ptr.back());
        G_idx.resize(g_nnz);
        G_val.resize(g_nnz);
        GT_ptr.assign(n_nodes + 1, 0);
        for (size_t g = 0; g < op.ntraces; ++g) {
            int p = G_ptr[g];
            for (const auto& [col, val] : g_rows[g]) {
                G_idx[static_cast<size_t>(p)] = col;
                G_val[static_cast<size_t>(p)] = val;
                ++GT_ptr[static_cast<size_t>(col) + 1];
                ++p;
            }
        }
        for (size_t r = 0; r < n_nodes; ++r) GT_ptr[r + 1] += GT_ptr[r];
        GT_idx.resize(g_nnz);
        GT_val.resize(g_nnz);
        std::vector<int> cur = GT_ptr;
        for (size_t g = 0; g < op.ntraces; ++g) {
            for (const auto& [col, val] : g_rows[g]) {
                const size_t pos = static_cast<size_t>(cur[static_cast<size_t>(col)]++);
                GT_idx[pos] = static_cast<int>(g);
                GT_val[pos] = val;
            }
        }

        // Precompute non-empty rows (skips ~75% empty coarse nodes during SpMV).
        active_rows.clear();
        active_rows.reserve(n_nodes / 2);
        const int* f_outer = F_csr.outerIndexPtr();
        for (size_t r = 1; r < n_nodes; ++r) {
            if (f_outer[r] < f_outer[r + 1] || GT_ptr[r] < GT_ptr[r + 1])
                active_rows.push_back(static_cast<int>(r));
        }
    }

    // Calibrated Cauchy-Schwarz L1-diagonal D(gamma) = D_reg,L1 + gamma * D_fib,L1.
    void build_l1_inv_diag(const FastOperator& op) {
        const size_t nzl = shape[0], nyl = shape[1], nxl = shape[2];
        const size_t fnx = op.shape[2], fplane = op.plane;
        std::vector<double> d_reg(n_nodes, 0.0), d_fib(n_nodes, 0.0);
        inv_diag.assign(n_nodes, 0.0);

        #pragma omp parallel
        {
            uint32_t idx[32], pidx[32];
            double wt[32], pwt[32];
            std::vector<double> df_plane(plane, 0.0);
            #pragma omp for schedule(static)
            for (size_t z = 0; z < nzl; ++z) {
                const double mzl = bz.m_l1[z], kzl = bz.k_l1[z];
                const size_t p_lo = z * plane, p_hi = p_lo + plane;
                for (size_t y = 0; y < nyl; ++y) {
                    const double myl = by.m_l1[y], kyl = by.k_l1[y];
                    const double c_a = mzl * myl;
                    const double c_b = mzl * kyl + kzl * myl;
                    const size_t rb = y * nxl;
                    for (size_t x = 0; x < nxl; ++x)
                        d_reg[p_lo + rb + x] = c_a * bx.k_l1[x] + c_b * bx.m_l1[x];
                }
                std::fill(df_plane.begin(), df_plane.end(), 0.0);
                const auto in_window = [&](uint32_t zb) -> bool {
                    return (z > 0 && zb == z - 1) || (z < nbuckets && zb == z);
                };
                auto visit_bucket = [&](size_t zb) {
                    for (size_t bi = cz_vptr[zb]; bi < cz_vptr[zb + 1]; ++bi) {
                        const uint32_t v = cz_vlist[bi];
                        const size_t len = eval_coarse_stencil(
                            op.v_stencils[v], fnx, fplane, cum_ix, cum_iy, cum_iz, nyl, nxl, idx, wt);
                        const double mw = op.v_mass[v];
                        if (mw > 0.0) {
                            for (size_t k = 0; k < len; ++k) {
                                const uint32_t col = idx[k];
                                if (col >= p_lo && col < p_hi && col != 0)
                                    df_plane[col - p_lo] += mw * std::abs(wt[k]);
                            }
                        }
                        if (op.e_w[v] > 0.0) {
                            const size_t plen = eval_coarse_stencil(
                                op.v_stencils[v - 1], fnx, fplane, cum_ix, cum_iy, cum_iz, nyl, nxl, pidx, pwt);
                            add_edge_l1_to_plane(pidx, pwt, plen, idx, wt, len, op.e_w[v], p_lo, p_hi, df_plane.data());
                        }
                        if (v + 1 < op.nverts && op.v_trace[v + 1] == op.v_trace[v] &&
                            op.e_w[v + 1] > 0.0 && !in_window(v_zb[v + 1])) {
                            const size_t nlen = eval_coarse_stencil(
                                op.v_stencils[v + 1], fnx, fplane, cum_ix, cum_iy, cum_iz, nyl, nxl, pidx, pwt);
                            add_edge_l1_to_plane(idx, wt, len, pidx, pwt, nlen, op.e_w[v + 1], p_lo, p_hi, df_plane.data());
                        }
                    }
                };
                if (z < nbuckets) visit_bucket(z);
                if (z > 0 && z - 1 < nbuckets) visit_bucket(z - 1);
                const size_t xstart = (z == 0) ? 1 : 0;
                for (size_t r = xstart; r < plane; ++r) d_fib[p_lo + r] = df_plane[r];
            }
        }

        // Exact Cauchy-Schwarz L1-diagonal upper bound (gamma = 1.0, zero power-iteration bloat).
        gamma_fib = 1.0;
        #pragma omp parallel for schedule(static)
        for (size_t i = 1; i < n_nodes; ++i) {
            const double d = d_reg[i] + d_fib[i];
            check(d > 0.0 && std::isfinite(d), "nonpositive coarse L1 diag");
            inv_diag[i] = 1.0 / d;
        }
        inv_diag[0] = 0.0;
    }

    // Separable 2-pass banded regularizer with preallocated thread-local buffers (zero alloc).
    void apply_reg(const double* xp, double* yp) const {
        const size_t nzl = shape[0], nyl = shape[1], nxl = shape[2];
        double* ra = reg_a.data();
        double* rb = reg_b.data();

        #pragma omp parallel
        {
            const size_t tid = static_cast<size_t>(omp_get_thread_num());
            double* mx_p = tl_mx.data() + tid * plane;
            double* kx_p = tl_kx.data() + tid * plane;
            #pragma omp for schedule(static)
            for (size_t z = 0; z < nzl; ++z) {
                const double* xz = xp + z * plane;
                for (size_t y = 0; y < nyl; ++y) {
                    const double* xr = xz + y * nxl;
                    double* mr = mx_p + y * nxl;
                    double* kr = kx_p + y * nxl;
                    for (size_t x = 0; x < nxl; ++x) {
                        const double* mb = bx.m.data() + x * 3;
                        double sm = mb[1] * xr[x];
                        if (x > 0) sm += mb[0] * xr[x - 1];
                        if (x + 1 < nxl) sm += mb[2] * xr[x + 1];
                        mr[x] = sm;
                        const double* kb = bx.k.data() + x * 5;
                        double sk = kb[2] * xr[x];
                        if (x >= 2) sk += kb[0] * xr[x - 2];
                        if (x >= 1) sk += kb[1] * xr[x - 1];
                        if (x + 1 < nxl) sk += kb[3] * xr[x + 1];
                        if (x + 2 < nxl) sk += kb[4] * xr[x + 2];
                        kr[x] = sk;
                    }
                }
                double* raz = ra + z * plane;
                double* rbz = rb + z * plane;
                for (size_t y = 0; y < nyl; ++y) {
                    const double* myb = by.m.data() + y * 3;
                    const double* kyb = by.k.data() + y * 5;
                    double* rad = raz + y * nxl;
                    double* rbd = rbz + y * nxl;
                    for (size_t x = 0; x < nxl; ++x) {
                        double sa = myb[1] * mx_p[y * nxl + x];
                        double sb = myb[1] * kx_p[y * nxl + x] + kyb[2] * mx_p[y * nxl + x];
                        if (y > 0) {
                            const double m0 = myb[0];
                            const size_t o1 = (y - 1) * nxl + x;
                            sa += m0 * mx_p[o1];
                            sb += m0 * kx_p[o1];
                        }
                        if (y + 1 < nyl) {
                            const double m2 = myb[2];
                            const size_t o1 = (y + 1) * nxl + x;
                            sa += m2 * mx_p[o1];
                            sb += m2 * kx_p[o1];
                        }
                        if (y >= 2) sb += kyb[0] * mx_p[(y - 2) * nxl + x];
                        if (y >= 1) sb += kyb[1] * mx_p[(y - 1) * nxl + x];
                        if (y + 1 < nyl) sb += kyb[3] * mx_p[(y + 1) * nxl + x];
                        if (y + 2 < nyl) sb += kyb[4] * mx_p[(y + 2) * nxl + x];
                        rad[x] = sa;
                        rbd[x] = sb;
                    }
                }
            }
        }

        #pragma omp parallel for schedule(static)
        for (size_t z = 0; z < nzl; ++z) {
            const double* mzb = bz.m.data() + z * 3;
            const double* kzb = bz.k.data() + z * 5;
            double* yz = yp + z * plane;
            const double* rb0 = rb + z * plane;
            const double* ra0 = ra + z * plane;
            for (size_t r = 0; r < plane; ++r) yz[r] = mzb[1] * rb0[r] + kzb[2] * ra0[r];
            if (z > 0) {
                const double m0 = mzb[0];
                const double* s = rb + (z - 1) * plane;
                for (size_t r = 0; r < plane; ++r) yz[r] += m0 * s[r];
            }
            if (z + 1 < nzl) {
                const double m2 = mzb[2];
                const double* s = rb + (z + 1) * plane;
                for (size_t r = 0; r < plane; ++r) yz[r] += m2 * s[r];
            }
            if (z >= 2) {
                const double k0 = kzb[0];
                const double* s = ra + (z - 2) * plane;
                for (size_t r = 0; r < plane; ++r) yz[r] += k0 * s[r];
            }
            if (z >= 1) {
                const double k1 = kzb[1];
                const double* s = ra + (z - 1) * plane;
                for (size_t r = 0; r < plane; ++r) yz[r] += k1 * s[r];
            }
            if (z + 1 < nzl) {
                const double k3 = kzb[3];
                const double* s = ra + (z + 1) * plane;
                for (size_t r = 0; r < plane; ++r) yz[r] += k3 * s[r];
            }
            if (z + 2 < nzl) {
                const double k4 = kzb[4];
                const double* s = ra + (z + 2) * plane;
                for (size_t r = 0; r < plane; ++r) yz[r] += k4 * s[r];
            }
        }
        yp[0] = 0.0;
    }

    void apply_fibres_add(const FastOperator& op, const double* xp, double* yp,
                          std::vector<double>& f_buf) const {
        if (use_fibre_csr) {
            const size_t ntr = op.ntraces;
            const int* gp = G_ptr.data();
            const int* gi = G_idx.data();
            const double* gv = G_val.data();
            const double* tm = op.trace_mass.data();
            double* ga = g_alpha.data();
            #pragma omp parallel for schedule(static)
            for (size_t g = 0; g < ntr; ++g) {
                double s = 0.0;
                for (int p = gp[g]; p < gp[g + 1]; ++p) s += gv[p] * xp[gi[p]];
                ga[g] = (tm[g] > 0.0) ? (s / tm[g]) : 0.0;
            }
            const int* fo = F_csr.outerIndexPtr();
            const int* fi = F_csr.innerIndexPtr();
            const double* fv = F_csr.valuePtr();
            const int* gtp = GT_ptr.data();
            const int* gti = GT_idx.data();
            const double* gtv = GT_val.data();
            const size_t na = active_rows.size();
            const int* ar = active_rows.data();
            #pragma omp parallel for schedule(static)
            for (size_t ai = 0; ai < na; ++ai) {
                const int r = ar[ai];
                double s = 0.0;
                for (int p = fo[r]; p < fo[r + 1]; ++p) s += fv[p] * xp[fi[p]];
                for (int p = gtp[r]; p < gtp[r + 1]; ++p) s -= gtv[p] * ga[gti[p]];
                yp[r] += s;
            }
            yp[0] = 0.0;
            return;
        }

        const size_t nzl = shape[0], nyl = shape[1], nxl = shape[2];
        f_buf.resize(op.nverts);
        auto build_1d_sep = [](const std::vector<CoarseSolver::Interp1D>& cum, size_t start,
                               const double* wf, size_t nf, size_t& c0_out, double out[4]) -> size_t {
            c0_out = cum[start].c[0];
            const auto& last_ip = cum[start + nf - 1];
            const size_t c_last = last_ip.c[last_ip.len - 1];
            const size_t span = c_last - c0_out + 1;
            out[0] = 0.0; out[1] = 0.0; out[2] = 0.0; out[3] = 0.0;
            for (size_t s = 0; s < nf; ++s) {
                const auto& ip = cum[start + s];
                const double ws = wf[s];
                for (uint8_t m = 0; m < ip.len; ++m) out[ip.c[m] - c0_out] += ws * ip.w[m];
            }
            return span;
        };
        #pragma omp parallel
        {
            const size_t tid = static_cast<size_t>(omp_get_thread_num());
            double* s_loc = tl_s_loc.data() + tid * max_trace_len;
            double cwx[4], cwy[4], cwz[4];
            #pragma omp for schedule(dynamic, 64)
            for (size_t g = 0; g < op.ntraces; ++g) {
                const size_t v0 = op.trace_vptr[g], v1 = op.trace_vptr[g + 1];
                const size_t n = v1 - v0;
                double num = 0.0;
                for (size_t j = 0; j < n; ++j) {
                    const size_t v = v0 + j;
                    const VertexStencil& st = op.v_stencils[v];
                    const double tx = st.tx, ty = st.ty, tz = st.tz;
                    const double wx[3] = {0.5 * (0.5 - tx) * (0.5 - tx), 0.75 - tx * tx, 0.5 * (0.5 + tx) * (0.5 + tx)};
                    const double wy[3] = {0.5 * (0.5 - ty) * (0.5 - ty), 0.75 - ty * ty, 0.5 * (0.5 + ty) * (0.5 + ty)};
                    const double wz[2] = {1.0 - tz, tz};
                    size_t cx0 = 0, cy0 = 0, cz0 = 0;
                    const size_t nx_span = build_1d_sep(cum_ix, st_fx(st), wx, 3, cx0, cwx);
                    const size_t ny_span = build_1d_sep(cum_iy, st_fy(st), wy, 3, cy0, cwy);
                    const size_t nz_span = build_1d_sep(cum_iz, st_fz(st), wz, 2, cz0, cwz);
                    const double* p0 = xp + (cz0 * nyl + cy0) * nxl + cx0;
                    double s = 0.0;
                    for (size_t ky = 0; ky < ny_span; ++ky) {
                        const double* r0 = p0 + ky * nxl;
                        double row_s = 0.0;
                        for (size_t kx = 0; kx < nx_span; ++kx) row_s += cwx[kx] * r0[kx];
                        s += (cwz[0] * cwy[ky]) * row_s;
                    }
                    if (nz_span == 2 && cwz[1] != 0.0) {
                        const double* p1 = p0 + plane;
                        double s1 = 0.0;
                        for (size_t ky = 0; ky < ny_span; ++ky) {
                            const double* r1 = p1 + ky * nxl;
                            double row_s = 0.0;
                            for (size_t kx = 0; kx < nx_span; ++kx) row_s += cwx[kx] * r1[kx];
                            s1 += cwy[ky] * row_s;
                        }
                        s += cwz[1] * s1;
                    }
                    s_loc[j] = s;
                    num += op.v_mass[v] * s;
                }
                const double mu = (op.trace_mass[g] > 0.0) ? (num / op.trace_mass[g]) : 0.0;
                for (size_t j = 0; j < n; ++j)
                    f_buf[v0 + j] = op.v_mass[v0 + j] * (s_loc[j] - mu);
                for (size_t j = 1; j < n; ++j) {
                    const size_t v = v0 + j;
                    if (op.e_w[v] > 0.0) {
                        const double flux = op.e_w[v] * (s_loc[j] - s_loc[j - 1]);
                        f_buf[v] += flux;
                        f_buf[v - 1] -= flux;
                    }
                }
            }
        }
        #pragma omp parallel
        {
            double cwx[4], cwy[4], cwz[4];
            #pragma omp for schedule(static)
            for (size_t z = 0; z < nzl; ++z) {
                auto scatter_bucket = [&](size_t zb) {
                    for (size_t bi = cz_vptr[zb]; bi < cz_vptr[zb + 1]; ++bi) {
                        const uint32_t v = cz_vlist[bi];
                        const double fv = f_buf[v];
                        if (fv == 0.0) continue;
                        const VertexStencil& st = op.v_stencils[v];
                        const double tz = st.tz;
                        const double wz[2] = {1.0 - tz, tz};
                        size_t cz0 = 0;
                        const size_t nz_span = build_1d_sep(cum_iz, st_fz(st), wz, 2, cz0, cwz);
                        const size_t dz = z - cz0;
                        if (dz >= nz_span) continue;
                        const double fzw = cwz[dz] * fv;
                        if (fzw == 0.0) continue;
                        const double tx = st.tx, ty = st.ty;
                        const double wx[3] = {0.5 * (0.5 - tx) * (0.5 - tx), 0.75 - tx * tx, 0.5 * (0.5 + tx) * (0.5 + tx)};
                        const double wy[3] = {0.5 * (0.5 - ty) * (0.5 - ty), 0.75 - ty * ty, 0.5 * (0.5 + ty) * (0.5 + ty)};
                        size_t cx0 = 0, cy0 = 0;
                        const size_t nx_span = build_1d_sep(cum_ix, st_fx(st), wx, 3, cx0, cwx);
                        const size_t ny_span = build_1d_sep(cum_iy, st_fy(st), wy, 3, cy0, cwy);
                        double* dst0 = yp + (z * nyl + cy0) * nxl + cx0;
                        for (size_t ky = 0; ky < ny_span; ++ky) {
                            const double yw = cwy[ky] * fzw;
                            double* dr = dst0 + ky * nxl;
                            for (size_t kx = 0; kx < nx_span; ++kx) dr[kx] += cwx[kx] * yw;
                        }
                    }
                };
                if (z < nbuckets) scatter_bucket(z);
                if (z > 0 && z - 1 < nbuckets) scatter_bucket(z - 1);
                if (z == 0) yp[0] = 0.0;
            }
        }
        yp[0] = 0.0;
    }

    void apply(const FastOperator& op, const double* xp, double* yp,
               std::vector<double>& f_buf) const {
        apply_reg(xp, yp);
        apply_fibres_add(op, xp, yp, f_buf);
    }

    // Fused X->Y restriction with preallocated thread-local 2D plane (zero alloc).
    template <typename Scalar>
    void restrict_from(const Scalar* src_all, double* dst_all) const {
        const size_t pnz = prev_shape[0], pny = prev_shape[1], pnx = prev_shape[2];
        const size_t pplane = pny * pnx;
        const size_t nzl = shape[0], nyl = shape[1], nxl = shape[2];
        const size_t bx_stride = pny * nxl;
        double* bxy = buf_xy.data();

        #pragma omp parallel
        {
            const size_t tid = static_cast<size_t>(omp_get_thread_num());
            double* bx_loc = tl_bx.data() + tid * bx_stride;
            #pragma omp for schedule(static)
            for (size_t z = 0; z < pnz; ++z) {
                for (size_t y = 0; y < pny; ++y) {
                    const Scalar* sr = src_all + z * pplane + y * pnx;
                    double* dr = bx_loc + y * nxl;
                    std::fill_n(dr, nxl, 0.0);
                    const size_t x0 = (z == 0 && y == 0) ? 1 : 0;
                    for (size_t x = x0; x < pnx; ++x) {
                        const double v = double(sr[x]);
                        if (v == 0.0) continue;
                        const auto& px = step_ix[x];
                        for (uint8_t m = 0; m < px.len; ++m) dr[px.c[m]] += v * px.w[m];
                    }
                }
                double* dz = bxy + z * nyl * nxl;
                std::fill_n(dz, nyl * nxl, 0.0);
                for (size_t y = 0; y < pny; ++y) {
                    const double* sr = bx_loc + y * nxl;
                    const auto& py = step_iy[y];
                    for (uint8_t m = 0; m < py.len; ++m) {
                        double* dr = dz + py.c[m] * nxl;
                        const double wy = py.w[m];
                        for (size_t xc = 0; xc < nxl; ++xc) dr[xc] += sr[xc] * wy;
                    }
                }
            }
        }

        #pragma omp parallel for collapse(2) schedule(static)
        for (size_t zc = 0; zc < nzl; ++zc) {
            for (size_t yc = 0; yc < nyl; ++yc) {
                double* dr = dst_all + (zc * nyl + yc) * nxl;
                std::fill_n(dr, nxl, 0.0);
                for (size_t s = 0; s < step_z_src[zc].size(); ++s) {
                    const double* sr = bxy + (step_z_src[zc][s] * nyl + yc) * nxl;
                    const double wz = step_z_wt[zc][s];
                    for (size_t xc = 0; xc < nxl; ++xc) dr[xc] += sr[xc] * wz;
                }
            }
        }
        dst_all[0] = 0.0;
    }

    // Fused Z prolongation followed by Y->X with preallocated thread-local 2D plane (zero alloc).
    template <typename Scalar>
    void prolong_add_to(const double* src_c, Scalar* dst_f) const {
        const size_t pnz = prev_shape[0], pny = prev_shape[1], pnx = prev_shape[2];
        const size_t pplane = pny * pnx;
        const size_t nyl = shape[1], nxl = shape[2];
        const size_t bx_stride = pny * nxl;
        double* bxy = buf_xy.data();

        #pragma omp parallel
        {
            const size_t tid = static_cast<size_t>(omp_get_thread_num());
            double* bx_loc = tl_bx.data() + tid * bx_stride;
            #pragma omp for schedule(static)
            for (size_t z = 0; z < pnz; ++z) {
                const auto& pz = step_iz[z];
                double* dz = bxy + z * nyl * nxl;
                for (size_t yc = 0; yc < nyl; ++yc) {
                    double* dr = dz + yc * nxl;
                    for (size_t xc = 0; xc < nxl; ++xc) {
                        double s = 0.0;
                        for (uint8_t m = 0; m < pz.len; ++m) {
                            const size_t c = (pz.c[m] * nyl + yc) * nxl + xc;
                            if (c) s += pz.w[m] * src_c[c];
                        }
                        dr[xc] = s;
                    }
                }
                for (size_t y = 0; y < pny; ++y) {
                    const auto& py = step_iy[y];
                    double* dr = bx_loc + y * nxl;
                    for (size_t xc = 0; xc < nxl; ++xc) {
                        double s = 0.0;
                        for (uint8_t m = 0; m < py.len; ++m)
                            s += py.w[m] * dz[py.c[m] * nxl + xc];
                        dr[xc] = s;
                    }
                }
                for (size_t y = 0; y < pny; ++y) {
                    const double* sr = bx_loc + y * nxl;
                    Scalar* df = dst_f + z * pplane + y * pnx;
                    const size_t x0 = (z == 0 && y == 0) ? 1 : 0;
                    for (size_t x = x0; x < pnx; ++x) {
                        const auto& px = step_ix[x];
                        double s = 0.0;
                        for (uint8_t m = 0; m < px.len; ++m) s += px.w[m] * sr[px.c[m]];
                        df[x] = static_cast<Scalar>(double(df[x]) + s);
                    }
                }
            }
        }
        dst_f[0] = Scalar(0);
    }
};

// Sheet-Aggregate Algebraic Coarse Solver strictly on raw_seen.
// Never crosses unseen gaps between adjacent papyrus wraps.
struct SheetAggSolver {
    size_t n_agg = 0, n_total = 0, nthreads = 1;
    std::vector<uint64_t> seen_glob;
    std::vector<uint32_t> seen_agg;
    std::unique_ptr<Cholmod> llt;
    std::vector<int32_t> saved_agg_id;   // kept only when Huber refresh needs refactoring
    mutable Dense ra_buf, ua_buf;
    mutable std::vector<double> tl_ra;

    SheetAggSolver(const FastOperator& op, const std::vector<uint8_t>& raw_seen,
                   double agg_radius_vox, bool keep_agg_id) {
        check(agg_radius_vox > 0.0 && std::isfinite(agg_radius_vox), "invalid agg_radius_vox");
        const size_t nz = op.shape[0], ny = op.shape[1], nx = op.shape[2];
        const size_t plane = op.plane, nodes = op.nodes;
        const double R2 = agg_radius_vox * agg_radius_vox;

        // Pass 1: Trace-core-respecting sheet aggregation (O(nverts)).
        std::vector<int32_t> core_agg(nodes, -1);
        std::vector<int32_t> vert_agg(op.nverts, -1);
        std::vector<Vec> agg_center;
        agg_center.reserve(std::max<size_t>(1024, op.nverts / 32));
        uint64_t idx[18];
        double wt[18];

        auto dist2_vox = [](const Vec& a, const Vec& b) -> double {
            const double dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
            return dx * dx + dy * dy + dz * dz;
        };

        for (size_t g = 0; g < op.ntraces; ++g) {
            const size_t v0 = op.trace_vptr[g], v1 = op.trace_vptr[g + 1];
            for (size_t v = v0; v < v1; ++v) {
                const auto& st = op.v_stencils[v];
                const size_t fz = st_fz(st);
                const size_t fy = st_fy(st);
                const size_t fx = st_fx(st);
                const Vec pv{double(fx + 1) + st.tx, double(fy + 1) + st.ty, double(fz) + st.tz};
                const size_t len = eval_basis_18(st, nx, plane, idx, wt);
                uint64_t p_node = 0;
                double max_w = -1.0;
                for (size_t k = 0; k < len; ++k) {
                    if (idx[k] != 0 && wt[k] > max_w) { max_w = wt[k]; p_node = idx[k]; }
                }
                int32_t aid = -1;
                if (p_node != 0 && core_agg[p_node] >= 0 &&
                    dist2_vox(pv, agg_center[static_cast<size_t>(core_agg[p_node])]) <= R2) {
                    aid = core_agg[p_node];
                } else if (v > v0 && vert_agg[v - 1] >= 0 &&
                           dist2_vox(pv, agg_center[static_cast<size_t>(vert_agg[v - 1])]) <= R2) {
                    aid = vert_agg[v - 1];
                } else {
                    aid = static_cast<int32_t>(agg_center.size());
                    agg_center.push_back(pv);
                }
                vert_agg[v] = aid;
                for (size_t k = 0; k < len; ++k) {
                    const uint64_t col = idx[k];
                    if (col != 0 && wt[k] >= 0.12 && core_agg[col] < 0)
                        core_agg[col] = aid;
                }
            }
        }
        agg_center.clear();
        agg_center.shrink_to_fit();

        // Pass 2: Assign every seen node i != 0 to its best aggregate (quantized uint8_t saves 3 B/node).
        std::vector<int32_t> agg_id = std::move(core_agg);
        std::vector<uint8_t> best_w(nodes, 0);
        for (size_t v = 0; v < op.nverts; ++v) {
            const int32_t aid = vert_agg[v];
            if (aid < 0) continue;
            const size_t len = eval_basis_18(op.v_stencils[v], nx, plane, idx, wt);
            for (size_t k = 0; k < len; ++k) {
                const uint64_t col = idx[k];
                if (col != 0 && wt[k] > 0.0) {
                    const uint8_t qw = static_cast<uint8_t>(std::max(1, std::min(255, static_cast<int>(std::lround(wt[k] * 255.0)))));
                    if (agg_id[col] < 0 || qw > best_w[col]) {
                        if (best_w[col] == 0 && agg_id[col] >= 0) continue;   // preserve core assignment
                        best_w[col] = qw;
                        agg_id[col] = aid;
                    }
                }
            }
        }
        best_w.clear();
        best_w.shrink_to_fit();
        vert_agg.clear();
        vert_agg.shrink_to_fit();

        // Compact non-empty aggregate IDs to [0, n_agg) and build (seen_glob, seen_agg).
        int32_t max_aid = -1;
        for (size_t i = 1; i < nodes; ++i)
            if (raw_seen[i]) {
                check(agg_id[i] >= 0, "unassigned seen node in SheetAggSolver");
                max_aid = std::max(max_aid, agg_id[i]);
            }
        std::vector<int32_t> remap(static_cast<size_t>(std::max<int32_t>(0, max_aid + 1)), -1);
        size_t n_seen = 0;
        for (size_t i = 1; i < nodes; ++i) {
            if (!raw_seen[i]) { agg_id[i] = -1; continue; }
            int32_t& r = remap[static_cast<size_t>(agg_id[i])];
            if (r < 0) r = static_cast<int32_t>(n_agg++);
            agg_id[i] = r;
            ++n_seen;
        }
        agg_id[0] = -1;
        seen_glob.reserve(n_seen);
        seen_agg.reserve(n_seen);
        for (size_t i = 1; i < nodes; ++i) {
            if (raw_seen[i]) {
                seen_glob.push_back(static_cast<uint64_t>(i));
                seen_agg.push_back(static_cast<uint32_t>(agg_id[i]));
            }
        }
        (void)nz; (void)ny;
        n_total = n_agg + op.ntraces;
        nthreads = static_cast<size_t>(std::max(1, omp_get_max_threads()));
        ra_buf = Dense::Zero(static_cast<Eigen::Index>(n_total));
        ua_buf = Dense::Zero(static_cast<Eigen::Index>(n_total));
        if (n_agg <= 262144) tl_ra.assign(nthreads * n_agg, 0.0);
        assemble_and_factor(op, agg_id);
        if (keep_agg_id) saved_agg_id = std::move(agg_id);
        else { agg_id.clear(); agg_id.shrink_to_fit(); }
        trim_heap();
    }

    void refresh_numeric(const FastOperator& op) {
        check(!saved_agg_id.empty(), "SheetAggSolver refresh requires saved_agg_id");
        assemble_and_factor(op, saved_agg_id);
    }

    void assemble_and_factor(const FastOperator& op, const std::vector<int32_t>& agg_id) {
        if (n_agg == 0) { llt.reset(); return; }
        const size_t nz = op.shape[0], ny = op.shape[1], nx = op.shape[2];
        const size_t plane = op.plane;
        constexpr size_t flush_limit = 4000000;
        Matrix A_agg(static_cast<Eigen::Index>(n_total), static_cast<Eigen::Index>(n_total));
        {
            std::vector<Triplet> trips;
            trips.reserve(std::min<size_t>(flush_limit + 4096, n_total * 32 + 4096));
            auto flush = [&] {
                if (trips.empty()) return;
                Matrix part(static_cast<Eigen::Index>(n_total), static_cast<Eigen::Index>(n_total));
                part.setFromTriplets(trips.begin(), trips.end());
                A_agg += part;
                trips.clear();
            };
            auto add_merged_3 = [&](int32_t a0, int32_t a1, int32_t a2, double w) {
                std::pair<int, double> t[3];
                size_t m = 0;
                auto push = [&](int32_t a, double c) {
                    if (a < 0) return;
                    for (size_t i = 0; i < m; ++i)
                        if (t[i].first == a) { t[i].second += c; return; }
                    t[m++] = {a, c};
                };
                push(a0, 1.0);
                push(a1, -2.0);
                push(a2, 1.0);
                for (size_t i = 0; i < m; ++i) {
                    if (t[i].second == 0.0) continue;
                    for (size_t j = 0; j <= i; ++j) {
                        if (t[j].second == 0.0) continue;
                        trips.emplace_back(std::max(t[i].first, t[j].first),
                                           std::min(t[i].first, t[j].first),
                                           w * t[i].second * t[j].second);
                    }
                }
                if (trips.size() >= flush_limit) flush();
            };
            auto add_merged_2 = [&](int32_t a0, int32_t a1, double w) {
                if (a0 == a1) return;
                if (a0 >= 0) trips.emplace_back(a0, a0, w);
                if (a1 >= 0) trips.emplace_back(a1, a1, w);
                if (a0 >= 0 && a1 >= 0)
                    trips.emplace_back(std::max(a0, a1), std::min(a0, a1), -w);
                if (trips.size() >= flush_limit) flush();
            };

            const int32_t* ap = agg_id.data();
            if (nx >= 3) {
                for (size_t z = 0; z < nz; ++z)
                    for (size_t y = 0; y < ny; ++y) {
                        const size_t rb = z * plane + y * nx;
                        for (size_t x = 1; x + 1 < nx; ++x)
                            add_merged_3(ap[rb + x - 1], ap[rb + x], ap[rb + x + 1], op.lambda);
                    }
            }
            if (ny >= 3) {
                for (size_t z = 0; z < nz; ++z)
                    for (size_t y = 1; y + 1 < ny; ++y) {
                        const size_t rb = z * plane + y * nx;
                        for (size_t x = 0; x < nx; ++x)
                            add_merged_3(ap[rb + x - nx], ap[rb + x], ap[rb + x + nx], op.lambda);
                    }
            }
            if (nz >= 3) {
                for (size_t z = 1; z + 1 < nz; ++z)
                    for (size_t y = 0; y < ny; ++y) {
                        const size_t rb = z * plane + y * nx;
                        for (size_t x = 0; x < nx; ++x)
                            add_merged_3(ap[rb + x - plane], ap[rb + x], ap[rb + x + plane], op.lambda);
                    }
            }
            for (size_t z = 0; z < nz; ++z)
                for (size_t y = 0; y < ny; ++y) {
                    const size_t rb = z * plane + y * nx;
                    for (size_t x = 0; x < nx; ++x) {
                        const size_t i = rb + x;
                        const int32_t a0 = ap[i];
                        if (x + 1 < nx) add_merged_2(a0, ap[i + 1], op.floor_lam);
                        if (y + 1 < ny) add_merged_2(a0, ap[i + nx], op.floor_lam);
                        if (z + 1 < nz) add_merged_2(a0, ap[i + plane], op.floor_lam);
                    }
                }
            for (size_t g = 0; g < op.ntraces; ++g)
                trips.emplace_back(static_cast<int>(n_agg + g), static_cast<int>(n_agg + g),
                                   op.trace_mass[g] > 0.0 ? op.trace_mass[g] : 1.0);
            flush();
        }

        // Parallel fibre data restriction merging into A_agg under critical section.
        #pragma omp parallel
        {
            std::vector<Triplet> tloc;
            const size_t loc_flush = 1000000;
            tloc.reserve(loc_flush + 4096);
            auto flush_loc = [&] {
                if (tloc.empty()) return;
                Matrix tmp(static_cast<Eigen::Index>(n_total), static_cast<Eigen::Index>(n_total));
                tmp.setFromTriplets(tloc.begin(), tloc.end());
                #pragma omp critical(agg_merge)
                {
                    A_agg += tmp;
                }
                tloc.clear();
            };
            std::vector<std::pair<int, double>> cur_a, prev_a, diff_a;
            cur_a.reserve(24); prev_a.reserve(24); diff_a.reserve(32);
            uint64_t idx[18];
            double wt[18];
            const int32_t* ap = agg_id.data();

            #pragma omp for schedule(dynamic, 64)
            for (size_t g = 0; g < op.ntraces; ++g) {
                const int aux = static_cast<int>(n_agg + g);
                prev_a.clear();
                for (size_t v = op.trace_vptr[g]; v < op.trace_vptr[g + 1]; ++v) {
                    cur_a.clear();
                    const size_t len = eval_basis_18(op.v_stencils[v], nx, plane, idx, wt);
                    for (size_t k = 0; k < len; ++k) {
                        const int32_t a = ap[idx[k]];
                        if (a >= 0) cur_a.emplace_back(a, wt[k]);
                    }
                    std::sort(cur_a.begin(), cur_a.end(), [](auto a, auto b) { return a.first < b.first; });
                    size_t keep = 0;
                    for (size_t i = 0; i < cur_a.size();) {
                        size_t e = i + 1;
                        double s = cur_a[i].second;
                        while (e < cur_a.size() && cur_a[e].first == cur_a[i].first) s += cur_a[e++].second;
                        if (s != 0.0) cur_a[keep++] = {cur_a[i].first, s};
                        i = e;
                    }
                    cur_a.resize(keep);
                    if (!cur_a.empty()) {
                        const double mw = op.v_mass[v];
                        for (size_t i = 0; i < cur_a.size(); ++i) {
                            tloc.emplace_back(aux, cur_a[i].first, -mw * cur_a[i].second);
                            for (size_t j = 0; j <= i; ++j)
                                tloc.emplace_back(cur_a[i].first, cur_a[j].first,
                                                  mw * cur_a[i].second * cur_a[j].second);
                        }
                    }
                    if (op.e_w[v] > 0.0) {
                        diff_sorted_terms(cur_a, prev_a, diff_a);
                        const double ew = op.e_w[v];
                        for (size_t i = 0; i < diff_a.size(); ++i)
                            for (size_t j = 0; j <= i; ++j)
                                tloc.emplace_back(diff_a[i].first, diff_a[j].first,
                                                  ew * diff_a[i].second * diff_a[j].second);
                    }
                    prev_a.swap(cur_a);
                    if (tloc.size() >= loc_flush) {
                        compact_triplets(tloc);
                        if (tloc.size() >= loc_flush / 2) flush_loc();
                    }
                }
            }
            compact_triplets(tloc);
            flush_loc();
        }
        A_agg.makeCompressed();

        llt = std::make_unique<Cholmod>();
        llt->compute(A_agg);
        check(llt->info() == Eigen::Success, "SheetAggSolver cholmod factor failed");
        A_agg.resize(0, 0);
        A_agg.data().squeeze();
    }

    template <typename Scalar>
    void restrict_into(const Scalar* rp, Dense& ra_out) const {
        ra_out.setZero();
        double* rap = ra_out.data();
        const size_t ns = seen_glob.size();
        const uint64_t* sg = seen_glob.data();
        const uint32_t* sa = seen_agg.data();
        if (!tl_ra.empty() && n_agg > 0 && nthreads > 1) {
            #pragma omp parallel
            {
                const size_t tid = static_cast<size_t>(omp_get_thread_num());
                double* loc = tl_ra.data() + tid * n_agg;
                std::fill_n(loc, n_agg, 0.0);
                #pragma omp for schedule(static)
                for (size_t k = 0; k < ns; ++k) loc[sa[k]] += double(rp[sg[k]]);
            }
            #pragma omp parallel for schedule(static)
            for (size_t a = 0; a < n_agg; ++a) {
                double s = 0.0;
                for (size_t t = 0; t < nthreads; ++t) s += tl_ra[t * n_agg + a];
                rap[a] = s;
            }
        } else {
            for (size_t k = 0; k < ns; ++k) rap[sa[k]] += double(rp[sg[k]]);
        }
    }

    Dense restrict_vec(const double* rp) const {
        Dense ra = Dense::Zero(static_cast<Eigen::Index>(n_total));
        restrict_into(rp, ra);
        return ra;
    }

    template <typename Scalar>
    void prolong_add(const Dense& ua, Scalar* out) const {
        const double* uap = ua.data();
        const size_t ns = seen_glob.size();
        const uint64_t* sg = seen_glob.data();
        const uint32_t* sa = seen_agg.data();
        #pragma omp parallel for schedule(static)
        for (size_t k = 0; k < ns; ++k) out[sg[k]] = static_cast<Scalar>(double(out[sg[k]]) + uap[sa[k]]);
    }

    template <typename Scalar>
    void apply_add(const Scalar* rp, Scalar* out) const {
        if (!llt || n_agg == 0) return;
        restrict_into(rp, ra_buf);
        ua_buf.noalias() = llt->solve(ra_buf);
        check(llt->info() == Eigen::Success, "SheetAggSolver cholmod solve failed");
        prolong_add(ua_buf, out);
    }
};

struct HybridMGPrecond {
    const FastOperator* op_ptr = nullptr;
    const std::vector<uint8_t>* raw_seen_ptr = nullptr;
    size_t smooth_deg = 2;
    size_t l0_smooth_deg = 1;
    size_t first_stride = 2;
    size_t unseen_smooth_deg = 0;
    bool use_wcycle = true;
    bool verbose_timing = false;
    double coarse_fl = 0.0;
    double gamma_fib0 = 1.0;
    size_t nthreads = 1;
    std::vector<double> smooth_weights;
    std::vector<double> l0_smooth_weights;
    Eigen::VectorXf inv_diag0;
    bool use_mixed = true;
    std::unique_ptr<UnseenChebSmoother> unseen_cheb;
    std::vector<std::unique_ptr<MGLevel>> levels;
    std::unique_ptr<CoarseSolver> coarsest;
    std::vector<CoarseSolver::Interp1D> c_step_iz, c_step_iy, c_step_ix;
    std::vector<std::vector<size_t>> c_step_z_src;
    std::vector<std::vector<double>> c_step_z_wt;
    ShapeZYX c_prev_shape{};
    mutable std::vector<double> c_buf_xy, c_tl_bx, f_buf;
    mutable Dense c_r_buf, c_u_buf, tmp0;
    mutable Eigen::VectorXf tmp0_f;
    std::unique_ptr<SheetAggSolver> sheet_agg;
    mutable double t_l0_smooth = 0.0, t_l0_res = 0.0, t_l1_cycle = 0.0, t_agg = 0.0, t_coarsest = 0.0;
    mutable size_t n_calls = 0;

    void reset_timings() const {
        t_l0_smooth = t_l0_res = t_l1_cycle = t_agg = t_coarsest = 0.0;
        n_calls = 0;
    }

    void print_timings(std::ostream& os, const char* tag) const {
        const double den = n_calls ? double(n_calls) : 1.0;
        os << tag << " calls=" << n_calls
           << " ms_per_call(l0_smooth=" << (1e3 * t_l0_smooth / den)
           << " l0_res=" << (1e3 * t_l0_res / den)
           << " l1_cycle=" << (1e3 * t_l1_cycle / den)
           << " agg=" << (1e3 * t_agg / den)
           << " coarsest=" << (1e3 * t_coarsest / den)
           << " total=" << (1e3 * (t_l0_smooth + t_l0_res + t_l1_cycle + t_agg) / den)
           << ")" << std::endl;
    }

    static std::vector<double> build_cheb_weights(size_t nu) {
        check(nu >= 1, "mg_smooth must be >= 1");
        if (nu == 1) return {1.6};
        const double beta = 1.0;
        const double alpha = (nu == 2) ? 0.06 : 0.04;
        constexpr double pi = 3.14159265358979323846;
        std::vector<double> ws(nu);
        for (size_t j = 0; j < nu; ++j) {
            const double th = pi * (double(j) + 0.5) / double(nu);
            const double root = 0.5 * (beta + alpha) - 0.5 * (beta - alpha) * std::cos(th);
            ws[j] = 1.0 / root;
        }
        return ws;
    }

    // Single-pass Level-0 Cauchy-Schwarz L1-diagonal D_reg,L1 + D_fib,L1 in FP32 (zero d_reg/d_fib arrays).
    static Eigen::VectorXf build_l1_inv_diag_fine(const FastOperator& op,
                                                    const std::vector<uint8_t>& raw_seen,
                                                    double* gamma_out = nullptr) {
        const size_t nz = op.shape[0], ny = op.shape[1], nx = op.shape[2];
        const size_t plane = op.plane, nodes = op.nodes, nb = op.nbuckets;
        const double lam = op.lambda, fl = op.floor_lam, gl = op.gap_lam;
        const uint8_t* seen = (gl > 0.0) ? raw_seen.data() : nullptr;
        Eigen::VectorXf inv_d(static_cast<Eigen::Index>(nodes));
        float* idp = inv_d.data();

        auto diag_l1_1d = [lam, fl](size_t k, size_t W) -> double {
            double v = 0.0;
            if (W >= 3) {
                const double cnt = (k >= 2 ? 1.0 : 0.0)
                                 + (k >= 1 && k + 1 < W ? 2.0 : 0.0)
                                 + (k + 2 < W ? 1.0 : 0.0);
                v += 4.0 * lam * cnt;
            }
            if (k > 0) v += 2.0 * fl;
            if (k + 1 < W) v += 2.0 * fl;
            return v;
        };

        #pragma omp parallel
        {
            uint64_t idx[18], pidx[18];
            double wt[18], pwt[18];
            std::vector<double> df_plane(plane, 0.0);
            #pragma omp for schedule(static)
            for (size_t z = 0; z < nz; ++z) {
                const size_t p_lo = z * plane, p_hi = p_lo + plane;
                std::fill(df_plane.begin(), df_plane.end(), 0.0);
                const auto in_window = [&](size_t zb) -> bool {
                    return (z > 0 && zb == z - 1) || (z < nb && zb == z);
                };
                auto visit_bucket = [&](size_t zb) {
                    for (size_t bi = op.z_vptr[zb]; bi < op.z_vptr[zb + 1]; ++bi) {
                        const uint32_t v = op.z_vlist[bi];
                        const size_t len = eval_basis_18(op.v_stencils[v], nx, plane, idx, wt);
                        const double mw = op.v_mass[v];
                        if (mw > 0.0) {
                            for (size_t k = 0; k < len; ++k) {
                                const uint64_t col = idx[k];
                                if (col >= p_lo && col < p_hi && col != 0)
                                    df_plane[col - p_lo] += mw * wt[k];
                            }
                        }
                        if (op.e_w[v] > 0.0) {
                            const size_t plen = eval_basis_18(op.v_stencils[v - 1], nx, plane, pidx, pwt);
                            add_edge_l1_to_plane(pidx, pwt, plen, idx, wt, len, op.e_w[v], p_lo, p_hi, df_plane.data());
                        }
                        if (v + 1 < op.nverts && op.v_trace[v + 1] == op.v_trace[v] &&
                            op.e_w[v + 1] > 0.0 && !in_window(st_fz(op.v_stencils[v + 1]))) {
                            const size_t nlen = eval_basis_18(op.v_stencils[v + 1], nx, plane, pidx, pwt);
                            add_edge_l1_to_plane(idx, wt, len, pidx, pwt, nlen, op.e_w[v + 1], p_lo, p_hi, df_plane.data());
                        }
                    }
                };
                if (z < nb) visit_bucket(z);
                if (z > 0 && z - 1 < nb) visit_bucket(z - 1);

                const double dz = diag_l1_1d(z, nz);
                for (size_t y = 0; y < ny; ++y) {
                    const double dzy = dz + diag_l1_1d(y, ny);
                    const size_t rb = y * nx;
                    for (size_t x = 0; x < nx; ++x) {
                        const size_t r = rb + x;
                        const size_t i = p_lo + r;
                        if (i == 0) { idp[0] = 0.0f; continue; }
                        double d = dzy + diag_l1_1d(x, nx) + df_plane[r];
                        if (seen && !seen[i]) {
                            if (x > 0 && !seen[i - 1]) d += 2.0 * gl;
                            if (x + 1 < nx && !seen[i + 1]) d += 2.0 * gl;
                            if (y > 0 && !seen[i - nx]) d += 2.0 * gl;
                            if (y + 1 < ny && !seen[i + nx]) d += 2.0 * gl;
                            if (z > 0 && !seen[i - plane]) d += 2.0 * gl;
                            if (z + 1 < nz && !seen[i + plane]) d += 2.0 * gl;
                        }
                        if (op.spiral_lam > 0.0) {
                            if (x > 0) d += 2.0 * op.spiral_lam;
                            if (x + 1 < nx) d += 2.0 * op.spiral_lam;
                            if (y > 0) d += 2.0 * op.spiral_lam;
                            if (y + 1 < ny) d += 2.0 * op.spiral_lam;
                            if (op.spiral_nfield) {
                                if (z > 0) d += 2.0 * op.spiral_lam;
                                if (z + 1 < nz) d += 2.0 * op.spiral_lam;
                            }
                        }
                        check(d > 0.0 && std::isfinite(d), "nonpositive fine L1 diag");
                        idp[i] = static_cast<float>(1.0 / d);
                    }
                }
            }
        }

        if (gamma_out) *gamma_out = 1.0;
        idp[0] = 0.0f;
        return inv_d;
    }

    HybridMGPrecond(const FastOperator& op, const std::vector<uint8_t>& raw_seen,
                    size_t mg_smooth, size_t mg_coarse_max, double agg_radius_vox,
                    bool wcycle, bool keep_agg_id, bool verbose,
                    size_t mg_l0_smooth = 1, size_t mg_first_stride = 2,
                    size_t mg_unseen_smooth = 0, bool mixed_prec = false)
        : op_ptr(&op), raw_seen_ptr(&raw_seen), smooth_deg(mg_smooth),
          l0_smooth_deg(mg_l0_smooth), first_stride(mg_first_stride),
          unseen_smooth_deg(mg_unseen_smooth),
          use_wcycle(wcycle), verbose_timing(verbose),
          coarse_fl(op.floor_lam + op.gap_lam + op.spiral_lam),
          nthreads(static_cast<size_t>(std::max(1, omp_get_max_threads()))),
          smooth_weights(build_cheb_weights(mg_smooth)),
          l0_smooth_weights(l0_smooth_deg > 0 ? build_cheb_weights(l0_smooth_deg) : std::vector<double>{}),
          use_mixed(mixed_prec) {
        check(mg_coarse_max >= 64, "mg_coarse_max must be >= 64");
        check(first_stride >= 2, "mg_first_stride must be >= 2");
        inv_diag0 = build_l1_inv_diag_fine(op, raw_seen, &gamma_fib0);
        if (verbose)
            std::cerr << "mg level=0 gamma_fib=" << gamma_fib0
                      << " cycle=" << (use_wcycle ? "w" : "v")
                      << " smooth=" << smooth_deg
                      << " l0_smooth=" << l0_smooth_deg
                      << " first_stride=" << first_stride
                      << " unseen_smooth=" << unseen_smooth_deg
                      << " mixed=" << (use_mixed ? 1 : 0)
                      << " live_rss_mb=" << live_rss_mb() << std::endl;
        if (l0_smooth_deg > 0) {
            if (use_mixed) {
                tmp0_f.resize(static_cast<Eigen::Index>(op.nodes));
                par_zero_f32(tmp0_f.data(), op.nodes);
            } else {
                tmp0.resize(static_cast<Eigen::Index>(op.nodes));
                par_zero(tmp0.data(), op.nodes);
            }
        } else if (unseen_smooth_deg > 0) {
            unseen_cheb = std::make_unique<UnseenChebSmoother>(
                op.shape, raw_seen, op.lambda, op.floor_lam, op.gap_lam, unseen_smooth_deg);
            if (verbose)
                std::cerr << "mg unseen_cheb K=" << unseen_smooth_deg
                          << " live_rss_mb=" << live_rss_mb() << std::endl;
        }
        f_buf.reserve(op.nverts);

        // Build nested fine-grid coordinate axes (always at least 1 coarse level).
        std::vector<size_t> az(op.shape[0]), ay(op.shape[1]), ax(op.shape[2]);
        std::iota(az.begin(), az.end(), 0);
        std::iota(ay.begin(), ay.end(), 0);
        std::iota(ax.begin(), ax.end(), 0);
        ShapeZYX prev_sh = op.shape;
        std::vector<size_t> prev_az = az, prev_ay = ay, prev_ax = ax;

        auto coarsen_coords = [](const std::vector<size_t>& coords, size_t factor) {
            if (factor <= 1 || coords.size() <= 2) return coords;
            const auto sub = CoarseSolver::build_axis(coords.size(), factor);
            std::vector<size_t> out;
            out.reserve(sub.size());
            for (size_t i : sub) out.push_back(coords[i]);
            return out;
        };

        bool first_step = true;
        while (true) {
            const size_t fxy = first_step ? first_stride : 2;
            const size_t fz = (prev_az.size() >= 7)
                                ? (first_step ? std::min<size_t>(4, first_stride) : 2)
                                : 1;
            first_step = false;
            const auto next_az = coarsen_coords(prev_az, fz);
            const auto next_ay = coarsen_coords(prev_ay, fxy);
            const auto next_ax = coarsen_coords(prev_ax, fxy);
            const size_t next_nodes = next_az.size() * next_ay.size() * next_ax.size();
            const bool no_progress = (next_nodes == prev_az.size() * prev_ay.size() * prev_ax.size());
            if (next_nodes <= mg_coarse_max || no_progress) {
                // Build coarsest level with exact nested cum_iz/iy/ix.
                std::vector<size_t> f0z(op.shape[0]), f0y(op.shape[1]), f0x(op.shape[2]);
                std::iota(f0z.begin(), f0z.end(), 0);
                std::iota(f0y.begin(), f0y.end(), 0);
                std::iota(f0x.begin(), f0x.end(), 0);
                const auto c_iz = CoarseSolver::build_interp_p1_coords(f0z, next_az);
                const auto c_iy = CoarseSolver::build_interp_p1_coords(f0y, next_ay);
                const auto c_ix = CoarseSolver::build_interp_p1_coords(f0x, next_ax);
                const ShapeZYX csh{next_az.size(), next_ay.size(), next_ax.size()};
                coarsest = std::make_unique<CoarseSolver>(op, csh, c_iz, c_iy, c_ix, coarse_fl);
                c_prev_shape = prev_sh;
                c_step_iz = CoarseSolver::build_interp_p1_coords(prev_az, next_az);
                c_step_iy = CoarseSolver::build_interp_p1_coords(prev_ay, next_ay);
                c_step_ix = CoarseSolver::build_interp_p1_coords(prev_ax, next_ax);
                c_step_z_src.assign(csh[0], {});
                c_step_z_wt.assign(csh[0], {});
                for (size_t z = 0; z < prev_az.size(); ++z) {
                    const auto& pz = c_step_iz[z];
                    for (uint8_t m = 0; m < pz.len; ++m) {
                        c_step_z_src[pz.c[m]].push_back(z);
                        c_step_z_wt[pz.c[m]].push_back(pz.w[m]);
                    }
                }
                c_buf_xy.assign(prev_sh[0] * csh[1] * csh[2], 0.0);
                c_tl_bx.assign(nthreads * prev_sh[1] * csh[2], 0.0);
                c_r_buf.resize(static_cast<Eigen::Index>(coarsest->n_total));
                c_u_buf.resize(static_cast<Eigen::Index>(coarsest->n_total));
                break;
            }
            auto lvl = std::make_unique<MGLevel>();
            lvl->build_geometry(op, prev_sh, prev_az, prev_ay, prev_ax,
                                next_az, next_ay, next_ax, coarse_fl);
            if (verbose)
                std::cerr << "mg level=" << (levels.size() + 1)
                          << " shape=" << lvl->shape[0] << "x" << lvl->shape[1] << "x" << lvl->shape[2]
                          << " nodes=" << lvl->n_nodes
                          << " csr=" << (lvl->use_fibre_csr ? 1 : 0)
                          << " gamma_fib=" << lvl->gamma_fib
                          << " live_rss_mb=" << live_rss_mb() << std::endl;
            prev_sh = lvl->shape;
            prev_az = next_az; prev_ay = next_ay; prev_ax = next_ax;
            levels.push_back(std::move(lvl));
        }

        if (verbose)
            std::cerr << "mg coarsest=" << coarsest->coarse_shape[0] << "x"
                      << coarsest->coarse_shape[1] << "x" << coarsest->coarse_shape[2]
                      << " nodes=" << coarsest->n_coarse
                      << " live_rss_mb=" << live_rss_mb() << " peak_rss_mb=" << peak_rss_mb() << std::endl;

        if (agg_radius_vox > 0.0) {
            const auto ta0 = std::chrono::steady_clock::now();
            sheet_agg = std::make_unique<SheetAggSolver>(op, raw_seen, agg_radius_vox, keep_agg_id);
            if (verbose)
                std::cerr << "mg sheet_agg radius=" << agg_radius_vox
                          << " n_agg=" << sheet_agg->n_agg
                          << " seen=" << sheet_agg->seen_glob.size()
                          << " build_sec=" << std::chrono::duration<double>(std::chrono::steady_clock::now() - ta0).count()
                          << " live_rss_mb=" << live_rss_mb() << " peak_rss_mb=" << peak_rss_mb() << std::endl;
        }
        trim_heap();
    }

    void refresh_numeric(const FastOperator& op) {
        op_ptr = &op;
        inv_diag0 = build_l1_inv_diag_fine(op, *raw_seen_ptr, &gamma_fib0);
        for (auto& lvl : levels) {
            if (lvl->use_fibre_csr) lvl->build_fibre_csr(op);
            lvl->build_l1_inv_diag(op);
        }
        const auto c_iz = coarsest->iz;
        const auto c_iy = coarsest->iy;
        const auto c_ix = coarsest->ix;
        const ShapeZYX csh = coarsest->coarse_shape;
        coarsest = std::make_unique<CoarseSolver>(op, csh, c_iz, c_iy, c_ix, coarse_fl);
        if (sheet_agg) sheet_agg->refresh_numeric(op);
    }

    template <typename Scalar>
    void restrict_to_coarsest(const Scalar* src_all) const {
        const size_t pnz = c_prev_shape[0], pny = c_prev_shape[1], pnx = c_prev_shape[2];
        const size_t pplane = pny * pnx;
        const size_t nzc = coarsest->coarse_shape[0], nyc = coarsest->coarse_shape[1], nxc = coarsest->coarse_shape[2];
        const size_t bx_stride = pny * nxc;
        double* bxy = c_buf_xy.data();
        #pragma omp parallel
        {
            const size_t tid = static_cast<size_t>(omp_get_thread_num());
            double* bx_loc = c_tl_bx.data() + tid * bx_stride;
            #pragma omp for schedule(static)
            for (size_t z = 0; z < pnz; ++z) {
                for (size_t y = 0; y < pny; ++y) {
                    const Scalar* sr = src_all + z * pplane + y * pnx;
                    double* dr = bx_loc + y * nxc;
                    std::fill_n(dr, nxc, 0.0);
                    const size_t x0 = (z == 0 && y == 0) ? 1 : 0;
                    for (size_t x = x0; x < pnx; ++x) {
                        const double v = double(sr[x]);
                        if (v == 0.0) continue;
                        const auto& px = c_step_ix[x];
                        for (uint8_t m = 0; m < px.len; ++m) dr[px.c[m]] += v * px.w[m];
                    }
                }
                double* dz = bxy + z * nyc * nxc;
                std::fill_n(dz, nyc * nxc, 0.0);
                for (size_t y = 0; y < pny; ++y) {
                    const double* sr = bx_loc + y * nxc;
                    const auto& py = c_step_iy[y];
                    for (uint8_t m = 0; m < py.len; ++m) {
                        double* dr = dz + py.c[m] * nxc;
                        const double wy = py.w[m];
                        for (size_t xc = 0; xc < nxc; ++xc) dr[xc] += sr[xc] * wy;
                    }
                }
            }
        }
        c_r_buf.setZero();
        double* rcp = c_r_buf.data();
        #pragma omp parallel for collapse(2) schedule(static)
        for (size_t zc = 0; zc < nzc; ++zc) {
            for (size_t yc = 0; yc < nyc; ++yc) {
                const size_t base_c = (zc * nyc + yc) * nxc;
                for (size_t s = 0; s < c_step_z_src[zc].size(); ++s) {
                    const double* sr = bxy + (c_step_z_src[zc][s] * nyc + yc) * nxc;
                    const double wz = c_step_z_wt[zc][s];
                    for (size_t xc = 0; xc < nxc; ++xc) {
                        const size_t c = base_c + xc;
                        if (c) rcp[c - 1] += sr[xc] * wz;
                    }
                }
            }
        }
    }

    template <typename Scalar>
    void prolong_from_coarsest(const Dense& uc, Scalar* dst_f) const {
        const size_t pnz = c_prev_shape[0], pny = c_prev_shape[1], pnx = c_prev_shape[2];
        const size_t pplane = pny * pnx;
        const size_t nyc = coarsest->coarse_shape[1], nxc = coarsest->coarse_shape[2];
        const size_t bx_stride = pny * nxc;
        const double* ucp = uc.data();
        double* bxy = c_buf_xy.data();
        #pragma omp parallel
        {
            const size_t tid = static_cast<size_t>(omp_get_thread_num());
            double* bx_loc = c_tl_bx.data() + tid * bx_stride;
            #pragma omp for schedule(static)
            for (size_t z = 0; z < pnz; ++z) {
                const auto& pz = c_step_iz[z];
                double* dz = bxy + z * nyc * nxc;
                for (size_t yc = 0; yc < nyc; ++yc) {
                    double* dr = dz + yc * nxc;
                    for (size_t xc = 0; xc < nxc; ++xc) {
                        double s = 0.0;
                        for (uint8_t m = 0; m < pz.len; ++m) {
                            const size_t c = (pz.c[m] * nyc + yc) * nxc + xc;
                            if (c) s += pz.w[m] * ucp[c - 1];
                        }
                        dr[xc] = s;
                    }
                }
                for (size_t y = 0; y < pny; ++y) {
                    const auto& py = c_step_iy[y];
                    double* dr = bx_loc + y * nxc;
                    for (size_t xc = 0; xc < nxc; ++xc) {
                        double s = 0.0;
                        for (uint8_t m = 0; m < py.len; ++m)
                            s += py.w[m] * dz[py.c[m] * nxc + xc];
                        dr[xc] = s;
                    }
                }
                for (size_t y = 0; y < pny; ++y) {
                    const double* sr = bx_loc + y * nxc;
                    Scalar* df = dst_f + z * pplane + y * pnx;
                    const size_t x0 = (z == 0 && y == 0) ? 1 : 0;
                    for (size_t x = x0; x < pnx; ++x) {
                        const auto& px = c_step_ix[x];
                        double s = 0.0;
                        for (uint8_t m = 0; m < px.len; ++m) s += px.w[m] * sr[px.c[m]];
                        df[x] = static_cast<Scalar>(double(df[x]) + s);
                    }
                }
            }
        }
        dst_f[0] = Scalar(0);
    }

    void vcycle_coarse(size_t li, const double* rp, double* xp) const {
        const MGLevel& lvl = *levels[li];
        const size_t n = lvl.n_nodes;
        const double* id = lvl.inv_diag.data();
        double* tp = lvl.tmp_buf.data();

        // Pre-smooth (starting from x = 0).
        const double w0 = smooth_weights[0];
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) xp[i] = w0 * id[i] * rp[i];
        xp[0] = 0.0;
        for (size_t k = 1; k < smooth_deg; ++k) {
            lvl.apply(*op_ptr, xp, tp, f_buf);
            const double wk = smooth_weights[k];
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; ++i) xp[i] += wk * id[i] * (rp[i] - tp[i]);
            xp[0] = 0.0;
        }

        // Coarse residual.
        lvl.apply(*op_ptr, xp, tp, f_buf);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) tp[i] = rp[i] - tp[i];
        tp[0] = 0.0;

        // Coarse correction (symmetric 2-step W-cycle when recurse target is non-exact).
        if (li + 1 < levels.size()) {
            const MGLevel& nxt = *levels[li + 1];
            nxt.restrict_from(tp, nxt.r_buf.data());
            vcycle_coarse(li + 1, nxt.r_buf.data(), nxt.x_buf.data());
            nxt.prolong_add_to(nxt.x_buf.data(), xp);
            if (use_wcycle) {
                double* r2 = lvl.r2_buf.data();
                lvl.apply(*op_ptr, xp, r2, f_buf);
                #pragma omp parallel for schedule(static)
                for (size_t i = 0; i < n; ++i) r2[i] = rp[i] - r2[i];
                r2[0] = 0.0;
                nxt.restrict_from(r2, nxt.r_buf.data());
                vcycle_coarse(li + 1, nxt.r_buf.data(), nxt.x_buf.data());
                nxt.prolong_add_to(nxt.x_buf.data(), xp);
            }
        } else {
            const auto tc0 = std::chrono::steady_clock::now();
            restrict_to_coarsest(tp);
            c_u_buf.noalias() = coarsest->llt->solve(c_r_buf);
            check(coarsest->llt->info() == Eigen::Success, "mg coarsest solve failed");
            prolong_from_coarsest(c_u_buf, xp);
            t_coarsest += std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
        }

        // Post-smooth in reverse root order (exact adjoint symmetry).
        for (size_t step = smooth_deg; step-- > 0;) {
            lvl.apply(*op_ptr, xp, tp, f_buf);
            const double wk = smooth_weights[step];
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; ++i) xp[i] += wk * id[i] * (rp[i] - tp[i]);
            xp[0] = 0.0;
        }
    }

    void apply(const Dense& r, Dense& z_out) const {
        const size_t n = op_ptr->nodes;
        z_out.resize(static_cast<Eigen::Index>(n));
        const double* rp = r.data();
        double* xp = z_out.data();
        const float* id0 = inv_diag0.data();
        const auto now = [] { return std::chrono::steady_clock::now(); };

        if (l0_smooth_deg == 0) {
            // Additive Level 0: zero extra L0 matvecs and no tmp0 allocation.
            const auto t0 = now();
            if (unseen_cheb) {
                const uint8_t* seen = raw_seen_ptr->data();
                #pragma omp parallel for schedule(static)
                for (size_t i = 0; i < n; ++i)
                    xp[i] = seen[i] ? (static_cast<double>(id0[i]) * rp[i]) : 0.0;
                xp[0] = 0.0;
                unseen_cheb->apply_add(r, z_out);
            } else {
                #pragma omp parallel for schedule(static)
                for (size_t i = 0; i < n; ++i)
                    xp[i] = static_cast<double>(id0[i]) * rp[i];
                xp[0] = 0.0;
            }
            const auto t1 = now();
            t_l0_smooth += std::chrono::duration<double>(t1 - t0).count();

            if (!levels.empty()) {
                const MGLevel& l1 = *levels[0];
                l1.restrict_from(rp, l1.r_buf.data());
                vcycle_coarse(0, l1.r_buf.data(), l1.x_buf.data());
                l1.prolong_add_to(l1.x_buf.data(), xp);
            } else {
                const auto tc0 = now();
                restrict_to_coarsest(rp);
                c_u_buf.noalias() = coarsest->llt->solve(c_r_buf);
                check(coarsest->llt->info() == Eigen::Success, "mg coarsest solve failed");
                prolong_from_coarsest(c_u_buf, xp);
                t_coarsest += std::chrono::duration<double>(now() - tc0).count();
            }
            const auto t2 = now();
            t_l1_cycle += std::chrono::duration<double>(t2 - t1).count();

            if (sheet_agg) sheet_agg->apply_add(rp, xp);
            t_agg += std::chrono::duration<double>(now() - t2).count();
            xp[0] = 0.0;
            ++n_calls;
            if (verbose_timing && n_calls == 25) print_timings(std::cerr, "mg_timing");
            return;
        }

        if (static_cast<size_t>(tmp0.size()) != n) {
            tmp0.resize(static_cast<Eigen::Index>(n));
            par_zero(tmp0.data(), n);
        }
        double* tp = tmp0.data();

        // Pre-smooth on Level 0 (starting from x = 0).
        const auto t0 = now();
        const double w0 = l0_smooth_weights[0];
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) xp[i] = w0 * static_cast<double>(id0[i]) * rp[i];
        xp[0] = 0.0;
        for (size_t k = 1; k < l0_smooth_deg; ++k) {
            op_ptr->matvec(z_out, tmp0, f_buf);
            const double wk = l0_smooth_weights[k];
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; ++i) xp[i] += wk * static_cast<double>(id0[i]) * (rp[i] - tp[i]);
            xp[0] = 0.0;
        }
        const auto t1 = now();
        t_l0_smooth += std::chrono::duration<double>(t1 - t0).count();

        // Fine residual into tmp0.
        op_ptr->matvec(z_out, tmp0, f_buf);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) tp[i] = rp[i] - tp[i];
        tp[0] = 0.0;
        const auto t2 = now();
        t_l0_res += std::chrono::duration<double>(t2 - t1).count();

        // Coarse GMG correction + additive SheetAgg correction (zero extra fine matvec).
        if (!levels.empty()) {
            const MGLevel& l1 = *levels[0];
            l1.restrict_from(tp, l1.r_buf.data());
            vcycle_coarse(0, l1.r_buf.data(), l1.x_buf.data());
            l1.prolong_add_to(l1.x_buf.data(), xp);
        } else {
            const auto tc0 = now();
            restrict_to_coarsest(tp);
            c_u_buf.noalias() = coarsest->llt->solve(c_r_buf);
            check(coarsest->llt->info() == Eigen::Success, "mg coarsest solve failed");
            prolong_from_coarsest(c_u_buf, xp);
            t_coarsest += std::chrono::duration<double>(now() - tc0).count();
        }
        const auto t3 = now();
        t_l1_cycle += std::chrono::duration<double>(t3 - t2).count();

        if (sheet_agg) sheet_agg->apply_add(tp, xp);
        const auto t4 = now();
        t_agg += std::chrono::duration<double>(t4 - t3).count();

        // Post-smooth on Level 0 in reverse root order.
        for (size_t step = l0_smooth_deg; step-- > 0;) {
            op_ptr->matvec(z_out, tmp0, f_buf);
            const double wk = l0_smooth_weights[step];
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; ++i) xp[i] += wk * static_cast<double>(id0[i]) * (rp[i] - tp[i]);
            xp[0] = 0.0;
        }
        t_l0_smooth += std::chrono::duration<double>(now() - t4).count();
        ++n_calls;
        if (verbose_timing && n_calls == 25) print_timings(std::cerr, "mg_timing");
    }

    void apply_f32(const float* rp, float* xp) const {
        const size_t n = op_ptr->nodes;
        const float* id0 = inv_diag0.data();
        const auto now = [] { return std::chrono::steady_clock::now(); };

        if (l0_smooth_deg == 0) {
            const auto t0 = now();
            if (unseen_cheb) {
                const uint8_t* seen = raw_seen_ptr->data();
                #pragma omp parallel for schedule(static)
                for (size_t i = 0; i < n; ++i)
                    xp[i] = seen[i] ? (id0[i] * rp[i]) : 0.0f;
                xp[0] = 0.0f;
                unseen_cheb->apply_add_ptr(rp, xp);
            } else {
                #pragma omp parallel for schedule(static)
                for (size_t i = 0; i < n; ++i)
                    xp[i] = id0[i] * rp[i];
                xp[0] = 0.0f;
            }
            const auto t1 = now();
            t_l0_smooth += std::chrono::duration<double>(t1 - t0).count();

            if (!levels.empty()) {
                const MGLevel& l1 = *levels[0];
                l1.restrict_from(rp, l1.r_buf.data());
                vcycle_coarse(0, l1.r_buf.data(), l1.x_buf.data());
                l1.prolong_add_to(l1.x_buf.data(), xp);
            } else {
                const auto tc0 = now();
                restrict_to_coarsest(rp);
                c_u_buf.noalias() = coarsest->llt->solve(c_r_buf);
                check(coarsest->llt->info() == Eigen::Success, "mg coarsest solve failed");
                prolong_from_coarsest(c_u_buf, xp);
                t_coarsest += std::chrono::duration<double>(now() - tc0).count();
            }
            const auto t2 = now();
            t_l1_cycle += std::chrono::duration<double>(t2 - t1).count();

            if (sheet_agg) sheet_agg->apply_add(rp, xp);
            t_agg += std::chrono::duration<double>(now() - t2).count();
            xp[0] = 0.0f;
            ++n_calls;
            if (verbose_timing && n_calls == 25) print_timings(std::cerr, "mg_timing");
            return;
        }

        if (static_cast<size_t>(tmp0_f.size()) != n) {
            tmp0_f.resize(static_cast<Eigen::Index>(n));
            par_zero_f32(tmp0_f.data(), n);
        }
        float* tp = tmp0_f.data();
        const auto t0 = now();
        const double w0 = l0_smooth_weights[0];
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) xp[i] = static_cast<float>(w0 * double(id0[i]) * double(rp[i]));
        xp[0] = 0.0f;
        for (size_t k = 1; k < l0_smooth_deg; ++k) {
            op_ptr->matvec_f32(xp, tp, f_buf);
            const double wk = l0_smooth_weights[k];
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; ++i)
                xp[i] = static_cast<float>(double(xp[i]) + wk * double(id0[i]) * (double(rp[i]) - double(tp[i])));
            xp[0] = 0.0f;
        }
        const auto t1 = now();
        t_l0_smooth += std::chrono::duration<double>(t1 - t0).count();

        op_ptr->matvec_f32(xp, tp, f_buf);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) tp[i] = rp[i] - tp[i];
        tp[0] = 0.0f;
        const auto t2 = now();
        t_l0_res += std::chrono::duration<double>(t2 - t1).count();

        if (!levels.empty()) {
            const MGLevel& l1 = *levels[0];
            l1.restrict_from(tp, l1.r_buf.data());
            vcycle_coarse(0, l1.r_buf.data(), l1.x_buf.data());
            l1.prolong_add_to(l1.x_buf.data(), xp);
        } else {
            const auto tc0 = now();
            restrict_to_coarsest(tp);
            c_u_buf.noalias() = coarsest->llt->solve(c_r_buf);
            check(coarsest->llt->info() == Eigen::Success, "mg coarsest solve failed");
            prolong_from_coarsest(c_u_buf, xp);
            t_coarsest += std::chrono::duration<double>(now() - tc0).count();
        }
        const auto t3 = now();
        t_l1_cycle += std::chrono::duration<double>(t3 - t2).count();

        if (sheet_agg) sheet_agg->apply_add(tp, xp);
        const auto t4 = now();
        t_agg += std::chrono::duration<double>(t4 - t3).count();

        for (size_t step = l0_smooth_deg; step-- > 0;) {
            op_ptr->matvec_f32(xp, tp, f_buf);
            const double wk = l0_smooth_weights[step];
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; ++i)
                xp[i] = static_cast<float>(double(xp[i]) + wk * double(id0[i]) * (double(rp[i]) - double(tp[i])));
            xp[0] = 0.0f;
        }
        t_l0_smooth += std::chrono::duration<double>(now() - t4).count();
        ++n_calls;
        if (verbose_timing && n_calls == 25) print_timings(std::cerr, "mg_timing");
    }
};

struct SolveConfig {
    std::string solver = "mg";         // "mg" or "ribbon"
    std::string precision = "mixed";   // "mixed" (FP32 inner + FP64 defect) or "fp64"
    size_t mg_smooth = 2;
    size_t mg_l0_smooth = 1;
    size_t mg_first_stride = 2;
    size_t mg_coarse_max = 60000;
    bool mg_wcycle = false;
    double agg_radius = 0.0;           // 0 = disabled; >0 = voxel radius
    size_t factor_xy = 16;
    size_t factor_z = 4;
    size_t slab_z_width = 7;
    size_t tile_xy = 480;
    size_t tile_overlap = 32;
    size_t unseen_smooth = 2;
    std::string coarse_basis = "p1";   // "p1" or "b2"
    double gap_floor = 0.0;
    double spiral_w = 0.0;
    double spiral_pitch_um = 0.0;
    std::string spiral_normal = "circle";  // "circle" or "hv"
    const NormalField* nfield_ptr = nullptr;
    double huber_delta = 0.0;
    size_t irls_steps = 4;
    double rtol = 1e-11;
    size_t maxiter = 2500;
    bool verbose = false;
};

struct SolveResult {
    Dense full_sol;
    double rel_pcg = 0.0;
    double rel_ind = 0.0;
    size_t iters = 0;
    size_t z_slabs = 0;
    size_t tiles = 0;
    size_t tile_colors = 0;
    size_t mg_levels = 0;
    size_t agg_count = 0;
    size_t unseen_smooth = 0;
    size_t ribbon_nodes_sum = 0;
    size_t outer_solves = 0;
    double last_frac_v_down = 0.0;
    double last_frac_e_down = 0.0;
    double setup_sec = 0.0;
    double pcg_sec = 0.0;
    double verify_sec = 0.0;
};

struct LinearOut {
    Dense x;
    double rel_true = 0.0;
    size_t iters = 0;
    double pcg_sec = 0.0;
};

// OpenMP-parallel fused vector operations for PCG.
double omp_norm(const Dense& a) {
    const size_t n = static_cast<size_t>(a.size());
    const double* ap = a.data();
    double s2 = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:s2)
    for (size_t i = 0; i < n; ++i) s2 += ap[i] * ap[i];
    return std::sqrt(s2);
}

double omp_dot(const Dense& a, const Dense& b) {
    const size_t n = static_cast<size_t>(a.size());
    const double* ap = a.data();
    const double* bp = b.data();
    double s = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:s)
    for (size_t i = 0; i < n; ++i) s += ap[i] * bp[i];
    return s;
}

double omp_norm_f32(const float* a, size_t n) {
    double s2 = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:s2)
    for (size_t i = 0; i < n; ++i) {
        const double v = double(a[i]);
        s2 += v * v;
    }
    return std::sqrt(s2);
}

double omp_dot_f32(const float* a, const float* b, size_t n) {
    double s = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:s)
    for (size_t i = 0; i < n; ++i) s += double(a[i]) * double(b[i]);
    return s;
}

// Option A2 mixed-precision solver: FP32 inner PCG + FP32 L0 MG + streaming FP64 outer defect
// correction (zero double[N] residual vector; cuts working-set memory and DRAM traffic ~2x).
LinearOut solve_linear_mixed(FastOperator& op, const HybridMGPrecond& mg,
                             const Dense* rhs_opt, double rtol_or_abs,
                             bool is_rel, size_t maxiter, bool verbose,
                             const Dense* warm_start) {
    const auto t_pcg0 = std::chrono::steady_clock::now();
    const size_t n = op.nodes;
    Dense x(static_cast<Eigen::Index>(n));
    if (warm_start) {
        const double* wsp = warm_start->data();
        double* xp = x.data();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) xp[i] = wsp[i];
    } else {
        par_zero(x.data(), n);
    }
    x[0] = 0.0;

    Eigen::VectorXf dx_f(static_cast<Eigen::Index>(n));
    Eigen::VectorXf r_f(static_cast<Eigen::Index>(n));
    Eigen::VectorXf p_f(static_cast<Eigen::Index>(n));
    Eigen::VectorXf ap_f(static_cast<Eigen::Index>(n));
    par_zero_f32(dx_f.data(), n);
    par_zero_f32(r_f.data(), n);
    par_zero_f32(p_f.data(), n);
    par_zero_f32(ap_f.data(), n);

    std::vector<double> f_buf;
    double b_scale = 1.0;
    double abs_err = 0.0;
    double inv_scale = 1.0;
    if (!warm_start) {
        abs_err = rhs_opt ? op.residual_rhs_to_f32(*rhs_opt, nullptr, r_f.data(), 1.0, f_buf)
                          : op.residual_l2_to_f32(nullptr, r_f.data(), 1.0, f_buf);
        b_scale = std::max(1.0, abs_err);
    } else {
        b_scale = rhs_opt ? std::max(1.0, omp_norm(*rhs_opt))
                          : std::max(1.0, op.residual_l2_to_f32(nullptr, r_f.data(), 1.0, f_buf));
        abs_err = rhs_opt ? op.residual_rhs_to_f32(*rhs_opt, &x, r_f.data(), 1.0, f_buf)
                          : op.residual_l2_to_f32(&x, r_f.data(), 1.0, f_buf);
    }
    const double abs_tol = is_rel ? (rtol_or_abs * b_scale) : rtol_or_abs;

    size_t it_total = 0;
    constexpr size_t max_outer = 64;
    double inner_tol_floor = 3e-4;
    for (size_t outer = 0; outer < max_outer && abs_err > abs_tol && it_total < maxiter; ++outer) {
        const double r_f_norm = omp_norm_f32(r_f.data(), n);
        if (!(r_f_norm > 0.0) || !std::isfinite(r_f_norm)) break;
        const double inv_rn = 1.0 / r_f_norm;
        float* rp = r_f.data();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) rp[i] = static_cast<float>(double(rp[i]) * inv_rn);
        rp[0] = 0.0f;
        const double eff_scale = r_f_norm / inv_scale;

        par_zero_f32(dx_f.data(), n);
        const double inner_tol = std::max(inner_tol_floor, 0.2 * (abs_tol / abs_err));
        double inner_err = 1.0;

        float* dxp = dx_f.data();
        float* pp = p_f.data();
        float* app = ap_f.data();
        mg.apply_f32(rp, app);
        double rz = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:rz)
        for (size_t i = 0; i < n; ++i) {
            pp[i] = app[i];
            rz += double(rp[i]) * double(app[i]);
        }
        pp[0] = 0.0f;
        size_t inner_it = 0;
        if (std::isfinite(rz) && rz > 0.0) {
            for (; it_total < maxiter && inner_err > inner_tol; ++inner_it) {
                op.matvec_f32(pp, app, f_buf);
                const double pap = omp_dot_f32(pp, app, n);
                if (!(std::isfinite(pap) && pap > 0.0)) break;
                const double alpha = rz / pap;
                double s2 = 0.0;
                #pragma omp parallel for schedule(static) reduction(+:s2)
                for (size_t i = 0; i < n; ++i) {
                    dxp[i] = static_cast<float>(double(dxp[i]) + alpha * double(pp[i]));
                    const float rv = static_cast<float>(double(rp[i]) - alpha * double(app[i]));
                    rp[i] = rv;
                    s2 += i ? (double(rv) * double(rv)) : 0.0;
                }
                dxp[0] = 0.0f;
                rp[0] = 0.0f;
                inner_err = std::sqrt(s2);
                ++it_total;
                if (verbose && (it_total % 25 == 0 || inner_err <= inner_tol))
                    std::cerr << "pcg_f32 outer=" << outer << " iter=" << it_total
                              << " inner_rel=" << inner_err
                              << " est_rel=" << ((inner_err * abs_err) / b_scale)
                              << " live_rss_mb=" << live_rss_mb()
                              << " peak_rss_mb=" << peak_rss_mb() << std::endl;
                if (inner_err <= inner_tol || it_total >= maxiter) break;
                mg.apply_f32(rp, app);
                const double rz_new = omp_dot_f32(rp, app, n);
                if (!(std::isfinite(rz_new) && rz_new > 0.0)) break;
                const double beta = rz_new / rz;
                #pragma omp parallel for schedule(static)
                for (size_t i = 0; i < n; ++i)
                    pp[i] = static_cast<float>(double(app[i]) + beta * double(pp[i]));
                pp[0] = 0.0f;
                rz = rz_new;
            }
        }

        double* xp = x.data();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) xp[i] += eff_scale * double(dxp[i]);
        xp[0] = 0.0;

        const double prev_err = abs_err;
        inv_scale = (prev_err > 1e-30) ? (1.0 / prev_err) : 1.0;
        abs_err = rhs_opt ? op.residual_rhs_to_f32(*rhs_opt, &x, r_f.data(), inv_scale, f_buf)
                          : op.residual_l2_to_f32(&x, r_f.data(), inv_scale, f_buf);
        // Re-scale r_f cleanly only on extreme magnitude jumps (> 1e20x).
        if (abs_err > 0.0 && (abs_err < 1e-20 * prev_err || abs_err > 1e20 * prev_err)) {
            inv_scale = 1.0 / std::max(abs_err, 1e-30);
            abs_err = rhs_opt ? op.residual_rhs_to_f32(*rhs_opt, &x, r_f.data(), inv_scale, f_buf)
                              : op.residual_l2_to_f32(&x, r_f.data(), inv_scale, f_buf);
        }
        if (verbose)
            std::cerr << "mixed_outer=" << outer << " it_total=" << it_total
                      << " inner_it=" << inner_it << " rel_fp64=" << (abs_err / b_scale)
                      << " live_rss_mb=" << live_rss_mb() << " peak_rss_mb=" << peak_rss_mb() << std::endl;
        if (abs_err > 0.5 * prev_err && inner_tol_floor > 1e-4) inner_tol_floor = 1e-4;
    }

    const double rel_true = abs_err / b_scale;
    if (abs_err > std::max(abs_tol * 100.0, 1e-12 * b_scale)) {
        std::ostringstream oss;
        oss << "PCG(mixed) did not reach requested residual: it=" << it_total << "/" << maxiter
            << " rel_true=" << rel_true << " rel_tol=" << (abs_tol / b_scale);
        throw std::runtime_error(oss.str());
    }
    const auto t_pcg1 = std::chrono::steady_clock::now();
    return {std::move(x), rel_true, it_total,
            std::chrono::duration<double>(t_pcg1 - t_pcg0).count()};
}

template <typename ApplyPrecond, typename BuildRhs>
LinearOut solve_linear_cb(FastOperator& op, const ApplyPrecond& apply_precond,
                          const BuildRhs& build_rhs_fn, double rtol_or_abs,
                          bool is_rel, size_t maxiter, bool verbose,
                          const Dense* warm_start) {
    const auto t_pcg0 = std::chrono::steady_clock::now();
    const size_t n = op.nodes;
    Dense r = build_rhs_fn();
    const double b_scale = std::max(1.0, omp_norm(r));
    const double abs_tol = is_rel ? (rtol_or_abs * b_scale) : rtol_or_abs;

    Dense x(static_cast<Eigen::Index>(n));
    if (warm_start) {
        const double* wsp = warm_start->data();
        double* xp = x.data();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) xp[i] = wsp[i];
    } else {
        par_zero(x.data(), n);
    }
    x[0] = 0.0;
    Dense p(static_cast<Eigen::Index>(n)), ap(static_cast<Eigen::Index>(n));
    par_zero(p.data(), n);
    par_zero(ap.data(), n);
    std::vector<double> f_buf;
    if (warm_start) {
        op.matvec(x, ap, f_buf);
        double* rp = r.data();
        const double* app = ap.data();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) rp[i] -= app[i];
        rp[0] = 0.0;
    }

    double abs_err = omp_norm(r);
    size_t it = 0;
    if (abs_err > abs_tol) {
        apply_precond(r, ap);
        double* pp = p.data();
        const double* app = ap.data();
        const double* rp = r.data();
        double rz = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:rz)
        for (size_t i = 0; i < n; ++i) {
            pp[i] = app[i];
            rz += rp[i] * app[i];
        }
        for (; it < maxiter && abs_err > abs_tol; ++it) {
            op.matvec(p, ap, f_buf);
            const double pap = omp_dot(p, ap);
            check(std::isfinite(pap) && pap > 0.0, "nonpositive PCG curvature");
            const double alpha = rz / pap;
            double* xp = x.data();
            double* rm = r.data();
            double s2 = 0.0;
            #pragma omp parallel for schedule(static) reduction(+:s2)
            for (size_t i = 0; i < n; ++i) {
                xp[i] += alpha * pp[i];
                rm[i] -= alpha * app[i];
                s2 += (i ? rm[i] * rm[i] : 0.0);
            }
            xp[0] = 0.0;
            rm[0] = 0.0;
            abs_err = std::sqrt(s2);
            if (verbose && ((it + 1) % 25 == 0 || abs_err <= abs_tol))
                std::cerr << "pcg iter=" << (it + 1) << " rel=" << (abs_err / b_scale)
                          << " live_rss_mb=" << live_rss_mb() << " peak_rss_mb=" << peak_rss_mb() << std::endl;
            if (abs_err <= abs_tol) { ++it; break; }
            apply_precond(r, ap);
            const double rz_new = omp_dot(r, ap);
            check(std::isfinite(rz_new) && rz_new > 0.0, "nonpositive preconditioned dot");
            const double beta = rz_new / rz;
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; ++i) pp[i] = app[i] + beta * pp[i];
            pp[0] = 0.0;
            rz = rz_new;
        }
    }
    p.resize(0);
    op.matvec(x, ap, f_buf);
    r = build_rhs_fn();
    {
        double* rp = r.data();
        const double* app = ap.data();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) rp[i] -= app[i];
        rp[0] = 0.0;
    }
    ap.resize(0);
    const double true_err = omp_norm(r);
    const double rel_true = true_err / b_scale;
    if (true_err > std::max(abs_tol * 100.0, 1e-12 * b_scale)) {
        std::ostringstream oss;
        oss << "PCG did not reach requested residual: it=" << it << "/" << maxiter
            << " rel_est=" << (abs_err / b_scale) << " rel_true=" << rel_true
            << " rel_tol=" << (abs_tol / b_scale);
        throw std::runtime_error(oss.str());
    }
    const auto t_pcg1 = std::chrono::steady_clock::now();
    return {std::move(x), rel_true, it,
            std::chrono::duration<double>(t_pcg1 - t_pcg0).count()};
}

static std::vector<std::pair<size_t, size_t>> make_1d_windows(size_t n, size_t width, size_t overlap) {
    std::vector<std::pair<size_t, size_t>> out;
    if (width == 0 || n <= width) {
        out.emplace_back(0, n);
        return out;
    }
    const size_t ov = std::min(overlap, width - 1);
    const size_t step = width - ov;
    for (size_t a = 0; a < n; a += step) {
        const size_t b = std::min(n, a + width);
        out.emplace_back(a, b);
        if (b == n) break;
    }
    return out;
}

SolveResult solve_ribbon(const PhysicalGrid& g, const Trace& axis,
                         const std::vector<Trace>& traces, int h, double step,
                         const SolveConfig& cfg) {
    const std::vector<uint8_t> raw_seen = build_raw_seen(g, traces);
    auto op_ptr = std::make_unique<FastOperator>(g, axis, traces, h, step, reg_lambda, cfg.gap_floor, &raw_seen);
    if (cfg.spiral_w > 0.0) {
        check(cfg.solver == "mg", "--spiral-w requires --solver mg");
        check(cfg.mg_l0_smooth > 0 || cfg.unseen_smooth == 0, "--spiral-w with --mg-l0-smooth 0 requires --unseen-smooth 0");
        op_ptr->set_spiral_prior(g, axis, h, step, cfg.spiral_w, cfg.spiral_pitch_um, cfg.nfield_ptr);
    }
    trim_heap();
    FastOperator& op = *op_ptr;

    const auto t_setup0 = std::chrono::steady_clock::now();
    std::unique_ptr<HybridMGPrecond> mg_ptr;
    std::unique_ptr<CoarseSolver> coarse_ptr;
    std::vector<std::unique_ptr<SeenTileSolver>> tiles;
    std::vector<std::vector<size_t>> color_groups;
    std::vector<Dense> tile_sols;
    std::vector<uint8_t> covered;
    std::unique_ptr<UnseenChebSmoother> unseen_ptr;
    std::vector<float> inv_diag32;

    SolveResult out;
    size_t ribbon_sum = 0;
    const size_t nz = op.shape[0], ny = op.shape[1], nx = op.shape[2];

    if (cfg.solver == "mg") {
        check(cfg.precision == "mixed" || cfg.precision == "fp64", "unknown --precision");
        mg_ptr = std::make_unique<HybridMGPrecond>(
            op, raw_seen, cfg.mg_smooth, cfg.mg_coarse_max, cfg.agg_radius,
            cfg.mg_wcycle, cfg.huber_delta > 0.0, cfg.verbose,
            cfg.mg_l0_smooth, cfg.mg_first_stride, cfg.unseen_smooth,
            cfg.precision == "mixed");
        out.mg_levels = mg_ptr->levels.size() + 1;
        out.agg_count = mg_ptr->sheet_agg ? mg_ptr->sheet_agg->n_agg : 0;
        out.unseen_smooth = (cfg.mg_l0_smooth == 0) ? cfg.unseen_smooth : 0;
    } else {
        check(cfg.solver == "ribbon", "unknown --solver (expected mg or ribbon)");
        coarse_ptr = std::make_unique<CoarseSolver>(op, cfg.factor_xy, cfg.factor_z, cfg.coarse_basis);
        if (cfg.verbose)
            std::cerr << "built coarse shape=" << coarse_ptr->coarse_shape[0] << "x"
                      << coarse_ptr->coarse_shape[1] << "x" << coarse_ptr->coarse_shape[2]
                      << " basis=" << cfg.coarse_basis
                      << " live_rss_mb=" << live_rss_mb() << " peak_rss_mb=" << peak_rss_mb() << std::endl;

        const auto z_wins = make_1d_windows(nz, cfg.slab_z_width, 2);
        const auto y_wins = make_1d_windows(ny, cfg.tile_xy, cfg.tile_overlap);
        const auto x_wins = make_1d_windows(nx, cfg.tile_xy, cfg.tile_overlap);

        struct Box3D { size_t z0, z1, y0, y1, x0, x1; };
        std::vector<Box3D> boxes;
        boxes.reserve(z_wins.size() * y_wins.size() * x_wins.size());
        for (auto [z0, z1] : z_wins)
            for (auto [y0, y1] : y_wins)
                for (auto [x0, x1] : x_wins)
                    boxes.push_back({z0, z1, y0, y1, x0, x1});

        std::vector<std::unique_ptr<SeenTileSolver>> tiles_raw(boxes.size());
        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t bi = 0; bi < boxes.size(); ++bi) {
            const auto& b = boxes[bi];
            tiles_raw[bi] = std::make_unique<SeenTileSolver>(op, raw_seen, b.z0, b.z1, b.y0, b.y1, b.x0, b.x1);
        }

        tiles.reserve(tiles_raw.size());
        for (auto& t : tiles_raw) {
            if (t && t->n_free > 0) {
                ribbon_sum += t->n_free;
                tiles.push_back(std::move(t));
            }
        }
        tiles_raw.clear();

        covered.assign(op.nodes, 0);
        covered[0] = 1;
        for (const auto& t : tiles)
            for (uint64_t gi : t->free_to_glob)
                covered[gi] = 1;

        for (size_t ti = 0; ti < tiles.size(); ++ti) {
            size_t assigned = color_groups.size();
            for (size_t ci = 0; ci < color_groups.size(); ++ci) {
                bool ok = true;
                for (size_t other : color_groups[ci]) {
                    if (tiles[ti]->overlaps(*tiles[other])) { ok = false; break; }
                }
                if (ok) { assigned = ci; break; }
            }
            if (assigned == color_groups.size()) color_groups.emplace_back();
            color_groups[assigned].push_back(ti);
        }

        if (cfg.verbose)
            std::cerr << "built tiles=" << tiles.size() << " (z_slabs=" << z_wins.size()
                      << " y_wins=" << y_wins.size() << " x_wins=" << x_wins.size()
                      << " colors=" << color_groups.size() << ") ribbon_sum=" << ribbon_sum
                      << " live_rss_mb=" << live_rss_mb() << " peak_rss_mb=" << peak_rss_mb() << std::endl;

        if (cfg.unseen_smooth > 0) {
            unseen_ptr = std::make_unique<UnseenChebSmoother>(
                op.shape, raw_seen, reg_lambda, floor_scale * reg_lambda,
                cfg.gap_floor * reg_lambda, cfg.unseen_smooth);
            if (cfg.verbose)
                std::cerr << "built unseen_cheb K=" << cfg.unseen_smooth
                          << " live_rss_mb=" << live_rss_mb() << " peak_rss_mb=" << peak_rss_mb() << std::endl;
        } else {
            inv_diag32 = op.unseen_inv_diag32(covered);
        }
        tile_sols.resize(tiles.size());
        out.z_slabs = z_wins.size();
        out.tiles = tiles.size();
        out.tile_colors = color_groups.size();
        out.unseen_smooth = cfg.unseen_smooth;
        out.ribbon_nodes_sum = ribbon_sum;
    }
    trim_heap();

    auto apply_tiles_add = [&](const Dense& r_in, Dense& dst) {
        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t s = 0; s < tiles.size(); ++s)
            tile_sols[s] = tiles[s]->solve_local(r_in);
        double* zp = dst.data();
        for (const auto& grp : color_groups) {
            #pragma omp parallel for schedule(static)
            for (size_t gi = 0; gi < grp.size(); ++gi) {
                const size_t s = grp[gi];
                const auto& fg = tiles[s]->free_to_glob;
                const double* up = tile_sols[s].data();
                for (size_t i = 0; i < fg.size(); ++i) zp[fg[i]] += up[i];
            }
        }
    };

    auto apply_precond = [&](const Dense& r, Dense& z_out) {
        if (mg_ptr) {
            mg_ptr->apply(r, z_out);
            return;
        }
        z_out.setZero(static_cast<Eigen::Index>(op.nodes));
        coarse_ptr->apply_add(r, z_out);
        apply_tiles_add(r, z_out);
        if (unseen_ptr) {
            unseen_ptr->apply_add(r, z_out);
        } else {
            const double* rp = r.data();
            double* zp = z_out.data();
            const size_t n = op.nodes;
            #pragma omp parallel for schedule(static)
            for (size_t i = 1; i < n; ++i)
                if (!covered[i]) zp[i] += rp[i] * static_cast<double>(inv_diag32[i]);
        }
        z_out[0] = 0.0;
    };
    out.setup_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_setup0).count();

    const double init_rtol = (cfg.huber_delta > 0.0) ? std::max(cfg.rtol, 1e-7) : cfg.rtol;
    const bool use_mixed = (mg_ptr && cfg.precision == "mixed");
    auto rhs_fn = [&]() -> Dense { return op.build_rhs(); };
    LinearOut lin = use_mixed
        ? solve_linear_mixed(op, *mg_ptr, nullptr, init_rtol, true, cfg.maxiter, cfg.verbose, nullptr)
        : solve_linear_cb(op, apply_precond, rhs_fn, init_rtol, true, cfg.maxiter, cfg.verbose, nullptr);
    if (!use_mixed && cfg.huber_delta == 0.0 && lin.rel_true > std::max(1e-10, cfg.rtol * 10.0)) {
        if (cfg.verbose)
            std::cerr << "pcg_polish rel_true=" << lin.rel_true << " restarting with exact residual" << std::endl;
        const size_t rem = (cfg.maxiter > lin.iters) ? (cfg.maxiter - lin.iters) : 500;
        LinearOut lin2 = solve_linear_cb(op, apply_precond, rhs_fn, cfg.rtol, true, rem, cfg.verbose, &lin.x);
        lin.x = std::move(lin2.x);
        lin.rel_true = lin2.rel_true;
        lin.iters += lin2.iters;
        lin.pcg_sec += lin2.pcg_sec;
    }
    if (mg_ptr && cfg.verbose) mg_ptr->print_timings(std::cerr, "mg_timing_final");
    out.pcg_sec += lin.pcg_sec;
    out.iters += lin.iters;
    out.rel_pcg = lin.rel_true;
    out.outer_solves = 1;
    double last_rel_true = lin.rel_true;
    Dense x = std::move(lin.x);

    if (cfg.huber_delta > 0.0) {
        std::vector<double> schedule;
        if (cfg.irls_steps <= 1) {
            schedule.push_back(cfg.huber_delta);
        } else {
            const double start_d = std::max(cfg.huber_delta, 0.05);
            for (size_t s = 0; s < cfg.irls_steps; ++s) {
                const double frac = double(s) / double(cfg.irls_steps - 1);
                schedule.push_back(start_d * std::pow(cfg.huber_delta / start_d, frac));
            }
        }
        double final_rel_grad = 0.0;
        for (size_t si = 0; si < schedule.size(); ++si) {
            const double ds = schedule[si];
            const bool is_final = (si + 1 == schedule.size());
            Dense neg_grad(static_cast<Eigen::Index>(op.nodes));
            op.prepare_huber_newton(nullptr, ds, neg_grad);
            const double grad_zero_norm = std::max(1.0, omp_norm(neg_grad));
            const size_t max_newton = is_final ? 50 : 10;
            bool converged_stage = false;
            for (size_t ref = 0; ref < max_newton; ++ref) {
                const auto st = op.prepare_huber_newton(&x, ds, neg_grad);
                out.last_frac_v_down = op.nverts ? (double(st.v_down) / double(op.nverts)) : 0.0;
                out.last_frac_e_down = st.e_total ? (double(st.e_down) / double(st.e_total)) : 0.0;
                const double gnorm = omp_norm(neg_grad);
                const double rel_grad = gnorm / grad_zero_norm;
                final_rel_grad = rel_grad;
                if (cfg.verbose)
                    std::cerr << "huber_newton stage=" << si << " ref=" << ref << " delta=" << ds
                              << " frac_v_down=" << out.last_frac_v_down
                              << " frac_e_down=" << out.last_frac_e_down
                              << " mean_qv=" << st.mean_qv << " mean_qe=" << st.mean_qe
                              << " rel_grad=" << rel_grad << std::endl;
                if (!is_final && rel_grad <= 1e-5) { converged_stage = true; break; }
                if (is_final && rel_grad <= std::min(1e-11, cfg.rtol * 10.0)) { converged_stage = true; break; }

                if (mg_ptr) {
                    // Keep L1 diagonal, coarsest CHOLMOD, and SheetAggSolver matched to the active set.
                    mg_ptr->refresh_numeric(op);
                }

                const double abs_tol = std::max(0.05 * cfg.rtol * grad_zero_norm,
                                                (is_final ? 1e-4 : 1e-2) * gnorm);
                auto ng_fn = [&]() -> Dense { return neg_grad; };
                LinearOut step_lin = use_mixed
                    ? solve_linear_mixed(op, *mg_ptr, &neg_grad, abs_tol, false, cfg.maxiter, cfg.verbose, nullptr)
                    : solve_linear_cb(op, apply_precond, ng_fn, abs_tol, false,
                                      cfg.maxiter, cfg.verbose, nullptr);
                out.pcg_sec += step_lin.pcg_sec;
                out.iters += step_lin.iters;
                ++out.outer_solves;

                const Dense& dx = step_lin.x;
                const long double obj0 = op.huber_objective(x, ds);
                const long double dir_deriv = -static_cast<long double>(omp_dot(neg_grad, dx));
                bool accepted = false;
                double alpha = 1.0;
                Dense ng_try;
                for (int bt = 0; bt <= 20; ++bt, alpha *= 0.5) {
                    Dense x_try = x + alpha * dx;
                    x_try[0] = 0.0;
                    if (!x_try.allFinite()) continue;
                    const long double obj_try = op.huber_objective(x_try, ds);
                    if (obj_try <= obj0 + 1e-4L * static_cast<long double>(alpha) * dir_deriv) {
                        x = std::move(x_try);
                        accepted = true;
                        break;
                    }
                    if (std::abs(obj_try - obj0) <= 1e-13L * (1.0L + std::abs(obj0))) {
                        op.prepare_huber_newton(&x_try, ds, ng_try);
                        if (omp_norm(ng_try) < gnorm) {
                            x = std::move(x_try);
                            accepted = true;
                            break;
                        }
                    }
                }
                step_lin.x.resize(0);
                if (!accepted) {
                    ng_try.resize(0);
                    op.update_huber_weights(x, ds);
                    LinearOut fb = use_mixed
                        ? solve_linear_mixed(op, *mg_ptr, nullptr, cfg.rtol, true, cfg.maxiter, cfg.verbose, &x)
                        : solve_linear_cb(op, apply_precond, rhs_fn, cfg.rtol, true,
                                          cfg.maxiter, cfg.verbose, &x);
                    out.pcg_sec += fb.pcg_sec;
                    out.iters += fb.iters;
                    ++out.outer_solves;
                    op.prepare_huber_newton(&fb.x, ds, ng_try);
                    const double ng_norm = omp_norm(ng_try);
                    if (ng_norm < gnorm) {
                        x = std::move(fb.x);
                        final_rel_grad = ng_norm / grad_zero_norm;
                    } else {
                        converged_stage = true;
                        break;
                    }
                }
            }
            if (is_final && !converged_stage) {
                op.prepare_huber_newton(&x, ds, neg_grad);
                final_rel_grad = omp_norm(neg_grad) / grad_zero_norm;
            }
        }
        const auto final_st = op.update_huber_weights(x, cfg.huber_delta);
        out.last_frac_v_down = op.nverts ? (double(final_st.v_down) / double(op.nverts)) : 0.0;
        out.last_frac_e_down = final_st.e_total ? (double(final_st.e_down) / double(final_st.e_total)) : 0.0;
        out.rel_pcg = final_rel_grad;
    } else {
        check(last_rel_true <= std::max(1e-10, cfg.rtol * 10.0), "PCG did not reach final residual");
    }

    tiles.clear();
    tiles.shrink_to_fit();
    tile_sols.clear();
    tile_sols.shrink_to_fit();
    coarse_ptr.reset();
    mg_ptr.reset();
    unseen_ptr.reset();
    inv_diag32.clear();
    inv_diag32.shrink_to_fit();
    covered.clear();
    covered.shrink_to_fit();
    trim_heap();

    const auto t_ver = std::chrono::steady_clock::now();
    out.full_sol = op.recover_full_solution(x);
    x.resize(0);
    op_ptr.reset();
    trim_heap();
    out.rel_ind = independent_stationary(
        g, axis, traces, h, step, reg_lambda, floor_scale * reg_lambda,
        cfg.gap_floor * reg_lambda, cfg.huber_delta, raw_seen, out.full_sol,
        cfg.spiral_w, cfg.spiral_pitch_um, cfg.nfield_ptr);
    out.verify_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ver).count();
    if (out.rel_ind > 1e-10) {
        std::ostringstream oss;
        oss << "independent long-double residual exceeded 1e-10: " << out.rel_ind
            << " (outer_solves=" << out.outer_solves << ", huber_delta=" << cfg.huber_delta << ")";
        throw std::runtime_error(oss.str());
    }
    return out;
}

void run_controls() {
    const PhysicalGrid g{{7, 25, 25}, {-12 * spacing_um, -12 * spacing_um, 0.0},
                         {spacing_um, spacing_um, spacing_um}};
    for (Vec p : {Vec{-200, 150, 30}, Vec{180.5, -140.2, 95.1}, Vec{0, 0, 69.12}}) {
        double sum = 0.0;
        Vec pos{};
        const auto ref_b = basis(g, p);
        const auto st = make_vertex_stencil(g, p);
        uint64_t idx[18];
        double wt[18];
        const size_t len = eval_basis_18(st, g.shape[2], g.shape[1] * g.shape[2], idx, wt);
        check(len == ref_b.size(), "eval_basis_18 length mismatch");
        for (size_t k = 0; k < len; ++k) {
            check(idx[k] == ref_b[k].index && wt[k] == ref_b[k].coefficient,
                  "eval_basis_18 bit-exact mismatch");
            sum += wt[k];
            const size_t nx = g.shape[2], ny = g.shape[1];
            const size_t ix = idx[k] % nx, iy = (idx[k] / nx) % ny, iz = idx[k] / (nx * ny);
            pos[0] += wt[k] * (g.origin[0] + g.spacing[0] * ix);
            pos[1] += wt[k] * (g.origin[1] + g.spacing[1] * iy);
            pos[2] += wt[k] * (g.origin[2] + g.spacing[2] * iz);
        }
        check(std::abs(sum - 1.0) < 1e-12 && distance_mm(p, pos) < 1e-12, "34.56 affine");
    }
    // 64-bit VertexStencil whole-scroll index check (> 10.6B nodes, > UINT32_MAX).
    {
        const PhysicalGrid gbig{{5202, 1312, 1560}, {0.0, 0.0, 0.0},
                                {spacing_um, spacing_um, spacing_um}};
        const Vec pbig{1558.0 * spacing_um, 1310.0 * spacing_um, 5200.0 * spacing_um};
        const auto st = make_vertex_stencil(gbig, pbig);
        const size_t nx = gbig.shape[2], plane = gbig.shape[1] * gbig.shape[2];
        check(st_fz(st) == 5200 && st_fy(st) == 1309 && st_fx(st) == 1557, "64-bit stencil coords");
        const size_t exp_base = size_t(5200) * plane + size_t(1309) * nx + size_t(1557);
        check(st_base(st, nx, plane) == exp_base && exp_base > UINT32_MAX, "64-bit stencil base");
        uint64_t idx[18];
        double wt[18];
        const size_t len = eval_basis_18(st, nx, plane, idx, wt);
        check(len >= 1 && idx[0] >= exp_base && idx[len - 1] > UINT32_MAX, "64-bit eval_basis_18");
        std::cout << "vertex_stencil_64bit base=" << exp_base << " max_idx=" << idx[len - 1] << "\n";
    }
    const Trace ax{{0, 0, 0}, {0, 0, 6 * spacing_um}};
    auto make_traces = [&](int h) {
        std::vector<Trace> tr;
        for (int k = 0; k < 4; ++k) {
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
    const auto seen_pos = build_raw_seen(g, tpos);

    {
        FastOperator op(g, ax, tpos, 1, 1.0, reg_lambda, 0.0, &seen_pos);
        op.floor_lam = reg_lambda;
        const Dense diag = op.full_diagonal();
        std::vector<double> fb;
        Dense ei = Dense::Zero(static_cast<Eigen::Index>(op.nodes)), mei(static_cast<Eigen::Index>(op.nodes));
        for (size_t idx : {size_t(1), size_t(317), size_t(1562), op.nodes - 1}) {
            ei.setZero();
            ei[static_cast<Eigen::Index>(idx)] = 1.0;
            op.matvec(ei, mei, fb);
            check(std::abs(mei[static_cast<Eigen::Index>(idx)] - diag[static_cast<Eigen::Index>(idx)]) < 1e-13,
                  "Schur diagonal mismatch");
        }
        Dense probe = Dense::Zero(static_cast<Eigen::Index>(op.nodes));
        for (size_t i = 1; i < op.nodes; ++i) probe[static_cast<Eigen::Index>(i)] = std::sin(0.37 * double(i));

        // Coarse Galerkin check for both p1 and b2 bases.
        double err_coarse_p1 = 0.0, err_coarse_b2 = 0.0;
        for (const std::string& bk : {std::string("p1"), std::string("b2")}) {
            CoarseSolver cs(op, 4, 2, bk);
            Dense rc = cs.restrict_vec(probe);
            Dense uc = cs.llt->solve(rc);
            Dense puc = Dense::Zero(static_cast<Eigen::Index>(op.nodes));
            cs.prolong_add(uc, puc);
            Dense mpuc(static_cast<Eigen::Index>(op.nodes));
            op.matvec(puc, mpuc, fb);
            Dense lhs_c = cs.restrict_vec(mpuc);
            const double err = (lhs_c.head(static_cast<Eigen::Index>(cs.n_free)) -
                                rc.head(static_cast<Eigen::Index>(cs.n_free))).norm() /
                               std::max(1.0, rc.head(static_cast<Eigen::Index>(cs.n_free)).norm());
            check(err < 1e-10, "coarse Galerkin Schur mismatch");
            if (bk == "p1") err_coarse_p1 = err;
            else err_coarse_b2 = err;
        }

        // Full-ring Z-slab Galerkin check.
        SeenTileSolver ss(op, seen_pos, 1, 5, 0, g.shape[1], 0, g.shape[2]);
        Dense us = ss.solve_local(probe);
        Dense rus = Dense::Zero(static_cast<Eigen::Index>(op.nodes));
        for (size_t i = 0; i < ss.n_free; ++i) rus[ss.free_to_glob[i]] = us[static_cast<Eigen::Index>(i)];
        Dense mrus(static_cast<Eigen::Index>(op.nodes));
        op.matvec(rus, mrus, fb);
        double diff2 = 0.0, ref2 = 0.0;
        for (size_t i = 0; i < ss.n_free; ++i) {
            const double a = mrus[ss.free_to_glob[i]], b = probe[ss.free_to_glob[i]];
            diff2 += (a - b) * (a - b);
            ref2 += b * b;
        }
        const double err_slab = std::sqrt(diff2) / std::max(1.0, std::sqrt(ref2));
        check(err_slab < 1e-11, "Z-slab ribbon Galerkin Schur mismatch");

        // 3D sub-box tile Galerkin check.
        SeenTileSolver tt(op, seen_pos, 1, 5, 8, 22, 8, 22);
        check(tt.n_free > 0, "3D tile empty in control");
        Dense ut = tt.solve_local(probe);
        Dense rut = Dense::Zero(static_cast<Eigen::Index>(op.nodes));
        for (size_t i = 0; i < tt.n_free; ++i) rut[tt.free_to_glob[i]] = ut[static_cast<Eigen::Index>(i)];
        Dense mrut(static_cast<Eigen::Index>(op.nodes));
        op.matvec(rut, mrut, fb);
        double tdiff2 = 0.0, tref2 = 0.0;
        for (size_t i = 0; i < tt.n_free; ++i) {
            const double a = mrut[tt.free_to_glob[i]], b = probe[tt.free_to_glob[i]];
            tdiff2 += (a - b) * (a - b);
            tref2 += b * b;
        }
        const double err_tile = std::sqrt(tdiff2) / std::max(1.0, std::sqrt(tref2));
        check(err_tile < 1e-11, "3D tile ribbon Galerkin Schur mismatch");

        // R_{US} == R_{SU}^T boundary cross-operator check.
        Dense xu = Dense::Zero(static_cast<Eigen::Index>(op.nodes));
        Dense xs = Dense::Zero(static_cast<Eigen::Index>(op.nodes));
        for (size_t i = 1; i < op.nodes; ++i) {
            if (seen_pos[i]) xs[static_cast<Eigen::Index>(i)] = std::cos(0.19 * double(i));
            else xu[static_cast<Eigen::Index>(i)] = std::sin(0.23 * double(i));
        }
        Dense rsu_xu(static_cast<Eigen::Index>(op.nodes)), rus_xs(static_cast<Eigen::Index>(op.nodes));
        op.apply_reg_cross(xu, rsu_xu, false);
        op.apply_reg_cross(xs, rus_xs, true);
        const double lhs_cr = xs.dot(rsu_xu), rhs_cr = xu.dot(rus_xs);
        const double err_cross = std::abs(lhs_cr - rhs_cr) / std::max(1.0, std::max(std::abs(lhs_cr), std::abs(rhs_cr)));
        check(err_cross < 1e-13, "cross-operator transpose mismatch");

        // 1. Multi-level HybridMGPrecond exact Galerkin, CSR, V/W symmetry & calibrated D(gamma) check.
        double max_mg_galerkin = 0.0, max_mg_l1_ratio = 0.0;
        {
            FastOperator op_g0(g, ax, tpos, 1, 1.0, reg_lambda, 0.0, &seen_pos);
            HybridMGPrecond mg_chk(op_g0, seen_pos, 2, 300, 3.0, false, false, false);
            check(!mg_chk.levels.empty(), "expected >= 1 matrix-free MG level in control");
            // Check L1-diagonal upper bound on Level 0.
            {
                Dense au0(static_cast<Eigen::Index>(op_g0.nodes));
                op_g0.matvec(probe, au0, fb);
                const double uau = probe.dot(au0);
                double udu = 0.0;
                for (size_t i = 1; i < op_g0.nodes; ++i)
                    udu += probe[static_cast<Eigen::Index>(i)] * probe[static_cast<Eigen::Index>(i)] /
                           static_cast<double>(mg_chk.inv_diag0[i]);
                max_mg_l1_ratio = std::max(max_mg_l1_ratio, uau / udu);
                check(uau <= (1.0 + 1e-12) * udu, "Level-0 L1-diagonal bound violated");
            }
            // Check exact Galerkin P_cum^T A_0 P_cum u == A_l u and L1 bound on every coarse MG level.
            for (size_t li = 0; li < mg_chk.levels.size(); ++li) {
                const MGLevel& lvl = *mg_chk.levels[li];
                Dense uc(static_cast<Eigen::Index>(lvl.n_nodes));
                for (size_t i = 1; i < lvl.n_nodes; ++i)
                    uc[static_cast<Eigen::Index>(i)] = std::sin(0.29 * double(i + 17 * li));
                uc[0] = 0.0;
                // Prolong uc to fine grid via cumulative P_cum.
                std::vector<double> tmp_xy(op_g0.shape[0] * lvl.shape[1] * lvl.shape[2], 0.0);
                for (size_t z = 0; z < op_g0.shape[0]; ++z) {
                    const auto& pz = lvl.cum_iz[z];
                    for (size_t yc = 0; yc < lvl.shape[1]; ++yc) {
                        for (size_t xc = 0; xc < lvl.shape[2]; ++xc) {
                            double s = 0.0;
                            for (uint8_t m = 0; m < pz.len; ++m)
                                s += pz.w[m] * uc[static_cast<Eigen::Index>((pz.c[m] * lvl.shape[1] + yc) * lvl.shape[2] + xc)];
                            tmp_xy[(z * lvl.shape[1] + yc) * lvl.shape[2] + xc] = s;
                        }
                    }
                }
                Dense uf = Dense::Zero(static_cast<Eigen::Index>(op_g0.nodes));
                for (size_t z = 0; z < op_g0.shape[0]; ++z) {
                    for (size_t y = 0; y < op_g0.shape[1]; ++y) {
                        std::vector<double> tx(lvl.shape[2], 0.0);
                        const auto& py = lvl.cum_iy[y];
                        for (size_t xc = 0; xc < lvl.shape[2]; ++xc)
                            for (uint8_t m = 0; m < py.len; ++m)
                                tx[xc] += py.w[m] * tmp_xy[(z * lvl.shape[1] + py.c[m]) * lvl.shape[2] + xc];
                        for (size_t x = 0; x < op_g0.shape[2]; ++x) {
                            const auto& px = lvl.cum_ix[x];
                            double s = 0.0;
                            for (uint8_t m = 0; m < px.len; ++m) s += px.w[m] * tx[px.c[m]];
                            uf[static_cast<Eigen::Index>(z * op_g0.plane + y * op_g0.shape[2] + x)] = s;
                        }
                    }
                }
                uf[0] = 0.0;
                Dense auf(static_cast<Eigen::Index>(op_g0.nodes));
                op_g0.matvec(uf, auf, fb);
                // Restrict auf back via P_cum^T.
                std::vector<double> r_xy(op_g0.shape[0] * lvl.shape[1] * lvl.shape[2], 0.0);
                for (size_t z = 0; z < op_g0.shape[0]; ++z) {
                    for (size_t y = 0; y < op_g0.shape[1]; ++y) {
                        std::vector<double> rx(lvl.shape[2], 0.0);
                        for (size_t x = 0; x < op_g0.shape[2]; ++x) {
                            const double v = auf[static_cast<Eigen::Index>(z * op_g0.plane + y * op_g0.shape[2] + x)];
                            const auto& px = lvl.cum_ix[x];
                            for (uint8_t m = 0; m < px.len; ++m) rx[px.c[m]] += v * px.w[m];
                        }
                        const auto& py = lvl.cum_iy[y];
                        for (uint8_t m = 0; m < py.len; ++m)
                            for (size_t xc = 0; xc < lvl.shape[2]; ++xc)
                                r_xy[(z * lvl.shape[1] + py.c[m]) * lvl.shape[2] + xc] += rx[xc] * py.w[m];
                    }
                }
                Dense ref_c = Dense::Zero(static_cast<Eigen::Index>(lvl.n_nodes));
                for (size_t z = 0; z < op_g0.shape[0]; ++z) {
                    const auto& pz = lvl.cum_iz[z];
                    for (uint8_t m = 0; m < pz.len; ++m)
                        for (size_t r = 0; r < lvl.plane; ++r)
                            ref_c[static_cast<Eigen::Index>(pz.c[m] * lvl.plane + r)] += pz.w[m] * r_xy[z * lvl.plane + r];
                }
                ref_c[0] = 0.0;
                Dense act_c(static_cast<Eigen::Index>(lvl.n_nodes));
                lvl.apply(op_g0, uc.data(), act_c.data(), fb);
                const double gerr = (act_c - ref_c).norm() / std::max(1.0, ref_c.norm());
                max_mg_galerkin = std::max(max_mg_galerkin, gerr);
                check(gerr < 1e-11, "MGLevel exact Galerkin mismatch");
                // Also verify the matrix-free separable (csr=false) path matches exact Galerkin.
                if (lvl.use_fibre_csr) {
                    MGLevel& mlvl = *mg_chk.levels[li];
                    mlvl.use_fibre_csr = false;
                    mlvl.tl_s_loc.assign(mlvl.nthreads * mlvl.max_trace_len, 0.0);
                    Dense act_mf(static_cast<Eigen::Index>(mlvl.n_nodes));
                    mlvl.apply(op_g0, uc.data(), act_mf.data(), fb);
                    mlvl.use_fibre_csr = true;
                    const double mferr = (act_mf - ref_c).norm() / std::max(1.0, ref_c.norm());
                    max_mg_galerkin = std::max(max_mg_galerkin, mferr);
                    check(mferr < 1e-11, "MGLevel separable matrix-free Galerkin mismatch");
                }
                const double uau = uc.dot(act_c);
                double udu = 0.0;
                for (size_t i = 1; i < lvl.n_nodes; ++i)
                    udu += uc[static_cast<Eigen::Index>(i)] * uc[static_cast<Eigen::Index>(i)] / lvl.inv_diag[i];
                max_mg_l1_ratio = std::max(max_mg_l1_ratio, uau / udu);
                check(uau <= (1.0 + 1e-12) * udu, "MGLevel L1-diagonal bound violated");
            }

            // 2. Exact SheetAggSolver Galerkin check.
            const SheetAggSolver& agg = *mg_chk.sheet_agg;
            Dense ra = agg.restrict_vec(probe.data());
            Dense ua = agg.llt->solve(ra);
            Dense pua = Dense::Zero(static_cast<Eigen::Index>(op_g0.nodes));
            agg.prolong_add(ua, pua.data());
            Dense apua(static_cast<Eigen::Index>(op_g0.nodes));
            op_g0.matvec(pua, apua, fb);
            Dense lhs_a = agg.restrict_vec(apua.data());
            const double err_agg = (lhs_a.head(static_cast<Eigen::Index>(agg.n_agg)) -
                                    ra.head(static_cast<Eigen::Index>(agg.n_agg))).norm() /
                                   std::max(1.0, ra.head(static_cast<Eigen::Index>(agg.n_agg)).norm());
            check(err_agg < 1e-11, "SheetAggSolver Galerkin Schur mismatch");

            // 3. HybridMGPrecond V-cycle and W-cycle symmetry & SPD checks.
            Dense my = Dense::Zero(static_cast<Eigen::Index>(op_g0.nodes));
            for (size_t i = 1; i < op_g0.nodes; ++i) my[static_cast<Eigen::Index>(i)] = std::cos(0.41 * double(i));
            Dense mx(static_cast<Eigen::Index>(op_g0.nodes)), mmy(static_cast<Eigen::Index>(op_g0.nodes));
            mg_chk.apply(probe, mx);
            mg_chk.apply(my, mmy);
            const double xmy = probe.dot(mmy), ymx = my.dot(mx), xmx = probe.dot(mx);
            const double err_mg_sym = std::abs(xmy - ymx) / std::max(1e-30, std::max(std::abs(xmy), std::abs(ymx)));
            check(err_mg_sym < 1e-12 && xmx > 0.0 && std::isfinite(xmx), "HybridMGPrecond V-cycle sym/SPD failed");

            HybridMGPrecond mg_v2(op_g0, seen_pos, 2, 100, 3.0, false, false, false);
            check(mg_v2.levels.size() >= 2, "expected >= 2 levels for 2-level MG control");
            mg_v2.apply(probe, mx);
            mg_v2.apply(my, mmy);
            const double vxmy = probe.dot(mmy), vymx = my.dot(mx), vxmx = probe.dot(mx);
            const double err_v2_sym = std::abs(vxmy - vymx) / std::max(1e-30, std::max(std::abs(vxmy), std::abs(vymx)));
            check(err_v2_sym < 1e-12 && vxmx > 0.0 && std::isfinite(vxmx), "HybridMGPrecond 2-level V-cycle sym/SPD failed");

            // Check opt-in W-cycle at gap_floor=1e-2 (well-conditioned far corners).
            FastOperator op_gw(g, ax, tpos, 1, 1.0, reg_lambda, 1e-2, &seen_pos);
            HybridMGPrecond mg_wgf(op_gw, seen_pos, 2, 100, 3.0, true, false, false);
            mg_wgf.apply(probe, mx);
            mg_wgf.apply(my, mmy);
            const double wgxmy = probe.dot(mmy), wgymx = my.dot(mx), wgxmx = probe.dot(mx);
            const double err_wgf_sym = std::abs(wgxmy - wgymx) / std::max(1e-30, std::max(std::abs(wgxmy), std::abs(wgymx)));
            check(err_wgf_sym < 1e-10 && wgxmx > 0.0 && std::isfinite(wgxmx), "HybridMGPrecond W-cycle sym/SPD failed");

            // Check additive Level-0 (l0_smooth=0, first_stride=4, unseen_smooth=2) sym/SPD & zero tmp0.
            HybridMGPrecond mg_add(op_gw, seen_pos, 1, 100, 3.0, false, false, false, 0, 4, 2);
            check(mg_add.tmp0.size() == 0 && mg_add.tmp0_f.size() == 0,
                  "expected empty tmp0/tmp0_f for l0_smooth=0");
            mg_add.apply(probe, mx);
            mg_add.apply(my, mmy);
            const double axmy = probe.dot(mmy), aymx = my.dot(mx), axmx = probe.dot(mx);
            const double err_add_sym = std::abs(axmy - aymx) / std::max(1e-30, std::max(std::abs(axmy), std::abs(aymx)));
            check(err_add_sym < 1e-12 && axmx > 0.0 && std::isfinite(axmx), "HybridMGPrecond additive L0 sym/SPD failed");

            std::cout << "mg_checks levels=" << mg_chk.levels.size()
                      << " v2_levels=" << mg_v2.levels.size()
                      << " n_agg=" << agg.n_agg
                      << " gamma0=" << mg_chk.gamma_fib0
                      << " err_galerkin=" << max_mg_galerkin
                      << " max_l1_ratio=" << max_mg_l1_ratio
                      << " err_agg=" << err_agg
                      << " err_sym_v=" << err_mg_sym
                      << " err_sym_v2=" << err_v2_sym
                      << " err_sym_wgf=" << err_wgf_sym
                      << " err_sym_add=" << err_add_sym << "\n";
        }

        // Also check Level-0 L1 bound with gap_floor > 0.
        {
            FastOperator op_gf(g, ax, tpos, 1, 1.0, reg_lambda, 1e-2, &seen_pos);
            const auto inv_d = HybridMGPrecond::build_l1_inv_diag_fine(op_gf, seen_pos);
            Dense au(static_cast<Eigen::Index>(op_gf.nodes));
            op_gf.matvec(probe, au, fb);
            const double uau = probe.dot(au);
            double udu = 0.0;
            for (size_t i = 1; i < op_gf.nodes; ++i)
                udu += probe[static_cast<Eigen::Index>(i)] * probe[static_cast<Eigen::Index>(i)] /
                       static_cast<double>(inv_d[static_cast<Eigen::Index>(i)]);
            check(uau <= (1.0 + 1e-6) * udu, "Level-0 gap_floor L1-diagonal bound violated");
        }

        std::cout << "galerkin_checks err_coarse_p1=" << err_coarse_p1
                  << " err_coarse_b2=" << err_coarse_b2
                  << " err_slab=" << err_slab
                  << " err_tile=" << err_tile
                  << " err_cross=" << err_cross << "\n";
    }

    // UnseenChebSmoother symmetry and SPD checks for K=2 and K=4.
    {
        const ShapeZYX csh{7, 25, 25};
        const size_t cn = csh[0] * csh[1] * csh[2];
        for (size_t K : {size_t(2), size_t(4)}) {
            UnseenChebSmoother sm(csh, seen_pos, reg_lambda, floor_scale * reg_lambda, 1e-2 * reg_lambda, K);
            Dense vx = Dense::Zero(static_cast<Eigen::Index>(cn));
            Dense vy = Dense::Zero(static_cast<Eigen::Index>(cn));
            Dense bx = Dense::Zero(static_cast<Eigen::Index>(cn));
            Dense by = Dense::Zero(static_cast<Eigen::Index>(cn));
            for (size_t i = 0; i < cn; ++i) {
                if (sm.act[i]) {
                    vx[static_cast<Eigen::Index>(i)] = std::sin(0.17 * double(i));
                    vy[static_cast<Eigen::Index>(i)] = std::cos(0.31 * double(i));
                }
            }
            sm.apply_set(vx, bx);
            sm.apply_set(vy, by);
            const double xby = vx.dot(by), ybx = vy.dot(bx), xbx = vx.dot(bx);
            const double err_sym = std::abs(xby - ybx) / std::max(1e-30, std::max(std::abs(xby), std::abs(ybx)));
            check(err_sym < 1e-13 && xbx > 0.0 && std::isfinite(xbx), "UnseenChebSmoother sym/SPD failed");
            for (size_t i = 0; i < cn; ++i)
                if (!sm.act[i]) check(bx[static_cast<Eigen::Index>(i)] == 0.0, "UnseenChebSmoother leaked onto !act");
            std::cout << "unseen_cheb_checks K=" << K << " err_sym=" << err_sym << " xbx=" << xbx << "\n";
        }
    }

    // Sign controls (tests --solver mg default path and verifies exact match vs --solver ribbon).
    SolveConfig base_cfg;
    base_cfg.solver = "mg";
    base_cfg.precision = "fp64";
    base_cfg.mg_smooth = 2; base_cfg.mg_coarse_max = 300; base_cfg.agg_radius = 3.0;
    base_cfg.factor_xy = 4; base_cfg.factor_z = 2; base_cfg.slab_z_width = 4;
    base_cfg.tile_xy = 16; base_cfg.tile_overlap = 4; base_cfg.unseen_smooth = 2;
    base_cfg.rtol = 1e-12; base_cfg.maxiter = 600;
    const auto fpos = solve_ribbon(g, ax, tpos, 1, 1.0, base_cfg);
    const auto fneg = solve_ribbon(g, ax, tneg, -1, 1.0, base_cfg);
    const auto fwrong = solve_ribbon(g, ax, tpos, -1, 1.0, base_cfg);
    const Vec p0{200, 0, 2 * spacing_um}, p1{0, 220, 2 * spacing_um}, p1n{0, -220, 2 * spacing_um};
    const double dpos = eval_field(g, fpos.full_sol, p1) - eval_field(g, fpos.full_sol, p0);
    const double dneg = eval_field(g, fneg.full_sol, p1n) - eval_field(g, fneg.full_sol, p0);
    const double dwrong = eval_field(g, fwrong.full_sol, p1) - eval_field(g, fwrong.full_sol, p0);
    std::cout << "sign_control_mg rel_ind=" << fpos.rel_ind << "," << fneg.rel_ind << "," << fwrong.rel_ind
              << " iters=" << fpos.iters << " levels=" << fpos.mg_levels << " agg=" << fpos.agg_count
              << " dpos=" << dpos << " dneg=" << dneg << " dwrong=" << dwrong << "\n";
    check(dpos > 0.24 && dneg > 0.24 && dwrong < -0.24, "sign control failed");

    // Verify --solver ribbon fallback produces identical solution on control (< 1e-9).
    SolveConfig rib_cfg = base_cfg;
    rib_cfg.solver = "ribbon";
    const auto frib = solve_ribbon(g, ax, tpos, 1, 1.0, rib_cfg);
    const double drib = eval_field(g, frib.full_sol, p1) - eval_field(g, frib.full_sol, p0);
    const double sol_diff = (frib.full_sol - fpos.full_sol).norm() / std::max(1.0, fpos.full_sol.norm());
    double max_seen_diff = 0.0, max_unseen_diff = 0.0, seen_sum_diff = 0.0;
    size_t seen_cnt_ctrl = 0;
    const size_t ctrl_nodes = g.shape[0] * g.shape[1] * g.shape[2];
    for (size_t i = 0; i < ctrl_nodes; ++i) {
        const double df = frib.full_sol[static_cast<Eigen::Index>(i)] -
                          fpos.full_sol[static_cast<Eigen::Index>(i)];
        if (seen_pos[i]) {
            max_seen_diff = std::max(max_seen_diff, std::abs(df));
            seen_sum_diff += df;
            ++seen_cnt_ctrl;
        } else {
            max_unseen_diff = std::max(max_unseen_diff, std::abs(df));
        }
    }
    const double mean_seen_diff = seen_cnt_ctrl ? (seen_sum_diff / double(seen_cnt_ctrl)) : 0.0;
    double max_seen_centered_diff = 0.0;
    for (size_t i = 0; i < ctrl_nodes; ++i) {
        if (seen_pos[i]) {
            const double df = (frib.full_sol[static_cast<Eigen::Index>(i)] -
                               fpos.full_sol[static_cast<Eigen::Index>(i)]) - mean_seen_diff;
            max_seen_centered_diff = std::max(max_seen_centered_diff, std::abs(df));
        }
    }
    std::cout << "ribbon_equiv_control rel_ind=" << frib.rel_ind << " iters=" << frib.iters
              << " dpos=" << drib << " ddiff=" << std::abs(drib - dpos)
              << " sol_diff=" << sol_diff
              << " max_seen_diff=" << max_seen_diff
              << " max_seen_centered_diff=" << max_seen_centered_diff
              << " max_unseen_diff=" << max_unseen_diff << "\n";
    check(std::abs(drib - dpos) < 1e-9 && sol_diff < 1e-4, "mg vs ribbon mismatch");

    // Unobserved-gap damping control: reduces linear-ramp excursion in empty far corner.
    SolveConfig gap_cfg = base_cfg;
    gap_cfg.gap_floor = 1e-2;
    gap_cfg.maxiter = 1000;
    const auto fgap = solve_ribbon(g, ax, tpos, 1, 1.0, gap_cfg);
    double max_unseen_l2 = 0.0, max_unseen_gap = 0.0;
    const size_t nodes = g.shape[0] * g.shape[1] * g.shape[2];
    for (size_t i = 0; i < nodes; ++i) {
        if (!seen_pos[i]) {
            max_unseen_l2 = std::max(max_unseen_l2, std::abs(fpos.full_sol[static_cast<Eigen::Index>(i)]));
            max_unseen_gap = std::max(max_unseen_gap, std::abs(fgap.full_sol[static_cast<Eigen::Index>(i)]));
        }
    }
    std::cout << "gap_floor_control rel_ind=" << fgap.rel_ind
              << " iters=" << fgap.iters
              << " max_unseen_l2=" << max_unseen_l2 << " max_unseen_gap=" << max_unseen_gap << "\n";
    check(max_unseen_gap < max_unseen_l2, "gap_floor did not damp unobserved excursion");

    // Sub-0.01 continuation Huber control.
    std::vector<Trace> clean;
    for (int k = 0; k < 4; ++k) {
        for (int sub = -1; sub <= 1; ++sub) {
            Trace t;
            const double z = (1.0 + k + 0.25 * sub) * spacing_um;
            for (int j = 0; j <= 72; ++j) {
                const double u = 1.5 * double(j) / 72.0;
                const double r = 140.0 + 120.0 * u;
                t.push_back({r * std::cos(tau * u), r * std::sin(tau * u), z});
            }
            clean.push_back(std::move(t));
        }
    }
    std::vector<Trace> contaminated = clean;
    {
        Trace br;
        const double z = 2.5 * spacing_um;
        const double ang = tau * 0.20;
        const double r0 = 140.0 + 120.0 * 0.20;
        for (int i = 0; i <= 6; ++i) {
            const double r = r0 + 20.0 * i;
            br.push_back({r * std::cos(ang), r * std::sin(ang), z});
        }
        contaminated.push_back(std::move(br));
    }
    const auto measure_drift = [&](const Dense& sol) {
        double max_d = 0.0;
        for (const auto& t : clean) {
            double lo_q = INFINITY, hi_q = -INFINITY;
            const auto u = angles(ax, t);
            for (size_t i = 0; i < t.size(); ++i) {
                const double q = eval_field(g, sol, t[i]) - u[i];
                lo_q = std::min(lo_q, q);
                hi_q = std::max(hi_q, q);
            }
            max_d = std::max(max_d, hi_q - lo_q);
        }
        return max_d;
    };
    SolveConfig l2_cfg = base_cfg;
    l2_cfg.maxiter = 1500;
    const auto fl2 = solve_ribbon(g, ax, contaminated, 1, 1.0, l2_cfg);
    SolveConfig h01_cfg = base_cfg;
    h01_cfg.huber_delta = 0.1; h01_cfg.irls_steps = 1; h01_cfg.maxiter = 1500;
    const auto fh01 = solve_ribbon(g, ax, contaminated, 1, 1.0, h01_cfg);
    SolveConfig h005_cfg = base_cfg;
    h005_cfg.huber_delta = 0.005; h005_cfg.irls_steps = 4; h005_cfg.maxiter = 1500;
    const auto fh005 = solve_ribbon(g, ax, contaminated, 1, 1.0, h005_cfg);
    const double d_l2 = measure_drift(fl2.full_sol);
    const double d_h01 = measure_drift(fh01.full_sol);
    const double d_h005 = measure_drift(fh005.full_sol);
    std::cout << "huber_control delta0.1_down=" << fh01.last_frac_v_down << "," << fh01.last_frac_e_down
              << " delta0.005_down=" << fh005.last_frac_v_down << "," << fh005.last_frac_e_down
              << " drift_l2=" << d_l2 << " drift_h01=" << d_h01 << " drift_h005=" << d_h005
              << " outer_solves=" << fh005.outer_solves
              << " rel_ind=" << fh005.rel_ind << std::endl;
    check(fh005.last_frac_e_down > fh01.last_frac_e_down,
          "continuation Huber delta=0.005 did not downweight bridge edges more than delta=0.1");
    check(d_h005 < d_h01 && d_h005 < d_l2,
          "continuation Huber delta=0.005 did not reduce clean-trace drift vs delta=0.1 and L2");

    // Option A2 mixed-precision parity checks (additive L0, stride 4, gap_floor=1e-2, L2 and Huber).
    SolveConfig mix_cfg = gap_cfg;
    mix_cfg.precision = "mixed";
    mix_cfg.mg_l0_smooth = 0;
    mix_cfg.mg_first_stride = 4;
    mix_cfg.unseen_smooth = 0;
    mix_cfg.maxiter = 2500;
    const auto fmix = solve_ribbon(g, ax, tpos, 1, 1.0, mix_cfg);
    const double dmix = eval_field(g, fmix.full_sol, p1) - eval_field(g, fmix.full_sol, p0);
    const double dgap_ref = eval_field(g, fgap.full_sol, p1) - eval_field(g, fgap.full_sol, p0);
    const double mix_sol_diff = (fmix.full_sol - fgap.full_sol).norm() / std::max(1.0, fgap.full_sol.norm());
    std::cout << "mixed_equiv_control rel_ind=" << fmix.rel_ind << " iters=" << fmix.iters
              << " ddiff=" << std::abs(dmix - dgap_ref) << " sol_diff=" << mix_sol_diff << "\n";
    check(fmix.rel_ind <= 1e-12 && std::abs(dmix - dgap_ref) < 1e-9 && mix_sol_diff < 1e-4,
          "mixed L2 parity failed");
    SolveConfig mix_h_cfg = h005_cfg;
    mix_h_cfg.precision = "mixed";
    mix_h_cfg.gap_floor = 1e-2;
    mix_h_cfg.mg_l0_smooth = 0;
    mix_h_cfg.mg_first_stride = 4;
    mix_h_cfg.unseen_smooth = 0;
    mix_h_cfg.maxiter = 4000;
    const auto fmix_h = solve_ribbon(g, ax, contaminated, 1, 1.0, mix_h_cfg);
    const double d_mix_h = measure_drift(fmix_h.full_sol);
    std::cout << "mixed_huber_control rel_ind=" << fmix_h.rel_ind << " iters=" << fmix_h.iters
              << " outer_solves=" << fmix_h.outer_solves << " drift=" << d_mix_h
              << " ref_drift=" << d_h005 << "\n";
    check(fmix_h.rel_ind <= 1e-12 && d_mix_h < d_h01 && d_mix_h < d_l2,
          "mixed Huber parity failed");

    // Curl-consistent spiral-gradient prior control: two disconnected 120-deg arcs
    // separated radially by exactly 1.0 wrap (d_perp = 200 um) must collapse radially
    // with spiral_w=0 and recover ~1.0 turn with spiral_w=1e-5 (rel_ind <= 1e-10).
    {
        std::vector<Trace> rings;
        for (int wrap = 0; wrap < 2; ++wrap) {
            Trace arc;
            const double r0 = 260.0 + wrap * 200.0;
            for (int k = 0; k <= 16; ++k) {
                const double th = (double(k) / 16.0) * (tau / 3.0);
                arc.push_back({r0 * std::cos(th), r0 * std::sin(th), 3.0 * spacing_um});
            }
            rings.push_back(std::move(arc));
        }
        const PhysicalGrid gs{{7, 37, 37}, {-18 * spacing_um, -18 * spacing_um, 0.0},
                              {spacing_um, spacing_um, spacing_um}};
        const Vec pa{260.0 * std::cos(tau / 6.0), 260.0 * std::sin(tau / 6.0), 3.0 * spacing_um};
        const Vec pb{460.0 * std::cos(tau / 6.0), 460.0 * std::sin(tau / 6.0), 3.0 * spacing_um};
        SolveConfig sc0;
        sc0.solver = "mg"; sc0.precision = "mixed"; sc0.mg_l0_smooth = 0;
        sc0.mg_first_stride = 4; sc0.unseen_smooth = 0; sc0.gap_floor = 1e-2;
        sc0.agg_radius = 3.0; sc0.rtol = 1e-11; sc0.maxiter = 2500;
        const auto r0_sol = solve_ribbon(gs, ax, rings, 1, 1.0, sc0);
        const double jump0 = eval_field(gs, r0_sol.full_sol, pb) - eval_field(gs, r0_sol.full_sol, pa);
        SolveConfig sc1 = sc0;
        sc1.gap_floor = 0.0;
        sc1.spiral_w = 1e-5;
        sc1.spiral_pitch_um = 200.0;
        const auto r1_sol = solve_ribbon(gs, ax, rings, 1, 1.0, sc1);
        const double jump1 = eval_field(gs, r1_sol.full_sol, pb) - eval_field(gs, r1_sol.full_sol, pa);
        SolveConfig sc2 = sc1;
        sc2.spiral_w = 1e-4;
        const auto r2_sol = solve_ribbon(gs, ax, rings, 1, 1.0, sc2);
        const double jump2 = eval_field(gs, r2_sol.full_sol, pb) - eval_field(gs, r2_sol.full_sol, pa);
        std::cout << "spiral_prior_control jump_w0=" << jump0
                  << " jump_w1e5=" << jump1 << " jump_w1e4=" << jump2
                  << " rel_ind=" << r1_sol.rel_ind << "," << r2_sol.rel_ind
                  << " iters=" << r1_sol.iters << "," << r2_sol.iters << "\n";
        check(r1_sol.rel_ind <= 1e-10 && r2_sol.rel_ind <= 1e-10 &&
              std::abs(jump0) < 0.05 && jump1 > 0.8 && std::abs(jump2 - 1.0) < 0.05,
              "spiral_prior_control failed");

        // False cross-wrap bridge + spiral prior + Huber Semismooth Newton control (with NormalField):
        // a radial bridge connecting inner and outer wraps pulls L2 jump down, while Huber cuts the bridge
        // and satisfies exact long-double stationarity rel_ind <= 1e-10.
        std::vector<Trace> bridged = rings;
        std::vector<int> bfam = {0, 0};
        for (int wrap = 0; wrap < 2; ++wrap) {
            Trace vtr;
            const double r0 = 260.0 + wrap * 200.0;
            const double th = tau / 6.0;
            for (int k = 1; k <= 5; ++k)
                vtr.push_back({r0 * std::cos(th), r0 * std::sin(th), double(k) * spacing_um});
            bridged.push_back(std::move(vtr));
            bfam.push_back(1);
        }
        Trace bridge;
        const double th_b = tau / 6.0;
        for (int k = 0; k <= 8; ++k) {
            const double rr = 260.0 + (200.0 * k) / 8.0;
            bridge.push_back({rr * std::cos(th_b), rr * std::sin(th_b), 3.0 * spacing_um});
        }
        bridged.push_back(std::move(bridge));
        bfam.push_back(0);
        const NormalField nf_ctrl = NormalField::build_from_hv(gs, ax, bridged, bfam, 200.0);
        SolveConfig sc_bl2 = sc2;
        sc_bl2.precision = "fp64";
        sc_bl2.spiral_w = 2e-2;
        sc_bl2.nfield_ptr = &nf_ctrl;
        const auto bl2 = solve_ribbon(gs, ax, bridged, 1, 1.0, sc_bl2);
        const double j_bl2 = eval_field(gs, bl2.full_sol, pb) - eval_field(gs, bl2.full_sol, pa);
        SolveConfig sc_bhub = sc_bl2;
        sc_bhub.huber_delta = 0.01;
        sc_bhub.irls_steps = 2;
        const auto bhub = solve_ribbon(gs, ax, bridged, 1, 1.0, sc_bhub);
        const double j_bhub = eval_field(gs, bhub.full_sol, pb) - eval_field(gs, bhub.full_sol, pa);
        std::cout << "spiral_huber_control jump_l2=" << j_bl2 << " jump_huber=" << j_bhub
                  << " down=" << bhub.last_frac_v_down << "," << bhub.last_frac_e_down
                  << " rel_ind=" << bl2.rel_ind << "," << bhub.rel_ind
                  << " outer=" << bhub.outer_solves << " iters=" << bhub.iters << "\n";
        check(bl2.rel_ind <= 1e-10 && bhub.rel_ind <= 1e-10 &&
              bhub.last_frac_v_down > 0.0 && j_bhub > j_bl2 + 0.05,
              "spiral_huber_control failed");
    }
    std::cout << "controls=PASS\n";
}

void run_percolation_scan(const Trace& axis, int mode, const std::vector<size_t>& nz_list) {
    std::vector<int> all_fam;
    std::vector<Source> origins;
    const auto all_rows = train(axis, mode, 1, all_fam, origins);
    const double zmid = 0.5 * (lo + high);
    for (size_t nz : nz_list) {
        const double half = 0.5 * double(nz - 1) * spacing_um;
        const double zlo = std::max(lo, zmid - half), zhi = std::min(high, zmid + half);
        std::vector<Trace> tr;
        Vec minp{1e30, 1e30, 1e30}, maxp{-1e30, -1e30, -1e30};
        for (size_t i = 0; i < all_rows.size(); ++i) {
            if ((mix(static_cast<uint64_t>(origins[i].id)) % 5) == 0) continue;
            Trace seg;
            auto flush = [&] {
                if (seg.size() >= 2) {
                    for (auto p : seg)
                        for (int k = 0; k < 3; ++k) { minp[k] = std::min(minp[k], p[k]); maxp[k] = std::max(maxp[k], p[k]); }
                    tr.push_back(std::move(seg));
                }
                seg.clear();
            };
            for (auto p : all_rows[i]) {
                if (p[2] >= zlo && p[2] <= zhi) seg.push_back(p);
                else flush();
            }
            flush();
        }
        const double ox = std::floor(minp[0] / spacing_um) * spacing_um - 2 * spacing_um;
        const double oy = std::floor(minp[1] / spacing_um) * spacing_um - 2 * spacing_um;
        const size_t nx = size_t(std::ceil((maxp[0] - ox) / spacing_um)) + 3;
        const size_t ny = size_t(std::ceil((maxp[1] - oy) / spacing_um)) + 3;
        const size_t nodes = nz * ny * nx;
        DSU dsu(tr.size());
        std::vector<int32_t> owner(nodes, -1);
        std::vector<uint8_t> smask(tr.size(), 0);
        size_t seen_cnt = 0;
        for (size_t tid = 0; tid < tr.size(); ++tid) {
            uint8_t sm = 0;
            for (auto p : tr[tid]) {
                const double a = paris::angle(axis, p);
                sm |= uint8_t(1u << (static_cast<size_t>(8 + std::floor(8.0 * a)) % 8));
                const double ux = (p[0] - ox) / spacing_um, uy = (p[1] - oy) / spacing_um, uz = (p[2] - zlo) / spacing_um;
                const size_t x = size_t(std::floor(ux + 0.5)), y = size_t(std::floor(uy + 0.5));
                const size_t z = std::min(size_t(std::max(0.0, uz)), nz - 2);
                const double tz = uz - double(z);
                const size_t klo = (tz >= 1.0) ? 1 : 0, khi = (tz <= 0.0) ? 1 : 2;
                for (size_t k = klo; k < khi; ++k)
                    for (size_t j = 0; j < 3; ++j)
                        for (size_t i = 0; i < 3; ++i) {
                            const size_t gidx = ((z + k) * ny + y - 1 + j) * nx + x - 1 + i;
                            if (owner[gidx] < 0) { owner[gidx] = static_cast<int32_t>(tid); ++seen_cnt; }
                            else dsu.unite(static_cast<uint32_t>(tid), static_cast<uint32_t>(owner[gidx]));
                        }
            }
            smask[tid] = sm;
        }
        std::unordered_map<uint32_t, std::pair<size_t, uint8_t>> comps;
        for (size_t tid = 0; tid < tr.size(); ++tid) {
            auto& c = comps[dsu.find(static_cast<uint32_t>(tid))];
            c.first++; c.second |= smask[tid];
        }
        size_t giant = 0, c360 = 0, tr360 = 0;
        for (const auto& [root, info] : comps) {
            giant = std::max(giant, info.first);
            if (info.second == 0xFF) { ++c360; tr360 += info.first; }
        }
        std::cout << "scan mode=" << mode << " nz=" << nz << " dz_mm=" << (zhi - zlo) * 1e-3
                  << " nodes=" << nodes << " seen=" << seen_cnt
                  << " traces=" << tr.size() << " comps=" << comps.size()
                  << " giant=" << giant << " (" << double(giant) / double(tr.size()) << ")"
                  << " comps_360=" << c360 << " tr_360=" << tr360
                  << " (" << double(tr360) / double(tr.size()) << ")\n";
    }
}

void summarize(const char* label, std::vector<double>& vals) {
    if (vals.empty()) { std::cout << label << " count=0\n"; return; }
    std::sort(vals.begin(), vals.end());
    const size_t n = vals.size();
    const double med = (vals[(n - 1) / 2] + vals[n / 2]) / 2.0;
    const double p95 = vals[n - 1 - n / 20];
    size_t over = 0;
    for (double v : vals) over += (v > 0.1);
    std::cout << label << " count=" << n << " over_0.1=" << over
              << " med=" << med << " p95=" << p95 << " max=" << vals.back() << "\n";
}

size_t default_coarse_z(bool is_crop, size_t nz) {
    if (is_crop) return 1;
    if (nz <= 20) return 3;
    if (nz <= 80) return 4;
    return 8;
}
}  // namespace

int main(int argc, char** argv) try {
    // Eliminate OpenBLAS thread-pool contention inside OpenMP-parallel CHOLMOD calls.
    if (auto fn = reinterpret_cast<void (*)(int)>(dlsym(RTLD_DEFAULT, "openblas_set_num_threads"))) {
        fn(1);
    }
    if (argc == 1) {
        run_controls();
        return 0;
    }
    check(argc >= 4,
          "usage: paris4_ribbon_schwarz <umbilicus.json> <mode 0|1> <scan|crop|ring> "
          "[--solver mg|ribbon] [--precision mixed|fp64] [--mg-cycle w|v] [--mg-smooth K] [--mg-l0-smooth K] "
          "[--mg-first-stride S] [--mg-coarse-max N] [--agg-radius R] "
          "[--nz N] [--slab-z S] [--tile-xy T] [--tile-overlap O] "
          "[--coarse-xy CXY] [--coarse-z CZ] [--coarse-basis p1|b2] [--unseen-smooth K] "
          "[--gap-floor G] [--spiral-w W] [--spiral-pitch-um D] [--spiral-normal circle|hv] "
          "[--huber-delta D] [--irls-steps K] [--rtol R] [--maxiter M] "
          "[--dump-field PREFIX]");
    const char* umb_path = argv[1];
    auto parse_size = [](const std::string& s, const char* name) -> size_t {
        size_t out = 0;
        const char* begin = s.data();
        const char* end = begin + s.size();
        const auto [ptr, ec] = std::from_chars(begin, end, out);
        check(ec == std::errc() && ptr == end, name);
        return out;
    };
    auto parse_double = [](const std::string& s, const char* name) -> double {
        check(!s.empty() && !std::isspace(static_cast<unsigned char>(s[0])), name);
        char* end = nullptr;
        errno = 0;
        const double out = std::strtod(s.c_str(), &end);
        check(errno == 0 && end == s.c_str() + s.size() && std::isfinite(out), name);
        return out;
    };
    const std::string mode_s = argv[2];
    check(mode_s == "0" || mode_s == "1", "invalid mode");
    const int mode = (mode_s == "1") ? 1 : 0;
    const std::string domain = argv[3];
    check(domain == "scan" || domain == "crop" || domain == "ring", "invalid domain");

    size_t nz_opt = 33, slab_z_opt = 7, coarse_xy_opt = 0, coarse_z_opt = 0;
    bool tile_xy_set = false, tile_ov_set = false, agg_radius_set = false;
    size_t tile_xy_opt = 0, tile_ov_opt = 32;
    std::string dump_field_prefix;
    SolveConfig cfg;
    cfg.verbose = true;
    for (int i = 4; i < argc; ++i) {
        const std::string flag = argv[i];
        check(i + 1 < argc, "missing value for option");
        const std::string val = argv[++i];
        if (flag == "--solver") cfg.solver = val;
        else if (flag == "--precision") cfg.precision = val;
        else if (flag == "--mg-cycle") {
            check(val == "w" || val == "v", "invalid --mg-cycle");
            cfg.mg_wcycle = (val == "w");
        }
        else if (flag == "--mg-smooth") cfg.mg_smooth = parse_size(val, "invalid --mg-smooth");
        else if (flag == "--mg-l0-smooth") cfg.mg_l0_smooth = parse_size(val, "invalid --mg-l0-smooth");
        else if (flag == "--mg-first-stride") cfg.mg_first_stride = parse_size(val, "invalid --mg-first-stride");
        else if (flag == "--mg-coarse-max") cfg.mg_coarse_max = parse_size(val, "invalid --mg-coarse-max");
        else if (flag == "--agg-radius") { cfg.agg_radius = parse_double(val, "invalid --agg-radius"); agg_radius_set = true; }
        else if (flag == "--nz") nz_opt = parse_size(val, "invalid --nz");
        else if (flag == "--slab-z") slab_z_opt = parse_size(val, "invalid --slab-z");
        else if (flag == "--tile-xy") { tile_xy_opt = parse_size(val, "invalid --tile-xy"); tile_xy_set = true; }
        else if (flag == "--tile-overlap") { tile_ov_opt = parse_size(val, "invalid --tile-overlap"); tile_ov_set = true; }
        else if (flag == "--coarse-xy") coarse_xy_opt = parse_size(val, "invalid --coarse-xy");
        else if (flag == "--coarse-z") coarse_z_opt = parse_size(val, "invalid --coarse-z");
        else if (flag == "--coarse-basis") cfg.coarse_basis = val;
        else if (flag == "--unseen-smooth") cfg.unseen_smooth = parse_size(val, "invalid --unseen-smooth");
        else if (flag == "--gap-floor") cfg.gap_floor = parse_double(val, "invalid --gap-floor");
        else if (flag == "--spiral-w") cfg.spiral_w = parse_double(val, "invalid --spiral-w");
        else if (flag == "--spiral-pitch-um") cfg.spiral_pitch_um = parse_double(val, "invalid --spiral-pitch-um");
        else if (flag == "--spiral-normal") cfg.spiral_normal = val;
        else if (flag == "--huber-delta") cfg.huber_delta = parse_double(val, "invalid --huber-delta");
        else if (flag == "--irls-steps") cfg.irls_steps = parse_size(val, "invalid --irls-steps");
        else if (flag == "--rtol") cfg.rtol = parse_double(val, "invalid --rtol");
        else if (flag == "--maxiter") cfg.maxiter = parse_size(val, "invalid --maxiter");
        else if (flag == "--dump-field") dump_field_prefix = val;
        else throw std::runtime_error("unknown flag: " + flag);
    }
    check(cfg.solver == "mg" || cfg.solver == "ribbon", "invalid --solver");
    check(cfg.precision == "mixed" || cfg.precision == "fp64", "invalid --precision");
    check(cfg.mg_smooth >= 1 && cfg.mg_coarse_max >= 64, "invalid --mg-smooth or --mg-coarse-max");
    check(cfg.mg_first_stride >= 2, "invalid --mg-first-stride");
    check(!agg_radius_set || (cfg.agg_radius >= 0.0 && std::isfinite(cfg.agg_radius)), "invalid --agg-radius");
    check(nz_opt >= 3 && slab_z_opt >= 2, "invalid nz or slab-z");
    check(cfg.coarse_basis == "p1" || cfg.coarse_basis == "b2", "invalid --coarse-basis");
    check(cfg.gap_floor >= 0.0 && std::isfinite(cfg.gap_floor), "invalid gap-floor");
    check(cfg.spiral_w >= 0.0 && std::isfinite(cfg.spiral_w), "invalid spiral-w");
    check(cfg.spiral_pitch_um >= 0.0 && std::isfinite(cfg.spiral_pitch_um), "invalid spiral-pitch-um");
    check(cfg.spiral_normal == "circle" || cfg.spiral_normal == "hv", "invalid --spiral-normal");
    check(cfg.huber_delta >= 0.0 && std::isfinite(cfg.huber_delta), "invalid huber-delta");
    check(cfg.huber_delta == 0.0 || cfg.irls_steps >= 1, "invalid irls-steps (must be >= 1 when huber-delta > 0)");
    check(cfg.rtol > 0.0 && cfg.rtol < 1.0 && cfg.maxiter >= 1, "invalid rtol or maxiter");

    const auto axis = umbilicus(umb_path);
    if (domain == "scan") {
        std::cout << std::setprecision(16);
        run_percolation_scan(axis, mode, {3, 9, 17, 25, 33, 65, 129, 285});
        return 0;
    }

    const bool is_crop = (domain == "crop");
    const size_t nz = is_crop ? 5 : nz_opt;
    cfg.factor_xy = coarse_xy_opt ? coarse_xy_opt : (is_crop ? 4 : 8);
    cfg.factor_z = coarse_z_opt ? coarse_z_opt : default_coarse_z(is_crop, nz);
    cfg.slab_z_width = is_crop ? 6 : slab_z_opt;
    cfg.tile_xy = tile_xy_set ? tile_xy_opt : (is_crop ? 0 : 480);
    cfg.tile_overlap = tile_ov_set ? tile_ov_opt : (tile_xy_set ? 16 : 32);
    check(cfg.tile_xy == 0 || (cfg.tile_overlap >= 2 && cfg.tile_overlap < cfg.tile_xy),
          "invalid --tile-overlap (must be >= 2 and < --tile-xy when --tile-xy > 0)");

    std::cout << std::setprecision(16) << "domain=" << domain << " mode=" << mode
              << " solver=" << cfg.solver
              << " precision=" << cfg.precision
              << " nz=" << nz << " order=2 spacing_um=" << spacing_um << " lambda=" << reg_lambda
              << " gap_floor=" << cfg.gap_floor << " huber_delta=" << cfg.huber_delta
              << " irls_steps=" << cfg.irls_steps
              << " mg_cycle=" << (cfg.mg_wcycle ? "w" : "v")
              << " mg_smooth=" << cfg.mg_smooth
              << " mg_l0_smooth=" << cfg.mg_l0_smooth
              << " mg_first_stride=" << cfg.mg_first_stride
              << " mg_coarse_max=" << cfg.mg_coarse_max
              << " agg_radius=" << (agg_radius_set ? std::to_string(cfg.agg_radius) : std::string("auto"))
              << " tile_xy=" << cfg.tile_xy << " tile_ov=" << cfg.tile_overlap
              << " slab_z=" << cfg.slab_z_width
              << " coarse_xy=" << cfg.factor_xy << " coarse_z=" << cfg.factor_z
              << " coarse_basis=" << cfg.coarse_basis
              << " unseen_smooth=" << cfg.unseen_smooth
              << " omp_threads=" << omp_get_max_threads() << "\n";

    const double zmid = 0.5 * (lo + high);
    const double dz_span = double(nz - 1) * spacing_um;
    double zlo = std::max(lo, zmid - 0.5 * dz_span);
    double zhi = std::min(high, zlo + dz_span);
    const double xlo = is_crop ? 47500.0 : -1e30;
    const double xhi = is_crop ? 57500.0 : 1e30;
    const double ylo = is_crop ? 27500.0 : -1e30;
    const double yhi = is_crop ? 37500.0 : 1e30;

    std::vector<Trace> slab_traces, raw_val_traces;
    std::vector<int> slab_fam, raw_val_fam;
    Vec minp{1e30, 1e30, 1e30}, maxp{-1e30, -1e30, -1e30};
    size_t slab_verts = 0, train_ge1 = 0;
    double train_max_turns = 0.0;
    std::bitset<8> train_h_sec, train_v_sec;
    {
        std::vector<int> all_fam;
        std::vector<Source> origins;
        const auto all_rows = train(axis, mode, 1, all_fam, origins);
        if (!is_crop && dz_span < (high - lo)) {
            size_t best_ge1 = 0;
            double best_max = 0.0, best_z0 = zlo;
            for (double cand_z0 = lo; cand_z0 + dz_span <= high; cand_z0 += 4.0 * spacing_um) {
                const double cand_z1 = cand_z0 + dz_span;
                size_t ge1 = 0;
                double mx = 0.0;
                for (size_t i = 0; i < all_rows.size(); ++i) {
                    if (all_fam[i] != 0) continue;
                    if ((mix(static_cast<uint64_t>(origins[i].id)) % 5) == 0) continue;
                    Trace seg;
                    auto flush_s = [&] {
                        if (seg.size() >= 2) {
                            const auto u = angles(axis, seg);
                            double a = 0.0, b = 0.0;
                            for (double v : u) { a = std::min(a, v); b = std::max(b, v); }
                            mx = std::max(mx, b - a);
                            ge1 += (b - a >= 1.0);
                        }
                        seg.clear();
                    };
                    for (auto p : all_rows[i]) {
                        if (p[2] >= cand_z0 && p[2] <= cand_z1) seg.push_back(p);
                        else flush_s();
                    }
                    flush_s();
                }
                if (ge1 > best_ge1 || (ge1 == best_ge1 && mx > best_max)) {
                    best_ge1 = ge1; best_max = mx; best_z0 = cand_z0;
                }
            }
            zlo = best_z0;
            zhi = zlo + dz_span;
            train_ge1 = best_ge1;
            train_max_turns = best_max;
        }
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
                            for (int k = 0; k < 3; ++k) { minp[k] = std::min(minp[k], p[k]); maxp[k] = std::max(maxp[k], p[k]); }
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
        if (cfg.spiral_w > 0.0 && cfg.spiral_pitch_um == 0.0) {
            // Strictly calibrate radial pitch from 80% training H traces (|dz| <= 200 um exact 1-turn returns).
            std::vector<double> drs;
            size_t n_pos = 0, n_neg = 0;
            for (size_t i = 0; i < all_rows.size(); ++i) {
                if (all_fam[i] != 0 || (mix(static_cast<uint64_t>(origins[i].id)) % 5) == 0) continue;
                const auto& t = all_rows[i];
                if (t.size() < 20) continue;
                const auto u = angles(axis, t);
                double umin = u[0], umax = u[0];
                for (double v : u) { umin = std::min(umin, v); umax = std::max(umax, v); }
                if (umax - umin < 1.0) continue;
                std::vector<double> rr(t.size());
                for (size_t j = 0; j < t.size(); ++j) {
                    const auto c = center(axis, t[j][2]);
                    rr[j] = std::hypot(t[j][0] - c[0], t[j][1] - c[1]);
                }
                for (size_t a = 0; a < t.size(); a += 20) {
                    for (size_t b = a + 1; b < t.size(); ++b) {
                        const double du = u[b] - u[a];
                        if (std::abs(std::abs(du) - 1.0) < 0.005) {
                            if (std::abs(t[b][2] - t[a][2]) <= 200.0) {
                                const double sgn = (du >= 0.0) ? 1.0 : -1.0;
                                const double dr = (rr[b] - rr[a]) / sgn;
                                drs.push_back(dr);
                                if (dr > 0.0) ++n_pos;
                                else if (dr < 0.0) ++n_neg;
                            }
                            break;
                        }
                    }
                }
            }
            check(drs.size() >= 10 && double(n_pos) > 0.9 * double(drs.size()),
                  "spiral_calib failed: insufficient or ambiguous 1-turn training returns");
            std::sort(drs.begin(), drs.end());
            cfg.spiral_pitch_um = 0.5 * (drs[(drs.size() - 1) / 2] + drs[drs.size() / 2]);
            std::cout << "spiral_calib returns=" << drs.size()
                      << " pos=" << n_pos << " neg=" << n_neg
                      << " med_d_perp_um=" << cfg.spiral_pitch_um
                      << " spiral_w=" << cfg.spiral_w << std::endl;
        } else if (cfg.spiral_w > 0.0) {
            std::cout << "spiral_calib manual=1 med_d_perp_um=" << cfg.spiral_pitch_um
                      << " spiral_w=" << cfg.spiral_w << std::endl;
        }
    }
    trim_heap();
    check(!slab_traces.empty(), "empty slab");

    const double ox = std::floor(minp[0] / spacing_um) * spacing_um - 2 * spacing_um;
    const double oy = std::floor(minp[1] / spacing_um) * spacing_um - 2 * spacing_um;
    const size_t nx = size_t(std::ceil((maxp[0] - ox) / spacing_um)) + 3;
    const size_t ny = size_t(std::ceil((maxp[1] - oy) / spacing_um)) + 3;
    const PhysicalGrid g{{nz, ny, nx}, {ox, oy, zlo}, {spacing_um, spacing_um, spacing_um}};
    const size_t nodes = nz * ny * nx;

    std::vector<uint8_t> seen(nodes, 0);
    size_t seen_count = 0, giant_traces = 0, traces_360 = 0, comps_total = 0;
    {
        DSU dsu(slab_traces.size());
        std::vector<int32_t> owner(nodes, -1);
        std::vector<uint8_t> smask(slab_traces.size(), 0);
        for (size_t tid = 0; tid < slab_traces.size(); ++tid) {
            uint8_t sm = 0;
            for (auto p : slab_traces[tid]) {
                const double a = paris::angle(axis, p);
                sm |= uint8_t(1u << (static_cast<size_t>(8 + std::floor(8.0 * a)) % 8));
                for (auto [idx, w] : basis(g, p)) {
                    seen.at(idx) = 1;
                    if (owner[idx] < 0) { owner[idx] = static_cast<int32_t>(tid); ++seen_count; }
                    else dsu.unite(static_cast<uint32_t>(tid), static_cast<uint32_t>(owner[idx]));
                }
            }
            smask[tid] = sm;
        }
        std::unordered_map<uint32_t, std::pair<size_t, uint8_t>> comps;
        for (size_t tid = 0; tid < slab_traces.size(); ++tid) {
            auto& c = comps[dsu.find(static_cast<uint32_t>(tid))];
            c.first++; c.second |= smask[tid];
        }
        comps_total = comps.size();
        for (const auto& [root, info] : comps) {
            giant_traces = std::max(giant_traces, info.first);
            if (info.second == 0xFF) traces_360 += info.first;
        }
    }
    trim_heap();

    std::cout << "z_window_um=[" << zlo << "," << zhi << "] train_ge1_H=" << train_ge1
              << " train_max_H_turns=" << train_max_turns << "\n"
              << "shape=" << nz << "x" << ny << "x" << nx << " nodes=" << nodes
              << " train_traces=" << slab_traces.size() << " train_verts=" << slab_verts
              << " train_sectors_H=" << train_h_sec.count() << "/8 train_sectors_V=" << train_v_sec.count() << "/8\n"
              << "seen_coeffs=" << seen_count << " frac=" << double(seen_count) / double(nodes)
              << " bspline_comps=" << comps_total << " giant_traces=" << giant_traces
              << " (" << double(giant_traces) / double(slab_traces.size()) << ") traces_in_360_comps=" << traces_360 << std::endl;

    if (!agg_radius_set) {
        cfg.agg_radius = is_crop ? 3.0 : std::max(5.0, 5.0 * std::sqrt(double(seen_count) / 7.5e6));
    }

    std::unique_ptr<NormalField> owned_nfield;
    if (cfg.spiral_w > 0.0 && cfg.spiral_normal == "hv") {
        owned_nfield = std::make_unique<NormalField>(
            NormalField::build_from_hv(g, axis, slab_traces, slab_fam, 400.0));
        cfg.nfield_ptr = owned_nfield.get();
    }
    const auto sol = solve_ribbon(g, axis, slab_traces, 1, 1.0, cfg);
    double w_min_seen = INFINITY, w_max_seen = -INFINITY;
    for (size_t i = 0; i < nodes; ++i)
        if (seen[i]) {
            w_min_seen = std::min(w_min_seen, sol.full_sol[static_cast<Eigen::Index>(i)]);
            w_max_seen = std::max(w_max_seen, sol.full_sol[static_cast<Eigen::Index>(i)]);
        }
    std::cout << "solve_ribbon solver=" << cfg.solver
              << " precision=" << cfg.precision
              << " z_slabs=" << sol.z_slabs
              << " tiles=" << sol.tiles << " tile_colors=" << sol.tile_colors
              << " mg_levels=" << sol.mg_levels << " agg_count=" << sol.agg_count
              << " unseen_smooth=" << sol.unseen_smooth
              << " ribbon_sum=" << sol.ribbon_nodes_sum
              << " outer_solves=" << sol.outer_solves << " iters=" << sol.iters
              << " rel_pcg=" << sol.rel_pcg << " rel_ind=" << sol.rel_ind
              << " frac_v_down=" << sol.last_frac_v_down << " frac_e_down=" << sol.last_frac_e_down
              << " setup_sec=" << sol.setup_sec << " pcg_sec=" << sol.pcg_sec << " verify_sec=" << sol.verify_sec
              << " seen_W_span=" << (w_max_seen - w_min_seen) << " [" << w_min_seen << "," << w_max_seen << "]"
              << " live_rss_mb=" << live_rss_mb() << " peak_rss_mb=" << peak_rss_mb() << std::endl;

    if (!dump_field_prefix.empty()) {
        const std::string w_path = dump_field_prefix + ".W.f64";
        const std::string s_path = dump_field_prefix + ".seen.u8";
        const std::string m_path = dump_field_prefix + ".meta.json";
        {
            std::ofstream wf(w_path, std::ios::binary | std::ios::trunc);
            check(bool(wf), "failed to open --dump-field W output");
            const char* p = reinterpret_cast<const char*>(sol.full_sol.data());
            size_t rem = nodes * sizeof(double);
            constexpr size_t chunk = 64ULL << 20;
            while (rem > 0) {
                const size_t step = std::min(rem, chunk);
                wf.write(p, static_cast<std::streamsize>(step));
                check(bool(wf), "failed writing --dump-field W output");
                p += step;
                rem -= step;
            }
        }
        {
            std::ofstream sf(s_path, std::ios::binary | std::ios::trunc);
            check(bool(sf), "failed to open --dump-field seen output");
            sf.write(reinterpret_cast<const char*>(seen.data()), static_cast<std::streamsize>(nodes));
            check(bool(sf), "failed writing --dump-field seen output");
        }
        {
            std::ofstream mf(m_path, std::ios::trunc);
            check(bool(mf), "failed to open --dump-field meta output");
            mf << std::setprecision(17)
               << "{\n"
               << "  \"domain\": \"" << domain << "\",\n"
               << "  \"mode\": " << mode << ",\n"
               << "  \"solver\": \"" << cfg.solver << "\",\n"
               << "  \"precision\": \"" << cfg.precision << "\",\n"
               << "  \"shape\": [" << nz << ", " << ny << ", " << nx << "],\n"
               << "  \"nodes\": " << nodes << ",\n"
               << "  \"origin_um\": [" << ox << ", " << oy << ", " << zlo << "],\n"
               << "  \"spacing_um\": " << spacing_um << ",\n"
               << "  \"zlo_um\": " << zlo << ",\n"
               << "  \"zhi_um\": " << zhi << ",\n"
               << "  \"gap_floor\": " << cfg.gap_floor << ",\n"
               << "  \"huber_delta\": " << cfg.huber_delta << ",\n"
               << "  \"irls_steps\": " << cfg.irls_steps << ",\n"
               << "  \"rel_ind\": " << sol.rel_ind << ",\n"
               << "  \"rel_pcg\": " << sol.rel_pcg << ",\n"
               << "  \"iters\": " << sol.iters << ",\n"
               << "  \"seen_coeffs\": " << seen_count << ",\n"
               << "  \"seen_W_min\": " << w_min_seen << ",\n"
               << "  \"seen_W_max\": " << w_max_seen << ",\n"
               << "  \"seen_W_span\": " << (w_max_seen - w_min_seen) << "\n"
               << "}\n";
        }
        std::cout << "dumped_field prefix=" << dump_field_prefix
                  << " nodes=" << nodes << " seen=" << seen_count << std::endl;
    }

    auto ratio_summary = [](const std::string& label, std::vector<double>& v) {
        if (v.empty()) { std::cout << label << " count=0\n"; return; }
        std::sort(v.begin(), v.end());
        const size_t n = v.size();
        size_t nonpos = 0;
        for (double x : v) nonpos += (x <= 0.0);
        std::cout << label << " count=" << n << " nonpos=" << nonpos << "/" << n
                  << " min=" << v.front() << " p25=" << v[n / 4]
                  << " med=" << (v[(n - 1) / 2] + v[n / 2]) / 2.0
                  << " p75=" << v[(3 * n) / 4] << " max=" << v.back() << "\n";
    };

    auto eval_val_window = [&](const char* prefix, double wz0, double wz1) {
        std::vector<Trace> val_traces;
        std::vector<int> val_fam;
        for (size_t i = 0; i < raw_val_traces.size(); ++i) {
            Trace seg;
            auto flush = [&] {
                if (seg.size() >= 2) { val_traces.push_back(std::move(seg)); val_fam.push_back(raw_val_fam[i]); }
                seg.clear();
            };
            for (auto p : raw_val_traces[i]) {
                const bool inside = p[0] >= ox + spacing_um && p[0] <= ox + (nx - 2) * spacing_um &&
                                    p[1] >= oy + spacing_um && p[1] <= oy + (ny - 2) * spacing_um &&
                                    p[2] >= wz0 && p[2] <= wz1;
                if (inside) seg.push_back(p);
                else flush();
            }
            flush();
        }
        std::vector<double> vh_all, vv_all, vh_sup_range, vh_fill_range, vv_sup_range, vv_fill_range;
        std::vector<double> vh_ratios_sup, vh_ratios_fill, vh_edge_slopes_sup, vh_edge_slopes_fill;
        size_t vh_nonpos_adv_all = 0, vh_adv_all = 0, vh_nonpos_adv_sup = 0, vh_adv_sup = 0;
        for (size_t i = 0; i < val_traces.size(); ++i) {
            const auto& t = val_traces[i];
            const auto u = angles(axis, t);
            const int sign = u.back() >= 0.0 ? 1 : -1;
            double qlo = INFINITY, qhi = -INFINITY, slo = INFINITY, shi = -INFINITY, flo = INFINITY, fhi = -INFINITY;
            size_t ns = 0, nf = 0;
            double wprev = 0.0, w0 = 0.0, w1 = 0.0;
            bool prev_ok = false, all_ok = true;
            for (size_t j = 0; j < t.size(); ++j) {
                bool ok = true;
                double w = 0.0;
                for (auto [col, wt] : basis(g, t[j])) {
                    w += wt * sol.full_sol[static_cast<Eigen::Index>(col)];
                    ok = ok && (seen.at(col) != 0);
                }
                all_ok = all_ok && ok;
                const double q = w - u[j];
                qlo = std::min(qlo, q); qhi = std::max(qhi, q);
                if (ok) { slo = std::min(slo, q); shi = std::max(shi, q); ++ns; }
                else { flo = std::min(flo, q); fhi = std::max(fhi, q); ++nf; }
                if (j == 0) w0 = w;
                else if (!val_fam[i]) {
                    const double du = u[j] - u[j - 1];
                    if (sign * du > 0.0) {
                        ++vh_adv_all;
                        vh_nonpos_adv_all += (sign * (w - wprev) <= 0.0);
                        if (ok && prev_ok) {
                            ++vh_adv_sup;
                            vh_nonpos_adv_sup += (sign * (w - wprev) <= 0.0);
                            if (std::abs(du) >= 1e-4) vh_edge_slopes_sup.push_back((w - wprev) / du);
                        } else if (std::abs(du) >= 1e-4) {
                            vh_edge_slopes_fill.push_back((w - wprev) / du);
                        }
                    }
                }
                wprev = w; prev_ok = ok; w1 = w;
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
        const std::string pfx(prefix);
        std::cout << pfx << "_H_nonpos_on_advancing all=" << vh_nonpos_adv_all << "/" << vh_adv_all
                  << " strict_sup=" << vh_nonpos_adv_sup << "/" << vh_adv_sup << "\n";
        summarize((pfx + "_H_all").c_str(), vh_all);
        summarize((pfx + "_H_strict_sup").c_str(), vh_sup_range);
        summarize((pfx + "_H_reg_fill").c_str(), vh_fill_range);
        summarize((pfx + "_V_all").c_str(), vv_all);
        summarize((pfx + "_V_strict_sup").c_str(), vv_sup_range);
        summarize((pfx + "_V_reg_fill").c_str(), vv_fill_range);
        ratio_summary(pfx + "_H_secant_ratio_strict_sup(du>=0.02)", vh_ratios_sup);
        ratio_summary(pfx + "_H_secant_ratio_reg_fill(du>=0.02)", vh_ratios_fill);
        ratio_summary(pfx + "_H_edge_slope_strict_sup", vh_edge_slopes_sup);
        ratio_summary(pfx + "_H_edge_slope_reg_fill", vh_edge_slopes_fill);
    };

    eval_val_window("val", zlo, zhi);
    if (!is_crop) {
        const double zc = 0.5 * (zlo + zhi);
        eval_val_window("val_core9", zc - 4.0 * spacing_um, zc + 4.0 * spacing_um);
    }

    const auto ps = probes(axis, mode);
    size_t h_segs = 0, h_pts = 0, h_sup = 0, h_nonpos_all = 0, h_steps_all = 0;
    std::vector<double> h_all_r, h_sec_r, h_slope_fill;
    for (const auto& p : ps) {
        Trace seg; Vector su;
        auto flush = [&] {
            if (seg.size() >= 2) {
                ++h_segs;
                double qlo = INFINITY, qhi = -INFINITY, wprev = 0.0, w0 = 0.0, w1 = 0.0;
                for (size_t j = 0; j < seg.size(); ++j) {
                    bool ok = true; double w = 0.0;
                    for (auto [col, wt] : basis(g, seg[j])) {
                        w += wt * sol.full_sol[static_cast<Eigen::Index>(col)];
                        ok = ok && (seen.at(col) != 0);
                    }
                    ++h_pts; h_sup += ok;
                    const double q = w - p.sign * su[j];
                    qlo = std::min(qlo, q); qhi = std::max(qhi, q);
                    if (j == 0) w0 = w;
                    else {
                        const double du = p.sign * (su[j] - su[j - 1]);
                        ++h_steps_all;
                        h_nonpos_all += (p.sign * (w - wprev) <= 0.0);
                        if (std::abs(du) >= 1e-4) h_slope_fill.push_back((w - wprev) / du);
                    }
                    wprev = w; w1 = w;
                }
                h_all_r.push_back(qhi - qlo);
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
            if (inside) { seg.push_back(pt); su.push_back(double(j) / 256.0); }
            else flush();
        }
        flush();
    }
    const char* h_status = (h_pts == 0) ? "ABSTAIN_EMPTY" : ((h_sup == 0) ? "ABSTAIN_REG_FILL_ONLY" : "MIXED");
    std::cout << "held_slab segs=" << h_segs << " pts=" << h_pts << " strict_sup=" << h_sup
              << " reg_fill=" << (h_pts - h_sup) << " status=" << h_status
              << " all_nonpos=" << h_nonpos_all << "/" << h_steps_all << "\n";
    summarize("held_all_range", h_all_r);
    ratio_summary("held_secant_ratio(du>=0.02)", h_sec_r);
    ratio_summary("held_edge_slope_reg_fill", h_slope_fill);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
