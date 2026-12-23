#include "arc.hpp"
#include <Eigen/CholmodSupport>
#include <malloc.h>
#include <omp.h>
#include <algorithm>
#include <bitset>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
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
constexpr double huber_delta_default = 0.1;  // turns: matches 0.1-turn drift tolerance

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

std::vector<Term> basis_tri(const PhysicalGrid& grid, Vec p) {
    const auto [nz, ny, nx] = grid.shape;
    Vec u{};
    size_t lo[3];
    for (size_t k = 0; k < 3; ++k) {
        const size_t n = grid.shape[2 - k];
        u[k] = (p[k] - grid.origin[k]) / grid.spacing[k];
        check(u[k] >= 0 && u[k] <= double(n - 1), "outside grid");
        lo[k] = std::min<size_t>(size_t(u[k]), n - 2);
    }
    const double tx = u[0] - double(lo[0]);
    const double ty = u[1] - double(lo[1]);
    const double tz = u[2] - double(lo[2]);
    const size_t x0 = lo[0], y0 = lo[1], z0 = lo[2];
    std::vector<Term> terms;
    terms.reserve(8);
    double remaining = 1.0;
    for (int k = 0; k < 2; ++k)
        for (int j = 0; j < 2; ++j)
            for (int i = 0; i < 2; ++i) {
                const double weight = (i ? tx : 1.0 - tx) * (j ? ty : 1.0 - ty) * (k ? tz : 1.0 - tz);
                const double w = std::round(weight * 0x1p53) * 0x1p-53;
                if (w) terms.push_back({((z0 + k) * ny + y0 + j) * nx + x0 + i, w});
                remaining -= w;
            }
    std::max_element(terms.begin(), terms.end(), [](auto a, auto b) {
        return a.coefficient < b.coefficient;
    })->coefficient += remaining;
    return terms;
}

double eval_field(const PhysicalGrid& g, const Dense& x, Vec p, bool trilinear = false) {
    double v = 0;
    for (auto [i, w] : (trilinear ? basis_tri(g, p) : basis(g, p))) v += w * x[static_cast<Eigen::Index>(i)];
    return v;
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

// Independent long-double stationary gradient of the (optionally Huber) objective,
// evaluated directly from traces + umbilicus + observation basis + curvature regularizer.
double independent_stationary(const PhysicalGrid& g, const Trace& axis, const std::vector<Trace>& traces,
                              int h, double step, double lambda, bool trilinear,
                              double huber_delta, const Dense& sol) {
    const auto [nz, ny, nx] = g.shape;
    const size_t nodes = nz * ny * nx;
    const size_t plane = ny * nx;
    const long double lam = lambda;
    const long double floor_lam = floor_scale * lambda;
    std::vector<long double> grad(nodes, 0.0L);

    auto stencil_of = [&](Vec p) -> std::vector<Term> {
        return trilinear ? basis_tri(g, p) : basis(g, p);
    };
    auto gradient_norm = [&](bool is_zero) -> long double {
        std::fill(grad.begin(), grad.end(), 0.0L);
        if (!is_zero) {
            size_t stride = 1;
            for (size_t width : {size_t(nx), size_t(ny), size_t(nz)}) {
                for (size_t i = 0; i < nodes; ++i) {
                    const size_t k = (i / stride) % width;
                    if (!k || k + 1 == width) continue;
                    const long double r = static_cast<long double>(sol[static_cast<Eigen::Index>(i - stride)])
                                        - 2.0L * static_cast<long double>(sol[static_cast<Eigen::Index>(i)])
                                        + static_cast<long double>(sol[static_cast<Eigen::Index>(i + stride)]);
                    const long double f = lam * r;
                    if (i - stride) grad[i - stride] += f;
                    if (i) grad[i] -= 2.0L * f;
                    if (i + stride) grad[i + stride] += f;
                }
                stride *= width;
            }
            for (size_t z = 0; z < nz; ++z)
                for (size_t y = 0; y < ny; ++y)
                    for (size_t xx = 0; xx < nx; ++xx) {
                        const size_t i = z * plane + y * nx + xx;
                        const long double xi = static_cast<long double>(sol[static_cast<Eigen::Index>(i)]);
                        if (xx + 1 < nx) {
                            const long double f = floor_lam * (xi - static_cast<long double>(sol[static_cast<Eigen::Index>(i + 1)]));
                            if (i) grad[i] += f;
                            if (i + 1) grad[i + 1] -= f;
                        }
                        if (y + 1 < ny) {
                            const long double f = floor_lam * (xi - static_cast<long double>(sol[static_cast<Eigen::Index>(i + nx)]));
                            if (i) grad[i] += f;
                            if (i + nx) grad[i + nx] -= f;
                        }
                        if (z + 1 < nz) {
                            const long double f = floor_lam * (xi - static_cast<long double>(sol[static_cast<Eigen::Index>(i + plane)]));
                            if (i) grad[i] += f;
                            if (i + plane) grad[i + plane] -= f;
                        }
                    }
        }

        const double scale = 0.5 / step;
        std::vector<long double> dvals;
        for (const auto& t : traces) {
            const size_t n = t.size();
            check(n >= 2, "short trace");
            dvals.resize(n);
            double last = 0, turns = 0;
            long double min_d = 1e300L, max_d = -1e300L;
            for (size_t j = 0; j < n; ++j) {
                const Vec p = t[j];
                long double s = 0.0L;
                if (!is_zero) {
                    const auto st = stencil_of(p);
                    for (auto [i, c] : st) s += static_cast<long double>(c) * static_cast<long double>(sol[static_cast<Eigen::Index>(i)]);
                }
                const auto c = center(axis, p[2]);
                const double dx = p[0] - c[0], dy = p[1] - c[1];
                check(std::hypot(dx, dy) > 0, "axis vertex");
                const double ang = std::atan2(dy, dx) / tau;
                if (j) {
                    const double delta = std::remainder(ang - last, 1.0);
                    check(std::abs(delta) <= 0.25, "angular gap");
                    turns += delta;
                }
                last = ang;
                dvals[j] = s - static_cast<long double>(step * h * turns);
                min_d = std::min(min_d, dvals[j]);
                max_d = std::max(max_d, dvals[j]);
            }
            auto vmass = [&](size_t j) -> long double {
                const double m = ((j ? distance_mm(t[j], t[j - 1]) : 0.0)
                                + (j + 1 < n ? distance_mm(t[j], t[j + 1]) : 0.0)) / 2.0;
                return static_cast<long double>(m / (step * step));
            };
            long double cval = 0.0L;
            if (huber_delta > 0) {
                long double lo = min_d - huber_delta, hi = max_d + huber_delta;
                for (int it = 0; it < 56; ++it) {
                    const long double mid = 0.5L * (lo + hi);
                    long double score = 0.0L;
                    for (size_t j = 0; j < n; ++j) {
                        const long double r = dvals[j] - mid;
                        const long double psi = std::max(-static_cast<long double>(huber_delta),
                                                         std::min(static_cast<long double>(huber_delta), r));
                        score += vmass(j) * psi;
                    }
                    if (score > 0.0L) lo = mid; else hi = mid;
                }
                cval = 0.5L * (lo + hi);
            } else {
                long double num = 0.0L, den = 0.0L;
                for (size_t j = 0; j < n; ++j) {
                    const long double w = vmass(j);
                    num += w * dvals[j];
                    den += w;
                }
                cval = num / den;
            }

            std::vector<Term> prev;
            for (size_t j = 0; j < n; ++j) {
                const auto st = stencil_of(t[j]);
                const long double eps = dvals[j] - cval;
                const long double psi = huber_delta > 0
                    ? std::max(-static_cast<long double>(huber_delta), std::min(static_cast<long double>(huber_delta), eps))
                    : eps;
                const long double coeff = vmass(j) * psi;
                for (auto [i, w] : st) if (i) grad[i] += coeff * static_cast<long double>(w);
                if (j) {
                    const double dist = distance_mm(t[j], t[j - 1]);
                    const long double e_w = static_cast<long double>(scale * scale / dist);
                    const long double delta_r = dvals[j] - dvals[j - 1];
                    const long double r_half = 0.5L * delta_r;
                    const long double psi_e = huber_delta > 0
                        ? std::max(-static_cast<long double>(huber_delta), std::min(static_cast<long double>(huber_delta), r_half))
                        : r_half;
                    const long double ec = 2.0L * e_w * psi_e;
                    for (auto [i, w] : st) if (i) grad[i] += ec * static_cast<long double>(w);
                    for (auto [i, w] : prev) if (i) grad[i] -= ec * static_cast<long double>(w);
                }
                prev = st;
            }
        }
        long double norm = 0.0L;
        for (size_t i = 1; i < nodes; ++i) norm += grad[i] * grad[i];
        return std::sqrt(norm);
    };

    const long double nx_norm = gradient_norm(false);
    const long double n0_norm = gradient_norm(true);
    const long double scale = std::max(1.0L, n0_norm);
    return static_cast<double>(nx_norm / scale);
}

struct ZSpan {
    uint16_t z0, z1;
};

// Merged Vertex-Edge Schur operator M_W built directly from traces (zero duplicate edge stencils).
struct FastOperator {
    ShapeZYX shape{};
    size_t nodes = 0, ntraces = 0, nverts = 0;
    double lambda = 0, floor_lam = 0;

    std::vector<size_t> v_ptr{0}, trace_vptr{0};
    std::vector<uint32_t> v_idx, v_trace;
    std::vector<double> v_val, v_mass, v_target, e_w, trace_mass;
    std::vector<double> v_mass_base, e_w_base;
    std::vector<ZSpan> trace_z;

    FastOperator(const PhysicalGrid& g, const Trace& axis, const std::vector<Trace>& traces,
                 int h, double step, double lam, bool trilinear = false)
        : shape(g.shape), nodes(g.shape[0] * g.shape[1] * g.shape[2]), ntraces(traces.size()),
          lambda(lam), floor_lam(floor_scale * lam), trace_mass(traces.size(), 0.0), trace_z(traces.size()) {
        check((h == 1 || h == -1) && step > 0 && std::isfinite(step), "invalid scale");
        check(nodes > 0 && nodes < UINT32_MAX, "grid size overflow");
        const size_t plane = shape[1] * shape[2];
        const double scale = 0.5 / step;  // exact match to model.cpp:76

        size_t total_v = 0;
        for (const auto& t : traces) total_v += t.size();
        v_ptr.reserve(total_v + 1);
        v_idx.reserve(total_v * 18);
        v_val.reserve(total_v * 18);
        v_mass.reserve(total_v);
        v_target.reserve(total_v);
        e_w.reserve(total_v);
        v_trace.reserve(total_v);
        trace_vptr.reserve(ntraces + 1);

        for (size_t tr_id = 0; tr_id < ntraces; ++tr_id) {
            const auto& trace = traces[tr_id];
            check(trace.size() >= 2, "short trace");
            double last = 0, turns = 0;
            uint16_t tz0 = UINT16_MAX, tz1 = 0;
            for (size_t i = 0; i < trace.size(); ++i) {
                const auto p = trace[i];
                auto stencil = trilinear ? basis_tri(g, p) : basis(g, p);
                const auto c = center(axis, p[2]);
                const double x = p[0] - c[0], y = p[1] - c[1];
                check(std::hypot(x, y) > 0, "axis vertex");
                const double ang = std::atan2(y, x) / tau;
                if (i) {
                    const auto prev = trace[i - 1];
                    for (auto knot : axis)
                        check((knot[2] - p[2]) * (knot[2] - prev[2]) >= 0, "split at axis knot");
                    const double delta = std::remainder(ang - last, 1.0);
                    check(std::abs(delta) <= 0.25, "angular gap");
                    turns += delta;
                }
                last = ang;
                const double mass = ((i ? distance_mm(p, trace[i - 1]) : 0.0) +
                                     (i + 1 < trace.size() ? distance_mm(p, trace[i + 1]) : 0.0)) / 2.0;
                const double rw = mass / (step * step);
                const double rt = step * h * turns;
                check(rw > 0 && std::isfinite(rw), "invalid vertex mass");

                for (auto [col, wt] : stencil) {
                    if (wt == 0.0) continue;
                    v_idx.push_back(static_cast<uint32_t>(col));
                    v_val.push_back(wt);
                    const uint16_t zz = static_cast<uint16_t>(col / plane);
                    tz0 = std::min(tz0, zz);
                    tz1 = std::max(tz1, zz);
                }
                v_ptr.push_back(v_idx.size());
                v_mass.push_back(rw);
                v_target.push_back(rt);
                v_trace.push_back(static_cast<uint32_t>(tr_id));
                trace_mass[tr_id] += rw;
                if (i) {
                    const double ew = (scale * scale) / distance_mm(p, trace[i - 1]);
                    check(std::isfinite(ew), "degenerate edge");
                    e_w.push_back(ew);
                } else {
                    e_w.push_back(0.0);
                }
            }
            if (tz0 > tz1) tz0 = tz1 = 0;
            trace_z[tr_id] = {tz0, tz1};
            trace_vptr.push_back(v_mass.size());
        }
        nverts = v_mass.size();
        v_mass_base = v_mass;
        e_w_base = e_w;
    }

    Dense build_rhs() const {
        Dense b = Dense::Zero(static_cast<Eigen::Index>(nodes));
        std::vector<double> ubar(ntraces, 0.0);
        for (size_t v = 0; v < nverts; ++v)
            ubar[v_trace[v]] += v_mass[v] * v_target[v];
        for (size_t g = 0; g < ntraces; ++g)
            if (trace_mass[g] > 0) ubar[g] /= trace_mass[g];

        std::vector<double> f(nverts);
        for (size_t v = 0; v < nverts; ++v)
            f[v] = v_mass[v] * (v_target[v] - ubar[v_trace[v]]);
        for (size_t v = 1; v < nverts; ++v) {
            if (e_w[v] > 0.0) {
                const double flux = e_w[v] * (v_target[v] - v_target[v - 1]);
                f[v] += flux;
                f[v - 1] -= flux;
            }
        }
        for (size_t v = 0; v < nverts; ++v) {
            const double fv = f[v];
            for (size_t k = v_ptr[v]; k < v_ptr[v + 1]; ++k) {
                const uint32_t col = v_idx[k];
                if (col) b[col] += v_val[k] * fv;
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
        for (size_t v = 0; v < nverts; ++v) {
            double s = -v_target[v];
            for (size_t k = v_ptr[v]; k < v_ptr[v + 1]; ++k)
                s += v_val[k] * w[v_idx[k]];
            acc[v_trace[v]] += v_mass[v] * s;
        }
        for (size_t g = 0; g < ntraces; ++g)
            if (trace_mass[g] > 0)
                full[static_cast<Eigen::Index>(nodes + g)] = acc[g] / trace_mass[g];
        return full;
    }

    void matvec(const Dense& x, Dense& y, std::vector<double>& s_buf,
                std::vector<double>& f_buf, std::vector<double>& mu_buf) const {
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

        s_buf.resize(nverts);
        f_buf.resize(nverts);

        #pragma omp parallel for schedule(static)
        for (size_t v = 0; v < nverts; ++v) {
            double s = 0.0;
            for (size_t k = v_ptr[v]; k < v_ptr[v + 1]; ++k)
                s += v_val[k] * xp[v_idx[k]];
            s_buf[v] = s;
        }

        mu_buf.assign(ntraces, 0.0);
        for (size_t v = 0; v < nverts; ++v)
            mu_buf[v_trace[v]] += v_mass[v] * s_buf[v];
        for (size_t g = 0; g < ntraces; ++g)
            if (trace_mass[g] > 0) mu_buf[g] /= trace_mass[g];

        #pragma omp parallel for schedule(static)
        for (size_t v = 0; v < nverts; ++v)
            f_buf[v] = v_mass[v] * (s_buf[v] - mu_buf[v_trace[v]]);

        for (size_t v = 1; v < nverts; ++v) {
            if (e_w[v] > 0.0) {
                const double flux = e_w[v] * (s_buf[v] - s_buf[v - 1]);
                f_buf[v] += flux;
                f_buf[v - 1] -= flux;
            }
        }

        for (size_t v = 0; v < nverts; ++v) {
            const double fv = f_buf[v];
            for (size_t k = v_ptr[v]; k < v_ptr[v + 1]; ++k) {
                const uint32_t col = v_idx[k];
                if (col) yp[col] += v_val[k] * fv;
            }
        }
        yp[0] = 0.0;
    }

    Dense full_diagonal() const {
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

        std::vector<std::pair<uint32_t, double>> acc;
        std::vector<std::pair<uint32_t, double>> edge_tmp;
        edge_tmp.reserve(40);
        for (size_t g = 0; g < ntraces; ++g) {
            const size_t v0 = trace_vptr[g], v1 = trace_vptr[g + 1];
            acc.clear();
            for (size_t v = v0; v < v1; ++v) {
                const double mw = v_mass[v];
                for (size_t k = v_ptr[v]; k < v_ptr[v + 1]; ++k) {
                    const uint32_t col = v_idx[k];
                    if (col) {
                        d[col] += mw * v_val[k] * v_val[k];
                        acc.emplace_back(col, mw * v_val[k]);
                    }
                }
                if (e_w[v] > 0.0) {
                    edge_tmp.clear();
                    for (size_t k = v_ptr[v - 1]; k < v_ptr[v]; ++k)
                        if (v_idx[k]) edge_tmp.emplace_back(v_idx[k], -v_val[k]);
                    for (size_t k = v_ptr[v]; k < v_ptr[v + 1]; ++k)
                        if (v_idx[k]) edge_tmp.emplace_back(v_idx[k], v_val[k]);
                    std::sort(edge_tmp.begin(), edge_tmp.end(), [](auto a, auto b) { return a.first < b.first; });
                    for (size_t i = 0; i < edge_tmp.size();) {
                        size_t e = i + 1;
                        double s = edge_tmp[i].second;
                        while (e < edge_tmp.size() && edge_tmp[e].first == edge_tmp[i].first) s += edge_tmp[e++].second;
                        d[edge_tmp[i].first] += e_w[v] * s * s;
                        i = e;
                    }
                }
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

struct HuberUpdateStats {
    double weight_change = 0.0;
    double qmin_v = 1.0, qmin_e = 1.0, mean_qv = 1.0;
    double frac_v_down = 0.0, frac_v_strong = 0.0, frac_e_down = 0.0;
    size_t v_down = 0, v_strong = 0, e_down = 0, e_total = 0, v_total = 0;
};

HuberUpdateStats update_huber_weights(FastOperator& op, const Dense& x, double delta,
                                      std::vector<double>& qv, std::vector<double>& qe,
                                      std::vector<double>& dv, std::vector<double>& qv_new,
                                      std::vector<double>& qe_new) {
    check(delta > 0.0 && std::isfinite(delta), "invalid huber delta");
    const size_t nverts = op.nverts;
    if (dv.size() != nverts) dv.assign(nverts, 0.0);
    if (qv.size() != nverts) qv.assign(nverts, 1.0);
    if (qe.size() != nverts) qe.assign(nverts, 1.0);
    qv_new.resize(nverts);
    qe_new.resize(nverts);

    #pragma omp parallel for schedule(static)
    for (size_t v = 0; v < nverts; ++v) {
        double s = 0.0;
        for (size_t k = op.v_ptr[v]; k < op.v_ptr[v + 1]; ++k)
            s += op.v_val[k] * x[op.v_idx[k]];
        dv[v] = s - op.v_target[v];
    }

    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t g = 0; g < op.ntraces; ++g) {
        const size_t v0 = op.trace_vptr[g], v1 = op.trace_vptr[g + 1];
        double min_d = 1e300, max_d = -1e300;
        for (size_t v = v0; v < v1; ++v) {
            min_d = std::min(min_d, dv[v]);
            max_d = std::max(max_d, dv[v]);
        }
        double lo = min_d - delta, hi = max_d + delta;
        for (int it = 0; it < 56; ++it) {
            const double mid = 0.5 * (lo + hi);
            double score = 0.0;
            for (size_t v = v0; v < v1; ++v) {
                const double r = dv[v] - mid;
                score += op.v_mass_base[v] * std::max(-delta, std::min(delta, r));
            }
            if (score > 0.0) lo = mid; else hi = mid;
        }
        const double c = 0.5 * (lo + hi);
        for (size_t v = v0; v < v1; ++v)
            qv_new[v] = delta / std::max(std::abs(dv[v] - c), delta);
    }

    double max_change = 0.0, qmin_v = 1.0, qmin_e = 1.0, sum_qv = 0.0;
    size_t v_down = 0, v_strong = 0, e_down = 0, e_total = 0;
    #pragma omp parallel for schedule(static) \
        reduction(max:max_change) reduction(min:qmin_v, qmin_e) \
        reduction(+:v_down, v_strong, e_down, e_total, sum_qv)
    for (size_t v = 0; v < nverts; ++v) {
        const double q = qv_new[v];
        max_change = std::max(max_change, std::abs(q - qv[v]));
        if (q < 1.0) ++v_down;
        if (q < 0.5) ++v_strong;
        qmin_v = std::min(qmin_v, q);
        sum_qv += q;
        double q_e = 1.0;
        if (op.e_w_base[v] > 0.0) {
            const double delta_r = dv[v] - dv[v - 1];
            const double r_half = 0.5 * delta_r;
            q_e = delta / std::max(std::abs(r_half), delta);
            max_change = std::max(max_change, std::abs(q_e - qe[v]));
            if (q_e < 1.0) ++e_down;
            qmin_e = std::min(qmin_e, q_e);
            ++e_total;
        }
        qe_new[v] = q_e;
        op.v_mass[v] = op.v_mass_base[v] * q;
        op.e_w[v] = op.e_w_base[v] * q_e;
        qv[v] = q;
        qe[v] = q_e;
    }

    #pragma omp parallel for schedule(static)
    for (size_t g = 0; g < op.ntraces; ++g) {
        double sum = 0.0;
        for (size_t v = op.trace_vptr[g]; v < op.trace_vptr[g + 1]; ++v) sum += op.v_mass[v];
        op.trace_mass[g] = sum;
    }

    HuberUpdateStats st{};
    st.weight_change = max_change;
    st.qmin_v = qmin_v;
    st.qmin_e = qmin_e;
    st.mean_qv = nverts ? sum_qv / double(nverts) : 1.0;
    st.v_down = v_down;
    st.v_strong = v_strong;
    st.e_down = e_down;
    st.e_total = e_total;
    st.v_total = nverts;
    st.frac_v_down = nverts ? double(v_down) / double(nverts) : 0.0;
    st.frac_v_strong = nverts ? double(v_strong) / double(nverts) : 0.0;
    st.frac_e_down = e_total ? double(e_down) / double(e_total) : 0.0;
    return st;
}

void diff_sorted_terms(const std::vector<std::pair<int, double>>& cur,
                       const std::vector<std::pair<int, double>>& prev,
                       std::vector<std::pair<int, double>>& out) {
    out.clear();
    size_t i = 0, j = 0;
    while (i < cur.size() && j < prev.size()) {
        if (cur[i].first < prev[j].first) {
            out.push_back(cur[i++]);
        } else if (prev[j].first < cur[i].first) {
            out.emplace_back(prev[j].first, -prev[j].second);
            ++j;
        } else {
            const double s = cur[i].second - prev[j].second;
            if (s != 0.0) out.emplace_back(cur[i].first, s);
            ++i; ++j;
        }
    }
    while (i < cur.size()) out.push_back(cur[i++]);
    while (j < prev.size()) { out.emplace_back(prev[j].first, -prev[j].second); ++j; }
}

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

    CoarseSolver(const FastOperator& op, size_t factor_xy, size_t factor_z) : fine_shape(op.shape) {
        const size_t nz = fine_shape[0], ny = fine_shape[1], nx = fine_shape[2];
        const auto az = build_axis(nz, factor_z);
        const auto ay = build_axis(ny, factor_xy);
        const auto ax = build_axis(nx, factor_xy);
        coarse_shape = {az.size(), ay.size(), ax.size()};
        n_coarse = coarse_shape[0] * coarse_shape[1] * coarse_shape[2];
        check(n_coarse >= 2, "degenerate coarse grid");
        n_free = n_coarse - 1;
        iz = build_interp(nz, az);
        iy = build_interp(ny, ay);
        ix = build_interp(nx, ax);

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
        auto restrict_row = [&](const uint32_t* idx, const double* val, size_t len,
                                std::vector<std::pair<int, double>>& cterms) {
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

        for (size_t g = 0; g < op.ntraces; ++g)
            trips.emplace_back(static_cast<int>(n_free + g), static_cast<int>(n_free + g),
                               op.trace_mass[g] > 0.0 ? op.trace_mass[g] : 1.0);

        std::vector<std::pair<int, double>> cur_c, prev_c, diff_c;
        cur_c.reserve(64); prev_c.reserve(64); diff_c.reserve(64);
        for (size_t v = 0; v < op.nverts; ++v) {
            const size_t a = op.v_ptr[v], b = op.v_ptr[v + 1];
            restrict_row(op.v_idx.data() + a, op.v_val.data() + a, b - a, cur_c);
            if (!cur_c.empty()) {
                const int aux = static_cast<int>(n_free + op.v_trace[v]);
                const double mw = op.v_mass[v];
                for (size_t i = 0; i < cur_c.size(); ++i) {
                    trips.emplace_back(aux, cur_c[i].first, -mw * cur_c[i].second);
                    for (size_t j = 0; j <= i; ++j)
                        trips.emplace_back(cur_c[i].first, cur_c[j].first, mw * cur_c[i].second * cur_c[j].second);
                }
            }
            if (op.e_w[v] > 0.0) {
                diff_sorted_terms(cur_c, prev_c, diff_c);
                const double ew = op.e_w[v];
                for (size_t i = 0; i < diff_c.size(); ++i)
                    for (size_t j = 0; j <= i; ++j)
                        trips.emplace_back(diff_c[i].first, diff_c[j].first, ew * diff_c[i].second * diff_c[j].second);
            }
            prev_c.swap(cur_c);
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
        std::vector<Dense> r_planes(nz, Dense::Zero(static_cast<Eigen::Index>(n_free)));
        #pragma omp parallel for schedule(static)
        for (size_t z = 0; z < nz; ++z) {
            auto& loc = r_planes[z];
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
                                if (c) loc[static_cast<Eigen::Index>(c - 1)] += vzy * wxs[dx];
                            }
                        }
                    }
                }
            }
        }
        Dense rc = Dense::Zero(static_cast<Eigen::Index>(n_total));
        for (size_t z = 0; z < nz; ++z) rc.head(static_cast<Eigen::Index>(n_free)) += r_planes[z];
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

// Exact Galerkin CHOLMOD solver restricted to undilated raw_seen B-spline support within Z-slab [z0, z1).
struct SeenSlabSolver {
    size_t z0 = 0, z1 = 0;
    size_t n_free = 0, n_total = 0;
    std::vector<uint32_t> free_to_glob;
    std::unique_ptr<Cholmod> llt;

    SeenSlabSolver(const FastOperator& op, const std::vector<uint8_t>& raw_seen,
                   size_t sz0, size_t sz1, std::vector<uint8_t>& covered)
        : z0(sz0), z1(sz1) {
        const size_t nz = op.shape[0], ny = op.shape[1], nx = op.shape[2];
        const size_t plane = ny * nx;
        const size_t slab_planes = z1 - z0;
        std::vector<int> slab_loc(slab_planes * plane, -1);

        for (size_t z = z0; z < z1; ++z) {
            for (size_t y = 0; y < ny; ++y) {
                for (size_t x = 0; x < nx; ++x) {
                    const size_t g = z * plane + y * nx + x;
                    if (g && raw_seen[g]) {
                        slab_loc[(z - z0) * plane + y * nx + x] = static_cast<int>(free_to_glob.size());
                        free_to_glob.push_back(static_cast<uint32_t>(g));
                        covered[g] = 1;
                    }
                }
            }
        }
        n_free = free_to_glob.size();
        if (n_free == 0) return;

        auto loc_of = [&](size_t z, size_t y, size_t x) -> int {
            if (z < z0 || z >= z1 || y >= ny || x >= nx) return -1;
            return slab_loc[(z - z0) * plane + y * nx + x];
        };
        auto loc_flat = [&](size_t g) -> int {
            const size_t z = g / plane;
            if (z < z0 || z >= z1) return -1;
            return slab_loc[(z - z0) * plane + (g % plane)];
        };

        std::vector<int> trace_aux(op.ntraces, -1);
        int next_aux = static_cast<int>(n_free);
        for (size_t g = 0; g < op.ntraces; ++g) {
            if (op.trace_z[g].z1 < z0 || op.trace_z[g].z0 >= z1) continue;
            bool any = false;
            for (size_t v = op.trace_vptr[g]; v < op.trace_vptr[g + 1] && !any; ++v)
                for (size_t k = op.v_ptr[v]; k < op.v_ptr[v + 1]; ++k)
                    if (loc_flat(op.v_idx[k]) >= 0) { any = true; break; }
            if (any) trace_aux[g] = next_aux++;
        }
        n_total = static_cast<size_t>(next_aux);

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
        auto add_small = [&](const std::pair<int, double>* terms, size_t len, double w) {
            for (size_t i = 0; i < len; ++i)
                for (size_t j = 0; j <= i; ++j) {
                    const int r = std::max(terms[i].first, terms[j].first);
                    const int c = std::min(terms[i].first, terms[j].first);
                    trips.emplace_back(r, c, w * terms[i].second * terms[j].second);
                }
            if (trips.size() >= flush_limit) flush_trips();
        };

        std::pair<int, double> st[3];
        if (nx >= 3) {
            for (size_t z = z0; z < z1; ++z)
                for (size_t y = 0; y < ny; ++y)
                    for (size_t x = 1; x + 1 < nx; ++x) {
                        size_t m = 0;
                        const double cs[3] = {1.0, -2.0, 1.0};
                        for (int d = -1; d <= 1; ++d) {
                            const int l = loc_of(z, y, size_t(int(x) + d));
                            if (l >= 0) st[m++] = {l, cs[d + 1]};
                        }
                        if (m) add_small(st, m, op.lambda);
                    }
        }
        if (ny >= 3) {
            for (size_t z = z0; z < z1; ++z)
                for (size_t y = 1; y + 1 < ny; ++y)
                    for (size_t x = 0; x < nx; ++x) {
                        size_t m = 0;
                        const double cs[3] = {1.0, -2.0, 1.0};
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
                for (size_t y = 0; y < ny; ++y)
                    for (size_t x = 0; x < nx; ++x) {
                        size_t m = 0;
                        const double cs[3] = {1.0, -2.0, 1.0};
                        for (int d = -1; d <= 1; ++d) {
                            const int l = loc_of(size_t(int(z) + d), y, x);
                            if (l >= 0) st[m++] = {l, cs[d + 1]};
                        }
                        if (m) add_small(st, m, op.lambda);
                    }
        }
        for (size_t z = z0; z < z1; ++z)
            for (size_t y = 0; y < ny; ++y)
                for (size_t x = 0; x < nx; ++x) {
                    const int l0 = loc_of(z, y, x);
                    if (x + 1 < nx) {
                        size_t m = 0;
                        const int l1 = loc_of(z, y, x + 1);
                        if (l0 >= 0) st[m++] = {l0, 1.0};
                        if (l1 >= 0) st[m++] = {l1, -1.0};
                        if (m) add_small(st, m, op.floor_lam);
                    }
                    if (y + 1 < ny) {
                        size_t m = 0;
                        const int l1 = loc_of(z, y + 1, x);
                        if (l0 >= 0) st[m++] = {l0, 1.0};
                        if (l1 >= 0) st[m++] = {l1, -1.0};
                        if (m) add_small(st, m, op.floor_lam);
                    }
                }
        if (nz >= 2) {
            const size_t ez0 = z0 > 0 ? z0 - 1 : 0;
            const size_t ez1 = std::min<size_t>(nz - 2, z1 - 1);
            for (size_t z = ez0; z <= ez1; ++z)
                for (size_t y = 0; y < ny; ++y)
                    for (size_t x = 0; x < nx; ++x) {
                        size_t m = 0;
                        const int l0 = loc_of(z, y, x), l1 = loc_of(z + 1, y, x);
                        if (l0 >= 0) st[m++] = {l0, 1.0};
                        if (l1 >= 0) st[m++] = {l1, -1.0};
                        if (m) add_small(st, m, op.floor_lam);
                    }
        }

        for (size_t g = 0; g < op.ntraces; ++g)
            if (trace_aux[g] >= 0)
                trips.emplace_back(trace_aux[g], trace_aux[g], op.trace_mass[g]);

        std::vector<std::pair<int, double>> cur_l, prev_l, diff_l;
        cur_l.reserve(24); prev_l.reserve(24); diff_l.reserve(40);
        for (size_t g = 0; g < op.ntraces; ++g) {
            if (trace_aux[g] < 0) continue;
            const int aux = trace_aux[g];
            prev_l.clear();
            for (size_t v = op.trace_vptr[g]; v < op.trace_vptr[g + 1]; ++v) {
                cur_l.clear();
                for (size_t k = op.v_ptr[v]; k < op.v_ptr[v + 1]; ++k) {
                    const int l = loc_flat(op.v_idx[k]);
                    if (l >= 0) cur_l.emplace_back(l, op.v_val[k]);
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
        slab_loc.clear();
        slab_loc.shrink_to_fit();
        A.makeCompressed();

        llt = std::make_unique<Cholmod>();
        llt->compute(A);
        check(llt->info() == Eigen::Success, "seen Z-slab cholmod factor failed");
        A.resize(0, 0);
        A.data().squeeze();
        malloc_trim(0);
    }

    Dense solve_local(const Dense& r) const {
        if (n_free == 0) return Dense();
        Dense rs = Dense::Zero(static_cast<Eigen::Index>(n_total));
        for (size_t i = 0; i < n_free; ++i)
            rs[static_cast<Eigen::Index>(i)] = r[static_cast<Eigen::Index>(free_to_glob[i])];
        Dense us = llt->solve(rs);
        check(llt->info() == Eigen::Success && us.allFinite(), "seen Z-slab cholmod solve failed");
        return us;
    }
};

struct SlabSolveResult {
    Dense full_sol;
    double rel_pcg = 0;
    double rel_ind = 0;
    size_t iters = 0;
    size_t outer_iterations = 0;
    double last_weight_change = 0.0;
    size_t z_slabs = 0;
    size_t ribbon_nodes_sum = 0;
    double setup_sec = 0;
    double pcg_sec = 0;
    double verify_sec = 0;
};

SlabSolveResult solve_zslab_ribbon_pcg(const PhysicalGrid& g, const Trace& axis,
                                       const std::vector<Trace>& traces, int h, double step,
                                       size_t factor_xy, size_t factor_z, size_t slab_z_width,
                                       double rtol, size_t maxiter, bool verbose,
                                       bool trilinear = false, double huber_delta = 0.0) {
    const auto t0 = std::chrono::steady_clock::now();
    auto op_ptr = std::make_unique<FastOperator>(g, axis, traces, h, step, reg_lambda, trilinear);
    malloc_trim(0);
    FastOperator& op = *op_ptr;

    CoarseSolver coarse(op, factor_xy, factor_z);

    std::vector<uint8_t> raw_seen(op.nodes, 0), covered(op.nodes, 0);
    covered[0] = 1;
    for (uint32_t idx : op.v_idx) raw_seen[idx] = 1;

    const size_t nz = g.shape[0];
    std::vector<std::pair<size_t, size_t>> z_windows;
    if (nz <= slab_z_width) {
        z_windows.emplace_back(0, nz);
    } else {
        const size_t overlap_z = std::min<size_t>(2, slab_z_width - 1);
        const size_t step_z = slab_z_width - overlap_z;
        for (size_t z0 = 0; z0 < nz; z0 += step_z) {
            const size_t z1 = std::min(nz, z0 + slab_z_width);
            z_windows.emplace_back(z0, z1);
            if (z1 == nz) break;
        }
    }

    std::vector<std::unique_ptr<SeenSlabSolver>> slabs;
    slabs.reserve(z_windows.size());
    size_t ribbon_sum = 0;
    for (auto [z0, z1] : z_windows) {
        slabs.push_back(std::make_unique<SeenSlabSolver>(op, raw_seen, z0, z1, covered));
        ribbon_sum += slabs.back()->n_free;
        if (verbose)
            std::cerr << "built z_slab=[" << z0 << "," << z1 << ") ribbon_nodes=" << slabs.back()->n_free
                      << " live_rss_mb=" << live_rss_mb() << " peak_rss_mb=" << peak_rss_mb() << std::endl;
    }
    raw_seen.clear();
    raw_seen.shrink_to_fit();

    std::vector<float> inv_diag32(op.nodes, 0.0f);
    {
        Dense diag64 = op.full_diagonal();
        for (size_t i = 1; i < op.nodes; ++i)
            inv_diag32[i] = static_cast<float>(1.0 / diag64[static_cast<Eigen::Index>(i)]);
    }
    malloc_trim(0);

    std::vector<Dense> slab_sols(slabs.size());
    auto apply_precond = [&](const Dense& r, Dense& z_out) {
        z_out.setZero(static_cast<Eigen::Index>(op.nodes));
        coarse.apply_add(r, z_out);
        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t s = 0; s < slabs.size(); ++s)
            slab_sols[s] = slabs[s]->solve_local(r);
        for (size_t s = 0; s < slabs.size(); ++s) {
            const auto& fg = slabs[s]->free_to_glob;
            const auto& us = slab_sols[s];
            for (size_t i = 0; i < fg.size(); ++i)
                z_out[fg[i]] += us[static_cast<Eigen::Index>(i)];
        }
        #pragma omp parallel for schedule(static)
        for (size_t i = 1; i < op.nodes; ++i) {
            if (!covered[i])
                z_out[static_cast<Eigen::Index>(i)] += r[static_cast<Eigen::Index>(i)] * static_cast<double>(inv_diag32[i]);
        }
        z_out[0] = 0.0;
    };

    const auto t_setup = std::chrono::steady_clock::now();
    const double setup_sec = std::chrono::duration<double>(t_setup - t0).count();

    Dense x = Dense::Zero(static_cast<Eigen::Index>(op.nodes));
    Dense r(static_cast<Eigen::Index>(op.nodes)), p(static_cast<Eigen::Index>(op.nodes)),
          ap(static_cast<Eigen::Index>(op.nodes)), b;
    std::vector<double> s_buf, f_buf, mu_buf;
    std::vector<double> qv, qe, dv, qv_new, qe_new;
    size_t total_iters = 0;
    size_t outer_done = 0;
    double last_weight_change = 0.0;
    double rel_true = 0.0;
    const bool use_huber = huber_delta > 0.0;
    const size_t max_outer = use_huber ? 20 : 1;
    const double huber_stop = 1e-9;  // factor fixed-point tolerance before final KKT audit

    for (size_t outer = 0; outer < max_outer; ++outer) {
        outer_done = outer + 1;
        b = op.build_rhs();
        const double b_scale = std::max(1.0, b.norm());
        op.matvec(x, ap, s_buf, f_buf, mu_buf);
        r = b - ap;
        r[0] = 0.0;
        double rel = r.norm() / b_scale;
        double target_rtol = rtol;
        if (use_huber) {
            if (outer == 0 && op.nodes > 2000000) target_rtol = 1e-7;
            else if (outer > 0 && last_weight_change > 0.0)
                target_rtol = std::max(rtol, 0.005 * last_weight_change);
        }
        if (verbose)
            std::cerr << "outer=" << outer << " initial_rel=" << rel << " target_rtol=" << target_rtol
                      << " live_rss_mb=" << live_rss_mb() << std::endl;
        size_t it = 0;
        if (rel > target_rtol) {
            apply_precond(r, ap);
            p = ap;
            double rz = r.dot(ap);
            for (; it < maxiter && rel > target_rtol; ++it) {
                op.matvec(p, ap, s_buf, f_buf, mu_buf);
                const double pap = p.dot(ap);
                check(std::isfinite(pap) && pap > 0.0, "nonpositive PCG curvature");
                const double alpha = rz / pap;
                x.noalias() += alpha * p;
                x[0] = 0.0;
                r.noalias() -= alpha * ap;
                r[0] = 0.0;
                rel = r.norm() / b_scale;
                if (verbose && ((it + 1) % 25 == 0 || rel <= target_rtol))
                    std::cerr << "outer=" << outer << " pcg iter=" << (it + 1) << " rel=" << rel
                              << " live_rss_mb=" << live_rss_mb() << " peak_rss_mb=" << peak_rss_mb() << std::endl;
                if (rel <= target_rtol) { ++it; break; }
                apply_precond(r, ap);
                const double rz_new = r.dot(ap);
                check(std::isfinite(rz_new) && rz_new > 0.0, "nonpositive preconditioned dot");
                p = ap + (rz_new / rz) * p;
                p[0] = 0.0;
                rz = rz_new;
            }
            total_iters += it;
        }
        op.matvec(x, ap, s_buf, f_buf, mu_buf);
        r = b - ap;
        r[0] = 0.0;
        rel_true = r.norm() / b_scale;
        if (verbose)
            std::cerr << "outer=" << outer << " inner_iters=" << it << " rel_true=" << rel_true << std::endl;
        if (!use_huber) break;
        const HuberUpdateStats hs = update_huber_weights(op, x, huber_delta, qv, qe, dv, qv_new, qe_new);
        last_weight_change = hs.weight_change;
        if (verbose)
            std::cout << "huber outer=" << outer << " weight_change=" << hs.weight_change
                      << " frac_v_down=" << hs.frac_v_down << " frac_v_strong=" << hs.frac_v_strong
                      << " frac_e_down=" << hs.frac_e_down << " qmin_v=" << hs.qmin_v
                      << " qmin_e=" << hs.qmin_e << " mean_qv=" << hs.mean_qv << std::endl;
        if (outer > 0 && hs.weight_change <= huber_stop && rel_true <= rtol) break;
    }

    check(rel_true <= 1e-10, "PCG did not reach 1e-10 true residual");

    const auto t_pcg = std::chrono::steady_clock::now();
    const double pcg_sec = std::chrono::duration<double>(t_pcg - t_setup).count();

    slabs.clear();
    slabs.shrink_to_fit();
    slab_sols.clear();
    slab_sols.shrink_to_fit();
    coarse.llt.reset();
    p.resize(0); ap.resize(0); r.resize(0); b.resize(0);
    inv_diag32.clear();
    inv_diag32.shrink_to_fit();
    s_buf.clear(); s_buf.shrink_to_fit();
    f_buf.clear(); f_buf.shrink_to_fit();
    mu_buf.clear(); mu_buf.shrink_to_fit();
    qv.clear(); qv.shrink_to_fit(); qe.clear(); qe.shrink_to_fit();
    dv.clear(); dv.shrink_to_fit(); qv_new.clear(); qv_new.shrink_to_fit(); qe_new.clear(); qe_new.shrink_to_fit();
    Dense full = op.recover_full_solution(x);
    x.resize(0);
    op_ptr.reset();
    malloc_trim(0);

    const double rel_ind = independent_stationary(g, axis, traces, h, step, reg_lambda, trilinear, huber_delta, full);
    const double verify_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pcg).count();
    if (verbose) std::cout << "verify rel_ind=" << rel_ind << " outer_done=" << outer_done << " last_weight_change=" << last_weight_change << " total_iters=" << total_iters << std::endl;
    check(rel_ind <= 1e-10, "independent long-double stationary residual exceeded 1e-10");

    return {std::move(full), rel_true, rel_ind, total_iters, outer_done, last_weight_change,
            z_windows.size(), ribbon_sum, setup_sec, pcg_sec, verify_sec};
}

void run_controls() {
    const PhysicalGrid g{{7, 25, 25}, {-12 * spacing_um, -12 * spacing_um, 0},
                         {spacing_um, spacing_um, spacing_um}};
    for (bool tri : {false, true}) {
        for (Vec p : {Vec{-200, 150, 30}, Vec{180.5, -140.2, 95.1}, Vec{0, 0, 69.12}}) {
            const auto terms = tri ? basis_tri(g, p) : basis(g, p);
            double sum = 0;
            Vec pos{};
            for (auto [i, w] : terms) {
                sum += w;
                const size_t nx = g.shape[2], ny = g.shape[1];
                const size_t ix = i % nx, iy = (i / nx) % ny, iz = i / (nx * ny);
                pos[0] += w * (g.origin[0] + g.spacing[0] * ix);
                pos[1] += w * (g.origin[1] + g.spacing[1] * iy);
                pos[2] += w * (g.origin[2] + g.spacing[2] * iz);
            }
            check(std::abs(sum - 1.0) < 1e-12 && distance_mm(p, pos) < 1e-12, "34.56 affine");
        }
    }
    std::cout << "affine_checks basis=bspline,trilinear PASS\n";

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

    // Exact Schur diagonal + Coarse/Slab Galerkin checks for both observation bases.
    for (bool tri : {false, true}) {
        FastOperator op(g, ax, tpos, 1, 1.0, reg_lambda, tri);
        op.floor_lam = reg_lambda;
        const Dense diag = op.full_diagonal();
        std::vector<double> sb, fb, mb;
        Dense ei = Dense::Zero(static_cast<Eigen::Index>(op.nodes)), mei(static_cast<Eigen::Index>(op.nodes));
        for (size_t idx : {size_t(1), size_t(317), size_t(1562), op.nodes - 1}) {
            ei.setZero();
            ei[static_cast<Eigen::Index>(idx)] = 1.0;
            op.matvec(ei, mei, sb, fb, mb);
            check(std::abs(mei[static_cast<Eigen::Index>(idx)] - diag[static_cast<Eigen::Index>(idx)]) < 1e-13, "Schur diagonal mismatch");
        }
        Dense probe = Dense::Zero(static_cast<Eigen::Index>(op.nodes));
        for (size_t i = 1; i < op.nodes; ++i) probe[static_cast<Eigen::Index>(i)] = std::sin(0.37 * double(i));
        CoarseSolver cs(op, 4, 2);
        Dense rc = cs.restrict_vec(probe);
        Dense uc = cs.llt->solve(rc);
        Dense puc = Dense::Zero(static_cast<Eigen::Index>(op.nodes));
        cs.prolong_add(uc, puc);
        Dense mpuc(static_cast<Eigen::Index>(op.nodes));
        op.matvec(puc, mpuc, sb, fb, mb);
        Dense lhs_c = cs.restrict_vec(mpuc);
        const double err_coarse = (lhs_c.head(static_cast<Eigen::Index>(cs.n_free)) - rc.head(static_cast<Eigen::Index>(cs.n_free))).norm()
                                  / std::max(1.0, rc.head(static_cast<Eigen::Index>(cs.n_free)).norm());
        check(err_coarse < 1e-10, "coarse Galerkin Schur mismatch");
        std::vector<uint8_t> raw_seen(op.nodes, 0), cov(op.nodes, 0);
        for (uint32_t idx : op.v_idx) raw_seen[idx] = 1;
        SeenSlabSolver ss(op, raw_seen, 1, 5, cov);
        Dense us = ss.solve_local(probe);
        Dense rus = Dense::Zero(static_cast<Eigen::Index>(op.nodes));
        for (size_t i = 0; i < ss.n_free; ++i) rus[ss.free_to_glob[i]] = us[static_cast<Eigen::Index>(i)];
        Dense mrus(static_cast<Eigen::Index>(op.nodes));
        op.matvec(rus, mrus, sb, fb, mb);
        double diff2 = 0, ref2 = 0;
        for (size_t i = 0; i < ss.n_free; ++i) {
            const double a = mrus[ss.free_to_glob[i]], b = probe[ss.free_to_glob[i]];
            diff2 += (a - b) * (a - b);
            ref2 += b * b;
        }
        const double err_slab = std::sqrt(diff2) / std::max(1.0, std::sqrt(ref2));
        check(err_slab < 1e-10, "Z-slab ribbon Galerkin Schur mismatch");
        std::cout << "galerkin_checks basis=" << (tri ? "trilinear" : "bspline")
                  << " err_coarse=" << err_coarse << " err_slab=" << err_slab << "\n";
    }

    // Sign controls for both bases (quadratic objective; no Huber active on clean traces).
    for (bool tri : {false, true}) {
        const auto fpos = solve_zslab_ribbon_pcg(g, ax, tpos, 1, 1.0, 4, 2, 4, 1e-12, 400, false, tri, 0.0);
        const auto fneg = solve_zslab_ribbon_pcg(g, ax, tneg, -1, 1.0, 4, 2, 4, 1e-12, 400, false, tri, 0.0);
        const auto fwrong = solve_zslab_ribbon_pcg(g, ax, tpos, -1, 1.0, 4, 2, 4, 1e-12, 400, false, tri, 0.0);
        const Vec p0{200, 0, 2 * spacing_um}, p1{0, 220, 2 * spacing_um}, p1n{0, -220, 2 * spacing_um};
        const double dpos = eval_field(g, fpos.full_sol, p1, tri) - eval_field(g, fpos.full_sol, p0, tri);
        const double dneg = eval_field(g, fneg.full_sol, p1n, tri) - eval_field(g, fneg.full_sol, p0, tri);
        const double dwrong = eval_field(g, fwrong.full_sol, p1, tri) - eval_field(g, fwrong.full_sol, p0, tri);
        std::cout << "control basis=" << (tri ? "trilinear" : "bspline")
                  << " z_slabs=" << fpos.z_slabs << " iters=" << fpos.iters << "," << fneg.iters << "," << fwrong.iters
                  << " rel_ind=" << fpos.rel_ind << "," << fneg.rel_ind << "," << fwrong.rel_ind
                  << " dpos=" << dpos << " dneg=" << dneg << " dwrong=" << dwrong << "\n";
        check(std::abs(dpos - 0.25) < 0.02 && std::abs(dneg - 0.25) < 0.02 && std::abs(dwrong + 0.25) < 0.02, "sign control");
    }

    // Huber outlier robustness control: half-turn clean spirals + 360-degree full-turn loops (topological conflict).
    std::vector<Trace> mixed = tpos;
    for (int k = 0; k < 4; ++k)
        for (double r : {210.0, 230.0}) {
            Trace loop;
            const double z = (1 + k) * spacing_um;
            for (int j = 0; j <= 32; ++j) {
                const double u = j / 32.0;  // full 360 deg => target turns advances by 1, single-valued W cannot.
                loop.push_back({r * std::cos(tau * u), r * std::sin(tau * u), z});
            }
            mixed.push_back(std::move(loop));
        }
    for (bool tri : {false, true}) {
        const auto l2 = solve_zslab_ribbon_pcg(g, ax, mixed, 1, 1.0, 4, 2, 4, 1e-12, 600, false, tri, 0.0);
        const auto hub = solve_zslab_ribbon_pcg(g, ax, mixed, 1, 1.0, 4, 2, 4, 1e-12, 600, false, tri, huber_delta_default);
        auto clean_range = [&](const Dense& sol) {
            double worst = 0;
            for (const auto& t : tpos) {
                const auto u = angles(ax, t);
                double qlo = INFINITY, qhi = -INFINITY;
                for (size_t j = 0; j < t.size(); ++j) {
                    const double q = eval_field(g, sol, t[j], tri) - u[j];
                    qlo = std::min(qlo, q);
                    qhi = std::max(qhi, q);
                }
                worst = std::max(worst, qhi - qlo);
            }
            return worst;
        };
        const double r_l2 = clean_range(l2.full_sol);
        const double r_hub = clean_range(hub.full_sol);
        std::cout << "huber_control basis=" << (tri ? "trilinear" : "bspline")
                  << " l2_clean_max_range=" << r_l2 << " huber_clean_max_range=" << r_hub
                  << " l2_stationary=" << l2.rel_ind << " huber_stationary=" << hub.rel_ind
                  << " l2_iters=" << l2.iters << " hub_iters=" << hub.iters
                  << " hub_outer=" << hub.outer_iterations << " hub_wchange=" << hub.last_weight_change << "\n";
        check(hub.outer_iterations > 1 && r_hub < r_l2, "Huber outlier control failed");
    }
    std::cout << "controls=PASS\n";
}

void run_percolation_scan(const Trace& axis, int mode) {
    std::vector<int> all_fam;
    std::vector<Source> origins;
    const auto all_rows = train(axis, mode, 1, all_fam, origins);
    const double zmid = 0.5 * (lo + high);
    for (size_t nz : {size_t(3), size_t(9), size_t(17), size_t(25), size_t(33), size_t(65), size_t(129), size_t(285)}) {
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
                  << " giant=" << giant << " (" << double(giant) / tr.size() << ")"
                  << " comps_360=" << c360 << " tr_360=" << tr360
                  << " (" << double(tr360) / tr.size() << ")\n";
    }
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
    check(argc >= 4 && argc <= 6,
          "usage: ring34rob <umbilicus.json> <mode 0|1> <scan|crop|ring33> [bspline|trilinear] [huber|huber0]");
    const int mode = std::stoi(argv[2]);
    const std::string domain = argv[3];
    check((mode == 0 || mode == 1) && (domain == "scan" || domain == "crop" || domain == "ring33"), "args");
    const std::string basis_name = argc >= 5 ? argv[4] : "bspline";
    check(basis_name == "bspline" || basis_name == "trilinear", "basis arg");
    const bool trilinear = (basis_name == "trilinear");
    const std::string huber_name = argc >= 6 ? argv[5] : "huber";
    check(huber_name == "huber" || huber_name == "huber0", "huber arg");
    const double huber_delta = (huber_name == "huber") ? huber_delta_default : 0.0;

    const auto axis = umbilicus(argv[1]);
    if (domain == "scan") {
        std::cout << std::setprecision(16);
        run_percolation_scan(axis, mode);
        return 0;
    }

    const bool is_crop = (domain == "crop");
    const size_t nz = is_crop ? 5 : 33;
    const size_t factor_xy = is_crop ? 4 : 8;
    const size_t factor_z = is_crop ? 1 : 4;
    const size_t slab_z_width = is_crop ? 6 : 7;

    std::cout << std::setprecision(16) << "domain=" << domain << " mode=" << mode
              << " order=2 spacing_um=" << spacing_um << " lambda=" << reg_lambda
              << " basis=" << basis_name << " huber_delta=" << huber_delta
              << " omp_threads=" << omp_get_max_threads() << "\n";

    const double zmid = 0.5 * (lo + high);
    const double dz_span = double(nz - 1) * spacing_um;
    double zlo = zmid - 0.5 * dz_span;
    double zhi = zlo + dz_span;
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

        if (!is_crop) {
            // Select [zlo, zhi] strictly from 80% training H traces (maximizing >= 1-turn training returns).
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
                            double a = 0, b = 0;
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

    const double ox = std::floor(minp[0] / spacing_um) * spacing_um - 2 * spacing_um;
    const double oy = std::floor(minp[1] / spacing_um) * spacing_um - 2 * spacing_um;
    const size_t nx = size_t(std::ceil((maxp[0] - ox) / spacing_um)) + 3;
    const size_t ny = size_t(std::ceil((maxp[1] - oy) / spacing_um)) + 3;
    const PhysicalGrid g{{nz, ny, nx}, {ox, oy, zlo}, {spacing_um, spacing_um, spacing_um}};
    const size_t nodes = nz * ny * nx;
    auto obs_basis = [&](Vec p) -> std::vector<Term> {
        return trilinear ? basis_tri(g, p) : basis(g, p);
    };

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
                for (auto [idx, w] : obs_basis(p)) {
                    seen.at(idx) = 1;
                    if (owner[idx] < 0) {
                        owner[idx] = static_cast<int32_t>(tid);
                        ++seen_count;
                    } else {
                        dsu.unite(static_cast<uint32_t>(tid), static_cast<uint32_t>(owner[idx]));
                    }
                }
            }
            smask[tid] = sm;
        }
        std::unordered_map<uint32_t, std::pair<size_t, uint8_t>> comps;
        for (size_t tid = 0; tid < slab_traces.size(); ++tid) {
            auto& c = comps[dsu.find(static_cast<uint32_t>(tid))];
            c.first++;
            c.second |= smask[tid];
        }
        comps_total = comps.size();
        for (const auto& [root, info] : comps) {
            giant_traces = std::max(giant_traces, info.first);
            if (info.second == 0xFF) traces_360 += info.first;
        }
    }
    malloc_trim(0);

    std::cout << "z_window_um=[" << zlo << "," << zhi << "] train_ge1_H=" << train_ge1
              << " train_max_H_turns=" << train_max_turns << "\n";
    std::cout << "shape=" << nz << "x" << ny << "x" << nx << " nodes=" << nodes
              << " train_traces=" << slab_traces.size() << " train_verts=" << slab_verts
              << " train_sectors_H=" << train_h_sec.count() << "/8 train_sectors_V=" << train_v_sec.count() << "/8\n";
    std::cout << "seen_coeffs=" << seen_count << " frac=" << double(seen_count) / nodes
              << " bspline_comps=" << comps_total << " giant_traces=" << giant_traces
              << " (" << double(giant_traces) / slab_traces.size() << ") traces_in_360_comps=" << traces_360 << std::endl;

    const auto sol = solve_zslab_ribbon_pcg(
        g, axis, slab_traces, 1, 1.0, factor_xy, factor_z, slab_z_width, 1e-11, 2500, true,
        trilinear, huber_delta);

    double w_min_seen = INFINITY, w_max_seen = -INFINITY;
    for (size_t i = 0; i < nodes; ++i) {
        if (seen[i]) {
            w_min_seen = std::min(w_min_seen, sol.full_sol[static_cast<Eigen::Index>(i)]);
            w_max_seen = std::max(w_max_seen, sol.full_sol[static_cast<Eigen::Index>(i)]);
        }
    }
    std::cout << "solve_zslab_ribbon z_slabs=" << sol.z_slabs << " ribbon_sum=" << sol.ribbon_nodes_sum
              << " iters=" << sol.iters << " outer=" << sol.outer_iterations
              << " weight_change=" << sol.last_weight_change
              << " rel_pcg=" << sol.rel_pcg << " rel_ind=" << sol.rel_ind
              << " setup_sec=" << sol.setup_sec << " pcg_sec=" << sol.pcg_sec
              << " verify_sec=" << sol.verify_sec
              << " seen_W_span=" << (w_max_seen - w_min_seen) << " [" << w_min_seen << "," << w_max_seen << "]"
              << " live_rss_mb=" << live_rss_mb() << " peak_rss_mb=" << peak_rss_mb() << std::endl;

    auto eval_val_window = [&](const char* prefix, double wz0, double wz1) {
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
                                    p[2] >= wz0 && p[2] <= wz1;
                if (inside) seg.push_back(p);
                else flush();
            }
            flush();
        }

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
                for (auto [col, wt] : obs_basis(t[j])) {
                    w += wt * sol.full_sol[static_cast<Eigen::Index>(col)];
                    ok = ok && (seen.at(col) != 0);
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
        const std::string pfx(prefix);
        std::cout << pfx << "_counts H_pts=" << vh_pts << " H_sup=" << vh_sup << " H_fill=" << (vh_pts - vh_sup)
                  << " V_pts=" << vv_pts << " V_sup=" << vv_sup << " V_fill=" << (vv_pts - vv_sup)
                  << " sectors_H=" << val_h_sec.count() << "/8 sectors_V=" << val_v_sec.count() << "/8\n";
        std::cout << pfx << "_H_raw_jitter=" << vh_raw_jitter << "/" << vh_raw_total
                  << " " << pfx << "_H_nonpos_on_advancing all=" << vh_nonpos_adv_all << "/" << vh_adv_all
                  << " strict_sup=" << vh_nonpos_adv_sup << "/" << vh_adv_sup << "\n";
        summarize((pfx + "_H_all").c_str(), vh_all);
        summarize((pfx + "_H_strict_sup").c_str(), vh_sup_range);
        summarize((pfx + "_H_reg_fill").c_str(), vh_fill_range);
        summarize((pfx + "_V_all").c_str(), vv_all);
        summarize((pfx + "_V_strict_sup").c_str(), vv_sup_range);
        summarize((pfx + "_V_reg_fill").c_str(), vv_fill_range);
        auto ratio_summary = [](const std::string& label, std::vector<double>& v) {
            if (v.empty()) { std::cout << label << " count=0\n"; return; }
            std::sort(v.begin(), v.end());
            const size_t n = v.size();
            size_t nonpos = 0;
            for (double x : v) nonpos += (x <= 0.0);
            std::cout << label << " count=" << n << " nonpos=" << nonpos << "/" << n
                      << " min=" << v.front()
                      << " p25=" << v[n / 4]
                      << " med=" << (v[(n - 1) / 2] + v[n / 2]) / 2.0
                      << " p75=" << v[(3 * n) / 4]
                      << " max=" << v.back() << "\n";
        };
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
                    for (auto [col, wt] : obs_basis(seg[j])) {
                        w += wt * sol.full_sol[static_cast<Eigen::Index>(col)];
                        ok = ok && (seen.at(col) != 0);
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
    auto ratio_summary_c = [](const char* label, std::vector<double>& v) {
        if (v.empty()) { std::cout << label << " count=0\n"; return; }
        std::sort(v.begin(), v.end());
        const size_t n = v.size();
        size_t nonpos = 0;
        for (double x : v) nonpos += (x <= 0.0);
        std::cout << label << " count=" << n << " nonpos=" << nonpos << "/" << n
                  << " min=" << v.front()
                  << " p25=" << v[n / 4]
                  << " med=" << (v[(n - 1) / 2] + v[n / 2]) / 2.0
                  << " p75=" << v[(3 * n) / 4]
                  << " max=" << v.back() << "\n";
    };
    const char* h_status = (h_pts == 0) ? "ABSTAIN_EMPTY" : ((h_sup == 0) ? "ABSTAIN_REG_FILL_ONLY" : "MIXED");
    std::cout << "held_slab segs=" << h_segs << " pts=" << h_pts << " strict_sup=" << h_sup
              << " reg_fill=" << (h_pts - h_sup) << " status=" << h_status
              << " all_nonpos=" << h_nonpos_all << "/" << h_steps_all
              << " strict_sup_nonpos=" << h_nonpos_sup << "/" << h_steps_sup << "\n";
    summarize("held_all_range", h_all_r);
    summarize("held_strict_sup_range", h_sup_r);
    summarize("held_reg_fill_range", h_fill_r);
    ratio_summary_c("held_secant_ratio(du>=0.02)", h_sec_r);
    ratio_summary_c("held_edge_slope_strict_sup", h_slope_sup);
    ratio_summary_c("held_edge_slope_reg_fill", h_slope_fill);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
