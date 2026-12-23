// Consolidated Paris4 34.56 um pure-fibres Ribbon-Schwarz solver.
// Builds on ring34z33's winning quadratic-XY / linear-Z B-spline order-2
// formulation with configurable Z thickness (--nz), unobserved-gap
// first-order damping (--gap-floor), and continuation Huber IRLS
// (--huber-delta / --irls-steps) targeting sub-0.01-turn residual scales.
#include "arc.hpp"
#include <Eigen/CholmodSupport>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#include <omp.h>

#include <algorithm>
#include <bitset>
#include <charconv>
#include <cctype>
#include <cerrno>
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

// Independent long-double stationary gradient of the exact objective:
// angular consensus (optionally Huber-weighted with delta > 0) +
// order-2 curvature + floor_lam + gap_lam strictly on (!seen[i] && !seen[j]) edges.
double independent_stationary(const PhysicalGrid& g, const Trace& axis,
                              const std::vector<Trace>& traces, int h, double step,
                              double lambda, double floor_lam, double gap_lam,
                              double huber_delta, const std::vector<uint8_t>& raw_seen,
                              const Dense& sol) {
    const auto [nz, ny, nx] = g.shape;
    const size_t nodes = nz * ny * nx;
    const size_t plane = ny * nx;
    const long double lam = lambda;
    const long double fl = floor_lam;
    const long double gl = gap_lam;
    const long double delta = huber_delta;
    std::vector<long double> grad(nodes, 0.0L);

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
            auto add_edge = [&](size_t a, size_t b) {
                long double ew = fl;
                if (gl > 0.0L && !raw_seen[a] && !raw_seen[b]) ew += gl;
                const long double f = ew * (static_cast<long double>(sol[static_cast<Eigen::Index>(a)])
                                          - static_cast<long double>(sol[static_cast<Eigen::Index>(b)]));
                if (a) grad[a] += f;
                if (b) grad[b] -= f;
            };
            for (size_t z = 0; z < nz; ++z) {
                for (size_t y = 0; y < ny; ++y) {
                    for (size_t x = 0; x < nx; ++x) {
                        const size_t i = z * plane + y * nx + x;
                        if (x + 1 < nx) add_edge(i, i + 1);
                        if (y + 1 < ny) add_edge(i, i + nx);
                        if (z + 1 < nz) add_edge(i, i + plane);
                    }
                }
            }
        }

        const double scale = 0.5 / step;
        std::vector<long double> dvals;
        std::vector<long double> vmass;
        std::vector<std::vector<Term>> stencils;
        for (const auto& t : traces) {
            const size_t n = t.size();
            check(n >= 2, "short trace");
            dvals.resize(n);
            vmass.resize(n);
            stencils.resize(n);
            double last = 0.0, turns = 0.0;
            long double min_d = 1e300L, max_d = -1e300L;
            for (size_t j = 0; j < n; ++j) {
                const Vec p = t[j];
                stencils[j] = basis(g, p);
                long double s = 0.0L;
                if (!is_zero) {
                    for (auto [idx, c] : stencils[j])
                        s += static_cast<long double>(c) * static_cast<long double>(sol[static_cast<Eigen::Index>(idx)]);
                }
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
                vmass[j] = static_cast<long double>(m / (step * step));
                dvals[j] = s - static_cast<long double>(step * h * turns);
                min_d = std::min(min_d, dvals[j]);
                max_d = std::max(max_d, dvals[j]);
            }
            long double cval = 0.0L;
            if (delta > 0.0L) {
                long double lo = min_d - delta, hi = max_d + delta;
                for (int it = 0; it < 64; ++it) {
                    const long double mid = 0.5L * (lo + hi);
                    long double score = 0.0L;
                    for (size_t j = 0; j < n; ++j) {
                        const long double r = dvals[j] - mid;
                        const long double psi = std::max(-delta, std::min(delta, r));
                        score += vmass[j] * psi;
                    }
                    if (score > 0.0L) lo = mid;
                    else hi = mid;
                }
                cval = 0.5L * (lo + hi);
            } else {
                long double num = 0.0L, den = 0.0L;
                for (size_t j = 0; j < n; ++j) {
                    num += vmass[j] * dvals[j];
                    den += vmass[j];
                }
                cval = num / den;
            }
            for (size_t j = 0; j < n; ++j) {
                const long double eps = dvals[j] - cval;
                const long double psi = (delta > 0.0L) ? std::max(-delta, std::min(delta, eps)) : eps;
                const long double fv = vmass[j] * psi;
                for (auto [idx, c] : stencils[j])
                    if (idx) grad[idx] += static_cast<long double>(c) * fv;
                if (j) {
                    const long double ew = static_cast<long double>((scale * scale) / distance_mm(t[j], t[j - 1]));
                    const long double r_half = 0.5L * (dvals[j] - dvals[j - 1]);
                    const long double psie = (delta > 0.0L) ? std::max(-delta, std::min(delta, r_half)) : r_half;
                    const long double fe = 2.0L * ew * psie;
                    for (auto [idx, c] : stencils[j])
                        if (idx) grad[idx] += static_cast<long double>(c) * fe;
                    for (auto [idx, c] : stencils[j - 1])
                        if (idx) grad[idx] -= static_cast<long double>(c) * fe;
                }
            }
        }
        long double sum2 = 0.0L;
        for (size_t i = 1; i < nodes; ++i) sum2 += grad[i] * grad[i];
        return std::sqrt(sum2);
    };

    const long double r_sol = gradient_norm(false);
    const long double r_zero = gradient_norm(true);
    return static_cast<double>(r_sol / std::max(1.0L, r_zero));
}

struct ZSpan {
    uint16_t z0 = 0, z1 = 0;
};

struct FastOperator {
    ShapeZYX shape{};
    size_t nodes = 0, ntraces = 0, nverts = 0;
    double lambda = 0.0, floor_lam = 0.0, gap_lam = 0.0;

    std::vector<size_t> v_ptr{0}, trace_vptr{0};
    std::vector<uint32_t> v_idx, v_trace;
    std::vector<double> v_val, v_mass_base, v_mass, v_target, e_w_base, e_w, trace_mass;
    std::vector<ZSpan> trace_z;
    const std::vector<uint8_t>* raw_seen_ptr = nullptr;

    FastOperator(const PhysicalGrid& g, const Trace& axis, const std::vector<Trace>& traces,
                 int h, double step, double lam, double gap_floor_scale,
                 const std::vector<uint8_t>* raw_seen)
        : shape(g.shape), nodes(g.shape[0] * g.shape[1] * g.shape[2]), ntraces(traces.size()),
          lambda(lam), floor_lam(floor_scale * lam), gap_lam(gap_floor_scale * lam),
          trace_mass(traces.size(), 0.0), trace_z(traces.size()), raw_seen_ptr(raw_seen) {
        check((h == 1 || h == -1) && step > 0.0 && std::isfinite(step), "invalid scale");
        check(gap_floor_scale >= 0.0 && std::isfinite(gap_floor_scale), "invalid gap_floor");
        check(nodes > 0 && nodes < UINT32_MAX, "grid size overflow");
        const size_t plane = shape[1] * shape[2];
        const double scale = 0.5 / step;

        size_t total_v = 0;
        for (const auto& t : traces) total_v += t.size();
        v_ptr.reserve(total_v + 1);
        v_idx.reserve(total_v * 18);
        v_val.reserve(total_v * 18);
        v_mass_base.reserve(total_v);
        v_target.reserve(total_v);
        e_w_base.reserve(total_v);
        v_trace.reserve(total_v);
        trace_vptr.reserve(ntraces + 1);

        for (size_t tr_id = 0; tr_id < ntraces; ++tr_id) {
            const auto& trace = traces[tr_id];
            check(trace.size() >= 2, "short trace");
            double last = 0.0, turns = 0.0;
            uint16_t tz0 = UINT16_MAX, tz1 = 0;
            for (size_t i = 0; i < trace.size(); ++i) {
                const auto p = trace[i];
                auto stencil = basis(g, p);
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
                for (auto [col, wt] : stencil) {
                    if (wt == 0.0) continue;
                    v_idx.push_back(static_cast<uint32_t>(col));
                    v_val.push_back(wt);
                    const uint16_t zz = static_cast<uint16_t>(col / plane);
                    tz0 = std::min(tz0, zz);
                    tz1 = std::max(tz1, zz);
                }
                v_ptr.push_back(v_idx.size());
                v_mass_base.push_back(rw);
                v_target.push_back(rt);
                v_trace.push_back(static_cast<uint32_t>(tr_id));
                if (i) {
                    const double ew = (scale * scale) / distance_mm(p, trace[i - 1]);
                    check(std::isfinite(ew), "degenerate edge");
                    e_w_base.push_back(ew);
                } else {
                    e_w_base.push_back(0.0);
                }
            }
            if (tz0 > tz1) tz0 = tz1 = 0;
            trace_z[tr_id] = {tz0, tz1};
            trace_vptr.push_back(v_mass_base.size());
        }
        nverts = v_mass_base.size();
        reset_unit_weights();
    }

    void reset_unit_weights() {
        v_mass = v_mass_base;
        e_w = e_w_base;
        trace_mass.assign(ntraces, 0.0);
        for (size_t v = 0; v < nverts; ++v) trace_mass[v_trace[v]] += v_mass[v];
    }

    struct HuberUpdateStats {
        size_t v_down = 0, e_down = 0, e_total = 0;
        double mean_qv = 1.0, mean_qe = 1.0, weight_change = 0.0;
    };

    HuberUpdateStats update_huber_weights(const Dense& w, double delta) {
        check(delta > 0.0 && std::isfinite(delta), "invalid huber delta");
        HuberUpdateStats st{};
        const long double d = delta;
        double sum_qv = 0.0, sum_qe = 0.0, max_chg = 0.0;
        std::vector<long double> dvals;
        std::vector<double> new_v(nverts, 1.0), new_e(nverts, 1.0);
        for (size_t g = 0; g < ntraces; ++g) {
            const size_t v0 = trace_vptr[g], v1 = trace_vptr[g + 1];
            const size_t n = v1 - v0;
            dvals.resize(n);
            long double min_d = 1e300L, max_d = -1e300L;
            for (size_t j = 0; j < n; ++j) {
                const size_t v = v0 + j;
                long double s = 0.0L;
                for (size_t k = v_ptr[v]; k < v_ptr[v + 1]; ++k)
                    s += static_cast<long double>(v_val[k]) * static_cast<long double>(w[v_idx[k]]);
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
            for (size_t j = 0; j < n; ++j) {
                const size_t v = v0 + j;
                const long double av = std::abs(dvals[j] - cval);
                const double qv = (av > d) ? static_cast<double>(d / av) : 1.0;
                if (av > d) ++st.v_down;
                const double old_qv = v_mass[v] / v_mass_base[v];
                max_chg = std::max(max_chg, std::abs(qv - old_qv));
                new_v[v] = qv;
                sum_qv += qv;
                if (e_w_base[v] > 0.0) {
                    ++st.e_total;
                    const long double ae = 0.5L * std::abs(dvals[j] - dvals[j - 1]);
                    const double qe = (ae > d) ? static_cast<double>(d / ae) : 1.0;
                    if (ae > d) ++st.e_down;
                    const double old_qe = e_w[v] / e_w_base[v];
                    max_chg = std::max(max_chg, std::abs(qe - old_qe));
                    new_e[v] = qe;
                    sum_qe += qe;
                }
            }
        }
        trace_mass.assign(ntraces, 0.0);
        for (size_t v = 0; v < nverts; ++v) {
            v_mass[v] = v_mass_base[v] * new_v[v];
            e_w[v] = e_w_base[v] * new_e[v];
            trace_mass[v_trace[v]] += v_mass[v];
        }
        st.mean_qv = nverts ? (sum_qv / double(nverts)) : 1.0;
        st.mean_qe = st.e_total ? (sum_qe / double(st.e_total)) : 1.0;
        st.weight_change = max_chg;
        return st;
    }

    long double huber_objective(const Dense& w, double huber_delta) const {
        const size_t nz = shape[0], ny = shape[1], nx = shape[2];
        const size_t plane = ny * nx;
        const long double lam = lambda, fl = floor_lam, gl = gap_lam, d = huber_delta;
        const uint8_t* seen = (gap_lam > 0.0 && raw_seen_ptr) ? raw_seen_ptr->data() : nullptr;

        long double obj_curv = 0.0L, obj_edge = 0.0L;
        #pragma omp parallel for schedule(static) reduction(+:obj_curv,obj_edge)
        for (size_t z = 0; z < nz; ++z) {
            for (size_t y = 0; y < ny; ++y) {
                for (size_t x = 0; x < nx; ++x) {
                    const size_t i = z * plane + y * nx + x;
                    const long double wi = static_cast<long double>(w[static_cast<Eigen::Index>(i)]);
                    if (nx >= 3 && x >= 1 && x + 1 < nx) {
                        const long double r = static_cast<long double>(w[static_cast<Eigen::Index>(i - 1)])
                                            - 2.0L * wi
                                            + static_cast<long double>(w[static_cast<Eigen::Index>(i + 1)]);
                        obj_curv += 0.5L * lam * r * r;
                    }
                    if (ny >= 3 && y >= 1 && y + 1 < ny) {
                        const long double r = static_cast<long double>(w[static_cast<Eigen::Index>(i - nx)])
                                            - 2.0L * wi
                                            + static_cast<long double>(w[static_cast<Eigen::Index>(i + nx)]);
                        obj_curv += 0.5L * lam * r * r;
                    }
                    if (nz >= 3 && z >= 1 && z + 1 < nz) {
                        const long double r = static_cast<long double>(w[static_cast<Eigen::Index>(i - plane)])
                                            - 2.0L * wi
                                            + static_cast<long double>(w[static_cast<Eigen::Index>(i + plane)]);
                        obj_curv += 0.5L * lam * r * r;
                    }
                    if (x + 1 < nx) {
                        const long double ew = fl + ((seen && !seen[i] && !seen[i + 1]) ? gl : 0.0L);
                        const long double diff = wi - static_cast<long double>(w[static_cast<Eigen::Index>(i + 1)]);
                        obj_edge += 0.5L * ew * diff * diff;
                    }
                    if (y + 1 < ny) {
                        const long double ew = fl + ((seen && !seen[i] && !seen[i + nx]) ? gl : 0.0L);
                        const long double diff = wi - static_cast<long double>(w[static_cast<Eigen::Index>(i + nx)]);
                        obj_edge += 0.5L * ew * diff * diff;
                    }
                    if (z + 1 < nz) {
                        const long double ew = fl + ((seen && !seen[i] && !seen[i + plane]) ? gl : 0.0L);
                        const long double diff = wi - static_cast<long double>(w[static_cast<Eigen::Index>(i + plane)]);
                        obj_edge += 0.5L * ew * diff * diff;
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
        std::vector<long double> dvals;
        for (size_t g = 0; g < ntraces; ++g) {
            const size_t v0 = trace_vptr[g], v1 = trace_vptr[g + 1];
            const size_t n = v1 - v0;
            dvals.resize(n);
            long double min_d = 1e300L, max_d = -1e300L;
            long double num = 0.0L, den = 0.0L;
            for (size_t j = 0; j < n; ++j) {
                const size_t v = v0 + j;
                long double s = 0.0L;
                for (size_t k = v_ptr[v]; k < v_ptr[v + 1]; ++k)
                    s += static_cast<long double>(v_val[k]) * static_cast<long double>(w[v_idx[k]]);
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
        return obj_curv + obj_edge + obj_data;
    }

    // Computes neg_grad = -grad_w J_delta(w) in long double and sets binary active-set
    // weights (v_mass, trace_mass, e_w) so matvec applies the exact generalized Hessian H_k.
    // Pass w == nullptr to evaluate at the zero field without allocating a full-grid vector.
    HuberUpdateStats prepare_huber_newton(const Dense* w, double delta, Dense& neg_grad) {
        check(delta > 0.0 && std::isfinite(delta), "invalid huber delta");
        const size_t nz = shape[0], ny = shape[1], nx = shape[2];
        const size_t plane = ny * nx;
        const long double lam = lambda, fl = floor_lam, gl = gap_lam, d = delta;
        const uint8_t* seen = (gap_lam > 0.0 && raw_seen_ptr) ? raw_seen_ptr->data() : nullptr;

        neg_grad.resize(static_cast<Eigen::Index>(nodes));
        auto axis_1d_ld = [lam, fl](const double* base, size_t k, size_t W, size_t S) -> long double {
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
        };

        const double* wp = w ? w->data() : nullptr;
        if (wp) {
            #pragma omp parallel for collapse(2) schedule(static)
            for (size_t z = 0; z < nz; ++z) {
                for (size_t y0 = 0; y0 < ny; ++y0) {
                    const size_t row_base = z * plane + y0 * nx;
                    for (size_t x0 = 0; x0 < nx; ++x0) {
                        const size_t i = row_base + x0;
                        if (!i) { neg_grad[0] = 0.0; continue; }
                        long double v = axis_1d_ld(wp + row_base, x0, nx, 1);
                        v += axis_1d_ld(wp + z * plane + x0, y0, ny, nx);
                        v += axis_1d_ld(wp + y0 * nx + x0, z, nz, plane);
                        if (seen && !seen[i]) {
                            const long double wi = static_cast<long double>(wp[i]);
                            if (x0 > 0 && !seen[i - 1]) v += gl * (wi - static_cast<long double>(wp[i - 1]));
                            if (x0 + 1 < nx && !seen[i + 1]) v += gl * (wi - static_cast<long double>(wp[i + 1]));
                            if (y0 > 0 && !seen[i - nx]) v += gl * (wi - static_cast<long double>(wp[i - nx]));
                            if (y0 + 1 < ny && !seen[i + nx]) v += gl * (wi - static_cast<long double>(wp[i + nx]));
                            if (z > 0 && !seen[i - plane]) v += gl * (wi - static_cast<long double>(wp[i - plane]));
                            if (z + 1 < nz && !seen[i + plane]) v += gl * (wi - static_cast<long double>(wp[i + plane]));
                        }
                        neg_grad[static_cast<Eigen::Index>(i)] = static_cast<double>(-v);
                    }
                }
            }
        } else {
            neg_grad.setZero();
        }

        // Accumulate trace gradients in long double strictly over seen nodes (~11.5% of grid).
        std::vector<uint32_t> active_nodes;
        if (raw_seen_ptr && raw_seen_ptr->size() == nodes) {
            const uint8_t* sp = raw_seen_ptr->data();
            size_t cnt = 0;
            for (size_t i = 1; i < nodes; ++i) cnt += (sp[i] != 0);
            active_nodes.reserve(cnt);
            for (size_t i = 1; i < nodes; ++i)
                if (sp[i]) active_nodes.push_back(static_cast<uint32_t>(i));
        } else {
            active_nodes.reserve(v_idx.size());
            for (uint32_t col : v_idx)
                if (col) active_nodes.push_back(col);
            std::sort(active_nodes.begin(), active_nodes.end());
            active_nodes.erase(std::unique(active_nodes.begin(), active_nodes.end()), active_nodes.end());
        }
        std::vector<long double> g_acc(active_nodes.size(), 0.0L);
        auto add_grad = [&](uint32_t col, long double val) {
            if (!col) return;
            const auto it = std::lower_bound(active_nodes.begin(), active_nodes.end(), col);
            check(it != active_nodes.end() && *it == col, "unindexed trace node in active_nodes");
            g_acc[static_cast<size_t>(it - active_nodes.begin())] += val;
        };

        HuberUpdateStats st{};
        double sum_qv = 0.0, sum_qe = 0.0;
        std::vector<long double> dvals;
        for (size_t g = 0; g < ntraces; ++g) {
            const size_t v0 = trace_vptr[g], v1 = trace_vptr[g + 1];
            const size_t n = v1 - v0;
            dvals.resize(n);
            long double min_d = 1e300L, max_d = -1e300L;
            for (size_t j = 0; j < n; ++j) {
                const size_t v = v0 + j;
                long double s = 0.0L;
                if (wp) {
                    for (size_t k = v_ptr[v]; k < v_ptr[v + 1]; ++k)
                        s += static_cast<long double>(v_val[k]) * static_cast<long double>(wp[v_idx[k]]);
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
                const long double fv = static_cast<long double>(v_mass_base[v]) * psi;
                for (size_t k = v_ptr[v]; k < v_ptr[v + 1]; ++k)
                    add_grad(v_idx[k], static_cast<long double>(v_val[k]) * fv);
                if (av > d) {
                    ++st.v_down;
                    v_mass[v] = 0.0;
                    sum_qv += static_cast<double>(d / av);
                } else {
                    v_mass[v] = v_mass_base[v];
                    m_in += v_mass[v];
                    sum_qv += 1.0;
                }
                if (e_w_base[v] > 0.0) {
                    ++st.e_total;
                    const long double r_half = 0.5L * (dvals[j] - dvals[j - 1]);
                    const long double ae = std::abs(r_half);
                    const long double psie = std::max(-d, std::min(d, r_half));
                    const long double fe = 2.0L * static_cast<long double>(e_w_base[v]) * psie;
                    for (size_t k = v_ptr[v]; k < v_ptr[v + 1]; ++k)
                        add_grad(v_idx[k], static_cast<long double>(v_val[k]) * fe);
                    for (size_t k = v_ptr[v - 1]; k < v_ptr[v]; ++k)
                        add_grad(v_idx[k], -static_cast<long double>(v_val[k]) * fe);
                    if (ae > d) {
                        ++st.e_down;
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
            trace_mass[g] = m_in;
        }
        #pragma omp parallel for schedule(static)
        for (size_t idx = 0; idx < active_nodes.size(); ++idx) {
            if (g_acc[idx] != 0.0L)
                neg_grad[static_cast<Eigen::Index>(active_nodes[idx])] -= static_cast<double>(g_acc[idx]);
        }
        neg_grad[0] = 0.0;
        st.mean_qv = nverts ? (sum_qv / double(nverts)) : 1.0;
        st.mean_qe = st.e_total ? (sum_qe / double(st.e_total)) : 1.0;
        return st;
    }

    Dense build_rhs() const {
        Dense b = Dense::Zero(static_cast<Eigen::Index>(nodes));
        std::vector<double> ubar(ntraces, 0.0);
        for (size_t v = 0; v < nverts; ++v) ubar[v_trace[v]] += v_mass[v] * v_target[v];
        for (size_t g = 0; g < ntraces; ++g)
            if (trace_mass[g] > 0.0) ubar[g] /= trace_mass[g];
        std::vector<double> f(nverts);
        for (size_t v = 0; v < nverts; ++v) f[v] = v_mass[v] * (v_target[v] - ubar[v_trace[v]]);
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
            for (size_t k = v_ptr[v]; k < v_ptr[v + 1]; ++k) s += v_val[k] * w[v_idx[k]];
            acc[v_trace[v]] += v_mass[v] * s;
        }
        for (size_t g = 0; g < ntraces; ++g)
            if (trace_mass[g] > 0.0) full[static_cast<Eigen::Index>(nodes + g)] = acc[g] / trace_mass[g];
        return full;
    }

    void matvec(const Dense& x, Dense& y, std::vector<double>& s_buf,
                std::vector<double>& f_buf, std::vector<double>& mu_buf) const {
        const size_t nz = shape[0], ny = shape[1], nx = shape[2];
        const size_t plane = ny * nx;
        const double* xp = x.data();
        double* yp = y.data();
        const double lam = lambda, fl = floor_lam, gl = gap_lam;
        const uint8_t* seen = (gl > 0.0 && raw_seen_ptr) ? raw_seen_ptr->data() : nullptr;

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
                    if (seen && !seen[i]) {
                        const double xi = xp[i];
                        if (x0 > 0 && !seen[i - 1]) v += gl * (xi - xp[i - 1]);
                        if (x0 + 1 < nx && !seen[i + 1]) v += gl * (xi - xp[i + 1]);
                        if (y0 > 0 && !seen[i - nx]) v += gl * (xi - xp[i - nx]);
                        if (y0 + 1 < ny && !seen[i + nx]) v += gl * (xi - xp[i + nx]);
                        if (z > 0 && !seen[i - plane]) v += gl * (xi - xp[i - plane]);
                        if (z + 1 < nz && !seen[i + plane]) v += gl * (xi - xp[i + plane]);
                    }
                    yp[i] = v;
                }
            }
        }

        s_buf.resize(nverts);
        f_buf.resize(nverts);
        #pragma omp parallel for schedule(static)
        for (size_t v = 0; v < nverts; ++v) {
            double s = 0.0;
            for (size_t k = v_ptr[v]; k < v_ptr[v + 1]; ++k) s += v_val[k] * xp[v_idx[k]];
            s_buf[v] = s;
        }
        mu_buf.assign(ntraces, 0.0);
        for (size_t v = 0; v < nverts; ++v) mu_buf[v_trace[v]] += v_mass[v] * s_buf[v];
        for (size_t g = 0; g < ntraces; ++g)
            if (trace_mass[g] > 0.0) mu_buf[g] /= trace_mass[g];
        #pragma omp parallel for schedule(static)
        for (size_t v = 0; v < nverts; ++v) f_buf[v] = v_mass[v] * (s_buf[v] - mu_buf[v_trace[v]]);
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
        std::vector<std::pair<uint32_t, double>> acc, edge_tmp;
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

struct CoarseSolver {
    struct Interp1D { size_t c0, c1; double w0, w1; };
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
        const double coarse_fl = op.floor_lam + 0.5 * op.gap_lam;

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

        auto restrict_row = [&](const uint32_t* idx, const double* val, size_t len,
                                std::vector<std::pair<int, double>>& cterms) {
            cterms.clear();
            for (size_t t = 0; t < len; ++t) {
                const size_t f = idx[t];
                const size_t fz = f / (ny * nx), fy = (f / nx) % ny, fx = f % nx;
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
        trim_heap();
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

struct SeenSlabSolver {
    size_t z0 = 0, z1 = 0, n_free = 0, n_total = 0;
    std::vector<uint32_t> free_to_glob;
    std::unique_ptr<Cholmod> llt;

    SeenSlabSolver(const FastOperator& op, const std::vector<uint8_t>& raw_seen,
                   size_t sz0, size_t sz1, std::vector<uint8_t>& covered)
        : z0(sz0), z1(sz1) {
        const size_t nz = op.shape[0], ny = op.shape[1], nx = op.shape[2];
        const size_t plane = ny * nx;
        const size_t slab_planes = z1 - z0;
        std::vector<int> slab_loc(slab_planes * plane, -1);
        for (size_t z = z0; z < z1; ++z)
            for (size_t y = 0; y < ny; ++y)
                for (size_t x = 0; x < nx; ++x) {
                    const size_t g = z * plane + y * nx + x;
                    if (g && raw_seen[g]) {
                        slab_loc[(z - z0) * plane + y * nx + x] = static_cast<int>(free_to_glob.size());
                        free_to_glob.push_back(static_cast<uint32_t>(g));
                        covered[g] = 1;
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
                for (size_t j = 0; j <= i; ++j)
                    trips.emplace_back(std::max(terms[i].first, terms[j].first),
                                       std::min(terms[i].first, terms[j].first),
                                       w * terms[i].second * terms[j].second);
            if (trips.size() >= flush_limit) flush_trips();
        };

        std::pair<int, double> st[3];
        const double cs[3] = {1.0, -2.0, 1.0};
        if (nx >= 3)
            for (size_t z = z0; z < z1; ++z)
                for (size_t y = 0; y < ny; ++y)
                    for (size_t x = 1; x + 1 < nx; ++x) {
                        size_t m = 0;
                        for (int d = -1; d <= 1; ++d) {
                            const int l = loc_of(z, y, size_t(int(x) + d));
                            if (l >= 0) st[m++] = {l, cs[d + 1]};
                        }
                        if (m) add_small(st, m, op.lambda);
                    }
        if (ny >= 3)
            for (size_t z = z0; z < z1; ++z)
                for (size_t y = 1; y + 1 < ny; ++y)
                    for (size_t x = 0; x < nx; ++x) {
                        size_t m = 0;
                        for (int d = -1; d <= 1; ++d) {
                            const int l = loc_of(z, size_t(int(y) + d), x);
                            if (l >= 0) st[m++] = {l, cs[d + 1]};
                        }
                        if (m) add_small(st, m, op.lambda);
                    }
        if (nz >= 3) {
            const size_t cz0 = std::max<size_t>(1, z0 > 0 ? z0 - 1 : 0);
            const size_t cz1 = std::min<size_t>(nz - 2, z1);
            for (size_t z = cz0; z <= cz1; ++z)
                for (size_t y = 0; y < ny; ++y)
                    for (size_t x = 0; x < nx; ++x) {
                        size_t m = 0;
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
                trips.emplace_back(trace_aux[g], trace_aux[g], op.trace_mass[g] > 0.0 ? op.trace_mass[g] : 1.0);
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
        trim_heap();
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

struct SolveConfig {
    size_t factor_xy = 8;
    size_t factor_z = 4;
    size_t slab_z_width = 7;
    double gap_floor = 0.0;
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
    size_t z_slabs = 0;
    size_t ribbon_sum = 0;
    double setup_sec = 0.0;
    double pcg_sec = 0.0;
};

template <typename ApplyPrecond>
LinearOut solve_linear_rhs(FastOperator& op, const ApplyPrecond& apply_precond,
                           const Dense& rhs, double abs_tol, size_t maxiter, bool verbose,
                           const Dense* warm_start) {
    const auto t_pcg0 = std::chrono::steady_clock::now();
    const double b_scale = std::max(1.0, rhs.norm());
    Dense x = warm_start ? *warm_start : Dense::Zero(static_cast<Eigen::Index>(op.nodes));
    x[0] = 0.0;
    Dense p(static_cast<Eigen::Index>(op.nodes)), ap(static_cast<Eigen::Index>(op.nodes));
    std::vector<double> s_buf, f_buf, mu_buf;
    Dense r = rhs;
    if (warm_start) {
        op.matvec(x, ap, s_buf, f_buf, mu_buf);
        r.noalias() -= ap;
        r[0] = 0.0;
    }

    double abs_err = r.norm();
    size_t it = 0;
    if (abs_err > abs_tol) {
        apply_precond(r, ap);
        p = ap;
        double rz = r.dot(ap);
        for (; it < maxiter && abs_err > abs_tol; ++it) {
            op.matvec(p, ap, s_buf, f_buf, mu_buf);
            const double pap = p.dot(ap);
            check(std::isfinite(pap) && pap > 0.0, "nonpositive PCG curvature");
            const double alpha = rz / pap;
            x.noalias() += alpha * p;
            x[0] = 0.0;
            r.noalias() -= alpha * ap;
            r[0] = 0.0;
            abs_err = r.norm();
            if (verbose && ((it + 1) % 25 == 0 || abs_err <= abs_tol))
                std::cerr << "pcg iter=" << (it + 1) << " rel=" << (abs_err / b_scale)
                          << " live_rss_mb=" << live_rss_mb() << " peak_rss_mb=" << peak_rss_mb() << std::endl;
            if (abs_err <= abs_tol) { ++it; break; }
            apply_precond(r, ap);
            const double rz_new = r.dot(ap);
            check(std::isfinite(rz_new) && rz_new > 0.0, "nonpositive preconditioned dot");
            p = ap + (rz_new / rz) * p;
            p[0] = 0.0;
            rz = rz_new;
        }
    }
    op.matvec(x, ap, s_buf, f_buf, mu_buf);
    r = rhs - ap;
    r[0] = 0.0;
    const double true_err = r.norm();
    const double rel_true = true_err / b_scale;
    check(true_err <= std::max(abs_tol * 100.0, 1e-12 * b_scale), "PCG did not reach requested residual");
    const auto t_pcg1 = std::chrono::steady_clock::now();
    return {std::move(x), rel_true, it, 0, 0, 0.0,
            std::chrono::duration<double>(t_pcg1 - t_pcg0).count()};
}

template <typename ApplyPrecond>
LinearOut solve_weighted_linear(FastOperator& op, const ApplyPrecond& apply_precond,
                                double target_rtol, size_t maxiter, bool verbose,
                                const Dense* warm_start) {
    Dense rhs = op.build_rhs();
    const double abs_tol = target_rtol * std::max(1.0, rhs.norm());
    return solve_linear_rhs(op, apply_precond, rhs, abs_tol, maxiter, verbose, warm_start);
}

SolveResult solve_ribbon(const PhysicalGrid& g, const Trace& axis,
                         const std::vector<Trace>& traces, int h, double step,
                         const SolveConfig& cfg) {
    const std::vector<uint8_t> raw_seen = build_raw_seen(g, traces);
    auto op_ptr = std::make_unique<FastOperator>(g, axis, traces, h, step, reg_lambda, cfg.gap_floor, &raw_seen);
    trim_heap();
    FastOperator& op = *op_ptr;

    // Build the L2 Ribbon-Schwarz preconditioner once. For Huber weights 0 < q <= 1,
    // the initial L2 operator majorizes every reweighted operator (A_Huber <= A_L2),
    // so the cached CHOLMOD factors remain valid SPD preconditioners across all outer solves.
    const auto t_setup0 = std::chrono::steady_clock::now();
    auto coarse_ptr = std::make_unique<CoarseSolver>(op, cfg.factor_xy, cfg.factor_z);
    std::vector<uint8_t> covered(op.nodes, 0);
    covered[0] = 1;
    const size_t nz = op.shape[0];
    std::vector<std::pair<size_t, size_t>> z_windows;
    if (nz <= cfg.slab_z_width) {
        z_windows.emplace_back(0, nz);
    } else {
        const size_t overlap_z = std::min<size_t>(2, cfg.slab_z_width - 1);
        const size_t step_z = cfg.slab_z_width - overlap_z;
        for (size_t z0 = 0; z0 < nz; z0 += step_z) {
            const size_t z1 = std::min(nz, z0 + cfg.slab_z_width);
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
        if (cfg.verbose)
            std::cerr << "built z_slab=[" << z0 << "," << z1 << ") ribbon_nodes=" << slabs.back()->n_free
                      << " live_rss_mb=" << live_rss_mb() << " peak_rss_mb=" << peak_rss_mb() << std::endl;
    }
    std::vector<float> inv_diag32(op.nodes, 0.0f);
    {
        Dense diag64 = op.full_diagonal();
        for (size_t i = 1; i < op.nodes; ++i)
            inv_diag32[i] = static_cast<float>(1.0 / diag64[static_cast<Eigen::Index>(i)]);
    }
    trim_heap();

    std::vector<Dense> slab_sols(slabs.size());
    auto apply_precond = [&](const Dense& r, Dense& z_out) {
        z_out.setZero(static_cast<Eigen::Index>(op.nodes));
        coarse_ptr->apply_add(r, z_out);
        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t s = 0; s < slabs.size(); ++s)
            slab_sols[s] = slabs[s]->solve_local(r);
        for (size_t s = 0; s < slabs.size(); ++s) {
            const auto& fg = slabs[s]->free_to_glob;
            const auto& us = slab_sols[s];
            for (size_t i = 0; i < fg.size(); ++i) z_out[fg[i]] += us[static_cast<Eigen::Index>(i)];
        }
        #pragma omp parallel for schedule(static)
        for (size_t i = 1; i < op.nodes; ++i)
            if (!covered[i]) z_out[static_cast<Eigen::Index>(i)] += r[static_cast<Eigen::Index>(i)] * static_cast<double>(inv_diag32[i]);
        z_out[0] = 0.0;
    };
    const double setup_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_setup0).count();

    SolveResult out;
    out.setup_sec = setup_sec;
    out.z_slabs = z_windows.size();
    out.ribbon_nodes_sum = ribbon_sum;

    const double init_rtol = (cfg.huber_delta > 0.0) ? std::max(cfg.rtol, 1e-7) : cfg.rtol;
    LinearOut lin = solve_weighted_linear(op, apply_precond, init_rtol, cfg.maxiter, cfg.verbose, nullptr);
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
            const double grad_zero_norm = std::max(1.0, neg_grad.norm());
            const size_t max_newton = is_final ? 50 : 10;
            bool converged_stage = false;
            for (size_t ref = 0; ref < max_newton; ++ref) {
                const auto st = op.prepare_huber_newton(&x, ds, neg_grad);
                out.last_frac_v_down = op.nverts ? (double(st.v_down) / double(op.nverts)) : 0.0;
                out.last_frac_e_down = st.e_total ? (double(st.e_down) / double(st.e_total)) : 0.0;
                const double gnorm = neg_grad.norm();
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

                const double abs_tol = std::max(0.05 * cfg.rtol * grad_zero_norm,
                                                (is_final ? 1e-4 : 1e-2) * gnorm);
                LinearOut step_lin = solve_linear_rhs(op, apply_precond, neg_grad, abs_tol,
                                                      cfg.maxiter, cfg.verbose, nullptr);
                out.pcg_sec += step_lin.pcg_sec;
                out.iters += step_lin.iters;
                ++out.outer_solves;

                const Dense& dx = step_lin.x;
                const long double obj0 = op.huber_objective(x, ds);
                const long double dir_deriv = -static_cast<long double>(neg_grad.dot(dx));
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
                        if (ng_try.norm() < gnorm) {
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
                    LinearOut fb = solve_weighted_linear(op, apply_precond, cfg.rtol, cfg.maxiter, cfg.verbose, &x);
                    out.pcg_sec += fb.pcg_sec;
                    out.iters += fb.iters;
                    ++out.outer_solves;
                    op.prepare_huber_newton(&fb.x, ds, ng_try);
                    const double ng_norm = ng_try.norm();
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
                final_rel_grad = neg_grad.norm() / grad_zero_norm;
            }
        }
        const auto final_st = op.update_huber_weights(x, cfg.huber_delta);
        out.last_frac_v_down = op.nverts ? (double(final_st.v_down) / double(op.nverts)) : 0.0;
        out.last_frac_e_down = final_st.e_total ? (double(final_st.e_down) / double(final_st.e_total)) : 0.0;
        out.rel_pcg = final_rel_grad;
    } else {
        check(last_rel_true <= std::max(1e-10, cfg.rtol * 10.0), "PCG did not reach final residual");
    }

    slabs.clear();
    slabs.shrink_to_fit();
    slab_sols.clear();
    slab_sols.shrink_to_fit();
    coarse_ptr.reset();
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
        cfg.gap_floor * reg_lambda, cfg.huber_delta, raw_seen, out.full_sol);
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
        std::vector<double> sb, fb, mb;
        Dense ei = Dense::Zero(static_cast<Eigen::Index>(op.nodes)), mei(static_cast<Eigen::Index>(op.nodes));
        for (size_t idx : {size_t(1), size_t(317), size_t(1562), op.nodes - 1}) {
            ei.setZero();
            ei[static_cast<Eigen::Index>(idx)] = 1.0;
            op.matvec(ei, mei, sb, fb, mb);
            check(std::abs(mei[static_cast<Eigen::Index>(idx)] - diag[static_cast<Eigen::Index>(idx)]) < 1e-13,
                  "Schur diagonal mismatch");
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
        const double err_coarse = (lhs_c.head(static_cast<Eigen::Index>(cs.n_free)) -
                                   rc.head(static_cast<Eigen::Index>(cs.n_free))).norm() /
                                  std::max(1.0, rc.head(static_cast<Eigen::Index>(cs.n_free)).norm());
        check(err_coarse < 1e-10, "coarse Galerkin Schur mismatch");

        std::vector<uint8_t> cov(op.nodes, 0);
        SeenSlabSolver ss(op, seen_pos, 1, 5, cov);
        Dense us = ss.solve_local(probe);
        Dense rus = Dense::Zero(static_cast<Eigen::Index>(op.nodes));
        for (size_t i = 0; i < ss.n_free; ++i) rus[ss.free_to_glob[i]] = us[static_cast<Eigen::Index>(i)];
        Dense mrus(static_cast<Eigen::Index>(op.nodes));
        op.matvec(rus, mrus, sb, fb, mb);
        double diff2 = 0.0, ref2 = 0.0;
        for (size_t i = 0; i < ss.n_free; ++i) {
            const double a = mrus[ss.free_to_glob[i]], b = probe[ss.free_to_glob[i]];
            diff2 += (a - b) * (a - b);
            ref2 += b * b;
        }
        const double err_slab = std::sqrt(diff2) / std::max(1.0, std::sqrt(ref2));
        check(err_slab < 1e-11, "Z-slab ribbon Galerkin Schur mismatch");
        std::cout << "galerkin_checks err_coarse=" << err_coarse << " err_slab=" << err_slab << "\n";
    }

    // Sign controls
    SolveConfig base_cfg;
    base_cfg.factor_xy = 4; base_cfg.factor_z = 2; base_cfg.slab_z_width = 4;
    base_cfg.rtol = 1e-12; base_cfg.maxiter = 600;
    const auto fpos = solve_ribbon(g, ax, tpos, 1, 1.0, base_cfg);
    const auto fneg = solve_ribbon(g, ax, tneg, -1, 1.0, base_cfg);
    const auto fwrong = solve_ribbon(g, ax, tpos, -1, 1.0, base_cfg);
    const Vec p0{200, 0, 2 * spacing_um}, p1{0, 220, 2 * spacing_um}, p1n{0, -220, 2 * spacing_um};
    const double dpos = eval_field(g, fpos.full_sol, p1) - eval_field(g, fpos.full_sol, p0);
    const double dneg = eval_field(g, fneg.full_sol, p1n) - eval_field(g, fneg.full_sol, p0);
    const double dwrong = eval_field(g, fwrong.full_sol, p1) - eval_field(g, fwrong.full_sol, p0);
    std::cout << "sign_control rel_ind=" << fpos.rel_ind << "," << fneg.rel_ind << "," << fwrong.rel_ind
              << " dpos=" << dpos << " dneg=" << dneg << " dwrong=" << dwrong << "\n";
    check(dpos > 0.24 && dneg > 0.24 && dwrong < -0.24, "sign control failed");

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
              << " max_unseen_l2=" << max_unseen_l2 << " max_unseen_gap=" << max_unseen_gap << "\n";
    check(max_unseen_gap < max_unseen_l2, "gap_floor did not damp unobserved excursion");

    // Sub-0.01 continuation Huber control: below-breakdown contamination (3 clean spirals
    // per Z band vs 1 isolated 120 um constant-azimuth radial bridge sampled at 20 um).
    // With Core B3-R half-increment edge residuals, delta=0.1 misses the bridge edges
    // (|r_half| < 0.1), while continuation Huber down to delta=0.005 downweights them
    // and cuts clean-trace drift.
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
            const double r = r0 + 20.0 * i;  // 120 um radial bridge connecting turn 0.20 to turn 1.20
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
    const auto fl2 = solve_ribbon(g, ax, contaminated, 1, 1.0, l2_cfg);
    SolveConfig h01_cfg = base_cfg;
    h01_cfg.huber_delta = 0.1; h01_cfg.irls_steps = 1;
    const auto fh01 = solve_ribbon(g, ax, contaminated, 1, 1.0, h01_cfg);
    SolveConfig h005_cfg = base_cfg;
    h005_cfg.huber_delta = 0.005; h005_cfg.irls_steps = 4; h005_cfg.maxiter = 1200;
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
    if (nz <= 65) return 4;
    return 8;
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc == 1) {
        run_controls();
        return 0;
    }
    check(argc >= 4,
          "usage: paris4_ribbon_schwarz <umbilicus.json> <mode 0|1> <scan|crop|ring> "
          "[--nz N] [--slab-z S] [--coarse-xy CXY] [--coarse-z CZ] "
          "[--gap-floor G] [--huber-delta D] [--irls-steps K] [--rtol R] [--maxiter M]");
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
    SolveConfig cfg;
    cfg.verbose = true;
    for (int i = 4; i < argc; ++i) {
        const std::string flag = argv[i];
        check(i + 1 < argc, "missing value for option");
        const std::string val = argv[++i];
        if (flag == "--nz") nz_opt = parse_size(val, "invalid --nz");
        else if (flag == "--slab-z") slab_z_opt = parse_size(val, "invalid --slab-z");
        else if (flag == "--coarse-xy") coarse_xy_opt = parse_size(val, "invalid --coarse-xy");
        else if (flag == "--coarse-z") coarse_z_opt = parse_size(val, "invalid --coarse-z");
        else if (flag == "--gap-floor") cfg.gap_floor = parse_double(val, "invalid --gap-floor");
        else if (flag == "--huber-delta") cfg.huber_delta = parse_double(val, "invalid --huber-delta");
        else if (flag == "--irls-steps") cfg.irls_steps = parse_size(val, "invalid --irls-steps");
        else if (flag == "--rtol") cfg.rtol = parse_double(val, "invalid --rtol");
        else if (flag == "--maxiter") cfg.maxiter = parse_size(val, "invalid --maxiter");
        else throw std::runtime_error("unknown flag: " + flag);
    }
    check(nz_opt >= 3 && slab_z_opt >= 2, "invalid nz or slab-z");
    check(cfg.gap_floor >= 0.0 && std::isfinite(cfg.gap_floor), "invalid gap-floor");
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

    std::cout << std::setprecision(16) << "domain=" << domain << " mode=" << mode
              << " nz=" << nz << " order=2 spacing_um=" << spacing_um << " lambda=" << reg_lambda
              << " gap_floor=" << cfg.gap_floor << " huber_delta=" << cfg.huber_delta
              << " irls_steps=" << cfg.irls_steps << " omp_threads=" << omp_get_max_threads() << "\n";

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

    const auto sol = solve_ribbon(g, axis, slab_traces, 1, 1.0, cfg);
    double w_min_seen = INFINITY, w_max_seen = -INFINITY;
    for (size_t i = 0; i < nodes; ++i)
        if (seen[i]) {
            w_min_seen = std::min(w_min_seen, sol.full_sol[static_cast<Eigen::Index>(i)]);
            w_max_seen = std::max(w_max_seen, sol.full_sol[static_cast<Eigen::Index>(i)]);
        }
    std::cout << "solve_ribbon z_slabs=" << sol.z_slabs << " ribbon_sum=" << sol.ribbon_nodes_sum
              << " outer_solves=" << sol.outer_solves << " iters=" << sol.iters
              << " rel_pcg=" << sol.rel_pcg << " rel_ind=" << sol.rel_ind
              << " frac_v_down=" << sol.last_frac_v_down << " frac_e_down=" << sol.last_frac_e_down
              << " setup_sec=" << sol.setup_sec << " pcg_sec=" << sol.pcg_sec << " verify_sec=" << sol.verify_sec
              << " seen_W_span=" << (w_max_seen - w_min_seen) << " [" << w_min_seen << "," << w_max_seen << "]"
              << " live_rss_mb=" << live_rss_mb() << " peak_rss_mb=" << peak_rss_mb() << std::endl;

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
