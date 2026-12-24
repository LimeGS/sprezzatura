#include "arc.hpp"
#include <Eigen/CholmodSupport>
#include <malloc.h>
#include <omp.h>
#include <algorithm>
#include <array>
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
constexpr double default_w_par = 2e-4;
constexpr double default_w_perp = 1e-4;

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

// Exact gradient of cylindrical turn angle theta(x,y,z) = atan2(y - cy(z), x - cx(z)) / (2*pi) in [turns / um].
Vec grad_theta_um(const Trace& axis, Vec p) {
    auto b = std::lower_bound(axis.begin() + 1, axis.end(), p[2], [](Vec q, double v) { return q[2] < v; });
    check(p[2] >= axis.front()[2] && b != axis.end(), "outside axis in grad_theta");
    const auto a = b - 1;
    const double dz = (*b)[2] - (*a)[2];
    const double f = (p[2] - (*a)[2]) / dz;
    const double cx = std::lerp((*a)[0], (*b)[0], f);
    const double cy = std::lerp((*a)[1], (*b)[1], f);
    const double dcx_dz = ((*b)[0] - (*a)[0]) / dz;
    const double dcy_dz = ((*b)[1] - (*a)[1]) / dz;
    const double dx = p[0] - cx, dy = p[1] - cy;
    const double r2 = dx * dx + dy * dy;
    check(r2 > 9.6 * 9.6, "near axis singularity");
    const double inv = 1.0 / (tau * r2);
    return {-dy * inv, dx * inv, (dy * dcx_dz - dx * dcy_dz) * inv};
}

// Local 3D HV sheet-frame field built strictly from training H/V polylines + umbilicus axis.
struct HVFrameField {
    struct Bin {
        // Cylindrical components (e_r, e_theta, e_z) around umbilicus(z) eliminate Cartesian rotation error across azimuthal gaps.
        double hr = 0, ht = 0, hz = 0, wh = 0;
        double vr = 0, vt = 0, vz = 0, wv = 0;
    };
    struct FrameSample {
        bool ok = false;
        Vec tH{}, tV{}, n{};
    };

    double cell_um = 500.0;
    Vec minp{1e30, 1e30, 1e30}, maxp{-1e30, -1e30, -1e30};
    size_t nx = 0, ny = 0, nz = 0;
    std::vector<Bin> smoothed;
    double d_perp_um = 0.0;
    double rho_um = 0.0;
    size_t long_h_traces = 0, return_samples = 0, return_pos = 0;

    HVFrameField() = default;

    HVFrameField(const Trace& axis, const std::vector<Trace>& train_traces,
                 const std::vector<int>& train_fam, double bin_um = 500.0, double fallback_d_perp_um = 0.0)
        : cell_um(bin_um) {
        check(train_traces.size() == train_fam.size(), "train_fam mismatch");
        for (const auto& t : train_traces)
            for (auto p : t)
                for (int k = 0; k < 3; ++k) {
                    minp[k] = std::min(minp[k], p[k]);
                    maxp[k] = std::max(maxp[k], p[k]);
                }
        nx = size_t(std::max(0.0, (maxp[0] - minp[0]) / cell_um)) + 3;
        ny = size_t(std::max(0.0, (maxp[1] - minp[1]) / cell_um)) + 3;
        nz = size_t(std::max(0.0, (maxp[2] - minp[2]) / cell_um)) + 3;
        std::vector<Bin> raw(nz * ny * nx);

        auto idx_of = [&](Vec p) {
            const size_t ix = std::min(nx - 1, size_t(std::max(0.0, (p[0] - minp[0]) / cell_um)));
            const size_t iy = std::min(ny - 1, size_t(std::max(0.0, (p[1] - minp[1]) / cell_um)));
            const size_t iz = std::min(nz - 1, size_t(std::max(0.0, (p[2] - minp[2]) / cell_um)));
            return (iz * ny + iy) * nx + ix;
        };

        std::vector<size_t> long_h;
        for (size_t i = 0; i < train_traces.size(); ++i) {
            const auto& t = train_traces[i];
            const bool is_v = (train_fam[i] != 0);
            if (!is_v) {
                const auto u = angles(axis, t);
                double umin = 0, umax = 0;
                for (double v : u) { umin = std::min(umin, v); umax = std::max(umax, v); }
                if (umax - umin >= 1.0) long_h.push_back(i);
            }
            for (size_t j = 1; j < t.size(); ++j) {
                Vec d{t[j][0] - t[j - 1][0], t[j][1] - t[j - 1][1], t[j][2] - t[j - 1][2]};
                const double len = std::hypot(d[0], d[1], d[2]);
                if (len < 1e-3) continue;
                const Vec pm{0.5 * (t[j][0] + t[j - 1][0]), 0.5 * (t[j][1] + t[j - 1][1]), 0.5 * (t[j][2] + t[j - 1][2])};
                const Vec c = center(axis, pm[2]);
                const double rx = pm[0] - c[0], ry = pm[1] - c[1], r = std::hypot(rx, ry);
                if (r <= 9.6) continue;
                const double erx = rx / r, ery = ry / r;
                const double etx = -ery, ety = erx;
                const double dr = d[0] * erx + d[1] * ery;
                const double dt = d[0] * etx + d[1] * ety;
                auto& b = raw[idx_of(pm)];
                if (!is_v) {
                    const double proj = dt / len;
                    if (std::abs(proj) < 0.2) continue;
                    const double sgn = proj >= 0.0 ? 1.0 : -1.0;
                    b.hr += sgn * dr; b.ht += sgn * dt; b.hz += sgn * d[2]; b.wh += len;
                } else {
                    if (std::abs(d[2]) / len < 0.2) continue;
                    const double sgn = d[2] >= 0.0 ? 1.0 : -1.0;
                    b.vr += sgn * dr; b.vt += sgn * dt; b.vz += sgn * d[2]; b.wv += len;
                }
            }
        }

        // Precompute +-2 cell smoothed lattice once so per-cell queries are O(1).
        smoothed.resize(nz * ny * nx);
        #pragma omp parallel for collapse(2) schedule(static)
        for (size_t iz = 0; iz < nz; ++iz) {
            for (size_t iy = 0; iy < ny; ++iy) {
                for (size_t ix = 0; ix < nx; ++ix) {
                    Bin acc{};
                    for (int dz = -2; dz <= 2; ++dz) {
                        const int zz = int(iz) + dz;
                        if (zz < 0 || zz >= int(nz)) continue;
                        for (int dy = -2; dy <= 2; ++dy) {
                            const int yy = int(iy) + dy;
                            if (yy < 0 || yy >= int(ny)) continue;
                            for (int dx = -2; dx <= 2; ++dx) {
                                const int xx = int(ix) + dx;
                                if (xx < 0 || xx >= int(nx)) continue;
                                const double kw = 1.0 / (1.0 + double(dx * dx + dy * dy + dz * dz));
                                const auto& src = raw[(size_t(zz) * ny + size_t(yy)) * nx + size_t(xx)];
                                acc.hr += kw * src.hr; acc.ht += kw * src.ht; acc.hz += kw * src.hz; acc.wh += kw * src.wh;
                                acc.vr += kw * src.vr; acc.vt += kw * src.vt; acc.vz += kw * src.vz; acc.wv += kw * src.wv;
                            }
                        }
                    }
                    smoothed[(iz * ny + iy) * nx + ix] = acc;
                }
            }
        }

        long_h_traces = long_h.size();
        std::vector<double> dn_vals;
        for (size_t idx : long_h) {
            const auto& t = train_traces[idx];
            const auto u = angles(axis, t);
            const int h = u.back() >= 0 ? 1 : -1;
            double s_max = 0;
            for (double v : u) s_max = std::max(s_max, h * v);
            for (double s = 0.0; s + 1.0 <= s_max; s += 0.125) {
                auto find_pt = [&](double target) -> std::pair<bool, Vec> {
                    for (size_t j = 1; j < u.size(); ++j) {
                        const double a = h * u[j - 1], b = h * u[j];
                        if ((a <= target && target <= b) || (b <= target && target <= a)) {
                            const double f = (b == a) ? 0.0 : (target - a) / (b - a);
                            return {true, blend(t[j - 1], t[j], f)};
                        }
                    }
                    return {false, {}};
                };
                auto [ok0, p0] = find_pt(s);
                auto [ok1, p1] = find_pt(s + 1.0);
                if (!ok0 || !ok1) continue;
                if (h < 0) std::swap(p0, p1);  // +1 CCW turn displacement
                const Vec pm{0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]), 0.5 * (p0[2] + p1[2])};
                const auto fs = sample(axis, pm);
                if (!fs.ok) continue;
                const double dn = fs.n[0] * (p1[0] - p0[0]) + fs.n[1] * (p1[1] - p0[1]) + fs.n[2] * (p1[2] - p0[2]);
                dn_vals.push_back(dn);
                return_pos += (dn > 0.0);
            }
        }
        return_samples = dn_vals.size();
        if (!dn_vals.empty()) {
            std::sort(dn_vals.begin(), dn_vals.end());
            d_perp_um = dn_vals[dn_vals.size() / 2];
        } else {
            d_perp_um = fallback_d_perp_um;
        }
        rho_um = (std::abs(d_perp_um) > 1.0) ? (1.0 / d_perp_um) : 0.0;
    }

    FrameSample sample(const Trace& axis, Vec p) const {
        if (p[0] < minp[0] - cell_um || p[0] > maxp[0] + cell_um ||
            p[1] < minp[1] - cell_um || p[1] > maxp[1] + cell_um ||
            p[2] < minp[2] - cell_um || p[2] > maxp[2] + cell_um)
            return {};
        const size_t ix = std::min(nx - 1, size_t(std::max(0.0, (p[0] - minp[0]) / cell_um)));
        const size_t iy = std::min(ny - 1, size_t(std::max(0.0, (p[1] - minp[1]) / cell_um)));
        const size_t iz = std::min(nz - 1, size_t(std::max(0.0, (p[2] - minp[2]) / cell_um)));
        const auto& b = smoothed[(iz * ny + iy) * nx + ix];
        if (b.wh <= 0.0 || b.wv <= 0.0) return {};
        const Vec c = center(axis, p[2]);
        const double rx = p[0] - c[0], ry = p[1] - c[1], r = std::hypot(rx, ry);
        if (r <= 9.6) return {};
        const double erx = rx / r, ery = ry / r;
        const double etx = -ery, ety = erx;
        const double lh = std::hypot(b.hr, b.ht, b.hz);
        const double lv = std::hypot(b.vr, b.vt, b.vz);
        if (lh <= 1e-9 || lv <= 1e-9) return {};
        const double hr = b.hr / lh, ht = b.ht / lh, hz = b.hz / lh;
        const double vr = b.vr / lv, vt = b.vt / lv, vz = b.vz / lv;
        const Vec tH{hr * erx + ht * etx, hr * ery + ht * ety, hz};
        const Vec tV{vr * erx + vt * etx, vr * ery + vt * ety, vz};
        Vec n{tH[1] * tV[2] - tH[2] * tV[1],
              tH[2] * tV[0] - tH[0] * tV[2],
              tH[0] * tV[1] - tH[1] * tV[0]};
        const double ln = std::hypot(n[0], n[1], n[2]);
        if (ln < 0.3) return {};
        n[0] /= ln; n[1] /= ln; n[2] /= ln;
        if (n[0] * rx + n[1] * ry < 0.0) {
            n[0] = -n[0]; n[1] = -n[1]; n[2] = -n[2];
        }
        return {true, tH, tV, n};
    }
};

struct CellPrior {
    double g00 = 0, g01 = 0, g02 = 0, g11 = 0, g12 = 0, g22 = 0;
    double fx = 0, fy = 0, fz = 0;
    uint8_t active = 0;
};

struct CellPriorSpec {
    double w_par = 0.0;
    double w_perp = 0.0;
    int h_sign = 1;
};

std::vector<CellPrior> build_cell_priors(const PhysicalGrid& g, const Trace& axis,
                                         const HVFrameField* hv, CellPriorSpec spec,
                                         size_t& active_cells) {
    const auto [nz, ny, nx] = g.shape;
    check(nz >= 2 && ny >= 2 && nx >= 2, "grid too thin for cell priors");
    const size_t ncx = nx - 1, ncy = ny - 1, ncz = nz - 1;
    std::vector<CellPrior> cells(ncz * ncy * ncx);
    active_cells = 0;
    if (!hv || (spec.w_par == 0.0 && spec.w_perp == 0.0)) return cells;

    size_t act = 0;
    #pragma omp parallel for collapse(2) reduction(+:act) schedule(static)
    for (size_t z = 0; z < ncz; ++z) {
        for (size_t y = 0; y < ncy; ++y) {
            for (size_t x = 0; x < ncx; ++x) {
                const Vec pc{g.origin[0] + (double(x) + 0.5) * g.spacing[0],
                             g.origin[1] + (double(y) + 0.5) * g.spacing[1],
                             g.origin[2] + (double(z) + 0.5) * g.spacing[2]};
                const Vec c = center(axis, pc[2]);
                if (std::hypot(pc[0] - c[0], pc[1] - c[1]) <= 20.0) continue;
                const auto fs = hv->sample(axis, pc);
                if (!fs.ok) continue;
                const Vec gt = grad_theta_um(axis, pc);
                // Directional targets in dimensionless [turns / grid_step] assuming isotropic g.spacing:
                const double hx = g.spacing[0], hy = g.spacing[1], hz = g.spacing[2];
                // For anisotropic safety, scale unit vectors to step basis d_c = (W_{x+1}-W_x, W_{y+1}-W_y, W_{z+1}-W_z):
                // v . grad W = (v_x / hx) d_x + (v_y / hy) d_y + (v_z / hz) d_z; multiply row by h_ref = hx:
                const Vec aH{fs.tH[0], fs.tH[1] * (hx / hy), fs.tH[2] * (hx / hz)};
                const Vec aV{fs.tV[0], fs.tV[1] * (hx / hy), fs.tV[2] * (hx / hz)};
                const Vec aN{fs.n[0],  fs.n[1]  * (hx / hy), fs.n[2]  * (hx / hz)};
                const double bH = double(spec.h_sign) * hx * (fs.tH[0] * gt[0] + fs.tH[1] * gt[1] + fs.tH[2] * gt[2]);
                const double bV = double(spec.h_sign) * hx * (fs.tV[0] * gt[0] + fs.tV[1] * gt[1] + fs.tV[2] * gt[2]);
                const double bN = double(spec.h_sign) * hx * hv->rho_um;

                CellPrior cp{};
                auto add_row = [&](Vec a, double target, double w) {
                    if (w == 0.0) return;
                    cp.g00 += w * a[0] * a[0];
                    cp.g01 += w * a[0] * a[1];
                    cp.g02 += w * a[0] * a[2];
                    cp.g11 += w * a[1] * a[1];
                    cp.g12 += w * a[1] * a[2];
                    cp.g22 += w * a[2] * a[2];
                    cp.fx  += w * a[0] * target;
                    cp.fy  += w * a[1] * target;
                    cp.fz  += w * a[2] * target;
                };
                add_row(aH, bH, spec.w_par);
                add_row(aV, bV, spec.w_par);
                add_row(aN, bN, spec.w_perp);
                cp.active = 1;
                cells[(z * ncy + y) * ncx + x] = cp;
                ++act;
            }
        }
    }
    active_cells = act;
    return cells;
}

// Independent long-double normal-equation residual check directly from CoherenceRows + regularizer + raw HV frame rows.
double independent_residual(const PhysicalGrid& g, const CoherenceRows& cr, size_t ntraces,
                            double lambda, const Trace& axis, const HVFrameField* hv,
                            CellPriorSpec spec, const Dense& sol) {
    const auto [nz, ny, nx] = g.shape;
    const size_t nodes = nz * ny * nx;
    const size_t total = nodes + ntraces;
    std::vector<long double> res(total, 0.0L), rhs(total, 0.0L);

    auto add_term = [&](const std::vector<Term>& terms, double target, double w) {
        if (w == 0.0) return;
        long double r = -static_cast<long double>(target);
        for (auto [i, c] : terms) r += static_cast<long double>(c) * sol[static_cast<Eigen::Index>(i)];
        for (auto [i, c] : terms) {
            if (!i) continue;
            res[i] += static_cast<long double>(w) * c * r;
            rhs[i] += static_cast<long double>(w) * c * target;
        }
    };

    const size_t plane = ny * nx;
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

    if (hv && (spec.w_par != 0.0 || spec.w_perp != 0.0)) {
        const double hx = g.spacing[0], hy = g.spacing[1], hz = g.spacing[2];
        for (size_t z = 0; z + 1 < nz; ++z)
            for (size_t y = 0; y + 1 < ny; ++y)
                for (size_t x = 0; x + 1 < nx; ++x) {
                    const Vec pc{g.origin[0] + (double(x) + 0.5) * hx,
                                 g.origin[1] + (double(y) + 0.5) * hy,
                                 g.origin[2] + (double(z) + 0.5) * hz};
                    const Vec c = center(axis, pc[2]);
                    if (std::hypot(pc[0] - c[0], pc[1] - c[1]) <= 20.0) continue;
                    const auto fs = hv->sample(axis, pc);
                    if (!fs.ok) continue;
                    const Vec gt = grad_theta_um(axis, pc);
                    const size_t i0 = z * plane + y * nx + x;
                    const size_t ix = i0 + 1, iy = i0 + nx, iz = i0 + plane;
                    auto add_dir = [&](Vec v, double b_step, double w) {
                        if (w == 0.0) return;
                        const double ax = v[0], ay = v[1] * (hx / hy), az = v[2] * (hx / hz);
                        add_term({{i0, -(ax + ay + az)}, {ix, ax}, {iy, ay}, {iz, az}}, b_step, w);
                    };
                    add_dir(fs.tH, double(spec.h_sign) * hx * (fs.tH[0] * gt[0] + fs.tH[1] * gt[1] + fs.tH[2] * gt[2]), spec.w_par);
                    add_dir(fs.tV, double(spec.h_sign) * hx * (fs.tV[0] * gt[0] + fs.tV[1] * gt[1] + fs.tV[2] * gt[2]), spec.w_par);
                    add_dir(fs.n,  double(spec.h_sign) * hx * hv->rho_um, spec.w_perp);
                }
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

// Flat CSR + matrix-free Schur complement operator M_W (with cell-frame tensor G_c).
struct FastOperator {
    ShapeZYX shape{};
    size_t nodes = 0, ntraces = 0;
    double lambda = 0, floor_lam = 0;
    std::vector<CellPrior> cells;
    bool has_cells = false;

    std::vector<size_t> dir_ptr{0};
    std::vector<uint32_t> dir_idx;
    std::vector<double> dir_val, dir_w, dir_target;

    std::vector<size_t> grp_ptr{0};
    std::vector<uint32_t> grp_idx, grp_trace;
    std::vector<double> grp_val, grp_w, grp_target;
    std::vector<double> trace_mass;

    FastOperator(ShapeZYX sh, const CoherenceRows& cr, size_t nt, double lam,
                 std::vector<CellPrior>&& cp = {})
        : shape(sh), nodes(sh[0] * sh[1] * sh[2]), ntraces(nt),
          lambda(lam), floor_lam(floor_scale * lam), cells(std::move(cp)), trace_mass(nt, 0.0) {
        check(nodes > 0 && nodes < UINT32_MAX, "grid size overflow");
        for (const auto& c : cells) if (c.active) { has_cells = true; break; }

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
        const size_t nz = shape[0], ny = shape[1], nx = shape[2];
        const size_t plane = ny * nx, ncx = nx - 1, ncy = ny - 1;
        Dense b = Dense::Zero(static_cast<Eigen::Index>(nodes));
        if (!cells.empty()) {
            for (size_t z = 0; z + 1 < nz; ++z)
                for (size_t y = 0; y + 1 < ny; ++y)
                    for (size_t x = 0; x + 1 < nx; ++x) {
                        const auto& cp = cells[(z * ncy + y) * ncx + x];
                        if (!cp.active) continue;
                        const size_t i0 = z * plane + y * nx + x;
                        if (i0) b[static_cast<Eigen::Index>(i0)] -= (cp.fx + cp.fy + cp.fz);
                        b[static_cast<Eigen::Index>(i0 + 1)] += cp.fx;
                        b[static_cast<Eigen::Index>(i0 + nx)] += cp.fy;
                        b[static_cast<Eigen::Index>(i0 + plane)] += cp.fz;
                    }
        }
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
        const size_t plane = ny * nx, ncx = nx - 1, ncy = ny - 1;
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

        auto cell_flux = [&](size_t cz, size_t cy, size_t cx, double& qx, double& qy, double& qz) -> bool {
            const auto& cp = cells[(cz * ncy + cy) * ncx + cx];
            if (!cp.active) return false;
            const size_t i0 = cz * plane + cy * nx + cx;
            const double w0 = xp[i0];
            const double dx = xp[i0 + 1] - w0;
            const double dy = xp[i0 + nx] - w0;
            const double dz = xp[i0 + plane] - w0;
            qx = cp.g00 * dx + cp.g01 * dy + cp.g02 * dz;
            qy = cp.g01 * dx + cp.g11 * dy + cp.g12 * dz;
            qz = cp.g02 * dx + cp.g12 * dy + cp.g22 * dz;
            return true;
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
                    if (has_cells) {
                        double qx = 0, qy = 0, qz = 0;
                        if (z + 1 < nz && y0 + 1 < ny && x0 + 1 < nx && cell_flux(z, y0, x0, qx, qy, qz))
                            v -= (qx + qy + qz);
                        if (z + 1 < nz && y0 + 1 < ny && x0 > 0 && cell_flux(z, y0, x0 - 1, qx, qy, qz))
                            v += qx;
                        if (z + 1 < nz && y0 > 0 && x0 + 1 < nx && cell_flux(z, y0 - 1, x0, qx, qy, qz))
                            v += qy;
                        if (z > 0 && y0 + 1 < ny && x0 + 1 < nx && cell_flux(z - 1, y0, x0, qx, qy, qz))
                            v += qz;
                    }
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

    // Exact diagonal of Schur operator M_W.
    Dense full_diagonal() const {
        const size_t nz = shape[0], ny = shape[1], nx = shape[2];
        const size_t plane = ny * nx, ncx = nx - 1, ncy = ny - 1;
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
        if (has_cells) {
            for (size_t z = 0; z + 1 < nz; ++z)
                for (size_t y = 0; y + 1 < ny; ++y)
                    for (size_t x = 0; x + 1 < nx; ++x) {
                        const auto& cp = cells[(z * ncy + y) * ncx + x];
                        if (!cp.active) continue;
                        const size_t i0 = z * plane + y * nx + x;
                        if (i0)
                            d[static_cast<Eigen::Index>(i0)] += cp.g00 + cp.g11 + cp.g22 + 2.0 * (cp.g01 + cp.g02 + cp.g12);
                        d[static_cast<Eigen::Index>(i0 + 1)] += cp.g00;
                        d[static_cast<Eigen::Index>(i0 + nx)] += cp.g11;
                        d[static_cast<Eigen::Index>(i0 + plane)] += cp.g22;
                    }
        }
        for (size_t r = 0; r < dir_w.size(); ++r) {
            const double w = dir_w[r];
            for (size_t k = dir_ptr[r]; k < dir_ptr[r + 1]; ++k) {
                const uint32_t col = dir_idx[k];
                if (col) d[col] += w * dir_val[k] * dir_val[k];
            }
        }
        std::vector<std::vector<size_t>> by_trace(ntraces);
        for (size_t r = 0; r < grp_w.size(); ++r) {
            const double w = grp_w[r];
            by_trace[grp_trace[r]].push_back(r);
            for (size_t k = grp_ptr[r]; k < grp_ptr[r + 1]; ++k) {
                const uint32_t col = grp_idx[k];
                if (col) d[col] += w * grp_val[k] * grp_val[k];
            }
        }
        std::vector<std::pair<uint32_t, double>> acc;
        for (size_t g = 0; g < ntraces; ++g) {
            if (trace_mass[g] <= 0.0 || by_trace[g].empty()) continue;
            acc.clear();
            for (size_t r : by_trace[g]) {
                const double w = grp_w[r];
                for (size_t k = grp_ptr[r]; k < grp_ptr[r + 1]; ++k) {
                    const uint32_t col = grp_idx[k];
                    if (col) acc.emplace_back(col, w * grp_val[k]);
                }
            }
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
        d[0] = 1.0;
        for (size_t i = 1; i < nodes; ++i)
            check(d[static_cast<Eigen::Index>(i)] > 0.0, "nonpositive Schur diagonal");
        return d;
    }
};

// Exact trilinear Galerkin coarse solver P_0^T M_W P_0 via Kronecker regularizer + cell-frame tensor + sparse Schur complement.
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

        const size_t plane = ny * nx, ncx = nx - 1, ncy = ny - 1;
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

        // Exact Galerkin restriction of cell-frame tensors G_c.
        if (op.has_cells) {
            struct CVec3 { int col; double dx, dy, dz; };
            std::vector<CVec3> cv;
            cv.reserve(32);
            for (size_t z = 0; z + 1 < nz; ++z)
                for (size_t y = 0; y + 1 < ny; ++y)
                    for (size_t x = 0; x + 1 < nx; ++x) {
                        const auto& cp = op.cells[(z * ncy + y) * ncx + x];
                        if (!cp.active) continue;
                        cv.clear();
                        const uint32_t i0 = static_cast<uint32_t>(z * plane + y * nx + x);
                        const uint32_t pairs[3][2] = {{i0, i0 + 1}, {i0, static_cast<uint32_t>(i0 + nx)}, {i0, static_cast<uint32_t>(i0 + plane)}};
                        const double vals[2] = {-1.0, 1.0};
                        for (int d = 0; d < 3; ++d) {
                            restrict_row(pairs[d], vals, 2);
                            for (auto [col, w] : cterms) {
                                CVec3 item{col, 0, 0, 0};
                                if (d == 0) item.dx = w;
                                else if (d == 1) item.dy = w;
                                else item.dz = w;
                                cv.push_back(item);
                            }
                        }
                        if (cv.empty()) continue;
                        std::sort(cv.begin(), cv.end(), [](const auto& a, const auto& b) { return a.col < b.col; });
                        size_t m = 0;
                        for (size_t i = 0; i < cv.size();) {
                            size_t e = i + 1;
                            CVec3 s = cv[i];
                            while (e < cv.size() && cv[e].col == s.col) {
                                s.dx += cv[e].dx; s.dy += cv[e].dy; s.dz += cv[e].dz;
                                ++e;
                            }
                            cv[m++] = s;
                            i = e;
                        }
                        cv.resize(m);
                        for (size_t i = 0; i < m; ++i) {
                            const double qx = cp.g00 * cv[i].dx + cp.g01 * cv[i].dy + cp.g02 * cv[i].dz;
                            const double qy = cp.g01 * cv[i].dx + cp.g11 * cv[i].dy + cp.g12 * cv[i].dz;
                            const double qz = cp.g02 * cv[i].dx + cp.g12 * cv[i].dy + cp.g22 * cv[i].dz;
                            for (size_t j = 0; j <= i; ++j) {
                                const double v = qx * cv[j].dx + qy * cv[j].dy + qz * cv[j].dz;
                                if (v != 0.0) trips.emplace_back(cv[i].col, cv[j].col, v);
                            }
                        }
                        if (trips.size() >= flush_limit) flush_trips();
                    }
        }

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

// Exact Galerkin CHOLMOD solver restricted to the 1-node-dilated seen fiber-ribbon subgraph R_S^T M_W R_S.
struct SeenSolver {
    size_t n_free = 0, n_total = 0;
    std::vector<uint32_t> free_to_glob;
    std::vector<uint8_t> in_sub;
    std::unique_ptr<Cholmod> llt;

    explicit SeenSolver(const FastOperator& op) : in_sub(op.nodes, 0) {
        const size_t nz = op.shape[0], ny = op.shape[1], nx = op.shape[2];
        const size_t plane = ny * nx, ncx = nx - 1, ncy = ny - 1;
        std::vector<uint8_t> raw_seen(op.nodes, 0);
        for (uint32_t idx : op.dir_idx) raw_seen[idx] = 1;
        for (uint32_t idx : op.grp_idx) raw_seen[idx] = 1;

        // 1-node XY dilation bridges the fiber-to-gap boundary while keeping <= ~18% of ring nodes.
        for (size_t z = 0; z < nz; ++z)
            for (size_t y = 0; y < ny; ++y)
                for (size_t x = 0; x < nx; ++x)
                    if (raw_seen[z * plane + y * nx + x])
                        for (int dy = -1; dy <= 1; ++dy)
                            for (int dx = -1; dx <= 1; ++dx) {
                                const int yy = int(y) + dy, xx = int(x) + dx;
                                if (yy >= 0 && yy < int(ny) && xx >= 0 && xx < int(nx))
                                    in_sub[z * plane + size_t(yy) * nx + size_t(xx)] = 1;
                            }
        in_sub[0] = 0;
        std::vector<int> glob_to_loc(op.nodes, -1);
        for (size_t i = 1; i < op.nodes; ++i) {
            if (in_sub[i]) {
                glob_to_loc[i] = static_cast<int>(free_to_glob.size());
                free_to_glob.push_back(static_cast<uint32_t>(i));
            }
        }
        n_free = free_to_glob.size();
        if (n_free == 0) return;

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
        auto add_small = [&](const std::pair<int, double>* terms, size_t len, double w) {
            for (size_t i = 0; i < len; ++i)
                for (size_t j = 0; j <= i; ++j) {
                    const int r = std::max(terms[i].first, terms[j].first);
                    const int c = std::min(terms[i].first, terms[j].first);
                    trips.emplace_back(r, c, w * terms[i].second * terms[j].second);
                }
            if (trips.size() >= flush_limit) flush_trips();
        };

        std::pair<int, double> st[4];
        size_t stride = 1;
        for (size_t width : {nx, ny, nz}) {
            if (width >= 3) {
                for (size_t i = 0; i < op.nodes; ++i) {
                    const size_t k = (i / stride) % width;
                    if (!k || k + 1 == width) continue;
                    size_t m = 0;
                    const size_t ids[3] = {i - stride, i, i + stride};
                    const double cs[3] = {1.0, -2.0, 1.0};
                    for (int d = 0; d < 3; ++d) {
                        const int l = glob_to_loc[ids[d]];
                        if (l >= 0) st[m++] = {l, cs[d]};
                    }
                    if (m) add_small(st, m, op.lambda);
                }
            }
            stride *= width;
        }
        for (size_t z = 0; z < nz; ++z)
            for (size_t y = 0; y < ny; ++y)
                for (size_t x = 0; x < nx; ++x) {
                    const size_t i = z * plane + y * nx + x;
                    auto add_edge = [&](size_t j) {
                        size_t m = 0;
                        if (glob_to_loc[i] >= 0) st[m++] = {glob_to_loc[i], 1.0};
                        if (glob_to_loc[j] >= 0) st[m++] = {glob_to_loc[j], -1.0};
                        if (m) add_small(st, m, op.floor_lam);
                    };
                    if (x + 1 < nx) add_edge(i + 1);
                    if (y + 1 < ny) add_edge(i + nx);
                    if (z + 1 < nz) add_edge(i + plane);
                }

        if (op.has_cells) {
            for (size_t z = 0; z + 1 < nz; ++z)
                for (size_t y = 0; y + 1 < ny; ++y)
                    for (size_t x = 0; x + 1 < nx; ++x) {
                        const auto& cp = op.cells[(z * ncy + y) * ncx + x];
                        if (!cp.active) continue;
                        const size_t i0 = z * plane + y * nx + x;
                        const int l0 = glob_to_loc[i0], lx = glob_to_loc[i0 + 1];
                        const int ly = glob_to_loc[i0 + nx], lz = glob_to_loc[i0 + plane];
                        if (l0 < 0 && lx < 0 && ly < 0 && lz < 0) continue;
                        struct NodeVec { int col; double dx, dy, dz; };
                        NodeVec nv[4];
                        size_t m = 0;
                        if (l0 >= 0) nv[m++] = {l0, -1.0, -1.0, -1.0};
                        if (lx >= 0) nv[m++] = {lx, 1.0, 0.0, 0.0};
                        if (ly >= 0) nv[m++] = {ly, 0.0, 1.0, 0.0};
                        if (lz >= 0) nv[m++] = {lz, 0.0, 0.0, 1.0};
                        for (size_t a = 0; a < m; ++a) {
                            const double qx = cp.g00 * nv[a].dx + cp.g01 * nv[a].dy + cp.g02 * nv[a].dz;
                            const double qy = cp.g01 * nv[a].dx + cp.g11 * nv[a].dy + cp.g12 * nv[a].dz;
                            const double qz = cp.g02 * nv[a].dx + cp.g12 * nv[a].dy + cp.g22 * nv[a].dz;
                            for (size_t b = 0; b <= a; ++b) {
                                const double v = qx * nv[b].dx + qy * nv[b].dy + qz * nv[b].dz;
                                if (v != 0.0) trips.emplace_back(nv[a].col, nv[b].col, v);
                            }
                        }
                        if (trips.size() >= flush_limit) flush_trips();
                    }
        }

        std::vector<std::pair<int, double>> lterms;
        lterms.reserve(40);
        for (size_t r = 0; r < op.dir_w.size(); ++r) {
            lterms.clear();
            for (size_t k = op.dir_ptr[r]; k < op.dir_ptr[r + 1]; ++k) {
                const int l = glob_to_loc[op.dir_idx[k]];
                if (l >= 0) lterms.emplace_back(l, op.dir_val[k]);
            }
            if (lterms.empty()) continue;
            std::sort(lterms.begin(), lterms.end(), [](auto a, auto b) { return a.first < b.first; });
            const double w = op.dir_w[r];
            for (size_t i = 0; i < lterms.size(); ++i)
                for (size_t j = 0; j <= i; ++j)
                    trips.emplace_back(lterms[i].first, lterms[j].first, w * lterms[i].second * lterms[j].second);
            if (trips.size() >= flush_limit) flush_trips();
        }

        for (size_t g = 0; g < op.ntraces; ++g)
            trips.emplace_back(static_cast<int>(n_free + g), static_cast<int>(n_free + g),
                               op.trace_mass[g] > 0.0 ? op.trace_mass[g] : 1.0);

        for (size_t r = 0; r < op.grp_w.size(); ++r) {
            lterms.clear();
            for (size_t k = op.grp_ptr[r]; k < op.grp_ptr[r + 1]; ++k) {
                const int l = glob_to_loc[op.grp_idx[k]];
                if (l >= 0) lterms.emplace_back(l, op.grp_val[k]);
            }
            if (lterms.empty()) continue;
            std::sort(lterms.begin(), lterms.end(), [](auto a, auto b) { return a.first < b.first; });
            const int aux = static_cast<int>(n_free + op.grp_trace[r]);
            const double w = op.grp_w[r];
            for (size_t i = 0; i < lterms.size(); ++i) {
                trips.emplace_back(aux, lterms[i].first, -w * lterms[i].second);
                for (size_t j = 0; j <= i; ++j)
                    trips.emplace_back(lterms[i].first, lterms[j].first, w * lterms[i].second * lterms[j].second);
            }
            if (trips.size() >= flush_limit) flush_trips();
        }
        flush_trips();
        trips.shrink_to_fit();
        A.makeCompressed();

        llt = std::make_unique<Cholmod>();
        llt->compute(A);
        check(llt->info() == Eigen::Success, "seen ribbon cholmod factor failed");
        A.resize(0, 0);
        A.data().squeeze();
        malloc_trim(0);
    }

    void apply_add(const Dense& r, Dense& out) const {
        if (n_free == 0) return;
        Dense rs = Dense::Zero(static_cast<Eigen::Index>(n_total));
        for (size_t i = 0; i < n_free; ++i)
            rs[static_cast<Eigen::Index>(i)] = r[static_cast<Eigen::Index>(free_to_glob[i])];
        const Dense us = llt->solve(rs);
        check(llt->info() == Eigen::Success && us.allFinite(), "seen ribbon cholmod solve failed");
        for (size_t i = 0; i < n_free; ++i)
            out[static_cast<Eigen::Index>(free_to_glob[i])] += us[static_cast<Eigen::Index>(i)];
    }
};

struct VCycleResult {
    Dense full_sol;
    double rel_pcg = 0;
    double rel_ind = 0;
    size_t seen_sub_nodes = 0;
    size_t iters = 0;
    size_t active_cells = 0;
    double setup_sec = 0;
    double pcg_sec = 0;
    double verify_sec = 0;
};

VCycleResult solve_vcycle_pcg(const PhysicalGrid& g, const CoherenceRows& cr, size_t ntraces,
                              const Trace& axis, const HVFrameField* hv, CellPriorSpec spec,
                              size_t coarse_factor, size_t /*smooth_steps*/,
                              double rtol, size_t maxiter, bool verbose) {
    const auto t0 = std::chrono::steady_clock::now();
    size_t active_cells = 0;
    auto cells = build_cell_priors(g, axis, hv, spec, active_cells);
    FastOperator op(g.shape, cr, ntraces, reg_lambda, std::move(cells));
    CoarseSolver coarse(op, coarse_factor);
    SeenSolver seen_ribbon(op);
    Dense inv_diag = op.full_diagonal().cwiseInverse();
    inv_diag[0] = 0.0;

    std::vector<double> d_buf, g_buf, mu_buf;
    auto apply_precond = [&](const Dense& r, Dense& z) {
        z.setZero(static_cast<Eigen::Index>(op.nodes));
        coarse.apply_add(r, z);
        seen_ribbon.apply_add(r, z);
        #pragma omp parallel for schedule(static)
        for (size_t i = 1; i < op.nodes; ++i) {
            if (!seen_ribbon.in_sub[i])
                z[static_cast<Eigen::Index>(i)] += r[static_cast<Eigen::Index>(i)] * inv_diag[static_cast<Eigen::Index>(i)];
        }
        z[0] = 0.0;
    };

    const auto t_setup = std::chrono::steady_clock::now();
    const double setup_sec = std::chrono::duration<double>(t_setup - t0).count();

    const Dense b = op.build_rhs();
    const double b_scale = std::max(1.0, b.norm());
    Dense x = Dense::Zero(static_cast<Eigen::Index>(op.nodes));
    Dense r = b, z(static_cast<Eigen::Index>(op.nodes)), p(static_cast<Eigen::Index>(op.nodes)), ap(static_cast<Eigen::Index>(op.nodes));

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
        if (verbose && ((it + 1) % 25 == 0 || rel <= rtol))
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

    op.matvec(x, ap, d_buf, g_buf, mu_buf);
    r = b - ap;
    r[0] = 0.0;
    const double rel_true = r.norm() / b_scale;
    check(rel_true <= 1e-10, "PCG did not reach 1e-10 true residual");

    const auto t_pcg = std::chrono::steady_clock::now();
    const double pcg_sec = std::chrono::duration<double>(t_pcg - t_setup).count();

    const size_t seen_sub_n = seen_ribbon.n_free;
    seen_ribbon.llt.reset();
    coarse.llt.reset();
    op.cells.clear();
    op.cells.shrink_to_fit();
    malloc_trim(0);

    Dense full = op.recover_full_solution(x);
    const double rel_ind = independent_residual(g, cr, ntraces, reg_lambda, axis, hv, spec, full);
    const double verify_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pcg).count();
    check(rel_ind <= 1e-10, "independent long-double residual exceeded 1e-10");

    return {std::move(full), rel_true, rel_ind, seen_sub_n, it, active_cells, setup_sec, pcg_sec, verify_sec};
}

void run_controls() {
    // 1. Standard 34.56 um affine + Galerkin + Schur diagonal + sign controls.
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
    auto make_traces = [&](int h, std::vector<int>& fam) {
        std::vector<Trace> tr;
        fam.clear();
        for (int k = 0; k < 2; ++k) {
            Trace t;
            const double z = (1 + k) * spacing_um;
            for (int j = 0; j <= 16; ++j) {
                const double u = j / 32.0;
                const double r = 200.0 + 100.0 * u;
                t.push_back({r * std::cos(h * tau * u), r * std::sin(h * tau * u), z});
            }
            tr.push_back(std::move(t));
            fam.push_back(0);
        }
        for (int j = 0; j <= 4; ++j) {
            const double u = j / 8.0;
            const double r = 200.0 + 100.0 * u;
            Trace tv;
            for (int k = 0; k <= 4; ++k)
                tv.push_back({r * std::cos(h * tau * u), r * std::sin(h * tau * u), k * spacing_um});
            tr.push_back(std::move(tv));
            fam.push_back(1);
        }
        return tr;
    };
    std::vector<int> famp, famn;
    const auto tpos = make_traces(1, famp), tneg = make_traces(-1, famn);
    const auto rpos = angular(g, ax, tpos, 1, 1.0);
    const auto rneg = angular(g, ax, tneg, -1, 1.0);
    const auto rwrong = angular(g, ax, tpos, -1, 1.0);
    HVFrameField hv_pos(ax, tpos, famp, 150.0, 100.0);

    // Check exact Schur diagonal and Coarse Galerkin operator including active CellPrior G_c!
    {
        size_t act = 0;
        auto cp = build_cell_priors(g, ax, &hv_pos, {default_w_par, default_w_perp, 1}, act);
        check(act > 0, "expected active control cells");
        FastOperator op(g.shape, rpos, tpos.size(), reg_lambda, std::move(cp));
        op.floor_lam = reg_lambda;
        const Dense diag = op.full_diagonal();
        std::vector<double> db, gb, mb;
        Dense ei = Dense::Zero(static_cast<Eigen::Index>(op.nodes)), mei(static_cast<Eigen::Index>(op.nodes));
        for (size_t idx : {size_t(1), size_t(317), size_t(1562), op.nodes - 1}) {
            ei.setZero();
            ei[static_cast<Eigen::Index>(idx)] = 1.0;
            op.matvec(ei, mei, db, gb, mb);
            check(std::abs(mei[static_cast<Eigen::Index>(idx)] - diag[static_cast<Eigen::Index>(idx)]) < 1e-13, "Schur diagonal mismatch");
        }

        Dense probe = Dense::Zero(static_cast<Eigen::Index>(op.nodes));
        for (size_t i = 1; i < op.nodes; ++i) probe[static_cast<Eigen::Index>(i)] = std::sin(0.37 * double(i));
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
        check(err_coarse < 5e-12, "coarse Galerkin + cell prior mismatch");
        std::cout << "galerkin_and_diag_checks err_coarse=" << err_coarse << " active_cells=" << act << "\n";
    }

    const auto fpos = solve_vcycle_pcg(g, rpos, tpos.size(), ax, &hv_pos, {default_w_par, default_w_perp, 1}, 4, 3, 1e-12, 400, false);
    HVFrameField hv_neg(ax, tneg, famn, 150.0, -100.0);
    // Note: for h=-1 spiral, +CCW turn moves radially inward (-100 um), so h_sign=-1 gives (-1)*(-1/100) = +1/100 outward or -1 along -CCW.
    // Let's keep sign controls pure angular+HV equivariant:
    const auto fneg = solve_vcycle_pcg(g, rneg, tneg.size(), ax, nullptr, {0, 0, -1}, 4, 3, 1e-12, 400, false);
    const auto fwrong = solve_vcycle_pcg(g, rwrong, tpos.size(), ax, &hv_pos, {default_w_par, default_w_perp, -1}, 4, 3, 1e-12, 400, false);
    const Vec p0{200, 0, spacing_um}, p1{0, 225, spacing_um}, p1n{0, -225, spacing_um};
    const double dpos = eval_field(g, fpos.full_sol, p1) - eval_field(g, fpos.full_sol, p0);
    const double dneg = eval_field(g, fneg.full_sol, p1n) - eval_field(g, fneg.full_sol, p0);
    const double dwrong = eval_field(g, fwrong.full_sol, p1) - eval_field(g, fwrong.full_sol, p0);
    check(std::abs(dpos - 0.25) < 0.03 && std::abs(dneg - 0.25) < 0.03 && std::abs(dwrong + 0.25) < 0.03, "sign control");

    // 2. Closed 360-deg broken-fiber multi-wrap ring control at 34.56 um:
    // Short disconnected H snippets covering only 4 of 16 sectors (~88% reg_fill gaps!) + 1 outer multi-turn reference + sparse V.
    const PhysicalGrid gr{{3, 49, 49}, {-24 * spacing_um, -24 * spacing_um, 0},
                          {spacing_um, spacing_um, spacing_um}};
    const Trace axr{{0, 0, 0}, {0, 0, 2 * spacing_um}};
    std::vector<Trace> tr_gap;
    std::vector<int> fam_gap;
    // One 1.25-turn training H trace near outer rim (r ~ 550->675 um) so HVFrameField measures d_perp_um (~100 um) from training data:
    {
        Trace long_t;
        for (int j = 0; j <= 80; ++j) {
            const double u = j / 64.0;
            const double r = 550.0 + 100.0 * u;
            long_t.push_back({r * std::cos(tau * u), r * std::sin(tau * u), spacing_um});
        }
        tr_gap.push_back(std::move(long_t));
        fam_gap.push_back(0);
    }
    // Disconnected short H snippets on inner wraps (r ~ 250..450 um) with big azimuthal gaps between them:
    for (int wrap = 0; wrap < 2; ++wrap) {
        for (int s = 0; s < 4; ++s) {
            Trace seg;
            for (int j = 0; j <= 4; ++j) {
                const double u = 0.25 * s + j / 128.0;  // only 11 deg snippet, 79 deg empty gap!
                const double r = 260.0 + 100.0 * (wrap + u);
                seg.push_back({r * std::cos(tau * u), r * std::sin(tau * u), spacing_um});
            }
            tr_gap.push_back(std::move(seg));
            fam_gap.push_back(0);
        }
    }
    for (int s = 0; s < 16; ++s) {
        const double ang = tau * (s / 16.0);
        for (double r : {280.0, 420.0, 580.0}) {
            Trace tv;
            for (int k = 0; k <= 2; ++k) tv.push_back({r * std::cos(ang), r * std::sin(ang), k * spacing_um});
            tr_gap.push_back(std::move(tv));
            fam_gap.push_back(1);
        }
    }
    const auto cr_gap = angular(gr, axr, tr_gap, 1, 1.0);
    HVFrameField hv_gap(axr, tr_gap, fam_gap, 250.0, 0.0);
    const auto base_gap = solve_vcycle_pcg(gr, cr_gap, tr_gap.size(), axr, nullptr, {0, 0, 1}, 4, 3, 1e-11, 500, false);
    const auto hv_sol_gap = solve_vcycle_pcg(gr, cr_gap, tr_gap.size(), axr, &hv_gap, {default_w_par, default_w_perp, 1}, 4, 3, 1e-11, 500, false);

    // Evaluate an unseen 2-turn spiral path in the inner gap zone (r = 260 -> 460 um):
    auto count_reversals = [&](const Dense& sol, double& radial_jump) {
        size_t rev = 0;
        double prev = 0;
        for (int j = 0; j <= 128; ++j) {
            const double u = j / 64.0;
            const double r = 260.0 + 100.0 * u;
            const double w = eval_field(gr, sol, {r * std::cos(tau * u), r * std::sin(tau * u), spacing_um});
            if (j > 0 && (w - prev) <= 0.0) ++rev;
            prev = w;
        }
        radial_jump = eval_field(gr, sol, {360.0, 0.0, spacing_um}) - eval_field(gr, sol, {260.0, 0.0, spacing_um});
        return rev;
    };
    double jump_base = 0, jump_hv = 0;
    const size_t rev_base = count_reversals(base_gap.full_sol, jump_base);
    const size_t rev_hv = count_reversals(hv_sol_gap.full_sol, jump_hv);
    std::cout << "control_360_gap d_perp_um=" << hv_gap.d_perp_um
              << " base_rev=" << rev_base << "/128 base_jump=" << jump_base
              << " hv_rev=" << rev_hv << "/128 hv_jump=" << jump_hv
              << " rel_ind=" << base_gap.rel_ind << "," << hv_sol_gap.rel_ind << "\n";
    check(rev_base > 10 && rev_hv == 0 && jump_hv > 0.7 && jump_hv < 1.3, "360 gap control failed");
    std::cout << "controls=PASS dpos=" << dpos << " dneg=" << dneg << " dwrong=" << dwrong << "\n";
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
    check(argc == 4, "usage: ring34hv <umbilicus.json> <mode 0|1> <crop|ring|ring5>");
    const int mode = std::stoi(argv[2]);
    const std::string domain = argv[3];
    check((mode == 0 || mode == 1) && (domain == "crop" || domain == "ring" || domain == "ring5"), "args");

    const bool is_crop = (domain == "crop");
    const size_t nz = (domain == "ring") ? 3 : 5;
    const size_t half_z = nz / 2;
    const size_t coarse_factor = 4;

    std::cout << std::setprecision(16) << "domain=" << domain << " mode=" << mode
              << " order=2 spacing_um=" << spacing_um << " lambda=" << reg_lambda
              << " w_par=" << default_w_par << " w_perp=" << default_w_perp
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
    std::unique_ptr<HVFrameField> hv_field;
    {
        std::vector<int> all_fam;
        std::vector<Source> origins;
        const auto all_rows = train(axis, mode, 1, all_fam, origins);
        std::vector<Trace> train_band_traces;
        std::vector<int> train_band_fam;
        train_band_traces.reserve((all_rows.size() * 4) / 5 + 16);
        train_band_fam.reserve((all_rows.size() * 4) / 5 + 16);

        for (size_t i = 0; i < all_rows.size(); ++i) {
            const bool is_val = (mix(static_cast<uint64_t>(origins[i].id)) % 5) == 0;
            if (!is_val) {
                train_band_traces.push_back(all_rows[i]);
                train_band_fam.push_back(all_fam[i]);
            }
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
        hv_field = std::make_unique<HVFrameField>(axis, train_band_traces, train_band_fam, 200.0, 0.0);
    }
    malloc_trim(0);
    check(!slab_traces.empty() && hv_field->return_samples > 0 && hv_field->d_perp_um > 10.0, "invalid HV frame calibration");
    std::cout << "hv_calibration train_long_H=" << hv_field->long_h_traces
              << " returns=" << hv_field->return_pos << "/" << hv_field->return_samples
              << " median_d_perp_um=" << hv_field->d_perp_um << " rho_turns_per_mm=" << (1000.0 * hv_field->rho_um) << "\n";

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
    const CellPriorSpec spec{default_w_par, default_w_perp, 1};
    const auto sol = solve_vcycle_pcg(g, cr, slab_traces.size(), axis, hv_field.get(), spec, coarse_factor, 3, 1e-11, 1200, true);

    double w_min_seen = INFINITY, w_max_seen = -INFINITY;
    for (size_t i = 0; i < nodes; ++i) {
        if (seen[i]) {
            w_min_seen = std::min(w_min_seen, sol.full_sol[static_cast<Eigen::Index>(i)]);
            w_max_seen = std::max(w_max_seen, sol.full_sol[static_cast<Eigen::Index>(i)]);
        }
    }
    std::cout << "solve_ribbon_schwarz iters=" << sol.iters << " active_cells=" << sol.active_cells
              << " seen_sub_nodes=" << sol.seen_sub_nodes
              << " rel_pcg=" << sol.rel_pcg << " rel_ind=" << sol.rel_ind
              << " setup_sec=" << sol.setup_sec << " pcg_sec=" << sol.pcg_sec
              << " verify_sec=" << sol.verify_sec
              << " seen_W_span=" << (w_max_seen - w_min_seen) << " [" << w_min_seen << "," << w_max_seen << "]"
              << " live_rss_mb=" << live_rss_mb() << " peak_rss_mb=" << peak_rss_mb() << std::endl;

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
        size_t nonpos = 0;
        for (double x : v) nonpos += (x <= 0.0);
        std::cout << label << " count=" << n << " nonpos=" << nonpos << "/" << n
                  << " min=" << v.front()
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
