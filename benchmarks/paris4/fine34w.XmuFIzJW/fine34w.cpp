#include "arc.hpp"
#include <Eigen/CholmodSupport>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {
constexpr double spacing_um = 34.56;
constexpr double reg_lambda = 1e-4;

double eval_field(const PhysicalGrid& g, const Dense& x, Vec p) {
    double v = 0;
    for (auto [i, w] : basis(g, p)) v += w * x[static_cast<Eigen::Index>(i)];
    return v;
}

struct ExactResult {
    Dense x;
    double rel_matrix = 0;
    double rel_independent = 0;
    size_t nnz = 0;
};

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
    if (order == 1) {
        for (size_t z = 0; z < nz; ++z)
            for (size_t y = 0; y < ny; ++y)
                for (size_t x = 0; x < nx; ++x) {
                    const size_t i = z * plane + y * nx + x;
                    if (x + 1 < nx) add_term({{i, 1.0}, {i + 1, -1.0}}, 0.0, lambda);
                    if (y + 1 < ny) add_term({{i, 1.0}, {i + nx, -1.0}}, 0.0, lambda);
                    if (z + 1 < nz) add_term({{i, 1.0}, {i + plane, -1.0}}, 0.0, lambda);
                }
    } else {
        size_t stride = 1;
        for (size_t width : {nx, ny, nz}) {
            for (size_t i = 0; i < nodes; ++i) {
                const size_t k = (i / stride) % width;
                if (!k || k + 1 == width) continue;
                add_term({{i - stride, 1.0}, {i, -2.0}, {i + stride, 1.0}}, 0.0, lambda);
            }
            stride *= width;
        }
        // Tiny first-order floor (1e-10 * lambda) keeps pure-affine nullspace modes nonsingular on disconnected air corners.
        const double floor_lam = 1e-10 * lambda;
        for (size_t z = 0; z < nz; ++z)
            for (size_t y = 0; y < ny; ++y)
                for (size_t x = 0; x < nx; ++x) {
                    const size_t i = z * plane + y * nx + x;
                    if (x + 1 < nx) add_term({{i, 1.0}, {i + 1, -1.0}}, 0.0, floor_lam);
                    if (y + 1 < ny) add_term({{i, 1.0}, {i + nx, -1.0}}, 0.0, floor_lam);
                    if (z + 1 < nz) add_term({{i, 1.0}, {i + plane, -1.0}}, 0.0, floor_lam);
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

ExactResult solve_cholmod(const PhysicalGrid& g, const CoherenceRows& cr, size_t ntraces,
                          double lambda, int order) {
    check(order == 1 || order == 2, "reg order");
    const auto [nz, ny, nx] = g.shape;
    const size_t nodes = nz * ny * nx;
    System s(nodes + ntraces);
    const size_t plane = ny * nx;
    if (order == 1) {
        for (size_t z = 0; z < nz; ++z)
            for (size_t y = 0; y < ny; ++y)
                for (size_t x = 0; x < nx; ++x) {
                    const size_t i = z * plane + y * nx + x;
                    if (x + 1 < nx) s.add({{i, 1.0}, {i + 1, -1.0}}, 0.0, lambda);
                    if (y + 1 < ny) s.add({{i, 1.0}, {i + nx, -1.0}}, 0.0, lambda);
                    if (z + 1 < nz) s.add({{i, 1.0}, {i + plane, -1.0}}, 0.0, lambda);
                }
    } else {
        size_t stride = 1;
        for (size_t width : {nx, ny, nz}) {
            for (size_t i = 0; i < nodes; ++i) {
                const size_t k = (i / stride) % width;
                if (!k || k + 1 == width) continue;
                s.add({{i - stride, 1.0}, {i, -2.0}, {i + stride, 1.0}}, 0.0, lambda);
            }
            stride *= width;
        }
        const double floor_lam = 1e-10 * lambda;
        for (size_t z = 0; z < nz; ++z)
            for (size_t y = 0; y < ny; ++y)
                for (size_t x = 0; x < nx; ++x) {
                    const size_t i = z * plane + y * nx + x;
                    if (x + 1 < nx) s.add({{i, 1.0}, {i + 1, -1.0}}, 0.0, floor_lam);
                    if (y + 1 < ny) s.add({{i, 1.0}, {i + nx, -1.0}}, 0.0, floor_lam);
                    if (z + 1 < nz) s.add({{i, 1.0}, {i + plane, -1.0}}, 0.0, floor_lam);
                }
    }
    append(s, cr, ntraces, 0);
    Matrix A = s.matrix();
    Eigen::CholmodSupernodalLLT<Matrix> llt;
    llt.compute(A);
    check(llt.info() == Eigen::Success, "cholmod factor failed");
    Dense sol = llt.solve(s.rhs);
    check(llt.info() == Eigen::Success && sol.allFinite(), "cholmod solve failed");
    const Dense res = A.selfadjointView<Eigen::Lower>() * sol - s.rhs;
    const double scale = std::max(1.0, s.rhs.norm());
    const double rel_m = res.norm() / scale;
    const double rel_i = independent_residual(g, cr, ntraces, lambda, order, sol);
    check(rel_m <= 1e-10 && rel_i <= 1e-10, "cholmod residual");
    return {std::move(sol), rel_m, rel_i, static_cast<size_t>(A.nonZeros())};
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
    for (int order : {1, 2}) {
        const auto fpos = solve_cholmod(g, angular(g, ax, tpos, 1, 1.0), tpos.size(), reg_lambda, order);
        const auto fneg = solve_cholmod(g, angular(g, ax, tneg, -1, 1.0), tneg.size(), reg_lambda, order);
        const double dpos = eval_field(g, fpos.x, {0, 220, spacing_um}) - eval_field(g, fpos.x, {200, 0, spacing_um});
        const double dneg = eval_field(g, fneg.x, {0, -220, spacing_um}) - eval_field(g, fneg.x, {200, 0, spacing_um});
        check(std::abs(dpos - 0.25) < 0.02 && std::abs(dneg - 0.25) < 0.02, "34.56 sign control");
        const auto fwrong = solve_cholmod(g, angular(g, ax, tpos, -1, 1.0), tpos.size(), reg_lambda, order);
        const double dwrong = eval_field(g, fwrong.x, {0, 220, spacing_um}) - eval_field(g, fwrong.x, {200, 0, spacing_um});
        check(std::abs(dwrong + 0.25) < 0.02, "34.56 negative sign control");
        std::cout << "control order=" << order << " rel_ind=" << fpos.rel_independent << ","
                  << fneg.rel_independent << " dpos=" << dpos << " dneg=" << dneg << " dwrong=" << dwrong << "\n";
    }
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
    check(argc == 4, "axis mode order");
    const int mode = std::stoi(argv[2]);
    const int order = std::stoi(argv[3]);
    check((mode == 0 || mode == 1) && (order == 1 || order == 2), "args");
    std::cout << std::setprecision(16) << "mode=" << mode << " order=" << order
              << " spacing_um=" << spacing_um << " lambda=" << reg_lambda << "\n";

    const auto axis = umbilicus(argv[1]);
    const double zmid = 0.5 * (lo + high);
    const double zlo = zmid - 2 * spacing_um;
    const double zhi = zmid + 2 * spacing_um;
    const double xlo = 47500.0, xhi = 57500.0;
    const double ylo = 27500.0, yhi = 37500.0;

    std::vector<int> all_fam;
    std::vector<Source> origins;
    const auto all_rows = train(axis, mode, 1, all_fam, origins);

    std::vector<Trace> slab_traces, raw_val_traces;
    std::vector<int> slab_fam, raw_val_fam;
    Vec minp{1e30, 1e30, 1e30}, maxp{-1e30, -1e30, -1e30};
    size_t slab_verts = 0;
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
    check(!slab_traces.empty(), "empty slab");

    // Bounding box strictly from training traces only.
    const double ox = std::floor(minp[0] / spacing_um) * spacing_um - 2 * spacing_um;
    const double oy = std::floor(minp[1] / spacing_um) * spacing_um - 2 * spacing_um;
    const size_t nx = size_t(std::ceil((maxp[0] - ox) / spacing_um)) + 3;
    const size_t ny = size_t(std::ceil((maxp[1] - oy) / spacing_um)) + 3;
    const size_t nz = 5;
    const PhysicalGrid g{{nz, ny, nx}, {ox, oy, zlo}, {spacing_um, spacing_um, spacing_um}};
    const size_t nodes = nz * ny * nx;
    std::cout << "shape=" << nz << "x" << ny << "x" << nx << " nodes=" << nodes
              << " train_traces=" << slab_traces.size() << " train_verts=" << slab_verts << std::endl;

    std::vector<bool> seen(nodes, false);
    for (const auto& t : slab_traces)
        for (auto p : t)
            for (auto [idx, w] : basis(g, p)) seen.at(idx) = true;
    size_t seen_count = 0;
    for (bool b : seen) seen_count += b;
    std::cout << "seen_coeffs=" << seen_count << " frac=" << double(seen_count) / nodes << std::endl;

    const auto cr = angular(g, axis, slab_traces, 1, 1.0);
    const auto sol = solve_cholmod(g, cr, slab_traces.size(), reg_lambda, order);
    std::cout << "solve_cholmod rel_matrix=" << sol.rel_matrix
              << " rel_ind=" << sol.rel_independent << " nnz=" << sol.nnz << std::endl;

    // Filter validation traces strictly to interior of training-defined grid g.
    std::vector<Trace> val_traces;
    std::vector<int> val_fam;
    for (size_t i = 0; i < raw_val_traces.size(); ++i) {
        Trace seg;
        auto flush = [&] {
            if (seg.size() >= 2) {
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
                w += wt * sol.x[static_cast<Eigen::Index>(col)];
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
              << " V_pts=" << vv_pts << " V_sup=" << vv_sup << " V_fill=" << (vv_pts - vv_sup) << "\n";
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

    // Read-only stratified evaluation on reserved held.bin segments inside this 360-deg Z-slab.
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
                        w += wt * sol.x[static_cast<Eigen::Index>(col)];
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
    std::cout << "held_slab segs=" << h_segs << " pts=" << h_pts << " strict_sup=" << h_sup
              << " reg_fill=" << (h_pts - h_sup) << " status=" << (h_sup == 0 ? "ABSTAIN_REG_FILL_ONLY" : "MIXED")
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
