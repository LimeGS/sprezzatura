#include "arc.hpp"
#include <Eigen/CholmodSupport>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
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
    double rel = 0;
    size_t nnz = 0;
};

ExactResult solve_cholmod(const PhysicalGrid& g, const CoherenceRows& cr, size_t ntraces, double lambda) {
    const auto [nz, ny, nx] = g.shape;
    const size_t nodes = nz * ny * nx;
    System s(nodes + ntraces);
    const size_t plane = ny * nx;
    for (size_t z = 0; z < nz; ++z)
        for (size_t y = 0; y < ny; ++y)
            for (size_t x = 0; x < nx; ++x) {
                const size_t i = z * plane + y * nx + x;
                if (x + 1 < nx) s.add({{i, 1.0}, {i + 1, -1.0}}, 0.0, lambda);
                if (y + 1 < ny) s.add({{i, 1.0}, {i + nx, -1.0}}, 0.0, lambda);
                if (z + 1 < nz) s.add({{i, 1.0}, {i + plane, -1.0}}, 0.0, lambda);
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
    const double rel = res.norm() / scale;
    check(rel <= 1e-10, "cholmod residual");
    return {std::move(sol), rel, static_cast<size_t>(A.nonZeros())};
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
    const auto fpos = solve_cholmod(g, angular(g, ax, tpos, 1, 1.0), tpos.size(), reg_lambda);
    const auto fneg = solve_cholmod(g, angular(g, ax, tneg, -1, 1.0), tneg.size(), reg_lambda);
    const double dpos = eval_field(g, fpos.x, {0, 220, spacing_um}) - eval_field(g, fpos.x, {200, 0, spacing_um});
    const double dneg = eval_field(g, fneg.x, {0, -220, spacing_um}) - eval_field(g, fneg.x, {200, 0, spacing_um});
    check(std::abs(dpos - 0.25) < 0.02 && std::abs(dneg - 0.25) < 0.02, "34.56 sign control");
    std::cout << "controls=PASS rel=" << fpos.rel << "," << fneg.rel
              << " dpos=" << dpos << " dneg=" << dneg << "\n";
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
    check(argc == 3, "axis mode");
    const int mode = std::stoi(argv[2]);
    check(mode == 0 || mode == 1, "mode");
    std::cout << std::setprecision(16) << "mode=" << mode << " spacing_um=" << spacing_um
              << " lambda=" << reg_lambda << "\n";

    const auto axis = umbilicus(argv[1]);
    const double zmid = 0.5 * (lo + high);
    const double zlo = zmid - 4 * spacing_um;
    const double zhi = zmid + 4 * spacing_um;
    const double xlo = 50000.0, xhi = 55000.0;
    const double ylo = 30000.0, yhi = 35000.0;

    std::vector<int> all_fam;
    std::vector<Source> origins;
    const auto all_rows = train(axis, mode, 1, all_fam, origins);

    std::vector<Trace> slab_traces;
    std::vector<int> slab_fam;
    Vec minp{1e30, 1e30, 1e30}, maxp{-1e30, -1e30, -1e30};
    size_t slab_verts = 0;
    for (size_t i = 0; i < all_rows.size(); ++i) {
        Trace seg;
        auto flush = [&] {
            if (seg.size() >= 2) {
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

    const double ox = std::floor(minp[0] / spacing_um) * spacing_um - 2 * spacing_um;
    const double oy = std::floor(minp[1] / spacing_um) * spacing_um - 2 * spacing_um;
    const size_t nx = size_t(std::ceil((maxp[0] - ox) / spacing_um)) + 3;
    const size_t ny = size_t(std::ceil((maxp[1] - oy) / spacing_um)) + 3;
    const size_t nz = 9;
    const PhysicalGrid g{{nz, ny, nx}, {ox, oy, zlo}, {spacing_um, spacing_um, spacing_um}};
    const size_t nodes = nz * ny * nx;
    std::cout << "crop_xy=[" << xlo << "," << xhi << "]x[" << ylo << "," << yhi << "]"
              << " slab_z=[" << zlo << "," << zhi << "] traces=" << slab_traces.size()
              << " verts=" << slab_verts << " shape=" << nz << "x" << ny << "x" << nx
              << " nodes=" << nodes << std::endl;

    std::vector<bool> seen(nodes, false);
    for (const auto& t : slab_traces)
        for (auto p : t)
            for (auto [idx, w] : basis(g, p)) seen.at(idx) = true;
    size_t seen_count = 0;
    for (bool b : seen) seen_count += b;
    std::cout << "seen_coeffs=" << seen_count << " frac=" << double(seen_count) / nodes << std::endl;

    const auto cr = angular(g, axis, slab_traces, 1, 1.0);
    std::cout << "coherence_rows=" << cr.rows.size() << std::endl;
    const auto sol = solve_cholmod(g, cr, slab_traces.size(), reg_lambda);
    std::cout << "solve_cholmod relative=" << sol.rel << " nnz=" << sol.nnz << std::endl;

    std::vector<double> h_ranges, v_ranges, h_ratios;
    for (size_t i = 0; i < slab_traces.size(); ++i) {
        const auto& t = slab_traces[i];
        const auto u = angles(axis, t);
        double qlo = INFINITY, qhi = -INFINITY;
        double w0 = 0, w1 = 0;
        for (size_t j = 0; j < t.size(); ++j) {
            const double w = eval_field(g, sol.x, t[j]);
            const double q = w - u[j];
            qlo = std::min(qlo, q);
            qhi = std::max(qhi, q);
            if (j == 0) w0 = w;
            if (j + 1 == t.size()) w1 = w;
        }
        if (slab_fam[i]) v_ranges.push_back(qhi - qlo);
        else {
            h_ranges.push_back(qhi - qlo);
            if (std::abs(u.back()) >= 0.02) h_ratios.push_back((w1 - w0) / u.back());
        }
    }
    summarize("train_H_range", h_ranges);
    summarize("train_V_range", v_ranges);
    if (!h_ratios.empty()) {
        std::sort(h_ratios.begin(), h_ratios.end());
        const size_t n = h_ratios.size();
        std::cout << "train_H_advance_ratio(du>=0.02) count=" << n
                  << " min=" << h_ratios.front()
                  << " med=" << (h_ratios[(n - 1) / 2] + h_ratios[n / 2]) / 2.0
                  << " max=" << h_ratios.back() << "\n";
    }

    const auto ps = probes(axis, mode);
    size_t held_segs = 0, held_pts = 0, held_sup = 0;
    std::vector<double> held_ranges, held_ratios;
    size_t held_nonpos_steps = 0, held_total_steps = 0;
    for (size_t id = 0; id < ps.size(); ++id) {
        const auto& p = ps[id];
        Trace seg;
        Vector su;
        auto flush = [&] {
            if (seg.size() >= 2) {
                ++held_segs;
                double qlo = INFINITY, qhi = -INFINITY;
                double wprev = 0, w0 = 0, w1 = 0;
                for (size_t j = 0; j < seg.size(); ++j) {
                    bool ok = true;
                    double w = 0;
                    for (auto [idx, wt] : basis(g, seg[j])) {
                        w += wt * sol.x[static_cast<Eigen::Index>(idx)];
                        ok = ok && seen.at(idx);
                    }
                    ++held_pts;
                    held_sup += ok;
                    const double q = w - p.sign * su[j];
                    qlo = std::min(qlo, q);
                    qhi = std::max(qhi, q);
                    if (j == 0) w0 = w;
                    else {
                        ++held_total_steps;
                        held_nonpos_steps += p.sign * (w - wprev) <= 0;
                    }
                    wprev = w;
                    w1 = w;
                }
                held_ranges.push_back(qhi - qlo);
                const double du = p.sign * (su.back() - su.front());
                if (std::abs(du) >= 0.02) held_ratios.push_back((w1 - w0) / du);
            }
            seg.clear();
            su.clear();
        };
        for (size_t j = 0; j < p.uniform.size(); ++j) {
            const auto pt = p.uniform[j];
            const bool inside = pt[2] >= zlo && pt[2] <= zhi &&
                                pt[0] >= ox + spacing_um && pt[0] <= ox + (nx - 2) * spacing_um &&
                                pt[1] >= oy + spacing_um && pt[1] <= oy + (ny - 2) * spacing_um;
            if (inside) {
                seg.push_back(pt);
                su.push_back(j / 256.0);
            } else {
                flush();
            }
        }
        flush();
    }
    std::cout << "held_slab_diagnostic segs=" << held_segs << " pts=" << held_pts
              << " strict_supported_pts=" << held_sup
              << " reg_fill_pts=" << (held_pts - held_sup)
              << " nonpos_steps=" << held_nonpos_steps << "/" << held_total_steps << "\n";
    summarize("held_reg_fill_range", held_ranges);
    if (!held_ratios.empty()) {
        std::sort(held_ratios.begin(), held_ratios.end());
        const size_t n = held_ratios.size();
        std::cout << "held_reg_fill_advance_ratio(du>=0.02) count=" << n
                  << " min=" << held_ratios.front()
                  << " med=" << (held_ratios[(n - 1) / 2] + held_ratios[n / 2]) / 2.0
                  << " max=" << held_ratios.back() << "\n";
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
