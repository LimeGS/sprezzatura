#pragma once
/// @file
/// @brief Parallel radius-1 aggregation AMG-PCG solvers for large surface meshes.
///
/// Internal header for sheet_extract.cpp. Uses ScopedPool and SymbolicCholesky
/// / RealCholesky / Block2x2Cholesky with zero external dependencies.

#include "surface_pool.hpp"
#include "surface_solver.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace wf::flow::detail {

struct Sym2 {
    double xx = 0.0;
    double xy = 0.0;
    double yy = 0.0;
};

struct SurfaceAggLevel {
    std::size_t n = 0;
    std::vector<std::size_t> ptr;
    std::vector<std::uint32_t> col;
    std::vector<std::size_t> diag_slot;
    std::vector<std::uint32_t> agg_of;            // size n -> coarse index in [0, n_coarse)
    std::vector<std::size_t> fine_to_coarse_slot; // size col.size() -> slot in next level's CSR
};

struct SurfaceAggHierarchy {
    std::vector<SurfaceAggLevel> levels;
    SymbolicCholesky coarse_sym;

    static constexpr std::uint32_t kUnassigned = std::numeric_limits<std::uint32_t>::max();

    void build(std::size_t n, std::span<const std::array<std::size_t, 2>> edges,
               std::size_t coarse_max = 4096) {
        levels.clear();
        coarse_sym = SymbolicCholesky{};
        if (n == 0) return;

        // Build Level 0 full symmetric CSR (diagonal + both directions of every unique edge).
        SurfaceAggLevel l0;
        l0.n = n;
        std::vector<std::size_t> deg(n, 1);  // +1 for diagonal
        for (const auto& e : edges) {
            if (e[0] >= n || e[1] >= n || e[0] == e[1]) continue;
            ++deg[e[0]];
            ++deg[e[1]];
        }
        l0.ptr.assign(n + 1, 0);
        for (std::size_t i = 0; i < n; ++i) l0.ptr[i + 1] = l0.ptr[i] + deg[i];
        l0.col.resize(l0.ptr[n]);
        std::vector<std::size_t> cur = l0.ptr;
        for (std::size_t i = 0; i < n; ++i) l0.col[cur[i]++] = static_cast<std::uint32_t>(i);
        for (const auto& e : edges) {
            if (e[0] >= n || e[1] >= n || e[0] == e[1]) continue;
            l0.col[cur[e[0]]++] = static_cast<std::uint32_t>(e[1]);
            l0.col[cur[e[1]]++] = static_cast<std::uint32_t>(e[0]);
        }
        // Sort and deduplicate each row, recording diagonal slot.
        std::vector<std::uint32_t> dedup;
        dedup.reserve(l0.col.size());
        std::vector<std::size_t> new_ptr(n + 1, 0);
        l0.diag_slot.assign(n, 0);
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t b = l0.ptr[i];
            const std::size_t e = l0.ptr[i + 1];
            std::sort(l0.col.begin() + static_cast<std::ptrdiff_t>(b),
                      l0.col.begin() + static_cast<std::ptrdiff_t>(e));
            new_ptr[i] = dedup.size();
            std::uint32_t prev = kUnassigned;
            for (std::size_t p = b; p < e; ++p) {
                const std::uint32_t c = l0.col[p];
                if (c != prev) {
                    if (c == static_cast<std::uint32_t>(i)) l0.diag_slot[i] = dedup.size();
                    dedup.push_back(c);
                    prev = c;
                }
            }
        }
        new_ptr[n] = dedup.size();
        l0.ptr.swap(new_ptr);
        l0.col.swap(dedup);
        levels.push_back(std::move(l0));

        // Deterministic greedy radius-1 aggregation hierarchy.
        const std::size_t limit = std::max<std::size_t>(coarse_max, 16);
        while (levels.back().n > limit && levels.size() < 16) {
            auto& fine = levels.back();
            const std::size_t fn = fine.n;
            fine.agg_of.assign(fn, kUnassigned);
            std::vector<std::uint32_t> agg_size;
            agg_size.reserve(fn / 3 + 1);
            std::uint32_t n_coarse = 0;

            // Pass 1: seed aggregate at each unassigned vertex and absorb unassigned neighbors.
            for (std::size_t i = 0; i < fn; ++i) {
                if (fine.agg_of[i] != kUnassigned) continue;
                bool has_free_nb = false;
                for (std::size_t p = fine.ptr[i]; p < fine.ptr[i + 1]; ++p) {
                    const std::uint32_t j = fine.col[p];
                    if (j != static_cast<std::uint32_t>(i) && fine.agg_of[j] == kUnassigned) {
                        has_free_nb = true;
                        break;
                    }
                }
                if (!has_free_nb) continue;
                const std::uint32_t cid = n_coarse++;
                fine.agg_of[i] = cid;
                std::uint32_t sz = 1;
                for (std::size_t p = fine.ptr[i]; p < fine.ptr[i + 1]; ++p) {
                    const std::uint32_t j = fine.col[p];
                    if (fine.agg_of[j] == kUnassigned) {
                        fine.agg_of[j] = cid;
                        ++sz;
                    }
                }
                agg_size.push_back(sz);
            }
            // Pass 2: assign leftover vertices to smallest neighboring aggregate (or singleton).
            for (std::size_t i = 0; i < fn; ++i) {
                if (fine.agg_of[i] != kUnassigned) continue;
                std::uint32_t best = kUnassigned;
                std::uint32_t best_sz = kUnassigned;
                for (std::size_t p = fine.ptr[i]; p < fine.ptr[i + 1]; ++p) {
                    const std::uint32_t cid = fine.agg_of[fine.col[p]];
                    if (cid != kUnassigned && agg_size[cid] < best_sz) {
                        best = cid;
                        best_sz = agg_size[cid];
                    }
                }
                if (best != kUnassigned) {
                    fine.agg_of[i] = best;
                    ++agg_size[best];
                } else {
                    const std::uint32_t cid = n_coarse++;
                    fine.agg_of[i] = cid;
                    agg_size.push_back(1);
                }
            }
            if (n_coarse == 0 || static_cast<double>(fn) / static_cast<double>(n_coarse) < 1.25) {
                fine.agg_of.clear();
                break;
            }

            // Build coarse full symmetric CSR sparsity.
            SurfaceAggLevel coarse;
            coarse.n = n_coarse;
            std::vector<std::uint64_t> keys;
            keys.reserve(fine.col.size());
            for (std::size_t i = 0; i < fn; ++i) {
                const std::uint64_t ri = fine.agg_of[i];
                keys.push_back((ri << 32) | ri);
                for (std::size_t p = fine.ptr[i]; p < fine.ptr[i + 1]; ++p) {
                    const std::uint64_t cj = fine.agg_of[fine.col[p]];
                    keys.push_back((ri << 32) | cj);
                }
            }
            std::sort(keys.begin(), keys.end());
            keys.erase(std::unique(keys.begin(), keys.end()), keys.end());

            coarse.ptr.assign(n_coarse + 1, 0);
            coarse.col.resize(keys.size());
            coarse.diag_slot.assign(n_coarse, 0);
            for (std::size_t p = 0; p < keys.size(); ++p) {
                const auto r = static_cast<std::uint32_t>(keys[p] >> 32);
                const auto c = static_cast<std::uint32_t>(keys[p] & 0xFFFFFFFFULL);
                ++coarse.ptr[r + 1];
                coarse.col[p] = c;
                if (r == c) coarse.diag_slot[r] = p;
            }
            for (std::size_t r = 0; r < n_coarse; ++r) coarse.ptr[r + 1] += coarse.ptr[r];

            // Precompute direct fine-CSR -> coarse-CSR slot map for O(nnz) Galerkin assembly.
            fine.fine_to_coarse_slot.resize(fine.col.size());
            for (std::size_t i = 0; i < fn; ++i) {
                const std::uint32_t ri = fine.agg_of[i];
                const auto cb = coarse.col.begin() + static_cast<std::ptrdiff_t>(coarse.ptr[ri]);
                const auto ce = coarse.col.begin() + static_cast<std::ptrdiff_t>(coarse.ptr[ri + 1]);
                for (std::size_t p = fine.ptr[i]; p < fine.ptr[i + 1]; ++p) {
                    const std::uint32_t cj = fine.agg_of[fine.col[p]];
                    const auto it = std::lower_bound(cb, ce, cj);
                    fine.fine_to_coarse_slot[p] = static_cast<std::size_t>(it - coarse.col.begin());
                }
            }

            levels.push_back(std::move(coarse));
        }

        // Analyze direct Cholesky once on coarsest level.
        const auto& last = levels.back();
        if (last.n > 0 && last.n <= 8192) {
            std::vector<std::array<std::size_t, 2>> c_edges;
            c_edges.reserve(last.col.size() / 2);
            for (std::size_t i = 0; i < last.n; ++i) {
                for (std::size_t p = last.ptr[i]; p < last.ptr[i + 1]; ++p) {
                    const std::size_t j = last.col[p];
                    if (j > i) c_edges.push_back({i, j});
                }
            }
            try {
                coarse_sym.analyze(last.n, c_edges);
                if (coarse_sym.entry_count > 20'000'000) coarse_sym = SymbolicCholesky{};
            } catch (const std::invalid_argument&) {
                coarse_sym = SymbolicCholesky{};
            }
        }
    }

    std::size_t l0_slot(std::size_t row, std::size_t col) const noexcept {
        const auto& l0 = levels.front();
        const auto b = l0.col.begin() + static_cast<std::ptrdiff_t>(l0.ptr[row]);
        const auto e = l0.col.begin() + static_cast<std::ptrdiff_t>(l0.ptr[row + 1]);
        const auto it = std::lower_bound(b, e, static_cast<std::uint32_t>(col));
        if (it == e || *it != static_cast<std::uint32_t>(col)) {
            return std::numeric_limits<std::size_t>::max();
        }
        return static_cast<std::size_t>(it - l0.col.begin());
    }

    std::size_t num_levels() const noexcept { return levels.size(); }
    std::size_t l0_nnz() const noexcept { return levels.empty() ? 0 : levels.front().col.size(); }
};

class ScalarSurfaceAmg {
public:
    void prepare(const SurfaceAggHierarchy& hier) {
        hier_ = &hier;
        const std::size_t nl = hier.levels.size();
        vals_.resize(nl);
        inv_diag_.resize(nl);
        rhs_buf_.resize(nl);
        x_buf_.resize(nl);
        tmp_buf_.resize(nl);
        for (std::size_t l = 0; l < nl; ++l) {
            const auto& lv = hier.levels[l];
            vals_[l].assign(lv.col.size(), 0.0);
            inv_diag_[l].assign(lv.n, 1.0);
            rhs_buf_[l].assign(lv.n, 0.0);
            x_buf_[l].assign(lv.n, 0.0);
            tmp_buf_[l].assign(lv.n, 0.0);
        }
        coarse_ok_ = false;
        if (hier.coarse_sym.n > 0) {
            coarse_chol_.prepare(hier.coarse_sym);
        }
    }

    void update_values(std::span<const double> l0_vals) {
        const std::size_t nl = hier_->levels.size();
        if (nl == 0) return;
        std::copy(l0_vals.begin(), l0_vals.end(), vals_[0].begin());

        for (std::size_t l = 0; l < nl; ++l) {
            const auto& lv = hier_->levels[l];
            for (std::size_t i = 0; i < lv.n; ++i) {
                const double d = vals_[l][lv.diag_slot[i]];
                inv_diag_[l][i] = (d > 1e-30 && std::isfinite(d)) ? (1.0 / d) : 0.0;
            }
            if (l + 1 < nl) {
                std::fill(vals_[l + 1].begin(), vals_[l + 1].end(), 0.0);
                const auto& f2c = lv.fine_to_coarse_slot;
                for (std::size_t p = 0; p < f2c.size(); ++p) {
                    vals_[l + 1][f2c[p]] += vals_[l][p];
                }
            }
        }

        coarse_ok_ = false;
        if (hier_->coarse_sym.n > 0) {
            const auto& last = hier_->levels.back();
            const auto& cv = vals_.back();
            for (double mult : {0.0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2}) {
                coarse_chol_.clear_values();
                for (std::size_t i = 0; i < last.n; ++i) {
                    const double d = cv[last.diag_slot[i]];
                    coarse_chol_.add_diagonal(i, d + mult * std::max(d, 1.0));
                    for (std::size_t p = last.ptr[i]; p < last.ptr[i + 1]; ++p) {
                        const std::size_t j = last.col[p];
                        if (j > i) coarse_chol_.scatter_symmetric(i, j, cv[p]);
                    }
                }
                if (coarse_chol_.factor()) {
                    coarse_ok_ = true;
                    break;
                }
            }
        }
    }

    void apply_precond(std::span<const double> b, std::span<double> z) {
        const std::size_t n0 = hier_->levels.front().n;
        if (n0 == 0) return;
        std::copy(b.begin(), b.end(), rhs_buf_[0].begin());
        vcycle(0);
        std::copy(x_buf_[0].begin(), x_buf_[0].end(), z.begin());
    }

    std::size_t solve(std::span<const double> rhs, std::vector<double>& x,
                      double rtol = 1e-9, std::size_t max_iter = 400) {
        const std::size_t n = rhs.size();
        x.assign(n, 0.0);
        if (n == 0) return 0;

        std::vector<double> r(rhs.begin(), rhs.end());
        std::vector<double> z(n, 0.0);
        std::vector<double> p(n, 0.0);
        std::vector<double> Ap(n, 0.0);

        const double rhs2 = dot_par(r, r);
        if (!(rhs2 > 0.0 && std::isfinite(rhs2))) return 0;
        const double tol2 = (rtol * rtol) * rhs2;

        apply_precond(r, z);
        std::copy(z.begin(), z.end(), p.begin());
        double rz = dot_par(r, z);
        if (!(rz > 0.0 && std::isfinite(rz))) {
            for (std::size_t i = 0; i < n; ++i) p[i] = z[i] = inv_diag_[0][i] * r[i];
            rz = dot_par(r, z);
        }

        const std::size_t nt = threads_for(n);
        for (std::size_t it = 0; it < max_iter; ++it) {
            matvec_par(0, p, Ap);
            const double pAp = dot_par(p, Ap);
            if (!(pAp > 0.0 && std::isfinite(pAp))) return it;
            const double alpha = rz / pAp;

            std::vector<double> loc_r2(nt, 0.0);
            pool_.run(nt, [&](std::size_t tid, std::size_t ac) {
                const std::size_t beg = (n * tid) / ac;
                const std::size_t end = (n * (tid + 1)) / ac;
                double s = 0.0;
                for (std::size_t i = beg; i < end; ++i) {
                    x[i] += alpha * p[i];
                    r[i] -= alpha * Ap[i];
                    s += r[i] * r[i];
                }
                loc_r2[tid] = s;
            });
            double r2 = 0.0;
            for (double v : loc_r2) r2 += v;
            if (r2 <= tol2) return it + 1;

            apply_precond(r, z);
            const double rz_new = dot_par(r, z);
            if (!(rz_new > 0.0 && std::isfinite(rz_new))) return it + 1;
            const double beta = rz_new / rz;
            pool_.run(nt, [&](std::size_t tid, std::size_t ac) {
                const std::size_t beg = (n * tid) / ac;
                const std::size_t end = (n * (tid + 1)) / ac;
                for (std::size_t i = beg; i < end; ++i) p[i] = z[i] + beta * p[i];
            });
            rz = rz_new;
        }
        return max_iter;
    }

private:
    static constexpr double kOmega = 0.6;

    std::size_t threads_for(std::size_t n) const noexcept {
        return (n < 8192) ? 1 : std::min<std::size_t>(pool_.size(), std::max<std::size_t>(1, n / 4096));
    }

    void matvec_par(std::size_t l, std::span<const double> x, std::span<double> y) {
        const auto& lv = hier_->levels[l];
        const auto& av = vals_[l];
        const std::size_t n = lv.n;
        const std::size_t nt = threads_for(n);
        pool_.run(nt, [&](std::size_t tid, std::size_t ac) {
            const std::size_t beg = (n * tid) / ac;
            const std::size_t end = (n * (tid + 1)) / ac;
            for (std::size_t i = beg; i < end; ++i) {
                double s = 0.0;
                for (std::size_t p = lv.ptr[i]; p < lv.ptr[i + 1]; ++p) {
                    s += av[p] * x[lv.col[p]];
                }
                y[i] = s;
            }
        });
    }

    double dot_par(std::span<const double> a, std::span<const double> b) {
        const std::size_t n = a.size();
        const std::size_t nt = threads_for(n);
        if (nt <= 1) {
            double s = 0.0;
            for (std::size_t i = 0; i < n; ++i) s += a[i] * b[i];
            return s;
        }
        std::vector<double> loc(nt, 0.0);
        pool_.run(nt, [&](std::size_t tid, std::size_t ac) {
            const std::size_t beg = (n * tid) / ac;
            const std::size_t end = (n * (tid + 1)) / ac;
            double s = 0.0;
            for (std::size_t i = beg; i < end; ++i) s += a[i] * b[i];
            loc[tid] = s;
        });
        double total = 0.0;
        for (double v : loc) total += v;
        return total;
    }

    void smooth_jacobi(std::size_t l, int sweeps, bool zero_init) {
        const auto& lv = hier_->levels[l];
        const auto& b = rhs_buf_[l];
        auto& x = x_buf_[l];
        auto& tmp = tmp_buf_[l];
        const auto& invd = inv_diag_[l];
        const std::size_t n = lv.n;
        const std::size_t nt = threads_for(n);
        for (int sw = 0; sw < sweeps; ++sw) {
            if (sw == 0 && zero_init) {
                pool_.run(nt, [&](std::size_t tid, std::size_t ac) {
                    const std::size_t beg = (n * tid) / ac;
                    const std::size_t end = (n * (tid + 1)) / ac;
                    for (std::size_t i = beg; i < end; ++i) x[i] = kOmega * invd[i] * b[i];
                });
            } else {
                matvec_par(l, x, tmp);
                pool_.run(nt, [&](std::size_t tid, std::size_t ac) {
                    const std::size_t beg = (n * tid) / ac;
                    const std::size_t end = (n * (tid + 1)) / ac;
                    for (std::size_t i = beg; i < end; ++i) x[i] += kOmega * invd[i] * (b[i] - tmp[i]);
                });
            }
        }
    }

    void vcycle(std::size_t l) {
        const auto& lv = hier_->levels[l];
        const std::size_t nl = hier_->levels.size();
        if (l + 1 == nl) {
            if (coarse_ok_) {
                coarse_chol_.solve_into(rhs_buf_[l], x_buf_[l]);
            } else {
                smooth_jacobi(l, 8, true);
            }
            return;
        }
        // Symmetric V-cycle: 2 pre-sweeps, coarse solve, 2 post-sweeps.
        smooth_jacobi(l, 2, true);
        matvec_par(l, x_buf_[l], tmp_buf_[l]);
        auto& rc = rhs_buf_[l + 1];
        std::fill(rc.begin(), rc.end(), 0.0);
        const auto& agg = lv.agg_of;
        for (std::size_t i = 0; i < lv.n; ++i) {
            rc[agg[i]] += rhs_buf_[l][i] - tmp_buf_[l][i];
        }
        vcycle(l + 1);
        const auto& xc = x_buf_[l + 1];
        auto& xf = x_buf_[l];
        const std::size_t nt = threads_for(lv.n);
        pool_.run(nt, [&](std::size_t tid, std::size_t ac) {
            const std::size_t beg = (lv.n * tid) / ac;
            const std::size_t end = (lv.n * (tid + 1)) / ac;
            for (std::size_t i = beg; i < end; ++i) xf[i] += xc[agg[i]];
        });
        smooth_jacobi(l, 2, false);
    }

    const SurfaceAggHierarchy* hier_ = nullptr;
    ScopedPool pool_;
    std::vector<std::vector<double>> vals_;
    std::vector<std::vector<double>> inv_diag_;
    std::vector<std::vector<double>> rhs_buf_;
    std::vector<std::vector<double>> x_buf_;
    std::vector<std::vector<double>> tmp_buf_;
    RealCholesky coarse_chol_;
    bool coarse_ok_ = false;
};

class Block2x2SurfaceAmg {
public:
    using Vec2 = std::array<double, 2>;

    void prepare(const SurfaceAggHierarchy& hier) {
        hier_ = &hier;
        const std::size_t nl = hier.levels.size();
        vals_.resize(nl);
        inv_diag_.resize(nl);
        rhs_buf_.resize(nl);
        x_buf_.resize(nl);
        tmp_buf_.resize(nl);
        for (std::size_t l = 0; l < nl; ++l) {
            const auto& lv = hier.levels[l];
            vals_[l].assign(lv.col.size(), {});
            inv_diag_[l].assign(lv.n, {});
            rhs_buf_[l].assign(lv.n, {0.0, 0.0});
            x_buf_[l].assign(lv.n, {0.0, 0.0});
            tmp_buf_[l].assign(lv.n, {0.0, 0.0});
        }
        coarse_ok_ = false;
        if (hier.coarse_sym.n > 0) {
            coarse_chol_.prepare(hier.coarse_sym);
            coarse_slots_.resize(hier.levels.back().col.size(), 0);
            const auto& last = hier.levels.back();
            for (std::size_t i = 0; i < last.n; ++i) {
                for (std::size_t p = last.ptr[i]; p < last.ptr[i + 1]; ++p) {
                    const std::size_t j = last.col[p];
                    if (j >= i) coarse_slots_[p] = coarse_chol_.slot_index(i, j);
                }
            }
        }
    }

    void update_values(std::span<const Sym2> l0_vals) {
        const std::size_t nl = hier_->levels.size();
        if (nl == 0) return;
        std::copy(l0_vals.begin(), l0_vals.end(), vals_[0].begin());

        for (std::size_t l = 0; l < nl; ++l) {
            const auto& lv = hier_->levels[l];
            const auto& av = vals_[l];
            auto& invd = inv_diag_[l];
            for (std::size_t i = 0; i < lv.n; ++i) {
                const Sym2& d = av[lv.diag_slot[i]];
                const double det = d.xx * d.yy - d.xy * d.xy;
                if (det > 0.0 && std::isfinite(det)) {
                    invd[i] = {d.yy / det, -d.xy / det, d.xx / det};
                } else {
                    const double ix = (d.xx > 1e-30 && std::isfinite(d.xx)) ? (1.0 / d.xx) : 0.0;
                    const double iy = (d.yy > 1e-30 && std::isfinite(d.yy)) ? (1.0 / d.yy) : 0.0;
                    invd[i] = {ix, 0.0, iy};
                }
            }
            if (l + 1 < nl) {
                auto& cv = vals_[l + 1];
                std::fill(cv.begin(), cv.end(), Sym2{});
                const auto& f2c = lv.fine_to_coarse_slot;
                for (std::size_t p = 0; p < f2c.size(); ++p) {
                    const std::size_t s = f2c[p];
                    cv[s].xx += av[p].xx;
                    cv[s].xy += av[p].xy;
                    cv[s].yy += av[p].yy;
                }
            }
        }

        coarse_ok_ = false;
        if (hier_->coarse_sym.n > 0) {
            const auto& last = hier_->levels.back();
            const auto& cv = vals_.back();
            for (double mult : {0.0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2}) {
                coarse_chol_.clear_values();
                for (std::size_t i = 0; i < last.n; ++i) {
                    for (std::size_t p = last.ptr[i]; p < last.ptr[i + 1]; ++p) {
                        const std::size_t j = last.col[p];
                        if (j >= i) {
                            const Sym2& b = cv[p];
                            if (j == i && mult > 0.0) {
                                const double reg = mult * std::max(b.xx + b.yy, 1.0);
                                coarse_chol_.scatter_symmetric_2x2(coarse_slots_[p], b.xx + reg, b.xy, b.yy + reg);
                            } else {
                                coarse_chol_.scatter_symmetric_2x2(coarse_slots_[p], b.xx, b.xy, b.yy);
                            }
                        }
                    }
                }
                if (coarse_chol_.factor()) {
                    coarse_ok_ = true;
                    break;
                }
            }
        }
    }

    void apply_precond(std::span<const Vec2> b, std::span<Vec2> z) {
        const std::size_t n0 = hier_->levels.front().n;
        if (n0 == 0) return;
        std::copy(b.begin(), b.end(), rhs_buf_[0].begin());
        vcycle(0);
        std::copy(x_buf_[0].begin(), x_buf_[0].end(), z.begin());
    }

    std::size_t solve(std::span<const Vec2> rhs, std::vector<Vec2>& x,
                      double rtol = 1e-8, std::size_t max_iter = 400) {
        const std::size_t n = rhs.size();
        x.assign(n, {0.0, 0.0});
        if (n == 0) return 0;

        std::vector<Vec2> r(rhs.begin(), rhs.end());
        std::vector<Vec2> z(n, {0.0, 0.0});
        std::vector<Vec2> p(n, {0.0, 0.0});
        std::vector<Vec2> Ap(n, {0.0, 0.0});

        const double rhs2 = dot_par(r, r);
        if (!(rhs2 > 0.0 && std::isfinite(rhs2))) return 0;
        const double tol2 = (rtol * rtol) * rhs2;

        apply_precond(r, z);
        std::copy(z.begin(), z.end(), p.begin());
        double rz = dot_par(r, z);
        if (!(rz > 0.0 && std::isfinite(rz))) {
            const auto& invd = inv_diag_[0];
            for (std::size_t i = 0; i < n; ++i) {
                z[i] = {invd[i].xx * r[i][0] + invd[i].xy * r[i][1],
                        invd[i].xy * r[i][0] + invd[i].yy * r[i][1]};
                p[i] = z[i];
            }
            rz = dot_par(r, z);
        }

        const std::size_t nt = threads_for(n);
        for (std::size_t it = 0; it < max_iter; ++it) {
            matvec_par(0, p, Ap);
            const double pAp = dot_par(p, Ap);
            if (!(pAp > 0.0 && std::isfinite(pAp))) return it;
            const double alpha = rz / pAp;

            std::vector<double> loc_r2(nt, 0.0);
            pool_.run(nt, [&](std::size_t tid, std::size_t ac) {
                const std::size_t beg = (n * tid) / ac;
                const std::size_t end = (n * (tid + 1)) / ac;
                double s = 0.0;
                for (std::size_t i = beg; i < end; ++i) {
                    x[i][0] += alpha * p[i][0];
                    x[i][1] += alpha * p[i][1];
                    r[i][0] -= alpha * Ap[i][0];
                    r[i][1] -= alpha * Ap[i][1];
                    s += r[i][0] * r[i][0] + r[i][1] * r[i][1];
                }
                loc_r2[tid] = s;
            });
            double r2 = 0.0;
            for (double v : loc_r2) r2 += v;
            if (r2 <= tol2) return it + 1;

            apply_precond(r, z);
            const double rz_new = dot_par(r, z);
            if (!(rz_new > 0.0 && std::isfinite(rz_new))) return it + 1;
            const double beta = rz_new / rz;
            pool_.run(nt, [&](std::size_t tid, std::size_t ac) {
                const std::size_t beg = (n * tid) / ac;
                const std::size_t end = (n * (tid + 1)) / ac;
                for (std::size_t i = beg; i < end; ++i) {
                    p[i][0] = z[i][0] + beta * p[i][0];
                    p[i][1] = z[i][1] + beta * p[i][1];
                }
            });
            rz = rz_new;
        }
        return max_iter;
    }

private:
    static constexpr double kOmega = 0.6;

    std::size_t threads_for(std::size_t n) const noexcept {
        return (n < 8192) ? 1 : std::min<std::size_t>(pool_.size(), std::max<std::size_t>(1, n / 4096));
    }

    void matvec_par(std::size_t l, std::span<const Vec2> x, std::span<Vec2> y) {
        const auto& lv = hier_->levels[l];
        const auto& av = vals_[l];
        const std::size_t n = lv.n;
        const std::size_t nt = threads_for(n);
        pool_.run(nt, [&](std::size_t tid, std::size_t ac) {
            const std::size_t beg = (n * tid) / ac;
            const std::size_t end = (n * (tid + 1)) / ac;
            for (std::size_t i = beg; i < end; ++i) {
                double sx = 0.0, sy = 0.0;
                for (std::size_t p = lv.ptr[i]; p < lv.ptr[i + 1]; ++p) {
                    const Sym2& b = av[p];
                    const Vec2& xv = x[lv.col[p]];
                    sx += b.xx * xv[0] + b.xy * xv[1];
                    sy += b.xy * xv[0] + b.yy * xv[1];
                }
                y[i] = {sx, sy};
            }
        });
    }

    double dot_par(std::span<const Vec2> a, std::span<const Vec2> b) {
        const std::size_t n = a.size();
        const std::size_t nt = threads_for(n);
        if (nt <= 1) {
            double s = 0.0;
            for (std::size_t i = 0; i < n; ++i) s += a[i][0] * b[i][0] + a[i][1] * b[i][1];
            return s;
        }
        std::vector<double> loc(nt, 0.0);
        pool_.run(nt, [&](std::size_t tid, std::size_t ac) {
            const std::size_t beg = (n * tid) / ac;
            const std::size_t end = (n * (tid + 1)) / ac;
            double s = 0.0;
            for (std::size_t i = beg; i < end; ++i) s += a[i][0] * b[i][0] + a[i][1] * b[i][1];
            loc[tid] = s;
        });
        double total = 0.0;
        for (double v : loc) total += v;
        return total;
    }

    void smooth_jacobi(std::size_t l, int sweeps, bool zero_init) {
        const auto& lv = hier_->levels[l];
        const auto& b = rhs_buf_[l];
        auto& x = x_buf_[l];
        auto& tmp = tmp_buf_[l];
        const auto& invd = inv_diag_[l];
        const std::size_t n = lv.n;
        const std::size_t nt = threads_for(n);
        for (int sw = 0; sw < sweeps; ++sw) {
            if (sw == 0 && zero_init) {
                pool_.run(nt, [&](std::size_t tid, std::size_t ac) {
                    const std::size_t beg = (n * tid) / ac;
                    const std::size_t end = (n * (tid + 1)) / ac;
                    for (std::size_t i = beg; i < end; ++i) {
                        x[i][0] = kOmega * (invd[i].xx * b[i][0] + invd[i].xy * b[i][1]);
                        x[i][1] = kOmega * (invd[i].xy * b[i][0] + invd[i].yy * b[i][1]);
                    }
                });
            } else {
                matvec_par(l, x, tmp);
                pool_.run(nt, [&](std::size_t tid, std::size_t ac) {
                    const std::size_t beg = (n * tid) / ac;
                    const std::size_t end = (n * (tid + 1)) / ac;
                    for (std::size_t i = beg; i < end; ++i) {
                        const double rx = b[i][0] - tmp[i][0];
                        const double ry = b[i][1] - tmp[i][1];
                        x[i][0] += kOmega * (invd[i].xx * rx + invd[i].xy * ry);
                        x[i][1] += kOmega * (invd[i].xy * rx + invd[i].yy * ry);
                    }
                });
            }
        }
    }

    void vcycle(std::size_t l) {
        const auto& lv = hier_->levels[l];
        const std::size_t nl = hier_->levels.size();
        if (l + 1 == nl) {
            if (coarse_ok_) {
                coarse_chol_.solve_into(rhs_buf_[l], x_buf_[l]);
            } else {
                smooth_jacobi(l, 8, true);
            }
            return;
        }
        smooth_jacobi(l, 2, true);
        matvec_par(l, x_buf_[l], tmp_buf_[l]);
        auto& rc = rhs_buf_[l + 1];
        std::fill(rc.begin(), rc.end(), Vec2{0.0, 0.0});
        const auto& agg = lv.agg_of;
        for (std::size_t i = 0; i < lv.n; ++i) {
            const std::uint32_t c = agg[i];
            rc[c][0] += rhs_buf_[l][i][0] - tmp_buf_[l][i][0];
            rc[c][1] += rhs_buf_[l][i][1] - tmp_buf_[l][i][1];
        }
        vcycle(l + 1);
        const auto& xc = x_buf_[l + 1];
        auto& xf = x_buf_[l];
        const std::size_t nt = threads_for(lv.n);
        pool_.run(nt, [&](std::size_t tid, std::size_t ac) {
            const std::size_t beg = (lv.n * tid) / ac;
            const std::size_t end = (lv.n * (tid + 1)) / ac;
            for (std::size_t i = beg; i < end; ++i) {
                const std::uint32_t c = agg[i];
                xf[i][0] += xc[c][0];
                xf[i][1] += xc[c][1];
            }
        });
        smooth_jacobi(l, 2, false);
    }

    const SurfaceAggHierarchy* hier_ = nullptr;
    ScopedPool pool_;
    std::vector<std::vector<Sym2>> vals_;
    std::vector<std::vector<Sym2>> inv_diag_;
    std::vector<std::vector<Vec2>> rhs_buf_;
    std::vector<std::vector<Vec2>> x_buf_;
    std::vector<std::vector<Vec2>> tmp_buf_;
    std::vector<std::size_t> coarse_slots_;
    Block2x2Cholesky coarse_chol_;
    bool coarse_ok_ = false;
};

} // namespace wf::flow::detail
