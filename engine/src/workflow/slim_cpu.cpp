#include "wf/slim_cpu.hpp"
#include "wf/mesh.hpp"
#include "chart_detail.hpp"
#include "mesh_detail.hpp"
#include "slim_report.hpp"
#include "surface_cuda_loader.hpp"
#include "surface_pool.hpp"
#include "surface_solver.hpp"
#include "../../backends/cuda/slim/solver.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <dlfcn.h>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

namespace wf::flow {
namespace {
using UV = std::array<double, 2>;
using Chart = std::vector<UV>;
using Face = std::array<std::size_t, 3>;
using Jacobian = std::array<double, 4>;
constexpr double proximal = 1e-4;
constexpr std::size_t kAbsentSz = std::numeric_limits<std::size_t>::max();

void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}

double cross(const UV& a, const UV& b) { return a[0] * b[1] - a[1] * b[0]; }
UV delta(const UV& a, const UV& b) { return {a[0] - b[0], a[1] - b[1]}; }

struct Symmetric {
    double xx{}, xy{}, yy{};
    UV multiply(double x, double y) const {
        return {xx * x + xy * y, xy * x + yy * y};
    }
    Symmetric inverse() const {
        const double det = xx * yy - xy * xy;
        require(det > 0 && std::isfinite(det), "singular SLIM block diagonal");
        return {yy / det, -xy / det, xx / det};
    }
    void add_scaled(const Symmetric& other, double scale) {
        xx += scale * other.xx;
        xy += scale * other.xy;
        yy += scale * other.yy;
    }
};

// Match the resident symmetric-Dirichlet weights near the identity.
double weight(double sigma) {
    if (std::abs(sigma - 1) < 1e-8) return 1;
    const double r = 1 / sigma;
    return std::clamp(1 + r + r * r + r * r * r, 1e-16, 1e16);
}

struct Triangle {
    Face face{};
    double area2 = 0.0;
    std::array<UV, 3> gradient{};
    Symmetric q{};

    Triangle() = default;

    Triangle(const Mesh& mesh, Face f) : face(f) {
        const Vec* vp = mesh.vertices.data();
        const Vec& v0 = vp[f[0]];
        const Vec& v1 = vp[f[1]];
        const Vec& v2 = vp[f[2]];
        const Vec a{v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]};
        const Vec b{v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]};
        const double length = std::hypot(a[0], a[1], a[2]);
        area2 = std::hypot(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]);
        const double projection = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / length;
        gradient = {UV{-1 / length, (projection - length) / area2},
                    UV{1 / length, -projection / area2}, UV{0, length / area2}};
        for (const auto& g : gradient)
            require(std::isfinite(g[0]) && std::isfinite(g[1]), "invalid SLIM geometry");
    }

    Jacobian jacobian(const UV* x) const noexcept {
        const UV& x0 = x[face[0]];
        const UV& x1 = x[face[1]];
        const UV& x2 = x[face[2]];
        const double u0 = x1[0] - x0[0], u1 = x1[1] - x0[1];
        const double v0 = x2[0] - x0[0], v1 = x2[1] - x0[1];
        const double gx = gradient[1][0], gy = gradient[1][1], g2y = gradient[2][1];
        return {gx * u0, gy * u0 + g2y * v0, gx * u1, gy * u1 + g2y * v1};
    }

    Jacobian jacobian(const Chart& x) const noexcept { return jacobian(x.data()); }

    void scatter(const Jacobian& j, Chart& result) const {
        const UV a = q.multiply(j[0], j[2]), b = q.multiply(j[1], j[3]);
        UV* rp = result.data();
        for (int k = 0; k < 3; ++k) {
            const auto [x, y] = gradient[k];
            rp[face[k]][0] += area2 * (a[0] * x + b[0] * y);
            rp[face[k]][1] += area2 * (a[1] * x + b[1] * y);
        }
    }

    void local_compute(const UV* uv, std::array<double, 6>& out_rhs) {
        const auto [a, b, c, d] = jacobian(uv);
        const double p = a * a + b * b, s = c * c + d * d, r = a * c + b * d;
        const double gap = std::hypot(p - s, 2 * r);
        const double major = std::sqrt((p + s + gap) / 2), minor = (a * d - b * c) / major;
        require(std::isfinite(major) && std::isfinite(minor) && minor > 0, "singular SLIM seed");
        const double w1 = weight(major), w2 = weight(minor);
        const double mid = (w1 + w2) / 2, half = (w1 - w2) / 2;
        const double xx = gap > 0 ? (p - s) / gap : 1, xy = gap > 0 ? 2 * r / gap : 0;
        q = {mid + half * xx, half * xy, mid - half * xx};
        const double n = std::hypot(a + d, c - b);
        const double co = (a + d) / n, si = (c - b) / n;
        const double d0 = co - a, d1 = -si - b, d2 = si - c, d3 = co - d;
        const double qa0 = q.xx * d0 + q.xy * d2;
        const double qa1 = q.xy * d0 + q.yy * d2;
        const double qb0 = q.xx * d1 + q.xy * d3;
        const double qb1 = q.xy * d1 + q.yy * d3;
        for (int k = 0; k < 3; ++k) {
            const auto [gx, gy] = gradient[k];
            out_rhs[2 * k] = area2 * (qa0 * gx + qb0 * gy);
            out_rhs[2 * k + 1] = area2 * (qa1 * gx + qb1 * gy);
        }
    }
};

struct GeometryTerms {
    std::vector<Triangle> faces;
    double area = 0;

    explicit GeometryTerms(const Mesh& m, detail::ScopedPool* pool = nullptr) {
        const std::size_t nf = m.faces.size();
        faces.resize(nf);
        const Face* fp = m.faces.data();
        Triangle* tp = faces.data();
        if (pool) {
            pool->parallel_chunks(nf, 4096, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
                for (std::size_t i = beg; i < end; ++i) tp[i] = Triangle(m, fp[i]);
            });
        } else {
            detail::parallel_chunks(nf, 4096, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
                for (std::size_t i = beg; i < end; ++i) tp[i] = Triangle(m, fp[i]);
            });
        }
        double a_sum = 0.0;
        for (std::size_t i = 0; i < nf; ++i) a_sum += tp[i].area2 * 0.5;
        area = a_sum;
        require(area > 0 && std::isfinite(area), "SLIM area outside representable range");
    }

    double energy(const Chart& current, detail::ScopedPool* pool = nullptr) const {
        const std::size_t nf = faces.size();
        const Triangle* tp = faces.data();
        const UV* xp = current.data();
        const std::size_t nt = pool
            ? ((nf < 8192) ? 1 : std::clamp<std::size_t>(nf / 4096, 1, pool->size()))
            : detail::surface_threads(nf, 4096);
        if (nt <= 1) {
            long double sum = 0;
            for (std::size_t i = 0; i < nf; ++i) {
                const auto [a, b, c, d] = tp[i].jacobian(xp);
                const double det = a * d - b * c;
                if (!(det > 0 && std::isfinite(det))) return INFINITY;
                sum += tp[i].area2 * (a * a + b * b + c * c + d * d) * (1 + 1 / (det * det));
            }
            return static_cast<double>(sum);
        }
        std::vector<long double> partial(nt, 0.0L);
        std::vector<std::uint8_t> invalid(nt, 0);
        auto work = [&](std::size_t tid, std::size_t, std::size_t beg, std::size_t end) {
            long double local = 0.0L;
            for (std::size_t i = beg; i < end; ++i) {
                const auto [a, b, c, d] = tp[i].jacobian(xp);
                const double det = a * d - b * c;
                if (!(det > 0 && std::isfinite(det))) {
                    invalid[tid] = 1;
                    return;
                }
                local += tp[i].area2 * (a * a + b * b + c * c + d * d) * (1 + 1 / (det * det));
            }
            partial[tid] = local;
        };
        if (pool) pool->parallel_chunks(nf, 4096, work);
        else detail::parallel_chunks(nf, 4096, work);
        for (std::uint8_t bad : invalid) if (bad) return INFINITY;
        long double total = 0.0L;
        for (long double p : partial) total += p;
        return static_cast<double>(total);
    }
};

double inner(const Chart& a, const Chart& b) {
    long double sum = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        sum += a[i][0] * b[i][0] + a[i][1] * b[i][1];
    return static_cast<double>(sum);
}

// Find the first positive root of the signed double area on a linear step.
double limit(double a, double b, double c) {
    require(c > 0 && std::isfinite(c) && std::isfinite(a) && std::isfinite(b), "invalid SLIM step");
    const double scale = std::max({std::abs(a), std::abs(b), c});
    a /= scale;
    b /= scale;
    c /= scale;
    const double disc = b * b - 4 * a * c;
    if (disc < 0) return 1;
    const double q = -0.5 * (b + std::copysign(std::sqrt(disc), b));
    double result = 1;
    if (a != 0 && q / a > 0) result = std::min(result, 0.8 * (q / a));
    if (q > 0) result = std::min(result, 0.8 * (c / q));
    return result;
}

struct TriSlots {
    std::array<double, 3> s_diag{}; // g_k . g_k * area2
    std::array<double, 3> s_off{};  // (0,1), (0,2), (1,2) dot products * area2
    std::array<std::size_t, 3> slot_diag{};
    std::array<std::size_t, 3> slot_off{};
};

class CPU {
    GeometryTerms& terms;
    std::size_t n;
    Chart& current;
    Chart rhs, step, candidate, product, residual, direction, z;
    std::vector<Symmetric> diag;
    std::vector<std::array<double, 6>> face_rhs;
    detail::ScopedPool* pool_ = nullptr;

    bool slim_analyzed = false;
    detail::SymbolicCholesky slim_sym;
    detail::Block2x2Cholesky slim_chol;
    struct SlotGroup {
        std::size_t slot = 0;
        std::uint32_t ref_beg = 0;
        std::uint32_t ref_end = 0;
    };
    struct FaceStiffRef {
        std::uint32_t fi = 0;
        double s = 0.0;
    };
    struct VertFaceRef {
        std::uint32_t fi = 0;
        std::uint8_t corner = 0;
    };
    std::vector<SlotGroup> slot_groups;
    std::vector<FaceStiffRef> slot_refs;
    std::vector<std::uint32_t> vf_ptr;
    std::vector<VertFaceRef> vf_refs;

    bool arap_prepared = false;
    bool arap_ok = false;
    detail::SymbolicCholesky arap_sym;
    detail::RealCholesky arap_chol;
    std::vector<std::size_t> arap_free_id;
    std::vector<std::size_t> arap_free_verts;
    std::vector<double> arap_rhs_u, arap_rhs_v, arap_sol_u, arap_sol_v;

    std::size_t pin_a = n, pin_b = n;

    void apply(const Chart& x) {
        const double shift = pin_a == n ? proximal : 0;
        const UV* xp = x.data();
        UV* pp = product.data();
        for (std::size_t i = 0; i < n; ++i) pp[i] = {shift * xp[i][0], shift * xp[i][1]};
        const Triangle* tp = terms.faces.data();
        const std::size_t nf = terms.faces.size();
        auto* frp = face_rhs.data();
        if (pool_ && nf >= 8192) {
            pool_->parallel_chunks(nf, 4096, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
                for (std::size_t fi = beg; fi < end; ++fi) {
                    const Triangle& tri = tp[fi];
                    const auto j = tri.jacobian(xp);
                    const UV a = tri.q.multiply(j[0], j[2]), b = tri.q.multiply(j[1], j[3]);
                    auto& out = frp[fi];
                    for (int k = 0; k < 3; ++k) {
                        const auto [gx, gy] = tri.gradient[k];
                        out[2 * k] = tri.area2 * (a[0] * gx + b[0] * gy);
                        out[2 * k + 1] = tri.area2 * (a[1] * gx + b[1] * gy);
                    }
                }
            });
            for (std::size_t fi = 0; fi < nf; ++fi) {
                const auto& f = tp[fi].face;
                const auto& fr = frp[fi];
                pp[f[0]][0] += fr[0]; pp[f[0]][1] += fr[1];
                pp[f[1]][0] += fr[2]; pp[f[1]][1] += fr[3];
                pp[f[2]][0] += fr[4]; pp[f[2]][1] += fr[5];
            }
        } else {
            for (std::size_t fi = 0; fi < nf; ++fi) {
                const Triangle& tri = tp[fi];
                const auto j = tri.jacobian(xp);
                const UV a = tri.q.multiply(j[0], j[2]), b = tri.q.multiply(j[1], j[3]);
                for (int k = 0; k < 3; ++k) {
                    const auto [gx, gy] = tri.gradient[k];
                    const std::size_t v = tri.face[k];
                    pp[v][0] += tri.area2 * (a[0] * gx + b[0] * gy);
                    pp[v][1] += tri.area2 * (a[1] * gx + b[1] * gy);
                }
            }
        }
        if (pin_a < n) pp[pin_a] = pp[pin_b] = UV{};
    }

    void ensure_slim_analyzed() {
        if (slim_analyzed) return;
        const std::size_t nf = terms.faces.size();
        const Triangle* tp = terms.faces.data();
        // 1-pass counting sort unique edges by u < v
        std::vector<std::uint32_t> u_ptr(n + 1, 0);
        std::uint32_t* upp = u_ptr.data();
        for (std::size_t fi = 0; fi < nf; ++fi) {
            const auto [i0, i1, i2] = tp[fi].face;
            ++upp[std::min(i0, i1) + 1];
            ++upp[std::min(i0, i2) + 1];
            ++upp[std::min(i1, i2) + 1];
        }
        for (std::size_t i = 0; i < n; ++i) upp[i + 1] += upp[i];
        std::vector<std::uint32_t> u_cur(u_ptr.begin(), u_ptr.begin() + static_cast<std::ptrdiff_t>(n));
        std::uint32_t* ucp = u_cur.data();
        std::vector<std::uint32_t> v_list(upp[n]);
        std::uint32_t* vlp = v_list.data();
        for (std::size_t fi = 0; fi < nf; ++fi) {
            const auto [i0, i1, i2] = tp[fi].face;
            auto push_e = [&](std::size_t a, std::size_t b) {
                const std::size_t u = a < b ? a : b;
                const std::size_t v = a < b ? b : a;
                vlp[ucp[u]++] = static_cast<std::uint32_t>(v);
            };
            push_e(i0, i1);
            push_e(i0, i2);
            push_e(i1, i2);
        }
        std::vector<std::array<std::size_t, 2>> edges;
        edges.reserve(nf * 3 / 2 + n);
        for (std::size_t u = 0; u < n; ++u) {
            const std::uint32_t b = upp[u], e = upp[u + 1];
            if (e - b > 1) std::sort(vlp + b, vlp + e);
            std::uint32_t prev = std::numeric_limits<std::uint32_t>::max();
            for (std::uint32_t p = b; p < e; ++p) {
                if (vlp[p] != prev) {
                    prev = vlp[p];
                    edges.push_back({u, static_cast<std::size_t>(prev)});
                }
            }
        }

        slim_sym.analyze(n, edges);
        slim_chol.prepare(slim_sym, pool_, false);

        // Build vertex-to-face CSR for parallel rhs gather AND column-grouped SlotGroups for
        // 100% parallel, zero-atomic, cache-sequential matrix scatter into Block2x2Cholesky!
        vf_ptr.assign(n + 1, 0);
        std::uint32_t* vfp = vf_ptr.data();
        for (std::size_t fi = 0; fi < nf; ++fi) {
            const auto [i0, i1, i2] = tp[fi].face;
            ++vfp[i0 + 1];
            ++vfp[i1 + 1];
            ++vfp[i2 + 1];
        }
        for (std::size_t i = 0; i < n; ++i) vfp[i + 1] += vfp[i];
        std::vector<std::uint32_t> vf_cur(vf_ptr.begin(), vf_ptr.begin() + static_cast<std::ptrdiff_t>(n));
        std::uint32_t* vfcp = vf_cur.data();
        vf_refs.resize(vfp[n]);
        VertFaceRef* vfrp = vf_refs.data();
        for (std::size_t fi = 0; fi < nf; ++fi) {
            const auto [i0, i1, i2] = tp[fi].face;
            const auto fiu = static_cast<std::uint32_t>(fi);
            vfrp[vfcp[i0]++] = {fiu, 0};
            vfrp[vfcp[i1]++] = {fiu, 1};
            vfrp[vfcp[i2]++] = {fiu, 2};
        }

        // Count-sort all 6*nf lower-triangle face stiffness terms by new_col in [0, n).
        struct RawTerm {
            std::uint32_t new_row;
            std::uint32_t fi;
            double s;
        };
        const std::uint32_t* inv_p = slim_sym.inv_perm.data();
        std::vector<std::uint32_t> c_ptr(n + 1, 0);
        std::uint32_t* cp = c_ptr.data();
        for (std::size_t fi = 0; fi < nf; ++fi) {
            const auto [i0, i1, i2] = tp[fi].face;
            const std::uint32_t n0 = inv_p[i0], n1 = inv_p[i1], n2 = inv_p[i2];
            ++cp[n0 + 1]; ++cp[n1 + 1]; ++cp[n2 + 1];
            ++cp[(n0 < n1 ? n0 : n1) + 1];
            ++cp[(n0 < n2 ? n0 : n2) + 1];
            ++cp[(n1 < n2 ? n1 : n2) + 1];
        }
        for (std::size_t i = 0; i < n; ++i) cp[i + 1] += cp[i];
        std::vector<std::uint32_t> c_cur(c_ptr.begin(), c_ptr.begin() + static_cast<std::ptrdiff_t>(n));
        std::uint32_t* ccp = c_cur.data();
        std::vector<RawTerm> raw(cp[n]);
        RawTerm* rp_raw = raw.data();
        for (std::size_t fi = 0; fi < nf; ++fi) {
            const auto& tri = tp[fi];
            const auto fiu = static_cast<std::uint32_t>(fi);
            auto stiff = [&](int a, int b) {
                const auto [ax, ay] = tri.gradient[a];
                const auto [bx, by] = tri.gradient[b];
                return tri.area2 * (ax * bx + ay * by);
            };
            const std::uint32_t nv3[3] = {inv_p[tri.face[0]], inv_p[tri.face[1]], inv_p[tri.face[2]]};
            rp_raw[ccp[nv3[0]]++] = {nv3[0], fiu, stiff(0, 0)};
            rp_raw[ccp[nv3[1]]++] = {nv3[1], fiu, stiff(1, 1)};
            rp_raw[ccp[nv3[2]]++] = {nv3[2], fiu, stiff(2, 2)};
            auto push_off = [&](int a, int b) {
                const std::uint32_t na = nv3[a], nb = nv3[b];
                const std::uint32_t c = na < nb ? na : nb;
                const std::uint32_t r = na < nb ? nb : na;
                rp_raw[ccp[c]++] = {r, fiu, stiff(a, b)};
            };
            push_off(0, 1);
            push_off(0, 2);
            push_off(1, 2);
        }

        // Parallel per-column sort & unique group count, then parallel lower_slot resolution!
        std::vector<std::uint32_t> col_ng(n + 1, 0);
        std::uint32_t* cng = col_ng.data();
        auto sort_and_count = [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
            for (std::size_t c = beg; c < end; ++c) {
                const std::uint32_t b = cp[c], e = cp[c + 1];
                if (b == e) continue;
                if (e - b > 1) {
                    std::sort(rp_raw + b, rp_raw + e, [](const RawTerm& a, const RawTerm& b_t) {
                        return a.new_row < b_t.new_row || (a.new_row == b_t.new_row && a.fi < b_t.fi);
                    });
                }
                std::uint32_t cnt = 1;
                for (std::uint32_t p = b + 1; p < e; ++p) {
                    if (rp_raw[p].new_row != rp_raw[p - 1].new_row) ++cnt;
                }
                cng[c + 1] = cnt;
            }
        };
        if (pool_) pool_->parallel_chunks(n, 1024, sort_and_count);
        else detail::parallel_chunks(n, 1024, sort_and_count);

        for (std::size_t i = 0; i < n; ++i) cng[i + 1] += cng[i];
        slot_groups.resize(cng[n]);
        slot_refs.resize(cp[n]);
        SlotGroup* sgp = slot_groups.data();
        FaceStiffRef* srp = slot_refs.data();
        auto build_groups = [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
            for (std::size_t c = beg; c < end; ++c) {
                const std::uint32_t b = cp[c], e = cp[c + 1];
                if (b == e) continue;
                const auto cu = static_cast<std::uint32_t>(c);
                std::uint32_t g = cng[c];
                std::uint32_t p = b;
                while (p < e) {
                    const std::uint32_t r_cur = rp_raw[p].new_row;
                    const std::uint32_t rb = p;
                    while (p < e && rp_raw[p].new_row == r_cur) {
                        srp[p] = {rp_raw[p].fi, rp_raw[p].s};
                        ++p;
                    }
                    sgp[g++] = {slim_sym.lower_slot(r_cur, cu), rb, p};
                }
            }
        };
        if (pool_) pool_->parallel_chunks(n, 1024, build_groups);
        else detail::parallel_chunks(n, 1024, build_groups);
        slim_analyzed = true;
    }

    void pcg_solve(const double initial, const double target) {
        if (pin_a == n) {
            std::fill(diag.begin(), diag.end(), Symmetric{proximal, 0, proximal});
            const Triangle* tp = terms.faces.data();
            Symmetric* dp = diag.data();
            const std::size_t nf = terms.faces.size();
            for (std::size_t ti = 0; ti < nf; ++ti) {
                const Triangle& tri = tp[ti];
                for (int k = 0; k < 3; ++k) {
                    const auto [gx, gy] = tri.gradient[k];
                    dp[tri.face[k]].add_scaled(tri.q, tri.area2 * (gx * gx + gy * gy));
                }
            }
        }
        for (auto& block : diag) block = block.inverse();
        std::fill(step.begin(), step.end(), UV{});
        std::fill(direction.begin(), direction.end(), UV{});
        residual = rhs;
        double previous = 0;
        for (std::size_t k = 0; k < std::min<std::size_t>(8192, 4 * n + 32); ++k) {
            for (std::size_t i = 0; i < n; ++i)
                z[i] = diag[i].multiply(residual[i][0], residual[i][1]);
            const double rz = inner(residual, z);
            require(rz > 0 && std::isfinite(rz), "invalid SLIM residual");
            const double beta = previous == 0 ? 0 : rz / previous;
            for (std::size_t i = 0; i < n; ++i)
                for (int j = 0; j < 2; ++j)
                    direction[i][j] = z[i][j] + beta * direction[i][j];
            apply(direction);
            const double curvature = inner(direction, product);
            require(curvature > 0 && std::isfinite(curvature), "invalid SLIM system curvature");
            const double alpha = rz / curvature;
            for (std::size_t i = 0; i < n; ++i)
                for (int j = 0; j < 2; ++j) {
                    step[i][j] += alpha * direction[i][j];
                    residual[i][j] -= alpha * product[i][j];
                }
            previous = rz;
            if (inner(residual, residual) <= target) {
                apply(step);
                for (std::size_t i = 0; i < n; ++i) residual[i] = delta(rhs[i], product[i]);
                if (inner(residual, residual) <= target) return;
                previous = 0;
            }
        }
        (void)initial;
        throw std::runtime_error("SLIM global solve iteration limit exceeded");
    }

public:
    CPU(GeometryTerms& t, Chart& uv, detail::ScopedPool* pool = nullptr)
        : terms(t), n(uv.size()), current(uv), rhs(n), step(n), candidate(n), product(n),
          residual(n), direction(n), z(n), diag(n), face_rhs(t.faces.size()), pool_(pool) {}

    double initial_energy() const { return terms.energy(current, pool_); }

    void assemble() {
        ensure_slim_analyzed();
        const std::size_t nf = terms.faces.size();
        Triangle* tp = terms.faces.data();
        const UV* cur_p = current.data();
        auto* frp = face_rhs.data();
        auto local_work = [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
            for (std::size_t ti = beg; ti < end; ++ti) {
                tp[ti].local_compute(cur_p, frp[ti]);
            }
        };
        if (pool_) pool_->parallel_chunks(nf, 2048, local_work);
        else detail::parallel_chunks(nf, 2048, local_work);

        slim_chol.clear_values();
        UV* rp = rhs.data();
        const std::uint32_t* vfp = vf_ptr.data();
        const VertFaceRef* vfrp = vf_refs.data();
        auto gather_rhs = [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
            for (std::size_t v = beg; v < end; ++v) {
                double r0 = 0.0, r1 = 0.0;
                const std::uint32_t pe = vfp[v + 1];
                for (std::uint32_t p = vfp[v]; p < pe; ++p) {
                    const auto& ref = vfrp[p];
                    const auto& fr = frp[ref.fi];
                    r0 += fr[2 * ref.corner];
                    r1 += fr[2 * ref.corner + 1];
                }
                rp[v] = {r0, r1};
            }
        };
        const SlotGroup* sgp = slot_groups.data();
        const FaceStiffRef* srp = slot_refs.data();
        const std::size_t ng = slot_groups.size();
        auto scatter_mat = [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
            for (std::size_t g = beg; g < end; ++g) {
                const SlotGroup& sg = sgp[g];
                double a00 = 0.0, a01 = 0.0, a11 = 0.0;
                for (std::uint32_t p = sg.ref_beg; p < sg.ref_end; ++p) {
                    const FaceStiffRef& ref = srp[p];
                    const Symmetric& q = tp[ref.fi].q;
                    const double s = ref.s;
                    a00 += s * q.xx;
                    a01 += s * q.xy;
                    a11 += s * q.yy;
                }
                slim_chol.set_symmetric_2x2(sg.slot, a00, a01, a11);
            }
        };
        if (pool_) {
            pool_->parallel_chunks(n, 2048, gather_rhs);
            pool_->parallel_chunks(ng, 4096, scatter_mat);
        } else {
            detail::parallel_chunks(n, 4096, gather_rhs);
            detail::parallel_chunks(ng, 8192, scatter_mat);
        }
        slim_chol.add_diagonal_shift(proximal);
    }

    void analyze() { ensure_slim_analyzed(); }

    void solve() {
        const double initial = inner(rhs, rhs);
        require(std::isfinite(initial), "nonfinite SLIM RHS");
        if (initial == 0) {
            std::fill(step.begin(), step.end(), UV{});
            return;
        }
        const double target = initial * 1e-22;
        if (pin_a == n && slim_analyzed && slim_chol.factor()) {
            slim_chol.solve_into(rhs, step);
            apply(step);
            for (std::size_t i = 0; i < n; ++i) residual[i] = delta(rhs[i], product[i]);
            double res = inner(residual, residual);
            for (int ref = 0; ref < 2 && std::isfinite(res) && res > target; ++ref) {
                slim_chol.solve_into(residual, z);
                for (std::size_t i = 0; i < n; ++i) {
                    step[i][0] += z[i][0];
                    step[i][1] += z[i][1];
                }
                apply(step);
                for (std::size_t i = 0; i < n; ++i) residual[i] = delta(rhs[i], product[i]);
                res = inner(residual, residual);
            }
            if (std::isfinite(res) && res <= target) return;
        }
        pcg_solve(initial, target);
    }

    void prepare_arap(std::size_t a, std::size_t b) {
        pin_a = a;
        pin_b = b;
        arap_free_id.assign(n, kAbsentSz);
        arap_free_verts.clear();
        arap_free_verts.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            if (i != a && i != b) {
                arap_free_id[i] = arap_free_verts.size();
                arap_free_verts.push_back(i);
            }
        }
        const std::size_t n_free = arap_free_verts.size();
        arap_rhs_u.resize(n_free);
        arap_rhs_v.resize(n_free);
        arap_sol_u.resize(n_free);
        arap_sol_v.resize(n_free);
        if (n_free == 0) {
            arap_prepared = true;
            arap_ok = true;
            return;
        }
        std::vector<std::array<std::size_t, 2>> free_edges;
        free_edges.reserve(terms.faces.size() * 3);
        for (const auto& tri : terms.faces) {
            const auto [i0, i1, i2] = tri.face;
            if (i0 != a && i0 != b && i1 != a && i1 != b)
                free_edges.push_back({std::min(arap_free_id[i0], arap_free_id[i1]),
                                      std::max(arap_free_id[i0], arap_free_id[i1])});
            if (i0 != a && i0 != b && i2 != a && i2 != b)
                free_edges.push_back({std::min(arap_free_id[i0], arap_free_id[i2]),
                                      std::max(arap_free_id[i0], arap_free_id[i2])});
            if (i1 != a && i1 != b && i2 != a && i2 != b)
                free_edges.push_back({std::min(arap_free_id[i1], arap_free_id[i2]),
                                      std::max(arap_free_id[i1], arap_free_id[i2])});
        }
        std::sort(free_edges.begin(), free_edges.end());
        free_edges.erase(std::unique(free_edges.begin(), free_edges.end()), free_edges.end());

        arap_sym.analyze(n_free, free_edges);
        arap_chol.prepare(arap_sym);
        for (const auto& tri : terms.faces) {
            for (int k = 0; k < 3; ++k) {
                const std::size_t vk = tri.face[k];
                const std::size_t fk = arap_free_id[vk];
                if (fk == kAbsentSz) continue;
                const auto [kx, ky] = tri.gradient[k];
                arap_chol.add_diagonal(fk, tri.area2 * (kx * kx + ky * ky));
                for (int m = k + 1; m < 3; ++m) {
                    const std::size_t vm = tri.face[m];
                    const std::size_t fm = arap_free_id[vm];
                    if (fm == kAbsentSz) continue;
                    const auto [mx, my] = tri.gradient[m];
                    arap_chol.scatter_symmetric(fk, fm, tri.area2 * (kx * mx + ky * my));
                }
            }
        }
        arap_ok = arap_chol.factor();
        arap_prepared = true;
    }

    void arap_step(std::size_t a, std::size_t b) {
        if (!arap_prepared) prepare_arap(a, b);
        pin_a = a;
        pin_b = b;
        std::fill(rhs.begin(), rhs.end(), UV{});
        std::fill(diag.begin(), diag.end(), Symmetric{});
        for (auto& tri : terms.faces) {
            const auto [u, v, w, t] = tri.jacobian(current);
            const double length = std::hypot(u + t, w - v);
            require(length > 0 && std::isfinite(length), "singular ARAP rotation");
            const double c = (u + t) / length, s = (w - v) / length;
            tri.q = {1, 0, 1};
            tri.scatter({c - u, -s - v, s - w, c - t}, rhs);
            for (int k = 0; k < 3; ++k) {
                const auto [x, y] = tri.gradient[k];
                diag[tri.face[k]].add_scaled(tri.q, tri.area2 * (x * x + y * y));
            }
        }
        rhs[a] = rhs[b] = UV{};

        const double initial = inner(rhs, rhs);
        require(std::isfinite(initial), "nonfinite SLIM RHS");
        if (initial == 0) {
            std::fill(step.begin(), step.end(), UV{});
            return;
        }
        const double target = initial * 1e-22;
        bool solved = false;
        if (arap_ok && arap_free_verts.size() > 0) {
            const std::size_t n_free = arap_free_verts.size();
            for (std::size_t fi = 0; fi < n_free; ++fi) {
                const std::size_t vi = arap_free_verts[fi];
                arap_rhs_u[fi] = rhs[vi][0];
                arap_rhs_v[fi] = rhs[vi][1];
            }
            arap_chol.solve2_into(arap_rhs_u, arap_rhs_v, arap_sol_u, arap_sol_v);
            step[a] = step[b] = UV{};
            for (std::size_t fi = 0; fi < n_free; ++fi) {
                step[arap_free_verts[fi]] = {arap_sol_u[fi], arap_sol_v[fi]};
            }
            apply(step);
            for (std::size_t i = 0; i < n; ++i) residual[i] = delta(rhs[i], product[i]);
            double res = inner(residual, residual);
            for (int ref = 0; ref < 2 && std::isfinite(res) && res > target; ++ref) {
                for (std::size_t fi = 0; fi < n_free; ++fi) {
                    const std::size_t vi = arap_free_verts[fi];
                    arap_rhs_u[fi] = residual[vi][0];
                    arap_rhs_v[fi] = residual[vi][1];
                }
                arap_chol.solve2_into(arap_rhs_u, arap_rhs_v, arap_sol_u, arap_sol_v);
                for (std::size_t fi = 0; fi < n_free; ++fi) {
                    const std::size_t vi = arap_free_verts[fi];
                    step[vi][0] += arap_sol_u[fi];
                    step[vi][1] += arap_sol_v[fi];
                }
                apply(step);
                for (std::size_t i = 0; i < n; ++i) residual[i] = delta(rhs[i], product[i]);
                res = inner(residual, residual);
            }
            solved = std::isfinite(res) && res <= target;
        }
        if (!solved) pcg_solve(initial, target);

        for (std::size_t i = 0; i < n; ++i) if (i != a && i != b)
            for (int axis = 0; axis < 2; ++axis) current[i][axis] += step[i][axis];
    }

    double bound() const {
        const std::size_t nf = terms.faces.size();
        const Triangle* tp = terms.faces.data();
        const UV* cur_p = current.data();
        const UV* stp_p = step.data();
        const std::size_t nt = pool_
            ? ((nf < 8192) ? 1 : std::clamp<std::size_t>(nf / 4096, 1, pool_->size()))
            : detail::surface_threads(nf, 4096);
        if (nt <= 1) {
            double result = 1;
            for (std::size_t fi = 0; fi < nf; ++fi) {
                const auto [i, j, k] = tp[fi].face;
                const UV u = delta(cur_p[j], cur_p[i]), v = delta(cur_p[k], cur_p[i]);
                const UV du = delta(stp_p[j], stp_p[i]), dv = delta(stp_p[k], stp_p[i]);
                result = std::min(result, limit(cross(du, dv), cross(du, v) + cross(u, dv), cross(u, v)));
            }
            return result;
        }
        std::vector<double> partial(nt, 1.0);
        auto work = [&](std::size_t tid, std::size_t, std::size_t beg, std::size_t end) {
            double local = 1.0;
            for (std::size_t fi = beg; fi < end; ++fi) {
                const auto [i, j, k] = tp[fi].face;
                const UV u = delta(cur_p[j], cur_p[i]), v = delta(cur_p[k], cur_p[i]);
                const UV du = delta(stp_p[j], stp_p[i]), dv = delta(stp_p[k], stp_p[i]);
                local = std::min(local, limit(cross(du, dv), cross(du, v) + cross(u, dv), cross(u, v)));
            }
            partial[tid] = local;
        };
        if (pool_) pool_->parallel_chunks(nf, 4096, work);
        else detail::parallel_chunks(nf, 4096, work);
        return *std::min_element(partial.begin(), partial.end());
    }

    double trial(double t) {
        UV* cp = candidate.data();
        const UV* cur_p = current.data();
        const UV* stp_p = step.data();
        auto work = [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
            for (std::size_t i = beg; i < end; ++i) {
                cp[i][0] = cur_p[i][0] + t * stp_p[i][0];
                cp[i][1] = cur_p[i][1] + t * stp_p[i][1];
            }
        };
        if (pool_) pool_->parallel_chunks(n, 8192, work);
        else detail::parallel_chunks(n, 16384, work);
        return terms.energy(candidate, pool_);
    }

    void accept() { current.swap(candidate); }

    void finish() {
        UV low = current[0];
        for (const auto& p : current)
            for (int j = 0; j < 2; ++j) low[j] = std::min(p[j], low[j]);
        for (auto& p : current) p = delta(p, low);
    }
};

void device(const Path& path, Mesh& mesh, std::size_t edges, wf_slim_input_v1 in, wf_slim_output_v1& out) {
    std::error_code ec;
    require(path.is_absolute() &&
                std::filesystem::is_regular_file(std::filesystem::symlink_status(path, ec)) && !ec,
            "expected absolute path to a trusted cuDSS library");
    const auto resolved = std::filesystem::canonical(path, ec);
    require(!ec, "cannot resolve trusted cuDSS library");
    struct Closer { void operator()(void* h) const { dlclose(h); } };
    std::unique_ptr<void, Closer> handle(dlopen(resolved.c_str(), RTLD_NOW | RTLD_LOCAL));
    if (!handle) {
        const char* message = dlerror();
        throw std::runtime_error(message ? message : "cannot load cuDSS SLIM library");
    }
    const auto solve = reinterpret_cast<decltype(&wf_slim_solve_v1)>(dlsym(handle.get(), "wf_slim_solve_v1"));
    require(solve != nullptr, "cuDSS SLIM ABI missing");
    std::vector<double> xyz, seed, result(2 * mesh.uv.size(), std::numeric_limits<double>::quiet_NaN());
    std::vector<int32_t> faces;
    xyz.reserve(3 * mesh.vertices.size());
    seed.reserve(result.size());
    faces.reserve(3 * mesh.faces.size());
    for (const auto& v : mesh.vertices) xyz.insert(xyz.end(), v.begin(), v.end());
    for (const auto& t : mesh.uv) seed.insert(seed.end(), t.begin(), t.end());
    for (const auto& f : mesh.faces) for (auto i : f) faces.push_back(static_cast<int32_t>(i));
    in.xyz = xyz.data();
    in.xyz_count = xyz.size();
    in.faces = faces.data();
    in.face_index_count = faces.size();
    in.seed = seed.data();
    in.seed_count = seed.size();
    out.uv = result.data();
    out.uv_capacity = result.size();
    char error[1024]{};
    double* history = out.history;
    if (solve(&in, &out, error, sizeof(error))) {
        error[sizeof(error) - 1] = 0;
        throw std::runtime_error(std::string("cuDSS SLIM failed: ") + error);
    }
    require(out.struct_size == sizeof(out) && out.uv == result.data() && out.history == history &&
            out.history_capacity == std::size_t(in.max_iterations) + 1,
            "incomplete cuDSS SLIM report");
    slim::check_report(out, mesh.vertices.size(), mesh.faces.size(), edges, in.max_iterations);
    for (std::size_t i = 0; i < mesh.uv.size(); ++i) mesh.uv[i] = {result[2 * i], result[2 * i + 1]};
}

SlimReport refine(Mesh& mesh, std::size_t iterations, double rtol, const Path* library) {
    require(iterations > 0 && iterations <= 10'000 && rtol >= 0 && rtol < 1 &&
            std::isfinite(rtol), "invalid SLIM iteration budget or relative tolerance");
    detail::ScopedPool slim_pool(16);
    const auto chart = detail::check_chart_details(mesh, false, &slim_pool);
    GeometryTerms terms(mesh, &slim_pool);
    Mesh output = mesh;
    SlimReport report;
    report.history.resize(iterations + 1);
    wf_slim_input_v1 in{};
    in.struct_size = sizeof(in);
    in.max_iterations = static_cast<int>(iterations);
    in.tolerance = rtol;
    in.timeout_s = 3600;
    wf_slim_output_v1 out{};
    out.struct_size = sizeof(out);
    out.history = report.history.data();
    out.history_capacity = report.history.size();
    if (library) {
        device(*library, output, chart.edges, in, out);
    } else {
        wf::slim_probe::Mesh problem{};
        problem.total_area = terms.area;
        CPU backend(terms, output.uv, &slim_pool);
        wf::slim_probe::iterate(in, problem, out, wf::slim_probe::Clock::now(), backend);
    }
    require(out.iterations > 0 && out.iterations <= in.max_iterations &&
            (out.converged == 0 || out.converged == 1) && out.clipped <= std::size_t(out.iterations) &&
            out.backtracks <= 12 * std::size_t(out.iterations), "invalid SLIM iteration report");
    report.iterations = static_cast<std::size_t>(out.iterations);
    report.history.resize(report.iterations + 1);
    report.initial_energy = report.history.front();
    report.final_energy = report.history.back();
    report.accepted = out.accepted;
    report.clipped = out.clipped;
    report.backtracks = out.backtracks;
    report.converged = out.converged != 0;
    std::size_t decreases = 0;
    bool early = false;
    for (std::size_t i = 1; i <= report.iterations; ++i) {
        const double a = report.history[i - 1], b = report.history[i];
        require(!early && a >= b && b > 0 && std::isfinite(a), "invalid SLIM energy history");
        decreases += a > b;
        early = i >= 2 && (a - b) / a < rtol;
    }
    require(decreases == report.accepted && early == report.converged &&
            (early || report.iterations == iterations), "inconsistent SLIM stopping history");
    auto verify = [&](const Chart& uv, double recorded) {
        const double actual = terms.energy(uv, &slim_pool) / terms.area;
        require(std::isfinite(actual) && std::abs(actual - recorded) <= 1e-10 * recorded,
                "inconsistent SLIM UV energy");
    };
    verify(mesh.uv, report.initial_energy);
    verify(output.uv, report.final_energy);
    report.metric_pass = detail::check_chart_bounds(output, false, &slim_pool).metric_pass;
    mesh.uv.swap(output.uv);
    return report;
}
} // namespace

void slim::check_report(const wf_slim_output_v1& out, std::size_t n, std::size_t nf,
                        std::size_t edges, int max_iterations) {
    require(out.iterations > 0 && out.iterations <= max_iterations && out.analyses == 1 &&
            out.trace == nullptr && out.trace_capacity == 0, "invalid resident cuDSS SLIM solve");
    const auto steps = static_cast<std::uint64_t>(out.iterations);
    // Accepted steps reject at most 11 trials. Every other step exhausts all 12.
    require(out.factorizations == steps && out.accepted <= steps &&
            out.backtracks >= 12*(steps-out.accepted) && out.backtracks <= 12*steps-out.accepted,
            "inconsistent cuDSS SLIM trial counts");

    // Upper CSR has three scalar entries per diagonal 2x2 block and four per
    // distinct mesh edge. Derive this from the validated seed, not the plugin.
    const std::uint64_t nnz = 3*n + 4*edges;
    require(out.nnz > 0 && static_cast<std::uint64_t>(out.nnz) == nnz, "invalid cuDSS SLIM sparsity");
    // Match the resident buffers in step.cpp. Read one initial objective, a
    // bound per step, one objective per trial and the final UVs. No trace.
    const auto upload = 4*(27*nf + 5*n + 3*nnz + 3) + 8*(2*n + 7*nf);
    const auto arrays = upload + 8*(9*nf + nnz + 6*n + 2*((nf+255)/256));
    const auto download = 8*(1 + steps + out.accepted + out.backtracks + 2*n);
    require(out.upload_bytes == upload && out.array_bytes == arrays && out.download_bytes == download,
            "inconsistent cuDSS SLIM buffers or transfers");
    for (double t : {out.host_setup_s,out.compile_s,out.setup_s,out.assembly_s,out.factor_s,
                     out.search_s,out.iteration_s,out.seconds})
        require(std::isfinite(t) && t >= 0, "invalid cuDSS SLIM timing");
    require(out.host_setup_s <= out.setup_s && out.compile_s > 0 && out.compile_s <= out.setup_s &&
            out.setup_s <= out.seconds && out.iteration_s > 0 && out.iteration_s <= out.seconds &&
            out.assembly_s <= out.iteration_s && out.factor_s <= out.iteration_s &&
            out.search_s <= out.iteration_s, "inconsistent cuDSS SLIM timing");

    // Translation leaves the energy unchanged, so verify both minima directly.
    require(out.uv && out.uv_capacity == 2*n && n > 0, "invalid cuDSS SLIM output size");
    for (std::size_t axis : {0,1}) {
        double low = out.uv[axis];
        for (std::size_t i = axis; i < 2*n; i += 2) {
            require(std::isfinite(out.uv[i]), "nonfinite cuDSS SLIM coordinate");
            low = std::min(low,out.uv[i]);
        }
        require(low == 0, "untranslated cuDSS SLIM output");
    }
}

// Solve the element ARAP global step with both pinned displacements
// eliminated. Each local matrix is the closest proper 2D rotation.
std::array<std::size_t, 2> refine_arap(Mesh& mesh, std::span<const std::size_t> boundary) {
    check_chart(mesh, false);
    require(boundary.size() >= 3, "ARAP requires a disk boundary");
    for (auto i : boundary) require(i < mesh.uv.size(), "invalid ARAP boundary");
    const auto& uv = mesh.uv;
    const auto left = *std::min_element(boundary.begin(), boundary.end(), [&](auto i, auto j) {
        return uv[i] == uv[j] ? i < j : uv[i] < uv[j];
    });
    const auto distance = [&](auto i) {
        const auto d = delta(uv[i], uv[left]);
        return d[0] * d[0] + d[1] * d[1];
    };
    const auto far = *std::max_element(boundary.begin(), boundary.end(), [&](auto i, auto j) {
        return distance(i) == distance(j) ? i > j : distance(i) < distance(j);
    });
    require(far != left && std::isfinite(distance(far)), "invalid ARAP pins");
    GeometryTerms terms(mesh);
    Chart current = uv;
    CPU backend(terms, current);
    backend.prepare_arap(left, far);
    for (int k = 0; k < 20; ++k) backend.arap_step(left, far);
    require(current[left] == uv[left] && current[far] == uv[far], "ARAP pins changed");
    mesh.uv.swap(current);
    try { (void)detail::check_chart_bounds(mesh, false); }
    catch (...) { mesh.uv.swap(current); throw; }
    return {left, far};
}

SlimReport refine_slim(Mesh& mesh, std::size_t iterations, double rtol) {
    return refine(mesh, iterations, rtol, nullptr);
}

SlimReport refine_cudss(Mesh& mesh, std::size_t iterations, double rtol, const Path& absolute_library) {
    return refine(mesh, iterations, rtol, &absolute_library);
}

SlimReport refine_surface_cuda(Mesh& mesh, std::size_t iterations, double rtol,
                               const Path& surface_cuda_library, const std::string& precision) {
    require(iterations > 0 && iterations <= 10'000 && rtol >= 0 && rtol < 1 &&
            std::isfinite(rtol), "invalid SLIM iteration budget or relative tolerance");
    detail::SurfaceCudaPlugin plugin(surface_cuda_library);
    require(plugin.slim_v2 != nullptr, "GPU surface plugin missing wf_cuda_slim_v2");
    (void)check_chart_cuda(mesh, surface_cuda_library, false);

    const std::size_t nv = mesh.vertices.size();
    const std::size_t nf = mesh.faces.size();
    std::vector<double> xyz(nv * 3), seed(nv * 2), out_uv(nv * 2);
    std::vector<std::int32_t> faces(nf * 3);
    for (std::size_t i = 0; i < nv; ++i) {
        xyz[3 * i + 0] = mesh.vertices[i][0];
        xyz[3 * i + 1] = mesh.vertices[i][1];
        xyz[3 * i + 2] = mesh.vertices[i][2];
        seed[2 * i + 0] = mesh.uv[i][0];
        seed[2 * i + 1] = mesh.uv[i][1];
    }
    for (std::size_t fi = 0; fi < nf; ++fi) {
        faces[3 * fi + 0] = static_cast<std::int32_t>(mesh.faces[fi][0]);
        faces[3 * fi + 1] = static_cast<std::int32_t>(mesh.faces[fi][1]);
        faces[3 * fi + 2] = static_cast<std::int32_t>(mesh.faces[fi][2]);
    }
    SlimReport report;
    report.history.resize(iterations + 1);
    wf_cuda_slim_in_v2 in{};
    in.struct_size = sizeof(in);
    in.device = -1;
    in.precision_mode = detail::parse_surface_precision(precision);
    in.max_iterations = static_cast<int>(iterations);
    in.tolerance = rtol;
    in.timeout_s = 3600.0;
    in.xyz = xyz.data();
    in.faces = faces.data();
    in.seed = seed.data();
    in.xyz_count = xyz.size();
    in.face_index_count = faces.size();
    in.seed_count = seed.size();

    wf_cuda_slim_out_v2 out{};
    out.struct_size = sizeof(out);
    out.uv = out_uv.data();
    out.uv_capacity = out_uv.size();
    out.history = report.history.data();
    out.history_capacity = report.history.size();
    char err[1024]{};
    if (plugin.slim_v2(&in, &out, err, sizeof(err)) != 0) {
        err[sizeof(err) - 1] = '\0';
        throw std::runtime_error(std::string("GPU SLIM failed: ") + err);
    }
    require(out.iterations > 0 && out.iterations <= in.max_iterations, "invalid GPU SLIM iterations");
    Mesh candidate = mesh;
    for (std::size_t i = 0; i < nv; ++i) candidate.uv[i] = {out_uv[2 * i], out_uv[2 * i + 1]};
    report.iterations = static_cast<std::size_t>(out.iterations);
    report.history.resize(report.iterations + 1);
    report.initial_energy = report.history.front();
    report.final_energy = report.history.back();
    report.accepted = out.accepted;
    report.clipped = out.clipped;
    report.backtracks = out.backtracks;
    report.converged = out.converged != 0;
    report.metric_pass = check_chart_cuda(candidate, surface_cuda_library, false);
    mesh.uv.swap(candidate.uv);
    return report;
}
} // namespace wf::flow
