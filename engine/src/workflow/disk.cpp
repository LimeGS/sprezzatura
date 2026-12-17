#include "axes.hpp"
#include "wf/disk.hpp"
#include "wf/arrays.hpp"
#include "wf/mesh.hpp"
#include "wf/pipeline.hpp"
#include "wf/slim_cpu.hpp"
#include "mesh_detail.hpp"
#include "surface_solver.hpp"
#include "transactions.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace wf::flow {
namespace {
using Index = std::size_t;
using Values = std::vector<double>;
using UV = std::array<double, 2>;
constexpr Index kAbsentIdx = std::numeric_limits<Index>::max();

void check(bool ok, const char* why) {
    if (!ok) throw std::invalid_argument(why);
}
Vec diff(const Vec& a, const Vec& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
double norm(const Vec& v) { return std::hypot(v[0], v[1], v[2]); }

struct DiskGraph {
    Index n = 0;
    std::vector<Index> row_ptr;
    std::vector<Index> col_idx;
    Values mvc_raw;
    Values mvc_norm;
};

DiskGraph build_graph(const Mesh& mesh) {
    const Index n = mesh.vertices.size();
    const auto& v = mesh.vertices;
    struct HalfLink {
        Index from;
        Index to;
        double weight;
    };
    std::vector<HalfLink> raw;
    raw.reserve(mesh.faces.size() * 6);
    for (const auto& f : mesh.faces) {
        for (Index k = 0; k < 3; ++k) {
            const auto i = f[k], j = f[(k + 1) % 3], l = f[(k + 2) % 3];
            const auto a = diff(v[j], v[i]), b = diff(v[l], v[i]);
            const double la = norm(a), lb = norm(b);
            const double product = la * lb;
            const double dot_ab = std::inner_product(a.begin(), a.end(), b.begin(), 0.);
            const double cross_ab = std::hypot(a[1] * b[2] - a[2] * b[1],
                                               a[2] * b[0] - a[0] * b[2],
                                               a[0] * b[1] - a[1] * b[0]);
            const double half = dot_ab >= 0 ? cross_ab / (product + dot_ab)
                                            : (product - dot_ab) / cross_ab;
            raw.push_back({i, j, half / la});
            raw.push_back({i, l, half / lb});
        }
    }
    std::sort(raw.begin(), raw.end(), [](const HalfLink& x, const HalfLink& y) {
        return x.from < y.from || (x.from == y.from && x.to < y.to);
    });

    DiskGraph g;
    g.n = n;
    g.row_ptr.assign(n + 1, 0);
    g.col_idx.reserve(raw.size() / 2 + n);
    g.mvc_raw.reserve(raw.size() / 2 + n);

    Index pos = 0;
    const Index total_raw = raw.size();
    for (Index i = 0; i < n; ++i) {
        Index deg_pos = pos;
        while (deg_pos < total_raw && raw[deg_pos].from == i) ++deg_pos;
        for (Index q = pos; q < deg_pos;) {
            const Index to = raw[q].to;
            double sum_w = raw[q].weight;
            ++q;
            while (q < deg_pos && raw[q].to == to) {
                sum_w += raw[q].weight;
                ++q;
            }
            g.col_idx.push_back(to);
            g.mvc_raw.push_back(sum_w);
        }
        g.row_ptr[i + 1] = g.col_idx.size();
        pos = deg_pos;
    }
    return g;
}

void compute_mvc_norm(DiskGraph& g) {
    g.mvc_norm.resize(g.mvc_raw.size());
    for (Index i = 0; i < g.n; ++i) {
        double total = 0;
        for (Index p = g.row_ptr[i]; p < g.row_ptr[i + 1]; ++p) total += g.mvc_raw[p];
        for (Index p = g.row_ptr[i]; p < g.row_ptr[i + 1]; ++p) {
            const double w = g.mvc_raw[p] / total;
            check(w > 0 && std::isfinite(w), "invalid disk weight");
            g.mvc_norm[p] = w;
        }
    }
}

// Principal axes of the centered world coordinates. Resolve ties by
// original axis order, then align the chart with the area-weighted normal.
void project_pca(Mesh& mesh) {
    auto dot = [](Vec a, Vec b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
    auto cross = [](Vec a, Vec b) -> Vec {
        return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
    };
    Vec mean{}, normal{};
    const auto& v = mesh.vertices;
    for (auto x : v) for (Index k = 0; k < 3; ++k) mean[k] += x[k] / static_cast<double>(v.size());
    for (auto f : mesh.faces) {
        auto n = cross(diff(v[f[1]], v[f[0]]), diff(v[f[2]], v[f[0]]));
        for (Index k = 0; k < 3; ++k) normal[k] += n[k];
    }
    auto [u, w] = detail::principal_axes(v, mean);
    if (dot(cross(u, w), normal) < 0) for (auto& x : w) x = -x;
    mesh.uv.clear();
    for (auto p : v) mesh.uv.push_back({dot(diff(p, mean), u), dot(diff(p, mean), w)});
    auto low = mesh.uv.front();
    for (auto uv : mesh.uv) for (Index k : {0, 1}) low[k] = std::min(low[k], uv[k]);
    for (auto& uv : mesh.uv) for (Index k : {0, 1}) uv[k] -= low[k];
    detail::check_chart_bounds(mesh, false);
}

double inner(const Values& a, const Values& b) {
    return static_cast<double>(std::inner_product(a.begin(), a.end(), b.begin(), 0.L));
}

template <class ApplyPrecond>
void bicgstab_csr(const DiskGraph& g, const std::vector<Index>& free_verts,
                  const std::vector<Index>& free_id, bool uniform,
                  Mesh& mesh, Index axis, ApplyPrecond&& apply_precond) {
    const Index nf = free_verts.size();
    if (nf == 0) return;
    Values rhs(nf), x(nf), r(nf), shadow(nf), p(nf), p_hat(nf), v(nf), s(nf), s_hat(nf), t(nf);
    for (Index fi = 0; fi < nf; ++fi) {
        const Index i = free_verts[fi];
        x[fi] = mesh.uv[i][axis];
        const Index rb = g.row_ptr[i], re = g.row_ptr[i + 1];
        const double inv_deg = uniform ? 1.0 / static_cast<double>(re - rb) : 0.0;
        double bval = 0;
        for (Index q = rb; q < re; ++q) {
            const Index j = g.col_idx[q];
            if (free_id[j] == kAbsentIdx) {
                const double wij = uniform ? inv_deg : g.mvc_norm[q];
                bval += wij * mesh.uv[j][axis];
            }
        }
        rhs[fi] = bval;
    }

    auto apply = [&](const Values& input, Values& output) {
        for (Index fi = 0; fi < nf; ++fi) {
            const Index i = free_verts[fi];
            const Index rb = g.row_ptr[i], re = g.row_ptr[i + 1];
            const double inv_deg = uniform ? 1.0 / static_cast<double>(re - rb) : 0.0;
            double total = input[fi];
            for (Index q = rb; q < re; ++q) {
                const Index fj = free_id[g.col_idx[q]];
                if (fj != kAbsentIdx) {
                    const double wij = uniform ? inv_deg : g.mvc_norm[q];
                    total -= wij * input[fj];
                }
            }
            output[fi] = total;
        }
    };

    const double scale = inner(rhs, rhs);
    check(std::isfinite(scale), "invalid disk RHS");
    const double tolerance = scale * 1e-22;
    if (scale == 0) {
        for (Index fi = 0; fi < nf; ++fi) mesh.uv[free_verts[fi]][axis] = 0;
        return;
    }

    double previous = 1, alpha = 1, omega = 1;
    bool restart = true;
    for (Index iteration = 0; iteration < 20000; ++iteration) {
        if (restart || iteration % 256 == 0) {
            apply(x, t);
            for (Index i = 0; i < nf; ++i) r[i] = rhs[i] - t[i];
            if (inner(r, r) <= tolerance) {
                for (Index fi = 0; fi < nf; ++fi) mesh.uv[free_verts[fi]][axis] = x[fi];
                return;
            }
            shadow = r;
            p = r;
            restart = true;
        }
        const double rho = inner(shadow, r);
        if (!restart && rho != 0) {
            const double beta = (rho / previous) * (alpha / omega);
            for (Index i = 0; i < nf; ++i) p[i] = r[i] + beta * (p[i] - omega * v[i]);
        }
        apply_precond(p, p_hat);
        apply(p_hat, v);
        const double denom = inner(shadow, v);
        if (rho == 0 || denom == 0) {
            for (Index i = 0; i < nf; ++i) x[i] += r[i];
            restart = true;
            continue;
        }
        alpha = rho / denom;
        for (Index i = 0; i < nf; ++i) {
            s[i] = r[i] - alpha * v[i];
            x[i] += alpha * p_hat[i];
        }
        restart = true;
        if (inner(s, s) <= tolerance) continue;
        apply_precond(s, s_hat);
        apply(s_hat, t);
        const double tt = inner(t, t);
        check(tt > 0 && std::isfinite(tt), "singular disk solve");
        omega = inner(t, s) / tt;
        if (omega == 0) continue;
        for (Index i = 0; i < nf; ++i) {
            x[i] += omega * s_hat[i];
            r[i] = s[i] - omega * t[i];
        }
        previous = rho;
        restart = inner(r, r) <= tolerance;
    }
    throw std::runtime_error("disk solve did not meet the true residual tolerance");
}

void initialize(Disk& disk, bool mvc) {
    auto& mesh = disk.mesh;
    const auto& ring = disk.boundary;
    const auto& v = mesh.vertices;
    std::vector<bool> fixed(v.size());
    mesh.uv.resize(v.size());
    Values length(ring.size() + 1);
    for (Index i = 0; i < ring.size(); ++i)
        length[i + 1] = length[i] + norm(diff(v[ring[i]], v[ring[(i + 1) % ring.size()]]));
    check(length.back() > 0 && std::isfinite(length.back()), "invalid disk perimeter");
    for (Index i = 0; i < ring.size(); ++i) {
        const double angle = 2 * std::numbers::pi * (length[i] / length.back());
        fixed[ring[i]] = true;
        mesh.uv[ring[i]] = {std::cos(angle), std::sin(angle)};
    }

    DiskGraph g = build_graph(mesh);
    std::vector<Index> free_id(v.size(), kAbsentIdx);
    std::vector<Index> free_verts;
    free_verts.reserve(v.size());
    for (Index i = 0; i < v.size(); ++i) {
        if (!fixed[i]) {
            free_id[i] = free_verts.size();
            free_verts.push_back(i);
        }
    }
    const Index nf = free_verts.size();

    detail::SymbolicCholesky sym;
    detail::RealCholesky chol;
    if (nf > 0) {
        std::vector<std::array<Index, 2>> free_edges;
        free_edges.reserve(g.col_idx.size() / 2);
        for (Index fi = 0; fi < nf; ++fi) {
            const Index i = free_verts[fi];
            for (Index q = g.row_ptr[i]; q < g.row_ptr[i + 1]; ++q) {
                const Index j = g.col_idx[q];
                const Index fj = free_id[j];
                if (fj != kAbsentIdx && fi < fj) free_edges.push_back({fi, fj});
            }
        }
        sym.analyze(nf, free_edges);
        chol.prepare(sym);
        for (Index fi = 0; fi < nf; ++fi) {
            const Index i = free_verts[fi];
            const Index rb = g.row_ptr[i], re = g.row_ptr[i + 1];
            const double deg = static_cast<double>(re - rb);
            check(deg > 0 && std::isfinite(1.0 / deg), "invalid disk weight");
            chol.add_diagonal(fi, deg);
            for (Index q = rb; q < re; ++q) {
                const Index fj = free_id[g.col_idx[q]];
                if (fj != kAbsentIdx && fi < fj) chol.scatter_symmetric(fi, fj, -1.0);
            }
        }
        Values rhs0(nf), rhs1(nf), sol0(nf), sol1(nf);
        for (Index fi = 0; fi < nf; ++fi) {
            const Index i = free_verts[fi];
            double b0 = 0, b1 = 0;
            for (Index q = g.row_ptr[i]; q < g.row_ptr[i + 1]; ++q) {
                const Index j = g.col_idx[q];
                if (fixed[j]) {
                    b0 += mesh.uv[j][0];
                    b1 += mesh.uv[j][1];
                }
            }
            rhs0[fi] = b0;
            rhs1[fi] = b1;
        }
        bool direct_ok = chol.factor();
        if (direct_ok) {
            chol.solve2_into(rhs0, rhs1, sol0, sol1);
            for (Index fi = 0; fi < nf; ++fi) {
                mesh.uv[free_verts[fi]] = {sol0[fi], sol1[fi]};
            }
            for (Index axis : {0, 1}) {
                Values r(nf), dx(nf);
                for (int ref = 0; ref < 2; ++ref) {
                    long double scale = 0, rr = 0;
                    for (Index fi = 0; fi < nf; ++fi) {
                        const Index i = free_verts[fi];
                        const Index rb = g.row_ptr[i], re = g.row_ptr[i + 1];
                        const double inv_deg = 1.0 / static_cast<double>(re - rb);
                        double bval = 0, res = mesh.uv[i][axis];
                        for (Index q = rb; q < re; ++q) {
                            const Index j = g.col_idx[q];
                            if (fixed[j]) bval += inv_deg * mesh.uv[j][axis];
                            res -= inv_deg * mesh.uv[j][axis];
                        }
                        const double residual_i = -res;
                        scale += bval * bval;
                        rr += residual_i * residual_i;
                        r[fi] = residual_i * static_cast<double>(re - rb);
                    }
                    if (rr <= scale * 1e-22 && std::isfinite(static_cast<double>(scale))) break;
                    chol.solve_into(r, dx);
                    for (Index fi = 0; fi < nf; ++fi) mesh.uv[free_verts[fi]][axis] += dx[fi];
                }
            }
            // Final exact row-normalized verification before accepting direct solution.
            for (Index axis : {0, 1}) {
                long double scale = 0, rr = 0;
                for (Index fi = 0; fi < nf; ++fi) {
                    const Index i = free_verts[fi];
                    const Index rb = g.row_ptr[i], re = g.row_ptr[i + 1];
                    const double inv_deg = 1.0 / static_cast<double>(re - rb);
                    double bval = 0, ax = mesh.uv[i][axis];
                    for (Index q = rb; q < re; ++q) {
                        const Index j = g.col_idx[q];
                        if (fixed[j]) bval += inv_deg * mesh.uv[j][axis];
                        else ax -= inv_deg * mesh.uv[j][axis];
                    }
                    const double res = bval - ax;
                    scale += bval * bval;
                    rr += res * res;
                }
                if (!(rr <= scale * 1e-22 && std::isfinite(static_cast<double>(scale)))) {
                    direct_ok = false;
                }
            }
        }
        if (!direct_ok) {
            for (Index fi = 0; fi < nf; ++fi) mesh.uv[free_verts[fi]] = {0.0, 0.0};
            auto id_pre = [](const Values& in, Values& out) { out = in; };
            for (Index axis : {0, 1}) bicgstab_csr(g, free_verts, free_id, true, mesh, axis, id_pre);
        }
    }

    {
        double world = 0, plane = 0;
        UV low = mesh.uv.front();
        for (Index i = 0; i < v.size(); ++i) {
            const auto& a = mesh.uv[i];
            for (Index k : {0, 1}) low[k] = std::min(low[k], a[k]);
            for (Index q = g.row_ptr[i]; q < g.row_ptr[i + 1]; ++q) {
                const Index j = g.col_idx[q];
                if (i < j) {
                    const auto& b = mesh.uv[j];
                    world += norm(diff(v[i], v[j]));
                    plane += std::hypot(a[0] - b[0], a[1] - b[1]);
                }
            }
        }
        const double scale = world / plane;
        check(scale > 0 && std::isfinite(scale), "invalid disk scale");
        for (auto& uv : mesh.uv) for (Index k : {0, 1}) uv[k] = (uv[k] - low[k]) * scale;
    }
    detail::check_chart_bounds(mesh, false);

    if (mvc) {
        compute_mvc_norm(g);
        if (nf > 0) {
            chol.clear_values();
            Values s_diag(nf, 0.0);
            auto lookup_weight = [&](Index from, Index to) -> double {
                const Index rb = g.row_ptr[from], re = g.row_ptr[from + 1];
                const auto* beg = g.col_idx.data() + rb;
                const auto* end = g.col_idx.data() + re;
                const auto* it = std::lower_bound(beg, end, to);
                if (it != end && *it == to) return g.mvc_norm[rb + static_cast<Index>(it - beg)];
                return 0.0;
            };
            for (Index i = 0; i < g.n; ++i) {
                const Index fi = free_id[i];
                for (Index q = g.row_ptr[i]; q < g.row_ptr[i + 1]; ++q) {
                    const Index j = g.col_idx[q];
                    if (i >= j) continue;
                    const Index fj = free_id[j];
                    if (fi == kAbsentIdx && fj == kAbsentIdx) continue;
                    const double w_ij = g.mvc_norm[q];
                    const double w_ji = lookup_weight(j, i);
                    const double w_sym = 0.5 * (w_ij + w_ji);
                    if (fi != kAbsentIdx) {
                        s_diag[fi] += w_sym;
                        chol.add_diagonal(fi, w_sym);
                    }
                    if (fj != kAbsentIdx) {
                        s_diag[fj] += w_sym;
                        chol.add_diagonal(fj, w_sym);
                    }
                    if (fi != kAbsentIdx && fj != kAbsentIdx) {
                        chol.scatter_symmetric(fi, fj, -w_sym);
                    }
                }
            }
            const bool precond_ok = chol.factor();
            Values tmp_scaled(nf);
            auto chol_pre = [&](const Values& in, Values& out) {
                for (Index k = 0; k < nf; ++k) tmp_scaled[k] = s_diag[k] * in[k];
                chol.solve_into(tmp_scaled, out);
            };
            auto id_pre = [](const Values& in, Values& out) { out = in; };
            for (Index axis : {0, 1}) {
                if (precond_ok) bicgstab_csr(g, free_verts, free_id, false, mesh, axis, chol_pre);
                else bicgstab_csr(g, free_verts, free_id, false, mesh, axis, id_pre);
            }
        }
        detail::check_chart_bounds(mesh, false);
    }
}
} // namespace

Disk prepare_disk(const Mesh& source,const std::string& method) {
    check(method=="pca" || method=="cut" || method=="tutte" || method=="mvc" || method=="arap","unknown disk method");
    auto disk=cut_component(source);
    if (method=="pca") project_pca(disk.mesh);
    else if (method!="cut") initialize(disk,method!="tutte");
    if (method=="arap") refine_arap(disk.mesh,disk.boundary);
    return disk;
}

std::string prepare_chart(const Path& config,const Path& output) {
    const auto hash=file_hash(config);
    const auto request=read_json(config);
    for (const auto& [k,value]:request.object())
        check(k=="schema" || k=="mesh" || k=="sha256" || k=="method","unknown chart option");
    check(request.at("schema").str()=="sprezzatura-chart-v1","unknown chart schema");
    const Path path=config.parent_path()/request.at("mesh").str();
    const auto digest=file_hash(path);
    if (request.has("sha256")) check(request.at("sha256").str()==digest,"mesh digest differs");
    const auto& method=request.at("method").str();
    const auto disk=prepare_disk(read_obj(path),method);
    transaction::Staging stage(output.parent_path());
    const auto& dir=stage.path();
    write_obj(dir/"mesh.obj",disk.mesh);
    save_array(dir/"parent.npy",{{disk.parent.size()},Values(disk.parent.begin(),disk.parent.end())},"<i8");
    save_array(dir/"boundary.npy",{{disk.boundary.size()},Values(disk.boundary.begin(),disk.boundary.end())},"<i8");
    const bool metric=method!="cut" && check_chart(disk.mesh,false);
    const auto text=Json(Json::Object{
        {"schema",Json(std::string("sprezzatura-chart-result-v1"))},{"method",Json(method)},
        {"source_sha256",Json(digest)},{"config_sha256",Json(hash)},
        {"mesh_sha256",Json(file_hash(dir/"mesh.obj"))},{"parent_sha256",Json(file_hash(dir/"parent.npy"))},
        {"boundary_sha256",Json(file_hash(dir/"boundary.npy"))},
        {"metric_pass",method=="cut"?Json{}:Json(metric)},{"physical_acceptance",Json(false)}
    }).dump();
    transaction::save_json(dir/"CHART.json",text);
    check(file_hash(config)==hash && file_hash(path)==digest,"chart inputs changed");
    stage.publish(output);
    return text;
}
} // namespace wf::flow
