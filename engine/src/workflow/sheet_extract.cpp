#include "wf/sheet_extract.hpp"
#include "wf/chunk_index.hpp"
#include "wf/events.hpp"
#include "wf/fetch.hpp"
#include "wf/volume_source.hpp"
#include "wf/arrays.hpp"
#include "wf/disk.hpp"
#include "wf/json.hpp"
#include "wf/mesh.hpp"
#include "wf/pipeline.hpp"
#include "wf/render.hpp"
#include "wf/sampling.hpp"
#include "wf/spiral.hpp"
#include "mesh_detail.hpp"
#include "host_budget.hpp"
#include "surface_pool.hpp"
#include "turn_metric.hpp"
#include "material_fit.hpp"
#include "recto_edges.hpp"
#include "surface_amg.hpp"
#include "surface_cuda_loader.hpp"
#include "surface_solver.hpp"
#include "system_error.hpp"
#include "transactions.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <numbers>
#include <numeric>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <unistd.h>

namespace wf::flow {
namespace {
namespace fs = std::filesystem;

constexpr double kPi = std::numbers::pi;
constexpr double kTau = 2.0 * std::numbers::pi;
constexpr std::uint32_t kAbsent32 = std::numeric_limits<std::uint32_t>::max();
constexpr std::size_t kAbsentSz = std::numeric_limits<std::size_t>::max();
constexpr std::size_t kDirectSolveLimit = 1'000'000;
constexpr std::size_t kMaxDirectEntries = 45'000'000;
constexpr std::size_t kTifxyzMaxPixels = 16'777'216;
constexpr std::size_t kTileSide = 4096;

using UV = std::array<double, 2>;
using Face = std::array<std::size_t, 3>;

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("sheet_extract: " + msg);
}

void require_arg(bool ok, const std::string& msg) {
    if (!ok) throw std::invalid_argument("sheet_extract: " + msg);
}

Vec add(const Vec& a, const Vec& b) noexcept {
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}

Vec sub(const Vec& a, const Vec& b) noexcept {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

Vec scale(const Vec& a, double s) noexcept {
    return {a[0] * s, a[1] * s, a[2] * s};
}

double dot(const Vec& a, const Vec& b) noexcept {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

Vec cross(const Vec& a, const Vec& b) noexcept {
    return {a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]};
}

double norm2(const Vec& a) noexcept {
    return dot(a, a);
}

double norm(const Vec& a) noexcept {
    return std::hypot(a[0], a[1], a[2]);
}

Vec normalize_or(const Vec& a, const Vec& fallback) noexcept {
    const double n = norm(a);
    if (!(n > 1e-30 && std::isfinite(n))) return fallback;
    return {a[0] / n, a[1] / n, a[2] / n};
}

double percentile(std::vector<double> values, double q) {
    if (values.empty()) return 0.0;
    if (values.size() == 1) return values.front();
    const double pos = std::clamp(q, 0.0, 1.0) * static_cast<double>(values.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(pos));
    const std::size_t hi = std::min(lo + 1, values.size() - 1);
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(lo), values.end());
    const double vlo = values[lo];
    const double vhi = (hi == lo)
                           ? vlo
                           : *std::min_element(values.begin() + static_cast<std::ptrdiff_t>(hi), values.end());
    const double t = pos - static_cast<double>(lo);
    return vlo * (1.0 - t) + vhi * t;
}

double median_inplace(std::vector<double>& values) {
    if (values.empty()) return 0.0;
    const std::size_t mid = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid), values.end());
    const double hi = values[mid];
    if (values.size() % 2 == 1) return hi;
    const auto lo_it = std::max_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid));
    return 0.5 * (*lo_it + hi);
}

void validate_geometry(const Geometry& g, const char* label) {
    for (std::size_t d = 0; d < 3; ++d) {
        require_arg(std::isfinite(g.origin[d]), std::string(label) + " origin must be finite");
        require_arg(std::isfinite(g.spacing[d]) && g.spacing[d] > 0.0,
                    std::string(label) + " spacing must be positive and finite");
    }
}

void validate_field_array(const Array& field, const Array& mask, const Geometry& g) {
    validate_geometry(g, "field");
    require_arg(field.shape.size() == 3, "field must be rank-3 ZYX");
    const std::size_t nz = field.shape[0];
    const std::size_t ny = field.shape[1];
    const std::size_t nx = field.shape[2];
    require_arg(nz >= 2 && ny >= 2 && nx >= 2, "field dimensions must be at least 2");
    require_arg(nz <= field.data.size() / ny && (nz * ny) <= field.data.size() / nx &&
                    nz * ny * nx == field.data.size(),
                "field data size mismatch");
    if (!mask.data.empty() || !mask.shape.empty()) {
        require_arg(mask.shape == field.shape && mask.data.size() == field.data.size(),
                    "mask shape does not match field");
    }
}

Vec umbilicus_at(const std::vector<Vec>& axis, double z) {
    if (axis.size() == 1) return {axis.front()[0], axis.front()[1], z};
    if (z <= axis.front()[2]) return {axis.front()[0], axis.front()[1], z};
    if (z >= axis.back()[2]) return {axis.back()[0], axis.back()[1], z};
    auto it = std::upper_bound(axis.begin(), axis.end(), z,
                               [](double val, const Vec& p) { return val < p[2]; });
    const Vec& a = *(it - 1);
    const Vec& b = *it;
    if (a[2] == z) return {a[0], a[1], z};
    const double t = (z - a[2]) / (b[2] - a[2]);
    return {a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), z};
}

Vec umbilicus_tangent(const std::vector<Vec>& axis, double z) {
    if (axis.size() < 2) return {0.0, 0.0, 1.0};
    auto it = std::upper_bound(axis.begin(), axis.end(), z,
                               [](double val, const Vec& p) { return val < p[2]; });
    std::size_t idx = 0;
    if (it == axis.begin()) idx = 0;
    else if (it == axis.end()) idx = axis.size() - 2;
    else idx = static_cast<std::size_t>((it - axis.begin()) - 1);
    return normalize_or(sub(axis[idx + 1], axis[idx]), {0.0, 0.0, 1.0});
}

void validate_turn_opts(const TurnOptions& t) {
    require_arg(t.h == -1 || t.h == 1, "turn.h must be +1 or -1");
    require_arg(std::isfinite(t.phase) && t.phase >= 0.0 && t.phase < 1.0,
                "turn.phase must be in [0, 1)");
    require_arg(t.umbilicus.size() >= 2, "turn.umbilicus requires at least two points");
    for (std::size_t i = 0; i < t.umbilicus.size(); ++i) {
        for (double v : t.umbilicus[i]) require_arg(std::isfinite(v), "nonfinite turn.umbilicus");
        if (i > 0) require_arg(t.umbilicus[i - 1][2] < t.umbilicus[i][2],
                               "turn.umbilicus Z must strictly increase");
    }
}

double turn_angle_raw(const Vec& p, const std::vector<Vec>& axis) {
    const Vec c = umbilicus_at(axis, p[2]);
    double ang = std::atan2(p[1] - c[1], p[0] - c[0]);
    if (ang < 0.0) ang += kTau;
    return ang;
}

double trilinear_eval(const std::array<double, 8>& c, double u, double v, double w,
                      double* du = nullptr, double* dv = nullptr, double* dw = nullptr) noexcept {
    const double u0 = 1.0 - u, v0 = 1.0 - v, w0 = 1.0 - w;
    const double c00 = c[0] * u0 + c[1] * u;
    const double c10 = c[2] * u0 + c[3] * u;
    const double c01 = c[4] * u0 + c[5] * u;
    const double c11 = c[6] * u0 + c[7] * u;
    const double c0 = c00 * v0 + c10 * v;
    const double c1 = c01 * v0 + c11 * v;
    if (du) {
        const double d00 = c[1] - c[0];
        const double d10 = c[3] - c[2];
        const double d01 = c[5] - c[4];
        const double d11 = c[7] - c[6];
        const double d0 = d00 * v0 + d10 * v;
        const double d1 = d01 * v0 + d11 * v;
        *du = d0 * w0 + d1 * w;
    }
    if (dv) {
        *dv = (c10 - c00) * w0 + (c11 - c01) * w;
    }
    if (dw) {
        *dw = c1 - c0;
    }
    return c0 * w0 + c1 * w;
}

bool sample_field_grad(const Array& field, const Geometry& g, const Vec& p,
                       double& out_val, Vec& out_grad) noexcept {
    const std::size_t nz = field.shape[0];
    const std::size_t ny = field.shape[1];
    const std::size_t nx = field.shape[2];
    const double fx = (p[0] - g.origin[0]) / g.spacing[0];
    const double fy = (p[1] - g.origin[1]) / g.spacing[1];
    const double fz = (p[2] - g.origin[2]) / g.spacing[2];
    if (!(std::isfinite(fx) && std::isfinite(fy) && std::isfinite(fz))) return false;
    if (fx < 0.0 || fy < 0.0 || fz < 0.0 ||
        fx > static_cast<double>(nx - 1) ||
        fy > static_cast<double>(ny - 1) ||
        fz > static_cast<double>(nz - 1)) return false;
    const std::size_t ix = std::min(static_cast<std::size_t>(fx), nx - 2);
    const std::size_t iy = std::min(static_cast<std::size_t>(fy), ny - 2);
    const std::size_t iz = std::min(static_cast<std::size_t>(fz), nz - 2);
    const double u = fx - static_cast<double>(ix);
    const double v = fy - static_cast<double>(iy);
    const double w = fz - static_cast<double>(iz);
    const double* fd = field.data.data();
    const std::size_t r00 = (iz * ny + iy) * nx + ix;
    const std::size_t r01 = r00 + nx;
    const std::size_t plane = ny * nx;
    const std::size_t r10 = r00 + plane;
    const std::size_t r11 = r01 + plane;
    const std::array<double, 8> c{
        fd[r00], fd[r00 + 1], fd[r01], fd[r01 + 1],
        fd[r10], fd[r10 + 1], fd[r11], fd[r11 + 1]
    };
    if (!(std::isfinite(c[0]) && std::isfinite(c[1]) && std::isfinite(c[2]) && std::isfinite(c[3]) &&
          std::isfinite(c[4]) && std::isfinite(c[5]) && std::isfinite(c[6]) && std::isfinite(c[7]))) {
        return false;
    }
    double du = 0.0, dv = 0.0, dw = 0.0;
    out_val = trilinear_eval(c, u, v, w, &du, &dv, &dw);
    out_grad = {du / g.spacing[0], dv / g.spacing[1], dw / g.spacing[2]};
    return std::isfinite(out_val) && std::isfinite(out_grad[0]) &&
           std::isfinite(out_grad[1]) && std::isfinite(out_grad[2]);
}

bool sample_field_only(const Array& field, const Geometry& g, const Vec& p, double& out_val) noexcept {
    const std::size_t nz = field.shape[0];
    const std::size_t ny = field.shape[1];
    const std::size_t nx = field.shape[2];
    const double fx = (p[0] - g.origin[0]) / g.spacing[0];
    const double fy = (p[1] - g.origin[1]) / g.spacing[1];
    const double fz = (p[2] - g.origin[2]) / g.spacing[2];
    if (!(std::isfinite(fx) && std::isfinite(fy) && std::isfinite(fz))) return false;
    if (fx < 0.0 || fy < 0.0 || fz < 0.0 ||
        fx > static_cast<double>(nx - 1) ||
        fy > static_cast<double>(ny - 1) ||
        fz > static_cast<double>(nz - 1)) return false;
    const std::size_t ix = std::min(static_cast<std::size_t>(fx), nx - 2);
    const std::size_t iy = std::min(static_cast<std::size_t>(fy), ny - 2);
    const std::size_t iz = std::min(static_cast<std::size_t>(fz), nz - 2);
    const double u = fx - static_cast<double>(ix);
    const double v = fy - static_cast<double>(iy);
    const double w = fz - static_cast<double>(iz);
    const double* fd = field.data.data();
    const std::size_t r00 = (iz * ny + iy) * nx + ix;
    const std::size_t r01 = r00 + nx;
    const std::size_t plane = ny * nx;
    const std::size_t r10 = r00 + plane;
    const std::size_t r11 = r01 + plane;
    const double c000 = fd[r00], c100 = fd[r00 + 1];
    const double c010 = fd[r01], c110 = fd[r01 + 1];
    const double c001 = fd[r10], c101 = fd[r10 + 1];
    const double c011 = fd[r11], c111 = fd[r11 + 1];
    const double u0 = 1.0 - u, v0 = 1.0 - v, w0 = 1.0 - w;
    const double c00 = c000 * u0 + c100 * u;
    const double c10 = c010 * u0 + c110 * u;
    const double c01 = c001 * u0 + c101 * u;
    const double c11 = c011 * u0 + c111 * u;
    out_val = (c00 * v0 + c10 * v) * w0 + (c01 * v0 + c11 * v) * w;
    return std::isfinite(out_val);
}

// Compute smooth vertex normals with component-consistent field gradient orientation.
std::vector<Vec> compute_smooth_normals(const Mesh& mesh, std::size_t smooth_passes,
                                        const Array* field = nullptr,
                                        const Geometry* field_geo = nullptr,
                                        detail::ScopedPool* pool = nullptr) {
    auto run_chunks = [&](std::size_t count, std::size_t grain, auto&& fn) {
        if (pool) pool->parallel_chunks(count, grain, fn);
        else detail::parallel_chunks(count, grain, fn);
    };
    const std::size_t nv = mesh.vertices.size();
    const std::size_t nf = mesh.faces.size();
    std::vector<Vec> normals(nv, {0.0, 0.0, 0.0});
    const Vec* vp = mesh.vertices.data();
    const Face* fp = mesh.faces.data();
    Vec* np = normals.data();
    for (std::size_t fi = 0; fi < nf; ++fi) {
        const Face& f = fp[fi];
        const Vec fn = cross(sub(vp[f[1]], vp[f[0]]), sub(vp[f[2]], vp[f[0]]));
        np[f[0]][0] += fn[0]; np[f[0]][1] += fn[1]; np[f[0]][2] += fn[2];
        np[f[1]][0] += fn[0]; np[f[1]][1] += fn[1]; np[f[1]][2] += fn[2];
        np[f[2]][0] += fn[0]; np[f[2]][1] += fn[1]; np[f[2]][2] += fn[2];
    }
    run_chunks(nv, 8192, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
        for (std::size_t i = beg; i < end; ++i) {
            np[i] = normalize_or(np[i], {0.0, 0.0, 1.0});
        }
    });
    if (field && field_geo && nv > 0) {
        std::vector<std::uint32_t> parent(nv);
        std::uint32_t* pp = parent.data();
        for (std::size_t i = 0; i < nv; ++i) pp[i] = static_cast<std::uint32_t>(i);
        auto find_root = [&](std::uint32_t x) noexcept -> std::uint32_t {
            while (pp[x] != x) {
                pp[x] = pp[pp[x]];
                x = pp[x];
            }
            return x;
        };
        auto unite = [&](std::size_t a, std::size_t b) noexcept {
            std::uint32_t ra = find_root(static_cast<std::uint32_t>(a));
            std::uint32_t rb = find_root(static_cast<std::uint32_t>(b));
            if (ra != rb) pp[rb] = ra;
        };
        for (std::size_t fi = 0; fi < nf; ++fi) {
            const Face& f = fp[fi];
            unite(f[0], f[1]);
            unite(f[0], f[2]);
        }
        // Flatten roots once so parallel workers can read pp[i] lock-free.
        for (std::size_t i = 0; i < nv; ++i) pp[i] = find_root(static_cast<std::uint32_t>(i));

        std::vector<double> votes(nv, 0.0);
        run_chunks(nv, 4096, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
            for (std::size_t i = beg; i < end; ++i) {
                double val = 0.0;
                Vec g{};
                if (sample_field_grad(*field, *field_geo, vp[i], val, g) && norm2(g) > 1e-24) {
                    const Vec gu = normalize_or(g, np[i]);
                    votes[i] = dot(np[i], gu);
                }
            }
        });
        std::vector<double> comp_vote(nv, 0.0);
        for (std::size_t i = 0; i < nv; ++i) comp_vote[pp[i]] += votes[i];
        run_chunks(nv, 16384, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
            for (std::size_t i = beg; i < end; ++i) {
                if (comp_vote[pp[i]] < 0.0) np[i] = scale(np[i], -1.0);
            }
        });
    }
    if (smooth_passes == 0 || nv == 0) return normals;

    // 2-pass linear counting-sort CSR adjacency (replaces O(nf log nf) sort of 6*nf pairs).
    std::vector<std::uint32_t> deg(nv, 0);
    std::uint32_t* dp = deg.data();
    for (std::size_t fi = 0; fi < nf; ++fi) {
        const Face& f = fp[fi];
        dp[f[0]] += 2;
        dp[f[1]] += 2;
        dp[f[2]] += 2;
    }
    std::vector<std::size_t> nbr_ptr(nv + 1, 0);
    for (std::size_t i = 0; i < nv; ++i) nbr_ptr[i + 1] = nbr_ptr[i] + dp[i];
    std::vector<std::uint32_t> nbr_idx(nbr_ptr[nv]);
    std::vector<std::size_t> cur(nbr_ptr.begin(), nbr_ptr.begin() + static_cast<std::ptrdiff_t>(nv));
    std::uint32_t* nip = nbr_idx.data();
    std::size_t* curp = cur.data();
    for (std::size_t fi = 0; fi < nf; ++fi) {
        const Face& f = fp[fi];
        const auto v0 = static_cast<std::uint32_t>(f[0]);
        const auto v1 = static_cast<std::uint32_t>(f[1]);
        const auto v2 = static_cast<std::uint32_t>(f[2]);
        nip[curp[v0]++] = v1; nip[curp[v0]++] = v2;
        nip[curp[v1]++] = v2; nip[curp[v1]++] = v0;
        nip[curp[v2]++] = v0; nip[curp[v2]++] = v1;
    }
    // Deduplicate each tiny per-vertex neighbor list in parallel and store trimmed lengths in deg[i].
    run_chunks(nv, 4096, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
        for (std::size_t i = beg; i < end; ++i) {
            const std::size_t b = nbr_ptr[i];
            const std::size_t e = nbr_ptr[i + 1];
            if (e - b > 1) std::sort(nip + b, nip + e);
            std::size_t w = b;
            std::uint32_t prev = kAbsent32;
            for (std::size_t p = b; p < e; ++p) {
                if (nip[p] != prev) {
                    prev = nip[p];
                    nip[w++] = prev;
                }
            }
            dp[i] = static_cast<std::uint32_t>(w - b);
        }
    });

    std::vector<Vec> next(nv);
    for (std::size_t pass = 0; pass < smooth_passes; ++pass) {
        const Vec* src_n = normals.data();
        Vec* dst_n = next.data();
        run_chunks(nv, 4096, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
            for (std::size_t i = beg; i < end; ++i) {
                const Vec ni = src_n[i];
                Vec sum{ni[0] * 2.0, ni[1] * 2.0, ni[2] * 2.0};
                const std::size_t b = nbr_ptr[i];
                const std::size_t e = b + dp[i];
                for (std::size_t p = b; p < e; ++p) {
                    const Vec& nb = src_n[nip[p]];
                    if (nb[0] * ni[0] + nb[1] * ni[1] + nb[2] * ni[2] > 0.0) {
                        sum[0] += nb[0];
                        sum[1] += nb[1];
                        sum[2] += nb[2];
                    }
                }
                dst_n[i] = normalize_or(sum, ni);
            }
        });
        normals.swap(next);
    }
    return normals;
}

// Fast direct OBJ writer using std::to_chars (bypasses mesh.cpp's 1M vertex cap).
void write_obj_fast(const Path& path, const Mesh& mesh, const std::vector<Vec>* normals = nullptr) {
    FILE* raw = std::fopen(path.c_str(), "wbx");
    require(raw != nullptr, "cannot open OBJ for write: " + path.string());
    struct Closer { void operator()(FILE* f) const { if (f) std::fclose(f); } };
    std::unique_ptr<FILE, Closer> f(raw);
    std::string buf;
    buf.reserve(1 << 20);
    auto flush_buf = [&]() {
        if (!buf.empty()) {
            wf::sys::require_io(std::fwrite(buf.data(), 1, buf.size(), f.get()) == buf.size(),
                                "short OBJ write");
            buf.clear();
        }
    };
    auto push_double = [&](double val) {
        require(std::isfinite(val), "nonfinite coordinate in OBJ export");
        char tmp[64];
        const auto [ptr, ec] = std::to_chars(tmp, tmp + sizeof tmp, val);
        require(ec == std::errc{}, "failed formatting OBJ coordinate");
        buf.append(tmp, static_cast<std::size_t>(ptr - tmp));
    };
    auto push_size = [&](std::size_t val) {
        char tmp[32];
        const auto [ptr, ec] = std::to_chars(tmp, tmp + sizeof tmp, val);
        require(ec == std::errc{}, "failed formatting OBJ index");
        buf.append(tmp, static_cast<std::size_t>(ptr - tmp));
    };
    for (const auto& v : mesh.vertices) {
        buf.append("v ");
        push_double(v[0]);
        buf.push_back(' ');
        push_double(v[1]);
        buf.push_back(' ');
        push_double(v[2]);
        buf.push_back('\n');
        if (buf.size() >= (1 << 20)) flush_buf();
    }
    const bool has_vt = !mesh.uv.empty() && mesh.uv.size() == mesh.vertices.size();
    if (has_vt) {
        for (const auto& uv : mesh.uv) {
            buf.append("vt ");
            push_double(uv[0]);
            buf.push_back(' ');
            push_double(uv[1]);
            buf.push_back('\n');
            if (buf.size() >= (1 << 20)) flush_buf();
        }
    }
    const bool has_vn = normals != nullptr && normals->size() == mesh.vertices.size();
    if (has_vn) {
        for (const auto& n : *normals) {
            buf.append("vn ");
            push_double(n[0]);
            buf.push_back(' ');
            push_double(n[1]);
            buf.push_back(' ');
            push_double(n[2]);
            buf.push_back('\n');
            if (buf.size() >= (1 << 20)) flush_buf();
        }
    }
    for (const auto& tri : mesh.faces) {
        buf.push_back('f');
        for (int k = 0; k < 3; ++k) {
            buf.push_back(' ');
            const std::size_t idx = tri[k] + 1;
            push_size(idx);
            if (has_vt && has_vn) {
                buf.push_back('/');
                push_size(idx);
                buf.push_back('/');
                push_size(idx);
            } else if (has_vt) {
                buf.push_back('/');
                push_size(idx);
            } else if (has_vn) {
                buf.append("//");
                push_size(idx);
            }
        }
        buf.push_back('\n');
        if (buf.size() >= (1 << 20)) flush_buf();
    }
    flush_buf();
    wf::sys::require_io(std::fflush(f.get()) == 0 && ::fsync(::fileno(f.get())) == 0,
                        "OBJ fsync failed");
    require(std::fclose(f.release()) == 0, "OBJ close failed");
}

// Chunk-aligned shared-LRU brick sampler supporting resident Arrays, local disk ArrayReader,
// and on-demand remote ZarrCache streaming. Aligning bricks to native Zarr chunks (clamped to
// [32, 128]) and sharing decoded chunks across worker threads eliminates ~64x read amplification.
class BrickSampler {
public:
    struct Key {
        std::size_t bz, by, bx;
        bool operator==(const Key& o) const noexcept {
            return bz == o.bz && by == o.by && bx == o.bx;
        }
    };
    struct KeyHash {
        std::size_t operator()(const Key& k) const noexcept {
            std::size_t h = k.bz;
            h = h * 1315423911ULL ^ (k.by + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
            h = h * 1315423911ULL ^ (k.bx + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
            return h;
        }
    };

    struct SharedBrick {
        Key key{};
        std::size_t z0 = 0, y0 = 0, x0 = 0;
        std::size_t sz = 0, sy = 0, sx = 0;
        std::size_t mem_bytes = 0;
        // Exactly one buffer is populated, chosen losslessly from source dtype.
        std::vector<std::uint8_t> u8;
        std::vector<float> f32;
        std::vector<double> f64;

        double at(std::size_t z, std::size_t y, std::size_t x) const noexcept {
            const std::size_t idx = ((z - z0) * sy + (y - y0)) * sx + (x - x0);
            if (!u8.empty()) return static_cast<double>(u8[idx]);
            if (!f32.empty()) return static_cast<double>(f32[idx]);
            return f64[idx];
        }

        double trilinear_local(std::size_t iz, std::size_t iy, std::size_t ix,
                               double u, double v, double w) const noexcept {
            const std::size_t lz = iz - z0;
            const std::size_t ly = iy - y0;
            const std::size_t lx = ix - x0;
            const std::size_t r00 = (lz * sy + ly) * sx + lx;
            const std::size_t r01 = r00 + sx;
            const std::size_t plane = sy * sx;
            const std::size_t r10 = r00 + plane;
            const std::size_t r11 = r01 + plane;
            const double u0 = 1.0 - u, v0 = 1.0 - v, w0 = 1.0 - w;
            auto interp = [&](const auto* d) noexcept -> double {
                const double c00 = static_cast<double>(d[r00]) * u0 + static_cast<double>(d[r00 + 1]) * u;
                const double c10 = static_cast<double>(d[r01]) * u0 + static_cast<double>(d[r01 + 1]) * u;
                const double c01 = static_cast<double>(d[r10]) * u0 + static_cast<double>(d[r10 + 1]) * u;
                const double c11 = static_cast<double>(d[r11]) * u0 + static_cast<double>(d[r11 + 1]) * u;
                return (c00 * v0 + c10 * v) * w0 + (c01 * v0 + c11 * v) * w;
            };
            if (!u8.empty()) return interp(u8.data());
            if (!f32.empty()) return interp(f32.data());
            return interp(f64.data());
        }
    };

    struct SharedCache {
        static std::size_t default_max_bytes() noexcept {
            if (detail::surface_address_constrained()) return 32ULL << 20;
            if (const char* env = std::getenv("WF_BRICK_CACHE_MB")) {
                if (std::isdigit(static_cast<unsigned char>(*env))) {
                    errno = 0;
                    char* end_p = nullptr;
                    const unsigned long long mb = std::strtoull(env, &end_p, 10);
                    if (errno == 0 && end_p && *end_p == '\0' && mb >= 1ULL) {
                        const std::uint64_t capped_mb = std::min<std::uint64_t>(mb, 4096ULL);
                        return std::clamp<std::size_t>(static_cast<std::size_t>(capped_mb) << 20,
                                                       32ULL << 20, 4096ULL << 20);
                    }
                }
            }
            const auto avail = host::inspect().available;
            if (avail == std::numeric_limits<std::uint64_t>::max()) return 256ULL << 20;
            return std::clamp<std::size_t>(static_cast<std::size_t>(avail / 16ULL),
                                           256ULL << 20, 2048ULL << 20);
        }
        std::size_t max_bytes = default_max_bytes();
        std::size_t min_entries = detail::surface_address_constrained() ? 1 : 16;
        std::mutex mu;
        std::condition_variable cv;
        std::list<std::shared_ptr<const SharedBrick>> lru;
        std::unordered_map<Key, std::list<std::shared_ptr<const SharedBrick>>::iterator, KeyHash> map;
        std::unordered_set<Key, KeyHash> in_flight;
        std::size_t total_bytes = 0;
    };

    BrickSampler(const Array* resident, const Path& path, const Geometry& geo, ZarrCache* zcache = nullptr)
        : resident_(resident), path_(path), geo_(geo), zcache_(zcache) {
        if (resident_) {
            shape_ = {resident_->shape[0], resident_->shape[1], resident_->shape[2]};
            valid_ = true;
        } else if (zcache_) {
            const auto& dims = zcache_->shape();
            require_arg(dims.size() == 3, "evidence volume must be rank-3 ZYX");
            shape_ = {dims[0], dims[1], dims[2]};
            const auto& ch = zcache_->chunks();
            if (ch.size() == 3) {
                for (std::size_t d = 0; d < 3; ++d) {
                    brick_dim_[d] = std::clamp<std::size_t>(ch[d], 32, 128);
                }
            }
            shared_ = std::make_shared<SharedCache>();
            valid_ = true;
        } else if (!path_.empty()) {
            if (fs::is_directory(path_)) {
                const ArrayReader probe(path_);
                const auto& dims = probe.shape();
                require_arg(dims.size() == 3, "evidence volume must be rank-3 ZYX");
                shape_ = {dims[0], dims[1], dims[2]};
                const auto& ch = probe.chunks();
                if (ch.size() == 3) {
                    for (std::size_t d = 0; d < 3; ++d) {
                        brick_dim_[d] = std::clamp<std::size_t>(ch[d], 32, 128);
                    }
                }
            } else {
                const auto dims = array_shape(path_);
                require_arg(dims.size() == 3, "evidence volume must be rank-3 ZYX");
                shape_ = {dims[0], dims[1], dims[2]};
            }
            shared_ = std::make_shared<SharedCache>();
            valid_ = true;
        }
    }

    bool valid() const noexcept { return valid_; }
    const Geometry& geometry() const noexcept { return geo_; }
    const Shape& shape() const noexcept { return shape_; }

    struct ReaderState {
        std::unique_ptr<ArrayReader> reader;
        static constexpr std::size_t kHotSlots = 8;
        std::array<std::shared_ptr<const SharedBrick>, kHotSlots> hot{};
        std::size_t hot_next = 0;
    };

    bool sample(const Vec& p, ReaderState& state, double& out_val) const {
        if (!valid_) return false;
        const double fx = (p[0] - geo_.origin[0]) / geo_.spacing[0];
        const double fy = (p[1] - geo_.origin[1]) / geo_.spacing[1];
        const double fz = (p[2] - geo_.origin[2]) / geo_.spacing[2];
        if (!(std::isfinite(fx) && std::isfinite(fy) && std::isfinite(fz))) return false;
        if (fx < 0.0 || fy < 0.0 || fz < 0.0 ||
            fx > static_cast<double>(shape_[2] - 1) ||
            fy > static_cast<double>(shape_[1] - 1) ||
            fz > static_cast<double>(shape_[0] - 1)) return false;
        const std::size_t ix = std::min(static_cast<std::size_t>(fx), shape_[2] - 2);
        const std::size_t iy = std::min(static_cast<std::size_t>(fy), shape_[1] - 2);
        const std::size_t iz = std::min(static_cast<std::size_t>(fz), shape_[0] - 2);
        const double u = fx - static_cast<double>(ix);
        const double v = fy - static_cast<double>(iy);
        const double w = fz - static_cast<double>(iz);
        if (resident_) {
            const std::size_t ny = shape_[1];
            const std::size_t nx = shape_[2];
            const double* rd = resident_->data.data();
            const std::size_t r00 = (iz * ny + iy) * nx + ix;
            const std::size_t r01 = r00 + nx;
            const std::size_t plane = ny * nx;
            const std::size_t r10 = r00 + plane;
            const std::size_t r11 = r01 + plane;
            const double u0 = 1.0 - u, v0 = 1.0 - v, w0 = 1.0 - w;
            const double c00 = rd[r00] * u0 + rd[r00 + 1] * u;
            const double c10 = rd[r01] * u0 + rd[r01 + 1] * u;
            const double c01 = rd[r10] * u0 + rd[r10 + 1] * u;
            const double c11 = rd[r11] * u0 + rd[r11 + 1] * u;
            out_val = (c00 * v0 + c10 * v) * w0 + (c01 * v0 + c11 * v) * w;
            return std::isfinite(out_val);
        }
        const std::size_t bz = iz / brick_dim_[0];
        const std::size_t by = iy / brick_dim_[1];
        const std::size_t bx = ix / brick_dim_[2];
        if ((iz + 1) / brick_dim_[0] == bz &&
            (iy + 1) / brick_dim_[1] == by &&
            (ix + 1) / brick_dim_[2] == bx) {
            const SharedBrick* br = get_brick(Key{bz, by, bx}, state);
            out_val = br->trilinear_local(iz, iy, ix, u, v, w);
            return std::isfinite(out_val);
        }
        std::array<double, 8> c{};
        for (std::size_t dz = 0; dz < 2; ++dz) {
            const std::size_t zz = iz + dz;
            const std::size_t cbz = zz / brick_dim_[0];
            for (std::size_t dy = 0; dy < 2; ++dy) {
                const std::size_t yy = iy + dy;
                const std::size_t cby = yy / brick_dim_[1];
                for (std::size_t dx = 0; dx < 2; ++dx) {
                    const std::size_t xx = ix + dx;
                    const SharedBrick* br = get_brick(Key{cbz, cby, xx / brick_dim_[2]}, state);
                    c[dz * 4 + dy * 2 + dx] = br->at(zz, yy, xx);
                }
            }
        }
        const double u0 = 1.0 - u, v0 = 1.0 - v, w0 = 1.0 - w;
        const double c00 = c[0] * u0 + c[1] * u;
        const double c10 = c[2] * u0 + c[3] * u;
        const double c01 = c[4] * u0 + c[5] * u;
        const double c11 = c[6] * u0 + c[7] * u;
        out_val = (c00 * v0 + c10 * v) * w0 + (c01 * v0 + c11 * v) * w;
        return std::isfinite(out_val);
    }

private:
    static bool dtype_is_u8(const std::string& dt) noexcept {
        return dt == "|u1" || dt == "<u1" || dt == ">u1" || dt == "u1" || dt == "|b1" || dt == "b1";
    }
    static bool dtype_fits_f32(const std::string& dt) noexcept {
        return dt == "|i1" || dt == "<i1" || dt == ">i1" || dt == "i1" ||
               dt == "<u2" || dt == ">u2" || dt == "<i2" || dt == ">i2" ||
               dt == "<f2" || dt == ">f2" || dt == "<f4" || dt == ">f4";
    }

    const SharedBrick* get_brick(const Key& key, ReaderState& state) const {
        for (const auto& sp : state.hot) {
            if (sp && sp->key == key) return sp.get();
        }
        auto& sc = *shared_;
        std::shared_ptr<const SharedBrick> found;
        {
            std::unique_lock<std::mutex> lk(sc.mu);
            for (;;) {
                auto it = sc.map.find(key);
                if (it != sc.map.end()) {
                    if (it->second != sc.lru.begin()) sc.lru.splice(sc.lru.begin(), sc.lru, it->second);
                    found = *it->second;
                    break;
                }
                if (sc.in_flight.find(key) == sc.in_flight.end()) {
                    sc.in_flight.insert(key);
                    break;
                }
                sc.cv.wait(lk);
            }
        }
        if (!found) {
            struct InFlightGuard {
                SharedCache& sc;
                Key key;
                bool active = true;
                ~InFlightGuard() {
                    if (!active) return;
                    {
                        std::lock_guard<std::mutex> lk(sc.mu);
                        sc.in_flight.erase(key);
                    }
                    sc.cv.notify_all();
                }
            } guard{sc, key, true};

            if (!zcache_ && !state.reader) state.reader = std::make_unique<ArrayReader>(path_);
            const std::size_t z0 = key.bz * brick_dim_[0];
            const std::size_t y0 = key.by * brick_dim_[1];
            const std::size_t x0 = key.bx * brick_dim_[2];
            const std::size_t z1 = std::min(z0 + brick_dim_[0], shape_[0]);
            const std::size_t y1 = std::min(y0 + brick_dim_[1], shape_[1]);
            const std::size_t x1 = std::min(x0 + brick_dim_[2], shape_[2]);
            Array arr = zcache_ ? zcache_->crop(Shape{z0, y0, x0}, Shape{z1, y1, x1})
                                : state.reader->crop(Shape{z0, y0, x0}, Shape{z1, y1, x1});
            auto br = std::make_shared<SharedBrick>();
            br->key = key;
            br->z0 = z0;
            br->y0 = y0;
            br->x0 = x0;
            br->sz = z1 - z0;
            br->sy = y1 - y0;
            br->sx = x1 - x0;
            const std::size_t n = arr.data.size();
            bool packed = false;
            if (dtype_is_u8(arr.dtype)) {
                br->u8.resize(n);
                bool ok = true;
                for (std::size_t i = 0; i < n; ++i) {
                    const double v = arr.data[i];
                    if (!(std::isfinite(v) && v >= 0.0 && v <= 255.0 && std::trunc(v) == v)) {
                        ok = false;
                        break;
                    }
                    br->u8[i] = static_cast<std::uint8_t>(v);
                }
                if (ok) {
                    br->mem_bytes = n;
                    packed = true;
                } else {
                    br->u8.clear();
                    br->u8.shrink_to_fit();
                }
            } else if (dtype_fits_f32(arr.dtype)) {
                br->f32.resize(n);
                bool ok = true;
                constexpr double fmax = static_cast<double>(std::numeric_limits<float>::max());
                for (std::size_t i = 0; i < n; ++i) {
                    const double v = arr.data[i];
                    if (std::isfinite(v)) {
                        if (std::abs(v) > fmax) {
                            ok = false;
                            break;
                        }
                        const float fv = static_cast<float>(v);
                        if (static_cast<double>(fv) != v) {
                            ok = false;
                            break;
                        }
                        br->f32[i] = fv;
                    } else {
                        br->f32[i] = static_cast<float>(v);
                    }
                }
                if (ok) {
                    br->mem_bytes = n * sizeof(float);
                    packed = true;
                } else {
                    br->f32.clear();
                    br->f32.shrink_to_fit();
                }
            }
            if (!packed) {
                br->f64 = std::move(arr.data);
                br->mem_bytes = n * sizeof(double);
            }
            found = br;
            {
                std::lock_guard<std::mutex> lk(sc.mu);
                if (sc.map.find(key) == sc.map.end()) {
                    sc.lru.push_front(found);
                    try {
                        sc.map.emplace(key, sc.lru.begin());
                    } catch (...) {
                        sc.lru.pop_front();
                        throw;
                    }
                    sc.total_bytes += found->mem_bytes;
                    while (sc.total_bytes > sc.max_bytes && sc.lru.size() > sc.min_entries) {
                        const auto& victim = sc.lru.back();
                        sc.total_bytes -= victim->mem_bytes;
                        sc.map.erase(victim->key);
                        sc.lru.pop_back();
                    }
                }
                sc.in_flight.erase(key);
                guard.active = false;
            }
            sc.cv.notify_all();
        }
        state.hot[state.hot_next] = found;
        state.hot_next = (state.hot_next + 1) % ReaderState::kHotSlots;
        return found.get();
    }

    const Array* resident_ = nullptr;
    Path path_;
    Geometry geo_;
    ZarrCache* zcache_ = nullptr;
    Shape shape_{};
    std::array<std::size_t, 3> brick_dim_{32, 32, 32};
    mutable std::shared_ptr<SharedCache> shared_;
    bool valid_ = false;
};

// Calibrate only the extraction guide. The original W remains the reference
// for mesh locking, pixel locking and the independent projection audit.
struct PitchFit {
    std::size_t probes = 0, accepted = 0;
    double mean_step = 0, max_correction = 0;
};

void calibrate_guide(Array& guide, const Array& support, const Geometry& g,
                     const TurnOptions& turn, double first, double last,
                     const SheetEvidence& evidence, PitchFit& report) {
    const auto nz = guide.shape[0], ny = guide.shape[1], nx = guide.shape[2];
    constexpr std::size_t stride = 8;
    constexpr double limit = 0.015;
    const std::size_t sx = (nx-1)/stride+2, sy = (ny-1)/stride+2, sz = (nz-1)/stride+2;
    struct Fit { double anchor=0, bias=0, slope=0, confidence=0; };
    std::vector<Fit> fits(sx*sy*sz);
    BrickSampler scan(evidence.ct, evidence.ct_path, evidence.ct_geometry, evidence.ct_cache);
    BrickSampler::ReaderState cache;
    require_arg(std::all_of(support.data.begin(),support.data.end(),[](double v) { return v==0 || v==1; }),
                "local calibration requires a binary observation mask");
    const auto accepted_before=report.accepted;
    const double phase = turn_level(0,turn);
    const double ct_step = std::min(scan.geometry().spacing[0],scan.geometry().spacing[1]);
    for (std::size_t iz=0;iz<sz;++iz) for (std::size_t iy=0;iy<sy;++iy)
        for (std::size_t ix=0;ix<sx;++ix) {
            const std::size_t x=std::min(ix*stride,nx-1), y=std::min(iy*stride,ny-1), z=std::min(iz*stride,nz-1);
            if ((ix && (ix-1)*stride==nx-1) || (iy && (iy-1)*stride==ny-1) ||
                (iz && (iz-1)*stride==nz-1)) continue;
            const Vec p{g.origin[0]+double(x)*g.spacing[0],g.origin[1]+double(y)*g.spacing[1],
                        g.origin[2]+double(z)*g.spacing[2]};
            double center=0;
            Vec grad{};
            if (!sample_field_grad(guide,g,p,center,grad) || center<first-3 || center>last+3) continue;
            const double mag=std::hypot(grad[0],grad[1]);
            if (!(mag>0 && mag*ct_step<=.25 && mag>=1./600)) continue;
            const Vec direction{grad[0]/mag,grad[1]/mag,0};
            const Vec axis=umbilicus_at(turn.umbilicus,p[2]);
            if (std::hypot(p[0]-axis[0],p[1]-axis[1])*mag<2) continue;
            ++report.probes;
            // Sample in the XY normal direction so a short Z crop can still
            // contain several periods. Unwrap angular differences around p.
            const double a0=turn_angle_raw(p,turn.umbilicus)/kTau;
            const double base=center-phase-turn.h*a0;
            constexpr int half=24;
            std::array<double,49> intensity{}, level{}, valid{};
            bool ok=true;
            double mean=0;
            for (int i=0;i<=2*half;++i) {
                const auto q=add(p,scale(direction,(i-half)/(16.*mag)));
                double w=0;
                if (!scan.sample(q,cache,intensity[i]) || !sample_field_grad(guide,g,q,w,grad) ||
                    !sample_field_grad(support,g,q,valid[i],grad)) {ok=false;break;}
                const double da=std::remainder(turn_angle_raw(q,turn.umbilicus)/kTau-a0,1.);
                level[i]=w-phase-turn.h*(a0+da);
                if (i && level[i]<=level[i-1]) {ok=false;break;}
                mean+=intensity[i]/49.;
            }
            if (!ok) continue;
            double variance=0;
            for (double v:intensity) variance+=(v-mean)*(v-mean)/49.;
            if (!(variance>1e-12)) continue;
            // Pair distinct CT peaks one winding apart. Reject a competing
            // harmonic (interior peak), a weak peak or a pair without observed WSM support.
            double best=0, delta=0, slope=0, measured=0;
            const double std_dev = std::sqrt(variance);
            for (int i=1;i<47;++i) {
                if (intensity[i]<=intensity[i-1] || intensity[i]<intensity[i+1] || valid[i]<.5) continue;
                for (int j=i+2;j<48;++j) {
                    if (level[i]>base || level[j]<base || valid[j]<.5 ||
                        intensity[j]<=intensity[j-1] || intensity[j]<intensity[j+1]) continue;
                    const double pitch=level[j]-level[i];
                    const double k=std::round(level[i]);
                    if (std::abs(pitch-1)>.2 || std::abs(level[i]-k)>.22 || std::abs(level[j]-k-1)>.22) continue;
                    const double strength=(std::min(intensity[i],intensity[j])-mean)/std_dev;
                    if (strength<.5) continue;
                    // Explicitly reject competing interior / second-harmonic peaks between i and j.
                    bool has_harmonic = false;
                    for (int m=i+1; m<j; ++m) {
                        if (intensity[m]>=intensity[m-1] && intensity[m]>=intensity[m+1] &&
                            (intensity[m]-mean)/std_dev >= 0.5) {
                            has_harmonic = true;
                            break;
                        }
                    }
                    if (has_harmonic) continue;
                    const double score=std::min(strength/2.,1.)*(1.-std::abs(pitch-1)/.2);
                    if (score<=best) continue;
                    best=score;
                    measured=pitch;
                    slope=1./pitch-1.;
                    delta=k+(base-level[i])/pitch-base;
                }
            }
            if (best>0) {
                ++report.accepted;
                report.mean_step+=(measured-report.mean_step)/double(report.accepted);
                fits[(iz*sy+iy)*sx+ix]={center,delta,slope,best};
            }
        }
    if (accepted_before==report.accepted) return;
    for (std::size_t z=0;z<nz;++z) for (std::size_t y=0;y<ny;++y)
        for (std::size_t x=0;x<nx;++x) {
            double& w=guide.data[(z*ny+y)*nx+x];
            if (w<first-3 || w>last+3) continue;
            const auto fraction=[stride](std::size_t i,std::size_t n) {
                return double(i%stride)/double(std::max<std::size_t>(1,std::min(stride,n-1-i+i%stride)));
            };
            const double u=fraction(x,nx), v=fraction(y,ny), t=fraction(z,nz);
            double shift=0;
            for (std::size_t dz=0;dz<2;++dz) for (std::size_t dy=0;dy<2;++dy)
                for (std::size_t dx=0;dx<2;++dx) {
                    const auto& f=fits[((z/stride+dz)*sy+y/stride+dy)*sx+x/stride+dx];
                    if (!f.confidence) continue;
                    const double weight=(dx?u:1-u)*(dy?v:1-v)*(dz?t:1-t)*f.confidence;
                    shift+=weight*std::clamp(f.bias+f.slope*(w-f.anchor),-limit,limit);
                }
            w+=shift;
            report.max_correction=std::max(report.max_correction,std::abs(shift));
        }
}

struct GridKey {
    std::int64_t x, y, z;
    bool operator==(const GridKey& o) const noexcept {
        return x == o.x && y == o.y && z == o.z;
    }
};

struct GridKeyHash {
    std::size_t operator()(const GridKey& k) const noexcept {
        std::uint64_t h = static_cast<std::uint64_t>(k.x) * 73856093ULL;
        h ^= static_cast<std::uint64_t>(k.y) * 19349663ULL;
        h ^= static_cast<std::uint64_t>(k.z) * 83492791ULL;
        return static_cast<std::size_t>(h);
    }
};

struct FibrePointSample {
    Vec pos;
    std::uint8_t family;
};

struct FibreSegSample {
    Vec pos;
    Vec dir;
    double len;
    std::uint8_t family;
};

template <class Item>
class FlatGrid {
public:
    explicit FlatGrid(double cell_size) : cell_size_(std::max(cell_size, 1e-6)) {}

    void insert(const Vec& p, Item item) {
        items_.push_back(item);
        const GridKey k = key_of(p);
        buckets_[k].push_back(items_.size() - 1);
    }

    template <class Fn>
    void query_box(const Vec& p, double radius, Fn&& fn) const {
        if (items_.empty()) return;
        const std::int64_t span = std::max<std::int64_t>(
            1, static_cast<std::int64_t>(std::ceil(radius / cell_size_)));
        const GridKey c = key_of(p);
        for (std::int64_t dz = -span; dz <= span; ++dz) {
            for (std::int64_t dy = -span; dy <= span; ++dy) {
                for (std::int64_t dx = -span; dx <= span; ++dx) {
                    const auto it = buckets_.find({c.x + dx, c.y + dy, c.z + dz});
                    if (it == buckets_.end()) continue;
                    for (std::size_t idx : it->second) fn(items_[idx]);
                }
            }
        }
    }

    bool empty() const noexcept { return items_.empty(); }

private:
    GridKey key_of(const Vec& p) const noexcept {
        return {static_cast<std::int64_t>(std::floor(p[0] / cell_size_)),
                static_cast<std::int64_t>(std::floor(p[1] / cell_size_)),
                static_cast<std::int64_t>(std::floor(p[2] / cell_size_))};
    }
    double cell_size_;
    std::vector<Item> items_;
    std::unordered_map<GridKey, std::vector<std::size_t>, GridKeyHash> buckets_;
};

struct CellKey {
    std::size_t cell = 0;
    std::int64_t k = 0;
    bool operator==(const CellKey& o) const noexcept {
        return cell == o.cell && k == o.k;
    }
};

struct CellKeyHash {
    std::size_t operator()(const CellKey& key) const noexcept {
        std::size_t h = std::hash<std::size_t>{}(key.cell);
        h ^= std::hash<std::int64_t>{}(key.k) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct ActiveCell {
    std::size_t cell = 0;
    std::int64_t k = 0;
    std::array<std::uint32_t, 12> edge_vert{};
    std::uint16_t saddle_bits = 0;  // bits 6..11: is saddle; bits 0..5: mode A pairing ({0,1},{2,3})
};

// Cube edges (a, b) with corner index = dz*4 + dy*2 + dx.
constexpr std::array<std::array<int, 2>, 12> kCubeEdges{{
    {{0, 1}}, {{2, 3}}, {{4, 5}}, {{6, 7}},  // X edges
    {{0, 2}}, {{1, 3}}, {{4, 6}}, {{5, 7}},  // Y edges
    {{0, 4}}, {{1, 5}}, {{2, 6}}, {{3, 7}},  // Z edges
}};

// Cube faces (c00, c10, c11, c01) and edges (bot, right, top, left).
struct FaceDesc {
    std::array<int, 4> corners;
    std::array<int, 4> edges;
};

constexpr std::array<FaceDesc, 6> kCubeFaces{{
    {{{0, 1, 3, 2}}, {{0, 5, 1, 4}}},   // z = 0
    {{{4, 5, 7, 6}}, {{2, 7, 3, 6}}},   // z = 1
    {{{0, 1, 5, 4}}, {{0, 9, 2, 8}}},   // y = 0
    {{{2, 3, 7, 6}}, {{1, 11, 3, 10}}}, // y = 1
    {{{0, 2, 6, 4}}, {{4, 10, 6, 8}}},  // x = 0
    {{{1, 3, 7, 5}}, {{5, 11, 7, 9}}},  // x = 1
}};

struct UnionFind12 {
    std::array<int, 12> parent{};
    UnionFind12() {
        for (int i = 0; i < 12; ++i) parent[i] = i;
    }
    int find(int a) noexcept {
        while (parent[a] != a) {
            parent[a] = parent[parent[a]];
            a = parent[a];
        }
        return a;
    }
    void unite(int a, int b) noexcept {
        a = find(a);
        b = find(b);
        if (a != b) parent[b] = a;
    }
};

// Compute edge-crossing local coordinate inside [0, 1]^3 by linear interpolation.
std::array<double, 3> edge_crossing(int e, const std::array<double, 8>& f) noexcept {
    const int a = kCubeEdges[e][0];
    const int b = kCubeEdges[e][1];
    const double fa = f[a];
    const double fb = f[b];
    const double denom = fb - fa;
    const double t = (std::abs(denom) > 1e-30) ? std::clamp(-fa / denom, 0.0, 1.0) : 0.5;
    const double ax = static_cast<double>(a & 1);
    const double ay = static_cast<double>((a >> 1) & 1);
    const double az = static_cast<double>((a >> 2) & 1);
    const double bx = static_cast<double>(b & 1);
    const double by = static_cast<double>((b >> 1) & 1);
    const double bz = static_cast<double>((b >> 2) & 1);
    return {ax + t * (bx - ax), ay + t * (by - ay), az + t * (bz - az)};
}

// Solve the component vertex position using damped trilinear Newton projection.
std::array<double, 3> place_component_vertex(const std::array<double, 8>& f,
                                             std::span<const int> comp_edges,
                                             std::size_t newton_steps) noexcept {
    std::array<double, 3> u{0.0, 0.0, 0.0};
    for (int e : comp_edges) {
        const auto p = edge_crossing(e, f);
        u[0] += p[0];
        u[1] += p[1];
        u[2] += p[2];
    }
    if (!comp_edges.empty()) {
        const double inv = 1.0 / static_cast<double>(comp_edges.size());
        u[0] *= inv;
        u[1] *= inv;
        u[2] *= inv;
    } else {
        u = {0.5, 0.5, 0.5};
    }
    for (std::size_t step = 0; step < newton_steps; ++step) {
        double du = 0.0, dv = 0.0, dw = 0.0;
        const double val = trilinear_eval(f, u[0], u[1], u[2], &du, &dv, &dw);
        if (std::abs(val) <= 1e-14) break;
        const double g2 = du * du + dv * dv + dw * dw + 1e-24;
        double d0 = -val * du / g2;
        double d1 = -val * dv / g2;
        double d2 = -val * dw / g2;
        const double dn = std::hypot(d0, d1, d2);
        if (!(dn > 0.0 && std::isfinite(dn))) break;
        if (dn > 0.35) {
            const double s = 0.35 / dn;
            d0 *= s;
            d1 *= s;
            d2 *= s;
        }
        bool accepted = false;
        double alpha = 1.0;
        for (int bt = 0; bt < 4; ++bt) {
            const double nu = std::clamp(u[0] + alpha * d0, 0.0, 1.0);
            const double nv = std::clamp(u[1] + alpha * d1, 0.0, 1.0);
            const double nw = std::clamp(u[2] + alpha * d2, 0.0, 1.0);
            const double nval = trilinear_eval(f, nu, nv, nw);
            if (std::abs(nval) < std::abs(val)) {
                u = {nu, nv, nw};
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) break;
    }
    return u;
}

double read_number(const Json& obj, const char* key, double fallback) {
    return obj.has(key) ? obj.at(key).number() : fallback;
}

std::size_t read_size(const Json& obj, const char* key, std::size_t fallback) {
    return obj.has(key) ? obj.at(key).size_value() : fallback;
}

bool read_bool(const Json& obj, const char* key, bool fallback) {
    return obj.has(key) ? obj.at(key).boolean() : fallback;
}

std::string read_str(const Json& obj, const char* key, const std::string& fallback) {
    return obj.has(key) ? obj.at(key).str() : fallback;
}

void check_keys(const Json& obj, std::initializer_list<const char*> allowed, const char* section) {
    for (const auto& [k, v] : obj.object()) {
        bool found = false;
        for (const char* a : allowed) {
            if (k == a) { found = true; break; }
        }
        require_arg(found, std::string("unknown key in ") + section + ": " + k);
    }
}

Vec parse_vec3_json(const Json& j, const char* label) {
    const auto& arr = j.array();
    require_arg(arr.size() == 3, std::string(label) + " must have 3 elements");
    return {arr[0].number(), arr[1].number(), arr[2].number()};
}

Geometry parse_geometry_json(const Json& j, const char* label) {
    check_keys(j, {"origin_xyz", "spacing_xyz", "shape_zyx"}, label);
    Geometry g;
    if (j.has("origin_xyz")) g.origin = parse_vec3_json(j.at("origin_xyz"), label);
    if (j.has("spacing_xyz")) g.spacing = parse_vec3_json(j.at("spacing_xyz"), label);
    validate_geometry(g, label);
    return g;
}

void write_receipt_file(const Path& path, const Json& doc) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << doc.dump() << '\n';
    out.close();
    transaction::sync_path(path);
}

Json json_num(double v) {
    require(std::isfinite(v), "nonfinite metric in receipt");
    char buf[64]{};
    (void)std::snprintf(buf, sizeof buf, "%.17g", v);
    return Json(Json::Number{buf});
}

Json json_size(std::size_t v) {
    return Json(Json::Number{std::to_string(v)});
}

// Extract connected components of a mesh with vertex mapping.
struct MeshComponent {
    Mesh mesh;
    std::vector<std::size_t> orig_vertices;
};

std::vector<MeshComponent> split_components(const Mesh& src) {
    const std::size_t nf = src.faces.size();
    if (nf == 0) return {};
    const std::size_t nv = src.vertices.size();
    std::vector<std::size_t> v_ptr(nv + 1, 0);
    for (const auto& f : src.faces) {
        ++v_ptr[f[0] + 1];
        ++v_ptr[f[1] + 1];
        ++v_ptr[f[2] + 1];
    }
    for (std::size_t i = 0; i < nv; ++i) v_ptr[i + 1] += v_ptr[i];
    std::vector<std::size_t> v_faces(v_ptr[nv]);
    std::vector<std::size_t> cur = v_ptr;
    for (std::size_t fi = 0; fi < nf; ++fi) {
        const auto& f = src.faces[fi];
        v_faces[cur[f[0]]++] = fi;
        v_faces[cur[f[1]]++] = fi;
        v_faces[cur[f[2]]++] = fi;
    }

    std::vector<std::uint8_t> seen(nf, 0);
    std::vector<std::size_t> queue;
    queue.reserve(nf);
    std::vector<std::size_t> vmap(nv, kAbsentSz);
    std::vector<MeshComponent> comps;
    for (std::size_t start = 0; start < nf; ++start) {
        if (seen[start]) continue;
        queue.clear();
        seen[start] = 1;
        queue.push_back(start);
        for (std::size_t q = 0; q < queue.size(); ++q) {
            const auto& f = src.faces[queue[q]];
            for (int k = 0; k < 3; ++k) {
                const std::size_t v = f[k];
                for (std::size_t p = v_ptr[v]; p < v_ptr[v + 1]; ++p) {
                    const std::size_t nfi = v_faces[p];
                    if (!seen[nfi]) {
                        seen[nfi] = 1;
                        queue.push_back(nfi);
                    }
                }
            }
        }
        MeshComponent comp;
        comp.mesh.faces.reserve(queue.size());
        for (std::size_t fi : queue) {
            const auto& f = src.faces[fi];
            Face nf_idx{};
            for (int k = 0; k < 3; ++k) {
                const std::size_t ov = f[k];
                if (vmap[ov] == kAbsentSz) {
                    vmap[ov] = comp.orig_vertices.size();
                    comp.orig_vertices.push_back(ov);
                    comp.mesh.vertices.push_back(src.vertices[ov]);
                }
                nf_idx[k] = vmap[ov];
            }
            comp.mesh.faces.push_back(nf_idx);
        }
        for (std::size_t ov : comp.orig_vertices) vmap[ov] = kAbsentSz;
        comps.push_back(std::move(comp));
    }
    return comps;
}

bool is_topological_disk(const Mesh& m) {
    const std::size_t nv = m.vertices.size();
    const std::size_t nf = m.faces.size();
    if (nv == 0 || nf == 0) return false;
    struct Rec { std::uint32_t u, v, fi; std::uint8_t off; };
    const Face* fp = m.faces.data();
    std::vector<std::uint32_t> u_ptr(nv + 1, 0);
    std::uint32_t* upp = u_ptr.data();
    for (std::size_t fi = 0; fi < nf; ++fi) {
        const Face& f = fp[fi];
        for (int j = 0; j < 3; ++j) {
            const std::size_t a = f[static_cast<std::size_t>(j)];
            const std::size_t b = f[static_cast<std::size_t>((j + 1) % 3)];
            if (a >= nv || b >= nv || a == b) return false;
            ++upp[(a < b ? a : b) + 1];
        }
    }
    for (std::size_t i = 0; i < nv; ++i) upp[i + 1] += upp[i];
    std::vector<std::uint32_t> u_cur(u_ptr.begin(), u_ptr.begin() + static_cast<std::ptrdiff_t>(nv));
    std::uint32_t* ucp = u_cur.data();
    std::vector<Rec> recs(nf * 3);
    Rec* rp = recs.data();
    for (std::size_t fi = 0; fi < nf; ++fi) {
        const Face& f = fp[fi];
        for (int j = 0; j < 3; ++j) {
            const std::size_t a = f[static_cast<std::size_t>(j)];
            const std::size_t b = f[static_cast<std::size_t>((j + 1) % 3)];
            const std::uint32_t u = static_cast<std::uint32_t>(a < b ? a : b);
            const std::uint32_t v = static_cast<std::uint32_t>(a < b ? b : a);
            rp[ucp[u]++] = {u, v, static_cast<std::uint32_t>(fi), static_cast<std::uint8_t>(j)};
        }
    }
    for (std::size_t u = 0; u < nv; ++u) {
        const std::uint32_t b = upp[u], e = upp[u + 1];
        if (e - b > 1) {
            std::sort(rp + b, rp + e, [](const Rec& a, const Rec& b_rec) {
                return a.v < b_rec.v || (a.v == b_rec.v && a.fi < b_rec.fi);
            });
        }
    }
    std::vector<std::uint32_t> parent(nf * 3);
    std::uint32_t* pp = parent.data();
    for (std::size_t i = 0; i < nf * 3; ++i) pp[i] = static_cast<std::uint32_t>(i);
    auto find = [&](std::uint32_t x) noexcept -> std::uint32_t {
        while (pp[x] != x) { pp[x] = pp[pp[x]]; x = pp[x]; }
        return x;
    };
    auto unite = [&](std::uint32_t a, std::uint32_t b) noexcept {
        a = find(a); b = find(b);
        if (a != b) pp[b] = a;
    };
    std::size_t unique_edges = 0;
    std::size_t boundary_edges = 0;
    const std::size_t nr = nf * 3;
    for (std::size_t i = 0; i < nr;) {
        std::size_t j = i + 1;
        while (j < nr && rp[j].u == rp[i].u && rp[j].v == rp[i].v) ++j;
        const std::size_t count = j - i;
        if (count > 2) return false;
        if (count == 1) {
            ++boundary_edges;
        } else {
            const auto& r0 = rp[i];
            const auto& r1 = rp[i + 1];
            const auto& f0 = fp[r0.fi];
            const auto& f1 = fp[r1.fi];
            if (f0[r0.off] != f1[(r1.off + 1) % 3]) return false;
            if (f0[(r0.off + 2) % 3] == f1[(r1.off + 2) % 3]) return false;
            unite(r0.fi * 3u + r0.off, r1.fi * 3u + static_cast<std::uint32_t>((r1.off + 1) % 3));
            unite(r0.fi * 3 + (r0.off + 1) % 3, r1.fi * 3 + r1.off);
        }
        ++unique_edges;
        i = j;
    }
    std::vector<std::uint32_t> fan(nv, kAbsent32);
    for (std::size_t i = 0; i < nf * 3; ++i) {
        const std::size_t v = fp[i / 3][i % 3];
        const std::uint32_t r = find(static_cast<std::uint32_t>(i));
        if (fan[v] == kAbsent32) fan[v] = r;
        else if (fan[v] != r) return false;
    }
    const std::ptrdiff_t euler = static_cast<std::ptrdiff_t>(nv) -
                                 static_cast<std::ptrdiff_t>(unique_edges) +
                                 static_cast<std::ptrdiff_t>(nf);
    return boundary_edges > 0 && euler == 1;
}

struct Frame2 {
    Vec tH;
    Vec tV;
    Vec n;
};

struct AlignTri {
    Face face{};
    double area2 = 0.0;
    std::array<UV, 3> grad{};  // gradients w.r.t. local orthonormal (tH, tV) coords
    UV eH_dir{};
    UV eV_dir{};
    double qxx = 1.0, qxy = 0.0, qyy = 1.0;

    std::array<double, 4> jacobian(const std::vector<UV>& uv) const noexcept {
        const UV u{uv[face[1]][0] - uv[face[0]][0], uv[face[1]][1] - uv[face[0]][1]};
        const UV v{uv[face[2]][0] - uv[face[0]][0], uv[face[2]][1] - uv[face[0]][1]};
        const double j00 = grad[1][0] * u[0] + grad[2][0] * v[0];
        const double j01 = grad[1][1] * u[0] + grad[2][1] * v[0];
        const double j10 = grad[1][0] * u[1] + grad[2][0] * v[1];
        const double j11 = grad[1][1] * u[1] + grad[2][1] * v[1];
        return {j00, j01, j10, j11};
    }
};

bool try_analyze_direct(detail::SymbolicCholesky& sym, std::size_t n,
                        const std::vector<std::array<std::size_t, 2>>& edges) {
    if (n == 0 || n > kDirectSolveLimit) return false;
    try {
        sym.analyze(n, edges);
    } catch (const std::invalid_argument&) {
        sym = detail::SymbolicCholesky{};
        return false;
    }
    if (sym.entry_count > kMaxDirectEntries) {
        sym = detail::SymbolicCholesky{};
        return false;
    }
    return true;
}

void split_bowtie_vertices(Mesh& mesh, std::vector<Vec>* normals,
                           std::vector<double>* support, std::size_t max_vertices = 0,
                           detail::ScopedPool* pool = nullptr) {
    const std::size_t nf = mesh.faces.size();
    if (nf == 0) return;
    const std::size_t orig_nv = mesh.vertices.size();
    require(!normals || normals->size() == orig_nv,
            "normals size must match vertex count in split_bowtie_vertices");
    require(!support || support->size() == orig_nv,
            "support size must match vertex count in split_bowtie_vertices");
    struct CornerEdge { std::uint32_t u, v, corner; };
    const Face* fp = mesh.faces.data();
    const std::size_t nr = nf * 3;
    std::vector<std::uint32_t> u_ptr(orig_nv + 1, 0);
    std::uint32_t* upp = u_ptr.data();
    for (std::size_t fi = 0; fi < nf; ++fi) {
        const Face& f = fp[fi];
        ++upp[(f[0] < f[1] ? f[0] : f[1]) + 1];
        ++upp[(f[1] < f[2] ? f[1] : f[2]) + 1];
        ++upp[(f[2] < f[0] ? f[2] : f[0]) + 1];
    }
    for (std::size_t i = 0; i < orig_nv; ++i) upp[i + 1] += upp[i];
    std::vector<std::uint32_t> u_cur(u_ptr.begin(), u_ptr.begin() + static_cast<std::ptrdiff_t>(orig_nv));
    std::uint32_t* ucp = u_cur.data();
    std::vector<CornerEdge> ce(nr);
    CornerEdge* cep = ce.data();
    for (std::size_t fi = 0; fi < nf; ++fi) {
        const Face& f = fp[fi];
        const auto base = static_cast<std::uint32_t>(fi * 3);
        for (std::size_t j = 0; j < 3; ++j) {
            const std::size_t a = f[j], b = f[(j + 1) % 3];
            const std::uint32_t u = static_cast<std::uint32_t>(a < b ? a : b);
            const std::uint32_t v = static_cast<std::uint32_t>(a < b ? b : a);
            cep[ucp[u]++] = {u, v, base + static_cast<std::uint32_t>(j)};
        }
    }
    auto sort_buckets = [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
        for (std::size_t u = beg; u < end; ++u) {
            const std::uint32_t b = upp[u], e = upp[u + 1];
            if (e - b > 1) {
                std::sort(cep + b, cep + e, [](const CornerEdge& a, const CornerEdge& b_rec) {
                    return a.v < b_rec.v || (a.v == b_rec.v && a.corner < b_rec.corner);
                });
            }
        }
    };
    if (pool) pool->parallel_chunks(orig_nv, 4096, sort_buckets);
    else detail::parallel_chunks(orig_nv, 4096, sort_buckets);

    std::vector<std::uint32_t> parent(nr);
    std::uint32_t* pp = parent.data();
    for (std::size_t i = 0; i < nr; ++i) pp[i] = static_cast<std::uint32_t>(i);
    auto find = [&](std::uint32_t x) noexcept -> std::uint32_t {
        while (pp[x] != x) { pp[x] = pp[pp[x]]; x = pp[x]; }
        return x;
    };
    auto unite = [&](std::uint32_t a, std::uint32_t b) noexcept {
        a = find(a); b = find(b);
        if (a != b) pp[b] = a;
    };
    for (std::size_t i = 0; i < nr;) {
        std::size_t j = i + 1;
        while (j < nr && cep[j].u == cep[i].u && cep[j].v == cep[i].v) ++j;
        if (j - i == 2) {
            const std::uint32_t c0 = cep[i].corner;
            const std::uint32_t c1 = cep[i + 1].corner;
            const std::uint32_t f0 = c0 / 3, o0 = c0 % 3;
            const std::uint32_t f1 = c1 / 3, o1 = c1 % 3;
            if (fp[f0][o0] == fp[f1][(o1 + 1) % 3]) {
                unite(c0, f1 * 3 + (o1 + 1) % 3);
                unite(f0 * 3 + (o0 + 1) % 3, c1);
            }
        }
        i = j;
    }
    std::vector<std::uint32_t> first_root(orig_nv, kAbsent32);
    std::map<std::pair<std::size_t, std::size_t>, std::size_t> extra_vid;
    for (std::size_t ci = 0; ci < nf * 3; ++ci) {
        std::size_t& vref = mesh.faces[ci / 3][ci % 3];
        const std::size_t v = vref;
        const std::uint32_t r = find(static_cast<std::uint32_t>(ci));
        if (first_root[v] == kAbsent32) {
            first_root[v] = r;
        } else if (first_root[v] != r) {
            const std::pair<std::size_t, std::size_t> vr_key{v, static_cast<std::size_t>(r)};
            auto it = extra_vid.find(vr_key);
            if (it == extra_vid.end()) {
                if (max_vertices > 0) {
                    require(mesh.vertices.size() < max_vertices,
                            "Surface Nets vertex count exceeds max_vertices during fan split");
                }
                const std::size_t nv_new = mesh.vertices.size();
                mesh.vertices.push_back(mesh.vertices[v]);
                if (normals) normals->push_back((*normals)[v]);
                if (support) support->push_back((*support)[v]);
                it = extra_vid.emplace(vr_key, nv_new).first;
            }
            vref = it->second;
        }
    }
}

struct ChartInput {
    Mesh mesh;
    std::vector<Vec> normals;
};

std::vector<ChartInput> bisect_component(const ChartInput& src) {
    const std::size_t nf = src.mesh.faces.size();
    require(nf > 2, "cannot bisect component with at most 2 faces");
    struct EdgeRec { std::uint64_t key; std::size_t fi; };
    std::vector<EdgeRec> ers;
    ers.reserve(nf * 3);
    for (std::size_t fi = 0; fi < nf; ++fi) {
        const auto& f = src.mesh.faces[fi];
        for (int j = 0; j < 3; ++j) {
            const std::size_t u = std::min(f[j], f[(j + 1) % 3]);
            const std::size_t v = std::max(f[j], f[(j + 1) % 3]);
            ers.push_back({(static_cast<std::uint64_t>(u) << 32) | static_cast<std::uint64_t>(v), fi});
        }
    }
    std::sort(ers.begin(), ers.end(), [](const EdgeRec& a, const EdgeRec& b) {
        return a.key < b.key || (a.key == b.key && a.fi < b.fi);
    });
    std::vector<std::vector<std::size_t>> dual(nf);
    for (std::size_t i = 0; i + 1 < ers.size();) {
        std::size_t j = i + 1;
        while (j < ers.size() && ers[j].key == ers[i].key) ++j;
        if (j - i == 2) {
            dual[ers[i].fi].push_back(ers[i + 1].fi);
            dual[ers[i + 1].fi].push_back(ers[i].fi);
        }
        i = j;
    }
    auto bfs = [&](std::size_t start) {
        std::vector<int> dist(nf, -1);
        std::vector<std::size_t> q{start};
        dist[start] = 0;
        for (std::size_t qi = 0; qi < q.size(); ++qi) {
            for (std::size_t nb : dual[q[qi]]) {
                if (dist[nb] < 0) {
                    dist[nb] = dist[q[qi]] + 1;
                    q.push_back(nb);
                }
            }
        }
        return std::pair<std::vector<int>, std::size_t>{std::move(dist), q.back()};
    };
    const auto [d0, f_a] = bfs(0);
    const auto [da, f_b] = bfs(f_a);
    const auto [db, f_c] = bfs(f_b);
    (void)d0;
    (void)f_c;

    std::vector<std::size_t> order(nf);
    std::iota(order.begin(), order.end(), std::size_t{0});
    const std::size_t split = nf / 2;
    std::nth_element(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(split), order.end(),
                     [&](std::size_t x, std::size_t y) {
                         const int sx = da[x] - db[x];
                         const int sy = da[y] - db[y];
                         return sx < sy || (sx == sy && x < y);
                     });
    std::vector<std::uint8_t> side(nf, 0);
    for (std::size_t i = split; i < nf; ++i) side[order[i]] = 1;

    std::vector<ChartInput> result;
    std::vector<std::size_t> vmap(src.mesh.vertices.size(), kAbsentSz);
    for (std::uint8_t s = 0; s < 2; ++s) {
        Mesh sub_m;
        std::vector<Vec> sub_n;
        std::vector<std::size_t> used;
        for (std::size_t fi = 0; fi < nf; ++fi) {
            if (side[fi] != s) continue;
            const auto& f = src.mesh.faces[fi];
            Face nf_i{};
            for (int k = 0; k < 3; ++k) {
                const std::size_t ov = f[k];
                if (vmap[ov] == kAbsentSz) {
                    vmap[ov] = sub_m.vertices.size();
                    sub_m.vertices.push_back(src.mesh.vertices[ov]);
                    sub_n.push_back(src.normals[ov]);
                    used.push_back(ov);
                }
                nf_i[k] = vmap[ov];
            }
            sub_m.faces.push_back(nf_i);
        }
        for (std::size_t ov : used) vmap[ov] = kAbsentSz;
        if (sub_m.faces.empty()) continue;
        split_bowtie_vertices(sub_m, &sub_n, nullptr, 0);
        auto parts = split_components(sub_m);
        for (auto& p : parts) {
            std::vector<Vec> pn;
            pn.reserve(p.orig_vertices.size());
            for (std::size_t ov : p.orig_vertices) pn.push_back(sub_n[ov]);
            result.push_back({std::move(p.mesh), std::move(pn)});
        }
    }
    return result;
}

double sd_weight(double sigma) noexcept {
    if (std::abs(sigma - 1.0) < 1e-8) return 4.0;
    const double r = 1.0 / sigma;
    return std::clamp(1.0 + r + r * r + r * r * r, 1e-12, 1e14);
}

double flip_free_step(const std::vector<AlignTri>& tris,
                      const std::vector<UV>& uv,
                      const std::vector<UV>& du,
                      detail::ScopedPool* pool = nullptr) noexcept {
    const std::size_t nf = tris.size();
    const AlignTri* tp = tris.data();
    const UV* up = uv.data();
    const UV* dp = du.data();
    auto eval_range = [&](std::size_t beg, std::size_t end) noexcept -> double {
        double t_max = 1.0;
        for (std::size_t fi = beg; fi < end; ++fi) {
            const auto [i0, i1, i2] = tp[fi].face;
            const double e1x = up[i1][0] - up[i0][0];
            const double e1y = up[i1][1] - up[i0][1];
            const double e2x = up[i2][0] - up[i0][0];
            const double e2y = up[i2][1] - up[i0][1];
            const double d1x = dp[i1][0] - dp[i0][0];
            const double d1y = dp[i1][1] - dp[i0][1];
            const double d2x = dp[i2][0] - dp[i0][0];
            const double d2y = dp[i2][1] - dp[i0][1];
            const double c = e1x * e2y - e1y * e2x;
            const double b = (e1x * d2y - e1y * d2x) + (d1x * e2y - d1y * e2x);
            const double a = d1x * d2y - d1y * d2x;
            double root = std::numeric_limits<double>::infinity();
            if (std::abs(a) <= 1e-18 * (std::abs(b) + std::abs(c) + 1.0)) {
                if (b < 0.0) root = -c / b;
            } else {
                const double disc = b * b - 4.0 * a * c;
                if (disc >= 0.0) {
                    const double s = std::sqrt(disc);
                    const double r1 = (-b - s) / (2.0 * a);
                    const double r2 = (-b + s) / (2.0 * a);
                    if (r1 > 0.0) root = std::min(root, r1);
                    if (r2 > 0.0) root = std::min(root, r2);
                }
            }
            if (std::isfinite(root) && root > 0.0) {
                t_max = std::min(t_max, 0.8 * root);
            }
        }
        return std::max(0.0, t_max);
    };
    if (!pool || nf < 8192) return eval_range(0, nf);
    const std::size_t nt = std::clamp<std::size_t>(nf / 4096, 1, pool->size());
    std::vector<double> part(nt, 1.0);
    pool->parallel_chunks(nf, 4096, [&](std::size_t tid, std::size_t, std::size_t beg, std::size_t end) {
        part[tid] = eval_range(beg, end);
    });
    return std::max(0.0, *std::min_element(part.begin(), part.end()));
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
inline int sn_block4_uniform_avx2(const double* f00, const double* f01,
                                  const double* f10, const double* f11,
                                  double lv) noexcept {
    const __m256d vlv = _mm256_set1_pd(lv);
    const int m0 = _mm256_movemask_pd(_mm256_cmp_pd(_mm256_loadu_pd(f00), vlv, _CMP_GE_OQ));
    const int m1 = _mm256_movemask_pd(_mm256_cmp_pd(_mm256_loadu_pd(f00 + 1), vlv, _CMP_GE_OQ));
    const int m2 = _mm256_movemask_pd(_mm256_cmp_pd(_mm256_loadu_pd(f01), vlv, _CMP_GE_OQ));
    const int m3 = _mm256_movemask_pd(_mm256_cmp_pd(_mm256_loadu_pd(f01 + 1), vlv, _CMP_GE_OQ));
    const int m4 = _mm256_movemask_pd(_mm256_cmp_pd(_mm256_loadu_pd(f10), vlv, _CMP_GE_OQ));
    const int m5 = _mm256_movemask_pd(_mm256_cmp_pd(_mm256_loadu_pd(f10 + 1), vlv, _CMP_GE_OQ));
    const int m6 = _mm256_movemask_pd(_mm256_cmp_pd(_mm256_loadu_pd(f11), vlv, _CMP_GE_OQ));
    const int m7 = _mm256_movemask_pd(_mm256_cmp_pd(_mm256_loadu_pd(f11 + 1), vlv, _CMP_GE_OQ));
    const int all_or = m0 | m1 | m2 | m3 | m4 | m5 | m6 | m7;
    if (all_or == 0) return 1;
    const int all_and = m0 & m1 & m2 & m3 & m4 & m5 & m6 & m7;
    return (all_and == 0xF) ? 1 : 0;
}

inline bool sn_cpu_has_avx2() noexcept {
    static const bool supported = []() noexcept {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2");
    }();
    return supported;
}
#endif

struct BoundaryTopology {
    bool valid = false;
    std::size_t unique_edges = 0;
    std::ptrdiff_t euler = 0;
    std::size_t genus = 0;
    std::vector<std::vector<std::size_t>> loops;
    std::vector<double> arc_lengths;
    std::size_t outer_idx = 0;
    bool all_holes_small = false;
};

BoundaryTopology analyze_boundary_topology(const Mesh& m) {
    BoundaryTopology out;
    const std::size_t nv = m.vertices.size();
    const std::size_t nf = m.faces.size();
    if (nv == 0 || nf == 0) return out;

    struct EdgeRec { std::uint32_t u, v, fi; std::uint8_t off; };
    const Face* fp = m.faces.data();
    std::vector<std::uint32_t> u_ptr(nv + 1, 0);
    for (std::size_t fi = 0; fi < nf; ++fi) {
        const Face& f = fp[fi];
        for (int j = 0; j < 3; ++j) {
            const std::size_t a = f[static_cast<std::size_t>(j)];
            const std::size_t b = f[static_cast<std::size_t>((j + 1) % 3)];
            if (a >= nv || b >= nv || a == b) return out;
            ++u_ptr[(a < b ? a : b) + 1];
        }
    }
    for (std::size_t i = 0; i < nv; ++i) u_ptr[i + 1] += u_ptr[i];
    std::vector<std::uint32_t> u_cur(u_ptr.begin(), u_ptr.begin() + static_cast<std::ptrdiff_t>(nv));
    std::vector<EdgeRec> recs(nf * 3);
    for (std::size_t fi = 0; fi < nf; ++fi) {
        const Face& f = fp[fi];
        for (int j = 0; j < 3; ++j) {
            const std::size_t a = f[static_cast<std::size_t>(j)];
            const std::size_t b = f[static_cast<std::size_t>((j + 1) % 3)];
            const std::uint32_t u = static_cast<std::uint32_t>(a < b ? a : b);
            const std::uint32_t v = static_cast<std::uint32_t>(a < b ? b : a);
            recs[u_cur[u]++] = {u, v, static_cast<std::uint32_t>(fi), static_cast<std::uint8_t>(j)};
        }
    }
    for (std::size_t u = 0; u < nv; ++u) {
        const std::uint32_t b = u_ptr[u], e = u_ptr[u + 1];
        if (e - b > 1) {
            std::sort(recs.begin() + b, recs.begin() + e, [](const EdgeRec& a, const EdgeRec& b_rec) {
                return a.v < b_rec.v || (a.v == b_rec.v && a.fi < b_rec.fi);
            });
        }
    }

    std::vector<std::uint32_t> c_parent(nf * 3);
    std::iota(c_parent.begin(), c_parent.end(), std::uint32_t{0});
    auto c_find = [&](std::uint32_t x) noexcept -> std::uint32_t {
        while (c_parent[x] != x) { c_parent[x] = c_parent[c_parent[x]]; x = c_parent[x]; }
        return x;
    };
    auto c_unite = [&](std::uint32_t a, std::uint32_t b) noexcept {
        a = c_find(a); b = c_find(b);
        if (a != b) c_parent[b] = a;
    };

    std::vector<std::array<std::uint32_t, 3>> f_nb(nf, {kAbsent32, kAbsent32, kAbsent32});
    std::vector<std::uint32_t> bnd_next(nv, kAbsent32);
    std::size_t unique_edges = 0;
    std::size_t bnd_edges = 0;
    const std::size_t nr = nf * 3;
    for (std::size_t i = 0; i < nr;) {
        std::size_t j = i + 1;
        while (j < nr && recs[j].u == recs[i].u && recs[j].v == recs[i].v) ++j;
        const std::size_t cnt = j - i;
        if (cnt > 2) return out;
        if (cnt == 1) {
            const auto& r0 = recs[i];
            const Face& f0 = fp[r0.fi];
            const std::size_t a = f0[r0.off];
            const std::size_t b = f0[(r0.off + 1) % 3];
            if (bnd_next[a] != kAbsent32) return out;
            bnd_next[a] = static_cast<std::uint32_t>(b);
            ++bnd_edges;
        } else {
            const auto& r0 = recs[i];
            const auto& r1 = recs[i + 1];
            const Face& f0 = fp[r0.fi];
            const Face& f1 = fp[r1.fi];
            if (f0[r0.off] != f1[(r1.off + 1) % 3]) return out;
            if (f0[(r0.off + 2) % 3] == f1[(r1.off + 2) % 3]) return out;
            c_unite(r0.fi * 3u + r0.off, r1.fi * 3u + static_cast<std::uint32_t>((r1.off + 1) % 3));
            c_unite(r0.fi * 3u + static_cast<std::uint32_t>((r0.off + 1) % 3), r1.fi * 3u + r1.off);
            f_nb[r0.fi][r0.off] = r1.fi;
            f_nb[r1.fi][r1.off] = r0.fi;
        }
        ++unique_edges;
        i = j;
    }

    // Verify vertex-fan manifoldness and that every vertex is referenced by at least one face.
    std::vector<std::uint32_t> fan(nv, kAbsent32);
    for (std::size_t ci = 0; ci < nr; ++ci) {
        const std::size_t v = fp[ci / 3][ci % 3];
        const std::uint32_t r = c_find(static_cast<std::uint32_t>(ci));
        if (fan[v] == kAbsent32) fan[v] = r;
        else if (fan[v] != r) return out;
    }
    for (std::size_t v = 0; v < nv; ++v) {
        if (fan[v] == kAbsent32) return out;
    }

    // Verify single dual-face-connected component before applying Euler's formula.
    {
        std::vector<std::uint8_t> f_vis(nf, 0);
        std::vector<std::uint32_t> fq;
        fq.reserve(nf);
        f_vis[0] = 1;
        fq.push_back(0);
        for (std::size_t qi = 0; qi < fq.size(); ++qi) {
            const std::uint32_t fi = fq[qi];
            for (int k = 0; k < 3; ++k) {
                const std::uint32_t nb = f_nb[fi][static_cast<std::size_t>(k)];
                if (nb != kAbsent32 && !f_vis[nb]) {
                    f_vis[nb] = 1;
                    fq.push_back(nb);
                }
            }
        }
        if (fq.size() != nf) return out;
    }

    std::vector<std::uint8_t> seen(nv, 0);
    std::size_t visited_bnd = 0;
    for (std::size_t start = 0; start < nv; ++start) {
        if (bnd_next[start] == kAbsent32 || seen[start]) continue;
        std::vector<std::size_t> lp;
        std::size_t cur = start;
        double arc = 0.0;
        while (!seen[cur]) {
            seen[cur] = 1;
            lp.push_back(cur);
            const std::uint32_t nxt = bnd_next[cur];
            if (nxt == kAbsent32) return out;
            arc += norm(sub(m.vertices[nxt], m.vertices[cur]));
            cur = nxt;
        }
        if (cur != start || lp.size() < 3) return out;
        visited_bnd += lp.size();
        out.loops.push_back(std::move(lp));
        out.arc_lengths.push_back(arc);
    }
    if (visited_bnd != bnd_edges) return out;

    const std::ptrdiff_t euler = static_cast<std::ptrdiff_t>(nv) -
                                 static_cast<std::ptrdiff_t>(unique_edges) +
                                 static_cast<std::ptrdiff_t>(nf);
    const std::ptrdiff_t two_g = 2 - static_cast<std::ptrdiff_t>(out.loops.size()) - euler;
    if (two_g < 0 || (two_g & 1) != 0) return out;

    out.unique_edges = unique_edges;
    out.euler = euler;
    out.genus = static_cast<std::size_t>(two_g / 2);
    if (!out.loops.empty()) {
        std::size_t best = 0;
        for (std::size_t i = 1; i < out.arc_lengths.size(); ++i) {
            if (out.arc_lengths[i] > out.arc_lengths[best]) best = i;
        }
        out.outer_idx = best;
        const double outer_len = out.arc_lengths[best];
        out.all_holes_small = (outer_len > 0.0);
        for (std::size_t i = 0; i < out.arc_lengths.size(); ++i) {
            if (i != best && out.arc_lengths[i] >= 0.5 * outer_len) {
                out.all_holes_small = false;
                break;
            }
        }
    }
    out.valid = true;
    return out;
}

struct HandleCutResult {
    bool ok = false;
    Mesh mesh;
    std::vector<Vec> normals;
    BoundaryTopology topo;
};

HandleCutResult cut_handles_to_genus_zero(const Mesh& src, const std::vector<Vec>& src_normals) {
    HandleCutResult res;
    if (src_normals.size() != src.vertices.size()) return res;
    Mesh cur = src;
    std::vector<Vec> cur_n = src_normals;
    BoundaryTopology topo = analyze_boundary_topology(cur);
    if (!topo.valid || topo.loops.empty()) return res;

    for (std::size_t pass = 0; pass < 32 && topo.genus > 0; ++pass) {
        const std::size_t nv_real = cur.vertices.size();
        const std::size_t nf_real = cur.faces.size();
        const std::size_t n_loops = topo.loops.size();
        const std::size_t nv_all = nv_real + n_loops;

        // Build closed mesh M** by capping every boundary loop with a virtual apex vertex.
        std::size_t extra_faces = 0;
        for (const auto& lp : topo.loops) extra_faces += lp.size();
        const std::size_t nf_all = nf_real + extra_faces;
        std::vector<Face> faces_all;
        faces_all.reserve(nf_all);
        faces_all.insert(faces_all.end(), cur.faces.begin(), cur.faces.end());
        for (std::size_t li = 0; li < n_loops; ++li) {
            const auto& lp = topo.loops[li];
            const std::size_t apex = nv_real + li;
            const std::size_t m = lp.size();
            for (std::size_t k = 0; k < m; ++k) {
                faces_all.push_back({lp[(k + 1) % m], lp[k], apex});
            }
        }

        // Build undirected edges and face adjacency on closed M** via counting sort.
        struct CRec { std::uint32_t u, v, fi; std::uint8_t off; };
        std::vector<std::uint32_t> u_ptr(nv_all + 1, 0);
        for (std::size_t fi = 0; fi < nf_all; ++fi) {
            const Face& f = faces_all[fi];
            for (int j = 0; j < 3; ++j) {
                const std::size_t a = f[static_cast<std::size_t>(j)];
                const std::size_t b = f[static_cast<std::size_t>((j + 1) % 3)];
                ++u_ptr[(a < b ? a : b) + 1];
            }
        }
        for (std::size_t i = 0; i < nv_all; ++i) u_ptr[i + 1] += u_ptr[i];
        std::vector<std::uint32_t> u_cur(u_ptr.begin(), u_ptr.begin() + static_cast<std::ptrdiff_t>(nv_all));
        std::vector<CRec> recs(nf_all * 3);
        for (std::size_t fi = 0; fi < nf_all; ++fi) {
            const Face& f = faces_all[fi];
            for (int j = 0; j < 3; ++j) {
                const std::size_t a = f[static_cast<std::size_t>(j)];
                const std::size_t b = f[static_cast<std::size_t>((j + 1) % 3)];
                const std::uint32_t u = static_cast<std::uint32_t>(a < b ? a : b);
                const std::uint32_t v = static_cast<std::uint32_t>(a < b ? b : a);
                recs[u_cur[u]++] = {u, v, static_cast<std::uint32_t>(fi), static_cast<std::uint8_t>(j)};
            }
        }
        for (std::size_t u = 0; u < nv_all; ++u) {
            const std::uint32_t b = u_ptr[u], e = u_ptr[u + 1];
            if (e - b > 1) {
                std::sort(recs.begin() + b, recs.begin() + e, [](const CRec& a, const CRec& b_rec) {
                    return a.v < b_rec.v || (a.v == b_rec.v && a.fi < b_rec.fi);
                });
            }
        }

        struct UEdge { std::uint32_t u, v, f0, f1; };
        std::vector<UEdge> uedges;
        uedges.reserve(nf_all * 3 / 2);
        std::vector<std::array<std::uint32_t, 3>> f_eid(nf_all, {kAbsent32, kAbsent32, kAbsent32});
        std::vector<std::array<std::uint32_t, 3>> f_nb(nf_all, {kAbsent32, kAbsent32, kAbsent32});
        for (std::size_t i = 0; i < recs.size();) {
            std::size_t j = i + 1;
            while (j < recs.size() && recs[j].u == recs[i].u && recs[j].v == recs[i].v) ++j;
            if (j - i != 2) return res;
            const auto eid = static_cast<std::uint32_t>(uedges.size());
            const auto& r0 = recs[i];
            const auto& r1 = recs[i + 1];
            uedges.push_back({r0.u, r0.v, r0.fi, r1.fi});
            f_eid[r0.fi][r0.off] = eid;
            f_eid[r1.fi][r1.off] = eid;
            f_nb[r0.fi][r0.off] = r1.fi;
            f_nb[r1.fi][r1.off] = r0.fi;
            i = j;
        }

        // Build full vertex adjacency on closed M** for Erickson-Whittlesey shortest homology loops.
        std::vector<std::vector<std::pair<std::uint32_t, std::uint32_t>>> vadj(nv_all);
        for (std::size_t ei = 0; ei < uedges.size(); ++ei) {
            const auto& e = uedges[ei];
            vadj[e.u].push_back({e.v, static_cast<std::uint32_t>(ei)});
            vadj[e.v].push_back({e.u, static_cast<std::uint32_t>(ei)});
        }

        std::vector<std::uint32_t> parent_v(nv_all, kAbsent32);
        std::vector<std::uint32_t> depth_v(nv_all, 0);
        std::vector<std::uint8_t> in_tree(uedges.size(), 0);
        std::vector<std::uint8_t> seen_f(nf_all, 0);
        std::vector<std::uint8_t> in_cotree(uedges.size(), 0);
        std::vector<std::uint32_t> vq, fq, pu, pv;
        vq.reserve(nv_all);
        fq.reserve(nf_all);

        // Given root vertex r: build primal BFS shortest-path tree T(r) on M**, then dual spanning
        // tree T* on E \ T(r). Leftover edges L = E \ (T U T*) yield shortest non-contractible
        // homology cycles through r (Erickson-Whittlesey).
        auto ew_cycles_from_root = [&](std::uint32_t root_v,
                                       std::vector<std::vector<std::uint32_t>>& out_cycles) -> bool {
            out_cycles.clear();
            std::fill(parent_v.begin(), parent_v.end(), kAbsent32);
            std::fill(depth_v.begin(), depth_v.end(), std::uint32_t{0});
            std::fill(in_tree.begin(), in_tree.end(), std::uint8_t{0});
            vq.clear();
            parent_v[root_v] = root_v;
            vq.push_back(root_v);
            for (std::size_t qi = 0; qi < vq.size(); ++qi) {
                const std::uint32_t u = vq[qi];
                for (const auto& [v, ei] : vadj[u]) {
                    if (parent_v[v] == kAbsent32) {
                        parent_v[v] = u;
                        depth_v[v] = depth_v[u] + 1;
                        in_tree[ei] = 1;
                        vq.push_back(v);
                    }
                }
            }
            if (vq.size() != nv_all) return false;

            std::fill(seen_f.begin(), seen_f.end(), std::uint8_t{0});
            std::fill(in_cotree.begin(), in_cotree.end(), std::uint8_t{0});
            fq.clear();
            seen_f[0] = 1;
            fq.push_back(0);
            for (std::size_t qi = 0; qi < fq.size(); ++qi) {
                const std::uint32_t fi = fq[qi];
                for (int k = 0; k < 3; ++k) {
                    const std::uint32_t eid = f_eid[fi][static_cast<std::size_t>(k)];
                    const std::uint32_t nb = f_nb[fi][static_cast<std::size_t>(k)];
                    if (!in_tree[eid] && nb != kAbsent32 && !seen_f[nb]) {
                        seen_f[nb] = 1;
                        in_cotree[eid] = 1;
                        fq.push_back(nb);
                    }
                }
            }
            if (fq.size() != nf_all) return false;

            for (std::size_t ei = 0; ei < uedges.size(); ++ei) {
                if (in_tree[ei] || in_cotree[ei]) continue;
                pu.clear();
                pv.clear();
                std::uint32_t a = uedges[ei].u;
                std::uint32_t b = uedges[ei].v;
                while (depth_v[a] > depth_v[b]) { pu.push_back(a); a = parent_v[a]; }
                while (depth_v[b] > depth_v[a]) { pv.push_back(b); b = parent_v[b]; }
                while (a != b) {
                    pu.push_back(a); a = parent_v[a];
                    pv.push_back(b); b = parent_v[b];
                }
                std::vector<std::uint32_t> cyc;
                cyc.reserve(pu.size() + pv.size() + 1);
                cyc.insert(cyc.end(), pu.begin(), pu.end());
                cyc.push_back(a);
                for (auto it = pv.rbegin(); it != pv.rend(); ++it) cyc.push_back(*it);
                out_cycles.push_back(std::move(cyc));
            }
            std::sort(out_cycles.begin(), out_cycles.end(), [](const auto& a, const auto& b) {
                return a.size() < b.size() || (a.size() == b.size() && a < b);
            });
            return true;
        };

        std::vector<std::vector<std::uint32_t>> cycles;
        if (!ew_cycles_from_root(0, cycles)) return res;
        if (cycles.empty()) break;

        // Re-root at vertices on the shortest initial cycles to tighten handle necks to minimal length.
        std::vector<std::uint32_t> cand_roots;
        for (std::size_t ci = 0; ci < cycles.size() && cand_roots.size() < 4; ++ci) {
            for (std::uint32_t v : cycles[ci]) {
                if (v < nv_real && v != 0 &&
                    std::find(cand_roots.begin(), cand_roots.end(), v) == cand_roots.end()) {
                    cand_roots.push_back(v);
                    break;
                }
            }
        }
        std::vector<std::vector<std::uint32_t>> extra_cycles;
        for (std::uint32_t r : cand_roots) {
            if (ew_cycles_from_root(r, extra_cycles)) {
                for (auto& ec : extra_cycles) cycles.push_back(std::move(ec));
            }
        }
        std::sort(cycles.begin(), cycles.end(), [](const auto& a, const auto& b) {
            return a.size() < b.size() || (a.size() == b.size() && a < b);
        });

        auto edge_key = [](std::uint32_t a, std::uint32_t b) noexcept -> std::uint64_t {
            const std::uint32_t u = a < b ? a : b;
            const std::uint32_t v = a < b ? b : a;
            return (static_cast<std::uint64_t>(u) << 32) | static_cast<std::uint64_t>(v);
        };

        // Verify dual-face connectivity when cutting a set of edges (guarantees 1 connected component).
        auto stays_connected_without = [&](const std::unordered_set<std::uint64_t>& blocked) -> bool {
            std::vector<std::uint8_t> vis_f(nf_real, 0);
            std::vector<std::uint32_t> qf;
            qf.reserve(nf_real);
            vis_f[0] = 1;
            qf.push_back(0);
            for (std::size_t qi = 0; qi < qf.size(); ++qi) {
                const std::uint32_t fi = qf[qi];
                for (int k = 0; k < 3; ++k) {
                    const std::uint32_t nb = f_nb[fi][static_cast<std::size_t>(k)];
                    if (nb >= nf_real || vis_f[nb]) continue;
                    const auto& ue = uedges[f_eid[fi][static_cast<std::size_t>(k)]];
                    if (blocked.find(edge_key(ue.u, ue.v)) != blocked.end()) continue;
                    vis_f[nb] = 1;
                    qf.push_back(nb);
                }
            }
            return qf.size() == nf_real;
        };

        // Pick the shortest cycle whose real edges do not disconnect the mesh.
        // Prefer cycles strictly inside real vertices (turns a handle into 2 small internal holes).
        std::unordered_set<std::uint64_t> cut_edges;
        auto try_pick = [&](bool real_only) -> bool {
            for (const auto& cyc : cycles) {
                if (real_only) {
                    bool all_real = true;
                    for (std::uint32_t v : cyc) {
                        if (v >= nv_real) { all_real = false; break; }
                    }
                    if (!all_real) continue;
                }
                std::unordered_set<std::uint64_t> cand;
                const std::size_t m = cyc.size();
                for (std::size_t k = 0; k < m; ++k) {
                    const std::uint32_t u = cyc[k];
                    const std::uint32_t v = cyc[(k + 1) % m];
                    if (u < nv_real && v < nv_real) cand.insert(edge_key(u, v));
                }
                if (cand.empty()) continue;
                if (stays_connected_without(cand)) {
                    cut_edges = std::move(cand);
                    return true;
                }
            }
            return false;
        };
        if (!try_pick(true) && !try_pick(false)) return res;

        // Split cur along cut_edges via corner union-find.
        std::vector<std::uint32_t> c_par(nf_real * 3);
        std::iota(c_par.begin(), c_par.end(), std::uint32_t{0});
        auto cfind = [&](std::uint32_t x) noexcept {
            while (c_par[x] != x) { c_par[x] = c_par[c_par[x]]; x = c_par[x]; }
            return x;
        };
        auto cunite = [&](std::uint32_t a, std::uint32_t b) noexcept {
            a = cfind(a); b = cfind(b);
            if (a != b) c_par[b] = a;
        };
        for (std::size_t i = 0; i < recs.size();) {
            std::size_t j = i + 1;
            while (j < recs.size() && recs[j].u == recs[i].u && recs[j].v == recs[i].v) ++j;
            if (j - i == 2) {
                const auto& r0 = recs[i];
                const auto& r1 = recs[i + 1];
                if (r0.fi < nf_real && r1.fi < nf_real &&
                    cut_edges.find(edge_key(r0.u, r0.v)) == cut_edges.end()) {
                    const Face& f0 = cur.faces[r0.fi];
                    const Face& f1 = cur.faces[r1.fi];
                    if (f0[r0.off] == f1[(r1.off + 1) % 3]) {
                        cunite(r0.fi * 3u + r0.off, r1.fi * 3u + static_cast<std::uint32_t>((r1.off + 1) % 3));
                        cunite(r0.fi * 3u + static_cast<std::uint32_t>((r0.off + 1) % 3), r1.fi * 3u + r1.off);
                    }
                }
            }
            i = j;
        }

        std::vector<std::uint32_t> first_root(nv_real, kAbsent32);
        std::unordered_map<std::uint32_t, std::size_t> root_to_vid;
        for (std::size_t ci = 0; ci < nf_real * 3; ++ci) {
            std::size_t& vref = cur.faces[ci / 3][ci % 3];
            const std::size_t v = vref;
            const std::uint32_t r = cfind(static_cast<std::uint32_t>(ci));
            if (first_root[v] == kAbsent32) {
                first_root[v] = r;
                root_to_vid[r] = v;
            } else if (first_root[v] != r) {
                auto [it, ins] = root_to_vid.emplace(r, cur.vertices.size());
                if (ins) {
                    cur.vertices.push_back(cur.vertices[v]);
                    cur_n.push_back(cur_n[v]);
                }
                vref = it->second;
            }
        }
        split_bowtie_vertices(cur, &cur_n, nullptr, 0);

        // Verify the cut kept the mesh a single connected component and made topological progress.
        {
            const std::size_t nvc = cur.vertices.size();
            std::vector<std::uint32_t> dsu(nvc);
            std::iota(dsu.begin(), dsu.end(), std::uint32_t{0});
            auto dfind = [&](std::uint32_t x) noexcept {
                while (dsu[x] != x) { dsu[x] = dsu[dsu[x]]; x = dsu[x]; }
                return x;
            };
            for (const auto& f : cur.faces) {
                const auto a = static_cast<std::uint32_t>(f[0]);
                const auto b = static_cast<std::uint32_t>(f[1]);
                const auto c = static_cast<std::uint32_t>(f[2]);
                std::uint32_t ra = dfind(a), rb = dfind(b), rc = dfind(c);
                if (ra != rb) dsu[rb] = ra;
                ra = dfind(ra);
                if (ra != rc) dsu[rc] = ra;
            }
            const std::uint32_t root0 = dfind(static_cast<std::uint32_t>(cur.faces[0][0]));
            for (const auto& f : cur.faces) {
                if (dfind(static_cast<std::uint32_t>(f[0])) != root0) return res;
            }
        }

        const std::size_t prev_genus = topo.genus;
        const std::size_t prev_loops = topo.loops.size();
        topo = analyze_boundary_topology(cur);
        if (!topo.valid || topo.loops.empty()) return res;
        if (topo.genus >= prev_genus && topo.loops.size() >= prev_loops) return res;
    }

    if (topo.valid && topo.genus == 0 && !topo.loops.empty()) {
        res.ok = true;
        res.mesh = std::move(cur);
        res.normals = std::move(cur_n);
        res.topo = std::move(topo);
    }
    return res;
}

bool solve_convex_lens_tutte_with_holes(const Mesh& m,
                                        const std::vector<std::size_t>& ring,
                                        const std::vector<std::vector<std::size_t>>& hole_rings,
                                        std::vector<UV>& uv,
                                        std::vector<UV>* apex_uv_out = nullptr,
                                        const std::vector<Vec>* umbilicus = nullptr) {
    const std::size_t nv_real = m.vertices.size();
    const std::size_t n_holes = hole_rings.size();
    const std::size_t nv = nv_real + n_holes;
    const std::size_t b_cnt = ring.size();
    if (b_cnt < 3 || nv_real == 0) return false;
    for (const auto& hr : hole_rings) {
        if (hr.size() < 3) return false;
    }

    std::vector<std::vector<std::size_t>> adj(nv);
    for (const auto& f : m.faces) {
        for (int k = 0; k < 3; ++k) {
            adj[f[k]].push_back(f[(k + 1) % 3]);
            adj[f[(k + 1) % 3]].push_back(f[k]);
        }
    }
    for (std::size_t hi = 0; hi < n_holes; ++hi) {
        const std::size_t apex = nv_real + hi;
        for (std::size_t vi : hole_rings[hi]) {
            adj[apex].push_back(vi);
            adj[vi].push_back(apex);
        }
    }
    for (auto& a : adj) {
        std::sort(a.begin(), a.end());
        a.erase(std::unique(a.begin(), a.end()), a.end());
    }

    std::vector<std::uint8_t> fixed(nv, 0);
    std::vector<UV> full_uv(nv, {0.0, 0.0});
    bool placed_boundary = false;

    // For scroll turns/strips with a calibrated umbilicus axis, map the outer boundary onto a
    // strictly convex aspect-matched 4-arc barrel-rectangle in unwrapped cylindrical (arc, Z)
    // coordinates. This eliminates the exponential conformal underflow (exp(-pi*L/2)) of mapping
    // high-aspect strips (e.g. 15:1 or 30:1 full turns) onto a 1:1 circular lens.
    if (umbilicus && umbilicus->size() >= 2 && b_cnt >= 4) {
        std::vector<double> ang(b_cnt, 0.0), zc(b_cnt, 0.0), rad(b_cnt, 0.0);
        bool cyl_ok = true;
        for (std::size_t k = 0; k < b_cnt; ++k) {
            const Vec& p = m.vertices[ring[k]];
            const Vec ax = umbilicus_at(*umbilicus, p[2]);
            const double dx = p[0] - ax[0], dy = p[1] - ax[1];
            const double r = std::hypot(dx, dy);
            if (!(r > 1e-6 && std::isfinite(r) && std::isfinite(p[2]))) { cyl_ok = false; break; }
            rad[k] = r;
            zc[k] = p[2];
            const double raw_a = std::atan2(dy, dx);
            if (k == 0) {
                ang[0] = (raw_a < 0.0) ? (raw_a + 2.0 * kPi) : raw_a;
            } else {
                const Vec& pp = m.vertices[ring[k - 1]];
                const Vec axp = umbilicus_at(*umbilicus, pp[2]);
                const double raw_prev = std::atan2(pp[1] - axp[1], pp[0] - axp[0]);
                const double da = std::remainder(raw_a - raw_prev, 2.0 * kPi);
                ang[k] = ang[k - 1] + da;
            }
        }
        if (cyl_ok) {
            // Check closure of unwrapped azimuth loop.
            const Vec& p0 = m.vertices[ring[0]];
            const Vec& pl = m.vertices[ring[b_cnt - 1]];
            const Vec ax0 = umbilicus_at(*umbilicus, p0[2]);
            const Vec axl = umbilicus_at(*umbilicus, pl[2]);
            const double a0_raw = std::atan2(p0[1] - ax0[1], p0[0] - ax0[0]);
            const double al_raw = std::atan2(pl[1] - axl[1], pl[0] - axl[0]);
            const double close_err = std::abs(ang[b_cnt - 1] + std::remainder(a0_raw - al_raw, 2.0 * kPi) - ang[0]);
            const auto [th_min_it, th_max_it] = std::minmax_element(ang.begin(), ang.end());
            const auto [z_min_it, z_max_it] = std::minmax_element(zc.begin(), zc.end());
            const double th_min = *th_min_it, th_max = *th_max_it;
            const double z_min = *z_min_it, z_max = *z_max_it;
            const double d_th = th_max - th_min;
            const double d_z = z_max - z_min;
            if (close_err < 0.5 && d_th > 1e-4 && d_z > 1e-4) {
                std::vector<double> r_tmp = rad;
                const double med_r = median_inplace(r_tmp);
                const double w_cyl = med_r * d_th;
                double total_area_3d = 0.0;
                for (const auto& f : m.faces) {
                    total_area_3d += 0.5 * norm(cross(sub(m.vertices[f[1]], m.vertices[f[0]]),
                                                      sub(m.vertices[f[2]], m.vertices[f[0]])));
                }
                const double w_area = (d_z > 1e-6 && total_area_3d > 0.0 && std::isfinite(total_area_3d))
                                          ? (total_area_3d / d_z)
                                          : w_cyl;
                const double w_phys = std::clamp(w_area, 0.25 * w_cyl, 2.0 * w_cyl);
                const double h_phys = d_z;
                std::size_t c_bl = 0, c_br = 0, c_tr = 0, c_tl = 0;
                double best_bl = std::numeric_limits<double>::infinity();
                double best_br = -std::numeric_limits<double>::infinity();
                double best_tr = -std::numeric_limits<double>::infinity();
                double best_tl = std::numeric_limits<double>::infinity();
                std::vector<double> u_hat(b_cnt), v_hat(b_cnt);
                for (std::size_t k = 0; k < b_cnt; ++k) {
                    const double u = (ang[k] - th_min) / d_th;
                    const double v = (zc[k] - z_min) / d_z;
                    u_hat[k] = u;
                    v_hat[k] = v;
                    if (u + v < best_bl) { best_bl = u + v; c_bl = k; }
                    if (u - v > best_br) { best_br = u - v; c_br = k; }
                    if (u + v > best_tr) { best_tr = u + v; c_tr = k; }
                    if (u - v < best_tl) { best_tl = u - v; c_tl = k; }
                }
                const std::size_t d_br = (c_br + b_cnt - c_bl) % b_cnt;
                const std::size_t d_tr = (c_tr + b_cnt - c_bl) % b_cnt;
                const std::size_t d_tl = (c_tl + b_cnt - c_bl) % b_cnt;
                int dir = 0;
                if (0 < d_br && d_br < d_tr && d_tr < d_tl) dir = 1;
                else if (0 < d_tl && d_tl < d_tr && d_tr < d_br) dir = -1;
                if (dir != 0 && w_phys > 1e-6 && h_phys > 1e-6) {
                    // Build oriented boundary order starting at BL -> BR -> TR -> TL -> BL.
                    std::vector<std::size_t> ord(b_cnt);
                    for (std::size_t k = 0; k < b_cnt; ++k) {
                        ord[k] = (dir > 0) ? ((c_bl + k) % b_cnt)
                                           : ((c_bl + b_cnt - (k % b_cnt)) % b_cnt);
                    }
                    const std::size_t idx_br = (dir > 0) ? d_br : (b_cnt - d_br);
                    const std::size_t idx_tr = (dir > 0) ? d_tr : (b_cnt - d_tr);
                    const std::size_t idx_tl = (dir > 0) ? d_tl : (b_cnt - d_tl);
                    const std::array<std::size_t, 5> seg{0, idx_br, idx_tr, idx_tl, b_cnt};
                    const double h_box = 1.0;
                    const double w_box = std::clamp(w_phys / h_phys, 1.0 / 64.0, 64.0);
                    const double delta = 0.05 * std::min(w_box, h_box);

                    for (int side = 0; side < 4; ++side) {
                        const std::size_t s0 = seg[side];
                        const std::size_t s1 = seg[side + 1];
                        const std::size_t m_seg = s1 - s0;
                        std::vector<double> q(m_seg + 1, 0.0), cum(m_seg + 1, 0.0);
                        for (std::size_t j = 0; j <= m_seg; ++j) {
                            const std::size_t rk = ord[(s0 + j) % b_cnt];
                            double val = 0.0;
                            if (side == 0) val = u_hat[rk];
                            else if (side == 1) val = v_hat[rk];
                            else if (side == 2) val = 1.0 - u_hat[rk];
                            else val = 1.0 - v_hat[rk];
                            q[j] = std::clamp(val, 0.0, 1.0);
                            if (j > 0) {
                                const std::size_t va = ring[ord[(s0 + j - 1) % b_cnt]];
                                const std::size_t vb = ring[rk];
                                const double el = norm(sub(m.vertices[vb], m.vertices[va]));
                                cum[j] = cum[j - 1] + (el > 1e-12 ? el : 1.0);
                            }
                        }
                        q[0] = 0.0;
                        q[m_seg] = 1.0;
                        // Symmetric monotone projection locks top/bottom in theta-phase and left/right in Z-phase,
                        // while the 0.15 arc-length blend guarantees strictly increasing boundary positions.
                        std::vector<double> fmax(m_seg + 1, 0.0), bmin(m_seg + 1, 1.0);
                        for (std::size_t j = 1; j <= m_seg; ++j) fmax[j] = std::max(fmax[j - 1], q[j]);
                        for (std::size_t j = m_seg; j-- > 0;) bmin[j] = std::min(bmin[j + 1], q[j]);
                        const double tot_l = cum.back();
                        for (std::size_t j = 0; j < m_seg; ++j) {
                            const double mono = 0.5 * (fmax[j] + bmin[j]);
                            const double arcf = tot_l > 0.0
                                ? (cum[j] / tot_l)
                                : (static_cast<double>(j) / static_cast<double>(m_seg));
                            const double t = 0.85 * mono + 0.15 * arcf;
                            const double bow = 4.0 * delta * t * (1.0 - t);
                            const std::size_t vi = ring[ord[(s0 + j) % b_cnt]];
                            fixed[vi] = 1;
                            if (side == 0) full_uv[vi] = {w_box * t, -bow};
                            else if (side == 1) full_uv[vi] = {w_box + bow, h_box * t};
                            else if (side == 2) full_uv[vi] = {w_box * (1.0 - t), h_box + bow};
                            else full_uv[vi] = {-bow, h_box * (1.0 - t)};
                        }
                    }
                    placed_boundary = true;
                }
            }
        }
    }

    if (!placed_boundary) {
        auto bfs_furthest_bnd = [&](std::size_t src) {
            std::vector<int> dist(nv, -1);
            std::vector<std::size_t> q{src};
            dist[src] = 0;
            for (std::size_t qi = 0; qi < q.size(); ++qi) {
                for (std::size_t nb : adj[q[qi]]) {
                    if (dist[nb] < 0) {
                        dist[nb] = dist[q[qi]] + 1;
                        q.push_back(nb);
                    }
                }
            }
            std::size_t best_bi = 0;
            int best_d = -1;
            for (std::size_t bi = 0; bi < b_cnt; ++bi) {
                if (dist[ring[bi]] > best_d) {
                    best_d = dist[ring[bi]];
                    best_bi = bi;
                }
            }
            return best_bi;
        };

        std::size_t b0 = bfs_furthest_bnd(ring[0]);
        std::size_t b1 = bfs_furthest_bnd(ring[b0]);
        if (b0 == b1) b1 = (b0 + b_cnt / 2) % b_cnt;
        std::size_t n_bot = (b1 >= b0) ? (b1 - b0) : (b_cnt - b0 + b1);
        std::size_t n_top = b_cnt - n_bot;
        if (n_bot == 0 || n_top == 0) {
            b0 = 0;
            b1 = b_cnt / 2;
            n_bot = b1;
            n_top = b_cnt - b1;
        }

        // 3D arc-length parameterization along bottom and top convex-lens arcs (unit radius R=1.0 for max FP64 precision).
        std::vector<double> cum_bot(n_bot + 1, 0.0), cum_top(n_top + 1, 0.0);
        for (std::size_t k = 0; k < n_bot; ++k) {
            const std::size_t va = ring[(b0 + k) % b_cnt];
            const std::size_t vb = ring[(b0 + k + 1) % b_cnt];
            const double d = norm(sub(m.vertices[vb], m.vertices[va]));
            cum_bot[k + 1] = cum_bot[k] + (d > 1e-12 ? d : 1.0);
        }
        for (std::size_t k = 0; k < n_top; ++k) {
            const std::size_t va = ring[(b1 + k) % b_cnt];
            const std::size_t vb = ring[(b1 + k + 1) % b_cnt];
            const double d = norm(sub(m.vertices[vb], m.vertices[va]));
            cum_top[k + 1] = cum_top[k] + (d > 1e-12 ? d : 1.0);
        }
        const double len_bot = cum_bot.back();
        const double len_top = cum_top.back();

        const double alpha = kPi / 3.0;
        const double ca = std::cos(alpha);
        const double R = 1.0;
        for (std::size_t k = 0; k < n_bot; ++k) {
            const double t = len_bot > 0.0
                                 ? (cum_bot[k] / len_bot)
                                 : (static_cast<double>(k) / static_cast<double>(n_bot));
            const double ang = (2.0 * t - 1.0) * alpha;
            const std::size_t vi = ring[(b0 + k) % b_cnt];
            fixed[vi] = 1;
            full_uv[vi] = {R * std::sin(ang), -R * (std::cos(ang) - ca)};
        }
        for (std::size_t k = 0; k < n_top; ++k) {
            const double t = len_top > 0.0
                                 ? (cum_top[k] / len_top)
                                 : (static_cast<double>(k) / static_cast<double>(n_top));
            const double ang = (1.0 - 2.0 * t) * alpha;
            const std::size_t vi = ring[(b1 + k) % b_cnt];
            fixed[vi] = 1;
            full_uv[vi] = {R * std::sin(ang), R * (std::cos(ang) - ca)};
        }
    }

    std::vector<std::size_t> fid(nv, kAbsentSz);
    std::vector<std::size_t> fverts;
    fverts.reserve(nv);
    for (std::size_t i = 0; i < nv; ++i) {
        if (!fixed[i]) {
            fid[i] = fverts.size();
            fverts.push_back(i);
        }
    }
    const std::size_t nf_v = fverts.size();
    if (nf_v > 0) {
        std::vector<std::array<std::size_t, 2>> edges;
        edges.reserve(nf_v * 3);
        for (std::size_t fi = 0; fi < nf_v; ++fi) {
            const std::size_t i = fverts[fi];
            for (std::size_t j : adj[i]) {
                const std::size_t fj = fid[j];
                if (fj != kAbsentSz && fi < fj) edges.push_back({fi, fj});
            }
        }
        std::vector<double> r0(nf_v, 0.0), r1(nf_v, 0.0), s0(nf_v, 0.0), s1(nf_v, 0.0);
        for (std::size_t fi = 0; fi < nf_v; ++fi) {
            const std::size_t i = fverts[fi];
            for (std::size_t j : adj[i]) {
                if (fixed[j]) {
                    r0[fi] += full_uv[j][0];
                    r1[fi] += full_uv[j][1];
                }
            }
        }
        bool solved_direct = false;
        detail::SymbolicCholesky sym;
        if (try_analyze_direct(sym, nf_v, edges)) {
            detail::RealCholesky chol;
            chol.prepare(sym);
            for (std::size_t fi = 0; fi < nf_v; ++fi) {
                const std::size_t i = fverts[fi];
                chol.add_diagonal(fi, static_cast<double>(adj[i].size()));
                for (std::size_t j : adj[i]) {
                    const std::size_t fj = fid[j];
                    if (fj != kAbsentSz && fi < fj) chol.scatter_symmetric(fi, fj, -1.0);
                }
            }
            if (chol.factor()) {
                chol.solve2_into(r0, r1, s0, s1);
                for (std::size_t fi = 0; fi < nf_v; ++fi) full_uv[fverts[fi]] = {s0[fi], s1[fi]};
                for (int ref = 0; ref < 3; ++ref) {
                    for (std::size_t fi = 0; fi < nf_v; ++fi) {
                        const std::size_t i = fverts[fi];
                        const long double deg = static_cast<long double>(adj[i].size());
                        long double ru = -deg * static_cast<long double>(full_uv[i][0]);
                        long double rv = -deg * static_cast<long double>(full_uv[i][1]);
                        for (std::size_t j : adj[i]) {
                            ru += static_cast<long double>(full_uv[j][0]);
                            rv += static_cast<long double>(full_uv[j][1]);
                        }
                        r0[fi] = static_cast<double>(ru);
                        r1[fi] = static_cast<double>(rv);
                    }
                    chol.solve2_into(r0, r1, s0, s1);
                    for (std::size_t fi = 0; fi < nf_v; ++fi) {
                        full_uv[fverts[fi]][0] += s0[fi];
                        full_uv[fverts[fi]][1] += s1[fi];
                    }
                }
                solved_direct = true;
            }
        }
        if (!solved_direct) {
            detail::SurfaceAggHierarchy hier;
            hier.build(nf_v, edges);
            detail::ScalarSurfaceAmg amg;
            amg.prepare(hier);
            std::vector<double> l0_vals(hier.l0_nnz(), 0.0);
            for (std::size_t fi = 0; fi < nf_v; ++fi) {
                l0_vals[hier.levels[0].diag_slot[fi]] = static_cast<double>(adj[fverts[fi]].size());
            }
            for (const auto& e : edges) {
                const std::size_t sa = hier.l0_slot(e[0], e[1]);
                const std::size_t sb = hier.l0_slot(e[1], e[0]);
                if (sa != kAbsentSz) l0_vals[sa] -= 1.0;
                if (sb != kAbsentSz) l0_vals[sb] -= 1.0;
            }
            amg.update_values(l0_vals);
            (void)amg.solve(r0, s0, 1e-12, 1000);
            (void)amg.solve(r1, s1, 1e-12, 1000);
            for (std::size_t fi = 0; fi < nf_v; ++fi) full_uv[fverts[fi]] = {s0[fi], s1[fi]};
            for (int sw = 0; sw < 20; ++sw) {
                for (std::size_t fi = 0; fi < nf_v; ++fi) {
                    const std::size_t i = fverts[fi];
                    const auto& nbs = adj[i];
                    if (nbs.empty()) continue;
                    long double su = 0.0L, sv = 0.0L;
                    for (std::size_t j : nbs) {
                        su += static_cast<long double>(full_uv[j][0]);
                        sv += static_cast<long double>(full_uv[j][1]);
                    }
                    const long double inv = 1.0L / static_cast<long double>(nbs.size());
                    full_uv[i] = {static_cast<double>(su * inv), static_cast<double>(sv * inv)};
                }
            }
        }

        // Local extended-precision (long double) Gauss-Seidel Tutte polishing around any
        // numerically collapsed/inverted faces caused by global solver rounding error.
        auto count_bad_faces = [&](std::vector<std::size_t>& bad_verts) -> std::size_t {
            bad_verts.clear();
            std::size_t pos_c = 0, neg_c = 0;
            for (const auto& f : m.faces) {
                const double e1x = full_uv[f[1]][0] - full_uv[f[0]][0];
                const double e1y = full_uv[f[1]][1] - full_uv[f[0]][1];
                const double e2x = full_uv[f[2]][0] - full_uv[f[0]][0];
                const double e2y = full_uv[f[2]][1] - full_uv[f[0]][1];
                const double det = e1x * e2y - e1y * e2x;
                if (det > 0.0) ++pos_c;
                else if (det < 0.0) ++neg_c;
            }
            const double sign = (neg_c > pos_c) ? -1.0 : 1.0;
            std::size_t bad = 0;
            for (const auto& f : m.faces) {
                const double e1x = full_uv[f[1]][0] - full_uv[f[0]][0];
                const double e1y = full_uv[f[1]][1] - full_uv[f[0]][1];
                const double e2x = full_uv[f[2]][0] - full_uv[f[0]][0];
                const double e2y = full_uv[f[2]][1] - full_uv[f[0]][1];
                const double det = sign * (e1x * e2y - e1y * e2x);
                if (!(det > 0.0)) {
                    ++bad;
                    bad_verts.push_back(f[0]);
                    bad_verts.push_back(f[1]);
                    bad_verts.push_back(f[2]);
                }
            }
            return bad;
        };
        std::vector<std::size_t> bad_verts;
        if (count_bad_faces(bad_verts) > 0 && bad_verts.size() < nv * 3) {
            std::vector<std::uint8_t> in_zone(nv, 0);
            std::vector<std::size_t> zone;
            for (std::size_t v : bad_verts) {
                if (!in_zone[v]) { in_zone[v] = 1; zone.push_back(v); }
            }
            for (int ring_it = 0; ring_it < 12; ++ring_it) {
                const std::size_t cur_sz = zone.size();
                for (std::size_t zi = 0; zi < cur_sz; ++zi) {
                    for (std::size_t nb : adj[zone[zi]]) {
                        if (!in_zone[nb]) { in_zone[nb] = 1; zone.push_back(nb); }
                    }
                }
            }
            std::vector<std::size_t> free_zone;
            free_zone.reserve(zone.size());
            for (std::size_t v : zone) {
                if (!fixed[v]) free_zone.push_back(v);
            }
            if (!free_zone.empty()) {
                std::vector<long double> ldu(nv), ldv(nv);
                for (std::size_t i = 0; i < nv; ++i) {
                    ldu[i] = static_cast<long double>(full_uv[i][0]);
                    ldv[i] = static_cast<long double>(full_uv[i][1]);
                }
                for (int sw = 0; sw < 300; ++sw) {
                    for (std::size_t i : free_zone) {
                        const auto& nbs = adj[i];
                        if (nbs.empty()) continue;
                        long double su = 0.0L, sv = 0.0L;
                        for (std::size_t j : nbs) {
                            su += ldu[j];
                            sv += ldv[j];
                        }
                        const long double inv = 1.0L / static_cast<long double>(nbs.size());
                        ldu[i] = su * inv;
                        ldv[i] = sv * inv;
                    }
                    if ((sw + 1) % 30 == 0) {
                        for (std::size_t i : free_zone) {
                            full_uv[i] = {static_cast<double>(ldu[i]), static_cast<double>(ldv[i])};
                        }
                        if (count_bad_faces(bad_verts) == 0) break;
                    }
                }
                for (std::size_t i : free_zone) {
                    full_uv[i] = {static_cast<double>(ldu[i]), static_cast<double>(ldv[i])};
                }
            }
        }
    }
    uv.assign(full_uv.begin(), full_uv.begin() + static_cast<std::ptrdiff_t>(nv_real));
    if (apex_uv_out) {
        apex_uv_out->assign(full_uv.begin() + static_cast<std::ptrdiff_t>(nv_real), full_uv.end());
    }
    for (const auto& p : uv) {
        if (!std::isfinite(p[0]) || !std::isfinite(p[1])) return false;
    }
    return true;
}

bool solve_convex_lens_tutte(const Disk& d, std::vector<UV>& uv,
                             const std::vector<Vec>* umbilicus = nullptr) {
    return solve_convex_lens_tutte_with_holes(d.mesh, d.boundary, {}, uv, nullptr, umbilicus);
}

double find_local_pitch(const Array& field, const Geometry& field_geo, double sheet_step,
                        const Vec& p, double min_pitch_um, double max_pitch_um) noexcept {
    double val = 0.0;
    Vec g{};
    if (!sample_field_grad(field, field_geo, p, val, g)) return 0.5 * (min_pitch_um + max_pitch_um);
    const double gn = norm(g);
    if (!(gn > 1e-12 && std::isfinite(gn))) return max_pitch_um;
    return std::clamp(sheet_step / gn, min_pitch_um, max_pitch_um);
}

double field_delta_sheets(const Array& field, const Geometry& field_geo, double sheet_step,
                          double w0, double theta0,
                          const Vec& p1, const std::optional<TurnOptions>& turn) noexcept {
    double w1 = 0.0;
    if (!sample_field_only(field, field_geo, p1, w1)) {
        return std::numeric_limits<double>::infinity();
    }
    double delta = (w1 - w0) / sheet_step;
    if (turn) {
        const double theta1 = turn_angle_raw(p1, turn->umbilicus);
        const double dtheta = std::remainder(theta1 - theta0, kTau);
        delta -= static_cast<double>(turn->h) * (dtheta / kTau);
    }
    return delta;
}

double target_sheet_deviation(const Array& field, const Geometry& field_geo, double sheet_step,
                              const Vec& p, double target_base,
                              const std::optional<TurnOptions>& turn) noexcept {
    double w1 = 0.0;
    if (!sample_field_only(field, field_geo, p, w1)) {
        return std::numeric_limits<double>::infinity();
    }
    if (!turn) return (w1 - target_base) / sheet_step;
    const double th = turn_angle_raw(p, turn->umbilicus);
    return (w1 / sheet_step) - static_cast<double>(turn->h) * (th / kTau) - target_base;
}

bool shift_within_bounds(const Array& field, const Geometry& field_geo, double sheet_step,
                         double w0, double theta0, const Vec& p1, double max_shift_sheets,
                         const std::optional<TurnOptions>& turn,
                         const std::optional<double>& target_base,
                         double target_bound) noexcept {
    const double d = field_delta_sheets(field, field_geo, sheet_step, w0, theta0, p1, turn);
    if (!std::isfinite(d) || std::abs(d) > max_shift_sheets) return false;
    if (target_base) {
        const double dt = target_sheet_deviation(field, field_geo, sheet_step, p1, *target_base, turn);
        if (!std::isfinite(dt) || std::abs(dt) > target_bound) return false;
    }
    return true;
}

double clamp_shift_continuous(const Array& field, const Geometry& field_geo, double sheet_step,
                              const Vec& p0, const Vec& n, double w0, double theta0,
                              double s, double max_shift_sheets,
                              const std::optional<TurnOptions>& turn,
                              const std::optional<double>& target_base,
                              double target_bound, bool& was_clamped) noexcept {
    if (!std::isfinite(s) || s == 0.0) {
        was_clamped = !std::isfinite(s);
        return 0.0;
    }
    if (shift_within_bounds(field, field_geo, sheet_step, w0, theta0,
                            add(p0, scale(n, s)), max_shift_sheets, turn, target_base, target_bound)) {
        was_clamped = false;
        return s;
    }
    was_clamped = true;
    double lo_t = 0.0;
    double hi_t = 1.0;
    for (int it = 0; it < 10; ++it) {
        const double mid_t = 0.5 * (lo_t + hi_t);
        if (shift_within_bounds(field, field_geo, sheet_step, w0, theta0,
                                add(p0, scale(n, mid_t * s)), max_shift_sheets, turn, target_base, target_bound)) {
            lo_t = mid_t;
        } else {
            hi_t = mid_t;
        }
    }
    return lo_t * s;
}

// Cache-friendly parallel separable 3D Gaussian blur (x innermost in Y and Z passes).
Array gaussian_blur_3d(const Array& src, double sigma) {
    if (!(sigma > 0.0)) return src;
    const std::size_t nz = src.shape[0];
    const std::size_t ny = src.shape[1];
    const std::size_t nx = src.shape[2];
    const std::size_t slab = ny * nx;
    const int rad = std::max(1, static_cast<int>(std::ceil(3.0 * sigma)));
    std::vector<double> k(static_cast<std::size_t>(2 * rad + 1));
    double ksum = 0.0;
    for (int d = -rad; d <= rad; ++d) {
        const double v = std::exp(-0.5 * (static_cast<double>(d) * static_cast<double>(d)) / (sigma * sigma));
        k[static_cast<std::size_t>(d + rad)] = v;
        ksum += v;
    }
    for (double& v : k) v /= ksum;

    Array a = src;
    std::vector<double> tmp(a.data.size());

    // X pass (row-local).
    detail::parallel_chunks(nz, 1, [&](std::size_t, std::size_t, std::size_t zb, std::size_t ze) {
        for (std::size_t z = zb; z < ze; ++z) {
            for (std::size_t y = 0; y < ny; ++y) {
                const double* in_row = a.data.data() + z * slab + y * nx;
                double* out_row = tmp.data() + z * slab + y * nx;
                for (std::size_t x = 0; x < nx; ++x) {
                    double acc = 0.0;
                    double wsum = 0.0;
                    for (int d = -rad; d <= rad; ++d) {
                        const long xx = std::clamp<long>(static_cast<long>(x) + d, 0L, static_cast<long>(nx) - 1L);
                        const double v = in_row[static_cast<std::size_t>(xx)];
                        if (std::isfinite(v)) {
                            const double kd = k[static_cast<std::size_t>(d + rad)];
                            acc += kd * v;
                            wsum += kd;
                        }
                    }
                    out_row[x] = wsum > 0.0 ? acc / wsum : in_row[x];
                }
            }
        }
    });
    a.data.swap(tmp);

    // Y pass (x innermost for unit-stride L1 streaming).
    detail::parallel_chunks(nz, 1, [&](std::size_t, std::size_t, std::size_t zb, std::size_t ze) {
        std::vector<double> acc(nx), wsum(nx);
        for (std::size_t z = zb; z < ze; ++z) {
            const std::size_t zbase = z * slab;
            for (std::size_t y = 0; y < ny; ++y) {
                std::fill(acc.begin(), acc.end(), 0.0);
                std::fill(wsum.begin(), wsum.end(), 0.0);
                for (int d = -rad; d <= rad; ++d) {
                    const long yy = std::clamp<long>(static_cast<long>(y) + d, 0L, static_cast<long>(ny) - 1L);
                    const double kd = k[static_cast<std::size_t>(d + rad)];
                    const double* in_row = a.data.data() + zbase + static_cast<std::size_t>(yy) * nx;
                    for (std::size_t x = 0; x < nx; ++x) {
                        const double v = in_row[x];
                        if (std::isfinite(v)) {
                            acc[x] += kd * v;
                            wsum[x] += kd;
                        }
                    }
                }
                const double* orig_row = a.data.data() + zbase + y * nx;
                double* out_row = tmp.data() + zbase + y * nx;
                for (std::size_t x = 0; x < nx; ++x) {
                    out_row[x] = wsum[x] > 0.0 ? acc[x] / wsum[x] : orig_row[x];
                }
            }
        }
    });
    a.data.swap(tmp);

    // Z pass (x innermost for unit-stride L1 streaming).
    detail::parallel_chunks(ny, 8, [&](std::size_t, std::size_t, std::size_t yb, std::size_t ye) {
        std::vector<double> acc(nx), wsum(nx);
        for (std::size_t y = yb; y < ye; ++y) {
            const std::size_t yoff = y * nx;
            for (std::size_t z = 0; z < nz; ++z) {
                std::fill(acc.begin(), acc.end(), 0.0);
                std::fill(wsum.begin(), wsum.end(), 0.0);
                for (int d = -rad; d <= rad; ++d) {
                    const long zz = std::clamp<long>(static_cast<long>(z) + d, 0L, static_cast<long>(nz) - 1L);
                    const double kd = k[static_cast<std::size_t>(d + rad)];
                    const double* in_row = a.data.data() + static_cast<std::size_t>(zz) * slab + yoff;
                    for (std::size_t x = 0; x < nx; ++x) {
                        const double v = in_row[x];
                        if (std::isfinite(v)) {
                            acc[x] += kd * v;
                            wsum[x] += kd;
                        }
                    }
                }
                const double* orig_row = a.data.data() + z * slab + yoff;
                double* out_row = tmp.data() + z * slab + yoff;
                for (std::size_t x = 0; x < nx; ++x) {
                    out_row[x] = wsum[x] > 0.0 ? acc[x] / wsum[x] : orig_row[x];
                }
            }
        }
    });
    a.data.swap(tmp);
    // Preserve non-finite voxels from src so NaN holes/borders are not smeared into finite regions.
    detail::parallel_chunks(src.data.size(), 65536, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
        for (std::size_t i = beg; i < end; ++i) {
            if (!std::isfinite(src.data[i])) a.data[i] = src.data[i];
        }
    });
    return a;
}

struct PeakEstimate {
    bool valid = false;
    bool measured = false;
    double shift_um = 0.0;
    double gain = 0.0;
    bool clamped = false;
};

// Bounded 1D normal scan along n within the contiguous |delta_sheets| <= max_shift_sheets interval.
void find_contiguous_bounds(const Array& field, const Geometry& field_geo, double sheet_step,
                            const Vec& p0, const Vec& n, double s_max, double ds,
                            double max_shift_sheets, const std::optional<TurnOptions>& turn,
                            const std::optional<double>& target_base,
                            double& s_lo, double& s_hi) noexcept {
    s_lo = 0.0;
    s_hi = 0.0;
    double w0 = 0.0;
    if (!sample_field_only(field, field_geo, p0, w0)) return;
    const double theta0 = turn ? turn_angle_raw(p0, turn->umbilicus) : 0.0;
    const double d0_target = target_base
                                 ? target_sheet_deviation(field, field_geo, sheet_step, p0, *target_base, turn)
                                 : 0.0;
    const double target_bound = std::isfinite(d0_target)
                                    ? std::max(max_shift_sheets, std::abs(d0_target))
                                    : max_shift_sheets;
    const int n_steps = std::max(1, static_cast<int>(std::floor(s_max / ds)));
    for (int k = 1; k <= n_steps; ++k) {
        const double s = std::min(s_max, static_cast<double>(k) * ds);
        if (!shift_within_bounds(field, field_geo, sheet_step, w0, theta0,
                                 add(p0, scale(n, s)), max_shift_sheets, turn, target_base, target_bound)) {
            break;
        }
        s_hi = s;
    }
    for (int k = 1; k <= n_steps; ++k) {
        const double s = -std::min(s_max, static_cast<double>(k) * ds);
        if (!shift_within_bounds(field, field_geo, sheet_step, w0, theta0,
                                 add(p0, scale(n, s)), max_shift_sheets, turn, target_base, target_bound)) {
            break;
        }
        s_lo = s;
    }
}

struct GaussianKernelLut {
    double ds = 0.0;
    double inv_2sig2 = 0.0;
    std::size_t r_cut = 0;
    std::vector<double> g;      // g[k] = exp(-(k * ds)^2 * inv_2sig2)
    std::vector<double> p1;     // prefix sum: p1[k+1] = sum_{d=0..k} g[d]
    std::vector<double> p2;     // prefix sum: p2[k+1] = sum_{d=0..k} g[d]^2

    void build(double step_um, double sigma_um, std::size_t max_len = 256) {
        ds = step_um;
        inv_2sig2 = 0.5 / std::max(sigma_um * sigma_um, 1e-6);
        g.resize(max_len);
        p1.resize(max_len + 1, 0.0);
        p2.resize(max_len + 1, 0.0);
        r_cut = 0;
        for (std::size_t k = 0; k < max_len; ++k) {
            const double d = static_cast<double>(k) * ds;
            const double v = std::exp(-d * d * inv_2sig2);
            g[k] = v;
            if (v > 1e-12) r_cut = k;
            p1[k + 1] = p1[k] + v;
            p2[k + 1] = p2[k] + v * v;
        }
    }
};

struct ProfileScratch {
    std::vector<double> s_vals;
    std::vector<double> ct_raw;
    std::vector<double> pr_raw;
    std::vector<std::uint8_t> ct_ok;
    std::vector<std::uint8_t> pr_ok;
    std::vector<double> rc;
    std::vector<double> ct_sm;
    std::vector<double> pr_sm;
    std::vector<double> tmpl;
    std::vector<double> score;
};

PeakEstimate scan_normal_profile_fast(const Vec& p0, const Vec& n,
                                      double s_lo, double s_hi, double ds,
                                      const BrickSampler& ct, BrickSampler::ReaderState& ct_state,
                                      const BrickSampler& prob, BrickSampler::ReaderState& prob_state,
                                      const SheetLockOptions& opt,
                                      const GaussianKernelLut& lut,
                                      ProfileScratch& sc) {
    PeakEstimate est;
    if (s_hi - s_lo < ds * 0.5 || (!ct.valid() && !prob.valid())) return est;
    const int k_lo = static_cast<int>(std::ceil(s_lo / ds - 1e-9));
    const int k_hi = static_cast<int>(std::floor(s_hi / ds + 1e-9));
    const int m = k_hi - k_lo + 1;
    if (m < 3) return est;
    const auto um = static_cast<std::size_t>(m);

    if (sc.s_vals.size() < um) {
        sc.s_vals.resize(um);
        sc.ct_raw.resize(um);
        sc.pr_raw.resize(um);
        sc.ct_ok.resize(um);
        sc.pr_ok.resize(um);
        sc.rc.resize(um);
        sc.ct_sm.resize(um);
        sc.pr_sm.resize(um);
        sc.tmpl.resize(um);
        sc.score.resize(um);
    }

    double* s_vals = sc.s_vals.data();
    double* ct_raw = sc.ct_raw.data();
    double* pr_raw = sc.pr_raw.data();
    std::uint8_t* ct_ok = sc.ct_ok.data();
    std::uint8_t* pr_ok = sc.pr_ok.data();
    std::size_t n_ct = 0, n_pr = 0;
    const bool do_ct = ct.valid() && opt.ct_weight > 0.0;
    const bool do_pr = prob.valid() && opt.prob_weight > 0.0;
    bool uniform_grid = (um <= lut.g.size());
    for (int i = 0; i < m; ++i) {
        const auto ui = static_cast<std::size_t>(i);
        const double s_raw = static_cast<double>(k_lo + i) * ds;
        const double s = std::clamp(s_raw, s_lo, s_hi);
        if (std::abs(s - s_raw) > 1e-7 * ds) uniform_grid = false;
        s_vals[ui] = s;
        const Vec q{p0[0] + n[0] * s, p0[1] + n[1] * s, p0[2] + n[2] * s};
        ct_ok[ui] = 0;
        pr_ok[ui] = 0;
        if (do_ct) {
            double v = 0.0;
            if (ct.sample(q, ct_state, v)) {
                ct_raw[ui] = v;
                ct_ok[ui] = 1;
                ++n_ct;
            }
        }
        if (do_pr) {
            double v = 0.0;
            if (prob.sample(q, prob_state, v)) {
                pr_raw[ui] = v;
                pr_ok[ui] = 1;
                ++n_pr;
            }
        }
    }
    const bool use_ct = n_ct >= 3;
    const bool use_pr = n_pr >= 3;
    if (!use_ct && !use_pr) return est;
    est.measured = true;

    const double inv_2sig2 = lut.inv_2sig2;
    const double* g_lut = lut.g.data();
    const double* p1_lut = lut.p1.data();
    const double* p2_lut = lut.p2.data();
    double* rc_buf = sc.rc.data();
    double* tmpl_buf = sc.tmpl.data();

    auto gaussian_ncc = [&](const double* raw, const std::uint8_t* ok, std::size_t valid_cnt,
                            double min_range, double* ncc, bool& out_valid) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        for (std::size_t i = 0; i < um; ++i) ncc[i] = nan;
        out_valid = false;
        double sum_r = 0.0;
        double r_min = std::numeric_limits<double>::infinity();
        double r_max = -std::numeric_limits<double>::infinity();
        for (std::size_t uj = 0; uj < um; ++uj) {
            if (!ok[uj]) continue;
            const double v = raw[uj];
            sum_r += v;
            if (v < r_min) r_min = v;
            if (v > r_max) r_max = v;
        }
        if (valid_cnt < 3 || !(r_max - r_min > min_range)) return;
        const double inv_cnt = 1.0 / static_cast<double>(valid_cnt);
        const double mean_r = sum_r * inv_cnt;
        double rr = 0.0;
        for (std::size_t uj = 0; uj < um; ++uj) {
            if (!ok[uj]) { rc_buf[uj] = 0.0; continue; }
            const double rc = raw[uj] - mean_r;
            rc_buf[uj] = rc;
            rr += rc * rc;
        }
        if (!(rr > 1e-24)) return;
        const double inv_norm_r = 1.0 / std::sqrt(rr);

        if (uniform_grid && valid_cnt == um) {
            // Fast O(1) variance via prefix sums + truncated LUT convolution (zero std::exp calls!).
            const std::size_t rc = lut.r_cut;
            for (std::size_t ui = 0; ui < um; ++ui) {
                const std::size_t left = ui;
                const std::size_t right = um - 1 - ui;
                const double sum_t = p1_lut[left + 1] + p1_lut[right + 1] - g_lut[0];
                const double sum_t2 = p2_lut[left + 1] + p2_lut[right + 1] - g_lut[0] * g_lut[0];
                const double tt = sum_t2 - (sum_t * sum_t) * inv_cnt;
                if (tt > 1e-24) {
                    double rt = rc_buf[ui] * g_lut[0];
                    const std::size_t dl = std::min(left, rc);
                    const std::size_t dr = std::min(right, rc);
                    for (std::size_t d = 1; d <= dl; ++d) rt += rc_buf[ui - d] * g_lut[d];
                    for (std::size_t d = 1; d <= dr; ++d) rt += rc_buf[ui + d] * g_lut[d];
                    ncc[ui] = (rt * inv_norm_r) / std::sqrt(tt);
                    out_valid = true;
                }
            }
            return;
        }

        for (std::size_t ui = 0; ui < um; ++ui) {
            if (!ok[ui]) continue;
            double sum_t = 0.0;
            if (uniform_grid) {
                for (std::size_t uj = 0; uj < um; ++uj) {
                    if (!ok[uj]) continue;
                    const std::size_t d = (uj >= ui) ? (uj - ui) : (ui - uj);
                    const double t = g_lut[d];
                    tmpl_buf[uj] = t;
                    sum_t += t;
                }
            } else {
                for (std::size_t uj = 0; uj < um; ++uj) {
                    if (!ok[uj]) continue;
                    const double d = s_vals[uj] - s_vals[ui];
                    const double t = std::exp(-d * d * inv_2sig2);
                    tmpl_buf[uj] = t;
                    sum_t += t;
                }
            }
            const double mean_t = sum_t * inv_cnt;
            double rt = 0.0, tt = 0.0;
            for (std::size_t uj = 0; uj < um; ++uj) {
                if (!ok[uj]) continue;
                const double tc = tmpl_buf[uj] - mean_t;
                rt += rc_buf[uj] * tc;
                tt += tc * tc;
            }
            if (tt > 1e-24) {
                ncc[ui] = (rt * inv_norm_r) / std::sqrt(tt);
                out_valid = true;
            }
        }
    };

    double ct_abs_max = 0.0;
    if (use_ct) {
        for (std::size_t uj = 0; uj < um; ++uj) {
            if (ct_ok[uj]) ct_abs_max = std::max(ct_abs_max, std::abs(ct_raw[uj]));
        }
    }
    bool ct_has_contrast = false;
    bool pr_has_contrast = false;
    if (use_ct) gaussian_ncc(ct_raw, ct_ok, n_ct, 1e-6 * (ct_abs_max + 1.0), sc.ct_sm.data(), ct_has_contrast);
    if (use_pr) gaussian_ncc(pr_raw, pr_ok, n_pr, 1e-6, sc.pr_sm.data(), pr_has_contrast);
    if (!ct_has_contrast && !pr_has_contrast) return est;

    double* score = sc.score.data();
    const double* ct_sm = sc.ct_sm.data();
    const double* pr_sm = sc.pr_sm.data();
    int best = -1;
    double best_val = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < m; ++i) {
        const auto ui = static_cast<std::size_t>(i);
        score[ui] = -std::numeric_limits<double>::infinity();
        double s_acc = 0.0, ws = 0.0;
        if (ct_has_contrast && std::isfinite(ct_sm[ui])) {
            s_acc += opt.ct_weight * ct_sm[ui];
            ws += opt.ct_weight;
        }
        if (pr_has_contrast && std::isfinite(pr_sm[ui])) {
            s_acc += opt.prob_weight * pr_sm[ui];
            ws += opt.prob_weight;
        }
        if (ws > 0.0) {
            score[ui] = s_acc / ws;
            if (score[ui] > best_val + 1e-12 ||
                (std::abs(score[ui] - best_val) <= 1e-12 &&
                 std::abs(s_vals[ui]) < std::abs(s_vals[static_cast<std::size_t>(std::max(best, 0))]))) {
                best_val = score[ui];
                best = i;
            }
        }
    }
    if (best < 0 || !(best_val > 0.0)) return est;

    double s_peak = s_vals[static_cast<std::size_t>(best)];
    if (best > 0 && best + 1 < m) {
        const double ym = score[static_cast<std::size_t>(best - 1)];
        const double y0 = score[static_cast<std::size_t>(best)];
        const double yp = score[static_cast<std::size_t>(best + 1)];
        if (std::isfinite(ym) && std::isfinite(y0) && std::isfinite(yp)) {
            const double denom = ym - 2.0 * y0 + yp;
            if (denom < -1e-12) {
                const double delta = std::clamp(0.5 * (ym - yp) / denom, -0.5, 0.5);
                s_peak = std::clamp(s_peak + delta * ds, s_lo, s_hi);
            }
        }
    }

    est.valid = true;
    est.shift_um = s_peak;
    est.clamped = (best == 0 || best == m - 1);
    if (ct.valid()) {
        double c0 = 0.0, c1 = 0.0;
        if (ct.sample(p0, ct_state, c0) && ct.sample(add(p0, scale(n, s_peak)), ct_state, c1)) {
            est.gain = c1 - c0;
        }
    }
    return est;
}

}  // namespace

namespace {
struct FibreSelection {
    double z_min = -std::numeric_limits<double>::infinity();
    double z_max = std::numeric_limits<double>::infinity();
    double x_min = -std::numeric_limits<double>::infinity();
    double x_max = std::numeric_limits<double>::infinity();
    double y_min = -std::numeric_limits<double>::infinity();
    double y_max = std::numeric_limits<double>::infinity();
    std::size_t eligible = 0;
    std::array<std::size_t, 2> family_eligible{0, 0};
    std::array<Pcg64, 2> rng{Pcg64{0}, Pcg64{1}};
};

std::vector<FibrePolyline> read_curves(const Path& path, const Geometry& ct_geometry,
                                       const std::string& family, std::size_t max_fibres,
                                       FibreSelection* selection) {
    validate_geometry(ct_geometry, "ct_geometry");
    require_arg(family == "V" || family == "H" || family == "HV",
                "family must be V, H or HV");
    const bool keep_v = (family == "V" || family == "HV");
    const bool keep_h = (family == "H" || family == "HV");

    std::ifstream in(path, std::ios::binary);
    require(bool(in), "cannot open SPZFIBR1 file: " + path.string());
    char magic[8]{};
    require(bool(in.read(magic, 8)) && std::memcmp(magic, "SPZFIBR1", 8) == 0,
            "invalid SPZFIBR1 header magic");

    std::vector<FibrePolyline> out;
    std::array<std::vector<FibrePolyline>, 2> strata;
    const std::size_t per_family_cap = (keep_v && keep_h) ? std::max<std::size_t>(1, max_fibres / 2) : max_fibres;
    std::vector<float> buf;
    while (selection || out.size() < max_fibres) {
        std::uint8_t fam = 0;
        if (!in.read(reinterpret_cast<char*>(&fam), 1)) {
            require(in.eof() && !in.bad(), "failed to read fibre stream");
            break;
        }
        require_arg(fam == 0 || fam == 1, "invalid SPZFIBR1 fibre family byte");
        std::uint32_t n = 0;
        require(bool(in.read(reinterpret_cast<char*>(&n), 4)), "truncated SPZFIBR1 record count");
        require_arg(n >= 2 && n <= 16'000'000, "invalid SPZFIBR1 polyline length");
        buf.resize(static_cast<std::size_t>(n) * 3);
        require(bool(in.read(reinterpret_cast<char*>(buf.data()),
                             static_cast<std::streamsize>(buf.size() * sizeof(float)))),
                "truncated SPZFIBR1 polyline coordinates");
        if ((fam == 0 && !keep_v) || (fam == 1 && !keep_h)) continue;
        FibrePolyline line;
        line.family = fam;
        line.points_um.resize(n);
        double lx = std::numeric_limits<double>::infinity(), hx = -lx;
        double ly = lx, hy = -lx, lz = lx, hz = -lx;
        for (std::size_t i = 0; i < n; ++i) {
            const double vx = static_cast<double>(buf[i * 3 + 0]);
            const double vy = static_cast<double>(buf[i * 3 + 1]);
            const double vz = static_cast<double>(buf[i * 3 + 2]);
            require(std::isfinite(vx) && std::isfinite(vy) && std::isfinite(vz),
                    "nonfinite coordinate in SPZFIBR1");
            const Vec pt{
                ct_geometry.origin[0] + vx * ct_geometry.spacing[0],
                ct_geometry.origin[1] + vy * ct_geometry.spacing[1],
                ct_geometry.origin[2] + vz * ct_geometry.spacing[2],
            };
            lx = std::min(lx, pt[0]); hx = std::max(hx, pt[0]);
            ly = std::min(ly, pt[1]); hy = std::max(hy, pt[1]);
            lz = std::min(lz, pt[2]); hz = std::max(hz, pt[2]);
            line.points_um[i] = pt;
        }
        if (selection) {
            // Filter by 3D crop bbox and stratify reservoir by H/V family so a
            // minority family is never starved out of the retained sample.
            if (hz < selection->z_min || lz > selection->z_max ||
                hx < selection->x_min || lx > selection->x_max ||
                hy < selection->y_min || ly > selection->y_max) continue;
            ++selection->eligible;
            const std::size_t fidx = (fam == 0) ? 0 : 1;
            const std::size_t seen_f = ++selection->family_eligible[fidx];
            auto& bucket = strata[fidx];
            if (bucket.size() < per_family_cap) {
                bucket.push_back(std::move(line));
            } else {
                const auto i = selection->rng[fidx].below(seen_f);
                if (i < per_family_cap) bucket[i] = std::move(line);
            }
            continue;
        }
        out.push_back(std::move(line));
    }
    if (selection) {
        out.reserve(strata[0].size() + strata[1].size());
        for (auto& b : strata) {
            for (auto& line : b) out.push_back(std::move(line));
        }
    }
    return out;
}
} // namespace

std::vector<FibrePolyline> read_spzfibr1(const Path& path, const Geometry& ct_geometry,
                                         const std::string& family, std::size_t max_fibres) {
    return read_curves(path,ct_geometry,family,max_fibres,nullptr);
}

ExtractedSurface extract_surface_nets(const Array& field, const Array& mask,
                                      const Geometry& geometry, double level,
                                      const SurfaceNetsOptions& opt) {
    validate_field_array(field, mask, geometry);
    require_arg(std::isfinite(level), "level must be finite");
    require_arg(opt.core_radius_cells >= 0.0 && std::isfinite(opt.core_radius_cells),
                "core_radius_cells must be nonnegative and finite");
    require_arg(opt.guide_smooth_sigma >= 0.0 && opt.guide_smooth_sigma <= 16.0 &&
                    std::isfinite(opt.guide_smooth_sigma),
                "guide_smooth_sigma must be in [0, 16]");
    require_arg(opt.min_component_fraction >= 0.0 && opt.min_component_fraction <= 1.0 &&
                    std::isfinite(opt.min_component_fraction),
                "min_component_fraction must be in [0, 1]");
    Array smooth_guide;
    if (opt.guide_smooth_sigma > 0.0) {
        smooth_guide = gaussian_blur_3d(field, opt.guide_smooth_sigma);
    }
    const Array& src_field = opt.guide_smooth_sigma > 0.0 ? smooth_guide : field;
    const bool has_mask = !mask.data.empty();
    const bool use_turn = opt.turn.has_value();
    if (use_turn) validate_turn_opts(*opt.turn);
    const bool multi_turn = use_turn && opt.multi_turn;
    const std::int64_t k_lo = multi_turn ? static_cast<std::int64_t>(std::llround(level)) : 0;
    const std::int64_t k_hi = multi_turn
        ? static_cast<std::int64_t>(std::llround(opt.turn_end.value_or(level)))
        : 0;
    if (multi_turn) {
        require_arg(k_lo <= k_hi, "turn_end must be >= level");
        require_arg(std::abs(level - static_cast<double>(k_lo)) <= 1e-6,
                    "multi_turn level must be an integer");
        if (opt.turn_end) {
            require_arg(std::abs(*opt.turn_end - static_cast<double>(k_hi)) <= 1e-6,
                        "multi_turn turn_end must be an integer");
        }
    }

    if (!opt.cuda_surface.empty() && !use_turn && !multi_turn &&
        !(opt.guide_smooth_sigma > 0.0) && !(opt.jump_guard_turns > 0.0)) {
        detail::SurfaceCudaPlugin plugin(opt.cuda_surface);
        require(plugin.surface_nets != nullptr && plugin.free_buf != nullptr,
                "GPU surface plugin missing wf_cuda_surface_nets_v1");
        wf_cuda_surface_nets_in_v1 in{};
        in.struct_size = sizeof(in);
        in.device = -1;
        in.nz = field.shape[0];
        in.ny = field.shape[1];
        in.nx = field.shape[2];
        in.field = field.data.data();
        in.mask = has_mask ? mask.data.data() : nullptr;
        for (int d = 0; d < 3; ++d) {
            in.origin[d] = geometry.origin[d];
            in.spacing[d] = geometry.spacing[d];
        }
        in.level = level;
        in.newton_steps = static_cast<std::uint32_t>(opt.newton_steps);
        in.normal_smooth_passes = static_cast<std::uint32_t>(opt.normal_smooth_passes);
        in.require_mask = opt.require_mask ? 1u : 0u;
        in.max_vertices = opt.max_vertices;
        in.max_faces = opt.max_faces;
        wf_cuda_surface_nets_out_v1 gout{};
        gout.struct_size = sizeof(gout);
        char err[512]{};
        if (plugin.surface_nets(&in, &gout, err, sizeof(err)) != 0) {
            err[sizeof(err) - 1] = '\0';
            throw std::runtime_error(std::string("GPU Surface Nets failed: ") + err);
        }
        struct FreeGuard {
            detail::SurfaceCudaPlugin::FreeFn fn;
            wf_cuda_surface_nets_out_v1& o;
            ~FreeGuard() {
                if (fn) {
                    fn(o.vertices);
                    fn(o.normals);
                    fn(o.observed_support);
                    fn(o.faces);
                }
            }
        } guard{plugin.free_buf, gout};
        ExtractedSurface out;
        const std::size_t gnv = static_cast<std::size_t>(gout.num_vertices);
        const std::size_t gnf = static_cast<std::size_t>(gout.num_faces);
        out.mesh.vertices.resize(gnv);
        out.normals.resize(gnv);
        out.observed_support.resize(gnv);
        out.mesh.faces.resize(gnf);
        for (std::size_t i = 0; i < gnv; ++i) {
            out.mesh.vertices[i] = {gout.vertices[3 * i], gout.vertices[3 * i + 1], gout.vertices[3 * i + 2]};
            out.normals[i] = {gout.normals[3 * i], gout.normals[3 * i + 1], gout.normals[3 * i + 2]};
            out.observed_support[i] = gout.observed_support[i];
        }
        for (std::size_t fi = 0; fi < gnf; ++fi) {
            out.mesh.faces[fi] = {static_cast<std::size_t>(gout.faces[3 * fi]),
                                  static_cast<std::size_t>(gout.faces[3 * fi + 1]),
                                  static_cast<std::size_t>(gout.faces[3 * fi + 2])};
        }
        detail::ScopedPool sn_pool;
        split_bowtie_vertices(out.mesh, &out.normals, &out.observed_support, opt.max_vertices, &sn_pool);
        if (opt.min_component_faces > 0 || opt.min_component_fraction > 0.0) {
            auto comps = split_components(out.mesh);
            if (comps.size() > 1) {
                std::size_t max_f = 0, largest_ci = 0;
                for (std::size_t ci = 0; ci < comps.size(); ++ci) {
                    if (comps[ci].mesh.faces.size() > max_f) {
                        max_f = comps[ci].mesh.faces.size();
                        largest_ci = ci;
                    }
                }
                const std::size_t frac_cut = static_cast<std::size_t>(
                    std::ceil(opt.min_component_fraction * static_cast<double>(max_f)));
                const std::size_t cutoff = std::max(opt.min_component_faces, frac_cut);
                std::size_t kept = 0;
                for (const auto& c : comps) if (c.mesh.faces.size() >= cutoff) ++kept;
                if (kept < comps.size()) {
                    Mesh fm;
                    std::vector<Vec> fn;
                    std::vector<double> fs;
                    for (std::size_t ci = 0; ci < comps.size(); ++ci) {
                        const auto& c = comps[ci];
                        const bool keep = (kept == 0) ? (ci == largest_ci) : (c.mesh.faces.size() >= cutoff);
                        if (!keep) continue;
                        const std::size_t vb = fm.vertices.size();
                        fm.vertices.insert(fm.vertices.end(), c.mesh.vertices.begin(), c.mesh.vertices.end());
                        for (std::size_t ov : c.orig_vertices) {
                            fn.push_back(out.normals[ov]);
                            fs.push_back(out.observed_support[ov]);
                        }
                        for (const auto& f : c.mesh.faces) fm.faces.push_back({vb + f[0], vb + f[1], vb + f[2]});
                    }
                    out.mesh = std::move(fm);
                    out.normals = std::move(fn);
                    out.observed_support = std::move(fs);
                }
            }
        }
        return out;
    }

    const std::size_t nz = field.shape[0];
    const std::size_t ny = field.shape[1];
    const std::size_t nx = field.shape[2];
    const std::size_t cz_n = nz - 1;
    const std::size_t cy_n = ny - 1;
    const std::size_t cx_n = nx - 1;
    const auto cell_index = [&](std::size_t ix, std::size_t iy, std::size_t iz) {
        return (iz * cy_n + iy) * cx_n + ix;
    };
    const auto node_pos = [&](std::size_t ix, std::size_t iy, std::size_t iz) -> Vec {
        return {geometry.origin[0] + static_cast<double>(ix) * geometry.spacing[0],
                geometry.origin[1] + static_cast<double>(iy) * geometry.spacing[1],
                geometry.origin[2] + static_cast<double>(iz) * geometry.spacing[2]};
    };

    const double core_r = opt.core_radius_cells * std::max(geometry.spacing[0], geometry.spacing[1]);
    const double core_r2 = core_r * core_r;
    const double single_level = (use_turn && !multi_turn) ? turn_level(level, *opt.turn) : level;
    const double phase_off = multi_turn ? turn_level(0.0, *opt.turn) : 0.0;

    // Precompute per-Z axis cut envelope for single-turn open extraction.
    struct SliceCut {
        double b0 = 0.0, b1 = 0.0, x_min = 0.0, y_min = 0.0, y_max = 0.0;
    };
    std::vector<SliceCut> cuts;
    if (use_turn && !multi_turn) {
        cuts.resize(nz);
        const double dz = geometry.spacing[2];
        const double dy = geometry.spacing[1];
        for (std::size_t iz = 0; iz < nz; ++iz) {
            const double z = geometry.origin[2] + static_cast<double>(iz) * dz;
            const Vec a = umbilicus_at(opt.turn->umbilicus, z - 0.5 * dz);
            const Vec b = umbilicus_at(opt.turn->umbilicus, z);
            const Vec c = umbilicus_at(opt.turn->umbilicus, z + 0.5 * dz);
            cuts[iz] = {b[0], b[1],
                        std::min({a[0], b[0], c[0]}),
                        std::min({a[1], b[1], c[1]}) - 1.5 * dy,
                        std::max({a[1], b[1], c[1]}) + 1.5 * dy};
        }
    }

    // For single-turn and multi-turn SurfaceNetsOptions, field is scaled directly by 1.0 (in sheets).
    const double turn_step = 1.0;

    // Single scoped worker pool shared across all extraction, bowtie, and normal phases.
    detail::ScopedPool sn_pool;

    static constexpr std::size_t kFlatCellEmpty = std::numeric_limits<std::size_t>::max();
    struct FlatCellMap {
        struct Slot { std::size_t cid; std::uint32_t idx; };
        std::vector<Slot> slots;
        std::size_t mask = 0;

        void build(const std::vector<ActiveCell>& act) {
            std::size_t cap = 1024;
            while (cap < act.size() * 2 + 16) cap <<= 1;
            slots.assign(cap, {kFlatCellEmpty, kAbsent32});
            mask = cap - 1;
            Slot* sp = slots.data();
            const ActiveCell* ap = act.data();
            const std::size_t n = act.size();
            for (std::size_t i = 0; i < n; ++i) {
                const std::size_t k = ap[i].cell;
                std::size_t pos = hash_cid(k) & mask;
                while (sp[pos].cid != kFlatCellEmpty) pos = (pos + 1) & mask;
                sp[pos] = {k, static_cast<std::uint32_t>(i)};
            }
        }
        static std::size_t hash_cid(std::size_t x) noexcept {
            x ^= x >> 33;
            x *= 0xff51afd7ed558ccdULL;
            x ^= x >> 33;
            return x;
        }
        std::uint32_t find(std::size_t k) const noexcept {
            const Slot* sp = slots.data();
            std::size_t pos = hash_cid(k) & mask;
            for (;;) {
                const std::size_t c = sp[pos].cid;
                if (c == k) return sp[pos].idx;
                if (c == kFlatCellEmpty) return kAbsent32;
                pos = (pos + 1) & mask;
            }
        }
    };

    std::vector<ActiveCell> active;
    std::unordered_map<CellKey, std::size_t, CellKeyHash> active_map;
    FlatCellMap flat_active;
    const bool use_flat_active = !multi_turn;
    bool any_saddle = false;
    std::vector<Vec> raw_verts;
    std::vector<double> raw_support;

    auto process_cell_into = [&](std::size_t ix, std::size_t iy, std::size_t iz,
                                 std::size_t cid, std::int64_t k_tag,
                                 const std::array<double, 8>& fvals,
                                 const std::array<double, 8>& mvals,
                                 std::vector<ActiveCell>& dst_active,
                                 std::vector<Vec>& dst_verts,
                                 std::vector<double>& dst_support,
                                 std::unordered_map<CellKey, std::size_t, CellKeyHash>* dst_map) {
        const int pos_mask =
            (fvals[0] >= 0.0) | ((fvals[1] >= 0.0) << 1) | ((fvals[2] >= 0.0) << 2) |
            ((fvals[3] >= 0.0) << 3) | ((fvals[4] >= 0.0) << 4) | ((fvals[5] >= 0.0) << 5) |
            ((fvals[6] >= 0.0) << 6) | ((fvals[7] >= 0.0) << 7);
        if (pos_mask == 0 || pos_mask == 255) return;

        std::array<std::uint8_t, 12> crosses{};
        for (int e = 0; e < 12; ++e) {
            const int a = kCubeEdges[e][0];
            const int b = kCubeEdges[e][1];
            if (((pos_mask >> a) & 1) != ((pos_mask >> b) & 1)) {
                crosses[static_cast<std::size_t>(e)] = 1;
            }
        }

        UnionFind12 uf;
        std::uint16_t saddle_bits = 0;
        for (std::size_t fi = 0; fi < kCubeFaces.size(); ++fi) {
            const auto& fd = kCubeFaces[fi];
            int ce[4]{};
            int n_cross = 0;
            for (int k = 0; k < 4; ++k) {
                if (crosses[static_cast<std::size_t>(fd.edges[k])]) ce[n_cross++] = fd.edges[k];
            }
            if (n_cross == 2) {
                uf.unite(ce[0], ce[1]);
            } else if (n_cross == 4) {
                saddle_bits |= static_cast<std::uint16_t>(1u << (6 + fi));
                const double f00 = fvals[static_cast<std::size_t>(fd.corners[0])];
                const double f10 = fvals[static_cast<std::size_t>(fd.corners[1])];
                const double f11 = fvals[static_cast<std::size_t>(fd.corners[2])];
                const double f01 = fvals[static_cast<std::size_t>(fd.corners[3])];
                const double denom = f00 + f11 - f10 - f01;
                const double mag = std::abs(f00) + std::abs(f10) + std::abs(f11) + std::abs(f01) + 1.0;
                const double fs = (std::abs(denom) > 1e-24 * mag)
                                      ? (f00 * f11 - f10 * f01) / denom
                                      : 0.25 * (f00 + f10 + f11 + f01);
                if ((fs >= 0.0) == (f00 >= 0.0)) {
                    saddle_bits |= static_cast<std::uint16_t>(1u << fi);
                    uf.unite(fd.edges[0], fd.edges[1]);
                    uf.unite(fd.edges[2], fd.edges[3]);
                } else {
                    uf.unite(fd.edges[0], fd.edges[3]);
                    uf.unite(fd.edges[1], fd.edges[2]);
                }
            }
        }

        ActiveCell entry;
        entry.cell = cid;
        entry.k = k_tag;
        entry.edge_vert.fill(kAbsent32);
        entry.saddle_bits = saddle_bits;
        std::array<std::uint32_t, 12> root_to_vid;
        root_to_vid.fill(kAbsent32);
        int root_edges[12][12];
        int root_counts[12]{};
        for (int e = 0; e < 12; ++e) {
            if (!crosses[static_cast<std::size_t>(e)]) continue;
            const int r = uf.find(e);
            root_edges[r][root_counts[r]++] = e;
        }
        for (int r = 0; r < 12; ++r) {
            if (root_counts[r] == 0) continue;
            require(dst_verts.size() < opt.max_vertices,
                    "Surface Nets vertex count exceeds max_vertices");
            const auto u = place_component_vertex(
                fvals, std::span<const int>(root_edges[r], static_cast<std::size_t>(root_counts[r])),
                opt.newton_steps);
            const Vec world{
                geometry.origin[0] + (static_cast<double>(ix) + u[0]) * geometry.spacing[0],
                geometry.origin[1] + (static_cast<double>(iy) + u[1]) * geometry.spacing[1],
                geometry.origin[2] + (static_cast<double>(iz) + u[2]) * geometry.spacing[2],
            };
            const double sup = has_mask ? trilinear_eval(mvals, u[0], u[1], u[2]) : 1.0;
            root_to_vid[static_cast<std::size_t>(r)] = static_cast<std::uint32_t>(dst_verts.size());
            dst_verts.push_back(world);
            dst_support.push_back(std::clamp(sup, 0.0, 1.0));
        }
        for (int e = 0; e < 12; ++e) {
            if (!crosses[static_cast<std::size_t>(e)]) continue;
            entry.edge_vert[static_cast<std::size_t>(e)] =
                root_to_vid[static_cast<std::size_t>(uf.find(e))];
        }
        const std::size_t pos = dst_active.size();
        dst_active.push_back(entry);
        if (dst_map) dst_map->emplace(CellKey{cid, k_tag}, pos);
    };

    const double* fdata = src_field.data.data();
    const double* orig_fdata = (opt.guide_smooth_sigma > 0.0) ? field.data.data() : nullptr;
    const double* mdata = has_mask ? mask.data.data() : nullptr;
    const std::size_t plane = ny * nx;

    if (!multi_turn) {
        const std::size_t nt = std::clamp<std::size_t>(cz_n, 1, sn_pool.size());
        struct ZChunk {
            std::vector<ActiveCell> active;
            std::vector<Vec> verts;
            std::vector<double> support;
            bool has_saddle = false;
        };
        std::vector<ZChunk> chunks(nt);
        sn_pool.parallel_chunks(cz_n, 1, [&](std::size_t tid, std::size_t, std::size_t zb, std::size_t ze) {
            auto& ch = chunks[tid];
            const std::size_t est = std::max<std::size_t>(64, (ze - zb) * (cx_n + cy_n));
            ch.active.reserve(est);
            ch.verts.reserve(est);
            ch.support.reserve(est);
            for (std::size_t iz = zb; iz < ze; ++iz) {
                const std::size_t z0 = iz * plane;
                const std::size_t z1 = z0 + plane;
                for (std::size_t iy = 0; iy < cy_n; ++iy) {
                    const std::size_t r0 = iy * nx;
                    const std::size_t r1 = r0 + nx;
                    const double* f00 = fdata + z0 + r0;
                    const double* f01 = fdata + z0 + r1;
                    const double* f10 = fdata + z1 + r0;
                    const double* f11 = fdata + z1 + r1;
                    const double* m00 = has_mask ? (mdata + z0 + r0) : nullptr;
                    const double* m01 = has_mask ? (mdata + z0 + r1) : nullptr;
                    const double* m10 = has_mask ? (mdata + z1 + r0) : nullptr;
                    const double* m11 = has_mask ? (mdata + z1 + r1) : nullptr;
                    const std::size_t cid_row = (iz * cy_n + iy) * cx_n;
                    if (!use_turn) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                        const bool use_avx2_skip = sn_cpu_has_avx2();
#endif
                        std::size_t ix = 0;
                        while (ix < cx_n) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                            if (use_avx2_skip && ix + 4 <= cx_n &&
                                sn_block4_uniform_avx2(f00 + ix, f01 + ix, f10 + ix, f11 + ix, single_level)) {
                                ix += 4;
                                continue;
                            }
#endif
                            const double w0 = f00[ix], w1 = f00[ix + 1];
                            const double w2 = f01[ix], w3 = f01[ix + 1];
                            const double w4 = f10[ix], w5 = f10[ix + 1];
                            const double w6 = f11[ix], w7 = f11[ix + 1];
                            const int pm = (w0 >= single_level) | ((w1 >= single_level) << 1) |
                                           ((w2 >= single_level) << 2) | ((w3 >= single_level) << 3) |
                                           ((w4 >= single_level) << 4) | ((w5 >= single_level) << 5) |
                                           ((w6 >= single_level) << 6) | ((w7 >= single_level) << 7);
                            if (pm == 0 || pm == 255) { ++ix; continue; }
                            if (!(std::isfinite(w0) && std::isfinite(w1) && std::isfinite(w2) && std::isfinite(w3) &&
                                  std::isfinite(w4) && std::isfinite(w5) && std::isfinite(w6) && std::isfinite(w7))) {
                                ++ix; continue;
                            }
                            std::array<double, 8> mvals{1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
                            if (has_mask) {
                                const double mv0 = m00[ix], mv1 = m00[ix + 1];
                                const double mv2 = m01[ix], mv3 = m01[ix + 1];
                                const double mv4 = m10[ix], mv5 = m10[ix + 1];
                                const double mv6 = m11[ix], mv7 = m11[ix + 1];
                                if (opt.require_mask &&
                                    !(mv0 > 0.0 && mv1 > 0.0 && mv2 > 0.0 && mv3 > 0.0 &&
                                      mv4 > 0.0 && mv5 > 0.0 && mv6 > 0.0 && mv7 > 0.0)) {
                                    ++ix; continue;
                                }
                                mvals = {mv0 > 0.0 ? 1.0 : 0.0, mv1 > 0.0 ? 1.0 : 0.0,
                                         mv2 > 0.0 ? 1.0 : 0.0, mv3 > 0.0 ? 1.0 : 0.0,
                                         mv4 > 0.0 ? 1.0 : 0.0, mv5 > 0.0 ? 1.0 : 0.0,
                                         mv6 > 0.0 ? 1.0 : 0.0, mv7 > 0.0 ? 1.0 : 0.0};
                            }
                            const std::array<double, 8> fvals{
                                w0 - single_level, w1 - single_level, w2 - single_level, w3 - single_level,
                                w4 - single_level, w5 - single_level, w6 - single_level, w7 - single_level
                            };
                            if (opt.jump_guard_turns > 0.0) {
                                const double w_lo = std::min({w0, w1, w2, w3, w4, w5, w6, w7});
                                const double w_hi = std::max({w0, w1, w2, w3, w4, w5, w6, w7});
                                if (w_hi - w_lo > opt.jump_guard_turns) { ++ix; continue; }
                                if (orig_fdata) {
                                    const double* o00 = orig_fdata + z0 + r0;
                                    const double* o01 = orig_fdata + z0 + r1;
                                    const double* o10 = orig_fdata + z1 + r0;
                                    const double* o11 = orig_fdata + z1 + r1;
                                    const double ow0 = o00[ix], ow1 = o00[ix + 1], ow2 = o01[ix], ow3 = o01[ix + 1];
                                    const double ow4 = o10[ix], ow5 = o10[ix + 1], ow6 = o11[ix], ow7 = o11[ix + 1];
                                    if (!(std::isfinite(ow0) && std::isfinite(ow1) && std::isfinite(ow2) && std::isfinite(ow3) &&
                                          std::isfinite(ow4) && std::isfinite(ow5) && std::isfinite(ow6) && std::isfinite(ow7))) {
                                        ++ix; continue;
                                    }
                                    const double o_lo = std::min({ow0, ow1, ow2, ow3, ow4, ow5, ow6, ow7});
                                    const double o_hi = std::max({ow0, ow1, ow2, ow3, ow4, ow5, ow6, ow7});
                                    if (o_hi - o_lo > opt.jump_guard_turns) { ++ix; continue; }
                                }
                            }
                            process_cell_into(ix, iy, iz, cid_row + ix, 0, fvals, mvals,
                                              ch.active, ch.verts, ch.support, nullptr);
                            ++ix;
                        }
                    } else {
                        for (std::size_t ix = 0; ix < cx_n; ++ix) {
                            std::array<double, 8> wvals{};
                            std::array<double, 8> mvals{};
                            std::array<Vec, 8> cpos{};
                            bool ok = true;
                            for (std::size_t dz = 0; dz < 2 && ok; ++dz) {
                                for (std::size_t dy = 0; dy < 2 && ok; ++dy) {
                                    for (std::size_t dx = 0; dx < 2; ++dx) {
                                        const std::size_t c = dz * 4 + dy * 2 + dx;
                                        const std::size_t idx = ((iz + dz) * ny + (iy + dy)) * nx + (ix + dx);
                                        const double m = has_mask ? mdata[idx] : 1.0;
                                        if (opt.require_mask && !(m > 0.0)) { ok = false; break; }
                                        const double w = fdata[idx];
                                        if (!std::isfinite(w)) { ok = false; break; }
                                        wvals[c] = w;
                                        mvals[c] = (m > 0.0) ? 1.0 : 0.0;
                                        cpos[c] = node_pos(ix + dx, iy + dy, iz + dz);
                                    }
                                }
                            }
                            if (!ok) continue;
                            std::array<double, 8> fvals{};
                            bool cell_ok = true;
                            for (std::size_t dz = 0; dz < 2 && cell_ok; ++dz) {
                                const SliceCut& sc = cuts[iz + dz];
                                for (std::size_t dy = 0; dy < 2 && cell_ok; ++dy) {
                                    for (std::size_t dx = 0; dx < 2; ++dx) {
                                        const std::size_t c = dz * 4 + dy * 2 + dx;
                                        const Vec& p = cpos[c];
                                        const double u = p[0] - sc.b0;
                                        const double v = p[1] - sc.b1;
                                        if ((p[1] > sc.y_min && p[1] < sc.y_max && p[0] > sc.x_min) ||
                                            u * u + v * v < core_r2) {
                                            cell_ok = false;
                                            break;
                                        }
                                        double ang = std::atan2(v, u);
                                        if (ang < 0.0) ang += kTau;
                                        const double t = wvals[c] / turn_step -
                                                         static_cast<double>(opt.turn->h) * (ang / kTau);
                                        fvals[c] = t - single_level;
                                    }
                                }
                            }
                            if (cell_ok && opt.jump_guard_turns > 0.0) {
                                const double t_lo = std::min({fvals[0], fvals[1], fvals[2], fvals[3],
                                                              fvals[4], fvals[5], fvals[6], fvals[7]});
                                const double t_hi = std::max({fvals[0], fvals[1], fvals[2], fvals[3],
                                                              fvals[4], fvals[5], fvals[6], fvals[7]});
                                if (t_hi - t_lo > opt.jump_guard_turns) cell_ok = false;
                                if (cell_ok && orig_fdata) {
                                    double o_lo = std::numeric_limits<double>::infinity();
                                    double o_hi = -std::numeric_limits<double>::infinity();
                                    for (std::size_t dz = 0; dz < 2 && cell_ok; ++dz) {
                                        const SliceCut& sc = cuts[iz + dz];
                                        for (std::size_t dy = 0; dy < 2 && cell_ok; ++dy) {
                                            for (std::size_t dx = 0; dx < 2; ++dx) {
                                                const std::size_t c = dz * 4 + dy * 2 + dx;
                                                const std::size_t idx = ((iz + dz) * ny + (iy + dy)) * nx + (ix + dx);
                                                const double ow = orig_fdata[idx];
                                                if (!std::isfinite(ow)) { cell_ok = false; break; }
                                                double ang = std::atan2(cpos[c][1] - sc.b1, cpos[c][0] - sc.b0);
                                                if (ang < 0.0) ang += kTau;
                                                const double ot = ow / turn_step -
                                                                  static_cast<double>(opt.turn->h) * (ang / kTau);
                                                o_lo = std::min(o_lo, ot);
                                                o_hi = std::max(o_hi, ot);
                                            }
                                        }
                                    }
                                    if (cell_ok && (o_hi - o_lo > opt.jump_guard_turns)) cell_ok = false;
                                }
                            }
                            if (cell_ok) {
                                process_cell_into(ix, iy, iz, cid_row + ix, 0, fvals, mvals,
                                                  ch.active, ch.verts, ch.support, nullptr);
                            }
                        }
                    }
                }
            }
        });

        std::vector<std::size_t> a_off(nt + 1, 0), v_off(nt + 1, 0);
        for (std::size_t t = 0; t < nt; ++t) {
            a_off[t + 1] = a_off[t] + chunks[t].active.size();
            v_off[t + 1] = v_off[t] + chunks[t].verts.size();
        }
        require(v_off[nt] <= opt.max_vertices, "Surface Nets vertex count exceeds max_vertices");
        active.resize(a_off[nt]);
        raw_verts.resize(v_off[nt]);
        raw_support.resize(v_off[nt]);
        sn_pool.parallel_chunks(nt, 1, [&](std::size_t, std::size_t, std::size_t tb, std::size_t te) {
            for (std::size_t t = tb; t < te; ++t) {
                auto& ch = chunks[t];
                const std::size_t ao = a_off[t];
                const auto vo = static_cast<std::uint32_t>(v_off[t]);
                if (!ch.verts.empty()) {
                    std::memcpy(raw_verts.data() + vo, ch.verts.data(), ch.verts.size() * sizeof(Vec));
                    std::memcpy(raw_support.data() + vo, ch.support.data(), ch.support.size() * sizeof(double));
                }
                bool loc_sad = false;
                for (std::size_t i = 0; i < ch.active.size(); ++i) {
                    ActiveCell ac = ch.active[i];
                    if (ac.saddle_bits != 0) loc_sad = true;
                    for (std::uint32_t& ev : ac.edge_vert) {
                        if (ev != kAbsent32) ev += vo;
                    }
                    active[ao + i] = ac;
                }
                ch.has_saddle = loc_sad;
            }
        });
        for (std::size_t t = 0; t < nt; ++t) {
            if (chunks[t].has_saddle) any_saddle = true;
        }
        flat_active.build(active);
    } else {
        for (std::size_t iz = 0; iz < cz_n; ++iz) {
            for (std::size_t iy = 0; iy < cy_n; ++iy) {
                for (std::size_t ix = 0; ix < cx_n; ++ix) {
                    std::array<double, 8> wvals{};
                    std::array<double, 8> mvals{};
                    std::array<Vec, 8> cpos{};
                    bool ok = true;
                    for (std::size_t dz = 0; dz < 2 && ok; ++dz) {
                        for (std::size_t dy = 0; dy < 2 && ok; ++dy) {
                            for (std::size_t dx = 0; dx < 2; ++dx) {
                                const std::size_t c = dz * 4 + dy * 2 + dx;
                                const std::size_t idx = ((iz + dz) * ny + (iy + dy)) * nx + (ix + dx);
                                const double m = has_mask ? mdata[idx] : 1.0;
                                if (opt.require_mask && !(m > 0.0)) { ok = false; break; }
                                const double w = fdata[idx];
                                if (!std::isfinite(w)) { ok = false; break; }
                                wvals[c] = w;
                                mvals[c] = (m > 0.0) ? 1.0 : 0.0;
                                cpos[c] = node_pos(ix + dx, iy + dy, iz + dz);
                            }
                        }
                    }
                    if (!ok) continue;
                    const std::size_t cid = cell_index(ix, iy, iz);
                    bool in_core = false;
                    for (std::size_t c = 0; c < 8; ++c) {
                        const Vec ax = umbilicus_at(opt.turn->umbilicus, cpos[c][2]);
                        const double u = cpos[c][0] - ax[0];
                        const double v = cpos[c][1] - ax[1];
                        if (u * u + v * v < core_r2) { in_core = true; break; }
                    }
                    if (in_core) continue;
                    const double theta_ref = turn_angle_raw(cpos[0], opt.turn->umbilicus);
                    std::array<double, 8> tvals{};
                    double t_min = std::numeric_limits<double>::infinity();
                    double t_max = -std::numeric_limits<double>::infinity();
                    for (std::size_t c = 0; c < 8; ++c) {
                        const double raw = turn_angle_raw(cpos[c], opt.turn->umbilicus);
                        const double loc = theta_ref + std::remainder(raw - theta_ref, kTau);
                        const double t = wvals[c] / turn_step - static_cast<double>(opt.turn->h) * (loc / kTau);
                        tvals[c] = t;
                        t_min = std::min(t_min, t);
                        t_max = std::max(t_max, t);
                    }
                    // Independent jump-guard veto (separate from require_mask): skip cells whose
                    // 8-corner unwrapped winding span exceeds jump_guard_turns (on both guide and raw field).
                    if (opt.jump_guard_turns > 0.0) {
                        if ((t_max - t_min) > opt.jump_guard_turns) continue;
                        if (orig_fdata) {
                            double o_min = std::numeric_limits<double>::infinity();
                            double o_max = -std::numeric_limits<double>::infinity();
                            bool orig_ok = true;
                            for (std::size_t dz = 0; dz < 2 && orig_ok; ++dz) {
                                for (std::size_t dy = 0; dy < 2 && orig_ok; ++dy) {
                                    for (std::size_t dx = 0; dx < 2; ++dx) {
                                        const std::size_t c = dz * 4 + dy * 2 + dx;
                                        const std::size_t idx = ((iz + dz) * ny + (iy + dy)) * nx + (ix + dx);
                                        const double ow = orig_fdata[idx];
                                        if (!std::isfinite(ow)) { orig_ok = false; break; }
                                        const double raw = turn_angle_raw(cpos[c], opt.turn->umbilicus);
                                        const double loc = theta_ref + std::remainder(raw - theta_ref, kTau);
                                        const double ot = ow / turn_step -
                                                          static_cast<double>(opt.turn->h) * (loc / kTau);
                                        o_min = std::min(o_min, ot);
                                        o_max = std::max(o_max, ot);
                                    }
                                }
                            }
                            if (!orig_ok || (o_max - o_min) > opt.jump_guard_turns) continue;
                        }
                    }
                    const std::int64_t ka = std::max(k_lo, static_cast<std::int64_t>(std::floor(t_min - phase_off)));
                    const std::int64_t kb = std::min(k_hi, static_cast<std::int64_t>(std::ceil(t_max - phase_off)));
                    for (std::int64_t k = ka; k <= kb; ++k) {
                        const double lv = static_cast<double>(k) + phase_off;
                        std::array<double, 8> fvals{};
                        for (std::size_t c = 0; c < 8; ++c) fvals[c] = tvals[c] - lv;
                        process_cell_into(ix, iy, iz, cid, k, fvals, mvals,
                                          active, raw_verts, raw_support, &active_map);
                    }
                }
            }
        }
    }

    auto cell_theta_local_at = [&](std::size_t cix, std::size_t ciy, std::size_t ciz,
                                   const Vec& p0) -> double {
        const double theta_ref = turn_angle_raw(node_pos(cix, ciy, ciz), opt.turn->umbilicus);
        const double raw = turn_angle_raw(p0, opt.turn->umbilicus);
        return theta_ref + std::remainder(raw - theta_ref, kTau);
    };

    struct DualQuad {
        std::array<std::uint32_t, 4> v{};
        std::array<std::uint8_t, 4> arc_id{};
        Vec edge_cross{};
    };
    auto edge_key64 = [](std::uint32_t a, std::uint32_t b) noexcept -> std::uint64_t {
        const std::uint32_t u = a < b ? a : b;
        const std::uint32_t v = a < b ? b : a;
        return (static_cast<std::uint64_t>(u) << 32) | static_cast<std::uint64_t>(v);
    };

    const ActiveCell* act_p = active.data();

    auto emit_edge_quad = [&](const ActiveCell& ac0,
                              std::size_t c0x, std::size_t c0y, std::size_t c0z, int e0,
                              std::size_t c1x, std::size_t c1y, std::size_t c1z, int e1,
                              std::size_t c2x, std::size_t c2y, std::size_t c2z, int e2,
                              std::size_t c3x, std::size_t c3y, std::size_t c3z, int e3,
                              std::size_t ix0, std::size_t iy0, std::size_t iz0,
                              std::size_t ix1, std::size_t iy1, std::size_t iz1,
                              std::vector<DualQuad>& dst_quads) {
        const std::uint32_t v0 = ac0.edge_vert[static_cast<std::size_t>(e0)];
        if (v0 == kAbsent32) return;
        const std::size_t cid1 = cell_index(c1x, c1y, c1z);
        const std::size_t cid2 = cell_index(c2x, c2y, c2z);
        const std::size_t cid3 = cell_index(c3x, c3y, c3z);
        std::size_t idx1 = kAbsentSz, idx2 = kAbsentSz, idx3 = kAbsentSz;
        if (use_flat_active) {
            const std::uint32_t a1 = flat_active.find(cid1);
            if (a1 == kAbsent32) return;
            const std::uint32_t a2 = flat_active.find(cid2);
            if (a2 == kAbsent32) return;
            const std::uint32_t a3 = flat_active.find(cid3);
            if (a3 == kAbsent32) return;
            idx1 = a1; idx2 = a2; idx3 = a3;
        } else {
            std::int64_t k1 = ac0.k, k2 = ac0.k, k3 = ac0.k;
            if (multi_turn) {
                const Vec p0 = node_pos(ix0, iy0, iz0);
                const double th0 = cell_theta_local_at(c0x, c0y, c0z, p0);
                const std::int64_t m1 = std::llround((th0 - cell_theta_local_at(c1x, c1y, c1z, p0)) / kTau);
                const std::int64_t m2 = std::llround((th0 - cell_theta_local_at(c2x, c2y, c2z, p0)) / kTau);
                const std::int64_t m3 = std::llround((th0 - cell_theta_local_at(c3x, c3y, c3z, p0)) / kTau);
                k1 = ac0.k + static_cast<std::int64_t>(opt.turn->h) * m1;
                k2 = ac0.k + static_cast<std::int64_t>(opt.turn->h) * m2;
                k3 = ac0.k + static_cast<std::int64_t>(opt.turn->h) * m3;
            }
            const auto it1 = active_map.find(CellKey{cid1, k1});
            if (it1 == active_map.end()) return;
            const auto it2 = active_map.find(CellKey{cid2, k2});
            if (it2 == active_map.end()) return;
            const auto it3 = active_map.find(CellKey{cid3, k3});
            if (it3 == active_map.end()) return;
            idx1 = it1->second; idx2 = it2->second; idx3 = it3->second;
        }
        const ActiveCell& ac1 = act_p[idx1];
        const ActiveCell& ac2 = act_p[idx2];
        const ActiveCell& ac3 = act_p[idx3];
        const std::uint32_t v1 = ac1.edge_vert[static_cast<std::size_t>(e1)];
        const std::uint32_t v2 = ac2.edge_vert[static_cast<std::size_t>(e2)];
        const std::uint32_t v3 = ac3.edge_vert[static_cast<std::size_t>(e3)];
        if (v1 == kAbsent32 || v2 == kAbsent32 || v3 == kAbsent32) return;

        const Vec p0 = node_pos(ix0, iy0, iz0);
        const Vec p1 = node_pos(ix1, iy1, iz1);
        double f0 = fdata[(iz0 * ny + iy0) * nx + ix0];
        double f1 = fdata[(iz1 * ny + iy1) * nx + ix1];
        if (!use_turn) {
            f0 -= single_level;
            f1 -= single_level;
        } else if (!multi_turn) {
            f0 = f0 / turn_step - static_cast<double>(opt.turn->h) * (turn_angle_raw(p0, opt.turn->umbilicus) / kTau) - single_level;
            f1 = f1 / turn_step - static_cast<double>(opt.turn->h) * (turn_angle_raw(p1, opt.turn->umbilicus) / kTau) - single_level;
        } else {
            const double th_ref = turn_angle_raw(node_pos(c0x, c0y, c0z), opt.turn->umbilicus);
            const double th_p0 = th_ref + std::remainder(turn_angle_raw(p0, opt.turn->umbilicus) - th_ref, kTau);
            const double th_p1 = th_ref + std::remainder(turn_angle_raw(p1, opt.turn->umbilicus) - th_ref, kTau);
            const double lv = static_cast<double>(ac0.k) + phase_off;
            f0 = f0 / turn_step - static_cast<double>(opt.turn->h) * (th_p0 / kTau) - lv;
            f1 = f1 / turn_step - static_cast<double>(opt.turn->h) * (th_p1 / kTau) - lv;
        }
        const bool positive_up = (f1 >= 0.0 && f0 < 0.0);
        const double denom_e = f1 - f0;
        const double te = (std::abs(denom_e) > 1e-30) ? std::clamp(-f0 / denom_e, 0.0, 1.0) : 0.5;
        DualQuad q;
        q.v = {v0, v1, v2, v3};
        q.edge_cross = add(p0, scale(sub(p1, p0), te));
        std::array<std::array<std::size_t, 3>, 4> c_xyz{{
            {{c0x, c0y, c0z}}, {{c1x, c1y, c1z}}, {{c2x, c2y, c2z}}, {{c3x, c3y, c3z}}
        }};
        std::array<int, 4> e_loc{{e0, e1, e2, e3}};
        std::array<const ActiveCell*, 4> ac_ptr{{&ac0, &ac1, &ac2, &ac3}};
        if (!positive_up) {
            std::swap(q.v[1], q.v[3]);
            std::swap(c_xyz[1], c_xyz[3]);
            std::swap(e_loc[1], e_loc[3]);
            std::swap(ac_ptr[1], ac_ptr[3]);
        }
        const std::uint16_t any_sad =
            static_cast<std::uint16_t>(ac0.saddle_bits | ac1.saddle_bits | ac2.saddle_bits | ac3.saddle_bits);
        if (any_sad != 0) {
            for (int s = 0; s < 4; ++s) {
                const int a = s;
                const int b = (s + 1) & 3;
                const int src = (q.v[a] < q.v[b]) ? a : b;
                const int dst = (q.v[a] < q.v[b]) ? b : a;
                const int dx = static_cast<int>(c_xyz[dst][0]) - static_cast<int>(c_xyz[src][0]);
                const int dy = static_cast<int>(c_xyz[dst][1]) - static_cast<int>(c_xyz[src][1]);
                const int dz = static_cast<int>(c_xyz[dst][2]) - static_cast<int>(c_xyz[src][2]);
                int fi = -1;
                if (dz == -1) fi = 0;
                else if (dz == 1) fi = 1;
                else if (dy == -1) fi = 2;
                else if (dy == 1) fi = 3;
                else if (dx == -1) fi = 4;
                else if (dx == 1) fi = 5;
                require(fi >= 0, "Surface Nets dual quad links non-adjacent cells");
                const std::uint16_t bits = ac_ptr[src]->saddle_bits;
                std::uint8_t aid = 0;
                if (bits & static_cast<std::uint16_t>(1u << (6 + fi))) {
                    int slot = -1;
                    for (int k = 0; k < 4; ++k) {
                        if (kCubeFaces[static_cast<std::size_t>(fi)].edges[k] == e_loc[src]) {
                            slot = k;
                            break;
                        }
                    }
                    require(slot >= 0, "Surface Nets edge missing on shared saddle face");
                    if (bits & static_cast<std::uint16_t>(1u << fi)) {
                        aid = (slot == 0 || slot == 1) ? 0 : 1;
                    } else {
                        aid = (slot == 0 || slot == 3) ? 0 : 1;
                    }
                }
                q.arc_id[static_cast<std::size_t>(s)] = aid;
            }
        }
        dst_quads.push_back(q);
    };

    std::vector<DualQuad> quads;
    const std::size_t q_nt = (active.size() < 4096)
                                 ? 1
                                 : std::clamp<std::size_t>(active.size() / 2048, 1, sn_pool.size());
    if (q_nt <= 1) {
        quads.reserve(active.size());
        for (const auto& ac : active) {
            const std::size_t cid = ac.cell;
            const std::size_t cix = cid % cx_n;
            const std::size_t ciy = (cid / cx_n) % cy_n;
            const std::size_t ciz = cid / (cx_n * cy_n);
            if (ac.edge_vert[3] != kAbsent32 && ciy + 1 < cy_n && ciz + 1 < cz_n) {
                emit_edge_quad(ac, cix, ciy, ciz, 3, cix, ciy + 1, ciz, 2,
                               cix, ciy + 1, ciz + 1, 0, cix, ciy, ciz + 1, 1,
                               cix, ciy + 1, ciz + 1, cix + 1, ciy + 1, ciz + 1, quads);
            }
            if (ac.edge_vert[7] != kAbsent32 && cix + 1 < cx_n && ciz + 1 < cz_n) {
                emit_edge_quad(ac, cix, ciy, ciz, 7, cix, ciy, ciz + 1, 5,
                               cix + 1, ciy, ciz + 1, 4, cix + 1, ciy, ciz, 6,
                               cix + 1, ciy, ciz + 1, cix + 1, ciy + 1, ciz + 1, quads);
            }
            if (ac.edge_vert[11] != kAbsent32 && cix + 1 < cx_n && ciy + 1 < cy_n) {
                emit_edge_quad(ac, cix, ciy, ciz, 11, cix + 1, ciy, ciz, 10,
                               cix + 1, ciy + 1, ciz, 8, cix, ciy + 1, ciz, 9,
                               cix + 1, ciy + 1, ciz, cix + 1, ciy + 1, ciz + 1, quads);
            }
        }
    } else {
        std::vector<std::vector<DualQuad>> q_parts(q_nt);
        sn_pool.parallel_chunks(active.size(), 2048, [&](std::size_t tid, std::size_t, std::size_t beg, std::size_t end) {
            auto& dst = q_parts[tid];
            dst.reserve(end - beg);
            for (std::size_t ai = beg; ai < end; ++ai) {
                const auto& ac = act_p[ai];
                const std::size_t cid = ac.cell;
                const std::size_t cix = cid % cx_n;
                const std::size_t ciy = (cid / cx_n) % cy_n;
                const std::size_t ciz = cid / (cx_n * cy_n);
                if (ac.edge_vert[3] != kAbsent32 && ciy + 1 < cy_n && ciz + 1 < cz_n) {
                    emit_edge_quad(ac, cix, ciy, ciz, 3, cix, ciy + 1, ciz, 2,
                                   cix, ciy + 1, ciz + 1, 0, cix, ciy, ciz + 1, 1,
                                   cix, ciy + 1, ciz + 1, cix + 1, ciy + 1, ciz + 1, dst);
                }
                if (ac.edge_vert[7] != kAbsent32 && cix + 1 < cx_n && ciz + 1 < cz_n) {
                    emit_edge_quad(ac, cix, ciy, ciz, 7, cix, ciy, ciz + 1, 5,
                                   cix + 1, ciy, ciz + 1, 4, cix + 1, ciy, ciz, 6,
                                   cix + 1, ciy, ciz + 1, cix + 1, ciy + 1, ciz + 1, dst);
                }
                if (ac.edge_vert[11] != kAbsent32 && cix + 1 < cx_n && ciy + 1 < cy_n) {
                    emit_edge_quad(ac, cix, ciy, ciz, 11, cix + 1, ciy, ciz, 10,
                                   cix + 1, ciy + 1, ciz, 8, cix, ciy + 1, ciz, 9,
                                   cix + 1, ciy + 1, ciz, cix + 1, ciy + 1, ciz + 1, dst);
                }
            }
        });
        std::size_t tot_q = 0;
        for (const auto& p : q_parts) tot_q += p.size();
        quads.resize(tot_q);
        std::size_t pos = 0;
        for (const auto& p : q_parts) {
            if (!p.empty()) {
                std::memcpy(quads.data() + pos, p.data(), p.size() * sizeof(DualQuad));
                pos += p.size();
            }
        }
    }

    require(!quads.empty(), "Surface Nets extracted an empty surface");

    auto tri_ok = [&](std::uint32_t a, std::uint32_t b, std::uint32_t c) noexcept -> bool {
        if (a == b || b == c || c == a) return false;
        const Vec cr = cross(sub(raw_verts[b], raw_verts[a]), sub(raw_verts[c], raw_verts[a]));
        return norm2(cr) > 1e-30 && std::isfinite(cr[0]) && std::isfinite(cr[1]) && std::isfinite(cr[2]);
    };

    const std::size_t n_q = quads.size();
    const DualQuad* qp = quads.data();
    std::vector<Face> raw_faces;

    if (!any_saddle && !multi_turn) {
        // Without saddle faces on a single-level grid, every dual quad edge has multiplicity <= 2
        // (shared grid face has at most 2 crossing edges) and every quad diagonal uniquely identifies
        // its primal grid edge, so quads triangulate cleanly in parallel!
        require(n_q * 2 <= opt.max_faces, "Surface Nets face count exceeds max_faces");
        raw_faces.resize(n_q * 2);
        std::vector<std::uint8_t> fallback_q(n_q, 0);
        const Vec* rvp = raw_verts.data();
        Face* rfp = raw_faces.data();
        sn_pool.parallel_chunks(n_q, 2048, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
            for (std::size_t qi = beg; qi < end; ++qi) {
                const auto& q = qp[qi];
                const std::uint32_t v0 = q.v[0], v1 = q.v[1], v2 = q.v[2], v3 = q.v[3];
                const double d02 = norm2(sub(rvp[v2], rvp[v0]));
                const double d13 = norm2(sub(rvp[v3], rvp[v1]));
                const bool first_02 = (d02 <= d13);
                auto ok_split = [&](bool use_02) -> bool {
                    if (use_02) {
                        if (!tri_ok(v0, v1, v2) || !tri_ok(v0, v2, v3)) return false;
                        rfp[2 * qi] = {v0, v1, v2};
                        rfp[2 * qi + 1] = {v0, v2, v3};
                    } else {
                        if (!tri_ok(v1, v2, v3) || !tri_ok(v1, v3, v0)) return false;
                        rfp[2 * qi] = {v1, v2, v3};
                        rfp[2 * qi + 1] = {v1, v3, v0};
                    }
                    return true;
                };
                if (!ok_split(first_02) && !ok_split(!first_02)) {
                    fallback_q[qi] = 1;
                    rfp[2 * qi] = {kAbsentSz, kAbsentSz, kAbsentSz};
                    rfp[2 * qi + 1] = {kAbsentSz, kAbsentSz, kAbsentSz};
                }
            }
        });
        bool any_fb = false;
        for (std::uint8_t fb : fallback_q) { if (fb) { any_fb = true; break; } }
        if (any_fb) {
            std::vector<Face> compact;
            compact.reserve(raw_faces.size());
            for (std::size_t qi = 0; qi < n_q; ++qi) {
                if (!fallback_q[qi]) {
                    compact.push_back(raw_faces[2 * qi]);
                    compact.push_back(raw_faces[2 * qi + 1]);
                    continue;
                }
                const auto& q = qp[qi];
                const Vec c_avg = scale(add(add(raw_verts[q.v[0]], raw_verts[q.v[1]]),
                                            add(raw_verts[q.v[2]], raw_verts[q.v[3]])), 0.25);
                Vec c_pos = c_avg;
                auto fan_ok = [&](const Vec& cp) noexcept {
                    for (std::size_t t = 0; t < 4; ++t) {
                        const Vec& a = raw_verts[q.v[t]];
                        const Vec& b = raw_verts[q.v[(t + 1) & 3]];
                        const Vec cr = cross(sub(a, cp), sub(b, cp));
                        if (!(norm2(cr) > 1e-30 && std::isfinite(cr[0]) && std::isfinite(cr[1]) && std::isfinite(cr[2]))) {
                            return false;
                        }
                    }
                    return true;
                };
                if (!fan_ok(c_pos)) {
                    if (fan_ok(q.edge_cross)) c_pos = q.edge_cross;
                    else {
                        const Vec c_blend = scale(add(c_avg, q.edge_cross), 0.5);
                        if (fan_ok(c_blend)) c_pos = c_blend;
                    }
                }
                require(raw_verts.size() < opt.max_vertices, "Surface Nets vertex count exceeds max_vertices");
                const std::uint32_t c_vid = static_cast<std::uint32_t>(raw_verts.size());
                raw_verts.push_back(c_pos);
                raw_support.push_back(0.25 * (raw_support[q.v[0]] + raw_support[q.v[1]] +
                                              raw_support[q.v[2]] + raw_support[q.v[3]]));
                require(compact.size() + 4 <= opt.max_faces, "Surface Nets face count exceeds max_faces");
                for (std::size_t t = 0; t < 4; ++t) {
                    if (tri_ok(c_vid, q.v[t], q.v[(t + 1) & 3])) {
                        compact.push_back({c_vid, q.v[t], q.v[(t + 1) & 3]});
                    }
                }
            }
            raw_faces.swap(compact);
        }
    } else {
        // Saddle or multi-turn path: flat radix-sorted edge incidence + open-addressed 64-bit hash set.
        struct QuadEdgeRec {
            std::uint64_t key;
            std::uint32_t qi;
            std::uint8_t s;
        };
        std::vector<QuadEdgeRec> qedges(n_q * 4);
        QuadEdgeRec* qep = qedges.data();
        sn_pool.parallel_chunks(n_q, 4096, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
            for (std::size_t qi = beg; qi < end; ++qi) {
                const auto& q = qp[qi];
                for (int s = 0; s < 4; ++s) {
                    const std::uint32_t va = q.v[static_cast<std::size_t>(s)];
                    const std::uint32_t vb = q.v[static_cast<std::size_t>((s + 1) & 3)];
                    qep[qi * 4 + static_cast<std::size_t>(s)] = {
                        edge_key64(va, vb), static_cast<std::uint32_t>(qi), static_cast<std::uint8_t>(s)
                    };
                }
            }
        });
        if (qedges.size() < 4096) {
            std::sort(qedges.begin(), qedges.end(), [](const QuadEdgeRec& a, const QuadEdgeRec& b) {
                return a.key < b.key || (a.key == b.key && (a.qi < b.qi || (a.qi == b.qi && a.s < b.s)));
            });
        } else {
            std::vector<QuadEdgeRec> tmp(qedges.size());
            constexpr unsigned kBits = 11;
            constexpr std::size_t kBuckets = 1u << kBits;
            constexpr std::uint64_t kMask = kBuckets - 1u;
            std::array<std::size_t, kBuckets> cnt{};
            auto radix_pass = [&](unsigned shift) {
                cnt.fill(0);
                const QuadEdgeRec* src = qedges.data();
                QuadEdgeRec* dst = tmp.data();
                const std::size_t m = qedges.size();
                for (std::size_t i = 0; i < m; ++i) ++cnt[(src[i].key >> shift) & kMask];
                std::size_t acc = 0;
                for (std::size_t b = 0; b < kBuckets; ++b) {
                    const std::size_t c = cnt[b];
                    cnt[b] = acc;
                    acc += c;
                }
                for (std::size_t i = 0; i < m; ++i) dst[cnt[(src[i].key >> shift) & kMask]++] = src[i];
                qedges.swap(tmp);
            };
            const std::size_t n_rv = raw_verts.size();
            radix_pass(0);
            if (n_rv > kBuckets) radix_pass(11);
            if (n_rv > (std::size_t{1} << 22)) radix_pass(22);
            radix_pass(32);
            if (n_rv > kBuckets) radix_pass(43);
            if (n_rv > (std::size_t{1} << 22)) radix_pass(54);
        }

        static constexpr std::uint64_t kFlatEmpty64 = std::numeric_limits<std::uint64_t>::max();
        struct FlatSet64 {
            std::vector<std::uint64_t> table;
            std::size_t mask = 0;
            std::size_t size = 0;

            explicit FlatSet64(std::size_t expected) {
                std::size_t cap = 1024;
                while (cap < expected * 2 + 16) cap <<= 1;
                table.assign(cap, kFlatEmpty64);
                mask = cap - 1;
            }
            static std::size_t hash64(std::uint64_t x) noexcept {
                x ^= x >> 33;
                x *= 0xff51afd7ed558ccdULL;
                x ^= x >> 33;
                return static_cast<std::size_t>(x);
            }
            void grow() {
                std::vector<std::uint64_t> old(table.size() * 2, kFlatEmpty64);
                const std::size_t nmask = old.size() - 1;
                for (std::uint64_t k : table) {
                    if (k == kFlatEmpty64) continue;
                    std::size_t pos = hash64(k) & nmask;
                    while (old[pos] != kFlatEmpty64) pos = (pos + 1) & nmask;
                    old[pos] = k;
                }
                table.swap(old);
                mask = nmask;
            }
            bool contains(std::uint64_t k) const noexcept {
                const std::uint64_t* tp = table.data();
                std::size_t pos = hash64(k) & mask;
                for (;;) {
                    const std::uint64_t v = tp[pos];
                    if (v == k) return true;
                    if (v == kFlatEmpty64) return false;
                    pos = (pos + 1) & mask;
                }
            }
            void insert(std::uint64_t k) {
                if ((size + 1) * 10 >= table.size() * 7) grow();
                std::uint64_t* tp = table.data();
                std::size_t pos = hash64(k) & mask;
                for (;;) {
                    const std::uint64_t v = tp[pos];
                    if (v == k) return;
                    if (v == kFlatEmpty64) {
                        tp[pos] = k;
                        ++size;
                        return;
                    }
                    pos = (pos + 1) & mask;
                }
            }
        };

        std::vector<std::array<std::uint32_t, 4>> split_mid(
            n_q, {kAbsent32, kAbsent32, kAbsent32, kAbsent32});
        FlatSet64 used_edges(n_q * 4);
        const std::size_t qe_sz = qedges.size();
        qep = qedges.data();
        for (std::size_t i = 0; i < qe_sz;) {
            std::size_t j = i + 1;
            const std::uint64_t ekey = qep[i].key;
            while (j < qe_sz && qep[j].key == ekey) ++j;
            const std::size_t inc_n = j - i;
            const bool mismatch_2 = (inc_n == 2) &&
                (qp[qep[i].qi].arc_id[qep[i].s] != qp[qep[i + 1].qi].arc_id[qep[i + 1].s]);
            if (inc_n <= 2 && !mismatch_2) {
                used_edges.insert(ekey);
                i = j;
                continue;
            }
            const std::uint32_t ea = static_cast<std::uint32_t>(ekey >> 32);
            const std::uint32_t eb = static_cast<std::uint32_t>(ekey & 0xffff'ffffu);
            for (std::uint8_t aid = 0; aid < 2; ++aid) {
                Vec sum_p{0.0, 0.0, 0.0};
                std::size_t cnt = 0;
                for (std::size_t p = i; p < j; ++p) {
                    if (qp[qep[p].qi].arc_id[qep[p].s] != aid) continue;
                    sum_p = add(sum_p, qp[qep[p].qi].edge_cross);
                    ++cnt;
                }
                if (cnt == 0) continue;
                require(raw_verts.size() < opt.max_vertices,
                        "Surface Nets vertex count exceeds max_vertices");
                Vec mid_pos;
                if (cnt >= 2) {
                    mid_pos = scale(sum_p, 1.0 / static_cast<double>(cnt));
                } else {
                    mid_pos = add(scale(add(raw_verts[ea], raw_verts[eb]), 0.25), scale(sum_p, 0.5));
                }
                const std::uint32_t m_vid = static_cast<std::uint32_t>(raw_verts.size());
                raw_verts.push_back(mid_pos);
                raw_support.push_back(0.5 * (raw_support[ea] + raw_support[eb]));
                used_edges.insert(edge_key64(ea, m_vid));
                used_edges.insert(edge_key64(m_vid, eb));
                for (std::size_t p = i; p < j; ++p) {
                    if (qp[qep[p].qi].arc_id[qep[p].s] != aid) continue;
                    split_mid[qep[p].qi][qep[p].s] = m_vid;
                }
            }
            i = j;
        }

        raw_faces.reserve(n_q * 2);
        for (std::size_t qi = 0; qi < n_q; ++qi) {
            const auto& q = qp[qi];
            const auto& sm = split_mid[qi];
            const bool has_split = (sm[0] != kAbsent32 || sm[1] != kAbsent32 ||
                                    sm[2] != kAbsent32 || sm[3] != kAbsent32);
            if (!has_split) {
                const std::uint32_t v0 = q.v[0], v1 = q.v[1], v2 = q.v[2], v3 = q.v[3];
                const double d02 = norm2(sub(raw_verts[v2], raw_verts[v0]));
                const double d13 = norm2(sub(raw_verts[v3], raw_verts[v1]));
                auto try_diag = [&](bool use_02) -> bool {
                    const std::uint64_t dk = use_02 ? edge_key64(v0, v2) : edge_key64(v1, v3);
                    if (used_edges.contains(dk)) return false;
                    if (use_02) {
                        if (!tri_ok(v0, v1, v2) || !tri_ok(v0, v2, v3)) return false;
                        require(raw_faces.size() + 2 <= opt.max_faces, "Surface Nets face count exceeds max_faces");
                        used_edges.insert(dk);
                        raw_faces.push_back({v0, v1, v2});
                        raw_faces.push_back({v0, v2, v3});
                    } else {
                        if (!tri_ok(v1, v2, v3) || !tri_ok(v1, v3, v0)) return false;
                        require(raw_faces.size() + 2 <= opt.max_faces, "Surface Nets face count exceeds max_faces");
                        used_edges.insert(dk);
                        raw_faces.push_back({v1, v2, v3});
                        raw_faces.push_back({v1, v3, v0});
                    }
                    return true;
                };
                const bool first_02 = (d02 <= d13);
                if (try_diag(first_02) || try_diag(!first_02)) continue;
            }
            std::array<std::uint32_t, 8> poly{};
            std::size_t np = 0;
            for (int s = 0; s < 4; ++s) {
                poly[np++] = q.v[static_cast<std::size_t>(s)];
                if (sm[static_cast<std::size_t>(s)] != kAbsent32) {
                    poly[np++] = sm[static_cast<std::size_t>(s)];
                }
            }
            Vec c_avg = scale(add(add(raw_verts[q.v[0]], raw_verts[q.v[1]]),
                                  add(raw_verts[q.v[2]], raw_verts[q.v[3]])), 0.25);
            Vec c_pos = c_avg;
            auto fan_ok = [&](const Vec& cp) noexcept {
                for (std::size_t t = 0; t < np; ++t) {
                    const Vec& a = raw_verts[poly[t]];
                    const Vec& b = raw_verts[poly[(t + 1) % np]];
                    const Vec cr = cross(sub(a, cp), sub(b, cp));
                    if (!(norm2(cr) > 1e-30 && std::isfinite(cr[0]) && std::isfinite(cr[1]) && std::isfinite(cr[2]))) {
                        return false;
                    }
                }
                return true;
            };
            if (!fan_ok(c_pos)) {
                if (fan_ok(q.edge_cross)) {
                    c_pos = q.edge_cross;
                } else {
                    const Vec c_blend = scale(add(c_avg, q.edge_cross), 0.5);
                    if (fan_ok(c_blend)) c_pos = c_blend;
                }
            }
            require(raw_verts.size() < opt.max_vertices,
                    "Surface Nets vertex count exceeds max_vertices");
            const std::uint32_t c_vid = static_cast<std::uint32_t>(raw_verts.size());
            raw_verts.push_back(c_pos);
            raw_support.push_back(0.25 * (raw_support[q.v[0]] + raw_support[q.v[1]] +
                                          raw_support[q.v[2]] + raw_support[q.v[3]]));
            require(raw_faces.size() + np <= opt.max_faces, "Surface Nets face count exceeds max_faces");
            for (std::size_t t = 0; t < np; ++t) {
                const std::uint32_t a = poly[t];
                const std::uint32_t b = poly[(t + 1) % np];
                if (tri_ok(c_vid, a, b)) raw_faces.push_back({c_vid, a, b});
            }
        }
    }

    require(!raw_faces.empty(), "Surface Nets extracted an empty surface");

    // Compact unreferenced vertices.
    std::vector<std::uint32_t> remap(raw_verts.size(), kAbsent32);
    ExtractedSurface out;
    out.mesh.vertices.reserve(raw_verts.size());
    out.observed_support.reserve(raw_verts.size());
    out.mesh.faces.resize(raw_faces.size());
    std::uint32_t* rmp = remap.data();
    const Vec* rvp = raw_verts.data();
    const double* rsp = raw_support.data();
    const Face* rfp = raw_faces.data();
    Face* ofp = out.mesh.faces.data();
    const std::size_t n_rf = raw_faces.size();
    for (std::size_t fi = 0; fi < n_rf; ++fi) {
        const Face& f = rfp[fi];
        Face nf{};
        for (int k = 0; k < 3; ++k) {
            const std::size_t old_v = f[static_cast<std::size_t>(k)];
            std::uint32_t nv_id = rmp[old_v];
            if (nv_id == kAbsent32) {
                nv_id = static_cast<std::uint32_t>(out.mesh.vertices.size());
                rmp[old_v] = nv_id;
                out.mesh.vertices.push_back(rvp[old_v]);
                out.observed_support.push_back(rsp[old_v]);
            }
            nf[static_cast<std::size_t>(k)] = nv_id;
        }
        ofp[fi] = nf;
    }

    // Split any remaining non-manifold vertex fans (bowtie vertices) so every vertex has one fan.
    split_bowtie_vertices(out.mesh, nullptr, &out.observed_support, opt.max_vertices, &sn_pool);

    // Optional connected-component speck filtering (always keeps at least the largest component).
    if (opt.min_component_faces > 0 || opt.min_component_fraction > 0.0) {
        auto comps = split_components(out.mesh);
        if (comps.size() > 1) {
            std::size_t max_f = 0;
            std::size_t largest_ci = 0;
            for (std::size_t ci = 0; ci < comps.size(); ++ci) {
                if (comps[ci].mesh.faces.size() > max_f) {
                    max_f = comps[ci].mesh.faces.size();
                    largest_ci = ci;
                }
            }
            const std::size_t frac_cut = static_cast<std::size_t>(
                std::ceil(opt.min_component_fraction * static_cast<double>(max_f)));
            const std::size_t cutoff = std::max(opt.min_component_faces, frac_cut);
            std::size_t kept = 0;
            for (const auto& c : comps) {
                if (c.mesh.faces.size() >= cutoff) ++kept;
            }
            if (kept < comps.size()) {
                Mesh filtered_mesh;
                std::vector<double> filtered_support;
                for (std::size_t ci = 0; ci < comps.size(); ++ci) {
                    const auto& c = comps[ci];
                    const bool keep = (kept == 0) ? (ci == largest_ci) : (c.mesh.faces.size() >= cutoff);
                    if (!keep) continue;
                    const std::size_t v_base = filtered_mesh.vertices.size();
                    filtered_mesh.vertices.insert(filtered_mesh.vertices.end(),
                                                    c.mesh.vertices.begin(), c.mesh.vertices.end());
                    for (std::size_t ov : c.orig_vertices) {
                        filtered_support.push_back(out.observed_support[ov]);
                    }
                    for (const auto& f : c.mesh.faces) {
                        filtered_mesh.faces.push_back({v_base + f[0], v_base + f[1], v_base + f[2]});
                    }
                }
                out.mesh = std::move(filtered_mesh);
                out.observed_support = std::move(filtered_support);
            }
        }
    }

    out.normals = compute_smooth_normals(out.mesh, opt.normal_smooth_passes, &src_field, &geometry, &sn_pool);
    return out;
}

namespace {

double tri_rel_stretch_parts(const Vec& q0, const Vec& q1, const Vec& q2,
                             const Vec& c0, const Vec& c1, const Vec& c2,
                             double& s_maj, double& s_min_inv) noexcept {
    const Vec e1 = sub(q1, q0);
    const Vec e2 = sub(q2, q0);
    const double x1 = norm(e1);
    if (!(x1 > 1e-12 && std::isfinite(x1))) {
        s_maj = 1.0;
        s_min_inv = 1.0;
        return 1.0;
    }
    const Vec u0 = scale(e1, 1.0 / x1);
    const Vec qn = cross(e1, e2);
    const double qn_len = norm(qn);
    if (!(qn_len > 1e-24 && std::isfinite(qn_len))) {
        s_maj = 1.0;
        s_min_inv = 1.0;
        return 1.0;
    }
    const Vec n0 = scale(qn, 1.0 / qn_len);
    const Vec v0 = cross(n0, u0);
    const double x2 = dot(e2, u0);
    const double y2 = dot(e2, v0);
    if (!(std::abs(y2) > 1e-12 && std::isfinite(y2))) {
        s_maj = 1.0;
        s_min_inv = 1.0;
        return 1.0;
    }
    const Vec d1 = sub(c1, c0);
    const Vec d2 = sub(c2, c0);
    const Vec gu = scale(d1, 1.0 / x1);
    const Vec gv = scale(sub(d2, scale(gu, x2)), 1.0 / y2);
    const double g00 = dot(gu, gu);
    const double g01 = dot(gu, gv);
    const double g11 = dot(gv, gv);
    const double det_g = norm(cross(gu, gv));
    s_maj = std::sqrt(std::max(0.0, 0.5 * (g00 + g11 + std::hypot(g00 - g11, 2.0 * g01))));
    const double s_min = (s_maj > 1e-30 && std::isfinite(s_maj)) ? det_g / s_maj : 0.0;
    s_min_inv = (s_min > 1e-30 && std::isfinite(s_min)) ? (1.0 / s_min) : std::numeric_limits<double>::infinity();
    return std::max(s_maj, s_min_inv);
}

}  // namespace

static SheetLockReport lock_mesh_impl(Mesh& mesh, std::vector<Vec>& normals,
                                   const Array& field, const Geometry& field_geometry,
                                   double sheet_step, const SheetEvidence& evidence,
                                   const SheetLockOptions& opt,
                                   const std::optional<TurnOptions>& turn,
                                   std::optional<double> target_level,
                                   recto_edges::Report* recto) {
    validate_field_array(field, {}, field_geometry);
    require_arg(std::isfinite(sheet_step) && sheet_step > 0.0, "sheet_step must be positive");
    require_arg(opt.surface_side == "mid" || opt.surface_side == "recto" || opt.surface_side == "verso",
                "surface_side must be mid, recto or verso");
    require_arg(std::isfinite(opt.anti_fold_min_cos) && opt.anti_fold_min_cos >= 0.0 &&
                    opt.anti_fold_min_cos <= 0.99,
                "anti_fold_min_cos must be in [0, 0.99]");
    require_arg(opt.mesh_max_stretch == 0.0 ||
                    (std::isfinite(opt.mesh_max_stretch) && opt.mesh_max_stretch >= 1.05 &&
                     opt.mesh_max_stretch <= 10.0),
                "mesh_max_stretch must be 0 or in [1.05, 10.0]");
    if (turn) validate_turn_opts(*turn);
    if (target_level) require_arg(std::isfinite(*target_level), "target_level must be finite");
    const std::optional<double> target_base =
        (target_level && turn) ? std::optional<double>(turn_level(*target_level, *turn)) : target_level;

    const std::size_t nv = mesh.vertices.size();
    require_arg(normals.size() == nv, "normals size must match mesh vertex count");
    SheetLockReport report;
    report.vertices_total = nv;
    report.surface_side = opt.surface_side;
    if (!opt.enabled || nv == 0) return report;

    const double gpu_ds = [&]() {
        double step_v = 1.0;
        if (evidence.ct != nullptr || !evidence.ct_path.empty()) {
            const auto& sp = evidence.ct_geometry.spacing;
            step_v = 0.5 * std::min({sp[0], sp[1], sp[2]});
        }
        return std::max(step_v, 1e-3);
    }();
    const bool gpu_shift_measurable =
        std::min(opt.max_shift_um, opt.max_shift_sheets * 100.0) >= 2.5 * gpu_ds && opt.max_shift_sheets >= 0.05;
    if (!opt.cuda_surface.empty() && !turn && evidence.fibres.empty() && gpu_shift_measurable) {
        // Support both resident arrays and on-disk CT/prob volumes via tight mesh-AABB crop!
        constexpr std::size_t kMaxGpuVolVoxels = 256'000'000;
        Array ct_crop, pr_crop;
        Geometry ct_geo_eff = evidence.ct_geometry;
        Geometry pr_geo_eff = evidence.surface_prob_geometry;
        const Array* ct_ptr = evidence.ct;
        const Array* pr_ptr = evidence.surface_prob;
        bool gpu_vol_ok = true;

        auto crop_disk_for_gpu = [&](const Path& vpath, const Geometry& vgeo, ZarrCache* zcache,
                                     Array& out_arr, Geometry& out_geo) -> bool {
            const auto dims = zcache ? zcache->shape() : array_shape(vpath);
            if (dims.size() != 3 || dims[0] < 2 || dims[1] < 2 || dims[2] < 2) return false;
            Vec lo_p{std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::infinity()};
            Vec hi_p{-std::numeric_limits<double>::infinity(),
                     -std::numeric_limits<double>::infinity(),
                     -std::numeric_limits<double>::infinity()};
            for (const Vec& p : mesh.vertices) {
                for (std::size_t d = 0; d < 3; ++d) {
                    if (p[d] < lo_p[d]) lo_p[d] = p[d];
                    if (p[d] > hi_p[d]) hi_p[d] = p[d];
                }
            }
            const double pad = opt.max_shift_um +
                               4.0 * std::max({vgeo.spacing[0], vgeo.spacing[1], vgeo.spacing[2]});
            auto axis_bounds = [&](std::size_t xyz_axis, std::size_t dim_n) -> std::pair<std::size_t, std::size_t> {
                const double f0 = (lo_p[xyz_axis] - pad - vgeo.origin[xyz_axis]) / vgeo.spacing[xyz_axis];
                const double f1 = (hi_p[xyz_axis] + pad - vgeo.origin[xyz_axis]) / vgeo.spacing[xyz_axis];
                const long i0 = std::clamp<long>(static_cast<long>(std::floor(f0)), 0L, static_cast<long>(dim_n) - 2L);
                const long i1 = std::clamp<long>(static_cast<long>(std::ceil(f1)) + 1L, i0 + 2L, static_cast<long>(dim_n));
                return {static_cast<std::size_t>(i0), static_cast<std::size_t>(i1)};
            };
            const auto [x0, x1] = axis_bounds(0, dims[2]);
            const auto [y0, y1] = axis_bounds(1, dims[1]);
            const auto [z0, z1] = axis_bounds(2, dims[0]);
            const std::size_t sz = z1 - z0, sy = y1 - y0, sx = x1 - x0;
            if (sz > kMaxGpuVolVoxels / std::max<std::size_t>(1, sy) ||
                sz * sy > kMaxGpuVolVoxels / std::max<std::size_t>(1, sx)) {
                return false;
            }
            out_arr = zcache ? zcache->crop(Shape{z0, y0, x0}, Shape{z1, y1, x1})
                             : load_crop(vpath, Shape{z0, y0, x0}, Shape{z1, y1, x1});
            out_geo = vgeo;
            out_geo.origin[0] += static_cast<double>(x0) * vgeo.spacing[0];
            out_geo.origin[1] += static_cast<double>(y0) * vgeo.spacing[1];
            out_geo.origin[2] += static_cast<double>(z0) * vgeo.spacing[2];
            return true;
        };

        if (!ct_ptr && !evidence.ct_path.empty()) {
            if (crop_disk_for_gpu(evidence.ct_path, evidence.ct_geometry, evidence.ct_cache, ct_crop, ct_geo_eff)) {
                ct_ptr = &ct_crop;
            } else {
                gpu_vol_ok = false;
            }
        }
        if (gpu_vol_ok && !pr_ptr && !evidence.surface_prob_path.empty()) {
            if (crop_disk_for_gpu(evidence.surface_prob_path, evidence.surface_prob_geometry,
                                  evidence.surface_prob_cache, pr_crop, pr_geo_eff)) {
                pr_ptr = &pr_crop;
            } else {
                gpu_vol_ok = false;
            }
        }

        if (gpu_vol_ok) {
            detail::SurfaceCudaPlugin plugin(opt.cuda_surface);
            require(plugin.sheet_lock != nullptr, "GPU surface plugin missing wf_cuda_sheet_lock_v1");
            const std::size_t nf = mesh.faces.size();
            std::vector<double> h_verts(nv * 3), h_norms(nv * 3);
            std::vector<std::int32_t> h_faces(nf * 3);
            for (std::size_t i = 0; i < nv; ++i) {
                h_verts[3 * i + 0] = mesh.vertices[i][0];
                h_verts[3 * i + 1] = mesh.vertices[i][1];
                h_verts[3 * i + 2] = mesh.vertices[i][2];
                h_norms[3 * i + 0] = normals[i][0];
                h_norms[3 * i + 1] = normals[i][1];
                h_norms[3 * i + 2] = normals[i][2];
            }
            for (std::size_t fi = 0; fi < nf; ++fi) {
                h_faces[3 * fi + 0] = static_cast<std::int32_t>(mesh.faces[fi][0]);
                h_faces[3 * fi + 1] = static_cast<std::int32_t>(mesh.faces[fi][1]);
                h_faces[3 * fi + 2] = static_cast<std::int32_t>(mesh.faces[fi][2]);
            }
            wf_cuda_sheet_lock_in_v1 in{};
            in.struct_size = sizeof(in);
            in.device = -1;
            in.nv = nv;
            in.nf = nf;
            in.vertices = h_verts.data();
            in.normals = h_norms.data();
            in.faces = h_faces.data();
            in.f_nz = field.shape[0]; in.f_ny = field.shape[1]; in.f_nx = field.shape[2];
            in.field = field.data.data();
            for (int d = 0; d < 3; ++d) {
                in.f_origin[d] = field_geometry.origin[d];
                in.f_spacing[d] = field_geometry.spacing[d];
            }
            in.sheet_step = sheet_step;
            if (ct_ptr && ct_ptr->shape.size() == 3) {
                in.ct_nz = ct_ptr->shape[0]; in.ct_ny = ct_ptr->shape[1]; in.ct_nx = ct_ptr->shape[2];
                in.ct = ct_ptr->data.data();
                for (int d = 0; d < 3; ++d) {
                    in.ct_origin[d] = ct_geo_eff.origin[d];
                    in.ct_spacing[d] = ct_geo_eff.spacing[d];
                }
            }
            if (pr_ptr && pr_ptr->shape.size() == 3) {
                in.pr_nz = pr_ptr->shape[0];
                in.pr_ny = pr_ptr->shape[1];
                in.pr_nx = pr_ptr->shape[2];
                in.prob = pr_ptr->data.data();
                for (int d = 0; d < 3; ++d) {
                    in.pr_origin[d] = pr_geo_eff.origin[d];
                    in.pr_spacing[d] = pr_geo_eff.spacing[d];
                }
            }
            in.max_shift_sheets = opt.max_shift_sheets;
            in.max_shift_um = opt.max_shift_um;
            in.min_pitch_um = opt.min_pitch_um;
            in.max_pitch_um = opt.max_pitch_um;
            in.ct_sigma_um = opt.ct_sigma_um;
            in.sample_step_um = opt.sample_step_um;
            in.ct_weight = opt.ct_weight;
            in.prob_weight = opt.prob_weight;
            in.smoothness = opt.smoothness;
            in.huber_um = opt.huber_um;
            in.irls_iterations = static_cast<std::uint32_t>(opt.irls_iterations);
            in.anchor_weight = opt.anchor_weight;
            in.side_offset_um = opt.side_offset_um;
            in.anti_fold_min_cos = opt.anti_fold_min_cos;
            in.mesh_max_stretch = opt.mesh_max_stretch;
            in.has_target_level = target_base.has_value() ? 1u : 0u;
            in.target_level = target_base.value_or(0.0);

            std::vector<double> out_v(nv * 3), out_n(nv * 3), out_s(nv), out_gain(nv);
            std::vector<std::uint8_t> out_hit(nv), out_clamped(nv);
            wf_cuda_sheet_lock_out_v1 gout{};
            gout.struct_size = sizeof(gout);
            gout.out_vertices = out_v.data();
            gout.out_normals = out_n.data();
            gout.out_shifts = out_s.data();
            gout.out_ct_gain = out_gain.data();
            gout.out_ct_hit = out_hit.data();
            gout.out_clamped = out_clamped.data();
            char err[512]{};
            if (plugin.sheet_lock(&in, &gout, err, sizeof(err)) != 0) {
                err[sizeof(err) - 1] = '\0';
                throw std::runtime_error(std::string("GPU sheet_lock failed: ") + err);
            }
            std::vector<double> abs_shifts(nv);
            double gain_sum = 0.0;
            std::size_t gain_cnt = 0;
            for (std::size_t i = 0; i < nv; ++i) {
                mesh.vertices[i] = {out_v[3 * i + 0], out_v[3 * i + 1], out_v[3 * i + 2]};
                normals[i] = {out_n[3 * i + 0], out_n[3 * i + 1], out_n[3 * i + 2]};
                abs_shifts[i] = std::abs(out_s[i]);
                if (out_clamped[i]) ++report.vertices_clamped;
                if (out_hit[i]) {
                    ++report.vertices_ct_locked;
                    gain_sum += out_gain[i];
                    ++gain_cnt;
                }
            }
            report.max_abs_delta_sheets = gout.max_abs_delta_sheets;
            report.shift_um_median = percentile(abs_shifts, 0.5);
            report.shift_um_p95 = percentile(abs_shifts, 0.95);
            report.shift_um_max = abs_shifts.empty() ? 0.0 : *std::max_element(abs_shifts.begin(), abs_shifts.end());
            report.ct_gain_mean = gain_cnt > 0 ? (gain_sum / static_cast<double>(gain_cnt)) : 0.0;
            return report;
        }
    }

    BrickSampler ct(evidence.ct, evidence.ct_path, evidence.ct_geometry, evidence.ct_cache);
    BrickSampler prob(evidence.surface_prob, evidence.surface_prob_path, evidence.surface_prob_geometry,
                      evidence.surface_prob_cache);
    const double min_field_sp = std::min({field_geometry.spacing[0], field_geometry.spacing[1], field_geometry.spacing[2]});
    const double min_ct_sp = ct.valid()
        ? std::min({ct.geometry().spacing[0], ct.geometry().spacing[1], ct.geometry().spacing[2]})
        : min_field_sp;
    const double ds = opt.sample_step_um > 0.0 ? opt.sample_step_um : 0.5 * min_ct_sp;
    const double fibre_radius = opt.fibre_lateral_radius_um > 0.0
                                    ? opt.fibre_lateral_radius_um
                                    : 2.5 * min_field_sp;

    // Spatial hash of fibre samples (subdividing long segments so none are missed).
    FlatGrid<FibrePointSample> fibre_grid(std::max(fibre_radius, ds));
    const double max_seg_step = 0.5 * std::max(fibre_radius, ds);
    for (const auto& line : evidence.fibres) {
        if (line.points_um.empty()) continue;
        fibre_grid.insert(line.points_um.front(), {line.points_um.front(), line.family});
        for (std::size_t i = 1; i < line.points_um.size(); ++i) {
            const Vec& a = line.points_um[i - 1];
            const Vec& b = line.points_um[i];
            const double len = norm(sub(b, a));
            const int divs = std::max(1, static_cast<int>(std::ceil(len / max_seg_step)));
            for (int d = 1; d <= divs; ++d) {
                const double t = static_cast<double>(d) / static_cast<double>(divs);
                const Vec q = add(a, scale(sub(b, a), t));
                fibre_grid.insert(q, {q, line.family});
            }
        }
    }

    std::vector<double> s_lo(nv, 0.0), s_hi(nv, 0.0);
    std::vector<double> target(nv, 0.0), obs_w(nv, 0.0);
    std::vector<std::uint8_t> ct_hit(nv, 0), fib_hit(nv, 0), peak_clamped(nv, 0);
    std::vector<std::uint8_t> ct_attempted(nv, 0), ct_measured(nv, 0);
    std::vector<double> ct_gain(nv, 0.0);
    const bool guard = recto && recto->guarded;
    std::vector<double> thickness(recto ? nv : 0), gap(recto ? nv : 0);
    std::vector<std::uint8_t> outside(recto ? nv : 0), conflicts(recto ? nv : 0);
    std::vector<double> hv_diff(nv, std::numeric_limits<double>::quiet_NaN());
    const double fibre_r2 = fibre_radius * fibre_radius;
    report.surface_side = opt.surface_side;

    detail::ScopedPool lk_pool;

    const double min_scan_half_um = std::max(3.5 * ds, 2.0 * opt.ct_sigma_um);
    GaussianKernelLut g_lut;
    const std::size_t max_scan_pts =
        static_cast<std::size_t>(std::ceil(2.0 * std::max(opt.max_shift_um, min_scan_half_um) / std::max(ds, 1e-6))) + 16;
    g_lut.build(ds, opt.ct_sigma_um, std::max<std::size_t>(128, max_scan_pts));

    lk_pool.parallel_chunks(nv, 512, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
        BrickSampler::ReaderState ct_state, pr_state;
        ProfileScratch prof_sc;
        std::vector<double> d_v, d_h;
        for (std::size_t i = beg; i < end; ++i) {
            const Vec& p0 = mesh.vertices[i];
            const Vec n = normalize_or(normals[i], {0.0, 0.0, 1.0});
            const double pitch = find_local_pitch(field, field_geometry, sheet_step, p0,
                                                  opt.min_pitch_um, opt.max_pitch_um);
            const double s_max = std::min(opt.max_shift_um, opt.max_shift_sheets * pitch);
            double lo = 0.0, hi = 0.0;
            find_contiguous_bounds(field, field_geometry, sheet_step, p0, n, s_max, ds,
                                   opt.max_shift_sheets, turn, target_base, lo, hi);
            s_lo[i] = lo;
            s_hi[i] = hi;
            if (hi - lo < 1e-9) continue;

            if (recto) {
                // E16. Keep both edges on a single normal and use the field only to
                // orient the profile and limit travel. A fibre maximum lies inside
                // the material and must not replace either density edge.
                ct_attempted[i] = 1;
                s_lo[i] = s_hi[i] = 0;
                double value = 0;
                Vec grad{};
                if (!sample_field_grad(field, field_geometry, p0, value, grad)) continue;
                const double alignment = dot(grad, n);
                if (!(std::abs(alignment) > 1e-12)) continue;
                const double sign = alignment > 0 ? 1.0 : -1.0;
                recto_edges::Profile profile{};
                bool complete = true;
                for (std::size_t j = 0; j < profile.size(); ++j) {
                    const double d = (static_cast<double>(j) - 15.0) * sign * min_ct_sp;
                    if (!ct.sample(add(p0, scale(n, d)), ct_state, profile[j])) {
                        complete = false;
                        break;
                    }
                }
                if (!complete) continue;
                ct_measured[i] = 1;
                const auto pair = recto_edges::measure(profile, recto->threshold);
                if (!pair) continue;
                const double r = pair->recto * min_ct_sp, v = pair->verso * min_ct_sp;
                thickness[i] = v - r;
                gap[i] = pair->gap_lower_bound * min_ct_sp;
                if (!fibre_grid.empty() && opt.fibre_weight > 0) {
                    d_h.clear();
                    d_v.clear();
                    fibre_grid.query_box(p0, std::hypot(fibre_radius, std::max(std::abs(r), std::abs(v))),
                                         [&](const FibrePointSample& sp) {
                        const Vec rel = sub(sp.pos, p0);
                        const double dn = dot(rel, n);
                        if (sign * dn < r || sign * dn > v || norm2(sub(rel, scale(n, dn))) > fibre_r2) return;
                        (sp.family == 0 ? d_v : d_h).push_back(dn);
                    });
                    if (!d_h.empty() && !d_v.empty()) {
                        hv_diff[i] = median_inplace(d_h) - median_inplace(d_v);
                        conflicts[i] = sign * hv_diff[i] > 0.5 * min_ct_sp;
                    }
                }
                // E17. Reject conflicts, gaps and movements past the selected edge.
                // This interval also constrains every later IRLS and anti-fold update.
                double shift = std::clamp(sign * r, lo, hi);
                outside[i] = !pair->contains_origin;
                if (guard) {
                    if (conflicts[i] || outside[i]) continue;
                    // Check the segment at quarter-voxel spacing. Stay above the
                    // threshold until the final edge transition. A second bright
                    // run, even inside the allowed phase window, is a different band.
                    const int steps = std::max(1, static_cast<int>(std::ceil(4 * std::abs(shift) / min_ct_sp)));
                    double prev = 0, intensity = 0;
                    for (int j = 1; j <= steps; ++j) {
                        const double t = (static_cast<double>(j) / steps) * shift;
                        if (!ct.sample(add(p0, scale(n, t)), ct_state, intensity) || intensity < recto->threshold) break;
                        prev = t;
                    }
                    shift = prev;
                }
                s_lo[i] = std::min(0.0, shift);
                s_hi[i] = std::max(0.0, shift);
                peak_clamped[i] = shift != sign * r;
                target[i] = shift;
                obs_w[i] = opt.ct_weight;
                ct_hit[i] = 1;
                fib_hit[i] = std::isfinite(hv_diff[i]);
                continue;
            }
            // Decouple CT profile measurement window from the applied shift clamp so a
            // strict displacement bound (e.g. 0.005 turns) still samples >= 3 CT points.
            const double scan_sheets = std::max(opt.max_shift_sheets, 0.35);
            const double s_scan_max = std::max(s_max, std::min(0.35 * pitch, min_scan_half_um));
            double scan_lo = lo, scan_hi = hi;
            if (scan_hi - scan_lo < 2.5 * ds && s_scan_max > s_max) {
                find_contiguous_bounds(field, field_geometry, sheet_step, p0, n, s_scan_max, ds,
                                       scan_sheets, turn, target_base, scan_lo, scan_hi);
            }
            if (ct.valid() || prob.valid()) ct_attempted[i] = 1;
            PeakEstimate pk =
                scan_normal_profile_fast(p0, n, scan_lo, scan_hi, ds, ct, ct_state, prob, pr_state, opt, g_lut, prof_sc);
            if (pk.measured) ct_measured[i] = 1;
            if (pk.valid) {
                const double clamped_shift = std::clamp(pk.shift_um, lo, hi);
                pk.clamped = pk.clamped || (clamped_shift != pk.shift_um);
                pk.shift_um = clamped_shift;
                if (ct.valid()) {
                    double c0 = 0.0, c1 = 0.0;
                    if (ct.sample(p0, ct_state, c0) && ct.sample(add(p0, scale(n, pk.shift_um)), ct_state, c1)) {
                        pk.gain = c1 - c0;
                    }
                }
                ct_hit[i] = 1;
                peak_clamped[i] = pk.clamped ? 1 : 0;
                ct_gain[i] = pk.gain;
            }

            bool has_fib = false;
            double fib_shift = 0.0;
            if (!fibre_grid.empty() && opt.fibre_weight > 0.0) {
                d_v.clear();
                d_h.clear();
                const double query_r = std::hypot(fibre_radius, s_max);
                fibre_grid.query_box(p0, query_r, [&](const FibrePointSample& sp) {
                    const Vec rel = sub(sp.pos, p0);
                    const double dn = dot(rel, n);
                    if (dn < lo || dn > hi) return;
                    const Vec lat = sub(rel, scale(n, dn));
                    if (norm2(lat) > fibre_r2) return;
                    if (sp.family == 0) d_v.push_back(dn);
                    else d_h.push_back(dn);
                });
                // Standard Herculaneum papyrus anatomy:
                //   recto (written inner face, toward umbilicus) = horizontal/circumferential fibres (H, family == 1)
                //   verso (outer back face)                      = vertical/axial fibres (V, family == 0)
                const bool has_h = !d_h.empty();
                const bool has_v = !d_v.empty();
                const double med_h = has_h ? median_inplace(d_h) : 0.0;
                const double med_v = has_v ? median_inplace(d_v) : 0.0;
                if (has_h && has_v) hv_diff[i] = med_h - med_v;
                if (opt.surface_side == "recto" && has_h) {
                    fib_shift = med_h;
                    has_fib = true;
                } else if (opt.surface_side == "verso" && has_v) {
                    fib_shift = med_v;
                    has_fib = true;
                } else if (opt.surface_side == "mid") {
                    if (has_v && has_h) {
                        fib_shift = 0.5 * (med_v + med_h);
                        has_fib = true;
                    } else if (has_v) {
                        fib_shift = med_v;
                        has_fib = true;
                    } else if (has_h) {
                        fib_shift = med_h;
                        has_fib = true;
                    }
                }
                if (has_fib) fib_hit[i] = 1;
            }

            double w_sum = 0.0;
            double t_sum = 0.0;
            const bool side_fibre_priority = (opt.surface_side != "mid" && has_fib);
            if (pk.valid && !side_fibre_priority) {
                const double w_cp = (ct.valid() ? opt.ct_weight : 0.0) +
                                    (prob.valid() ? opt.prob_weight : 0.0);
                if (w_cp > 0.0) {
                    t_sum += w_cp * pk.shift_um;
                    w_sum += w_cp;
                }
            }
            if (has_fib) {
                t_sum += opt.fibre_weight * fib_shift;
                w_sum += opt.fibre_weight;
            }
            if (w_sum > 0.0) {
                target[i] = std::clamp(t_sum / w_sum + opt.side_offset_um, lo, hi);
                obs_w[i] = w_sum;
            } else if (opt.side_offset_um != 0.0) {
                target[i] = std::clamp(opt.side_offset_um, lo, hi);
                obs_w[i] = opt.anchor_weight;
            }
        }
    });

    // Build unique mesh edges via 1-pass counting sort by u < v.
    std::vector<std::array<std::size_t, 2>> edges;
    {
        const std::size_t nf = mesh.faces.size();
        const Face* fp = mesh.faces.data();
        std::vector<std::uint32_t> u_ptr(nv + 1, 0);
        std::uint32_t* upp = u_ptr.data();
        for (std::size_t fi = 0; fi < nf; ++fi) {
            const Face& f = fp[fi];
            ++upp[(f[0] < f[1] ? f[0] : f[1]) + 1];
            ++upp[(f[1] < f[2] ? f[1] : f[2]) + 1];
            ++upp[(f[2] < f[0] ? f[2] : f[0]) + 1];
        }
        for (std::size_t i = 0; i < nv; ++i) upp[i + 1] += upp[i];
        std::vector<std::uint32_t> u_cur(u_ptr.begin(), u_ptr.begin() + static_cast<std::ptrdiff_t>(nv));
        std::uint32_t* ucp = u_cur.data();
        std::vector<std::uint32_t> v_list(upp[nv]);
        std::uint32_t* vlp = v_list.data();
        for (std::size_t fi = 0; fi < nf; ++fi) {
            const Face& f = fp[fi];
            auto add_e = [&](std::size_t a, std::size_t b) {
                const std::size_t u = a < b ? a : b;
                const std::size_t v = a < b ? b : a;
                vlp[ucp[u]++] = static_cast<std::uint32_t>(v);
            };
            add_e(f[0], f[1]);
            add_e(f[1], f[2]);
            add_e(f[2], f[0]);
        }
        edges.reserve(nf * 3 / 2 + nv);
        for (std::size_t u = 0; u < nv; ++u) {
            const std::uint32_t b = upp[u], e = upp[u + 1];
            if (e - b > 1) std::sort(vlp + b, vlp + e);
            std::uint32_t prev = kAbsent32;
            for (std::uint32_t p = b; p < e; ++p) {
                if (vlp[p] != prev) {
                    prev = vlp[p];
                    edges.push_back({u, static_cast<std::size_t>(prev)});
                }
            }
        }
    }

    if (recto) {
        std::vector<double> widths, gaps;
        std::vector<std::size_t> degree(nv), incidence(nv);
        for (const auto& e : edges) {
            ++degree[e[0]];
            ++degree[e[1]];
        }
        for (const auto& face : mesh.faces) for (auto i : face) ++incidence[i];
        for (std::size_t i = 0; i < nv; ++i) {
            if (thickness[i] > 0) {
                widths.push_back(thickness[i]);
                gaps.push_back(gap[i]);
            }
            recto->outside += outside[i];
            recto->hv_conflicts += conflicts[i];
            if (guard && degree[i] != incidence[i]) {
                ++recto->perimeter;
                s_lo[i] = s_hi[i] = target[i] = obs_w[i] = 0;
                ct_hit[i] = fib_hit[i] = 0;
            }
        }
        recto->pairs = widths.size();
        if (!widths.empty()) {
            recto->thickness_median_um = percentile(widths, 0.5);
            recto->gap_lower_median_um = percentile(gaps, 0.5);
        }
    }
    std::vector<double> edge_w(edges.size(), 1.0);
    if (!edges.empty()) {
        const std::size_t ne = edges.size();
        std::vector<double> elen(ne);
        const auto* ep = edges.data();
        const Vec* vp = mesh.vertices.data();
        double* elp = elen.data();
        lk_pool.parallel_chunks(ne, 8192, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
            for (std::size_t e = beg; e < end; ++e) {
                elp[e] = std::max(norm(sub(vp[ep[e][1]], vp[ep[e][0]])), 1e-6);
            }
        });
        double sum_len = 0.0;
        for (std::size_t e = 0; e < ne; ++e) sum_len += elp[e];
        const double mean_len = sum_len / static_cast<double>(ne);
        double* ewp = edge_w.data();
        for (std::size_t e = 0; e < ne; ++e) ewp[e] = std::clamp(mean_len / elp[e], 0.1, 10.0);
    }

    std::vector<double> s_sol(nv, 0.0);
    const std::size_t irls_passes = std::max<std::size_t>(1, opt.irls_iterations);
    const std::size_t ne = edges.size();

    // Build strictly lower (j < i) and strictly upper (j > i) CSR once for zero-barrier Eisenstat SSOR-PCG!
    // Eisenstat's trick cuts work in half (ZERO separate SpMV, ZERO thread barriers, immune to OS preemption!).
    std::vector<std::uint32_t> lo_ptr(nv + 1, 0), hi_ptr(nv + 1, 0);
    for (std::size_t e = 0; e < ne; ++e) {
        const auto a = static_cast<std::uint32_t>(edges[e][0]); // a < b guaranteed
        const auto b = static_cast<std::uint32_t>(edges[e][1]);
        ++hi_ptr[a + 1];
        ++lo_ptr[b + 1];
    }
    for (std::size_t i = 0; i < nv; ++i) {
        lo_ptr[i + 1] += lo_ptr[i];
        hi_ptr[i + 1] += hi_ptr[i];
    }
    std::vector<std::uint32_t> lo_col(lo_ptr[nv]), lo_eid(lo_ptr[nv]);
    std::vector<std::uint32_t> hi_col(hi_ptr[nv]), hi_eid(hi_ptr[nv]);
    {
        std::vector<std::uint32_t> lcur(lo_ptr.begin(), lo_ptr.begin() + static_cast<std::ptrdiff_t>(nv));
        std::vector<std::uint32_t> hcur(hi_ptr.begin(), hi_ptr.begin() + static_cast<std::ptrdiff_t>(nv));
        for (std::size_t e = 0; e < ne; ++e) {
            const auto a = static_cast<std::uint32_t>(edges[e][0]);
            const auto b = static_cast<std::uint32_t>(edges[e][1]);
            const auto eid = static_cast<std::uint32_t>(e);
            const std::uint32_t ph = hcur[a]++;
            const std::uint32_t pl = lcur[b]++;
            hi_col[ph] = b; hi_eid[ph] = eid;
            lo_col[pl] = a; lo_eid[pl] = eid;
        }
    }

    // Lazy fallback direct / AMG solvers (only constructed if Eisenstat SSOR-PCG exceeds 64 iterations,
    // e.g. large unobserved holes with zero CT/prob/fibre support).
    bool fallback_ready = false;
    bool use_direct = false;
    detail::SymbolicCholesky sym;
    detail::RealCholesky chol;
    std::vector<std::size_t> direct_diag_slots;
    std::vector<std::size_t> direct_edge_slots;
    detail::SurfaceAggHierarchy sl_hier;
    detail::ScalarSurfaceAmg sl_amg;
    std::vector<std::array<std::size_t, 2>> sl_edge_slots;
    std::vector<double> sl_vals;

    auto ensure_fallback = [&]() {
        if (fallback_ready) return;
        fallback_ready = true;
        use_direct = try_analyze_direct(sym, nv, edges);
        if (use_direct) {
            chol.prepare(sym, &lk_pool);
            direct_diag_slots.resize(nv);
            direct_edge_slots.resize(ne);
            lk_pool.parallel_chunks(nv, 4096, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
                for (std::size_t i = beg; i < end; ++i) direct_diag_slots[i] = chol.slot_index(i, i);
            });
            lk_pool.parallel_chunks(ne, 4096, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
                for (std::size_t e = beg; e < end; ++e) {
                    direct_edge_slots[e] = chol.slot_index(edges[e][0], edges[e][1]);
                }
            });
        } else {
            sl_hier.build(nv, edges);
            sl_amg.prepare(sl_hier);
            sl_vals.assign(sl_hier.l0_nnz(), 0.0);
            sl_edge_slots.resize(ne);
            for (std::size_t e = 0; e < ne; ++e) {
                sl_edge_slots[e] = {sl_hier.l0_slot(edges[e][0], edges[e][1]),
                                    sl_hier.l0_slot(edges[e][1], edges[e][0])};
            }
        }
    };

    std::vector<double> prev_huber(ne, -1.0);
    std::vector<double> cur_huber(ne, 1.0);
    std::vector<double> eff_w(ne, 0.0);
    std::vector<double> lo_w(lo_ptr[nv], 0.0), hi_w(hi_ptr[nv], 0.0);
    std::vector<double> rhs(nv, 0.0);
    std::vector<double> pcg_diag(nv, 0.0), pcg_inved(nv, 0.0);
    std::vector<double> x_hat(nv, 0.0), b_hat(nv, 0.0), r_hat(nv, 0.0), p_hat(nv, 0.0);
    std::vector<double> e_t(nv, 0.0), e_u(nv, 0.0), ap_hat(nv, 0.0);
    double rhs_norm2 = 0.0;
    for (std::size_t i = 0; i < nv; ++i) {
        rhs[i] = obs_w[i] * target[i];
        rhs_norm2 += rhs[i] * rhs[i];
    }

    for (std::size_t it = 0; it < irls_passes; ++it) {
        bool weights_changed = (it == 0);
        const auto* ep = edges.data();
        const double* ssp = s_sol.data();
        const double* ewp = edge_w.data();
        double* chp = cur_huber.data();
        double* php = prev_huber.data();
        double* efp = eff_w.data();
        for (std::size_t e = 0; e < ne; ++e) {
            double h = 1.0;
            if (it > 0 && opt.huber_um > 0.0) {
                const double diff = std::abs(ssp[ep[e][0]] - ssp[ep[e][1]]);
                if (diff > opt.huber_um) h = opt.huber_um / diff;
            }
            chp[e] = h;
            efp[e] = opt.smoothness * ewp[e] * h;
            if (h != php[e]) weights_changed = true;
        }
        // Exact fixed point: identical Huber weights produce the bit-identical linear system and solution.
        if (!weights_changed) break;
        prev_huber = cur_huber;

        bool solved_pcg = false;
        if (!(rhs_norm2 > 0.0)) {
            std::fill(s_sol.begin(), s_sol.end(), 0.0);
            solved_pcg = true;
        } else {
            // Eisenstat-tricked SSOR-PCG (omega = 1.0):
            // Let E = D + L, A_hat = E^{-1} A E^{-T}.
            // A_hat * p = t + u where t = E^{-T} p, u = E^{-1} (p - D t).
            // Touches each edge ONCE per CG iter (half the work of standard SSOR-PCG, zero barriers!).
            constexpr double kOmega = 1.0;
            constexpr double kInvOmega = 1.0;
            constexpr double kAlphaE = 1.0;
            const std::uint32_t* lp = lo_ptr.data();
            const std::uint32_t* lc = lo_col.data();
            const std::uint32_t* le = lo_eid.data();
            const std::uint32_t* hp = hi_ptr.data();
            const std::uint32_t* hc = hi_col.data();
            const std::uint32_t* he = hi_eid.data();
            double* lwp = lo_w.data();
            double* hwp = hi_w.data();
            double* dp = pcg_diag.data();
            double* iedp = pcg_inved.data();
            double* xhp = x_hat.data();
            double* bhp = b_hat.data();
            double* rhp = r_hat.data();
            double* php_v = p_hat.data();
            double* tp = e_t.data();
            double* up = e_u.data();
            double* ahp = ap_hat.data();
            double* xp = s_sol.data();
            const double* rhsp = rhs.data();
            const double* obsp = obs_w.data();

            double b_hat_norm2 = 0.0;
            for (std::size_t i = 0; i < nv; ++i) {
                double d = obsp[i] + opt.anchor_weight;
                double sb = rhsp[i];
                const std::uint32_t l_end = lp[i + 1];
                for (std::uint32_t k = lp[i]; k < l_end; ++k) {
                    const double w = efp[le[k]];
                    lwp[k] = w;
                    d += w;
                    sb += w * bhp[lc[k]];
                }
                const std::uint32_t h_end = hp[i + 1];
                for (std::uint32_t k = hp[i]; k < h_end; ++k) {
                    const double w = efp[he[k]];
                    hwp[k] = w;
                    d += w;
                }
                dp[i] = d;
                const double ied = (d > 1e-30) ? (kOmega / d) : 0.0;
                iedp[i] = ied;
                const double bh = sb * ied;
                bhp[i] = bh;
                b_hat_norm2 += bh * bh;
            }

            auto apply_a_hat = [&](const double* in_p, double* out_ap) -> double {
                for (std::size_t i = nv; i-- > 0;) {
                    double s = in_p[i];
                    const std::uint32_t h_end = hp[i + 1];
                    for (std::uint32_t k = hp[i]; k < h_end; ++k) s += hwp[k] * tp[hc[k]];
                    tp[i] = s * iedp[i];
                }
                double pAp = 0.0;
                for (std::size_t i = 0; i < nv; ++i) {
                    const double ti = tp[i];
                    double s = in_p[i] - (kAlphaE * dp[i]) * ti;
                    const std::uint32_t l_end = lp[i + 1];
                    for (std::uint32_t k = lp[i]; k < l_end; ++k) s += lwp[k] * up[lc[k]];
                    const double ui = s * iedp[i];
                    up[i] = ui;
                    const double avi = ti + ui;
                    out_ap[i] = avi;
                    pAp += in_p[i] * avi;
                }
                return pAp;
            };

            const double tol2 = 1e-18 * b_hat_norm2;
            double rr = 0.0;
            if (it == 0) {
                std::memset(xhp, 0, nv * sizeof(double));
                std::memcpy(rhp, bhp, nv * sizeof(double));
                rr = b_hat_norm2;
            } else {
                for (std::size_t i = 0; i < nv; ++i) {
                    double s = (kInvOmega * dp[i]) * xp[i];
                    const std::uint32_t h_end = hp[i + 1];
                    for (std::uint32_t k = hp[i]; k < h_end; ++k) s -= hwp[k] * xp[hc[k]];
                    xhp[i] = s;
                }
                (void)apply_a_hat(xhp, ahp);
                for (std::size_t i = 0; i < nv; ++i) {
                    const double ri = bhp[i] - ahp[i];
                    rhp[i] = ri;
                    rr += ri * ri;
                }
            }

            if (rr <= tol2) {
                solved_pcg = true;
            } else if (rr > 0.0 && std::isfinite(rr)) {
                std::memcpy(php_v, rhp, nv * sizeof(double));
                constexpr int kMaxCg = 64;
                for (int cg = 0; cg < kMaxCg; ++cg) {
                    const double pAp = apply_a_hat(php_v, ahp);
                    if (!(pAp > 0.0 && std::isfinite(pAp))) break;
                    const double alpha = rr / pAp;
                    double rr_new = 0.0;
                    for (std::size_t i = 0; i < nv; ++i) {
                        xhp[i] += alpha * php_v[i];
                        const double ri = rhp[i] - alpha * ahp[i];
                        rhp[i] = ri;
                        rr_new += ri * ri;
                    }
                    if (rr_new <= tol2) {
                        solved_pcg = true;
                        break;
                    }
                    if (!(rr_new > 0.0 && std::isfinite(rr_new))) break;
                    const double beta = rr_new / rr;
                    for (std::size_t i = 0; i < nv; ++i) php_v[i] = rhp[i] + beta * php_v[i];
                    rr = rr_new;
                }
                if (solved_pcg) {
                    // Recover x = E^{-T} x_hat in one backward sweep!
                    for (std::size_t i = nv; i-- > 0;) {
                        double s = xhp[i];
                        const std::uint32_t h_end = hp[i + 1];
                        for (std::uint32_t k = hp[i]; k < h_end; ++k) s += hwp[k] * xp[hc[k]];
                        xp[i] = s * iedp[i];
                    }
                }
            }
        }

        if (!solved_pcg) {
            ensure_fallback();
            if (use_direct) {
                chol.clear_values();
                const std::size_t* dslots = direct_diag_slots.data();
                const std::size_t* eslots = direct_edge_slots.data();
                for (std::size_t i = 0; i < nv; ++i) {
                    chol.add_slot(dslots[i], obs_w[i] + opt.anchor_weight);
                }
                for (std::size_t e = 0; e < ne; ++e) {
                    const std::size_t a = ep[e][0];
                    const std::size_t b = ep[e][1];
                    const double w = efp[e];
                    chol.add_slot(dslots[a], w);
                    chol.add_slot(dslots[b], w);
                    chol.add_slot(eslots[e], -w);
                }
                require(chol.factor(), "sheet-lock Cholesky factorization failed");
                chol.solve_into(rhs, s_sol);
            } else {
                std::fill(sl_vals.begin(), sl_vals.end(), 0.0);
                const auto& dslot = sl_hier.levels[0].diag_slot;
                for (std::size_t i = 0; i < nv; ++i) {
                    sl_vals[dslot[i]] = obs_w[i] + opt.anchor_weight;
                }
                for (std::size_t e = 0; e < ne; ++e) {
                    const std::size_t a = ep[e][0];
                    const std::size_t b = ep[e][1];
                    const double w = efp[e];
                    sl_vals[dslot[a]] += w;
                    sl_vals[dslot[b]] += w;
                    if (sl_edge_slots[e][0] != kAbsentSz) sl_vals[sl_edge_slots[e][0]] -= w;
                    if (sl_edge_slots[e][1] != kAbsentSz) sl_vals[sl_edge_slots[e][1]] -= w;
                }
                sl_amg.update_values(sl_vals);
                (void)sl_amg.solve(rhs, s_sol, 1e-9, 400);
            }
        }
    }

    const std::vector<Vec> p0_all = mesh.vertices;
    std::vector<Vec> n_all(nv);
    std::vector<double> w0_all(nv, 0.0), th0_all(nv, 0.0), target_bound_all(nv, opt.max_shift_sheets);
    std::vector<std::uint8_t> has_w0(nv, 0);
    std::vector<std::uint8_t> clamped_flag(nv, 0);
    std::vector<double> s_applied(nv, 0.0);

    lk_pool.parallel_chunks(nv, 2048, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
        for (std::size_t i = beg; i < end; ++i) {
            n_all[i] = normalize_or(normals[i], {0.0, 0.0, 1.0});
            double s = s_sol[i];
            if (!std::isfinite(s)) s = 0.0;
            double clamped_s = std::clamp(s, s_lo[i], s_hi[i]);
            bool was_clamped = (clamped_s != s || peak_clamped[i] != 0);
            double w0 = 0.0;
            if (sample_field_only(field, field_geometry, p0_all[i], w0)) {
                has_w0[i] = 1;
                w0_all[i] = w0;
                th0_all[i] = turn ? turn_angle_raw(p0_all[i], turn->umbilicus) : 0.0;
                const double d0_target = target_base
                                             ? target_sheet_deviation(field, field_geometry, sheet_step,
                                                                      p0_all[i], *target_base, turn)
                                             : 0.0;
                target_bound_all[i] = std::isfinite(d0_target)
                                          ? std::max(opt.max_shift_sheets, std::abs(d0_target))
                                          : opt.max_shift_sheets;
                bool bound_clamped = false;
                clamped_s = clamp_shift_continuous(field, field_geometry, sheet_step,
                                                   p0_all[i], n_all[i], w0, th0_all[i],
                                                   clamped_s, opt.max_shift_sheets, turn,
                                                   target_base, target_bound_all[i], bound_clamped);
                was_clamped = was_clamped || bound_clamped;
            }
            clamped_flag[i] = was_clamped ? 1 : 0;
            s_applied[i] = clamped_s;
            mesh.vertices[i] = add(p0_all[i], scale(n_all[i], clamped_s));
        }
    });
    for (std::uint8_t cf : clamped_flag) report.vertices_clamped += cf;

    // Anti-foldover normal & relative-stretch guard: parallel check with lazy adjacency build!
    if ((opt.anti_fold_min_cos > 0.0 || opt.mesh_max_stretch > 0.0) && !mesh.faces.empty()) {
        const std::size_t nf = mesh.faces.size();
        std::vector<Vec> f_n0(nf);
        std::vector<std::uint8_t> f_valid(nf, 0);
        lk_pool.parallel_chunks(nf, 4096, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
            for (std::size_t fi = beg; fi < end; ++fi) {
                const auto& f = mesh.faces[fi];
                const Vec cr = cross(sub(p0_all[f[1]], p0_all[f[0]]), sub(p0_all[f[2]], p0_all[f[0]]));
                if (norm2(cr) > 1e-24) {
                    f_n0[fi] = normalize_or(cr, {0.0, 0.0, 1.0});
                    f_valid[fi] = 1;
                }
            }
        });
        std::vector<std::uint8_t> face_flag(nf, 0); // bit 1 = bad, bit 2 = shrink
        auto scan_bad_faces = [&](int pass) -> std::size_t {
            const std::size_t nt = std::clamp<std::size_t>(nf / 4096, 1, lk_pool.size());
            std::vector<std::size_t> counts(nt, 0);
            lk_pool.parallel_chunks(nf, 4096, [&](std::size_t tid, std::size_t, std::size_t beg, std::size_t end) {
                std::size_t loc = 0;
                for (std::size_t fi = beg; fi < end; ++fi) {
                    face_flag[fi] = 0;
                    if (!f_valid[fi]) continue;
                    const auto& f = mesh.faces[fi];
                    const Vec& q0 = p0_all[f[0]];
                    const Vec& q1 = p0_all[f[1]];
                    const Vec& q2 = p0_all[f[2]];
                    const Vec& c0 = mesh.vertices[f[0]];
                    const Vec& c1 = mesh.vertices[f[1]];
                    const Vec& c2 = mesh.vertices[f[2]];
                    bool face_bad = false;
                    bool face_shrink = false;
                    if (opt.anti_fold_min_cos > 0.0) {
                        const Vec cr = cross(sub(c1, c0), sub(c2, c0));
                        const double cn2 = norm2(cr);
                        if (!(cn2 > 1e-24) || dot(scale(cr, 1.0 / std::sqrt(cn2)), f_n0[fi]) < opt.anti_fold_min_cos) {
                            face_bad = true;
                            face_shrink = true;
                        }
                    }
                    if (opt.mesh_max_stretch > 0.0) {
                        double s_maj = 1.0, s_min_inv = 1.0;
                        const double rel_st = tri_rel_stretch_parts(q0, q1, q2, c0, c1, c2, s_maj, s_min_inv);
                        if (!std::isfinite(rel_st) || rel_st > opt.mesh_max_stretch) {
                            face_bad = true;
                            if (!std::isfinite(rel_st) || s_min_inv > opt.mesh_max_stretch || pass >= 8) {
                                face_shrink = true;
                            }
                        }
                    }
                    if (face_bad) {
                        face_flag[fi] = face_shrink ? std::uint8_t{3} : std::uint8_t{1};
                        ++loc;
                    }
                }
                counts[tid] = loc;
            });
            return std::accumulate(counts.begin(), counts.end(), std::size_t{0});
        };

        std::size_t n_bad_f = scan_bad_faces(0);
        if (n_bad_f > 0) {
            std::vector<std::vector<std::size_t>> v_adj(nv);
            for (const auto& e : edges) {
                v_adj[e[0]].push_back(e[1]);
                v_adj[e[1]].push_back(e[0]);
            }
            std::vector<std::uint8_t> bad_v(nv, 0), shrink_v(nv, 0), smooth_v(nv, 0);
            std::vector<double> s_next(nv, 0.0);
            for (int pass = 0; pass < 48; ++pass) {
                if (pass > 0) {
                    n_bad_f = scan_bad_faces(pass);
                    if (n_bad_f == 0) break;
                }
                std::fill(bad_v.begin(), bad_v.end(), std::uint8_t{0});
                std::fill(shrink_v.begin(), shrink_v.end(), std::uint8_t{0});
                for (std::size_t fi = 0; fi < nf; ++fi) {
                    const std::uint8_t fl = face_flag[fi];
                    if (!fl) continue;
                    const auto& f = mesh.faces[fi];
                    bad_v[f[0]] = bad_v[f[1]] = bad_v[f[2]] = 1;
                    if (fl & 2) shrink_v[f[0]] = shrink_v[f[1]] = shrink_v[f[2]] = 1;
                }
                smooth_v = bad_v;
                for (std::size_t i = 0; i < nv; ++i) {
                    if (!bad_v[i]) continue;
                    for (std::size_t nb : v_adj[i]) smooth_v[nb] = 1;
                }
                s_next = s_applied;
                lk_pool.parallel_chunks(nv, 2048, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
                    for (std::size_t i = beg; i < end; ++i) {
                        if (!smooth_v[i]) continue;
                        double s_cand = s_applied[i];
                        if (!v_adj[i].empty()) {
                            double avg = 0.0;
                            for (std::size_t nb : v_adj[i]) avg += s_applied[nb];
                            avg /= static_cast<double>(v_adj[i].size());
                            s_cand = 0.5 * s_applied[i] + 0.5 * avg;
                        }
                        if (shrink_v[i]) s_cand *= 0.85;
                        s_cand = std::clamp(s_cand, s_lo[i], s_hi[i]);
                        if (s_cand != 0.0 && has_w0[i]) {
                            bool unused = false;
                            s_cand = clamp_shift_continuous(field, field_geometry, sheet_step,
                                                            p0_all[i], n_all[i], w0_all[i], th0_all[i],
                                                            s_cand, opt.max_shift_sheets, turn,
                                                            target_base, target_bound_all[i], unused);
                        }
                        s_next[i] = s_cand;
                    }
                });
                s_applied.swap(s_next);
                lk_pool.parallel_chunks(nv, 4096, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
                    for (std::size_t i = beg; i < end; ++i) {
                        if (smooth_v[i]) mesh.vertices[i] = add(p0_all[i], scale(n_all[i], s_applied[i]));
                    }
                });
            }
            if (recto) {
                // A pinned neighbour can leave a residual violation after
                // smoothing. Backtrack only offending faces. Recheck the
                // full mesh since adjacent triangles share the moved points.
                for (int pass = 0; scan_bad_faces(48) != 0; ++pass) {
                    require(pass < 48, "recto_edges could not satisfy the native mesh guards");
                    std::fill(bad_v.begin(), bad_v.end(), std::uint8_t{0});
                    for (std::size_t fi = 0; fi < nf; ++fi) {
                        if (face_flag[fi]) {
                            for (auto i : mesh.faces[fi]) bad_v[i] = 1;
                        }
                    }
                    for (std::size_t i = 0; i < nv; ++i) {
                        if (!bad_v[i]) continue;
                        s_applied[i] *= 0.5;
                        mesh.vertices[i] = add(p0_all[i], scale(n_all[i], s_applied[i]));
                    }
                }
            }
        }
    }

    if (recto) {
        BrickSampler::ReaderState state;
        for (std::size_t i = 0; i < nv; ++i) {
            if (s_applied[i] == 0) continue;
            ++recto->moved;
            double before = 0, after = 0;
            if (ct.sample(p0_all[i], state, before) && ct.sample(mesh.vertices[i], state, after))
                ct_gain[i] = after - before;
        }
    }
    std::vector<double> abs_shifts(nv, 0.0);
    std::vector<double> max_ds_v(nv, 0.0);
    lk_pool.parallel_chunks(nv, 4096, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
        for (std::size_t i = beg; i < end; ++i) {
            abs_shifts[i] = std::abs(s_applied[i]);
            double md = 0.0;
            if (has_w0[i]) {
                const double d_rel = std::abs(field_delta_sheets(field, field_geometry, sheet_step,
                                                                 w0_all[i], th0_all[i],
                                                                 mesh.vertices[i], turn));
                if (std::isfinite(d_rel)) md = std::max(md, d_rel);
                if (target_base) {
                    const double d_tgt = std::abs(target_sheet_deviation(field, field_geometry, sheet_step,
                                                                         mesh.vertices[i], *target_base, turn));
                    if (std::isfinite(d_tgt)) md = std::max(md, d_tgt);
                }
            }
            max_ds_v[i] = md;
        }
    });
    double gain_sum = 0.0;
    std::size_t gain_count = 0;
    for (std::size_t i = 0; i < nv; ++i) {
        if (max_ds_v[i] > report.max_abs_delta_sheets) report.max_abs_delta_sheets = max_ds_v[i];
        if (ct_attempted[i]) ++report.ct_profiles_attempted;
        if (ct_measured[i]) ++report.ct_profiles_measured;
        if (ct_hit[i]) {
            ++report.vertices_ct_locked;
            gain_sum += ct_gain[i];
            ++gain_count;
        }
        if (fib_hit[i]) ++report.vertices_fibre_locked;
    }
    report.ct_lock_active = (report.ct_profiles_measured > 0);

    report.shift_um_median = percentile(abs_shifts, 0.5);
    report.shift_um_p95 = percentile(abs_shifts, 0.95);
    report.shift_um_max = abs_shifts.empty() ? 0.0 : *std::max_element(abs_shifts.begin(), abs_shifts.end());
    report.ct_gain_mean = gain_count > 0 ? gain_sum / static_cast<double>(gain_count) : 0.0;
    const std::vector<Vec> pre_normals = normals;
    normals = compute_smooth_normals(mesh, 2, &field, &field_geometry, &lk_pool);

    // Record anatomical recto(H)/verso(V) vs normal/umbilicus orientation consistency.
    // Reconcile hv_diff sign with final smoothed normals so offset and inward_fraction share the same frame.
    std::vector<double> hv_vals;
    hv_vals.reserve(nv);
    for (std::size_t i = 0; i < nv; ++i) {
        if (!std::isfinite(hv_diff[i])) continue;
        const double ns = dot(pre_normals[i], normals[i]) < 0.0 ? -1.0 : 1.0;
        hv_vals.push_back(ns * hv_diff[i]);
    }
    report.hv_paired_vertices = hv_vals.size();
    if (!hv_vals.empty()) {
        report.hv_normal_offset_um_median = percentile(hv_vals, 0.5);
    }
    const bool has_umb = turn.has_value() && !turn->umbilicus.empty();
    if (has_umb && nv > 0) {
        std::size_t inward_cnt = 0;
        for (std::size_t i = 0; i < nv; ++i) {
            const Vec ax = umbilicus_at(turn->umbilicus, mesh.vertices[i][2]);
            const double rx = ax[0] - mesh.vertices[i][0];
            const double ry = ax[1] - mesh.vertices[i][1];
            if (rx * normals[i][0] + ry * normals[i][1] > 0.0) ++inward_cnt;
        }
        report.normal_inward_fraction = static_cast<double>(inward_cnt) / static_cast<double>(nv);
    }
    if (has_umb && report.hv_paired_vertices > 0 &&
        std::abs(report.hv_normal_offset_um_median) > 1.0 &&
        (report.normal_inward_fraction >= 0.7 || report.normal_inward_fraction <= 0.3)) {
        // In a standard scroll, recto (H) faces inward toward the umbilicus relative to verso (V).
        const bool normal_mostly_inward = report.normal_inward_fraction >= 0.7;
        const bool h_in_pos_normal = report.hv_normal_offset_um_median > 0.0;
        report.side_orientation_status = (normal_mostly_inward == h_in_pos_normal) ? "consistent" : "inverted";
    } else {
        report.side_orientation_status = "unassessed";
    }
    return report;
}

SheetLockReport lock_mesh_to_sheet(Mesh& mesh, std::vector<Vec>& normals,
                                   const Array& field, const Geometry& field_geometry,
                                   double sheet_step, const SheetEvidence& evidence,
                                   const SheetLockOptions& opt,
                                   const std::optional<TurnOptions>& turn,
                                   std::optional<double> target_level) {
    return lock_mesh_impl(mesh, normals, field, field_geometry, sheet_step, evidence, opt,
                          turn, target_level, nullptr);
}

static FibreAlignReport flatten_fibre_impl(Mesh& mesh, const std::vector<Vec>& normals,
                                           const FibreAlignOptions& opt,
                                           const std::vector<FibrePolyline>& fibres,
                                           bool require_observations) {
    require_arg(!mesh.vertices.empty() && !mesh.faces.empty(), "cannot flatten empty mesh");
    require_arg(normals.size() == mesh.vertices.size(), "normals size mismatch");
    require_arg(opt.align_weight >= 0.0 && std::isfinite(opt.align_weight),
                "align_weight must be nonnegative and finite");
    require_arg(opt.border_weight>=0 && opt.border_weight<=100 &&
                (opt.border_weight==0 || opt.umbilicus.size()>=2),"invalid border constraint");
    require_arg(opt.rtol >= 0.0 && opt.rtol < 1.0, "rtol must be in [0, 1)");
    require_arg(opt.solver == "auto" || opt.solver == "direct" || opt.solver == "amg",
                "fibre_align.solver must be auto, direct, or amg");

    detail::ScopedPool fa_pool;

    // Compute global median edge length for default fibre search radius.
    const std::size_t orig_nf = mesh.faces.size();
    std::vector<double> all_edge_lens(orig_nf * 3);
    {
        const Face* fp0 = mesh.faces.data();
        const Vec* vp0 = mesh.vertices.data();
        double* elp = all_edge_lens.data();
        fa_pool.parallel_chunks(orig_nf, 4096, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
            for (std::size_t fi = beg; fi < end; ++fi) {
                const Face& f = fp0[fi];
                elp[fi * 3 + 0] = norm(sub(vp0[f[1]], vp0[f[0]]));
                elp[fi * 3 + 1] = norm(sub(vp0[f[2]], vp0[f[1]]));
                elp[fi * 3 + 2] = norm(sub(vp0[f[0]], vp0[f[2]]));
            }
        });
    }
    const double med_edge = all_edge_lens.empty() ? 1.0 : std::max(median_inplace(all_edge_lens), 1e-6);
    const double search_r = opt.fibre_search_radius_um > 0.0
                                ? opt.fibre_search_radius_um
                                : 3.0 * med_edge;
    const double search_r2 = search_r * search_r;

    FlatGrid<FibreSegSample> seg_grid(std::max(search_r, 1e-3));
    for (const auto& line : fibres) {
        for (std::size_t i = 1; i < line.points_um.size(); ++i) {
            const Vec& a = line.points_um[i - 1];
            const Vec& b = line.points_um[i];
            const Vec ab = sub(b, a);
            const double len = norm(ab);
            if (!(len > 1e-9)) continue;
            const Vec dir = scale(ab, 1.0 / len);
            const int divs = std::max(1, static_cast<int>(std::ceil(len / (0.5 * search_r))));
            for (int d = 0; d < divs; ++d) {
                const double t = (static_cast<double>(d) + 0.5) / static_cast<double>(divs);
                const Vec mid = add(a, scale(ab, t));
                seg_grid.insert(mid, {mid, dir, len / static_cast<double>(divs), line.family});
            }
        }
    }

    // Fast single-component check via DSU before cloning into split_components!
    bool is_single_comp = false;
    {
        const std::size_t orig_nv = mesh.vertices.size();
        std::vector<std::uint32_t> dsu(orig_nv);
        std::iota(dsu.begin(), dsu.end(), std::uint32_t{0});
        std::uint32_t* dp = dsu.data();
        auto find_r = [&](std::uint32_t x) noexcept {
            while (dp[x] != x) { dp[x] = dp[dp[x]]; x = dp[x]; }
            return x;
        };
        const Face* fp0 = mesh.faces.data();
        for (std::size_t fi = 0; fi < orig_nf; ++fi) {
            const auto a = static_cast<std::uint32_t>(fp0[fi][0]);
            const auto b = static_cast<std::uint32_t>(fp0[fi][1]);
            const auto c = static_cast<std::uint32_t>(fp0[fi][2]);
            std::uint32_t ra = find_r(a), rb = find_r(b), rc = find_r(c);
            if (ra != rb) dp[rb] = ra;
            ra = find_r(ra);
            if (ra != rc) dp[rc] = ra;
        }
        const std::uint32_t root0 = find_r(static_cast<std::uint32_t>(fp0[0][0]));
        is_single_comp = true;
        for (std::size_t fi = 1; fi < orig_nf; ++fi) {
            if (find_r(static_cast<std::uint32_t>(fp0[fi][0])) != root0) {
                is_single_comp = false;
                break;
            }
        }
        if (is_single_comp) {
            // Also verify no isolated unused vertices exist (which split_components would prune).
            std::vector<std::uint8_t> used(orig_nv, 0);
            for (std::size_t fi = 0; fi < orig_nf; ++fi) {
                used[fp0[fi][0]] = used[fp0[fi][1]] = used[fp0[fi][2]] = 1;
            }
            for (std::size_t i = 0; i < orig_nv; ++i) {
                if (!used[i]) { is_single_comp = false; break; }
            }
        }
    }

    FibreAlignReport report;
    report.used_poisson_seed = true;
    report.converged = true;

    Mesh packed_mesh;
    std::vector<double> stretches, ortho_errs, aspect_errs, angle_errs;
    stretches.reserve(mesh.faces.size());
    ortho_errs.reserve(mesh.faces.size());
    aspect_errs.reserve(mesh.faces.size());
    angle_errs.reserve(mesh.faces.size());
    double cursor_u = 0.0;
    const double pack_margin = std::max(med_edge * 2.0, 1.0);

    const bool single_disk_inplace = is_single_comp && is_topological_disk(mesh);
    bool wrote_inplace_uv = false;
    struct WorkChart {
        ChartInput input;
        bool known_disk = false;
        bool inplace = false;
    };
    std::vector<WorkChart> work;
    if (single_disk_inplace) {
        work.push_back({{}, true, true});
    } else {
        auto comps = split_components(mesh);
        work.reserve(comps.size());
        for (std::size_t ci = comps.size(); ci-- > 0;) {
            std::vector<Vec> cn;
            cn.reserve(comps[ci].orig_vertices.size());
            for (std::size_t ov : comps[ci].orig_vertices) cn.push_back(normals[ov]);
            work.push_back({{std::move(comps[ci].mesh), std::move(cn)}, false, false});
        }
    }

    std::size_t flattened_charts = 0;
    while (!work.empty()) {
        WorkChart wc = std::move(work.back());
        work.pop_back();
        const bool is_inplace = wc.inplace;
        ChartInput cur_original = std::move(wc.input);
        const Mesh& orig_mesh_ref = is_inplace ? mesh : cur_original.mesh;
        const std::vector<Vec>& orig_norm_ref = is_inplace ? normals : cur_original.normals;
        const bool is_disk = wc.known_disk || is_topological_disk(orig_mesh_ref);
        Disk cut_disk;
        bool has_cut_disk = false;
        HandleCutResult handle_cut;
        BoundaryTopology hole_topo;
        bool use_hole_capped_path = false;
        if (!is_disk) {
            BoundaryTopology topo = analyze_boundary_topology(orig_mesh_ref);
            if (topo.valid && !topo.loops.empty() && topo.all_holes_small) {
                if (topo.genus == 0) {
                    hole_topo = std::move(topo);
                    use_hole_capped_path = true;
                } else {
                    handle_cut = cut_handles_to_genus_zero(orig_mesh_ref, orig_norm_ref);
                    if (handle_cut.ok && handle_cut.topo.all_holes_small) {
                        hole_topo = handle_cut.topo;
                        use_hole_capped_path = true;
                    }
                }
            }
            if (!use_hole_capped_path) {
                cut_disk = cut_component(orig_mesh_ref);
                has_cut_disk = true;
            }
        }
        const Mesh& comp = has_cut_disk
                               ? cut_disk.mesh
                               : (handle_cut.ok ? handle_cut.mesh : orig_mesh_ref);
        std::vector<Vec> cut_n;
        if (has_cut_disk) {
            cut_n.reserve(cut_disk.parent.size());
            for (std::size_t pid : cut_disk.parent) cut_n.push_back(orig_norm_ref[pid]);
        }
        const std::vector<Vec>& c_normals =
            has_cut_disk ? cut_n : (handle_cut.ok ? handle_cut.normals : orig_norm_ref);

        const std::size_t nv = comp.vertices.size();
        const std::size_t nf = comp.faces.size();

        // Build per-face right-handed orthonormal (tH, tV) frames in parallel.
        std::vector<Frame2> frames(nf);
        std::vector<double> cos2(nf, 0.0), sin2(nf, 0.0), obs_f(nf, 0.0);
        std::vector<unsigned char> families(nf);
        struct Constraint {
            double confidence=0, border=0, co=1, si=0;
        };
        const bool weighted=opt.adaptive_hv || opt.border_weight>0;
        std::vector<Constraint> constraints(weighted ? nf : 0);
        auto alignment = [&](std::size_t fi) {
            if (fi >= nf || (require_observations && obs_f[fi] == 0.0)) return 0.0;
            return opt.align_weight*(opt.adaptive_hv ? .02+.98*constraints[fi].confidence : 1.);
        };
        const Face* cfp = comp.faces.data();
        const Vec* cvp = comp.vertices.data();
        const Vec* cnp = c_normals.data();
        Frame2* frp = frames.data();
        fa_pool.parallel_chunks(nf, 2048, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
            for (std::size_t fi = beg; fi < end; ++fi) {
                const Face& f = cfp[fi];
                const Vec& p0 = cvp[f[0]];
                const Vec& p1 = cvp[f[1]];
                const Vec& p2 = cvp[f[2]];
                const Vec n_raw = cross(sub(p1, p0), sub(p2, p0));
                const Vec n_avg = normalize_or(add(add(cnp[f[0]], cnp[f[1]]), cnp[f[2]]),
                                               normalize_or(n_raw, {0.0, 0.0, 1.0}));
                const Vec n_f = (norm2(n_raw) > 1e-24) ? normalize_or(n_raw, n_avg) : n_avg;
                const Vec centroid = scale(add(add(p0, p1), p2), 1.0 / 3.0);
                const Vec az = opt.umbilicus.empty() ? Vec{0.0, 0.0, 1.0}
                                                     : umbilicus_tangent(opt.umbilicus, centroid[2]);
                Vec v_proj = sub(az, scale(n_f, dot(az, n_f)));
                if (norm2(v_proj) < 1e-8) {
                    const Vec alt = (std::abs(n_f[0]) < 0.9) ? Vec{1.0, 0.0, 0.0} : Vec{0.0, 1.0, 0.0};
                    v_proj = sub(alt, scale(n_f, dot(alt, n_f)));
                }
                const Vec tV0 = normalize_or(v_proj, {0.0, 0.0, 1.0});
                const Vec tH0 = normalize_or(cross(tV0, n_f), {1.0, 0.0, 0.0});
                frp[fi] = {tH0, tV0, n_f};
                if (opt.border_weight>0) {
                    // Opposite sides of the +X cut already share the same vertices.
                    // Find straddling triangles in XYZ, including a moving axis.
                    double lo=std::numeric_limits<double>::infinity(), hi=-lo;
                    for (const auto vi : f) {
                        const Vec& point=cvp[vi];
                        const auto axis=umbilicus_at(opt.umbilicus,point[2]);
                        lo=std::min(lo,point[1]-axis[1]);
                        hi=std::max(hi,point[1]-axis[1]);
                    }
                    if (centroid[0]>umbilicus_at(opt.umbilicus,centroid[2])[0]) {
                        const double distance=std::max({0.,lo,-hi});
                        const double t=std::max(0.,1.-distance/(4*med_edge));
                        constraints[fi].border=opt.border_weight*t*t;
                    }
                }

                if (!seg_grid.empty()) {
                    double sc = 0.0, ss = 0.0, ws = 0.0;
                    double mass[2]{}, cx[2]{}, sy[2]{};
                    seg_grid.query_box(centroid, search_r, [&](const FibreSegSample& sg) {
                        const Vec rel = sub(sg.pos, centroid);
                        if (norm2(rel) > search_r2) return;
                        if (std::abs(dot(sg.dir, n_f)) > 0.7) return;
                        const double cH = dot(sg.dir, tH0);
                        const double cV = dot(sg.dir, tV0);
                        const double mag = std::hypot(cH, cV);
                        if (mag < 1e-6) return;
                        families[fi] |= static_cast<unsigned char>(sg.family == 0 ? 1 : 2);
                        const double alpha = (sg.family == 0) ? std::atan2(cH, cV)
                                                              : std::atan2(-cV, cH);
                        const double w = sg.len * mag;
                        sc += w * std::cos(2.0 * alpha);
                        ss += w * std::sin(2.0 * alpha);
                        ws += w;
                        if (opt.adaptive_hv) {
                            const auto family=sg.family==0 ? 0 : 1;
                            const double wt=w*(1.-norm2(rel)/search_r2);
                            mass[family]+=wt;
                            cx[family]+=wt*std::cos(2.*alpha);
                            sy[family]+=wt*std::sin(2.*alpha);
                        }
                    });
                    if (ws > 0.0 && std::hypot(sc, ss) > 1e-12) {
                        cos2[fi] = sc / ws;
                        sin2[fi] = ss / ws;
                        obs_f[fi] = 1.0;
                        if (opt.adaptive_hv) {
                            // Each family gets one vote. Axial angles are doubled
                            // so that reversing a traced polyline has no effect.
                            double x=0,y=0;
                            for (int k : {0,1}) {
                                const double denom=std::max(search_r,mass[k]);
                                x+=cx[k]/denom;
                                y+=sy[k]/denom;
                            }
                            constraints[fi].confidence=std::clamp((x*x+y*y)*.25,0.,1.);
                        }
                    }
                }
            }
        });

        // Dual-graph Jacobi smoothing of (cos 2a, sin 2a).
        if (!seg_grid.empty() && opt.frame_smooth_passes > 0) {
            std::vector<std::vector<std::size_t>> dual(nf);
            struct EdgeRec {
                std::size_t a, b, f;
            };
            std::vector<EdgeRec> erecs;
            erecs.reserve(nf * 3);
            for (std::size_t fi = 0; fi < nf; ++fi) {
                const auto& f = comp.faces[fi];
                erecs.push_back({std::min(f[0], f[1]), std::max(f[0], f[1]), fi});
                erecs.push_back({std::min(f[1], f[2]), std::max(f[1], f[2]), fi});
                erecs.push_back({std::min(f[2], f[0]), std::max(f[2], f[0]), fi});
            }
            std::sort(erecs.begin(), erecs.end(), [](const EdgeRec& x, const EdgeRec& y) {
                return x.a < y.a || (x.a == y.a && x.b < y.b);
            });
            for (std::size_t i = 0; i + 1 < erecs.size(); ++i) {
                if (erecs[i].a == erecs[i + 1].a && erecs[i].b == erecs[i + 1].b) {
                    dual[erecs[i].f].push_back(erecs[i + 1].f);
                    dual[erecs[i + 1].f].push_back(erecs[i].f);
                }
            }
            std::vector<double> nc2(nf), ns2(nf);
            for (std::size_t pass = 0; pass < opt.frame_smooth_passes; ++pass) {
                for (std::size_t fi = 0; fi < nf; ++fi) {
                    double sc = obs_f[fi] > 0.0 ? 2.0 * cos2[fi] : 0.0;
                    double ss = obs_f[fi] > 0.0 ? 2.0 * sin2[fi] : 0.0;
                    double ws = obs_f[fi] > 0.0 ? 2.0 : 0.0;
                    for (std::size_t nb : dual[fi]) {
                        sc += cos2[nb];
                        ss += sin2[nb];
                        ws += 1.0;
                    }
                    if (ws > 0.0) {
                        nc2[fi] = sc / ws;
                        ns2[fi] = ss / ws;
                    } else {
                        nc2[fi] = cos2[fi];
                        ns2[fi] = sin2[fi];
                    }
                }
                cos2.swap(nc2);
                sin2.swap(ns2);
            }
        }
        // Zero passes leave the measured frame unchanged, without discarding it.
        if (!seg_grid.empty()) {
            for (std::size_t fi = 0; fi < nf; ++fi) {
                const double mag = std::hypot(cos2[fi], sin2[fi]);
                if (mag > 1e-12) {
                    const double a = 0.5 * std::atan2(sin2[fi], cos2[fi]);
                    const double ca = std::cos(a);
                    const double sa = std::sin(a);
                    if (opt.border_weight>0) {
                        constraints[fi].co=ca;
                        constraints[fi].si=-sa;
                    }
                    const Vec tH0 = frames[fi].tH;
                    const Vec tV0 = frames[fi].tV;
                    frames[fi].tV = normalize_or(add(scale(tV0, ca), scale(tH0, sa)), tV0);
                    frames[fi].tH = normalize_or(sub(scale(tH0, ca), scale(tV0, sa)), tH0);
                }
            }
        }

        // Build triangles directly in each face's local orthonormal (tH, tV) coordinates in parallel.
        std::vector<AlignTri> tris(nf);
        AlignTri* tp = tris.data();
        fa_pool.parallel_chunks(nf, 4096, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
            for (std::size_t fi = beg; fi < end; ++fi) {
                const Face& f = cfp[fi];
                Frame2& fr = frp[fi];
                const Vec e1 = sub(cvp[f[1]], cvp[f[0]]);
                const Vec e2 = sub(cvp[f[2]], cvp[f[0]]);
                double fx1 = dot(e1, fr.tH), fy1 = dot(e1, fr.tV);
                double fx2 = dot(e2, fr.tH), fy2 = dot(e2, fr.tV);
                double det = fx1 * fy2 - fx2 * fy1;
                if (det < 0.0) {
                    fr.tH = scale(fr.tH, -1.0);
                    fx1 = -fx1;
                    fx2 = -fx2;
                    det = -det;
                }
                require(std::abs(det) > 1e-24 && std::isfinite(det), "degenerate triangle in flatten_fibre_aligned");
                AlignTri& t = tp[fi];
                t.face = f;
                t.area2 = std::abs(det);
                const double inv_det = 1.0 / det;
                t.grad[1] = {fy2 * inv_det, -fx2 * inv_det};
                t.grad[2] = {-fy1 * inv_det, fx1 * inv_det};
                t.grad[0] = {-(t.grad[1][0] + t.grad[2][0]), -(t.grad[1][1] + t.grad[2][1])};
            }
        });
        double total_area = 0.0;
        for (std::size_t fi = 0; fi < nf; ++fi) total_area += 0.5 * tp[fi].area2;
        require(total_area > 0.0 && std::isfinite(total_area), "zero surface area");

        std::vector<UV> uv(nv, {0.0, 0.0});
        bool gpu_done = false;
        // The v1 accelerator accepts only one scalar weight. Keep the weighted
        // solve on CPU until that ABI can express per-triangle constraints.
        const double scalar_weight = alignment(0);
        const bool mixed = require_observations && opt.align_weight > 0.0 &&
            std::any_of(obs_f.begin(), obs_f.end(), [&](double flag) { return flag != obs_f.front(); });
        const Path gpu_fa_lib = (weighted || mixed) ? Path{} : (!opt.cudss.empty() ? opt.cudss : opt.cuda_surface);
        if (!gpu_fa_lib.empty()) {
            detail::SurfaceCudaPlugin plugin(gpu_fa_lib);
            require(plugin.fibre_slim != nullptr,
                    "GPU plugin missing wf_cuda_fibre_slim_v1: " + gpu_fa_lib.string());
            std::vector<std::int32_t> h_faces(nf * 3);
            std::vector<double> h_grad(nf * 6);
            std::vector<double> h_area2(nf);
            for (std::size_t fi = 0; fi < nf; ++fi) {
                const AlignTri& t = tp[fi];
                h_faces[3 * fi + 0] = static_cast<std::int32_t>(t.face[0]);
                h_faces[3 * fi + 1] = static_cast<std::int32_t>(t.face[1]);
                h_faces[3 * fi + 2] = static_cast<std::int32_t>(t.face[2]);
                for (int k = 0; k < 3; ++k) {
                    h_grad[6 * fi + 2 * k + 0] = t.grad[k][0];
                    h_grad[6 * fi + 2 * k + 1] = t.grad[k][1];
                }
                h_area2[fi] = t.area2;
            }
            std::vector<double> h_out_uv(nv * 2, 0.0);
            wf_cuda_fibre_slim_in_v1 fin{};
            fin.struct_size = sizeof(fin);
            fin.device = -1;
            fin.precision_mode = detail::parse_surface_precision(opt.precision);
            fin.nv = nv;
            fin.nf = nf;
            fin.faces = h_faces.data();
            fin.grad = h_grad.data();
            fin.area2 = h_area2.data();
            fin.seed_uv = nullptr;
            fin.align_weight = scalar_weight;
            fin.max_iterations = static_cast<std::uint32_t>(opt.iterations);
            fin.rtol = opt.rtol;
            wf_cuda_fibre_slim_out_v1 fout{};
            fout.struct_size = sizeof(fout);
            fout.out_uv = h_out_uv.data();
            char err[512]{};
            if (plugin.fibre_slim(&fin, &fout, err, sizeof(err)) == 0) {
                const bool gpu_finite =
                    std::isfinite(fout.initial_energy) && std::isfinite(fout.final_energy);
                const bool gpu_stalled_early =
                    fout.converged == 0 && fout.iterations < opt.iterations && fout.iterations <= 2 &&
                    fout.initial_energy > 0.0 && fout.final_energy >= 0.999 * fout.initial_energy;
                if (gpu_finite && !gpu_stalled_early) {
                    for (std::size_t i = 0; i < nv; ++i) uv[i] = {h_out_uv[2 * i], h_out_uv[2 * i + 1]};
                    ++flattened_charts;
                    report.initial_energy += fout.initial_energy;
                    report.final_energy += fout.final_energy;
                    report.iterations = std::max<std::size_t>(report.iterations, fout.iterations);
                    report.converged = report.converged && (fout.converged != 0);
                    if (report.stop_reason == "not_run" || fout.converged == 0) {
                        report.stop_reason = fout.converged
                            ? "gpu_converged"
                            : (fout.iterations < opt.iterations ? "gpu_step_exhausted" : "gpu_max_iterations");
                    }
                    if (!fout.used_poisson_seed) report.used_poisson_seed = false;
                    gpu_done = true;
                }
            }
        }

        if (!gpu_done) {
        // Build unique edge list via 1-pass counting sort by u < v.
        std::vector<std::array<std::size_t, 2>> edges;
        {
            std::vector<std::uint32_t> u_ptr(nv + 1, 0);
            std::uint32_t* upp = u_ptr.data();
            for (std::size_t fi = 0; fi < nf; ++fi) {
                const Face& f = tp[fi].face;
                ++upp[(f[0] < f[1] ? f[0] : f[1]) + 1];
                ++upp[(f[1] < f[2] ? f[1] : f[2]) + 1];
                ++upp[(f[2] < f[0] ? f[2] : f[0]) + 1];
            }
            for (std::size_t i = 0; i < nv; ++i) upp[i + 1] += upp[i];
            std::vector<std::uint32_t> u_cur(u_ptr.begin(), u_ptr.begin() + static_cast<std::ptrdiff_t>(nv));
            std::uint32_t* ucp = u_cur.data();
            std::vector<std::uint32_t> v_list(upp[nv]);
            std::uint32_t* vlp = v_list.data();
            for (std::size_t fi = 0; fi < nf; ++fi) {
                const Face& f = tp[fi].face;
                auto add_e = [&](std::size_t a, std::size_t b) {
                    const std::size_t u = a < b ? a : b;
                    const std::size_t v = a < b ? b : a;
                    vlp[ucp[u]++] = static_cast<std::uint32_t>(v);
                };
                add_e(f[0], f[1]);
                add_e(f[1], f[2]);
                add_e(f[2], f[0]);
            }
            edges.reserve(nf * 3 / 2 + nv);
            for (std::size_t u = 0; u < nv; ++u) {
                const std::uint32_t b = upp[u], e = upp[u + 1];
                if (e - b > 1) std::sort(vlp + b, vlp + e);
                std::uint32_t prev = kAbsent32;
                for (std::uint32_t p = b; p < e; ++p) {
                    if (vlp[p] != prev) {
                        prev = vlp[p];
                        edges.push_back({u, static_cast<std::size_t>(prev)});
                    }
                }
            }
        }

        // Analyze sparsity once per chart for Poisson and SLIM direct/AMG solves.
        detail::SymbolicCholesky sym;
        const bool want_amg = (opt.solver == "amg");
        const bool use_direct = !want_amg && try_analyze_direct(sym, nv, edges);
        if (opt.solver == "direct") {
            require(use_direct, "fibre_align.solver=direct exceeded direct Cholesky limits");
        }
        detail::SurfaceAggHierarchy fa_hier;
        bool fa_hier_ready = false;
        auto ensure_fa_hier = [&]() {
            if (!fa_hier_ready) {
                fa_hier.build(nv, edges);
                fa_hier_ready = true;
            }
        };

        // Precompute column-grouped SlotGroups + vertex-to-face CSR ONCE in parallel for BOTH Poisson AND SLIM!
        // Gives 3x fewer lower_slot lookups and 100% parallel, zero-atomic, cache-sequential matrix scatter!
        struct FaSlotGroup {
            std::size_t slot = 0;
            std::uint32_t ref_beg = 0;
            std::uint32_t ref_end = 0;
            double poisson_sum = 0.0;
            std::uint8_t touches_pin0 = 0;
            std::uint8_t is_diag = 0;
            std::uint32_t diag_old_v = 0;
        };
        struct FaFaceRef {
            std::uint32_t fi = 0;
            double s = 0.0;
        };
        struct FaVertFaceRef {
            std::uint32_t fi = 0;
            std::uint8_t corner = 0;
        };
        std::vector<FaSlotGroup> fa_groups;
        std::vector<FaFaceRef> fa_refs;
        std::vector<std::uint32_t> fa_vf_ptr(nv + 1, 0);
        std::vector<FaVertFaceRef> fa_vf_refs(nf * 3);
        {
            std::uint32_t* vfp = fa_vf_ptr.data();
            for (std::size_t fi = 0; fi < nf; ++fi) {
                const Face& f = tp[fi].face;
                ++vfp[f[0] + 1];
                ++vfp[f[1] + 1];
                ++vfp[f[2] + 1];
            }
            for (std::size_t i = 0; i < nv; ++i) vfp[i + 1] += vfp[i];
            std::vector<std::uint32_t> vf_cur(fa_vf_ptr.begin(), fa_vf_ptr.begin() + static_cast<std::ptrdiff_t>(nv));
            std::uint32_t* vfcp = vf_cur.data();
            FaVertFaceRef* vfrp = fa_vf_refs.data();
            for (std::size_t fi = 0; fi < nf; ++fi) {
                const Face& f = tp[fi].face;
                const auto fiu = static_cast<std::uint32_t>(fi);
                vfrp[vfcp[f[0]]++] = {fiu, 0};
                vfrp[vfcp[f[1]]++] = {fiu, 1};
                vfrp[vfcp[f[2]]++] = {fiu, 2};
            }
        }
        std::vector<std::size_t> dslot;
        if (use_direct) {
            struct RawFaTerm {
                std::uint32_t new_row;
                std::uint32_t fi;
                double s;
            };
            const std::uint32_t* inv_p = sym.inv_perm.data();
            const std::uint32_t* perm_p = sym.perm.data();
            const std::uint32_t pin0_new = inv_p[0];
            std::vector<std::uint32_t> c_ptr(nv + 1, 0);
            std::uint32_t* cp = c_ptr.data();
            for (std::size_t fi = 0; fi < nf; ++fi) {
                const Face& f = tp[fi].face;
                const std::uint32_t n0 = inv_p[f[0]], n1 = inv_p[f[1]], n2 = inv_p[f[2]];
                ++cp[n0 + 1]; ++cp[n1 + 1]; ++cp[n2 + 1];
                ++cp[(n0 < n1 ? n0 : n1) + 1];
                ++cp[(n0 < n2 ? n0 : n2) + 1];
                ++cp[(n1 < n2 ? n1 : n2) + 1];
            }
            for (std::size_t i = 0; i < nv; ++i) cp[i + 1] += cp[i];
            std::vector<std::uint32_t> c_cur(c_ptr.begin(), c_ptr.begin() + static_cast<std::ptrdiff_t>(nv));
            std::uint32_t* ccp = c_cur.data();
            std::vector<RawFaTerm> raw(cp[nv]);
            RawFaTerm* rp_raw = raw.data();
            for (std::size_t fi = 0; fi < nf; ++fi) {
                const AlignTri& t = tp[fi];
                const auto fiu = static_cast<std::uint32_t>(fi);
                auto sv = [&](int a, int b) {
                    return t.area2 * (t.grad[a][0] * t.grad[b][0] + t.grad[a][1] * t.grad[b][1]);
                };
                const std::uint32_t nv3[3] = {inv_p[t.face[0]], inv_p[t.face[1]], inv_p[t.face[2]]};
                rp_raw[ccp[nv3[0]]++] = {nv3[0], fiu, sv(0, 0)};
                rp_raw[ccp[nv3[1]]++] = {nv3[1], fiu, sv(1, 1)};
                rp_raw[ccp[nv3[2]]++] = {nv3[2], fiu, sv(2, 2)};
                auto push_off = [&](int a, int b) {
                    const std::uint32_t na = nv3[a], nb = nv3[b];
                    const std::uint32_t c = na < nb ? na : nb;
                    const std::uint32_t r = na < nb ? nb : na;
                    rp_raw[ccp[c]++] = {r, fiu, sv(a, b)};
                };
                push_off(0, 1);
                push_off(0, 2);
                push_off(1, 2);
            }
            std::vector<std::uint32_t> col_ng(nv + 1, 0);
            std::uint32_t* cng = col_ng.data();
            fa_pool.parallel_chunks(nv, 1024, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
                for (std::size_t c = beg; c < end; ++c) {
                    const std::uint32_t b = cp[c], e = cp[c + 1];
                    if (b == e) continue;
                    if (e - b > 1) {
                        std::sort(rp_raw + b, rp_raw + e, [](const RawFaTerm& a, const RawFaTerm& b_t) {
                            return a.new_row < b_t.new_row || (a.new_row == b_t.new_row && a.fi < b_t.fi);
                        });
                    }
                    std::uint32_t cnt = 1;
                    for (std::uint32_t p = b + 1; p < e; ++p) {
                        if (rp_raw[p].new_row != rp_raw[p - 1].new_row) ++cnt;
                    }
                    cng[c + 1] = cnt;
                }
            });
            for (std::size_t i = 0; i < nv; ++i) cng[i + 1] += cng[i];
            fa_groups.resize(cng[nv]);
            fa_refs.resize(cp[nv]);
            dslot.resize(nv);
            FaSlotGroup* fgp = fa_groups.data();
            FaFaceRef* frp_s = fa_refs.data();
            std::size_t* dsp = dslot.data();
            fa_pool.parallel_chunks(nv, 1024, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
                for (std::size_t c = beg; c < end; ++c) {
                    const auto cu = static_cast<std::uint32_t>(c);
                    const std::uint32_t old_c = perm_p[c];
                    const std::size_t ds_c = sym.lower_slot(cu, cu);
                    dsp[old_c] = ds_c;
                    const std::uint32_t b = cp[c], e = cp[c + 1];
                    if (b == e) continue;
                    std::uint32_t g = cng[c];
                    std::uint32_t p = b;
                    while (p < e) {
                        const std::uint32_t r_cur = rp_raw[p].new_row;
                        const std::uint32_t rb = p;
                        double psum = 0.0;
                        while (p < e && rp_raw[p].new_row == r_cur) {
                            frp_s[p] = {rp_raw[p].fi, rp_raw[p].s};
                            psum += rp_raw[p].s;
                            ++p;
                        }
                        const std::size_t sl = (r_cur == cu) ? ds_c : sym.lower_slot(r_cur, cu);
                        const std::uint8_t pin0 = (r_cur == pin0_new || cu == pin0_new) ? 1 : 0;
                        fgp[g++] = {sl, rb, p, psum, pin0, (r_cur == cu) ? std::uint8_t{1} : std::uint8_t{0}, old_c};
                    }
                }
            });
        }

        auto min_minor_sv = [&](const std::vector<UV>& x) -> double {
            const std::size_t nt = (nf < 8192) ? 1 : std::clamp<std::size_t>(nf / 4096, 1, fa_pool.size());
            std::vector<double> part(nt, std::numeric_limits<double>::infinity());
            fa_pool.parallel_chunks(nf, 4096, [&](std::size_t tid, std::size_t, std::size_t beg, std::size_t end) {
                double loc = std::numeric_limits<double>::infinity();
                for (std::size_t fi = beg; fi < end; ++fi) {
                    const auto [a, b, c, d] = tp[fi].jacobian(x);
                    const double det = a * d - b * c;
                    if (!(det > 0.0 && std::isfinite(det))) { part[tid] = -1.0; return; }
                    const double p = a * a + b * b;
                    const double s = c * c + d * d;
                    const double r = a * c + b * d;
                    const double gap = std::hypot(p - s, 2.0 * r);
                    const double major = std::sqrt(0.5 * (p + s + gap));
                    const double minor = major > 0.0 ? det / major : 0.0;
                    if (!(minor > 0.0 && std::isfinite(minor))) { part[tid] = -1.0; return; }
                    if (minor < loc) loc = minor;
                }
                part[tid] = loc;
            });
            return *std::min_element(part.begin(), part.end());
        };

        // J maps the physical displacement of paired vertices to a UV
        // displacement. Preserve its length and orientation about the common
        // projected axis, without pinning a global translation or a straight cut.
        auto penalty = [&](std::size_t fi) { return (weighted && fi < nf) ? constraints[fi] : Constraint{}; };
        auto compute_energy = [&](const std::vector<UV>& x) -> double {
            const std::size_t cur_nf = tris.size();
            const AlignTri* ctp = tris.data();
            const std::size_t nt = (cur_nf < 8192) ? 1 : std::clamp<std::size_t>(cur_nf / 4096, 1, fa_pool.size());
            std::vector<long double> part(nt, 0.0L);
            std::vector<std::uint8_t> bad(nt, 0);
            fa_pool.parallel_chunks(cur_nf, 4096, [&](std::size_t tid, std::size_t, std::size_t beg, std::size_t end) {
                long double loc = 0.0L;
                for (std::size_t fi = beg; fi < end; ++fi) {
                    const AlignTri& t = ctp[fi];
                    const auto [a, b, c, d] = t.jacobian(x);
                    const double det = a * d - b * c;
                    if (!(det > 0.0 && std::isfinite(det))) { bad[tid] = 1; return; }
                    const double frob2 = a * a + b * b + c * c + d * d;
                    const double align2 = (a - 1.0) * (a - 1.0) + b * b + c * c + (d - 1.0) * (d - 1.0);
                    const auto ref=penalty(fi);
                    // Border weight reinforces local Symmetric Dirichlet isometry near +X
                    // without overriding local H/V fibre orientations toward the raw umbilicus axis.
                    loc += t.area2 * ((1.+ref.border)*frob2*(1.0+1.0/(det*det))
                                      +alignment(fi)*align2);
                }
                part[tid] = loc;
            });
            for (std::uint8_t fl : bad) if (fl) return std::numeric_limits<double>::infinity();
            long double total = 0.0L;
            for (long double v : part) total += v;
            return static_cast<double>(total);
        };

        // Tier 1: Frame-Aligned Poisson seed (reusing precomputed fa_groups in parallel!).
        bool seed_ok = false;
        bool used_poisson = false;
        double e_seed_cached = std::numeric_limits<double>::quiet_NaN();
        {
            std::vector<double> rhs_u(nv, 0.0), rhs_v(nv, 0.0);
            std::vector<double> sol_u(nv, 0.0), sol_v(nv, 0.0);
            bool solved = false;
            if (use_direct) {
                detail::RealCholesky chol_p;
                chol_p.prepare(sym, &fa_pool, true);
                const std::uint32_t* vfp = fa_vf_ptr.data();
                const FaVertFaceRef* vfrp = fa_vf_refs.data();
                double* rup = rhs_u.data();
                double* rvp = rhs_v.data();
                fa_pool.parallel_chunks(nv, 2048, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
                    for (std::size_t v = beg; v < end; ++v) {
                        if (v == 0) { rup[0] = 0.0; rvp[0] = 0.0; continue; }
                        double su = 0.0, sv_y = 0.0;
                        const std::uint32_t pe = vfp[v + 1];
                        for (std::uint32_t p = vfp[v]; p < pe; ++p) {
                            const auto& ref = vfrp[p];
                            const AlignTri& t = tp[ref.fi];
                            su += t.area2 * t.grad[ref.corner][0];
                            sv_y += t.area2 * t.grad[ref.corner][1];
                        }
                        rup[v] = su;
                        rvp[v] = sv_y;
                    }
                });
                const FaSlotGroup* fgp = fa_groups.data();
                const std::size_t ng = fa_groups.size();
                fa_pool.parallel_chunks(ng, 4096, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
                    for (std::size_t g = beg; g < end; ++g) {
                        const FaSlotGroup& fg = fgp[g];
                        if (!fg.touches_pin0) chol_p.set_slot(fg.slot, fg.poisson_sum);
                    }
                });
                chol_p.set_slot(dslot[0], 1.0);
                if (chol_p.factor()) {
                    chol_p.solve2_into(rhs_u, rhs_v, sol_u, sol_v);
                    solved = true;
                }
            } else {
                ensure_fa_hier();
                detail::ScalarSurfaceAmg p_amg;
                p_amg.prepare(fa_hier);
                std::vector<double> pvals(fa_hier.l0_nnz(), 0.0);
                pvals[fa_hier.levels[0].diag_slot[0]] = 1.0;
                for (const auto& t : tris) {
                    for (int a = 0; a < 3; ++a) {
                        const std::size_t va = t.face[a];
                        if (va == 0) continue;
                        rhs_u[va] += t.area2 * t.grad[a][0];
                        rhs_v[va] += t.area2 * t.grad[a][1];
                        for (int b = a; b < 3; ++b) {
                            const std::size_t vb = t.face[b];
                            if (vb == 0) continue;
                            const double s = t.area2 * (t.grad[a][0] * t.grad[b][0] +
                                                        t.grad[a][1] * t.grad[b][1]);
                            if (a == b) {
                                pvals[fa_hier.levels[0].diag_slot[va]] += s;
                            } else {
                                const std::size_t sab = fa_hier.l0_slot(va, vb);
                                const std::size_t sba = fa_hier.l0_slot(vb, va);
                                if (sab != kAbsentSz) pvals[sab] += s;
                                if (sba != kAbsentSz) pvals[sba] += s;
                            }
                        }
                    }
                }
                p_amg.update_values(pvals);
                (void)p_amg.solve(rhs_u, sol_u, 1e-9, 400);
                (void)p_amg.solve(rhs_v, sol_v, 1e-9, 400);
                solved = true;
            }
            if (solved) {
                seed_ok = true;
                for (std::size_t i = 0; i < nv; ++i) {
                    uv[i] = {sol_u[i], sol_v[i]};
                    if (!std::isfinite(uv[i][0]) || !std::isfinite(uv[i][1])) {
                        seed_ok = false;
                        break;
                    }
                }
                if (seed_ok && !(min_minor_sv(uv) > 1e-6)) seed_ok = false;
                if (seed_ok) {
                    e_seed_cached = compute_energy(uv);
                    if (!std::isfinite(e_seed_cached)) seed_ok = false;
                }
                if (seed_ok) used_poisson = true;
            }
        }

        // Tier 2: Centered convex-lens Tutte fallback (hole-capped when genus-0 with internal holes)
        // with bit-exact power-of-2 scaling and guarded Kabsch rotation.
        std::vector<std::vector<std::size_t>> hole_rings_saved;
        std::vector<UV> apex_uv;
        if (!seed_ok) {
            bool tutte_ok = false;
            if (use_hole_capped_path && !hole_topo.loops.empty()) {
                hole_rings_saved.reserve(hole_topo.loops.size() - 1);
                for (std::size_t li = 0; li < hole_topo.loops.size(); ++li) {
                    if (li != hole_topo.outer_idx) hole_rings_saved.push_back(hole_topo.loops[li]);
                }
                tutte_ok = solve_convex_lens_tutte_with_holes(
                    comp, hole_topo.loops[hole_topo.outer_idx], hole_rings_saved, uv, &apex_uv,
                    opt.umbilicus.empty() ? nullptr : &opt.umbilicus);
            } else {
                if (!has_cut_disk) {
                    cut_disk = cut_component(comp);
                    has_cut_disk = true;
                }
                tutte_ok = solve_convex_lens_tutte(
                    cut_disk, uv, opt.umbilicus.empty() ? nullptr : &opt.umbilicus);
            }
            if (tutte_ok) {
                double sum_uv_area = 0.0;
                bool all_pos = true;
                bool all_neg = true;
                for (std::size_t fi = 0; fi < nf; ++fi) {
                    const auto& t = tris[fi];
                    const auto j = t.jacobian(uv);
                    const double det = j[0] * j[3] - j[1] * j[2];
                    if (!std::isfinite(det) || det == 0.0) {
                        all_pos = false;
                        all_neg = false;
                        break;
                    }
                    if (det < 0.0) all_pos = false;
                    if (det > 0.0) all_neg = false;
                    sum_uv_area += 0.5 * t.area2 * det;
                }
                if (all_neg) {
                    for (auto& p : uv) p[1] = -p[1];
                    for (auto& p : apex_uv) p[1] = -p[1];
                    sum_uv_area = -sum_uv_area;
                    all_pos = true;
                }
                if (all_pos && sum_uv_area > 0.0 && std::isfinite(sum_uv_area)) {
                    const double raw_sc = std::sqrt(total_area / sum_uv_area);
                    const double sc_arg = raw_sc * 1.4142135623730951;
                    const double sc = std::isfinite(sc_arg) && sc_arg > 0.0
                                          ? std::ldexp(1.0, std::ilogb(sc_arg))
                                          : 1.0;
                    for (auto& p : uv) {
                        p[0] *= sc;
                        p[1] *= sc;
                    }
                    for (auto& p : apex_uv) {
                        p[0] *= sc;
                        p[1] *= sc;
                    }
                    const double thresh = 1e-12;
                    double tr = 0.0, skew = 0.0;
                    for (const auto& t : tris) {
                        const auto j = t.jacobian(uv);
                        tr += t.area2 * (j[0] + j[3]);
                        skew += t.area2 * (j[2] - j[1]);
                    }
                    const double ang = std::atan2(skew, tr);
                    const double ca = std::cos(-ang), sa = std::sin(-ang);
                    std::vector<UV> rot(nv);
                    for (std::size_t i = 0; i < nv; ++i) {
                        rot[i] = {ca * uv[i][0] - sa * uv[i][1], sa * uv[i][0] + ca * uv[i][1]};
                    }
                    if (min_minor_sv(rot) >= thresh && std::isfinite(compute_energy(rot))) {
                        uv.swap(rot);
                        for (auto& p : apex_uv) {
                            p = {ca * p[0] - sa * p[1], sa * p[0] + ca * p[1]};
                        }
                        seed_ok = true;
                    } else if (min_minor_sv(uv) >= thresh && std::isfinite(compute_energy(uv))) {
                        seed_ok = true;
                    }
                }
            }
        }

        // Tier 3: Adaptive geodesic dual-BFS bisection when conformal underflow or flips persist.
        if (!seed_ok) {
            require(orig_mesh_ref.faces.size() > 2,
                    "initial flattening seed contains flipped or singular faces on irreducible chart");
            report.used_poisson_seed = false;
            ChartInput bisect_in = is_inplace ? ChartInput{mesh, normals} : std::move(cur_original);
            auto children = bisect_component(bisect_in);
            for (std::size_t ci = children.size(); ci-- > 0;) {
                work.push_back({std::move(children[ci]), false, false});
            }
            continue;
        }

        if (!used_poisson) report.used_poisson_seed = false;
        ++flattened_charts;

        // Local flip-free 1-ring inflation for any severely compressed Tutte boundary-bay faces
        // (minor < 1e-3) so extreme 1/det^2 terms do not swamp global FP64 line search.
        // Runs before virtual hole-cap scaffold assembly with per-step 0.5*max_edge clamping;
        // any curved hole that becomes non-star-shaped afterward is triangulated by 2D ear-clipping.
        auto run_local_1ring_inflation = [&](std::size_t cur_nv, std::size_t real_nf) {
            if (!(min_minor_sv(uv) < 1e-3)) return;
            const std::uint32_t* vfp = fa_vf_ptr.data();
            const FaVertFaceRef* vfrp = fa_vf_refs.data();
            auto star_energy = [&](std::size_t v, const UV& pos) noexcept -> double {
                const UV saved = uv[v];
                uv[v] = pos;
                long double sum = 0.0L;
                bool ok = true;
                for (std::uint32_t p = vfp[v]; p < vfp[v + 1]; ++p) {
                    const AlignTri& t = tp[vfrp[p].fi];
                    const auto [a, b, c, d] = t.jacobian(uv);
                    const double det = a * d - b * c;
                    if (!(det > 0.0 && std::isfinite(det))) { ok = false; break; }
                    const double frob2 = a * a + b * b + c * c + d * d;
                    sum += t.area2 * frob2 * (1.0 + 1.0 / (det * det));
                }
                uv[v] = saved;
                return ok ? static_cast<double>(sum) : std::numeric_limits<double>::infinity();
            };
            std::vector<std::uint8_t> active_v(cur_nv, 0);
            std::vector<std::size_t> active_list;
            for (int pass = 0; pass < 40; ++pass) {
                active_list.clear();
                for (std::size_t fi = 0; fi < real_nf; ++fi) {
                    const auto [a, b, c, d] = tp[fi].jacobian(uv);
                    const double det = a * d - b * c;
                    const double p_v = a * a + b * b;
                    const double s_v = c * c + d * d;
                    const double r_v = a * c + b * d;
                    const double major = std::sqrt(0.5 * (p_v + s_v + std::hypot(p_v - s_v, 2.0 * r_v)));
                    const double minor = major > 0.0 ? det / major : 0.0;
                    if (minor < 1e-2) {
                        for (int k = 0; k < 3; ++k) {
                            const std::size_t vi = tp[fi].face[static_cast<std::size_t>(k)];
                            if (!active_v[vi]) { active_v[vi] = 1; active_list.push_back(vi); }
                        }
                    }
                }
                if (active_list.empty()) break;
                // Expand 1 ring around compressed vertices (including virtual hole apexes) so neighbors yield room.
                const std::size_t seed_cnt = active_list.size();
                for (std::size_t ai = 0; ai < seed_cnt; ++ai) {
                    const std::size_t v = active_list[ai];
                    for (std::uint32_t p = vfp[v]; p < vfp[v + 1]; ++p) {
                        const Face& f = tp[vfrp[p].fi].face;
                        for (int k = 0; k < 3; ++k) {
                            const std::size_t nb = f[static_cast<std::size_t>(k)];
                            if (!active_v[nb]) { active_v[nb] = 1; active_list.push_back(nb); }
                        }
                    }
                }
                bool any_moved = false;
                for (std::size_t v : active_list) {
                    double h00 = 0.0, h01 = 0.0, h11 = 0.0;
                    double g0 = 0.0, g1 = 0.0;
                    const double e0 = star_energy(v, uv[v]);
                    if (!std::isfinite(e0)) continue;
                    for (std::uint32_t p = vfp[v]; p < vfp[v + 1]; ++p) {
                        const auto& ref = vfrp[p];
                        const AlignTri& t = tp[ref.fi];
                        const auto [a, b, c, d] = t.jacobian(uv);
                        const double det = a * d - b * c;
                        if (!(det > 0.0 && std::isfinite(det))) continue;
                        const double p_v = a * a + b * b;
                        const double s_v = c * c + d * d;
                        const double r_v = a * c + b * d;
                        const double gap = std::hypot(p_v - s_v, 2.0 * r_v);
                        const double major = std::sqrt(0.5 * (p_v + s_v + gap));
                        if (!(major > 0.0 && std::isfinite(major))) continue;
                        const double minor = det / major;
                        if (!(minor > 0.0 && std::isfinite(minor))) continue;
                        const double w1 = sd_weight(major);
                        const double w2 = sd_weight(minor);
                        const double mid = 0.5 * (w1 + w2);
                        const double half = 0.5 * (w1 - w2);
                        const double xx = gap > 0.0 ? (p_v - s_v) / gap : 1.0;
                        const double xy = gap > 0.0 ? 2.0 * r_v / gap : 0.0;
                        const double qxx = mid + half * xx;
                        const double qxy = half * xy;
                        const double qyy = mid - half * xx;
                        const double nrot = std::hypot(a + d, c - b);
                        if (!(nrot > 1e-24 && std::isfinite(nrot))) continue;
                        const double co = (a + d) / nrot;
                        const double si = (c - b) / nrot;
                        const double d00 = co - a, d01 = -si - b, d10 = si - c, d11 = co - d;
                        const double r0x = qxx * d00 + qxy * d10;
                        const double r0y = qxy * d00 + qyy * d10;
                        const double r1x = qxx * d01 + qxy * d11;
                        const double r1y = qxy * d01 + qyy * d11;
                        const auto [gx, gy] = t.grad[ref.corner];
                        const double s_gg = t.area2 * (gx * gx + gy * gy);
                        h00 += s_gg * qxx;
                        h01 += s_gg * qxy;
                        h11 += s_gg * qyy;
                        g0 += t.area2 * (r0x * gx + r1x * gy);
                        g1 += t.area2 * (r0y * gx + r1y * gy);
                    }
                    const double reg = 1e-8 * (h00 + h11) + 1e-12;
                    h00 += reg;
                    h11 += reg;
                    const double hdet = h00 * h11 - h01 * h01;
                    if (!(hdet > 0.0 && std::isfinite(hdet))) continue;
                    const double du0 = (h11 * g0 - h01 * g1) / hdet;
                    const double du1 = (-h01 * g0 + h00 * g1) / hdet;
                    if (!std::isfinite(du0) || !std::isfinite(du1)) continue;
                    double max_e2_v = 0.0;
                    for (std::uint32_t p = vfp[v]; p < vfp[v + 1]; ++p) {
                        const Face& f = tp[vfrp[p].fi].face;
                        for (int k = 0; k < 3; ++k) {
                            const std::size_t nb = f[static_cast<std::size_t>(k)];
                            if (nb == v) continue;
                            const double ex = uv[nb][0] - uv[v][0];
                            const double ey = uv[nb][1] - uv[v][1];
                            max_e2_v = std::max(max_e2_v, ex * ex + ey * ey);
                        }
                    }
                    const double du_len = std::hypot(du0, du1);
                    const double cap_len = 0.5 * std::sqrt(max_e2_v);
                    const double step_sc = (cap_len > 0.0 && du_len > cap_len) ? (cap_len / du_len) : 1.0;
                    double alpha = 1.0;
                    for (int bt = 0; bt < 24 && alpha > 1e-10; ++bt) {
                        const UV cand_p{uv[v][0] + alpha * step_sc * du0, uv[v][1] + alpha * step_sc * du1};
                        const double e1 = star_energy(v, cand_p);
                        if (std::isfinite(e1) && e1 < e0) {
                            uv[v] = cand_p;
                            any_moved = true;
                            break;
                        }
                        alpha *= 0.5;
                    }
                }
                for (std::size_t v : active_list) active_v[v] = 0;
                if (!any_moved) break;
            }
            e_seed_cached = std::numeric_limits<double>::quiet_NaN();
        };

        // Run local 1-ring inflation on Tier-2 Tutte seeds, then build any hole-cap scaffold before GPU/CPU SLIM.
        bool tier2_gpu_done = false;
        const bool want_hole_scaffold = use_hole_capped_path && !hole_rings_saved.empty() &&
                                        apex_uv.size() == hole_rings_saved.size();
        if (!used_poisson) {
            run_local_1ring_inflation(nv, nf);

            // Guarded bulk-only bounded anisotropic (s_u, s_v) Symmetric Dirichlet pre-scaling on
            // Tier-2 Tutte seeds: removes aspect-ratio distortion (e.g. jagged-crack barrel
            // rectangles) without letting crushed det~1e-13 boundary triangles trigger global area
            // blow-up. Both area scale (relative to physical 3D area) and per-axis ratios are
            // bounded, and candidates must preserve positivity and strictly reduce bulk energy.
            long double sum_p_blk = 0.0L, sum_s_blk = 0.0L, sum_sid2_blk = 0.0L, sum_pid2_blk = 0.0L;
            double total_area_3d = 0.0, total_area_uv = 0.0;
            std::vector<std::uint8_t> is_bulk(nf, 0);
            std::size_t n_blk = 0;
            bool stats_ok = true;
            for (std::size_t fi = 0; fi < nf; ++fi) {
                const AlignTri& t = tp[fi];
                const auto [a, b, c, d] = t.jacobian(uv);
                const double det = a * d - b * c;
                if (!(det > 0.0 && std::isfinite(det))) { stats_ok = false; break; }
                total_area_3d += 0.5 * t.area2;
                total_area_uv += 0.5 * t.area2 * det;
                const double p_v = a * a + b * b;
                const double s_v = c * c + d * d;
                const double r_v = a * c + b * d;
                const double major = std::sqrt(std::max(0.0, 0.5 * (p_v + s_v + std::hypot(p_v - s_v, 2.0 * r_v))));
                const double minor = major > 0.0 ? det / major : 0.0;
                if (minor >= 0.05 && major <= 20.0 && std::isfinite(minor) && std::isfinite(major)) {
                    const long double w = static_cast<long double>(t.area2);
                    const long double p_ld = static_cast<long double>(p_v);
                    const long double s_ld = static_cast<long double>(s_v);
                    const long double id2 = 1.0L / (static_cast<long double>(det) * static_cast<long double>(det));
                    sum_p_blk += w * p_ld;
                    sum_s_blk += w * s_ld;
                    sum_sid2_blk += w * s_ld * id2;
                    sum_pid2_blk += w * p_ld * id2;
                    is_bulk[fi] = 1;
                    ++n_blk;
                }
            }
            if (stats_ok && n_blk * 2 >= nf &&
                sum_p_blk > 0.0L && sum_s_blk > 0.0L && sum_sid2_blk > 0.0L && sum_pid2_blk > 0.0L &&
                std::isfinite(sum_p_blk) && std::isfinite(sum_s_blk) &&
                std::isfinite(sum_sid2_blk) && std::isfinite(sum_pid2_blk)) {
                auto compute_bulk_energy = [&](const std::vector<UV>& uvs) -> double {
                    long double e_sum = 0.0L;
                    long double w_sum = 0.0L;
                    for (std::size_t fi = 0; fi < nf; ++fi) {
                        if (!is_bulk[fi]) continue;
                        const AlignTri& t = tp[fi];
                        const auto [a, b, c, d] = t.jacobian(uvs);
                        const double det = a * d - b * c;
                        if (!(det > 0.0 && std::isfinite(det))) return std::numeric_limits<double>::infinity();
                        const long double f2 = static_cast<long double>(a * a + b * b + c * c + d * d);
                        const long double det_ld = static_cast<long double>(det);
                        const long double w = static_cast<long double>(t.area2);
                        e_sum += w * f2 * (1.0L + 1.0L / (det_ld * det_ld));
                        w_sum += w;
                    }
                    return (w_sum > 0.0L && std::isfinite(e_sum))
                               ? static_cast<double>(e_sum / w_sum)
                               : std::numeric_limits<double>::infinity();
                };
                const double su_raw = static_cast<double>(std::pow(sum_sid2_blk / sum_p_blk, 0.25L));
                const double sv_raw = static_cast<double>(std::pow(sum_pid2_blk / sum_s_blk, 0.25L));
                const double cur_bulk_e = compute_bulk_energy(uv);
                if (std::isfinite(su_raw) && std::isfinite(sv_raw) && su_raw > 0.0 && sv_raw > 0.0 &&
                    std::isfinite(cur_bulk_e)) {
                    const double s_area_ref =
                        (total_area_uv > 0.0 && total_area_3d > 0.0 &&
                         std::isfinite(total_area_uv) && std::isfinite(total_area_3d))
                            ? std::clamp(std::sqrt(total_area_3d / total_area_uv), 0.5, 2.0)
                            : 1.0;
                    const double s_geo = std::sqrt(su_raw * sv_raw);
                    double best_bulk_e = cur_bulk_e;
                    double best_su = 1.0, best_sv = 1.0;
                    std::vector<UV> cand_uv(nv);
                    auto try_cand = [&](double su, double sv) {
                        su = std::clamp(su, 0.25, 4.0);
                        sv = std::clamp(sv, 0.25, 4.0);
                        if (!std::isfinite(su) || !std::isfinite(sv) || !(su > 0.0 && sv > 0.0)) return;
                        for (std::size_t i = 0; i < nv; ++i) cand_uv[i] = {su * uv[i][0], sv * uv[i][1]};
                        if (!(min_minor_sv(cand_uv) >= 1e-12)) return;
                        if (!std::isfinite(compute_energy(cand_uv))) return;
                        const double be = compute_bulk_energy(cand_uv);
                        if (std::isfinite(be) && be < best_bulk_e) {
                            best_bulk_e = be;
                            best_su = su;
                            best_sv = sv;
                        }
                    };
                    if (std::isfinite(s_geo) && s_geo > 0.0) {
                        const double s_geo_clamped = std::clamp(s_geo, 0.5 * s_area_ref, 1.5 * s_area_ref);
                        try_cand(su_raw * (s_geo_clamped / s_geo), sv_raw * (s_geo_clamped / s_geo));
                        try_cand(su_raw / s_geo, sv_raw / s_geo);
                    }
                    if (best_bulk_e < cur_bulk_e) {
                        for (auto& pt : uv) {
                            pt[0] *= best_su;
                            pt[1] *= best_sv;
                        }
                        for (auto& pt : apex_uv) {
                            pt[0] *= best_su;
                            pt[1] *= best_sv;
                        }
                        e_seed_cached = std::numeric_limits<double>::quiet_NaN();
                    }
                }
            }
        }
        const double e_real_init_gpu = !gpu_fa_lib.empty() ? compute_energy(uv) : std::numeric_limits<double>::quiet_NaN();

        // Optional virtual hole-cap scaffold during SLIM (both GPU and CPU): adds 1 virtual apex
        // + |loop| low-weight barrier triangles per star-shaped internal hole (or 0-apex 2D ear-clipping
        // for curved holes) so flip_free_step prevents internal holes from ever collapsing or
        // self-overlapping in UV space. Dropped immediately after SLIM finishes.
        std::size_t nv_s = nv;
        std::size_t nf_s = nf;
        if (want_hole_scaffold) {
            const double scaf_cap = 1e-4 * (2.0 * total_area / static_cast<double>(std::max<std::size_t>(1, nf)));
            for (std::size_t hi = 0; hi < hole_rings_saved.size(); ++hi) {
                const auto& lp = hole_rings_saved[hi];
                const std::size_t m = lp.size();
                if (m < 3) continue;
                UV ap = apex_uv[hi];
                auto hole_tris_ok = [&](const UV& cand_ap, bool& flip_order) -> bool {
                    bool all_p = true, all_n = true;
                    for (std::size_t k = 0; k < m; ++k) {
                        const UV& pa = uv[lp[(k + 1) % m]];
                        const UV& pb = uv[lp[k]];
                        const double e1x = pb[0] - pa[0], e1y = pb[1] - pa[1];
                        const double e2x = cand_ap[0] - pa[0], e2y = cand_ap[1] - pa[1];
                        const double e3x = cand_ap[0] - pb[0], e3y = cand_ap[1] - pb[1];
                        const double det = e1x * e2y - e1y * e2x;
                        const double max_e2 = std::max({e1x * e1x + e1y * e1y,
                                                        e2x * e2x + e2y * e2y,
                                                        e3x * e3x + e3y * e3y});
                        if (!(std::isfinite(det) && std::isfinite(max_e2) && max_e2 > 0.0 &&
                              std::abs(det) > 1e-15 * max_e2 && std::isfinite(1.0 / det))) return false;
                        if (det < 0.0) all_p = false;
                        if (det > 0.0) all_n = false;
                    }
                    if (!all_p && !all_n) return false;
                    flip_order = all_n;
                    return true;
                };
                auto push_scaf_tri = [&](std::size_t va, std::size_t vb, std::size_t vc) -> bool {
                    const UV e1{uv[vb][0] - uv[va][0], uv[vb][1] - uv[va][1]};
                    const UV e2{uv[vc][0] - uv[va][0], uv[vc][1] - uv[va][1]};
                    const UV e3{uv[vc][0] - uv[vb][0], uv[vc][1] - uv[vb][1]};
                    const double det = e1[0] * e2[1] - e1[1] * e2[0];
                    const double max_e2 = std::max({e1[0] * e1[0] + e1[1] * e1[1],
                                                    e2[0] * e2[0] + e2[1] * e2[1],
                                                    e3[0] * e3[0] + e3[1] * e3[1]});
                    if (!(std::isfinite(det) && det > 1e-15 * max_e2 && std::isfinite(1.0 / det))) {
                        return false;
                    }
                    const double inv_det = 1.0 / det;
                    AlignTri st{};
                    st.face = {va, vb, vc};
                    st.grad[1] = {e2[1] * inv_det, -e2[0] * inv_det};
                    st.grad[2] = {-e1[1] * inv_det, e1[0] * inv_det};
                    st.grad[0] = {-(st.grad[1][0] + st.grad[2][0]), -(st.grad[1][1] + st.grad[2][1])};
                    const double grad2_sum =
                        (st.grad[0][0] * st.grad[0][0] + st.grad[0][1] * st.grad[0][1]) +
                        (st.grad[1][0] * st.grad[1][0] + st.grad[1][1] * st.grad[1][1]) +
                        (st.grad[2][0] * st.grad[2][0] + st.grad[2][1] * st.grad[2][1]);
                    if (!std::isfinite(grad2_sum)) return false;
                    st.area2 = std::min(scaf_cap, 0.25 / std::max(grad2_sum, 1e-30));
                    tris.push_back(st);
                    return true;
                };
                bool flip_ord = false;
                bool use_star = hole_tris_ok(ap, flip_ord);
                if (!use_star) {
                    UV mean{0.0, 0.0};
                    for (std::size_t v : lp) { mean[0] += uv[v][0]; mean[1] += uv[v][1]; }
                    mean[0] /= static_cast<double>(m);
                    mean[1] /= static_cast<double>(m);
                    if (hole_tris_ok(mean, flip_ord)) {
                        ap = mean;
                        use_star = true;
                    }
                }
                if (use_star) {
                    const std::size_t v_ap = uv.size();
                    const std::size_t base_nt = tris.size();
                    uv.push_back(ap);
                    bool all_added = true;
                    for (std::size_t k = 0; k < m; ++k) {
                        const std::size_t va = flip_ord ? lp[k] : lp[(k + 1) % m];
                        const std::size_t vb = flip_ord ? lp[(k + 1) % m] : lp[k];
                        if (!push_scaf_tri(va, vb, v_ap)) { all_added = false; break; }
                    }
                    if (!all_added) {
                        tris.resize(base_nt);
                        uv.pop_back();
                    }
                } else if (m <= 2048) {
                    // Non-star-shaped internal hole (e.g. curved crack after 1-ring inflation):
                    // triangulate directly by 2D ear-clipping (0 extra vertices).
                    std::vector<std::size_t> poly = lp;
                    double area2_p = 0.0;
                    for (std::size_t k = 0; k < m; ++k) {
                        const UV& p0 = uv[poly[k]];
                        const UV& p1 = uv[poly[(k + 1) % m]];
                        area2_p += p0[0] * p1[1] - p1[0] * p0[1];
                    }
                    if (area2_p < 0.0) std::reverse(poly.begin(), poly.end());
                    std::vector<Face> ear_tris;
                    ear_tris.reserve(m - 2);
                    bool ear_ok = true;
                    while (poly.size() > 3) {
                        const std::size_t n_p = poly.size();
                        std::size_t best_i = kAbsentSz;
                        double best_q = -1.0;
                        for (std::size_t i = 0; i < n_p; ++i) {
                            const std::size_t vp = poly[(i + n_p - 1) % n_p];
                            const std::size_t vc = poly[i];
                            const std::size_t vn = poly[(i + 1) % n_p];
                            const UV& a = uv[vp];
                            const UV& b = uv[vc];
                            const UV& c = uv[vn];
                            const double e1x = b[0] - a[0], e1y = b[1] - a[1];
                            const double e2x = c[0] - a[0], e2y = c[1] - a[1];
                            const double e3x = c[0] - b[0], e3y = c[1] - b[1];
                            const double det = e1x * e2y - e1y * e2x;
                            const double max_e2 = std::max({e1x * e1x + e1y * e1y,
                                                            e2x * e2x + e2y * e2y,
                                                            e3x * e3x + e3y * e3y});
                            if (!(std::isfinite(det) && max_e2 > 0.0 && det > 1e-15 * max_e2)) continue;
                            const double q = det / max_e2;
                            if (q <= best_q) continue;
                            bool contains = false;
                            const double inv_d = 1.0 / det;
                            for (std::size_t j = 0; j < n_p; ++j) {
                                const std::size_t vj = poly[j];
                                if (vj == vp || vj == vc || vj == vn) continue;
                                const double dx = uv[vj][0] - a[0];
                                const double dy = uv[vj][1] - a[1];
                                const double w1 = (dx * e2y - dy * e2x) * inv_d;
                                const double w2 = (e1x * dy - e1y * dx) * inv_d;
                                const double w0 = 1.0 - w1 - w2;
                                if (w0 >= -1e-12 && w1 >= -1e-12 && w2 >= -1e-12) {
                                    contains = true;
                                    break;
                                }
                            }
                            if (!contains) {
                                best_q = q;
                                best_i = i;
                            }
                        }
                        if (best_i == kAbsentSz) { ear_ok = false; break; }
                        const std::size_t vp = poly[(best_i + n_p - 1) % n_p];
                        const std::size_t vc = poly[best_i];
                        const std::size_t vn = poly[(best_i + 1) % n_p];
                        ear_tris.push_back({vp, vc, vn});
                        poly.erase(poly.begin() + static_cast<std::ptrdiff_t>(best_i));
                    }
                    if (ear_ok && poly.size() == 3) {
                        ear_tris.push_back({poly[0], poly[1], poly[2]});
                        const std::size_t base_nt = tris.size();
                        bool all_added = true;
                        for (const auto& ef : ear_tris) {
                            if (!push_scaf_tri(ef[0], ef[1], ef[2])) { all_added = false; break; }
                        }
                        if (!all_added) tris.resize(base_nt);
                    }
                }
            }
            nv_s = uv.size();
            nf_s = tris.size();
            tp = tris.data();
        }

        // GPU Fibre-SLIM (now supporting both regular and virtual hole-cap scaffold systems!).
        if (!gpu_fa_lib.empty()) {
            detail::SurfaceCudaPlugin plugin(gpu_fa_lib);
            if (plugin.fibre_slim != nullptr) {
                std::vector<std::int32_t> h_faces(nf_s * 3);
                std::vector<double> h_grad(nf_s * 6), h_area2(nf_s), h_seed(nv_s * 2), h_out_uv(nv_s * 2, 0.0);
                for (std::size_t fi = 0; fi < nf_s; ++fi) {
                    const AlignTri& t = tp[fi];
                    h_faces[3 * fi + 0] = static_cast<std::int32_t>(t.face[0]);
                    h_faces[3 * fi + 1] = static_cast<std::int32_t>(t.face[1]);
                    h_faces[3 * fi + 2] = static_cast<std::int32_t>(t.face[2]);
                    for (int k = 0; k < 3; ++k) {
                        h_grad[6 * fi + 2 * k + 0] = t.grad[k][0];
                        h_grad[6 * fi + 2 * k + 1] = t.grad[k][1];
                    }
                    h_area2[fi] = t.area2;
                }
                for (std::size_t i = 0; i < nv_s; ++i) {
                    h_seed[2 * i + 0] = uv[i][0];
                    h_seed[2 * i + 1] = uv[i][1];
                }
                wf_cuda_fibre_slim_in_v1 fin{};
                fin.struct_size = sizeof(fin);
                fin.device = -1;
                fin.precision_mode = detail::parse_surface_precision(opt.precision);
                fin.nv = nv_s;
                fin.nf = nf_s;
                fin.faces = h_faces.data();
                fin.grad = h_grad.data();
                fin.area2 = h_area2.data();
                fin.seed_uv = h_seed.data();
                fin.align_weight = scalar_weight;
                fin.max_iterations = static_cast<std::uint32_t>(opt.iterations);
                fin.rtol = opt.rtol;
                wf_cuda_fibre_slim_out_v1 fout{};
                fout.struct_size = sizeof(fout);
                fout.out_uv = h_out_uv.data();
                char err[512]{};
                if (plugin.fibre_slim(&fin, &fout, err, sizeof(err)) == 0) {
                    const bool gpu_finite =
                        std::isfinite(fout.initial_energy) && std::isfinite(fout.final_energy);
                    const bool gpu_stalled_early =
                        fout.converged == 0 && fout.iterations < opt.iterations && fout.iterations <= 2 &&
                        fout.initial_energy > 0.0 && fout.final_energy >= 0.999 * fout.initial_energy;
                    if (gpu_finite && !gpu_stalled_early) {
                        uv.resize(nv);
                        tris.resize(nf);
                        tp = tris.data();
                        for (std::size_t i = 0; i < nv; ++i) uv[i] = {h_out_uv[2 * i], h_out_uv[2 * i + 1]};
                        const double e_real_fin = compute_energy(uv);
                        report.initial_energy += std::isfinite(e_real_init_gpu) ? e_real_init_gpu : fout.initial_energy;
                        report.final_energy += std::isfinite(e_real_fin) ? e_real_fin : fout.final_energy;
                        report.iterations = std::max<std::size_t>(report.iterations, fout.iterations);
                        report.converged = report.converged && (fout.converged != 0);
                        if (report.stop_reason == "not_run" || fout.converged == 0) {
                            report.stop_reason = fout.converged
                                ? "gpu_converged"
                                : (fout.iterations < opt.iterations ? "gpu_step_exhausted" : "gpu_max_iterations");
                        }
                        tier2_gpu_done = true;
                    }
                }
            }
        }

        if (!tier2_gpu_done) {
        if (want_hole_scaffold && nf_s > nf) {
                e_seed_cached = std::numeric_limits<double>::quiet_NaN();
                // Rebuild edge list, vertex-face CSR, and direct/AMG structures for scaffold-augmented system.
                edges.clear();
                {
                    std::vector<std::uint32_t> u_ptr(nv_s + 1, 0);
                    for (std::size_t fi = 0; fi < nf_s; ++fi) {
                        const Face& f = tp[fi].face;
                        ++u_ptr[(f[0] < f[1] ? f[0] : f[1]) + 1];
                        ++u_ptr[(f[1] < f[2] ? f[1] : f[2]) + 1];
                        ++u_ptr[(f[2] < f[0] ? f[2] : f[0]) + 1];
                    }
                    for (std::size_t i = 0; i < nv_s; ++i) u_ptr[i + 1] += u_ptr[i];
                    std::vector<std::uint32_t> u_cur(u_ptr.begin(), u_ptr.begin() + static_cast<std::ptrdiff_t>(nv_s));
                    std::vector<std::uint32_t> v_list(u_ptr[nv_s]);
                    for (std::size_t fi = 0; fi < nf_s; ++fi) {
                        const Face& f = tp[fi].face;
                        auto add_e = [&](std::size_t a, std::size_t b) {
                            const std::size_t u = a < b ? a : b;
                            const std::size_t v = a < b ? b : a;
                            v_list[u_cur[u]++] = static_cast<std::uint32_t>(v);
                        };
                        add_e(f[0], f[1]); add_e(f[1], f[2]); add_e(f[2], f[0]);
                    }
                    edges.reserve(nf_s * 3 / 2 + nv_s);
                    for (std::size_t u = 0; u < nv_s; ++u) {
                        const std::uint32_t b = u_ptr[u], e = u_ptr[u + 1];
                        if (e - b > 1) std::sort(v_list.begin() + b, v_list.begin() + e);
                        std::uint32_t prev = kAbsent32;
                        for (std::uint32_t p = b; p < e; ++p) {
                            if (v_list[p] != prev) { prev = v_list[p]; edges.push_back({u, static_cast<std::size_t>(prev)}); }
                        }
                    }
                }
                fa_vf_ptr.assign(nv_s + 1, 0);
                fa_vf_refs.resize(nf_s * 3);
                for (std::size_t fi = 0; fi < nf_s; ++fi) {
                    const Face& f = tp[fi].face;
                    ++fa_vf_ptr[f[0] + 1]; ++fa_vf_ptr[f[1] + 1]; ++fa_vf_ptr[f[2] + 1];
                }
                for (std::size_t i = 0; i < nv_s; ++i) fa_vf_ptr[i + 1] += fa_vf_ptr[i];
                std::vector<std::uint32_t> vf_cur(fa_vf_ptr.begin(), fa_vf_ptr.begin() + static_cast<std::ptrdiff_t>(nv_s));
                for (std::size_t fi = 0; fi < nf_s; ++fi) {
                    const Face& f = tp[fi].face;
                    const auto fiu = static_cast<std::uint32_t>(fi);
                    fa_vf_refs[vf_cur[f[0]]++] = {fiu, 0};
                    fa_vf_refs[vf_cur[f[1]]++] = {fiu, 1};
                    fa_vf_refs[vf_cur[f[2]]++] = {fiu, 2};
                }
                fa_hier_ready = false;
                sym = detail::SymbolicCholesky{};
                const bool scaf_direct = !want_amg && try_analyze_direct(sym, nv_s, edges);
                if (opt.solver == "direct") {
                    require(scaf_direct, "fibre_align.solver=direct exceeded direct Cholesky limits");
                }
                fa_groups.clear();
                fa_refs.clear();
                dslot.clear();
                if (scaf_direct) {
                    struct RawFaTerm { std::uint32_t new_row; std::uint32_t fi; double s; };
                    const std::uint32_t* inv_p = sym.inv_perm.data();
                    const std::uint32_t* perm_p = sym.perm.data();
                    const std::uint32_t pin0_new = inv_p[0];
                    std::vector<std::uint32_t> c_ptr(nv_s + 1, 0);
                    for (std::size_t fi = 0; fi < nf_s; ++fi) {
                        const Face& f = tp[fi].face;
                        const std::uint32_t n0 = inv_p[f[0]], n1 = inv_p[f[1]], n2 = inv_p[f[2]];
                        ++c_ptr[n0 + 1]; ++c_ptr[n1 + 1]; ++c_ptr[n2 + 1];
                        ++c_ptr[(n0 < n1 ? n0 : n1) + 1];
                        ++c_ptr[(n0 < n2 ? n0 : n2) + 1];
                        ++c_ptr[(n1 < n2 ? n1 : n2) + 1];
                    }
                    for (std::size_t i = 0; i < nv_s; ++i) c_ptr[i + 1] += c_ptr[i];
                    std::vector<std::uint32_t> c_cur(c_ptr.begin(), c_ptr.begin() + static_cast<std::ptrdiff_t>(nv_s));
                    std::vector<RawFaTerm> raw(c_ptr[nv_s]);
                    for (std::size_t fi = 0; fi < nf_s; ++fi) {
                        const AlignTri& t = tp[fi];
                        const auto fiu = static_cast<std::uint32_t>(fi);
                        auto sv = [&](int a, int b) {
                            return t.area2 * (t.grad[a][0] * t.grad[b][0] + t.grad[a][1] * t.grad[b][1]);
                        };
                        const std::uint32_t nv3[3] = {inv_p[t.face[0]], inv_p[t.face[1]], inv_p[t.face[2]]};
                        raw[c_cur[nv3[0]]++] = {nv3[0], fiu, sv(0, 0)};
                        raw[c_cur[nv3[1]]++] = {nv3[1], fiu, sv(1, 1)};
                        raw[c_cur[nv3[2]]++] = {nv3[2], fiu, sv(2, 2)};
                        auto push_off = [&](int a, int b) {
                            const std::uint32_t na = nv3[a], nb = nv3[b];
                            const std::uint32_t c = na < nb ? na : nb;
                            const std::uint32_t r = na < nb ? nb : na;
                            raw[c_cur[c]++] = {r, fiu, sv(a, b)};
                        };
                        push_off(0, 1); push_off(0, 2); push_off(1, 2);
                    }
                    std::vector<std::uint32_t> col_ng(nv_s + 1, 0);
                    fa_pool.parallel_chunks(nv_s, 1024, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
                        for (std::size_t c = beg; c < end; ++c) {
                            const std::uint32_t b = c_ptr[c], e = c_ptr[c + 1];
                            if (b == e) continue;
                            if (e - b > 1) {
                                std::sort(raw.data() + b, raw.data() + e, [](const RawFaTerm& a, const RawFaTerm& b_t) {
                                    return a.new_row < b_t.new_row || (a.new_row == b_t.new_row && a.fi < b_t.fi);
                                });
                            }
                            std::uint32_t cnt = 1;
                            for (std::uint32_t p = b + 1; p < e; ++p) {
                                if (raw[p].new_row != raw[p - 1].new_row) ++cnt;
                            }
                            col_ng[c + 1] = cnt;
                        }
                    });
                    for (std::size_t i = 0; i < nv_s; ++i) col_ng[i + 1] += col_ng[i];
                    fa_groups.resize(col_ng[nv_s]);
                    fa_refs.resize(c_ptr[nv_s]);
                    dslot.resize(nv_s);
                    fa_pool.parallel_chunks(nv_s, 1024, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
                        for (std::size_t c = beg; c < end; ++c) {
                            const auto cu = static_cast<std::uint32_t>(c);
                            const std::uint32_t old_c = perm_p[c];
                            const std::size_t ds_c = sym.lower_slot(cu, cu);
                            dslot[old_c] = ds_c;
                            const std::uint32_t b = c_ptr[c], e = c_ptr[c + 1];
                            if (b == e) continue;
                            std::uint32_t g = col_ng[c];
                            std::uint32_t p = b;
                            while (p < e) {
                                const std::uint32_t r_cur = raw[p].new_row;
                                const std::uint32_t rb = p;
                                double psum = 0.0;
                                while (p < e && raw[p].new_row == r_cur) {
                                    fa_refs[p] = {raw[p].fi, raw[p].s};
                                    psum += raw[p].s;
                                    ++p;
                                }
                                const std::size_t sl = (r_cur == cu) ? ds_c : sym.lower_slot(r_cur, cu);
                                const std::uint8_t pin0 = (r_cur == pin0_new || cu == pin0_new) ? 1 : 0;
                                fa_groups[g++] = {sl, rb, p, psum, pin0, (r_cur == cu) ? std::uint8_t{1} : std::uint8_t{0}, old_c};
                            }
                        }
                    });
                }
        }

        // Step B: Fibre-Aligned SLIM local-global iterations (reusing precomputed fa_groups & dslot!).
        double e_cur = std::isfinite(e_seed_cached) ? e_seed_cached : compute_energy(uv);
        require(std::isfinite(e_cur), "initial flattening seed contains flipped or singular faces");
        report.initial_energy += e_cur;

        const bool use_direct_slim = !fa_groups.empty();
        detail::Block2x2Cholesky chol_s;
        if (use_direct_slim) {
            chol_s.prepare(sym, &fa_pool, false);
        }

        constexpr double kProx = 1e-5;
        std::vector<UV> rhs(nv_s), du(nv_s), cand(nv_s);
        std::vector<double> vdiag(nv_s);
        struct AmgTriSlots {
            std::array<double, 6> s{};
            std::array<std::size_t, 6> slot{};
            std::array<std::size_t, 3> rev{};
        };
        detail::Block2x2SurfaceAmg block_amg;
        std::vector<AmgTriSlots> amg_slots;
        std::vector<detail::Sym2> amg_vals;
        bool block_amg_ready = false;
        auto solve_block_amg = [&]() {
            if (!block_amg_ready) {
                if (!fa_hier_ready) {
                    fa_hier.build(nv_s, edges);
                    fa_hier_ready = true;
                }
                block_amg.prepare(fa_hier);
                amg_vals.assign(fa_hier.l0_nnz(), {});
                amg_slots.resize(nf_s);
                for (std::size_t fi = 0; fi < nf_s; ++fi) {
                    const auto& t = tris[fi];
                    auto sv = [&](int a, int b) {
                        return t.area2 * (t.grad[a][0] * t.grad[b][0] + t.grad[a][1] * t.grad[b][1]);
                    };
                    amg_slots[fi].s = {sv(0, 0), sv(1, 1), sv(2, 2), sv(0, 1), sv(0, 2), sv(1, 2)};
                    amg_slots[fi].slot = {
                        fa_hier.levels[0].diag_slot[t.face[0]],
                        fa_hier.levels[0].diag_slot[t.face[1]],
                        fa_hier.levels[0].diag_slot[t.face[2]],
                        fa_hier.l0_slot(t.face[0], t.face[1]),
                        fa_hier.l0_slot(t.face[0], t.face[2]),
                        fa_hier.l0_slot(t.face[1], t.face[2]),
                    };
                    amg_slots[fi].rev = {
                        fa_hier.l0_slot(t.face[1], t.face[0]),
                        fa_hier.l0_slot(t.face[2], t.face[0]),
                        fa_hier.l0_slot(t.face[2], t.face[1]),
                    };
                }
                block_amg_ready = true;
            }
            std::fill(amg_vals.begin(), amg_vals.end(), detail::Sym2{});
            const auto& d0 = fa_hier.levels[0].diag_slot;
            for (std::size_t i = 0; i < nv_s; ++i) {
                amg_vals[d0[i]].xx += kProx;
                amg_vals[d0[i]].yy += kProx;
            }
            for (std::size_t fi = 0; fi < nf_s; ++fi) {
                const auto& t = tris[fi];
                const auto& as = amg_slots[fi];
                for (int m = 0; m < 6; ++m) {
                    const std::size_t sl = as.slot[m];
                    if (sl == kAbsentSz) continue;
                    const double s = as.s[m];
                    amg_vals[sl].xx += s * t.qxx;
                    amg_vals[sl].xy += s * t.qxy;
                    amg_vals[sl].yy += s * t.qyy;
                }
                for (int k = 0; k < 3; ++k) {
                    const std::size_t sl = as.rev[k];
                    if (sl == kAbsentSz) continue;
                    const double s = as.s[3 + k];
                    amg_vals[sl].xx += s * t.qxx;
                    amg_vals[sl].xy += s * t.qxy;
                    amg_vals[sl].yy += s * t.qyy;
                }
            }
            block_amg.update_values(amg_vals);
            (void)block_amg.solve(rhs, du, 1e-8, 400);
        };

        std::size_t comp_iters = 0;
        bool comp_conv = false;
        double comp_grad_norm = 0.0;
        const double ideal_e = 8.0 * std::max(total_area, 1e-12);
        int small_rel_streak = 0;
        std::vector<std::array<double, 6>> face_rhs(nf_s);

        for (std::size_t iter = 0; iter < opt.iterations; ++iter) {
            auto* frhs = face_rhs.data();
            fa_pool.parallel_chunks(nf_s, 2048, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
                for (std::size_t fi = beg; fi < end; ++fi) {
                    AlignTri& t = tp[fi];
                    const auto [a, b, c, d] = t.jacobian(uv);
                    const double p = a * a + b * b;
                    const double s = c * c + d * d;
                    const double r = a * c + b * d;
                    const double gap = std::hypot(p - s, 2.0 * r);
                    const double major = std::sqrt(0.5 * (p + s + gap));
                    const double minor = (a * d - b * c) / major;
                    require(std::isfinite(major) && std::isfinite(minor) && minor > 0.0,
                            "singular Jacobian in fibre-aligned SLIM");
                    const auto ref=penalty(fi);
                    const double w1 = (1.+ref.border)*sd_weight(major);
                    const double w2 = (1.+ref.border)*sd_weight(minor);
                    const double lam=alignment(fi);
                    const double mid = 0.5 * (w1 + w2);
                    const double half = 0.5 * (w1 - w2);
                    const double xx = gap > 0.0 ? (p - s) / gap : 1.0;
                    const double xy = gap > 0.0 ? 2.0 * r / gap : 0.0;
                    const double qxx = mid + half * xx;
                    const double qxy = half * xy;
                    const double qyy = mid - half * xx;
                    t.qxx = qxx + lam;
                    t.qxy = qxy;
                    t.qyy = qyy + lam;

                    const double nrot = std::hypot(a + d, c - b);
                    const double co = (a + d) / nrot;
                    const double si = (c - b) / nrot;
                    const double d00 = co - a, d01 = -si - b, d10 = si - c, d11 = co - d;
                    const double r0x = qxx * d00 + qxy * d10 + lam * (1.0 - a);
                    const double r0y = qxy * d00 + qyy * d10 + lam * (-c);
                    const double r1x = qxx * d01 + qxy * d11 + lam * (-b);
                    const double r1y = qxy * d01 + qyy * d11 + lam * (1.0 - d);
                    auto& out_r = frhs[fi];
                    for (int k = 0; k < 3; ++k) {
                        const auto [gx, gy] = t.grad[k];
                        out_r[2 * k] = t.area2 * (r0x * gx + r1x * gy);
                        out_r[2 * k + 1] = t.area2 * (r0y * gx + r1y * gy);
                    }
                }
            });

            UV* rhsp = rhs.data();
            double* vdp = vdiag.data();
            const std::uint32_t* vfp = fa_vf_ptr.data();
            const FaVertFaceRef* vfrp = fa_vf_refs.data();
            fa_pool.parallel_chunks(nv_s, 2048, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
                for (std::size_t v = beg; v < end; ++v) {
                    double r0 = 0.0, r1 = 0.0;
                    const std::uint32_t pe = vfp[v + 1];
                    for (std::uint32_t p = vfp[v]; p < pe; ++p) {
                        const auto& ref = vfrp[p];
                        const auto& fr = frhs[ref.fi];
                        r0 += fr[2 * ref.corner];
                        r1 += fr[2 * ref.corner + 1];
                    }
                    rhsp[v] = {r0, r1};
                }
            });

            if (use_direct_slim) {
                const FaSlotGroup* fgp = fa_groups.data();
                const FaFaceRef* frp_s = fa_refs.data();
                const std::size_t ng = fa_groups.size();
                auto scatter_direct_mat = [&](double mult) {
                    chol_s.clear_values();
                    fa_pool.parallel_chunks(ng, 4096, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
                        for (std::size_t g = beg; g < end; ++g) {
                            const FaSlotGroup& fg = fgp[g];
                            double a00 = 0.0, a01 = 0.0, a11 = 0.0;
                            for (std::uint32_t p = fg.ref_beg; p < fg.ref_end; ++p) {
                                const FaFaceRef& ref = frp_s[p];
                                const AlignTri& t = tp[ref.fi];
                                const double s = ref.s;
                                a00 += s * t.qxx;
                                a01 += s * t.qxy;
                                a11 += s * t.qyy;
                            }
                            if (fg.is_diag) {
                                const double qtr = a00 + a11;
                                vdp[fg.diag_old_v] = qtr;
                                const double reg = kProx + mult * qtr;
                                a00 += reg;
                                a11 += reg;
                            }
                            chol_s.set_symmetric_2x2(fg.slot, a00, a01, a11);
                        }
                    });
                };
                bool factor_ok = false;
                for (double mult : {1e-8, 1e-6, 1e-4, 1e-2}) {
                    scatter_direct_mat(mult);
                    if (chol_s.factor()) {
                        factor_ok = true;
                        break;
                    }
                }
                if (factor_ok) chol_s.solve_into(rhs, du);
                else solve_block_amg();
            } else {
                solve_block_amg();
            }

            double grad_sq = 0.0;
            for (std::size_t v = 0; v < nv_s; ++v) grad_sq += rhs[v][0] * rhs[v][0] + rhs[v][1] * rhs[v][1];
            const double iter_grad_norm = std::sqrt(grad_sq / static_cast<double>(std::max<std::size_t>(1, 2 * nv_s)));
            comp_grad_norm = iter_grad_norm;

            double step = flip_free_step(tris, uv, du, &fa_pool);
            double e_next = e_cur;
            bool accepted = false;
            for (int bt = 0; bt < 24 && step > 1e-12; ++bt) {
                UV* cp = cand.data();
                const UV* up = uv.data();
                const UV* dup = du.data();
                fa_pool.parallel_chunks(nv_s, 8192, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
                    for (std::size_t i = beg; i < end; ++i) {
                        cp[i] = {up[i][0] + step * dup[i][0], up[i][1] + step * dup[i][1]};
                    }
                });
                e_next = compute_energy(cand);
                if (std::isfinite(e_next) && e_next < e_cur) {
                    uv.swap(cand);
                    accepted = true;
                    break;
                }
                step *= 0.5;
            }
            comp_iters = iter + 1;
            if (!accepted) {
                // Only declare convergence on step exhaustion if the gradient is genuinely near-zero.
                const double scale_g = std::max(1.0, e_cur / static_cast<double>(std::max<std::size_t>(1, nv_s)));
                comp_conv = (iter_grad_norm <= 1e-3 * scale_g);
                if (report.stop_reason == "not_run" || report.stop_reason == "rtol")
                    report.stop_reason = comp_conv ? "stationary" : "step_exhausted";
                break;
            }
            const double rel = (e_cur - e_next) / std::max(e_cur, 1.0);
            e_cur = e_next;
            if (rel <= opt.rtol) {
                ++small_rel_streak;
                // Do not falsely stop after a couple of iterations when a handful of extreme
                // Tutte sliver triangles dominate e_cur (>> 16 * ideal isometric energy).
                if (e_cur <= 16.0 * ideal_e || (iter >= 20 && small_rel_streak >= 3)) {
                    comp_conv = true;
                    if (report.stop_reason == "not_run") report.stop_reason = "rtol";
                    break;
                }
            } else {
                small_rel_streak = 0;
            }
        }
        // Discard virtual hole-cap scaffold vertices and faces before metrics and output packing.
        if (nv_s > nv || nf_s > nf) {
            uv.resize(nv);
            tris.resize(nf);
            tp = tris.data();
        }
        if (!comp_conv && report.stop_reason != "step_exhausted") report.stop_reason = "max_iterations";
        report.grad_norm = std::max(report.grad_norm, comp_grad_norm);
        report.iterations = std::max(report.iterations, comp_iters);
        report.converged = report.converged && comp_conv;
        report.final_energy += e_cur;
        }  // end if (!tier2_gpu_done)
        }  // end if (!gpu_done)

        // Collect quality metrics in parallel before translation-only packing.
        {
            for (std::size_t fi=0;fi<nf;++fi) {
                report.weight_sum+=alignment(fi);
                report.border_faces+=weighted && constraints[fi].border>0;
            }
            for (std::size_t fi = 0; fi < nf; ++fi) if (obs_f[fi] > 0) {
                report.v_faces += (families[fi] & 1u) != 0;
                report.h_faces += (families[fi] & 2u) != 0;
            }
            const std::size_t old_st = stretches.size();
            stretches.resize(old_st + nf);
            std::vector<double> loc_ortho(nf, -1.0), loc_aspect(nf, -1.0), loc_angle(nf, -1.0);
            const std::size_t nt = (nf < 8192) ? 1 : std::clamp<std::size_t>(nf / 4096, 1, fa_pool.size());
            std::vector<std::size_t> flp_cnt(nt, 0);
            fa_pool.parallel_chunks(nf, 4096, [&](std::size_t tid, std::size_t, std::size_t beg, std::size_t end) {
                std::size_t flp = 0;
                for (std::size_t fi = beg; fi < end; ++fi) {
                    const auto [a, b, c, d] = tp[fi].jacobian(uv);
                    const double det = a * d - b * c;
                    if (!(det > 0.0 && std::isfinite(det))) ++flp;
                    const double p = a * a + b * b;
                    const double s = c * c + d * d;
                    const double r = a * c + b * d;
                    const double gap = std::hypot(p - s, 2.0 * r);
                    const double s1 = std::sqrt(std::max(0.0, 0.5 * (p + s + gap)));
                    const double s2 = s1 > 0.0 ? det / s1 : 0.0;
                    stretches[old_st + fi] = std::max(std::abs(s1 - 1.0), std::abs(s2 - 1.0));

                    const double len_h = std::hypot(a, c);
                    const double len_v = std::hypot(b, d);
                    if (len_h > 1e-12 && len_v > 1e-12) {
                        const double cos_ang = std::clamp((a * b + c * d) / (len_h * len_v), -1.0, 1.0);
                        const double ang_deg = std::acos(cos_ang) * (180.0 / kPi);
                        loc_ortho[fi] = std::abs(90.0 - ang_deg);
                        loc_aspect[fi] = std::abs(len_h / len_v - 1.0);
                        const double ah = std::abs(std::atan2(c, a)) * (180.0 / kPi);
                        const double av = std::abs(std::atan2(-b, d)) * (180.0 / kPi);
                        loc_angle[fi] = std::max(ah, av);
                    }
                }
                flp_cnt[tid] = flp;
            });
            for (std::size_t fc : flp_cnt) report.flipped_faces += fc;
            for (std::size_t fi = 0; fi < nf; ++fi) {
                if (loc_ortho[fi] >= 0.0) {
                    ortho_errs.push_back(loc_ortho[fi]);
                    aspect_errs.push_back(loc_aspect[fi]);
                    angle_errs.push_back(loc_angle[fi]);
                }
            }
        }

        // Translation-only packing (preserves H -> +U, V -> +V with zero rotation).
        double min_u = std::numeric_limits<double>::infinity();
        double max_u = -std::numeric_limits<double>::infinity();
        double min_v = std::numeric_limits<double>::infinity();
        for (const auto& p : uv) {
            min_u = std::min(min_u, p[0]);
            max_u = std::max(max_u, p[0]);
            min_v = std::min(min_v, p[1]);
        }
        if (is_inplace && !has_cut_disk && flattened_charts == 1 && work.empty()) {
            UV* uvp = uv.data();
            fa_pool.parallel_chunks(nv, 8192, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
                for (std::size_t i = beg; i < end; ++i) {
                    uvp[i][0] -= min_u;
                    uvp[i][1] -= min_v;
                }
            });
            mesh.uv = std::move(uv);
            wrote_inplace_uv = true;
        } else {
            const std::size_t v_base = packed_mesh.vertices.size();
            packed_mesh.vertices.reserve(v_base + nv);
            packed_mesh.uv.reserve(v_base + nv);
            packed_mesh.faces.reserve(packed_mesh.faces.size() + nf);
            for (std::size_t i = 0; i < nv; ++i) {
                packed_mesh.vertices.push_back(comp.vertices[i]);
                packed_mesh.uv.push_back({uv[i][0] - min_u + cursor_u, uv[i][1] - min_v});
            }
            for (const auto& f : comp.faces) {
                packed_mesh.faces.push_back({v_base + f[0], v_base + f[1], v_base + f[2]});
            }
            cursor_u += (max_u - min_u) + pack_margin;
        }
    }

    report.components = flattened_charts;
    report.stretch_median = percentile(stretches, 0.5);
    report.stretch_p95 = percentile(stretches, 0.95);
    report.stretch_max = stretches.empty() ? 0.0 : *std::max_element(stretches.begin(), stretches.end());
    report.ortho_error_deg_p95 = percentile(ortho_errs, 0.95);
    report.aspect_error_p95 = percentile(aspect_errs, 0.95);
    report.frame_angle_deg_p95 = percentile(angle_errs, 0.95);

    if (opt.max_p95_stretch) {
        require(report.stretch_p95 <= *opt.max_p95_stretch,
                "fibre-aligned SLIM p95 stretch exceeds max_p95_stretch gate");
    }

    // Update mesh UVs/vertices/faces. If no component needed cutting, vertex count matches caller's normals.
    if (!wrote_inplace_uv) mesh = std::move(packed_mesh);
    return report;
}

FibreAlignReport flatten_fibre_aligned(Mesh& mesh, const std::vector<Vec>& normals,
                                       const FibreAlignOptions& opt,
                                       const std::vector<FibrePolyline>& fibres) {
    return flatten_fibre_impl(mesh, normals, opt, fibres, false);
}

Grid rasterize_smooth_grid(const Mesh& mesh, const std::vector<Vec>& normals,
                           double pitch_um, std::size_t max_pixels,
                           const Path* cuda_surface) {
    require_arg(!mesh.vertices.empty() && !mesh.faces.empty(), "cannot rasterize empty mesh");
    require_arg(mesh.uv.size() == mesh.vertices.size(), "mesh lacks per-vertex UV coordinates");
    require_arg(normals.size() == mesh.vertices.size(), "normals size mismatch");
    require_arg(std::isfinite(pitch_um) && pitch_um > 0.0, "pitch_um must be positive and finite");

    double min_u = std::numeric_limits<double>::infinity();
    double max_u = -std::numeric_limits<double>::infinity();
    double min_v = std::numeric_limits<double>::infinity();
    double max_v = -std::numeric_limits<double>::infinity();
    for (const auto& uv : mesh.uv) {
        require_arg(std::isfinite(uv[0]) && std::isfinite(uv[1]), "nonfinite UV coordinate");
        min_u = std::min(min_u, uv[0]);
        max_u = std::max(max_u, uv[0]);
        min_v = std::min(min_v, uv[1]);
        max_v = std::max(max_v, uv[1]);
    }
    const std::size_t width = std::max<std::size_t>(
        2, static_cast<std::size_t>(std::ceil((max_u - min_u) / pitch_um)) + 1);
    const std::size_t height = std::max<std::size_t>(
        2, static_cast<std::size_t>(std::ceil((max_v - min_v) / pitch_um)) + 1);
    require(width <= max_pixels / height, "raster dimensions exceed max_pixels budget");

    // Unmask discrete pixel bridges ONLY where a folded/degenerate raster triangle demonstrably
    // crosses an open UV gap outside `mesh`'s continuous triangle domain (e.g. a sub-pixel crack
    // or boundary notch). Interior mesh folds and oppositely oriented secondary charts are never
    // pruned so downstream surface_audit sees every genuine geometric defect.
    auto prune_folded_raster_bridges = [&](Grid& g) {
        if (g.mask.shape.size() != 2) return;
        const std::size_t h = g.mask.shape[0];
        const std::size_t w = g.mask.shape[1];
        if (h < 2 || w < 2) return;
        const std::size_t pixels = h * w;
        const double nan_v = std::numeric_limits<double>::quiet_NaN();
        double* xyz = g.xyz.data.data();
        double* nrm = g.normals.data.data();
        double* msk = g.mask.data.data();

        auto pt_at = [&](std::size_t pid) noexcept -> Vec {
            return {xyz[pid * 3 + 0], xyz[pid * 3 + 1], xyz[pid * 3 + 2]};
        };
        auto nrm_at = [&](std::size_t pid) noexcept -> Vec {
            return {nrm[pid * 3 + 0], nrm[pid * 3 + 1], nrm[pid * 3 + 2]};
        };
        auto for_each_tri = [&](auto&& fn) {
            for (std::size_t r = 1; r < h; ++r) {
                for (std::size_t c = 1; c < w; ++c) {
                    const std::size_t a = (r - 1) * w + c - 1;
                    const std::size_t b = (r - 1) * w + c;
                    const std::size_t cc = r * w + c;
                    const std::size_t d = r * w + c - 1;
                    const bool ma = msk[a] > 0.0;
                    const bool mb = msk[b] > 0.0;
                    const bool mc = msk[cc] > 0.0;
                    const bool md = msk[d] > 0.0;
                    if (ma && mc) {
                        if (mb) fn(a, b, cc);
                        if (md) fn(cc, d, a);
                    } else if (mb && md) {
                        if (ma) fn(d, a, b);
                        if (mc) fn(b, cc, d);
                    }
                }
            }
        };

        // Compute 4-connected mask components and per-component majority orientation so an
        // oppositely oriented secondary chart is never confused with a folded bridge.
        std::vector<std::uint32_t> comp_id(pixels, kAbsent32);
        std::vector<std::size_t> bfs_q;
        std::size_t total_covered = 0;
        std::uint32_t n_comps = 0;
        for (std::size_t pid = 0; pid < pixels; ++pid) {
            if (!(msk[pid] > 0.0)) continue;
            ++total_covered;
            if (comp_id[pid] != kAbsent32) continue;
            const std::uint32_t cid = n_comps++;
            bfs_q.clear();
            comp_id[pid] = cid;
            bfs_q.push_back(pid);
            for (std::size_t qi = 0; qi < bfs_q.size(); ++qi) {
                const std::size_t cur = bfs_q[qi];
                const std::size_t r = cur / w, c = cur % w;
                auto try_push = [&](std::size_t nb) {
                    if (msk[nb] > 0.0 && comp_id[nb] == kAbsent32) {
                        comp_id[nb] = cid;
                        bfs_q.push_back(nb);
                    }
                };
                if (r > 0) try_push(cur - w);
                if (r + 1 < h) try_push(cur + w);
                if (c > 0) try_push(cur - 1);
                if (c + 1 < w) try_push(cur + 1);
            }
        }
        if (n_comps == 0) return;

        std::vector<std::size_t> pos_v(n_comps, 0), neg_v(n_comps, 0);
        std::vector<std::uint8_t> was_in_tri(pixels, 0);
        for_each_tri([&](std::size_t i0, std::size_t i1, std::size_t i2) {
            was_in_tri[i0] = was_in_tri[i1] = was_in_tri[i2] = 1;
            const Vec fn = cross(sub(pt_at(i1), pt_at(i0)), sub(pt_at(i2), pt_at(i1)));
            const double jac = norm(fn);
            if (!(jac > 0.0 && std::isfinite(jac))) return;
            const std::uint32_t cid = comp_id[i0];
            if (cid == kAbsent32) return;
            const double d0 = dot(nrm_at(i0), fn);
            if (d0 > 0.0) ++pos_v[cid];
            else if (d0 < 0.0) ++neg_v[cid];
        });
        std::vector<double> comp_orient(n_comps, 0.0);
        for (std::uint32_t cid = 0; cid < n_comps; ++cid) {
            if (pos_v[cid] > 0 || neg_v[cid] > 0) {
                comp_orient[cid] = (pos_v[cid] >= neg_v[cid]) ? 1.0 : -1.0;
            }
        }

        // Lazy row-strip UV triangle lookup built only when at least one bad raster triangle exists.
        struct UvTriBox {
            double ax, ay, bax, bay, cax, cay, inv_det;
            double cmin, cmax, rmin, rmax;
        };
        bool uv_index_ready = false;
        const std::size_t idx_strip_rows = std::clamp<std::size_t>((h + 63) / 64, 4, 32);
        const std::size_t idx_nstrips = (h + idx_strip_rows - 1) / idx_strip_rows;
        std::vector<UvTriBox> uv_boxes;
        std::vector<std::vector<std::uint32_t>> uv_strips;
        auto ensure_uv_index = [&]() {
            if (uv_index_ready) return;
            uv_index_ready = true;
            const double inv_p = 1.0 / pitch_um;
            const std::size_t nf_m = mesh.faces.size();
            uv_boxes.reserve(nf_m);
            uv_strips.assign(idx_nstrips, {});
            const double max_hi = static_cast<double>(h - 1);
            for (std::size_t fi = 0; fi < nf_m; ++fi) {
                const Face& f = mesh.faces[fi];
                const double ax = (mesh.uv[f[0]][0] - min_u) * inv_p;
                const double ay = (mesh.uv[f[0]][1] - min_v) * inv_p;
                const double bx = (mesh.uv[f[1]][0] - min_u) * inv_p;
                const double by = (mesh.uv[f[1]][1] - min_v) * inv_p;
                const double cx = (mesh.uv[f[2]][0] - min_u) * inv_p;
                const double cy = (mesh.uv[f[2]][1] - min_v) * inv_p;
                const double bax = bx - ax, bay = by - ay;
                const double cax = cx - ax, cay = cy - ay;
                const double det = bax * cay - bay * cax;
                if (!(std::abs(det) > 1e-24)) continue;
                const double cmin = std::min({ax, bx, cx});
                const double cmax = std::max({ax, bx, cx});
                const double rmin = std::min({ay, by, cy});
                const double rmax = std::max({ay, by, cy});
                const auto bi = static_cast<std::uint32_t>(uv_boxes.size());
                uv_boxes.push_back({ax, ay, bax, bay, cax, cay, 1.0 / det, cmin, cmax, rmin, rmax});
                const std::size_t s0 = static_cast<std::size_t>(std::clamp(std::floor(rmin), 0.0, max_hi)) / idx_strip_rows;
                const std::size_t s1 = static_cast<std::size_t>(std::clamp(std::ceil(rmax), 0.0, max_hi)) / idx_strip_rows;
                for (std::size_t s = s0; s <= s1; ++s) uv_strips[s].push_back(bi);
            }
        };
        auto uv_covered = [&](double col, double row) -> bool {
            ensure_uv_index();
            if (row < -1e-6 || row > static_cast<double>(h - 1) + 1e-6 ||
                col < -1e-6 || col > static_cast<double>(w - 1) + 1e-6) return false;
            const std::size_t s = static_cast<std::size_t>(
                std::clamp(std::floor(row), 0.0, static_cast<double>(h - 1))) / idx_strip_rows;
            for (std::uint32_t bi : uv_strips[s]) {
                const auto& tb = uv_boxes[bi];
                if (col < tb.cmin - 1e-6 || col > tb.cmax + 1e-6 ||
                    row < tb.rmin - 1e-6 || row > tb.rmax + 1e-6) continue;
                const double dx = col - tb.ax;
                const double dy = row - tb.ay;
                const double w1 = (dx * tb.cay - dy * tb.cax) * tb.inv_det;
                const double w2 = (tb.bax * dy - tb.bay * dx) * tb.inv_det;
                const double w0 = 1.0 - w1 - w2;
                if (w0 >= -1e-6 && w1 >= -1e-6 && w2 >= -1e-6) return true;
            }
            return false;
        };

        auto is_mask_boundary = [&](std::size_t pid) noexcept -> bool {
            const std::size_t r = pid / w;
            const std::size_t c = pid % w;
            if (r == 0 || r + 1 == h || c == 0 || c + 1 == w) return true;
            return !(msk[pid - 1] > 0.0 && msk[pid + 1] > 0.0 &&
                     msk[pid - w] > 0.0 && msk[pid + w] > 0.0);
        };

        const std::size_t max_prune = std::max<std::size_t>(16, total_covered / 100);
        std::size_t total_pruned = 0;
        std::vector<std::uint8_t> drop(pixels, 0);
        for (int pass = 0; pass < 4 && total_pruned < max_prune; ++pass) {
            std::fill(drop.begin(), drop.end(), std::uint8_t{0});
            std::size_t pass_drops = 0;
            for_each_tri([&](std::size_t i0, std::size_t i1, std::size_t i2) {
                const std::uint32_t cid = comp_id[i0];
                if (cid == kAbsent32 || comp_orient[cid] == 0.0) return;
                const double orient = comp_orient[cid];
                const Vec fn = cross(sub(pt_at(i1), pt_at(i0)), sub(pt_at(i2), pt_at(i1)));
                const double jac = norm(fn);
                bool bad = !(jac > 0.0 && std::isfinite(jac));
                if (!bad) {
                    for (std::size_t q : {i0, i1, i2}) {
                        const double al = dot(nrm_at(q), fn) / jac;
                        if (!std::isfinite(al) || orient * al <= 0.0) {
                            bad = true;
                            break;
                        }
                    }
                }
                if (!bad) return;
                // Only prune if at least one triangle edge demonstrably crosses an open UV mesh gap.
                const std::array<std::pair<std::size_t, std::size_t>, 3> tri_edges{
                    std::pair<std::size_t, std::size_t>{i0, i1},
                    std::pair<std::size_t, std::size_t>{i1, i2},
                    std::pair<std::size_t, std::size_t>{i2, i0}};
                for (const auto& [u, v] : tri_edges) {
                    const double ru = static_cast<double>(u / w), cu = static_cast<double>(u % w);
                    const double rv = static_cast<double>(v / w), cv = static_cast<double>(v % w);
                    int first_miss = -1, last_miss = -1;
                    for (int s = 1; s <= 7; ++s) {
                        const double t = static_cast<double>(s) / 8.0;
                        if (!uv_covered(cu + t * (cv - cu), ru + t * (rv - ru))) {
                            if (first_miss < 0) first_miss = s;
                            last_miss = s;
                        }
                    }
                    if (first_miss < 0) continue;
                    // Prefer unmasking the side closest to the UV gap (or discrete boundary).
                    const int sum_miss = first_miss + last_miss;
                    if (sum_miss < 8) {
                        if (!drop[u]) { drop[u] = 1; ++pass_drops; }
                    } else if (sum_miss > 8) {
                        if (!drop[v]) { drop[v] = 1; ++pass_drops; }
                    } else {
                        const bool bu = is_mask_boundary(u);
                        const bool bv = is_mask_boundary(v);
                        if (bu && !bv) {
                            if (!drop[u]) { drop[u] = 1; ++pass_drops; }
                        } else if (bv && !bu) {
                            if (!drop[v]) { drop[v] = 1; ++pass_drops; }
                        } else {
                            const std::size_t pick = u < v ? u : v;
                            if (!drop[pick]) { drop[pick] = 1; ++pass_drops; }
                        }
                    }
                }
            });
            if (pass_drops == 0 || total_pruned + pass_drops > max_prune) break;
            for (std::size_t pid = 0; pid < pixels; ++pid) {
                if (!drop[pid]) continue;
                msk[pid] = 0.0;
                xyz[pid * 3 + 0] = xyz[pid * 3 + 1] = xyz[pid * 3 + 2] = nan_v;
                nrm[pid * 3 + 0] = nrm[pid * 3 + 1] = nrm[pid * 3 + 2] = nan_v;
            }
            total_pruned += pass_drops;
        }

        // Unmask any pixel that became newly orphaned (no remaining incident raster triangle)
        // strictly as a consequence of pruning crack-bridge pixels above.
        if (total_pruned > 0) {
            std::vector<std::uint8_t> in_tri(pixels, 0);
            for_each_tri([&](std::size_t i0, std::size_t i1, std::size_t i2) {
                in_tri[i0] = in_tri[i1] = in_tri[i2] = 1;
            });
            for (std::size_t pid = 0; pid < pixels; ++pid) {
                if (msk[pid] > 0.0 && was_in_tri[pid] && !in_tri[pid]) {
                    msk[pid] = 0.0;
                    xyz[pid * 3 + 0] = xyz[pid * 3 + 1] = xyz[pid * 3 + 2] = nan_v;
                    nrm[pid * 3 + 0] = nrm[pid * 3 + 1] = nrm[pid * 3 + 2] = nan_v;
                }
            }
        }
    };

    if (cuda_surface && !cuda_surface->empty()) {
        detail::SurfaceCudaPlugin plugin(*cuda_surface);
        require(plugin.rasterize != nullptr, "GPU surface plugin missing wf_cuda_rasterize_v1");
        const std::size_t nv = mesh.vertices.size();
        const std::size_t nf = mesh.faces.size();
        std::vector<double> h_v(nv * 3), h_n(nv * 3), h_uv(nv * 2);
        std::vector<std::int32_t> h_f(nf * 3);
        for (std::size_t i = 0; i < nv; ++i) {
            h_v[3 * i + 0] = mesh.vertices[i][0];
            h_v[3 * i + 1] = mesh.vertices[i][1];
            h_v[3 * i + 2] = mesh.vertices[i][2];
            h_n[3 * i + 0] = normals[i][0];
            h_n[3 * i + 1] = normals[i][1];
            h_n[3 * i + 2] = normals[i][2];
            h_uv[2 * i + 0] = mesh.uv[i][0];
            h_uv[2 * i + 1] = mesh.uv[i][1];
        }
        for (std::size_t fi = 0; fi < nf; ++fi) {
            h_f[3 * fi + 0] = static_cast<std::int32_t>(mesh.faces[fi][0]);
            h_f[3 * fi + 1] = static_cast<std::int32_t>(mesh.faces[fi][1]);
            h_f[3 * fi + 2] = static_cast<std::int32_t>(mesh.faces[fi][2]);
        }
        const std::size_t pixels = height * width;
        Grid grid;
        grid.xyz = {{height, width, 3}, std::vector<double>(pixels * 3), "<f8"};
        grid.normals = {{height, width, 3}, std::vector<double>(pixels * 3), "<f8"};
        grid.mask = {{height, width}, std::vector<double>(pixels, 0.0), "|b1"};
        wf_cuda_rasterize_in_v1 rin{};
        rin.struct_size = sizeof(rin);
        rin.device = -1;
        rin.nv = nv;
        rin.nf = nf;
        rin.vertices = h_v.data();
        rin.normals = h_n.data();
        rin.uv = h_uv.data();
        rin.faces = h_f.data();
        rin.min_u = min_u;
        rin.min_v = min_v;
        rin.pitch_um = pitch_um;
        rin.width = width;
        rin.height = height;
        wf_cuda_rasterize_out_v1 rout{};
        rout.struct_size = sizeof(rout);
        rout.out_xyz = grid.xyz.data.data();
        rout.out_normals = grid.normals.data.data();
        rout.out_mask = grid.mask.data.data();
        char err[512]{};
        bool gpu_oom = false;
        if (plugin.rasterize(&rin, &rout, err, sizeof(err)) != 0) {
            err[sizeof(err) - 1] = '\0';
            std::string err_l(err);
            for (char& ch : err_l) {
                ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            }
            if (err_l.find("out of memory") != std::string::npos ||
                err_l.find("memoryallocation") != std::string::npos) {
                gpu_oom = true;
                events::log_warn("sheet_extract",
                                 std::string("GPU rasterize OOM; falling back to CPU strip rasterizer: ") + err);
            } else {
                throw std::runtime_error(std::string("GPU rasterize failed: ") + err);
            }
        }
        if (!gpu_oom) {
            prune_folded_raster_bridges(grid);
            return grid;
        }
    }

    const double inv_pitch = 1.0 / pitch_um;
    const std::size_t strip_rows = std::clamp<std::size_t>((height + 15) / 16, 4, 64);
    const std::size_t num_strips = (height + strip_rows - 1) / strip_rows;
    std::vector<std::vector<std::size_t>> strip_tris(num_strips);
    const Face* fp = mesh.faces.data();
    const UV* uvp = mesh.uv.data();
    const Vec* vp = mesh.vertices.data();
    const Vec* np = normals.data();
    const std::size_t nf = mesh.faces.size();
    const double max_h = static_cast<double>(height - 1);
    const double max_w = static_cast<double>(width - 1);
    for (std::size_t fi = 0; fi < nf; ++fi) {
        const Face& f = fp[fi];
        const double v0 = (uvp[f[0]][1] - min_v) * inv_pitch;
        const double v1 = (uvp[f[1]][1] - min_v) * inv_pitch;
        const double v2 = (uvp[f[2]][1] - min_v) * inv_pitch;
        const double rmin = std::min({v0, v1, v2});
        const double rmax = std::max({v0, v1, v2});
        const std::size_t s0 = static_cast<std::size_t>(std::clamp(std::floor(rmin), 0.0, max_h)) / strip_rows;
        const std::size_t s1 = static_cast<std::size_t>(std::clamp(std::ceil(rmax), 0.0, max_h)) / strip_rows;
        for (std::size_t s = s0; s <= s1; ++s) strip_tris[s].push_back(fi);
    }

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::size_t pixels = height * width;
    Grid grid;
    grid.xyz = {{height, width, 3}, std::vector<double>(pixels * 3), "<f8"};
    grid.normals = {{height, width, 3}, std::vector<double>(pixels * 3), "<f8"};
    grid.mask = {{height, width}, std::vector<double>(pixels, 0.0), "|b1"};
    double* xyz_p = grid.xyz.data.data();
    double* nrm_p = grid.normals.data.data();
    double* msk_p = grid.mask.data.data();

    detail::ScopedPool rast_pool;
    rast_pool.parallel_chunks(num_strips, 1, [&](std::size_t, std::size_t, std::size_t sb, std::size_t se) {
        for (std::size_t s = sb; s < se; ++s) {
            const std::size_t row_lo = s * strip_rows;
            const std::size_t row_hi = std::min(row_lo + strip_rows, height);
            const std::size_t p_lo = row_lo * width;
            const std::size_t p_hi = row_hi * width;
            std::fill(xyz_p + p_lo * 3, xyz_p + p_hi * 3, nan);
            std::fill(nrm_p + p_lo * 3, nrm_p + p_hi * 3, nan);
            for (std::size_t fi : strip_tris[s]) {
                const Face& f = fp[fi];
                const double ax = (uvp[f[0]][0] - min_u) * inv_pitch;
                const double ay = (uvp[f[0]][1] - min_v) * inv_pitch;
                const double bx = (uvp[f[1]][0] - min_u) * inv_pitch;
                const double by = (uvp[f[1]][1] - min_v) * inv_pitch;
                const double cx = (uvp[f[2]][0] - min_u) * inv_pitch;
                const double cy = (uvp[f[2]][1] - min_v) * inv_pitch;
                const double bax = bx - ax, bay = by - ay;
                const double cax = cx - ax, cay = cy - ay;
                const double det = bax * cay - bay * cax;
                if (!(std::abs(det) > 1e-24)) continue;
                const double inv_det = 1.0 / det;
                const double dw1_dc = cay * inv_det;
                const double dw2_dc = -bay * inv_det;
                const std::size_t r0 = std::max(row_lo, static_cast<std::size_t>(std::clamp(std::floor(std::min({ay, by, cy})), 0.0, max_h)));
                const std::size_t r1 = std::min(row_hi - 1, static_cast<std::size_t>(std::clamp(std::ceil(std::max({ay, by, cy})), 0.0, max_h)));
                const std::size_t c0 = static_cast<std::size_t>(std::clamp(std::floor(std::min({ax, bx, cx})), 0.0, max_w));
                const std::size_t c1 = static_cast<std::size_t>(std::clamp(std::ceil(std::max({ax, bx, cx})), 0.0, max_w));
                const Vec& p0 = vp[f[0]];
                const Vec& p1 = vp[f[1]];
                const Vec& p2 = vp[f[2]];
                const Vec& n0 = np[f[0]];
                const Vec& n1 = np[f[1]];
                const Vec& n2 = np[f[2]];
                for (std::size_t r = r0; r <= r1; ++r) {
                    const double dy = static_cast<double>(r) - ay;
                    const double dx0 = static_cast<double>(c0) - ax;
                    double w1_cur = (dx0 * cay - dy * cax) * inv_det;
                    double w2_cur = (bax * dy - bay * dx0) * inv_det;
                    std::size_t pid = r * width + c0;
                    for (std::size_t c = c0; c <= c1; ++c, ++pid, w1_cur += dw1_dc, w2_cur += dw2_dc) {
                        if (msk_p[pid] > 0.0) continue;
                        double w1 = w1_cur;
                        double w2 = w2_cur;
                        double w0 = 1.0 - w1 - w2;
                        if (w0 < -1e-9 || w1 < -1e-9 || w2 < -1e-9) continue;
                        if (w0 < 0.0) w0 = 0.0;
                        if (w1 < 0.0) w1 = 0.0;
                        if (w2 < 0.0) w2 = 0.0;
                        const double ws = w0 + w1 + w2;
                        if (!(ws > 0.0)) continue;
                        const double inv_ws = 1.0 / ws;
                        w0 *= inv_ws;
                        w1 *= inv_ws;
                        w2 *= inv_ws;
                        const std::size_t o3 = pid * 3;
                        xyz_p[o3 + 0] = w0 * p0[0] + w1 * p1[0] + w2 * p2[0];
                        xyz_p[o3 + 1] = w0 * p0[1] + w1 * p1[1] + w2 * p2[1];
                        xyz_p[o3 + 2] = w0 * p0[2] + w1 * p1[2] + w2 * p2[2];
                        const double nx_v = w0 * n0[0] + w1 * n1[0] + w2 * n2[0];
                        const double ny_v = w0 * n0[1] + w1 * n1[1] + w2 * n2[1];
                        const double nz_v = w0 * n0[2] + w1 * n1[2] + w2 * n2[2];
                        const double n2 = nx_v * nx_v + ny_v * ny_v + nz_v * nz_v;
                        if (n2 > 1e-24 && std::isfinite(n2)) {
                            const double inv_n = 1.0 / std::sqrt(n2);
                            nrm_p[o3 + 0] = nx_v * inv_n;
                            nrm_p[o3 + 1] = ny_v * inv_n;
                            nrm_p[o3 + 2] = nz_v * inv_n;
                        } else {
                            nrm_p[o3 + 0] = 0.0;
                            nrm_p[o3 + 1] = 0.0;
                            nrm_p[o3 + 2] = 1.0;
                        }
                        msk_p[pid] = 1.0;
                    }
                }
            }
        }
    });
    prune_folded_raster_bridges(grid);
    return grid;
}

void refine_grid_to_sheet(Grid& grid, const Array& field, const Geometry& field_geometry,
                          double sheet_step, const SheetEvidence& evidence,
                          const SheetLockOptions& opt, SheetLockReport& report,
                          const std::optional<TurnOptions>& turn,
                          std::optional<double> target_level,
                          double pitch_um) {
    if (!opt.enabled || !opt.pixel_lock) return;
    validate_field_array(field, {}, field_geometry);
    require_arg(std::isfinite(opt.anti_fold_min_cos) && opt.anti_fold_min_cos >= 0.0 &&
                    opt.anti_fold_min_cos <= 0.99,
                "anti_fold_min_cos must be in [0, 0.99]");
    require_arg(opt.mesh_max_stretch == 0.0 ||
                    (std::isfinite(opt.mesh_max_stretch) && opt.mesh_max_stretch >= 1.05 &&
                     opt.mesh_max_stretch <= 10.0),
                "mesh_max_stretch must be 0 or in [1.05, 10.0]");
    require_arg(opt.pixel_max_stretch == 0.0 ||
                    (std::isfinite(opt.pixel_max_stretch) && opt.pixel_max_stretch >= 1.05 &&
                     opt.pixel_max_stretch <= 10.0),
                "pixel_max_stretch must be 0 or in [1.05, 10.0]");
    require_arg(std::isfinite(pitch_um) && pitch_um >= 0.0,
                "pitch_um must be nonnegative and finite");
    if (turn) validate_turn_opts(*turn);
    if (target_level) require_arg(std::isfinite(*target_level), "target_level must be finite");
    const std::optional<double> target_base =
        (target_level && turn) ? std::optional<double>(turn_level(*target_level, *turn)) : target_level;
    require_arg(grid.mask.shape.size() == 2, "grid mask must be rank-2 HW");
    const std::size_t h = grid.mask.shape[0];
    const std::size_t w = grid.mask.shape[1];
    const std::size_t pixels = h * w;
    BrickSampler ct(evidence.ct, evidence.ct_path, evidence.ct_geometry, evidence.ct_cache);
    BrickSampler prob(evidence.surface_prob, evidence.surface_prob_path, evidence.surface_prob_geometry,
                      evidence.surface_prob_cache);
    if (!ct.valid() && !prob.valid()) return;

    const double min_ct_sp = ct.valid()
        ? std::min({ct.geometry().spacing[0], ct.geometry().spacing[1], ct.geometry().spacing[2]})
        : std::min({field_geometry.spacing[0], field_geometry.spacing[1], field_geometry.spacing[2]});
    const double ds = opt.sample_step_um > 0.0 ? opt.sample_step_um : 0.5 * min_ct_sp;

    std::vector<double> s_lo(pixels, 0.0), s_hi(pixels, 0.0);
    std::vector<double> target(pixels, 0.0), data_w(pixels, 0.0);
    std::vector<double> s_cur(pixels, 0.0);

    const double min_px_scan_half = std::max(3.5 * ds, 2.0 * opt.ct_sigma_um);
    GaussianKernelLut g_lut;
    const std::size_t max_scan_pts =
        static_cast<std::size_t>(std::ceil(2.0 * std::max(opt.pixel_max_shift_um, min_px_scan_half) / std::max(ds, 1e-6))) + 16;
    g_lut.build(ds, opt.ct_sigma_um, std::max<std::size_t>(128, max_scan_pts));

    detail::parallel_chunks(h, 8, [&](std::size_t, std::size_t, std::size_t rb, std::size_t re) {
        BrickSampler::ReaderState ct_state, pr_state;
        ProfileScratch prof_sc;
        for (std::size_t r = rb; r < re; ++r) {
            for (std::size_t c = 0; c < w; ++c) {
                const std::size_t pid = r * w + c;
                if (!(grid.mask.data[pid] > 0.0)) continue;
                const Vec p0{grid.xyz.data[pid * 3 + 0],
                             grid.xyz.data[pid * 3 + 1],
                             grid.xyz.data[pid * 3 + 2]};
                const Vec n = normalize_or(Vec{grid.normals.data[pid * 3 + 0],
                                               grid.normals.data[pid * 3 + 1],
                                               grid.normals.data[pid * 3 + 2]},
                                           {0.0, 0.0, 1.0});
                const double pitch = find_local_pitch(field, field_geometry, sheet_step, p0,
                                                      opt.min_pitch_um, opt.max_pitch_um);
                const double s_max = std::min(opt.pixel_max_shift_um, opt.max_shift_sheets * pitch);
                double lo = 0.0, hi = 0.0;
                find_contiguous_bounds(field, field_geometry, sheet_step, p0, n, s_max, ds,
                                       opt.max_shift_sheets, turn, target_base, lo, hi);
                s_lo[pid] = lo;
                s_hi[pid] = hi;
                const double scan_sheets = std::max(opt.max_shift_sheets, 0.35);
                const double s_scan_max = std::max(s_max, std::min(0.35 * pitch, min_px_scan_half));
                double scan_lo = lo, scan_hi = hi;
                if (scan_hi - scan_lo < 2.5 * ds && s_scan_max > s_max) {
                    find_contiguous_bounds(field, field_geometry, sheet_step, p0, n, s_scan_max, ds,
                                           scan_sheets, turn, target_base, scan_lo, scan_hi);
                }
                const PeakEstimate pk = scan_normal_profile_fast(
                    p0, n, scan_lo, scan_hi, ds, ct, ct_state, prob, pr_state, opt, g_lut, prof_sc);
                if (pk.valid) {
                    target[pid] = std::clamp(pk.shift_um, lo, hi);
                    data_w[pid] = 1.0;
                }
            }
        }
    });

    // Red-Black Gauss-Seidel Huber-IRLS smoothing sweeps on covered pixels.
    const std::size_t sweeps = std::max<std::size_t>(1, opt.pixel_iterations);
    std::vector<double> h_right(pixels, 1.0), h_down(pixels, 1.0);
    auto update_huber = [&]() {
        detail::parallel_chunks(h, 8, [&](std::size_t, std::size_t, std::size_t rb, std::size_t re) {
            for (std::size_t r = rb; r < re; ++r) {
                for (std::size_t c = 0; c < w; ++c) {
                    const std::size_t pid = r * w + c;
                    if (!(grid.mask.data[pid] > 0.0)) continue;
                    if (c + 1 < w && grid.mask.data[pid + 1] > 0.0 && opt.huber_um > 0.0) {
                        const double d = std::abs(s_cur[pid] - s_cur[pid + 1]);
                        h_right[pid] = d > opt.huber_um ? opt.huber_um / d : 1.0;
                    }
                    if (r + 1 < h && grid.mask.data[pid + w] > 0.0 && opt.huber_um > 0.0) {
                        const double d = std::abs(s_cur[pid] - s_cur[pid + w]);
                        h_down[pid] = d > opt.huber_um ? opt.huber_um / d : 1.0;
                    }
                }
            }
        });
    };

    for (std::size_t sw = 0; sw < sweeps; ++sw) {
        if (sw > 0 && sw % 4 == 0) update_huber();
        for (std::size_t color = 0; color < 2; ++color) {
            detail::parallel_chunks(h, 8, [&](std::size_t, std::size_t, std::size_t rb, std::size_t re) {
                for (std::size_t r = rb; r < re; ++r) {
                    for (std::size_t c = ((r + color) & 1); c < w; c += 2) {
                        const std::size_t pid = r * w + c;
                        if (!(grid.mask.data[pid] > 0.0)) continue;
                        double num_s = data_w[pid] * target[pid];
                        double den_s = data_w[pid] + opt.anchor_weight;
                        if (c > 0 && grid.mask.data[pid - 1] > 0.0) {
                            const double wt = opt.pixel_smoothness * h_right[pid - 1];
                            num_s += wt * s_cur[pid - 1];
                            den_s += wt;
                        }
                        if (c + 1 < w && grid.mask.data[pid + 1] > 0.0) {
                            const double wt = opt.pixel_smoothness * h_right[pid];
                            num_s += wt * s_cur[pid + 1];
                            den_s += wt;
                        }
                        if (r > 0 && grid.mask.data[pid - w] > 0.0) {
                            const double wt = opt.pixel_smoothness * h_down[pid - w];
                            num_s += wt * s_cur[pid - w];
                            den_s += wt;
                        }
                        if (r + 1 < h && grid.mask.data[pid + w] > 0.0) {
                            const double wt = opt.pixel_smoothness * h_down[pid];
                            num_s += wt * s_cur[pid + w];
                            den_s += wt;
                        }
                        s_cur[pid] = (den_s > 0.0) ? std::clamp(num_s / den_s, s_lo[pid], s_hi[pid]) : 0.0;
                    }
                }
            });
        }
    }

    // Apply bounded shifts and preserve prior normals and pre-lock geometry.
    std::vector<Vec> p0_all(pixels, {0.0, 0.0, 0.0});
    std::vector<Vec> prev_normals(pixels, {0.0, 0.0, 1.0});
    std::vector<double> w0_all(pixels, 0.0), th0_all(pixels, 0.0), target_bound_all(pixels, opt.max_shift_sheets);
    std::vector<std::uint8_t> has_w0(pixels, 0);
    std::vector<double> s_applied(pixels, 0.0);
    for (std::size_t pid = 0; pid < pixels; ++pid) {
        if (!(grid.mask.data[pid] > 0.0)) continue;
        const Vec p0{grid.xyz.data[pid * 3 + 0],
                     grid.xyz.data[pid * 3 + 1],
                     grid.xyz.data[pid * 3 + 2]};
        const Vec n = normalize_or(Vec{grid.normals.data[pid * 3 + 0],
                                       grid.normals.data[pid * 3 + 1],
                                       grid.normals.data[pid * 3 + 2]},
                                   {0.0, 0.0, 1.0});
        p0_all[pid] = p0;
        prev_normals[pid] = n;
        double s = std::clamp(s_cur[pid], s_lo[pid], s_hi[pid]);
        double w0 = 0.0;
        if (sample_field_only(field, field_geometry, p0, w0)) {
            has_w0[pid] = 1;
            w0_all[pid] = w0;
            th0_all[pid] = turn ? turn_angle_raw(p0, turn->umbilicus) : 0.0;
            const double d0_target = target_base
                                         ? target_sheet_deviation(field, field_geometry, sheet_step,
                                                                  p0, *target_base, turn)
                                         : 0.0;
            target_bound_all[pid] = std::isfinite(d0_target)
                                        ? std::max(opt.max_shift_sheets, std::abs(d0_target))
                                        : opt.max_shift_sheets;
            bool unused = false;
            s = clamp_shift_continuous(field, field_geometry, sheet_step,
                                       p0, n, w0, th0_all[pid], s, opt.max_shift_sheets, turn,
                                       target_base, target_bound_all[pid], unused);
        }
        s_applied[pid] = s;
        const Vec p1 = add(p0, scale(n, s));
        grid.xyz.data[pid * 3 + 0] = p1[0];
        grid.xyz.data[pid * 3 + 1] = p1[1];
        grid.xyz.data[pid * 3 + 2] = p1[2];
    }

    auto get_xyz_pid = [&](std::size_t pid) -> Vec {
        return {grid.xyz.data[pid * 3 + 0],
                grid.xyz.data[pid * 3 + 1],
                grid.xyz.data[pid * 3 + 2]};
    };

    // Stage-2 anti-fold, stretch, and corner-alignment guard matching surface_audit.cpp.
    if ((opt.anti_fold_min_cos > 0.0 || opt.pixel_max_stretch > 0.0) && h >= 2 && w >= 2) {
        double eff_pitch = pitch_um;
        if (!(eff_pitch > 0.0)) {
            std::vector<double> edge_lens;
            edge_lens.reserve(pixels * 2);
            for (std::size_t r = 0; r < h; ++r) {
                for (std::size_t c = 0; c < w; ++c) {
                    const std::size_t pid = r * w + c;
                    if (!(grid.mask.data[pid] > 0.0)) continue;
                    if (c + 1 < w && grid.mask.data[pid + 1] > 0.0) {
                        const double el = norm(sub(p0_all[pid + 1], p0_all[pid]));
                        if (el > 1e-12 && std::isfinite(el)) edge_lens.push_back(el);
                    }
                    if (r + 1 < h && grid.mask.data[pid + w] > 0.0) {
                        const double el = norm(sub(p0_all[pid + w], p0_all[pid]));
                        if (el > 1e-12 && std::isfinite(el)) edge_lens.push_back(el);
                    }
                }
            }
            eff_pitch = edge_lens.empty() ? 1.0 : std::max(median_inplace(edge_lens), 1e-6);
        }
        auto tri_stretch_parts = [&](const Vec& p, const Vec& q, const Vec& r,
                                     double& s_maj, double& s_min_inv) noexcept -> double {
            const Vec u = sub(q, p);
            const Vec v = sub(r, q);
            const Vec fn = cross(u, v);
            const double jac = norm(fn);
            if (!(jac > 1e-24 && std::isfinite(jac))) {
                s_maj = std::numeric_limits<double>::infinity();
                s_min_inv = std::numeric_limits<double>::infinity();
                return std::numeric_limits<double>::infinity();
            }
            const double uu = dot(u, u), vv = dot(v, v), uv = dot(u, v);
            const double major = std::sqrt(0.5 * (uu + vv + std::hypot(uu - vv, 2.0 * uv)));
            s_maj = major / eff_pitch;
            s_min_inv = eff_pitch * major / jac;
            return std::max(s_maj, s_min_inv);
        };
        auto for_each_active_tri = [&](auto&& fn) {
            for (std::size_t r = 1; r < h; ++r) {
                for (std::size_t c = 1; c < w; ++c) {
                    const std::size_t a = (r - 1) * w + c - 1;
                    const std::size_t b = (r - 1) * w + c;
                    const std::size_t cc = r * w + c;
                    const std::size_t d = r * w + c - 1;
                    const bool ma = grid.mask.data[a] > 0.0;
                    const bool mb = grid.mask.data[b] > 0.0;
                    const bool mc = grid.mask.data[cc] > 0.0;
                    const bool md = grid.mask.data[d] > 0.0;
                    if (ma && mc) {
                        if (mb) fn(a, b, cc);
                        if (md) fn(cc, d, a);
                    } else if (mb && md) {
                        if (ma) fn(d, a, b);
                        if (mc) fn(b, cc, d);
                    }
                }
            }
        };

        std::vector<std::uint8_t> bad_px(pixels, 0), shrink_px(pixels, 0), smooth_px(pixels, 0);
        std::vector<double> s_next(pixels, 0.0);
        std::vector<Vec> pass_nrm(pixels, {0.0, 0.0, 0.0});
        for (int pass = 0; pass < 48; ++pass) {
            std::fill(bad_px.begin(), bad_px.end(), std::uint8_t{0});
            std::fill(shrink_px.begin(), shrink_px.end(), std::uint8_t{0});
            std::fill(pass_nrm.begin(), pass_nrm.end(), Vec{0.0, 0.0, 0.0});
            for_each_active_tri([&](std::size_t i0, std::size_t i1, std::size_t i2) {
                const Vec c0 = get_xyz_pid(i0);
                const Vec c1 = get_xyz_pid(i1);
                const Vec c2 = get_xyz_pid(i2);
                const Vec fn = cross(sub(c1, c0), sub(c2, c1));
                pass_nrm[i0] = add(pass_nrm[i0], fn);
                pass_nrm[i1] = add(pass_nrm[i1], fn);
                pass_nrm[i2] = add(pass_nrm[i2], fn);
            });
            std::size_t n_bad = 0;
            for_each_active_tri([&](std::size_t i0, std::size_t i1, std::size_t i2) {
                const Vec& q0 = p0_all[i0];
                const Vec& q1 = p0_all[i1];
                const Vec& q2 = p0_all[i2];
                const Vec n0 = cross(sub(q1, q0), sub(q2, q1));
                const double n0_2 = norm2(n0);
                const Vec c0 = get_xyz_pid(i0);
                const Vec c1 = get_xyz_pid(i1);
                const Vec c2 = get_xyz_pid(i2);
                const Vec n1 = cross(sub(c1, c0), sub(c2, c1));
                const double n1_2 = norm2(n1);
                bool tri_bad = false;
                bool tri_shrink = false;
                if (opt.anti_fold_min_cos > 0.0 && n0_2 > 1e-24 &&
                    (!(n1_2 > 1e-24) || dot(n1, n0) < opt.anti_fold_min_cos * std::sqrt(n1_2 * n0_2))) {
                    tri_bad = true;
                    tri_shrink = true;
                }
                if (opt.pixel_max_stretch > 0.0) {
                    double s0_maj = 0.0, s0_min = 0.0, s1_maj = 0.0, s1_min = 0.0;
                    const double st0 = tri_stretch_parts(q0, q1, q2, s0_maj, s0_min);
                    const double st1 = tri_stretch_parts(c0, c1, c2, s1_maj, s1_min);
                    const double st_lim = std::max(opt.pixel_max_stretch,
                                                   std::isfinite(st0) ? st0 + 1e-6 : opt.pixel_max_stretch);
                    if (!std::isfinite(st1) || st1 > st_lim) {
                        tri_bad = true;
                        if (!std::isfinite(st1) || s1_min > st_lim || pass >= 8) tri_shrink = true;
                    }
                }
                if (n0_2 > 1e-24 && n1_2 > 1e-24) {
                    const double n1_len = std::sqrt(n1_2);
                    for (std::size_t q : {i0, i1, i2}) {
                        const double pn2 = norm2(pass_nrm[q]);
                        if (pn2 > 1e-24 && dot(pass_nrm[q], n1) < 0.05 * std::sqrt(pn2) * n1_len) {
                            tri_bad = true;
                            tri_shrink = true;
                            break;
                        }
                    }
                }
                if (target_base) {
                    const Vec ctr0 = scale(add(add(q0, q1), q2), 1.0 / 3.0);
                    const Vec ctr1 = scale(add(add(c0, c1), c2), 1.0 / 3.0);
                    const double d0_ctr = std::abs(target_sheet_deviation(field, field_geometry, sheet_step,
                                                                          ctr0, *target_base, turn));
                    const double d1_ctr = std::abs(target_sheet_deviation(field, field_geometry, sheet_step,
                                                                          ctr1, *target_base, turn));
                    const double ctr_lim = std::max(opt.max_shift_sheets,
                                                    std::isfinite(d0_ctr) ? d0_ctr + 1e-6 : opt.max_shift_sheets);
                    if (!std::isfinite(d1_ctr) || d1_ctr > ctr_lim) {
                        tri_bad = true;
                        tri_shrink = true;
                    }
                }
                if (tri_bad) {
                    ++n_bad;
                    bad_px[i0] = bad_px[i1] = bad_px[i2] = 1;
                    if (tri_shrink) shrink_px[i0] = shrink_px[i1] = shrink_px[i2] = 1;
                }
            });
            if (n_bad == 0) break;
            // Dilate smoothing zone by 1 covered 4-neighbor to diffuse steep cliffs without creating new ones.
            smooth_px = bad_px;
            for (std::size_t r = 0; r < h; ++r) {
                for (std::size_t c = 0; c < w; ++c) {
                    const std::size_t pid = r * w + c;
                    if (!bad_px[pid]) continue;
                    if (c > 0 && grid.mask.data[pid - 1] > 0.0) smooth_px[pid - 1] = 1;
                    if (c + 1 < w && grid.mask.data[pid + 1] > 0.0) smooth_px[pid + 1] = 1;
                    if (r > 0 && grid.mask.data[pid - w] > 0.0) smooth_px[pid - w] = 1;
                    if (r + 1 < h && grid.mask.data[pid + w] > 0.0) smooth_px[pid + w] = 1;
                }
            }
            s_next = s_applied;
            for (std::size_t r = 0; r < h; ++r) {
                for (std::size_t c = 0; c < w; ++c) {
                    const std::size_t pid = r * w + c;
                    if (!smooth_px[pid] || !(grid.mask.data[pid] > 0.0)) continue;
                    double sum_nbr = 0.0;
                    int cnt_nbr = 0;
                    if (c > 0 && grid.mask.data[pid - 1] > 0.0) { sum_nbr += s_applied[pid - 1]; ++cnt_nbr; }
                    if (c + 1 < w && grid.mask.data[pid + 1] > 0.0) { sum_nbr += s_applied[pid + 1]; ++cnt_nbr; }
                    if (r > 0 && grid.mask.data[pid - w] > 0.0) { sum_nbr += s_applied[pid - w]; ++cnt_nbr; }
                    if (r + 1 < h && grid.mask.data[pid + w] > 0.0) { sum_nbr += s_applied[pid + w]; ++cnt_nbr; }
                    double s_cand = cnt_nbr > 0
                                        ? (0.5 * s_applied[pid] + 0.5 * (sum_nbr / static_cast<double>(cnt_nbr)))
                                        : s_applied[pid];
                    if (shrink_px[pid]) s_cand *= 0.85;
                    s_cand = std::clamp(s_cand, s_lo[pid], s_hi[pid]);
                    if (s_cand != 0.0 && has_w0[pid]) {
                        bool unused = false;
                        s_cand = clamp_shift_continuous(field, field_geometry, sheet_step,
                                                        p0_all[pid], prev_normals[pid], w0_all[pid],
                                                        th0_all[pid], s_cand, opt.max_shift_sheets,
                                                        turn, target_base, target_bound_all[pid], unused);
                    }
                    s_next[pid] = s_cand;
                }
            }
            s_applied.swap(s_next);
            for (std::size_t pid = 0; pid < pixels; ++pid) {
                if (!smooth_px[pid] || !(grid.mask.data[pid] > 0.0)) continue;
                const Vec p1 = add(p0_all[pid], scale(prev_normals[pid], s_applied[pid]));
                grid.xyz.data[pid * 3 + 0] = p1[0];
                grid.xyz.data[pid * 3 + 1] = p1[1];
                grid.xyz.data[pid * 3 + 2] = p1[2];
            }
        }
    }

    std::vector<double> abs_px;
    abs_px.reserve(pixels);
    for (std::size_t pid = 0; pid < pixels; ++pid) {
        if (grid.mask.data[pid] > 0.0) abs_px.push_back(std::abs(s_applied[pid]));
    }

    // Recompute smooth grid normals via area-weighted incident triangles matching surface_audit.cpp.
    std::vector<Vec> raw_normals(pixels, {0.0, 0.0, 0.0});
    std::vector<std::uint8_t> has_raw(pixels, 0);
    auto accum_tri = [&](std::size_t i0, std::size_t i1, std::size_t i2) {
        const Vec p0 = get_xyz_pid(i0);
        const Vec p1 = get_xyz_pid(i1);
        const Vec p2 = get_xyz_pid(i2);
        const Vec fn = cross(sub(p1, p0), sub(p2, p1));
        raw_normals[i0] = add(raw_normals[i0], fn);
        raw_normals[i1] = add(raw_normals[i1], fn);
        raw_normals[i2] = add(raw_normals[i2], fn);
    };
    if (h >= 2 && w >= 2) {
        for (std::size_t r = 1; r < h; ++r) {
            for (std::size_t c = 1; c < w; ++c) {
                const std::size_t a = (r - 1) * w + c - 1;
                const std::size_t b = (r - 1) * w + c;
                const std::size_t cc = r * w + c;
                const std::size_t d = r * w + c - 1;
                const bool ma = grid.mask.data[a] > 0.0;
                const bool mb = grid.mask.data[b] > 0.0;
                const bool mc = grid.mask.data[cc] > 0.0;
                const bool md = grid.mask.data[d] > 0.0;
                if (ma && mc) {
                    if (mb) accum_tri(a, b, cc);
                    if (md) accum_tri(cc, d, a);
                } else if (mb && md) {
                    if (ma) accum_tri(d, a, b);
                    if (mc) accum_tri(b, cc, d);
                }
            }
        }
    }
    double global_vote = 0.0;
    for (std::size_t pid = 0; pid < pixels; ++pid) {
        if (!(grid.mask.data[pid] > 0.0)) continue;
        if (norm2(raw_normals[pid]) > 1e-24) {
            const Vec n = normalize_or(raw_normals[pid], prev_normals[pid]);
            raw_normals[pid] = n;
            has_raw[pid] = 1;
            global_vote += dot(n, prev_normals[pid]);
        }
    }
    const double global_sign = global_vote < 0.0 ? -1.0 : 1.0;
    for (std::size_t pid = 0; pid < pixels; ++pid) {
        if (!(grid.mask.data[pid] > 0.0)) continue;
        const Vec n = has_raw[pid] ? scale(raw_normals[pid], global_sign) : prev_normals[pid];
        grid.normals.data[pid * 3 + 0] = n[0];
        grid.normals.data[pid * 3 + 1] = n[1];
        grid.normals.data[pid * 3 + 2] = n[2];
    }
    report.pixels_refined = abs_px.size();
    report.pixel_shift_um_p95 = percentile(abs_px, 0.95);
}

GridSmoothReport smooth_grid_and_orient_normals(Grid& grid, const GridSmoothOptions& opt,
                                                const std::vector<Vec>* umbilicus) {
    require_arg(std::isfinite(opt.sigma_px) && opt.sigma_px >= 0.0 && opt.sigma_px <= 64.0,
                "grid_smooth_sigma_px must be finite and in [0, 64]");
    require_arg(std::isfinite(opt.radial_seed_min_cos) && opt.radial_seed_min_cos >= 0.0 &&
                    opt.radial_seed_min_cos <= 0.99,
                "radial_seed_min_cos must be finite and in [0, 0.99]");
    require_arg(grid.mask.shape.size() == 2, "smooth_grid_and_orient_normals requires 2D mask");
    const std::size_t h = grid.mask.shape[0];
    const std::size_t w = grid.mask.shape[1];
    require_arg(w == 0 || h <= grid.mask.data.size() / w, "grid mask size mismatch");
    const std::size_t pixels = h * w;
    require_arg(grid.mask.data.size() == pixels, "grid mask size mismatch");
    require_arg(pixels <= std::numeric_limits<std::size_t>::max() / 3, "grid xyz size overflow");
    const std::vector<std::size_t> expected_vec_shape{h, w, 3};
    require_arg(grid.xyz.shape == expected_vec_shape && grid.xyz.data.size() == pixels * 3,
                "grid xyz shape mismatch");
    require_arg(grid.normals.shape == expected_vec_shape && grid.normals.data.size() == pixels * 3,
                "grid normals shape mismatch");
    const bool has_axis = (umbilicus != nullptr && !umbilicus->empty());
    if (has_axis) {
        require_arg(umbilicus->size() >= 2, "umbilicus requires at least two points");
        for (std::size_t i = 0; i < umbilicus->size(); ++i) {
            for (double v : (*umbilicus)[i]) require_arg(std::isfinite(v), "nonfinite umbilicus point");
            if (i > 0) {
                require_arg((*umbilicus)[i - 1][2] < (*umbilicus)[i][2],
                            "umbilicus Z must strictly increase");
            }
        }
    }

    GridSmoothReport report;
    report.sigma_px = opt.sigma_px;
    const bool do_smooth = opt.sigma_px > 0.0;
    const bool do_orient = opt.orient_normals;
    if ((!do_smooth && !do_orient) || h == 0 || w == 0) return report;
    require(pixels <= static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()),
            "grid exceeds 32-bit pixel index limit for normal orientation");

    const double* mp = grid.mask.data.data();
    double* xp = grid.xyz.data.data();
    double* np = grid.normals.data.data();

    auto is_valid = [&](std::size_t pid) noexcept -> bool {
        return mp[pid] > 0.0 &&
               std::isfinite(xp[pid * 3 + 0]) &&
               std::isfinite(xp[pid * 3 + 1]) &&
               std::isfinite(xp[pid * 3 + 2]);
    };
    auto get_xyz = [&](std::size_t pid) noexcept -> Vec {
        return {xp[pid * 3 + 0], xp[pid * 3 + 1], xp[pid * 3 + 2]};
    };
    auto get_nrm = [&](std::size_t pid) noexcept -> Vec {
        return {np[pid * 3 + 0], np[pid * 3 + 1], np[pid * 3 + 2]};
    };
    auto get_unit_nrm = [&](std::size_t pid) noexcept -> Vec {
        const Vec v = get_nrm(pid);
        if (!(std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]))) return {0.0, 0.0, 0.0};
        const double len = std::hypot(v[0], std::hypot(v[1], v[2]));
        if (!(len > 1e-12 && std::isfinite(len))) return {0.0, 0.0, 0.0};
        return {v[0] / len, v[1] / len, v[2] / len};
    };

    auto count_neg_edges = [&]() -> std::size_t {
        const std::size_t max_nt = detail::surface_max_threads();
        std::vector<std::size_t> tl_neg(max_nt, 0);
        detail::parallel_chunks(h, 16, [&](std::size_t tid, std::size_t, std::size_t rb, std::size_t re) {
            std::size_t local = 0;
            for (std::size_t r = rb; r < re; ++r) {
                const std::size_t row_off = r * w;
                for (std::size_t c = 0; c < w; ++c) {
                    const std::size_t pid = row_off + c;
                    if (!is_valid(pid)) continue;
                    const Vec na = get_unit_nrm(pid);
                    if (!(norm2(na) > 0.5)) continue;
                    if (c + 1 < w && is_valid(pid + 1)) {
                        const Vec nb = get_unit_nrm(pid + 1);
                        if (norm2(nb) > 0.5 && dot(na, nb) < 0.0) ++local;
                    }
                    if (r + 1 < h && is_valid(pid + w)) {
                        const Vec nb = get_unit_nrm(pid + w);
                        if (norm2(nb) > 0.5 && dot(na, nb) < 0.0) ++local;
                    }
                }
            }
            tl_neg[tid] = local;
        });
        std::size_t total = 0;
        for (std::size_t v : tl_neg) total += v;
        return total;
    };

    // Count valid pixels and 4-neighbor interior pixels per row for deterministic bounded subsampling.
    std::vector<std::size_t> row_valid_counts(h, 0);
    std::vector<std::size_t> row_dn_counts(h, 0);
    detail::parallel_chunks(h, 16, [&](std::size_t, std::size_t, std::size_t rb, std::size_t re) {
        for (std::size_t r = rb; r < re; ++r) {
            const std::size_t row_off = r * w;
            std::size_t vc = 0;
            std::size_t dc = 0;
            const bool interior_r = (r > 0 && r + 1 < h);
            for (std::size_t c = 0; c < w; ++c) {
                const std::size_t pid = row_off + c;
                if (!is_valid(pid)) continue;
                ++vc;
                if (interior_r && c > 0 && c + 1 < w &&
                    is_valid(pid - 1) && is_valid(pid + 1) &&
                    is_valid(pid - w) && is_valid(pid + w)) {
                    ++dc;
                }
            }
            row_valid_counts[r] = vc;
            row_dn_counts[r] = dc;
        }
    });
    std::vector<std::size_t> row_valid_prefix(h, 0);
    std::vector<std::size_t> row_dn_prefix(h, 0);
    std::size_t total_dn_pixels = 0;
    for (std::size_t r = 0; r < h; ++r) {
        row_valid_prefix[r] = report.pixels_smoothed;
        report.pixels_smoothed += row_valid_counts[r];
        row_dn_prefix[r] = total_dn_pixels;
        total_dn_pixels += row_dn_counts[r];
    }
    report.negative_edges_before = count_neg_edges();
    if (report.pixels_smoothed == 0) {
        report.normals_oriented = do_orient;
        return report;
    }

    constexpr std::size_t kMaxStatSamples = 2'000'000ULL;
    const std::size_t disp_stride = std::max<std::size_t>(
        1, (report.pixels_smoothed + kMaxStatSamples - 1) / kMaxStatSamples);
    const std::size_t dn_stride = std::max<std::size_t>(
        1, (total_dn_pixels + kMaxStatSamples - 1) / kMaxStatSamples);

    // 1. Exact separable masked 2D Gaussian smoothing: G_sigma(mask * XYZ) / G_sigma(mask),
    //    executed in horizontal row strips to cap peak scratch memory below ~1 GB on 500M-px sheets.
    if (do_smooth) {
        const std::size_t rad = std::max<std::size_t>(
            1, static_cast<std::size_t>(std::ceil(4.0 * opt.sigma_px)));
        std::vector<double> kern(2 * rad + 1, 0.0);
        for (std::size_t i = 0; i <= 2 * rad; ++i) {
            if (i == rad) {
                kern[i] = 1.0;
            } else {
                const double u = (static_cast<double>(i) - static_cast<double>(rad)) / opt.sigma_px;
                kern[i] = std::isfinite(u) ? std::exp(-0.5 * u * u) : 0.0;
            }
        }

        const std::size_t strip_h = std::max<std::size_t>(512, 2 * rad + 1);
        std::vector<double> h_xyz;
        std::vector<double> h_w;
        std::vector<double> v_out;
        std::vector<double> pending_tail;
        std::size_t pending_r0 = 0;
        std::size_t pending_rows = 0;
        std::vector<double> disp_samples;
        disp_samples.reserve(std::min<std::size_t>(report.pixels_smoothed, kMaxStatSamples));

        for (std::size_t r0 = 0; r0 < h; r0 += strip_h) {
            const std::size_t r1 = std::min(h, r0 + strip_h);
            const std::size_t out_h = r1 - r0;
            const std::size_t in0 = (r0 > rad) ? (r0 - rad) : 0;
            const std::size_t in1 = std::min(h, r1 + rad);
            const std::size_t in_h = in1 - in0;

            h_xyz.resize(in_h * w * 3);
            h_w.resize(in_h * w);
            v_out.resize(out_h * w * 3);

            // Horizontal unnormalized convolution over [in0, in1).
            detail::parallel_chunks(in_h, 8, [&](std::size_t, std::size_t, std::size_t ib, std::size_t ie) {
                for (std::size_t ir = ib; ir < ie; ++ir) {
                    const std::size_t r = in0 + ir;
                    const std::size_t src_row = r * w;
                    const std::size_t dst_row = ir * w;
                    for (std::size_t c = 0; c < w; ++c) {
                        const std::size_t c_lo = (c > rad) ? (c - rad) : 0;
                        const std::size_t c_hi = std::min(w - 1, c + rad);
                        double sw = 0.0, sx = 0.0, sy = 0.0, sz = 0.0;
                        for (std::size_t cc = c_lo; cc <= c_hi; ++cc) {
                            const std::size_t pid = src_row + cc;
                            if (!is_valid(pid)) continue;
                            const double kw = kern[cc + rad - c];
                            sw += kw;
                            sx += kw * xp[pid * 3 + 0];
                            sy += kw * xp[pid * 3 + 1];
                            sz += kw * xp[pid * 3 + 2];
                        }
                        h_w[dst_row + c] = sw;
                        h_xyz[(dst_row + c) * 3 + 0] = sx;
                        h_xyz[(dst_row + c) * 3 + 1] = sy;
                        h_xyz[(dst_row + c) * 3 + 2] = sz;
                    }
                }
            });

            // Vertical convolution + mask-preserving normalization over [r0, r1).
            std::vector<std::vector<double>> row_disps(out_h);
            detail::parallel_chunks(out_h, 8, [&](std::size_t, std::size_t, std::size_t ob, std::size_t oe) {
                for (std::size_t or_i = ob; or_i < oe; ++or_i) {
                    const std::size_t r = r0 + or_i;
                    const std::size_t src_row = r * w;
                    const std::size_t dst_row = or_i * w;
                    const std::size_t rr_lo = (r > rad) ? (r - rad) : 0;
                    const std::size_t rr_hi = std::min(h - 1, r + rad);
                    std::size_t vidx = row_valid_prefix[r];
                    const std::size_t rv_cnt = row_valid_counts[r];
                    auto& rdisp = row_disps[or_i];
                    if (rv_cnt > 0) {
                        const std::size_t first_rem = vidx % disp_stride;
                        const std::size_t first_off = (first_rem == 0) ? 0 : (disp_stride - first_rem);
                        if (first_off < rv_cnt) {
                            rdisp.reserve((rv_cnt - 1 - first_off) / disp_stride + 1);
                        }
                    }

                    for (std::size_t c = 0; c < w; ++c) {
                        const std::size_t pid = src_row + c;
                        if (!is_valid(pid)) {
                            v_out[(dst_row + c) * 3 + 0] = xp[pid * 3 + 0];
                            v_out[(dst_row + c) * 3 + 1] = xp[pid * 3 + 1];
                            v_out[(dst_row + c) * 3 + 2] = xp[pid * 3 + 2];
                            continue;
                        }
                        const std::size_t cur_vidx = vidx++;
                        double vw = 0.0, vx = 0.0, vy = 0.0, vz = 0.0;
                        for (std::size_t rr = rr_lo; rr <= rr_hi; ++rr) {
                            const std::size_t h_idx = (rr - in0) * w + c;
                            const double sw = h_w[h_idx];
                            if (!(sw > 0.0)) continue;
                            const double kw = kern[rr + rad - r];
                            vw += kw * sw;
                            vx += kw * h_xyz[h_idx * 3 + 0];
                            vy += kw * h_xyz[h_idx * 3 + 1];
                            vz += kw * h_xyz[h_idx * 3 + 2];
                        }
                        double nx_v = xp[pid * 3 + 0];
                        double ny_v = xp[pid * 3 + 1];
                        double nz_v = xp[pid * 3 + 2];
                        if (vw > 0.0) {
                            const double inv_w = 1.0 / vw;
                            nx_v = vx * inv_w;
                            ny_v = vy * inv_w;
                            nz_v = vz * inv_w;
                        }
                        v_out[(dst_row + c) * 3 + 0] = nx_v;
                        v_out[(dst_row + c) * 3 + 1] = ny_v;
                        v_out[(dst_row + c) * 3 + 2] = nz_v;
                        if (cur_vidx % disp_stride == 0) {
                            const double dx = nx_v - xp[pid * 3 + 0];
                            const double dy = ny_v - xp[pid * 3 + 1];
                            const double dz = nz_v - xp[pid * 3 + 2];
                            rdisp.push_back(std::sqrt(dx * dx + dy * dy + dz * dz));
                        }
                    }
                }
            });

            for (std::size_t or_i = 0; or_i < out_h; ++or_i) {
                if (!row_disps[or_i].empty()) {
                    disp_samples.insert(disp_samples.end(), row_disps[or_i].begin(), row_disps[or_i].end());
                }
            }

            // Now that [in0, in1) has been consumed, safely commit previous strip's tail.
            if (pending_rows > 0) {
                std::copy_n(pending_tail.data(), pending_rows * w * 3, xp + pending_r0 * w * 3);
                pending_rows = 0;
            }
            const std::size_t commit_end = (r1 < h) ? (r1 > rad ? (r1 - rad) : r0) : r1;
            const std::size_t commit_rows = (commit_end > r0) ? (commit_end - r0) : 0;
            if (commit_rows > 0) {
                std::copy_n(v_out.data(), commit_rows * w * 3, xp + r0 * w * 3);
            }
            if (commit_end < r1) {
                pending_r0 = commit_end;
                pending_rows = r1 - commit_end;
                pending_tail.resize(pending_rows * w * 3);
                std::copy_n(v_out.data() + commit_rows * w * 3, pending_rows * w * 3, pending_tail.data());
            }
        }
        if (pending_rows > 0) {
            std::copy_n(pending_tail.data(), pending_rows * w * 3, xp + pending_r0 * w * 3);
        }
        if (!disp_samples.empty()) {
            report.displacement_um_median = percentile(disp_samples, 0.5);
            report.displacement_um_p95 = percentile(disp_samples, 0.95);
        }

        // 2. Recompute unit geometric normals via centered finite differences on smoothed XYZ.
        detail::parallel_chunks(h, 16, [&](std::size_t, std::size_t, std::size_t rb, std::size_t re) {
            for (std::size_t r = rb; r < re; ++r) {
                const std::size_t row_off = r * w;
                for (std::size_t c = 0; c < w; ++c) {
                    const std::size_t pid = row_off + c;
                    if (!is_valid(pid)) continue;
                    const Vec prev_n = get_unit_nrm(pid);
                    const Vec p = get_xyz(pid);
                    Vec du{0.0, 0.0, 0.0}, dv{0.0, 0.0, 0.0};
                    bool has_du = false, has_dv = false;
                    const bool v_l = (c > 0 && is_valid(pid - 1));
                    const bool v_r = (c + 1 < w && is_valid(pid + 1));
                    if (v_l && v_r) {
                        du = scale(sub(get_xyz(pid + 1), get_xyz(pid - 1)), 0.5);
                        has_du = true;
                    } else if (v_r) {
                        du = sub(get_xyz(pid + 1), p);
                        has_du = true;
                    } else if (v_l) {
                        du = sub(p, get_xyz(pid - 1));
                        has_du = true;
                    }
                    const bool v_u = (r > 0 && is_valid(pid - w));
                    const bool v_d = (r + 1 < h && is_valid(pid + w));
                    if (v_u && v_d) {
                        dv = scale(sub(get_xyz(pid + w), get_xyz(pid - w)), 0.5);
                        has_dv = true;
                    } else if (v_d) {
                        dv = sub(get_xyz(pid + w), p);
                        has_dv = true;
                    } else if (v_u) {
                        dv = sub(p, get_xyz(pid - w));
                        has_dv = true;
                    }
                    Vec n = (norm2(prev_n) > 0.5) ? prev_n : Vec{0.0, 0.0, 1.0};
                    if (has_du && has_dv) {
                        const Vec cr = cross(du, dv);
                        const double cr_len = std::hypot(cr[0], std::hypot(cr[1], cr[2]));
                        if (cr_len > 1e-12 && std::isfinite(cr_len)) {
                            n = {cr[0] / cr_len, cr[1] / cr_len, cr[2] / cr_len};
                            if (norm2(prev_n) > 0.5 && dot(n, prev_n) < 0.0) {
                                n = scale(n, -1.0);
                            }
                        }
                    }
                    np[pid * 3 + 0] = n[0];
                    np[pid * 3 + 1] = n[1];
                    np[pid * 3 + 2] = n[2];
                }
            }
        });
    } else {
        // Ensure valid pixels carry finite unit normals before orientation propagation.
        detail::parallel_chunks(h, 16, [&](std::size_t, std::size_t, std::size_t rb, std::size_t re) {
            for (std::size_t r = rb; r < re; ++r) {
                const std::size_t row_off = r * w;
                for (std::size_t c = 0; c < w; ++c) {
                    const std::size_t pid = row_off + c;
                    if (!is_valid(pid)) continue;
                    Vec n = get_unit_nrm(pid);
                    if (!(norm2(n) > 0.5)) n = {0.0, 0.0, 1.0};
                    np[pid * 3 + 0] = n[0];
                    np[pid * 3 + 1] = n[1];
                    np[pid * 3 + 2] = n[2];
                }
            }
        });
    }

    // 3. Globally continuous normal orientation propagation per 4-connected component
    //    via FIFO bucketed Maximum-Spanning-Tree (Prim) ordered by |dot(n_u, n_v)|, followed by
    //    component-wide strong radial outward voting against the umbilicus (d < 0 toward
    //    umbilicus/recto, d > 0 outward/verso). FIFO deques + two-state visited (2 -> 1)
    //    keep peak scratch memory O(pixels) (~0.5 GB on 500M-px sheets).
    bool any_radial_oriented = false;
    if (do_orient) {
        report.normals_oriented = true;
        constexpr int kBuckets = 64;
        struct PropEdge {
            std::uint32_t u;
            std::uint32_t v;
        };
        auto edge_bucket = [](double abs_cos) noexcept -> int {
            const double d = std::sqrt(std::max(0.0, 1.0 - std::clamp(abs_cos, 0.0, 1.0)));
            return std::clamp(static_cast<int>(d * static_cast<double>(kBuckets - 1) + 0.5), 0, kBuckets - 1);
        };

        std::vector<std::uint8_t> visited(pixels, 0);  // 0 = unvisited, 2 = active component, 1 = finalized
        std::array<std::deque<PropEdge>, kBuckets> buckets;
        std::deque<std::uint32_t> finalize_q;

        for (std::size_t seed = 0; seed < pixels; ++seed) {
            if (visited[seed] != 0 || !is_valid(seed)) continue;
            int min_b = kBuckets;
            double radial_vote = 0.0;
            std::size_t radial_strong = 0;
            double preserve_vote = 0.0;

            auto visit_pixel = [&](std::uint32_t pid, bool flipped) {
                visited[pid] = 2;
                const std::size_t pid_sz = static_cast<std::size_t>(pid);
                if (flipped) {
                    np[pid_sz * 3 + 0] = -np[pid_sz * 3 + 0];
                    np[pid_sz * 3 + 1] = -np[pid_sz * 3 + 1];
                    np[pid_sz * 3 + 2] = -np[pid_sz * 3 + 2];
                }
                preserve_vote += flipped ? -1.0 : 1.0;
                const Vec n = get_nrm(pid_sz);
                if (has_axis) {
                    const Vec p = get_xyz(pid_sz);
                    const Vec c_ax = umbilicus_at(*umbilicus, p[2]);
                    const double rx = p[0] - c_ax[0];
                    const double ry = p[1] - c_ax[1];
                    const double rn = std::hypot(rx, ry);
                    if (rn > 1e-6) {
                        const double proj = (n[0] * rx + n[1] * ry) / rn;
                        if (std::abs(proj) >= opt.radial_seed_min_cos) {
                            radial_vote += proj;
                            ++radial_strong;
                        }
                    }
                }
                const std::size_t r = pid_sz / w;
                const std::size_t c = pid_sz % w;
                auto push_nb = [&](std::size_t nb) {
                    if (visited[nb] != 0 || !is_valid(nb)) return;
                    const double c_abs = std::abs(dot(n, get_nrm(nb)));
                    const int b = edge_bucket(c_abs);
                    buckets[static_cast<std::size_t>(b)].push_back(
                        PropEdge{pid, static_cast<std::uint32_t>(nb)});
                    if (b < min_b) min_b = b;
                };
                if (c > 0) push_nb(pid_sz - 1);
                if (c + 1 < w) push_nb(pid_sz + 1);
                if (r > 0) push_nb(pid_sz - w);
                if (r + 1 < h) push_nb(pid_sz + w);
            };

            visit_pixel(static_cast<std::uint32_t>(seed), false);
            while (min_b < kBuckets) {
                auto& q = buckets[static_cast<std::size_t>(min_b)];
                if (q.empty()) {
                    ++min_b;
                    continue;
                }
                const PropEdge e = q.front();
                q.pop_front();
                if (visited[e.v] != 0) continue;
                const bool flip = dot(get_nrm(static_cast<std::size_t>(e.u)),
                                      get_nrm(static_cast<std::size_t>(e.v))) < 0.0;
                visit_pixel(e.v, flip);
            }

            if (radial_strong > 0) any_radial_oriented = true;
            const bool flip_comp = (radial_strong > 0) ? (radial_vote < 0.0) : (preserve_vote < 0.0);
            visited[seed] = 1;
            finalize_q.push_back(static_cast<std::uint32_t>(seed));
            while (!finalize_q.empty()) {
                const std::size_t pid = static_cast<std::size_t>(finalize_q.front());
                finalize_q.pop_front();
                if (flip_comp) {
                    const std::size_t idx = pid * 3;
                    np[idx + 0] = -np[idx + 0];
                    np[idx + 1] = -np[idx + 1];
                    np[idx + 2] = -np[idx + 2];
                }
                const std::size_t r = pid / w;
                const std::size_t c = pid % w;
                auto enqueue_nb = [&](std::size_t nb) {
                    if (visited[nb] == 2) {
                        visited[nb] = 1;
                        finalize_q.push_back(static_cast<std::uint32_t>(nb));
                    }
                };
                if (c > 0) enqueue_nb(pid - 1);
                if (c + 1 < w) enqueue_nb(pid + 1);
                if (r > 0) enqueue_nb(pid - w);
                if (r + 1 < h) enqueue_nb(pid + w);
            }
        }
    }

    // 4. Final diagnostics: negative edges, outward radial agreement, UV chart radial handedness,
    //    and deterministic bounded 5 * d_normal percentiles.
    report.negative_edges_after = count_neg_edges();
    {
        const std::size_t max_nt = detail::surface_max_threads();
        std::vector<std::size_t> tl_out(max_nt, 0), tl_rad(max_nt, 0);
        std::vector<double> tl_uv_rad_vote(max_nt, 0.0);
        std::vector<std::size_t> tl_uv_rad_strong(max_nt, 0);
        std::vector<std::vector<double>> tl_dn(max_nt);
        detail::parallel_chunks(h, 16, [&](std::size_t tid, std::size_t, std::size_t rb, std::size_t re) {
            std::size_t l_out = 0, l_rad = 0, l_uv_strong = 0;
            double l_uv_vote = 0.0;
            auto& l_dn = tl_dn[tid];
            for (std::size_t r = rb; r < re; ++r) {
                const std::size_t row_off = r * w;
                const bool interior_r = (r > 0 && r + 1 < h);
                std::size_t dn_idx = row_dn_prefix[r];
                for (std::size_t c = 0; c < w; ++c) {
                    const std::size_t pid = row_off + c;
                    if (!is_valid(pid)) continue;
                    const Vec n = get_unit_nrm(pid);
                    if (has_axis) {
                        const Vec p = get_xyz(pid);
                        const Vec c_ax = umbilicus_at(*umbilicus, p[2]);
                        const double rx = p[0] - c_ax[0];
                        const double ry = p[1] - c_ax[1];
                        const double rn = std::hypot(rx, ry);
                        if (rn > 1e-6) {
                            ++l_rad;
                            if (n[0] * rx + n[1] * ry > 0.0) ++l_out;
                            if (do_orient && any_radial_oriented &&
                                r + 1 < h && c + 1 < w && is_valid(pid + 1) && is_valid(pid + w)) {
                                const Vec gn = cross(sub(get_xyz(pid + 1), p), sub(get_xyz(pid + w), p));
                                const double gnl = std::hypot(gn[0], std::hypot(gn[1], gn[2]));
                                if (gnl > 1e-12 && std::isfinite(gnl)) {
                                    const double gproj = (gn[0] * rx + gn[1] * ry) / (gnl * rn);
                                    if (std::abs(gproj) >= opt.radial_seed_min_cos) {
                                        l_uv_vote += gproj;
                                        ++l_uv_strong;
                                    }
                                }
                            }
                        }
                    }
                    if (interior_r && c > 0 && c + 1 < w &&
                        is_valid(pid - 1) && is_valid(pid + 1) &&
                        is_valid(pid - w) && is_valid(pid + w)) {
                        const std::size_t cur_dn = dn_idx++;
                        if (cur_dn % dn_stride == 0) {
                            const Vec dnu = scale(sub(get_unit_nrm(pid + 1), get_unit_nrm(pid - 1)), 0.5);
                            const Vec dnv = scale(sub(get_unit_nrm(pid + w), get_unit_nrm(pid - w)), 0.5);
                            const double dn5 = 5.0 * std::sqrt(norm2(dnu) + norm2(dnv));
                            if (std::isfinite(dn5)) l_dn.push_back(dn5);
                        }
                    }
                }
            }
            tl_out[tid] = l_out;
            tl_rad[tid] = l_rad;
            tl_uv_rad_vote[tid] = l_uv_vote;
            tl_uv_rad_strong[tid] = l_uv_strong;
        });
        std::size_t tot_out = 0, tot_rad = 0, tot_dn = 0, tot_uv_strong = 0;
        double tot_uv_vote = 0.0;
        for (std::size_t t = 0; t < max_nt; ++t) {
            tot_out += tl_out[t];
            tot_rad += tl_rad[t];
            tot_dn += tl_dn[t].size();
            tot_uv_strong += tl_uv_rad_strong[t];
            tot_uv_vote += tl_uv_rad_vote[t];
        }
        report.normal_outward_fraction =
            (tot_rad > 0) ? (static_cast<double>(tot_out) / static_cast<double>(tot_rad)) : 0.0;
        report.uv_normal_sign =
            (do_orient && has_axis && any_radial_oriented && tot_uv_strong > 0 && tot_uv_vote < 0.0)
                ? -1
                : 1;
        std::vector<double> all_dn;
        all_dn.reserve(tot_dn);
        for (auto& v : tl_dn) all_dn.insert(all_dn.end(), v.begin(), v.end());
        if (!all_dn.empty()) {
            report.d_normal_5x_median = percentile(all_dn, 0.5);
            report.d_normal_5x_p95 = percentile(all_dn, 0.95);
        }
    }
    return report;
}

namespace {

inline double wrap_half_turn(double d) noexcept {
    double r = std::remainder(d, 1.0);
    if (r >= 0.5) r -= 1.0;
    if (r < -0.5) r += 1.0;
    return r;
}

double weighted_median(std::vector<std::pair<double, double>>& vw) {
    std::size_t n = 0;
    double sum_w = 0.0;
    for (const auto& p : vw) {
        if (p.second > 0.0 && std::isfinite(p.first) && std::isfinite(p.second)) {
            vw[n++] = p;
            sum_w += p.second;
        }
    }
    if (n == 0 || !(sum_w > 0.0)) return 0.0;
    vw.resize(n);
    std::sort(vw.begin(), vw.end(), [](const auto& a, const auto& b) {
        return a.first != b.first ? (a.first < b.first) : (a.second < b.second);
    });
    const double half = 0.5 * sum_w;
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        acc += vw[i].second;
        if (acc >= half) return vw[i].first;
    }
    return vw.back().first;
}

// Joint 4x4 Hann-windowed WLS harmonic fit:
//   y_m ~= c0 + c1 * dL_m + a * cos(2*pi*L_m) + b * sin(2*pi*L_m)
// Eliminates DC and linear intensity-ramp leakage identically over exact integer cycles
// and computes exact 1st-harmonic R^2 plus 2nd-harmonic dominance check.
bool fit_harmonic_wls4(const double* L_vals, const double* dL_vals, const double* y_vals,
                       std::size_t M, double& out_a, double& out_b, double& out_r2,
                       bool reject_second_harmonic) noexcept {
    double G[4][4]{};
    double rhs[4]{};
    double sum_w = 0.0;
    double cs[64]{}, sn[64]{}, wts[64]{};
    if (M < 8 || M > 64) return false;
    for (std::size_t m = 0; m < M; ++m) {
        const double wm = 0.5 * (1.0 - std::cos(kTau * (static_cast<double>(m) + 0.5) / static_cast<double>(M)));
        const double lf = L_vals[m] - std::floor(L_vals[m]);
        const double ang = kTau * lf;
        const double c = std::cos(ang);
        const double s = std::sin(ang);
        wts[m] = wm;
        cs[m] = c;
        sn[m] = s;
        sum_w += wm;
        const double phi[4] = {1.0, dL_vals[m], c, s};
        const double y = y_vals[m];
        if (!std::isfinite(y)) return false;
        for (int r = 0; r < 4; ++r) {
            rhs[r] += wm * phi[r] * y;
            for (int col = r; col < 4; ++col) {
                G[r][col] += wm * phi[r] * phi[col];
            }
        }
    }
    if (!(sum_w > 1e-12)) return false;
    for (int r = 0; r < 4; ++r) {
        for (int col = 0; col < r; ++col) G[r][col] = G[col][r];
    }

    // 2x2 linear-trend fit for exact detrended denominator SSE_lin.
    const double det2 = G[0][0] * G[1][1] - G[0][1] * G[0][1];
    if (!(det2 > 1e-18 && std::isfinite(det2))) return false;
    const double lin0 = (G[1][1] * rhs[0] - G[0][1] * rhs[1]) / det2;
    const double lin1 = (-G[0][1] * rhs[0] + G[0][0] * rhs[1]) / det2;
    double sse2 = 0.0;
    for (std::size_t m = 0; m < M; ++m) {
        const double e = y_vals[m] - (lin0 + lin1 * dL_vals[m]);
        sse2 += wts[m] * e * e;
    }
    if (!(sse2 > 1e-12 && std::isfinite(sse2))) return false;

    // 4x4 Cholesky factorization L * L^T = G.
    double Lmat[4][4]{};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = G[i][j];
            for (int k = 0; k < j; ++k) s -= Lmat[i][k] * Lmat[j][k];
            if (i == j) {
                if (!(s > 1e-12 && std::isfinite(s))) return false;
                Lmat[i][j] = std::sqrt(s);
            } else {
                Lmat[i][j] = s / Lmat[j][j];
            }
        }
    }
    double zsol[4]{}, coef[4]{};
    for (int i = 0; i < 4; ++i) {
        double s = rhs[i];
        for (int k = 0; k < i; ++k) s -= Lmat[i][k] * zsol[k];
        zsol[i] = s / Lmat[i][i];
    }
    for (int i = 3; i >= 0; --i) {
        double s = zsol[i];
        for (int k = i + 1; k < 4; ++k) s -= Lmat[k][i] * coef[k];
        coef[i] = s / Lmat[i][i];
    }
    if (!(std::isfinite(coef[0]) && std::isfinite(coef[1]) &&
          std::isfinite(coef[2]) && std::isfinite(coef[3]))) {
        return false;
    }

    double sse4 = 0.0;
    double a2 = 0.0, b2 = 0.0;
    for (std::size_t m = 0; m < M; ++m) {
        const double lin_m = coef[0] + coef[1] * dL_vals[m];
        const double fit_m = lin_m + coef[2] * cs[m] + coef[3] * sn[m];
        const double e4 = y_vals[m] - fit_m;
        sse4 += wts[m] * e4 * e4;
        if (reject_second_harmonic) {
            const double res_lin = y_vals[m] - lin_m;
            const double c2 = 2.0 * cs[m] * cs[m] - 1.0;
            const double s2 = 2.0 * sn[m] * cs[m];
            a2 += wts[m] * res_lin * c2;
            b2 += wts[m] * res_lin * s2;
        }
    }
    const double amp1 = std::hypot(coef[2], coef[3]);
    if (!(amp1 > 1e-12 && std::isfinite(amp1))) return false;
    if (reject_second_harmonic) {
        const double amp2 = (2.0 / sum_w) * std::hypot(a2, b2);
        if (amp2 > 1.5 * amp1) return false;
    }
    out_a = coef[2];
    out_b = coef[3];
    out_r2 = std::clamp(1.0 - sse4 / sse2, 0.0, 1.0);
    return true;
}

void validate_phase_cal_opts(const PhaseCalibrationOptions& opt) {
    require_arg(opt.mode == "ct" || opt.mode == "validate" || opt.mode == "fuse" || opt.mode == "hv",
                "phase_calibration.mode must be ct, validate, fuse, or hv");
    require_arg(opt.lattice_type == "cartesian" || opt.lattice_type == "scroll",
                "phase_calibration.lattice_type must be cartesian or scroll");
    require_arg(std::isfinite(opt.lattice_spacing_um) && opt.lattice_spacing_um >= 40.0 &&
                    opt.lattice_spacing_um <= 20000.0,
                "phase_calibration.lattice_spacing_um must be finite and in [40, 20000]");
    if (opt.lattice_spacing_xyz_um.has_value()) {
        for (int d = 0; d < 3; ++d) {
            const double s = (*opt.lattice_spacing_xyz_um)[d];
            require_arg(std::isfinite(s) && s >= 40.0 && s <= 20000.0,
                        "phase_calibration.lattice_spacing_xyz_um entries must be finite and in [40, 20000]");
        }
    }
    require_arg(std::isfinite(opt.scroll_step_turns) && opt.scroll_step_turns >= 0.25 &&
                    opt.scroll_step_turns <= 4.0,
                "phase_calibration.scroll_step_turns must be finite and in [0.25, 4.0]");
    require_arg(std::isfinite(opt.scroll_tangent_step_um) && opt.scroll_tangent_step_um >= 20.0 &&
                    opt.scroll_tangent_step_um <= 20000.0,
                "phase_calibration.scroll_tangent_step_um must be finite and in [20, 20000]");
    require_arg(std::isfinite(opt.scroll_z_step_um) && opt.scroll_z_step_um >= 20.0 &&
                    opt.scroll_z_step_um <= 20000.0,
                "phase_calibration.scroll_z_step_um must be finite and in [20, 20000]");
    require_arg(opt.max_lattice_nodes >= 8 && opt.max_lattice_nodes <= 2'000'000,
                "phase_calibration.max_lattice_nodes must be in [8, 2000000]");
    require_arg(std::isfinite(opt.band_turns) && opt.band_turns >= 0.0,
                "phase_calibration.band_turns must be finite and nonnegative");
    if (opt.level_band.has_value()) {
        require_arg(std::isfinite(opt.level_band->first) && std::isfinite(opt.level_band->second) &&
                        opt.level_band->first <= opt.level_band->second,
                    "phase_calibration.level_band must be a finite ordered [lo, hi] pair");
    }
    require_arg(std::isfinite(opt.min_pitch_um) && opt.min_pitch_um > 0.0 &&
                    std::isfinite(opt.max_pitch_um) && opt.max_pitch_um >= opt.min_pitch_um,
                "phase_calibration pitch bounds must be positive and ordered");
    require_arg(std::isfinite(opt.min_coherence) && opt.min_coherence > 0.0 && opt.min_coherence <= 0.99,
                "phase_calibration.min_coherence must be in (0, 0.99]");
    require_arg(std::isfinite(opt.hv_min_coherence) && opt.hv_min_coherence > 0.0 &&
                    opt.hv_min_coherence <= 0.99,
                "phase_calibration.hv_min_coherence must be in (0, 0.99]");
    require_arg(std::isfinite(opt.hv_weight) && opt.hv_weight >= 0.0 && opt.hv_weight <= 10.0,
                "phase_calibration.hv_weight must be in [0, 10]");
    require_arg(std::isfinite(opt.hv_min_radial_cos) && opt.hv_min_radial_cos >= 0.0 &&
                    opt.hv_min_radial_cos <= 0.99,
                "phase_calibration.hv_min_radial_cos must be in [0, 0.99]");
    require_arg(opt.hv_patch_radius >= 2 && opt.hv_patch_radius <= 8,
                "phase_calibration.hv_patch_radius must be in [2, 8]");
    require_arg(std::isfinite(opt.smoothness) && opt.smoothness >= 0.01 && opt.smoothness <= 1e6,
                "phase_calibration.smoothness must be finite and in [0.01, 1e6]");
    if (opt.radial_smoothness_scale.has_value()) {
        require_arg(std::isfinite(*opt.radial_smoothness_scale) &&
                        *opt.radial_smoothness_scale >= 0.01 && *opt.radial_smoothness_scale <= 1.0,
                    "phase_calibration.radial_smoothness_scale must be finite and in [0.01, 1.0]");
    }
    if (opt.max_edge_dphi_turns.has_value()) {
        require_arg(std::isfinite(*opt.max_edge_dphi_turns) &&
                        *opt.max_edge_dphi_turns > 0.05 && *opt.max_edge_dphi_turns <= 0.50,
                    "phase_calibration.max_edge_dphi_turns must be finite and in (0.05, 0.50]");
    }
    require_arg(std::isfinite(opt.huber_turns) && opt.huber_turns > 0.0,
                "phase_calibration.huber_turns must be finite and > 0");
    require_arg(opt.irls_iterations >= 1 && opt.irls_iterations <= 16,
                "phase_calibration.irls_iterations must be in [1, 16]");
    require_arg(std::isfinite(opt.max_correction_turns) && opt.max_correction_turns > 0.0 &&
                    opt.max_correction_turns <= 10.0,
                "phase_calibration.max_correction_turns must be in (0, 10]");
    require_arg(std::isfinite(opt.max_slope_ratio) && opt.max_slope_ratio > 0.0 &&
                    opt.max_slope_ratio <= 0.5,
                "phase_calibration.max_slope_ratio must be in (0, 0.5]");
    require_arg(std::isfinite(opt.anchor_air_ct_max) && opt.anchor_air_ct_max >= 0.0 &&
                    opt.anchor_air_ct_max <= 255.0,
                "phase_calibration.anchor_air_ct_max must be finite and in [0, 255]");
    require_arg(std::isfinite(opt.anchor_material_ct_min) &&
                    opt.anchor_material_ct_min >= opt.anchor_air_ct_max &&
                    opt.anchor_material_ct_min <= 255.0,
                "phase_calibration.anchor_material_ct_min must be in [anchor_air_ct_max, 255]");
    require_arg(std::isfinite(opt.anchor_min_contrast) && opt.anchor_min_contrast >= 1.0 &&
                    opt.anchor_min_contrast <= 255.0,
                "phase_calibration.anchor_min_contrast must be finite and in [1, 255]");
    require_arg(std::isfinite(opt.anchor_min_coherence) && opt.anchor_min_coherence > 0.0 &&
                    opt.anchor_min_coherence <= 0.99,
                "phase_calibration.anchor_min_coherence must be in (0, 0.99]");
    require_arg(opt.unanchored_policy == "extrapolate" || opt.unanchored_policy == "zero" ||
                    opt.unanchored_policy == "fail",
                "phase_calibration.unanchored_policy must be extrapolate, zero, or fail");
    for (const auto& a : opt.anchors) {
        require_arg(std::isfinite(a.xyz[0]) && std::isfinite(a.xyz[1]) && std::isfinite(a.xyz[2]),
                    "phase_calibration.anchors xyz must be finite");
        require_arg(std::isfinite(a.target_level),
                    "phase_calibration.anchors target_level must be finite");
        require_arg(std::isfinite(a.weight) && a.weight > 0.0,
                    "phase_calibration.anchors weight must be finite and positive");
    }
}

bool check_open_sheet_ray(const double* Lm, const double* ctm, std::size_t M,
                          double phi_a, const PhaseCalibrationOptions& opt) noexcept {
    int in_run = 0, out_run = 0, in_max_run = 0, out_max_run = 0;
    double in_sum = 0.0, out_sum = 0.0;
    std::size_t in_cnt = 0, out_cnt = 0;
    double ct_peak = -std::numeric_limits<double>::infinity();
    double ct_center_min = std::numeric_limits<double>::infinity();
    std::size_t n_center = 0;
    double mat_sin = 0.0, mat_cos = 0.0;
    for (std::size_t m = 0; m < M; ++m) {
        const double du = wrap_half_turn(Lm[m] - phi_a);
        const double cv = ctm[m];
        if (du >= -0.50 && du <= -0.22) {
            out_run = 0;
            if (cv < opt.anchor_air_ct_max) {
                ++in_run;
                in_max_run = std::max(in_max_run, in_run);
                in_sum += cv;
                ++in_cnt;
            } else {
                in_run = 0;
            }
        } else if (du >= 0.22 && du <= 0.50) {
            in_run = 0;
            if (cv < opt.anchor_air_ct_max) {
                ++out_run;
                out_max_run = std::max(out_max_run, out_run);
                out_sum += cv;
                ++out_cnt;
            } else {
                out_run = 0;
            }
        } else {
            in_run = 0;
            out_run = 0;
            if (std::abs(du) <= 0.15) {
                ct_peak = std::max(ct_peak, cv);
                ct_center_min = std::min(ct_center_min, cv);
                ++n_center;
            }
        }
        if (std::abs(du) <= 0.30 && cv >= opt.anchor_material_ct_min) {
            const double wt = std::max(1.0, cv - opt.anchor_air_ct_max);
            mat_sin += wt * std::sin(kTau * du);
            mat_cos += wt * std::cos(kTau * du);
        }
    }
    if (in_max_run < 2 || out_max_run < 2 || in_cnt == 0 || out_cnt == 0 || n_center == 0) return false;
    const double ct_air_in = in_sum / static_cast<double>(in_cnt);
    const double ct_air_out = out_sum / static_cast<double>(out_cnt);
    if (!(ct_peak >= opt.anchor_material_ct_min &&
          ct_center_min >= opt.anchor_air_ct_max &&
          (ct_peak - std::max(ct_air_in, ct_air_out)) >= opt.anchor_min_contrast)) {
        return false;
    }
    if (!(std::hypot(mat_sin, mat_cos) > 1e-12)) return false;
    const double phi_mat_rel = std::atan2(mat_sin, mat_cos) / kTau;
    return std::abs(phi_mat_rel) <= 0.15;
}

struct ScrollCellKey {
    std::uint32_t iz = 0;
    std::uint32_t iw = 0;
    std::int32_t cx = 0;
    std::int32_t cy = 0;
    bool operator==(const ScrollCellKey& o) const noexcept {
        return iz == o.iz && iw == o.iw && cx == o.cx && cy == o.cy;
    }
};

inline std::uint64_t hash_scroll_cell(const ScrollCellKey& k) noexcept {
    std::uint64_t h = (static_cast<std::uint64_t>(k.iz) << 32) ^ static_cast<std::uint64_t>(k.iw);
    h ^= (static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.cx)) * 0x9e3779b97f4a7c15ULL);
    h ^= (static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.cy)) * 0xbf58476d1ce4e5b9ULL);
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
    h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
    return h ^ (h >> 31);
}

struct ScrollSpatialIndex {
    const ScrollPhaseLattice* sc = nullptr;
    double cell_xy = 500.0;
    double inv_cell_xy = 1.0 / 500.0;
    double xmin = 0.0;
    double ymin = 0.0;
    struct Bucket {
        ScrollCellKey key;
        std::uint32_t offset = 0;
        std::uint32_t count = 0;
        bool occupied = false;
    };
    std::vector<Bucket> table;
    std::size_t mask = 0;
    std::vector<std::uint32_t> perm;

    void build(const ScrollPhaseLattice& lat, double cell_size_um) {
        sc = &lat;
        cell_xy = std::max(cell_size_um, 1.0);
        inv_cell_xy = 1.0 / cell_xy;
        const std::size_t M = lat.node_xyz.size() / 3;
        table.clear();
        perm.clear();
        mask = 0;
        if (M == 0 || lat.nz == 0 || lat.nw == 0) return;

        xmin = lat.node_xyz[0];
        ymin = lat.node_xyz[1];
        for (std::size_t i = 1; i < M; ++i) {
            xmin = std::min(xmin, lat.node_xyz[3 * i + 0]);
            ymin = std::min(ymin, lat.node_xyz[3 * i + 1]);
        }

        // First assign each node its (iz, iw, cx, cy) key and group via open addressing.
        struct NodeKeyRef {
            ScrollCellKey key;
            std::uint32_t nid;
        };
        std::vector<NodeKeyRef> refs;
        refs.reserve(M);
        for (std::size_t iz = 0; iz < lat.nz; ++iz) {
            for (std::size_t iw = 0; iw < lat.nw; ++iw) {
                const std::uint32_t b0 = lat.slice_level_offsets[iz * lat.nw + iw];
                const std::uint32_t b1 = lat.slice_level_offsets[iz * lat.nw + iw + 1];
                for (std::uint32_t nid = b0; nid < b1; ++nid) {
                    const double gx_f = std::clamp(std::floor((lat.node_xyz[3 * nid + 0] - xmin) * inv_cell_xy),
                                                   -1e9, 1e9);
                    const double gy_f = std::clamp(std::floor((lat.node_xyz[3 * nid + 1] - ymin) * inv_cell_xy),
                                                   -1e9, 1e9);
                    const std::int32_t cx = static_cast<std::int32_t>(gx_f);
                    const std::int32_t cy = static_cast<std::int32_t>(gy_f);
                    refs.push_back({{static_cast<std::uint32_t>(iz), static_cast<std::uint32_t>(iw), cx, cy}, nid});
                }
            }
        }
        std::sort(refs.begin(), refs.end(), [](const NodeKeyRef& a, const NodeKeyRef& b) {
            if (a.key.iz != b.key.iz) return a.key.iz < b.key.iz;
            if (a.key.iw != b.key.iw) return a.key.iw < b.key.iw;
            if (a.key.cx != b.key.cx) return a.key.cx < b.key.cx;
            if (a.key.cy != b.key.cy) return a.key.cy < b.key.cy;
            return a.nid < b.nid;
        });

        perm.resize(refs.size());
        std::size_t unique_buckets = 0;
        for (std::size_t i = 0; i < refs.size(); ++i) {
            perm[i] = refs[i].nid;
            if (i == 0 || !(refs[i].key == refs[i - 1].key)) ++unique_buckets;
        }
        std::size_t cap = 16;
        while (cap < unique_buckets * 2 + 1) cap <<= 1;
        table.assign(cap, Bucket{});
        mask = cap - 1;

        for (std::size_t i = 0; i < refs.size();) {
            std::size_t j = i + 1;
            while (j < refs.size() && refs[j].key == refs[i].key) ++j;
            std::size_t slot = static_cast<std::size_t>(hash_scroll_cell(refs[i].key)) & mask;
            while (table[slot].occupied) slot = (slot + 1) & mask;
            table[slot] = {refs[i].key, static_cast<std::uint32_t>(i),
                           static_cast<std::uint32_t>(j - i), true};
            i = j;
        }
    }

    const Bucket* find_bucket(std::uint32_t iz, std::uint32_t iw, std::int32_t cx, std::int32_t cy) const noexcept {
        if (table.empty()) return nullptr;
        const ScrollCellKey k{iz, iw, cx, cy};
        std::size_t slot = static_cast<std::size_t>(hash_scroll_cell(k)) & mask;
        while (table[slot].occupied) {
            if (table[slot].key == k) return &table[slot];
            slot = (slot + 1) & mask;
        }
        return nullptr;
    }

    double eval_exact_slice_level_dist(std::size_t iz, std::size_t iw, double x, double y,
                                       double& out_best_d2) const noexcept {
        out_best_d2 = std::numeric_limits<double>::infinity();
        const std::uint32_t b0 = sc->slice_level_offsets[iz * sc->nw + iw];
        const std::uint32_t b1 = sc->slice_level_offsets[iz * sc->nw + iw + 1];
        if (b0 == b1) return std::numeric_limits<double>::quiet_NaN();

        const double cx_f = std::clamp(std::floor((x - xmin) * inv_cell_xy), -1e9, 1e9);
        const double cy_f = std::clamp(std::floor((y - ymin) * inv_cell_xy), -1e9, 1e9);
        const std::int32_t cx = static_cast<std::int32_t>(cx_f);
        const std::int32_t cy = static_cast<std::int32_t>(cy_f);
        const double R = 1.6 * cell_xy;
        const double R2 = R * R;
        const double* xyz = sc->node_xyz.data();
        const double* dp = sc->node_dp.data();
        const bool has_gxy = (sc->node_g_xy.size() == 2 * (sc->node_xyz.size() / 3));
        const double* gxy = has_gxy ? sc->node_g_xy.data() : nullptr;

        double best_d2 = std::numeric_limits<double>::infinity();
        std::uint32_t best_nid = kAbsent32;
        for (std::int32_t dy = -2; dy <= 2; ++dy) {
            for (std::int32_t dx = -2; dx <= 2; ++dx) {
                const Bucket* b = find_bucket(static_cast<std::uint32_t>(iz),
                                              static_cast<std::uint32_t>(iw),
                                              cx + dx, cy + dy);
                if (!b) continue;
                for (std::uint32_t k = 0; k < b->count; ++k) {
                    const std::uint32_t nid = perm[b->offset + k];
                    const double ex = xyz[3 * nid + 0] - x;
                    const double ey = xyz[3 * nid + 1] - y;
                    const double d2 = ex * ex + ey * ey;
                    if (d2 <= R2 && d2 < best_d2) {
                        best_d2 = d2;
                        best_nid = nid;
                    }
                }
            }
        }
        if (best_nid != kAbsent32) {
            out_best_d2 = best_d2;
            const double d_cut = std::min(R, 1.5 * std::sqrt(best_d2) + 0.45 * sc->tangent_step_um);
            const double d_cut2 = d_cut * d_cut;
            const double sigma = std::max(0.55 * sc->tangent_step_um, 1.0);
            const double inv_2s2 = 0.5 / (sigma * sigma);
            const double bx = xyz[3 * best_nid + 0];
            const double by = xyz[3 * best_nid + 1];
            const double gbx = has_gxy ? gxy[2 * best_nid + 0] : 0.0;
            const double gby = has_gxy ? gxy[2 * best_nid + 1] : 0.0;
            const bool gate_g = has_gxy && (gbx * gbx + gby * gby > 0.25);

            double wsum = 0.0, vsum = 0.0;
            for (std::int32_t dy = -2; dy <= 2; ++dy) {
                for (std::int32_t dx = -2; dx <= 2; ++dx) {
                    const Bucket* b = find_bucket(static_cast<std::uint32_t>(iz),
                                                  static_cast<std::uint32_t>(iw),
                                                  cx + dx, cy + dy);
                    if (!b) continue;
                    for (std::uint32_t k = 0; k < b->count; ++k) {
                        const std::uint32_t nid = perm[b->offset + k];
                        const double ex = xyz[3 * nid + 0] - x;
                        const double ey = xyz[3 * nid + 1] - y;
                        const double d2 = ex * ex + ey * ey;
                        if (d2 > d_cut2) continue;
                        if (gate_g && nid != best_nid) {
                            const double gi_x = gxy[2 * nid + 0];
                            const double gi_y = gxy[2 * nid + 1];
                            if (gi_x * gi_x + gi_y * gi_y > 0.25) {
                                if (gi_x * gbx + gi_y * gby <= 0.5) continue;
                            }
                            const double rx = xyz[3 * nid + 0] - bx;
                            const double ry = xyz[3 * nid + 1] - by;
                            const double rlen = std::hypot(rx, ry);
                            if (std::abs(rx * gbx + ry * gby) > 0.65 * rlen + 1e-6) continue;
                        }
                        const double wt = std::exp(-d2 * inv_2s2);
                        wsum += wt;
                        vsum += wt * dp[nid];
                    }
                }
            }
            return (wsum > 1e-18) ? (vsum / wsum) : dp[best_nid];
        }

        // Fallback: nearest node anywhere on (iz, iw).
        double fb_d2 = std::numeric_limits<double>::infinity();
        std::uint32_t fb_nid = b0;
        for (std::uint32_t nid = b0; nid < b1; ++nid) {
            const double ex = xyz[3 * nid + 0] - x;
            const double ey = xyz[3 * nid + 1] - y;
            const double d2 = ex * ex + ey * ey;
            if (d2 < fb_d2) {
                fb_d2 = d2;
                fb_nid = nid;
            }
        }
        out_best_d2 = fb_d2;
        return dp[fb_nid];
    }

    double eval_slice_level(std::size_t iz, std::size_t iw, double x, double y) const noexcept {
        double d2 = 0.0;
        const double v = eval_exact_slice_level_dist(iz, iw, x, y, d2);
        if (std::isfinite(v)) return v;
        // Symmetric fallback: nearest non-empty radial level on slice iz (by Euclidean distance).
        for (std::size_t d = 1; d < sc->nw; ++d) {
            double best = std::numeric_limits<double>::quiet_NaN();
            double best_d2 = std::numeric_limits<double>::infinity();
            if (iw >= d) {
                double dl2 = 0.0;
                const double vl = eval_exact_slice_level_dist(iz, iw - d, x, y, dl2);
                if (std::isfinite(vl) && dl2 < best_d2) {
                    best = vl;
                    best_d2 = dl2;
                }
            }
            if (iw + d < sc->nw) {
                double dr2 = 0.0;
                const double vr = eval_exact_slice_level_dist(iz, iw + d, x, y, dr2);
                if (std::isfinite(vr) && dr2 < best_d2) {
                    best = vr;
                    best_d2 = dr2;
                }
            }
            if (std::isfinite(best)) return best;
        }
        // Symmetric fallback: nearest non-empty Z slice (by Euclidean distance).
        for (std::size_t dz = 1; dz < sc->nz; ++dz) {
            double best = std::numeric_limits<double>::quiet_NaN();
            double best_d2 = std::numeric_limits<double>::infinity();
            for (int side = 0; side < 2; ++side) {
                std::size_t iz2 = 0;
                if (side == 0) {
                    if (iz < dz) continue;
                    iz2 = iz - dz;
                } else {
                    if (iz + dz >= sc->nz) continue;
                    iz2 = iz + dz;
                }
                double dz2 = 0.0;
                const double vz = eval_exact_slice_level_dist(iz2, iw, x, y, dz2);
                if (std::isfinite(vz) && dz2 < best_d2) {
                    best = vz;
                    best_d2 = dz2;
                }
            }
            if (std::isfinite(best)) return best;
            for (std::size_t d = 1; d < sc->nw; ++d) {
                for (int side = 0; side < 2; ++side) {
                    std::size_t iz2 = 0;
                    if (side == 0) {
                        if (iz < dz) continue;
                        iz2 = iz - dz;
                    } else {
                        if (iz + dz >= sc->nz) continue;
                        iz2 = iz + dz;
                    }
                    if (iw >= d) {
                        double dl2 = 0.0;
                        const double vl = eval_exact_slice_level_dist(iz2, iw - d, x, y, dl2);
                        if (std::isfinite(vl) && dl2 < best_d2) {
                            best = vl;
                            best_d2 = dl2;
                        }
                    }
                    if (iw + d < sc->nw) {
                        double dr2 = 0.0;
                        const double vr = eval_exact_slice_level_dist(iz2, iw + d, x, y, dr2);
                        if (std::isfinite(vr) && dr2 < best_d2) {
                            best = vr;
                            best_d2 = dr2;
                        }
                    }
                }
                if (std::isfinite(best)) return best;
            }
        }
        return 0.0;
    }

    double eval(const Vec& p, double w_turns) const noexcept {
        if (!sc || sc->nz == 0 || sc->nw == 0 || sc->node_dp.empty() || !std::isfinite(w_turns)) return 0.0;
        std::size_t iz0 = 0, iz1 = 0;
        double wz1 = 0.0;
        if (sc->nz > 1 && sc->z_step >= 1e-12 && std::isfinite(p[2])) {
            const double uz = std::clamp((p[2] - sc->z_origin) / sc->z_step, 0.0,
                                         static_cast<double>(sc->nz - 1));
            iz0 = std::min<std::size_t>(static_cast<std::size_t>(std::floor(uz)), sc->nz - 2);
            iz1 = iz0 + 1;
            wz1 = uz - static_cast<double>(iz0);
        }
        std::size_t iw0 = 0, iw1 = 0;
        double ww1 = 0.0;
        if (sc->nw > 1 && sc->w_step >= 1e-12) {
            const double uw = std::clamp((w_turns - sc->w_origin) / sc->w_step, 0.0,
                                         static_cast<double>(sc->nw - 1));
            iw0 = std::min<std::size_t>(static_cast<std::size_t>(std::floor(uw)), sc->nw - 2);
            iw1 = iw0 + 1;
            ww1 = uw - static_cast<double>(iw0);
        }
        const double wz0 = 1.0 - wz1;
        const double ww0 = 1.0 - ww1;
        const double v00 = eval_slice_level(iz0, iw0, p[0], p[1]);
        if (iz0 == iz1 && iw0 == iw1) return v00;
        const double v0 = (iz0 == iz1) ? v00 : (wz0 * v00 + wz1 * eval_slice_level(iz1, iw0, p[0], p[1]));
        if (iw0 == iw1) return v0;
        const double v10 = eval_slice_level(iz0, iw1, p[0], p[1]);
        const double v1 = (iz0 == iz1) ? v10 : (wz0 * v10 + wz1 * eval_slice_level(iz1, iw1, p[0], p[1]));
        return ww0 * v0 + ww1 * v1;
    }
};

struct ScrollSliceContours {
    std::vector<Vec> pts;                         // Emitted nodes on this Z slice
    std::vector<std::array<double, 2>> pts_gxy;   // Unit 2D W_2d gradient normal per node
    std::vector<std::uint32_t> level_offsets;     // Length nw + 1
    std::vector<std::pair<std::uint32_t, std::uint32_t>> tan_edges;   // Local node pairs (1-hop)
    std::vector<std::pair<std::uint32_t, std::uint32_t>> tan_bridges; // Local node pairs (2-hop MST)
};

ScrollSliceContours extract_scroll_contours_2d(
    const std::vector<double>& w2d, std::size_t ny2, std::size_t nx2,
    double x0, double y0, double dx2, double dy2, double z_k,
    double w_origin, double w_step, std::size_t nw,
    double ds_um, const std::vector<Vec>& umbilicus, double r_min_axis) {
    ScrollSliceContours res;
    res.level_offsets.assign(nw + 1, 0);
    if (ny2 < 2 || nx2 < 2 || nw == 0) return res;
    require_arg(ny2 < (std::size_t{1} << 21) && nx2 < (std::size_t{1} << 21),
                "scroll contour slice dimensions exceed 21-bit edge-id limit");

    auto pack_edge = [](std::uint64_t orient, std::uint64_t iy, std::uint64_t ix) noexcept -> std::uint64_t {
        return (orient << 42) | (iy << 21) | ix;
    };
    auto edge_xy = [&](std::uint64_t orient, std::size_t iy, std::size_t ix, double w_lvl) noexcept -> std::array<double, 2> {
        const double a = w2d[iy * nx2 + ix];
        const double b = (orient == 0) ? w2d[iy * nx2 + ix + 1] : w2d[(iy + 1) * nx2 + ix];
        const double den = b - a;
        const double t = (std::abs(den) > 1e-12) ? std::clamp((w_lvl - a) / den, 0.0, 1.0) : 0.5;
        if (orient == 0) return {x0 + (static_cast<double>(ix) + t) * dx2, y0 + static_cast<double>(iy) * dy2};
        return {x0 + static_cast<double>(ix) * dx2, y0 + (static_cast<double>(iy) + t) * dy2};
    };
    auto sample_grad_2d = [&](double px, double py) noexcept -> std::array<double, 2> {
        const double ux = std::clamp((px - x0) / std::max(dx2, 1e-12), 0.0, static_cast<double>(nx2 - 1));
        const double uy = std::clamp((py - y0) / std::max(dy2, 1e-12), 0.0, static_cast<double>(ny2 - 1));
        const std::size_t ix0 = std::min<std::size_t>(static_cast<std::size_t>(std::floor(ux)), nx2 - 2);
        const std::size_t iy0 = std::min<std::size_t>(static_cast<std::size_t>(std::floor(uy)), ny2 - 2);
        const double tx = ux - static_cast<double>(ix0);
        const double ty = uy - static_cast<double>(iy0);
        const double v00 = w2d[iy0 * nx2 + ix0];
        const double v10 = w2d[iy0 * nx2 + ix0 + 1];
        const double v01 = w2d[(iy0 + 1) * nx2 + ix0];
        const double v11 = w2d[(iy0 + 1) * nx2 + ix0 + 1];
        if (!(std::isfinite(v00) && std::isfinite(v10) && std::isfinite(v01) && std::isfinite(v11))) {
            return {0.0, 0.0};
        }
        const double gx = ((v10 - v00) * (1.0 - ty) + (v11 - v01) * ty) / std::max(dx2, 1e-12);
        const double gy = ((v01 - v00) * (1.0 - tx) + (v11 - v10) * tx) / std::max(dy2, 1e-12);
        const double gm = std::hypot(gx, gy);
        if (!(gm > 1e-12 && std::isfinite(gm))) return {0.0, 0.0};
        return {gx / gm, gy / gm};
    };

    // Bucket intersecting quads by level index once in a single O(ny2 * nx2) pass.
    std::vector<std::vector<std::pair<std::uint32_t, std::uint32_t>>> level_quads(nw);
    const double inv_wstep = 1.0 / w_step;
    for (std::size_t iy = 0; iy + 1 < ny2; ++iy) {
        const std::size_t r0 = iy * nx2;
        const std::size_t r1 = r0 + nx2;
        for (std::size_t ix = 0; ix + 1 < nx2; ++ix) {
            const double v00 = w2d[r0 + ix];
            const double v10 = w2d[r0 + ix + 1];
            const double v11 = w2d[r1 + ix + 1];
            const double v01 = w2d[r1 + ix];
            if (!(std::isfinite(v00) && std::isfinite(v10) && std::isfinite(v11) && std::isfinite(v01))) continue;
            const double vmin = std::min({v00, v10, v11, v01});
            const double vmax = std::max({v00, v10, v11, v01});
            const double f_lo = (vmin - w_origin) * inv_wstep;
            const double f_hi = (vmax - w_origin) * inv_wstep;
            const double pad_lo = 1e-9 * std::max(1.0, std::abs(f_lo));
            const double pad_hi = 1e-9 * std::max(1.0, std::abs(f_hi));
            if (f_hi + pad_hi < 0.0 || f_lo - pad_lo > static_cast<double>(nw - 1)) continue;
            const std::size_t iw_lo = static_cast<std::size_t>(std::max(0.0, std::ceil(f_lo - pad_lo)));
            const std::size_t iw_hi = std::min<std::size_t>(
                nw - 1, static_cast<std::size_t>(std::max(0.0, std::floor(f_hi + pad_hi))));
            for (std::size_t iw = iw_lo; iw <= iw_hi; ++iw) {
                level_quads[iw].push_back({static_cast<std::uint32_t>(iy), static_cast<std::uint32_t>(ix)});
            }
        }
    }

    const Vec ax_z = umbilicus_at(umbilicus, z_k);
    std::unordered_map<std::uint64_t, std::uint32_t> eid_to_vid;
    std::vector<std::array<double, 2>> verts;
    std::vector<std::array<std::uint32_t, 2>> nbrs;
    std::vector<std::uint8_t> vis;
    std::vector<std::uint32_t> chain;
    std::vector<double> cum;
    std::vector<std::uint32_t> sample_nids;

    auto get_vid = [&](std::uint64_t orient, std::size_t iy, std::size_t ix, double w_lvl) -> std::uint32_t {
        const std::uint64_t eid = pack_edge(orient, iy, ix);
        const auto [it, ins] = eid_to_vid.emplace(eid, static_cast<std::uint32_t>(verts.size()));
        if (ins) {
            verts.push_back(edge_xy(orient, iy, ix, w_lvl));
            nbrs.push_back({kAbsent32, kAbsent32});
        }
        return it->second;
    };
    auto add_seg = [&](std::uint32_t a, std::uint32_t b) {
        if (a == b) return;
        for (int s = 0; s < 2; ++s) {
            if (nbrs[a][s] == b) break;
            if (nbrs[a][s] == kAbsent32) {
                nbrs[a][s] = b;
                break;
            }
        }
        for (int s = 0; s < 2; ++s) {
            if (nbrs[b][s] == a) break;
            if (nbrs[b][s] == kAbsent32) {
                nbrs[b][s] = a;
                break;
            }
        }
    };

    for (std::size_t iw = 0; iw < nw; ++iw) {
        const double w_lvl = w_origin + static_cast<double>(iw) * w_step;
        eid_to_vid.clear();
        verts.clear();
        nbrs.clear();
        for (const auto& [iy_u, ix_u] : level_quads[iw]) {
            const std::size_t iy = iy_u;
            const std::size_t ix = ix_u;
            const double v00 = w2d[iy * nx2 + ix];
            const double v10 = w2d[iy * nx2 + ix + 1];
            const double v11 = w2d[(iy + 1) * nx2 + ix + 1];
            const double v01 = w2d[(iy + 1) * nx2 + ix];
            const int mask = (v00 >= w_lvl ? 1 : 0) | (v10 >= w_lvl ? 2 : 0) |
                             (v11 >= w_lvl ? 4 : 0) | (v01 >= w_lvl ? 8 : 0);
            if (mask == 0 || mask == 15) continue;
            auto e0 = [&]() { return get_vid(0, iy, ix, w_lvl); };
            auto e1 = [&]() { return get_vid(1, iy, ix + 1, w_lvl); };
            auto e2 = [&]() { return get_vid(0, iy + 1, ix, w_lvl); };
            auto e3 = [&]() { return get_vid(1, iy, ix, w_lvl); };
            switch (mask) {
                case 1: case 14: add_seg(e3(), e0()); break;
                case 2: case 13: add_seg(e0(), e1()); break;
                case 3: case 12: add_seg(e3(), e1()); break;
                case 4: case 11: add_seg(e1(), e2()); break;
                case 6: case 9:  add_seg(e0(), e2()); break;
                case 7: case 8:  add_seg(e3(), e2()); break;
                case 5: {
                    // Exact bilinear asymptotic decider: join positive corners 0 & 2 iff saddle > w_lvl.
                    const double asym = (v00 - w_lvl) * (v11 - w_lvl) - (v10 - w_lvl) * (v01 - w_lvl);
                    if (asym >= 0.0) {
                        add_seg(e3(), e2());
                        add_seg(e0(), e1());
                    } else {
                        add_seg(e3(), e0());
                        add_seg(e1(), e2());
                    }
                    break;
                }
                case 10: {
                    // Exact bilinear asymptotic decider: join positive corners 1 & 3 iff saddle > w_lvl.
                    const double asym = (v10 - w_lvl) * (v01 - w_lvl) - (v00 - w_lvl) * (v11 - w_lvl);
                    if (asym >= 0.0) {
                        add_seg(e3(), e0());
                        add_seg(e1(), e2());
                    } else {
                        add_seg(e3(), e2());
                        add_seg(e0(), e1());
                    }
                    break;
                }
                default: break;
            }
        }

        vis.assign(verts.size(), 0);
        auto resample_chain = [&](bool closed) {
            if (chain.size() < 2) return;
            cum.clear();
            cum.reserve(chain.size() + (closed ? 1 : 0));
            cum.push_back(0.0);
            for (std::size_t k = 1; k < chain.size(); ++k) {
                const auto& a = verts[chain[k - 1]];
                const auto& b = verts[chain[k]];
                cum.push_back(cum.back() + std::hypot(b[0] - a[0], b[1] - a[1]));
            }
            if (closed) {
                const auto& a = verts[chain.back()];
                const auto& b = verts[chain.front()];
                cum.push_back(cum.back() + std::hypot(b[0] - a[0], b[1] - a[1]));
            }
            const double L_tot = cum.back();
            if (!(L_tot >= 0.25 * ds_um)) return;

            const std::size_t n_pts = closed
                ? std::max<std::size_t>(3, static_cast<std::size_t>(std::round(L_tot / ds_um)))
                : std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(L_tot / ds_um)));
            const double dl = L_tot / static_cast<double>(n_pts);
            const std::size_t seg_count = closed ? chain.size() : (chain.size() - 1);

            sample_nids.clear();
            sample_nids.reserve(n_pts);
            bool any_skipped = false;
            std::size_t ptr = 0;
            for (std::size_t j = 0; j < n_pts; ++j) {
                const double s = (static_cast<double>(j) + 0.5) * dl;
                while (ptr + 1 < seg_count && cum[ptr + 1] < s) ++ptr;
                const double s0 = cum[ptr];
                const double s1 = cum[ptr + 1];
                const double den = s1 - s0;
                const double t = (den > 1e-12) ? std::clamp((s - s0) / den, 0.0, 1.0) : 0.0;
                const auto& a = verts[chain[ptr]];
                const auto& b = verts[chain[(ptr + 1) % chain.size()]];
                const double px = a[0] + t * (b[0] - a[0]);
                const double py = a[1] + t * (b[1] - a[1]);
                if (std::hypot(px - ax_z[0], py - ax_z[1]) < r_min_axis) {
                    sample_nids.push_back(kAbsent32);
                    any_skipped = true;
                    continue;
                }
                require(res.pts.size() < std::numeric_limits<std::uint32_t>::max(),
                        "scroll contour node count exceeds uint32 limit");
                const std::uint32_t nid = static_cast<std::uint32_t>(res.pts.size());
                res.pts.push_back({px, py, z_k});
                res.pts_gxy.push_back(sample_grad_2d(px, py));
                sample_nids.push_back(nid);
            }
            for (std::size_t j = 0; j + 1 < n_pts; ++j) {
                if (sample_nids[j] != kAbsent32 && sample_nids[j + 1] != kAbsent32) {
                    res.tan_edges.push_back({sample_nids[j], sample_nids[j + 1]});
                }
            }
            if (!(closed && n_pts <= 4)) {
                for (std::size_t j = 0; j + 2 < n_pts; ++j) {
                    if (sample_nids[j] != kAbsent32 && sample_nids[j + 2] != kAbsent32) {
                        res.tan_bridges.push_back({sample_nids[j], sample_nids[j + 2]});
                    }
                }
            }
            if (closed && !any_skipped && n_pts >= 3) {
                res.tan_edges.push_back({sample_nids[n_pts - 1], sample_nids[0]});
                if (n_pts >= 5) {
                    res.tan_bridges.push_back({sample_nids[n_pts - 2], sample_nids[0]});
                    res.tan_bridges.push_back({sample_nids[n_pts - 1], sample_nids[1]});
                }
            }
        };

        auto trace_from = [&](std::uint32_t start, bool expect_closed) {
            chain.clear();
            std::uint32_t prev = kAbsent32;
            std::uint32_t cur = start;
            bool closed = false;
            while (cur != kAbsent32 && !vis[cur]) {
                vis[cur] = 1;
                chain.push_back(cur);
                std::uint32_t next = kAbsent32;
                for (int s = 0; s < 2; ++s) {
                    const std::uint32_t nb = nbrs[cur][s];
                    if (nb == kAbsent32 || nb == prev) continue;
                    if (!vis[nb]) {
                        next = nb;
                        break;
                    }
                    if (expect_closed && nb == start && chain.size() >= 3) closed = true;
                }
                prev = cur;
                cur = next;
            }
            resample_chain(closed);
        };

        // Pass 1: open chains starting at degree-1 endpoints.
        for (std::uint32_t v = 0; v < verts.size(); ++v) {
            if (!vis[v] && nbrs[v][0] != kAbsent32 && nbrs[v][1] == kAbsent32) {
                trace_from(v, false);
            }
        }
        // Pass 2: closed loops (and any remaining unvisited nodes).
        for (std::uint32_t v = 0; v < verts.size(); ++v) {
            if (!vis[v] && nbrs[v][0] != kAbsent32) {
                trace_from(v, true);
            }
        }
        res.level_offsets[iw + 1] = static_cast<std::uint32_t>(res.pts.size());
    }
    return res;
}

double sample_lattice_dp(const PhaseCalibrationLattice& lattice, const Vec& p) noexcept {
    const std::size_t gz = lattice.delta_phi.shape[0];
    const std::size_t gy = lattice.delta_phi.shape[1];
    const std::size_t gx = lattice.delta_phi.shape[2];
    auto axis_coord = [](double v, double orig, double sp, std::size_t g, std::size_t& i0, double& w1) noexcept {
        const double u = std::clamp((v - orig) / std::max(sp, 1e-12), 0.0, static_cast<double>(g - 1));
        i0 = std::min<std::size_t>(static_cast<std::size_t>(std::floor(u)), g - 2);
        w1 = u - static_cast<double>(i0);
    };
    std::size_t ix0 = 0, iy0 = 0, iz0 = 0;
    double wx1 = 0.0, wy1 = 0.0, wz1 = 0.0;
    axis_coord(p[0], lattice.geometry.origin[0], lattice.geometry.spacing[0], gx, ix0, wx1);
    axis_coord(p[1], lattice.geometry.origin[1], lattice.geometry.spacing[1], gy, iy0, wy1);
    axis_coord(p[2], lattice.geometry.origin[2], lattice.geometry.spacing[2], gz, iz0, wz1);
    const double wx0 = 1.0 - wx1, wy0 = 1.0 - wy1, wz0 = 1.0 - wz1;
    const double* lp = lattice.delta_phi.data.data();
    const std::size_t plane = gy * gx;
    const double* r00 = lp + iz0 * plane + iy0 * gx;
    const double* r10 = r00 + gx;
    const double* r01 = r00 + plane;
    const double* r11 = r01 + gx;
    const double c00 = r00[ix0] * wx0 + r00[ix0 + 1] * wx1;
    const double c10 = r10[ix0] * wx0 + r10[ix0 + 1] * wx1;
    const double c01 = r01[ix0] * wx0 + r01[ix0 + 1] * wx1;
    const double c11 = r11[ix0] * wx0 + r11[ix0 + 1] * wx1;
    return (c00 * wy0 + c10 * wy1) * wz0 + (c01 * wy0 + c11 * wy1) * wz1;
}

bool is_safe_bundle_filename(const std::string& name) noexcept {
    if (name.empty() || name.find('\0') != std::string::npos) return false;
    const Path p(name);
    return !p.is_absolute() && !p.has_parent_path() && p.filename() == p &&
           name != "." && name != "..";
}

}  // namespace

PhaseCalibrationLattice calibrate_field_phase_3d(
    const Array* resident_field, const Path& field_path, ZarrCache* field_cache,
    const Geometry& field_geo, const Shape& full_field_shape,
    std::size_t z_lo, std::size_t z_hi, double sheet_step,
    const TurnOptions& turn, const SheetEvidence& evidence,
    const PhaseCalibrationOptions& opt,
    const Array* coarse_filter, const Geometry* coarse_geo,
    std::optional<std::pair<double, double>> level_band,
    const Array* resident_mask, const Path& mask_path, ZarrCache* mask_cache,
    bool require_mask) {
    validate_phase_cal_opts(opt);
    require_arg(std::isfinite(sheet_step) && sheet_step > 0.0, "sheet_step must be positive");
    validate_turn_opts(turn);
    validate_geometry(field_geo, "field");
    validate_geometry(evidence.ct_geometry, "ct");
    require_arg(resident_field != nullptr || !field_path.empty(),
                "phase_calibration requires a field volume");
    require_arg(evidence.ct != nullptr || !evidence.ct_path.empty(),
                "phase_calibration requires a CT volume");
    require_arg(full_field_shape.size() == 3 &&
                    full_field_shape[0] >= 2 && full_field_shape[1] >= 2 && full_field_shape[2] >= 2,
                "field dimensions must be >= 2 for phase_calibration");
    if (resident_field != nullptr) {
        require_arg(resident_field->shape.size() == 3 &&
                        resident_field->shape[0] == full_field_shape[0] &&
                        resident_field->shape[1] == full_field_shape[1] &&
                        resident_field->shape[2] == full_field_shape[2],
                    "resident field shape mismatch in phase_calibration");
    }
    require_arg(z_hi >= z_lo + 2 && z_hi <= full_field_shape[0], "invalid z_range for phase_calibration");

    const bool is_scroll = (opt.lattice_type == "scroll");
    const double eff_rad_scale = opt.radial_smoothness_scale.value_or(is_scroll ? 0.25 : 1.0);
    const double eff_max_edge_dphi = opt.max_edge_dphi_turns.value_or(is_scroll ? 0.30 : 0.50);

    const double z_orig = field_geo.origin[2] + static_cast<double>(z_lo) * field_geo.spacing[2];
    const double span_z = static_cast<double>(z_hi - z_lo - 1) * field_geo.spacing[2];
    const Geometry& ct_geo = evidence.ct_geometry;
    const double min_ct_sp = std::min({ct_geo.spacing[0], ct_geo.spacing[1], ct_geo.spacing[2]});
    const double min_f_sp = std::min({field_geo.spacing[0], field_geo.spacing[1], field_geo.spacing[2]});
    const double probe_pad_um =
        1.6 * opt.max_pitch_um +
        static_cast<double>(opt.hv_patch_radius + 2) * min_ct_sp + 2.0 * min_f_sp;
    const double r_min_axis = 1.5 * opt.min_pitch_um;

    const bool has_fixed_band = opt.level_band.has_value();
    const bool has_band_filter = has_fixed_band || (level_band.has_value() && opt.band_turns > 0.0);
    const double lb_lo = has_fixed_band
                             ? opt.level_band->first
                             : (has_band_filter ? (std::min(level_band->first, level_band->second) - opt.band_turns) : 0.0);
    const double lb_hi = has_fixed_band
                             ? opt.level_band->second
                             : (has_band_filter ? (std::max(level_band->first, level_band->second) + opt.band_turns) : 0.0);

    auto prefetch_for_positions = [&](ZarrCache* zc, const Geometry& zgeo,
                                      const std::vector<Vec>& positions, double pad_um) {
        if (!zc || positions.empty()) return;
        const auto& vsh = zc->shape();
        const auto& vch = zc->chunks();
        if (vsh.size() != 3 || vch.size() != 3) return;
        const std::size_t ny_c = (vsh[1] + vch[1] - 1) / vch[1];
        const std::size_t nx_c = (vsh[2] + vch[2] - 1) / vch[2];
        std::vector<Shape> coords;
        std::unordered_set<std::uint64_t> seen;
        for (const auto& pos : positions) {
            std::size_t c0[3]{}, c1[3]{};
            bool oob = false;
            for (std::size_t d = 0; d < 3; ++d) {
                const std::size_t axis = 2 - d;
                const std::ptrdiff_t i0 = static_cast<std::ptrdiff_t>(
                    std::floor((pos[axis] - pad_um - zgeo.origin[axis]) / zgeo.spacing[axis]));
                const std::ptrdiff_t i1 = static_cast<std::ptrdiff_t>(
                    std::ceil((pos[axis] + pad_um - zgeo.origin[axis]) / zgeo.spacing[axis]));
                if (i1 < 0 || i0 >= static_cast<std::ptrdiff_t>(vsh[d])) {
                    oob = true;
                    break;
                }
                const std::size_t v0 = static_cast<std::size_t>(std::max<std::ptrdiff_t>(0, i0));
                const std::size_t v1 = static_cast<std::size_t>(
                    std::min<std::ptrdiff_t>(static_cast<std::ptrdiff_t>(vsh[d] - 1), i1));
                c0[d] = v0 / vch[d];
                c1[d] = v1 / vch[d];
            }
            if (oob) continue;
            for (std::size_t cz = c0[0]; cz <= c1[0]; ++cz) {
                for (std::size_t cy = c0[1]; cy <= c1[1]; ++cy) {
                    for (std::size_t cx = c0[2]; cx <= c1[2]; ++cx) {
                        const std::uint64_t key =
                            (static_cast<std::uint64_t>(cz) * ny_c + cy) * nx_c + cx;
                        if (seen.insert(key).second) coords.push_back(Shape{cz, cy, cx});
                    }
                }
            }
        }
        std::sort(coords.begin(), coords.end());
        zc->ensure_chunks(coords);
    };

    auto ct_morton = [&](const Vec& p) noexcept -> std::uint64_t {
        const double gx_c = std::clamp((p[0] - ct_geo.origin[0]) / ct_geo.spacing[0], 0.0, 1e12);
        const double gy_c = std::clamp((p[1] - ct_geo.origin[1]) / ct_geo.spacing[1], 0.0, 1e12);
        const double gz_c = std::clamp((p[2] - ct_geo.origin[2]) / ct_geo.spacing[2], 0.0, 1e12);
        const std::uint64_t cx = (static_cast<std::uint64_t>(gx_c) >> 7) & 0xFFFFFu;
        const std::uint64_t cy = (static_cast<std::uint64_t>(gy_c) >> 7) & 0xFFFFFu;
        const std::uint64_t cz = (static_cast<std::uint64_t>(gz_c) >> 7) & 0xFFFFFu;
        return (cz << 40) | (cy << 20) | cx;
    };

    struct CandNode {
        std::size_t nid;
        std::size_t iz, iy, ix;
        Vec pos;
        std::uint64_t morton;
    };
    struct ProbeResult {
        bool valid_ct = false;
        double phi_ct = 0.0;
        double amp_ct = 0.0;
        double r2_ct = 0.0;
        bool open_anchor_ct = false;
        double anchor_phi_ct = 0.0;
        bool hv_tried = false;
        bool valid_hv = false;
        double a_hv = 0.0;
        double b_hv = 0.0;
        double phi_hv = 0.0;
        double amp_hv = 0.0;
        double r2_hv = 0.0;
        double c_r = 0.0;
        double loc_pitch = 0.0;
        Vec g_hat{0.0, 0.0, 0.0};
    };

    BrickSampler field_sampler(resident_field, field_path, field_geo, field_cache);
    const bool use_mask_sampler = require_mask && (resident_mask != nullptr || !mask_path.empty());
    const bool run_ct = (opt.mode == "ct" || opt.mode == "validate" || opt.mode == "fuse");
    const bool run_hv = (opt.mode == "validate" || opt.mode == "fuse" || opt.mode == "hv");
    const bool need_center_ct = run_ct || opt.open_sheet_anchors;
    const std::size_t hv_r = opt.hv_patch_radius;
    const std::size_t hv_side = 2 * hv_r + 1;
    std::array<double, 17 * 17> hv_gauss{};
    if (run_hv) {
        const double sig_g = 0.5 * static_cast<double>(hv_r);
        const double inv_2sg2 = 0.5 / (sig_g * sig_g);
        for (std::size_t jv = 1; jv + 1 < hv_side; ++jv) {
            const double dv = static_cast<double>(jv) - static_cast<double>(hv_r);
            for (std::size_t ju = 1; ju + 1 < hv_side; ++ju) {
                const double du = static_cast<double>(ju) - static_cast<double>(hv_r);
                hv_gauss[jv * hv_side + ju] = std::exp(-(du * du + dv * dv) * inv_2sg2);
            }
        }
    }

    PhaseCalibrationLattice out;
    out.lattice_type = opt.lattice_type;
    out.mode = opt.mode;

    auto run_probes_and_weights = [&](const std::vector<CandNode>& cands, std::size_t N,
                                      std::vector<ProbeResult>& probes,
                                      std::vector<double>& w_drv, std::vector<double>& phi_drv,
                                      std::vector<double>& drv_r2s,
                                      std::vector<std::uint8_t>& is_open_anchor) {
        probes.assign(N, ProbeResult{});
        if (!cands.empty()) {
            std::vector<Vec> pos;
            pos.reserve(cands.size());
            for (const auto& cn : cands) pos.push_back(cn.pos);
            if (!resident_field) prefetch_for_positions(field_cache, field_geo, pos, probe_pad_um);
            if (use_mask_sampler && !resident_mask) prefetch_for_positions(mask_cache, field_geo, pos, probe_pad_um);
            if (!evidence.ct) prefetch_for_positions(evidence.ct_cache, ct_geo, pos, probe_pad_um);
        }

        BrickSampler ct_sampler(evidence.ct, evidence.ct_path, ct_geo, evidence.ct_cache);
        BrickSampler mask_sampler(use_mask_sampler ? resident_mask : nullptr,
                                  use_mask_sampler ? mask_path : Path{},
                                  field_geo,
                                  use_mask_sampler ? mask_cache : nullptr);

        std::atomic<std::size_t> att_count{0};
        std::atomic<std::size_t> hv_att_count{0};
        constexpr std::size_t kM = 32;  // 16 samples/turn over 2 exact full cycles
        detail::parallel_chunks(cands.size(), 64, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
            BrickSampler::ReaderState f_st, c_st, m_st;
            std::vector<double> ray_s, ray_L, ray_ct;
            ray_s.reserve(192);
            ray_L.reserve(192);
            ray_ct.reserve(192);

            for (std::size_t ci = beg; ci < end; ++ci) {
                const auto& cn = cands[ci];
                const Vec& p0 = cn.pos;
                double w0 = 0.0;
                if (!field_sampler.sample(p0, f_st, w0) || !std::isfinite(w0)) continue;
                if (use_mask_sampler) {
                    double mv = 0.0;
                    if (!mask_sampler.sample(p0, m_st, mv) || !(mv >= 0.5)) continue;
                }
                auto fd_axis = [&](int axis, double& out_d) -> bool {
                    const double h_ax = 0.5 * field_geo.spacing[axis];
                    Vec pp = p0, pm = p0;
                    pp[axis] += h_ax;
                    pm[axis] -= h_ax;
                    double wp = 0.0, wm = 0.0;
                    const bool ok_p = field_sampler.sample(pp, f_st, wp) && std::isfinite(wp);
                    const bool ok_m = field_sampler.sample(pm, f_st, wm) && std::isfinite(wm);
                    if (ok_p && ok_m) {
                        out_d = (wp - wm) / (2.0 * h_ax);
                        return true;
                    }
                    if (ok_p) {
                        out_d = (wp - w0) / h_ax;
                        return true;
                    }
                    if (ok_m) {
                        out_d = (w0 - wm) / h_ax;
                        return true;
                    }
                    return false;
                };
                Vec gw{0.0, 0.0, 0.0};
                if (!fd_axis(0, gw[0]) || !fd_axis(1, gw[1]) || !fd_axis(2, gw[2])) continue;
                const double g_mag = std::hypot(gw[0], std::hypot(gw[1], gw[2]));
                if (!(g_mag > 1e-12 && std::isfinite(g_mag))) continue;
                const double loc_pitch = sheet_step / g_mag;
                if (!(std::isfinite(loc_pitch) && loc_pitch >= opt.min_pitch_um && loc_pitch <= opt.max_pitch_um)) {
                    continue;
                }
                const Vec ax0 = umbilicus_at(turn.umbilicus, p0[2]);
                const double rx = p0[0] - ax0[0];
                const double ry = p0[1] - ax0[1];
                const double r_xy = std::hypot(rx, ry);
                if (r_xy < 2.0 * loc_pitch) continue;
                const Vec g_hat{gw[0] / g_mag, gw[1] / g_mag, gw[2] / g_mag};

                // Tangent basis (t_H, t_V) perpendicular to g_hat aligned with umbilicus axis.
                const Vec az = umbilicus_tangent(turn.umbilicus, p0[2]);
                Vec v_proj = sub(az, scale(g_hat, dot(az, g_hat)));
                const double v_len = std::hypot(v_proj[0], std::hypot(v_proj[1], v_proj[2]));
                const bool has_hv_frame = (v_len > 0.2);
                Vec tV{0.0, 0.0, 1.0}, tH{1.0, 0.0, 0.0};
                if (has_hv_frame) {
                    tV = {v_proj[0] / v_len, v_proj[1] / v_len, v_proj[2] / v_len};
                    tH = normalize_or(cross(tV, g_hat), {1.0, 0.0, 0.0});
                } else {
                    const Vec alt = (std::abs(g_hat[0]) < 0.9) ? Vec{1.0, 0.0, 0.0} : Vec{0.0, 1.0, 0.0};
                    tV = normalize_or(sub(alt, scale(g_hat, dot(alt, g_hat))), {0.0, 1.0, 0.0});
                    tH = normalize_or(cross(tV, g_hat), {1.0, 0.0, 0.0});
                }

                att_count.fetch_add(1, std::memory_order_relaxed);
                ProbeResult pr;
                pr.c_r = (g_hat[0] * rx + g_hat[1] * ry) / r_xy;
                pr.loc_pitch = loc_pitch;
                pr.g_hat = g_hat;

                const double ds = std::min(0.5 * min_ct_sp, loc_pitch / 24.0);
                const double half_span = 1.55 * loc_pitch;
                const int half_n = std::clamp(static_cast<int>(std::ceil(half_span / std::max(ds, 1e-6))), 24, 88);
                const double step_s = half_span / static_cast<double>(half_n);

                auto trace_ray = [&](const Vec& orig, bool sample_ct,
                                     double* out_Lm, double* out_dLm, double* out_s_m, double* out_ct_m) -> bool {
                    ray_s.clear();
                    ray_L.clear();
                    ray_ct.clear();
                    if (use_mask_sampler) {
                        double mv0 = 0.0;
                        if (!mask_sampler.sample(orig, m_st, mv0) || !(mv0 >= 0.5)) return false;
                    }
                    const double a0 = turn_angle_raw(orig, turn.umbilicus) / kTau;
                    double w_c = 0.0;
                    if (!field_sampler.sample(orig, f_st, w_c) || !std::isfinite(w_c)) return false;
                    const double L_center = w_c / sheet_step - static_cast<double>(turn.h) * a0;
                    if (!std::isfinite(L_center)) return false;

                    const int tot = 2 * half_n + 1;
                    ray_s.resize(static_cast<std::size_t>(tot));
                    ray_L.resize(static_cast<std::size_t>(tot));
                    if (sample_ct) ray_ct.resize(static_cast<std::size_t>(tot));
                    int lo_idx = half_n;
                    int hi_idx = half_n;
                    ray_s[static_cast<std::size_t>(half_n)] = 0.0;
                    ray_L[static_cast<std::size_t>(half_n)] = L_center;
                    if (sample_ct) {
                        double cv = 0.0;
                        if (!ct_sampler.sample(orig, c_st, cv) || !std::isfinite(cv)) return false;
                        ray_ct[static_cast<std::size_t>(half_n)] = cv;
                    }
                    double prev_a = a0;
                    for (int k = 1; k <= half_n; ++k) {
                        const double s = static_cast<double>(k) * step_s;
                        const Vec q = add(orig, scale(g_hat, s));
                        double wv = 0.0, cv = 0.0, mv = 1.0;
                        if (!field_sampler.sample(q, f_st, wv) || !std::isfinite(wv)) break;
                        if (use_mask_sampler && (!mask_sampler.sample(q, m_st, mv) || !(mv >= 0.5))) break;
                        if (sample_ct && (!ct_sampler.sample(q, c_st, cv) || !std::isfinite(cv))) break;
                        const double a_raw = turn_angle_raw(q, turn.umbilicus) / kTau;
                        const double a_unw = prev_a + std::remainder(a_raw - prev_a, 1.0);
                        const double Lq = wv / sheet_step - static_cast<double>(turn.h) * a_unw;
                        if (!(std::isfinite(Lq) && Lq > ray_L[static_cast<std::size_t>(hi_idx)] + 1e-9)) break;
                        prev_a = a_unw;
                        hi_idx = half_n + k;
                        ray_s[static_cast<std::size_t>(hi_idx)] = s;
                        ray_L[static_cast<std::size_t>(hi_idx)] = Lq;
                        if (sample_ct) ray_ct[static_cast<std::size_t>(hi_idx)] = cv;
                    }
                    prev_a = a0;
                    for (int k = 1; k <= half_n; ++k) {
                        const double s = -static_cast<double>(k) * step_s;
                        const Vec q = add(orig, scale(g_hat, s));
                        double wv = 0.0, cv = 0.0, mv = 1.0;
                        if (!field_sampler.sample(q, f_st, wv) || !std::isfinite(wv)) break;
                        if (use_mask_sampler && (!mask_sampler.sample(q, m_st, mv) || !(mv >= 0.5))) break;
                        if (sample_ct && (!ct_sampler.sample(q, c_st, cv) || !std::isfinite(cv))) break;
                        const double a_raw = turn_angle_raw(q, turn.umbilicus) / kTau;
                        const double a_unw = prev_a + std::remainder(a_raw - prev_a, 1.0);
                        const double Lq = wv / sheet_step - static_cast<double>(turn.h) * a_unw;
                        if (!(std::isfinite(Lq) && Lq < ray_L[static_cast<std::size_t>(lo_idx)] - 1e-9)) break;
                        prev_a = a_unw;
                        lo_idx = half_n - k;
                        ray_s[static_cast<std::size_t>(lo_idx)] = s;
                        ray_L[static_cast<std::size_t>(lo_idx)] = Lq;
                        if (sample_ct) ray_ct[static_cast<std::size_t>(lo_idx)] = cv;
                    }
                    const double L_lo = ray_L[static_cast<std::size_t>(lo_idx)];
                    const double L_hi = ray_L[static_cast<std::size_t>(hi_idx)];
                    if (L_lo > L_center - 1.0 || L_hi < L_center + 1.0) return false;

                    int ptr = lo_idx;
                    for (std::size_t m = 0; m < kM; ++m) {
                        const double dLm = -1.0 + 2.0 * (static_cast<double>(m) + 0.5) / static_cast<double>(kM);
                        const double Lm = L_center + dLm;
                        while (ptr + 1 < hi_idx && ray_L[static_cast<std::size_t>(ptr + 1)] < Lm) ++ptr;
                        const double l0 = ray_L[static_cast<std::size_t>(ptr)];
                        const double l1 = ray_L[static_cast<std::size_t>(ptr + 1)];
                        const double denom = l1 - l0;
                        if (!(denom > 1e-12)) return false;
                        const double t = std::clamp((Lm - l0) / denom, 0.0, 1.0);
                        out_Lm[m] = Lm;
                        out_dLm[m] = dLm;
                        if (out_s_m) {
                            out_s_m[m] = ray_s[static_cast<std::size_t>(ptr)] +
                                         t * (ray_s[static_cast<std::size_t>(ptr + 1)] -
                                              ray_s[static_cast<std::size_t>(ptr)]);
                        }
                        if (sample_ct && out_ct_m) {
                            out_ct_m[m] = ray_ct[static_cast<std::size_t>(ptr)] +
                                          t * (ray_ct[static_cast<std::size_t>(ptr + 1)] -
                                               ray_ct[static_cast<std::size_t>(ptr)]);
                        }
                    }
                    return true;
                };

                // Center ray (shared for CT ray 0, open-sheet anchor check, and H/V depth mapping s(L_m)).
                double c_Lm[kM]{}, c_dLm[kM]{}, c_sm[kM]{}, c_ctm[kM]{};
                const bool center_ok = trace_ray(p0, need_center_ct, c_Lm, c_dLm, c_sm, need_center_ct ? c_ctm : nullptr);

                // 3a. CT 1st-harmonic estimation + trace tangent bundle for reinforced open-sheet anchors.
                double tan_Lm[4][kM]{}, tan_dLm[4][kM]{}, tan_ctm[4][kM]{};
                bool tan_ok[4]{};
                if (need_center_ct && center_ok && opt.tangent_rays) {
                    const double t_off = std::min(2.5 * min_ct_sp, 0.25 * loc_pitch);
                    const Vec offsets_t[4] = {
                        add(p0, scale(tH, t_off)),
                        sub(p0, scale(tH, t_off)),
                        add(p0, scale(tV, t_off)),
                        sub(p0, scale(tV, t_off)),
                    };
                    for (int ri = 0; ri < 4; ++ri) {
                        if (trace_ray(offsets_t[ri], true, tan_Lm[ri], tan_dLm[ri], nullptr, tan_ctm[ri])) {
                            tan_ok[ri] = true;
                        }
                    }
                }
                if (run_ct && center_ok) {
                    double sum_a = 0.0, sum_b = 0.0, sum_w = 0.0, sum_w_amp = 0.0, sum_r2 = 0.0;
                    int n_ok = 0;
                    auto accum_ct_ray = [&](const double* Lm, const double* dLm, const double* ctm) {
                        double a = 0.0, b = 0.0, r2 = 0.0;
                        if (fit_harmonic_wls4(Lm, dLm, ctm, kM, a, b, r2, true)) {
                            const double amp = std::hypot(a, b);
                            sum_a += r2 * a;
                            sum_b += r2 * b;
                            sum_w += r2;
                            sum_w_amp += r2 * amp;
                            sum_r2 += r2;
                            ++n_ok;
                        }
                    };
                    accum_ct_ray(c_Lm, c_dLm, c_ctm);
                    for (int ri = 0; ri < 4; ++ri) {
                        if (tan_ok[ri]) accum_ct_ray(tan_Lm[ri], tan_dLm[ri], tan_ctm[ri]);
                    }
                    if (n_ok > 0 && sum_w > 1e-12 && sum_w_amp > 1e-12) {
                        const double a_bar = sum_a / sum_w;
                        const double b_bar = sum_b / sum_w;
                        const double amp_bar = std::hypot(a_bar, b_bar);
                        const double mean_r2 = sum_r2 / static_cast<double>(n_ok);
                        const double vec_coh = std::clamp(std::hypot(sum_a, sum_b) / sum_w_amp, 0.0, 1.0);
                        const double r2_eff = mean_r2 * vec_coh * vec_coh;
                        if (r2_eff >= opt.min_coherence && amp_bar > 1e-6 && std::isfinite(amp_bar)) {
                            pr.valid_ct = true;
                            pr.phi_ct = std::atan2(b_bar, a_bar) / kTau;
                            pr.amp_ct = amp_bar;
                            pr.r2_ct = r2_eff;
                        }
                    }
                }

                // 3a'. Reinforced multi-ray open-sheet physical anchor check.
                if (opt.open_sheet_anchors && center_ok && std::abs(pr.c_r) >= opt.hv_min_radial_cos) {
                    double phi_a = 0.0, r2_a = 0.0;
                    bool have_harm = false;
                    if (pr.valid_ct) {
                        phi_a = pr.phi_ct;
                        r2_a = pr.r2_ct;
                        have_harm = true;
                    } else {
                        double a_c = 0.0, b_c = 0.0;
                        if (fit_harmonic_wls4(c_Lm, c_dLm, c_ctm, kM, a_c, b_c, r2_a, true)) {
                            phi_a = std::atan2(b_c, a_c) / kTau;
                            have_harm = true;
                        }
                    }
                    if (have_harm && r2_a >= opt.anchor_min_coherence &&
                        check_open_sheet_ray(c_Lm, c_ctm, kM, phi_a, opt)) {
                        int open_rays_ok = 1;
                        for (int ri = 0; ri < 4; ++ri) {
                            if (tan_ok[ri] && check_open_sheet_ray(tan_Lm[ri], tan_ctm[ri], kM, phi_a, opt)) {
                                ++open_rays_ok;
                            }
                        }
                        const int req_rays = opt.tangent_rays ? 3 : 1;
                        if (open_rays_ok >= req_rays) {
                            pr.open_anchor_ct = true;
                            pr.anchor_phi_ct = phi_a;
                        }
                    }
                }

                // 3b. Raw Scharr H/V fibre transition 1st harmonic (rotated by global topological
                //     radial_sign in Step 4 so reversed S-fold/hairpin limbs stay in-phase).
                if (run_hv && center_ok && has_hv_frame) {
                    pr.hv_tried = true;
                    hv_att_count.fetch_add(1, std::memory_order_relaxed);
                    double Eh_m[kM]{}, Ev_m[kM]{};
                    double patch[17 * 17]{};
                    bool all_slices_ok = true;
                    double mean_E = 0.0;
                    for (std::size_t m = 0; m < kM; ++m) {
                        const Vec pm = add(p0, scale(g_hat, c_sm[m]));
                        for (std::size_t jv = 0; jv < hv_side; ++jv) {
                            const double ov = (static_cast<double>(jv) - static_cast<double>(hv_r)) * min_ct_sp;
                            const Vec row_base = add(pm, scale(tV, ov));
                            for (std::size_t ju = 0; ju < hv_side; ++ju) {
                                const double ou = (static_cast<double>(ju) - static_cast<double>(hv_r)) * min_ct_sp;
                                const Vec qp = add(row_base, scale(tH, ou));
                                double cv = 0.0;
                                if (!ct_sampler.sample(qp, c_st, cv) || !std::isfinite(cv)) {
                                    all_slices_ok = false;
                                    break;
                                }
                                patch[jv * hv_side + ju] = cv;
                            }
                            if (!all_slices_ok) break;
                        }
                        if (!all_slices_ok) break;
                        double eh = 0.0, ev = 0.0;
                        for (std::size_t jv = 1; jv + 1 < hv_side; ++jv) {
                            const std::size_t rm = (jv - 1) * hv_side;
                            const std::size_t r0 = jv * hv_side;
                            const std::size_t rp = (jv + 1) * hv_side;
                            for (std::size_t ju = 1; ju + 1 < hv_side; ++ju) {
                                const double gu =
                                    (3.0 * (patch[rm + ju + 1] - patch[rm + ju - 1]) +
                                     10.0 * (patch[r0 + ju + 1] - patch[r0 + ju - 1]) +
                                     3.0 * (patch[rp + ju + 1] - patch[rp + ju - 1])) *
                                    (1.0 / 32.0);
                                const double gv =
                                    (3.0 * (patch[rp + ju - 1] - patch[rm + ju - 1]) +
                                     10.0 * (patch[rp + ju] - patch[rm + ju]) +
                                     3.0 * (patch[rp + ju + 1] - patch[rm + ju + 1])) *
                                    (1.0 / 32.0);
                                const double gw_p = hv_gauss[r0 + ju];
                                eh += gw_p * gv * gv;  // H fibres run along u -> gradient along v
                                ev += gw_p * gu * gu;  // V fibres run along v -> gradient along u
                            }
                        }
                        Eh_m[m] = eh;
                        Ev_m[m] = ev;
                        mean_E += (eh + ev);
                    }
                    mean_E /= static_cast<double>(kM);
                    if (all_slices_ok && mean_E > 1e-12 && std::isfinite(mean_E)) {
                        const double eps_E = 0.05 * mean_E;
                        double A_m[kM]{};
                        for (std::size_t m = 0; m < kM; ++m) {
                            A_m[m] = (Eh_m[m] - Ev_m[m]) / (Eh_m[m] + Ev_m[m] + eps_E);
                        }
                        double a_hv = 0.0, b_hv = 0.0, r2_hv = 0.0;
                        if (fit_harmonic_wls4(c_Lm, c_dLm, A_m, kM, a_hv, b_hv, r2_hv, true)) {
                            const double amp_hv = std::hypot(a_hv, b_hv);
                            if (r2_hv >= opt.hv_min_coherence && amp_hv >= 0.03 && std::isfinite(amp_hv)) {
                                pr.valid_hv = true;
                                pr.a_hv = a_hv;
                                pr.b_hv = b_hv;
                                pr.amp_hv = amp_hv;
                                pr.r2_hv = r2_hv;
                            }
                        }
                    }
                }
                probes[cn.nid] = pr;
            }
        });

        out.probes_attempted = att_count.load(std::memory_order_relaxed);
        out.hv_probes_attempted = hv_att_count.load(std::memory_order_relaxed);

        // 4. Determine global topological radial polarity for H/V quadrature, normalize weights,
        //    evaluate paired CT/HV validation, and finalize reinforced open-sheet anchors.
        bool hv_polarity_ok = false;
        if (run_hv) {
            double sum_cr = 0.0;
            std::size_t cnt_cr = 0;
            for (std::size_t i = 0; i < N; ++i) {
                if (probes[i].loc_pitch > 0.0) {
                    sum_cr += probes[i].c_r;
                    ++cnt_cr;
                }
            }
            const double mean_cr = (cnt_cr > 0) ? (sum_cr / static_cast<double>(cnt_cr)) : 0.0;
            hv_polarity_ok = (cnt_cr > 0 && std::abs(mean_cr) >= opt.hv_min_radial_cos);
            const double global_radial_sign = (mean_cr >= 0.0) ? 1.0 : -1.0;
            for (std::size_t i = 0; i < N; ++i) {
                if (!probes[i].valid_hv) continue;
                if (!hv_polarity_ok) {
                    probes[i].valid_hv = false;
                    continue;
                }
                const double a_mid = -global_radial_sign * probes[i].b_hv;
                const double b_mid = global_radial_sign * probes[i].a_hv;
                probes[i].phi_hv = std::atan2(b_mid, a_mid) / kTau;
            }
        }

        std::vector<double> ct_amps, hv_amps, ct_acc_amps, hv_r2s;
        for (std::size_t i = 0; i < N; ++i) {
            if (probes[i].valid_ct) ct_amps.push_back(probes[i].amp_ct);
            if (probes[i].valid_hv) hv_amps.push_back(probes[i].amp_hv);
        }
        const double ct_amp_med = ct_amps.empty() ? 0.0 : percentile(ct_amps, 0.5);
        const double hv_amp_med = hv_amps.empty() ? 0.0 : percentile(hv_amps, 0.5);

        std::vector<double> w_ct(N, 0.0), w_hv(N, 0.0);
        w_drv.assign(N, 0.0);
        phi_drv.assign(N, 0.0);
        drv_r2s.clear();
        double hv_ct_sq_sum = 0.0, hv_ct_sin_sum = 0.0, hv_ct_cos_sum = 0.0;
        std::size_t hv_ct_cons = 0;

        for (std::size_t i = 0; i < N; ++i) {
            const auto& pr = probes[i];
            if (pr.valid_ct && ct_amp_med > 1e-12 && pr.amp_ct >= 0.25 * ct_amp_med) {
                w_ct[i] = pr.r2_ct * std::min(2.0, pr.amp_ct / ct_amp_med);
                ct_acc_amps.push_back(pr.amp_ct);
                ++out.ct_probes_accepted;
            }
            if (pr.valid_hv && hv_amp_med > 1e-12 && pr.amp_hv >= 0.25 * hv_amp_med) {
                w_hv[i] = pr.r2_hv * std::min(2.0, pr.amp_hv / hv_amp_med);
                hv_r2s.push_back(pr.r2_hv);
                ++out.hv_probes_accepted;
            }
            const bool has_ct = (w_ct[i] > 0.0);
            const bool has_hv = (w_hv[i] > 0.0);
            if (has_ct && has_hv) {
                ++out.hv_ct_paired;
                const double diff = wrap_half_turn(pr.phi_hv - pr.phi_ct);
                hv_ct_sq_sum += diff * diff;
                hv_ct_sin_sum += std::sin(kTau * diff);
                hv_ct_cos_sum += std::cos(kTau * diff);
                if (std::abs(diff) <= 0.15) ++hv_ct_cons;
            } else if (!has_ct && has_hv &&
                       (opt.mode == "validate" || (opt.mode == "fuse" && opt.hv_weight > 0.0))) {
                ++out.hv_rescued_nodes;
            }

            if (opt.mode == "ct" || opt.mode == "validate") {
                if (has_ct) {
                    w_drv[i] = w_ct[i];
                    phi_drv[i] = pr.phi_ct;
                    drv_r2s.push_back(pr.r2_ct);
                }
            } else if (opt.mode == "hv") {
                if (has_hv) {
                    w_drv[i] = w_hv[i];
                    phi_drv[i] = pr.phi_hv;
                    drv_r2s.push_back(pr.r2_hv);
                }
            } else {  // "fuse"
                const double wh = opt.hv_weight * w_hv[i];
                if (has_ct && wh > 0.0) {
                    const double zx = w_ct[i] * std::cos(kTau * pr.phi_ct) + wh * std::cos(kTau * pr.phi_hv);
                    const double zy = w_ct[i] * std::sin(kTau * pr.phi_ct) + wh * std::sin(kTau * pr.phi_hv);
                    const double zm = std::hypot(zx, zy);
                    if (zm > 0.05 * (w_ct[i] + wh)) {
                        w_drv[i] = zm;
                        phi_drv[i] = std::atan2(zy, zx) / kTau;
                        drv_r2s.push_back((w_ct[i] * pr.r2_ct + wh * pr.r2_hv) / (w_ct[i] + wh));
                    }
                } else if (has_ct) {
                    w_drv[i] = w_ct[i];
                    phi_drv[i] = pr.phi_ct;
                    drv_r2s.push_back(pr.r2_ct);
                } else if (wh > 0.0) {
                    w_drv[i] = wh;
                    phi_drv[i] = pr.phi_hv;
                    drv_r2s.push_back(pr.r2_hv);
                }
            }
        }
        if (!ct_acc_amps.empty()) out.contrast_median = 2.0 * percentile(ct_acc_amps, 0.5);
        if (!hv_r2s.empty()) out.hv_coherence_r2_median = percentile(hv_r2s, 0.5);
        if (out.hv_ct_paired > 0) {
            out.hv_ct_agreement_rms = std::sqrt(hv_ct_sq_sum / static_cast<double>(out.hv_ct_paired));
            out.hv_ct_bias_turns = std::atan2(hv_ct_sin_sum, hv_ct_cos_sum) / kTau;
            out.hv_consistent_fraction =
                static_cast<double>(hv_ct_cons) / static_cast<double>(out.hv_ct_paired);
        }

        is_open_anchor.assign(N, 0);
        for (std::size_t i = 0; i < N; ++i) {
            const auto& pr = probes[i];
            if (opt.open_sheet_anchors && w_drv[i] > 0.0 && pr.open_anchor_ct) {
                const bool hv_ok = !run_hv ||
                                   (hv_polarity_ok && pr.valid_hv &&
                                    std::abs(wrap_half_turn(pr.phi_hv - pr.anchor_phi_ct)) <= 0.15);
                if (hv_ok) {
                    is_open_anchor[i] = 1;
                    ++out.anchors_detected;
                }
            }
        }
    };

    // =========================================================================
    // Scroll-adapted W_turns sheet-contour lattice path
    // =========================================================================
    if (is_scroll) {
        double eff_ds = opt.scroll_tangent_step_um;
        double eff_dz = opt.scroll_z_step_um;
        double eff_wstep = opt.scroll_step_turns;

        // Determine Z-slice source and XY grid.
        const bool use_coarse = (coarse_filter != nullptr && coarse_geo != nullptr && coarse_filter->shape.size() == 3);
        const bool use_res = (!use_coarse && resident_field != nullptr);
        std::size_t src_ny = 0, src_nx = 0;
        double src_x0 = 0.0, src_y0 = 0.0, src_dx = 1.0, src_dy = 1.0;
        if (use_coarse) {
            src_ny = coarse_filter->shape[1];
            src_nx = coarse_filter->shape[2];
            src_x0 = coarse_geo->origin[0];
            src_y0 = coarse_geo->origin[1];
            src_dx = coarse_geo->spacing[0];
            src_dy = coarse_geo->spacing[1];
        } else if (use_res) {
            src_ny = full_field_shape[1];
            src_nx = full_field_shape[2];
            src_x0 = field_geo.origin[0];
            src_y0 = field_geo.origin[1];
            src_dx = field_geo.spacing[0];
            src_dy = field_geo.spacing[1];
        } else {
            const double span_x_s = static_cast<double>(full_field_shape[2] - 1) * field_geo.spacing[0];
            const double span_y_s = static_cast<double>(full_field_shape[1] - 1) * field_geo.spacing[1];
            const double min_f_xy = std::max(std::min(field_geo.spacing[0], field_geo.spacing[1]), 1e-6);
            const std::size_t s_xy = std::clamp<std::size_t>(
                static_cast<std::size_t>(std::floor(std::min(0.4 * opt.min_pitch_um, 50.0) / min_f_xy)),
                1, 8);
            const double target_xy = min_f_xy * static_cast<double>(s_xy);
            src_nx = std::max<std::size_t>(2, static_cast<std::size_t>(std::ceil(span_x_s / std::max(target_xy, 1e-6))) + 1);
            src_ny = std::max<std::size_t>(2, static_cast<std::size_t>(std::ceil(span_y_s / std::max(target_xy, 1e-6))) + 1);
            src_x0 = field_geo.origin[0];
            src_y0 = field_geo.origin[1];
            src_dx = span_x_s / static_cast<double>(src_nx - 1);
            src_dy = span_y_s / static_cast<double>(src_ny - 1);
        }

        auto sample_slice_2d = [&](double z_k, std::vector<double>& w2d) {
            w2d.assign(src_ny * src_nx, std::numeric_limits<double>::quiet_NaN());
            if (use_coarse || use_res) {
                const Array& arr = use_coarse ? *coarse_filter : *resident_field;
                const Geometry& ageo = use_coarse ? *coarse_geo : field_geo;
                const double scale_inv = use_coarse ? 1.0 : (1.0 / sheet_step);
                const std::size_t az_min = use_coarse ? 0 : z_lo;
                const std::size_t az_max = use_coarse ? (arr.shape[0] - 1) : (z_hi - 1);
                const double uz = std::clamp((z_k - ageo.origin[2]) / std::max(ageo.spacing[2], 1e-12),
                                             static_cast<double>(az_min), static_cast<double>(az_max));
                const std::size_t iz0 = std::min<std::size_t>(static_cast<std::size_t>(std::floor(uz)),
                                                              az_max > az_min ? az_max - 1 : az_min);
                const std::size_t iz1 = (az_max > az_min) ? (iz0 + 1) : iz0;
                const double t1 = uz - static_cast<double>(iz0);
                const double t0 = 1.0 - t1;
                const std::size_t plane_sz = src_ny * src_nx;
                const double* p0 = arr.data.data() + iz0 * plane_sz;
                const double* p1 = arr.data.data() + iz1 * plane_sz;
                for (std::size_t i = 0; i < plane_sz; ++i) {
                    const double v0 = p0[i];
                    const double v1 = p1[i];
                    if (std::isfinite(v0) && std::isfinite(v1)) w2d[i] = (t0 * v0 + t1 * v1) * scale_inv;
                }
            } else {
                const double max_f_sp = std::max({field_geo.spacing[0], field_geo.spacing[1], field_geo.spacing[2]});
                if (field_cache) {
                    std::vector<Vec> qpos;
                    qpos.reserve(src_ny * src_nx);
                    for (std::size_t iy = 0; iy < src_ny; ++iy) {
                        const double py = src_y0 + static_cast<double>(iy) * src_dy;
                        for (std::size_t ix = 0; ix < src_nx; ++ix) {
                            const double px = src_x0 + static_cast<double>(ix) * src_dx;
                            qpos.push_back({px, py, z_k});
                        }
                    }
                    prefetch_for_positions(field_cache, field_geo, qpos, max_f_sp);
                }
                detail::parallel_chunks(src_ny, 8, [&](std::size_t, std::size_t, std::size_t yb, std::size_t ye) {
                    BrickSampler::ReaderState f_st;
                    for (std::size_t iy = yb; iy < ye; ++iy) {
                        const double py = src_y0 + static_cast<double>(iy) * src_dy;
                        for (std::size_t ix = 0; ix < src_nx; ++ix) {
                            const double px = src_x0 + static_cast<double>(ix) * src_dx;
                            double wv = 0.0;
                            if (field_sampler.sample({px, py, z_k}, f_st, wv) && std::isfinite(wv)) {
                                w2d[iy * src_nx + ix] = wv / sheet_step;
                            }
                        }
                    }
                });
            }
        };

        std::vector<std::vector<double>> slices_w2d;
        std::size_t nz_s = 2, nw_s = 2;
        double z_s_step = 1.0, z_s_orig = z_orig;
        double w_s_orig = 0.0;
        std::vector<std::uint32_t> sl_offsets;
        std::vector<double> node_xyz;
        std::vector<double> node_g_xy;
        std::vector<std::pair<std::uint32_t, std::uint32_t>> tan_edges_g, tan_bridges_g;

        bool cached_slice_valid = false;
        double cached_dz = -1.0;

        bool within_budget = false;
        for (int attempt = 0; attempt < 12; ++attempt) {
            nz_s = std::max<std::size_t>(2, static_cast<std::size_t>(std::ceil(span_z / eff_dz)));
            z_s_step = span_z / static_cast<double>(nz_s);
            z_s_orig = z_orig + 0.5 * z_s_step;
            if (!cached_slice_valid || std::abs(eff_dz - cached_dz) > 1e-9) {
                slices_w2d.resize(nz_s);
                for (std::size_t iz = 0; iz < nz_s; ++iz) {
                    const double z_k = z_s_orig + static_cast<double>(iz) * z_s_step;
                    sample_slice_2d(z_k, slices_w2d[iz]);
                }
                cached_slice_valid = true;
                cached_dz = eff_dz;
            }

            double w_lo = 0.0, w_hi = 0.0;
            if (has_band_filter) {
                const double lo_adj = lb_lo - ((turn.h < 0) ? 1.0 : 0.0);
                const double hi_adj = lb_hi + ((turn.h > 0) ? 1.0 : 0.0);
                w_lo = std::floor(lo_adj / eff_wstep) * eff_wstep;
                w_hi = std::ceil(hi_adj / eff_wstep) * eff_wstep;
            } else {
                double wmin = std::numeric_limits<double>::infinity();
                double wmax = -std::numeric_limits<double>::infinity();
                for (const auto& w2d : slices_w2d) {
                    for (double v : w2d) {
                        if (std::isfinite(v)) {
                            wmin = std::min(wmin, v);
                            wmax = std::max(wmax, v);
                        }
                    }
                }
                if (!std::isfinite(wmin) || !std::isfinite(wmax)) return out;
                w_lo = std::ceil(wmin / eff_wstep) * eff_wstep;
                w_hi = std::floor(wmax / eff_wstep) * eff_wstep;
            }
            if (w_hi <= w_lo) w_hi = w_lo + eff_wstep;
            require_arg((w_hi - w_lo) / eff_wstep <= 4095.0,
                        "phase_calibration: scroll radial level span exceeds 4096 levels");
            w_s_orig = w_lo;
            nw_s = std::max<std::size_t>(2, static_cast<std::size_t>(std::floor((w_hi - w_lo) / eff_wstep + 1e-9)) + 1);

            std::vector<ScrollSliceContours> per_slice(nz_s);
            detail::parallel_chunks(nz_s, 1, [&](std::size_t, std::size_t, std::size_t zb, std::size_t ze) {
                for (std::size_t iz = zb; iz < ze; ++iz) {
                    const double z_k = z_s_orig + static_cast<double>(iz) * z_s_step;
                    per_slice[iz] = extract_scroll_contours_2d(
                        slices_w2d[iz], src_ny, src_nx, src_x0, src_y0, src_dx, src_dy, z_k,
                        w_s_orig, eff_wstep, nw_s, eff_ds, turn.umbilicus, r_min_axis);
                }
            });

            std::size_t total_m = 0;
            for (const auto& ps : per_slice) {
                require(ps.pts.size() <= std::numeric_limits<std::uint32_t>::max() - total_m,
                        "phase_calibration: scroll contour node count exceeds uint32 limit");
                total_m += ps.pts.size();
            }
            if (total_m <= opt.max_lattice_nodes) {
                sl_offsets.assign(nz_s * nw_s + 1, 0);
                node_xyz.clear();
                node_xyz.reserve(total_m * 3);
                node_g_xy.clear();
                node_g_xy.reserve(total_m * 2);
                tan_edges_g.clear();
                tan_bridges_g.clear();
                std::uint32_t base = 0;
                for (std::size_t iz = 0; iz < nz_s; ++iz) {
                    const auto& ps = per_slice[iz];
                    for (std::size_t iw = 0; iw < nw_s; ++iw) {
                        sl_offsets[iz * nw_s + iw] = base + ps.level_offsets[iw];
                    }
                    for (std::size_t pi = 0; pi < ps.pts.size(); ++pi) {
                        const auto& pt = ps.pts[pi];
                        const auto& gp = ps.pts_gxy[pi];
                        node_xyz.push_back(pt[0]);
                        node_xyz.push_back(pt[1]);
                        node_xyz.push_back(pt[2]);
                        node_g_xy.push_back(gp[0]);
                        node_g_xy.push_back(gp[1]);
                    }
                    for (const auto& e : ps.tan_edges) tan_edges_g.push_back({base + e.first, base + e.second});
                    for (const auto& e : ps.tan_bridges) tan_bridges_g.push_back({base + e.first, base + e.second});
                    base += static_cast<std::uint32_t>(ps.pts.size());
                }
                sl_offsets[nz_s * nw_s] = base;
                within_budget = true;
                break;
            }
            // Enforce node budget while preserving 1-turn radial sampling as long as possible.
            if (eff_ds < 2000.0 || eff_dz < 1000.0) {
                eff_ds = std::min(20000.0, eff_ds * 1.25);
                eff_dz = std::min(20000.0, eff_dz * 1.25);
            } else {
                eff_wstep = std::min(4.0, eff_wstep * 1.5);
            }
        }
        if (!within_budget) {
            throw std::runtime_error("phase_calibration: scroll lattice exceeds max_lattice_nodes");
        }

        const std::size_t M = node_xyz.size() / 3;
        out.scroll.nz = nz_s;
        out.scroll.nw = nw_s;
        out.scroll.z_origin = z_s_orig;
        out.scroll.z_step = z_s_step;
        out.scroll.w_origin = w_s_orig;
        out.scroll.w_step = eff_wstep;
        out.scroll.tangent_step_um = eff_ds;
        out.scroll.max_pitch_um = opt.max_pitch_um;
        out.scroll.node_xyz = std::move(node_xyz);
        out.scroll.node_g_xy = std::move(node_g_xy);
        out.scroll.node_dp.assign(M, 0.0);
        out.scroll.node_mask.assign(M, 0);
        out.scroll.slice_level_offsets = std::move(sl_offsets);
        out.level_band = has_band_filter ? std::optional<std::pair<double, double>>(std::make_pair(lb_lo, lb_hi))
                                         : std::nullopt;
        out.z_range = std::make_pair(z_lo, z_hi);
        if (M == 0) return out;

        // Sort candidates by CT Morton order for cache-local probing.
        std::vector<CandNode> cands;
        cands.reserve(M);
        for (std::size_t iz = 0; iz < nz_s; ++iz) {
            for (std::size_t iw = 0; iw < nw_s; ++iw) {
                const std::uint32_t b0 = out.scroll.slice_level_offsets[iz * nw_s + iw];
                const std::uint32_t b1 = out.scroll.slice_level_offsets[iz * nw_s + iw + 1];
                for (std::uint32_t nid = b0; nid < b1; ++nid) {
                    const Vec p{out.scroll.node_xyz[3 * nid + 0],
                                out.scroll.node_xyz[3 * nid + 1],
                                out.scroll.node_xyz[3 * nid + 2]};
                    cands.push_back({nid, iz, iw, 0, p, ct_morton(p)});
                }
            }
        }
        std::sort(cands.begin(), cands.end(), [](const CandNode& a, const CandNode& b) {
            return a.morton != b.morton ? (a.morton < b.morton) : (a.nid < b.nid);
        });

        std::vector<ProbeResult> probes;
        std::vector<double> w_drv, phi_drv, drv_r2s;
        std::vector<std::uint8_t> is_open_anchor;
        run_probes_and_weights(cands, M, probes, w_drv, phi_drv, drv_r2s, is_open_anchor);

        // Build spatial index for Step 4b external anchors, Step 4c edges, and Step 8 residual.
        ScrollSpatialIndex sidx;
        sidx.build(out.scroll, std::max(eff_ds, eff_wstep * opt.max_pitch_um));

        // 4b. External 3D geometric anchors mapped to bracketing (iz, iw) contour nodes.
        struct ResolvedAnchor {
            Vec xyz;
            double w_a = 0.0;
            double L_raw = 0.0;
            double target_level = 0.0;
            double weight = 1.0;
            std::size_t nid = 0;
        };
        std::vector<ResolvedAnchor> resolved_anchors;
        std::vector<double> ext_dp_sum(M, 0.0), ext_w_sum(M, 0.0);
        if (!opt.anchors.empty()) {
            if (!resident_field && field_cache) {
                std::vector<Vec> apos;
                apos.reserve(opt.anchors.size());
                for (const auto& a : opt.anchors) apos.push_back(a.xyz);
                const double max_f_sp = std::max({field_geo.spacing[0], field_geo.spacing[1], field_geo.spacing[2]});
                prefetch_for_positions(field_cache, field_geo, apos, max_f_sp);
            }
            BrickSampler::ReaderState af_st;
            const double act_lim = std::max(2.5 * eff_ds, 2.5 * opt.max_pitch_um);
            const double any_lim = std::max(1.5 * eff_ds, 1.5 * opt.max_pitch_um);
            for (const auto& a : opt.anchors) {
                double raw_w = 0.0;
                if (!field_sampler.sample(a.xyz, af_st, raw_w) || !std::isfinite(raw_w)) continue;
                const double w_a = raw_w / sheet_step;
                const double L_raw_a = w_a - static_cast<double>(turn.h) * (turn_angle_raw(a.xyz, turn.umbilicus) / kTau);
                if (!std::isfinite(L_raw_a)) continue;
                const double dp_target = L_raw_a - a.target_level;
                if (!std::isfinite(dp_target)) continue;

                const double uz = std::clamp((a.xyz[2] - z_s_orig) / std::max(z_s_step, 1e-12),
                                             0.0, static_cast<double>(nz_s - 1));
                const std::size_t iz0 = std::min<std::size_t>(static_cast<std::size_t>(std::floor(uz)), nz_s - 1);
                const std::size_t iz1 = std::min<std::size_t>(iz0 + 1, nz_s - 1);
                const double uw = std::clamp((w_a - w_s_orig) / std::max(eff_wstep, 1e-12),
                                             0.0, static_cast<double>(nw_s - 1));
                const std::size_t iw0 = std::min<std::size_t>(static_cast<std::size_t>(std::floor(uw)), nw_s - 1);
                const std::size_t iw1 = std::min<std::size_t>(iw0 + 1, nw_s - 1);

                bool found_act = false, found_any = false;
                double best_act_d = act_lim, best_any_d = any_lim;
                std::size_t best_act = 0, best_any = 0;
                for (std::size_t iz : {iz0, iz1}) {
                    for (std::size_t iw : {iw0, iw1}) {
                        const std::uint32_t b0 = out.scroll.slice_level_offsets[iz * nw_s + iw];
                        const std::uint32_t b1 = out.scroll.slice_level_offsets[iz * nw_s + iw + 1];
                        for (std::uint32_t nid = b0; nid < b1; ++nid) {
                            const double d = std::hypot(
                                out.scroll.node_xyz[3 * nid + 0] - a.xyz[0],
                                std::hypot(out.scroll.node_xyz[3 * nid + 1] - a.xyz[1],
                                           out.scroll.node_xyz[3 * nid + 2] - a.xyz[2]));
                            if (w_drv[nid] > 0.0 && d <= best_act_d) {
                                best_act_d = d;
                                best_act = nid;
                                found_act = true;
                            }
                            if (d <= best_any_d) {
                                best_any_d = d;
                                best_any = nid;
                                found_any = true;
                            }
                        }
                        if (iw1 == iw0) break;
                    }
                    if (iz1 == iz0) break;
                }
                if (!found_act && !found_any) continue;
                const std::size_t nid = found_act ? best_act : best_any;
                if (!found_act) {
                    w_drv[nid] = std::max(w_drv[nid], a.weight);
                    phi_drv[nid] = wrap_half_turn(dp_target + turn.phase);
                    drv_r2s.push_back(1.0);
                }
                ext_dp_sum[nid] += a.weight * dp_target;
                ext_w_sum[nid] += a.weight;
                resolved_anchors.push_back({a.xyz, w_a, L_raw_a, a.target_level, a.weight, nid});
                ++out.anchors_external;
            }
        }

        // 4c. Build symmetric deduplicated Scroll CSR graph (tangential, axial, radial).
        struct RawEdge {
            std::uint32_t u, v;
            double w;
            double dist;
            std::uint8_t type;  // 0=tan, 1=axial, 2=radial
            bool vetoed = false;
        };
        struct RawBridge {
            std::uint32_t u, v;
            double fac;
            double dist;
        };
        std::vector<RawEdge> raw_edges;
        std::vector<RawBridge> raw_bridges;
        raw_edges.reserve(M * 3);
        raw_bridges.reserve(M * 2);

        const double eff_sheet_ref = std::sqrt(std::max(eff_ds, 1e-3) * std::max(z_s_step, 1e-3));
        const double rad_lap_w = std::clamp(eff_rad_scale / (eff_wstep * eff_wstep), 0.005, 1.0);
        const double* sxyz = out.scroll.node_xyz.data();
        auto node_dist = [&](std::uint32_t u, std::uint32_t v) noexcept -> double {
            return std::hypot(sxyz[3 * v + 0] - sxyz[3 * u + 0],
                              std::hypot(sxyz[3 * v + 1] - sxyz[3 * u + 1],
                                         sxyz[3 * v + 2] - sxyz[3 * u + 2]));
        };
        for (const auto& e : tan_edges_g) {
            const std::uint32_t u = std::min(e.first, e.second);
            const std::uint32_t v = std::max(e.first, e.second);
            if (u == v) continue;
            const double d = node_dist(u, v);
            const double ratio = eff_sheet_ref / std::max(d, 1e-3);
            raw_edges.push_back({u, v, std::clamp(ratio * ratio, 0.1, 10.0), d, 0, false});
        }
        for (const auto& e : tan_bridges_g) {
            const std::uint32_t u = std::min(e.first, e.second);
            const std::uint32_t v = std::max(e.first, e.second);
            if (u == v) continue;
            raw_bridges.push_back({u, v, 0.10, node_dist(u, v)});
        }

        auto find_nearest_in = [&](std::uint32_t u, std::size_t tz, std::size_t tw,
                                   double max_xy, bool is_radial) -> std::uint32_t {
            const double ux = sxyz[3 * u + 0];
            const double uy = sxyz[3 * u + 1];
            const std::int32_t cx = static_cast<std::int32_t>(
                std::clamp(std::floor((ux - sidx.xmin) * sidx.inv_cell_xy), -1e9, 1e9));
            const std::int32_t cy = static_cast<std::int32_t>(
                std::clamp(std::floor((uy - sidx.ymin) * sidx.inv_cell_xy), -1e9, 1e9));
            const int cr = std::min(4, static_cast<int>(std::ceil(max_xy * sidx.inv_cell_xy)));
            const double max_xy2 = max_xy * max_xy;
            const bool hu = (probes[u].loc_pitch > 0.0);
            double best_d2 = max_xy2 + 1e-9;
            std::uint32_t best_v = kAbsent32;
            for (int dy = -cr; dy <= cr; ++dy) {
                for (int dx = -cr; dx <= cr; ++dx) {
                    const auto* b = sidx.find_bucket(static_cast<std::uint32_t>(tz),
                                                     static_cast<std::uint32_t>(tw),
                                                     cx + dx, cy + dy);
                    if (!b) continue;
                    for (std::uint32_t k = 0; k < b->count; ++k) {
                        const std::uint32_t v = sidx.perm[b->offset + k];
                        const double ex = sxyz[3 * v + 0] - ux;
                        const double ey = sxyz[3 * v + 1] - uy;
                        const double d2 = ex * ex + ey * ey;
                        if (d2 > max_xy2 || d2 >= best_d2) continue;
                        const bool hv = (probes[v].loc_pitch > 0.0);
                        if (is_radial) {
                            if (hu && hv && dot(probes[u].g_hat, probes[v].g_hat) <= 0.6) continue;
                            if (hu || hv) {
                                const auto& pr_r = hu ? probes[u] : probes[v];
                                const double ez = sxyz[3 * v + 2] - sxyz[3 * u + 2];
                                const double dn = std::abs(ex * pr_r.g_hat[0] + ey * pr_r.g_hat[1] + ez * pr_r.g_hat[2]);
                                const double dt2 = std::max(0.0, d2 + ez * ez - dn * dn);
                                if (dn > 1.8 * eff_wstep * pr_r.loc_pitch) continue;
                                if (std::sqrt(dt2) > 0.75 * eff_ds) continue;
                            }
                        } else {
                            if (hu && hv && dot(probes[u].g_hat, probes[v].g_hat) <= 0.5) continue;
                        }
                        best_d2 = d2;
                        best_v = v;
                    }
                }
            }
            return best_v;
        };

        std::vector<std::uint32_t> node_iw(M, 0);
        const double ax_lim = 1.25 * eff_ds;
        const double rad_lim = 1.8 * eff_wstep * opt.max_pitch_um;
        for (std::size_t iz = 0; iz < nz_s; ++iz) {
            for (std::size_t iw = 0; iw < nw_s; ++iw) {
                const std::uint32_t b0 = out.scroll.slice_level_offsets[iz * nw_s + iw];
                const std::uint32_t b1 = out.scroll.slice_level_offsets[iz * nw_s + iw + 1];
                for (std::uint32_t u = b0; u < b1; ++u) {
                    node_iw[u] = static_cast<std::uint32_t>(iw);
                    if (iz + 1 < nz_s) {
                        const std::uint32_t v = find_nearest_in(u, iz + 1, iw, ax_lim, false);
                        if (v != kAbsent32) {
                            const double d = node_dist(u, v);
                            const double ratio = eff_sheet_ref / std::max(d, 1e-3);
                            raw_edges.push_back({std::min(u, v), std::max(u, v),
                                                 std::clamp(ratio * ratio, 0.1, 10.0), d, 1, false});
                        }
                    }
                    if (iz > 0) {
                        const std::uint32_t v = find_nearest_in(u, iz - 1, iw, ax_lim, false);
                        if (v != kAbsent32) {
                            const double d = node_dist(u, v);
                            const double ratio = eff_sheet_ref / std::max(d, 1e-3);
                            raw_edges.push_back({std::min(u, v), std::max(u, v),
                                                 std::clamp(ratio * ratio, 0.1, 10.0), d, 1, false});
                        }
                    }
                    if (iz + 2 < nz_s) {
                        const std::uint32_t v = find_nearest_in(u, iz + 2, iw, ax_lim, false);
                        if (v != kAbsent32) raw_bridges.push_back({std::min(u, v), std::max(u, v), 0.10, node_dist(u, v)});
                    }
                    if (iz >= 2) {
                        const std::uint32_t v = find_nearest_in(u, iz - 2, iw, ax_lim, false);
                        if (v != kAbsent32) raw_bridges.push_back({std::min(u, v), std::max(u, v), 0.10, node_dist(u, v)});
                    }
                    if (iw + 1 < nw_s) {
                        const std::uint32_t v = find_nearest_in(u, iz, iw + 1, rad_lim, true);
                        if (v != kAbsent32) {
                            raw_edges.push_back({std::min(u, v), std::max(u, v), rad_lap_w, node_dist(u, v), 2, false});
                        }
                    }
                    if (iw > 0) {
                        const std::uint32_t v = find_nearest_in(u, iz, iw - 1, rad_lim, true);
                        if (v != kAbsent32) {
                            raw_edges.push_back({std::min(u, v), std::max(u, v), rad_lap_w, node_dist(u, v), 2, false});
                        }
                    }
                }
            }
        }

        auto edge_less = [](const RawEdge& a, const RawEdge& b) {
            if (a.u != b.u) return a.u < b.u;
            if (a.v != b.v) return a.v < b.v;
            return a.type < b.type;
        };
        std::sort(raw_edges.begin(), raw_edges.end(), edge_less);
        std::vector<RawEdge> csr_edges;
        csr_edges.reserve(raw_edges.size());
        for (const auto& e : raw_edges) {
            if (csr_edges.empty() || csr_edges.back().u != e.u || csr_edges.back().v != e.v) {
                csr_edges.push_back(e);
            }
        }
        std::sort(raw_bridges.begin(), raw_bridges.end(), [](const RawBridge& a, const RawBridge& b) {
            if (a.u != b.u) return a.u < b.u;
            return a.v < b.v;
        });
        std::vector<RawBridge> mst_bridges;
        mst_bridges.reserve(raw_bridges.size());
        auto edge_pair_less = [](const RawEdge& e, std::pair<std::uint32_t, std::uint32_t> uv) {
            return (e.u != uv.first) ? (e.u < uv.first) : (e.v < uv.second);
        };
        for (const auto& b : raw_bridges) {
            if (!mst_bridges.empty() && mst_bridges.back().u == b.u && mst_bridges.back().v == b.v) continue;
            const auto it = std::lower_bound(csr_edges.begin(), csr_edges.end(),
                                             std::make_pair(b.u, b.v), edge_pair_less);
            if (it != csr_edges.end() && it->u == b.u && it->v == b.v) continue;
            mst_bridges.push_back(b);
        }

        // Mark MST-vetoed edges before building Laplacian CSR so vetoed phase discontinuities
        // are downweighted by 0.01 in the smooth solve while retaining edge indices for local stiffening.
        for (auto& e : csr_edges) {
            if (w_drv[e.u] > 0.0 && w_drv[e.v] > 0.0 &&
                std::abs(wrap_half_turn(phi_drv[e.v] - phi_drv[e.u])) > eff_max_edge_dphi) {
                e.vetoed = true;
                ++out.mst_edges_rejected_dphi;
            }
        }
        for (const auto& b : mst_bridges) {
            if (w_drv[b.u] > 0.0 && w_drv[b.v] > 0.0 &&
                std::abs(wrap_half_turn(phi_drv[b.v] - phi_drv[b.u])) > eff_max_edge_dphi) {
                ++out.mst_edges_rejected_dphi;
            }
        }

        // Build symmetric CSR adjacency for PCG Laplacian and MST traversal.
        std::vector<std::uint32_t> lap_deg(M, 0), mst_deg(M, 0);
        for (const auto& e : csr_edges) {
            ++lap_deg[e.u];
            ++lap_deg[e.v];
            ++mst_deg[e.u];
            ++mst_deg[e.v];
        }
        for (const auto& b : mst_bridges) {
            ++mst_deg[b.u];
            ++mst_deg[b.v];
        }
        std::vector<std::uint32_t> lap_off(M + 1, 0), mst_off(M + 1, 0);
        for (std::size_t i = 0; i < M; ++i) {
            lap_off[i + 1] = lap_off[i] + lap_deg[i];
            mst_off[i + 1] = mst_off[i] + mst_deg[i];
        }
        std::vector<std::uint32_t> lap_nbr(lap_off[M]), lap_edge_idx(lap_off[M]), mst_nbr(mst_off[M]);
        std::vector<double> lap_w(lap_off[M]), mst_fac(mst_off[M]);
        std::vector<std::uint8_t> mst_is_bridge(mst_off[M], 0);
        std::vector<std::uint32_t> lap_cur = lap_off, mst_cur = mst_off;
        for (std::uint32_t ei = 0; ei < static_cast<std::uint32_t>(csr_edges.size()); ++ei) {
            const auto& e = csr_edges[ei];
            const double mfac = (e.type == 2) ? eff_rad_scale : 1.0;
            const double ew_lap = e.vetoed ? (0.01 * e.w) : e.w;
            const std::uint32_t pu = lap_cur[e.u]++, pv = lap_cur[e.v]++;
            lap_nbr[pu] = e.v; lap_w[pu] = ew_lap; lap_edge_idx[pu] = ei;
            lap_nbr[pv] = e.u; lap_w[pv] = ew_lap; lap_edge_idx[pv] = ei;
            const std::uint32_t mu = mst_cur[e.u]++, mv = mst_cur[e.v]++;
            mst_nbr[mu] = e.v; mst_fac[mu] = mfac; mst_is_bridge[mu] = 0;
            mst_nbr[mv] = e.u; mst_fac[mv] = mfac; mst_is_bridge[mv] = 0;
        }
        for (const auto& b : mst_bridges) {
            const std::uint32_t mu = mst_cur[b.u]++, mv = mst_cur[b.v]++;
            mst_nbr[mu] = b.v; mst_fac[mu] = b.fac; mst_is_bridge[mu] = 1;
            mst_nbr[mv] = b.u; mst_fac[mv] = b.fac; mst_is_bridge[mv] = 1;
        }

        // Active node accounting.
        std::vector<std::size_t> active_nodes;
        active_nodes.reserve(M);
        double w_drv_sum = 0.0, err_before_sq = 0.0;
        for (std::size_t i = 0; i < M; ++i) {
            if (!(w_drv[i] > 0.0)) continue;
            active_nodes.push_back(i);
            w_drv_sum += w_drv[i];
            const double e0 = wrap_half_turn(phi_drv[i] - turn.phase);
            err_before_sq += w_drv[i] * e0 * e0;
        }
        out.probes_accepted = active_nodes.size();
        if (!drv_r2s.empty()) out.coherence_r2_median = percentile(drv_r2s, 0.5);
        if (out.probes_accepted == 0 || !(w_drv_sum > 1e-12)) return out;
        out.wrapped_error_before_rms = std::sqrt(err_before_sq / w_drv_sum);

        // Stage 1: Anchor-first deterministic Prim MST component partitioning, followed by
        // cycle-consistent Huber Edge-IRLS potential unwrapping inside each cyclic component.
        struct MstEdge {
            double q;
            std::size_t u, v;
            std::uint8_t is_bridge;
            bool operator<(const MstEdge& o) const noexcept {
                if (q != o.q) return q < o.q;
                if (u != o.u) return u > o.u;
                return v > o.v;
            }
        };
        std::vector<std::size_t> seed_order = active_nodes;
        std::sort(seed_order.begin(), seed_order.end(), [&](std::size_t a, std::size_t b) {
            const bool ea = (ext_w_sum[a] > 0.0), eb = (ext_w_sum[b] > 0.0);
            if (ea != eb) return ea;
            if (is_open_anchor[a] != is_open_anchor[b]) return is_open_anchor[a] > is_open_anchor[b];
            return w_drv[a] != w_drv[b] ? (w_drv[a] > w_drv[b]) : (a < b);
        });
        std::vector<std::uint8_t> unw_vis(M, 0);
        std::vector<double> u_target(M, 0.0);
        std::vector<std::vector<std::size_t>> comp_lists;
        std::vector<std::vector<std::pair<std::uint32_t, std::uint32_t>>> comp_tree_bridges;
        std::vector<double> comp_weights;
        std::vector<std::uint8_t> comp_anchored, comp_has_ext;
        std::priority_queue<MstEdge> pq;

        auto push_scroll_nb = [&](std::size_t u) {
            for (std::uint32_t ei = mst_off[u]; ei < mst_off[u + 1]; ++ei) {
                const std::size_t v = mst_nbr[ei];
                if (unw_vis[v] || !(w_drv[v] > 0.0)) continue;
                const double dphi = wrap_half_turn(phi_drv[v] - phi_drv[u]);
                if (std::abs(dphi) > eff_max_edge_dphi) continue;
                const double q = mst_fac[ei] * std::min(w_drv[u], w_drv[v]) / (1.0 + 16.0 * dphi * dphi);
                pq.push({q, u, v, mst_is_bridge[ei]});
            }
        };

        std::size_t unanchored_probes = 0;
        for (std::size_t seed : seed_order) {
            if (unw_vis[seed]) continue;
            ++out.components;
            std::vector<std::size_t> comp_nodes;
            std::vector<std::pair<std::uint32_t, std::uint32_t>> tree_bridges;
            unw_vis[seed] = 1;
            u_target[seed] = wrap_half_turn(phi_drv[seed] - turn.phase);
            comp_nodes.push_back(seed);
            push_scroll_nb(seed);
            while (!pq.empty()) {
                const MstEdge e = pq.top();
                pq.pop();
                if (unw_vis[e.v]) continue;
                unw_vis[e.v] = 1;
                u_target[e.v] = u_target[e.u] + wrap_half_turn(phi_drv[e.v] - phi_drv[e.u]);
                if (e.is_bridge) {
                    const std::uint32_t ba = static_cast<std::uint32_t>(std::min(e.u, e.v));
                    const std::uint32_t bb = static_cast<std::uint32_t>(std::max(e.u, e.v));
                    tree_bridges.push_back({ba, bb});
                }
                comp_nodes.push_back(e.v);
                push_scroll_nb(e.v);
            }
            double cw = 0.0, ext_cw = 0.0, cw_a = 0.0;
            for (std::size_t idx : comp_nodes) {
                cw += w_drv[idx];
                if (ext_w_sum[idx] > 0.0) ext_cw += ext_w_sum[idx];
                if (is_open_anchor[idx]) cw_a += w_drv[idx];
            }
            const bool has_ext = (ext_cw > 0.0);
            const bool is_anch = has_ext || (cw_a > 1e-12);
            if (is_anch) ++out.anchored_components;
            else {
                ++out.unanchored_components;
                unanchored_probes += comp_nodes.size();
            }
            for (std::size_t idx : comp_nodes) {
                if (ext_w_sum[idx] > 0.0 || is_open_anchor[idx]) out.scroll.node_mask[idx] = 3;
                else out.scroll.node_mask[idx] = is_anch ? 2 : 1;
            }
            comp_lists.push_back(std::move(comp_nodes));
            comp_tree_bridges.push_back(std::move(tree_bridges));
            comp_weights.push_back(cw);
            comp_anchored.push_back(is_anch ? 1 : 0);
            comp_has_ext.push_back(has_ext ? 1 : 0);
        }
        if (out.probes_accepted > 0) {
            out.unanchored_probe_fraction =
                static_cast<double>(unanchored_probes) / static_cast<double>(out.probes_accepted);
        }
        if (opt.unanchored_policy == "fail" && out.unanchored_components > 0) {
            throw std::runtime_error(
                "phase_calibration: unanchored component(s) without physical anchor: " +
                std::to_string(out.unanchored_components));
        }
        if (opt.unanchored_policy == "zero" && out.unanchored_components > 0) {
            for (std::size_t c = 0; c < comp_lists.size(); ++c) {
                if (comp_anchored[c]) continue;
                for (std::size_t idx : comp_lists[c]) w_drv[idx] = 0.0;
            }
            active_nodes.clear();
            w_drv_sum = 0.0;
            err_before_sq = 0.0;
            for (std::size_t i = 0; i < M; ++i) {
                if (!(w_drv[i] > 0.0)) continue;
                active_nodes.push_back(i);
                w_drv_sum += w_drv[i];
                const double e0 = wrap_half_turn(phi_drv[i] - turn.phase);
                err_before_sq += w_drv[i] * e0 * e0;
            }
            out.probes_accepted = active_nodes.size();
            if (active_nodes.empty() || !(w_drv_sum > 1e-12)) {
                out.wrapped_error_before_rms = 0.0;
                out.wrapped_error_after_rms = 0.0;
                return out;
            }
            out.wrapped_error_before_rms = std::sqrt(err_before_sq / w_drv_sum);
        }

        // Cycle-consistent Huber Edge-IRLS unwrapping per component (replaces bare MST drift),
        // solved with Symmetric Gauss-Seidel (SGS) preconditioned CG from a zero start,
        // followed by robust weighted-median component centering (external anchors keep mean).
        {
            struct LocEdge {
                std::uint32_t a, b;
                double w0, dphi, we;
            };
            std::vector<std::uint32_t> g2l(M, kAbsent32);
            std::vector<std::pair<double, double>> med_buf;
            const double delta_e = std::max(0.08, opt.huber_turns);
            for (std::size_t c = 0; c < comp_lists.size(); ++c) {
                if (opt.unanchored_policy == "zero" && !comp_anchored[c]) continue;
                const auto& comp_nodes = comp_lists[c];
                const std::size_t n_c = comp_nodes.size();
                if (n_c >= 4) {
                    for (std::size_t li = 0; li < n_c; ++li) g2l[comp_nodes[li]] = static_cast<std::uint32_t>(li);
                    std::vector<LocEdge> loc_edges;
                    loc_edges.reserve(n_c * 3);
                    for (std::size_t li = 0; li < n_c; ++li) {
                        const std::size_t gu = comp_nodes[li];
                        for (std::uint32_t p = lap_off[gu]; p < lap_off[gu + 1]; ++p) {
                            const auto& e = csr_edges[lap_edge_idx[p]];
                            if (e.vetoed || static_cast<std::size_t>(e.u) != gu) continue;
                            const std::uint32_t lb = g2l[e.v];
                            if (lb == kAbsent32) continue;
                            const double w0 = e.w * std::min(w_drv[e.u], w_drv[e.v]);
                            if (!(w0 > 0.0)) continue;
                            const double dphi = wrap_half_turn(phi_drv[e.v] - phi_drv[e.u]);
                            loc_edges.push_back({static_cast<std::uint32_t>(li), lb, w0, dphi, w0});
                        }
                    }
                    for (const auto& br : comp_tree_bridges[c]) {
                        const std::uint32_t la = g2l[br.first];
                        const std::uint32_t lb = g2l[br.second];
                        if (la == kAbsent32 || lb == kAbsent32) continue;
                        const double w0 = 0.10 * std::min(w_drv[br.first], w_drv[br.second]);
                        if (!(w0 > 0.0)) continue;
                        const double dphi = wrap_half_turn(phi_drv[br.second] - phi_drv[br.first]);
                        loc_edges.push_back({la, lb, w0, dphi, w0});
                    }
                    if (loc_edges.size() >= n_c) {
                        // Build symmetric local CSR with neighbors sorted ascending for exact SGS splits.
                        std::vector<std::uint32_t> ldeg(n_c, 0);
                        for (const auto& e : loc_edges) {
                            ++ldeg[e.a];
                            ++ldeg[e.b];
                        }
                        std::vector<std::uint32_t> loff(n_c + 1, 0);
                        for (std::size_t i = 0; i < n_c; ++i) loff[i + 1] = loff[i] + ldeg[i];
                        struct LSlot {
                            std::uint32_t nbr;
                            std::uint32_t eidx;
                        };
                        std::vector<LSlot> lslots(loff[n_c]);
                        std::vector<std::uint32_t> lcur = loff;
                        for (std::uint32_t ei = 0; ei < static_cast<std::uint32_t>(loc_edges.size()); ++ei) {
                            const auto& e = loc_edges[ei];
                            lslots[lcur[e.a]++] = {e.b, ei};
                            lslots[lcur[e.b]++] = {e.a, ei};
                        }
                        for (std::size_t i = 0; i < n_c; ++i) {
                            std::sort(lslots.begin() + loff[i], lslots.begin() + loff[i + 1],
                                      [](const LSlot& x, const LSlot& y) { return x.nbr < y.nbr; });
                        }
                        std::vector<std::uint32_t> lsplit(n_c, 0);
                        for (std::size_t i = 0; i < n_c; ++i) {
                            std::uint32_t sp = loff[i];
                            while (sp < loff[i + 1] && lslots[sp].nbr < i) ++sp;
                            lsplit[i] = sp;
                        }
                        std::vector<double> uc(n_c, 0.0), uc_prev(n_c, 0.0), diag_pin(n_c, 1e-11);
                        std::vector<double> ext_pin_w(n_c, 0.0), ext_target(n_c, 0.0), diag_tot(n_c, 1.0);
                        std::vector<double> inv_d(n_c, 1.0), erhs(n_c, 0.0), er(n_c, 0.0);
                        std::vector<double> ey(n_c, 0.0), ez(n_c, 0.0), ep(n_c, 0.0), eap(n_c, 0.0);
                        const double u0_pin = wrap_half_turn(phi_drv[comp_nodes[0]] - turn.phase);
                        double pin_rhs0 = 0.0;
                        if (comp_has_ext[c]) {
                            double ext_cw = 0.0, ext_diff_sum = 0.0;
                            for (std::size_t li = 0; li < n_c; ++li) {
                                const std::size_t g = comp_nodes[li];
                                if (ext_w_sum[g] > 0.0) {
                                    ext_pin_w[li] = 25.0 * ext_w_sum[g];
                                    ext_target[li] = ext_dp_sum[g] / ext_w_sum[g];
                                    diag_pin[li] += ext_pin_w[li];
                                    ext_cw += ext_w_sum[g];
                                    ext_diff_sum += ext_w_sum[g] * (ext_target[li] - u_target[g]);
                                }
                            }
                            const double m_init = (ext_cw > 0.0) ? std::round(ext_diff_sum / ext_cw) : 0.0;
                            for (std::size_t li = 0; li < n_c; ++li) uc[li] = u_target[comp_nodes[li]] + m_init;
                        } else {
                            diag_pin[0] += 1e-3;
                            pin_rhs0 = 1e-3 * u0_pin;
                            for (std::size_t li = 0; li < n_c; ++li) uc[li] = u_target[comp_nodes[li]];
                        }
                        auto eval_huber_cost = [&](const std::vector<double>& u) -> double {
                            double cost = 0.0;
                            for (const auto& e : loc_edges) {
                                const double r = std::abs((u[e.b] - u[e.a]) - e.dphi);
                                if (!std::isfinite(r)) return std::numeric_limits<double>::infinity();
                                const double h = (r <= delta_e) ? (0.5 * r * r) : (delta_e * (r - 0.5 * delta_e));
                                cost += e.w0 * h;
                            }
                            if (comp_has_ext[c]) {
                                for (std::size_t li = 0; li < n_c; ++li) {
                                    if (ext_pin_w[li] > 0.0) {
                                        const double d = u[li] - ext_target[li];
                                        cost += 0.5 * ext_pin_w[li] * d * d;
                                    }
                                }
                            } else {
                                const double d0 = u[0] - u0_pin;
                                cost += 0.5 * 1e-3 * d0 * d0;
                            }
                            return cost;
                        };
                        const double mst_cost = eval_huber_cost(uc);
                        double prev_cost = mst_cost;
                        bool any_pass_accepted = false;
                        const std::size_t sgs_budget =
                            std::clamp<std::size_t>(std::max<std::size_t>(400, n_c / 4), 400, 3000);
                        for (int pass = 0; pass < 3; ++pass) {
                            uc_prev = uc;
                            std::fill(erhs.begin(), erhs.end(), 0.0);
                            std::fill(diag_tot.begin(), diag_tot.end(), 0.0);
                            if (comp_has_ext[c]) {
                                for (std::size_t li = 0; li < n_c; ++li) {
                                    const std::size_t g = comp_nodes[li];
                                    if (ext_w_sum[g] > 0.0) erhs[li] += 25.0 * ext_dp_sum[g];
                                }
                            } else {
                                erhs[0] += pin_rhs0;
                            }
                            for (auto& e : loc_edges) {
                                if (pass == 0) {
                                    e.we = e.w0;
                                } else {
                                    const double res = std::abs((uc[e.b] - uc[e.a]) - e.dphi);
                                    e.we = (res <= delta_e) ? e.w0 : (e.w0 * (delta_e / res));
                                }
                                diag_tot[e.a] += e.we;
                                diag_tot[e.b] += e.we;
                                erhs[e.a] -= e.we * e.dphi;
                                erhs[e.b] += e.we * e.dphi;
                            }
                            for (std::size_t i = 0; i < n_c; ++i) {
                                const double d = diag_pin[i] + diag_tot[i];
                                diag_tot[i] = d;
                                inv_d[i] = (d > 1e-18) ? (1.0 / d) : 1.0;
                            }
                            auto apply_eA = [&](const std::vector<double>& v, std::vector<double>& ov) {
                                auto work = [&](std::size_t b, std::size_t e) {
                                    for (std::size_t i = b; i < e; ++i) {
                                        const double vi = v[i];
                                        double sum = 0.0;
                                        for (std::uint32_t p = loff[i]; p < loff[i + 1]; ++p) {
                                            sum += loc_edges[lslots[p].eidx].we * v[lslots[p].nbr];
                                        }
                                        ov[i] = diag_tot[i] * vi - sum;
                                    }
                                };
                                if (n_c >= 8192) {
                                    detail::parallel_chunks(n_c, 256, [&](std::size_t, std::size_t, std::size_t b, std::size_t e) {
                                        work(b, e);
                                    });
                                } else {
                                    work(0, n_c);
                                }
                            };
                            auto apply_sgs = [&](const std::vector<double>& rin, std::vector<double>& zout) {
                                for (std::size_t i = 0; i < n_c; ++i) {
                                    double s = rin[i];
                                    const std::uint32_t sp = lsplit[i];
                                    for (std::uint32_t p = loff[i]; p < sp; ++p) {
                                        s += loc_edges[lslots[p].eidx].we * ey[lslots[p].nbr];
                                    }
                                    ey[i] = s * inv_d[i];
                                }
                                for (std::size_t ri = n_c; ri > 0; --ri) {
                                    const std::size_t i = ri - 1;
                                    double s = 0.0;
                                    const std::uint32_t eend = loff[i + 1];
                                    for (std::uint32_t p = lsplit[i]; p < eend; ++p) {
                                        s += loc_edges[lslots[p].eidx].we * zout[lslots[p].nbr];
                                    }
                                    zout[i] = ey[i] + s * inv_d[i];
                                }
                            };
                            // Warm-start residual er = erhs - A * uc from MST (pass 0) or previous Huber iterate.
                            apply_eA(uc, eap);
                            double b_norm2 = 0.0, r0_norm2 = 0.0, rz_old = 0.0;
                            for (std::size_t i = 0; i < n_c; ++i) {
                                er[i] = erhs[i] - eap[i];
                                b_norm2 += erhs[i] * erhs[i];
                                r0_norm2 += er[i] * er[i];
                            }
                            const double tol2 = 1e-12 * std::max(b_norm2, 1.0);
                            bool pass_converged = std::isfinite(r0_norm2) && (r0_norm2 <= tol2);
                            bool pass_finite = std::isfinite(b_norm2) && std::isfinite(r0_norm2);
                            if (pass_finite && !pass_converged) {
                                apply_sgs(er, ez);
                                for (std::size_t i = 0; i < n_c; ++i) {
                                    ep[i] = ez[i];
                                    rz_old += er[i] * ez[i];
                                }
                                if (std::isfinite(rz_old) && rz_old > 1e-30) {
                                    for (std::size_t it = 0; it < sgs_budget; ++it) {
                                        apply_eA(ep, eap);
                                        double pAp = 0.0;
                                        for (std::size_t i = 0; i < n_c; ++i) pAp += ep[i] * eap[i];
                                        if (!std::isfinite(pAp) || !(pAp > 1e-30)) {
                                            pass_finite = std::isfinite(pAp);
                                            break;
                                        }
                                        const double alpha = rz_old / pAp;
                                        if (!std::isfinite(alpha)) {
                                            pass_finite = false;
                                            break;
                                        }
                                        double r_norm2 = 0.0;
                                        for (std::size_t i = 0; i < n_c; ++i) {
                                            uc[i] += alpha * ep[i];
                                            er[i] -= alpha * eap[i];
                                            r_norm2 += er[i] * er[i];
                                        }
                                        if (!std::isfinite(r_norm2)) {
                                            pass_finite = false;
                                            break;
                                        }
                                        if (r_norm2 <= tol2) {
                                            pass_converged = true;
                                            break;
                                        }
                                        apply_sgs(er, ez);
                                        double rz_new = 0.0;
                                        for (std::size_t i = 0; i < n_c; ++i) rz_new += er[i] * ez[i];
                                        if (!std::isfinite(rz_new) || !(rz_new > 1e-30)) {
                                            pass_finite = std::isfinite(rz_new);
                                            break;
                                        }
                                        const double beta = rz_new / rz_old;
                                        if (!std::isfinite(beta)) {
                                            pass_finite = false;
                                            break;
                                        }
                                        for (std::size_t i = 0; i < n_c; ++i) ep[i] = ez[i] + beta * ep[i];
                                        rz_old = rz_new;
                                    }
                                } else if (!std::isfinite(rz_old)) {
                                    pass_finite = false;
                                }
                            }
                            if (pass_finite) {
                                for (double v : uc) {
                                    if (!std::isfinite(v)) {
                                        pass_finite = false;
                                        break;
                                    }
                                }
                            }
                            const double cand_cost = pass_finite ? eval_huber_cost(uc)
                                                                 : std::numeric_limits<double>::infinity();
                            if (!pass_finite || !std::isfinite(cand_cost) ||
                                (!pass_converged && cand_cost > prev_cost + 1e-12)) {
                                uc = uc_prev;
                                break;
                            }
                            prev_cost = cand_cost;
                            any_pass_accepted = true;
                        }
                        if (any_pass_accepted && prev_cost <= mst_cost + 1e-12) {
                            for (std::size_t li = 0; li < n_c; ++li) {
                                const std::size_t g = comp_nodes[li];
                                u_target[g] = uc[li] + wrap_half_turn((phi_drv[g] - turn.phase) - uc[li]);
                            }
                        }
                    }
                    for (std::size_t g : comp_nodes) g2l[g] = kAbsent32;
                }

                // Robust component integer centering (external mean > open-anchor median > component median).
                if (comp_has_ext[c]) {
                    double ext_cw = 0.0, ext_diff_sum = 0.0;
                    for (std::size_t idx : comp_nodes) {
                        if (ext_w_sum[idx] > 0.0) {
                            ext_cw += ext_w_sum[idx];
                            ext_diff_sum += ext_w_sum[idx] * ((ext_dp_sum[idx] / ext_w_sum[idx]) - u_target[idx]);
                        }
                    }
                    const double m_c = (ext_cw > 0.0) ? std::round(ext_diff_sum / ext_cw) : 0.0;
                    if (m_c != 0.0) {
                        for (std::size_t idx : comp_nodes) u_target[idx] += m_c;
                    }
                } else {
                    med_buf.clear();
                    for (std::size_t idx : comp_nodes) {
                        if (is_open_anchor[idx]) med_buf.push_back({u_target[idx], w_drv[idx]});
                    }
                    if (med_buf.empty()) {
                        for (std::size_t idx : comp_nodes) med_buf.push_back({u_target[idx], w_drv[idx]});
                    }
                    const double int_shift = std::round(weighted_median(med_buf));
                    if (int_shift != 0.0) {
                        for (std::size_t idx : comp_nodes) u_target[idx] -= int_shift;
                    }
                }
            }
        }

        // Identify Laplacian connected components containing at least one active driving probe or
        // external anchor so isolated zero-probe components stay strictly at 0.0.
        std::vector<std::uint8_t> lap_has_data(M, 0);
        {
            std::vector<std::uint32_t> bfs;
            bfs.reserve(active_nodes.size());
            for (std::size_t i = 0; i < M; ++i) {
                if (w_drv[i] > 0.0 || ext_w_sum[i] > 0.0) {
                    lap_has_data[i] = 1;
                    bfs.push_back(static_cast<std::uint32_t>(i));
                }
            }
            for (std::size_t qh = 0; qh < bfs.size(); ++qh) {
                const std::uint32_t u = bfs[qh];
                for (std::uint32_t p = lap_off[u]; p < lap_off[u + 1]; ++p) {
                    const std::uint32_t v = lap_nbr[p];
                    if (!lap_has_data[v]) {
                        lap_has_data[v] = 1;
                        bfs.push_back(v);
                    }
                }
            }
        }

        // Stage 2: CSR Jacobi-PCG Weighted Huber-IRLS solve.
        constexpr double kAnchor = 1e-6;
        std::vector<double> lap_wsum(M, 0.0);
        for (std::size_t i = 0; i < M; ++i) {
            double ws = 0.0;
            for (std::uint32_t ei = lap_off[i]; ei < lap_off[i + 1]; ++ei) ws += lap_w[ei];
            lap_wsum[i] = ws;
        }
        std::vector<double>& x_sol = out.scroll.node_dp;
        std::vector<double> w_eff(M, 0.0), rhs(M, 0.0), inv_diag(M, 1.0);
        std::vector<double> r_vec(M, 0.0), z_vec(M, 0.0), p_vec(M, 0.0), ap_vec(M, 0.0);
        std::vector<double> u_cur = u_target;

        auto solve_csr_pcg = [&](double lam_smooth, std::size_t max_iters) {
            const bool par = (M >= 4096);
            auto apply_A = [&](const std::vector<double>& v, std::vector<double>& ov) {
                auto work = [&](std::size_t b, std::size_t e) {
                    for (std::size_t i = b; i < e; ++i) {
                        const double vi = v[i];
                        double lap = 0.0;
                        for (std::uint32_t ei = lap_off[i]; ei < lap_off[i + 1]; ++ei) {
                            lap += lap_w[ei] * (vi - v[lap_nbr[ei]]);
                        }
                        ov[i] = (w_eff[i] + kAnchor) * vi + lam_smooth * lap;
                    }
                };
                if (par) {
                    detail::parallel_chunks(M, 256, [&](std::size_t, std::size_t, std::size_t b, std::size_t e) {
                        work(b, e);
                    });
                } else {
                    work(0, M);
                }
            };
            for (std::size_t i = 0; i < M; ++i) {
                const double diag = w_eff[i] + kAnchor + lam_smooth * lap_wsum[i];
                inv_diag[i] = (diag > 1e-18) ? (1.0 / diag) : 1.0;
            }
            apply_A(x_sol, ap_vec);
            double b_norm2 = 0.0, rz_old = 0.0;
            for (std::size_t i = 0; i < M; ++i) {
                r_vec[i] = rhs[i] - ap_vec[i];
                z_vec[i] = inv_diag[i] * r_vec[i];
                p_vec[i] = z_vec[i];
                b_norm2 += rhs[i] * rhs[i];
                rz_old += r_vec[i] * z_vec[i];
            }
            const double tol2 = 1e-14 * std::max(b_norm2, 1.0);
            if (rz_old > 1e-30) {
                for (std::size_t it = 0; it < max_iters; ++it) {
                    apply_A(p_vec, ap_vec);
                    double pAp = 0.0;
                    for (std::size_t i = 0; i < M; ++i) pAp += p_vec[i] * ap_vec[i];
                    if (!(pAp > 1e-30)) break;
                    const double alpha = rz_old / pAp;
                    double r_norm2 = 0.0, rz_new = 0.0;
                    for (std::size_t i = 0; i < M; ++i) {
                        x_sol[i] += alpha * p_vec[i];
                        r_vec[i] -= alpha * ap_vec[i];
                        z_vec[i] = inv_diag[i] * r_vec[i];
                        r_norm2 += r_vec[i] * r_vec[i];
                        rz_new += r_vec[i] * z_vec[i];
                    }
                    if (r_norm2 <= tol2 || rz_new <= 1e-30) break;
                    const double beta = rz_new / rz_old;
                    for (std::size_t i = 0; i < M; ++i) p_vec[i] = z_vec[i] + beta * p_vec[i];
                    rz_old = rz_new;
                }
            }
            for (std::size_t i = 0; i < M; ++i) {
                if (!lap_has_data[i]) x_sol[i] = 0.0;
            }
        };

        const std::size_t pcg_budget = std::max<std::size_t>(600, 8 * (nz_s + nw_s + 64));
        if (comp_lists.size() > 1 && opt.unanchored_policy != "zero") {
            std::size_t main_c = 0;
            for (std::size_t c = 1; c < comp_lists.size(); ++c) {
                if (comp_weights[c] > comp_weights[main_c]) main_c = c;
            }
            std::fill(w_eff.begin(), w_eff.end(), 0.0);
            std::fill(rhs.begin(), rhs.end(), 0.0);
            const bool use_anchored_seed = (out.anchored_components > 0);
            for (std::size_t c = 0; c < comp_lists.size(); ++c) {
                const bool is_ref = use_anchored_seed ? (comp_anchored[c] != 0) : (c == main_c);
                if (!is_ref) continue;
                for (std::size_t i : comp_lists[c]) {
                    if (w_drv[i] > 0.0) {
                        w_eff[i] = w_drv[i];
                        rhs[i] = w_drv[i] * u_cur[i];
                    }
                    if (ext_w_sum[i] > 0.0) {
                        w_eff[i] += 25.0 * ext_w_sum[i];
                        rhs[i] += 25.0 * ext_dp_sum[i];
                    }
                }
            }
            solve_csr_pcg(std::max(opt.smoothness, 1.0), pcg_budget);
            for (std::size_t c = 0; c < comp_lists.size(); ++c) {
                const bool is_ref = use_anchored_seed ? (comp_anchored[c] != 0) : (c == main_c);
                if (is_ref || comp_has_ext[c] || !(comp_weights[c] > 1e-12)) continue;
                double diff_sum = 0.0;
                for (std::size_t i : comp_lists[c]) diff_sum += w_drv[i] * (x_sol[i] - u_cur[i]);
                const double int_shift = std::round(diff_sum / comp_weights[c]);
                if (int_shift != 0.0) {
                    for (std::size_t i : comp_lists[c]) u_cur[i] += int_shift;
                }
            }
            std::fill(x_sol.begin(), x_sol.end(), 0.0);
        }

        // Record Stage-1 unwrapped target diagnostics (after component extrapolation).
        {
            double umin = std::numeric_limits<double>::infinity();
            double umax = -std::numeric_limits<double>::infinity();
            std::size_t uout = 0;
            for (std::size_t i : active_nodes) {
                umin = std::min(umin, u_cur[i]);
                umax = std::max(umax, u_cur[i]);
                if (std::abs(u_cur[i]) > opt.max_correction_turns) ++uout;
            }
            out.unwrapped_min = std::isfinite(umin) ? umin : 0.0;
            out.unwrapped_max = std::isfinite(umax) ? umax : 0.0;
            out.unwrapped_outside_limit_nodes = uout;
        }

        for (std::size_t it = 0; it < opt.irls_iterations; ++it) {
            std::fill(w_eff.begin(), w_eff.end(), 0.0);
            std::fill(rhs.begin(), rhs.end(), 0.0);
            for (std::size_t i : active_nodes) {
                if (it > 0 && ext_w_sum[i] == 0.0 && !is_open_anchor[i]) {
                    const double w_err = wrap_half_turn(phi_drv[i] - turn.phase - x_sol[i]);
                    const double u_cand = x_sol[i] + w_err;
                    const double int_jump = std::round(u_cand - u_cur[i]);
                    if (int_jump != 0.0 && std::abs(w_err) < 0.20 &&
                        std::abs(x_sol[i] - u_cur[i]) > 0.70) {
                        u_cur[i] = u_cand;
                        ++out.irls_int_jumps;
                    }
                }
                const double res = (it == 0) ? 0.0 : std::abs(x_sol[i] - u_cur[i]);
                const double hw = (res <= opt.huber_turns) ? 1.0 : (opt.huber_turns / res);
                w_eff[i] = w_drv[i] * hw;
                rhs[i] = w_eff[i] * u_cur[i];
                if (ext_w_sum[i] > 0.0) {
                    w_eff[i] += 25.0 * ext_w_sum[i];
                    rhs[i] += 25.0 * ext_dp_sum[i];
                }
            }
            solve_csr_pcg(opt.smoothness, pcg_budget);
        }

        {
            double irls_err_sq = 0.0;
            for (std::size_t i : active_nodes) {
                const double ea = wrap_half_turn(phi_drv[i] - turn.phase - x_sol[i]);
                irls_err_sq += w_drv[i] * ea * ea;
            }
            out.irls_wrapped_error_rms = std::sqrt(irls_err_sq / w_drv_sum);
        }

        // Stage 3A: One-sided local monotonicity guard (no global smoothness escalation or global damp_s).
        auto edge_pos_slope = [&](const RawEdge& e) noexcept -> double {
            const double d_um = std::max(e.dist, 1e-3);
            if (e.type == 2) {
                const std::uint32_t lo = (node_iw[e.u] <= node_iw[e.v]) ? e.u : e.v;
                const std::uint32_t hi = (node_iw[e.u] <= node_iw[e.v]) ? e.v : e.u;
                return std::max(0.0, (x_sol[hi] - x_sol[lo]) / std::max(eff_wstep, 1e-6));
            }
            const bool hu = (probes[e.u].loc_pitch > 0.0);
            const bool hv = (probes[e.v].loc_pitch > 0.0);
            if (!hu && !hv) return 0.0;
            const auto& pr_e = hu ? probes[e.u] : probes[e.v];
            const Vec duv{sxyz[3 * e.v + 0] - sxyz[3 * e.u + 0],
                          sxyz[3 * e.v + 1] - sxyz[3 * e.u + 1],
                          sxyz[3 * e.v + 2] - sxyz[3 * e.u + 2]};
            const double proj_n = dot(duv, pr_e.g_hat);
            return std::max(0.0, (x_sol[e.v] - x_sol[e.u]) * proj_n /
                                     std::max(d_um * d_um, 1e-6) * pr_e.loc_pitch);
        };

        auto measure_scroll_bounds = [&](double& out_min_v, double& out_max_v, double& out_max_abs,
                                         double& out_max_grad_mm, double& out_max_slope) {
            out_min_v = std::numeric_limits<double>::infinity();
            out_max_v = -std::numeric_limits<double>::infinity();
            out_max_abs = 0.0;
            out_max_grad_mm = 0.0;
            out_max_slope = 0.0;
            for (std::size_t i = 0; i < M; ++i) {
                if (!lap_has_data[i]) continue;
                const double v = x_sol[i];
                out_min_v = std::min(out_min_v, v);
                out_max_v = std::max(out_max_v, v);
                out_max_abs = std::max(out_max_abs, std::abs(v));
            }
            if (!std::isfinite(out_min_v)) {
                out_min_v = 0.0;
                out_max_v = 0.0;
            }
            for (const auto& e : csr_edges) {
                if (!lap_has_data[e.u] || !lap_has_data[e.v]) continue;
                const double dv = std::abs(x_sol[e.v] - x_sol[e.u]);
                const double d_um = std::max(e.dist, 1e-3);
                out_max_grad_mm = std::max(out_max_grad_mm, dv / (d_um * 1e-3));
                out_max_slope = std::max(out_max_slope, edge_pos_slope(e));
            }
        };

        double min_val = 0.0, max_val = 0.0, max_abs = 0.0, max_grad_mm = 0.0, max_slope = 0.0;
        measure_scroll_bounds(min_val, max_val, max_abs, max_grad_mm, max_slope);
        std::vector<std::uint8_t> edge_clamped(csr_edges.size(), 0);
        for (int round = 0; round < 3 && max_slope > opt.max_slope_ratio; ++round) {
            std::vector<std::uint8_t> stiffen_now(csr_edges.size(), 0);
            bool any = false;
            for (std::size_t ei = 0; ei < csr_edges.size(); ++ei) {
                const auto& e = csr_edges[ei];
                if (!lap_has_data[e.u] || !lap_has_data[e.v]) continue;
                if (edge_pos_slope(e) > opt.max_slope_ratio) {
                    stiffen_now[ei] = 1;
                    edge_clamped[ei] = 1;
                    any = true;
                }
            }
            if (!any) break;
            out.damped = true;
            for (std::size_t i = 0; i < M; ++i) {
                for (std::uint32_t p = lap_off[i]; p < lap_off[i + 1]; ++p) {
                    if (stiffen_now[lap_edge_idx[p]]) {
                        lap_w[p] = std::min(256.0, lap_w[p] * 4.0);
                    }
                }
            }
            for (std::size_t i = 0; i < M; ++i) {
                double ws = 0.0;
                for (std::uint32_t p = lap_off[i]; p < lap_off[i + 1]; ++p) ws += lap_w[p];
                lap_wsum[i] = ws;
            }
            solve_csr_pcg(opt.smoothness, pcg_budget);
            measure_scroll_bounds(min_val, max_val, max_abs, max_grad_mm, max_slope);
        }
        if (max_slope > opt.max_slope_ratio) {
            out.damped = true;
            auto compliance = [&](std::uint32_t idx) noexcept -> double {
                if (ext_w_sum[idx] > 0.0) return 0.0;
                return (w_drv[idx] > 0.0) ? (1.0 / (1.0 + w_drv[idx])) : 10.0;
            };
            for (int sweep = 0; sweep < 64; ++sweep) {
                double max_excess = 0.0;
                for (std::size_t ei = 0; ei < csr_edges.size(); ++ei) {
                    const auto& e = csr_edges[ei];
                    if (!lap_has_data[e.u] || !lap_has_data[e.v]) continue;
                    std::uint32_t lo = e.u, hi = e.v;
                    double excess = 0.0;
                    if (e.type == 2) {
                        lo = (node_iw[e.u] <= node_iw[e.v]) ? e.u : e.v;
                        hi = (node_iw[e.u] <= node_iw[e.v]) ? e.v : e.u;
                        const double cap = opt.max_slope_ratio * std::max(eff_wstep, 1e-6);
                        excess = (x_sol[hi] - x_sol[lo]) - cap;
                    } else {
                        const bool hu = (probes[e.u].loc_pitch > 0.0);
                        const bool hv = (probes[e.v].loc_pitch > 0.0);
                        if (!hu && !hv) continue;
                        const auto& pr_e = hu ? probes[e.u] : probes[e.v];
                        const Vec duv{sxyz[3 * e.v + 0] - sxyz[3 * e.u + 0],
                                      sxyz[3 * e.v + 1] - sxyz[3 * e.u + 1],
                                      sxyz[3 * e.v + 2] - sxyz[3 * e.u + 2]};
                        const double proj_n = dot(duv, pr_e.g_hat);
                        const double d_um = std::max(e.dist, 1e-3);
                        const double denom = std::abs(proj_n) * pr_e.loc_pitch / std::max(d_um * d_um, 1e-6);
                        if (!(denom > 1e-12)) continue;
                        lo = (proj_n >= 0.0) ? e.u : e.v;
                        hi = (proj_n >= 0.0) ? e.v : e.u;
                        const double cap = opt.max_slope_ratio / denom;
                        excess = (x_sol[hi] - x_sol[lo]) - cap;
                    }
                    if (excess > 1e-12) {
                        const double m_lo = compliance(lo);
                        const double m_hi = compliance(hi);
                        const double m_sum = m_lo + m_hi;
                        if (m_sum > 0.0) {
                            x_sol[lo] += excess * (m_lo / m_sum);
                            x_sol[hi] -= excess * (m_hi / m_sum);
                            edge_clamped[ei] = 1;
                            max_excess = std::max(max_excess, excess);
                        }
                    }
                }
                if (max_excess <= 1e-12) break;
            }
            measure_scroll_bounds(min_val, max_val, max_abs, max_grad_mm, max_slope);
        }
        out.slope_edges_clamped = 0;
        for (std::uint8_t fl : edge_clamped) out.slope_edges_clamped += fl;

        // Stage 3B: Single safe recentering using weighted median of open anchors; minimax may
        // only break near-half-integer ties when it actually makes the whole field feasible.
        if (out.anchors_external == 0) {
            double s_sin = 0.0, s_cos = 0.0;
            for (std::size_t i : active_nodes) {
                const double r = wrap_half_turn(phi_drv[i] - turn.phase - x_sol[i]);
                s_sin += w_drv[i] * std::sin(kTau * r);
                s_cos += w_drv[i] * std::cos(kTau * r);
            }
            const double r_bar = std::atan2(s_sin, s_cos) / kTau;
            std::vector<std::pair<double, double>> ac_buf;
            ac_buf.reserve(active_nodes.size());
            for (std::size_t i : active_nodes) {
                if (is_open_anchor[i]) ac_buf.push_back({x_sol[i] + r_bar, w_drv[i]});
            }
            if (ac_buf.empty()) {
                for (std::size_t i : active_nodes) ac_buf.push_back({x_sol[i] + r_bar, w_drv[i]});
            }
            const double anchor_center = weighted_median(ac_buf);
            double min_v = std::numeric_limits<double>::infinity();
            double max_v = -std::numeric_limits<double>::infinity();
            for (std::size_t i = 0; i < M; ++i) {
                if (!lap_has_data[i]) continue;
                const double vr = x_sol[i] + r_bar;
                min_v = std::min(min_v, vr);
                max_v = std::max(max_v, vr);
            }
            double k_pick = std::round(anchor_center);
            if (std::isfinite(min_v) && std::isfinite(max_v)) {
                const double max_abs_mean = std::max(std::abs(min_v - k_pick), std::abs(max_v - k_pick));
                const double k_mm = std::round(0.5 * (min_v + max_v));
                const double max_abs_mm = std::max(std::abs(min_v - k_mm), std::abs(max_v - k_mm));
                if (max_abs_mean > opt.max_correction_turns &&
                    max_abs_mm <= opt.max_correction_turns &&
                    std::abs(anchor_center - k_mm) <= 0.60) {
                    k_pick = k_mm;
                }
            }
            out.recenter_r_bar = r_bar;
            out.recenter_k_pick = k_pick;
            const double shift = r_bar - k_pick;
            if (std::isfinite(shift) && std::abs(shift) > 0.0) {
                for (std::size_t i = 0; i < M; ++i) {
                    if (lap_has_data[i]) x_sol[i] += shift;
                }
            }
            measure_scroll_bounds(min_val, max_val, max_abs, max_grad_mm, max_slope);
        }

        // Stage 3C: Local 1-Lipschitz tail clamping for |delta_phi| > max_correction_turns.
        if (max_abs > opt.max_correction_turns) {
            if (out.anchors_external > 0) {
                double mean_dp = 0.0, mw = 0.0;
                for (const auto& ra : resolved_anchors) {
                    mean_dp += ra.weight * x_sol[ra.nid];
                    mw += ra.weight;
                }
                if (mw > 1e-12) mean_dp /= mw;
                if (std::abs(mean_dp) > opt.max_correction_turns) {
                    throw std::runtime_error(
                        "phase_calibration: external anchors require |delta_phi| exceeding max_correction_turns");
                }
            }
            for (std::size_t i = 0; i < M; ++i) {
                if (!lap_has_data[i]) continue;
                if (std::abs(x_sol[i]) > opt.max_correction_turns) {
                    x_sol[i] = std::clamp(x_sol[i], -opt.max_correction_turns, opt.max_correction_turns);
                    ++out.tail_nodes_clamped;
                }
            }
            if (out.tail_nodes_clamped > 0) out.damped = true;
            measure_scroll_bounds(min_val, max_val, max_abs, max_grad_mm, max_slope);
        }

        double err_after_sq = 0.0;
        std::vector<double> signed_corrs, abs_corrs, oa_corrs;
        signed_corrs.reserve(active_nodes.size());
        abs_corrs.reserve(active_nodes.size());
        std::size_t oa_gt_half = 0;
        for (std::size_t i : active_nodes) {
            const double dp = x_sol[i];
            signed_corrs.push_back(dp);
            abs_corrs.push_back(std::abs(dp));
            if (is_open_anchor[i]) {
                oa_corrs.push_back(dp);
                if (std::abs(dp) > 0.5) ++oa_gt_half;
            }
            const double ea = wrap_half_turn(phi_drv[i] - turn.phase - dp);
            err_after_sq += w_drv[i] * ea * ea;
        }
        if (!oa_corrs.empty()) {
            out.open_anchor_dp_median = percentile(oa_corrs, 0.5);
            out.open_anchor_dp_p05 = percentile(oa_corrs, 0.05);
            out.open_anchor_dp_p95 = percentile(oa_corrs, 0.95);
            out.open_anchor_abs_gt_half_frac =
                static_cast<double>(oa_gt_half) / static_cast<double>(oa_corrs.size());
        }
        if (!resolved_anchors.empty()) {
            double a_sq = 0.0;
            for (const auto& ra : resolved_anchors) {
                const double dp_i = sidx.eval(ra.xyz, ra.w_a);
                const double r = (ra.L_raw - dp_i) - ra.target_level;
                a_sq += r * r;
            }
            out.anchor_integer_residual_rms =
                std::sqrt(a_sq / static_cast<double>(resolved_anchors.size()));
        }
        out.wrapped_error_after_rms = std::sqrt(err_after_sq / w_drv_sum);
        out.correction_turns_median = percentile(signed_corrs, 0.5);
        out.correction_turns_p95_abs = percentile(abs_corrs, 0.95);
        out.correction_turns_max_abs = max_abs;
        out.max_grad_turns_per_mm = max_grad_mm;
        out.max_slope_ratio = max_slope;
        return out;
    }

    // =========================================================================
    // Cartesian 3D coarse lattice path (default, backward-compatible)
    // =========================================================================
    const double span_x = static_cast<double>(full_field_shape[2] - 1) * field_geo.spacing[0];
    const double span_y = static_cast<double>(full_field_shape[1] - 1) * field_geo.spacing[1];
    double eff_sp_x = opt.lattice_spacing_xyz_um ? (*opt.lattice_spacing_xyz_um)[0] : opt.lattice_spacing_um;
    double eff_sp_y = opt.lattice_spacing_xyz_um ? (*opt.lattice_spacing_xyz_um)[1] : opt.lattice_spacing_um;
    double eff_sp_z = opt.lattice_spacing_xyz_um ? (*opt.lattice_spacing_xyz_um)[2] : opt.lattice_spacing_um;
    std::size_t gx = 2, gy = 2, gz = 2;
    auto recompute_dims = [&]() {
        gx = std::max<std::size_t>(2, static_cast<std::size_t>(std::ceil(span_x / eff_sp_x)));
        gy = std::max<std::size_t>(2, static_cast<std::size_t>(std::ceil(span_y / eff_sp_y)));
        gz = std::max<std::size_t>(2, static_cast<std::size_t>(std::ceil(span_z / eff_sp_z)));
    };
    recompute_dims();
    while (gz > 2 || gy > 2 || gx > 2) {
        const double n_est = static_cast<double>(gz) * static_cast<double>(gy) * static_cast<double>(gx);
        if (n_est <= static_cast<double>(opt.max_lattice_nodes)) break;
        eff_sp_x *= 1.15;
        eff_sp_y *= 1.15;
        eff_sp_z *= 1.15;
        recompute_dims();
    }
    const double eff_sp_ref = std::cbrt(eff_sp_x * eff_sp_y * eff_sp_z);
    const std::size_t N = gz * gy * gx;
    const double sp_x = span_x / static_cast<double>(gx);
    const double sp_y = span_y / static_cast<double>(gy);
    const double sp_z = span_z / static_cast<double>(gz);
    out.geometry.origin = {
        field_geo.origin[0] + 0.5 * sp_x,
        field_geo.origin[1] + 0.5 * sp_y,
        z_orig + 0.5 * sp_z,
    };
    out.geometry.spacing = {sp_x, sp_y, sp_z};
    out.delta_phi = {{gz, gy, gx}, std::vector<double>(N, 0.0), "<f8"};
    out.anchor_mask = {{gz, gy, gx}, std::vector<double>(N, 0.0), "|u1"};

    auto node_pos = [&](std::size_t iz, std::size_t iy, std::size_t ix) noexcept -> Vec {
        return {
            out.geometry.origin[0] + static_cast<double>(ix) * out.geometry.spacing[0],
            out.geometry.origin[1] + static_cast<double>(iy) * out.geometry.spacing[1],
            out.geometry.origin[2] + static_cast<double>(iz) * out.geometry.spacing[2],
        };
    };

    std::vector<CandNode> cands;
    cands.reserve(N);
    const bool filter_band = (has_band_filter &&
                              ((coarse_filter != nullptr && coarse_geo != nullptr) ||
                               resident_field != nullptr));
    double cf_x_hi = 0.0, cf_y_hi = 0.0, cf_z_hi = 0.0;
    if (coarse_filter && coarse_geo && coarse_filter->shape.size() == 3) {
        cf_x_hi = coarse_geo->origin[0] + static_cast<double>(coarse_filter->shape[2] - 1) * coarse_geo->spacing[0];
        cf_y_hi = coarse_geo->origin[1] + static_cast<double>(coarse_filter->shape[1] - 1) * coarse_geo->spacing[1];
        cf_z_hi = coarse_geo->origin[2] + static_cast<double>(coarse_filter->shape[0] - 1) * coarse_geo->spacing[2];
    }
    for (std::size_t iz = 0; iz < gz; ++iz) {
        for (std::size_t iy = 0; iy < gy; ++iy) {
            for (std::size_t ix = 0; ix < gx; ++ix) {
                const Vec p = node_pos(iz, iy, ix);
                const Vec ax = umbilicus_at(turn.umbilicus, p[2]);
                if (std::hypot(p[0] - ax[0], p[1] - ax[1]) < r_min_axis) continue;
                if (filter_band) {
                    double ws = 0.0;
                    bool ok_s = false;
                    if (coarse_filter && coarse_geo) {
                        const Vec pc{
                            std::clamp(p[0], coarse_geo->origin[0], cf_x_hi),
                            std::clamp(p[1], coarse_geo->origin[1], cf_y_hi),
                            std::clamp(p[2], coarse_geo->origin[2], cf_z_hi),
                        };
                        ok_s = sample_field_only(*coarse_filter, *coarse_geo, pc, ws);
                    } else if (resident_field) {
                        ok_s = sample_field_only(*resident_field, field_geo, p, ws);
                        ws /= sheet_step;
                    }
                    if (!ok_s) continue;
                    const double lv = ws - static_cast<double>(turn.h) * (turn_angle_raw(p, turn.umbilicus) / kTau);
                    if (!(std::isfinite(lv) && lv >= lb_lo && lv <= lb_hi)) continue;
                }
                const std::size_t nid = (iz * gy + iy) * gx + ix;
                cands.push_back({nid, iz, iy, ix, p, ct_morton(p)});
            }
        }
    }
    out.level_band = has_band_filter ? std::optional<std::pair<double, double>>(std::make_pair(lb_lo, lb_hi))
                                     : std::nullopt;
    out.z_range = std::make_pair(z_lo, z_hi);
    if (cands.empty() && opt.anchors.empty()) return out;
    std::sort(cands.begin(), cands.end(), [](const CandNode& a, const CandNode& b) {
        return a.morton != b.morton ? (a.morton < b.morton) : (a.nid < b.nid);
    });

    if (has_band_filter && !filter_band) {
        const double max_f_sp = std::max({field_geo.spacing[0], field_geo.spacing[1], field_geo.spacing[2]});
        if (!resident_field && field_cache) {
            std::vector<Vec> pos;
            pos.reserve(cands.size());
            for (const auto& cn : cands) pos.push_back(cn.pos);
            prefetch_for_positions(field_cache, field_geo, pos, max_f_sp);
        }
        std::vector<std::uint8_t> keep(cands.size(), 0);
        detail::parallel_chunks(cands.size(), 256, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
            BrickSampler::ReaderState f_st;
            for (std::size_t ci = beg; ci < end; ++ci) {
                double w0 = 0.0;
                const Vec& p0 = cands[ci].pos;
                if (!field_sampler.sample(p0, f_st, w0) || !std::isfinite(w0)) continue;
                const double lv0 = w0 / sheet_step -
                                   static_cast<double>(turn.h) * (turn_angle_raw(p0, turn.umbilicus) / kTau);
                if (std::isfinite(lv0) && lv0 >= lb_lo && lv0 <= lb_hi) keep[ci] = 1;
            }
        });
        std::vector<CandNode> filtered;
        filtered.reserve(cands.size());
        for (std::size_t ci = 0; ci < cands.size(); ++ci) {
            if (keep[ci]) filtered.push_back(cands[ci]);
        }
        cands = std::move(filtered);
        if (cands.empty() && opt.anchors.empty()) return out;
    }

    std::vector<ProbeResult> probes;
    std::vector<double> w_drv, phi_drv, drv_r2s;
    std::vector<std::uint8_t> is_open_anchor;
    run_probes_and_weights(cands, N, probes, w_drv, phi_drv, drv_r2s, is_open_anchor);

    // 4b. Inject explicit external 3D geometric anchor constraints independent of ink.
    struct ResolvedAnchor {
        Vec xyz;
        double L_raw = 0.0;
        double target_level = 0.0;
        double weight = 1.0;
        std::size_t nid = 0;
    };
    std::vector<ResolvedAnchor> resolved_anchors;
    std::vector<double> ext_dp_sum(N, 0.0), ext_w_sum(N, 0.0);
    if (!opt.anchors.empty()) {
        if (!resident_field && field_cache) {
            std::vector<Vec> apos;
            apos.reserve(opt.anchors.size());
            for (const auto& a : opt.anchors) apos.push_back(a.xyz);
            const double max_f_sp = std::max({field_geo.spacing[0], field_geo.spacing[1], field_geo.spacing[2]});
            prefetch_for_positions(field_cache, field_geo, apos, max_f_sp);
        }
        BrickSampler::ReaderState af_st;
        const double max_lat_sp = std::max({sp_x, sp_y, sp_z});
        for (const auto& a : opt.anchors) {
            double w_a = 0.0;
            if (!field_sampler.sample(a.xyz, af_st, w_a) || !std::isfinite(w_a)) continue;
            const double L_raw_a = w_a / sheet_step -
                                   static_cast<double>(turn.h) * (turn_angle_raw(a.xyz, turn.umbilicus) / kTau);
            if (!std::isfinite(L_raw_a)) continue;
            const double dp_target = L_raw_a - a.target_level;
            if (!std::isfinite(dp_target)) continue;

            const std::ptrdiff_t bx = static_cast<std::ptrdiff_t>(
                std::round((a.xyz[0] - out.geometry.origin[0]) / std::max(sp_x, 1e-12)));
            const std::ptrdiff_t by = static_cast<std::ptrdiff_t>(
                std::round((a.xyz[1] - out.geometry.origin[1]) / std::max(sp_y, 1e-12)));
            const std::ptrdiff_t bz = static_cast<std::ptrdiff_t>(
                std::round((a.xyz[2] - out.geometry.origin[2]) / std::max(sp_z, 1e-12)));
            bool found_active = false;
            double best_act_d = 2.5 * max_lat_sp;
            std::size_t best_act = 0;
            bool found_any = false;
            double best_any_d = 1.5 * max_lat_sp;
            std::size_t best_any = 0;
            for (std::ptrdiff_t dz = -1; dz <= 1; ++dz) {
                const std::ptrdiff_t iz_i = bz + dz;
                if (iz_i < 0 || iz_i >= static_cast<std::ptrdiff_t>(gz)) continue;
                for (std::ptrdiff_t dy = -1; dy <= 1; ++dy) {
                    const std::ptrdiff_t iy_i = by + dy;
                    if (iy_i < 0 || iy_i >= static_cast<std::ptrdiff_t>(gy)) continue;
                    for (std::ptrdiff_t dx = -1; dx <= 1; ++dx) {
                        const std::ptrdiff_t ix_i = bx + dx;
                        if (ix_i < 0 || ix_i >= static_cast<std::ptrdiff_t>(gx)) continue;
                        const std::size_t nid = (static_cast<std::size_t>(iz_i) * gy +
                                                 static_cast<std::size_t>(iy_i)) * gx +
                                                static_cast<std::size_t>(ix_i);
                        const Vec np = node_pos(static_cast<std::size_t>(iz_i),
                                                static_cast<std::size_t>(iy_i),
                                                static_cast<std::size_t>(ix_i));
                        const double d = std::hypot(np[0] - a.xyz[0],
                                                    std::hypot(np[1] - a.xyz[1], np[2] - a.xyz[2]));
                        if (w_drv[nid] > 0.0 && d <= best_act_d) {
                            best_act_d = d;
                            best_act = nid;
                            found_active = true;
                        }
                        if (d <= best_any_d) {
                            best_any_d = d;
                            best_any = nid;
                            found_any = true;
                        }
                    }
                }
            }
            if (!found_active && !found_any) continue;
            const std::size_t nid = found_active ? best_act : best_any;
            if (!found_active) {
                w_drv[nid] = std::max(w_drv[nid], a.weight);
                phi_drv[nid] = wrap_half_turn(dp_target + turn.phase);
                drv_r2s.push_back(1.0);
            }
            ext_dp_sum[nid] += a.weight * dp_target;
            ext_w_sum[nid] += a.weight;
            resolved_anchors.push_back({a.xyz, L_raw_a, a.target_level, a.weight, nid});
            ++out.anchors_external;
        }
    }

    std::vector<std::size_t> active_nodes;
    active_nodes.reserve(N);
    double w_drv_sum = 0.0;
    double err_before_sq = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        if (!(w_drv[i] > 0.0)) continue;
        active_nodes.push_back(i);
        w_drv_sum += w_drv[i];
        const double e0 = wrap_half_turn(phi_drv[i] - turn.phase);
        err_before_sq += w_drv[i] * e0 * e0;
    }
    out.probes_accepted = active_nodes.size();
    if (!drv_r2s.empty()) out.coherence_r2_median = percentile(drv_r2s, 0.5);
    if (out.probes_accepted == 0 || !(w_drv_sum > 1e-12)) return out;
    out.wrapped_error_before_rms = std::sqrt(err_before_sq / w_drv_sum);

    // 5. Stage 1: Deterministic quality-guided Prim MST phase unwrapping over active nodes
    //    (26-neighbors + 2-hop axial bridges; anchor-first seeding & tangential preference).
    struct MstEdge {
        double q;
        std::size_t u;
        std::size_t v;
        bool operator<(const MstEdge& o) const noexcept {
            if (q != o.q) return q < o.q;
            if (u != o.u) return u > o.u;
            return v > o.v;
        }
    };
    std::vector<std::size_t> seed_order = active_nodes;
    std::sort(seed_order.begin(), seed_order.end(), [&](std::size_t a, std::size_t b) {
        const bool ea = (ext_w_sum[a] > 0.0), eb = (ext_w_sum[b] > 0.0);
        if (ea != eb) return ea;
        if (is_open_anchor[a] != is_open_anchor[b]) return is_open_anchor[a] > is_open_anchor[b];
        return w_drv[a] != w_drv[b] ? (w_drv[a] > w_drv[b]) : (a < b);
    });
    std::vector<std::uint8_t> unw_vis(N, 0);
    std::vector<double> u_target(N, 0.0);
    std::vector<std::vector<std::size_t>> comp_lists;
    std::vector<double> comp_weights;
    std::vector<std::uint8_t> comp_anchored;
    std::vector<std::uint8_t> comp_has_ext;
    std::priority_queue<MstEdge> pq;

    // Count unique undirected active MST edges vetoed by eff_max_edge_dphi (u < v).
    for (std::size_t u : active_nodes) {
        const std::size_t iz = u / (gy * gx);
        const std::size_t rem = u % (gy * gx);
        const std::size_t iy = rem / gx;
        const std::size_t ix = rem % gx;
        auto check_veto = [&](std::ptrdiff_t dz, std::ptrdiff_t dy, std::ptrdiff_t dx) {
            const std::ptrdiff_t nz_i = static_cast<std::ptrdiff_t>(iz) + dz;
            const std::ptrdiff_t ny_i = static_cast<std::ptrdiff_t>(iy) + dy;
            const std::ptrdiff_t nx_i = static_cast<std::ptrdiff_t>(ix) + dx;
            if (nz_i < 0 || ny_i < 0 || nx_i < 0 ||
                nz_i >= static_cast<std::ptrdiff_t>(gz) ||
                ny_i >= static_cast<std::ptrdiff_t>(gy) ||
                nx_i >= static_cast<std::ptrdiff_t>(gx)) {
                return;
            }
            const std::size_t v = (static_cast<std::size_t>(nz_i) * gy +
                                   static_cast<std::size_t>(ny_i)) * gx +
                                  static_cast<std::size_t>(nx_i);
            if (v > u && w_drv[v] > 0.0 &&
                std::abs(wrap_half_turn(phi_drv[v] - phi_drv[u])) > eff_max_edge_dphi) {
                ++out.mst_edges_rejected_dphi;
            }
        };
        for (std::ptrdiff_t dz = -1; dz <= 1; ++dz) {
            for (std::ptrdiff_t dy = -1; dy <= 1; ++dy) {
                for (std::ptrdiff_t dx = -1; dx <= 1; ++dx) {
                    if (dz == 0 && dy == 0 && dx == 0) continue;
                    check_veto(dz, dy, dx);
                }
            }
        }
        check_veto(2, 0, 0);
        check_veto(0, 2, 0);
        check_veto(0, 0, 2);
    }

    auto radial_coupling = [&](std::size_t u, std::size_t v, const Vec& e_hat) noexcept -> double {
        if (eff_rad_scale >= 1.0) return 1.0;
        const bool hu = (probes[u].loc_pitch > 0.0);
        const bool hv = (probes[v].loc_pitch > 0.0);
        double cos_r = 0.0;
        if (hu && hv) {
            cos_r = 0.5 * (std::abs(dot(probes[u].g_hat, e_hat)) +
                           std::abs(dot(probes[v].g_hat, e_hat)));
        } else if (hu) {
            cos_r = std::abs(dot(probes[u].g_hat, e_hat));
        } else if (hv) {
            cos_r = std::abs(dot(probes[v].g_hat, e_hat));
        } else {
            return 1.0;
        }
        const double c2 = std::min(1.0, cos_r * cos_r);
        return (1.0 - c2) + eff_rad_scale * c2;
    };

    auto push_mst_neighbors = [&](std::size_t u) {
        const std::size_t iz = u / (gy * gx);
        const std::size_t rem = u % (gy * gx);
        const std::size_t iy = rem / gx;
        const std::size_t ix = rem % gx;
        auto try_nb = [&](std::ptrdiff_t dz, std::ptrdiff_t dy, std::ptrdiff_t dx) {
            const std::ptrdiff_t nz_i = static_cast<std::ptrdiff_t>(iz) + dz;
            const std::ptrdiff_t ny_i = static_cast<std::ptrdiff_t>(iy) + dy;
            const std::ptrdiff_t nx_i = static_cast<std::ptrdiff_t>(ix) + dx;
            if (nz_i < 0 || ny_i < 0 || nx_i < 0 ||
                nz_i >= static_cast<std::ptrdiff_t>(gz) ||
                ny_i >= static_cast<std::ptrdiff_t>(gy) ||
                nx_i >= static_cast<std::ptrdiff_t>(gx)) {
                return;
            }
            const std::size_t v = (static_cast<std::size_t>(nz_i) * gy +
                                   static_cast<std::size_t>(ny_i)) * gx +
                                  static_cast<std::size_t>(nx_i);
            if (unw_vis[v] || !(w_drv[v] > 0.0)) return;
            const double dphi = wrap_half_turn(phi_drv[v] - phi_drv[u]);
            if (std::abs(dphi) > eff_max_edge_dphi) return;
            const double dpx = static_cast<double>(dx) * sp_x;
            const double dpy = static_cast<double>(dy) * sp_y;
            const double dpz = static_cast<double>(dz) * sp_z;
            const double phys_d = std::hypot(dpx, std::hypot(dpy, dpz));
            const double dist = std::max(phys_d / std::max(eff_sp_ref, 1e-6), 1e-3);
            const Vec e_hat = (phys_d > 1e-12) ? Vec{dpx / phys_d, dpy / phys_d, dpz / phys_d} : Vec{1.0, 0.0, 0.0};
            const double aniso = radial_coupling(u, v, e_hat);
            const double q = aniso * std::min(w_drv[u], w_drv[v]) / ((1.0 + 4.0 * dphi * dphi) * dist);
            pq.push({q, u, v});
        };
        for (std::ptrdiff_t dz = -1; dz <= 1; ++dz) {
            for (std::ptrdiff_t dy = -1; dy <= 1; ++dy) {
                for (std::ptrdiff_t dx = -1; dx <= 1; ++dx) {
                    if (dz == 0 && dy == 0 && dx == 0) continue;
                    try_nb(dz, dy, dx);
                }
            }
        }
        try_nb(-2, 0, 0); try_nb(2, 0, 0);
        try_nb(0, -2, 0); try_nb(0, 2, 0);
        try_nb(0, 0, -2); try_nb(0, 0, 2);
    };

    std::size_t unanchored_probes = 0;
    for (std::size_t seed : seed_order) {
        if (unw_vis[seed]) continue;
        ++out.components;
        std::vector<std::size_t> comp_nodes;
        unw_vis[seed] = 1;
        u_target[seed] = wrap_half_turn(phi_drv[seed] - turn.phase);
        comp_nodes.push_back(seed);
        push_mst_neighbors(seed);
        while (!pq.empty()) {
            const MstEdge e = pq.top();
            pq.pop();
            if (unw_vis[e.v]) continue;
            unw_vis[e.v] = 1;
            u_target[e.v] = u_target[e.u] + wrap_half_turn(phi_drv[e.v] - phi_drv[e.u]);
            comp_nodes.push_back(e.v);
            push_mst_neighbors(e.v);
        }
        // Resolve explicit integer turn shift m_c: external anchors > open-sheet anchors > weighted mean.
        double cw = 0.0, cm = 0.0;
        double ext_cw = 0.0, ext_diff_sum = 0.0;
        double cw_a = 0.0, cm_a = 0.0;
        for (std::size_t idx : comp_nodes) {
            cw += w_drv[idx];
            cm += w_drv[idx] * u_target[idx];
            if (ext_w_sum[idx] > 0.0) {
                ext_cw += ext_w_sum[idx];
                ext_diff_sum += ext_w_sum[idx] * ((ext_dp_sum[idx] / ext_w_sum[idx]) - u_target[idx]);
            }
            if (is_open_anchor[idx]) {
                cw_a += w_drv[idx];
                cm_a += w_drv[idx] * u_target[idx];
            }
        }
        bool is_anch = false;
        bool has_ext = false;
        if (ext_cw > 0.0) {
            const double m_c = std::round(ext_diff_sum / ext_cw);
            if (m_c != 0.0) {
                for (std::size_t idx : comp_nodes) u_target[idx] += m_c;
            }
            is_anch = true;
            has_ext = true;
        } else if (cw_a > 1e-12) {
            const double int_shift = std::round(cm_a / cw_a);
            if (int_shift != 0.0) {
                for (std::size_t idx : comp_nodes) u_target[idx] -= int_shift;
            }
            is_anch = true;
        } else if (cw > 1e-12) {
            const double int_shift = std::round(cm / cw);
            if (int_shift != 0.0) {
                for (std::size_t idx : comp_nodes) u_target[idx] -= int_shift;
            }
        }
        if (is_anch) {
            ++out.anchored_components;
        } else {
            ++out.unanchored_components;
            unanchored_probes += comp_nodes.size();
        }
        for (std::size_t idx : comp_nodes) {
            if (ext_w_sum[idx] > 0.0 || is_open_anchor[idx]) out.anchor_mask.data[idx] = 3.0;
            else out.anchor_mask.data[idx] = is_anch ? 2.0 : 1.0;
        }
        comp_lists.push_back(std::move(comp_nodes));
        comp_weights.push_back(cw);
        comp_anchored.push_back(is_anch ? 1 : 0);
        comp_has_ext.push_back(has_ext ? 1 : 0);
    }
    if (out.probes_accepted > 0) {
        out.unanchored_probe_fraction =
            static_cast<double>(unanchored_probes) / static_cast<double>(out.probes_accepted);
    }
    if (opt.unanchored_policy == "fail" && out.unanchored_components > 0) {
        throw std::runtime_error(
            "phase_calibration: unanchored component(s) without physical anchor: " +
            std::to_string(out.unanchored_components));
    }
    if (opt.unanchored_policy == "zero" && out.unanchored_components > 0) {
        for (std::size_t c = 0; c < comp_lists.size(); ++c) {
            if (comp_anchored[c]) continue;
            for (std::size_t idx : comp_lists[c]) w_drv[idx] = 0.0;
        }
        active_nodes.clear();
        w_drv_sum = 0.0;
        err_before_sq = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
            if (!(w_drv[i] > 0.0)) continue;
            active_nodes.push_back(i);
            w_drv_sum += w_drv[i];
            const double e0 = wrap_half_turn(phi_drv[i] - turn.phase);
            err_before_sq += w_drv[i] * e0 * e0;
        }
        out.probes_accepted = active_nodes.size();
        if (active_nodes.empty() || !(w_drv_sum > 1e-12)) {
            out.wrapped_error_before_rms = 0.0;
            out.wrapped_error_after_rms = 0.0;
            return out;
        }
        out.wrapped_error_before_rms = std::sqrt(err_before_sq / w_drv_sum);
    }

    // 6. Stage 2: Globally smooth anisotropic 3D Weighted Huber-IRLS field solve via Jacobi-PCG.
    const double sx_w = std::clamp((eff_sp_ref / std::max(out.geometry.spacing[0], 1e-6)) *
                                       (eff_sp_ref / std::max(out.geometry.spacing[0], 1e-6)),
                                   0.05, 20.0);
    const double sy_w = std::clamp((eff_sp_ref / std::max(out.geometry.spacing[1], 1e-6)) *
                                       (eff_sp_ref / std::max(out.geometry.spacing[1], 1e-6)),
                                   0.05, 20.0);
    const double sz_w = std::clamp((eff_sp_ref / std::max(out.geometry.spacing[2], 1e-6)) *
                                       (eff_sp_ref / std::max(out.geometry.spacing[2], 1e-6)),
                                   0.05, 20.0);
    const std::size_t plane = gy * gx;
    std::vector<double> ex_w(N, 0.0), ey_w(N, 0.0), ez_w(N, 0.0);
    {
        const bool par_e = (N >= 4096);
        auto fill_edges = [&](std::size_t zb, std::size_t ze) {
            for (std::size_t iz = zb; iz < ze; ++iz) {
                const std::size_t z_off = iz * plane;
                for (std::size_t iy = 0; iy < gy; ++iy) {
                    const std::size_t row = z_off + iy * gx;
                    for (std::size_t ix = 0; ix < gx; ++ix) {
                        const std::size_t i = row + ix;
                        if (ix + 1 < gx) ex_w[i] = sx_w * radial_coupling(i, i + 1, {1.0, 0.0, 0.0});
                        if (iy + 1 < gy) ey_w[i] = sy_w * radial_coupling(i, i + gx, {0.0, 1.0, 0.0});
                        if (iz + 1 < gz) ez_w[i] = sz_w * radial_coupling(i, i + plane, {0.0, 0.0, 1.0});
                    }
                }
            }
        };
        if (par_e) {
            detail::parallel_chunks(gz, 2, [&](std::size_t, std::size_t, std::size_t zb, std::size_t ze) {
                fill_edges(zb, ze);
            });
        } else {
            fill_edges(0, gz);
        }
    }
    constexpr double kAnchor = 1e-6;

    std::vector<double>& x_sol = out.delta_phi.data;
    std::vector<double> w_eff(N, 0.0), rhs(N, 0.0), inv_diag(N, 1.0);
    std::vector<double> r_vec(N, 0.0), z_vec(N, 0.0), p_vec(N, 0.0), ap_vec(N, 0.0);
    std::vector<double> u_cur = u_target;

    auto solve_spd_pcg = [&](double lam_smooth, std::size_t max_iters) {
        const bool par = (N >= 4096);
        auto run_z = [&](auto&& fn) {
            if (par) {
                detail::parallel_chunks(gz, 2, [&](std::size_t, std::size_t, std::size_t zb, std::size_t ze) {
                    fn(zb, ze);
                });
            } else {
                fn(0, gz);
            }
        };
        auto apply_A = [&](const std::vector<double>& v, std::vector<double>& out_v) {
            run_z([&](std::size_t zb, std::size_t ze) {
                for (std::size_t iz = zb; iz < ze; ++iz) {
                    const std::size_t z_off = iz * plane;
                    for (std::size_t iy = 0; iy < gy; ++iy) {
                        const std::size_t row = z_off + iy * gx;
                        for (std::size_t ix = 0; ix < gx; ++ix) {
                            const std::size_t i = row + ix;
                            const double vi = v[i];
                            double lap = 0.0;
                            if (ix > 0) lap += ex_w[i - 1] * (vi - v[i - 1]);
                            if (ix + 1 < gx) lap += ex_w[i] * (vi - v[i + 1]);
                            if (iy > 0) lap += ey_w[i - gx] * (vi - v[i - gx]);
                            if (iy + 1 < gy) lap += ey_w[i] * (vi - v[i + gx]);
                            if (iz > 0) lap += ez_w[i - plane] * (vi - v[i - plane]);
                            if (iz + 1 < gz) lap += ez_w[i] * (vi - v[i + plane]);
                            out_v[i] = (w_eff[i] + kAnchor) * vi + lam_smooth * lap;
                        }
                    }
                }
            });
        };

        run_z([&](std::size_t zb, std::size_t ze) {
            for (std::size_t iz = zb; iz < ze; ++iz) {
                const std::size_t z_off = iz * plane;
                for (std::size_t iy = 0; iy < gy; ++iy) {
                    const std::size_t row = z_off + iy * gx;
                    for (std::size_t ix = 0; ix < gx; ++ix) {
                        const std::size_t i = row + ix;
                        const double w_sum =
                            ((ix > 0) ? ex_w[i - 1] : 0.0) + ((ix + 1 < gx) ? ex_w[i] : 0.0) +
                            ((iy > 0) ? ey_w[i - gx] : 0.0) + ((iy + 1 < gy) ? ey_w[i] : 0.0) +
                            ((iz > 0) ? ez_w[i - plane] : 0.0) + ((iz + 1 < gz) ? ez_w[i] : 0.0);
                        const double diag = w_eff[i] + kAnchor + lam_smooth * w_sum;
                        inv_diag[i] = (diag > 1e-18) ? (1.0 / diag) : 1.0;
                    }
                }
            }
        });

        apply_A(x_sol, ap_vec);
        double b_norm2 = 0.0;
        double rz_old = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
            r_vec[i] = rhs[i] - ap_vec[i];
            z_vec[i] = inv_diag[i] * r_vec[i];
            p_vec[i] = z_vec[i];
            b_norm2 += rhs[i] * rhs[i];
            rz_old += r_vec[i] * z_vec[i];
        }
        const double tol2 = 1e-14 * std::max(b_norm2, 1.0);
        if (rz_old <= 1e-30) return;

        for (std::size_t it = 0; it < max_iters; ++it) {
            apply_A(p_vec, ap_vec);
            double pAp = 0.0;
            for (std::size_t i = 0; i < N; ++i) pAp += p_vec[i] * ap_vec[i];
            if (!(pAp > 1e-30)) break;
            const double alpha = rz_old / pAp;
            double r_norm2 = 0.0;
            double rz_new = 0.0;
            for (std::size_t i = 0; i < N; ++i) {
                x_sol[i] += alpha * p_vec[i];
                r_vec[i] -= alpha * ap_vec[i];
                z_vec[i] = inv_diag[i] * r_vec[i];
                r_norm2 += r_vec[i] * r_vec[i];
                rz_new += r_vec[i] * z_vec[i];
            }
            if (r_norm2 <= tol2 || rz_new <= 1e-30) break;
            const double beta = rz_new / rz_old;
            for (std::size_t i = 0; i < N; ++i) p_vec[i] = z_vec[i] + beta * p_vec[i];
            rz_old = rz_new;
        }
    };

    const std::size_t pcg_budget = std::max<std::size_t>(600, 6 * (gx + gy + gz));

    // When multiple disconnected MST components exist, align non-externally-anchored secondary
    // components by a rigid integer shift to the harmonic extension of all anchored components
    // jointly (or the dominant component when none are anchored) before joint IRLS.
    if (comp_lists.size() > 1 && opt.unanchored_policy != "zero") {
        std::size_t main_c = 0;
        for (std::size_t c = 1; c < comp_lists.size(); ++c) {
            if (comp_weights[c] > comp_weights[main_c]) main_c = c;
        }
        std::fill(w_eff.begin(), w_eff.end(), 0.0);
        std::fill(rhs.begin(), rhs.end(), 0.0);
        const bool use_anchored_seed = (out.anchored_components > 0);
        for (std::size_t c = 0; c < comp_lists.size(); ++c) {
            const bool is_ref = use_anchored_seed ? (comp_anchored[c] != 0) : (c == main_c);
            if (!is_ref) continue;
            for (std::size_t i : comp_lists[c]) {
                if (w_drv[i] > 0.0) {
                    w_eff[i] = w_drv[i];
                    rhs[i] = w_drv[i] * u_cur[i];
                }
                if (ext_w_sum[i] > 0.0) {
                    w_eff[i] += 25.0 * ext_w_sum[i];
                    rhs[i] += 25.0 * ext_dp_sum[i];
                }
            }
        }
        solve_spd_pcg(std::max(opt.smoothness, 1.0), pcg_budget);
        for (std::size_t c = 0; c < comp_lists.size(); ++c) {
            const bool is_ref = use_anchored_seed ? (comp_anchored[c] != 0) : (c == main_c);
            if (is_ref || comp_has_ext[c] || !(comp_weights[c] > 1e-12)) continue;
            double diff_sum = 0.0;
            for (std::size_t i : comp_lists[c]) diff_sum += w_drv[i] * (x_sol[i] - u_cur[i]);
            const double int_shift = std::round(diff_sum / comp_weights[c]);
            if (int_shift != 0.0) {
                for (std::size_t i : comp_lists[c]) u_cur[i] += int_shift;
            }
        }
        std::fill(x_sol.begin(), x_sol.end(), 0.0);
    }

    // Record Stage-1 unwrapped target diagnostics (after component extrapolation).
    {
        double umin = std::numeric_limits<double>::infinity();
        double umax = -std::numeric_limits<double>::infinity();
        std::size_t uout = 0;
        for (std::size_t i : active_nodes) {
            umin = std::min(umin, u_cur[i]);
            umax = std::max(umax, u_cur[i]);
            if (std::abs(u_cur[i]) > opt.max_correction_turns) ++uout;
        }
        out.unwrapped_min = std::isfinite(umin) ? umin : 0.0;
        out.unwrapped_max = std::isfinite(umax) ? umax : 0.0;
        out.unwrapped_outside_limit_nodes = uout;
    }

    for (std::size_t it = 0; it < opt.irls_iterations; ++it) {
        std::fill(w_eff.begin(), w_eff.end(), 0.0);
        std::fill(rhs.begin(), rhs.end(), 0.0);
        for (std::size_t i : active_nodes) {
            if (it > 0 && ext_w_sum[i] == 0.0 && !is_open_anchor[i]) {
                // Only snap an isolated MST branch slip when the smooth field already agrees
                // closely with the wrapped probe (|w_err| < 0.20 turns) while differing from
                // the old branch by an integer turn; never collapse attenuated wave peaks or
                // shift externally anchored or open-sheet anchor nodes.
                const double w_err = wrap_half_turn(phi_drv[i] - turn.phase - x_sol[i]);
                const double u_cand = x_sol[i] + w_err;
                const double int_jump = std::round(u_cand - u_cur[i]);
                if (int_jump != 0.0 && std::abs(w_err) < 0.20 &&
                    std::abs(x_sol[i] - u_cur[i]) > 0.70) {
                    u_cur[i] = u_cand;
                    ++out.irls_int_jumps;
                }
            }
            const double res = (it == 0) ? 0.0 : std::abs(x_sol[i] - u_cur[i]);
            const double hw = (res <= opt.huber_turns) ? 1.0 : (opt.huber_turns / res);
            w_eff[i] = w_drv[i] * hw;
            rhs[i] = w_eff[i] * u_cur[i];
            if (ext_w_sum[i] > 0.0) {
                w_eff[i] += 25.0 * ext_w_sum[i];
                rhs[i] += 25.0 * ext_dp_sum[i];
            }
        }
        solve_spd_pcg(opt.smoothness, pcg_budget);
    }

    {
        double irls_err_sq = 0.0;
        for (std::size_t i : active_nodes) {
            const double ea = wrap_half_turn(phi_drv[i] - turn.phase - x_sol[i]);
            irls_err_sq += w_drv[i] * ea * ea;
        }
        out.irls_wrapped_error_rms = std::sqrt(irls_err_sq / w_drv_sum);
    }

    // Align global constant phase offset modulo 1 when no external anchors fix the integer branch;
    // pick round(weighted mean) over anchored active nodes (or all active nodes) unless minimax
    // centering both restores feasibility within max_correction_turns and stays near the center.
    auto recenter_global = [&]() {
        if (out.anchors_external > 0) return;
        double s_sin = 0.0, s_cos = 0.0;
        for (std::size_t i : active_nodes) {
            const double r = wrap_half_turn(phi_drv[i] - turn.phase - x_sol[i]);
            s_sin += w_drv[i] * std::sin(kTau * r);
            s_cos += w_drv[i] * std::cos(kTau * r);
        }
        const double r_bar = std::atan2(s_sin, s_cos) / kTau;
        double center_dp = 0.0, mean_w = 0.0;
        for (std::size_t i : active_nodes) {
            if (!is_open_anchor[i]) continue;
            center_dp += w_drv[i] * (x_sol[i] + r_bar);
            mean_w += w_drv[i];
        }
        if (!(mean_w > 1e-12)) {
            center_dp = 0.0;
            for (std::size_t i : active_nodes) center_dp += w_drv[i] * (x_sol[i] + r_bar);
            center_dp /= w_drv_sum;
        } else {
            center_dp /= mean_w;
        }
        double min_v = std::numeric_limits<double>::infinity();
        double max_v = -std::numeric_limits<double>::infinity();
        for (double v : x_sol) {
            const double vr = v + r_bar;
            min_v = std::min(min_v, vr);
            max_v = std::max(max_v, vr);
        }
        double k_pick = std::round(center_dp);
        const double max_abs_mean = std::max(std::abs(min_v - k_pick), std::abs(max_v - k_pick));
        const double k_mm = std::round(0.5 * (min_v + max_v));
        const double max_abs_mm = std::max(std::abs(min_v - k_mm), std::abs(max_v - k_mm));
        if (max_abs_mean > opt.max_correction_turns &&
            max_abs_mm <= opt.max_correction_turns &&
            std::abs(center_dp - k_mm) <= 0.60) {
            k_pick = k_mm;
        }
        out.recenter_r_bar = r_bar;
        out.recenter_k_pick = k_pick;
        const double shift = r_bar - k_pick;
        if (std::isfinite(shift) && std::abs(shift) > 0.0) {
            for (double& v : x_sol) v += shift;
        }
    };
    recenter_global();

    // 7. Stage 3: Smoothness escalation + hard one-sided trilinear monotonicity & magnitude guard.
    auto measure_bounds = [&](double& out_min_v, double& out_max_v, double& out_max_abs,
                              double& out_max_grad_mm, double& out_max_slope) {
        out_min_v = std::numeric_limits<double>::infinity();
        out_max_v = -std::numeric_limits<double>::infinity();
        out_max_abs = 0.0;
        out_max_grad_mm = 0.0;
        out_max_slope = 0.0;
        const double inv_dx = 1.0 / std::max(out.geometry.spacing[0], 1e-6);
        const double inv_dy = 1.0 / std::max(out.geometry.spacing[1], 1e-6);
        const double inv_dz = 1.0 / std::max(out.geometry.spacing[2], 1e-6);
        for (std::size_t iz = 0; iz < gz; ++iz) {
            for (std::size_t iy = 0; iy < gy; ++iy) {
                for (std::size_t ix = 0; ix < gx; ++ix) {
                    const std::size_t i = iz * plane + iy * gx + ix;
                    const double vi = x_sol[i];
                    out_min_v = std::min(out_min_v, vi);
                    out_max_v = std::max(out_max_v, vi);
                    out_max_abs = std::max(out_max_abs, std::abs(vi));
                    const double dpx_m = (ix > 0) ? ((vi - x_sol[i - 1]) * inv_dx) : 0.0;
                    const double dpx_p = (ix + 1 < gx) ? ((x_sol[i + 1] - vi) * inv_dx) : 0.0;
                    const double dpy_m = (iy > 0) ? ((vi - x_sol[i - gx]) * inv_dy) : 0.0;
                    const double dpy_p = (iy + 1 < gy) ? ((x_sol[i + gx] - vi) * inv_dy) : 0.0;
                    const double dpz_m = (iz > 0) ? ((vi - x_sol[i - plane]) * inv_dz) : 0.0;
                    const double dpz_p = (iz + 1 < gz) ? ((x_sol[i + plane] - vi) * inv_dz) : 0.0;
                    const double gx_max = std::max(std::abs(dpx_m), std::abs(dpx_p));
                    const double gy_max = std::max(std::abs(dpy_m), std::abs(dpy_p));
                    const double gz_max = std::max(std::abs(dpz_m), std::abs(dpz_p));
                    out_max_grad_mm = std::max(out_max_grad_mm,
                                               std::hypot(gx_max, std::hypot(gy_max, gz_max)) * 1000.0);
                    if (probes[i].loc_pitch > 0.0) {
                        const Vec& gh = probes[i].g_hat;
                        const double xs[2] = {dpx_m, dpx_p};
                        const double ys[2] = {dpy_m, dpy_p};
                        const double zs[2] = {dpz_m, dpz_p};
                        double worst_proj = 0.0;
                        for (int sx_i = (ix > 0 ? 0 : 1); sx_i <= (ix + 1 < gx ? 1 : 0); ++sx_i) {
                            for (int sy_i = (iy > 0 ? 0 : 1); sy_i <= (iy + 1 < gy ? 1 : 0); ++sy_i) {
                                for (int sz_i = (iz > 0 ? 0 : 1); sz_i <= (iz + 1 < gz ? 1 : 0); ++sz_i) {
                                    worst_proj = std::max(
                                        worst_proj,
                                        std::abs(xs[sx_i] * gh[0] + ys[sy_i] * gh[1] + zs[sz_i] * gh[2]));
                                }
                            }
                        }
                        out_max_slope = std::max(out_max_slope, worst_proj * probes[i].loc_pitch);
                    }
                }
            }
        }
    };

    double min_val = 0.0, max_val = 0.0, max_abs = 0.0, max_grad_mm = 0.0, max_slope = 0.0;
    measure_bounds(min_val, max_val, max_abs, max_grad_mm, max_slope);
    double lam_esc = opt.smoothness;
    for (int esc = 0; esc < 4 && (max_slope > opt.max_slope_ratio ||
                                  0.5 * (max_val - min_val) > opt.max_correction_turns);
         ++esc) {
        out.damped = true;
        lam_esc *= 2.5;
        solve_spd_pcg(lam_esc, pcg_budget);
        recenter_global();
        measure_bounds(min_val, max_val, max_abs, max_grad_mm, max_slope);
    }
    if (max_slope > opt.max_slope_ratio) {
        out.damped = true;
        double mean_dp = 0.0, mw = 0.0;
        if (out.anchors_external > 0) {
            for (const auto& ra : resolved_anchors) {
                mean_dp += ra.weight * x_sol[ra.nid];
                mw += ra.weight;
            }
        }
        if (mw > 1e-12) {
            mean_dp /= mw;
        } else {
            mean_dp = 0.0;
            for (std::size_t i : active_nodes) mean_dp += w_drv[i] * x_sol[i];
            mean_dp /= w_drv_sum;
        }
        const double damp_s = opt.max_slope_ratio / max_slope;
        for (double& v : x_sol) v = mean_dp + (v - mean_dp) * damp_s;
        measure_bounds(min_val, max_val, max_abs, max_grad_mm, max_slope);
    }
    if (max_abs > opt.max_correction_turns) {
        if (out.anchors_external > 0) {
            double mean_dp = 0.0, mw = 0.0;
            for (const auto& ra : resolved_anchors) {
                mean_dp += ra.weight * x_sol[ra.nid];
                mw += ra.weight;
            }
            if (mw > 1e-12) mean_dp /= mw;
            if (std::abs(mean_dp) > opt.max_correction_turns) {
                throw std::runtime_error(
                    "phase_calibration: external anchors require |delta_phi| exceeding max_correction_turns");
            }
            double damp_a = 1.0;
            for (double v : x_sol) {
                if (v > opt.max_correction_turns) {
                    damp_a = std::min(damp_a, (opt.max_correction_turns - mean_dp) / (v - mean_dp));
                } else if (v < -opt.max_correction_turns) {
                    damp_a = std::min(damp_a, (opt.max_correction_turns + mean_dp) / (mean_dp - v));
                }
            }
            damp_a = std::clamp(damp_a, 0.0, 1.0);
            out.damped = true;
            for (double& v : x_sol) v = mean_dp + (v - mean_dp) * damp_a;
        } else {
            out.damped = true;
            const double damp_a = opt.max_correction_turns / max_abs;
            for (double& v : x_sol) v *= damp_a;
        }
        measure_bounds(min_val, max_val, max_abs, max_grad_mm, max_slope);
    }

    // 8. Final non-stale diagnostics on the delivered delta_phi lattice.
    double err_after_sq = 0.0;
    std::vector<double> signed_corrs, abs_corrs, oa_corrs;
    signed_corrs.reserve(active_nodes.size());
    abs_corrs.reserve(active_nodes.size());
    std::size_t oa_gt_half = 0;
    for (std::size_t i : active_nodes) {
        const double dp = x_sol[i];
        signed_corrs.push_back(dp);
        abs_corrs.push_back(std::abs(dp));
        if (is_open_anchor[i]) {
            oa_corrs.push_back(dp);
            if (std::abs(dp) > 0.5) ++oa_gt_half;
        }
        const double ea = wrap_half_turn(phi_drv[i] - turn.phase - dp);
        err_after_sq += w_drv[i] * ea * ea;
    }
    if (!oa_corrs.empty()) {
        out.open_anchor_dp_median = percentile(oa_corrs, 0.5);
        out.open_anchor_dp_p05 = percentile(oa_corrs, 0.05);
        out.open_anchor_dp_p95 = percentile(oa_corrs, 0.95);
        out.open_anchor_abs_gt_half_frac =
            static_cast<double>(oa_gt_half) / static_cast<double>(oa_corrs.size());
    }
    if (!resolved_anchors.empty()) {
        double a_sq = 0.0;
        for (const auto& ra : resolved_anchors) {
            const double dp_i = sample_lattice_dp(out, ra.xyz);
            const double r = (ra.L_raw - dp_i) - ra.target_level;
            a_sq += r * r;
        }
        out.anchor_integer_residual_rms =
            std::sqrt(a_sq / static_cast<double>(resolved_anchors.size()));
    }
    out.wrapped_error_after_rms = std::sqrt(err_after_sq / w_drv_sum);
    out.correction_turns_median = percentile(signed_corrs, 0.5);
    out.correction_turns_p95_abs = percentile(abs_corrs, 0.95);
    out.correction_turns_max_abs = max_abs;
    out.max_grad_turns_per_mm = max_grad_mm;
    out.max_slope_ratio = max_slope;
    return out;
}

void save_phase_lattice_bundle(const Path& dir, const PhaseCalibrationLattice& lattice,
                               double sheet_step, const TurnOptions& turn,
                               std::optional<std::pair<double, double>> level_band,
                               std::optional<std::pair<std::size_t, std::size_t>> z_range) {
    require_arg(std::isfinite(sheet_step) && sheet_step > 0.0, "sheet_step must be positive");
    validate_turn_opts(turn);
    require_arg(lattice.lattice_type == "cartesian" || lattice.lattice_type == "scroll",
                "phase_lattice lattice_type must be cartesian or scroll");

    Json::Object doc{
        {"schema", Json(std::string("sprezzatura-phase-lattice-v1"))},
        {"lattice_type", Json(lattice.lattice_type)},
        {"mode", Json(lattice.mode)},
        {"sheet_step", json_num(sheet_step)},
        {"turn_h", Json(Json::Number{std::to_string(turn.h)})},
        {"turn_phase", json_num(turn.phase)},
        {"probes_attempted", json_size(lattice.probes_attempted)},
        {"probes_accepted", json_size(lattice.probes_accepted)},
        {"ct_probes_accepted", json_size(lattice.ct_probes_accepted)},
        {"hv_probes_attempted", json_size(lattice.hv_probes_attempted)},
        {"hv_probes_accepted", json_size(lattice.hv_probes_accepted)},
        {"hv_ct_paired", json_size(lattice.hv_ct_paired)},
        {"hv_rescued_nodes", json_size(lattice.hv_rescued_nodes)},
        {"anchors_detected", json_size(lattice.anchors_detected)},
        {"anchors_external", json_size(lattice.anchors_external)},
        {"anchored_components", json_size(lattice.anchored_components)},
        {"unanchored_components", json_size(lattice.unanchored_components)},
        {"mst_edges_rejected_dphi", json_size(lattice.mst_edges_rejected_dphi)},
        {"unanchored_probe_fraction", json_num(lattice.unanchored_probe_fraction)},
        {"anchor_integer_residual_rms", json_num(lattice.anchor_integer_residual_rms)},
        {"coherence_r2_median", json_num(lattice.coherence_r2_median)},
        {"contrast_median", json_num(lattice.contrast_median)},
        {"hv_coherence_r2_median", json_num(lattice.hv_coherence_r2_median)},
        {"hv_ct_agreement_rms", json_num(lattice.hv_ct_agreement_rms)},
        {"hv_ct_bias_turns", json_num(lattice.hv_ct_bias_turns)},
        {"hv_consistent_fraction", json_num(lattice.hv_consistent_fraction)},
        {"wrapped_error_before_rms", json_num(lattice.wrapped_error_before_rms)},
        {"wrapped_error_after_rms", json_num(lattice.wrapped_error_after_rms)},
        {"correction_turns_median", json_num(lattice.correction_turns_median)},
        {"correction_turns_p95_abs", json_num(lattice.correction_turns_p95_abs)},
        {"correction_turns_max_abs", json_num(lattice.correction_turns_max_abs)},
        {"max_grad_turns_per_mm", json_num(lattice.max_grad_turns_per_mm)},
        {"max_slope_ratio", json_num(lattice.max_slope_ratio)},
        {"components", json_size(lattice.components)},
        {"damped", Json(lattice.damped)},
        {"irls_int_jumps", json_size(lattice.irls_int_jumps)},
        {"irls_anchor_int_jumps", json_size(lattice.irls_anchor_int_jumps)},
        {"unwrapped_outside_limit_nodes", json_size(lattice.unwrapped_outside_limit_nodes)},
        {"slope_edges_clamped", json_size(lattice.slope_edges_clamped)},
        {"tail_nodes_clamped", json_size(lattice.tail_nodes_clamped)},
        {"unwrapped_min", json_num(lattice.unwrapped_min)},
        {"unwrapped_max", json_num(lattice.unwrapped_max)},
        {"irls_wrapped_error_rms", json_num(lattice.irls_wrapped_error_rms)},
        {"recenter_r_bar", json_num(lattice.recenter_r_bar)},
        {"recenter_k_pick", json_num(lattice.recenter_k_pick)},
        {"open_anchor_dp_median", json_num(lattice.open_anchor_dp_median)},
        {"open_anchor_dp_p05", json_num(lattice.open_anchor_dp_p05)},
        {"open_anchor_dp_p95", json_num(lattice.open_anchor_dp_p95)},
        {"open_anchor_abs_gt_half_frac", json_num(lattice.open_anchor_abs_gt_half_frac)},
    };
    Json::List umb_json;
    umb_json.reserve(turn.umbilicus.size());
    for (const auto& u : turn.umbilicus) {
        umb_json.push_back(Json(Json::List{json_num(u[0]), json_num(u[1]), json_num(u[2])}));
    }
    doc["umbilicus"] = Json(std::move(umb_json));
    if (level_band.has_value()) {
        doc["level_band"] = Json(Json::List{json_num(level_band->first), json_num(level_band->second)});
    }
    if (z_range.has_value()) {
        doc["z_range"] = Json(Json::List{json_size(z_range->first), json_size(z_range->second)});
    }

    if (lattice.lattice_type == "scroll") {
        const auto& sc = lattice.scroll;
        const std::size_t M = sc.node_dp.size();
        require_arg(M > 0 && M <= std::numeric_limits<std::uint32_t>::max() &&
                        sc.nz >= 1 && sc.nw >= 1 &&
                        sc.node_xyz.size() == M * 3 &&
                        sc.node_mask.size() == M &&
                        sc.slice_level_offsets.size() == sc.nz * sc.nw + 1 &&
                        std::isfinite(sc.z_origin) && std::isfinite(sc.z_step) && sc.z_step >= 1e-12 &&
                        std::isfinite(sc.w_origin) && std::isfinite(sc.w_step) && sc.w_step >= 1e-12 &&
                        std::isfinite(sc.tangent_step_um) && sc.tangent_step_um >= 1e-6 &&
                        std::isfinite(sc.max_pitch_um) && sc.max_pitch_um >= 1e-6,
                    "cannot save invalid or empty scroll phase_lattice bundle");
        const std::string xyz_name = "phase_scroll_xyz.npy";
        const std::string dp_name = "phase_scroll_dp.npy";
        const std::string msk_name = "phase_scroll_mask.npy";
        const std::string off_name = "phase_scroll_offsets.npy";
        Array xyz_arr{{M, 3}, sc.node_xyz, "<f8"};
        Array dp_arr{{M}, sc.node_dp, "<f8"};
        Array msk_arr{{M}, std::vector<double>(M, 0.0), "|u1"};
        for (std::size_t i = 0; i < M; ++i) msk_arr.data[i] = static_cast<double>(sc.node_mask[i]);
        Array off_arr{{sc.slice_level_offsets.size()}, std::vector<double>(sc.slice_level_offsets.size(), 0.0), "<u4"};
        for (std::size_t i = 0; i < sc.slice_level_offsets.size(); ++i) {
            off_arr.data[i] = static_cast<double>(sc.slice_level_offsets[i]);
        }
        save_array(dir / xyz_name, xyz_arr, "<f8");
        save_array(dir / dp_name, dp_arr, "<f8");
        save_array(dir / msk_name, msk_arr, "|u1");
        save_array(dir / off_name, off_arr, "<u4");

        doc["scroll_nodes"] = json_size(M);
        doc["scroll_nz"] = json_size(sc.nz);
        doc["scroll_nw"] = json_size(sc.nw);
        doc["scroll_z_origin"] = json_num(sc.z_origin);
        doc["scroll_z_step"] = json_num(sc.z_step);
        doc["scroll_w_origin"] = json_num(sc.w_origin);
        doc["scroll_w_step"] = json_num(sc.w_step);
        doc["scroll_tangent_step_um"] = json_num(sc.tangent_step_um);
        doc["scroll_max_pitch_um"] = json_num(sc.max_pitch_um);
        doc["scroll_xyz_file"] = Json(xyz_name);
        doc["scroll_xyz_sha256"] = Json(file_hash(dir / xyz_name));
        doc["scroll_dp_file"] = Json(dp_name);
        doc["scroll_dp_sha256"] = Json(file_hash(dir / dp_name));
        doc["scroll_mask_file"] = Json(msk_name);
        doc["scroll_mask_sha256"] = Json(file_hash(dir / msk_name));
        doc["scroll_offsets_file"] = Json(off_name);
        doc["scroll_offsets_sha256"] = Json(file_hash(dir / off_name));
        if (sc.node_g_xy.size() == M * 2) {
            const std::string gxy_name = "phase_scroll_gxy.npy";
            Array gxy_arr{{M, 2}, sc.node_g_xy, "<f8"};
            save_array(dir / gxy_name, gxy_arr, "<f8");
            doc["scroll_gxy_file"] = Json(gxy_name);
            doc["scroll_gxy_sha256"] = Json(file_hash(dir / gxy_name));
        }
    } else {
        require_arg(lattice.delta_phi.shape.size() == 3 && !lattice.delta_phi.data.empty(),
                    "cannot save empty phase_lattice bundle");
        validate_geometry(lattice.geometry, "phase_lattice");

        const std::string dp_name = "phase_lattice.npy";
        const Path dp_path = dir / dp_name;
        save_array(dp_path, lattice.delta_phi);
        const std::string dp_sha = file_hash(dp_path);
        doc["delta_phi_file"] = Json(dp_name);
        doc["delta_phi_sha256"] = Json(dp_sha);
        doc["lattice_shape_zyx"] = Json(Json::List{json_size(lattice.delta_phi.shape[0]),
                                                   json_size(lattice.delta_phi.shape[1]),
                                                   json_size(lattice.delta_phi.shape[2])});
        doc["lattice_origin_xyz"] = Json(Json::List{json_num(lattice.geometry.origin[0]),
                                                    json_num(lattice.geometry.origin[1]),
                                                    json_num(lattice.geometry.origin[2])});
        doc["lattice_spacing_xyz"] = Json(Json::List{json_num(lattice.geometry.spacing[0]),
                                                     json_num(lattice.geometry.spacing[1]),
                                                     json_num(lattice.geometry.spacing[2])});
        if (lattice.anchor_mask.shape.size() == 3 &&
            lattice.anchor_mask.data.size() == lattice.delta_phi.data.size()) {
            const std::string am_name = "phase_anchor_mask.npy";
            const Path am_path = dir / am_name;
            save_array(am_path, lattice.anchor_mask, "|u1");
            doc["anchor_mask_file"] = Json(am_name);
            doc["anchor_mask_sha256"] = Json(file_hash(am_path));
        }
    }
    write_receipt_file(dir / "phase_lattice.json", Json(std::move(doc)));
}

PhaseCalibrationLattice load_phase_lattice_bundle(const Path& manifest_path,
                                                  double sheet_step,
                                                  const TurnOptions& turn,
                                                  std::map<Path, std::string>* pins) {
    require_arg(std::isfinite(sheet_step) && sheet_step > 0.0, "sheet_step must be positive");
    validate_turn_opts(turn);
    const Path abs_manifest = fs::canonical(manifest_path);
    const Path bundle_dir = abs_manifest.parent_path();
    const std::string man_sha = file_hash(abs_manifest);
    const Json doc = read_json(abs_manifest);
    require_arg(doc.is_object() && doc.has("schema") &&
                    doc.at("schema").str() == "sprezzatura-phase-lattice-v1",
                "phase_lattice manifest schema must be sprezzatura-phase-lattice-v1");

    const std::string ltype = read_str(doc, "lattice_type", "cartesian");
    require_arg(ltype == "cartesian" || ltype == "scroll",
                "phase_lattice lattice_type must be cartesian or scroll");

    const double man_step = doc.at("sheet_step").number();
    require_arg(std::isfinite(man_step) &&
                    std::abs(man_step - sheet_step) <= 1e-9 * std::max(1.0, sheet_step),
                "phase_lattice sheet_step mismatch");
    const std::int64_t man_h = doc.at("turn_h").integer();
    require_arg(man_h == static_cast<std::int64_t>(turn.h), "phase_lattice turn.h mismatch");
    const double man_phase = doc.at("turn_phase").number();
    require_arg(std::isfinite(man_phase) && std::abs(man_phase - turn.phase) <= 1e-9,
                "phase_lattice turn.phase mismatch");

    const auto& man_umb = doc.at("umbilicus").array();
    require_arg(man_umb.size() == turn.umbilicus.size(), "phase_lattice umbilicus point count mismatch");
    for (std::size_t i = 0; i < man_umb.size(); ++i) {
        const Vec u = parse_vec3_json(man_umb[i], "phase_lattice.umbilicus");
        const double d = std::max({std::abs(u[0] - turn.umbilicus[i][0]),
                                   std::abs(u[1] - turn.umbilicus[i][1]),
                                   std::abs(u[2] - turn.umbilicus[i][2])});
        require_arg(d <= 1e-6, "phase_lattice umbilicus coordinate mismatch");
    }

    auto verify_bundle_file = [&](const std::string& file_key, const std::string& sha_key,
                                  std::string& out_sha) -> Path {
        const std::string fname = doc.at(file_key).str();
        require_arg(is_safe_bundle_filename(fname),
                    "phase_lattice " + file_key + " must be a plain filename");
        const std::string exp_sha = doc.at(sha_key).str();
        const Path fpath = fs::canonical(bundle_dir / fname);
        require_arg(fpath.parent_path() == bundle_dir,
                    "phase_lattice " + file_key + " escapes bundle directory");
        const std::string act_sha = file_hash(fpath);
        require(act_sha == exp_sha, "phase_lattice " + file_key + " SHA-256 mismatch");
        out_sha = act_sha;
        return fpath;
    };

    PhaseCalibrationLattice out;
    out.lattice_type = ltype;
    if (pins) (*pins)[abs_manifest] = man_sha;

    if (ltype == "scroll") {
        std::string xyz_sha, dp_sha, msk_sha, off_sha;
        const Path xyz_path = verify_bundle_file("scroll_xyz_file", "scroll_xyz_sha256", xyz_sha);
        const Path dp_path = verify_bundle_file("scroll_dp_file", "scroll_dp_sha256", dp_sha);
        const Path msk_path = verify_bundle_file("scroll_mask_file", "scroll_mask_sha256", msk_sha);
        const Path off_path = verify_bundle_file("scroll_offsets_file", "scroll_offsets_sha256", off_sha);

        const std::size_t M = doc.at("scroll_nodes").size_value();
        const std::size_t nz_s = doc.at("scroll_nz").size_value();
        const std::size_t nw_s = doc.at("scroll_nw").size_value();
        require_arg(M >= 1 && M <= std::numeric_limits<std::uint32_t>::max() &&
                        M <= std::numeric_limits<std::size_t>::max() / 3 &&
                        nz_s >= 1 && nw_s >= 1 &&
                        nz_s <= (std::numeric_limits<std::size_t>::max() - 1) / nw_s,
                    "phase_lattice scroll dimensions invalid or overflow");

        auto& sc = out.scroll;
        sc.nz = nz_s;
        sc.nw = nw_s;
        sc.z_origin = doc.at("scroll_z_origin").number();
        sc.z_step = doc.at("scroll_z_step").number();
        sc.w_origin = doc.at("scroll_w_origin").number();
        sc.w_step = doc.at("scroll_w_step").number();
        sc.tangent_step_um = doc.at("scroll_tangent_step_um").number();
        sc.max_pitch_um = doc.at("scroll_max_pitch_um").number();
        require_arg(std::isfinite(sc.z_origin) && std::isfinite(sc.z_step) && sc.z_step >= 1e-12 &&
                        std::isfinite(sc.w_origin) && std::isfinite(sc.w_step) && sc.w_step >= 1e-12 &&
                        std::isfinite(sc.tangent_step_um) && sc.tangent_step_um >= 1e-6 &&
                        std::isfinite(sc.max_pitch_um) && sc.max_pitch_um >= 1e-6,
                    "phase_lattice scroll metadata invalid");

        const Array xyz_arr = load_array(xyz_path);
        const Array dp_arr = load_array(dp_path);
        const Array msk_arr = load_array(msk_path);
        const Array off_arr = load_array(off_path);
        require_arg(xyz_arr.shape == std::vector<std::size_t>{M, 3} && xyz_arr.data.size() == M * 3,
                    "phase_lattice scroll_xyz shape mismatch");
        require_arg(dp_arr.shape == std::vector<std::size_t>{M} && dp_arr.data.size() == M,
                    "phase_lattice scroll_dp shape mismatch");
        require_arg(msk_arr.shape == std::vector<std::size_t>{M} && msk_arr.data.size() == M,
                    "phase_lattice scroll_mask shape mismatch");
        require_arg(off_arr.shape == std::vector<std::size_t>{nz_s * nw_s + 1} && off_arr.data.size() == nz_s * nw_s + 1,
                    "phase_lattice scroll_offsets shape mismatch");
        for (double v : xyz_arr.data) {
            require_arg(std::isfinite(v), "phase_lattice scroll_xyz contains nonfinite value");
        }
        double actual_max_abs = 0.0;
        for (double v : dp_arr.data) {
            require_arg(std::isfinite(v), "phase_lattice scroll_dp contains nonfinite value");
            actual_max_abs = std::max(actual_max_abs, std::abs(v));
        }
        sc.node_xyz = xyz_arr.data;
        sc.node_dp = dp_arr.data;
        sc.node_mask.resize(M);
        for (std::size_t i = 0; i < M; ++i) {
            const double mv = msk_arr.data[i];
            require_arg(std::isfinite(mv) && mv >= 0.0 && mv <= 255.0,
                        "phase_lattice scroll_mask value out of range");
            sc.node_mask[i] = static_cast<std::uint8_t>(std::round(mv));
        }
        sc.slice_level_offsets.resize(nz_s * nw_s + 1);
        for (std::size_t i = 0; i < off_arr.data.size(); ++i) {
            const double ov = off_arr.data[i];
            require_arg(std::isfinite(ov) && ov >= 0.0 && ov <= static_cast<double>(M) &&
                            ov <= static_cast<double>(std::numeric_limits<std::uint32_t>::max()) &&
                            std::floor(ov) == ov,
                        "phase_lattice scroll_offsets entry invalid");
            const auto uo = static_cast<std::uint32_t>(ov);
            if (i > 0) {
                require_arg(uo >= sc.slice_level_offsets[i - 1],
                            "phase_lattice scroll_offsets must be nondecreasing");
            }
            sc.slice_level_offsets[i] = uo;
        }
        require_arg(sc.slice_level_offsets.front() == 0 && sc.slice_level_offsets.back() == M,
                    "phase_lattice scroll_offsets endpoints mismatch");

        if (pins) {
            (*pins)[xyz_path] = xyz_sha;
            (*pins)[dp_path] = dp_sha;
            (*pins)[msk_path] = msk_sha;
            (*pins)[off_path] = off_sha;
        }
        if (doc.has("scroll_gxy_file")) {
            std::string gxy_sha;
            const Path gxy_path = verify_bundle_file("scroll_gxy_file", "scroll_gxy_sha256", gxy_sha);
            const Array gxy_arr = load_array(gxy_path);
            require_arg(gxy_arr.shape == std::vector<std::size_t>{M, 2} && gxy_arr.data.size() == M * 2,
                        "phase_lattice scroll_gxy shape mismatch");
            for (double v : gxy_arr.data) {
                require_arg(std::isfinite(v), "phase_lattice scroll_gxy contains nonfinite value");
            }
            sc.node_g_xy = gxy_arr.data;
            if (pins) (*pins)[gxy_path] = gxy_sha;
        }
        out.correction_turns_max_abs = actual_max_abs;
        out.lattice_sha256 = dp_sha;
    } else {
        std::string dp_sha_act;
        const Path dp_path = verify_bundle_file("delta_phi_file", "delta_phi_sha256", dp_sha_act);

        const auto& sh_j = doc.at("lattice_shape_zyx").array();
        require_arg(sh_j.size() == 3, "phase_lattice lattice_shape_zyx must have 3 elements");
        const std::size_t gz = sh_j[0].size_value();
        const std::size_t gy = sh_j[1].size_value();
        const std::size_t gx = sh_j[2].size_value();
        require_arg(gz >= 2 && gy >= 2 && gx >= 2 &&
                        gz <= std::numeric_limits<std::size_t>::max() / gy &&
                        gz * gy <= std::numeric_limits<std::size_t>::max() / gx,
                    "phase_lattice dimensions invalid or overflow");

        out.delta_phi = load_array(dp_path);
        require_arg(out.delta_phi.shape.size() == 3 &&
                        out.delta_phi.shape[0] == gz &&
                        out.delta_phi.shape[1] == gy &&
                        out.delta_phi.shape[2] == gx &&
                        out.delta_phi.data.size() == gz * gy * gx,
                    "phase_lattice delta_phi shape mismatch");
        double actual_max_abs = 0.0;
        for (double v : out.delta_phi.data) {
            require_arg(std::isfinite(v), "phase_lattice delta_phi contains nonfinite value");
            actual_max_abs = std::max(actual_max_abs, std::abs(v));
        }
        out.geometry.origin = parse_vec3_json(doc.at("lattice_origin_xyz"), "phase_lattice.origin");
        out.geometry.spacing = parse_vec3_json(doc.at("lattice_spacing_xyz"), "phase_lattice.spacing");
        validate_geometry(out.geometry, "phase_lattice");

        if (pins) (*pins)[dp_path] = dp_sha_act;
        if (doc.has("anchor_mask_file")) {
            std::string am_sha_act;
            const Path am_path = verify_bundle_file("anchor_mask_file", "anchor_mask_sha256", am_sha_act);
            out.anchor_mask = load_array(am_path);
            require_arg(out.anchor_mask.shape.size() == 3 &&
                            out.anchor_mask.shape[0] == gz &&
                            out.anchor_mask.shape[1] == gy &&
                            out.anchor_mask.shape[2] == gx &&
                            out.anchor_mask.data.size() == gz * gy * gx,
                        "phase_lattice anchor_mask shape mismatch");
            for (double mv : out.anchor_mask.data) {
                require_arg(std::isfinite(mv) && mv >= 0.0 && mv <= 255.0,
                            "phase_lattice anchor_mask value out of range");
            }
            if (pins) (*pins)[am_path] = am_sha_act;
        }
        out.correction_turns_max_abs = actual_max_abs;
        out.lattice_sha256 = dp_sha_act;
    }

    if (doc.has("level_band")) {
        const auto& lb = doc.at("level_band").array();
        require_arg(lb.size() == 2, "phase_lattice level_band must be a [lo, hi] pair");
        const double l0 = lb[0].number(), l1 = lb[1].number();
        require_arg(std::isfinite(l0) && std::isfinite(l1) && l0 <= l1,
                    "phase_lattice level_band must be finite and ordered");
        out.level_band = std::make_pair(l0, l1);
    }
    if (doc.has("z_range")) {
        const auto& zr = doc.at("z_range").array();
        require_arg(zr.size() == 2, "phase_lattice z_range must be a [z_lo, z_hi] pair");
        const std::size_t z0 = zr[0].size_value(), z1 = zr[1].size_value();
        require_arg(z0 < z1, "phase_lattice z_range must be strictly ordered");
        out.z_range = std::make_pair(z0, z1);
    }

    auto read_fin = [&](const char* key, double def = 0.0) -> double {
        const double v = read_number(doc, key, def);
        require_arg(std::isfinite(v), std::string("phase_lattice ") + key + " must be finite");
        return v;
    };
    out.mode = read_str(doc, "mode", "ct");
    out.probes_attempted = read_size(doc, "probes_attempted", 0);
    out.probes_accepted = read_size(doc, "probes_accepted", 0);
    out.ct_probes_accepted = read_size(doc, "ct_probes_accepted", 0);
    out.hv_probes_attempted = read_size(doc, "hv_probes_attempted", 0);
    out.hv_probes_accepted = read_size(doc, "hv_probes_accepted", 0);
    out.hv_ct_paired = read_size(doc, "hv_ct_paired", 0);
    out.hv_rescued_nodes = read_size(doc, "hv_rescued_nodes", 0);
    out.anchors_detected = read_size(doc, "anchors_detected", 0);
    out.anchors_external = read_size(doc, "anchors_external", 0);
    out.anchored_components = read_size(doc, "anchored_components", 0);
    out.unanchored_components = read_size(doc, "unanchored_components", 0);
    out.mst_edges_rejected_dphi = read_size(doc, "mst_edges_rejected_dphi", 0);
    out.unanchored_probe_fraction = read_fin("unanchored_probe_fraction", 0.0);
    out.anchor_integer_residual_rms = read_fin("anchor_integer_residual_rms", 0.0);
    out.coherence_r2_median = read_fin("coherence_r2_median", 0.0);
    out.contrast_median = read_fin("contrast_median", 0.0);
    out.hv_coherence_r2_median = read_fin("hv_coherence_r2_median", 0.0);
    out.hv_ct_agreement_rms = read_fin("hv_ct_agreement_rms", 0.0);
    out.hv_ct_bias_turns = read_fin("hv_ct_bias_turns", 0.0);
    out.hv_consistent_fraction = read_fin("hv_consistent_fraction", 0.0);
    out.wrapped_error_before_rms = read_fin("wrapped_error_before_rms", 0.0);
    out.wrapped_error_after_rms = read_fin("wrapped_error_after_rms", 0.0);
    out.correction_turns_median = read_fin("correction_turns_median", 0.0);
    out.correction_turns_p95_abs = read_fin("correction_turns_p95_abs", 0.0);
    const double loaded_max_abs = read_fin("correction_turns_max_abs", 0.0);
    require_arg(loaded_max_abs >= 0.0 && loaded_max_abs <= 100.0 && out.correction_turns_max_abs <= 100.0,
                "phase_lattice correction_turns_max_abs out of valid range [0, 100]");
    out.correction_turns_max_abs = std::max(loaded_max_abs, out.correction_turns_max_abs);
    out.max_grad_turns_per_mm = read_fin("max_grad_turns_per_mm", 0.0);
    out.max_slope_ratio = read_fin("max_slope_ratio", 0.0);
    out.components = read_size(doc, "components", 0);
    out.damped = read_bool(doc, "damped", false);
    out.irls_int_jumps = read_size(doc, "irls_int_jumps", 0);
    out.irls_anchor_int_jumps = read_size(doc, "irls_anchor_int_jumps", 0);
    out.unwrapped_outside_limit_nodes = read_size(doc, "unwrapped_outside_limit_nodes", 0);
    out.slope_edges_clamped = read_size(doc, "slope_edges_clamped", 0);
    out.tail_nodes_clamped = read_size(doc, "tail_nodes_clamped", 0);
    out.unwrapped_min = read_fin("unwrapped_min", 0.0);
    out.unwrapped_max = read_fin("unwrapped_max", 0.0);
    out.irls_wrapped_error_rms = read_fin("irls_wrapped_error_rms", 0.0);
    out.recenter_r_bar = read_fin("recenter_r_bar", 0.0);
    out.recenter_k_pick = read_fin("recenter_k_pick", 0.0);
    out.open_anchor_dp_median = read_fin("open_anchor_dp_median", 0.0);
    out.open_anchor_dp_p05 = read_fin("open_anchor_dp_p05", 0.0);
    out.open_anchor_dp_p95 = read_fin("open_anchor_dp_p95", 0.0);
    out.open_anchor_abs_gt_half_frac = read_fin("open_anchor_abs_gt_half_frac", 0.0);
    require_arg(out.irls_wrapped_error_rms >= 0.0,
                "phase_lattice irls_wrapped_error_rms must be nonnegative");
    require_arg(out.open_anchor_abs_gt_half_frac >= 0.0 && out.open_anchor_abs_gt_half_frac <= 1.0,
                "phase_lattice open_anchor_abs_gt_half_frac must be in [0, 1]");
    require_arg(out.unwrapped_min <= out.unwrapped_max,
                "phase_lattice unwrapped_min must be <= unwrapped_max");
    require_arg(out.open_anchor_dp_p05 <= out.open_anchor_dp_median &&
                    out.open_anchor_dp_median <= out.open_anchor_dp_p95,
                "phase_lattice open_anchor_dp quantiles must satisfy p05 <= median <= p95");
    require_arg(out.recenter_r_bar >= -0.5 - 1e-12 && out.recenter_r_bar <= 0.5 + 1e-12,
                "phase_lattice recenter_r_bar must be in [-0.5, 0.5]");
    out.loaded_from_file = true;
    return out;
}

void apply_phase_calibration_impl(Array& field, const Geometry& field_geo,
                                  const PhaseCalibrationLattice& lattice,
                                  double value_scale,
                                  const ScrollSpatialIndex* cached_sidx,
                                  std::optional<std::pair<double, double>> active_raw_w_range) {
    require_arg(std::isfinite(value_scale) && value_scale > 0.0 && std::isfinite(1.0 / value_scale),
                "phase_calibration value_scale must be finite and positive");
    if (lattice.lattice_type == "scroll") {
        if ((!lattice.loaded_from_file && lattice.probes_accepted == 0) ||
            lattice.scroll.node_dp.empty()) {
            return;
        }
        require_arg(field.shape.size() == 3, "apply_phase_calibration requires rank-3 ZYX field");
        const std::size_t nz = field.shape[0];
        const std::size_t ny = field.shape[1];
        const std::size_t nx = field.shape[2];
        require_arg(field.data.size() == nz * ny * nx, "field size mismatch in apply_phase_calibration");
        const auto& sc = lattice.scroll;
        require_arg(sc.nz >= 1 && sc.nw >= 1 &&
                        std::isfinite(sc.w_step) && sc.w_step >= 1e-12 &&
                        std::isfinite(sc.z_step) && sc.z_step >= 1e-12 &&
                        sc.node_xyz.size() == sc.node_dp.size() * 3 &&
                        sc.slice_level_offsets.size() == sc.nz * sc.nw + 1,
                    "invalid scroll phase lattice in apply_phase_calibration");

        ScrollSpatialIndex local_sidx;
        const ScrollSpatialIndex* sidx_ptr = cached_sidx;
        if (!sidx_ptr) {
            local_sidx.build(sc, std::max(sc.tangent_step_um, sc.max_pitch_um));
            sidx_ptr = &local_sidx;
        }
        const ScrollSpatialIndex& sidx = *sidx_ptr;
        const double inv_scale = 1.0 / value_scale;
        const double max_xy_sp = std::max({field_geo.spacing[0], field_geo.spacing[1], 1e-6});
        const std::size_t blk = std::clamp<std::size_t>(
            static_cast<std::size_t>(std::floor(0.25 * sc.tangent_step_um / max_xy_sp)),
            1, 4);
        const std::int64_t gx_off = static_cast<std::int64_t>(
            std::llround(field_geo.origin[0] / std::max(field_geo.spacing[0], 1e-12)));
        const std::int64_t gy_off = static_cast<std::int64_t>(
            std::llround(field_geo.origin[1] / std::max(field_geo.spacing[1], 1e-12)));
        const auto floor_div = [](std::int64_t a, std::int64_t b) noexcept -> std::int64_t {
            std::int64_t q = a / b;
            const std::int64_t r = a % b;
            if (r < 0) --q;
            return q;
        };
        const std::size_t f_plane = ny * nx;
        double* fp = field.data.data();

        detail::parallel_chunks(nz, 1, [&](std::size_t, std::size_t, std::size_t zb, std::size_t ze) {
            std::vector<std::array<double, 4>> corner_dp;
            for (std::size_t z = zb; z < ze; ++z) {
                const double z_pos = field_geo.origin[2] + static_cast<double>(z) * field_geo.spacing[2];
                if (blk == 1) {
                    for (std::size_t y = 0; y < ny; ++y) {
                        const double y_pos = field_geo.origin[1] + static_cast<double>(y) * field_geo.spacing[1];
                        double* dst = fp + z * f_plane + y * nx;
                        for (std::size_t x = 0; x < nx; ++x) {
                            const double v = dst[x];
                            const double wt = v * inv_scale;
                            if (!std::isfinite(wt)) continue;
                            if (active_raw_w_range &&
                                (wt < active_raw_w_range->first || wt > active_raw_w_range->second)) continue;
                            const double x_pos = field_geo.origin[0] + static_cast<double>(x) * field_geo.spacing[0];
                            dst[x] = v - value_scale * sidx.eval({x_pos, y_pos, z_pos}, wt);
                        }
                    }
                    continue;
                }

                std::size_t iz0 = 0, iz1 = 0;
                double wz1 = 0.0;
                if (sc.nz > 1) {
                    const double uz = std::clamp((z_pos - sc.z_origin) / sc.z_step, 0.0,
                                                 static_cast<double>(sc.nz - 1));
                    iz0 = std::min<std::size_t>(static_cast<std::size_t>(std::floor(uz)), sc.nz - 2);
                    iz1 = iz0 + 1;
                    wz1 = uz - static_cast<double>(iz0);
                }
                const double wz0 = 1.0 - wz1;
                auto eval_zw = [&](std::size_t iw, double xc, double yc) noexcept -> double {
                    const double v0 = sidx.eval_slice_level(iz0, iw, xc, yc);
                    return (iz0 == iz1) ? v0 : (wz0 * v0 + wz1 * sidx.eval_slice_level(iz1, iw, xc, yc));
                };

                const std::int64_t iblk = static_cast<std::int64_t>(blk);
                for (std::size_t y0 = 0; y0 < ny;) {
                    const std::int64_t gy0 = gy_off + static_cast<std::int64_t>(y0);
                    const std::int64_t ty = floor_div(gy0, iblk);
                    const std::int64_t ty_end_g = (ty + 1) * iblk;
                    const std::size_t y_end = std::min(ny, static_cast<std::size_t>(ty_end_g - gy_off));
                    const double py0 = field_geo.origin[1] + static_cast<double>(ty * iblk - gy_off) * field_geo.spacing[1];
                    const double py1 = field_geo.origin[1] + static_cast<double>(ty_end_g - gy_off) * field_geo.spacing[1];
                    for (std::size_t x0 = 0; x0 < nx;) {
                        const std::int64_t gx0 = gx_off + static_cast<std::int64_t>(x0);
                        const std::int64_t tx = floor_div(gx0, iblk);
                        const std::int64_t tx_end_g = (tx + 1) * iblk;
                        const std::size_t x_end = std::min(nx, static_cast<std::size_t>(tx_end_g - gx_off));
                        std::size_t iw_lo = sc.nw, iw_hi = 0;
                        bool any_fin = false;
                        double wt_min = std::numeric_limits<double>::infinity();
                        double wt_max = -std::numeric_limits<double>::infinity();
                        for (std::size_t y = y0; y < y_end; ++y) {
                            const double* row = fp + z * f_plane + y * nx;
                            for (std::size_t x = x0; x < x_end; ++x) {
                                const double wt = row[x] * inv_scale;
                                if (!std::isfinite(wt)) continue;
                                any_fin = true;
                                wt_min = std::min(wt_min, wt);
                                wt_max = std::max(wt_max, wt);
                                std::size_t ia = 0, ib = 0;
                                if (sc.nw > 1) {
                                    const double uw = std::clamp((wt - sc.w_origin) / sc.w_step, 0.0,
                                                                 static_cast<double>(sc.nw - 1));
                                    ia = std::min<std::size_t>(static_cast<std::size_t>(std::floor(uw)), sc.nw - 2);
                                    ib = ia + 1;
                                }
                                iw_lo = std::min(iw_lo, ia);
                                iw_hi = std::max(iw_hi, ib);
                            }
                        }
                        if (!any_fin ||
                            (active_raw_w_range &&
                             (wt_max < active_raw_w_range->first || wt_min > active_raw_w_range->second))) {
                            x0 = x_end;
                            continue;
                        }
                        const std::size_t n_lv = iw_hi - iw_lo + 1;
                        if (n_lv > 8) {
                            // Large discontinuity inside tile: evaluate directly per voxel.
                            for (std::size_t y = y0; y < y_end; ++y) {
                                const double y_pos = field_geo.origin[1] + static_cast<double>(y) * field_geo.spacing[1];
                                double* dst = fp + z * f_plane + y * nx;
                                for (std::size_t x = x0; x < x_end; ++x) {
                                    const double v = dst[x];
                                    const double wt = v * inv_scale;
                                    if (!std::isfinite(wt)) continue;
                                    if (active_raw_w_range &&
                                        (wt < active_raw_w_range->first || wt > active_raw_w_range->second)) continue;
                                    const double x_pos = field_geo.origin[0] + static_cast<double>(x) * field_geo.spacing[0];
                                    dst[x] = v - value_scale * sidx.eval({x_pos, y_pos, z_pos}, wt);
                                }
                            }
                            x0 = x_end;
                            continue;
                        }
                        const double px0 = field_geo.origin[0] + static_cast<double>(tx * iblk - gx_off) * field_geo.spacing[0];
                        const double px1 = field_geo.origin[0] + static_cast<double>(tx_end_g - gx_off) * field_geo.spacing[0];
                        const double inv_blk = 1.0 / static_cast<double>(blk);
                        corner_dp.resize(n_lv);
                        for (std::size_t li = 0; li < n_lv; ++li) {
                            const std::size_t iw = iw_lo + li;
                            corner_dp[li] = {
                                eval_zw(iw, px0, py0),
                                eval_zw(iw, px1, py0),
                                eval_zw(iw, px0, py1),
                                eval_zw(iw, px1, py1),
                            };
                        }
                        for (std::size_t y = y0; y < y_end; ++y) {
                            const double wy1 = static_cast<double>(gy_off + static_cast<std::int64_t>(y) - ty * iblk) * inv_blk;
                            const double wy0 = 1.0 - wy1;
                            double* dst = fp + z * f_plane + y * nx;
                            for (std::size_t x = x0; x < x_end; ++x) {
                                const double v = dst[x];
                                const double wt = v * inv_scale;
                                if (!std::isfinite(wt)) continue;
                                const double wx1 = static_cast<double>(gx_off + static_cast<std::int64_t>(x) - tx * iblk) * inv_blk;
                                const double wx0 = 1.0 - wx1;
                                std::size_t iw0 = 0, iw1 = 0;
                                double ww1 = 0.0;
                                if (sc.nw > 1) {
                                    const double uw = std::clamp((wt - sc.w_origin) / sc.w_step, 0.0,
                                                                 static_cast<double>(sc.nw - 1));
                                    iw0 = std::min<std::size_t>(static_cast<std::size_t>(std::floor(uw)), sc.nw - 2);
                                    iw1 = iw0 + 1;
                                    ww1 = uw - static_cast<double>(iw0);
                                }
                                const auto& c0 = corner_dp[iw0 - iw_lo];
                                const double v0 = (c0[0] * wx0 + c0[1] * wx1) * wy0 +
                                                  (c0[2] * wx0 + c0[3] * wx1) * wy1;
                                double dp = v0;
                                if (iw1 != iw0) {
                                    const auto& c1 = corner_dp[iw1 - iw_lo];
                                    const double v1 = (c1[0] * wx0 + c1[1] * wx1) * wy0 +
                                                      (c1[2] * wx0 + c1[3] * wx1) * wy1;
                                    dp = (1.0 - ww1) * v0 + ww1 * v1;
                                }
                                dst[x] = v - value_scale * dp;
                            }
                        }
                        x0 = x_end;
                    }
                    y0 = y_end;
                }
            }
        });
        return;
    }

    if ((!lattice.loaded_from_file && lattice.probes_accepted == 0) || lattice.delta_phi.data.empty()) return;
    require_arg(field.shape.size() == 3, "apply_phase_calibration requires rank-3 ZYX field");
    require_arg(lattice.delta_phi.shape.size() == 3, "phase lattice must be rank-3 ZYX");
    const std::size_t nz = field.shape[0];
    const std::size_t ny = field.shape[1];
    const std::size_t nx = field.shape[2];
    const std::size_t gz = lattice.delta_phi.shape[0];
    const std::size_t gy = lattice.delta_phi.shape[1];
    const std::size_t gx = lattice.delta_phi.shape[2];
    require_arg(gz >= 2 && gy >= 2 && gx >= 2, "phase lattice dimensions must be >= 2");
    require_arg(field.data.size() == nz * ny * nx, "field size mismatch in apply_phase_calibration");
    require_arg(lattice.delta_phi.data.size() == gz * gy * gx, "phase lattice size mismatch");

    struct AxisInterp {
        std::size_t i0, i1;
        double w1;
    };
    auto build_axis = [](std::size_t n, double f_orig, double f_sp,
                         std::size_t g, double l_orig, double l_sp) {
        std::vector<AxisInterp> tab(n);
        const double inv_lsp = 1.0 / std::max(l_sp, 1e-12);
        const double g_max = static_cast<double>(g - 1);
        for (std::size_t i = 0; i < n; ++i) {
            const double p = f_orig + static_cast<double>(i) * f_sp;
            const double u = std::clamp((p - l_orig) * inv_lsp, 0.0, g_max);
            const std::size_t i0 = std::min<std::size_t>(static_cast<std::size_t>(std::floor(u)), g - 2);
            tab[i] = {i0, i0 + 1, u - static_cast<double>(i0)};
        }
        return tab;
    };
    const auto tz = build_axis(nz, field_geo.origin[2], field_geo.spacing[2],
                               gz, lattice.geometry.origin[2], lattice.geometry.spacing[2]);
    const auto ty = build_axis(ny, field_geo.origin[1], field_geo.spacing[1],
                               gy, lattice.geometry.origin[1], lattice.geometry.spacing[1]);
    const auto tx = build_axis(nx, field_geo.origin[0], field_geo.spacing[0],
                               gx, lattice.geometry.origin[0], lattice.geometry.spacing[0]);

    const double* lp = lattice.delta_phi.data.data();
    double* fp = field.data.data();
    const std::size_t l_plane = gy * gx;
    const std::size_t f_plane = ny * nx;

    detail::parallel_chunks(nz, 1, [&](std::size_t, std::size_t, std::size_t zb, std::size_t ze) {
        for (std::size_t z = zb; z < ze; ++z) {
            const auto& az = tz[z];
            const double wz1 = az.w1, wz0 = 1.0 - wz1;
            const std::size_t lz0 = az.i0 * l_plane;
            const std::size_t lz1 = az.i1 * l_plane;
            for (std::size_t y = 0; y < ny; ++y) {
                const auto& ay = ty[y];
                const double wy1 = ay.w1, wy0 = 1.0 - wy1;
                const double* r00 = lp + lz0 + ay.i0 * gx;
                const double* r10 = lp + lz0 + ay.i1 * gx;
                const double* r01 = lp + lz1 + ay.i0 * gx;
                const double* r11 = lp + lz1 + ay.i1 * gx;
                double* dst = fp + z * f_plane + y * nx;
                for (std::size_t x = 0; x < nx; ++x) {
                    const double v = dst[x];
                    if (!std::isfinite(v)) continue;
                    const auto& ax = tx[x];
                    const double wx1 = ax.w1, wx0 = 1.0 - wx1;
                    const double c00 = r00[ax.i0] * wx0 + r00[ax.i1] * wx1;
                    const double c10 = r10[ax.i0] * wx0 + r10[ax.i1] * wx1;
                    const double c01 = r01[ax.i0] * wx0 + r01[ax.i1] * wx1;
                    const double c11 = r11[ax.i0] * wx0 + r11[ax.i1] * wx1;
                    const double dp = (c00 * wy0 + c10 * wy1) * wz0 + (c01 * wy0 + c11 * wy1) * wz1;
                    dst[x] = v - value_scale * dp;
                }
            }
        }
    });
}

void apply_phase_calibration(Array& field, const Geometry& field_geo,
                             const PhaseCalibrationLattice& lattice,
                             double value_scale) {
    apply_phase_calibration_impl(field, field_geo, lattice, value_scale, nullptr, std::nullopt);
}

namespace {

FibreAlignReport compute_grid_distortion_report(const Grid& grid, double pitch_um,
                                                const std::string& stop_reason) {
    FibreAlignReport rep;
    rep.components = 1;
    rep.converged = true;
    rep.stop_reason = stop_reason;
    if (grid.mask.shape.size() != 2 || !(std::isfinite(pitch_um) && pitch_um > 0.0)) return rep;
    const std::size_t h = grid.mask.shape[0];
    const std::size_t w = grid.mask.shape[1];
    if (h < 2 || w < 2) return rep;
    const std::size_t total_q = (h - 1) * (w - 1);
    const std::size_t stride_2d =
        std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(std::sqrt(
                                     static_cast<double>(total_q) / 500'000.0))));
    std::vector<double> stretches, aspects, orthos;
    stretches.reserve(std::min<std::size_t>(total_q, 550'000));
    aspects.reserve(stretches.capacity());
    orthos.reserve(stretches.capacity());
    double st_max = 0.0;
    const double p2 = pitch_um * pitch_um;
    for (std::size_t r = 0; r + 1 < h; r += stride_2d) {
        for (std::size_t c = 0; c + 1 < w; c += stride_2d) {
            const std::size_t i00 = r * w + c;
            const std::size_t i01 = i00 + 1;
            const std::size_t i10 = i00 + w;
            const std::size_t i11 = i10 + 1;
            if (!(grid.mask.data[i00] > 0.0 && grid.mask.data[i01] > 0.0 &&
                  grid.mask.data[i10] > 0.0 && grid.mask.data[i11] > 0.0)) continue;
            const Vec p00{grid.xyz.data[3 * i00 + 0], grid.xyz.data[3 * i00 + 1], grid.xyz.data[3 * i00 + 2]};
            const Vec p01{grid.xyz.data[3 * i01 + 0], grid.xyz.data[3 * i01 + 1], grid.xyz.data[3 * i01 + 2]};
            const Vec p10{grid.xyz.data[3 * i10 + 0], grid.xyz.data[3 * i10 + 1], grid.xyz.data[3 * i10 + 2]};
            const Vec du = sub(p01, p00);
            const Vec dv = sub(p10, p00);
            const double lu = norm(du) / pitch_um;
            const double lv = norm(dv) / pitch_um;
            const double jac = norm(cross(du, dv)) / p2;
            if (!(std::isfinite(lu) && std::isfinite(lv) && std::isfinite(jac) &&
                  lu > 1e-6 && lv > 1e-6 && jac > 1e-12)) continue;
            const double uu = dot(du, du) / p2;
            const double vv = dot(dv, dv) / p2;
            const double uv = dot(du, dv) / p2;
            const double disc = std::hypot(uu - vv, 2.0 * uv);
            const double s_max = std::sqrt(std::max(0.5 * (uu + vv + disc), 1e-18));
            const double s_min = jac / s_max;
            if (!(s_min > 1e-9 && std::isfinite(s_min))) continue;
            const double st = std::max(s_max, 1.0 / s_min) - 1.0;
            if (!std::isfinite(st)) continue;
            stretches.push_back(st);
            st_max = std::max(st_max, st);
            aspects.push_back(std::max(lu / lv, lv / lu) - 1.0);
            const double cos_a = std::clamp(std::abs(dot(du, dv)) / (lu * lv * p2), 0.0, 1.0);
            orthos.push_back(90.0 - std::acos(cos_a) * (180.0 / kPi));
        }
    }
    if (!stretches.empty()) {
        rep.stretch_median = percentile(stretches, 0.5);
        rep.stretch_p95 = percentile(stretches, 0.95);
        rep.stretch_max = st_max;
        rep.aspect_error_p95 = percentile(aspects, 0.95);
        rep.ortho_error_deg_p95 = percentile(orthos, 0.95);
    }
    return rep;
}

Grid resample_isospiral_grid(const Grid& ang_grid, double pitch_um, double jump_lim_um,
                             FibreAlignReport& out_rep) {
    require(ang_grid.mask.shape.size() == 2, "isospiral requires rank-2 mask");
    const std::size_t H = ang_grid.mask.shape[0];
    const std::size_t W = ang_grid.mask.shape[1];
    require(H >= 1 && W >= 2, "isospiral requires at least a 1x2 angular spiral grid");
    std::vector<double> step_u(W, pitch_um);
    std::vector<double> col_steps;
    col_steps.reserve(H);
    for (std::size_t c = 0; c + 1 < W; ++c) {
        col_steps.clear();
        for (std::size_t r = 0; r < H; ++r) {
            const std::size_t i0 = r * W + c;
            const std::size_t i1 = i0 + 1;
            if (ang_grid.mask.data[i0] > 0.0 && ang_grid.mask.data[i1] > 0.0) {
                const double d = std::hypot(ang_grid.xyz.data[3 * i1 + 0] - ang_grid.xyz.data[3 * i0 + 0],
                                            ang_grid.xyz.data[3 * i1 + 1] - ang_grid.xyz.data[3 * i0 + 1]);
                if (std::isfinite(d) && d > 1e-3 && d < jump_lim_um * 4.0) col_steps.push_back(d);
            }
        }
        if (!col_steps.empty()) step_u[c] = median_inplace(col_steps);
    }
    const int sm_rad = std::clamp<int>(static_cast<int>(W / 400), 1, 8);
    std::vector<double> sm_step(W, pitch_um);
    for (std::size_t c = 0; c < W; ++c) {
        double s = 0.0;
        int cnt = 0;
        for (int dc = -sm_rad; dc <= sm_rad; ++dc) {
            const int j = static_cast<int>(c) + dc;
            if (j >= 0 && j + 1 < static_cast<int>(W)) {
                s += step_u[static_cast<std::size_t>(j)];
                ++cnt;
            }
        }
        sm_step[c] = cnt > 0 ? (s / static_cast<double>(cnt)) : pitch_um;
    }
    std::vector<double> cum_s(W, 0.0);
    for (std::size_t c = 1; c < W; ++c) cum_s[c] = cum_s[c - 1] + sm_step[c - 1];
    const double total_s = cum_s.back();
    constexpr std::size_t kMaxIsoPixels = 268'435'456;
    const double w_iso_f = std::floor(total_s / pitch_um) + 1.0;
    require(std::isfinite(w_iso_f) && w_iso_f >= 1.0 &&
                w_iso_f <= static_cast<double>(kMaxIsoPixels / std::max<std::size_t>(1, H)),
            "isospiral raster exceeds pixel limit");
    const std::size_t W_iso = std::max<std::size_t>(2, static_cast<std::size_t>(w_iso_f));

    std::vector<std::size_t> src_c(W_iso, 0);
    std::vector<double> src_f(W_iso, 0.0);
    std::size_t cur = 0;
    for (std::size_t ci = 0; ci < W_iso; ++ci) {
        const double s = static_cast<double>(ci) * pitch_um;
        while (cur + 2 < W && cum_s[cur + 1] < s) ++cur;
        const double ds = cum_s[cur + 1] - cum_s[cur];
        src_c[ci] = cur;
        src_f[ci] = (ds > 1e-12) ? std::clamp((s - cum_s[cur]) / ds, 0.0, 1.0) : 0.0;
    }

    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    Grid gout;
    gout.xyz = {{H, W_iso, 3}, std::vector<double>(H * W_iso * 3, nan_v), "<f8"};
    gout.normals = {{H, W_iso, 3}, std::vector<double>(H * W_iso * 3, nan_v), "<f8"};
    gout.mask = {{H, W_iso}, std::vector<double>(H * W_iso, 0.0), "|b1"};
    detail::ScopedPool pool;
    pool.parallel_chunks(H, 64, [&](std::size_t, std::size_t, std::size_t r_beg, std::size_t r_end) {
        for (std::size_t r = r_beg; r < r_end; ++r) {
            for (std::size_t ci = 0; ci < W_iso; ++ci) {
                const std::size_t c0 = src_c[ci];
                const double f = src_f[ci];
                const std::size_t i0 = r * W + c0;
                const std::size_t i1 = i0 + 1;
                if (!(ang_grid.mask.data[i0] > 0.0 && ang_grid.mask.data[i1] > 0.0)) continue;
                const double sep = std::hypot(ang_grid.xyz.data[3 * i1 + 0] - ang_grid.xyz.data[3 * i0 + 0],
                                              ang_grid.xyz.data[3 * i1 + 1] - ang_grid.xyz.data[3 * i0 + 1]);
                if (!(sep <= jump_lim_um)) continue;
                const std::size_t dst = r * W_iso + ci;
                gout.mask.data[dst] = 1.0;
                Vec nrm{};
                for (int d = 0; d < 3; ++d) {
                    gout.xyz.data[3 * dst + d] =
                        ang_grid.xyz.data[3 * i0 + d] * (1.0 - f) + ang_grid.xyz.data[3 * i1 + d] * f;
                    nrm[d] =
                        ang_grid.normals.data[3 * i0 + d] * (1.0 - f) + ang_grid.normals.data[3 * i1 + d] * f;
                }
                nrm = normalize_or(nrm, {1.0, 0.0, 0.0});
                for (int d = 0; d < 3; ++d) gout.normals.data[3 * dst + d] = nrm[d];
            }
        }
    });

    out_rep = compute_grid_distortion_report(gout, pitch_um, "isospiral");
    return gout;
}

void finalize_banded_grid_lock(Grid& grid, const std::vector<double>& s_lo,
                               const std::vector<double>& s_hi,
                               const std::vector<double>& target,
                               const std::vector<double>& data_w,
                               const SheetLockOptions& opt, double pitch_um,
                               SheetLockReport& report) {
    const std::size_t h = grid.mask.shape[0];
    const std::size_t w = grid.mask.shape[1];
    const std::size_t pixels = h * w;
    std::vector<double> s_cur(pixels, 0.0);
    const std::size_t sweeps = std::max<std::size_t>(1, opt.pixel_iterations);
    std::vector<double> h_right(pixels, 1.0), h_down(pixels, 1.0);
    auto update_huber = [&]() {
        detail::parallel_chunks(h, 8, [&](std::size_t, std::size_t, std::size_t rb, std::size_t re) {
            for (std::size_t r = rb; r < re; ++r) {
                for (std::size_t c = 0; c < w; ++c) {
                    const std::size_t pid = r * w + c;
                    if (!(grid.mask.data[pid] > 0.0)) continue;
                    if (c + 1 < w && grid.mask.data[pid + 1] > 0.0 && opt.huber_um > 0.0) {
                        const double d = std::abs(s_cur[pid] - s_cur[pid + 1]);
                        h_right[pid] = d > opt.huber_um ? opt.huber_um / d : 1.0;
                    }
                    if (r + 1 < h && grid.mask.data[pid + w] > 0.0 && opt.huber_um > 0.0) {
                        const double d = std::abs(s_cur[pid] - s_cur[pid + w]);
                        h_down[pid] = d > opt.huber_um ? opt.huber_um / d : 1.0;
                    }
                }
            }
        });
    };

    for (std::size_t sw = 0; sw < sweeps; ++sw) {
        if (sw > 0 && sw % 4 == 0) update_huber();
        for (std::size_t color = 0; color < 2; ++color) {
            detail::parallel_chunks(h, 8, [&](std::size_t, std::size_t, std::size_t rb, std::size_t re) {
                for (std::size_t r = rb; r < re; ++r) {
                    for (std::size_t c = ((r + color) & 1); c < w; c += 2) {
                        const std::size_t pid = r * w + c;
                        if (!(grid.mask.data[pid] > 0.0)) continue;
                        double num_s = data_w[pid] * target[pid];
                        double den_s = data_w[pid] + opt.anchor_weight;
                        if (c > 0 && grid.mask.data[pid - 1] > 0.0) {
                            const double wt = opt.pixel_smoothness * h_right[pid - 1];
                            num_s += wt * s_cur[pid - 1];
                            den_s += wt;
                        }
                        if (c + 1 < w && grid.mask.data[pid + 1] > 0.0) {
                            const double wt = opt.pixel_smoothness * h_right[pid];
                            num_s += wt * s_cur[pid + 1];
                            den_s += wt;
                        }
                        if (r > 0 && grid.mask.data[pid - w] > 0.0) {
                            const double wt = opt.pixel_smoothness * h_down[pid - w];
                            num_s += wt * s_cur[pid - w];
                            den_s += wt;
                        }
                        if (r + 1 < h && grid.mask.data[pid + w] > 0.0) {
                            const double wt = opt.pixel_smoothness * h_down[pid];
                            num_s += wt * s_cur[pid + w];
                            den_s += wt;
                        }
                        s_cur[pid] = (den_s > 0.0) ? std::clamp(num_s / den_s, s_lo[pid], s_hi[pid]) : 0.0;
                    }
                }
            });
        }
    }

    std::vector<Vec> p0_all(pixels, {0.0, 0.0, 0.0});
    std::vector<Vec> prev_normals(pixels, {0.0, 0.0, 1.0});
    std::vector<double> s_applied(pixels, 0.0);
    detail::parallel_chunks(h, 8, [&](std::size_t, std::size_t, std::size_t rb, std::size_t re) {
        for (std::size_t r = rb; r < re; ++r) {
            for (std::size_t c = 0; c < w; ++c) {
                const std::size_t pid = r * w + c;
                if (!(grid.mask.data[pid] > 0.0)) continue;
                const Vec p0{grid.xyz.data[pid * 3 + 0],
                             grid.xyz.data[pid * 3 + 1],
                             grid.xyz.data[pid * 3 + 2]};
                const Vec n = normalize_or(Vec{grid.normals.data[pid * 3 + 0],
                                               grid.normals.data[pid * 3 + 1],
                                               grid.normals.data[pid * 3 + 2]},
                                           {0.0, 0.0, 1.0});
                p0_all[pid] = p0;
                prev_normals[pid] = n;
                const double s = std::clamp(s_cur[pid], s_lo[pid], s_hi[pid]);
                s_applied[pid] = s;
                const Vec p1 = add(p0, scale(n, s));
                grid.xyz.data[pid * 3 + 0] = p1[0];
                grid.xyz.data[pid * 3 + 1] = p1[1];
                grid.xyz.data[pid * 3 + 2] = p1[2];
            }
        }
    });

    auto get_xyz_pid = [&](std::size_t pid) -> Vec {
        return {grid.xyz.data[pid * 3 + 0],
                grid.xyz.data[pid * 3 + 1],
                grid.xyz.data[pid * 3 + 2]};
    };

    // Exact lock-free per-vertex normal accumulation matching ascending (qr, qc) quad traversal.
    auto compute_vertex_normal = [&](std::size_t r, std::size_t c) -> Vec {
        Vec acc{0.0, 0.0, 0.0};
        const std::size_t pid = r * w + c;
        if (!(grid.mask.data[pid] > 0.0) || h < 2 || w < 2) return acc;
        const std::size_t qr_beg = (r >= 1) ? r : 1;
        const std::size_t qr_end = std::min(r + 1, h - 1);
        const std::size_t qc_beg = (c >= 1) ? c : 1;
        const std::size_t qc_end = std::min(c + 1, w - 1);
        auto add_if = [&](std::size_t i0, std::size_t i1, std::size_t i2) {
            if (i0 == pid || i1 == pid || i2 == pid) {
                const Vec c0 = get_xyz_pid(i0);
                const Vec c1 = get_xyz_pid(i1);
                const Vec c2 = get_xyz_pid(i2);
                acc = add(acc, cross(sub(c1, c0), sub(c2, c1)));
            }
        };
        for (std::size_t qr = qr_beg; qr <= qr_end; ++qr) {
            for (std::size_t qc = qc_beg; qc <= qc_end; ++qc) {
                const std::size_t a = (qr - 1) * w + qc - 1;
                const std::size_t b = (qr - 1) * w + qc;
                const std::size_t cc = qr * w + qc;
                const std::size_t d = qr * w + qc - 1;
                const bool ma = grid.mask.data[a] > 0.0;
                const bool mb = grid.mask.data[b] > 0.0;
                const bool mc = grid.mask.data[cc] > 0.0;
                const bool md = grid.mask.data[d] > 0.0;
                if (ma && mc) {
                    if (mb) add_if(a, b, cc);
                    if (md) add_if(cc, d, a);
                } else if (mb && md) {
                    if (ma) add_if(d, a, b);
                    if (mc) add_if(b, cc, d);
                }
            }
        }
        return acc;
    };

    if ((opt.anti_fold_min_cos > 0.0 || opt.pixel_max_stretch > 0.0) && h >= 2 && w >= 2) {
        const double eff_pitch = pitch_um > 0.0 ? pitch_um : 1.0;
        auto tri_stretch_parts = [&](const Vec& p, const Vec& q, const Vec& r,
                                     double& s_maj, double& s_min_inv) noexcept -> double {
            const Vec u = sub(q, p);
            const Vec v = sub(r, q);
            const Vec fn = cross(u, v);
            const double jac = norm(fn);
            if (!(jac > 1e-24 && std::isfinite(jac))) {
                s_maj = std::numeric_limits<double>::infinity();
                s_min_inv = std::numeric_limits<double>::infinity();
                return std::numeric_limits<double>::infinity();
            }
            const double uu = dot(u, u), vv = dot(v, v), uv = dot(u, v);
            const double major = std::sqrt(0.5 * (uu + vv + std::hypot(uu - vv, 2.0 * uv)));
            s_maj = major / eff_pitch;
            s_min_inv = eff_pitch * major / jac;
            return std::max(s_maj, s_min_inv);
        };

        struct BadTri {
            std::size_t i0, i1, i2;
            bool shrink;
        };

        std::vector<std::uint8_t> bad_px(pixels, 0), shrink_px(pixels, 0), smooth_px(pixels, 0);
        std::vector<std::uint8_t> dirty_v(pixels, 0), dirty_q(pixels, 0);
        std::vector<Vec> pass_nrm(pixels, {0.0, 0.0, 0.0});
        std::vector<std::size_t> bad_list, smooth_list, nrm_verts, cand_quads;
        std::vector<double> smooth_new_s;

        auto eval_quad = [&](std::size_t qr, std::size_t qc, int pass, std::vector<BadTri>& out_bad) {
            auto check_tri = [&](std::size_t i0, std::size_t i1, std::size_t i2) {
                const Vec& q0 = p0_all[i0];
                const Vec& q1 = p0_all[i1];
                const Vec& q2 = p0_all[i2];
                const Vec n0 = cross(sub(q1, q0), sub(q2, q1));
                const double n0_2 = norm2(n0);
                const Vec c0 = get_xyz_pid(i0);
                const Vec c1 = get_xyz_pid(i1);
                const Vec c2 = get_xyz_pid(i2);
                const Vec n1 = cross(sub(c1, c0), sub(c2, c1));
                const double n1_2 = norm2(n1);
                bool tri_bad = false;
                bool tri_shrink = false;
                if (opt.anti_fold_min_cos > 0.0 && n0_2 > 1e-24 &&
                    (!(n1_2 > 1e-24) || dot(n1, n0) < opt.anti_fold_min_cos * std::sqrt(n1_2 * n0_2))) {
                    tri_bad = true;
                    tri_shrink = true;
                }
                if (opt.pixel_max_stretch > 0.0) {
                    double s0_maj = 0.0, s0_min = 0.0, s1_maj = 0.0, s1_min = 0.0;
                    const double st0 = tri_stretch_parts(q0, q1, q2, s0_maj, s0_min);
                    const double st1 = tri_stretch_parts(c0, c1, c2, s1_maj, s1_min);
                    const double st_lim = std::max(opt.pixel_max_stretch,
                                                   std::isfinite(st0) ? st0 + 1e-6 : opt.pixel_max_stretch);
                    if (!std::isfinite(st1) || st1 > st_lim) {
                        tri_bad = true;
                        if (!std::isfinite(st1) || s1_min > st_lim || pass >= 8) tri_shrink = true;
                    }
                }
                if (n0_2 > 1e-24 && n1_2 > 1e-24) {
                    const double n1_len = std::sqrt(n1_2);
                    for (std::size_t q : {i0, i1, i2}) {
                        const double pn2 = norm2(pass_nrm[q]);
                        if (pn2 > 1e-24 && dot(pass_nrm[q], n1) < 0.05 * std::sqrt(pn2) * n1_len) {
                            tri_bad = true;
                            tri_shrink = true;
                            break;
                        }
                    }
                }
                if (tri_bad) out_bad.push_back(BadTri{i0, i1, i2, tri_shrink});
            };
            const std::size_t a = (qr - 1) * w + qc - 1;
            const std::size_t b = (qr - 1) * w + qc;
            const std::size_t cc = qr * w + qc;
            const std::size_t d = qr * w + qc - 1;
            const bool ma = grid.mask.data[a] > 0.0;
            const bool mb = grid.mask.data[b] > 0.0;
            const bool mc = grid.mask.data[cc] > 0.0;
            const bool md = grid.mask.data[d] > 0.0;
            if (ma && mc) {
                if (mb) check_tri(a, b, cc);
                if (md) check_tri(cc, d, a);
            } else if (mb && md) {
                if (ma) check_tri(d, a, b);
                if (mc) check_tri(b, cc, d);
            }
        };

        const std::size_t max_nt = detail::surface_max_threads();
        std::vector<std::vector<BadTri>> tl_bad(max_nt);
        bool full_sweep = true;
        // Dense frontier threshold: when bad triangles exceed ~1.5% of the grid, a parallel
        // cache-friendly row-sweep is orders of magnitude faster than building
        // random-access active-set lists single-threaded on 300M+ pixel sheets.
        const std::size_t dense_threshold = std::max<std::size_t>(65536, pixels / 64);

        for (int pass = 0; pass < 48; ++pass) {
            for (auto& v : tl_bad) v.clear();

            if (full_sweep) {
                // Full parallel sweep: compute exact per-vertex normals and evaluate all quads.
                detail::parallel_chunks(h, 8, [&](std::size_t, std::size_t, std::size_t rb, std::size_t re) {
                    for (std::size_t r = rb; r < re; ++r) {
                        for (std::size_t c = 0; c < w; ++c) {
                            const std::size_t pid = r * w + c;
                            if (grid.mask.data[pid] > 0.0) pass_nrm[pid] = compute_vertex_normal(r, c);
                        }
                    }
                });
                detail::parallel_chunks(h - 1, 8, [&](std::size_t tid, std::size_t, std::size_t qb, std::size_t qe) {
                    auto& out = tl_bad[tid];
                    for (std::size_t qr = qb + 1; qr <= qe; ++qr) {
                        for (std::size_t qc = 1; qc < w; ++qc) {
                            eval_quad(qr, qc, pass, out);
                        }
                    }
                });
            } else {
                // Exact active-set frontier: update pass_nrm only within Chebyshev distance <= 1 of
                // moved pixels and re-evaluate only quads touching those vertices ([pr-1..pr+2]).
                if (nrm_verts.size() >= 4096) {
                    detail::parallel_chunks(
                        nrm_verts.size(), 1024, [&](std::size_t, std::size_t, std::size_t ib, std::size_t ie) {
                            for (std::size_t i = ib; i < ie; ++i) {
                                const std::size_t pid = nrm_verts[i];
                                pass_nrm[pid] = compute_vertex_normal(pid / w, pid % w);
                            }
                        });
                } else {
                    for (const std::size_t pid : nrm_verts) {
                        pass_nrm[pid] = compute_vertex_normal(pid / w, pid % w);
                    }
                }
                if (cand_quads.size() >= 4096) {
                    detail::parallel_chunks(
                        cand_quads.size(), 1024, [&](std::size_t tid, std::size_t, std::size_t ib, std::size_t ie) {
                            auto& out = tl_bad[tid];
                            for (std::size_t i = ib; i < ie; ++i) {
                                const std::size_t qid = cand_quads[i];
                                eval_quad(qid / w, qid % w, pass, out);
                            }
                        });
                } else {
                    auto& out = tl_bad[0];
                    for (const std::size_t qid : cand_quads) {
                        eval_quad(qid / w, qid % w, pass, out);
                    }
                }
            }

            std::size_t n_bad = 0;
            for (const auto& v : tl_bad) n_bad += v.size();
            if (n_bad == 0) break;

            if (n_bad >= dense_threshold) {
                // Parallel dense update: mark bad_px/shrink_px, smooth 4-neighborhood into s_cur,
                // apply to grid.xyz, and clear flags — all in cache-friendly parallel row sweeps.
                detail::parallel_chunks(tl_bad.size(), 1, [&](std::size_t, std::size_t, std::size_t tb, std::size_t te) {
                    for (std::size_t t = tb; t < te; ++t) {
                        for (const auto& bt : tl_bad[t]) {
                            for (const std::size_t pid : {bt.i0, bt.i1, bt.i2}) {
                                std::atomic_ref<std::uint8_t>(bad_px[pid]).store(1, std::memory_order_relaxed);
                                if (bt.shrink) {
                                    std::atomic_ref<std::uint8_t>(shrink_px[pid]).store(1, std::memory_order_relaxed);
                                }
                            }
                        }
                    }
                });
                detail::parallel_chunks(h, 8, [&](std::size_t, std::size_t, std::size_t rb, std::size_t re) {
                    for (std::size_t r = rb; r < re; ++r) {
                        for (std::size_t c = 0; c < w; ++c) {
                            const std::size_t pid = r * w + c;
                            if (!(grid.mask.data[pid] > 0.0)) continue;
                            const bool in_smooth =
                                bad_px[pid] != 0 ||
                                (c > 0 && bad_px[pid - 1] != 0) ||
                                (c + 1 < w && bad_px[pid + 1] != 0) ||
                                (r > 0 && bad_px[pid - w] != 0) ||
                                (r + 1 < h && bad_px[pid + w] != 0);
                            if (!in_smooth) continue;
                            smooth_px[pid] = 1;
                            double sum_nbr = 0.0;
                            int cnt_nbr = 0;
                            if (c > 0 && grid.mask.data[pid - 1] > 0.0) { sum_nbr += s_applied[pid - 1]; ++cnt_nbr; }
                            if (c + 1 < w && grid.mask.data[pid + 1] > 0.0) { sum_nbr += s_applied[pid + 1]; ++cnt_nbr; }
                            if (r > 0 && grid.mask.data[pid - w] > 0.0) { sum_nbr += s_applied[pid - w]; ++cnt_nbr; }
                            if (r + 1 < h && grid.mask.data[pid + w] > 0.0) { sum_nbr += s_applied[pid + w]; ++cnt_nbr; }
                            double s_cand = cnt_nbr > 0
                                                ? (0.5 * s_applied[pid] + 0.5 * (sum_nbr / static_cast<double>(cnt_nbr)))
                                                : s_applied[pid];
                            if (shrink_px[pid]) s_cand *= 0.85;
                            s_cur[pid] = std::clamp(s_cand, s_lo[pid], s_hi[pid]);
                        }
                    }
                });
                detail::parallel_chunks(h, 8, [&](std::size_t, std::size_t, std::size_t rb, std::size_t re) {
                    for (std::size_t r = rb; r < re; ++r) {
                        for (std::size_t c = 0; c < w; ++c) {
                            const std::size_t pid = r * w + c;
                            if (smooth_px[pid]) {
                                s_applied[pid] = s_cur[pid];
                                const Vec p1 = add(p0_all[pid], scale(prev_normals[pid], s_applied[pid]));
                                grid.xyz.data[pid * 3 + 0] = p1[0];
                                grid.xyz.data[pid * 3 + 1] = p1[1];
                                grid.xyz.data[pid * 3 + 2] = p1[2];
                                smooth_px[pid] = 0;
                            }
                            if (bad_px[pid]) {
                                bad_px[pid] = 0;
                                shrink_px[pid] = 0;
                            }
                        }
                    }
                });
                full_sweep = true;
                continue;
            }
            full_sweep = false;

            bad_list.clear();
            for (const auto& v : tl_bad) {
                for (const auto& bt : v) {
                    for (const std::size_t pid : {bt.i0, bt.i1, bt.i2}) {
                        if (!bad_px[pid]) {
                            bad_px[pid] = 1;
                            bad_list.push_back(pid);
                        }
                        if (bt.shrink) shrink_px[pid] = 1;
                    }
                }
            }

            smooth_list.clear();
            for (const std::size_t pid : bad_list) {
                if (!smooth_px[pid]) {
                    smooth_px[pid] = 1;
                    smooth_list.push_back(pid);
                }
                const std::size_t r = pid / w;
                const std::size_t c = pid % w;
                auto mark_nbr = [&](std::size_t nb) {
                    if (grid.mask.data[nb] > 0.0 && !smooth_px[nb]) {
                        smooth_px[nb] = 1;
                        smooth_list.push_back(nb);
                    }
                };
                if (c > 0) mark_nbr(pid - 1);
                if (c + 1 < w) mark_nbr(pid + 1);
                if (r > 0) mark_nbr(pid - w);
                if (r + 1 < h) mark_nbr(pid + w);
            }

            smooth_new_s.resize(smooth_list.size());
            auto calc_smooth = [&](std::size_t ib, std::size_t ie) {
                for (std::size_t i = ib; i < ie; ++i) {
                    const std::size_t pid = smooth_list[i];
                    if (!(grid.mask.data[pid] > 0.0)) {
                        smooth_new_s[i] = s_applied[pid];
                        continue;
                    }
                    const std::size_t r = pid / w;
                    const std::size_t c = pid % w;
                    double sum_nbr = 0.0;
                    int cnt_nbr = 0;
                    if (c > 0 && grid.mask.data[pid - 1] > 0.0) { sum_nbr += s_applied[pid - 1]; ++cnt_nbr; }
                    if (c + 1 < w && grid.mask.data[pid + 1] > 0.0) { sum_nbr += s_applied[pid + 1]; ++cnt_nbr; }
                    if (r > 0 && grid.mask.data[pid - w] > 0.0) { sum_nbr += s_applied[pid - w]; ++cnt_nbr; }
                    if (r + 1 < h && grid.mask.data[pid + w] > 0.0) { sum_nbr += s_applied[pid + w]; ++cnt_nbr; }
                    double s_cand = cnt_nbr > 0
                                        ? (0.5 * s_applied[pid] + 0.5 * (sum_nbr / static_cast<double>(cnt_nbr)))
                                        : s_applied[pid];
                    if (shrink_px[pid]) s_cand *= 0.85;
                    smooth_new_s[i] = std::clamp(s_cand, s_lo[pid], s_hi[pid]);
                }
            };
            if (smooth_list.size() >= 8192) {
                detail::parallel_chunks(
                    smooth_list.size(), 2048, [&](std::size_t, std::size_t, std::size_t ib, std::size_t ie) {
                        calc_smooth(ib, ie);
                    });
            } else {
                calc_smooth(0, smooth_list.size());
            }

            for (std::size_t i = 0; i < smooth_list.size(); ++i) {
                const std::size_t pid = smooth_list[i];
                if (!(grid.mask.data[pid] > 0.0)) continue;
                s_applied[pid] = smooth_new_s[i];
                const Vec p1 = add(p0_all[pid], scale(prev_normals[pid], s_applied[pid]));
                grid.xyz.data[pid * 3 + 0] = p1[0];
                grid.xyz.data[pid * 3 + 1] = p1[1];
                grid.xyz.data[pid * 3 + 2] = p1[2];
            }

            if (pass + 1 < 48) {
                nrm_verts.clear();
                cand_quads.clear();
                for (const std::size_t pid : smooth_list) {
                    const std::size_t pr = pid / w;
                    const std::size_t pc = pid % w;
                    const std::size_t vr_beg = (pr >= 1) ? (pr - 1) : 0;
                    const std::size_t vr_end = std::min(pr + 1, h - 1);
                    const std::size_t vc_beg = (pc >= 1) ? (pc - 1) : 0;
                    const std::size_t vc_end = std::min(pc + 1, w - 1);
                    for (std::size_t vr = vr_beg; vr <= vr_end; ++vr) {
                        for (std::size_t vc = vc_beg; vc <= vc_end; ++vc) {
                            const std::size_t vid = vr * w + vc;
                            if (grid.mask.data[vid] > 0.0 && !dirty_v[vid]) {
                                dirty_v[vid] = 1;
                                nrm_verts.push_back(vid);
                            }
                        }
                    }
                    const std::size_t qr_beg = (pr >= 2) ? (pr - 1) : 1;
                    const std::size_t qr_end = std::min(pr + 2, h - 1);
                    const std::size_t qc_beg = (pc >= 2) ? (pc - 1) : 1;
                    const std::size_t qc_end = std::min(pc + 2, w - 1);
                    for (std::size_t qr = qr_beg; qr <= qr_end; ++qr) {
                        for (std::size_t qc = qc_beg; qc <= qc_end; ++qc) {
                            const std::size_t qid = qr * w + qc;
                            if (!dirty_q[qid]) {
                                dirty_q[qid] = 1;
                                cand_quads.push_back(qid);
                            }
                        }
                    }
                }
                for (const std::size_t vid : nrm_verts) dirty_v[vid] = 0;
                for (const std::size_t qid : cand_quads) dirty_q[qid] = 0;
            }

            for (const std::size_t pid : bad_list) {
                bad_px[pid] = 0;
                shrink_px[pid] = 0;
            }
            for (const std::size_t pid : smooth_list) {
                smooth_px[pid] = 0;
            }
        }
    }

    std::vector<double> abs_px;
    abs_px.reserve(pixels);
    double max_s = 0.0;
    for (std::size_t pid = 0; pid < pixels; ++pid) {
        if (grid.mask.data[pid] > 0.0) {
            const double a = std::abs(s_applied[pid]);
            abs_px.push_back(a);
            max_s = std::max(max_s, a);
        }
    }
    std::vector<Vec> raw_normals(pixels, {0.0, 0.0, 0.0});
    std::vector<std::uint8_t> has_raw(pixels, 0);
    const std::size_t vote_nt = detail::surface_max_threads();
    std::vector<double> tl_vote(vote_nt, 0.0);
    if (h >= 2 && w >= 2) {
        detail::parallel_chunks(h, 8, [&](std::size_t tid, std::size_t, std::size_t rb, std::size_t re) {
            double lv = 0.0;
            for (std::size_t r = rb; r < re; ++r) {
                for (std::size_t c = 0; c < w; ++c) {
                    const std::size_t pid = r * w + c;
                    if (!(grid.mask.data[pid] > 0.0)) continue;
                    const Vec rn = compute_vertex_normal(r, c);
                    if (norm2(rn) > 1e-24) {
                        const Vec n = normalize_or(rn, prev_normals[pid]);
                        raw_normals[pid] = n;
                        has_raw[pid] = 1;
                        lv += dot(n, prev_normals[pid]);
                    }
                }
            }
            tl_vote[tid] = lv;
        });
    }
    double global_vote = 0.0;
    for (double lv : tl_vote) global_vote += lv;
    const double global_sign = global_vote < 0.0 ? -1.0 : 1.0;
    detail::parallel_chunks(h, 8, [&](std::size_t, std::size_t, std::size_t rb, std::size_t re) {
        for (std::size_t r = rb; r < re; ++r) {
            for (std::size_t c = 0; c < w; ++c) {
                const std::size_t pid = r * w + c;
                if (!(grid.mask.data[pid] > 0.0)) continue;
                const Vec n = has_raw[pid] ? scale(raw_normals[pid], global_sign) : prev_normals[pid];
                grid.normals.data[pid * 3 + 0] = n[0];
                grid.normals.data[pid * 3 + 1] = n[1];
                grid.normals.data[pid * 3 + 2] = n[2];
            }
        }
    });
    report.pixels_refined = abs_px.size();
    report.pixel_shift_um_p95 = percentile(abs_px, 0.95);
    if (report.vertices_total == 0) {
        report.shift_um_median = percentile(abs_px, 0.5);
        report.shift_um_p95 = report.pixel_shift_um_p95;
        report.shift_um_max = std::max(report.shift_um_max, max_s);
    }
}

std::string format_sheet_dir(std::size_t idx) {
    char buf[32]{};
    (void)std::snprintf(buf, sizeof buf, "sheet-%04zu", idx);
    return std::string(buf);
}

std::vector<std::vector<std::size_t>> partition_grid_into_z_slabs(
    Grid& grid, const Geometry& field_geo, std::size_t z_lo, std::size_t slab_h, std::size_t num_slabs) {
    const std::size_t g_pixels = grid.mask.data.size();
    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    std::vector<std::vector<std::size_t>> slab_pids_all(num_slabs);
    for (std::size_t pid = 0; pid < g_pixels; ++pid) {
        if (!(grid.mask.data[pid] > 0.0)) continue;
        const double pz = grid.xyz.data[pid * 3 + 2];
        if (!std::isfinite(pz)) {
            grid.mask.data[pid] = 0.0;
            for (int d = 0; d < 3; ++d) {
                grid.xyz.data[pid * 3 + d] = nan_v;
                grid.normals.data[pid * 3 + d] = nan_v;
            }
            continue;
        }
        const double z_rel = (pz - field_geo.origin[2]) / field_geo.spacing[2] - static_cast<double>(z_lo);
        std::size_t bi = 0;
        if (z_rel > 0.0) {
            const double bf = std::floor(z_rel / static_cast<double>(slab_h));
            bi = (bf >= static_cast<double>(num_slabs))
                     ? (num_slabs - 1)
                     : static_cast<std::size_t>(bf);
        }
        slab_pids_all[bi].push_back(pid);
    }
    return slab_pids_all;
}

void project_slab_pixels_to_isosurface(
    Grid& grid, const std::vector<std::size_t>& slab_pids,
    const Array& b_field, const Array& b_mask, const Geometry& b_geo,
    double sheet_step, double target_base, const SurfaceNetsOptions& sn_opt,
    double h_fd, double max_iso_shift) {
    if (slab_pids.empty()) return;
    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    const std::size_t bnz = b_field.shape[0], bny = b_field.shape[1], bnx = b_field.shape[2];
    detail::parallel_chunks(slab_pids.size(), 1024, [&](std::size_t, std::size_t, std::size_t ib, std::size_t ie) {
        for (std::size_t k = ib; k < ie; ++k) {
            const std::size_t pid = slab_pids[k];
            Vec p{grid.xyz.data[pid * 3 + 0],
                  grid.xyz.data[pid * 3 + 1],
                  grid.xyz.data[pid * 3 + 2]};
            if (!(std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]))) {
                grid.mask.data[pid] = 0.0;
                for (int d = 0; d < 3; ++d) {
                    grid.xyz.data[pid * 3 + d] = nan_v;
                    grid.normals.data[pid * 3 + d] = nan_v;
                }
                continue;
            }
            Vec n = normalize_or(Vec{grid.normals.data[pid * 3 + 0],
                                     grid.normals.data[pid * 3 + 1],
                                     grid.normals.data[pid * 3 + 2]},
                                 {1.0, 0.0, 0.0});
            double total_s = 0.0;
            for (int it = 0; it < 6; ++it) {
                double w0 = 0.0;
                if (!sample_field_only(b_field, b_geo, p, w0)) break;
                const double th0 = turn_angle_raw(p, sn_opt.turn->umbilicus);
                const double err = (w0 / sheet_step) -
                                   static_cast<double>(sn_opt.turn->h) * (th0 / kTau) - target_base;
                if (!std::isfinite(err) || std::abs(err) < 1e-4 || std::abs(err) > 0.75) break;
                const double dp = field_delta_sheets(
                    b_field, b_geo, sheet_step, w0, th0, add(p, scale(n, h_fd)), sn_opt.turn);
                const double dm = field_delta_sheets(
                    b_field, b_geo, sheet_step, w0, th0, add(p, scale(n, -h_fd)), sn_opt.turn);
                if (!std::isfinite(dp) || !std::isfinite(dm)) break;
                const double dw_ds = (dp - dm) / (2.0 * h_fd);
                if (std::abs(dw_ds) < 1e-6) break;
                double ds = std::clamp(-err / dw_ds, -25.0, 25.0);
                if (std::abs(total_s + ds) > max_iso_shift) {
                    ds = std::clamp(total_s + ds, -max_iso_shift, max_iso_shift) - total_s;
                }
                const Vec cand = add(p, scale(n, ds));
                const double err_cand = target_sheet_deviation(
                    b_field, b_geo, sheet_step, cand, target_base, sn_opt.turn);
                if (!std::isfinite(err_cand) || std::abs(err_cand) >= std::abs(err)) break;
                p = cand;
                total_s += ds;
            }

            // Full-res 1x cell checks for finiteness, require_mask, and jump_guard_turns.
            bool veto = false;
            const double gx = (p[0] - b_geo.origin[0]) / b_geo.spacing[0];
            const double gy = (p[1] - b_geo.origin[1]) / b_geo.spacing[1];
            const double gz = (p[2] - b_geo.origin[2]) / b_geo.spacing[2];
            const bool in_bounds = std::isfinite(gx) && std::isfinite(gy) && std::isfinite(gz) &&
                                   gx >= 0.0 && gy >= 0.0 && gz >= 0.0 &&
                                   gx <= static_cast<double>(bnx - 1) &&
                                   gy <= static_cast<double>(bny - 1) &&
                                   gz <= static_cast<double>(bnz - 1);
            if (!in_bounds) {
                if (sn_opt.require_mask) veto = true;
            } else {
                const std::size_t ix0 = std::min(static_cast<std::size_t>(gx), bnx - 2);
                const std::size_t iy0 = std::min(static_cast<std::size_t>(gy), bny - 2);
                const std::size_t iz0 = std::min(static_cast<std::size_t>(gz), bnz - 2);
                const double th_ref = turn_angle_raw(p, sn_opt.turn->umbilicus);
                double wmin = std::numeric_limits<double>::infinity();
                double wmax = -std::numeric_limits<double>::infinity();
                for (std::size_t dz = 0; dz < 2 && !veto; ++dz) {
                    const double cz_um = b_geo.origin[2] + static_cast<double>(iz0 + dz) * b_geo.spacing[2];
                    const Vec ax = umbilicus_at(sn_opt.turn->umbilicus, cz_um);
                    for (std::size_t dy = 0; dy < 2 && !veto; ++dy) {
                        const double cy_um = b_geo.origin[1] + static_cast<double>(iy0 + dy) * b_geo.spacing[1];
                        for (std::size_t dx = 0; dx < 2; ++dx) {
                            const std::size_t cidx = ((iz0 + dz) * bny + (iy0 + dy)) * bnx + (ix0 + dx);
                            const double fv = b_field.data[cidx];
                            if (!std::isfinite(fv)) {
                                veto = true;
                                break;
                            }
                            if (sn_opt.require_mask && !b_mask.data.empty() && !(b_mask.data[cidx] > 0.0)) {
                                veto = true;
                                break;
                            }
                            if (sn_opt.jump_guard_turns > 0.0) {
                                const double cx_um = b_geo.origin[0] + static_cast<double>(ix0 + dx) * b_geo.spacing[0];
                                double th_c = std::atan2(cy_um - ax[1], cx_um - ax[0]);
                                if (th_c < 0.0) th_c += kTau;
                                const double th_u = th_ref + std::remainder(th_c - th_ref, kTau);
                                const double wc = fv / sheet_step -
                                                  static_cast<double>(sn_opt.turn->h) * (th_u / kTau);
                                if (!std::isfinite(wc)) { veto = true; break; }
                                wmin = std::min(wmin, wc);
                                wmax = std::max(wmax, wc);
                            }
                        }
                    }
                }
                if (!veto && sn_opt.jump_guard_turns > 0.0 && (wmax - wmin) > sn_opt.jump_guard_turns) {
                    veto = true;
                }
            }
            if (veto) {
                grid.mask.data[pid] = 0.0;
                for (int d = 0; d < 3; ++d) {
                    grid.xyz.data[pid * 3 + d] = nan_v;
                    grid.normals.data[pid * 3 + d] = nan_v;
                }
                continue;
            }

            // Recompute analytical full-res W_local gradient aligned with prior normal.
            double wv = 0.0;
            Vec gw{};
            if (sample_field_grad(b_field, b_geo, p, wv, gw)) {
                const Vec ax = umbilicus_at(sn_opt.turn->umbilicus, p[2]);
                const double dx = p[0] - ax[0], dy = p[1] - ax[1];
                const double r2 = dx * dx + dy * dy;
                Vec g_loc{gw[0] / sheet_step, gw[1] / sheet_step, gw[2] / sheet_step};
                if (r2 > 1e-6) {
                    const double c_th = static_cast<double>(sn_opt.turn->h) / (kTau * r2);
                    g_loc[0] -= c_th * (-dy);
                    g_loc[1] -= c_th * (dx);
                }
                if (norm2(g_loc) > 1e-18) {
                    Vec gn = normalize_or(g_loc, n);
                    if (dot(gn, n) < 0.0) gn = scale(gn, -1.0);
                    n = gn;
                }
            }
            for (int d = 0; d < 3; ++d) {
                grid.xyz.data[pid * 3 + d] = p[d];
                grid.normals.data[pid * 3 + d] = n[d];
            }
        }
    });
}

void collect_slab_prefetch_coords(
    const Grid& grid, const std::vector<std::size_t>& slab_pids,
    const ZarrCache* vc, const Geometry& vgeo, double max_lock_um,
    std::vector<Shape>& coords, std::unordered_set<std::uint64_t>& seen) {
    if (!vc || slab_pids.empty()) return;
    const auto& vs = vc->shape();
    const auto& cs = vc->chunks();
    const std::size_t ny_c = (vs[1] + cs[1] - 1) / cs[1];
    const std::size_t nx_c = (vs[2] + cs[2] - 1) / cs[2];
    const double max_vsp = std::max({vgeo.spacing[0], vgeo.spacing[1], vgeo.spacing[2]});
    const double pad_um = std::max(max_lock_um, 60.0) + 2.0 * max_vsp;
    std::array<std::size_t, 3> prev_c{kAbsentSz, kAbsentSz, kAbsentSz};
    for (const std::size_t pid : slab_pids) {
        if (!(grid.mask.data[pid] > 0.0)) continue;
        const double px = grid.xyz.data[pid * 3 + 0];
        const double py = grid.xyz.data[pid * 3 + 1];
        const double pz = grid.xyz.data[pid * 3 + 2];
        if (!(std::isfinite(px) && std::isfinite(py) && std::isfinite(pz))) continue;
        const std::array<double, 3> p_zyx{pz, py, px};
        std::size_t c_lo[3], c_hi[3];
        bool oob = false;
        for (int d = 0; d < 3; ++d) {
            const int gd = 2 - d;
            const double g0 = (p_zyx[d] - pad_um - vgeo.origin[gd]) / vgeo.spacing[gd];
            const double g1 = (p_zyx[d] + pad_um - vgeo.origin[gd]) / vgeo.spacing[gd];
            const double vmax = static_cast<double>(vs[d] - 1);
            if (!std::isfinite(g0) || !std::isfinite(g1) || g1 < 0.0 || g0 > vmax) {
                oob = true;
                break;
            }
            const std::size_t i0 = static_cast<std::size_t>(std::clamp(std::floor(g0), 0.0, vmax));
            const std::size_t i1 = static_cast<std::size_t>(std::clamp(std::ceil(g1), 0.0, vmax));
            c_lo[d] = i0 / cs[d];
            c_hi[d] = i1 / cs[d];
        }
        if (oob) continue;
        if (c_lo[0] == c_hi[0] && c_lo[1] == c_hi[1] && c_lo[2] == c_hi[2] &&
            c_lo[0] == prev_c[0] && c_lo[1] == prev_c[1] && c_lo[2] == prev_c[2]) continue;
        prev_c = {c_lo[0], c_lo[1], c_lo[2]};
        for (std::size_t cz = c_lo[0]; cz <= c_hi[0]; ++cz) {
            for (std::size_t cy = c_lo[1]; cy <= c_hi[1]; ++cy) {
                for (std::size_t cx = c_lo[2]; cx <= c_hi[2]; ++cx) {
                    const std::uint64_t key =
                        (static_cast<std::uint64_t>(cz) * ny_c + cy) * nx_c + cx;
                    if (seen.insert(key).second) coords.push_back({cz, cy, cx});
                }
            }
        }
    }
}

struct SlabLockAccum {
    std::atomic<std::size_t> attempted{0}, measured{0}, locked{0}, clamped{0};
    double gain_sum = 0.0;
    double max_delta_sheets = 0.0;
    std::mutex mu;
};

void scan_slab_ct_profiles(
    const Grid& grid, const std::vector<std::size_t>& slab_pids,
    const Array& b_field, const Geometry& b_geo, double sheet_step, double target_base,
    const SurfaceNetsOptions& sn_opt, const SheetLockOptions& sl_opt,
    double max_lock_um, double total_side_offset,
    const BrickSampler& ct, const BrickSampler& prob,
    std::vector<double>& s_lo, std::vector<double>& s_hi,
    std::vector<double>& target_arr, std::vector<double>& data_w,
    SlabLockAccum& accum) {
    if (slab_pids.empty()) return;
    const bool scan_vol = ct.valid() || prob.valid();
    const double min_ct_sp = ct.valid()
        ? std::min({ct.geometry().spacing[0], ct.geometry().spacing[1], ct.geometry().spacing[2]})
        : std::min({b_geo.spacing[0], b_geo.spacing[1], b_geo.spacing[2]});
    const double ds = sl_opt.sample_step_um > 0.0 ? sl_opt.sample_step_um : 0.5 * min_ct_sp;
    const double min_px_scan_half = std::max(3.5 * ds, 2.0 * sl_opt.ct_sigma_um);
    GaussianKernelLut g_lut;
    if (scan_vol) {
        const std::size_t max_scan_pts =
            static_cast<std::size_t>(std::ceil(
                2.0 * std::max(max_lock_um, min_px_scan_half) / std::max(ds, 1e-6))) + 16;
        g_lut.build(ds, sl_opt.ct_sigma_um, std::max<std::size_t>(128, max_scan_pts));
    }
    const std::optional<double> tb_opt(target_base);

    const Geometry& sort_geo = ct.valid() ? ct.geometry() : (prob.valid() ? prob.geometry() : b_geo);
    std::vector<std::pair<std::uint64_t, std::size_t>> keyed_pids;
    keyed_pids.reserve(slab_pids.size());
    for (const std::size_t pid : slab_pids) {
        if (!(grid.mask.data[pid] > 0.0)) continue;
        const double px = grid.xyz.data[pid * 3 + 0];
        const double py = grid.xyz.data[pid * 3 + 1];
        const double pz = grid.xyz.data[pid * 3 + 2];
        if (!(std::isfinite(px) && std::isfinite(py) && std::isfinite(pz))) continue;
        const double gx = std::clamp((px - sort_geo.origin[0]) / sort_geo.spacing[0], 0.0, 1e12);
        const double gy = std::clamp((py - sort_geo.origin[1]) / sort_geo.spacing[1], 0.0, 1e12);
        const double gz = std::clamp((pz - sort_geo.origin[2]) / sort_geo.spacing[2], 0.0, 1e12);
        const std::uint64_t cx = (static_cast<std::uint64_t>(gx) >> 7) & 0xFFFFFu;
        const std::uint64_t cy = (static_cast<std::uint64_t>(gy) >> 7) & 0xFFFFFu;
        const std::uint64_t cz = (static_cast<std::uint64_t>(gz) >> 7) & 0xFFFFFu;
        keyed_pids.emplace_back((cz << 40) | (cy << 20) | cx, pid);
    }
    std::sort(keyed_pids.begin(), keyed_pids.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    detail::parallel_chunks(keyed_pids.size(), 1024, [&](std::size_t, std::size_t, std::size_t ib, std::size_t ie) {
        BrickSampler::ReaderState ct_state, pr_state;
        ProfileScratch prof_sc;
        std::size_t loc_att = 0, loc_meas = 0, loc_lk = 0, loc_clamp = 0;
        double loc_gain = 0.0, loc_max_ds = 0.0;
        for (std::size_t k = ib; k < ie; ++k) {
            const std::size_t pid = keyed_pids[k].second;
            if (!(grid.mask.data[pid] > 0.0)) continue;
            const Vec p0{grid.xyz.data[pid * 3 + 0],
                         grid.xyz.data[pid * 3 + 1],
                         grid.xyz.data[pid * 3 + 2]};
            const Vec n = normalize_or(Vec{grid.normals.data[pid * 3 + 0],
                                           grid.normals.data[pid * 3 + 1],
                                           grid.normals.data[pid * 3 + 2]},
                                       {0.0, 0.0, 1.0});
            const double loc_pitch = find_local_pitch(
                b_field, b_geo, sheet_step, p0, sl_opt.min_pitch_um, sl_opt.max_pitch_um);
            const double s_max = std::min(max_lock_um, sl_opt.max_shift_sheets * loc_pitch);
            double lo = 0.0, hi = 0.0;
            find_contiguous_bounds(b_field, b_geo, sheet_step, p0, n, s_max, ds,
                                   sl_opt.max_shift_sheets, sn_opt.turn, tb_opt, lo, hi);
            double w0 = 0.0;
            double th0 = 0.0;
            bool has_w0_loc = false;
            if (sample_field_only(b_field, b_geo, p0, w0)) {
                has_w0_loc = true;
                th0 = turn_angle_raw(p0, sn_opt.turn->umbilicus);
                const double d0_t = target_sheet_deviation(b_field, b_geo, sheet_step, p0, target_base, sn_opt.turn);
                const double t_bnd = std::isfinite(d0_t) ? std::max(sl_opt.max_shift_sheets, std::abs(d0_t))
                                                         : sl_opt.max_shift_sheets;
                bool unused = false;
                lo = clamp_shift_continuous(b_field, b_geo, sheet_step, p0, n, w0, th0, lo,
                                            sl_opt.max_shift_sheets, sn_opt.turn, tb_opt, t_bnd, unused);
                hi = clamp_shift_continuous(b_field, b_geo, sheet_step, p0, n, w0, th0, hi,
                                            sl_opt.max_shift_sheets, sn_opt.turn, tb_opt, t_bnd, unused);
            }
            s_lo[pid] = lo;
            s_hi[pid] = hi;
            if (scan_vol) {
                const double scan_sheets = std::max(sl_opt.max_shift_sheets, 0.35);
                const double s_scan_max = std::max(s_max, std::min(0.35 * loc_pitch, min_px_scan_half));
                double scan_lo = lo, scan_hi = hi;
                if (scan_hi - scan_lo < 2.5 * ds && s_scan_max > s_max) {
                    find_contiguous_bounds(b_field, b_geo, sheet_step, p0, n, s_scan_max, ds,
                                           scan_sheets, sn_opt.turn, tb_opt, scan_lo, scan_hi);
                }
                ++loc_att;
                const PeakEstimate pk = scan_normal_profile_fast(
                    p0, n, scan_lo, scan_hi, ds, ct, ct_state, prob, pr_state, sl_opt, g_lut, prof_sc);
                if (pk.measured) ++loc_meas;
                if (pk.valid) {
                    const double raw_tgt = pk.shift_um + total_side_offset;
                    const double tgt = std::clamp(raw_tgt, lo, hi);
                    if (pk.clamped || tgt != raw_tgt) ++loc_clamp;
                    ++loc_lk;
                    if (ct.valid()) {
                        double c0 = 0.0, c1 = 0.0;
                        if (ct.sample(p0, ct_state, c0) &&
                            ct.sample(add(p0, scale(n, tgt)), ct_state, c1)) {
                            loc_gain += (c1 - c0);
                        }
                    }
                    target_arr[pid] = tgt;
                    data_w[pid] = 1.0;
                } else if (std::abs(total_side_offset) > 1e-9) {
                    target_arr[pid] = std::clamp(total_side_offset, lo, hi);
                    data_w[pid] = 0.5;
                }
            } else if (std::abs(total_side_offset) > 1e-9) {
                target_arr[pid] = std::clamp(total_side_offset, lo, hi);
                data_w[pid] = 1.0;
            }
            if (has_w0_loc) {
                const double d_lo = std::abs(field_delta_sheets(
                    b_field, b_geo, sheet_step, w0, th0, add(p0, scale(n, lo)), sn_opt.turn));
                const double d_hi = std::abs(field_delta_sheets(
                    b_field, b_geo, sheet_step, w0, th0, add(p0, scale(n, hi)), sn_opt.turn));
                if (std::isfinite(d_lo)) loc_max_ds = std::max(loc_max_ds, d_lo);
                if (std::isfinite(d_hi)) loc_max_ds = std::max(loc_max_ds, d_hi);
            }
        }
        accum.attempted.fetch_add(loc_att, std::memory_order_relaxed);
        accum.measured.fetch_add(loc_meas, std::memory_order_relaxed);
        accum.locked.fetch_add(loc_lk, std::memory_order_relaxed);
        accum.clamped.fetch_add(loc_clamp, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(accum.mu);
        accum.gain_sum += loc_gain;
        accum.max_delta_sheets = std::max(accum.max_delta_sheets, loc_max_ds);
    });
}

bool try_extract_surface_nets_nonempty(
    const Array& field, const Array& mask, const Geometry& geo,
    double level, const SurfaceNetsOptions& opt, ExtractedSurface& out) {
    try {
        out = extract_surface_nets(field, mask, geo, level, opt);
        return !out.mesh.faces.empty();
    } catch (const std::runtime_error& e) {
        const std::string_view msg(e.what());
        if (msg.find("empty surface") != std::string_view::npos ||
            msg.find("zero faces") != std::string_view::npos) {
            out = ExtractedSurface{};
            return false;
        }
        throw;
    }
}

std::string extract_sheet_impl(const Path& config_path, const Path& output,
                               const detail::StatusBatchTransport* test_transport) {
    require_arg(output.has_filename() && output.filename() != "." && output.filename() != "..",
                "expected a named output directory");
    const Path abs_cfg = fs::canonical(config_path);
    const Path base = abs_cfg.parent_path();
    const Json cfg = read_json(abs_cfg);
    check_keys(cfg,
               {"schema", "frame", "calibration", "field", "mask", "grid", "sheet_step",
                "level", "levels", "level_range", "batch_size", "write_npy", "tiff_compression_level",
                "turn", "turn_end", "multi_turn", "flattening", "turn_metric", "material_fit", "joint_checks", "joint_tile_side", "require_mask",
                "local_calibration", "phase_calibration", "jump_guard_turns",
                "guide_smooth_sigma", "grid_smooth_sigma_px", "orient_grid_normals",
                "min_component_faces", "min_component_fraction",
                "z_range", "z_band_planes", "z_overlap_planes",
                "ct", "ct_grid", "offsets_um", "surface_prob", "surface_prob_grid",
                "fibres", "fibre_family", "pitch_um", "sheet_lock", "fibre_align",
                "surface_cuda", "surface_precision", "cudss",
                "cache_dir", "online", "max_cache_bytes"},
               "extract-sheet");
    require_arg(cfg.at("schema").str() == "sprezzatura-sheet-extract-v1",
                "schema must be sprezzatura-sheet-extract-v1");

    const std::string cfg_sha = file_hash(abs_cfg);
    const VolumeDefaults vol_defaults = parse_volume_defaults(cfg, base);

    std::map<Path, std::string> pins;
    auto resolve_pin = [&](const char* key) -> Path {
        if (!cfg.has(key)) return {};
        const auto& spec = cfg.at(key);
        Path raw;
        std::string expected;
        if (spec.is_string()) {
            raw = fs::canonical(base / spec.str());
        } else {
            check_keys(spec, {"path", "sha256"}, key);
            raw = fs::canonical(base / spec.at("path").str());
            if (spec.has("sha256")) expected = spec.at("sha256").str();
        }
        const std::string actual = artifact_hash(raw);
        if (!expected.empty()) require(actual == expected, std::string("SHA-256 mismatch for ") + key);
        pins[raw] = actual;
        return raw;
    };

    const VolumeOpenOptions vol_opt{.pin_local = true, .forbidden_output = output};
    const VolumeSource field_vol =
        VolumeSource::open_required(cfg, "field", base, vol_defaults, vol_opt, test_transport);
    const VolumeSource mask_vol =
        VolumeSource::open_optional(cfg, "mask", base, vol_defaults, vol_opt, test_transport);
    const VolumeSource ct_vol =
        VolumeSource::open_optional(cfg, "ct", base, vol_defaults, vol_opt, test_transport);
    const VolumeSource prob_vol =
        VolumeSource::open_optional(cfg, "surface_prob", base, vol_defaults, vol_opt, test_transport);
    const Path field_path = field_vol.path();
    const Path mask_path = mask_vol.path();
    const Path ct_path = ct_vol.path();
    const Path prob_path = prob_vol.path();
    const Path fibres_path = resolve_pin("fibres");
    ZarrCache* field_cache = field_vol.cache();
    ZarrCache* mask_cache = mask_vol.cache();
    ZarrCache* ct_cache = ct_vol.cache();
    ZarrCache* prob_cache = prob_vol.cache();
    auto is_sha256_hex = [](std::string_view text) -> bool {
        return text.size() == 64 && text.find_first_not_of("0123456789abcdef") == std::string_view::npos;
    };
    auto resolve_library = [&](const char* key, const char* env_name) -> Path {
        const char* confined = std::getenv("WF_CONFINED_PLUGINS");
        const bool is_confined = confined && std::string_view(confined) == "1";
        const char* explicit_only = std::getenv("WF_REQUIRE_EXPLICIT_PLUGINS");
        const bool require_explicit = explicit_only && std::string_view(explicit_only) == "1";
        if (!cfg.has(key)) {
            return require_explicit ? Path{} : detail::resolve_env_library(env_name);
        }
        const auto& spec = cfg.at(key);
        if (spec.is_string() && is_sha256_hex(spec.str())) {
            const char* env_lib = std::getenv(env_name);
            require_arg(env_lib && *env_lib,
                        std::string(key) + " SHA-256 pin requires trusted " + env_name);
            const Path raw = fs::canonical(env_lib);
            require_arg(raw == Path(env_lib),
                        std::string(env_name) + " must be a canonical absolute path");
            const std::string actual = file_hash(raw);
            require(actual == spec.str(), std::string(key) + ": library SHA-256 hash mismatch");
            pins[raw] = actual;
            return raw;
        }
        require_arg(!is_confined,
                    std::string(key) + ": expected a lowercase 64-hex SHA-256 digest");
        return resolve_pin(key);
    };
    Path surface_cuda_path = resolve_library("surface_cuda", "WF_SURFACE_CUDA_LIBRARY");
    Path cudss_path = resolve_library("cudss", "WF_SLIM_LIBRARY");
    std::string surface_prec = read_str(cfg, "surface_precision", "");
    if (surface_prec.empty()) {
        if (const char* env_p = std::getenv("WF_SURFACE_PRECISION"); env_p && *env_p) surface_prec = env_p;
        else surface_prec = "auto";
    }
    (void)detail::parse_surface_precision(surface_prec);

    const Geometry field_geo = parse_geometry_json(cfg.at("grid"), "grid");
    const double sheet_step = cfg.at("sheet_step").number();
    require_arg(std::isfinite(sheet_step) && sheet_step > 0.0, "sheet_step must be positive");
    const int level_specs =
        (cfg.has("level") ? 1 : 0) + (cfg.has("levels") ? 1 : 0) + (cfg.has("level_range") ? 1 : 0);
    require_arg(level_specs == 1, "specify exactly one of level, levels, or level_range");
    const bool batch_mode = cfg.has("levels") || cfg.has("level_range");
    std::vector<double> batch_levels;
    double level = 0.0;
    if (cfg.has("level")) {
        level = cfg.at("level").number();
        require_arg(std::isfinite(level), "level must be finite");
    } else if (cfg.has("levels")) {
        const auto& arr = cfg.at("levels").array();
        require_arg(!arr.empty() && arr.size() <= 1024, "levels must contain 1 to 1024 entries");
        std::set<double> seen_lv;
        batch_levels.reserve(arr.size());
        for (const auto& entry : arr) {
            const double v = entry.number();
            require_arg(std::isfinite(v), "levels must be finite");
            require_arg(seen_lv.insert(v).second, "levels must contain unique values");
            batch_levels.push_back(v);
        }
        level = batch_levels.front();
    } else {
        const auto& rng = cfg.at("level_range").array();
        require_arg(rng.size() == 2, "level_range must be an inclusive [start, end] integer pair");
        const std::int64_t lo_i = rng[0].integer();
        const std::int64_t hi_i = rng[1].integer();
        const std::uint64_t span = (hi_i >= lo_i)
            ? (static_cast<std::uint64_t>(hi_i) - static_cast<std::uint64_t>(lo_i))
            : (static_cast<std::uint64_t>(lo_i) - static_cast<std::uint64_t>(hi_i));
        require_arg(span < 1024, "level_range exceeds 1024 levels");
        batch_levels.reserve(static_cast<std::size_t>(span + 1));
        for (std::uint64_t k = 0; k <= span; ++k) {
            const std::int64_t val = (hi_i >= lo_i)
                ? (lo_i + static_cast<std::int64_t>(k))
                : (lo_i - static_cast<std::int64_t>(k));
            batch_levels.push_back(static_cast<double>(val));
        }
        level = batch_levels.front();
    }
    const bool write_npy = read_bool(cfg, "write_npy", true);
    const std::size_t tiff_comp_sz = read_size(cfg, "tiff_compression_level", 6);
    require_arg(tiff_comp_sz >= 1 && tiff_comp_sz <= 9, "tiff_compression_level must be in [1, 9]");
    const int tiff_comp = static_cast<int>(tiff_comp_sz);
    const std::size_t batch_size_cfg = read_size(cfg, "batch_size", 0);
    require_arg(!cfg.has("batch_size") || (batch_mode && batch_size_cfg >= 1),
                "batch_size requires batch mode (levels/level_range) and must be >= 1");
    const Geometry ct_geo = cfg.has("ct_grid")
                                ? parse_geometry_json(cfg.at("ct_grid"), "ct_grid")
                                : field_geo;
    const Geometry prob_geo = cfg.has("surface_prob_grid")
                                  ? parse_geometry_json(cfg.at("surface_prob_grid"), "surface_prob_grid")
                                  : field_geo;

    SurfaceNetsOptions sn_opt;
    sn_opt.require_mask = read_bool(cfg, "require_mask", false);
    sn_opt.multi_turn = read_bool(cfg, "multi_turn", false);
    sn_opt.guide_smooth_sigma = read_number(cfg, "guide_smooth_sigma", sn_opt.guide_smooth_sigma);
    GridSmoothOptions grid_smooth_opt;
    grid_smooth_opt.sigma_px = read_number(cfg, "grid_smooth_sigma_px", 0.0);
    require_arg(std::isfinite(grid_smooth_opt.sigma_px) && grid_smooth_opt.sigma_px >= 0.0 &&
                    grid_smooth_opt.sigma_px <= 64.0,
                "grid_smooth_sigma_px must be finite and in [0, 64]");
    grid_smooth_opt.orient_normals = read_bool(cfg, "orient_grid_normals", grid_smooth_opt.sigma_px > 0.0);
    const bool grid_smooth_active = (grid_smooth_opt.sigma_px > 0.0 || grid_smooth_opt.orient_normals);
    sn_opt.min_component_faces = read_size(cfg, "min_component_faces", sn_opt.min_component_faces);
    sn_opt.min_component_fraction = read_number(cfg, "min_component_fraction", sn_opt.min_component_fraction);
    sn_opt.jump_guard_turns = read_number(cfg, "jump_guard_turns", 0.0);
    require_arg(sn_opt.jump_guard_turns >= 0.0 && std::isfinite(sn_opt.jump_guard_turns),
                "jump_guard_turns must be nonnegative and finite");
    if (cfg.has("turn")) sn_opt.turn = parse_turn(cfg.at("turn"));
    if (cfg.has("turn_end")) sn_opt.turn_end = cfg.at("turn_end").number();
    const bool joint = read_bool(cfg, "joint_checks", false);
    const bool calibrate = read_bool(cfg, "local_calibration", false);
    require_arg(!calibrate || (joint && !ct_path.empty() && !mask_path.empty()),
                "local calibration requires joint checks, CT and the observation mask");
    PitchFit pitch_fit;
    PhaseCalibrationOptions phase_cal_opt;
    if (cfg.has("phase_calibration")) {
        const auto& pc = cfg.at("phase_calibration");
        if (pc.is_bool()) {
            phase_cal_opt.enabled = pc.boolean();
        } else {
            check_keys(pc,
                       {"enabled", "mode", "lattice_type", "lattice", "level_band",
                        "lattice_spacing_um", "lattice_spacing_xyz_um",
                        "scroll_step_turns", "scroll_tangent_step_um", "scroll_z_step_um",
                        "max_lattice_nodes",
                        "band_turns", "min_pitch_um", "max_pitch_um", "min_coherence",
                        "hv_min_coherence", "hv_weight", "hv_min_radial_cos", "hv_patch_radius",
                        "smoothness", "radial_smoothness_scale", "max_edge_dphi_turns",
                        "huber_turns", "irls_iterations", "max_correction_turns", "max_slope_ratio",
                        "tangent_rays", "open_sheet_anchors", "anchor_air_ct_max",
                        "anchor_material_ct_min", "anchor_min_contrast", "anchor_min_coherence",
                        "anchors", "unanchored_policy", "lattice_out", "save_lattice"},
                       "phase_calibration");
            phase_cal_opt.enabled = read_bool(pc, "enabled", true);
            phase_cal_opt.mode = read_str(pc, "mode", phase_cal_opt.mode);
            phase_cal_opt.lattice_type = read_str(pc, "lattice_type", phase_cal_opt.lattice_type);
            if (pc.has("lattice")) {
                const std::string lp = pc.at("lattice").str();
                require_arg(!lp.empty(), "phase_calibration.lattice must be non-empty");
                phase_cal_opt.lattice_path = base / lp;
            }
            if (pc.has("level_band")) {
                const auto& lb = pc.at("level_band").array();
                require_arg(lb.size() == 2, "phase_calibration.level_band must be a [lo, hi] pair");
                phase_cal_opt.level_band = std::make_pair(lb[0].number(), lb[1].number());
            }
            phase_cal_opt.lattice_spacing_um = read_number(pc, "lattice_spacing_um", phase_cal_opt.lattice_spacing_um);
            if (pc.has("lattice_spacing_xyz_um")) {
                phase_cal_opt.lattice_spacing_xyz_um =
                    parse_vec3_json(pc.at("lattice_spacing_xyz_um"), "phase_calibration.lattice_spacing_xyz_um");
            }
            phase_cal_opt.scroll_step_turns = read_number(pc, "scroll_step_turns", phase_cal_opt.scroll_step_turns);
            phase_cal_opt.scroll_tangent_step_um =
                read_number(pc, "scroll_tangent_step_um", phase_cal_opt.scroll_tangent_step_um);
            phase_cal_opt.scroll_z_step_um = read_number(pc, "scroll_z_step_um", phase_cal_opt.scroll_z_step_um);
            phase_cal_opt.max_lattice_nodes = read_size(pc, "max_lattice_nodes", phase_cal_opt.max_lattice_nodes);
            phase_cal_opt.band_turns = read_number(pc, "band_turns", phase_cal_opt.band_turns);
            phase_cal_opt.min_pitch_um = read_number(pc, "min_pitch_um", phase_cal_opt.min_pitch_um);
            phase_cal_opt.max_pitch_um = read_number(pc, "max_pitch_um", phase_cal_opt.max_pitch_um);
            phase_cal_opt.min_coherence = read_number(pc, "min_coherence", phase_cal_opt.min_coherence);
            phase_cal_opt.hv_min_coherence = read_number(pc, "hv_min_coherence", phase_cal_opt.hv_min_coherence);
            phase_cal_opt.hv_weight = read_number(pc, "hv_weight", phase_cal_opt.hv_weight);
            phase_cal_opt.hv_min_radial_cos = read_number(pc, "hv_min_radial_cos", phase_cal_opt.hv_min_radial_cos);
            phase_cal_opt.hv_patch_radius = read_size(pc, "hv_patch_radius", phase_cal_opt.hv_patch_radius);
            phase_cal_opt.smoothness = read_number(pc, "smoothness", phase_cal_opt.smoothness);
            if (pc.has("radial_smoothness_scale")) {
                phase_cal_opt.radial_smoothness_scale = pc.at("radial_smoothness_scale").number();
            }
            if (pc.has("max_edge_dphi_turns")) {
                phase_cal_opt.max_edge_dphi_turns = pc.at("max_edge_dphi_turns").number();
            }
            phase_cal_opt.huber_turns = read_number(pc, "huber_turns", phase_cal_opt.huber_turns);
            phase_cal_opt.irls_iterations = read_size(pc, "irls_iterations", phase_cal_opt.irls_iterations);
            phase_cal_opt.max_correction_turns = read_number(pc, "max_correction_turns", phase_cal_opt.max_correction_turns);
            phase_cal_opt.max_slope_ratio = read_number(pc, "max_slope_ratio", phase_cal_opt.max_slope_ratio);
            phase_cal_opt.tangent_rays = read_bool(pc, "tangent_rays", phase_cal_opt.tangent_rays);
            phase_cal_opt.open_sheet_anchors = read_bool(pc, "open_sheet_anchors", phase_cal_opt.open_sheet_anchors);
            phase_cal_opt.anchor_air_ct_max = read_number(pc, "anchor_air_ct_max", phase_cal_opt.anchor_air_ct_max);
            phase_cal_opt.anchor_material_ct_min =
                read_number(pc, "anchor_material_ct_min", phase_cal_opt.anchor_material_ct_min);
            phase_cal_opt.anchor_min_contrast = read_number(pc, "anchor_min_contrast", phase_cal_opt.anchor_min_contrast);
            phase_cal_opt.anchor_min_coherence = read_number(pc, "anchor_min_coherence", phase_cal_opt.anchor_min_coherence);
            phase_cal_opt.unanchored_policy = read_str(pc, "unanchored_policy", phase_cal_opt.unanchored_policy);
            if (pc.has("anchors")) {
                const auto& arr = pc.at("anchors").array();
                phase_cal_opt.anchors.reserve(arr.size());
                for (const auto& item : arr) {
                    PhaseAnchor a;
                    if (item.is_object()) {
                        check_keys(item, {"xyz", "target_level", "weight"}, "phase_calibration.anchors");
                        a.xyz = parse_vec3_json(item.at("xyz"), "phase_calibration.anchors.xyz");
                        a.target_level = item.at("target_level").number();
                        a.weight = read_number(item, "weight", 1.0);
                    } else {
                        const auto& el = item.array();
                        require_arg(el.size() == 4,
                                    "phase_calibration.anchors array entries must be [x, y, z, target_level]");
                        a.xyz = {el[0].number(), el[1].number(), el[2].number()};
                        a.target_level = el[3].number();
                    }
                    phase_cal_opt.anchors.push_back(a);
                }
            }
            if (pc.has("lattice_out")) {
                const std::string lp = pc.at("lattice_out").str();
                require_arg(!lp.empty(), "phase_calibration.lattice_out must be non-empty");
                phase_cal_opt.lattice_out_path = base / lp;
            }
            phase_cal_opt.save_lattice = read_bool(pc, "save_lattice", phase_cal_opt.save_lattice);
            validate_phase_cal_opts(phase_cal_opt);
        }
    }
    Path lat_parent, final_lat_out;
    if (phase_cal_opt.enabled) {
        validate_phase_cal_opts(phase_cal_opt);
        require_arg(sn_opt.turn.has_value(), "phase_calibration requires turn");
        require_arg(!phase_cal_opt.lattice_path.empty() || !ct_path.empty(),
                    "phase_calibration requires ct unless loading a frozen lattice bundle");
        require_arg(!calibrate, "phase_calibration cannot be combined with local_calibration");
        if (!phase_cal_opt.lattice_out_path.empty()) {
            require_arg(phase_cal_opt.lattice_path.empty(),
                        "phase_calibration.lattice_out cannot be combined with phase_calibration.lattice");
            const auto lfn = phase_cal_opt.lattice_out_path.filename();
            require_arg(phase_cal_opt.lattice_out_path.has_filename() && lfn != "." && lfn != "..",
                        "phase_calibration.lattice_out must name a directory");
            lat_parent = fs::canonical(fs::absolute(phase_cal_opt.lattice_out_path).parent_path());
            final_lat_out = lat_parent / lfn;
            require(!fs::exists(fs::symlink_status(final_lat_out)),
                    "phase_calibration.lattice_out already exists");
            const Path norm_out = fs::weakly_canonical(fs::absolute(output));
            auto paths_overlap = [](const Path& a, const Path& b) {
                auto [ia, ib] = std::mismatch(a.begin(), a.end(), b.begin(), b.end());
                return ia == a.end() || ib == b.end();
            };
            require_arg(!paths_overlap(final_lat_out, norm_out),
                        "phase_calibration.lattice_out must not overlap output directory");
        }
    }
    std::size_t tile_side = read_size(cfg, "joint_tile_side", kTileSide);
    require_arg(!cfg.has("joint_tile_side") || (joint && tile_side >= 8 && tile_side <= kTileSide),
                "joint_tile_side requires joint checks and a side in [8,4096]");
    if (joint) {
        require_arg(sn_opt.multi_turn && sn_opt.turn && sn_opt.turn_end && *sn_opt.turn_end > level,
                    "joint checks require multiple calibrated turns");
        (void)turn_level(level, *sn_opt.turn);
        (void)turn_level(*sn_opt.turn_end, *sn_opt.turn);
        require_arg(!fibres_path.empty() && read_str(cfg, "fibre_family", "HV") == "HV",
                    "joint checks require H and V fibres");
    }

    SheetLockOptions sl_opt;
    std::optional<recto_edges::Report> recto;
    if (cfg.has("sheet_lock")) {
        const auto& sl = cfg.at("sheet_lock");
        if (sl.is_bool()) {
            sl_opt.enabled = sl.boolean();
        } else {
            check_keys(sl,
                       {"enabled", "max_shift_sheets", "max_shift_um", "min_pitch_um", "max_pitch_um",
                        "ct_sigma_um", "sample_step_um", "ct_weight", "prob_weight", "fibre_weight",
                        "smoothness", "huber_um", "irls_iterations", "anchor_weight",
                        "surface_side", "side_offset_um", "fibre_lateral_radius_um",
                        "recto_edges", "recto_threshold",
                        "pixel_lock", "pixel_max_shift_um", "pixel_smoothness", "pixel_iterations",
                        "pixel_max_stretch", "anti_fold_min_cos", "mesh_max_stretch"},
                       "sheet_lock");
            if (sl.has("recto_edges")) {
                const auto mode = sl.at("recto_edges").str();
                require_arg(mode == "pair" || mode == "guarded", "recto_edges must be pair or guarded");
                recto.emplace();
                recto->guarded = mode == "guarded";
                recto->threshold = read_number(sl, "recto_threshold", 80.0);
                require_arg(std::isfinite(recto->threshold) && recto->threshold > 0,
                            "recto_threshold must be positive and finite");
            } else {
                require_arg(!sl.has("recto_threshold"), "recto_threshold requires recto_edges");
            }
            sl_opt.enabled = read_bool(sl, "enabled", sl_opt.enabled);
            sl_opt.max_shift_sheets = read_number(sl, "max_shift_sheets", sl_opt.max_shift_sheets);
            sl_opt.max_shift_um = read_number(sl, "max_shift_um", sl_opt.max_shift_um);
            sl_opt.min_pitch_um = read_number(sl, "min_pitch_um", sl_opt.min_pitch_um);
            sl_opt.max_pitch_um = read_number(sl, "max_pitch_um", sl_opt.max_pitch_um);
            sl_opt.ct_sigma_um = read_number(sl, "ct_sigma_um", sl_opt.ct_sigma_um);
            sl_opt.sample_step_um = read_number(sl, "sample_step_um", sl_opt.sample_step_um);
            sl_opt.ct_weight = read_number(sl, "ct_weight", sl_opt.ct_weight);
            sl_opt.prob_weight = read_number(sl, "prob_weight", sl_opt.prob_weight);
            sl_opt.fibre_weight = read_number(sl, "fibre_weight", sl_opt.fibre_weight);
            sl_opt.smoothness = read_number(sl, "smoothness", sl_opt.smoothness);
            sl_opt.huber_um = read_number(sl, "huber_um", sl_opt.huber_um);
            sl_opt.irls_iterations = read_size(sl, "irls_iterations", sl_opt.irls_iterations);
            sl_opt.anchor_weight = read_number(sl, "anchor_weight", sl_opt.anchor_weight);
            sl_opt.surface_side = read_str(sl, "surface_side", sl_opt.surface_side);
            sl_opt.side_offset_um = read_number(sl, "side_offset_um", sl_opt.side_offset_um);
            sl_opt.fibre_lateral_radius_um = read_number(sl, "fibre_lateral_radius_um", sl_opt.fibre_lateral_radius_um);
            sl_opt.pixel_lock = read_bool(sl, "pixel_lock", sl_opt.pixel_lock);
            sl_opt.pixel_max_shift_um = read_number(sl, "pixel_max_shift_um", sl_opt.pixel_max_shift_um);
            require_arg(std::isfinite(sl_opt.pixel_max_shift_um) && sl_opt.pixel_max_shift_um >= 0.0,
                        "pixel_max_shift_um must be nonnegative and finite");
            sl_opt.pixel_smoothness = read_number(sl, "pixel_smoothness", sl_opt.pixel_smoothness);
            sl_opt.pixel_iterations = read_size(sl, "pixel_iterations", sl_opt.pixel_iterations);
            sl_opt.pixel_max_stretch = read_number(sl, "pixel_max_stretch", sl_opt.pixel_max_stretch);
            require_arg(sl_opt.pixel_max_stretch == 0.0 ||
                            (std::isfinite(sl_opt.pixel_max_stretch) && sl_opt.pixel_max_stretch >= 1.05 &&
                             sl_opt.pixel_max_stretch <= 10.0),
                        "sheet_lock.pixel_max_stretch must be 0 or in [1.05, 10.0]");
            sl_opt.anti_fold_min_cos = read_number(sl, "anti_fold_min_cos", sl_opt.anti_fold_min_cos);
            sl_opt.mesh_max_stretch = read_number(sl, "mesh_max_stretch", sl_opt.mesh_max_stretch);
            require_arg(sl_opt.mesh_max_stretch == 0.0 ||
                            (std::isfinite(sl_opt.mesh_max_stretch) && sl_opt.mesh_max_stretch >= 1.05 &&
                             sl_opt.mesh_max_stretch <= 10.0),
                        "sheet_lock.mesh_max_stretch must be 0 or in [1.05, 10.0]");
        }
    }

    FibreAlignOptions fa_opt;
    if (cfg.has("fibre_align")) {
        const auto& fa = cfg.at("fibre_align");
        check_keys(fa, {"align_weight", "iterations", "rtol", "umbilicus", "adaptive_hv", "border_weight",
                        "fibre_search_radius_um", "frame_smooth_passes", "max_p95_stretch", "solver"},
                   "fibre_align");
        fa_opt.align_weight = read_number(fa, "align_weight", fa_opt.align_weight);
        fa_opt.adaptive_hv = read_bool(fa, "adaptive_hv", false);
        fa_opt.border_weight = read_number(fa, "border_weight", 0);
        require_arg(fa_opt.border_weight==0 || joint,"border weights require joint checks");
        fa_opt.iterations = read_size(fa, "iterations", fa_opt.iterations);
        fa_opt.rtol = read_number(fa, "rtol", fa_opt.rtol);
        fa_opt.fibre_search_radius_um = read_number(fa, "fibre_search_radius_um", fa_opt.fibre_search_radius_um);
        fa_opt.frame_smooth_passes = read_size(fa, "frame_smooth_passes", fa_opt.frame_smooth_passes);
        if (fa.has("max_p95_stretch")) fa_opt.max_p95_stretch = fa.at("max_p95_stretch").number();
        if (fa.has("solver")) {
            fa_opt.solver = fa.at("solver").str();
            require_arg(fa_opt.solver == "auto" || fa_opt.solver == "direct" || fa_opt.solver == "amg",
                        "fibre_align.solver must be auto, direct, or amg");
        }
        if (fa.has("umbilicus")) {
            for (const auto& pt : fa.at("umbilicus").array())
                fa_opt.umbilicus.push_back(parse_vec3_json(pt, "fibre_align.umbilicus"));
        }
    }
    if (fa_opt.umbilicus.empty() && sn_opt.turn) fa_opt.umbilicus = sn_opt.turn->umbilicus;
    require_arg(fa_opt.border_weight==0 || fa_opt.umbilicus==sn_opt.turn->umbilicus,
                "turn and border axes differ");
    sn_opt.cuda_surface = surface_cuda_path;
    sl_opt.cuda_surface = surface_cuda_path;
    fa_opt.cuda_surface = surface_cuda_path;
    fa_opt.cudss = cudss_path;
    fa_opt.precision = surface_prec;
    const Path* rast_cuda_ptr = surface_cuda_path.empty() ? nullptr : &surface_cuda_path;

    std::vector<double> offsets{0.0};
    if (cfg.has("offsets_um")) {
        offsets.clear();
        for (const auto& v : cfg.at("offsets_um").array()) offsets.push_back(v.number());
        require_arg(!offsets.empty(), "offsets_um must not be empty");
    }

    const double pitch_um = cfg.has("pitch_um")
                                ? cfg.at("pitch_um").number()
                                : (!ct_path.empty()
                                       ? *std::min_element(ct_geo.spacing.begin(), ct_geo.spacing.end())
                                       : *std::min_element(field_geo.spacing.begin(), field_geo.spacing.end()));
    require_arg(std::isfinite(pitch_um) && pitch_um > 0.0, "pitch_um must be positive");

    const std::vector<std::size_t> full_field_shape = array_shape(field_path);
    require_arg(full_field_shape.size() == 3, "field must be rank-3 ZYX");
    for (std::size_t d = 0; d < 3; ++d) {
        require_arg(full_field_shape[d] >= 2, "field dimensions must be at least 2");
    }
    if (!mask_path.empty()) {
        require_arg(array_shape(mask_path) == full_field_shape, "mask shape does not match field");
    }
    std::size_t z_lo = 0;
    std::size_t z_hi = full_field_shape[0];
    if (cfg.has("z_range")) {
        const auto& zr = cfg.at("z_range").array();
        require_arg(zr.size() == 2, "z_range must be a [z0, z1] pair");
        z_lo = zr[0].size_value();
        z_hi = zr[1].size_value();
        require_arg(z_hi >= z_lo + 2 && z_hi <= full_field_shape[0], "invalid z_range bounds");
    }
    std::size_t z_band_planes = 0;
    std::size_t z_overlap_planes = 0;
    if (cfg.has("z_band_planes")) {
        z_band_planes = read_size(cfg, "z_band_planes", 0);
        require_arg(z_band_planes >= 8, "z_band_planes must be >= 8");
        z_overlap_planes = cfg.has("z_overlap_planes")
                               ? read_size(cfg, "z_overlap_planes", 0)
                               : std::min<std::size_t>(16, z_band_planes / 4);
        require_arg(z_overlap_planes >= 4 && z_overlap_planes < z_band_planes,
                    "z_overlap_planes must be in [4, z_band_planes)");
    } else if (cfg.has("z_overlap_planes")) {
        require_arg(false, "z_overlap_planes requires z_band_planes");
    }

    const std::string flattening_req = read_str(cfg, "flattening", "auto");
    require_arg(flattening_req == "auto" || flattening_req == "fibre-slim" ||
                    flattening_req == "turn-slim" || flattening_req == "isospiral" ||
                    flattening_req == "spiral",
                "flattening must be auto, fibre-slim, turn-slim, isospiral, or spiral");
    const std::string effective_flattening =
        (flattening_req == "auto")
            ? ((sn_opt.turn.has_value() && !sn_opt.multi_turn && !joint) ? "turn-slim" : "fibre-slim")
            : flattening_req;
    SheetEvidence evidence;
    evidence.ct_path = ct_path;
    evidence.ct_cache = ct_cache;
    evidence.ct_geometry = ct_geo;
    evidence.surface_prob_path = prob_path;
    evidence.surface_prob_cache = prob_cache;
    evidence.surface_prob_geometry = prob_geo;
    FibreSelection selection;
    selection.z_min = field_geo.origin[2] + static_cast<double>(z_lo) * field_geo.spacing[2];
    selection.z_max = field_geo.origin[2] + static_cast<double>(z_hi - 1) * field_geo.spacing[2];
    selection.x_min = field_geo.origin[0];
    selection.x_max = field_geo.origin[0] + static_cast<double>(full_field_shape[2] - 1) * field_geo.spacing[0];
    selection.y_min = field_geo.origin[1];
    selection.y_max = field_geo.origin[1] + static_cast<double>(full_field_shape[1] - 1) * field_geo.spacing[1];
    if (!fibres_path.empty()) {
        const std::string fam = read_str(cfg, "fibre_family", "HV");
        // SPZFIBR1 is often sorted by Z. Filter before the cap and sample each
        // family across the full crop with fixed seeds, including late records.
        const bool sample_crop = joint || effective_flattening == "turn-slim";
        evidence.fibres = read_curves(fibres_path, ct_geo, fam, 200000, sample_crop ? &selection : nullptr);
        if (joint) {
            for (int family : {0, 1})
                require_arg(std::any_of(evidence.fibres.begin(), evidence.fibres.end(),
                    [family](const auto& line) { return line.family == family; }),
                    "joint extraction needs both H and V polylines");
        }
    }

    const std::optional<double> lock_level = sn_opt.multi_turn ? std::nullopt : std::optional<double>(level);
    const bool scale_field = sn_opt.turn.has_value() && std::abs(sheet_step - 1.0) > 1e-12;
    auto extract_band = [&](const Array& field,const Array& mask,const Geometry& geo) {
        if (!scale_field && !calibrate) return extract_surface_nets(field,mask,geo,level,sn_opt);
        Array guide=field;
        if (scale_field) for (double& x:guide.data) x/=sheet_step;
        if (calibrate) calibrate_guide(guide,mask,geo,*sn_opt.turn,level,*sn_opt.turn_end,evidence,pitch_fit);
        return extract_surface_nets(guide,mask,geo,level,sn_opt);
    };
    const bool use_z_bands = (z_band_planes > 0) && (z_hi - z_lo > z_band_planes);
    Array paired_xyz;
    const bool paired = cfg.has("material_fit");
    material_fit::Options fit;
    if (paired) {
        require_arg(!grid_smooth_active,
                    "grid_smooth_sigma_px and orient_grid_normals cannot be combined with material_fit");
        require_arg(effective_flattening == "turn-slim" && write_npy && sl_opt.enabled && sl_opt.pixel_lock,
                    "material_fit requires turn-slim, write_npy, sheet_lock and pixel_lock");
        const auto& m = cfg.at("material_fit");
        check_keys(m, {"iterations", "max_shift_px", "tether", "normal_weight"}, "material_fit");
        fit.iterations = read_size(m, "iterations", fit.iterations);
        fit.radius = read_number(m, "max_shift_px", fit.radius);
        fit.tether = read_number(m, "tether", fit.tether);
        fit.normal_weight = read_number(m, "normal_weight", fit.normal_weight);
        require_arg(fit.iterations <= 512 && fit.radius >= 0 && fit.radius <= 8 &&
                    fit.tether >= 0 && fit.tether <= 100 && fit.normal_weight >= 0 && fit.normal_weight <= 100,
                    "material_fit requires 0..512 iterations, 0..8 px and weights in [0,100]");
    }
    turn_metric::Options metric_options;
    std::size_t requested_stride = 0;
    if (cfg.has("turn_metric")) {
        require_arg(effective_flattening == "turn-slim", "turn_metric requires turn-slim");
        const auto& m = cfg.at("turn_metric");
        check_keys(m, {"iterations", "limit", "strict", "coarse_stride", "tile_side"}, "turn_metric");
        metric_options.iterations = read_size(m, "iterations", metric_options.iterations);
        metric_options.limit = read_number(m, "limit", metric_options.limit);
        metric_options.strict = read_bool(m, "strict", false);
        requested_stride = read_size(m, "coarse_stride", 0);
        tile_side = read_size(m, "tile_side", kTileSide);
        require_arg(tile_side >= 8 && tile_side <= kTileSide, "turn_metric.tile_side must be in [8,4096]");
        require_arg(metric_options.iterations <= 512, "turn_metric.iterations exceeds 512");
        require_arg(metric_options.limit > 0 && metric_options.limit < 1, "turn_metric.limit must be in (0,1)");
        require_arg(requested_stride <= 24, "turn_metric.coarse_stride exceeds 24");
    }
    if (recto) {
        require_arg(effective_flattening == "turn-slim" && !batch_mode && !ct_path.empty() && prob_path.empty() &&
                    sl_opt.enabled && !sl_opt.pixel_lock && sl_opt.surface_side == "recto" && sl_opt.side_offset_um == 0,
                    "recto_edges requires single-level turn-slim with CT, no surface probability, "
                    "active recto sheet_lock, pixel_lock=false and zero side offset");
        require_arg(sl_opt.max_shift_sheets > 0 && sl_opt.max_shift_sheets < 0.5 && sl_opt.max_shift_um > 0 &&
                    sl_opt.min_pitch_um > 0 && sl_opt.max_pitch_um >= sl_opt.min_pitch_um &&
                    sl_opt.anti_fold_min_cos > 0 && sl_opt.mesh_max_stretch > 0 &&
                    sl_opt.ct_weight > 0 && sl_opt.smoothness >= 0 && sl_opt.anchor_weight > 0 &&
                    sl_opt.sample_step_um == 0, "recto_edges requires standard step, positive CT and anchor weights, "
                    "nonnegative smoothness, valid pitch, positive bounds below half a turn and active mesh guards");
    }
    const bool use_spiral_turn = (effective_flattening != "fibre-slim");
    if (use_spiral_turn) {
        require_arg(sn_opt.turn.has_value() && !sn_opt.multi_turn && !joint,
                    "turn-slim, isospiral, and spiral flattening require single-turn extraction (turn set, multi_turn=false)");
    }
    require_arg(write_npy || (!ct_path.empty() && !joint),
                "write_npy=false requires ct and cannot be used with joint_checks");
    if (batch_mode) {
        require_arg(sn_opt.turn.has_value() && !sn_opt.multi_turn && !joint,
                    "batch mode (levels/level_range) requires single-turn configuration (turn set, multi_turn=false, joint_checks=false)");
        require_arg(effective_flattening == "turn-slim",
                    "batch mode (levels/level_range) requires flattening=auto or flattening=turn-slim");
        for (double lv : batch_levels) (void)turn_level(lv, *sn_opt.turn);
    }

    ExtractedSurface extracted;
    SheetLockReport lock_report;
    FibreAlignReport align_report;
    Grid grid;
    Json::List z_bands_json;
    bool partial_mesh = false;

    auto vol_bounds_for_field_band = [&](const ZarrCache* vc, const Geometry& vgeo,
                                         std::size_t fz0, std::size_t fz1) -> std::pair<Shape, Shape> {
        if (!vc) return {{0, 0, 0}, {0, 0, 0}};
        const auto& vsh = vc->shape();
        double max_off = 0.0;
        for (double o : offsets) max_off = std::max(max_off, std::abs(o));
        const double lock_pad = sl_opt.enabled
            ? (std::max(sl_opt.max_shift_um, sl_opt.pixel_max_shift_um) + std::abs(sl_opt.side_offset_um))
            : 0.0;
        const std::array<double, 3> um_lo{
            field_geo.origin[0],
            field_geo.origin[1],
            field_geo.origin[2] + static_cast<double>(fz0) * field_geo.spacing[2],
        };
        const std::array<double, 3> um_hi{
            field_geo.origin[0] + static_cast<double>(full_field_shape[2] - 1) * field_geo.spacing[0],
            field_geo.origin[1] + static_cast<double>(full_field_shape[1] - 1) * field_geo.spacing[1],
            field_geo.origin[2] + static_cast<double>(fz1 - 1) * field_geo.spacing[2],
        };
        Shape vlo{}, vhi{};
        for (std::size_t d = 0; d < 3; ++d) {
            const std::size_t axis = 2 - d; // ZYX -> XYZ
            const double pad = max_off + lock_pad + 2.0 * std::max(field_geo.spacing[axis], vgeo.spacing[axis]);
            const std::ptrdiff_t i0 = static_cast<std::ptrdiff_t>(
                std::floor((um_lo[axis] - pad - vgeo.origin[axis]) / vgeo.spacing[axis]));
            const std::ptrdiff_t i1 = static_cast<std::ptrdiff_t>(
                std::ceil((um_hi[axis] + pad - vgeo.origin[axis]) / vgeo.spacing[axis])) + 1;
            vlo[d] = static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(
                i0, 0, static_cast<std::ptrdiff_t>(vsh[d] - 1)));
            vhi[d] = static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(
                i1, static_cast<std::ptrdiff_t>(vlo[d] + 1), static_cast<std::ptrdiff_t>(vsh[d])));
        }
        return {vlo, vhi};
    };

    auto ensure_surface_chunks = [&](ZarrCache* vc, const Geometry& vgeo, const Mesh& m) {
        if (!vc || m.vertices.empty()) return;
        const auto& vsh = vc->shape();
        const auto& vch = vc->chunks();
        double max_off = 0.0;
        for (double o : offsets) max_off = std::max(max_off, std::abs(o));
        const double min_vsp = std::min({vgeo.spacing[0], vgeo.spacing[1], vgeo.spacing[2]});
        const double ds_eff = sl_opt.sample_step_um > 0.0 ? sl_opt.sample_step_um : 0.5 * min_vsp;
        const double min_scan_half_um = std::max(3.5 * ds_eff, 2.0 * sl_opt.ct_sigma_um);
        const double lock_pad = sl_opt.enabled
            ? (std::max({sl_opt.max_shift_um, min_scan_half_um, recto ? 15.0 * min_vsp : 0.0}) +
               (sl_opt.pixel_lock ? sl_opt.pixel_max_shift_um : 0.0) +
               std::abs(sl_opt.side_offset_um))
            : 0.0;
        std::array<double, 3> pad_um{};
        for (std::size_t axis = 0; axis < 3; ++axis) {
            pad_um[axis] = max_off + lock_pad + 2.0 * std::max(field_geo.spacing[axis], vgeo.spacing[axis]);
        }
        std::vector<Shape> coords;
        std::unordered_set<std::uint64_t> seen;
        const std::size_t ny_c = (vsh[1] + vch[1] - 1) / vch[1];
        const std::size_t nx_c = (vsh[2] + vch[2] - 1) / vch[2];
        for (const auto& p : m.vertices) {
            if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) continue;
            std::size_t c0[3]{}, c1[3]{};
            bool oob = false;
            for (std::size_t d = 0; d < 3; ++d) {
                const std::size_t axis = 2 - d; // ZYX -> XYZ
                const std::ptrdiff_t i0 = static_cast<std::ptrdiff_t>(
                    std::floor((p[axis] - pad_um[axis] - vgeo.origin[axis]) / vgeo.spacing[axis]));
                const std::ptrdiff_t i1 = static_cast<std::ptrdiff_t>(
                    std::ceil((p[axis] + pad_um[axis] - vgeo.origin[axis]) / vgeo.spacing[axis]));
                if (i1 < 0 || i0 >= static_cast<std::ptrdiff_t>(vsh[d])) {
                    oob = true;
                    break;
                }
                const std::size_t v0 = static_cast<std::size_t>(std::max<std::ptrdiff_t>(0, i0));
                const std::size_t v1 = static_cast<std::size_t>(
                    std::min<std::ptrdiff_t>(static_cast<std::ptrdiff_t>(vsh[d] - 1), i1));
                c0[d] = v0 / vch[d];
                c1[d] = v1 / vch[d];
            }
            if (oob) continue;
            for (std::size_t cz = c0[0]; cz <= c1[0]; ++cz) {
                for (std::size_t cy = c0[1]; cy <= c1[1]; ++cy) {
                    for (std::size_t cx = c0[2]; cx <= c1[2]; ++cx) {
                        const std::uint64_t key =
                            (static_cast<std::uint64_t>(cz) * ny_c + cy) * nx_c + cx;
                        if (seen.insert(key).second) coords.push_back(Shape{cz, cy, cx});
                    }
                }
            }
        }
        std::sort(coords.begin(), coords.end());
        vc->ensure_chunks(coords);
    };

    auto ensure_grid_chunks = [&](const Grid& g_in) {
        if (!ct_cache) return;
        const auto& csh = ct_cache->shape();
        const auto& cch = ct_cache->chunks();
        double max_off = 0.0;
        for (double o : offsets) max_off = std::max(max_off, std::abs(o));
        std::array<double, 3> pad_um{};
        for (std::size_t axis = 0; axis < 3; ++axis) {
            pad_um[axis] = max_off + 2.0 * ct_geo.spacing[axis];
        }
        std::vector<Shape> coords;
        std::unordered_set<std::uint64_t> seen;
        const std::size_t ny_c = (csh[1] + cch[1] - 1) / cch[1];
        const std::size_t nx_c = (csh[2] + cch[2] - 1) / cch[2];
        const std::size_t np = g_in.mask.data.size();
        const std::size_t max_nt = detail::surface_max_threads();
        std::vector<std::vector<Shape>> tl_coords(max_nt);
        detail::parallel_chunks(np, 16384, [&](std::size_t tid, std::size_t, std::size_t ib, std::size_t ie) {
            std::unordered_set<std::uint64_t> local_seen;
            auto& local_coords = tl_coords[tid];
            for (std::size_t i = ib; i < ie; ++i) {
                if (!(g_in.mask.data[i] > 0.0)) continue;
                const double px = g_in.xyz.data[i * 3 + 0];
                const double py = g_in.xyz.data[i * 3 + 1];
                const double pz = g_in.xyz.data[i * 3 + 2];
                if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) continue;
                const double pt[3] = {px, py, pz};
                std::size_t c0[3]{}, c1[3]{};
                bool oob = false;
                for (std::size_t d = 0; d < 3; ++d) {
                    const std::size_t axis = 2 - d; // ZYX -> XYZ
                    const std::ptrdiff_t i0 = static_cast<std::ptrdiff_t>(
                        std::floor((pt[axis] - pad_um[axis] - ct_geo.origin[axis]) / ct_geo.spacing[axis]));
                    const std::ptrdiff_t i1 = static_cast<std::ptrdiff_t>(
                        std::ceil((pt[axis] + pad_um[axis] - ct_geo.origin[axis]) / ct_geo.spacing[axis]));
                    if (i1 < 0 || i0 >= static_cast<std::ptrdiff_t>(csh[d])) {
                        oob = true;
                        break;
                    }
                    const std::size_t v0 = static_cast<std::size_t>(std::max<std::ptrdiff_t>(0, i0));
                    const std::size_t v1 = static_cast<std::size_t>(
                        std::min<std::ptrdiff_t>(static_cast<std::ptrdiff_t>(csh[d] - 1), i1));
                    c0[d] = v0 / cch[d];
                    c1[d] = v1 / cch[d];
                }
                if (oob) continue;
                for (std::size_t cz = c0[0]; cz <= c1[0]; ++cz) {
                    for (std::size_t cy = c0[1]; cy <= c1[1]; ++cy) {
                        for (std::size_t cx = c0[2]; cx <= c1[2]; ++cx) {
                            const std::uint64_t key =
                                (static_cast<std::uint64_t>(cz) * ny_c + cy) * nx_c + cx;
                            if (local_seen.insert(key).second) local_coords.push_back(Shape{cz, cy, cx});
                        }
                    }
                }
            }
        });
        for (const auto& lc : tl_coords) {
            for (const auto& c : lc) {
                const std::uint64_t key = (static_cast<std::uint64_t>(c[0]) * ny_c + c[1]) * nx_c + c[2];
                if (seen.insert(key).second) coords.push_back(c);
            }
        }
        std::sort(coords.begin(), coords.end());
        ct_cache->ensure_chunks(coords);
    };

    auto metric_json = [&](const turn_metric::Report& report, std::size_t width, std::size_t stride,
                           const turn_metric::Stats& before, const turn_metric::Stats& after, bool reverted) {
        auto stats = [&](const turn_metric::Stats& v) {
            if (!v.triangles) return Json{};
            Json::Object a{
                {"triangles", json_size(v.triangles)}, {"over_limit", json_size(v.over)},
                {"singular", json_size(v.singular)}, {"passed", Json(v.passes())},
                {"normal_disagreements", json_size(v.normal_disagreements)},
                {"max_error", v.singular ? Json{} : json_num(v.peak)},
                {"max_expansion", v.singular ? Json{} : json_num(v.expansion)},
                {"max_compression", v.singular ? Json{} : json_num(v.compression)},
                {"rms_error", v.singular ? Json{} : json_num(std::sqrt(v.squared / double(v.triangles)))}
            };
            if (!v.singular) a["worst_row_col_half"] = Json(Json::List{
                json_size(v.worst/2/width), json_size(v.worst/2%width), json_size(v.worst%2)});
            return Json(std::move(a));
        };
        Json::Object result{
            {"coarse_stride", json_size(stride)}, {"limit", json_num(metric_options.limit)},
            {"passed", Json(report.passed() && (!paired || after.passes()))}, {"iterations_max", json_size(report.steps)},
            {"pinned_face_lower_bound", json_num(report.pinned_lower_bound)},
            {"blocks", json_size(report.blocks)}, {"blocks_changed", json_size(report.changed)},
            {"locked_xyz", stats(report.before)}, {"material_uv", stats(report.material)},
            {"export_xyz", stats(report.after)}, {"tifxyz", stats(report.tif)}
        };
        if (paired) result["material_fit"] = Json(Json::Object{
            {"before", stats(before)}, {"after", stats(after)}, {"reverted", Json(reverted)},
            {"iterations", json_size(fit.iterations)}, {"max_shift_px", json_num(fit.radius)},
            {"tether", json_num(fit.tether)}, {"normal_weight", json_num(fit.normal_weight)}});
        return Json(std::move(result));
    };
    const std::vector<Vec>* smooth_axis =
        (sn_opt.turn && sn_opt.turn->umbilicus.size() >= 2)
            ? &sn_opt.turn->umbilicus
            : (fa_opt.umbilicus.size() >= 2 ? &fa_opt.umbilicus : nullptr);

    auto build_grid_smooth_json = [&](const GridSmoothReport& gs) -> Json {
        return Json(Json::Object{
            {"sigma_px", json_num(gs.sigma_px)},
            {"normals_oriented", Json(gs.normals_oriented)},
            {"uv_normal_sign", Json(Json::Number{std::to_string(gs.uv_normal_sign)})},
            {"pixels_smoothed", json_size(gs.pixels_smoothed)},
            {"displacement_um_median", json_num(gs.displacement_um_median)},
            {"displacement_um_p95", json_num(gs.displacement_um_p95)},
            {"negative_edges_before", json_size(gs.negative_edges_before)},
            {"negative_edges_after", json_size(gs.negative_edges_after)},
            {"normal_outward_fraction", json_num(gs.normal_outward_fraction)},
            {"d_normal_5x_median", json_num(gs.d_normal_5x_median)},
            {"d_normal_5x_p95", json_num(gs.d_normal_5x_p95)},
        });
    };

    PhaseCalibrationLattice phase_lattice;
    std::optional<std::pair<double, double>> phase_eff_lband;
    if (phase_cal_opt.enabled && !phase_cal_opt.lattice_path.empty()) {
        phase_lattice = load_phase_lattice_bundle(
            phase_cal_opt.lattice_path, sheet_step, *sn_opt.turn, &pins);
    }
    auto build_phase_cal_json = [&](const PhaseCalibrationLattice& lat) -> Json {
        Json::Object obj{
            {"enabled", Json(true)},
            {"mode", Json(lat.mode)},
            {"lattice_type", Json(lat.lattice_type)},
            {"loaded_from_file", Json(lat.loaded_from_file)},
            {"probes_attempted", json_size(lat.probes_attempted)},
            {"probes_accepted", json_size(lat.probes_accepted)},
            {"ct_probes_accepted", json_size(lat.ct_probes_accepted)},
            {"anchors_detected", json_size(lat.anchors_detected)},
            {"anchors_external", json_size(lat.anchors_external)},
            {"anchored_components", json_size(lat.anchored_components)},
            {"unanchored_components", json_size(lat.unanchored_components)},
            {"mst_edges_rejected_dphi", json_size(lat.mst_edges_rejected_dphi)},
            {"unanchored_probe_fraction", json_num(lat.unanchored_probe_fraction)},
            {"anchor_integer_residual_rms", json_num(lat.anchor_integer_residual_rms)},
            {"coherence_r2_median", json_num(lat.coherence_r2_median)},
            {"contrast_median", json_num(lat.contrast_median)},
            {"wrapped_error_before_rms", json_num(lat.wrapped_error_before_rms)},
            {"wrapped_error_after_rms", json_num(lat.wrapped_error_after_rms)},
            {"correction_turns_median", json_num(lat.correction_turns_median)},
            {"correction_turns_p95_abs", json_num(lat.correction_turns_p95_abs)},
            {"correction_turns_max_abs", json_num(lat.correction_turns_max_abs)},
            {"max_grad_turns_per_mm", json_num(lat.max_grad_turns_per_mm)},
            {"max_slope_ratio", json_num(lat.max_slope_ratio)},
            {"components", json_size(lat.components)},
            {"damped", Json(lat.damped)},
            {"irls_int_jumps", json_size(lat.irls_int_jumps)},
            {"irls_anchor_int_jumps", json_size(lat.irls_anchor_int_jumps)},
            {"unwrapped_outside_limit_nodes", json_size(lat.unwrapped_outside_limit_nodes)},
            {"slope_edges_clamped", json_size(lat.slope_edges_clamped)},
            {"tail_nodes_clamped", json_size(lat.tail_nodes_clamped)},
            {"unwrapped_min", json_num(lat.unwrapped_min)},
            {"unwrapped_max", json_num(lat.unwrapped_max)},
            {"irls_wrapped_error_rms", json_num(lat.irls_wrapped_error_rms)},
            {"recenter_r_bar", json_num(lat.recenter_r_bar)},
            {"recenter_k_pick", json_num(lat.recenter_k_pick)},
            {"open_anchor_dp_median", json_num(lat.open_anchor_dp_median)},
            {"open_anchor_dp_p05", json_num(lat.open_anchor_dp_p05)},
            {"open_anchor_dp_p95", json_num(lat.open_anchor_dp_p95)},
            {"open_anchor_abs_gt_half_frac", json_num(lat.open_anchor_abs_gt_half_frac)},
        };
        if (lat.lattice_type == "scroll") {
            obj["scroll_nodes"] = json_size(lat.scroll.node_dp.size());
            obj["scroll_slices"] = json_size(lat.scroll.nz);
            obj["scroll_levels"] = json_size(lat.scroll.nw);
            obj["scroll_w_step"] = json_num(lat.scroll.w_step);
            obj["scroll_tangent_step_um"] = json_num(lat.scroll.tangent_step_um);
            obj["scroll_z_step_um"] = json_num(lat.scroll.z_step);
        } else {
            const std::size_t lgz = lat.delta_phi.shape.size() == 3 ? lat.delta_phi.shape[0] : 0;
            const std::size_t lgy = lat.delta_phi.shape.size() == 3 ? lat.delta_phi.shape[1] : 0;
            const std::size_t lgx = lat.delta_phi.shape.size() == 3 ? lat.delta_phi.shape[2] : 0;
            obj["lattice_shape_zyx"] = Json(Json::List{json_size(lgz), json_size(lgy), json_size(lgx)});
            obj["lattice_origin_xyz"] = Json(Json::List{json_num(lat.geometry.origin[0]),
                                                        json_num(lat.geometry.origin[1]),
                                                        json_num(lat.geometry.origin[2])});
            obj["lattice_spacing_xyz"] = Json(Json::List{json_num(lat.geometry.spacing[0]),
                                                         json_num(lat.geometry.spacing[1]),
                                                         json_num(lat.geometry.spacing[2])});
        }
        if (!lat.lattice_sha256.empty()) obj["lattice_sha256"] = Json(lat.lattice_sha256);
        if (lat.level_band.has_value()) {
            obj["level_band"] = Json(Json::List{json_num(lat.level_band->first),
                                                json_num(lat.level_band->second)});
        }
        if (lat.z_range.has_value()) {
            obj["z_range"] = Json(Json::List{json_size(lat.z_range->first),
                                             json_size(lat.z_range->second)});
        }
        if (lat.mode != "ct") {
            obj["hv_probes_attempted"] = json_size(lat.hv_probes_attempted);
            obj["hv_probes_accepted"] = json_size(lat.hv_probes_accepted);
            obj["hv_coherence_r2_median"] = json_num(lat.hv_coherence_r2_median);
            obj["hv_ct_paired"] = json_size(lat.hv_ct_paired);
            obj["hv_ct_agreement_rms"] = json_num(lat.hv_ct_agreement_rms);
            obj["hv_ct_bias_turns"] = json_num(lat.hv_ct_bias_turns);
            obj["hv_consistent_fraction"] = json_num(lat.hv_consistent_fraction);
            obj["hv_rescued_nodes"] = json_size(lat.hv_rescued_nodes);
        }
        return Json(std::move(obj));
    };

    const Shape full_shape_zyx{full_field_shape[0], full_field_shape[1], full_field_shape[2]};
    auto record_phase_lband = [&](std::optional<std::pair<double, double>> lband) {
        if (phase_cal_opt.level_band.has_value()) {
            phase_eff_lband = phase_cal_opt.level_band;
        } else if (lband.has_value() && phase_cal_opt.band_turns > 0.0) {
            phase_eff_lband = std::make_pair(
                std::min(lband->first, lband->second) - phase_cal_opt.band_turns,
                std::max(lband->first, lband->second) + phase_cal_opt.band_turns);
        } else {
            phase_eff_lband = std::nullopt;
        }
    };
    bool lattice_published_early = false;
    auto publish_phase_lattice_early = [&]() {
        if (lattice_published_early || final_lat_out.empty() || phase_lattice.loaded_from_file) return;
        transaction::Staging lat_txn(lat_parent);
        save_phase_lattice_bundle(
            lat_txn.path(), phase_lattice, sheet_step, *sn_opt.turn,
            phase_eff_lband, std::make_pair(z_lo, z_hi));
        if (phase_lattice.lattice_sha256.empty()) {
            const char* dp_fn = (phase_lattice.lattice_type == "scroll")
                                    ? "phase_scroll_dp.npy"
                                    : "phase_lattice.npy";
            phase_lattice.lattice_sha256 = file_hash(lat_txn.path() / dp_fn);
        }
        lat_txn.publish(final_lat_out);
        lattice_published_early = true;
        events::log_info("sheet_extract", "phase_calibration lattice published early",
                         Json(Json::Object{{"lattice_out", Json(final_lat_out.string())},
                                           {"lattice_sha256", Json(phase_lattice.lattice_sha256)}}).dump());
    };
    auto calibrate_resident_phase = [&](Array& fld, const Array& msk, const Geometry& b_geo,
                                        std::optional<std::pair<double, double>> lband) {
        if (!phase_cal_opt.enabled) return;
        record_phase_lband(lband);
        if (!phase_lattice.loaded_from_file) {
            const Shape rsh{fld.shape[0], fld.shape[1], fld.shape[2]};
            phase_lattice = calibrate_field_phase_3d(
                &fld, {}, nullptr, b_geo, rsh, 0, fld.shape[0], sheet_step,
                *sn_opt.turn, evidence, phase_cal_opt,
                nullptr, nullptr, lband,
                msk.data.empty() ? nullptr : &msk, {}, nullptr, sn_opt.require_mask);
            publish_phase_lattice_early();
        }
        apply_phase_calibration(fld, b_geo, phase_lattice, sheet_step);
    };
    auto calibrate_streaming_phase = [&](const Array* cflt, const Geometry* cgeo,
                                         std::optional<std::pair<double, double>> lband) {
        if (!phase_cal_opt.enabled) return;
        record_phase_lband(lband);
        if (phase_lattice.loaded_from_file) return;
        phase_lattice = calibrate_field_phase_3d(
            nullptr, field_path, field_cache, field_geo, full_shape_zyx, z_lo, z_hi, sheet_step,
            *sn_opt.turn, evidence, phase_cal_opt,
            cflt, cgeo, lband,
            nullptr, mask_path, mask_cache, sn_opt.require_mask);
        publish_phase_lattice_early();
    };

    auto export_sheet_dir = [&](const Path& target_dir, const ExtractedSurface& ext, Grid& g_in,
                                Json::List& tiles_out, std::string& tif_sha_out, std::size_t stride_used,
                                Array* material, GridSmoothReport* smooth_rep_out = nullptr) -> Json {
        turn_metric::Report report;
        turn_metric::Stats before, after;
        bool reverted = false;
        const bool audit = effective_flattening == "turn-slim";
        if (audit) {
            if (paired) require(material && material->shape == g_in.xyz.shape, "material_fit: missing pairs");
            report = turn_metric::refine(g_in, pitch_um, metric_options, paired ? material : nullptr);
            if (paired) {
                // The sampling grid and its normals are immutable during the fit.
                std::swap(g_in.xyz, *material);
                before = turn_metric::audit(g_in, pitch_um, metric_options.limit);
                Array initial = g_in.xyz;
                material_fit::solve(g_in, pitch_um, fit);
                after = turn_metric::audit(g_in, pitch_um, metric_options.limit);
                require(after.triangles == report.after.triangles, "material_fit: support changed");
                if (after.singular > before.singular || after.normal_disagreements > before.normal_disagreements ||
                    (!before.singular && (after.peak > before.peak || after.squared > before.squared))) {
                    g_in.xyz = std::move(initial);
                    after = before;
                    reverted = true;
                }
                std::swap(g_in.xyz, *material);
                save_array(target_dir / "material_xyz.npy", *material);
                for (std::size_t i = 0; i < material->data.size(); ++i)
                    material->data[i] = g_in.xyz.data[i] - material->data[i];
                save_array(target_dir / "material_to_sample_um.npy", *material);
                *material = Array{};
            }
            require(report.before.triangles == report.after.triangles &&
                    report.before.triangles == report.material.triangles,
                    "turn_metric: support changed");
        }
        double audit_normal_sign = 1.0;
        if (grid_smooth_active) {
            const GridSmoothReport gs_rep = smooth_grid_and_orient_normals(g_in, grid_smooth_opt, smooth_axis);
            if (smooth_rep_out) *smooth_rep_out = gs_rep;
            if (grid_smooth_opt.orient_normals && smooth_axis != nullptr && gs_rep.uv_normal_sign < 0) {
                audit_normal_sign = -1.0;
            }
            if (audit) {
                report.after = turn_metric::audit(g_in, pitch_um, metric_options.limit, nullptr, audit_normal_sign);
                require(report.before.triangles == report.after.triangles &&
                        report.before.triangles == report.material.triangles,
                        "turn_metric: support changed");
            }
        }
        auto finish = [&]() {
            if (!audit) return Json{};
            require(!metric_options.strict || (report.passed() && (!paired || after.passes())),
                    "turn_metric: distortion, orientation or support check failed");
            return metric_json(report, g_in.mask.shape[1], stride_used, before, after, reverted);
        };
        if (write_npy) {
            write_obj_fast(target_dir / "mesh.obj", ext.mesh, &ext.normals);
            save_array(target_dir / "xyz.npy", g_in.xyz);
            save_array(target_dir / "normals.npy", g_in.normals);
            save_array(target_dir / "mask.npy", g_in.mask, "|b1");
        }
        if (ct_path.empty()) return finish();
        const std::size_t gh = g_in.mask.shape[0];
        const std::size_t gw = g_in.mask.shape[1];
        if (gh * gw <= kTifxyzMaxPixels && ((!cfg.has("joint_tile_side") && !(audit && tile_side != kTileSide)) || std::max(gh, gw) <= tile_side)) {
            ensure_grid_chunks(g_in);
            const Path tif_dir = target_dir / "tifxyz";
            fs::create_directory(tif_dir);
            if (audit) report.tif = turn_metric::audit(g_in, pitch_um, metric_options.limit, &ct_geo, audit_normal_sign);
            export_tifxyz(tif_dir, g_in, ct_geo, ct_path, offsets, tiff_comp);
            verify_tifxyz(tif_dir);
            if (joint) tif_sha_out = artifact_hash(tif_dir);
        } else {
            const Path tiles_root = target_dir / "tiles";
            fs::create_directory(tiles_root);
            // Include every cross-tile raster cell in exactly one tile audit.
            const std::size_t stride = (joint || audit) ? tile_side - 1 : tile_side;
            for (std::size_t r0 = 0; r0 + 1 < gh; r0 += stride) {
                const std::size_t r1 = std::min(r0 + tile_side, gh);
                for (std::size_t c0 = 0; c0 + 1 < gw; c0 += stride) {
                    const std::size_t c1 = std::min(c0 + tile_side, gw);
                    const std::size_t th = r1 - r0;
                    const std::size_t tw = c1 - c0;
                    if (th < 2 || tw < 2) continue;
                    Grid tile;
                    tile.xyz = {{th, tw, 3}, std::vector<double>(th * tw * 3), "<f8"};
                    tile.normals = {{th, tw, 3}, std::vector<double>(th * tw * 3), "<f8"};
                    tile.mask = {{th, tw}, std::vector<double>(th * tw), "|b1"};
                    detail::parallel_chunks(th, 32, [&](std::size_t, std::size_t, std::size_t rb, std::size_t re) {
                        for (std::size_t r = rb; r < re; ++r) {
                            const std::size_t src_row = (r0 + r) * gw + c0;
                            const std::size_t dst_row = r * tw;
                            std::copy_n(g_in.xyz.data.data() + src_row * 3, tw * 3,
                                        tile.xyz.data.data() + dst_row * 3);
                            std::copy_n(g_in.normals.data.data() + src_row * 3, tw * 3,
                                        tile.normals.data.data() + dst_row * 3);
                            std::copy_n(g_in.mask.data.data() + src_row, tw,
                                        tile.mask.data.data() + dst_row);
                        }
                    });
                    if ((joint || batch_mode || effective_flattening == "turn-slim") &&
                        std::none_of(tile.mask.data.begin(), tile.mask.data.end(),
                                     [](double m) { return m > 0.0; })) {
                        continue;
                    }
                    ensure_grid_chunks(tile);
                    char name[64]{};
                    (void)std::snprintf(name, sizeof name, "tile_%04zu_%04zu", r0 / stride, c0 / stride);
                    const Path tdir = tiles_root / name / "tifxyz";
                    fs::create_directories(tdir);
                    if (audit) {
                        auto t = turn_metric::audit(tile, pitch_um, metric_options.limit, &ct_geo, audit_normal_sign);
                        t.worst = 2*((r0+t.worst/2/tw)*gw+c0+t.worst/2%tw)+t.worst%2;
                        report.tif.merge(t);
                    }
                    export_tifxyz(tdir, tile, ct_geo, ct_path, offsets, tiff_comp);
                    verify_tifxyz(tdir);
                    Json::Object tile_entry{
                        {"name", Json(std::string(name))},
                        {"row_range", Json(Json::List{json_size(r0), json_size(r1)})},
                        {"col_range", Json(Json::List{json_size(c0), json_size(c1)})},
                    };
                    if (joint) tile_entry["sha256"] = Json(artifact_hash(tdir));
                    tiles_out.emplace_back(std::move(tile_entry));
                }
            }
        }
        if (audit) require(report.tif.triangles == report.after.triangles, "turn_metric: incomplete TIFXYZ audit");
        return finish();
    };

    auto build_lock_json = [&](const SheetLockReport& lr) -> Json {
        Json::Object result{
            {"enabled", Json(sl_opt.enabled)},
            {"surface_side", Json(lr.surface_side)},
            {"ct_profiles_attempted", json_size(lr.ct_profiles_attempted)},
            {"ct_profiles_measured", json_size(lr.ct_profiles_measured)},
            {"ct_lock_active", Json(lr.ct_lock_active)},
            {"vertices_ct_locked", json_size(lr.vertices_ct_locked)},
            {"vertices_fibre_locked", json_size(lr.vertices_fibre_locked)},
            {"vertices_clamped", json_size(lr.vertices_clamped)},
            {"hv_paired_vertices", json_size(lr.hv_paired_vertices)},
            {"hv_normal_offset_um_median", json_num(lr.hv_normal_offset_um_median)},
            {"normal_inward_fraction", json_num(lr.normal_inward_fraction)},
            {"side_orientation_status", Json(lr.side_orientation_status)},
            {"shift_um_median", json_num(lr.shift_um_median)},
            {"shift_um_p95", json_num(lr.shift_um_p95)},
            {"shift_um_max", json_num(lr.shift_um_max)},
            {"max_abs_delta_sheets", json_num(lr.max_abs_delta_sheets)},
            {"ct_gain_mean", json_num(lr.ct_gain_mean)},
            {"pixels_refined", json_size(lr.pixels_refined)},
            {"pixel_shift_um_p95", json_num(lr.pixel_shift_um_p95)},
        };
        if (recto) {
            result.emplace("recto_edges", Json(Json::Object{
                {"mode", Json(std::string(recto->guarded ? "guarded" : "pair"))},
                {"direction", Json(std::string("negative-W"))},
                {"threshold", json_num(recto->threshold)},
                {"pairs", json_size(recto->pairs)},
                {"hv_conflicts", json_size(recto->hv_conflicts)},
                {"outside", json_size(recto->outside)},
                {"perimeter_pinned", json_size(recto->perimeter)},
                {"moved", json_size(recto->moved)},
                {"thickness_median_um", json_num(recto->thickness_median_um)},
                {"gap_lower_median_um", json_num(recto->gap_lower_median_um)},
            }));
        }
        return Json(std::move(result));
    };

    auto build_align_json = [&](const FibreAlignReport& ar) -> Json {
        Json::Object result{
            {"components", json_size(ar.components)},
            {"iterations", json_size(ar.iterations)},
            {"flipped_faces", json_size(ar.flipped_faces)},
            {"used_poisson_seed", Json(ar.used_poisson_seed)},
            {"initial_energy", json_num(ar.initial_energy)},
            {"final_energy", json_num(ar.final_energy)},
            {"stretch_median", json_num(ar.stretch_median)},
            {"stretch_p95", json_num(ar.stretch_p95)},
            {"stretch_max", json_num(ar.stretch_max)},
            {"ortho_error_deg_p95", json_num(ar.ortho_error_deg_p95)},
            {"aspect_error_p95", json_num(ar.aspect_error_p95)},
            {"frame_angle_deg_p95", json_num(ar.frame_angle_deg_p95)},
            {"converged", Json(ar.converged)},
            {"stop_reason", Json(ar.stop_reason)},
            {"grad_norm", json_num(ar.grad_norm)},
        };
        if (effective_flattening == "turn-slim" && !fibres_path.empty()) {
            result["eligible_curves"] = json_size(selection.eligible);
            result["used_curves"] = json_size(evidence.fibres.size());
            result["h_faces"] = json_size(ar.h_faces);
            result["v_faces"] = json_size(ar.v_faces);
            result["alignment_weight_sum"] = json_num(ar.weight_sum);
        }
        return Json(std::move(result));
    };

    std::size_t actual_stride = 1;
    if (effective_flattening == "turn-slim") {
        // Intrinsic Coarse-to-Fine 3D Mesh SLIM for single-turn scrolls:
        // Unfolds arbitrary 3D S-folds, hairpins, and buckles directly on the 3D manifold mesh
        // without cylindrical r(theta, Z) overhang projection, then snaps pixels onto the exact
        // full-resolution 1x winding isosurface (with full-res jump_guard_turns & require_mask)
        // and runs global Huber-IRLS Stage-2 CT/probability sheet-locking across Z-slabs.
        const std::size_t kStitchedMaxPixels =
            detail::surface_address_constrained() ? 268'435'456ULL : 1'073'741'824ULL;
        if (sl_opt.enabled) {
            require_arg(sl_opt.surface_side == "mid" || sl_opt.surface_side == "recto" ||
                            sl_opt.surface_side == "verso",
                        "sheet_lock.surface_side must be mid, recto, or verso");
            require_arg(std::isfinite(sl_opt.anti_fold_min_cos) && sl_opt.anti_fold_min_cos >= 0.0 &&
                            sl_opt.anti_fold_min_cos <= 0.99,
                        "anti_fold_min_cos must be in [0, 0.99]");
            require_arg(sl_opt.mesh_max_stretch == 0.0 ||
                            (std::isfinite(sl_opt.mesh_max_stretch) && sl_opt.mesh_max_stretch >= 1.05 &&
                             sl_opt.mesh_max_stretch <= 10.0),
                        "mesh_max_stretch must be 0 or in [1.05, 10.0]");
            require_arg(sl_opt.pixel_max_stretch == 0.0 ||
                            (std::isfinite(sl_opt.pixel_max_stretch) && sl_opt.pixel_max_stretch >= 1.05 &&
                             sl_opt.pixel_max_stretch <= 10.0),
                        "pixel_max_stretch must be 0 or in [1.05, 10.0]");
            require_arg(std::isfinite(sl_opt.side_offset_um), "side_offset_um must be finite");
        }
        const std::size_t nz_tot = z_hi - z_lo;
        const std::size_t ny_tot = full_field_shape[1];
        const std::size_t nx_tot = full_field_shape[2];
        const double v_est = static_cast<double>(nz_tot) * 1.4 * static_cast<double>(ny_tot + nx_tot);
        std::size_t coarse_stride = std::clamp<std::size_t>(
            static_cast<std::size_t>(std::ceil(std::sqrt(std::max(1.0, v_est / 190'000.0)))), 1, 8);
        while (coarse_stride > 1 &&
               ((nz_tot + coarse_stride - 1) / coarse_stride < 6 ||
                (ny_tot + coarse_stride - 1) / coarse_stride < 16 ||
                (nx_tot + coarse_stride - 1) / coarse_stride < 16)) {
            --coarse_stride;
        }

        if (requested_stride) {
            coarse_stride = requested_stride;
            require_arg((nz_tot-1)/coarse_stride >= 1 && (ny_tot-1)/coarse_stride >= 1 &&
                        (nx_tot-1)/coarse_stride >= 1, "turn_metric.coarse_stride leaves no cells");
        }
        require_arg(!recto || coarse_stride == 1, "recto_edges requires turn_metric.coarse_stride=1");
        FibreAlignOptions turn_fa = fa_opt;
        const bool fa_has_obj = cfg.has("fibre_align") && cfg.at("fibre_align").is_object();
        const bool user_set_aw = fa_has_obj && cfg.at("fibre_align").has("align_weight");
        const bool user_set_it = fa_has_obj && cfg.at("fibre_align").has("iterations");
        const bool user_set_rt = fa_has_obj && cfg.at("fibre_align").has("rtol");
        if (evidence.fibres.empty() && !user_set_aw) {
            turn_fa.align_weight = 0.0;
        }
        if (!user_set_it) turn_fa.iterations = std::max<std::size_t>(turn_fa.iterations, 300);
        if (!user_set_rt) turn_fa.rtol = std::min(turn_fa.rtol, 1e-5);
        auto flatten_turn = [&](Mesh& mesh, const std::vector<Vec>& normals) {
            // Keep a requested axial prior only when no fibre file was supplied.
            return flatten_fibre_impl(mesh, normals, turn_fa, evidence.fibres, !fibres_path.empty());
        };

        const std::size_t slab_h = use_z_bands ? z_band_planes : 256;
        struct SlabRange { std::size_t b0, b1; };
        std::vector<SlabRange> slabs;
        for (std::size_t b0 = z_lo; b0 < z_hi; b0 += slab_h) {
            slabs.push_back({b0, std::min(z_hi, b0 + slab_h)});
        }

        auto build_coarse_field_indexed = [&](double lv_min, double lv_max) -> Array {
            const std::size_t cZ = (nz_tot + coarse_stride - 1) / coarse_stride;
            const std::size_t cY = (ny_tot + coarse_stride - 1) / coarse_stride;
            const std::size_t cX = (nx_tot + coarse_stride - 1) / coarse_stride;
            Array cfield{{cZ, cY, cX}, std::vector<double>(cZ * cY * cX, 0.0), "<f8"};

            const Shape full_shape3{full_field_shape[0], full_field_shape[1], full_field_shape[2]};
            const auto field_chunks_vec = field_vol.chunks();
            const bool can_use_chunk_index = (field_chunks_vec.size() == 3);
            Shape field_chunk_shape{0, 0, 0};
            if (can_use_chunk_index) {
                field_chunk_shape = {field_chunks_vec[0], field_chunks_vec[1], field_chunks_vec[2]};
            }
            std::optional<ChunkMinMaxIndex> chunk_idx;
            if (can_use_chunk_index) {
                chunk_idx = ChunkMinMaxIndex::load_for_zarr(field_path, full_shape3, field_chunk_shape);
            }

            const bool full_field_phase_cal =
                (phase_cal_opt.enabled && !phase_lattice.loaded_from_file &&
                 phase_cal_opt.band_turns == 0.0 && !phase_cal_opt.level_band.has_value());
            if (chunk_idx && chunk_idx->is_complete() && !full_field_phase_cal) {
                const double tl_min = sn_opt.turn ? turn_level(lv_min, *sn_opt.turn) : lv_min;
                const double tl_max = sn_opt.turn ? turn_level(lv_max, *sn_opt.turn) : lv_max;
                double margin_turns = sn_opt.turn.has_value() ? 2.0 : 1.0;
                double lo_l = std::min(tl_min, tl_max);
                double hi_l = std::max(tl_min, tl_max);
                if (phase_cal_opt.enabled) {
                    if (phase_lattice.loaded_from_file) {
                        margin_turns = std::max(margin_turns,
                                                margin_turns + phase_lattice.correction_turns_max_abs);
                    } else {
                        margin_turns = std::max(margin_turns + phase_cal_opt.max_correction_turns,
                                                phase_cal_opt.band_turns > 0.0 ? (phase_cal_opt.band_turns + 1.5) : 0.0);
                        if (phase_cal_opt.lattice_type == "scroll") {
                            margin_turns += std::max(4.0, phase_cal_opt.scroll_step_turns) + 1.0;
                        }
                        if (phase_cal_opt.level_band.has_value()) {
                            lo_l = std::min(lo_l, phase_cal_opt.level_band->first);
                            hi_l = std::max(hi_l, phase_cal_opt.level_band->second);
                        }
                    }
                }
                const double bound_a = (lo_l - margin_turns) * sheet_step;
                const double bound_b = (hi_l + margin_turns) * sheet_step;
                const double raw_lo = std::min(bound_a, bound_b);
                const double raw_hi = std::max(bound_a, bound_b);
                const auto active_chunks = chunk_idx->active_chunks_for_range(raw_lo, raw_hi);

                const std::size_t cz_sz = field_chunk_shape[0];
                const std::size_t cy_sz = field_chunk_shape[1];
                const std::size_t cx_sz = field_chunk_shape[2];
                const std::size_t gz = chunk_idx->grid_dims[0];
                const std::size_t gy = chunk_idx->grid_dims[1];
                const std::size_t gx = chunk_idx->grid_dims[2];

                std::vector<std::vector<std::size_t>> cz_by_zchunk(gz);
                for (std::size_t cz = 0; cz < cZ; ++cz) {
                    const std::size_t fz = z_lo + cz * coarse_stride;
                    cz_by_zchunk[fz / cz_sz].push_back(cz);
                }

                for (std::size_t zc = 0; zc < gz; ++zc) {
                    const auto& cz_list = cz_by_zchunk[zc];
                    if (cz_list.empty()) continue;

                    std::vector<Shape> active_layer_chunks;
                    for (std::size_t yc = 0; yc < gy; ++yc) {
                        const std::size_t fy0 = yc * cy_sz;
                        const std::size_t fy1 = std::min(ny_tot, fy0 + cy_sz);
                        const std::size_t cy0 = (fy0 + coarse_stride - 1) / coarse_stride;
                        const std::size_t cy1 = (fy1 + coarse_stride - 1) / coarse_stride;
                        if (cy0 >= cy1) continue;
                        for (std::size_t xc = 0; xc < gx; ++xc) {
                            const std::size_t fx0 = xc * cx_sz;
                            const std::size_t fx1 = std::min(nx_tot, fx0 + cx_sz);
                            const std::size_t cx0 = (fx0 + coarse_stride - 1) / coarse_stride;
                            const std::size_t cx1 = (fx1 + coarse_stride - 1) / coarse_stride;
                            if (cx0 >= cx1) continue;

                            const std::size_t flat = (zc * gy + yc) * gx + xc;
                            if (active_chunks[flat]) {
                                active_layer_chunks.push_back(Shape{zc, yc, xc});
                            } else {
                                const auto& cr = chunk_idx->entries[flat];
                                const double fill_raw = (static_cast<double>(cr.min_val) > raw_hi)
                                                            ? static_cast<double>(cr.min_val)
                                                            : static_cast<double>(cr.max_val);
                                const double fill_val = fill_raw / sheet_step;
                                for (std::size_t cz : cz_list) {
                                    for (std::size_t cy = cy0; cy < cy1; ++cy) {
                                        double* row = cfield.data.data() + (cz * cY + cy) * cX;
                                        for (std::size_t cx = cx0; cx < cx1; ++cx) row[cx] = fill_val;
                                    }
                                }
                            }
                        }
                    }

                    if (!active_layer_chunks.empty()) {
                        if (field_cache) field_cache->ensure_chunks(active_layer_chunks);
                        const std::size_t fz_min = z_lo + cz_list.front() * coarse_stride;
                        const std::size_t fz_max = z_lo + cz_list.back() * coarse_stride + 1;
                        detail::parallel_chunks(
                            active_layer_chunks.size(), 1,
                            [&](std::size_t, std::size_t, std::size_t a, std::size_t b) {
                                for (std::size_t idx = a; idx < b; ++idx) {
                                    const auto cc = active_layer_chunks[idx];
                                    const std::size_t fy0 = cc[1] * cy_sz;
                                    const std::size_t fy1 = std::min(ny_tot, fy0 + cy_sz);
                                    const std::size_t fx0 = cc[2] * cx_sz;
                                    const std::size_t fx1 = std::min(nx_tot, fx0 + cx_sz);
                                    const Array sub = load_crop(field_path, {fz_min, fy0, fx0}, {fz_max, fy1, fx1});
                                    const std::size_t sub_nx = fx1 - fx0;
                                    const std::size_t sub_ny = fy1 - fy0;
                                    const std::size_t cy0 = (fy0 + coarse_stride - 1) / coarse_stride;
                                    const std::size_t cy1 = (fy1 + coarse_stride - 1) / coarse_stride;
                                    const std::size_t cx0 = (fx0 + coarse_stride - 1) / coarse_stride;
                                    const std::size_t cx1 = (fx1 + coarse_stride - 1) / coarse_stride;
                                    for (std::size_t cz : cz_list) {
                                        const std::size_t lz = (z_lo + cz * coarse_stride) - fz_min;
                                        for (std::size_t cy = cy0; cy < cy1; ++cy) {
                                            const std::size_t ly = cy * coarse_stride - fy0;
                                            double* dst = cfield.data.data() + (cz * cY + cy) * cX;
                                            const double* src = sub.data.data() + (lz * sub_ny + ly) * sub_nx;
                                            for (std::size_t cx = cx0; cx < cx1; ++cx) {
                                                dst[cx] = src[cx * coarse_stride - fx0] / sheet_step;
                                            }
                                        }
                                    }
                                }
                            });
                    }
                }
            } else {
                std::optional<ChunkMinMaxIndex> idx_builder;
                if (can_use_chunk_index && z_lo == 0 && z_hi == full_field_shape[0]) {
                    idx_builder = ChunkMinMaxIndex::create_for_zarr(field_path, full_shape3, field_chunk_shape);
                }
                for (std::size_t bi = 0; bi < slabs.size(); ++bi) {
                    const auto [b0, b1] = slabs[bi];
                    if (bi > 0 && field_cache) field_cache->wait_prefetch();
                    if (field_cache) field_cache->ensure_crop({b0, 0, 0}, {b1, ny_tot, nx_tot});
                    const Array slab = load_crop(field_path, {b0, 0, 0}, {b1, ny_tot, nx_tot});
                    if (bi + 1 < slabs.size() && field_cache) {
                        field_cache->prefetch_crop({slabs[bi + 1].b0, 0, 0}, {slabs[bi + 1].b1, ny_tot, nx_tot});
                    }
                    if (idx_builder) idx_builder->update_from_slab(b0, b1, slab);
                    detail::parallel_chunks(cZ, 1, [&](std::size_t, std::size_t, std::size_t cz_b, std::size_t cz_e) {
                        for (std::size_t cz = cz_b; cz < cz_e; ++cz) {
                            const std::size_t fz = z_lo + cz * coarse_stride;
                            if (fz < b0 || fz >= b1) continue;
                            const std::size_t lz = fz - b0;
                            for (std::size_t cy = 0; cy < cY; ++cy) {
                                const std::size_t fy = cy * coarse_stride;
                                for (std::size_t cx = 0; cx < cX; ++cx) {
                                    const std::size_t fx = cx * coarse_stride;
                                    cfield.data[(cz * cY + cy) * cX + cx] =
                                        slab.data[(lz * ny_tot + fy) * nx_tot + fx] / sheet_step;
                                }
                            }
                        }
                    });
                }
                if (field_cache) field_cache->wait_prefetch();
                if (idx_builder && idx_builder->is_complete()) {
                    (void)idx_builder->save_for_zarr(field_path);
                }
            }
            return cfield;
        };

        if (batch_mode) {
            const Path parent = fs::canonical(fs::absolute(output).parent_path());
            const Path final_out = parent / output.filename();
            require(!fs::exists(fs::symlink_status(final_out)), "output directory already exists");
            transaction::Staging txn(parent);
            const Path stage = txn.path();

            const std::size_t default_batch = detail::surface_address_constrained() ? 2 : 8;
            const std::size_t eff_batch_size =
                batch_size_cfg > 0 ? std::min(batch_size_cfg, batch_levels.size())
                                   : std::min(default_batch, batch_levels.size());

            Json::List sheets_json;
            sheets_json.reserve(batch_levels.size());
            std::size_t sheets_complete = 0, sheets_empty = 0;

            auto emit_batch_sheet = [&](std::size_t global_idx, double lv, bool is_empty,
                                        const ExtractedSurface& ext, Grid& g_in,
                                        const SheetLockReport& lr, const FibreAlignReport& ar,
                                        const Json::List& z_bands_lv, std::size_t stride_used = 1, Array* material = nullptr) {
                const std::string dir_name = format_sheet_dir(global_idx);
                const Path sheet_dir = stage / dir_name;
                fs::create_directory(sheet_dir);
                std::size_t gh = 0, gw = 0, cov = 0;
                if (!is_empty && g_in.mask.shape.size() == 2) {
                    gh = g_in.mask.shape[0];
                    gw = g_in.mask.shape[1];
                    cov = static_cast<std::size_t>(
                        std::count(g_in.mask.data.begin(), g_in.mask.data.end(), 1.0));
                }
                const bool empty_eff = is_empty || cov == 0;
                if (empty_eff) {
                    gh = 0;
                    gw = 0;
                }
                SheetLockReport empty_lr;
                empty_lr.surface_side = sl_opt.surface_side;
                const SheetLockReport& lr_out = empty_eff ? empty_lr : lr;
                const FibreAlignReport empty_ar;
                const FibreAlignReport& ar_out = empty_eff ? empty_ar : ar;
                Json::List tiles_lv;
                std::string tif_sha_lv;
                Json metric;
                GridSmoothReport smooth_lv;
                if (!empty_eff) {
                    metric = export_sheet_dir(sheet_dir, ext, g_in, tiles_lv, tif_sha_lv, stride_used, material, &smooth_lv);
                    ++sheets_complete;
                } else {
                    ++sheets_empty;
                }
                Json::Object sub_rec{
                    {"schema", Json(std::string("sprezzatura-sheet-extract-v1"))},
                    {"status", Json(std::string(empty_eff ? "EMPTY" : "COMPLETE"))},
                    {"level", json_num(lv)},
                    {"flattening", Json(effective_flattening)},
                    {"physical_acceptance", Json(false)},
                    {"physical_review", Json(std::string("unassessed"))},
                    {"config_sha256", Json(cfg_sha)},
                    {"vertices", json_size(empty_eff ? 0 : ext.mesh.vertices.size())},
                    {"faces", json_size(empty_eff ? 0 : ext.mesh.faces.size())},
                    {"grid_shape", Json(Json::List{json_size(gh), json_size(gw)})},
                    {"covered_pixels", json_size(cov)},
                    {"pitch_um", json_num(pitch_um)},
                    {"sheet_lock", build_lock_json(lr_out)},
                    {"partial_mesh", Json(false)},
                    {"fibre_align", build_align_json(ar_out)},
                };
                if (!empty_eff && grid_smooth_active) sub_rec["grid_smooth"] = build_grid_smooth_json(smooth_lv);
                if (!empty_eff) sub_rec["turn_metric"] = metric;
                if (!tiles_lv.empty()) sub_rec["tiles"] = Json(tiles_lv);
                if (!empty_eff && !z_bands_lv.empty()) sub_rec["z_bands"] = Json(z_bands_lv);
                if (cfg.has("frame")) sub_rec["frame"] = cfg.at("frame");
                if (cfg.has("calibration")) sub_rec["calibration"] = cfg.at("calibration");
                write_receipt_file(sheet_dir / "SHEET-EXTRACT.json", Json(std::move(sub_rec)));

                Json::Object summary{
                    {"index", json_size(global_idx)},
                    {"level", json_num(lv)},
                    {"dir", Json(dir_name)},
                    {"status", Json(std::string(empty_eff ? "EMPTY" : "COMPLETE"))},
                    {"vertices", json_size(empty_eff ? 0 : ext.mesh.vertices.size())},
                    {"faces", json_size(empty_eff ? 0 : ext.mesh.faces.size())},
                    {"grid_shape", Json(Json::List{json_size(gh), json_size(gw)})},
                    {"covered_pixels", json_size(cov)},
                    {"ct_gain_mean", json_num(lr_out.ct_gain_mean)},
                    {"stretch_median", json_num(ar_out.stretch_median)},
                    {"stretch_p95", json_num(ar_out.stretch_p95)},
                    {"flipped_faces", json_size(ar_out.flipped_faces)},
                    {"components", json_size(ar_out.components)},
                };
                if (!empty_eff && grid_smooth_active) summary["grid_smooth"] = build_grid_smooth_json(smooth_lv);
                if (!empty_eff) summary["turn_metric"] = metric;
                if (!tiles_lv.empty()) summary["tiles"] = Json(std::move(tiles_lv));
                sheets_json.emplace_back(std::move(summary));
            };

            if (coarse_stride == 1) {
                // Single shared full-resolution read for all batch levels.
                Geometry b_geo = field_geo;
                b_geo.origin[2] += static_cast<double>(z_lo) * field_geo.spacing[2];
                const Shape lo{z_lo, 0, 0};
                const Shape hi{z_hi, ny_tot, nx_tot};
                if (field_cache) field_cache->ensure_crop(lo, hi);
                if (mask_cache) mask_cache->ensure_crop(lo, hi);
                Array field = (z_lo == 0 && z_hi == full_field_shape[0])
                                  ? load_array(field_path)
                                  : load_crop(field_path, lo, hi);
                const Array mask = mask_path.empty()
                                       ? Array{}
                                       : ((z_lo == 0 && z_hi == full_field_shape[0])
                                              ? load_array(mask_path)
                                              : load_crop(mask_path, lo, hi));
                validate_field_array(field, mask, b_geo);
                if (phase_cal_opt.enabled) {
                    double lv_min = batch_levels.front(), lv_max = batch_levels.front();
                    for (double lv : batch_levels) {
                        lv_min = std::min(lv_min, lv);
                        lv_max = std::max(lv_max, lv);
                    }
                    calibrate_resident_phase(
                        field, mask, b_geo,
                        std::make_pair(turn_level(lv_min, *sn_opt.turn), turn_level(lv_max, *sn_opt.turn)));
                }
                Array guide_scaled;
                if (scale_field) {
                    guide_scaled = field;
                    for (double& x : guide_scaled.data) x /= sheet_step;
                }
                const Array& extract_src = scale_field ? guide_scaled : field;

                for (std::size_t li = 0; li < batch_levels.size(); ++li) {
                    const double lv = batch_levels[li];
                    ExtractedSurface lv_ext;
                    SheetLockReport lv_lock;
                    lv_lock.surface_side = sl_opt.surface_side;
                    FibreAlignReport lv_align;
                    Grid lv_grid;
                    if (!try_extract_surface_nets_nonempty(extract_src, mask, b_geo, lv, sn_opt, lv_ext)) {
                        emit_batch_sheet(li, lv, true, lv_ext, lv_grid, lv_lock, lv_align, {});
                        continue;
                    }
                    if (ct_cache) ensure_surface_chunks(ct_cache, ct_geo, lv_ext.mesh);
                    if (prob_cache) ensure_surface_chunks(prob_cache, prob_geo, lv_ext.mesh);
                    const std::optional<double> lv_lock_level(lv);
                    lv_lock = lock_mesh_to_sheet(
                        lv_ext.mesh, lv_ext.normals, field, b_geo, sheet_step, evidence, sl_opt, sn_opt.turn, lv_lock_level);
                    lv_align = flatten_turn(lv_ext.mesh, lv_ext.normals);
                    if (lv_align.components > 1 || lv_ext.normals.size() != lv_ext.mesh.vertices.size()) {
                        lv_ext.normals = compute_smooth_normals(lv_ext.mesh, 2, &field, &b_geo);
                    }
                    lv_grid = rasterize_smooth_grid(lv_ext.mesh, lv_ext.normals, pitch_um, kStitchedMaxPixels, rast_cuda_ptr);
                    Array lv_pair;
                    if (paired) lv_pair = lv_grid.xyz;
                    refine_grid_to_sheet(lv_grid, field, b_geo, sheet_step, evidence, sl_opt, lv_lock, sn_opt.turn, lv_lock_level, pitch_um);
                    emit_batch_sheet(li, lv, false, lv_ext, lv_grid, lv_lock, lv_align, {}, 1, &lv_pair);
                }
            } else {
                // 1. Build coarse 3D field ONCE for all levels and all waves (using chunk min/max index when available).
                const std::size_t cZ = (nz_tot + coarse_stride - 1) / coarse_stride;
                const std::size_t cY = (ny_tot + coarse_stride - 1) / coarse_stride;
                const std::size_t cX = (nx_tot + coarse_stride - 1) / coarse_stride;
                double lv_min = batch_levels.front();
                double lv_max = batch_levels.front();
                for (double lv : batch_levels) {
                    lv_min = std::min(lv_min, lv);
                    lv_max = std::max(lv_max, lv);
                }
                Array cfield = build_coarse_field_indexed(lv_min, lv_max);

                auto build_coarse_geo = [&](std::size_t s) {
                    Geometry cg = field_geo;
                    cg.origin[2] += static_cast<double>(z_lo) * field_geo.spacing[2];
                    for (int d = 0; d < 3; ++d) cg.spacing[d] *= static_cast<double>(s);
                    return cg;
                };
                auto make_coarse_sn = [&](std::size_t s) {
                    SurfaceNetsOptions csn = sn_opt;
                    csn.require_mask = false;
                    csn.jump_guard_turns = 0.0;
                    csn.guide_smooth_sigma = sn_opt.guide_smooth_sigma > 0.0
                                                 ? (sn_opt.guide_smooth_sigma / static_cast<double>(s))
                                                 : 0.0;
                    csn.min_component_faces = sn_opt.min_component_faces > 0
                                                  ? std::max<std::size_t>(1, sn_opt.min_component_faces / (s * s))
                                                  : 0;
                    return csn;
                };
                const Geometry cgeo_base = build_coarse_geo(coarse_stride);
                const SurfaceNetsOptions csn_base = make_coarse_sn(coarse_stride);
                if (phase_cal_opt.enabled) {
                    calibrate_streaming_phase(
                        &cfield, &cgeo_base,
                        std::make_pair(turn_level(lv_min, *sn_opt.turn), turn_level(lv_max, *sn_opt.turn)));
                    apply_phase_calibration(cfield, cgeo_base, phase_lattice, 1.0);
                }
                std::optional<ScrollSpatialIndex> cached_scroll_idx;
                if (phase_cal_opt.enabled && phase_lattice.lattice_type == "scroll" &&
                    (phase_lattice.loaded_from_file || phase_lattice.probes_accepted > 0) &&
                    !phase_lattice.scroll.node_dp.empty()) {
                    cached_scroll_idx.emplace();
                    cached_scroll_idx->build(
                        phase_lattice.scroll,
                        std::max(phase_lattice.scroll.tangent_step_um, phase_lattice.scroll.max_pitch_um));
                }

                // Lazily built 2x-decimated coarse field shared by any level exceeding 260k coarse vertices.
                std::optional<Array> cfield_2x;
                Geometry cgeo_2x;
                SurfaceNetsOptions csn_2x;
                auto ensure_cfield_2x = [&]() -> bool {
                    if (cfield_2x.has_value()) return true;
                    if (!(cZ >= 12 && cY >= 32 && cX >= 32)) return false;
                    const std::size_t nZ = (cZ + 1) / 2, nY = (cY + 1) / 2, nX = (cX + 1) / 2;
                    Array cf2{{nZ, nY, nX}, std::vector<double>(nZ * nY * nX, 0.0), "<f8"};
                    for (std::size_t z = 0; z < nZ; ++z)
                        for (std::size_t y = 0; y < nY; ++y)
                            for (std::size_t x = 0; x < nX; ++x)
                                cf2.data[(z * nY + y) * nX + x] = cfield.data[((z * 2) * cY + (y * 2)) * cX + (x * 2)];
                    cfield_2x.emplace(std::move(cf2));
                    cgeo_2x = build_coarse_geo(coarse_stride * 2);
                    csn_2x = make_coarse_sn(coarse_stride * 2);
                    return true;
                };

                const double h_fd = 0.25 * std::min({field_geo.spacing[0], field_geo.spacing[1], field_geo.spacing[2]});
                const double max_lock_um = sl_opt.pixel_max_shift_um;
                const bool has_vol_ev = (evidence.ct || !evidence.ct_path.empty() || evidence.ct_cache ||
                                         evidence.surface_prob || !evidence.surface_prob_path.empty() || evidence.surface_prob_cache);

                struct BatchSlot {
                    Array material;
                    std::size_t global_idx = 0;
                    double level = 0.0;
                    double target_base = 0.0;
                    double max_iso_shift = 80.0;
                    double total_side_offset = 0.0;
                    bool empty = false;
                    std::size_t stride_used = 1;
                    bool do_px_lock = false;
                    ExtractedSurface extracted;
                    SheetLockReport lock_report;
                    FibreAlignReport align_report;
                    Grid grid;
                    std::vector<std::vector<std::size_t>> slab_pids_all;
                    std::vector<double> s_lo, s_hi, target_arr, data_w;
                    std::unique_ptr<SlabLockAccum> accum;
                };

                // 2. Process levels in memory-bounded waves sharing full-res Z-slab reads & CT BrickSampler LRU.
                for (std::size_t w0 = 0; w0 < batch_levels.size(); w0 += eff_batch_size) {
                    const std::size_t w1 = std::min(w0 + eff_batch_size, batch_levels.size());
                    const std::size_t wn = w1 - w0;
                    std::vector<BatchSlot> wave(wn);
                    bool any_active = false;
                    bool any_px_lock = false;
                    double wave_max_iso_shift = 80.0;

                    for (std::size_t si = 0; si < wn; ++si) {
                        auto& slot = wave[si];
                        slot.global_idx = w0 + si;
                        slot.level = batch_levels[slot.global_idx];
                        slot.target_base = turn_level(slot.level, *sn_opt.turn);
                        slot.lock_report.surface_side = sl_opt.surface_side;

                        ExtractedSurface c_ext;
                        const Array* cf_used = &cfield;
                        const Geometry* cg_used = &cgeo_base;
                        if (!try_extract_surface_nets_nonempty(cfield, {}, cgeo_base, slot.level, csn_base, c_ext)) {
                            slot.empty = true;
                            continue;
                        }
                        if (!requested_stride && c_ext.mesh.vertices.size() > 260'000 && ensure_cfield_2x()) {
                            cf_used = &(*cfield_2x);
                            cg_used = &cgeo_2x;
                            if (!try_extract_surface_nets_nonempty(*cf_used, {}, *cg_used, slot.level, csn_2x, c_ext)) {
                                slot.empty = true;
                                continue;
                            }
                        }

                        slot.stride_used = coarse_stride * (cf_used == &cfield ? 1U : 2U);
                        double side_offset_extra = 0.0;
                        if (sl_opt.enabled && !evidence.fibres.empty()) {
                            SheetLockOptions sl_fib = sl_opt;
                            sl_fib.ct_weight = 0.0;
                            sl_fib.prob_weight = 0.0;
                            Mesh tmp_m = c_ext.mesh;
                            std::vector<Vec> tmp_n = c_ext.normals;
                            const std::optional<double> lv_opt(slot.level);
                            const SheetLockReport fib_rep = lock_mesh_to_sheet(
                                tmp_m, tmp_n, *cf_used, *cg_used, 1.0, evidence, sl_fib, sn_opt.turn, lv_opt);
                            slot.lock_report.hv_paired_vertices = fib_rep.hv_paired_vertices;
                            slot.lock_report.hv_normal_offset_um_median = fib_rep.hv_normal_offset_um_median;
                            slot.lock_report.side_orientation_status = fib_rep.side_orientation_status;
                            slot.lock_report.normal_inward_fraction = fib_rep.normal_inward_fraction;
                            slot.lock_report.surface_side = fib_rep.surface_side;
                            if (sl_opt.surface_side == "recto" && fib_rep.hv_paired_vertices > 0) {
                                side_offset_extra = 0.5 * fib_rep.hv_normal_offset_um_median;
                            } else if (sl_opt.surface_side == "verso" && fib_rep.hv_paired_vertices > 0) {
                                side_offset_extra = -0.5 * fib_rep.hv_normal_offset_um_median;
                            }
                        }
                        slot.total_side_offset = sl_opt.side_offset_um + side_offset_extra;
                        slot.do_px_lock = sl_opt.enabled && sl_opt.pixel_lock && (has_vol_ev || std::abs(slot.total_side_offset) > 1e-9);
                        const double coarse_sp_max = std::max({cg_used->spacing[0], cg_used->spacing[1], cg_used->spacing[2]});
                        slot.max_iso_shift = std::max(1.5 * coarse_sp_max, 80.0);
                        wave_max_iso_shift = std::max(wave_max_iso_shift, slot.max_iso_shift);

                        slot.align_report = flatten_turn(c_ext.mesh, c_ext.normals);
                        if (slot.align_report.components > 1 || c_ext.normals.size() != c_ext.mesh.vertices.size()) {
                            c_ext.normals = compute_smooth_normals(c_ext.mesh, 2, cf_used, cg_used);
                        }
                        slot.extracted = std::move(c_ext);
                        slot.grid = rasterize_smooth_grid(slot.extracted.mesh, slot.extracted.normals,
                                                          pitch_um, kStitchedMaxPixels, rast_cuda_ptr);
                        slot.slab_pids_all = partition_grid_into_z_slabs(
                            slot.grid, field_geo, z_lo, slab_h, slabs.size());
                        const std::size_t g_pixels = slot.grid.mask.data.size();
                        if (slot.do_px_lock) {
                            slot.s_lo.assign(g_pixels, 0.0);
                            slot.s_hi.assign(g_pixels, 0.0);
                            slot.target_arr.assign(g_pixels, 0.0);
                            slot.data_w.assign(g_pixels, 0.0);
                            slot.accum = std::make_unique<SlabLockAccum>();
                            any_px_lock = true;
                        }
                        any_active = true;
                    }

                    if (any_active) {
                        const std::size_t z_pad =
                            static_cast<std::size_t>(std::ceil(
                                (wave_max_iso_shift + std::max(max_lock_um, 60.0)) / std::max(field_geo.spacing[2], 1e-6))) + 2;
                        std::optional<BrickSampler> ct_slab, prob_slab;
                        if (any_px_lock) {
                            ct_slab.emplace(evidence.ct, evidence.ct_path, evidence.ct_geometry, evidence.ct_cache);
                            prob_slab.emplace(evidence.surface_prob, evidence.surface_prob_path,
                                              evidence.surface_prob_geometry, evidence.surface_prob_cache);
                        }

                        // Identify non-empty Z-slabs for this wave so unused slabs are never read from disk.
                        std::vector<std::size_t> active_slabs;
                        active_slabs.reserve(slabs.size());
                        for (std::size_t bi = 0; bi < slabs.size(); ++bi) {
                            bool has_px = false;
                            for (const auto& slot : wave) {
                                if (!slot.empty && !slot.slab_pids_all[bi].empty()) {
                                    has_px = true;
                                    break;
                                }
                            }
                            if (has_px) active_slabs.push_back(bi);
                        }

                        // Precompute tight padded XY voxel bounds for every active slab so Stage 2a
                        // only reads the field chunks intersecting the active sheet(s) in this wave.
                        const double min_sp_xy = std::max(std::min(field_geo.spacing[0], field_geo.spacing[1]), 1e-6);
                        const std::size_t xy_pad =
                            static_cast<std::size_t>(std::ceil(
                                (wave_max_iso_shift + std::max(max_lock_um, 60.0)) / min_sp_xy)) + 4;
                        struct SlabBox {
                            Shape lo{0, 0, 0};
                            Shape hi{0, 0, 0};
                        };
                        std::vector<SlabBox> slab_boxes(active_slabs.size());
                        for (std::size_t ai = 0; ai < active_slabs.size(); ++ai) {
                            const std::size_t bi = active_slabs[ai];
                            const auto [b0, b1] = slabs[bi];
                            const std::size_t pad0 = (b0 >= z_lo + z_pad) ? (b0 - z_pad) : z_lo;
                            const std::size_t pad1 = std::min(z_hi, b1 + z_pad);
                            std::size_t y_min = ny_tot, y_max = 0;
                            std::size_t x_min = nx_tot, x_max = 0;
                            for (const auto& slot : wave) {
                                if (slot.empty) continue;
                                for (std::size_t pid : slot.slab_pids_all[bi]) {
                                    const double gx_v = (slot.grid.xyz.data[pid * 3 + 0] - field_geo.origin[0]) / field_geo.spacing[0];
                                    const double gy_v = (slot.grid.xyz.data[pid * 3 + 1] - field_geo.origin[1]) / field_geo.spacing[1];
                                    if (!std::isfinite(gx_v) || !std::isfinite(gy_v)) continue;
                                    const std::size_t ix = static_cast<std::size_t>(
                                        std::clamp(std::floor(gx_v), 0.0, static_cast<double>(nx_tot - 1)));
                                    const std::size_t iy = static_cast<std::size_t>(
                                        std::clamp(std::floor(gy_v), 0.0, static_cast<double>(ny_tot - 1)));
                                    x_min = std::min(x_min, ix);
                                    x_max = std::max(x_max, ix);
                                    y_min = std::min(y_min, iy);
                                    y_max = std::max(y_max, iy);
                                }
                            }
                            if (y_min <= y_max && x_min <= x_max) {
                                const std::size_t ylo = (y_min > xy_pad) ? (y_min - xy_pad) : 0;
                                const std::size_t yhi = std::min(ny_tot, y_max + 1 + xy_pad);
                                const std::size_t xlo = (x_min > xy_pad) ? (x_min - xy_pad) : 0;
                                const std::size_t xhi = std::min(nx_tot, x_max + 1 + xy_pad);
                                slab_boxes[ai] = {{pad0, ylo, xlo}, {pad1, yhi, xhi}};
                            } else {
                                slab_boxes[ai] = {{pad0, 0, 0}, {pad1, ny_tot, nx_tot}};
                            }
                        }

                        for (std::size_t ai = 0; ai < active_slabs.size(); ++ai) {
                            const std::size_t bi = active_slabs[ai];
                            const Shape plo = slab_boxes[ai].lo;
                            const Shape phi = slab_boxes[ai].hi;
                            Geometry b_geo = field_geo;
                            b_geo.origin[0] += static_cast<double>(plo[2]) * field_geo.spacing[0];
                            b_geo.origin[1] += static_cast<double>(plo[1]) * field_geo.spacing[1];
                            b_geo.origin[2] += static_cast<double>(plo[0]) * field_geo.spacing[2];
                            if (ai > 0) {
                                if (field_cache) field_cache->wait_prefetch();
                                if (mask_cache) mask_cache->wait_prefetch();
                            }
                            if (field_cache) field_cache->ensure_crop(plo, phi);
                            if (mask_cache) mask_cache->ensure_crop(plo, phi);
                            Array b_field = load_crop(field_path, plo, phi);
                            const Array b_mask = mask_path.empty() ? Array{} : load_crop(mask_path, plo, phi);
                            if (ai + 1 < active_slabs.size()) {
                                const Shape nlo = slab_boxes[ai + 1].lo;
                                const Shape nhi = slab_boxes[ai + 1].hi;
                                if (field_cache) field_cache->prefetch_crop(nlo, nhi);
                                if (mask_cache) mask_cache->prefetch_crop(nlo, nhi);
                            }
                            validate_field_array(b_field, b_mask, b_geo);
                            if (phase_cal_opt.enabled) {
                                std::optional<std::pair<double, double>> active_w_rng;
                                double tb_lo = std::numeric_limits<double>::infinity();
                                double tb_hi = -std::numeric_limits<double>::infinity();
                                for (const auto& slot : wave) {
                                    if (slot.empty || slot.slab_pids_all[bi].empty()) continue;
                                    tb_lo = std::min(tb_lo, slot.target_base);
                                    tb_hi = std::max(tb_hi, slot.target_base);
                                }
                                if (std::isfinite(tb_lo) && std::isfinite(tb_hi)) {
                                    // Assumes true_pitch >= max(sl_opt.min_pitch_um, 20.0); ScrollSpatialIndex
                                    // evaluates convex blends of node_dp bounded by correction_turns_max_abs.
                                    const double shift_turns = std::ceil(
                                        (wave_max_iso_shift + std::max(max_lock_um, 60.0)) /
                                        std::max(sl_opt.min_pitch_um, 20.0));
                                    const double lock_turns = std::isfinite(sl_opt.max_shift_sheets)
                                        ? std::max(sl_opt.max_shift_sheets, 0.35)
                                        : 0.0;
                                    const double margin = 3.0 + phase_lattice.correction_turns_max_abs +
                                                          std::max(shift_turns, lock_turns);
                                    active_w_rng = std::make_pair(tb_lo - margin, tb_hi + margin);
                                }
                                apply_phase_calibration_impl(
                                    b_field, b_geo, phase_lattice, sheet_step,
                                    cached_scroll_idx ? &(*cached_scroll_idx) : nullptr, active_w_rng);
                            }

                            // 2a. Newton 1x snap + vetoes for every active slot in this slab.
                            for (auto& slot : wave) {
                                if (slot.empty || slot.slab_pids_all[bi].empty()) continue;
                                project_slab_pixels_to_isosurface(
                                    slot.grid, slot.slab_pids_all[bi], b_field, b_mask, b_geo,
                                    sheet_step, slot.target_base, sn_opt, h_fd, slot.max_iso_shift);
                            }

                            // 2b. Unified sparse CT/prob prefetch + shared-LRU profile scan across all wave slots.
                            if (any_px_lock) {
                                auto prefetch_wave = [&](ZarrCache* vc, const Geometry& vgeo) {
                                    if (!vc) return;
                                    std::vector<Shape> coords;
                                    std::unordered_set<std::uint64_t> seen;
                                    for (const auto& slot : wave) {
                                        if (slot.empty || !slot.do_px_lock || slot.slab_pids_all[bi].empty()) continue;
                                        collect_slab_prefetch_coords(
                                            slot.grid, slot.slab_pids_all[bi], vc, vgeo, max_lock_um, coords, seen);
                                    }
                                    std::sort(coords.begin(), coords.end());
                                    vc->ensure_chunks(coords);
                                };
                                prefetch_wave(ct_cache, ct_geo);
                                prefetch_wave(prob_cache, prob_geo);

                                for (auto& slot : wave) {
                                    if (slot.empty || !slot.do_px_lock || slot.slab_pids_all[bi].empty()) continue;
                                    scan_slab_ct_profiles(
                                        slot.grid, slot.slab_pids_all[bi], b_field, b_geo,
                                        sheet_step, slot.target_base, sn_opt, sl_opt,
                                        max_lock_um, slot.total_side_offset,
                                        *ct_slab, *prob_slab,
                                        slot.s_lo, slot.s_hi, slot.target_arr, slot.data_w, *slot.accum);
                                }
                            }
                        }
                        field_vol.wait_prefetch();
                        mask_vol.wait_prefetch();
                        ct_slab.reset();
                        prob_slab.reset();
                    }

                    // 2c. Finalize, export, and immediately release each slot's RAM.
                    for (auto& slot : wave) {
                        Json::List z_bands_lv;
                        if (!slot.empty) {
                            if (paired) slot.material = slot.grid.xyz;
                            if (slot.do_px_lock) {
                                slot.lock_report.ct_profiles_attempted = slot.accum->attempted.load();
                                slot.lock_report.ct_profiles_measured = slot.accum->measured.load();
                                slot.lock_report.vertices_clamped = slot.accum->clamped.load();
                                const std::size_t n_lk = slot.accum->locked.load();
                                slot.lock_report.ct_lock_active = (slot.lock_report.ct_profiles_measured > 0);
                                slot.lock_report.ct_gain_mean =
                                    (n_lk > 0) ? (slot.accum->gain_sum / static_cast<double>(n_lk)) : 0.0;
                                slot.lock_report.max_abs_delta_sheets = slot.accum->max_delta_sheets;
                                finalize_banded_grid_lock(slot.grid, slot.s_lo, slot.s_hi,
                                                          slot.target_arr, slot.data_w,
                                                          sl_opt, pitch_um, slot.lock_report);
                            }
                            // Release lock/partition scratch buffers before TIFXYZ export allocates render buffers.
                            slot.slab_pids_all.clear();
                            slot.slab_pids_all.shrink_to_fit();
                            slot.s_lo.clear();
                            slot.s_lo.shrink_to_fit();
                            slot.s_hi.clear();
                            slot.s_hi.shrink_to_fit();
                            slot.target_arr.clear();
                            slot.target_arr.shrink_to_fit();
                            slot.data_w.clear();
                            slot.data_w.shrink_to_fit();
                            slot.accum.reset();
                            if (use_z_bands) {
                                for (std::size_t bi = 0; bi < slabs.size(); ++bi) {
                                    z_bands_lv.push_back(Json(Json::Object{
                                        {"band_id", json_size(bi)},
                                        {"z_range", Json(Json::List{json_size(slabs[bi].b0), json_size(slabs[bi].b1)})},
                                        {"vertices", json_size(bi == 0 ? slot.extracted.mesh.vertices.size() : 0)},
                                        {"faces", json_size(bi == 0 ? slot.extracted.mesh.faces.size() : 0)},
                                        {"components", json_size(slot.align_report.components)},
                                        {"converged", Json(slot.align_report.converged)},
                                        {"flipped_faces", json_size(slot.align_report.flipped_faces)},
                                        {"stretch_p95", json_num(slot.align_report.stretch_p95)},
                                        {"seam_matches", json_size(0)},
                                        {"seam_outliers", json_size(0)},
                                        {"seam_chasm_skipped", json_size(0)},
                                        {"seam_rot_deg", json_num(0.0)},
                                        {"seam_err_um_med", json_num(0.0)},
                                        {"seam_err_um_p95", json_num(0.0)},
                                        {"seam_err_um_max", json_num(0.0)},
                                    }));
                                }
                            }
                        }
                        emit_batch_sheet(slot.global_idx, slot.level, slot.empty,
                                         slot.extracted, slot.grid, slot.lock_report, slot.align_report, z_bands_lv, slot.stride_used, &slot.material);
                        slot = BatchSlot{};
                    }
                }
            }

            // Re-verify every input pin ONCE for the entire batch.
            Json::Object input_hashes;
            for (const auto& [p, d] : pins) {
                require(artifact_hash(p) == d, "input changed during extract-sheet: " + p.string());
                input_hashes[p.string()] = Json(d);
            }
            Json::Object remote_json;
            auto record_vol = [&](const char* name, const VolumeSource& vs) {
                if (vs.empty()) return;
                vs.verify_pin();
                if (vs.is_remote()) {
                    remote_json[name] = vs.remote_receipt_json();
                } else {
                    input_hashes[vs.path().string()] = Json(vs.local_sha256());
                }
            };
            record_vol("field", field_vol);
            record_vol("mask", mask_vol);
            record_vol("ct", ct_vol);
            record_vol("surface_prob", prob_vol);

            Json::List levels_json;
            levels_json.reserve(batch_levels.size());
            for (double lv : batch_levels) levels_json.push_back(json_num(lv));

            Json::Object batch_receipt{
                {"schema", Json(std::string("sprezzatura-sheet-extract-v1"))},
                {"mode", Json(std::string("batch"))},
                {"status", Json(std::string("COMPLETE"))},
                {"flattening", Json(effective_flattening)},
                {"physical_acceptance", Json(false)},
                {"physical_review", Json(std::string("unassessed"))},
                {"config_sha256", Json(cfg_sha)},
                {"inputs", Json(std::move(input_hashes))},
                {"pitch_um", json_num(pitch_um)},
                {"batch_size", json_size(eff_batch_size)},
                {"write_npy", Json(write_npy)},
                {"tiff_compression_level", json_size(static_cast<std::size_t>(tiff_comp))},
                {"levels", Json(std::move(levels_json))},
                {"sheets_complete", json_size(sheets_complete)},
                {"sheets_empty", json_size(sheets_empty)},
                {"sheets", Json(std::move(sheets_json))},
            };
            if (phase_cal_opt.enabled) {
                if (phase_cal_opt.save_lattice) {
                    save_phase_lattice_bundle(
                        stage, phase_lattice, sheet_step, *sn_opt.turn,
                        phase_lattice.loaded_from_file ? phase_lattice.level_band : phase_eff_lband,
                        phase_lattice.loaded_from_file ? phase_lattice.z_range : std::make_pair(z_lo, z_hi));
                    if (phase_lattice.lattice_sha256.empty()) {
                        const char* dp_fn = (phase_lattice.lattice_type == "scroll")
                                                ? "phase_scroll_dp.npy"
                                                : "phase_lattice.npy";
                        phase_lattice.lattice_sha256 = file_hash(stage / dp_fn);
                    }
                }
                batch_receipt["phase_calibration"] = build_phase_cal_json(phase_lattice);
            }
            if (!remote_json.empty()) batch_receipt["remote_sources"] = Json(std::move(remote_json));
            if (cfg.has("frame")) batch_receipt["frame"] = cfg.at("frame");
            if (cfg.has("calibration")) batch_receipt["calibration"] = cfg.at("calibration");

            const Json batch_doc(std::move(batch_receipt));
            write_receipt_file(stage / "SHEET-EXTRACT.json", batch_doc);
            txn.publish(final_out);
            return batch_doc.dump();
        }

        if (coarse_stride == 1) {
            Geometry b_geo = field_geo;
            b_geo.origin[2] += static_cast<double>(z_lo) * field_geo.spacing[2];
            const Shape lo{z_lo, 0, 0};
            const Shape hi{z_hi, ny_tot, nx_tot};
            if (field_cache) field_cache->ensure_crop(lo, hi);
            if (mask_cache) mask_cache->ensure_crop(lo, hi);
            if (calibrate && ct_cache) {
                const auto [clo, chi] = vol_bounds_for_field_band(ct_cache, ct_geo, z_lo, z_hi);
                ct_cache->ensure_crop(clo, chi);
            }
            Array field = (z_lo == 0 && z_hi == full_field_shape[0])
                              ? load_array(field_path)
                              : load_crop(field_path, lo, hi);
            const Array mask = mask_path.empty()
                                   ? Array{}
                                   : ((z_lo == 0 && z_hi == full_field_shape[0])
                                          ? load_array(mask_path)
                                          : load_crop(mask_path, lo, hi));
            validate_field_array(field, mask, b_geo);
            if (phase_cal_opt.enabled) {
                const double tl = turn_level(level, *sn_opt.turn);
                calibrate_resident_phase(field, mask, b_geo, std::make_pair(tl, tl));
            }

            extracted = extract_band(field, mask, b_geo);
            if (ct_cache) ensure_surface_chunks(ct_cache, ct_geo, extracted.mesh);
            if (prob_cache) ensure_surface_chunks(prob_cache, prob_geo, extracted.mesh);
            lock_report = lock_mesh_impl(
                extracted.mesh, extracted.normals, field, b_geo, sheet_step, evidence, sl_opt, sn_opt.turn, lock_level,
                recto ? &*recto : nullptr);
            align_report = flatten_turn(extracted.mesh, extracted.normals);
            if (align_report.components > 1 || extracted.normals.size() != extracted.mesh.vertices.size()) {
                extracted.normals = compute_smooth_normals(extracted.mesh, 2, &field, &b_geo);
            }
            grid = rasterize_smooth_grid(extracted.mesh, extracted.normals, pitch_um, kStitchedMaxPixels, rast_cuda_ptr);
            if (paired) paired_xyz = grid.xyz;
            refine_grid_to_sheet(grid, field, b_geo, sheet_step, evidence, sl_opt, lock_report, sn_opt.turn, lock_level, pitch_um);
        } else {
            // 1. Stream field slabs and build coarse 3D field array (using chunk min/max index when available).
            std::size_t cZ = (nz_tot + coarse_stride - 1) / coarse_stride;
            std::size_t cY = (ny_tot + coarse_stride - 1) / coarse_stride;
            std::size_t cX = (nx_tot + coarse_stride - 1) / coarse_stride;
            Array cfield = build_coarse_field_indexed(level, level);

            auto build_coarse_geo = [&](std::size_t s) {
                Geometry cg = field_geo;
                cg.origin[2] += static_cast<double>(z_lo) * field_geo.spacing[2];
                for (int d = 0; d < 3; ++d) cg.spacing[d] *= static_cast<double>(s);
                return cg;
            };
            auto make_coarse_sn = [&](std::size_t s) {
                SurfaceNetsOptions csn = sn_opt;
                csn.require_mask = false;
                csn.jump_guard_turns = 0.0;  // enforced at full 1x resolution below
                csn.guide_smooth_sigma = sn_opt.guide_smooth_sigma > 0.0
                                             ? (sn_opt.guide_smooth_sigma / static_cast<double>(s))
                                             : 0.0;
                csn.min_component_faces = sn_opt.min_component_faces > 0
                                              ? std::max<std::size_t>(1, sn_opt.min_component_faces / (s * s))
                                              : 0;
                return csn;
            };

            Geometry cgeo = build_coarse_geo(coarse_stride);
            if (phase_cal_opt.enabled) {
                const double tl = turn_level(level, *sn_opt.turn);
                calibrate_streaming_phase(&cfield, &cgeo, std::make_pair(tl, tl));
                apply_phase_calibration(cfield, cgeo, phase_lattice, 1.0);
            }
            std::optional<ScrollSpatialIndex> cached_scroll_idx_s;
            if (phase_cal_opt.enabled && phase_lattice.lattice_type == "scroll" &&
                (phase_lattice.loaded_from_file || phase_lattice.probes_accepted > 0) &&
                !phase_lattice.scroll.node_dp.empty()) {
                cached_scroll_idx_s.emplace();
                cached_scroll_idx_s->build(
                    phase_lattice.scroll,
                    std::max(phase_lattice.scroll.tangent_step_um, phase_lattice.scroll.max_pitch_um));
            }
            ExtractedSurface c_ext = extract_surface_nets(cfield, {}, cgeo, level, make_coarse_sn(coarse_stride));
            // Keep coarse 3D manifold inside the direct-Cholesky / GPU-VRAM sweet spot even on wide outer turns.
            if (!requested_stride && c_ext.mesh.vertices.size() > 260'000 && cZ >= 12 && cY >= 32 && cX >= 32) {
                const std::size_t dec = (c_ext.mesh.vertices.size() > 1'040'000 && cZ >= 18 && cY >= 48 && cX >= 48) ? 3 : 2;
                const std::size_t nZ = (cZ + dec - 1) / dec;
                const std::size_t nY = (cY + dec - 1) / dec;
                const std::size_t nX = (cX + dec - 1) / dec;
                Array cfield2{{nZ, nY, nX}, std::vector<double>(nZ * nY * nX, 0.0), "<f8"};
                for (std::size_t z = 0; z < nZ; ++z)
                    for (std::size_t y = 0; y < nY; ++y)
                        for (std::size_t x = 0; x < nX; ++x)
                            cfield2.data[(z * nY + y) * nX + x] =
                                cfield.data[((z * dec) * cY + (y * dec)) * cX + (x * dec)];
                cfield = std::move(cfield2);
                cZ = nZ; cY = nY; cX = nX;
                coarse_stride *= dec;
                cgeo = build_coarse_geo(coarse_stride);
                c_ext = extract_surface_nets(cfield, {}, cgeo, level, make_coarse_sn(coarse_stride));
            }

            actual_stride = coarse_stride;
            // Optional anatomical fibre check on coarse mesh when fibres are supplied.
            double side_offset_extra = 0.0;
            if (sl_opt.enabled && !evidence.fibres.empty()) {
                SheetLockOptions sl_fib = sl_opt;
                sl_fib.ct_weight = 0.0;
                sl_fib.prob_weight = 0.0;
                Mesh tmp_m = c_ext.mesh;
                std::vector<Vec> tmp_n = c_ext.normals;
                const SheetLockReport fib_rep = lock_mesh_to_sheet(
                    tmp_m, tmp_n, cfield, cgeo, 1.0, evidence, sl_fib, sn_opt.turn, lock_level);
                lock_report.hv_paired_vertices = fib_rep.hv_paired_vertices;
                lock_report.hv_normal_offset_um_median = fib_rep.hv_normal_offset_um_median;
                lock_report.side_orientation_status = fib_rep.side_orientation_status;
                lock_report.normal_inward_fraction = fib_rep.normal_inward_fraction;
                lock_report.surface_side = fib_rep.surface_side;
                if (sl_opt.surface_side == "recto" && fib_rep.hv_paired_vertices > 0) {
                    side_offset_extra = 0.5 * fib_rep.hv_normal_offset_um_median;
                } else if (sl_opt.surface_side == "verso" && fib_rep.hv_paired_vertices > 0) {
                    side_offset_extra = -0.5 * fib_rep.hv_normal_offset_um_median;
                }
            } else {
                lock_report.surface_side = sl_opt.surface_side;
            }
            const double total_side_offset = sl_opt.side_offset_um + side_offset_extra;

            // 2. Flatten the single global 3D manifold intrinsically (unfolding all S-folds/hairpins).
            align_report = flatten_turn(c_ext.mesh, c_ext.normals);
            if (align_report.components > 1 || c_ext.normals.size() != c_ext.mesh.vertices.size()) {
                c_ext.normals = compute_smooth_normals(c_ext.mesh, 2, &cfield, &cgeo);
            }
            extracted = std::move(c_ext);
            grid = rasterize_smooth_grid(extracted.mesh, extracted.normals, pitch_um, kStitchedMaxPixels, rast_cuda_ptr);

            // 3. Stream full-resolution 1x Z-slabs: exact Newton isosurface projection + full-res
            //    require_mask / jump_guard_turns / finiteness enforcement + banded sheet-lock scan.
            const std::size_t gh = grid.mask.shape[0];
            const std::size_t gw = grid.mask.shape[1];
            const std::size_t g_pixels = gh * gw;
            const double target_base = turn_level(level, *sn_opt.turn);
            const double coarse_sp_max = std::max({cgeo.spacing[0], cgeo.spacing[1], cgeo.spacing[2]});
            const double max_iso_shift = std::max(1.5 * coarse_sp_max, 80.0);
            const double h_fd = 0.25 * std::min({field_geo.spacing[0], field_geo.spacing[1], field_geo.spacing[2]});
            const double max_lock_um = sl_opt.pixel_max_shift_um;
            const std::size_t z_pad =
                static_cast<std::size_t>(std::ceil(
                    (max_iso_shift + std::max(max_lock_um, 60.0)) / std::max(field_geo.spacing[2], 1e-6))) + 2;

            const bool has_vol_ev = (evidence.ct || !evidence.ct_path.empty() || evidence.ct_cache ||
                                     evidence.surface_prob || !evidence.surface_prob_path.empty() || evidence.surface_prob_cache);
            const bool do_px_lock = sl_opt.enabled && sl_opt.pixel_lock && (has_vol_ev || std::abs(total_side_offset) > 1e-9);
            std::vector<double> s_lo, s_hi, target_arr, data_w;
            if (do_px_lock) {
                s_lo.assign(g_pixels, 0.0);
                s_hi.assign(g_pixels, 0.0);
                target_arr.assign(g_pixels, 0.0);
                data_w.assign(g_pixels, 0.0);
            }
            // Share decoded chunk LRU across consecutive Z-slabs only when pixel lock is enabled,
            // and release cached bricks before finalize_banded_grid_lock allocates lock buffers.
            std::optional<BrickSampler> ct_slab, prob_slab;
            if (do_px_lock) {
                ct_slab.emplace(evidence.ct, evidence.ct_path, evidence.ct_geometry, evidence.ct_cache);
                prob_slab.emplace(evidence.surface_prob, evidence.surface_prob_path,
                                  evidence.surface_prob_geometry, evidence.surface_prob_cache);
            }
            SlabLockAccum slab_accum;

            // Pre-partition covered pixels into disjoint Z-slabs once before in-place Newton updates
            // so slab-boundary pixels can never be processed twice, and compute tight padded XY bounds
            // per active slab so Stage 2a only loads chunks intersecting the active sheet.
            auto slab_pids_all = partition_grid_into_z_slabs(grid, field_geo, z_lo, slab_h, slabs.size());
            std::vector<std::size_t> active_slabs_single;
            active_slabs_single.reserve(slabs.size());
            for (std::size_t bi = 0; bi < slabs.size(); ++bi) {
                if (!slab_pids_all[bi].empty()) active_slabs_single.push_back(bi);
            }
            const double min_sp_xy_s = std::max(std::min(field_geo.spacing[0], field_geo.spacing[1]), 1e-6);
            const std::size_t xy_pad_s =
                static_cast<std::size_t>(std::ceil(
                    (max_iso_shift + std::max(max_lock_um, 60.0)) / min_sp_xy_s)) + 4;
            struct SingleSlabBox {
                Shape lo{0, 0, 0};
                Shape hi{0, 0, 0};
            };
            std::vector<SingleSlabBox> single_boxes(active_slabs_single.size());
            for (std::size_t ai = 0; ai < active_slabs_single.size(); ++ai) {
                const std::size_t bi = active_slabs_single[ai];
                const auto [b0, b1] = slabs[bi];
                const std::size_t pad0 = (b0 >= z_lo + z_pad) ? (b0 - z_pad) : z_lo;
                const std::size_t pad1 = std::min(z_hi, b1 + z_pad);
                std::size_t y_min = ny_tot, y_max = 0;
                std::size_t x_min = nx_tot, x_max = 0;
                for (std::size_t pid : slab_pids_all[bi]) {
                    const double gx_v = (grid.xyz.data[pid * 3 + 0] - field_geo.origin[0]) / field_geo.spacing[0];
                    const double gy_v = (grid.xyz.data[pid * 3 + 1] - field_geo.origin[1]) / field_geo.spacing[1];
                    if (!std::isfinite(gx_v) || !std::isfinite(gy_v)) continue;
                    const std::size_t ix = static_cast<std::size_t>(
                        std::clamp(std::floor(gx_v), 0.0, static_cast<double>(nx_tot - 1)));
                    const std::size_t iy = static_cast<std::size_t>(
                        std::clamp(std::floor(gy_v), 0.0, static_cast<double>(ny_tot - 1)));
                    x_min = std::min(x_min, ix);
                    x_max = std::max(x_max, ix);
                    y_min = std::min(y_min, iy);
                    y_max = std::max(y_max, iy);
                }
                if (y_min <= y_max && x_min <= x_max) {
                    const std::size_t ylo = (y_min > xy_pad_s) ? (y_min - xy_pad_s) : 0;
                    const std::size_t yhi = std::min(ny_tot, y_max + 1 + xy_pad_s);
                    const std::size_t xlo = (x_min > xy_pad_s) ? (x_min - xy_pad_s) : 0;
                    const std::size_t xhi = std::min(nx_tot, x_max + 1 + xy_pad_s);
                    single_boxes[ai] = {{pad0, ylo, xlo}, {pad1, yhi, xhi}};
                } else {
                    single_boxes[ai] = {{pad0, 0, 0}, {pad1, ny_tot, nx_tot}};
                }
            }

            for (std::size_t ai = 0; ai < active_slabs_single.size(); ++ai) {
                const std::size_t bi = active_slabs_single[ai];
                const Shape plo = single_boxes[ai].lo;
                const Shape phi = single_boxes[ai].hi;
                Geometry b_geo = field_geo;
                b_geo.origin[0] += static_cast<double>(plo[2]) * field_geo.spacing[0];
                b_geo.origin[1] += static_cast<double>(plo[1]) * field_geo.spacing[1];
                b_geo.origin[2] += static_cast<double>(plo[0]) * field_geo.spacing[2];
                if (ai > 0) {
                    if (field_cache) field_cache->wait_prefetch();
                    if (mask_cache) mask_cache->wait_prefetch();
                }
                if (field_cache) field_cache->ensure_crop(plo, phi);
                if (mask_cache) mask_cache->ensure_crop(plo, phi);
                Array b_field = load_crop(field_path, plo, phi);
                const Array b_mask = mask_path.empty() ? Array{} : load_crop(mask_path, plo, phi);
                if (ai + 1 < active_slabs_single.size()) {
                    const Shape nlo = single_boxes[ai + 1].lo;
                    const Shape nhi = single_boxes[ai + 1].hi;
                    if (field_cache) field_cache->prefetch_crop(nlo, nhi);
                    if (mask_cache) mask_cache->prefetch_crop(nlo, nhi);
                }
                validate_field_array(b_field, b_mask, b_geo);
                if (phase_cal_opt.enabled) {
                    // Assumes true_pitch >= max(sl_opt.min_pitch_um, 20.0); ScrollSpatialIndex
                    // evaluates convex blends of node_dp bounded by correction_turns_max_abs.
                    const double shift_turns = std::ceil(
                        (max_iso_shift + std::max(max_lock_um, 60.0)) /
                        std::max(sl_opt.min_pitch_um, 20.0));
                    const double lock_turns = std::isfinite(sl_opt.max_shift_sheets)
                        ? std::max(sl_opt.max_shift_sheets, 0.35)
                        : 0.0;
                    const double margin = 3.0 + phase_lattice.correction_turns_max_abs +
                                          std::max(shift_turns, lock_turns);
                    apply_phase_calibration_impl(
                        b_field, b_geo, phase_lattice, sheet_step,
                        cached_scroll_idx_s ? &(*cached_scroll_idx_s) : nullptr,
                        std::make_pair(target_base - margin, target_base + margin));
                }

                const auto& slab_pids = slab_pids_all[bi];

                // 3a. Full-res 1x branch-cut-free Newton snap + finiteness / require_mask / jump_guard_turns check.
                project_slab_pixels_to_isosurface(
                    grid, slab_pids, b_field, b_mask, b_geo,
                    sheet_step, target_base, sn_opt, h_fd, max_iso_shift);

                // 3b. Sparse CT/prob prefetch + Phase-1 Stage-2 sheet-lock profile scan for this Z-slab.
                if (do_px_lock) {
                    auto prefetch_one = [&](ZarrCache* vc, const Geometry& vgeo) {
                        if (!vc) return;
                        std::vector<Shape> coords;
                        std::unordered_set<std::uint64_t> seen;
                        collect_slab_prefetch_coords(grid, slab_pids, vc, vgeo, max_lock_um, coords, seen);
                        std::sort(coords.begin(), coords.end());
                        vc->ensure_chunks(coords);
                    };
                    prefetch_one(ct_cache, ct_geo);
                    prefetch_one(prob_cache, prob_geo);

                    scan_slab_ct_profiles(
                        grid, slab_pids, b_field, b_geo, sheet_step, target_base,
                        sn_opt, sl_opt, max_lock_um, total_side_offset,
                        *ct_slab, *prob_slab, s_lo, s_hi, target_arr, data_w, slab_accum);
                }
            }
            if (use_z_bands) {
                for (std::size_t bi = 0; bi < slabs.size(); ++bi) {
                    const auto [b0, b1] = slabs[bi];
                    z_bands_json.push_back(Json(Json::Object{
                        {"band_id", json_size(bi)},
                        {"z_range", Json(Json::List{json_size(b0), json_size(b1)})},
                        {"vertices", json_size(bi == 0 ? extracted.mesh.vertices.size() : 0)},
                        {"faces", json_size(bi == 0 ? extracted.mesh.faces.size() : 0)},
                        {"components", json_size(align_report.components)},
                        {"converged", Json(align_report.converged)},
                        {"flipped_faces", json_size(align_report.flipped_faces)},
                        {"stretch_p95", json_num(align_report.stretch_p95)},
                        {"seam_matches", json_size(0)},
                        {"seam_outliers", json_size(0)},
                        {"seam_chasm_skipped", json_size(0)},
                        {"seam_rot_deg", json_num(0.0)},
                        {"seam_err_um_med", json_num(0.0)},
                        {"seam_err_um_p95", json_num(0.0)},
                        {"seam_err_um_max", json_num(0.0)},
                    }));
                }
            }
            field_vol.wait_prefetch();
            mask_vol.wait_prefetch();
            ct_slab.reset();
            prob_slab.reset();

            if (paired) paired_xyz = grid.xyz;
            if (do_px_lock) {
                lock_report.ct_profiles_attempted = slab_accum.attempted.load();
                lock_report.ct_profiles_measured = slab_accum.measured.load();
                lock_report.vertices_clamped = slab_accum.clamped.load();
                const std::size_t n_lk = slab_accum.locked.load();
                lock_report.ct_lock_active = (lock_report.ct_profiles_measured > 0);
                lock_report.ct_gain_mean = (n_lk > 0) ? (slab_accum.gain_sum / static_cast<double>(n_lk)) : 0.0;
                lock_report.max_abs_delta_sheets = slab_accum.max_delta_sheets;
                finalize_banded_grid_lock(grid, s_lo, s_hi, target_arr, data_w, sl_opt, pitch_um, lock_report);
            }
        }
    } else if (use_spiral_turn) {
        // Cylindrical projection modes ("spiral" or "isospiral"):
        // Every Z-band extracts & sheet-locks cleanly, projects into the shared global
        // cylindrical (row, col) grid, runs Stage-2 pixel_lock while the band field is in RAM,
        // and cosine-blends across Z-band overlaps.
        struct BandBounds { std::size_t z0, z1; };
        std::vector<BandBounds> bands;
        if (!use_z_bands) {
            bands.push_back({z_lo, z_hi});
        } else {
            const std::size_t stride = z_band_planes - z_overlap_planes;
            for (std::size_t b0 = z_lo; b0 < z_hi;) {
                const std::size_t b1 = std::min(z_hi, b0 + z_band_planes);
                if (!bands.empty() && b1 == z_hi && b1 - b0 < z_overlap_planes + 2) {
                    const std::size_t nb0 = (z_hi > z_overlap_planes + 2) ? (z_hi - (z_overlap_planes + 2)) : z_lo;
                    if (nb0 >= bands.back().z0 + 2) bands.push_back({nb0, b1});
                    else bands.back().z1 = b1;
                    break;
                }
                bands.push_back({b0, b1});
                if (b1 == z_hi) break;
                b0 += stride;
            }
        }
        require(!bands.empty(), "empty Z-band partition");

        const double z_glob_lo = field_geo.origin[2] + static_cast<double>(z_lo) * field_geo.spacing[2];
        const double z_glob_hi = field_geo.origin[2] + static_cast<double>(z_hi - 1) * field_geo.spacing[2];
        const double h_glob_f = std::floor((z_glob_hi - z_glob_lo) / pitch_um) + 1.0;
        const std::size_t kStitchedMaxPixels =
            detail::surface_address_constrained() ? 268'435'456ULL : 1'073'741'824ULL;
        require(std::isfinite(h_glob_f) && h_glob_f >= 1.0 && h_glob_f <= static_cast<double>(kStitchedMaxPixels),
                "global angular turn grid height exceeds limit");
        const std::size_t h_glob = std::max<std::size_t>(2, static_cast<std::size_t>(h_glob_f));
        const double z_glob_last = z_glob_lo + static_cast<double>(h_glob - 1) * pitch_um;

        std::vector<Vec> spiral_axis = sn_opt.turn->umbilicus;
        if (spiral_axis.front()[2] > z_glob_lo - pitch_um) {
            Vec p = spiral_axis.front();
            p[2] = std::min(z_glob_lo - 2.0 * pitch_um, p[2] - 1.0);
            spiral_axis.insert(spiral_axis.begin(), p);
        }
        if (spiral_axis.back()[2] < z_glob_last + pitch_um) {
            Vec p = spiral_axis.back();
            p[2] = std::max(z_glob_last + 2.0 * pitch_um, p[2] + 1.0);
            spiral_axis.push_back(p);
        }

        std::size_t w_ang = 0;
        double min_rad_eff = 0.0;
        double max_rad_eff = 0.0;
        double r_hi_glob = 0.0;
        double r_lo_glob = std::numeric_limits<double>::infinity();
        Grid ang_grid;
        std::size_t prev_r1 = 0;
        struct SpiralBandStats {
            std::size_t band_id = 0, b0 = 0, b1 = 0, verts = 0, faces = 0;
            std::size_t seam_matches = 0, seam_chasm_skipped = 0;
            double s_med = 0.0, s_p95 = 0.0, s_max = 0.0;
        };
        std::vector<SpiralBandStats> spiral_band_stats;
        std::vector<double> all_shifts_med, all_shifts_p95, all_px_p95;
        const double nan_v = std::numeric_limits<double>::quiet_NaN();
        const double max_fsp = std::max({field_geo.spacing[0], field_geo.spacing[1], field_geo.spacing[2]});
        double jump_lim = std::max(5.0 * pitch_um, 2.5 * max_fsp);

        if (phase_cal_opt.enabled) {
            const double tl = turn_level(level, *sn_opt.turn);
            calibrate_streaming_phase(nullptr, nullptr, std::make_pair(tl, tl));
        }
        for (std::size_t bi = 0; bi < bands.size(); ++bi) {
            const auto [b0, b1] = bands[bi];
            Geometry b_geo = field_geo;
            b_geo.origin[2] += static_cast<double>(b0) * field_geo.spacing[2];
            const Shape lo{b0, 0, 0};
            const Shape hi{b1, full_field_shape[1], full_field_shape[2]};
            if (bi > 0) {
                if (field_cache) field_cache->wait_prefetch();
                if (mask_cache) mask_cache->wait_prefetch();
            }
            if (field_cache) field_cache->ensure_crop(lo, hi);
            if (mask_cache) mask_cache->ensure_crop(lo, hi);
            if (calibrate && ct_cache) {
                const auto [clo, chi] = vol_bounds_for_field_band(ct_cache, ct_geo, b0, b1);
                ct_cache->ensure_crop(clo, chi);
            }
            Array b_field = (b0 == 0 && b1 == full_field_shape[0])
                                ? load_array(field_path)
                                : load_crop(field_path, lo, hi);
            const Array b_mask = mask_path.empty()
                                     ? Array{}
                                     : ((b0 == 0 && b1 == full_field_shape[0])
                                            ? load_array(mask_path)
                                            : load_crop(mask_path, lo, hi));
            if (bi + 1 < bands.size()) {
                const auto [nb0, nb1] = bands[bi + 1];
                const Shape nlo{nb0, 0, 0};
                const Shape nhi{nb1, full_field_shape[1], full_field_shape[2]};
                if (field_cache) field_cache->prefetch_crop(nlo, nhi);
                if (mask_cache) mask_cache->prefetch_crop(nlo, nhi);
            }
            validate_field_array(b_field, b_mask, b_geo);
            if (phase_cal_opt.enabled) apply_phase_calibration(b_field, b_geo, phase_lattice, sheet_step);

            ExtractedSurface b_ext = extract_band(b_field, b_mask, b_geo);
            if (ct_cache) ensure_surface_chunks(ct_cache, ct_geo, b_ext.mesh);
            if (prob_cache) ensure_surface_chunks(prob_cache, prob_geo, b_ext.mesh);
            SheetLockReport b_lock = lock_mesh_to_sheet(
                b_ext.mesh, b_ext.normals, b_field, b_geo, sheet_step, evidence, sl_opt, sn_opt.turn, lock_level);

            const double b_z0 = field_geo.origin[2] + static_cast<double>(b0) * field_geo.spacing[2];
            const double b_z1 = field_geo.origin[2] + static_cast<double>(b1 - 1) * field_geo.spacing[2];
            std::size_t r0_b = static_cast<std::size_t>(std::max<std::ptrdiff_t>(
                0, static_cast<std::ptrdiff_t>(std::floor((b_z0 - z_glob_lo) / pitch_um))));
            std::size_t r1_b = std::min<std::size_t>(
                h_glob, static_cast<std::size_t>(std::ceil((b_z1 - z_glob_lo) / pitch_um)) + 1);
            if (r1_b < r0_b + 2) {
                if (r0_b + 2 <= h_glob) r1_b = r0_b + 2;
                else r0_b = h_glob - 2;
            }
            const std::size_t bh = r1_b - r0_b;
            require(bh <= 65536, "spiral/isospiral Z-band rows exceed 65536; set z_band_planes to a smaller band");

            std::vector<double> radii;
            radii.reserve(b_ext.mesh.vertices.size());
            double r_lo = std::numeric_limits<double>::infinity();
            double r_hi = 0.0;
            for (const auto& p : b_ext.mesh.vertices) {
                const Vec ax = umbilicus_at(spiral_axis, p[2]);
                const double r = std::hypot(p[0] - ax[0], p[1] - ax[1]);
                if (std::isfinite(r) && r > 1e-6) {
                    radii.push_back(r);
                    r_lo = std::min(r_lo, r);
                    r_hi = std::max(r_hi, r);
                }
            }
            require(!radii.empty(), "extracted turn mesh has no positive-radius vertices");
            const double r_med_band = percentile(radii, 0.5);
            r_lo_glob = std::min(r_lo_glob, r_lo);
            r_hi_glob = std::max(r_hi_glob, r_hi);

            if (bi == 0) {
                const double r_p95 = percentile(radii, 0.95);
                min_rad_eff = std::max(0.0, 0.2 * r_lo);
                max_rad_eff = std::max(r_hi * 2.0, min_rad_eff + 1000.0);
                std::size_t max_band_rows = bh;
                for (const auto& bd : bands) {
                    const double d_z = static_cast<double>(bd.z1 - bd.z0) * field_geo.spacing[2];
                    max_band_rows = std::max(max_band_rows, static_cast<std::size_t>(std::ceil(d_z / pitch_um)) + 4);
                }
                const std::size_t budget_cols = 16'777'216 / std::max<std::size_t>(2, max_band_rows);
                require(budget_cols >= 32,
                        "spiral/isospiral band height leaves too few angular columns; set z_band_planes smaller");
                const double target_cols_f = std::ceil((2.0 * kPi * r_p95) / pitch_um);
                const std::size_t max_cols = std::min<std::size_t>(16384, budget_cols);
                const std::size_t target_cols =
                    (std::isfinite(target_cols_f) && target_cols_f < static_cast<double>(max_cols))
                        ? static_cast<std::size_t>(std::max(0.0, target_cols_f))
                        : max_cols;
                w_ang = std::clamp<std::size_t>(target_cols, 32, max_cols);
                require(w_ang >= 3 && w_ang <= kStitchedMaxPixels / h_glob,
                        "global angular turn grid exceeds pixel limit");
                ang_grid.xyz = {{h_glob, w_ang, 3}, std::vector<double>(h_glob * w_ang * 3, nan_v), "<f8"};
                ang_grid.normals = {{h_glob, w_ang, 3}, std::vector<double>(h_glob * w_ang * 3, nan_v), "<f8"};
                ang_grid.mask = {{h_glob, w_ang}, std::vector<double>(h_glob * w_ang, 0.0), "|b1"};
            } else {
                min_rad_eff = std::min(min_rad_eff, 0.2 * r_lo);
                max_rad_eff = std::max(max_rad_eff, r_hi * 2.0);
            }
            const double max_col_step = (2.0 * kPi * r_hi_glob) / static_cast<double>(w_ang);
            jump_lim = std::max({5.0 * pitch_um, 5.0 * max_col_step, 2.5 * max_fsp});

            SpiralOptions b_so;
            b_so.umbilicus = spiral_axis;
            b_so.rows = bh;
            b_so.columns = w_ang;
            b_so.z_start = z_glob_lo + static_cast<double>(r0_b) * pitch_um;
            b_so.z_step = pitch_um;
            b_so.seam_radians = 0.0;
            b_so.min_radius = min_rad_eff;
            b_so.max_radius = max_rad_eff;
            b_so.min_area_mm2 = 0.0;
            // Bound Gaussian smoothing by BOTH Z-step and column-step (using min_rad_eff lower bound)
            // and spiral.cpp's sigma <= 1.25e6 limit so spiral_grid never overflows its work budget.
            const double r_safe = std::max(min_rad_eff, 1e-6);
            const double min_col_step = (2.0 * kPi * std::min({r_safe, r_lo, r_med_band})) / static_cast<double>(w_ang);
            const double lim_step = std::min(pitch_um, min_col_step);
            const double max_m = 3.5e9 / static_cast<double>(std::max<std::size_t>(1, bh * w_ang));
            const double max_sig_cells = std::min(0.2 * max_m, 1.0e6);
            const double max_sig_um = std::max(0.0, max_sig_cells * lim_step);
            b_so.smoothing_um = std::min(200.0, max_sig_um);

            Grid b_sp = spiral_grid(b_ext.mesh, b_so);
            refine_grid_to_sheet(b_sp, b_field, b_geo, sheet_step, evidence, sl_opt, b_lock,
                                 sn_opt.turn, lock_level, pitch_um);

            std::size_t seam_matches = 0;
            std::size_t seam_chasm_skipped = 0;
            std::vector<double> seam_errs;
            const std::size_t ov_r0 = r0_b;
            const std::size_t ov_r1 = (bi > 0) ? std::min(r1_b, prev_r1) : r0_b;
            const double ov_span = static_cast<double>(ov_r1 > ov_r0 ? (ov_r1 - ov_r0) : 1);
            for (std::size_t lr = 0; lr < bh; ++lr) {
                const std::size_t gr = r0_b + lr;
                const bool in_ov = (bi > 0 && gr >= ov_r0 && gr < ov_r1);
                const double t = in_ov ? std::clamp((static_cast<double>(gr - ov_r0) + 0.5) / ov_span, 0.0, 1.0) : 1.0;
                const double alpha = 0.5 * (1.0 - std::cos(kPi * t));
                for (std::size_t c = 0; c < w_ang; ++c) {
                    const std::size_t src = lr * w_ang + c;
                    if (!(b_sp.mask.data[src] > 0.0)) continue;
                    const std::size_t dst = gr * w_ang + c;
                    const Vec b_xyz{b_sp.xyz.data[3 * src + 0], b_sp.xyz.data[3 * src + 1], b_sp.xyz.data[3 * src + 2]};
                    const Vec b_nrm{b_sp.normals.data[3 * src + 0], b_sp.normals.data[3 * src + 1], b_sp.normals.data[3 * src + 2]};
                    if (!(ang_grid.mask.data[dst] > 0.0)) {
                        for (int d = 0; d < 3; ++d) {
                            ang_grid.xyz.data[3 * dst + d] = b_xyz[d];
                            ang_grid.normals.data[3 * dst + d] = b_nrm[d];
                        }
                        ang_grid.mask.data[dst] = 1.0;
                    } else if (in_ov) {
                        const Vec o_xyz{ang_grid.xyz.data[3 * dst + 0], ang_grid.xyz.data[3 * dst + 1], ang_grid.xyz.data[3 * dst + 2]};
                        const Vec o_nrm{ang_grid.normals.data[3 * dst + 0], ang_grid.normals.data[3 * dst + 1], ang_grid.normals.data[3 * dst + 2]};
                        const double sep = norm(sub(b_xyz, o_xyz));
                        ++seam_matches;
                        if (std::isfinite(sep)) seam_errs.push_back(sep);
                        if (!(sep <= jump_lim) || !(dot(o_nrm, b_nrm) >= 0.0)) {
                            ++seam_chasm_skipped;
                            const bool b_fin = std::isfinite(b_xyz[0]) && std::isfinite(b_xyz[1]) && std::isfinite(b_xyz[2]) &&
                                               std::isfinite(b_nrm[0]) && std::isfinite(b_nrm[1]) && std::isfinite(b_nrm[2]);
                            if (t >= 0.5 && b_fin) {
                                for (int d = 0; d < 3; ++d) {
                                    ang_grid.xyz.data[3 * dst + d] = b_xyz[d];
                                    ang_grid.normals.data[3 * dst + d] = b_nrm[d];
                                }
                            }
                            continue;
                        }
                        const Vec m_xyz = add(scale(o_xyz, 1.0 - alpha), scale(b_xyz, alpha));
                        const Vec m_nrm = normalize_or(add(scale(o_nrm, 1.0 - alpha), scale(b_nrm, alpha)), o_nrm);
                        for (int d = 0; d < 3; ++d) {
                            ang_grid.xyz.data[3 * dst + d] = m_xyz[d];
                            ang_grid.normals.data[3 * dst + d] = m_nrm[d];
                        }
                    }
                }
            }
            prev_r1 = std::max(prev_r1, r1_b);

            lock_report.vertices_total += b_lock.vertices_total;
            lock_report.vertices_ct_locked += b_lock.vertices_ct_locked;
            lock_report.vertices_fibre_locked += b_lock.vertices_fibre_locked;
            lock_report.vertices_clamped += b_lock.vertices_clamped;
            lock_report.shift_um_max = std::max(lock_report.shift_um_max, b_lock.shift_um_max);
            lock_report.max_abs_delta_sheets = std::max(lock_report.max_abs_delta_sheets, b_lock.max_abs_delta_sheets);
            lock_report.pixels_refined += b_lock.pixels_refined;
            all_shifts_med.push_back(b_lock.shift_um_median);
            all_shifts_p95.push_back(b_lock.shift_um_p95);
            all_px_p95.push_back(b_lock.pixel_shift_um_p95);
            lock_report.ct_profiles_attempted += b_lock.ct_profiles_attempted;
            lock_report.ct_profiles_measured += b_lock.ct_profiles_measured;
            lock_report.ct_lock_active = lock_report.ct_lock_active || b_lock.ct_lock_active;
            lock_report.surface_side = b_lock.surface_side;
            if (b_lock.hv_paired_vertices > 0) {
                const std::size_t prev_p = lock_report.hv_paired_vertices;
                lock_report.hv_paired_vertices += b_lock.hv_paired_vertices;
                lock_report.hv_normal_offset_um_median =
                    (lock_report.hv_normal_offset_um_median * static_cast<double>(prev_p) +
                     b_lock.hv_normal_offset_um_median * static_cast<double>(b_lock.hv_paired_vertices)) /
                    static_cast<double>(lock_report.hv_paired_vertices);
            }
            if (b_lock.side_orientation_status == "inverted" ||
                (lock_report.side_orientation_status == "unassessed" &&
                 b_lock.side_orientation_status != "unassessed")) {
                lock_report.side_orientation_status = b_lock.side_orientation_status;
            }
            if (b_lock.vertices_total > 0) {
                const std::size_t prev_v = lock_report.vertices_total - b_lock.vertices_total;
                lock_report.normal_inward_fraction =
                    (lock_report.normal_inward_fraction * static_cast<double>(prev_v) +
                     b_lock.normal_inward_fraction * static_cast<double>(b_lock.vertices_total)) /
                    static_cast<double>(lock_report.vertices_total);
            }
            if (b_lock.vertices_ct_locked > 0) {
                const std::size_t prev_ct = lock_report.vertices_ct_locked - b_lock.vertices_ct_locked;
                lock_report.ct_gain_mean =
                    (lock_report.ct_gain_mean * static_cast<double>(prev_ct) +
                     b_lock.ct_gain_mean * static_cast<double>(b_lock.vertices_ct_locked)) /
                    static_cast<double>(lock_report.vertices_ct_locked);
            }

            if (extracted.mesh.vertices.size() + b_ext.mesh.vertices.size() <= 16'000'000) {
                const std::size_t v_base = extracted.mesh.vertices.size();
                extracted.mesh.vertices.insert(extracted.mesh.vertices.end(),
                                               b_ext.mesh.vertices.begin(), b_ext.mesh.vertices.end());
                extracted.normals.insert(extracted.normals.end(),
                                         b_ext.normals.begin(), b_ext.normals.end());
                for (const auto& f : b_ext.mesh.faces) {
                    extracted.mesh.faces.push_back({v_base + f[0], v_base + f[1], v_base + f[2]});
                }
            } else {
                partial_mesh = true;
            }

            if (use_z_bands) {
                const double s_med = seam_errs.empty() ? 0.0 : percentile(seam_errs, 0.5);
                const double s_p95 = seam_errs.empty() ? 0.0 : percentile(seam_errs, 0.95);
                const double s_max = seam_errs.empty() ? 0.0 : *std::max_element(seam_errs.begin(), seam_errs.end());
                spiral_band_stats.push_back({bi, b0, b1, b_ext.mesh.vertices.size(), b_ext.mesh.faces.size(),
                                             seam_matches, seam_chasm_skipped, s_med, s_p95, s_max});
            }
        }
        field_vol.wait_prefetch();
        mask_vol.wait_prefetch();
        lock_report.shift_um_median = percentile(all_shifts_med, 0.5);
        lock_report.shift_um_p95 = percentile(all_shifts_p95, 0.95);
        lock_report.pixel_shift_um_p95 = percentile(all_px_p95, 0.95);

        if (effective_flattening == "spiral") {
            grid = std::move(ang_grid);
            align_report = compute_grid_distortion_report(grid, pitch_um, "spiral");
        } else {
            grid = resample_isospiral_grid(ang_grid, pitch_um, jump_lim, align_report);
        }
        for (const auto& st : spiral_band_stats) {
            z_bands_json.push_back(Json(Json::Object{
                {"band_id", json_size(st.band_id)},
                {"z_range", Json(Json::List{json_size(st.b0), json_size(st.b1)})},
                {"vertices", json_size(st.verts)},
                {"faces", json_size(st.faces)},
                {"components", json_size(align_report.components)},
                {"converged", Json(align_report.converged)},
                {"flipped_faces", json_size(align_report.flipped_faces)},
                {"stretch_p95", json_num(align_report.stretch_p95)},
                {"seam_matches", json_size(st.seam_matches)},
                {"seam_outliers", json_size(0)},
                {"seam_chasm_skipped", json_size(st.seam_chasm_skipped)},
                {"seam_rot_deg", json_num(0.0)},
                {"seam_err_um_med", json_num(st.s_med)},
                {"seam_err_um_p95", json_num(st.s_p95)},
                {"seam_err_um_max", json_num(st.s_max)},
            }));
        }
    } else if (!use_z_bands) {
        Geometry b_geo = field_geo;
        b_geo.origin[2] += static_cast<double>(z_lo) * field_geo.spacing[2];
        const Shape lo{z_lo, 0, 0};
        const Shape hi{z_hi, full_field_shape[1], full_field_shape[2]};
        if (field_cache) field_cache->ensure_crop(lo, hi);
        if (mask_cache) mask_cache->ensure_crop(lo, hi);
        if (calibrate && ct_cache) {
            const auto [clo, chi] = vol_bounds_for_field_band(ct_cache, ct_geo, z_lo, z_hi);
            ct_cache->ensure_crop(clo, chi);
        }
        Array field = (z_lo == 0 && z_hi == full_field_shape[0])
                          ? load_array(field_path)
                          : load_crop(field_path, lo, hi);
        const Array mask = mask_path.empty()
                               ? Array{}
                               : ((z_lo == 0 && z_hi == full_field_shape[0])
                                      ? load_array(mask_path)
                                      : load_crop(mask_path, lo, hi));
        validate_field_array(field, mask, b_geo);
        if (phase_cal_opt.enabled) {
            const double lv_end = sn_opt.multi_turn ? sn_opt.turn_end.value_or(level) : level;
            const auto lband = std::make_pair(turn_level(level, *sn_opt.turn),
                                              turn_level(lv_end, *sn_opt.turn));
            calibrate_resident_phase(field, mask, b_geo, lband);
        }

        extracted = extract_band(field, mask, b_geo);
        if (ct_cache) ensure_surface_chunks(ct_cache, ct_geo, extracted.mesh);
        if (prob_cache) ensure_surface_chunks(prob_cache, prob_geo, extracted.mesh);
        lock_report = lock_mesh_to_sheet(
            extracted.mesh, extracted.normals, field, b_geo, sheet_step, evidence, sl_opt, sn_opt.turn, lock_level);
        align_report = flatten_fibre_aligned(
            extracted.mesh, extracted.normals, fa_opt, evidence.fibres);
        if (joint) (void)detail::check_chart_bounds(extracted.mesh, false);
        if (align_report.components > 1 || extracted.normals.size() != extracted.mesh.vertices.size()) {
            extracted.normals = compute_smooth_normals(extracted.mesh, 2, &field, &b_geo);
        }
        grid = rasterize_smooth_grid(extracted.mesh, extracted.normals, pitch_um, 67'108'864, rast_cuda_ptr);
        refine_grid_to_sheet(grid, field, b_geo, sheet_step, evidence, sl_opt, lock_report, sn_opt.turn, lock_level, pitch_um);
    } else {
        struct BandBounds { std::size_t z0, z1; };
        std::vector<BandBounds> bands;
        const std::size_t stride = z_band_planes - z_overlap_planes;
        for (std::size_t b0 = z_lo; b0 < z_hi;) {
            const std::size_t b1 = std::min(z_hi, b0 + z_band_planes);
            if (!bands.empty() && b1 == z_hi && b1 - b0 < z_overlap_planes + 2) {
                const std::size_t nb0 = (z_hi > z_overlap_planes + 2) ? (z_hi - (z_overlap_planes + 2)) : z_lo;
                if (nb0 >= bands.back().z0 + 2) bands.push_back({nb0, b1});
                else bands.back().z1 = b1;
                break;
            }
            bands.push_back({b0, b1});
            if (b1 == z_hi) break;
            b0 += stride;
        }
        require(!bands.empty(), "empty Z-band partition");

        const std::size_t kStitchedMaxPixels =
            detail::surface_address_constrained() ? 268'435'456ULL : 1'073'741'824ULL;
        struct OvPt { Vec xyz; Vec nrm; double u; double v; Vec ddu; Vec ddv; bool has_tan; };
        double g_u0 = 0.0, g_v0 = 0.0;
        std::size_t prev_b1 = 0;
        std::vector<double> all_shifts_med, all_shifts_p95, all_px_p95;
        std::vector<double> all_st_med, all_st_p95, all_ortho, all_asp, all_ang;
        bool first_band = true;
        align_report.used_poisson_seed = true;
        align_report.converged = true;

        if (phase_cal_opt.enabled) {
            const double lv_end = sn_opt.multi_turn ? sn_opt.turn_end.value_or(level) : level;
            const auto lband = std::make_pair(turn_level(level, *sn_opt.turn),
                                              turn_level(lv_end, *sn_opt.turn));
            calibrate_streaming_phase(nullptr, nullptr, lband);
        }
        for (std::size_t bi = 0; bi < bands.size(); ++bi) {
            const auto [b0, b1] = bands[bi];
            Geometry b_geo = field_geo;
            b_geo.origin[2] += static_cast<double>(b0) * field_geo.spacing[2];
            const Shape lo{b0, 0, 0};
            const Shape hi{b1, full_field_shape[1], full_field_shape[2]};
            if (bi > 0) {
                if (field_cache) field_cache->wait_prefetch();
                if (mask_cache) mask_cache->wait_prefetch();
                if (calibrate && ct_cache) ct_cache->wait_prefetch();
            }
            if (field_cache) field_cache->ensure_crop(lo, hi);
            if (mask_cache) mask_cache->ensure_crop(lo, hi);
            if (calibrate && ct_cache) {
                const auto [clo, chi] = vol_bounds_for_field_band(ct_cache, ct_geo, b0, b1);
                ct_cache->ensure_crop(clo, chi);
            }
            Array b_field = load_crop(field_path, lo, hi);
            const Array b_mask = mask_path.empty() ? Array{} : load_crop(mask_path, lo, hi);
            // Overlap band k+1 field/mask download with band k compute; CT/prob are fetched sparsely
            // right after Surface Nets so empty scroll interior chunks are never downloaded.
            if (bi + 1 < bands.size()) {
                const auto [nb0, nb1] = bands[bi + 1];
                const Shape nlo{nb0, 0, 0};
                const Shape nhi{nb1, full_field_shape[1], full_field_shape[2]};
                if (field_cache) field_cache->prefetch_crop(nlo, nhi);
                if (mask_cache) mask_cache->prefetch_crop(nlo, nhi);
                if (calibrate && ct_cache) {
                    const auto [nclo, nchi] = vol_bounds_for_field_band(ct_cache, ct_geo, nb0, nb1);
                    ct_cache->prefetch_crop(nclo, nchi);
                }
            }
            validate_field_array(b_field, b_mask, b_geo);
            if (phase_cal_opt.enabled) apply_phase_calibration(b_field, b_geo, phase_lattice, sheet_step);

            const auto before=pitch_fit;
            ExtractedSurface b_ext = extract_band(b_field, b_mask, b_geo);
            if (ct_cache) ensure_surface_chunks(ct_cache, ct_geo, b_ext.mesh);
            if (prob_cache) ensure_surface_chunks(prob_cache, prob_geo, b_ext.mesh);
            SheetLockReport b_lock = lock_mesh_to_sheet(
                b_ext.mesh, b_ext.normals, b_field, b_geo, sheet_step, evidence, sl_opt, sn_opt.turn, lock_level);
            FibreAlignReport b_align = flatten_fibre_aligned(
                b_ext.mesh, b_ext.normals, fa_opt, evidence.fibres);
            if (joint) (void)detail::check_chart_bounds(b_ext.mesh, false);
            if (b_align.components > 1 || b_ext.normals.size() != b_ext.mesh.vertices.size()) {
                b_ext.normals = compute_smooth_normals(b_ext.mesh, 2, &b_field, &b_geo);
            }
            Grid b_grid = rasterize_smooth_grid(b_ext.mesh, b_ext.normals, pitch_um, 67'108'864, rast_cuda_ptr);
            refine_grid_to_sheet(b_grid, b_field, b_geo, sheet_step, evidence, sl_opt, b_lock, sn_opt.turn, lock_level, pitch_um);

            double b_min_u0 = std::numeric_limits<double>::infinity();
            double b_min_v0 = std::numeric_limits<double>::infinity();
            for (const auto& uv_loc : b_ext.mesh.uv) {
                b_min_u0 = std::min(b_min_u0, uv_loc[0]);
                b_min_v0 = std::min(b_min_v0, uv_loc[1]);
            }
            if (!std::isfinite(b_min_u0)) b_min_u0 = 0.0;
            if (!std::isfinite(b_min_v0)) b_min_v0 = 0.0;

            const std::size_t bh = b_grid.mask.shape[0];
            const std::size_t bw = b_grid.mask.shape[1];
            double ca = 1.0, sa = 0.0, tx = 0.0, ty = 0.0;
            std::size_t seam_matches = 0;
            std::size_t seam_outliers = 0;
            std::size_t seam_chasm_skipped = 0;
            double rot_deg = 0.0, seam_med = 0.0, seam_p95 = 0.0, seam_max = 0.0;
            double band_n_sgn = 1.0;
            bool has_warp = false;
            double u_warp_lo = 0.0, u_warp_hi = 0.0, step_u = 1.0;
            std::vector<double> warp_bx, warp_by, warp_u_img;
            auto eval_1d = [&](const std::vector<double>& vals, double u) {
                const std::size_t nb = vals.size();
                if (nb == 0) return 0.0;
                if (nb == 1 || u <= u_warp_lo) return vals.front();
                if (u >= u_warp_hi) return vals.back();
                const double f = (u - u_warp_lo) / step_u;
                const std::size_t k = std::min(static_cast<std::size_t>(std::floor(f)), nb - 2);
                const double alpha = f - static_cast<double>(k);
                return vals[k] * (1.0 - alpha) + vals[k + 1] * alpha;
            };
            auto warp_fwd = [&](double mu, double mv) -> UV {
                if (!has_warp) return {mu, mv};
                return {mu + eval_1d(warp_bx, mu), mv + eval_1d(warp_by, mu)};
            };
            auto warp_inv = [&](double wu, double wv) -> UV {
                if (!has_warp) return {wu, wv};
                double mu = wu;
                if (wu <= warp_u_img.front()) {
                    mu = u_warp_lo + (wu - warp_u_img.front());
                } else if (wu >= warp_u_img.back()) {
                    mu = u_warp_hi + (wu - warp_u_img.back());
                } else {
                    const auto it = std::upper_bound(warp_u_img.begin(), warp_u_img.end(), wu);
                    const std::size_t k1 = std::min(
                        static_cast<std::size_t>(it - warp_u_img.begin()), warp_u_img.size() - 1);
                    const std::size_t k0 = (k1 > 0) ? (k1 - 1) : 0;
                    const double d_img = warp_u_img[k1] - warp_u_img[k0];
                    const double alpha = d_img > 1e-12 ? (wu - warp_u_img[k0]) / d_img : 0.0;
                    mu = u_warp_lo + (static_cast<double>(k0) + alpha) * step_u;
                }
                return {mu, wv - eval_1d(warp_by, mu)};
            };

            if (first_band) {
                grid = std::move(b_grid);
                g_u0 = 0.0;
                g_v0 = 0.0;
                first_band = false;
            } else {
                require(b0 < prev_b1, "adjacent Z bands do not overlap");
                const std::size_t gh = grid.mask.shape[0];
                const std::size_t gw = grid.mask.shape[1];
                double g_zmin = std::numeric_limits<double>::infinity();
                double g_zmax = -std::numeric_limits<double>::infinity();
                for (std::size_t i = 0; i < gh * gw; ++i) {
                    if (!(grid.mask.data[i] > 0.0)) continue;
                    const double z = grid.xyz.data[i * 3 + 2];
                    g_zmin = std::min(g_zmin, z);
                    g_zmax = std::max(g_zmax, z);
                }
                double b_zmin = std::numeric_limits<double>::infinity();
                double b_zmax = -std::numeric_limits<double>::infinity();
                for (std::size_t i = 0; i < bh * bw; ++i) {
                    if (!(b_grid.mask.data[i] > 0.0)) continue;
                    const double z = b_grid.xyz.data[i * 3 + 2];
                    b_zmin = std::min(b_zmin, z);
                    b_zmax = std::max(b_zmax, z);
                }
                require(std::isfinite(g_zmin) && std::isfinite(b_zmin),
                        "empty raster in Z-band overlap");
                const double actual_z_lo = std::max(g_zmin, b_zmin);
                const double actual_z_hi = std::min(g_zmax, b_zmax);
                require(actual_z_hi >= actual_z_lo,
                        "no covered Z overlap between adjacent Z bands");
                const double z_margin = std::min(
                    0.5 * pitch_um, 0.2 * std::max(actual_z_hi - actual_z_lo, 0.0));
                const double match_r = 1.25 * pitch_um;
                const double match_r2 = match_r * match_r;
                FlatGrid<OvPt> ov_grid(std::max(match_r, 1.0));
                for (std::size_t r = 0; r < gh; ++r) {
                    for (std::size_t c = 0; c < gw; ++c) {
                        const std::size_t pid = r * gw + c;
                        if (!(grid.mask.data[pid] > 0.0)) continue;
                        const Vec p{grid.xyz.data[pid * 3 + 0],
                                    grid.xyz.data[pid * 3 + 1],
                                    grid.xyz.data[pid * 3 + 2]};
                        if (p[2] < actual_z_lo - pitch_um || p[2] > actual_z_hi + pitch_um) continue;
                        auto get_gxyz = [&](std::size_t rr, std::size_t cc) {
                            const std::size_t id = rr * gw + cc;
                            return Vec{grid.xyz.data[id * 3 + 0],
                                       grid.xyz.data[id * 3 + 1],
                                       grid.xyz.data[id * 3 + 2]};
                        };
                        Vec ddu{}, ddv{};
                        bool ok_u = false, ok_v = false;
                        if (c + 1 < gw && grid.mask.data[pid + 1] > 0.0 &&
                            c > 0 && grid.mask.data[pid - 1] > 0.0) {
                            ddu = scale(sub(get_gxyz(r, c + 1), get_gxyz(r, c - 1)), 0.5 / pitch_um);
                            ok_u = true;
                        } else if (c + 1 < gw && grid.mask.data[pid + 1] > 0.0) {
                            ddu = scale(sub(get_gxyz(r, c + 1), p), 1.0 / pitch_um);
                            ok_u = true;
                        } else if (c > 0 && grid.mask.data[pid - 1] > 0.0) {
                            ddu = scale(sub(p, get_gxyz(r, c - 1)), 1.0 / pitch_um);
                            ok_u = true;
                        }
                        if (r + 1 < gh && grid.mask.data[pid + gw] > 0.0 &&
                            r > 0 && grid.mask.data[pid - gw] > 0.0) {
                            ddv = scale(sub(get_gxyz(r + 1, c), get_gxyz(r - 1, c)), 0.5 / pitch_um);
                            ok_v = true;
                        } else if (r + 1 < gh && grid.mask.data[pid + gw] > 0.0) {
                            ddv = scale(sub(get_gxyz(r + 1, c), p), 1.0 / pitch_um);
                            ok_v = true;
                        } else if (r > 0 && grid.mask.data[pid - gw] > 0.0) {
                            ddv = scale(sub(p, get_gxyz(r - 1, c)), 1.0 / pitch_um);
                            ok_v = true;
                        }
                        const Vec n_g{grid.normals.data[pid * 3 + 0],
                                      grid.normals.data[pid * 3 + 1],
                                      grid.normals.data[pid * 3 + 2]};
                        ov_grid.insert(p, {p, n_g, g_u0 + static_cast<double>(c) * pitch_um,
                                              g_v0 + static_cast<double>(r) * pitch_um,
                                              ddu, ddv, ok_u && ok_v});
                    }
                }
                struct Corr { double sx, sy, dx, dy, n_dot; };
                std::vector<Corr> corrs;
                const std::size_t stride_px = (bh * bw > 262'144) ? 2 : 1;
                for (std::size_t r = 0; r < bh; r += stride_px) {
                    for (std::size_t c = 0; c < bw; c += stride_px) {
                        const std::size_t pid = r * bw + c;
                        if (!(b_grid.mask.data[pid] > 0.0)) continue;
                        const Vec p{b_grid.xyz.data[pid * 3 + 0],
                                    b_grid.xyz.data[pid * 3 + 1],
                                    b_grid.xyz.data[pid * 3 + 2]};
                        if (p[2] < actual_z_lo + z_margin || p[2] > actual_z_hi - z_margin) continue;
                        double best_d2 = match_r2;
                        bool found = false;
                        OvPt best_q{};
                        ov_grid.query_box(p, match_r, [&](const OvPt& q) {
                            const double d2 = norm2(sub(q.xyz, p));
                            if (d2 <= best_d2) {
                                best_d2 = d2;
                                best_q = q;
                                found = true;
                            }
                        });
                        if (found) {
                            double du = best_q.u;
                            double dv = best_q.v;
                            if (best_q.has_tan) {
                                const Vec dp = sub(p, best_q.xyz);
                                const double j00 = dot(best_q.ddu, best_q.ddu);
                                const double j01 = dot(best_q.ddu, best_q.ddv);
                                const double j11 = dot(best_q.ddv, best_q.ddv);
                                const double det = j00 * j11 - j01 * j01;
                                if (det > 1e-12 && std::isfinite(det)) {
                                    const double b0 = dot(best_q.ddu, dp);
                                    const double b1 = dot(best_q.ddv, dp);
                                    const double su = (j11 * b0 - j01 * b1) / det;
                                    const double sv = (-j01 * b0 + j00 * b1) / det;
                                    if (std::isfinite(su) && std::isfinite(sv) &&
                                        std::abs(su) <= pitch_um && std::abs(sv) <= pitch_um) {
                                        du += su;
                                        dv += sv;
                                    }
                                }
                            }
                            const Vec n_b{b_grid.normals.data[pid * 3 + 0],
                                          b_grid.normals.data[pid * 3 + 1],
                                          b_grid.normals.data[pid * 3 + 2]};
                            corrs.push_back({static_cast<double>(c) * pitch_um,
                                             static_cast<double>(r) * pitch_um, du, dv,
                                             dot(best_q.nrm, n_b)});
                        }
                    }
                }
                require(corrs.size() >= 8, "insufficient overlap correspondences between Z bands");
                seam_matches = corrs.size();
                double n_dot_sum = 0.0;
                for (const auto& cr : corrs) n_dot_sum += cr.n_dot;
                if (n_dot_sum < 0.0) band_n_sgn = -1.0;
                auto fit_kabsch = [&](const std::vector<Corr>& pts) {
                    double csx = 0.0, csy = 0.0, cdx = 0.0, cdy = 0.0;
                    for (const auto& cr : pts) {
                        csx += cr.sx; csy += cr.sy; cdx += cr.dx; cdy += cr.dy;
                    }
                    const double inv_n = 1.0 / static_cast<double>(pts.size());
                    csx *= inv_n; csy *= inv_n; cdx *= inv_n; cdy *= inv_n;
                    double c_sum = 0.0, s_sum = 0.0;
                    for (const auto& cr : pts) {
                        const double px = cr.sx - csx, py = cr.sy - csy;
                        const double qx = cr.dx - cdx, qy = cr.dy - cdy;
                        c_sum += px * qx + py * qy;
                        s_sum += px * qy - py * qx;
                    }
                    const double ang = std::atan2(s_sum, c_sum);
                    const double lca = std::cos(ang);
                    const double lsa = std::sin(ang);
                    const double ltx = cdx - (lca * csx - lsa * csy);
                    const double lty = cdy - (lsa * csx + lca * csy);
                    return std::array<double, 5>{lca, lsa, ltx, lty, ang * (180.0 / kPi)};
                };
                auto eval_errs = [&](double lca, double lsa, double ltx, double lty) {
                    std::vector<double> out;
                    out.reserve(corrs.size());
                    for (const auto& cr : corrs) {
                        const double mu = lca * cr.sx - lsa * cr.sy + ltx;
                        const double mv = lsa * cr.sx + lca * cr.sy + lty;
                        out.push_back(std::hypot(mu - cr.dx, mv - cr.dy));
                    }
                    return out;
                };
                auto fit = fit_kabsch(corrs);
                ca = fit[0]; sa = fit[1]; tx = fit[2]; ty = fit[3]; rot_deg = fit[4];
                std::vector<double> errs = eval_errs(ca, sa, tx, ty);
                const double init_med = percentile(errs, 0.5);
                if (corrs.size() >= 16) {
                    const double inlier_thr = std::max(3.0 * init_med, 0.5 * pitch_um);
                    std::vector<Corr> inliers;
                    inliers.reserve(corrs.size());
                    for (std::size_t i = 0; i < corrs.size(); ++i) {
                        if (errs[i] <= inlier_thr) inliers.push_back(corrs[i]);
                    }
                    if (inliers.size() >= 8) {
                        fit = fit_kabsch(inliers);
                        ca = fit[0]; sa = fit[1]; tx = fit[2]; ty = fit[3]; rot_deg = fit[4];
                        errs = eval_errs(ca, sa, tx, ty);
                    }
                }
                const double b_um_w = static_cast<double>(bw - 1) * pitch_um;
                const double b_um_h = static_cast<double>(bh - 1) * pitch_um;
                const double rigid_med = percentile(errs, 0.5);
                const double warp_inlier_thr = std::min(
                    std::max(4.0 * rigid_med, 4.0 * pitch_um),
                    std::max(2000.0, 0.05 * b_um_w));
                std::vector<Corr> inlier_corrs;
                inlier_corrs.reserve(corrs.size());
                for (std::size_t i = 0; i < corrs.size(); ++i) {
                    if (errs[i] <= warp_inlier_thr) inlier_corrs.push_back(corrs[i]);
                    else ++seam_outliers;
                }
                double rigid_u_lo = std::numeric_limits<double>::infinity();
                double rigid_u_hi = -std::numeric_limits<double>::infinity();
                for (const auto& corner : std::array<UV, 4>{{{0.0, 0.0}, {b_um_w, 0.0},
                                                             {0.0, b_um_h}, {b_um_w, b_um_h}}}) {
                    const double mu = ca * corner[0] - sa * corner[1] + tx;
                    rigid_u_lo = std::min(rigid_u_lo, mu);
                    rigid_u_hi = std::max(rigid_u_hi, mu);
                }
                const double u_span = rigid_u_hi - rigid_u_lo;
                if (inlier_corrs.size() >= 16 && u_span >= 4.0 * pitch_um) {
                    u_warp_lo = rigid_u_lo;
                    u_warp_hi = rigid_u_hi;
                    const double bin_w = std::max(8.0 * pitch_um, 160.0);
                    const std::size_t nbins = std::clamp<std::size_t>(
                        static_cast<std::size_t>(std::ceil(u_span / bin_w)) + 1, 2, 512);
                    step_u = u_span / static_cast<double>(nbins - 1);
                    std::vector<std::vector<double>> bins_x(nbins), bins_y(nbins);
                    for (const auto& cr : inlier_corrs) {
                        const double mu = ca * cr.sx - sa * cr.sy + tx;
                        const double mv = sa * cr.sx + ca * cr.sy + ty;
                        const long long raw_k = std::llround((mu - u_warp_lo) / step_u);
                        const std::size_t k = static_cast<std::size_t>(
                            std::clamp<long long>(raw_k, 0, static_cast<long long>(nbins - 1)));
                        bins_x[k].push_back(cr.dx - mu);
                        bins_y[k].push_back(cr.dy - mv);
                    }
                    std::size_t pop_min = 2;
                    bool any_pop = false;
                    for (std::size_t k = 0; k < nbins; ++k) {
                        if (bins_x[k].size() >= 2) { any_pop = true; break; }
                    }
                    if (!any_pop) pop_min = 1;
                    warp_bx.assign(nbins, 0.0);
                    warp_by.assign(nbins, 0.0);
                    std::vector<std::size_t> pop_idx;
                    pop_idx.reserve(nbins);
                    for (std::size_t k = 0; k < nbins; ++k) {
                        if (bins_x[k].size() >= pop_min) {
                            warp_bx[k] = percentile(bins_x[k], 0.5);
                            warp_by[k] = percentile(bins_y[k], 0.5);
                            pop_idx.push_back(k);
                        }
                    }
                    if (!pop_idx.empty()) {
                        for (std::size_t k = 0; k < pop_idx.front(); ++k) {
                            warp_bx[k] = warp_bx[pop_idx.front()];
                            warp_by[k] = warp_by[pop_idx.front()];
                        }
                        for (std::size_t k = pop_idx.back() + 1; k < nbins; ++k) {
                            warp_bx[k] = warp_bx[pop_idx.back()];
                            warp_by[k] = warp_by[pop_idx.back()];
                        }
                        for (std::size_t p = 0; p + 1 < pop_idx.size(); ++p) {
                            const std::size_t k0 = pop_idx[p], k1 = pop_idx[p + 1];
                            const double denom = static_cast<double>(k1 - k0);
                            for (std::size_t k = k0 + 1; k < k1; ++k) {
                                const double a = static_cast<double>(k - k0) / denom;
                                warp_bx[k] = warp_bx[k0] * (1.0 - a) + warp_bx[k1] * a;
                                warp_by[k] = warp_by[k0] * (1.0 - a) + warp_by[k1] * a;
                            }
                        }
                        std::vector<double> tmp_x(nbins), tmp_y(nbins);
                        for (int pass = 0; pass < 3; ++pass) {
                            tmp_x[0] = warp_bx[0]; tmp_x[nbins - 1] = warp_bx[nbins - 1];
                            tmp_y[0] = warp_by[0]; tmp_y[nbins - 1] = warp_by[nbins - 1];
                            for (std::size_t k = 1; k + 1 < nbins; ++k) {
                                tmp_x[k] = 0.25 * warp_bx[k - 1] + 0.5 * warp_bx[k] + 0.25 * warp_bx[k + 1];
                                tmp_y[k] = 0.25 * warp_by[k - 1] + 0.5 * warp_by[k] + 0.25 * warp_by[k + 1];
                            }
                            warp_bx.swap(tmp_x);
                            warp_by.swap(tmp_y);
                        }
                        const double max_step = 0.15 * step_u;
                        for (std::size_t k = 1; k < nbins; ++k) {
                            warp_bx[k] = std::clamp(warp_bx[k], warp_bx[k - 1] - max_step, warp_bx[k - 1] + max_step);
                            warp_by[k] = std::clamp(warp_by[k], warp_by[k - 1] - max_step, warp_by[k - 1] + max_step);
                        }
                        for (std::size_t k = nbins - 1; k > 0; --k) {
                            warp_bx[k - 1] = std::clamp(warp_bx[k - 1], warp_bx[k] - max_step, warp_bx[k] + max_step);
                            warp_by[k - 1] = std::clamp(warp_by[k - 1], warp_by[k] - max_step, warp_by[k] + max_step);
                        }
                        warp_u_img.resize(nbins);
                        for (std::size_t k = 0; k < nbins; ++k) {
                            warp_u_img[k] = u_warp_lo + static_cast<double>(k) * step_u + warp_bx[k];
                        }
                        has_warp = true;
                    }
                }
                std::vector<double> stat_errs;
                if (!inlier_corrs.empty()) {
                    stat_errs.reserve(inlier_corrs.size());
                    for (const auto& cr : inlier_corrs) {
                        const double mu = ca * cr.sx - sa * cr.sy + tx;
                        const double mv = sa * cr.sx + ca * cr.sy + ty;
                        const UV wuv = warp_fwd(mu, mv);
                        stat_errs.push_back(std::hypot(wuv[0] - cr.dx, wuv[1] - cr.dy));
                    }
                } else {
                    stat_errs = errs;
                }
                for (double err : stat_errs) seam_max = std::max(seam_max, err);
                seam_med = percentile(stat_errs, 0.5);
                seam_p95 = percentile(stat_errs, 0.95);

                const double g_u1 = g_u0 + static_cast<double>(gw - 1) * pitch_um;
                const double g_v1 = g_v0 + static_cast<double>(gh - 1) * pitch_um;
                double min_u = g_u0, max_u = g_u1, min_v = g_v0, max_v = g_v1;
                double b_min_u = std::numeric_limits<double>::infinity();
                double b_max_u = -std::numeric_limits<double>::infinity();
                double b_min_v = std::numeric_limits<double>::infinity();
                double b_max_v = -std::numeric_limits<double>::infinity();
                auto expand_bbox = [&](double lx, double ly) {
                    const double mu = ca * lx - sa * ly + tx;
                    const double mv = sa * lx + ca * ly + ty;
                    const UV wuv = warp_fwd(mu, mv);
                    b_min_u = std::min(b_min_u, wuv[0]); b_max_u = std::max(b_max_u, wuv[0]);
                    b_min_v = std::min(b_min_v, wuv[1]); b_max_v = std::max(b_max_v, wuv[1]);
                    min_u = std::min(min_u, wuv[0]); max_u = std::max(max_u, wuv[0]);
                    min_v = std::min(min_v, wuv[1]); max_v = std::max(max_v, wuv[1]);
                };
                constexpr std::size_t kEdgeSamples = 64;
                for (std::size_t s = 0; s <= kEdgeSamples; ++s) {
                    const double frac = static_cast<double>(s) / static_cast<double>(kEdgeSamples);
                    expand_bbox(frac * b_um_w, 0.0);
                    expand_bbox(frac * b_um_w, b_um_h);
                    expand_bbox(0.0, frac * b_um_h);
                    expand_bbox(b_um_w, frac * b_um_h);
                }
                const std::ptrdiff_t left_pad = min_u < g_u0
                    ? static_cast<std::ptrdiff_t>(std::ceil((g_u0 - min_u) / pitch_um)) : 0;
                const std::ptrdiff_t top_pad = min_v < g_v0
                    ? static_cast<std::ptrdiff_t>(std::ceil((g_v0 - min_v) / pitch_um)) : 0;
                const double next_u0 = g_u0 - static_cast<double>(left_pad) * pitch_um;
                const double next_v0 = g_v0 - static_cast<double>(top_pad) * pitch_um;
                const std::size_t next_w = std::max(
                    gw + static_cast<std::size_t>(left_pad),
                    static_cast<std::size_t>(std::ceil((max_u - next_u0) / pitch_um)) + 1);
                const std::size_t next_h = std::max(
                    gh + static_cast<std::size_t>(top_pad),
                    static_cast<std::size_t>(std::ceil((max_v - next_v0) / pitch_um)) + 1);
                require(next_w <= kStitchedMaxPixels / next_h, "stitched Z-band raster exceeds pixel limit");

                const double nan = std::numeric_limits<double>::quiet_NaN();
                const std::size_t npix = next_h * next_w;
                Grid next_grid;
                next_grid.xyz = {{next_h, next_w, 3}, std::vector<double>(npix * 3, nan), "<f8"};
                next_grid.normals = {{next_h, next_w, 3}, std::vector<double>(npix * 3, nan), "<f8"};
                next_grid.mask = {{next_h, next_w}, std::vector<double>(npix, 0.0), "|b1"};
                // Copy previous stitched grid at exact integer pixel offset (zero resampling blur).
                for (std::size_t r = 0; r < gh; ++r) {
                    const std::size_t dst_row = (r + static_cast<std::size_t>(top_pad)) * next_w +
                                                static_cast<std::size_t>(left_pad);
                    const std::size_t src_row = r * gw;
                    std::copy_n(grid.xyz.data.data() + src_row * 3, gw * 3,
                                next_grid.xyz.data.data() + dst_row * 3);
                    std::copy_n(grid.normals.data.data() + src_row * 3, gw * 3,
                                next_grid.normals.data.data() + dst_row * 3);
                    std::copy_n(grid.mask.data.data() + src_row, gw,
                                next_grid.mask.data.data() + dst_row);
                }
                const std::size_t r_beg = static_cast<std::size_t>(std::max<std::ptrdiff_t>(
                    0, static_cast<std::ptrdiff_t>(std::floor((b_min_v - next_v0) / pitch_um))));
                const std::size_t r_end = std::min(
                    next_h, static_cast<std::size_t>(std::ceil((b_max_v - next_v0) / pitch_um)) + 1);
                const std::size_t c_beg = static_cast<std::size_t>(std::max<std::ptrdiff_t>(
                    0, static_cast<std::ptrdiff_t>(std::floor((b_min_u - next_u0) / pitch_um))));
                const std::size_t c_end = std::min(
                    next_w, static_cast<std::size_t>(std::ceil((b_max_u - next_u0) / pitch_um)) + 1);
                const double z_span = std::max(actual_z_hi - actual_z_lo, 1e-9);
                auto orig_at = [&](std::size_t rr, std::size_t cc, Vec& xyz_out) {
                    if (rr < static_cast<std::size_t>(top_pad) || cc < static_cast<std::size_t>(left_pad)) return false;
                    const std::size_t gr = rr - static_cast<std::size_t>(top_pad);
                    const std::size_t gc = cc - static_cast<std::size_t>(left_pad);
                    if (gr >= gh || gc >= gw) return false;
                    const std::size_t opid = gr * gw + gc;
                    if (!(grid.mask.data[opid] > 0.0)) return false;
                    xyz_out = {grid.xyz.data[opid * 3 + 0],
                               grid.xyz.data[opid * 3 + 1],
                               grid.xyz.data[opid * 3 + 2]};
                    return true;
                };
                for (std::size_t r = r_beg; r < r_end; ++r) {
                    const double mv = next_v0 + static_cast<double>(r) * pitch_um;
                    for (std::size_t c = c_beg; c < c_end; ++c) {
                        const double mu = next_u0 + static_cast<double>(c) * pitch_um;
                        const UV rm = warp_inv(mu, mv);
                        const double du = rm[0] - tx;
                        const double dv = rm[1] - ty;
                        double fc = (ca * du + sa * dv) / pitch_um;
                        double fr = (-sa * du + ca * dv) / pitch_um;
                        if (fc < -1e-6 || fr < -1e-6 ||
                            fc > static_cast<double>(bw - 1) + 1e-6 ||
                            fr > static_cast<double>(bh - 1) + 1e-6) continue;
                        fc = std::clamp(fc, 0.0, static_cast<double>(bw - 1));
                        fr = std::clamp(fr, 0.0, static_cast<double>(bh - 1));
                        const std::size_t c0 = (bw >= 2)
                            ? std::min(static_cast<std::size_t>(std::floor(fc)), bw - 2) : 0;
                        const std::size_t r0 = (bh >= 2)
                            ? std::min(static_cast<std::size_t>(std::floor(fr)), bh - 2) : 0;
                        const std::size_t c1 = (bw >= 2) ? (c0 + 1) : 0;
                        const std::size_t r1 = (bh >= 2) ? (r0 + 1) : 0;
                        const std::array<std::size_t, 4> pids{
                            r0 * bw + c0, r0 * bw + c1, r1 * bw + c0, r1 * bw + c1};
                        const double wx = (bw >= 2) ? (fc - static_cast<double>(c0)) : 0.0;
                        const double wy = (bh >= 2) ? (fr - static_cast<double>(r0)) : 0.0;
                        const std::array<double, 4> ws{
                            (1.0 - wx) * (1.0 - wy), wx * (1.0 - wy),
                            (1.0 - wx) * wy, wx * wy};
                        bool corner_ok = true;
                        double w_sum = 0.0;
                        Vec b_xyz{}, b_nrm{};
                        for (std::size_t k = 0; k < 4; ++k) {
                            if (ws[k] <= 1e-9) continue;
                            if (!(b_grid.mask.data[pids[k]] > 0.0)) {
                                corner_ok = false;
                                break;
                            }
                            w_sum += ws[k];
                            for (int d = 0; d < 3; ++d) {
                                b_xyz[d] += ws[k] * b_grid.xyz.data[pids[k] * 3 + d];
                                b_nrm[d] += ws[k] * b_grid.normals.data[pids[k] * 3 + d];
                            }
                        }
                        if (!corner_ok || w_sum <= 0.0) continue;
                        if (std::abs(w_sum - 1.0) > 1e-12) {
                            b_xyz = scale(b_xyz, 1.0 / w_sum);
                        }
                        b_nrm = scale(normalize_or(b_nrm, {0.0, 0.0, 1.0}), band_n_sgn);
                        const std::size_t pid = r * next_w + c;
                        if (!(next_grid.mask.data[pid] > 0.0)) {
                            bool chasm = false;
                            for (int dr = -1; dr <= 1 && !chasm; ++dr) {
                                for (int dc = -1; dc <= 1; ++dc) {
                                    if (dr == 0 && dc == 0) continue;
                                    const std::ptrdiff_t nr = static_cast<std::ptrdiff_t>(r) + dr;
                                    const std::ptrdiff_t nc = static_cast<std::ptrdiff_t>(c) + dc;
                                    if (nr < 0 || nc < 0) continue;
                                    Vec n_xyz{};
                                    if (orig_at(static_cast<std::size_t>(nr), static_cast<std::size_t>(nc), n_xyz)) {
                                        if (std::sqrt(norm2(sub(b_xyz, n_xyz))) > 2.5 * pitch_um) {
                                            chasm = true;
                                            break;
                                        }
                                    }
                                }
                            }
                            if (chasm) {
                                ++seam_chasm_skipped;
                                continue;
                            }
                            for (int d = 0; d < 3; ++d) {
                                next_grid.xyz.data[pid * 3 + d] = b_xyz[d];
                                next_grid.normals.data[pid * 3 + d] = b_nrm[d];
                            }
                            next_grid.mask.data[pid] = 1.0;
                        } else {
                            const Vec o_xyz{next_grid.xyz.data[pid * 3 + 0],
                                            next_grid.xyz.data[pid * 3 + 1],
                                            next_grid.xyz.data[pid * 3 + 2]};
                            const Vec o_nrm{next_grid.normals.data[pid * 3 + 0],
                                            next_grid.normals.data[pid * 3 + 1],
                                            next_grid.normals.data[pid * 3 + 2]};
                            const double sep = std::sqrt(norm2(sub(b_xyz, o_xyz)));
                            const double n_cos = dot(o_nrm, b_nrm);
                            if (sep > 2.5 * pitch_um || n_cos < 0.0) {
                                ++seam_chasm_skipped;
                                continue;
                            }
                            const double t = std::clamp((0.5 * (o_xyz[2] + b_xyz[2]) - actual_z_lo) / z_span, 0.0, 1.0);
                            const double alpha = 0.5 * (1.0 - std::cos(kPi * t));
                            const Vec m_xyz = add(scale(o_xyz, 1.0 - alpha), scale(b_xyz, alpha));
                            const Vec m_nrm = normalize_or(
                                add(scale(o_nrm, 1.0 - alpha), scale(b_nrm, alpha)), o_nrm);
                            for (int d = 0; d < 3; ++d) {
                                next_grid.xyz.data[pid * 3 + d] = m_xyz[d];
                                next_grid.normals.data[pid * 3 + d] = m_nrm[d];
                            }
                        }
                    }
                }
                grid = std::move(next_grid);
                g_u0 = next_u0;
                g_v0 = next_v0;
            }

            // Record per-band diagnostics and accumulate summary reports.
            prev_b1 = b1;
            lock_report.vertices_total += b_lock.vertices_total;
            lock_report.vertices_ct_locked += b_lock.vertices_ct_locked;
            lock_report.vertices_fibre_locked += b_lock.vertices_fibre_locked;
            lock_report.vertices_clamped += b_lock.vertices_clamped;
            lock_report.shift_um_max = std::max(lock_report.shift_um_max, b_lock.shift_um_max);
            lock_report.max_abs_delta_sheets = std::max(lock_report.max_abs_delta_sheets, b_lock.max_abs_delta_sheets);
            lock_report.pixels_refined += b_lock.pixels_refined;
            all_shifts_med.push_back(b_lock.shift_um_median);
            all_shifts_p95.push_back(b_lock.shift_um_p95);
            all_px_p95.push_back(b_lock.pixel_shift_um_p95);
            lock_report.ct_profiles_attempted += b_lock.ct_profiles_attempted;
            lock_report.ct_profiles_measured += b_lock.ct_profiles_measured;
            lock_report.ct_lock_active = lock_report.ct_lock_active || b_lock.ct_lock_active;
            lock_report.surface_side = b_lock.surface_side;
            if (b_lock.hv_paired_vertices > 0) {
                const std::size_t prev_p = lock_report.hv_paired_vertices;
                lock_report.hv_paired_vertices += b_lock.hv_paired_vertices;
                lock_report.hv_normal_offset_um_median =
                    (lock_report.hv_normal_offset_um_median * static_cast<double>(prev_p) +
                     (band_n_sgn * b_lock.hv_normal_offset_um_median) *
                         static_cast<double>(b_lock.hv_paired_vertices)) /
                    static_cast<double>(lock_report.hv_paired_vertices);
            }
            if (b_lock.side_orientation_status == "inverted" ||
                (lock_report.side_orientation_status == "unassessed" &&
                 b_lock.side_orientation_status != "unassessed")) {
                lock_report.side_orientation_status = b_lock.side_orientation_status;
            }
            if (sn_opt.turn.has_value() && !sn_opt.turn->umbilicus.empty() && b_lock.vertices_total > 0) {
                const std::size_t prev_v = lock_report.vertices_total - b_lock.vertices_total;
                const double b_inward = (band_n_sgn < 0.0) ? (1.0 - b_lock.normal_inward_fraction)
                                                           : b_lock.normal_inward_fraction;
                lock_report.normal_inward_fraction =
                    (lock_report.normal_inward_fraction * static_cast<double>(prev_v) +
                     b_inward * static_cast<double>(b_lock.vertices_total)) /
                    static_cast<double>(lock_report.vertices_total);
            }
            align_report.components += b_align.components;
            align_report.h_faces += b_align.h_faces;
            align_report.v_faces += b_align.v_faces;
            align_report.border_faces += b_align.border_faces;
            align_report.weight_sum += b_align.weight_sum;
            align_report.iterations = std::max(align_report.iterations, b_align.iterations);
            align_report.flipped_faces += b_align.flipped_faces;
            align_report.used_poisson_seed = align_report.used_poisson_seed && b_align.used_poisson_seed;
            align_report.initial_energy += b_align.initial_energy;
            align_report.final_energy += b_align.final_energy;
            align_report.stretch_max = std::max(align_report.stretch_max, b_align.stretch_max);
            align_report.converged = align_report.converged && b_align.converged;
            align_report.grad_norm = std::max(align_report.grad_norm, b_align.grad_norm);
            if (align_report.stop_reason == "not_run" || b_align.stop_reason == "step_exhausted" ||
                b_align.stop_reason == "max_iterations") {
                align_report.stop_reason = b_align.stop_reason;
            }
            all_st_med.push_back(b_align.stretch_median);
            all_st_p95.push_back(b_align.stretch_p95);
            all_ortho.push_back(b_align.ortho_error_deg_p95);
            all_asp.push_back(b_align.aspect_error_p95);
            all_ang.push_back(b_align.frame_angle_deg_p95);

            if (extracted.mesh.vertices.size() + b_ext.mesh.vertices.size() <= 16'000'000) {
                const std::size_t v_base = extracted.mesh.vertices.size();
                extracted.mesh.vertices.insert(extracted.mesh.vertices.end(),
                                               b_ext.mesh.vertices.begin(), b_ext.mesh.vertices.end());
                for (const auto& bn : b_ext.normals) {
                    extracted.normals.push_back(scale(bn, band_n_sgn));
                }
                for (const auto& uv_loc : b_ext.mesh.uv) {
                    const double lx = uv_loc[0] - b_min_u0;
                    const double ly = uv_loc[1] - b_min_v0;
                    const double mu = ca * lx - sa * ly + tx;
                    const double mv = sa * lx + ca * ly + ty;
                    const UV wuv = warp_fwd(mu, mv);
                    extracted.mesh.uv.push_back(wuv);
                }
                for (const auto& f : b_ext.mesh.faces) {
                    extracted.mesh.faces.push_back({v_base + f[0], v_base + f[1], v_base + f[2]});
                }
            } else {
                partial_mesh = true;
            }

            Json::Object b_obj{
                {"band_id", json_size(bi)},
                {"z_range", Json(Json::List{json_size(b0), json_size(b1)})},
                {"vertices", json_size(b_ext.mesh.vertices.size())},
                {"faces", json_size(b_ext.mesh.faces.size())},
                {"components", json_size(b_align.components)},
                {"converged", Json(b_align.converged)},
                {"flipped_faces", json_size(b_align.flipped_faces)},
                {"stretch_p95", json_num(b_align.stretch_p95)},
                {"seam_matches", json_size(seam_matches)},
                {"seam_outliers", json_size(seam_outliers)},
                {"seam_chasm_skipped", json_size(seam_chasm_skipped)},
                {"seam_rot_deg", json_num(rot_deg)},
                {"seam_err_um_med", json_num(seam_med)},
                {"seam_err_um_p95", json_num(seam_p95)},
                {"seam_err_um_max", json_num(seam_max)},
            };
            if (joint) {
                b_obj["h_faces"] = json_size(b_align.h_faces);
                b_obj["v_faces"] = json_size(b_align.v_faces);
                b_obj["probes"] = json_size(pitch_fit.probes-before.probes);
                b_obj["accepted_probes"] = json_size(pitch_fit.accepted-before.accepted);
                b_obj["border_faces"] = json_size(b_align.border_faces);
                b_obj["mean_align_weight"] = json_num(b_align.weight_sum / double(b_ext.mesh.faces.size()));
                b_obj["stretch_median"] = json_num(b_align.stretch_median);
                b_obj["stretch_max"] = json_num(b_align.stretch_max);
                b_obj["frame_angle_deg_p95"] = json_num(b_align.frame_angle_deg_p95);
            }
            z_bands_json.push_back(Json(std::move(b_obj)));
        }
        field_vol.wait_prefetch();
        mask_vol.wait_prefetch();
        ct_vol.wait_prefetch();
        prob_vol.wait_prefetch();
        lock_report.shift_um_median = percentile(all_shifts_med, 0.5);
        lock_report.shift_um_p95 = percentile(all_shifts_p95, 0.95);
        lock_report.pixel_shift_um_p95 = percentile(all_px_p95, 0.95);
        align_report.stretch_median = percentile(all_st_med, 0.5);
        align_report.stretch_p95 = all_st_p95.empty() ? 0.0 : *std::max_element(all_st_p95.begin(), all_st_p95.end());
        align_report.ortho_error_deg_p95 = all_ortho.empty() ? 0.0 : *std::max_element(all_ortho.begin(), all_ortho.end());
        align_report.aspect_error_p95 = all_asp.empty() ? 0.0 : *std::max_element(all_asp.begin(), all_asp.end());
        align_report.frame_angle_deg_p95 = all_ang.empty() ? 0.0 : *std::max_element(all_ang.begin(), all_ang.end());
    }

    const std::size_t h = grid.mask.shape[0];
    const std::size_t w = grid.mask.shape[1];
    const std::size_t covered = static_cast<std::size_t>(
        std::count(grid.mask.data.begin(), grid.mask.data.end(), 1.0));

    const Path parent = fs::canonical(fs::absolute(output).parent_path());
    const Path final_out = parent / output.filename();
    require(!fs::exists(fs::symlink_status(final_out)), "output directory already exists");
    transaction::Staging txn(parent);
    const Path stage = txn.path();

    Json::List tiles_json;
    std::string tifxyz_sha256;
    GridSmoothReport grid_smooth_rep;
    const Json metric = export_sheet_dir(stage, extracted, grid, tiles_json, tifxyz_sha256,
                                         actual_stride, &paired_xyz, &grid_smooth_rep);

    Json::Object input_hashes;
    for (const auto& [p, d] : pins) {
        require(artifact_hash(p) == d, "input changed during extract-sheet: " + p.string());
        input_hashes[p.string()] = Json(d);
    }
    Json::Object remote_json;
    auto record_vol = [&](const char* name, const VolumeSource& vs) {
        if (vs.empty()) return;
        vs.verify_pin();
        if (vs.is_remote()) {
            remote_json[name] = vs.remote_receipt_json();
        } else {
            input_hashes[vs.path().string()] = Json(vs.local_sha256());
        }
    };
    record_vol("field", field_vol);
    record_vol("mask", mask_vol);
    record_vol("ct", ct_vol);
    record_vol("surface_prob", prob_vol);

    Json::Object receipt{
        {"schema", Json(std::string("sprezzatura-sheet-extract-v1"))},
        {"status", Json(std::string("COMPLETE"))},
        {"flattening", Json(effective_flattening)},
        {"physical_acceptance", Json(false)},
        {"physical_review", Json(std::string("unassessed"))},
        {"config_sha256", Json(cfg_sha)},
        {"inputs", Json(std::move(input_hashes))},
        {"vertices", json_size(extracted.mesh.vertices.size())},
        {"faces", json_size(extracted.mesh.faces.size())},
        {"grid_shape", Json(Json::List{json_size(h), json_size(w)})},
        {"covered_pixels", json_size(covered)},
        {"pitch_um", json_num(pitch_um)},
        {"sheet_lock", build_lock_json(lock_report)},
        {"partial_mesh", Json(partial_mesh)},
        {"fibre_align", build_align_json(align_report)},
    };
    if (phase_cal_opt.enabled) {
        if (phase_cal_opt.save_lattice) {
            save_phase_lattice_bundle(
                stage, phase_lattice, sheet_step, *sn_opt.turn,
                phase_lattice.loaded_from_file ? phase_lattice.level_band : phase_eff_lband,
                phase_lattice.loaded_from_file ? phase_lattice.z_range : std::make_pair(z_lo, z_hi));
            if (phase_lattice.lattice_sha256.empty()) {
                const char* dp_fn = (phase_lattice.lattice_type == "scroll")
                                        ? "phase_scroll_dp.npy"
                                        : "phase_lattice.npy";
                phase_lattice.lattice_sha256 = file_hash(stage / dp_fn);
            }
        }
        receipt["phase_calibration"] = build_phase_cal_json(phase_lattice);
    }
    if (grid_smooth_active) receipt["grid_smooth"] = build_grid_smooth_json(grid_smooth_rep);
    if (!metric.is_null()) receipt["turn_metric"] = metric;
    if (joint) receipt["joint_checks"] = Json(Json::Object{
        {"require_mask",Json(sn_opt.require_mask)},{"adaptive_hv",Json(fa_opt.adaptive_hv)},
        {"jump_guard_turns",json_num(sn_opt.jump_guard_turns)},
        {"border_faces",json_size(align_report.border_faces)},{"border_weight",json_num(fa_opt.border_weight)},
        {"alignment_weight_sum",json_num(align_report.weight_sum)},
        {"local_calibration",Json(calibrate)},{"probes",json_size(pitch_fit.probes)},
        {"accepted_probes",json_size(pitch_fit.accepted)},
        {"mean_step_ratio",pitch_fit.accepted ? json_num(pitch_fit.mean_step) : Json{}},
        {"max_guide_correction_sheets",json_num(pitch_fit.max_correction)},
        {"eligible_curves", json_size(selection.eligible)}, {"used_curves", json_size(evidence.fibres.size())},
        {"uv_checked_per_band", Json(true)}, {"h_faces", json_size(align_report.h_faces)},
        {"v_faces", json_size(align_report.v_faces)}});
    if (!tiles_json.empty()) receipt["tiles"] = Json(std::move(tiles_json));
    if (!tifxyz_sha256.empty()) receipt["tifxyz_sha256"] = Json(tifxyz_sha256);
    if (!z_bands_json.empty()) receipt["z_bands"] = Json(std::move(z_bands_json));
    if (!remote_json.empty()) receipt["remote_sources"] = Json(std::move(remote_json));
    if (cfg.has("frame")) receipt["frame"] = cfg.at("frame");
    if (cfg.has("calibration")) receipt["calibration"] = cfg.at("calibration");

    const Json receipt_doc(std::move(receipt));
    write_receipt_file(stage / "SHEET-EXTRACT.json", receipt_doc);
    txn.publish(final_out);
    return receipt_doc.dump();
}

}  // namespace

std::string extract_sheet(const Path& config_path, const Path& output) {
    return extract_sheet_impl(config_path, output, nullptr);
}

namespace detail {
std::string extract_sheet_with_transport(const Path& config_path, const Path& output,
                                         StatusBatchTransport transport) {
    return extract_sheet_impl(config_path, output, &transport);
}
}  // namespace detail

}  // namespace wf::flow
