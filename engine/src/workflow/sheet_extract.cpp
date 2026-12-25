#include "wf/sheet_extract.hpp"
#include "wf/arrays.hpp"
#include "wf/disk.hpp"
#include "wf/json.hpp"
#include "wf/mesh.hpp"
#include "wf/pipeline.hpp"
#include "wf/render.hpp"
#include "surface_pool.hpp"
#include "surface_amg.hpp"
#include "surface_solver.hpp"
#include "system_error.hpp"
#include "transactions.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <numbers>
#include <numeric>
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
    std::sort(values.begin(), values.end());
    if (values.size() == 1) return values.front();
    const double pos = std::clamp(q, 0.0, 1.0) * static_cast<double>(values.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(pos));
    const std::size_t hi = std::min(lo + 1, values.size() - 1);
    const double t = pos - static_cast<double>(lo);
    return values[lo] * (1.0 - t) + values[hi] * t;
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
    const std::size_t ix = std::min(static_cast<std::size_t>(std::floor(fx)), nx - 2);
    const std::size_t iy = std::min(static_cast<std::size_t>(std::floor(fy)), ny - 2);
    const std::size_t iz = std::min(static_cast<std::size_t>(std::floor(fz)), nz - 2);
    const double u = fx - static_cast<double>(ix);
    const double v = fy - static_cast<double>(iy);
    const double w = fz - static_cast<double>(iz);
    std::array<double, 8> c{};
    for (std::size_t dz = 0; dz < 2; ++dz) {
        for (std::size_t dy = 0; dy < 2; ++dy) {
            const std::size_t row = ((iz + dz) * ny + (iy + dy)) * nx + ix;
            c[dz * 4 + dy * 2 + 0] = field.data[row];
            c[dz * 4 + dy * 2 + 1] = field.data[row + 1];
        }
    }
    for (double val : c) if (!std::isfinite(val)) return false;
    double du = 0.0, dv = 0.0, dw = 0.0;
    out_val = trilinear_eval(c, u, v, w, &du, &dv, &dw);
    out_grad = {du / g.spacing[0], dv / g.spacing[1], dw / g.spacing[2]};
    return std::isfinite(out_val) && std::isfinite(out_grad[0]) &&
           std::isfinite(out_grad[1]) && std::isfinite(out_grad[2]);
}

bool sample_field_only(const Array& field, const Geometry& g, const Vec& p, double& out_val) noexcept {
    Vec grad{};
    return sample_field_grad(field, g, p, out_val, grad);
}

// Compute smooth vertex normals with component-consistent field gradient orientation.
std::vector<Vec> compute_smooth_normals(const Mesh& mesh, std::size_t smooth_passes,
                                        const Array* field = nullptr,
                                        const Geometry* field_geo = nullptr) {
    const std::size_t nv = mesh.vertices.size();
    std::vector<Vec> normals(nv, {0.0, 0.0, 0.0});
    for (const auto& f : mesh.faces) {
        const Vec fn = cross(sub(mesh.vertices[f[1]], mesh.vertices[f[0]]),
                             sub(mesh.vertices[f[2]], mesh.vertices[f[0]]));
        for (std::size_t k = 0; k < 3; ++k) {
            normals[f[k]] = add(normals[f[k]], fn);
        }
    }
    for (std::size_t i = 0; i < nv; ++i) {
        normals[i] = normalize_or(normals[i], {0.0, 0.0, 1.0});
    }
    if (field && field_geo && nv > 0) {
        std::vector<std::size_t> parent(nv);
        std::iota(parent.begin(), parent.end(), std::size_t{0});
        auto find_root = [&](std::size_t x) {
            while (parent[x] != x) {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            return x;
        };
        auto unite = [&](std::size_t a, std::size_t b) {
            a = find_root(a);
            b = find_root(b);
            if (a != b) parent[b] = a;
        };
        for (const auto& f : mesh.faces) {
            unite(f[0], f[1]);
            unite(f[0], f[2]);
        }
        std::vector<double> comp_vote(nv, 0.0);
        for (std::size_t i = 0; i < nv; ++i) {
            double val = 0.0;
            Vec g{};
            if (sample_field_grad(*field, *field_geo, mesh.vertices[i], val, g) && norm2(g) > 1e-24) {
                const Vec gu = normalize_or(g, normals[i]);
                comp_vote[find_root(i)] += dot(normals[i], gu);
            }
        }
        for (std::size_t i = 0; i < nv; ++i) {
            if (comp_vote[find_root(i)] < 0.0) normals[i] = scale(normals[i], -1.0);
        }
    }
    if (smooth_passes == 0 || nv == 0) return normals;

    std::vector<std::size_t> nbr_ptr(nv + 1, 0);
    std::vector<std::array<std::size_t, 2>> pairs;
    pairs.reserve(mesh.faces.size() * 6);
    for (const auto& f : mesh.faces) {
        for (int k = 0; k < 3; ++k) {
            const std::size_t a = f[k];
            const std::size_t b = f[(k + 1) % 3];
            pairs.push_back({a, b});
            pairs.push_back({b, a});
        }
    }
    std::sort(pairs.begin(), pairs.end());
    pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
    for (const auto& e : pairs) ++nbr_ptr[e[0] + 1];
    for (std::size_t i = 0; i < nv; ++i) nbr_ptr[i + 1] += nbr_ptr[i];
    std::vector<std::uint32_t> nbr_idx(pairs.size());
    for (std::size_t i = 0; i < pairs.size(); ++i) nbr_idx[i] = static_cast<std::uint32_t>(pairs[i][1]);

    std::vector<Vec> next(nv);
    for (std::size_t pass = 0; pass < smooth_passes; ++pass) {
        for (std::size_t i = 0; i < nv; ++i) {
            Vec sum = scale(normals[i], 2.0);
            const std::size_t b = nbr_ptr[i], e = nbr_ptr[i + 1];
            for (std::size_t p = b; p < e; ++p) {
                const Vec& nb = normals[nbr_idx[p]];
                if (dot(nb, normals[i]) > 0.0) sum = add(sum, nb);
            }
            next[i] = normalize_or(sum, normals[i]);
        }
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

// Per-thread 32^3 brick sampler supporting resident Arrays and disk ArrayReader.
class BrickSampler {
public:
    BrickSampler(const Array* resident, const Path& path, const Geometry& geo)
        : resident_(resident), path_(path), geo_(geo) {
        if (resident_) {
            shape_ = {resident_->shape[0], resident_->shape[1], resident_->shape[2]};
            valid_ = true;
        } else if (!path_.empty()) {
            const auto dims = array_shape(path_);
            require_arg(dims.size() == 3, "evidence volume must be rank-3 ZYX");
            shape_ = {dims[0], dims[1], dims[2]};
            valid_ = true;
        }
    }

    bool valid() const noexcept { return valid_; }
    const Geometry& geometry() const noexcept { return geo_; }
    const Shape& shape() const noexcept { return shape_; }

    struct ReaderState {
        std::unique_ptr<ArrayReader> reader;
        static constexpr std::size_t kBrick = 32;
        static constexpr std::size_t kMaxBricks = 128;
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
        struct Brick {
            Key key;
            std::size_t sz, sy, sx;
            std::vector<double> data;
        };
        std::list<Brick> lru;
        std::unordered_map<Key, std::list<Brick>::iterator, KeyHash> map;

        double read_voxel(const Path& p, const Shape& shape, std::size_t z, std::size_t y, std::size_t x) {
            if (!reader) reader = std::make_unique<ArrayReader>(p);
            const Key key{z / kBrick, y / kBrick, x / kBrick};
            auto it = map.find(key);
            if (it == map.end()) {
                if (lru.size() >= kMaxBricks) {
                    map.erase(lru.back().key);
                    lru.pop_back();
                }
                const std::size_t z0 = key.bz * kBrick;
                const std::size_t y0 = key.by * kBrick;
                const std::size_t x0 = key.bx * kBrick;
                const std::size_t z1 = std::min(z0 + kBrick, shape[0]);
                const std::size_t y1 = std::min(y0 + kBrick, shape[1]);
                const std::size_t x1 = std::min(x0 + kBrick, shape[2]);
                Array arr = reader->crop(Shape{z0, y0, x0}, Shape{z1, y1, x1});
                lru.push_front(Brick{key, z1 - z0, y1 - y0, x1 - x0, std::move(arr.data)});
                it = map.emplace(key, lru.begin()).first;
            } else if (it->second != lru.begin()) {
                lru.splice(lru.begin(), lru, it->second);
            }
            const Brick& br = *it->second;
            const std::size_t lz = z - key.bz * kBrick;
            const std::size_t ly = y - key.by * kBrick;
            const std::size_t lx = x - key.bx * kBrick;
            return br.data[(lz * br.sy + ly) * br.sx + lx];
        }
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
        const std::size_t ix = std::min(static_cast<std::size_t>(std::floor(fx)), shape_[2] - 2);
        const std::size_t iy = std::min(static_cast<std::size_t>(std::floor(fy)), shape_[1] - 2);
        const std::size_t iz = std::min(static_cast<std::size_t>(std::floor(fz)), shape_[0] - 2);
        const double u = fx - static_cast<double>(ix);
        const double v = fy - static_cast<double>(iy);
        const double w = fz - static_cast<double>(iz);
        std::array<double, 8> c{};
        if (resident_) {
            const std::size_t ny = shape_[1];
            const std::size_t nx = shape_[2];
            for (std::size_t dz = 0; dz < 2; ++dz) {
                for (std::size_t dy = 0; dy < 2; ++dy) {
                    const std::size_t row = ((iz + dz) * ny + (iy + dy)) * nx + ix;
                    c[dz * 4 + dy * 2 + 0] = resident_->data[row];
                    c[dz * 4 + dy * 2 + 1] = resident_->data[row + 1];
                }
            }
        } else {
            for (std::size_t dz = 0; dz < 2; ++dz) {
                for (std::size_t dy = 0; dy < 2; ++dy) {
                    for (std::size_t dx = 0; dx < 2; ++dx) {
                        c[dz * 4 + dy * 2 + dx] = state.read_voxel(path_, shape_, iz + dz, iy + dy, ix + dx);
                    }
                }
            }
        }
        for (double val : c) if (!std::isfinite(val)) return false;
        out_val = trilinear_eval(c, u, v, w);
        return std::isfinite(out_val);
    }

private:
    const Array* resident_ = nullptr;
    Path path_;
    Geometry geo_;
    Shape shape_{};
    bool valid_ = false;
};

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
                                             const std::vector<int>& comp_edges,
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
    struct Rec { std::uint64_t key; std::size_t fi; int off; };
    std::vector<Rec> recs;
    recs.reserve(nf * 3);
    for (std::size_t fi = 0; fi < nf; ++fi) {
        const auto& f = m.faces[fi];
        for (int j = 0; j < 3; ++j) {
            const std::size_t a = f[j], b = f[(j + 1) % 3];
            if (a >= nv || b >= nv || a == b) return false;
            const std::size_t u = std::min(a, b), v = std::max(a, b);
            recs.push_back({(static_cast<std::uint64_t>(u) << 32) | static_cast<std::uint64_t>(v), fi, j});
        }
    }
    std::sort(recs.begin(), recs.end(), [](const Rec& a, const Rec& b) {
        return a.key < b.key || (a.key == b.key && a.fi < b.fi);
    });
    std::vector<std::size_t> parent(nf * 3);
    std::iota(parent.begin(), parent.end(), std::size_t{0});
    auto find = [&](std::size_t x) {
        while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
        return x;
    };
    auto unite = [&](std::size_t a, std::size_t b) {
        a = find(a); b = find(b);
        if (a != b) parent[b] = a;
    };
    std::size_t unique_edges = 0;
    std::size_t boundary_edges = 0;
    for (std::size_t i = 0; i < recs.size();) {
        std::size_t j = i + 1;
        while (j < recs.size() && recs[j].key == recs[i].key) ++j;
        const std::size_t count = j - i;
        if (count > 2) return false;
        if (count == 1) {
            ++boundary_edges;
        } else {
            const auto& r0 = recs[i];
            const auto& r1 = recs[i + 1];
            const auto& f0 = m.faces[r0.fi];
            const auto& f1 = m.faces[r1.fi];
            if (f0[r0.off] != f1[(r1.off + 1) % 3]) return false;
            if (f0[(r0.off + 2) % 3] == f1[(r1.off + 2) % 3]) return false;
            unite(r0.fi * 3 + r0.off, r1.fi * 3 + (r1.off + 1) % 3);
            unite(r0.fi * 3 + (r0.off + 1) % 3, r1.fi * 3 + r1.off);
        }
        ++unique_edges;
        i = j;
    }
    std::vector<std::size_t> fan(nv, kAbsentSz);
    for (std::size_t i = 0; i < nf * 3; ++i) {
        const std::size_t v = m.faces[i / 3][i % 3];
        const std::size_t r = find(i);
        if (fan[v] == kAbsentSz) fan[v] = r;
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
                           std::vector<double>* support, std::size_t max_vertices = 0) {
    const std::size_t nf = mesh.faces.size();
    if (nf == 0) return;
    const std::size_t orig_nv = mesh.vertices.size();
    require(!normals || normals->size() == orig_nv,
            "normals size must match vertex count in split_bowtie_vertices");
    require(!support || support->size() == orig_nv,
            "support size must match vertex count in split_bowtie_vertices");
    struct CornerEdge { std::uint64_t key; std::size_t corner; };
    std::vector<CornerEdge> ce;
    ce.reserve(nf * 3);
    for (std::size_t fi = 0; fi < nf; ++fi) {
        const auto& f = mesh.faces[fi];
        for (std::size_t j = 0; j < 3; ++j) {
            const std::size_t u = std::min(f[j], f[(j + 1) % 3]);
            const std::size_t v = std::max(f[j], f[(j + 1) % 3]);
            ce.push_back({(static_cast<std::uint64_t>(u) << 32) | static_cast<std::uint64_t>(v),
                          fi * 3 + j});
        }
    }
    std::sort(ce.begin(), ce.end(), [](const CornerEdge& a, const CornerEdge& b) {
        return a.key < b.key || (a.key == b.key && a.corner < b.corner);
    });
    std::vector<std::size_t> parent(nf * 3);
    std::iota(parent.begin(), parent.end(), std::size_t{0});
    auto find = [&](std::size_t x) {
        while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
        return x;
    };
    auto unite = [&](std::size_t a, std::size_t b) {
        a = find(a); b = find(b);
        if (a != b) parent[b] = a;
    };
    for (std::size_t i = 0; i < ce.size();) {
        std::size_t j = i + 1;
        while (j < ce.size() && ce[j].key == ce[i].key) ++j;
        if (j - i == 2) {
            const std::size_t c0 = ce[i].corner;
            const std::size_t c1 = ce[i + 1].corner;
            const std::size_t f0 = c0 / 3, o0 = c0 % 3;
            const std::size_t f1 = c1 / 3, o1 = c1 % 3;
            if (mesh.faces[f0][o0] == mesh.faces[f1][(o1 + 1) % 3]) {
                unite(c0, f1 * 3 + (o1 + 1) % 3);
                unite(f0 * 3 + (o0 + 1) % 3, c1);
            }
        }
        i = j;
    }
    std::vector<std::size_t> first_root(orig_nv, kAbsentSz);
    std::map<std::pair<std::size_t, std::size_t>, std::size_t> extra_vid;
    for (std::size_t ci = 0; ci < nf * 3; ++ci) {
        std::size_t& vref = mesh.faces[ci / 3][ci % 3];
        const std::size_t v = vref;
        const std::size_t r = find(ci);
        if (first_root[v] == kAbsentSz) {
            first_root[v] = r;
        } else if (first_root[v] != r) {
            const std::pair<std::size_t, std::size_t> vr_key{v, r};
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
                      const std::vector<UV>& du) noexcept {
    double t_max = 1.0;
    for (const auto& t : tris) {
        const auto [i0, i1, i2] = t.face;
        const double e1x = uv[i1][0] - uv[i0][0];
        const double e1y = uv[i1][1] - uv[i0][1];
        const double e2x = uv[i2][0] - uv[i0][0];
        const double e2y = uv[i2][1] - uv[i0][1];
        const double d1x = du[i1][0] - du[i0][0];
        const double d1y = du[i1][1] - du[i0][1];
        const double d2x = du[i2][0] - du[i0][0];
        const double d2y = du[i2][1] - du[i0][1];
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
}

bool solve_convex_lens_tutte(const Disk& d, std::vector<UV>& uv) {
    const Mesh& m = d.mesh;
    const std::size_t nv = m.vertices.size();
    const auto& ring = d.boundary;
    const std::size_t b_cnt = ring.size();
    if (b_cnt < 3 || nv == 0) return false;

    std::vector<std::vector<std::size_t>> adj(nv);
    for (const auto& f : m.faces) {
        for (int k = 0; k < 3; ++k) {
            adj[f[k]].push_back(f[(k + 1) % 3]);
            adj[f[(k + 1) % 3]].push_back(f[k]);
        }
    }
    for (auto& a : adj) {
        std::sort(a.begin(), a.end());
        a.erase(std::unique(a.begin(), a.end()), a.end());
    }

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

    std::vector<std::uint8_t> fixed(nv, 0);
    uv.assign(nv, {0.0, 0.0});
    const double alpha = kPi / 3.0;
    const double ca = std::cos(alpha);
    const double R = static_cast<double>(std::max(n_bot, n_top));
    for (std::size_t k = 0; k < n_bot; ++k) {
        const double t = static_cast<double>(k) / static_cast<double>(n_bot);
        const double ang = (2.0 * t - 1.0) * alpha;
        const std::size_t vi = ring[(b0 + k) % b_cnt];
        fixed[vi] = 1;
        uv[vi] = {R * std::sin(ang), -R * (std::cos(ang) - ca)};
    }
    for (std::size_t k = 0; k < n_top; ++k) {
        const double t = static_cast<double>(k) / static_cast<double>(n_top);
        const double ang = (1.0 - 2.0 * t) * alpha;
        const std::size_t vi = ring[(b1 + k) % b_cnt];
        fixed[vi] = 1;
        uv[vi] = {R * std::sin(ang), R * (std::cos(ang) - ca)};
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
                    r0[fi] += uv[j][0];
                    r1[fi] += uv[j][1];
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
                for (std::size_t fi = 0; fi < nf_v; ++fi) uv[fverts[fi]] = {s0[fi], s1[fi]};
                for (int ref = 0; ref < 2; ++ref) {
                    for (std::size_t fi = 0; fi < nf_v; ++fi) {
                        const std::size_t i = fverts[fi];
                        const double deg = static_cast<double>(adj[i].size());
                        double ru = -deg * uv[i][0];
                        double rv = -deg * uv[i][1];
                        for (std::size_t j : adj[i]) {
                            ru += uv[j][0];
                            rv += uv[j][1];
                        }
                        r0[fi] = ru;
                        r1[fi] = rv;
                    }
                    chol.solve2_into(r0, r1, s0, s1);
                    for (std::size_t fi = 0; fi < nf_v; ++fi) {
                        uv[fverts[fi]][0] += s0[fi];
                        uv[fverts[fi]][1] += s1[fi];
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
            (void)amg.solve(r0, s0, 1e-9, 400);
            (void)amg.solve(r1, s1, 1e-9, 400);
            for (std::size_t fi = 0; fi < nf_v; ++fi) uv[fverts[fi]] = {s0[fi], s1[fi]};
        }
    }
    for (const auto& p : uv) {
        if (!std::isfinite(p[0]) || !std::isfinite(p[1])) return false;
    }
    return true;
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

PeakEstimate scan_normal_profile(const Vec& p0, const Vec& n,
                                 double s_lo, double s_hi, double ds,
                                 const BrickSampler& ct, BrickSampler::ReaderState& ct_state,
                                 const BrickSampler& prob, BrickSampler::ReaderState& prob_state,
                                 const SheetLockOptions& opt) {
    PeakEstimate est;
    if (s_hi - s_lo < ds * 0.5 || (!ct.valid() && !prob.valid())) return est;
    const int k_lo = static_cast<int>(std::ceil(s_lo / ds - 1e-9));
    const int k_hi = static_cast<int>(std::floor(s_hi / ds + 1e-9));
    const int m = k_hi - k_lo + 1;
    if (m < 3) return est;

    std::vector<double> s_vals(static_cast<std::size_t>(m));
    std::vector<double> ct_raw(static_cast<std::size_t>(m), 0.0);
    std::vector<double> pr_raw(static_cast<std::size_t>(m), 0.0);
    std::vector<std::uint8_t> ct_ok(static_cast<std::size_t>(m), 0);
    std::vector<std::uint8_t> pr_ok(static_cast<std::size_t>(m), 0);
    std::size_t n_ct = 0, n_pr = 0;
    for (int i = 0; i < m; ++i) {
        const double s = std::clamp(static_cast<double>(k_lo + i) * ds, s_lo, s_hi);
        s_vals[static_cast<std::size_t>(i)] = s;
        const Vec q = add(p0, scale(n, s));
        if (ct.valid() && opt.ct_weight > 0.0) {
            double v = 0.0;
            if (ct.sample(q, ct_state, v)) {
                ct_raw[static_cast<std::size_t>(i)] = v;
                ct_ok[static_cast<std::size_t>(i)] = 1;
                ++n_ct;
            }
        }
        if (prob.valid() && opt.prob_weight > 0.0) {
            double v = 0.0;
            if (prob.sample(q, prob_state, v)) {
                pr_raw[static_cast<std::size_t>(i)] = v;
                pr_ok[static_cast<std::size_t>(i)] = 1;
                ++n_pr;
            }
        }
    }
    const bool use_ct = n_ct >= 3;
    const bool use_pr = n_pr >= 3;
    if (!use_ct && !use_pr) return est;

    const double inv_2sig2 = 0.5 / std::max(opt.ct_sigma_um * opt.ct_sigma_um, 1e-6);
    // Truncated-interval Gaussian normalized cross-correlation (zero boundary bias).
    auto gaussian_ncc = [&](const std::vector<double>& raw, const std::vector<std::uint8_t>& ok,
                            double min_range, bool& out_valid) {
        std::vector<double> ncc(static_cast<std::size_t>(m), std::numeric_limits<double>::quiet_NaN());
        out_valid = false;
        double sum_r = 0.0;
        double r_min = std::numeric_limits<double>::infinity();
        double r_max = -std::numeric_limits<double>::infinity();
        std::size_t cnt = 0;
        for (int j = 0; j < m; ++j) {
            const std::size_t uj = static_cast<std::size_t>(j);
            if (!ok[uj]) continue;
            sum_r += raw[uj];
            r_min = std::min(r_min, raw[uj]);
            r_max = std::max(r_max, raw[uj]);
            ++cnt;
        }
        if (cnt < 3 || !(r_max - r_min > min_range)) return ncc;
        const double mean_r = sum_r / static_cast<double>(cnt);
        double rr = 0.0;
        for (int j = 0; j < m; ++j) {
            const std::size_t uj = static_cast<std::size_t>(j);
            if (!ok[uj]) continue;
            const double rc = raw[uj] - mean_r;
            rr += rc * rc;
        }
        if (!(rr > 1e-24)) return ncc;
        const double inv_norm_r = 1.0 / std::sqrt(rr);

        std::vector<double> tmpl(static_cast<std::size_t>(m), 0.0);
        for (int i = 0; i < m; ++i) {
            const std::size_t ui = static_cast<std::size_t>(i);
            if (!ok[ui]) continue;
            double sum_t = 0.0;
            for (int j = 0; j < m; ++j) {
                const std::size_t uj = static_cast<std::size_t>(j);
                if (!ok[uj]) continue;
                const double d = s_vals[uj] - s_vals[ui];
                const double t = std::exp(-d * d * inv_2sig2);
                tmpl[uj] = t;
                sum_t += t;
            }
            const double mean_t = sum_t / static_cast<double>(cnt);
            double rt = 0.0, tt = 0.0;
            for (int j = 0; j < m; ++j) {
                const std::size_t uj = static_cast<std::size_t>(j);
                if (!ok[uj]) continue;
                const double tc = tmpl[uj] - mean_t;
                rt += (raw[uj] - mean_r) * tc;
                tt += tc * tc;
            }
            if (tt > 1e-24) {
                ncc[ui] = (rt * inv_norm_r) / std::sqrt(tt);
                out_valid = true;
            }
        }
        return ncc;
    };

    double ct_abs_max = 0.0;
    for (int j = 0; j < m; ++j) {
        if (ct_ok[static_cast<std::size_t>(j)])
            ct_abs_max = std::max(ct_abs_max, std::abs(ct_raw[static_cast<std::size_t>(j)]));
    }
    bool ct_has_contrast = false;
    bool pr_has_contrast = false;
    std::vector<double> ct_sm = use_ct
        ? gaussian_ncc(ct_raw, ct_ok, 1e-6 * (ct_abs_max + 1.0), ct_has_contrast)
        : std::vector<double>{};
    std::vector<double> pr_sm = use_pr
        ? gaussian_ncc(pr_raw, pr_ok, 1e-6, pr_has_contrast)
        : std::vector<double>{};
    if (!ct_has_contrast && !pr_has_contrast) return est;

    std::vector<double> score(static_cast<std::size_t>(m), -std::numeric_limits<double>::infinity());
    int best = -1;
    double best_val = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < m; ++i) {
        const std::size_t ui = static_cast<std::size_t>(i);
        double sc = 0.0, ws = 0.0;
        if (ct_has_contrast && std::isfinite(ct_sm[ui])) {
            sc += opt.ct_weight * ct_sm[ui];
            ws += opt.ct_weight;
        }
        if (pr_has_contrast && std::isfinite(pr_sm[ui])) {
            sc += opt.prob_weight * pr_sm[ui];
            ws += opt.prob_weight;
        }
        if (ws > 0.0) {
            score[ui] = sc / ws;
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

std::vector<FibrePolyline> read_spzfibr1(const Path& path, const Geometry& ct_geometry,
                                         const std::string& family, std::size_t max_fibres) {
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
    std::vector<float> buf;
    while (out.size() < max_fibres) {
        std::uint8_t fam = 0;
        if (!in.read(reinterpret_cast<char*>(&fam), 1)) break;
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
        for (std::size_t i = 0; i < n; ++i) {
            const double vx = static_cast<double>(buf[i * 3 + 0]);
            const double vy = static_cast<double>(buf[i * 3 + 1]);
            const double vz = static_cast<double>(buf[i * 3 + 2]);
            require(std::isfinite(vx) && std::isfinite(vy) && std::isfinite(vz),
                    "nonfinite coordinate in SPZFIBR1");
            line.points_um[i] = {
                ct_geometry.origin[0] + vx * ct_geometry.spacing[0],
                ct_geometry.origin[1] + vy * ct_geometry.spacing[1],
                ct_geometry.origin[2] + vz * ct_geometry.spacing[2],
            };
        }
        out.push_back(std::move(line));
    }
    return out;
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

    std::vector<ActiveCell> active;
    std::unordered_map<CellKey, std::size_t, CellKeyHash> active_map;
    std::vector<Vec> raw_verts;
    std::vector<double> raw_support;

    auto process_cell_level = [&](std::size_t ix, std::size_t iy, std::size_t iz,
                                  std::size_t cid, std::int64_t k_tag,
                                  const std::array<double, 8>& fvals,
                                  const std::array<double, 8>& mvals) {
        int pos_mask = 0;
        for (int c = 0; c < 8; ++c) {
            if (fvals[static_cast<std::size_t>(c)] >= 0.0) pos_mask |= (1 << c);
        }
        if (pos_mask == 0 || pos_mask == 255) return;

        std::array<std::uint8_t, 12> crosses{};
        for (int e = 0; e < 12; ++e) {
            const int a = kCubeEdges[e][0];
            const int b = kCubeEdges[e][1];
            if ((fvals[static_cast<std::size_t>(a)] >= 0.0) !=
                (fvals[static_cast<std::size_t>(b)] >= 0.0)) {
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
                    // Connect c00 and c11; isolate c10 and c01.
                    uf.unite(fd.edges[0], fd.edges[1]);
                    uf.unite(fd.edges[2], fd.edges[3]);
                } else {
                    // Connect c10 and c01; isolate c00 and c11.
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
        std::array<std::vector<int>, 12> root_edges;
        for (int e = 0; e < 12; ++e) {
            if (!crosses[static_cast<std::size_t>(e)]) continue;
            root_edges[static_cast<std::size_t>(uf.find(e))].push_back(e);
        }
        for (int r = 0; r < 12; ++r) {
            if (root_edges[static_cast<std::size_t>(r)].empty()) continue;
            require(raw_verts.size() < opt.max_vertices,
                    "Surface Nets vertex count exceeds max_vertices");
            const auto u = place_component_vertex(fvals, root_edges[static_cast<std::size_t>(r)],
                                                  opt.newton_steps);
            const Vec world{
                geometry.origin[0] + (static_cast<double>(ix) + u[0]) * geometry.spacing[0],
                geometry.origin[1] + (static_cast<double>(iy) + u[1]) * geometry.spacing[1],
                geometry.origin[2] + (static_cast<double>(iz) + u[2]) * geometry.spacing[2],
            };
            const double sup = has_mask ? trilinear_eval(mvals, u[0], u[1], u[2]) : 1.0;
            root_to_vid[static_cast<std::size_t>(r)] = static_cast<std::uint32_t>(raw_verts.size());
            raw_verts.push_back(world);
            raw_support.push_back(std::clamp(sup, 0.0, 1.0));
        }
        for (int e = 0; e < 12; ++e) {
            if (!crosses[static_cast<std::size_t>(e)]) continue;
            entry.edge_vert[static_cast<std::size_t>(e)] =
                root_to_vid[static_cast<std::size_t>(uf.find(e))];
        }
        const std::size_t pos = active.size();
        active.push_back(entry);
        active_map.emplace(CellKey{cid, k_tag}, pos);
    };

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
                            const double m = has_mask ? mask.data[idx] : 1.0;
                            if (opt.require_mask && !(m > 0.0)) { ok = false; break; }
                            const double w = src_field.data[idx];
                            if (!std::isfinite(w)) { ok = false; break; }
                            wvals[c] = w;
                            mvals[c] = (m > 0.0) ? 1.0 : 0.0;
                            cpos[c] = node_pos(ix + dx, iy + dy, iz + dz);
                        }
                    }
                }
                if (!ok) continue;
                const std::size_t cid = cell_index(ix, iy, iz);
                if (!use_turn) {
                    std::array<double, 8> fvals{};
                    for (int c = 0; c < 8; ++c) fvals[static_cast<std::size_t>(c)] = wvals[c] - single_level;
                    process_cell_level(ix, iy, iz, cid, 0, fvals, mvals);
                } else if (!multi_turn) {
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
                                const double t = wvals[c] / turn_step - static_cast<double>(opt.turn->h) * (ang / kTau);
                                fvals[c] = t - single_level;
                            }
                        }
                    }
                    if (cell_ok) process_cell_level(ix, iy, iz, cid, 0, fvals, mvals);
                } else {
                    // Multi-turn branch-cut-free continuous unwrap relative to corner 0.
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
                    const std::int64_t ka = std::max(k_lo, static_cast<std::int64_t>(std::floor(t_min - phase_off)));
                    const std::int64_t kb = std::min(k_hi, static_cast<std::int64_t>(std::ceil(t_max - phase_off)));
                    for (std::int64_t k = ka; k <= kb; ++k) {
                        const double lv = static_cast<double>(k) + phase_off;
                        std::array<double, 8> fvals{};
                        for (std::size_t c = 0; c < 8; ++c) fvals[c] = tvals[c] - lv;
                        process_cell_level(ix, iy, iz, cid, k, fvals, mvals);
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
        const std::uint32_t u = std::min(a, b);
        const std::uint32_t v = std::max(a, b);
        return (static_cast<std::uint64_t>(u) << 32) | static_cast<std::uint64_t>(v);
    };
    std::vector<DualQuad> quads;
    quads.reserve(active.size());

    auto try_edge = [&](const ActiveCell& ac0,
                        std::size_t c0x, std::size_t c0y, std::size_t c0z, int e0,
                        std::size_t c1x, std::size_t c1y, std::size_t c1z, int e1,
                        std::size_t c2x, std::size_t c2y, std::size_t c2z, int e2,
                        std::size_t c3x, std::size_t c3y, std::size_t c3z, int e3,
                        const Vec& p0, const Vec& p1) {
        const std::uint32_t v0 = ac0.edge_vert[static_cast<std::size_t>(e0)];
        if (v0 == kAbsent32) return;
        const std::size_t cid1 = cell_index(c1x, c1y, c1z);
        const std::size_t cid2 = cell_index(c2x, c2y, c2z);
        const std::size_t cid3 = cell_index(c3x, c3y, c3z);
        std::int64_t k1 = ac0.k, k2 = ac0.k, k3 = ac0.k;
        if (multi_turn) {
            const double th0 = cell_theta_local_at(c0x, c0y, c0z, p0);
            const std::int64_t m1 = std::llround((th0 - cell_theta_local_at(c1x, c1y, c1z, p0)) / kTau);
            const std::int64_t m2 = std::llround((th0 - cell_theta_local_at(c2x, c2y, c2z, p0)) / kTau);
            const std::int64_t m3 = std::llround((th0 - cell_theta_local_at(c3x, c3y, c3z, p0)) / kTau);
            k1 = ac0.k + static_cast<std::int64_t>(opt.turn->h) * m1;
            k2 = ac0.k + static_cast<std::int64_t>(opt.turn->h) * m2;
            k3 = ac0.k + static_cast<std::int64_t>(opt.turn->h) * m3;
        }
        const auto it1 = active_map.find(CellKey{cid1, k1});
        const auto it2 = active_map.find(CellKey{cid2, k2});
        const auto it3 = active_map.find(CellKey{cid3, k3});
        if (it1 == active_map.end() || it2 == active_map.end() || it3 == active_map.end()) return;
        const ActiveCell& ac1 = active[it1->second];
        const ActiveCell& ac2 = active[it2->second];
        const ActiveCell& ac3 = active[it3->second];
        const std::uint32_t v1 = ac1.edge_vert[static_cast<std::size_t>(e1)];
        const std::uint32_t v2 = ac2.edge_vert[static_cast<std::size_t>(e2)];
        const std::uint32_t v3 = ac3.edge_vert[static_cast<std::size_t>(e3)];
        if (v1 == kAbsent32 || v2 == kAbsent32 || v3 == kAbsent32) return;

        // Compute sign of edge endpoints in C0's chart so quad normal points toward +grad W.
        const std::size_t ix0 = static_cast<std::size_t>(std::llround((p0[0] - geometry.origin[0]) / geometry.spacing[0]));
        const std::size_t iy0 = static_cast<std::size_t>(std::llround((p0[1] - geometry.origin[1]) / geometry.spacing[1]));
        const std::size_t iz0 = static_cast<std::size_t>(std::llround((p0[2] - geometry.origin[2]) / geometry.spacing[2]));
        const std::size_t ix1 = static_cast<std::size_t>(std::llround((p1[0] - geometry.origin[0]) / geometry.spacing[0]));
        const std::size_t iy1 = static_cast<std::size_t>(std::llround((p1[1] - geometry.origin[1]) / geometry.spacing[1]));
        const std::size_t iz1 = static_cast<std::size_t>(std::llround((p1[2] - geometry.origin[2]) / geometry.spacing[2]));
        double f0 = src_field.data[(iz0 * ny + iy0) * nx + ix0];
        double f1 = src_field.data[(iz1 * ny + iy1) * nx + ix1];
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
        quads.push_back(q);
    };

    for (const auto& ac : active) {
        const std::size_t cid = ac.cell;
        const std::size_t cix = cid % cx_n;
        const std::size_t ciy = (cid / cx_n) % cy_n;
        const std::size_t ciz = cid / (cx_n * cy_n);
        // Canonical X edge: local edge 3 (gx=cix, gy=ciy+1, gz=ciz+1)
        if (ac.edge_vert[3] != kAbsent32 && ciy + 1 < cy_n && ciz + 1 < cz_n) {
            try_edge(ac,
                     cix, ciy, ciz, 3,
                     cix, ciy + 1, ciz, 2,
                     cix, ciy + 1, ciz + 1, 0,
                     cix, ciy, ciz + 1, 1,
                     node_pos(cix, ciy + 1, ciz + 1),
                     node_pos(cix + 1, ciy + 1, ciz + 1));
        }
        // Canonical Y edge: local edge 7 (gx=cix+1, gy=ciy, gz=ciz+1)
        if (ac.edge_vert[7] != kAbsent32 && cix + 1 < cx_n && ciz + 1 < cz_n) {
            try_edge(ac,
                     cix, ciy, ciz, 7,
                     cix, ciy, ciz + 1, 5,
                     cix + 1, ciy, ciz + 1, 4,
                     cix + 1, ciy, ciz, 6,
                     node_pos(cix + 1, ciy, ciz + 1),
                     node_pos(cix + 1, ciy + 1, ciz + 1));
        }
        // Canonical Z edge: local edge 11 (gx=cix+1, gy=ciy+1, gz=ciz)
        if (ac.edge_vert[11] != kAbsent32 && cix + 1 < cx_n && ciy + 1 < cy_n) {
            try_edge(ac,
                     cix, ciy, ciz, 11,
                     cix + 1, ciy, ciz, 10,
                     cix + 1, ciy + 1, ciz, 8,
                     cix, ciy + 1, ciz, 9,
                     node_pos(cix + 1, ciy + 1, ciz),
                     node_pos(cix + 1, ciy + 1, ciz + 1));
        }
    }

    require(!quads.empty(), "Surface Nets extracted an empty surface");

    // Detect parallel dual edges produced when adjacent cells collapse both contour arcs of a saddle face.
    std::unordered_map<std::uint64_t, std::vector<std::pair<std::size_t, int>>> edge_inc;
    edge_inc.reserve(quads.size() * 2);
    for (std::size_t qi = 0; qi < quads.size(); ++qi) {
        const auto& q = quads[qi];
        for (int s = 0; s < 4; ++s) {
            const std::uint32_t va = q.v[static_cast<std::size_t>(s)];
            const std::uint32_t vb = q.v[static_cast<std::size_t>((s + 1) & 3)];
            edge_inc[edge_key64(va, vb)].emplace_back(qi, s);
        }
    }

    std::vector<std::array<std::uint32_t, 4>> split_mid(
        quads.size(), {kAbsent32, kAbsent32, kAbsent32, kAbsent32});
    std::unordered_set<std::uint64_t> used_edges;
    used_edges.reserve(edge_inc.size() + quads.size());
    for (const auto& [ekey, inc] : edge_inc) {
        const bool mismatch_2 = (inc.size() == 2) &&
            (quads[inc[0].first].arc_id[static_cast<std::size_t>(inc[0].second)] !=
             quads[inc[1].first].arc_id[static_cast<std::size_t>(inc[1].second)]);
        if (inc.size() <= 2 && !mismatch_2) {
            used_edges.insert(ekey);
            continue;
        }
        const std::uint32_t ea = static_cast<std::uint32_t>(ekey >> 32);
        const std::uint32_t eb = static_cast<std::uint32_t>(ekey & 0xffff'ffffu);
        for (std::uint8_t aid = 0; aid < 2; ++aid) {
            Vec sum_p{0.0, 0.0, 0.0};
            std::size_t cnt = 0;
            for (const auto& [qi, s] : inc) {
                if (quads[qi].arc_id[static_cast<std::size_t>(s)] != aid) continue;
                sum_p = add(sum_p, quads[qi].edge_cross);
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
            for (const auto& [qi, s] : inc) {
                if (quads[qi].arc_id[static_cast<std::size_t>(s)] != aid) continue;
                split_mid[qi][static_cast<std::size_t>(s)] = m_vid;
            }
        }
    }

    auto tri_ok = [&](std::uint32_t a, std::uint32_t b, std::uint32_t c) noexcept -> bool {
        if (a == b || b == c || c == a) return false;
        const Vec cr = cross(sub(raw_verts[b], raw_verts[a]), sub(raw_verts[c], raw_verts[a]));
        return norm2(cr) > 1e-30 && std::isfinite(cr[0]) && std::isfinite(cr[1]) && std::isfinite(cr[2]);
    };

    std::vector<Face> raw_faces;
    raw_faces.reserve(quads.size() * 2);
    for (std::size_t qi = 0; qi < quads.size(); ++qi) {
        const auto& q = quads[qi];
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

    require(!raw_faces.empty(), "Surface Nets extracted an empty surface");

    // Compact unreferenced vertices.
    std::vector<std::uint32_t> remap(raw_verts.size(), kAbsent32);
    ExtractedSurface out;
    out.mesh.faces.reserve(raw_faces.size());
    for (const auto& f : raw_faces) {
        Face nf{};
        for (int k = 0; k < 3; ++k) {
            const std::size_t old_v = f[k];
            if (remap[old_v] == kAbsent32) {
                remap[old_v] = static_cast<std::uint32_t>(out.mesh.vertices.size());
                out.mesh.vertices.push_back(raw_verts[old_v]);
                out.observed_support.push_back(raw_support[old_v]);
            }
            nf[k] = remap[old_v];
        }
        out.mesh.faces.push_back(nf);
    }

    // Split any remaining non-manifold vertex fans (bowtie vertices) so every vertex has one fan.
    split_bowtie_vertices(out.mesh, nullptr, &out.observed_support, opt.max_vertices);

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

    out.normals = compute_smooth_normals(out.mesh, opt.normal_smooth_passes, &src_field, &geometry);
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

SheetLockReport lock_mesh_to_sheet(Mesh& mesh, std::vector<Vec>& normals,
                                   const Array& field, const Geometry& field_geometry,
                                   double sheet_step, const SheetEvidence& evidence,
                                   const SheetLockOptions& opt,
                                   const std::optional<TurnOptions>& turn,
                                   std::optional<double> target_level) {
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
    if (!opt.enabled || nv == 0) return report;

    BrickSampler ct(evidence.ct, evidence.ct_path, evidence.ct_geometry);
    BrickSampler prob(evidence.surface_prob, evidence.surface_prob_path, evidence.surface_prob_geometry);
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
    std::vector<double> ct_gain(nv, 0.0);
    const double fibre_r2 = fibre_radius * fibre_radius;

    detail::parallel_chunks(nv, 1024, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
        BrickSampler::ReaderState ct_state, pr_state;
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

            const PeakEstimate pk = scan_normal_profile(p0, n, lo, hi, ds, ct, ct_state, prob, pr_state, opt);
            if (pk.valid) {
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
                if (opt.surface_side == "recto" && !d_v.empty()) {
                    fib_shift = median_inplace(d_v);
                    has_fib = true;
                } else if (opt.surface_side == "verso" && !d_h.empty()) {
                    fib_shift = median_inplace(d_h);
                    has_fib = true;
                } else if (opt.surface_side == "mid") {
                    if (!d_v.empty() && !d_h.empty()) {
                        fib_shift = 0.5 * (median_inplace(d_v) + median_inplace(d_h));
                        has_fib = true;
                    } else if (!d_v.empty()) {
                        fib_shift = median_inplace(d_v);
                        has_fib = true;
                    } else if (!d_h.empty()) {
                        fib_shift = median_inplace(d_h);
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

    // Build unique mesh edges for Huber-IRLS Laplacian smoothing.
    std::vector<std::array<std::size_t, 2>> edges;
    edges.reserve(mesh.faces.size() * 3);
    for (const auto& f : mesh.faces) {
        edges.push_back({std::min(f[0], f[1]), std::max(f[0], f[1])});
        edges.push_back({std::min(f[1], f[2]), std::max(f[1], f[2])});
        edges.push_back({std::min(f[2], f[0]), std::max(f[2], f[0])});
    }
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

    std::vector<double> edge_w(edges.size(), 1.0);
    if (!edges.empty()) {
        double sum_len = 0.0;
        for (std::size_t e = 0; e < edges.size(); ++e) {
            sum_len += std::max(norm(sub(mesh.vertices[edges[e][1]], mesh.vertices[edges[e][0]])), 1e-6);
        }
        const double mean_len = sum_len / static_cast<double>(edges.size());
        for (std::size_t e = 0; e < edges.size(); ++e) {
            const double len = std::max(norm(sub(mesh.vertices[edges[e][1]], mesh.vertices[edges[e][0]])), 1e-6);
            edge_w[e] = std::clamp(mean_len / len, 0.1, 10.0);
        }
    }

    std::vector<double> s_sol(nv, 0.0);
    const std::size_t irls_passes = std::max<std::size_t>(1, opt.irls_iterations);
    detail::SymbolicCholesky sym;
    detail::RealCholesky chol;
    const bool use_direct = try_analyze_direct(sym, nv, edges);
    if (use_direct) chol.prepare(sym);

    detail::SurfaceAggHierarchy sl_hier;
    detail::ScalarSurfaceAmg sl_amg;
    std::vector<std::array<std::size_t, 2>> sl_edge_slots;
    std::vector<double> sl_vals;
    if (!use_direct) {
        sl_hier.build(nv, edges);
        sl_amg.prepare(sl_hier);
        sl_vals.assign(sl_hier.l0_nnz(), 0.0);
        sl_edge_slots.resize(edges.size());
        for (std::size_t e = 0; e < edges.size(); ++e) {
            sl_edge_slots[e] = {sl_hier.l0_slot(edges[e][0], edges[e][1]),
                                sl_hier.l0_slot(edges[e][1], edges[e][0])};
        }
    }

    for (std::size_t it = 0; it < irls_passes; ++it) {
        std::vector<double> rhs(nv, 0.0);
        if (use_direct) {
            chol.clear_values();
            for (std::size_t i = 0; i < nv; ++i) {
                const double w_data = obs_w[i] + opt.anchor_weight;
                chol.add_diagonal(i, w_data);
                rhs[i] = obs_w[i] * target[i];
            }
            for (std::size_t e = 0; e < edges.size(); ++e) {
                const std::size_t a = edges[e][0];
                const std::size_t b = edges[e][1];
                double huber = 1.0;
                if (it > 0 && opt.huber_um > 0.0) {
                    const double diff = std::abs(s_sol[a] - s_sol[b]);
                    if (diff > opt.huber_um) huber = opt.huber_um / diff;
                }
                const double w = opt.smoothness * edge_w[e] * huber;
                chol.add_diagonal(a, w);
                chol.add_diagonal(b, w);
                chol.scatter_symmetric(a, b, -w);
            }
            require(chol.factor(), "sheet-lock Cholesky factorization failed");
            chol.solve_into(rhs, s_sol);
        } else {
            std::fill(sl_vals.begin(), sl_vals.end(), 0.0);
            const auto& dslot = sl_hier.levels[0].diag_slot;
            for (std::size_t i = 0; i < nv; ++i) {
                sl_vals[dslot[i]] = obs_w[i] + opt.anchor_weight;
                rhs[i] = obs_w[i] * target[i];
            }
            for (std::size_t e = 0; e < edges.size(); ++e) {
                const std::size_t a = edges[e][0];
                const std::size_t b = edges[e][1];
                double huber = 1.0;
                if (it > 0 && opt.huber_um > 0.0) {
                    const double diff = std::abs(s_sol[a] - s_sol[b]);
                    if (diff > opt.huber_um) huber = opt.huber_um / diff;
                }
                const double w = opt.smoothness * edge_w[e] * huber;
                sl_vals[dslot[a]] += w;
                sl_vals[dslot[b]] += w;
                if (sl_edge_slots[e][0] != kAbsentSz) sl_vals[sl_edge_slots[e][0]] -= w;
                if (sl_edge_slots[e][1] != kAbsentSz) sl_vals[sl_edge_slots[e][1]] -= w;
            }
            sl_amg.update_values(sl_vals);
            (void)sl_amg.solve(rhs, s_sol, 1e-9, 400);
        }
    }

    const std::vector<Vec> p0_all = mesh.vertices;
    std::vector<Vec> n_all(nv);
    std::vector<double> w0_all(nv, 0.0), th0_all(nv, 0.0), target_bound_all(nv, opt.max_shift_sheets);
    std::vector<std::uint8_t> has_w0(nv, 0);
    std::vector<double> s_applied(nv, 0.0);

    for (std::size_t i = 0; i < nv; ++i) {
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
        if (was_clamped) ++report.vertices_clamped;
        s_applied[i] = clamped_s;
        mesh.vertices[i] = add(p0_all[i], scale(n_all[i], s_applied[i]));
    }

    // Anti-foldover normal & relative-stretch guard: smooth 1-ring around violating faces and damp selectively.
    if ((opt.anti_fold_min_cos > 0.0 || opt.mesh_max_stretch > 0.0) && !mesh.faces.empty()) {
        const std::size_t nf = mesh.faces.size();
        std::vector<Vec> f_n0(nf);
        std::vector<std::uint8_t> f_valid(nf, 0);
        for (std::size_t fi = 0; fi < nf; ++fi) {
            const auto& f = mesh.faces[fi];
            const Vec cr = cross(sub(p0_all[f[1]], p0_all[f[0]]), sub(p0_all[f[2]], p0_all[f[0]]));
            if (norm2(cr) > 1e-24) {
                f_n0[fi] = normalize_or(cr, {0.0, 0.0, 1.0});
                f_valid[fi] = 1;
            }
        }
        std::vector<std::vector<std::size_t>> v_adj(nv);
        for (const auto& e : edges) {
            v_adj[e[0]].push_back(e[1]);
            v_adj[e[1]].push_back(e[0]);
        }
        std::vector<std::uint8_t> bad_v(nv, 0), shrink_v(nv, 0), smooth_v(nv, 0);
        std::vector<double> s_next(nv, 0.0);
        for (int pass = 0; pass < 48; ++pass) {
            std::fill(bad_v.begin(), bad_v.end(), std::uint8_t{0});
            std::fill(shrink_v.begin(), shrink_v.end(), std::uint8_t{0});
            std::size_t n_bad_f = 0;
            for (std::size_t fi = 0; fi < nf; ++fi) {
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
                    ++n_bad_f;
                    bad_v[f[0]] = bad_v[f[1]] = bad_v[f[2]] = 1;
                    if (face_shrink) shrink_v[f[0]] = shrink_v[f[1]] = shrink_v[f[2]] = 1;
                }
            }
            if (n_bad_f == 0) break;
            smooth_v = bad_v;
            for (std::size_t i = 0; i < nv; ++i) {
                if (!bad_v[i]) continue;
                for (std::size_t nb : v_adj[i]) smooth_v[nb] = 1;
            }
            s_next = s_applied;
            for (std::size_t i = 0; i < nv; ++i) {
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
            s_applied.swap(s_next);
            for (std::size_t i = 0; i < nv; ++i) {
                if (smooth_v[i]) mesh.vertices[i] = add(p0_all[i], scale(n_all[i], s_applied[i]));
            }
        }
    }

    std::vector<double> abs_shifts(nv, 0.0);
    double gain_sum = 0.0;
    std::size_t gain_count = 0;
    for (std::size_t i = 0; i < nv; ++i) {
        const double s = s_applied[i];
        abs_shifts[i] = std::abs(s);
        if (has_w0[i]) {
            const double d_rel = std::abs(field_delta_sheets(field, field_geometry, sheet_step,
                                                             w0_all[i], th0_all[i],
                                                             mesh.vertices[i], turn));
            if (std::isfinite(d_rel)) report.max_abs_delta_sheets = std::max(report.max_abs_delta_sheets, d_rel);
            if (target_base) {
                const double d_tgt = std::abs(target_sheet_deviation(field, field_geometry, sheet_step,
                                                                     mesh.vertices[i], *target_base, turn));
                if (std::isfinite(d_tgt)) report.max_abs_delta_sheets = std::max(report.max_abs_delta_sheets, d_tgt);
            }
        }
        if (ct_hit[i]) {
            ++report.vertices_ct_locked;
            gain_sum += ct_gain[i];
            ++gain_count;
        }
        if (fib_hit[i]) ++report.vertices_fibre_locked;
    }

    report.shift_um_median = percentile(abs_shifts, 0.5);
    report.shift_um_p95 = percentile(abs_shifts, 0.95);
    report.shift_um_max = abs_shifts.empty() ? 0.0 : *std::max_element(abs_shifts.begin(), abs_shifts.end());
    report.ct_gain_mean = gain_count > 0 ? gain_sum / static_cast<double>(gain_count) : 0.0;
    normals = compute_smooth_normals(mesh, 2, &field, &field_geometry);
    return report;
}

FibreAlignReport flatten_fibre_aligned(Mesh& mesh, const std::vector<Vec>& normals,
                                       const FibreAlignOptions& opt,
                                       const std::vector<FibrePolyline>& fibres) {
    require_arg(!mesh.vertices.empty() && !mesh.faces.empty(), "cannot flatten empty mesh");
    require_arg(normals.size() == mesh.vertices.size(), "normals size mismatch");
    require_arg(opt.align_weight >= 0.0 && std::isfinite(opt.align_weight),
                "align_weight must be nonnegative and finite");
    require_arg(opt.rtol >= 0.0 && opt.rtol < 1.0, "rtol must be in [0, 1)");
    require_arg(opt.solver == "auto" || opt.solver == "direct" || opt.solver == "amg",
                "fibre_align.solver must be auto, direct, or amg");

    // Compute global median edge length for default fibre search radius.
    std::vector<double> all_edge_lens;
    all_edge_lens.reserve(mesh.faces.size() * 3);
    for (const auto& f : mesh.faces) {
        all_edge_lens.push_back(norm(sub(mesh.vertices[f[1]], mesh.vertices[f[0]])));
        all_edge_lens.push_back(norm(sub(mesh.vertices[f[2]], mesh.vertices[f[1]])));
        all_edge_lens.push_back(norm(sub(mesh.vertices[f[0]], mesh.vertices[f[2]])));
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

    auto comps = split_components(mesh);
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

    const bool single_disk_inplace = (comps.size() == 1) && is_topological_disk(mesh);
    std::vector<ChartInput> work;
    if (single_disk_inplace) {
        work.push_back({mesh, normals});
    } else {
        work.reserve(comps.size());
        for (std::size_t ci = comps.size(); ci-- > 0;) {
            std::vector<Vec> cn;
            cn.reserve(comps[ci].orig_vertices.size());
            for (std::size_t ov : comps[ci].orig_vertices) cn.push_back(normals[ov]);
            work.push_back({std::move(comps[ci].mesh), std::move(cn)});
        }
    }

    std::size_t flattened_charts = 0;
    while (!work.empty()) {
        ChartInput cur_original = std::move(work.back());
        work.pop_back();
        const bool is_disk = is_topological_disk(cur_original.mesh);
        Disk cut_disk;
        bool has_cut_disk = false;
        if (!is_disk) {
            cut_disk = cut_component(cur_original.mesh);
            has_cut_disk = true;
        }
        const Mesh& comp = has_cut_disk ? cut_disk.mesh : cur_original.mesh;
        std::vector<Vec> cut_n;
        if (has_cut_disk) {
            cut_n.reserve(cut_disk.parent.size());
            for (std::size_t pid : cut_disk.parent) cut_n.push_back(cur_original.normals[pid]);
        }
        const std::vector<Vec>& c_normals = has_cut_disk ? cut_n : cur_original.normals;

        const std::size_t nv = comp.vertices.size();
        const std::size_t nf = comp.faces.size();

        // Build per-face right-handed orthonormal (tH, tV) frames with topological face normal n_f.
        std::vector<Frame2> frames(nf);
        std::vector<double> cos2(nf, 0.0), sin2(nf, 0.0), obs_f(nf, 0.0);
        for (std::size_t fi = 0; fi < nf; ++fi) {
            const auto& f = comp.faces[fi];
            const Vec& p0 = comp.vertices[f[0]];
            const Vec& p1 = comp.vertices[f[1]];
            const Vec& p2 = comp.vertices[f[2]];
            const Vec n_raw = cross(sub(p1, p0), sub(p2, p0));
            const Vec n_avg = normalize_or(add(add(c_normals[f[0]], c_normals[f[1]]), c_normals[f[2]]),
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
            frames[fi] = {tH0, tV0, n_f};

            if (!seg_grid.empty()) {
                double sc = 0.0, ss = 0.0, ws = 0.0;
                seg_grid.query_box(centroid, search_r, [&](const FibreSegSample& sg) {
                    const Vec rel = sub(sg.pos, centroid);
                    if (norm2(rel) > search_r2) return;
                    if (std::abs(dot(sg.dir, n_f)) > 0.7) return;
                    const double cH = dot(sg.dir, tH0);
                    const double cV = dot(sg.dir, tV0);
                    const double mag = std::hypot(cH, cV);
                    if (mag < 1e-6) return;
                    // For V-fibre: tV = cos(a)*tV0 + sin(a)*tH0 -> a = atan2(cH, cV).
                    // For H-fibre: tH = cos(a)*tH0 - sin(a)*tV0 -> a = atan2(-cV, cH).
                    const double alpha = (sg.family == 0) ? std::atan2(cH, cV)
                                                          : std::atan2(-cV, cH);
                    const double w = sg.len * mag;
                    sc += w * std::cos(2.0 * alpha);
                    ss += w * std::sin(2.0 * alpha);
                    ws += w;
                });
                if (ws > 0.0 && std::hypot(sc, ss) > 1e-12) {
                    cos2[fi] = sc / ws;
                    sin2[fi] = ss / ws;
                    obs_f[fi] = 1.0;
                }
            }
        }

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
            for (std::size_t fi = 0; fi < nf; ++fi) {
                const double mag = std::hypot(cos2[fi], sin2[fi]);
                if (mag > 1e-12) {
                    const double a = 0.5 * std::atan2(sin2[fi], cos2[fi]);
                    const double ca = std::cos(a);
                    const double sa = std::sin(a);
                    const Vec tH0 = frames[fi].tH;
                    const Vec tV0 = frames[fi].tV;
                    frames[fi].tV = normalize_or(add(scale(tV0, ca), scale(tH0, sa)), tV0);
                    frames[fi].tH = normalize_or(sub(scale(tH0, ca), scale(tV0, sa)), tH0);
                }
            }
        }

        // Build triangles directly in each face's local orthonormal (tH, tV) coordinates.
        std::vector<AlignTri> tris(nf);
        double total_area = 0.0;
        for (std::size_t fi = 0; fi < nf; ++fi) {
            const auto& f = comp.faces[fi];
            const Frame2& fr = frames[fi];
            const Vec e1 = sub(comp.vertices[f[1]], comp.vertices[f[0]]);
            const Vec e2 = sub(comp.vertices[f[2]], comp.vertices[f[0]]);
            const double x1 = dot(e1, fr.tH), y1 = dot(e1, fr.tV);
            const double x2 = dot(e2, fr.tH), y2 = dot(e2, fr.tV);
            double area2 = x1 * y2 - x2 * y1;
            if (area2 < 0.0) {
                // Ensure positive local orientation consistent with n_f = tH x tV.
                frames[fi].tH = scale(fr.tH, -1.0);
                area2 = -area2;
            }
            const double fx1 = dot(e1, frames[fi].tH), fy1 = dot(e1, frames[fi].tV);
            const double fx2 = dot(e2, frames[fi].tH), fy2 = dot(e2, frames[fi].tV);
            const double det = fx1 * fy2 - fx2 * fy1;
            require(std::abs(det) > 1e-24 && std::isfinite(det), "degenerate triangle in flatten_fibre_aligned");
            AlignTri& t = tris[fi];
            t.face = f;
            t.area2 = std::abs(det);
            t.grad[1] = {fy2 / det, -fx2 / det};
            t.grad[2] = {-fy1 / det, fx1 / det};
            t.grad[0] = {-(t.grad[1][0] + t.grad[2][0]), -(t.grad[1][1] + t.grad[2][1])};
            total_area += 0.5 * t.area2;
        }
        require(total_area > 0.0 && std::isfinite(total_area), "zero surface area");

        // Build unique edge list for Cholesky analysis.
        std::vector<std::array<std::size_t, 2>> edges;
        edges.reserve(nf * 3);
        for (const auto& t : tris) {
            edges.push_back({std::min(t.face[0], t.face[1]), std::max(t.face[0], t.face[1])});
            edges.push_back({std::min(t.face[1], t.face[2]), std::max(t.face[1], t.face[2])});
            edges.push_back({std::min(t.face[2], t.face[0]), std::max(t.face[2], t.face[0])});
        }
        std::sort(edges.begin(), edges.end());
        edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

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

        auto min_minor_sv = [&](const std::vector<UV>& x) -> double {
            double min_s2 = std::numeric_limits<double>::infinity();
            for (const auto& t : tris) {
                const auto [a, b, c, d] = t.jacobian(x);
                const double det = a * d - b * c;
                if (!(det > 0.0 && std::isfinite(det))) return -1.0;
                const double p = a * a + b * b;
                const double s = c * c + d * d;
                const double r = a * c + b * d;
                const double gap = std::hypot(p - s, 2.0 * r);
                const double major = std::sqrt(0.5 * (p + s + gap));
                const double minor = major > 0.0 ? det / major : 0.0;
                if (!(minor > 0.0 && std::isfinite(minor))) return -1.0;
                min_s2 = std::min(min_s2, minor);
            }
            return min_s2;
        };

        const double lam = opt.align_weight;
        auto compute_energy = [&](const std::vector<UV>& x) -> double {
            long double total = 0.0L;
            for (const auto& t : tris) {
                const auto [a, b, c, d] = t.jacobian(x);
                const double det = a * d - b * c;
                if (!(det > 0.0 && std::isfinite(det))) return std::numeric_limits<double>::infinity();
                const double frob2 = a * a + b * b + c * c + d * d;
                const double align2 = (a - 1.0) * (a - 1.0) + b * b + c * c + (d - 1.0) * (d - 1.0);
                total += t.area2 * (frob2 * (1.0 + 1.0 / (det * det)) + lam * align2);
            }
            return static_cast<double>(total);
        };

        // Tier 1: Frame-Aligned Poisson seed (solve simultaneously for u and v with vertex 0 pinned).
        std::vector<UV> uv(nv, {0.0, 0.0});
        bool seed_ok = false;
        bool used_poisson = false;
        {
            std::vector<double> rhs_u(nv, 0.0), rhs_v(nv, 0.0);
            std::vector<double> sol_u(nv, 0.0), sol_v(nv, 0.0);
            bool solved = false;
            if (use_direct) {
                detail::RealCholesky chol_p;
                chol_p.prepare(sym);
                chol_p.add_diagonal(0, 1.0);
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
                            if (a == b) chol_p.add_diagonal(va, s);
                            else chol_p.scatter_symmetric(va, vb, s);
                        }
                    }
                }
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
                if (seed_ok && !std::isfinite(compute_energy(uv))) seed_ok = false;
                if (seed_ok) used_poisson = true;
            }
        }

        // Tier 2: Centered convex-lens Tutte fallback with bit-exact power-of-2 scaling and guarded Kabsch.
        if (!seed_ok) {
            if (!has_cut_disk) {
                cut_disk = cut_component(comp);
                has_cut_disk = true;
            }
            if (solve_convex_lens_tutte(cut_disk, uv)) {
                double sum_uv_area = 0.0;
                bool all_pos = true;
                for (const auto& t : tris) {
                    const auto j = t.jacobian(uv);
                    const double det = j[0] * j[3] - j[1] * j[2];
                    if (!(det > 0.0 && std::isfinite(det))) {
                        all_pos = false;
                        break;
                    }
                    sum_uv_area += 0.5 * t.area2 * det;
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
                    const double thresh = (nf <= 64) ? 1e-12 : 1e-6;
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
                        seed_ok = true;
                    } else if (min_minor_sv(uv) >= thresh && std::isfinite(compute_energy(uv))) {
                        seed_ok = true;
                    }
                }
            }
        }

        // Tier 3: Adaptive geodesic dual-BFS bisection when conformal underflow or flips persist.
        if (!seed_ok) {
            require(cur_original.mesh.faces.size() > 2,
                    "initial flattening seed contains flipped or singular faces on irreducible chart");
            report.used_poisson_seed = false;
            auto children = bisect_component(cur_original);
            for (std::size_t ci = children.size(); ci-- > 0;) {
                work.push_back(std::move(children[ci]));
            }
            continue;
        }

        if (!used_poisson) report.used_poisson_seed = false;
        ++flattened_charts;

        // Step B: Fibre-Aligned SLIM local-global iterations.
        double e_cur = compute_energy(uv);
        require(std::isfinite(e_cur), "initial flattening seed contains flipped or singular faces");
        report.initial_energy += e_cur;

        const bool use_direct_slim = use_direct;
        detail::Block2x2Cholesky chol_s;
        struct TriSlots {
            std::array<double, 6> s{};
            std::array<std::size_t, 6> slot{};
        };
        std::vector<TriSlots> tslots;
        std::vector<std::size_t> dslot;
        if (use_direct_slim) {
            chol_s.prepare(sym);
            tslots.resize(nf);
            for (std::size_t fi = 0; fi < nf; ++fi) {
                const auto& t = tris[fi];
                auto sv = [&](int a, int b) {
                    return t.area2 * (t.grad[a][0] * t.grad[b][0] + t.grad[a][1] * t.grad[b][1]);
                };
                tslots[fi].s = {sv(0, 0), sv(1, 1), sv(2, 2), sv(0, 1), sv(0, 2), sv(1, 2)};
                tslots[fi].slot = {
                    chol_s.slot_index(t.face[0], t.face[0]),
                    chol_s.slot_index(t.face[1], t.face[1]),
                    chol_s.slot_index(t.face[2], t.face[2]),
                    chol_s.slot_index(t.face[0], t.face[1]),
                    chol_s.slot_index(t.face[0], t.face[2]),
                    chol_s.slot_index(t.face[1], t.face[2]),
                };
            }
            dslot.resize(nv);
            for (std::size_t i = 0; i < nv; ++i) dslot[i] = chol_s.slot_index(i, i);
        }

        constexpr double kProx = 1e-5;
        std::vector<UV> rhs(nv), du(nv), cand(nv);
        std::vector<double> vdiag(nv);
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
                ensure_fa_hier();
                block_amg.prepare(fa_hier);
                amg_vals.assign(fa_hier.l0_nnz(), {});
                amg_slots.resize(nf);
                for (std::size_t fi = 0; fi < nf; ++fi) {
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
            for (std::size_t i = 0; i < nv; ++i) {
                amg_vals[d0[i]].xx += kProx;
                amg_vals[d0[i]].yy += kProx;
            }
            for (std::size_t fi = 0; fi < nf; ++fi) {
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

        for (std::size_t iter = 0; iter < opt.iterations; ++iter) {
            std::fill(rhs.begin(), rhs.end(), UV{0.0, 0.0});
            std::fill(vdiag.begin(), vdiag.end(), 0.0);
            if (use_direct_slim) chol_s.clear_values();

            for (std::size_t fi = 0; fi < nf; ++fi) {
                auto& t = tris[fi];
                const auto [a, b, c, d] = t.jacobian(uv);
                const double p = a * a + b * b;
                const double s = c * c + d * d;
                const double r = a * c + b * d;
                const double gap = std::hypot(p - s, 2.0 * r);
                const double major = std::sqrt(0.5 * (p + s + gap));
                const double minor = (a * d - b * c) / major;
                require(std::isfinite(major) && std::isfinite(minor) && minor > 0.0,
                        "singular Jacobian in fibre-aligned SLIM");
                const double w1 = sd_weight(major);
                const double w2 = sd_weight(minor);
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
                // Displacement RHS: area2 * (Q*(R - J) + lam*(I - J))
                const double d00 = co - a, d01 = -si - b, d10 = si - c, d11 = co - d;
                const double r0x = qxx * d00 + qxy * d10 + lam * (1.0 - a);
                const double r0y = qxy * d00 + qyy * d10 + lam * (-c);
                const double r1x = qxx * d01 + qxy * d11 + lam * (-b);
                const double r1y = qxy * d01 + qyy * d11 + lam * (1.0 - d);
                for (int k = 0; k < 3; ++k) {
                    const auto [gx, gy] = t.grad[k];
                    rhs[t.face[k]][0] += t.area2 * (r0x * gx + r1x * gy);
                    rhs[t.face[k]][1] += t.area2 * (r0y * gx + r1y * gy);
                }
                if (use_direct_slim) {
                    const auto& ts = tslots[fi];
                    for (int m = 0; m < 6; ++m) {
                        chol_s.scatter_symmetric_2x2(ts.slot[m], ts.s[m] * t.qxx,
                                                     ts.s[m] * t.qxy, ts.s[m] * t.qyy);
                    }
                    for (int k = 0; k < 3; ++k) {
                        vdiag[t.face[k]] += ts.s[k] * (t.qxx + t.qyy);
                    }
                }
            }

            if (use_direct_slim) {
                bool factor_ok = false;
                for (double mult : {1e-8, 1e-6, 1e-4, 1e-2}) {
                    if (mult > 1e-8) {
                        chol_s.clear_values();
                        for (std::size_t fi = 0; fi < nf; ++fi) {
                            const auto& t = tris[fi];
                            const auto& ts = tslots[fi];
                            for (int m = 0; m < 6; ++m) {
                                chol_s.scatter_symmetric_2x2(ts.slot[m], ts.s[m] * t.qxx,
                                                             ts.s[m] * t.qxy, ts.s[m] * t.qyy);
                            }
                        }
                    }
                    for (std::size_t i = 0; i < nv; ++i) {
                        const double reg = kProx + mult * vdiag[i];
                        chol_s.scatter_symmetric_2x2(dslot[i], reg, 0.0, reg);
                    }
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

            double step = flip_free_step(tris, uv, du);
            double e_next = e_cur;
            bool accepted = false;
            for (int bt = 0; bt < 24 && step > 1e-12; ++bt) {
                for (std::size_t i = 0; i < nv; ++i) {
                    cand[i] = {uv[i][0] + step * du[i][0], uv[i][1] + step * du[i][1]};
                }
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
                comp_conv = true;
                break;
            }
            const double rel = (e_cur - e_next) / std::max(e_cur, 1.0);
            e_cur = e_next;
            if (rel <= opt.rtol) {
                comp_conv = true;
                break;
            }
        }
        report.iterations = std::max(report.iterations, comp_iters);
        report.converged = report.converged && comp_conv;
        report.final_energy += e_cur;

        // Collect quality metrics before translation-only packing.
        for (const auto& t : tris) {
            const auto [a, b, c, d] = t.jacobian(uv);
            const double det = a * d - b * c;
            if (!(det > 0.0 && std::isfinite(det))) ++report.flipped_faces;
            const double p = a * a + b * b;
            const double s = c * c + d * d;
            const double r = a * c + b * d;
            const double gap = std::hypot(p - s, 2.0 * r);
            const double s1 = std::sqrt(std::max(0.0, 0.5 * (p + s + gap)));
            const double s2 = s1 > 0.0 ? det / s1 : 0.0;
            stretches.push_back(std::max(std::abs(s1 - 1.0), std::abs(s2 - 1.0)));

            const double len_h = std::hypot(a, c);
            const double len_v = std::hypot(b, d);
            if (len_h > 1e-12 && len_v > 1e-12) {
                const double cos_ang = std::clamp((a * b + c * d) / (len_h * len_v), -1.0, 1.0);
                const double ang_deg = std::acos(cos_ang) * (180.0 / kPi);
                ortho_errs.push_back(std::abs(90.0 - ang_deg));
                aspect_errs.push_back(std::abs(len_h / len_v - 1.0));
                const double ah = std::abs(std::atan2(c, a)) * (180.0 / kPi);
                const double av = std::abs(std::atan2(-b, d)) * (180.0 / kPi);
                angle_errs.push_back(std::max(ah, av));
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
        const std::size_t v_base = packed_mesh.vertices.size();
        for (std::size_t i = 0; i < nv; ++i) {
            packed_mesh.vertices.push_back(comp.vertices[i]);
            packed_mesh.uv.push_back({uv[i][0] - min_u + cursor_u, uv[i][1] - min_v});
        }
        for (const auto& f : comp.faces) {
            packed_mesh.faces.push_back({v_base + f[0], v_base + f[1], v_base + f[2]});
        }
        cursor_u += (max_u - min_u) + pack_margin;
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
    mesh = std::move(packed_mesh);
    return report;
}

Grid rasterize_smooth_grid(const Mesh& mesh, const std::vector<Vec>& normals,
                           double pitch_um, std::size_t max_pixels) {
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

    constexpr std::size_t kStripRows = 64;
    const std::size_t num_strips = (height + kStripRows - 1) / kStripRows;
    std::vector<std::vector<std::size_t>> strip_tris(num_strips);
    for (std::size_t fi = 0; fi < mesh.faces.size(); ++fi) {
        const auto& f = mesh.faces[fi];
        const double v0 = (mesh.uv[f[0]][1] - min_v) / pitch_um;
        const double v1 = (mesh.uv[f[1]][1] - min_v) / pitch_um;
        const double v2 = (mesh.uv[f[2]][1] - min_v) / pitch_um;
        const double rmin = std::min({v0, v1, v2});
        const double rmax = std::max({v0, v1, v2});
        const std::size_t s0 = static_cast<std::size_t>(std::clamp(std::floor(rmin), 0.0, static_cast<double>(height - 1))) / kStripRows;
        const std::size_t s1 = static_cast<std::size_t>(std::clamp(std::ceil(rmax), 0.0, static_cast<double>(height - 1))) / kStripRows;
        for (std::size_t s = s0; s <= s1; ++s) strip_tris[s].push_back(fi);
    }

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::size_t pixels = height * width;
    Grid grid;
    grid.xyz = {{height, width, 3}, std::vector<double>(pixels * 3, nan), "<f8"};
    grid.normals = {{height, width, 3}, std::vector<double>(pixels * 3, nan), "<f8"};
    grid.mask = {{height, width}, std::vector<double>(pixels, 0.0), "|b1"};

    detail::parallel_chunks(num_strips, 1, [&](std::size_t, std::size_t, std::size_t sb, std::size_t se) {
        for (std::size_t s = sb; s < se; ++s) {
            const std::size_t row_lo = s * kStripRows;
            const std::size_t row_hi = std::min(row_lo + kStripRows, height);
            for (std::size_t fi : strip_tris[s]) {
                const auto& f = mesh.faces[fi];
                const double ax = (mesh.uv[f[0]][0] - min_u) / pitch_um;
                const double ay = (mesh.uv[f[0]][1] - min_v) / pitch_um;
                const double bx = (mesh.uv[f[1]][0] - min_u) / pitch_um;
                const double by = (mesh.uv[f[1]][1] - min_v) / pitch_um;
                const double cx = (mesh.uv[f[2]][0] - min_u) / pitch_um;
                const double cy = (mesh.uv[f[2]][1] - min_v) / pitch_um;
                const double det = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
                if (!(std::abs(det) > 1e-24)) continue;
                const double inv_det = 1.0 / det;
                const std::size_t r0 = std::max(row_lo, static_cast<std::size_t>(std::clamp(std::floor(std::min({ay, by, cy})), 0.0, static_cast<double>(height - 1))));
                const std::size_t r1 = std::min(row_hi - 1, static_cast<std::size_t>(std::clamp(std::ceil(std::max({ay, by, cy})), 0.0, static_cast<double>(height - 1))));
                const std::size_t c0 = static_cast<std::size_t>(std::clamp(std::floor(std::min({ax, bx, cx})), 0.0, static_cast<double>(width - 1)));
                const std::size_t c1 = static_cast<std::size_t>(std::clamp(std::ceil(std::max({ax, bx, cx})), 0.0, static_cast<double>(width - 1)));
                const Vec& p0 = mesh.vertices[f[0]];
                const Vec& p1 = mesh.vertices[f[1]];
                const Vec& p2 = mesh.vertices[f[2]];
                const Vec& n0 = normals[f[0]];
                const Vec& n1 = normals[f[1]];
                const Vec& n2 = normals[f[2]];
                for (std::size_t r = r0; r <= r1; ++r) {
                    const double py = static_cast<double>(r);
                    for (std::size_t c = c0; c <= c1; ++c) {
                        const std::size_t pid = r * width + c;
                        if (grid.mask.data[pid] > 0.0) continue;
                        const double px = static_cast<double>(c);
                        double w1 = ((px - ax) * (cy - ay) - (py - ay) * (cx - ax)) * inv_det;
                        double w2 = ((bx - ax) * (py - ay) - (by - ay) * (px - ax)) * inv_det;
                        double w0 = 1.0 - w1 - w2;
                        if (w0 < -1e-9 || w1 < -1e-9 || w2 < -1e-9) continue;
                        w0 = std::max(0.0, w0);
                        w1 = std::max(0.0, w1);
                        w2 = std::max(0.0, w2);
                        const double ws = w0 + w1 + w2;
                        if (!(ws > 0.0)) continue;
                        w0 /= ws;
                        w1 /= ws;
                        w2 /= ws;
                        const Vec xyz{
                            w0 * p0[0] + w1 * p1[0] + w2 * p2[0],
                            w0 * p0[1] + w1 * p1[1] + w2 * p2[1],
                            w0 * p0[2] + w1 * p1[2] + w2 * p2[2],
                        };
                        const Vec nrm = normalize_or(Vec{
                            w0 * n0[0] + w1 * n1[0] + w2 * n2[0],
                            w0 * n0[1] + w1 * n1[1] + w2 * n2[1],
                            w0 * n0[2] + w1 * n1[2] + w2 * n2[2],
                        }, {0.0, 0.0, 1.0});
                        grid.xyz.data[pid * 3 + 0] = xyz[0];
                        grid.xyz.data[pid * 3 + 1] = xyz[1];
                        grid.xyz.data[pid * 3 + 2] = xyz[2];
                        grid.normals.data[pid * 3 + 0] = nrm[0];
                        grid.normals.data[pid * 3 + 1] = nrm[1];
                        grid.normals.data[pid * 3 + 2] = nrm[2];
                        grid.mask.data[pid] = 1.0;
                    }
                }
            }
        }
    });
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
    BrickSampler ct(evidence.ct, evidence.ct_path, evidence.ct_geometry);
    BrickSampler prob(evidence.surface_prob, evidence.surface_prob_path, evidence.surface_prob_geometry);
    if (!ct.valid() && !prob.valid()) return;

    const double min_ct_sp = ct.valid()
        ? std::min({ct.geometry().spacing[0], ct.geometry().spacing[1], ct.geometry().spacing[2]})
        : std::min({field_geometry.spacing[0], field_geometry.spacing[1], field_geometry.spacing[2]});
    const double ds = opt.sample_step_um > 0.0 ? opt.sample_step_um : 0.5 * min_ct_sp;

    std::vector<double> s_lo(pixels, 0.0), s_hi(pixels, 0.0);
    std::vector<double> target(pixels, 0.0), data_w(pixels, 0.0);
    std::vector<double> s_cur(pixels, 0.0);

    detail::parallel_chunks(h, 8, [&](std::size_t, std::size_t, std::size_t rb, std::size_t re) {
        BrickSampler::ReaderState ct_state, pr_state;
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
                const PeakEstimate pk = scan_normal_profile(p0, n, lo, hi, ds, ct, ct_state, prob, pr_state, opt);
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
                        s_cur[pid] = std::clamp(num_s / den_s, s_lo[pid], s_hi[pid]);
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

std::string extract_sheet(const Path& config_path, const Path& output) {
    require_arg(output.has_filename() && output.filename() != "." && output.filename() != "..",
                "expected a named output directory");
    const Path abs_cfg = fs::canonical(config_path);
    const Path base = abs_cfg.parent_path();
    const Json cfg = read_json(abs_cfg);
    check_keys(cfg,
               {"schema", "frame", "calibration", "field", "mask", "grid", "sheet_step",
                "level", "turn", "turn_end", "multi_turn", "require_mask",
                "guide_smooth_sigma", "min_component_faces", "min_component_fraction",
                "z_range", "z_band_planes", "z_overlap_planes",
                "ct", "ct_grid", "offsets_um", "surface_prob", "surface_prob_grid",
                "fibres", "fibre_family", "pitch_um", "sheet_lock", "fibre_align"},
               "extract-sheet");
    require_arg(cfg.at("schema").str() == "sprezzatura-sheet-extract-v1",
                "schema must be sprezzatura-sheet-extract-v1");

    const std::string cfg_sha = file_hash(abs_cfg);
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

    const Path field_path = resolve_pin("field");
    const Path mask_path = resolve_pin("mask");
    const Path ct_path = resolve_pin("ct");
    const Path prob_path = resolve_pin("surface_prob");
    const Path fibres_path = resolve_pin("fibres");

    const Geometry field_geo = parse_geometry_json(cfg.at("grid"), "grid");
    const double sheet_step = cfg.at("sheet_step").number();
    require_arg(std::isfinite(sheet_step) && sheet_step > 0.0, "sheet_step must be positive");
    const double level = cfg.at("level").number();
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
    sn_opt.min_component_faces = read_size(cfg, "min_component_faces", sn_opt.min_component_faces);
    sn_opt.min_component_fraction = read_number(cfg, "min_component_fraction", sn_opt.min_component_fraction);
    if (cfg.has("turn")) sn_opt.turn = parse_turn(cfg.at("turn"));
    if (cfg.has("turn_end")) sn_opt.turn_end = cfg.at("turn_end").number();

    SheetLockOptions sl_opt;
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
                        "pixel_lock", "pixel_max_shift_um", "pixel_smoothness", "pixel_iterations",
                        "pixel_max_stretch", "anti_fold_min_cos", "mesh_max_stretch"},
                       "sheet_lock");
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
        check_keys(fa, {"align_weight", "iterations", "rtol", "umbilicus",
                        "fibre_search_radius_um", "frame_smooth_passes", "max_p95_stretch", "solver"},
                   "fibre_align");
        fa_opt.align_weight = read_number(fa, "align_weight", fa_opt.align_weight);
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

    SheetEvidence evidence;
    evidence.ct_path = ct_path;
    evidence.ct_geometry = ct_geo;
    evidence.surface_prob_path = prob_path;
    evidence.surface_prob_geometry = prob_geo;
    if (!fibres_path.empty()) {
        const std::string fam = read_str(cfg, "fibre_family", "HV");
        evidence.fibres = read_spzfibr1(fibres_path, ct_geo, fam);
    }

    const std::optional<double> lock_level = sn_opt.multi_turn ? std::nullopt : std::optional<double>(level);
    const bool scale_field = sn_opt.turn.has_value() && std::abs(sheet_step - 1.0) > 1e-12;
    const bool use_z_bands = (z_band_planes > 0) && (z_hi - z_lo > z_band_planes);

    ExtractedSurface extracted;
    SheetLockReport lock_report;
    FibreAlignReport align_report;
    Grid grid;
    Json::List z_bands_json;

    if (!use_z_bands) {
        Geometry b_geo = field_geo;
        b_geo.origin[2] += static_cast<double>(z_lo) * field_geo.spacing[2];
        const Shape lo{z_lo, 0, 0};
        const Shape hi{z_hi, full_field_shape[1], full_field_shape[2]};
        const Array field = (z_lo == 0 && z_hi == full_field_shape[0])
                                ? load_array(field_path)
                                : load_crop(field_path, lo, hi);
        const Array mask = mask_path.empty()
                               ? Array{}
                               : ((z_lo == 0 && z_hi == full_field_shape[0])
                                      ? load_array(mask_path)
                                      : load_crop(mask_path, lo, hi));
        validate_field_array(field, mask, b_geo);

        Array work_field;
        const Array* extract_field_ptr = &field;
        if (scale_field) {
            work_field = field;
            for (double& x : work_field.data) x /= sheet_step;
            extract_field_ptr = &work_field;
        }
        extracted = extract_surface_nets(*extract_field_ptr, mask, b_geo, level, sn_opt);
        lock_report = lock_mesh_to_sheet(
            extracted.mesh, extracted.normals, field, b_geo, sheet_step, evidence, sl_opt, sn_opt.turn, lock_level);
        align_report = flatten_fibre_aligned(
            extracted.mesh, extracted.normals, fa_opt, evidence.fibres);
        if (align_report.components > 1 || extracted.normals.size() != extracted.mesh.vertices.size()) {
            extracted.normals = compute_smooth_normals(extracted.mesh, 2, &field, &b_geo);
        }
        grid = rasterize_smooth_grid(extracted.mesh, extracted.normals, pitch_um);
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

        constexpr std::size_t kStitchedMaxPixels = 268'435'456;
        struct OvPt { Vec xyz; Vec nrm; double u; double v; Vec ddu; Vec ddv; bool has_tan; };
        double g_u0 = 0.0, g_v0 = 0.0;
        std::size_t prev_b1 = 0;
        std::vector<double> all_shifts_med, all_shifts_p95, all_px_p95;
        std::vector<double> all_st_med, all_st_p95, all_ortho, all_asp, all_ang;
        bool first_band = true;
        align_report.used_poisson_seed = true;
        align_report.converged = true;

        for (std::size_t bi = 0; bi < bands.size(); ++bi) {
            const auto [b0, b1] = bands[bi];
            Geometry b_geo = field_geo;
            b_geo.origin[2] += static_cast<double>(b0) * field_geo.spacing[2];
            const Shape lo{b0, 0, 0};
            const Shape hi{b1, full_field_shape[1], full_field_shape[2]};
            const Array b_field = load_crop(field_path, lo, hi);
            const Array b_mask = mask_path.empty() ? Array{} : load_crop(mask_path, lo, hi);
            validate_field_array(b_field, b_mask, b_geo);

            Array work_field;
            const Array* extract_field_ptr = &b_field;
            if (scale_field) {
                work_field = b_field;
                for (double& x : work_field.data) x /= sheet_step;
                extract_field_ptr = &work_field;
            }
            ExtractedSurface b_ext = extract_surface_nets(*extract_field_ptr, b_mask, b_geo, level, sn_opt);
            SheetLockReport b_lock = lock_mesh_to_sheet(
                b_ext.mesh, b_ext.normals, b_field, b_geo, sheet_step, evidence, sl_opt, sn_opt.turn, lock_level);
            FibreAlignReport b_align = flatten_fibre_aligned(
                b_ext.mesh, b_ext.normals, fa_opt, evidence.fibres);
            if (b_align.components > 1 || b_ext.normals.size() != b_ext.mesh.vertices.size()) {
                b_ext.normals = compute_smooth_normals(b_ext.mesh, 2, &b_field, &b_geo);
            }
            Grid b_grid = rasterize_smooth_grid(b_ext.mesh, b_ext.normals, pitch_um);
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
            align_report.components += b_align.components;
            align_report.iterations = std::max(align_report.iterations, b_align.iterations);
            align_report.flipped_faces += b_align.flipped_faces;
            align_report.used_poisson_seed = align_report.used_poisson_seed && b_align.used_poisson_seed;
            align_report.initial_energy += b_align.initial_energy;
            align_report.final_energy += b_align.final_energy;
            align_report.stretch_max = std::max(align_report.stretch_max, b_align.stretch_max);
            align_report.converged = align_report.converged && b_align.converged;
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
            z_bands_json.push_back(Json(std::move(b_obj)));
        }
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

    write_obj_fast(stage / "mesh.obj", extracted.mesh, &extracted.normals);
    save_array(stage / "xyz.npy", grid.xyz);
    save_array(stage / "normals.npy", grid.normals);
    save_array(stage / "mask.npy", grid.mask, "|b1");

    Json::List tiles_json;
    if (!ct_path.empty()) {
        if (h * w <= kTifxyzMaxPixels) {
            const Path tif_dir = stage / "tifxyz";
            fs::create_directory(tif_dir);
            export_tifxyz(tif_dir, grid, ct_geo, ct_path, offsets);
            verify_tifxyz(tif_dir);
        } else {
            const Path tiles_root = stage / "tiles";
            fs::create_directory(tiles_root);
            for (std::size_t r0 = 0; r0 < h; r0 += kTileSide) {
                const std::size_t r1 = std::min(r0 + kTileSide, h);
                for (std::size_t c0 = 0; c0 < w; c0 += kTileSide) {
                    const std::size_t c1 = std::min(c0 + kTileSide, w);
                    const std::size_t th = r1 - r0;
                    const std::size_t tw = c1 - c0;
                    if (th < 2 || tw < 2) continue;
                    Grid tile;
                    tile.xyz = {{th, tw, 3}, std::vector<double>(th * tw * 3), "<f8"};
                    tile.normals = {{th, tw, 3}, std::vector<double>(th * tw * 3), "<f8"};
                    tile.mask = {{th, tw}, std::vector<double>(th * tw), "|b1"};
                    for (std::size_t r = 0; r < th; ++r) {
                        const std::size_t src_row = (r0 + r) * w + c0;
                        const std::size_t dst_row = r * tw;
                        std::copy_n(grid.xyz.data.data() + src_row * 3, tw * 3,
                                    tile.xyz.data.data() + dst_row * 3);
                        std::copy_n(grid.normals.data.data() + src_row * 3, tw * 3,
                                    tile.normals.data.data() + dst_row * 3);
                        std::copy_n(grid.mask.data.data() + src_row, tw,
                                    tile.mask.data.data() + dst_row);
                    }
                    char name[64]{};
                    (void)std::snprintf(name, sizeof name, "tile_%04zu_%04zu", r0 / kTileSide, c0 / kTileSide);
                    const Path tdir = tiles_root / name / "tifxyz";
                    fs::create_directories(tdir);
                    export_tifxyz(tdir, tile, ct_geo, ct_path, offsets);
                    verify_tifxyz(tdir);
                    tiles_json.push_back(Json(Json::Object{
                        {"name", Json(std::string(name))},
                        {"row_range", Json(Json::List{json_size(r0), json_size(r1)})},
                        {"col_range", Json(Json::List{json_size(c0), json_size(c1)})},
                    }));
                }
            }
        }
    }

    Json::Object input_hashes;
    for (const auto& [p, d] : pins) {
        require(artifact_hash(p) == d, "input changed during extract-sheet: " + p.string());
        input_hashes[p.string()] = Json(d);
    }

    Json::Object receipt{
        {"schema", Json(std::string("sprezzatura-sheet-extract-v1"))},
        {"status", Json(std::string("COMPLETE"))},
        {"physical_acceptance", Json(false)},
        {"physical_review", Json(std::string("unassessed"))},
        {"config_sha256", Json(cfg_sha)},
        {"inputs", Json(std::move(input_hashes))},
        {"vertices", json_size(extracted.mesh.vertices.size())},
        {"faces", json_size(extracted.mesh.faces.size())},
        {"grid_shape", Json(Json::List{json_size(h), json_size(w)})},
        {"covered_pixels", json_size(covered)},
        {"pitch_um", json_num(pitch_um)},
        {"sheet_lock", Json(Json::Object{
            {"enabled", Json(sl_opt.enabled)},
            {"vertices_ct_locked", json_size(lock_report.vertices_ct_locked)},
            {"vertices_fibre_locked", json_size(lock_report.vertices_fibre_locked)},
            {"vertices_clamped", json_size(lock_report.vertices_clamped)},
            {"shift_um_median", json_num(lock_report.shift_um_median)},
            {"shift_um_p95", json_num(lock_report.shift_um_p95)},
            {"shift_um_max", json_num(lock_report.shift_um_max)},
            {"max_abs_delta_sheets", json_num(lock_report.max_abs_delta_sheets)},
            {"ct_gain_mean", json_num(lock_report.ct_gain_mean)},
            {"pixels_refined", json_size(lock_report.pixels_refined)},
            {"pixel_shift_um_p95", json_num(lock_report.pixel_shift_um_p95)},
        })},
        {"fibre_align", Json(Json::Object{
            {"components", json_size(align_report.components)},
            {"iterations", json_size(align_report.iterations)},
            {"flipped_faces", json_size(align_report.flipped_faces)},
            {"used_poisson_seed", Json(align_report.used_poisson_seed)},
            {"initial_energy", json_num(align_report.initial_energy)},
            {"final_energy", json_num(align_report.final_energy)},
            {"stretch_median", json_num(align_report.stretch_median)},
            {"stretch_p95", json_num(align_report.stretch_p95)},
            {"stretch_max", json_num(align_report.stretch_max)},
            {"ortho_error_deg_p95", json_num(align_report.ortho_error_deg_p95)},
            {"aspect_error_p95", json_num(align_report.aspect_error_p95)},
            {"frame_angle_deg_p95", json_num(align_report.frame_angle_deg_p95)},
            {"converged", Json(align_report.converged)},
        })},
    };
    if (!tiles_json.empty()) receipt["tiles"] = Json(std::move(tiles_json));
    if (!z_bands_json.empty()) receipt["z_bands"] = Json(std::move(z_bands_json));
    if (cfg.has("frame")) receipt["frame"] = cfg.at("frame");
    if (cfg.has("calibration")) receipt["calibration"] = cfg.at("calibration");

    const Json receipt_doc(std::move(receipt));
    write_receipt_file(stage / "SHEET-EXTRACT.json", receipt_doc);
    txn.publish(final_out);
    return receipt_doc.dump();
}

}  // namespace wf::flow
