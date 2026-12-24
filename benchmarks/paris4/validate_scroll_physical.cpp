// Blind 3-turn physical validation and audit harness for Paris4 whole-scroll runs.
//
// Evaluates 1 or 3 consecutive extracted sheets (xyz.npy/normals.npy/mask.npy),
// optional CT volume (.npy), optional Z-seam coordinates, and optional read-only
// external reference point clouds (.npy).
//
// Never weakens formal surface_audit.cpp checks and never auto-promotes
// physical_registration or decision past PENDING / NO_GO / BLOCKED without
// independent review attestation.

#include "wf/json.hpp"
#include "wsm_ridge_common.hpp"

#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

namespace fs = std::filesystem;
using wsm_ridge::MappedNpy;
using wsm_ridge::check;

constexpr double kPi = 3.14159265358979323846;

using Vec3 = std::array<double, 3>;

inline Vec3 sub3(const Vec3& a, const Vec3& b) {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

inline Vec3 cross3(const Vec3& a, const Vec3& b) {
    return {a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]};
}

inline double dot3(const Vec3& a, const Vec3& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline double norm3(const Vec3& a) {
    return std::sqrt(dot3(a, a));
}

inline double read_npy_as_double(const MappedNpy& arr, size_t i) {
    const std::string& d = arr.descr();
    const void* raw = arr.raw_data();
    if (d == "<f8") return static_cast<const double*>(raw)[i];
    if (d == "<f4") return static_cast<double>(static_cast<const float*>(raw)[i]);
    if (d == "<u2") return static_cast<double>(static_cast<const uint16_t*>(raw)[i]);
    if (d == "|u1" || d == "<u1" || d == "|b1") {
        return static_cast<double>(static_cast<const uint8_t*>(raw)[i]);
    }
    throw std::runtime_error("unsupported npy descr for double read: " + d);
}

inline bool read_npy_as_bool(const MappedNpy& arr, size_t i) {
    return read_npy_as_double(arr, i) != 0.0;
}

inline void save_npy_typed(
    const fs::path& path, const std::string& descr,
    const std::vector<size_t>& shape, const void* data, size_t nbytes) {
    std::string shp = "(";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) shp += ", ";
        shp += std::to_string(shape[i]);
    }
    if (shape.size() == 1) shp += ",";
    shp += ")";
    std::string hdr = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': " + shp + ", }";
    while ((10 + hdr.size() + 1) % 64 != 0) hdr.push_back(' ');
    hdr.push_back('\n');
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    check(bool(f), "open npy out failed: " + path.string());
    const char magic[6] = {'\x93', 'N', 'U', 'M', 'P', 'Y'};
    const uint8_t ver[2] = {1, 0};
    const uint16_t hl = static_cast<uint16_t>(hdr.size());
    f.write(magic, 6);
    f.write(reinterpret_cast<const char*>(ver), 2);
    f.write(reinterpret_cast<const char*>(&hl), 2);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    if (nbytes > 0) {
        f.write(static_cast<const char*>(data), static_cast<std::streamsize>(nbytes));
    }
    check(bool(f), "write npy failed: " + path.string());
}

inline void save_npy_bool(const fs::path& path, const std::vector<size_t>& shape, const std::vector<uint8_t>& v) {
    save_npy_typed(path, "|b1", shape, v.data(), v.size());
}

inline void save_npy_f32(const fs::path& path, const std::vector<size_t>& shape, const std::vector<float>& v) {
    save_npy_typed(path, "<f4", shape, v.data(), v.size() * sizeof(float));
}

std::string sha256_file(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    check(bool(f), "open for sha256 failed: " + path.string());
    struct CtxDel {
        void operator()(EVP_MD_CTX* p) const { EVP_MD_CTX_free(p); }
    };
    std::unique_ptr<EVP_MD_CTX, CtxDel> ctx(EVP_MD_CTX_new());
    check(bool(ctx), "EVP_MD_CTX_new failed");
    check(EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) == 1, "EVP_DigestInit_ex failed");
    std::vector<char> buf(1ULL << 20);
    while (f) {
        f.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const std::streamsize got = f.gcount();
        if (got > 0) {
            check(EVP_DigestUpdate(ctx.get(), buf.data(), static_cast<size_t>(got)) == 1,
                  "EVP_DigestUpdate failed");
        }
    }
    check(f.eof(), "read error during sha256: " + path.string());
    unsigned char digest[EVP_MAX_MD_SIZE];
    unsigned int dlen = 0;
    check(EVP_DigestFinal_ex(ctx.get(), digest, &dlen) == 1, "EVP_DigestFinal_ex failed");
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(dlen * 2);
    for (unsigned int i = 0; i < dlen; ++i) {
        out.push_back(kHex[(digest[i] >> 4) & 0xFu]);
        out.push_back(kHex[digest[i] & 0xFu]);
    }
    return out;
}

double percentile(std::vector<double> vals, double q) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    if (vals.size() == 1) return vals[0];
    const double pos = std::clamp(q, 0.0, 1.0) * static_cast<double>(vals.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(vals.size() - 1, lo + 1);
    const double t = pos - static_cast<double>(lo);
    return vals[lo] * (1.0 - t) + vals[hi] * t;
}

std::string json_double(double v) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream oss;
    oss << std::setprecision(15) << v;
    return oss.str();
}

struct Grid {
    std::string name;
    size_t h = 0;
    size_t w = 0;
    std::vector<Vec3> xyz;
    std::vector<Vec3> nrm;
    std::vector<uint8_t> msk;

    const Vec3& p(size_t r, size_t c) const { return xyz[r * w + c]; }
    const Vec3& n(size_t r, size_t c) const { return nrm[r * w + c]; }
    bool valid(size_t r, size_t c) const { return msk[r * w + c] != 0; }
};

Grid load_grid_dir(const std::string& name, const fs::path& gdir) {
    MappedNpy mx((gdir / "xyz.npy").string());
    MappedNpy mn((gdir / "normals.npy").string());
    MappedNpy mm((gdir / "mask.npy").string());
    check(mx.shape().size() == 3 && mx.shape()[2] == 3,
          "expected xyz shape (H, W, 3): " + (gdir / "xyz.npy").string());
    check(mn.shape() == mx.shape(),
          "normals shape must match xyz: " + (gdir / "normals.npy").string());
    check(mm.shape().size() == 2 && mm.shape()[0] == mx.shape()[0] && mm.shape()[1] == mx.shape()[1],
          "mask shape must match xyz (H, W): " + (gdir / "mask.npy").string());
    Grid g;
    g.name = name;
    g.h = mx.shape()[0];
    g.w = mx.shape()[1];
    const size_t npix = g.h * g.w;
    g.xyz.resize(npix);
    g.nrm.resize(npix);
    g.msk.resize(npix);
    for (size_t i = 0; i < npix; ++i) {
        const Vec3 pv{read_npy_as_double(mx, i * 3 + 0),
                      read_npy_as_double(mx, i * 3 + 1),
                      read_npy_as_double(mx, i * 3 + 2)};
        const Vec3 nv{read_npy_as_double(mn, i * 3 + 0),
                      read_npy_as_double(mn, i * 3 + 1),
                      read_npy_as_double(mn, i * 3 + 2)};
        const bool ok = read_npy_as_bool(mm, i) &&
                        std::isfinite(pv[0]) && std::isfinite(pv[1]) && std::isfinite(pv[2]) &&
                        std::isfinite(nv[0]) && std::isfinite(nv[1]) && std::isfinite(nv[2]);
        g.xyz[i] = pv;
        g.nrm[i] = nv;
        g.msk[i] = ok ? 1u : 0u;
    }
    return g;
}

struct GeomMetrics {
    size_t triangles = 0;
    size_t degenerate_tris = 0;
    double max_grid_stretch = 0.0;
    double p95_grid_stretch = 0.0;
    size_t st_gt15_count = 0;
    double st_gt15_pct = 0.0;
    size_t align_neg = 0;
    double min_signed_align = 0.0;
};

// Match surface_audit.cpp:344-378 quad diagonal split, stretch, and global sign vote.
GeomMetrics compute_geometry_metrics(const Grid& g, double pitch_um) {
    GeomMetrics m;
    if (g.h < 2 || g.w < 2) return m;
    std::vector<double> stretches;
    std::vector<double> all_al;
    stretches.reserve((g.h - 1) * (g.w - 1) * 2);
    all_al.reserve((g.h - 1) * (g.w - 1) * 6);

    auto eval_tri = [&](size_t i0, size_t i1, size_t i2) {
        ++m.triangles;
        const Vec3 u = sub3(g.xyz[i1], g.xyz[i0]);
        const Vec3 v = sub3(g.xyz[i2], g.xyz[i1]);
        const Vec3 fn = cross3(u, v);
        const double jac = norm3(fn);
        if (!(std::isfinite(jac) && jac > 0.0)) {
            ++m.degenerate_tris;
            return;
        }
        const double uu = dot3(u, u);
        const double vv = dot3(v, v);
        const double uv = dot3(u, v);
        const double major = std::sqrt(std::max(0.0, 0.5 * (uu + vv + std::hypot(uu - vv, 2.0 * uv))));
        const double st = std::max(major / pitch_um, (pitch_um * major) / jac);
        stretches.push_back(st);
        const Vec3 fnu{fn[0] / jac, fn[1] / jac, fn[2] / jac};
        all_al.push_back(dot3(g.nrm[i0], fnu));
        all_al.push_back(dot3(g.nrm[i1], fnu));
        all_al.push_back(dot3(g.nrm[i2], fnu));
    };

    for (size_t r = 0; r + 1 < g.h; ++r) {
        for (size_t c = 0; c + 1 < g.w; ++c) {
            const size_t ia = r * g.w + c;
            const size_t ib = ia + 1;
            const size_t ic = ia + g.w + 1;
            const size_t id = ia + g.w;
            const bool ma = g.msk[ia] != 0;
            const bool mb = g.msk[ib] != 0;
            const bool mc = g.msk[ic] != 0;
            const bool md = g.msk[id] != 0;
            if (ma && mc) {
                if (mb) eval_tri(ia, ib, ic);
                if (md) eval_tri(ic, id, ia);
            } else if (mb && md) {
                if (ma) eval_tri(id, ia, ib);
                if (mc) eval_tri(ib, ic, id);
            }
        }
    }
    if (m.triangles == 0) return m;
    if (stretches.empty()) {
        m.max_grid_stretch = std::numeric_limits<double>::infinity();
        m.p95_grid_stretch = std::numeric_limits<double>::infinity();
        m.st_gt15_count = m.triangles;
        m.st_gt15_pct = 100.0;
        m.align_neg = m.triangles * 3;
        return m;
    }
    size_t gt15 = m.degenerate_tris;
    double max_st = 0.0;
    for (double s : stretches) {
        max_st = std::max(max_st, s);
        if (s > 1.5) ++gt15;
    }
    m.max_grid_stretch = max_st;
    m.p95_grid_stretch = percentile(stretches, 0.95);
    m.st_gt15_count = gt15;
    m.st_gt15_pct = 100.0 * static_cast<double>(gt15) / static_cast<double>(std::max<size_t>(1, m.triangles));

    double vote = 0.0;
    for (double a : all_al) {
        if (std::isfinite(a)) vote += a;
    }
    const double sgn = (vote < 0.0) ? -1.0 : 1.0;
    double min_al = std::numeric_limits<double>::infinity();
    for (double a : all_al) {
        const double sa = sgn * a;
        if (!(std::isfinite(sa) && sa > 0.0)) ++m.align_neg;
        if (std::isfinite(sa)) min_al = std::min(min_al, sa);
    }
    m.min_signed_align = std::isfinite(min_al) ? min_al : 0.0;
    return m;
}

bool trilinear_sample_ct(
    const MappedNpy& vol, const Vec3& pt, const Vec3& origin, const Vec3& spacing, double& out) {
    const size_t nz = vol.shape()[0], ny = vol.shape()[1], nx = vol.shape()[2];
    const double fx = (pt[0] - origin[0]) / spacing[0];
    const double fy = (pt[1] - origin[1]) / spacing[1];
    const double fz = (pt[2] - origin[2]) / spacing[2];
    if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(fz) ||
        fx < 0.0 || fy < 0.0 || fz < 0.0 ||
        fx > static_cast<double>(nx - 1) ||
        fy > static_cast<double>(ny - 1) ||
        fz > static_cast<double>(nz - 1)) {
        return false;
    }
    const size_t x0 = (nx > 1) ? std::min(nx - 2, static_cast<size_t>(std::floor(fx))) : 0;
    const size_t y0 = (ny > 1) ? std::min(ny - 2, static_cast<size_t>(std::floor(fy))) : 0;
    const size_t z0 = (nz > 1) ? std::min(nz - 2, static_cast<size_t>(std::floor(fz))) : 0;
    const size_t x1 = std::min(nx - 1, x0 + 1);
    const size_t y1 = std::min(ny - 1, y0 + 1);
    const size_t z1 = std::min(nz - 1, z0 + 1);
    const double ax = (x0 == x1) ? 0.0 : (fx - static_cast<double>(x0));
    const double ay = (y0 == y1) ? 0.0 : (fy - static_cast<double>(y0));
    const double az = (z0 == z1) ? 0.0 : (fz - static_cast<double>(z0));
    const size_t pl = ny * nx;
    auto at = [&](size_t z, size_t y, size_t x) {
        return read_npy_as_double(vol, z * pl + y * nx + x);
    };
    const double c00 = at(z0, y0, x0) * (1.0 - ax) + at(z0, y0, x1) * ax;
    const double c01 = at(z0, y1, x0) * (1.0 - ax) + at(z0, y1, x1) * ax;
    const double c10 = at(z1, y0, x0) * (1.0 - ax) + at(z1, y0, x1) * ax;
    const double c11 = at(z1, y1, x0) * (1.0 - ax) + at(z1, y1, x1) * ax;
    const double c0 = c00 * (1.0 - ay) + c01 * ay;
    const double c1 = c10 * (1.0 - ay) + c11 * ay;
    out = c0 * (1.0 - az) + c1 * az;
    return std::isfinite(out);
}

struct CtRidgeMetrics {
    size_t samples = 0;
    double ct0_med = 0.0;
    double contrast_med = 0.0;
    double s_near_abs_med_um = 0.0;
    double le20um_pct = 0.0;
    size_t jumps_gt20um = 0;
};

CtRidgeMetrics compute_ct_ridge_adherence(
    const Grid& g, const MappedNpy& ct_vol, const Vec3& origin, const Vec3& spacing,
    double scan_um = 40.0, double step_um = 4.0, size_t max_samples = 4000) {
    CtRidgeMetrics res;
    std::vector<size_t> valid_idx;
    valid_idx.reserve(g.msk.size());
    for (size_t i = 0; i < g.msk.size(); ++i) {
        if (g.msk[i] != 0) valid_idx.push_back(i);
    }
    if (valid_idx.empty()) return res;
    const size_t stride = std::max<size_t>(1, valid_idx.size() / max_samples);
    std::vector<double> offs;
    for (double o = -scan_um; o <= scan_um + 0.5 * step_um; o += step_um) offs.push_back(o);
    size_t zero_idx = 0;
    for (size_t k = 1; k < offs.size(); ++k) {
        if (std::abs(offs[k]) < std::abs(offs[zero_idx])) zero_idx = k;
    }

    std::vector<double> ct0s, contrasts, s_near_abs;
    std::vector<double> row(offs.size());
    for (size_t vi = 0; vi < valid_idx.size(); vi += stride) {
        const size_t id = valid_idx[vi];
        const double nl = norm3(g.nrm[id]);
        if (!(nl > 1e-12 && std::isfinite(nl))) continue;
        const Vec3 nu{g.nrm[id][0] / nl, g.nrm[id][1] / nl, g.nrm[id][2] / nl};
        bool all_ok = true;
        double min_v = std::numeric_limits<double>::infinity();
        for (size_t k = 0; k < offs.size(); ++k) {
            const Vec3 qp{g.xyz[id][0] + offs[k] * nu[0],
                          g.xyz[id][1] + offs[k] * nu[1],
                          g.xyz[id][2] + offs[k] * nu[2]};
            double v = 0.0;
            if (!trilinear_sample_ct(ct_vol, qp, origin, spacing, v)) {
                all_ok = false;
                break;
            }
            row[k] = v;
            min_v = std::min(min_v, v);
        }
        if (!all_ok) continue;
        ct0s.push_back(row[zero_idx]);
        contrasts.push_back(row[zero_idx] - min_v);
        bool has_pk = false;
        size_t best_j = 0;
        for (size_t j = 1; j + 1 < offs.size(); ++j) {
            if (row[j] >= row[j - 1] && row[j] > row[j + 1]) {
                if (!has_pk || std::abs(offs[j]) < std::abs(offs[best_j])) {
                    best_j = j;
                    has_pk = true;
                }
            }
        }
        if (!has_pk) {
            best_j = 0;
            for (size_t j = 1; j < offs.size(); ++j) {
                if (row[j] > row[best_j]) best_j = j;
            }
        }
        const double sn = std::abs(offs[best_j]);
        s_near_abs.push_back(sn);
        if (sn > 20.0) ++res.jumps_gt20um;
    }
    if (s_near_abs.empty()) return res;
    res.samples = s_near_abs.size();
    res.ct0_med = percentile(ct0s, 0.5);
    res.contrast_med = percentile(contrasts, 0.5);
    res.s_near_abs_med_um = percentile(s_near_abs, 0.5);
    res.le20um_pct = 100.0 * static_cast<double>(res.samples - res.jumps_gt20um) /
                     static_cast<double>(res.samples);
    return res;
}

struct CellKey {
    int64_t x, y, z;
    bool operator==(const CellKey& o) const { return x == o.x && y == o.y && z == o.z; }
};

struct CellHash {
    size_t operator()(const CellKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(k.x) * 0x9e3779b97f4a7c15ULL;
        h ^= static_cast<uint64_t>(k.y) * 0xbf58476d1ce4e5b9ULL + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= static_cast<uint64_t>(k.z) * 0x94d049bb133111ebULL + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return static_cast<size_t>(h);
    }
};

inline CellKey make_cell(const Vec3& p, double cell) {
    return {static_cast<int64_t>(std::floor(p[0] / cell)),
            static_cast<int64_t>(std::floor(p[1] / cell)),
            static_cast<int64_t>(std::floor(p[2] / cell))};
}

std::pair<std::vector<Vec3>, double> subsample_grid_points(const Grid& g, size_t max_pts = 25000) {
    size_t n_valid = 0;
    for (uint8_t m : g.msk) {
        if (m != 0) ++n_valid;
    }
    if (n_valid == 0) return {{}, 0.0};
    const size_t step = std::max<size_t>(
        1, static_cast<size_t>(std::ceil(std::sqrt(static_cast<double>(n_valid) / static_cast<double>(max_pts)))));
    std::vector<Vec3> pts;
    pts.reserve((g.h / step + 1) * (g.w / step + 1));
    std::vector<double> r_steps, c_steps;
    for (size_t r = 0; r < g.h; r += step) {
        for (size_t c = 0; c < g.w; c += step) {
            if (!g.valid(r, c)) continue;
            pts.push_back(g.p(r, c));
            if (r + step < g.h && g.valid(r + step, c)) {
                r_steps.push_back(norm3(sub3(g.p(r + step, c), g.p(r, c))));
            }
            if (c + step < g.w && g.valid(r, c + step)) {
                c_steps.push_back(norm3(sub3(g.p(r, c + step), g.p(r, c))));
            }
        }
    }
    double est_gap = 0.0;
    if (!r_steps.empty()) est_gap = std::max(est_gap, percentile(r_steps, 0.95));
    if (!c_steps.empty()) est_gap = std::max(est_gap, percentile(c_steps, 0.95));
    return {std::move(pts), est_gap};
}

std::vector<double> nearest_signed_distances(
    const Grid& src, const std::vector<Vec3>& dst_pts, size_t max_samples = 4000, double cell_um = 200.0) {
    std::vector<size_t> valid_idx;
    valid_idx.reserve(src.msk.size());
    for (size_t i = 0; i < src.msk.size(); ++i) {
        if (src.msk[i] != 0) valid_idx.push_back(i);
    }
    if (valid_idx.empty() || dst_pts.empty()) return {};
    const size_t stride = std::max<size_t>(1, valid_idx.size() / max_samples);
    const double cell = std::max(200.0, cell_um);
    std::unordered_map<CellKey, std::vector<size_t>, CellHash> buckets;
    buckets.reserve(dst_pts.size());
    for (size_t i = 0; i < dst_pts.size(); ++i) {
        buckets[make_cell(dst_pts[i], cell)].push_back(i);
    }
    std::vector<double> out;
    for (size_t vi = 0; vi < valid_idx.size(); vi += stride) {
        const size_t id = valid_idx[vi];
        const double nl = norm3(src.nrm[id]);
        if (!(nl > 1e-12 && std::isfinite(nl))) continue;
        const Vec3 nu{src.nrm[id][0] / nl, src.nrm[id][1] / nl, src.nrm[id][2] / nl};
        const Vec3& p = src.xyz[id];
        const CellKey ck = make_cell(p, cell);
        bool found = false;
        double best_d2 = std::numeric_limits<double>::infinity();
        Vec3 best_diff{};
        for (int64_t dz = -1; dz <= 1; ++dz) {
            for (int64_t dy = -1; dy <= 1; ++dy) {
                for (int64_t dx = -1; dx <= 1; ++dx) {
                    const auto it = buckets.find({ck.x + dx, ck.y + dy, ck.z + dz});
                    if (it == buckets.end()) continue;
                    for (size_t j : it->second) {
                        const Vec3 diff = sub3(dst_pts[j], p);
                        const double d2 = dot3(diff, diff);
                        if (d2 < best_d2) {
                            best_d2 = d2;
                            best_diff = diff;
                            found = true;
                        }
                    }
                }
            }
        }
        if (found) out.push_back(dot3(best_diff, nu));
    }
    if (!out.empty() && percentile(out, 0.5) < 0.0) {
        for (double& x : out) x = -x;
    }
    return out;
}

struct SeamEntry {
    double z_um = 0.0;
    size_t count = 0;
    double step_med_um = 0.0;
    double step_p95_um = 0.0;
};

struct SeamMetrics {
    size_t interior_count = 0;
    double interior_step_med_um = 0.0;
    double interior_step_p95_um = 0.0;
    std::vector<SeamEntry> seams;
};

// Check both adjacent-row and adjacent-column XYZ steps near Z seams vs interior.
SeamMetrics compute_seam_continuity(
    const Grid& g, const std::vector<double>& seam_z_list, double band_um = 40.0) {
    SeamMetrics m;
    if (g.h < 3 || g.w < 3 || seam_z_list.empty()) return m;
    struct EdgeStep { double zmid, len; bool near; };
    std::vector<EdgeStep> edges;
    edges.reserve((g.h - 1) * g.w + g.h * (g.w - 1));
    for (size_t r = 0; r + 1 < g.h; ++r) {
        for (size_t c = 0; c < g.w; ++c) {
            if (!(g.valid(r, c) && g.valid(r + 1, c))) continue;
            const Vec3& a = g.p(r, c);
            const Vec3& b = g.p(r + 1, c);
            edges.push_back({0.5 * (a[2] + b[2]), norm3(sub3(b, a)), false});
        }
    }
    for (size_t r = 0; r < g.h; ++r) {
        for (size_t c = 0; c + 1 < g.w; ++c) {
            if (!(g.valid(r, c) && g.valid(r, c + 1))) continue;
            const Vec3& a = g.p(r, c);
            const Vec3& b = g.p(r, c + 1);
            edges.push_back({0.5 * (a[2] + b[2]), norm3(sub3(b, a)), false});
        }
    }
    for (double sz : seam_z_list) {
        std::vector<double> vals;
        for (auto& e : edges) {
            if (std::abs(e.zmid - sz) <= band_um) {
                e.near = true;
                vals.push_back(e.len);
            }
        }
        m.seams.push_back({sz, vals.size(), percentile(vals, 0.5), percentile(vals, 0.95)});
    }
    std::vector<double> intr;
    for (const auto& e : edges) {
        if (!e.near) intr.push_back(e.len);
    }
    m.interior_count = intr.size();
    m.interior_step_med_um = percentile(intr, 0.5);
    m.interior_step_p95_um = percentile(intr, 0.95);
    return m;
}

struct RefMetrics {
    size_t count = 0;
    double abs_perp_med_um = 0.0;
    double abs_perp_p95_um = 0.0;
    double abs_perp_max_um = 0.0;
};

RefMetrics compute_reference_distances(const Grid& g, const std::vector<Vec3>& ref_pts) {
    RefMetrics m;
    if (ref_pts.empty()) return m;
    const double cell = 200.0;
    std::unordered_map<CellKey, std::vector<size_t>, CellHash> buckets;
    for (size_t i = 0; i < g.msk.size(); ++i) {
        if (g.msk[i] != 0) buckets[make_cell(g.xyz[i], cell)].push_back(i);
    }
    if (buckets.empty()) return m;
    std::vector<double> dists;
    for (const Vec3& rp : ref_pts) {
        const CellKey ck = make_cell(rp, cell);
        bool found = false;
        double best_d2 = std::numeric_limits<double>::infinity();
        size_t best_id = 0;
        Vec3 best_diff{};
        for (int64_t dz = -1; dz <= 1; ++dz) {
            for (int64_t dy = -1; dy <= 1; ++dy) {
                for (int64_t dx = -1; dx <= 1; ++dx) {
                    const auto it = buckets.find({ck.x + dx, ck.y + dy, ck.z + dz});
                    if (it == buckets.end()) continue;
                    for (size_t id : it->second) {
                        const Vec3 diff = sub3(rp, g.xyz[id]);
                        const double d2 = dot3(diff, diff);
                        if (d2 < best_d2) {
                            best_d2 = d2;
                            best_id = id;
                            best_diff = diff;
                            found = true;
                        }
                    }
                }
            }
        }
        if (!found) continue;
        const double nl = norm3(g.nrm[best_id]);
        if (nl > 1e-12 && std::isfinite(nl)) {
            dists.push_back(std::abs(dot3(best_diff, g.nrm[best_id]) / nl));
        }
    }
    if (dists.empty()) return m;
    m.count = dists.size();
    m.abs_perp_med_um = percentile(dists, 0.5);
    m.abs_perp_p95_um = percentile(dists, 0.95);
    m.abs_perp_max_um = *std::max_element(dists.begin(), dists.end());
    return m;
}

struct PairReport {
    std::string pair;
    size_t samples = 0;
    size_t neg_count = 0;
    double min_um = 0.0;
    double p05_um = 0.0;
    double med_um = 0.0;
    double p95_um = 0.0;
};

struct SheetReport {
    std::string name;
    GeomMetrics geom;
    bool has_ct = false;
    CtRidgeMetrics ct;
    bool has_seams = false;
    SeamMetrics seams;
    bool has_ref = false;
    RefMetrics ref;
};

struct AuditReport {
    bool geometry_checks_clean = true;
    bool turn_separation_clean = true;
    std::vector<std::pair<std::string, std::string>> input_digests;
    std::vector<SheetReport> sheets;
    std::vector<PairReport> pairs;
};

AuditReport evaluate_config(const wf::flow::Json& cfg, const fs::path& base_dir) {
    const double pitch_um = cfg.at("pitch_um").number();
    check(pitch_um > 0.0 && std::isfinite(pitch_um), "pitch_um must be positive");
    const auto& sheets_cfg = cfg.at("sheets").array();
    check(!sheets_cfg.empty(), "config.sheets must be non-empty");

    MappedNpy ct_vol;
    bool has_ct = false;
    Vec3 ct_origin{0.0, 0.0, 0.0};
    Vec3 ct_spacing{1.0, 1.0, 1.0};
    if (cfg.has("ct") && !cfg.at("ct").is_null() && !cfg.at("ct").str().empty()) {
        const fs::path ct_path = fs::weakly_canonical(base_dir / cfg.at("ct").str());
        ct_vol = MappedNpy(ct_path.string());
        check(ct_vol.shape().size() == 3, "expected 3D CT npy volume");
        const auto& org = cfg.at("ct_origin_xyz").array();
        const auto& spc = cfg.at("ct_spacing_xyz").array();
        check(org.size() == 3 && spc.size() == 3, "ct_origin_xyz/ct_spacing_xyz must have 3 elements");
        for (size_t d = 0; d < 3; ++d) {
            ct_origin[d] = org[d].number();
            ct_spacing[d] = spc[d].number();
            check(ct_spacing[d] > 0.0, "ct_spacing_xyz must be positive");
        }
        has_ct = true;
    }

    std::vector<double> seam_z_list;
    if (cfg.has("seam_z_um")) {
        for (const auto& zj : cfg.at("seam_z_um").array()) {
            seam_z_list.push_back(zj.number());
        }
    }

    AuditReport out;
    std::vector<Grid> loaded;
    loaded.reserve(sheets_cfg.size());

    for (const auto& sc : sheets_cfg) {
        const std::string name = sc.at("name").str();
        const fs::path gdir = fs::weakly_canonical(base_dir / sc.at("dir").str());
        Grid g = load_grid_dir(name, gdir);
        out.input_digests.emplace_back(name + "/xyz.npy", sha256_file(gdir / "xyz.npy"));

        SheetReport sr;
        sr.name = name;
        sr.geom = compute_geometry_metrics(g, pitch_um);
        if (sr.geom.st_gt15_count > 0 || sr.geom.align_neg > 0 || sr.geom.degenerate_tris > 0) {
            out.geometry_checks_clean = false;
        }
        if (has_ct) {
            sr.has_ct = true;
            sr.ct = compute_ct_ridge_adherence(g, ct_vol, ct_origin, ct_spacing);
        }
        if (!seam_z_list.empty()) {
            sr.has_seams = true;
            sr.seams = compute_seam_continuity(g, seam_z_list);
        }
        if (sc.has("ref_points_npy") && !sc.at("ref_points_npy").is_null() &&
            !sc.at("ref_points_npy").str().empty()) {
            const fs::path rpath = fs::weakly_canonical(base_dir / sc.at("ref_points_npy").str());
            MappedNpy rn(rpath.string());
            check(rn.shape().size() == 2 && rn.shape()[1] == 3, "ref_points_npy must have shape (N, 3)");
            std::vector<Vec3> rpts(rn.shape()[0]);
            for (size_t i = 0; i < rn.shape()[0]; ++i) {
                rpts[i] = {read_npy_as_double(rn, i * 3 + 0),
                           read_npy_as_double(rn, i * 3 + 1),
                           read_npy_as_double(rn, i * 3 + 2)};
            }
            sr.has_ref = true;
            sr.ref = compute_reference_distances(g, rpts);
        }
        out.sheets.push_back(std::move(sr));
        loaded.push_back(std::move(g));
    }

    for (size_t i = 0; i + 1 < loaded.size(); ++i) {
        const auto [d_pts, d_gap] = subsample_grid_points(loaded[i + 1]);
        const auto sdist = nearest_signed_distances(
            loaded[i], d_pts, 4000, std::max(200.0, 2.5 * d_gap));
        PairReport pr;
        pr.pair = loaded[i].name + "->" + loaded[i + 1].name;
        pr.samples = sdist.size();
        for (double x : sdist) {
            if (x <= 0.0) ++pr.neg_count;
        }
        if (pr.neg_count > 0) out.turn_separation_clean = false;
        if (!sdist.empty()) {
            pr.min_um = *std::min_element(sdist.begin(), sdist.end());
            pr.p05_um = percentile(sdist, 0.05);
            pr.med_um = percentile(sdist, 0.5);
            pr.p95_um = percentile(sdist, 0.95);
        }
        out.pairs.push_back(std::move(pr));
    }
    return out;
}

std::string format_report_json(const AuditReport& r) {
    using wf::flow::quote_json;
    std::ostringstream o;
    // Never auto-promote physical_registration or decision without blind external attestation.
    o << "{\n"
      << "  \"schema\": \"paris4-physical-audit-v1\",\n"
      << "  \"decision\": \"NO_GO / BLOCKED\",\n"
      << "  \"physical_registration\": \"PENDING\",\n"
      << "  \"physical_acceptance\": false,\n"
      << "  \"geometry_checks_clean\": " << (r.geometry_checks_clean ? "true" : "false") << ",\n"
      << "  \"turn_separation_clean\": " << (r.turn_separation_clean ? "true" : "false") << ",\n"
      << "  \"input_digests\": {\n";
    for (size_t i = 0; i < r.input_digests.size(); ++i) {
        o << "    " << quote_json(r.input_digests[i].first) << ": "
          << quote_json(r.input_digests[i].second)
          << (i + 1 < r.input_digests.size() ? "," : "") << "\n";
    }
    o << "  },\n  \"sheets\": [\n";
    for (size_t i = 0; i < r.sheets.size(); ++i) {
        const auto& s = r.sheets[i];
        o << "    {\n"
          << "      \"name\": " << quote_json(s.name) << ",\n"
          << "      \"geometry\": {\n"
          << "        \"triangles\": " << s.geom.triangles << ",\n"
          << "        \"degenerate_tris\": " << s.geom.degenerate_tris << ",\n"
          << "        \"max_grid_stretch\": " << json_double(s.geom.max_grid_stretch) << ",\n"
          << "        \"p95_grid_stretch\": " << json_double(s.geom.p95_grid_stretch) << ",\n"
          << "        \"st_gt15_count\": " << s.geom.st_gt15_count << ",\n"
          << "        \"st_gt15_pct\": " << json_double(s.geom.st_gt15_pct) << ",\n"
          << "        \"align_neg\": " << s.geom.align_neg << ",\n"
          << "        \"min_signed_align\": " << json_double(s.geom.min_signed_align) << "\n"
          << "      }";
        if (s.has_ct) {
            o << ",\n      \"ct_ridge\": {\n"
              << "        \"samples\": " << s.ct.samples << ",\n"
              << "        \"ct0_med\": " << json_double(s.ct.ct0_med) << ",\n"
              << "        \"contrast_med\": " << json_double(s.ct.contrast_med) << ",\n"
              << "        \"s_near_abs_med_um\": " << json_double(s.ct.s_near_abs_med_um) << ",\n"
              << "        \"le20um_pct\": " << json_double(s.ct.le20um_pct) << ",\n"
              << "        \"jumps_gt20um\": " << s.ct.jumps_gt20um << "\n"
              << "      }";
        }
        if (s.has_seams) {
            o << ",\n      \"z_seams\": {\n"
              << "        \"interior_count\": " << s.seams.interior_count << ",\n"
              << "        \"interior_step_med_um\": " << json_double(s.seams.interior_step_med_um) << ",\n"
              << "        \"interior_step_p95_um\": " << json_double(s.seams.interior_step_p95_um) << ",\n"
              << "        \"seams\": [\n";
            for (size_t j = 0; j < s.seams.seams.size(); ++j) {
                const auto& sm = s.seams.seams[j];
                o << "          {\"z_um\": " << json_double(sm.z_um)
                  << ", \"count\": " << sm.count
                  << ", \"step_med_um\": " << json_double(sm.step_med_um)
                  << ", \"step_p95_um\": " << json_double(sm.step_p95_um) << "}"
                  << (j + 1 < s.seams.seams.size() ? "," : "") << "\n";
            }
            o << "        ]\n      }";
        }
        if (s.has_ref) {
            o << ",\n      \"external_ref\": {\n"
              << "        \"count\": " << s.ref.count << ",\n"
              << "        \"abs_perp_med_um\": " << json_double(s.ref.abs_perp_med_um) << ",\n"
              << "        \"abs_perp_p95_um\": " << json_double(s.ref.abs_perp_p95_um) << ",\n"
              << "        \"abs_perp_max_um\": " << json_double(s.ref.abs_perp_max_um) << "\n"
              << "      }";
        }
        o << "\n    }" << (i + 1 < r.sheets.size() ? "," : "") << "\n";
    }
    o << "  ],\n  \"consecutive_pairs\": [\n";
    for (size_t i = 0; i < r.pairs.size(); ++i) {
        const auto& p = r.pairs[i];
        o << "    {\"pair\": " << quote_json(p.pair)
          << ", \"samples\": " << p.samples
          << ", \"neg_count\": " << p.neg_count
          << ", \"min_um\": " << json_double(p.min_um)
          << ", \"p05_um\": " << json_double(p.p05_um)
          << ", \"med_um\": " << json_double(p.med_um)
          << ", \"p95_um\": " << json_double(p.p95_um) << "}"
          << (i + 1 < r.pairs.size() ? "," : "") << "\n";
    }
    o << "  ]\n}\n";
    return o.str();
}

void make_cyl_sheet(
    const fs::path& out_dir, double radius, size_t nz, size_t nth, double pitch_um, bool stretch_spike = false) {
    fs::create_directories(out_dir);
    std::vector<double> xyz(nz * nth * 3, 0.0);
    std::vector<double> nrm(nz * nth * 3, 0.0);
    std::vector<uint8_t> msk(nz * nth, 1u);
    for (size_t r = 0; r < nz; ++r) {
        const double z = 40.0 + static_cast<double>(r) * pitch_um;
        for (size_t c = 0; c < nth; ++c) {
            const double th = -0.5 + (static_cast<double>(c) * pitch_um) / radius;
            const double rr = radius + ((stretch_spike && r == nz / 2 && c == nth / 2) ? 25.0 : 0.0);
            const size_t i = (r * nth + c) * 3;
            xyz[i + 0] = rr * std::cos(th);
            xyz[i + 1] = rr * std::sin(th);
            xyz[i + 2] = z;
            nrm[i + 0] = std::cos(th);
            nrm[i + 1] = std::sin(th);
            nrm[i + 2] = 0.0;
        }
    }
    wsm_ridge::save_npy_f64((out_dir / "xyz.npy").string(), {nz, nth, 3}, xyz.data());
    wsm_ridge::save_npy_f64((out_dir / "normals.npy").string(), {nz, nth, 3}, nrm.data());
    save_npy_bool(out_dir / "mask.npy", {nz, nth}, msk);
}

int run_self_test() {
    struct TempGuard {
        fs::path path;
        ~TempGuard() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    };
    const fs::path root = fs::temp_directory_path() / ("val_scroll_phys_cpp_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);
    TempGuard guard{root};

    const double pitch = 10.0;
    const std::array<double, 3> radii{180.0, 280.0, 380.0};
    const size_t nz = 24, nth = 30;
    const size_t cz = 32, cy = 90, cx = 90;
    const Vec3 origin{-50.0, -450.0, 0.0};
    const Vec3 spacing{10.0, 10.0, 10.0};
    std::vector<float> ct(cz * cy * cx, 0.0f);
    for (size_t z = 0; z < cz; ++z) {
        for (size_t y = 0; y < cy; ++y) {
            const double py = origin[1] + static_cast<double>(y) * spacing[1];
            for (size_t x = 0; x < cx; ++x) {
                const double px = origin[0] + static_cast<double>(x) * spacing[0];
                const double rad = std::hypot(px, py);
                double val = 0.0;
                for (double R : radii) {
                    const double d = (rad - R) / 8.0;
                    val += 200.0 * std::exp(-0.5 * d * d);
                }
                ct[(z * cy + y) * cx + x] = static_cast<float>(val);
            }
        }
    }
    save_npy_f32(root / "ct.npy", {cz, cy, cx}, ct);

    for (size_t idx = 0; idx < radii.size(); ++idx) {
        make_cyl_sheet(root / ("s" + std::to_string(idx)), radii[idx], nz, nth, pitch);
    }
    std::vector<double> ref_pts(12 * 3, 0.0);
    for (size_t k = 0; k < 12; ++k) {
        const double t = -0.3 + 0.6 * static_cast<double>(k) / 11.0;
        ref_pts[k * 3 + 0] = radii[1] * std::cos(t);
        ref_pts[k * 3 + 1] = radii[1] * std::sin(t);
        ref_pts[k * 3 + 2] = 80.0 + static_cast<double>(k) * 20.0;
    }
    wsm_ridge::save_npy_f64((root / "ref_s1.npy").string(), {12, 3}, ref_pts.data());

    const auto cfg = wf::flow::parse_json(R"({
      "pitch_um": 10.0,
      "ct": "ct.npy",
      "ct_origin_xyz": [-50.0, -450.0, 0.0],
      "ct_spacing_xyz": [10.0, 10.0, 10.0],
      "seam_z_um": [150.0],
      "sheets": [
        {"name": "turn0", "dir": "s0"},
        {"name": "turn1", "dir": "s1", "ref_points_npy": "ref_s1.npy"},
        {"name": "turn2", "dir": "s2"}
      ]
    })");
    const AuditReport rep = evaluate_config(cfg, root);
    const std::string rj = format_report_json(rep);
    check(rj.find("\"decision\": \"NO_GO / BLOCKED\"") != std::string::npos, "decision invariant broken");
    check(rj.find("\"physical_registration\": \"PENDING\"") != std::string::npos, "registration invariant broken");
    check(rj.find("\"physical_acceptance\": false") != std::string::npos, "acceptance invariant broken");
    check(rep.geometry_checks_clean, "expected clean geometry");
    check(rep.turn_separation_clean, "expected clean turn separation");
    for (const auto& sh : rep.sheets) {
        check(sh.geom.max_grid_stretch <= 1.05, "unexpected stretch");
        check(sh.geom.align_neg == 0, "unexpected align_neg");
        check(sh.ct.le20um_pct == 100.0, "expected 100% CT <=20um");
    }
    const double ref_max = rep.sheets[1].ref.abs_perp_max_um;
    check(rep.sheets[1].ref.count == 12 && ref_max < 1.0, "expected ref dist < 1 um");
    for (const auto& pr : rep.pairs) {
        check(pr.neg_count == 0 && pr.med_um > 80.0, "expected positive turn separation");
    }

    // Negative control 1: deliberate turn crossing.
    make_cyl_sheet(root / "s1_cross", 180.0, nz, nth, pitch);
    const auto cfg_cross = wf::flow::parse_json(R"({
      "pitch_um": 10.0,
      "sheets": [
        {"name": "turn0", "dir": "s0"},
        {"name": "turn1_cross", "dir": "s1_cross"}
      ]
    })");
    const AuditReport rep_cross = evaluate_config(cfg_cross, root);
    check(!rep_cross.turn_separation_clean && rep_cross.pairs[0].neg_count > 0,
          "crossing negative control failed");

    // Negative control 2: deliberate stretch spike.
    make_cyl_sheet(root / "s1_spike", 280.0, nz, nth, pitch, true);
    const auto cfg_spike = wf::flow::parse_json(R"({
      "pitch_um": 10.0,
      "sheets": [{"name": "turn1_spike", "dir": "s1_spike"}]
    })");
    const AuditReport rep_spike = evaluate_config(cfg_spike, root);
    check(!rep_spike.geometry_checks_clean && rep_spike.sheets[0].geom.st_gt15_count > 0,
          "stretch spike negative control failed");

    // Column-oriented seam check (transpose (r, c) so Z runs along columns).
    Grid s1 = load_grid_dir("s1", root / "s1");
    Grid s1_t;
    s1_t.name = "s1_t";
    s1_t.h = s1.w;
    s1_t.w = s1.h;
    s1_t.xyz.resize(s1.h * s1.w);
    s1_t.nrm.resize(s1.h * s1.w);
    s1_t.msk.resize(s1.h * s1.w);
    for (size_t r = 0; r < s1.h; ++r) {
        for (size_t c = 0; c < s1.w; ++c) {
            const size_t dst = c * s1_t.w + r;
            s1_t.xyz[dst] = s1.p(r, c);
            if (r >= 12) s1_t.xyz[dst][2] += 15.0;
            s1_t.nrm[dst] = s1.n(r, c);
            s1_t.msk[dst] = s1.msk[r * s1.w + c];
        }
    }
    const SeamMetrics sm_t = compute_seam_continuity(s1_t, {162.5}, 25.0);
    check(!sm_t.seams.empty() && sm_t.seams[0].count > 0 && sm_t.seams[0].step_p95_um > 20.0,
          "column-oriented seam check failed");

    // Suppress unused constant warning if kPi unused elsewhere.
    (void)kPi;

    std::cout << std::fixed << std::setprecision(4)
              << "SELF_TEST=PASS max_st=" << rep.sheets[1].geom.max_grid_stretch
              << std::setprecision(1) << " le20=" << rep.sheets[1].ct.le20um_pct << "%"
              << std::setprecision(4) << " ref_max_um=" << ref_max
              << " neg_cross=" << rep_cross.pairs[0].neg_count
              << " neg_spike_gt15=" << rep_spike.sheets[0].geom.st_gt15_count << "\n";
    return 0;
}

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [--config <cfg.json> --output <PHYSICAL_AUDIT.json> | --self-test | --help]\n"
              << "Blind 3-turn physical validation and audit harness (C++20).\n"
              << "Never weakens surface_audit.cpp or promotes NO_GO / BLOCKED / PENDING.\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string config_path;
        std::string output_path;
        bool self_test = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                print_usage(argv[0]);
                return 0;
            } else if (arg == "--self-test") {
                self_test = true;
            } else if (arg == "--config" && i + 1 < argc) {
                config_path = argv[++i];
            } else if (arg == "--output" && i + 1 < argc) {
                output_path = argv[++i];
            } else {
                throw std::runtime_error("unknown or incomplete argument: " + arg);
            }
        }
        if (self_test) return run_self_test();
        if (config_path.empty() || output_path.empty()) {
            throw std::runtime_error("--config and --output are required unless --self-test is set");
        }
        const fs::path cpath = fs::weakly_canonical(config_path);
        const auto cfg = wf::flow::read_json(cpath);
        const AuditReport rep = evaluate_config(cfg, cpath.parent_path());
        const fs::path opath(output_path);
        if (opath.has_parent_path()) fs::create_directories(opath.parent_path());
        std::ofstream f(opath, std::ios::binary | std::ios::trunc);
        check(bool(f), "open output failed: " + opath.string());
        const std::string text = format_report_json(rep);
        f.write(text.data(), static_cast<std::streamsize>(text.size()));
        check(bool(f), "write output failed: " + opath.string());
        std::cout << "WROTE " << opath.string()
                  << " decision=NO_GO / BLOCKED"
                  << " geom_clean=" << (rep.geometry_checks_clean ? "true" : "false")
                  << " sep_clean=" << (rep.turn_separation_clean ? "true" : "false") << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
