#pragma once
// Direct zero-copy winding_tiles.json ingestion (bypassing scroll prepare disk
// cascade) and warm-start --init-sol trilinear loader for wsm_ridge_global_cuda.

#include "wsm_ridge_bands.hpp"
#include "wsm_ridge_common.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace wsm_ridge {

struct NpzMemberView {
    std::string descr;
    std::vector<size_t> shape;
    size_t elem_count = 0;
    size_t elem_size = 0;
    const unsigned char* data = nullptr;
};

// Zero-copy mmap reader for uncompressed NPZ (stored ZIP) archives emitted by sprezzatura-nn.
class MappedNpz {
    int fd_ = -1;
    void* map_ = MAP_FAILED;
    size_t map_size_ = 0;
    std::map<std::string, NpzMemberView> members_;

    static uint16_t rd16(const unsigned char* p) {
        return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
    }
    static uint32_t rd32(const unsigned char* p) {
        return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    }

    static NpzMemberView parse_npy_mem(const unsigned char* p, size_t len, const std::string& where) {
        check(len >= 10 && std::memcmp(p, "\x93NUMPY", 6) == 0, "bad npy magic in npz: " + where);
        const uint8_t maj = p[6];
        size_t hlen = 0, prefix = 0;
        if (maj == 1) { hlen = rd16(p + 8); prefix = 10; }
        else if (maj == 2 || maj == 3) { check(len >= 12, "short npy v2 header: " + where); hlen = rd32(p + 8); prefix = 12; }
        else throw std::runtime_error("unsupported npy version in npz: " + where);
        check(prefix + hlen <= len, "truncated npy header in npz: " + where);
        const std::string hdr(reinterpret_cast<const char*>(p + prefix), hlen);

        NpzMemberView mv;
        const auto dp = hdr.find("'descr'");
        const auto dp2 = (dp == std::string::npos) ? hdr.find("\"descr\"") : dp;
        check(dp2 != std::string::npos, "missing descr in npz member: " + where);
        const auto q1 = hdr.find_first_of("'\"", dp2 + 7);
        check(q1 != std::string::npos, "malformed descr in npz member: " + where);
        const auto q2 = hdr.find(hdr[q1], q1 + 1);
        check(q2 != std::string::npos, "unterminated descr in npz member: " + where);
        mv.descr = hdr.substr(q1 + 1, q2 - q1 - 1);
        mv.elem_size = npy_elem_size(mv.descr);

        const auto sp = hdr.find("shape");
        check(sp != std::string::npos, "missing shape in npz member: " + where);
        const auto p1 = hdr.find('(', sp);
        const auto p2 = hdr.find(')', p1);
        check(p1 != std::string::npos && p2 != std::string::npos, "malformed shape in npz member: " + where);
        const std::string ss = hdr.substr(p1 + 1, p2 - p1 - 1);
        size_t pos = 0, elems = 1;
        while (pos < ss.size()) {
            while (pos < ss.size() && (ss[pos] == ' ' || ss[pos] == ',' || ss[pos] == '\t')) ++pos;
            if (pos >= ss.size()) break;
            size_t e = pos;
            while (e < ss.size() && ss[e] >= '0' && ss[e] <= '9') ++e;
            check(e > pos, "non-integer shape in npz member: " + where);
            const size_t dim = std::stoull(ss.substr(pos, e - pos));
            mv.shape.push_back(dim);
            elems *= dim;
            pos = e;
        }
        mv.elem_count = elems;
        const size_t payload = elems * mv.elem_size;
        check(prefix + hlen + payload <= len, "truncated npy payload in npz: " + where);
        mv.data = p + prefix + hlen;
        return mv;
    }

public:
    explicit MappedNpz(const std::string& path) {
        fd_ = ::open(path.c_str(), O_RDONLY);
        check(fd_ >= 0, "open npz failed: " + path);
        struct stat st{};
        check(::fstat(fd_, &st) == 0 && st.st_size >= 22, "invalid npz file: " + path);
        map_size_ = static_cast<size_t>(st.st_size);
        map_ = ::mmap(nullptr, map_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        check(map_ != MAP_FAILED, "mmap npz failed: " + path);
        const auto* base = static_cast<const unsigned char*>(map_);
        size_t off = 0;
        while (off + 30 <= map_size_) {
            const uint32_t sig = rd32(base + off);
            if (sig != 0x04034b50u) break;
            const uint16_t method = rd16(base + off + 8);
            const uint32_t comp_sz = rd32(base + off + 18);
            const uint16_t name_len = rd16(base + off + 26);
            const uint16_t extra_len = rd16(base + off + 28);
            check(method == 0, "compressed npz member unsupported in fast ingest: " + path);
            const size_t name_off = off + 30;
            const size_t data_off = name_off + name_len + extra_len;
            check(data_off + comp_sz <= map_size_, "truncated zip entry: " + path);
            std::string name(reinterpret_cast<const char*>(base + name_off), name_len);
            if (name.size() > 4 && name.compare(name.size() - 4, 4, ".npy") == 0) {
                name.resize(name.size() - 4);
            }
            members_[name] = parse_npy_mem(base + data_off, comp_sz, path + ":" + name);
            off = data_off + comp_sz;
        }
    }
    ~MappedNpz() {
        if (map_ != MAP_FAILED && map_size_ > 0) ::munmap(map_, map_size_);
        if (fd_ >= 0) ::close(fd_);
    }
    MappedNpz(const MappedNpz&) = delete;
    MappedNpz& operator=(const MappedNpz&) = delete;

    bool has(const std::string& key) const { return members_.count(key) > 0; }
    const NpzMemberView& get(const std::string& key) const {
        const auto it = members_.find(key);
        check(it != members_.end(), "missing npz member: " + key);
        return it->second;
    }
};

struct BandIngestResult {
    size_t nz = 0, ny = 0, nx = 0;
    double ox = 0.0, oy = 0.0, oz = 0.0, sp = 1.0;
    size_t tiles_used = 0;
    size_t tiles_skipped_air = 0;
    std::vector<float> Tx, Ty, Tz, W;
    std::vector<uint8_t> O;
};

// Direct parallel in-memory feathered blend of winding_tiles.json for Z-node slab [z0, z1).
// Eliminates scroll prepare's aligned-i/tile.npy, records.bin, and target/weights/observed.npy disk cascade.
inline BandIngestResult ingest_winding_manifest_band(
    const std::string& manifest_path,
    size_t z0, size_t z1,
    double unobserved_weight = 1e-3,
    double prob_threshold = 0.2) {
    check(z1 >= z0 + 2, "ingest_winding_manifest_band requires z1 >= z0 + 2");
    const std::filesystem::path mpath(manifest_path);
    const std::filesystem::path mdir = mpath.parent_path();
    std::ifstream mf(manifest_path, std::ios::binary);
    check(bool(mf), "open winding manifest failed: " + manifest_path);
    std::ostringstream ms;
    ms << mf.rdbuf();
    const MiniJson j = parse_json(ms.str());
    const std::string schema = j.at("schema").as_str();
    check(schema == "winding-tiles-v1" || schema == "winding-tiles-paged-v1",
          "unsupported winding manifest schema: " + schema);
    const double voxel_um = j.at("voxel_um").as_num();
    check(voxel_um > 0.0 && std::isfinite(voxel_um), "invalid voxel_um in winding manifest");

    struct TileEntry {
        std::string path;
        double ox = 0.0, oy = 0.0, oz = 0.0;
        size_t nz = 0, ny = 0, nx = 0;
        int sign = 1;
        bool air = false;
    };
    std::vector<TileEntry> all_tiles;
    auto push_tile = [&](const MiniJson& tj, int sign) {
        TileEntry t;
        t.path = (mdir / tj.at("path").as_str()).string();
        const auto& o = tj.at("origin_xyz").as_arr();
        const auto& s = tj.at("shape_zyx").as_arr();
        check(o.size() == 3 && s.size() == 3, "invalid tile origin/shape in manifest");
        t.ox = o[0].as_num(); t.oy = o[1].as_num(); t.oz = o[2].as_num();
        t.nz = s[0].as_sz(); t.ny = s[1].as_sz(); t.nx = s[2].as_sz();
        t.sign = sign;
        const auto& tobj = tj.as_obj();
        const auto ait = tobj.find("air");
        if (ait != tobj.end() && ait->second.is_bool()) t.air = ait->second.as_bool();
        all_tiles.push_back(std::move(t));
    };
    if (schema == "winding-tiles-v1") {
        const auto& tiles = j.at("tiles").as_arr();
        const auto& signs = j.at("tile_signs").as_arr();
        check(tiles.size() == signs.size() && !tiles.empty(), "tile/sign count mismatch");
        all_tiles.reserve(tiles.size());
        for (size_t i = 0; i < tiles.size(); ++i) push_tile(tiles[i], signs[i].as_int());
    } else {
        const auto& pages = j.at("pages").as_arr();
        for (size_t pi = 0; pi < pages.size(); ++pi) {
            const std::string ppath = (mdir / ("signed-tiles-" + std::to_string(pi) + ".json")).string();
            std::ifstream pf(ppath, std::ios::binary);
            check(bool(pf), "open signed tile page failed: " + ppath);
            std::ostringstream ps;
            ps << pf.rdbuf();
            const MiniJson pj = parse_json(ps.str());
            for (const auto& pair : pj.as_arr()) {
                const auto& pa = pair.as_arr();
                check(pa.size() == 2, "invalid paged tile entry");
                push_tile(pa[0], pa[1].as_int());
            }
        }
    }
    check(!all_tiles.empty(), "empty winding manifest");

    // Derive global bounding box in node coordinates.
    double min_ox = all_tiles[0].ox, min_oy = all_tiles[0].oy, min_oz = all_tiles[0].oz;
    double max_ex = all_tiles[0].ox + double(all_tiles[0].nx) * voxel_um;
    double max_ey = all_tiles[0].oy + double(all_tiles[0].ny) * voxel_um;
    double max_ez = all_tiles[0].oz + double(all_tiles[0].nz) * voxel_um;
    for (const auto& t : all_tiles) {
        min_ox = std::min(min_ox, t.ox);
        min_oy = std::min(min_oy, t.oy);
        min_oz = std::min(min_oz, t.oz);
        max_ex = std::max(max_ex, t.ox + double(t.nx) * voxel_um);
        max_ey = std::max(max_ey, t.oy + double(t.ny) * voxel_um);
        max_ez = std::max(max_ez, t.oz + double(t.nz) * voxel_um);
    }
    const size_t full_nz = static_cast<size_t>(std::llround((max_ez - min_oz) / voxel_um));
    const size_t full_ny = static_cast<size_t>(std::llround((max_ey - min_oy) / voxel_um));
    const size_t full_nx = static_cast<size_t>(std::llround((max_ex - min_ox) / voxel_um));
    check(z1 <= full_nz, "requested z1=" + std::to_string(z1) + " exceeds manifest full_nz=" + std::to_string(full_nz));

    BandIngestResult res;
    res.nz = z1 - z0;
    res.ny = full_ny;
    res.nx = full_nx;
    res.ox = min_ox;
    res.oy = min_oy;
    res.oz = min_oz + double(z0) * voxel_um;
    res.sp = voxel_um;
    const size_t plane = res.ny * res.nx;
    const size_t nodes = res.nz * plane;

    // Accumulate in double for exact parity with scroll prepare.
    std::vector<double> acc_tx(nodes, 0.0), acc_ty(nodes, 0.0), acc_tz(nodes, 0.0);
    std::vector<double> acc_p(nodes, 0.0), acc_w(nodes, 0.0);

    std::vector<size_t> active;
    for (size_t i = 0; i < all_tiles.size(); ++i) {
        const auto& t = all_tiles[i];
        const size_t tz0 = static_cast<size_t>(std::llround((t.oz - min_oz) / voxel_um));
        const size_t tz1 = tz0 + t.nz;
        if (tz1 <= z0 || tz0 >= z1) continue;
        if (t.air) { ++res.tiles_skipped_air; continue; }
        active.push_back(i);
    }
    res.tiles_used = active.size();

    // Sequential blend by Z-slab (zero race) with parallel decoding across tiles.
    // Wait: accumulating directly with OpenMP atomic double or per-slice loop is super fast.
    for (size_t ai = 0; ai < active.size(); ++ai) {
        const auto& t = all_tiles[active[ai]];
        MappedNpz npz(t.path);
        const auto& m_prob = npz.get("surface_prob");
        const auto& m_norm = npz.get("normal_xyz");
        const auto& m_grad = npz.get("grad_phi_xyz");
        const auto& m_feat = npz.get("feather");
        const bool grad_f8 = (m_grad.descr == "<f8");
        check(m_prob.descr == "<f4" && m_norm.descr == "<f4" && m_feat.descr == "<f4" &&
              (grad_f8 || m_grad.descr == "<f4"), "unexpected dtype in winding npz: " + t.path);
        const float* prob_p = reinterpret_cast<const float*>(m_prob.data);
        const float* norm_p = reinterpret_cast<const float*>(m_norm.data);
        const float* feat_p = reinterpret_cast<const float*>(m_feat.data);
        const double* grad_d = grad_f8 ? reinterpret_cast<const double*>(m_grad.data) : nullptr;
        const float* grad_f = grad_f8 ? nullptr : reinterpret_cast<const float*>(m_grad.data);

        const size_t tz0 = static_cast<size_t>(std::llround((t.oz - min_oz) / voxel_um));
        const size_t ty0 = static_cast<size_t>(std::llround((t.oy - min_oy) / voxel_um));
        const size_t tx0 = static_cast<size_t>(std::llround((t.ox - min_ox) / voxel_um));
        const size_t lz_beg = (z0 > tz0) ? (z0 - tz0) : 0;
        const size_t lz_end = std::min(t.nz, z1 - tz0);
        const double sgn = double(t.sign);

        #pragma omp parallel for schedule(static) if ((lz_end - lz_beg) * t.ny * t.nx >= 65536)
        for (size_t lz = lz_beg; lz < lz_end; ++lz) {
            const size_t gz = tz0 + lz - z0;
            for (size_t ly = 0; ly < t.ny; ++ly) {
                const size_t gy = ty0 + ly;
                const size_t tile_row = (lz * t.ny + ly) * t.nx;
                const size_t dst_row = gz * plane + gy * res.nx + tx0;
                for (size_t lx = 0; lx < t.nx; ++lx) {
                    const size_t ti = tile_row + lx;
                    const size_t di = dst_row + lx;
                    const double p = double(prob_p[ti]);
                    const double w = double(feat_p[ti]);
                    const double nxv = double(norm_p[3 * ti + 0]);
                    const double nyv = double(norm_p[3 * ti + 1]);
                    const double nzv = double(norm_p[3 * ti + 2]);
                    const double gxv = grad_f8 ? grad_d[3 * ti + 0] : double(grad_f[3 * ti + 0]);
                    const double gyv = grad_f8 ? grad_d[3 * ti + 1] : double(grad_f[3 * ti + 1]);
                    const double gzv = grad_f8 ? grad_d[3 * ti + 2] : double(grad_f[3 * ti + 2]);
                    const double proj = std::max(0.0, gxv * nxv + gyv * nyv + gzv * nzv);
                    const double sw = sgn * w;
                    acc_tx[di] += sw * ((1.0 - p) * gxv + p * proj * nxv);
                    acc_ty[di] += sw * ((1.0 - p) * gyv + p * proj * nyv);
                    acc_tz[di] += sw * ((1.0 - p) * gzv + p * proj * nzv);
                    acc_p[di] += w * p;
                    acc_w[di] += w;
                }
            }
        }
    }

    res.Tx.resize(nodes);
    res.Ty.resize(nodes);
    res.Tz.resize(nodes);
    res.W.resize(nodes);
    res.O.resize(nodes);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < nodes; ++i) {
        const double wsum = acc_w[i];
        if (wsum > 1e-12) {
            const double inv = 1.0 / wsum;
            const double prob = acc_p[i] * inv;
            res.Tx[i] = static_cast<float>(acc_tx[i] * inv);
            res.Ty[i] = static_cast<float>(acc_ty[i] * inv);
            res.Tz[i] = static_cast<float>(acc_tz[i] * inv);
            const bool obs = (prob >= prob_threshold);
            res.O[i] = obs ? 1u : 0u;
            res.W[i] = static_cast<float>(obs ? prob : unobserved_weight);
        } else {
            res.Tx[i] = 0.0f; res.Ty[i] = 0.0f; res.Tz[i] = 0.0f;
            res.O[i] = 0u;
            res.W[i] = static_cast<float>(unobserved_weight);
        }
    }
    return res;
}

// Load initial solution from .npy (exact shape OR trilinear prolongation from coarser grid).
inline std::vector<double> load_init_sol_resampled(const std::string& path, size_t nz, size_t ny, size_t nx) {
    MappedNpy arr(path);
    check(arr.shape().size() == 3, "--init-sol must be a 3D array");
    const size_t sz = arr.shape()[0], sy = arr.shape()[1], sx = arr.shape()[2];
    const size_t nodes = nz * ny * nx;
    std::vector<double> out(nodes, 0.0);
    if (sz == nz && sy == ny && sx == nx) {
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < nodes; ++i) out[i] = arr.as_double(i);
        out[0] = 0.0;
        return out;
    }
    const size_t spl = sy * sx, pl = ny * nx;
    const double rz = (nz > 1) ? double(sz - 1) / double(nz - 1) : 0.0;
    const double ry = (ny > 1) ? double(sy - 1) / double(ny - 1) : 0.0;
    const double rx = (nx > 1) ? double(sx - 1) / double(nx - 1) : 0.0;
    #pragma omp parallel for schedule(static)
    for (size_t z = 0; z < nz; ++z) {
        const double gz = double(z) * rz;
        const size_t z0 = (sz > 1) ? std::min(sz - 2, static_cast<size_t>(gz)) : 0;
        const size_t z1 = std::min(sz - 1, z0 + 1);
        const double tz = (z0 == z1) ? 0.0 : (gz - double(z0));
        for (size_t y = 0; y < ny; ++y) {
            const double gy = double(y) * ry;
            const size_t y0 = (sy > 1) ? std::min(sy - 2, static_cast<size_t>(gy)) : 0;
            const size_t y1 = std::min(sy - 1, y0 + 1);
            const double ty = (y0 == y1) ? 0.0 : (gy - double(y0));
            for (size_t x = 0; x < nx; ++x) {
                const double gx = double(x) * rx;
                const size_t x0 = (sx > 1) ? std::min(sx - 2, static_cast<size_t>(gx)) : 0;
                const size_t x1 = std::min(sx - 1, x0 + 1);
                const double tx = (x0 == x1) ? 0.0 : (gx - double(x0));
                auto g = [&](size_t cz, size_t cy, size_t cx) {
                    return arr.as_double(cz * spl + cy * sx + cx);
                };
                const double v00 = g(z0, y0, x0) * (1.0 - tx) + g(z0, y0, x1) * tx;
                const double v01 = g(z0, y1, x0) * (1.0 - tx) + g(z0, y1, x1) * tx;
                const double v10 = g(z1, y0, x0) * (1.0 - tx) + g(z1, y0, x1) * tx;
                const double v11 = g(z1, y1, x0) * (1.0 - tx) + g(z1, y1, x1) * tx;
                const double v0 = v00 * (1.0 - ty) + v01 * ty;
                const double v1 = v10 * (1.0 - ty) + v11 * ty;
                out[z * pl + y * nx + x] = v0 * (1.0 - tz) + v1 * tz;
            }
        }
    }
    out[0] = 0.0;
    return out;
}

}  // namespace wsm_ridge
