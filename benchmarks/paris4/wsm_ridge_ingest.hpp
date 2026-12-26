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
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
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
    std::vector<float> Tx, Ty, Tz, W, P;
    std::vector<uint8_t> O;
};

struct ProbPeaksStats {
    size_t probes_total = 0;
    size_t probes_valid = 0;
    size_t n_obs = 0;
    double p10 = 1.0;
    double p50 = 1.0;
    double p90 = 1.0;
    double mean_obs_scale = 1.0;
};

inline double pp_quantile_sorted(const std::vector<double>& s, double q) {
    if (s.empty()) return 1.0;
    const double pos = double(s.size() - 1) * q;
    const size_t i = static_cast<size_t>(pos);
    const size_t j = std::min(i + 1, s.size() - 1);
    return s[i] + (s[j] - s[i]) * (pos - double(i));
}

// 1D surface_prob peak-density pitch scaling matching verified Paris4 p12 apply_prob_peaks.
inline void apply_prob_peaks_inplace(
    size_t nz, size_t ny, size_t nx, double sp,
    const std::vector<float>& P, const std::vector<uint8_t>& O,
    std::vector<float>& Tx, std::vector<float>& Ty, std::vector<float>& Tz,
    ProbPeaksStats* stats = nullptr) {
    const size_t plane = ny * nx;
    const size_t nodes = nz * plane;
    check(P.size() == nodes && O.size() == nodes &&
          Tx.size() == nodes && Ty.size() == nodes && Tz.size() == nodes,
          "apply_prob_peaks_inplace buffer size mismatch");
    check(sp > 0.0 && std::isfinite(sp), "apply_prob_peaks_inplace invalid spacing");

    const double ds = 0.5 * sp;
    const int half_steps = std::max(4, static_cast<int>(std::llround(500.0 / ds)));
    const int M = 2 * half_steps + 1;
    const size_t stride = std::max<size_t>(1, static_cast<size_t>(std::llround(192.0 / sp)));
    const int min_dist = std::max(1, static_cast<int>(std::llround(48.0 / ds)));
    const double min_h = 0.20, min_prom = 0.10, min_obs_frac = 0.15, min_coh = 0.85;
    const double min_scale = 0.60, max_scale = 1.80;
    constexpr double kMaxSheetGapUm = 600.0;

    auto build_coords = [&](size_t dim) {
        std::vector<size_t> c;
        if (dim <= 1) { c.push_back(0); return c; }
        for (size_t v = 0; v < dim - 1; v += stride) c.push_back(v);
        if (c.empty() || c.back() != dim - 1) c.push_back(dim - 1);
        return c;
    };
    const auto cz = build_coords(nz), cy = build_coords(ny), cx = build_coords(nx);
    const size_t pzn = cz.size(), pyn = cy.size(), pxn = cx.size();
    const size_t pnodes = pzn * pyn * pxn;
    std::vector<uint8_t> valid(pnodes, 0);
    std::vector<double> u0(pnodes, 0.0);

    #pragma omp parallel
    {
        std::vector<double> prof(static_cast<size_t>(M));
        std::vector<uint8_t> in_bounds(static_cast<size_t>(M), 0);
        std::vector<uint8_t> ray_obs(static_cast<size_t>(M), 0);
        std::vector<double> ray_coh(static_cast<size_t>(M), 0.0);
        std::vector<double> ray_wrate(static_cast<size_t>(M), 0.0);
        std::vector<std::pair<int, double>> kept;
        std::vector<int> final_pks;
        std::vector<double> pk_pos;
        kept.reserve(32);
        final_pks.reserve(32);
        pk_pos.reserve(32);

        #pragma omp for collapse(2) schedule(dynamic, 1)
        for (size_t pz = 0; pz < pzn; ++pz) {
            for (size_t py = 0; py < pyn; ++py) {
                const size_t fz0 = cz[pz];
                const size_t z_lo = fz0 > 0 ? fz0 - 1 : 0;
                const size_t z_hi = std::min(nz - 1, fz0 + 1);
                const size_t fy0 = cy[py];
                const size_t y_lo = fy0 > 0 ? fy0 - 1 : 0;
                const size_t y_hi = std::min(ny - 1, fy0 + 1);
                for (size_t px = 0; px < pxn; ++px) {
                    const size_t fx0 = cx[px];
                    const size_t x_lo = fx0 > 0 ? fx0 - 1 : 0;
                    const size_t x_hi = std::min(nx - 1, fx0 + 1);
                    double tx = 0.0, ty = 0.0, tz = 0.0;
                    for (size_t zz = z_lo; zz <= z_hi; ++zz)
                        for (size_t yy = y_lo; yy <= y_hi; ++yy)
                            for (size_t xx = x_lo; xx <= x_hi; ++xx) {
                                const size_t gi = (zz * ny + yy) * nx + xx;
                                if (O[gi]) {
                                    tx += double(Tx[gi]);
                                    ty += double(Ty[gi]);
                                    tz += double(Tz[gi]);
                                }
                            }
                    const double nm = std::sqrt(tx * tx + ty * ty + tz * tz);
                    if (nm <= 1e-12) continue;
                    const double nx_u = tx / nm, ny_u = ty / nm, nz_u = tz / nm;

                    for (int k = 0; k < M; ++k) {
                        const size_t ku = static_cast<size_t>(k);
                        in_bounds[ku] = 0;
                        ray_obs[ku] = 0;
                        const double step_vox = (double(k - half_steps) * ds) / sp;
                        const double fx = double(fx0) + step_vox * nx_u;
                        const double fy = double(fy0) + step_vox * ny_u;
                        const double fz = double(fz0) + step_vox * nz_u;
                        if (!(fx >= 0.0 && fx <= double(nx - 1) &&
                              fy >= 0.0 && fy <= double(ny - 1) &&
                              fz >= 0.0 && fz <= double(nz - 1))) {
                            continue;
                        }
                        const size_t x0 = (nx > 1) ? std::min(nx - 2, static_cast<size_t>(std::floor(fx))) : 0;
                        const size_t y0 = (ny > 1) ? std::min(ny - 2, static_cast<size_t>(std::floor(fy))) : 0;
                        const size_t z0 = (nz > 1) ? std::min(nz - 2, static_cast<size_t>(std::floor(fz))) : 0;
                        const size_t x1 = std::min(nx - 1, x0 + 1);
                        const size_t y1 = std::min(ny - 1, y0 + 1);
                        const size_t z1 = std::min(nz - 1, z0 + 1);
                        const double ax = (x1 > x0) ? (fx - double(x0)) : 0.0;
                        const double ay = (y1 > y0) ? (fy - double(y0)) : 0.0;
                        const double az = (z1 > z0) ? (fz - double(z0)) : 0.0;
                        double pv = 0.0;
                        for (size_t dz = 0; dz < 2; ++dz) {
                            const size_t iz = dz ? z1 : z0;
                            const double wz = dz ? az : (1.0 - az);
                            for (size_t dy = 0; dy < 2; ++dy) {
                                const size_t iy = dy ? y1 : y0;
                                const double wy = wz * (dy ? ay : (1.0 - ay));
                                for (size_t dx = 0; dx < 2; ++dx) {
                                    const size_t ix = dx ? x1 : x0;
                                    const double wx = wy * (dx ? ax : (1.0 - ax));
                                    pv += wx * double(P[(iz * ny + iy) * nx + ix]);
                                }
                            }
                        }
                        if (!std::isfinite(pv)) continue;
                        in_bounds[ku] = 1;
                        prof[ku] = pv;

                        const size_t rx = std::min(nx - 1, static_cast<size_t>(std::llround(fx)));
                        const size_t ry = std::min(ny - 1, static_cast<size_t>(std::llround(fy)));
                        const size_t rz = std::min(nz - 1, static_cast<size_t>(std::llround(fz)));
                        const size_t gi = (rz * ny + ry) * nx + rx;
                        if (O[gi]) {
                            const double v0 = double(Tx[gi]), v1 = double(Ty[gi]), v2 = double(Tz[gi]);
                            const double vm = std::sqrt(v0 * v0 + v1 * v1 + v2 * v2);
                            if (vm > 1e-12) {
                                const double proj = v0 * nx_u + v1 * ny_u + v2 * nz_u;
                                ray_obs[ku] = 1;
                                ray_coh[ku] = proj / vm;
                                ray_wrate[ku] = proj;
                            }
                        }
                    }
                    if (!in_bounds[static_cast<size_t>(half_steps)]) continue;
                    int k_beg = half_steps;
                    while (k_beg > 0 && in_bounds[static_cast<size_t>(k_beg - 1)]) --k_beg;
                    int k_end = half_steps + 1;
                    while (k_end < M && in_bounds[static_cast<size_t>(k_end)]) ++k_end;
                    if (k_end < k_beg + 5) continue;

                    kept.clear();
                    for (int i = k_beg + 1; i < k_end - 1; ++i) {
                        const double val = prof[static_cast<size_t>(i)];
                        if (val >= prof[static_cast<size_t>(i - 1)] &&
                            val > prof[static_cast<size_t>(i + 1)] && val >= min_h) {
                            double lmin = val;
                            for (int j = i - 1; j >= k_beg; --j) {
                                const double pj = prof[static_cast<size_t>(j)];
                                if (pj > val) break;
                                if (pj < lmin) lmin = pj;
                            }
                            double rmin = val;
                            for (int j = i + 1; j < k_end; ++j) {
                                const double pj = prof[static_cast<size_t>(j)];
                                if (pj > val) break;
                                if (pj < rmin) rmin = pj;
                            }
                            if (val - std::max(lmin, rmin) >= min_prom) kept.emplace_back(i, val);
                        }
                    }
                    if (kept.size() < 2) continue;
                    std::sort(kept.begin(), kept.end(), [](const auto& a, const auto& b) {
                        return a.second > b.second;
                    });
                    final_pks.clear();
                    for (const auto& kv : kept) {
                        bool ok = true;
                        for (int fp : final_pks) {
                            if (std::abs(kv.first - fp) < min_dist) { ok = false; break; }
                        }
                        if (ok) final_pks.push_back(kv.first);
                    }
                    if (final_pks.size() < 2) continue;
                    std::sort(final_pks.begin(), final_pks.end());
                    pk_pos.resize(final_pks.size());
                    for (size_t m = 0; m < final_pks.size(); ++m) {
                        const size_t pi = static_cast<size_t>(final_pks[m]);
                        const double denom = prof[pi - 1] - 2.0 * prof[pi] + prof[pi + 1];
                        const double delta = (denom < -1e-12)
                                                 ? std::clamp(0.5 * (prof[pi - 1] - prof[pi + 1]) / denom, -0.5, 0.5)
                                                 : 0.0;
                        pk_pos[m] = (double(final_pks[m]) + delta) * ds;
                    }
                    double valid_sheets = 0.0;
                    double valid_wsm_turns = 0.0;
                    for (size_t m = 0; m + 1 < final_pks.size(); ++m) {
                        const double gap_um = pk_pos[m + 1] - pk_pos[m];
                        if (!(gap_um > 0.0 && gap_um <= kMaxSheetGapUm)) continue;
                        const int p0 = final_pks[m];
                        const int p1 = final_pks[m + 1];
                        size_t iv_obs = 0;
                        double iv_coh = 0.0, iv_wrate = 0.0;
                        for (int k = p0; k <= p1; ++k) {
                            const size_t ku = static_cast<size_t>(k);
                            if (ray_obs[ku]) {
                                ++iv_obs;
                                iv_coh += ray_coh[ku];
                                iv_wrate += ray_wrate[ku];
                            }
                        }
                        if (iv_obs == 0) continue;
                        const double iv_len = double(p1 - p0 + 1);
                        const double iv_obs_d = double(iv_obs);
                        if (iv_obs_d / iv_len < min_obs_frac ||
                            iv_coh / iv_obs_d < min_coh ||
                            iv_wrate / iv_obs_d <= 1e-9) continue;
                        valid_sheets += 1.0;
                        valid_wsm_turns += gap_um * (iv_wrate / iv_obs_d);
                    }
                    if (!(valid_sheets >= 1.0 && valid_wsm_turns > 1e-9)) continue;
                    const double raw_scale = valid_sheets / valid_wsm_turns;
                    if (!std::isfinite(raw_scale) || raw_scale < min_scale || raw_scale > max_scale) continue;
                    const size_t pidx = (pz * pyn + py) * pxn + px;
                    valid[pidx] = 1;
                    u0[pidx] = std::log(raw_scale);
                }
            }
        }
    }

    std::vector<double> raw_scales;
    for (size_t i = 0; i < pnodes; ++i) {
        if (valid[i]) raw_scales.push_back(std::exp(u0[i]));
    }
    std::sort(raw_scales.begin(), raw_scales.end());

    ProbPeaksStats st;
    st.probes_total = pnodes;
    st.probes_valid = raw_scales.size();
    st.p10 = pp_quantile_sorted(raw_scales, 0.1);
    st.p50 = pp_quantile_sorted(raw_scales, 0.5);
    st.p90 = pp_quantile_sorted(raw_scales, 0.9);
    if (raw_scales.empty()) {
        if (stats) *stats = st;
        return;
    }

    std::vector<double> u_filt = u0;
    #pragma omp parallel for schedule(static)
    for (size_t pz = 0; pz < pzn; ++pz) {
        std::vector<double> nb;
        nb.reserve(27);
        const size_t z0 = pz > 0 ? pz - 1 : 0, z1 = std::min(pzn - 1, pz + 1);
        for (size_t py = 0; py < pyn; ++py) {
            const size_t y0 = py > 0 ? py - 1 : 0, y1 = std::min(pyn - 1, py + 1);
            for (size_t px = 0; px < pxn; ++px) {
                const size_t idx = (pz * pyn + py) * pxn + px;
                if (!valid[idx]) continue;
                const size_t x0 = px > 0 ? px - 1 : 0, x1 = std::min(pxn - 1, px + 1);
                nb.clear();
                for (size_t zz = z0; zz <= z1; ++zz)
                    for (size_t yy = y0; yy <= y1; ++yy)
                        for (size_t xx = x0; xx <= x1; ++xx) {
                            const size_t j = (zz * pyn + yy) * pxn + xx;
                            if (valid[j]) nb.push_back(u0[j]);
                        }
                if (nb.size() >= 3) {
                    std::sort(nb.begin(), nb.end());
                    u_filt[idx] = pp_quantile_sorted(nb, 0.5);
                }
            }
        }
    }
    u0.swap(u_filt);

    std::vector<double> u(pnodes, 0.0), un(pnodes, 0.0);
    std::vector<uint8_t> seen = valid, seenn(pnodes, 0);
    for (size_t i = 0; i < pnodes; ++i) u[i] = valid[i] ? u0[i] : 0.0;
    const size_t pplane = pyn * pxn;
    for (int pass = 0; pass < 12; ++pass) {
        #pragma omp parallel for schedule(static)
        for (size_t pz = 0; pz < pzn; ++pz) {
            for (size_t py = 0; py < pyn; ++py) {
                for (size_t px = 0; px < pxn; ++px) {
                    const size_t i = (pz * pyn + py) * pxn + px;
                    double num = 0.0, den = 0.0;
                    bool has_nb = false;
                    if (valid[i]) { num += 2.0 * u0[i]; den += 2.0; }
                    auto acc = [&](size_t j) { if (seen[j]) { num += u[j]; den += 1.0; has_nb = true; } };
                    if (px > 0) acc(i - 1);
                    if (px + 1 < pxn) acc(i + 1);
                    if (py > 0) acc(i - pxn);
                    if (py + 1 < pyn) acc(i + pxn);
                    if (pz > 0) acc(i - pplane);
                    if (pz + 1 < pzn) acc(i + pplane);
                    if ((valid[i] || has_nb) && den > 0.0) { un[i] = num / den; seenn[i] = 1; }
                    else { un[i] = 0.0; seenn[i] = 0; }
                }
            }
        }
        u.swap(un);
        seen.swap(seenn);
    }

    std::vector<double> sc_grid(pnodes, 1.0);
    for (size_t i = 0; i < pnodes; ++i) sc_grid[i] = std::clamp(std::exp(u[i]), min_scale, max_scale);

    auto sample_sc = [&](size_t z, size_t y, size_t x) -> double {
        const size_t kz0 = (pzn > 1) ? std::min(z / stride, pzn - 2) : 0;
        const size_t ky0 = (pyn > 1) ? std::min(y / stride, pyn - 2) : 0;
        const size_t kx0 = (pxn > 1) ? std::min(x / stride, pxn - 2) : 0;
        const size_t kz1 = std::min(pzn - 1, kz0 + 1);
        const size_t ky1 = std::min(pyn - 1, ky0 + 1);
        const size_t kx1 = std::min(pxn - 1, kx0 + 1);
        const double tz = (kz1 > kz0) ? double(z - cz[kz0]) / double(cz[kz1] - cz[kz0]) : 0.0;
        const double ty = (ky1 > ky0) ? double(y - cy[ky0]) / double(cy[ky1] - cy[ky0]) : 0.0;
        const double tx = (kx1 > kx0) ? double(x - cx[kx0]) / double(cx[kx1] - cx[kx0]) : 0.0;
        double v = 0.0;
        for (size_t dz = 0; dz < 2; ++dz) {
            const size_t iz = dz ? kz1 : kz0;
            const double wz = dz ? tz : (1.0 - tz);
            for (size_t dy = 0; dy < 2; ++dy) {
                const size_t iy = dy ? ky1 : ky0;
                const double wy = wz * (dy ? ty : (1.0 - ty));
                for (size_t dx = 0; dx < 2; ++dx) {
                    const size_t ix = dx ? kx1 : kx0;
                    const double wx = wy * (dx ? tx : (1.0 - tx));
                    v += wx * sc_grid[(iz * pyn + iy) * pxn + ix];
                }
            }
        }
        return v;
    };

    double sum_s = 0.0;
    size_t n_obs = 0;
    #pragma omp parallel for reduction(+:sum_s,n_obs) schedule(static)
    for (size_t z = 0; z < nz; ++z) {
        for (size_t y = 0; y < ny; ++y) {
            const size_t rb = (z * ny + y) * nx;
            for (size_t x = 0; x < nx; ++x) {
                const size_t i = rb + x;
                if (O[i]) {
                    const double s = sample_sc(z, y, x);
                    Tx[i] = static_cast<float>(double(Tx[i]) * s);
                    Ty[i] = static_cast<float>(double(Ty[i]) * s);
                    Tz[i] = static_cast<float>(double(Tz[i]) * s);
                    sum_s += s;
                    ++n_obs;
                }
            }
        }
    }
    st.n_obs = n_obs;
    st.mean_obs_scale = n_obs ? (sum_s / double(n_obs)) : 1.0;
    if (stats) *stats = st;
}

// Direct parallel in-memory feathered blend of winding_tiles.json for Z-node slab [z0, z1).
struct ParsedWindingTile {
    std::string path;
    double ox = 0.0, oy = 0.0, oz = 0.0;
    size_t nz = 0, ny = 0, nx = 0;
    size_t tz0 = 0, ty0 = 0, tx0 = 0;
    int sign = 1;
    bool air = false;
};

struct ParsedWindingManifest {
    double voxel_um = 0.0;
    double min_ox = 0.0, min_oy = 0.0, min_oz = 0.0;
    size_t full_nz = 0, full_ny = 0, full_nx = 0;
    std::vector<ParsedWindingTile> tiles;
};

inline ParsedWindingManifest parse_winding_manifest(const std::string& manifest_path) {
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
    ParsedWindingManifest pm;
    pm.voxel_um = j.at("voxel_um").as_num();
    check(pm.voxel_um > 0.0 && std::isfinite(pm.voxel_um), "invalid voxel_um in winding manifest");

    auto push_tile = [&](const MiniJson& tj, int sign) {
        ParsedWindingTile t;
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
        pm.tiles.push_back(std::move(t));
    };
    if (schema == "winding-tiles-v1") {
        const auto& tiles = j.at("tiles").as_arr();
        const auto& signs = j.at("tile_signs").as_arr();
        check(tiles.size() == signs.size() && !tiles.empty(), "tile/sign count mismatch");
        pm.tiles.reserve(tiles.size());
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
    check(!pm.tiles.empty(), "empty winding manifest");

    pm.min_ox = pm.tiles[0].ox; pm.min_oy = pm.tiles[0].oy; pm.min_oz = pm.tiles[0].oz;
    double max_ex = pm.tiles[0].ox + double(pm.tiles[0].nx) * pm.voxel_um;
    double max_ey = pm.tiles[0].oy + double(pm.tiles[0].ny) * pm.voxel_um;
    double max_ez = pm.tiles[0].oz + double(pm.tiles[0].nz) * pm.voxel_um;
    for (const auto& t : pm.tiles) {
        pm.min_ox = std::min(pm.min_ox, t.ox);
        pm.min_oy = std::min(pm.min_oy, t.oy);
        pm.min_oz = std::min(pm.min_oz, t.oz);
        max_ex = std::max(max_ex, t.ox + double(t.nx) * pm.voxel_um);
        max_ey = std::max(max_ey, t.oy + double(t.ny) * pm.voxel_um);
        max_ez = std::max(max_ez, t.oz + double(t.nz) * pm.voxel_um);
    }
    pm.full_nz = static_cast<size_t>(std::llround((max_ez - pm.min_oz) / pm.voxel_um));
    pm.full_ny = static_cast<size_t>(std::llround((max_ey - pm.min_oy) / pm.voxel_um));
    pm.full_nx = static_cast<size_t>(std::llround((max_ex - pm.min_ox) / pm.voxel_um));
    for (auto& t : pm.tiles) {
        check(std::isfinite(t.ox) && std::isfinite(t.oy) && std::isfinite(t.oz),
              "non-finite tile origin in winding manifest: " + t.path);
        const long long rz = std::llround((t.oz - pm.min_oz) / pm.voxel_um);
        const long long ry = std::llround((t.oy - pm.min_oy) / pm.voxel_um);
        const long long rx = std::llround((t.ox - pm.min_ox) / pm.voxel_um);
        check(rz >= 0 && ry >= 0 && rx >= 0, "negative tile offset in winding manifest");
        t.tz0 = static_cast<size_t>(rz);
        t.ty0 = static_cast<size_t>(ry);
        t.tx0 = static_cast<size_t>(rx);
        check(t.tz0 <= pm.full_nz && t.nz <= pm.full_nz - t.tz0 &&
                  t.ty0 <= pm.full_ny && t.ny <= pm.full_ny - t.ty0 &&
                  t.tx0 <= pm.full_nx && t.nx <= pm.full_nx - t.tx0,
              "tile exceeds manifest bounds: " + t.path);
    }
    return pm;
}

// Reusable double accumulation buffers to avoid repeated multi-GB mmap/page-fault cycles across slabs.
struct BandIngestWorkspace {
    std::vector<double> acc_tx, acc_ty, acc_tz, acc_p, acc_w, acc_raw_mag;

    void prepare(size_t nodes, bool confidence_weights) {
        auto ensure_zero = [&](std::vector<double>& v, size_t n) {
            if (v.size() < n) {
                v.clear();
                v.resize(n);
            }
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; ++i) v[i] = 0.0;
        };
        ensure_zero(acc_tx, nodes);
        ensure_zero(acc_ty, nodes);
        ensure_zero(acc_tz, nodes);
        ensure_zero(acc_p, nodes);
        ensure_zero(acc_w, nodes);
        if (confidence_weights) ensure_zero(acc_raw_mag, nodes);
    }
};

// Eliminates scroll prepare's aligned-i/tile.npy, records.bin, and target/weights/observed.npy disk cascade.
inline BandIngestResult ingest_winding_manifest_band_parsed(
    const ParsedWindingManifest& pm,
    size_t z0, size_t z1,
    BandIngestWorkspace& ws,
    bool confidence_weights = true,
    double unobserved_weight = 1e-4,
    double prob_threshold = 0.2,
    bool keep_prob = false) {
    check(z1 >= z0 + 2, "ingest_winding_manifest_band requires z1 >= z0 + 2");
    check(z1 <= pm.full_nz, "requested z1=" + std::to_string(z1) + " exceeds manifest full_nz=" + std::to_string(pm.full_nz));

    BandIngestResult res;
    res.nz = z1 - z0;
    res.ny = pm.full_ny;
    res.nx = pm.full_nx;
    res.ox = pm.min_ox;
    res.oy = pm.min_oy;
    res.oz = pm.min_oz + double(z0) * pm.voxel_um;
    res.sp = pm.voxel_um;
    const size_t plane = res.ny * res.nx;
    const size_t nodes = res.nz * plane;

    // Parallel-zero reusable accumulation buffers (eliminates single-thread kernel page faults per slab).
    ws.prepare(nodes, confidence_weights);
    double* acc_tx = ws.acc_tx.data();
    double* acc_ty = ws.acc_ty.data();
    double* acc_tz = ws.acc_tz.data();
    double* acc_p = ws.acc_p.data();
    double* acc_w = ws.acc_w.data();
    double* acc_raw_mag = confidence_weights ? ws.acc_raw_mag.data() : nullptr;

    std::vector<size_t> active;
    for (size_t i = 0; i < pm.tiles.size(); ++i) {
        const auto& t = pm.tiles[i];
        const size_t tz1 = t.tz0 + t.nz;
        if (tz1 <= z0 || t.tz0 >= z1) continue;
        if (t.air) { ++res.tiles_skipped_air; continue; }
        active.push_back(i);
    }
    res.tiles_used = active.size();

    // Deterministic disjoint tile coloring: tiles within each color never overlap in (Z, Y, X),
    // enabling lock-free tile-level OpenMP parallelism with deterministic accumulation order.
    auto tiles_overlap = [&](size_t ia, size_t ib) -> bool {
        const auto& a = pm.tiles[ia];
        const auto& b = pm.tiles[ib];
        const size_t az0 = std::max(a.tz0, z0), az1 = std::min(a.tz0 + a.nz, z1);
        const size_t bz0 = std::max(b.tz0, z0), bz1 = std::min(b.tz0 + b.nz, z1);
        return (az0 < bz1 && bz0 < az1) &&
               (a.ty0 < b.ty0 + b.ny && b.ty0 < a.ty0 + a.ny) &&
               (a.tx0 < b.tx0 + b.nx && b.tx0 < a.tx0 + a.nx);
    };
    std::vector<std::vector<size_t>> color_groups;
    if (!active.empty()) {
        // Fast 2x2x2 bucket guess by tile extent, verified for exact disjointness; conflicts spill to extra colors.
        const size_t ref_z = std::max<size_t>(1, pm.tiles[active[0]].nz);
        const size_t ref_y = std::max<size_t>(1, pm.tiles[active[0]].ny);
        const size_t ref_x = std::max<size_t>(1, pm.tiles[active[0]].nx);
        color_groups.resize(8);
        for (size_t idx : active) {
            const auto& t = pm.tiles[idx];
            const size_t pref = (((t.tz0 / ref_z) & 1u) << 2u) |
                                (((t.ty0 / ref_y) & 1u) << 1u) |
                                ((t.tx0 / ref_x) & 1u);
            bool placed = false;
            for (size_t pass = 0; pass < color_groups.size(); ++pass) {
                const size_t c = (pref + pass) % color_groups.size();
                bool ok = true;
                for (size_t prev : color_groups[c]) {
                    if (tiles_overlap(idx, prev)) { ok = false; break; }
                }
                if (ok) {
                    color_groups[c].push_back(idx);
                    placed = true;
                    break;
                }
            }
            if (!placed) {
                color_groups.push_back({idx});
            }
        }
    }

    std::exception_ptr first_err;
    std::mutex err_mu;
    for (const auto& group : color_groups) {
        if (group.empty()) continue;
        const bool par_tiles = (group.size() > 1);
        #pragma omp parallel for schedule(dynamic, 1) if(par_tiles)
        for (size_t gi = 0; gi < group.size(); ++gi) {
            {
                std::lock_guard<std::mutex> lk(err_mu);
                if (first_err) continue;
            }
            try {
                const auto& t = pm.tiles[group[gi]];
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

                const size_t lz_beg = (z0 > t.tz0) ? (z0 - t.tz0) : 0;
                const size_t lz_end = std::min(t.nz, z1 - t.tz0);
                const double sgn = double(t.sign);

                #pragma omp parallel for schedule(static) if(!par_tiles)
                for (size_t lz = lz_beg; lz < lz_end; ++lz) {
                    const size_t gz = t.tz0 + lz - z0;
                    for (size_t ly = 0; ly < t.ny; ++ly) {
                        const size_t gy = t.ty0 + ly;
                        const size_t tile_row = (lz * t.ny + ly) * t.nx;
                        const size_t dst_row = gz * plane + gy * res.nx + t.tx0;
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
                            if (confidence_weights) {
                                acc_raw_mag[di] += w * std::sqrt(gxv * gxv + gyv * gyv + gzv * gzv);
                            }
                        }
                    }
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!first_err) first_err = std::current_exception();
            }
        }
        if (first_err) std::rethrow_exception(first_err);
    }

    res.Tx.resize(nodes);
    res.Ty.resize(nodes);
    res.Tz.resize(nodes);
    res.W.resize(nodes);
    res.O.resize(nodes);
    if (keep_prob) res.P.resize(nodes, 0.0f);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < nodes; ++i) {
        const double wsum = acc_w[i];
        if (wsum > 1e-12) {
            const double inv = 1.0 / wsum;
            const float prob = static_cast<float>(acc_p[i] * inv);
            const double raw_mag = confidence_weights ? double(static_cast<float>(acc_raw_mag[i] * inv)) : 0.0;
            const float gx = static_cast<float>(acc_tx[i] * inv);
            const float gy = static_cast<float>(acc_ty[i] * inv);
            const float gz = static_cast<float>(acc_tz[i] * inv);
            const double mag = std::sqrt(double(gx) * double(gx) + double(gy) * double(gy) + double(gz) * double(gz));
            const bool obs = (prob >= static_cast<float>(prob_threshold) && mag > 1e-7);
            if (keep_prob) res.P[i] = prob;
            res.O[i] = obs ? 1u : 0u;
            double node_weight = obs ? 1.0 : unobserved_weight;
            if (obs && confidence_weights) {
                const double qp = std::pow(std::clamp((double(prob) - 0.2) / 0.8, 0.0, 1.0), 1.5);
                const double qcoh = raw_mag > 1e-12 ? std::clamp(mag / raw_mag, 0.0, 1.0) : 0.0;
                node_weight = 0.05 + 0.95 * qp * qcoh;
            }
            res.W[i] = static_cast<float>(node_weight);
            if (obs) {
                const float mag_f = static_cast<float>(mag);
                res.Tx[i] = static_cast<float>(double(static_cast<float>(double(gx) / mag)) * double(mag_f));
                res.Ty[i] = static_cast<float>(double(static_cast<float>(double(gy) / mag)) * double(mag_f));
                res.Tz[i] = static_cast<float>(double(static_cast<float>(double(gz) / mag)) * double(mag_f));
            } else {
                res.Tx[i] = 0.0f; res.Ty[i] = 0.0f; res.Tz[i] = 0.0f;
            }
        } else {
            res.Tx[i] = 0.0f; res.Ty[i] = 0.0f; res.Tz[i] = 0.0f;
            if (keep_prob) res.P[i] = 0.0f;
            res.O[i] = 0u;
            res.W[i] = static_cast<float>(unobserved_weight);
        }
    }
    return res;
}

inline BandIngestResult ingest_winding_manifest_band(
    const std::string& manifest_path,
    size_t z0, size_t z1,
    bool confidence_weights = true,
    double unobserved_weight = 1e-4,
    double prob_threshold = 0.2,
    bool keep_prob = false) {
    const auto pm = parse_winding_manifest(manifest_path);
    BandIngestWorkspace ws;
    return ingest_winding_manifest_band_parsed(pm, z0, z1, ws, confidence_weights,
                                               unobserved_weight, prob_threshold, keep_prob);
}

// Load initial solution from .npy into a reusable buffer (exact shape, index-resampled, or physical-coordinate box).
inline void load_init_sol_into(const std::string& path, size_t nz, size_t ny, size_t nx,
                               std::vector<double>& out, bool zero_origin_pin = true,
                               bool use_phys = false,
                               double src_oz = 0.0, double src_oy = 0.0, double src_ox = 0.0, double src_sp = 0.0,
                               double dst_oz = 0.0, double dst_oy = 0.0, double dst_ox = 0.0, double dst_sp = 0.0) {
    MappedNpy arr(path);
    check(arr.shape().size() == 3, "--init-sol must be a 3D array");
    const size_t sz = arr.shape()[0], sy = arr.shape()[1], sx = arr.shape()[2];
    check(sz >= 1 && sy >= 1 && sx >= 1, "--init-sol dimensions must be >= 1");
    const size_t nodes = nz * ny * nx;
    if (out.size() != nodes) out.resize(nodes);
    if (!use_phys && sz == nz && sy == ny && sx == nx) {
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < nodes; ++i) out[i] = arr.as_double(i);
        if (zero_origin_pin && nodes > 0) out[0] = 0.0;
        return;
    }
    const size_t spl = sy * sx, pl = ny * nx;
    if (use_phys) {
        check(std::isfinite(src_sp) && src_sp > 0.0 && std::isfinite(dst_sp) && dst_sp > 0.0 &&
                  std::isfinite(src_oz) && std::isfinite(src_oy) && std::isfinite(src_ox) &&
                  std::isfinite(dst_oz) && std::isfinite(dst_oy) && std::isfinite(dst_ox),
              "physical init-sol resampling requires finite origins and positive spacing");
        #pragma omp parallel for schedule(static)
        for (size_t z = 0; z < nz; ++z) {
            const double pz = dst_oz + double(z) * dst_sp;
            const double gz = std::clamp((pz - src_oz) / src_sp, 0.0, double(sz - 1));
            const size_t z0 = (sz > 1) ? std::min(sz - 2, static_cast<size_t>(gz)) : 0;
            const size_t z1 = std::min(sz - 1, z0 + 1);
            const double tz = (z0 == z1) ? 0.0 : (gz - double(z0));
            for (size_t y = 0; y < ny; ++y) {
                const double py = dst_oy + double(y) * dst_sp;
                const double gy = std::clamp((py - src_oy) / src_sp, 0.0, double(sy - 1));
                const size_t y0 = (sy > 1) ? std::min(sy - 2, static_cast<size_t>(gy)) : 0;
                const size_t y1 = std::min(sy - 1, y0 + 1);
                const double ty = (y0 == y1) ? 0.0 : (gy - double(y0));
                for (size_t x = 0; x < nx; ++x) {
                    const double px = dst_ox + double(x) * dst_sp;
                    const double gx = std::clamp((px - src_ox) / src_sp, 0.0, double(sx - 1));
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
        if (zero_origin_pin && nodes > 0) out[0] = 0.0;
        return;
    }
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
    if (zero_origin_pin && nodes > 0) out[0] = 0.0;
}

inline std::vector<double> load_init_sol_resampled(const std::string& path, size_t nz, size_t ny, size_t nx,
                                                   bool zero_origin_pin = true) {
    std::vector<double> out;
    load_init_sol_into(path, nz, ny, nx, out, zero_origin_pin);
    return out;
}

// Load 2D Dirichlet boundary plane from .npy (exact shape OR bilinearly resampled).
inline std::vector<double> load_pin_plane_2d(const std::string& path, size_t ny, size_t nx) {
    MappedNpy arr(path);
    check(arr.shape().size() == 2, "pin plane must be a 2D array: " + path);
    check(arr.descr() == "<f8" || arr.descr() == "<f4",
          "pin plane dtype must be <f8 or <f4: " + path);
    const size_t sy = arr.shape()[0], sx = arr.shape()[1];
    check(sy >= 1 && sx >= 1 && ny >= 1 && nx >= 1, "invalid pin plane dims: " + path);
    std::vector<double> out(ny * nx, 0.0);
    if (sy == ny && sx == nx) {
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < ny * nx; ++i) out[i] = arr.as_double(i);
    } else {
        const double ry = (ny > 1) ? double(sy - 1) / double(ny - 1) : 0.0;
        const double rx = (nx > 1) ? double(sx - 1) / double(nx - 1) : 0.0;
        #pragma omp parallel for schedule(static)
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
                const double v00 = arr.as_double(y0 * sx + x0);
                const double v01 = arr.as_double(y0 * sx + x1);
                const double v10 = arr.as_double(y1 * sx + x0);
                const double v11 = arr.as_double(y1 * sx + x1);
                const double v0 = v00 * (1.0 - tx) + v01 * tx;
                const double v1 = v10 * (1.0 - tx) + v11 * tx;
                out[y * nx + x] = v0 * (1.0 - ty) + v1 * ty;
            }
        }
    }
    for (size_t i = 0; i < ny * nx; ++i) {
        check(std::isfinite(out[i]), "pin plane contains non-finite value: " + path);
    }
    return out;
}

// W-weighted cell-centered KxKxK coarsening of ingested band buffers.
// Preserves target gradient slope against air voxels via weight-weighted averaging.
inline void downsample_band_inplace(BandIngestResult& res, size_t ds) {
    if (ds <= 1) return;
    check(res.nz % ds == 0 && res.ny % ds == 0 && res.nx % ds == 0,
          "downsample factor must divide nz, ny, and nx evenly");
    const size_t cnz = res.nz / ds;
    const size_t cny = res.ny / ds;
    const size_t cnx = res.nx / ds;
    check(cnz >= 2 && cny >= 2 && cnx >= 2,
          "downsampled grid dimensions must all be >= 2");
    const size_t fny = res.ny, fnx = res.nx, fpl = fny * fnx;
    const size_t cpl = cny * cnx, cnodes = cnz * cpl;
    const double inv_vol = 1.0 / double(ds * ds * ds);
    std::vector<float> cTx(cnodes, 0.0f), cTy(cnodes, 0.0f), cTz(cnodes, 0.0f), cW(cnodes, 0.0f);
    std::vector<uint8_t> cO(cnodes, 0u);
    #pragma omp parallel for schedule(static)
    for (size_t cz = 0; cz < cnz; ++cz) {
        const size_t z0 = cz * ds;
        for (size_t cy = 0; cy < cny; ++cy) {
            const size_t y0 = cy * ds;
            for (size_t cx = 0; cx < cnx; ++cx) {
                const size_t x0 = cx * ds;
                double w_sum = 0.0, w_obs = 0.0;
                double tx_sum = 0.0, ty_sum = 0.0, tz_sum = 0.0;
                size_t obs_cnt = 0;
                for (size_t dz = 0; dz < ds; ++dz) {
                    const size_t zb = (z0 + dz) * fpl;
                    for (size_t dy = 0; dy < ds; ++dy) {
                        const size_t yb = zb + (y0 + dy) * fnx + x0;
                        for (size_t dx = 0; dx < ds; ++dx) {
                            const size_t fi = yb + dx;
                            const double w = double(res.W[fi]);
                            w_sum += w;
                            if (res.O[fi]) {
                                ++obs_cnt;
                                w_obs += w;
                                tx_sum += w * double(res.Tx[fi]);
                                ty_sum += w * double(res.Ty[fi]);
                                tz_sum += w * double(res.Tz[fi]);
                            }
                        }
                    }
                }
                const size_t ci = cz * cpl + cy * cnx + cx;
                cO[ci] = (obs_cnt > 0 && w_obs > 0.0) ? 1u : 0u;
                cW[ci] = cO[ci] ? static_cast<float>(w_obs / double(obs_cnt))
                                : static_cast<float>(w_sum * inv_vol);
                if (cO[ci]) {
                    const double inv_wo = 1.0 / w_obs;
                    cTx[ci] = static_cast<float>(tx_sum * inv_wo);
                    cTy[ci] = static_cast<float>(ty_sum * inv_wo);
                    cTz[ci] = static_cast<float>(tz_sum * inv_wo);
                }
            }
        }
    }
    res.Tx.swap(cTx);
    res.Ty.swap(cTy);
    res.Tz.swap(cTz);
    res.W.swap(cW);
    res.O.swap(cO);
    res.P.clear();
    res.P.shrink_to_fit();
    const double shift = 0.5 * double(ds - 1) * res.sp;
    res.ox += shift;
    res.oy += shift;
    res.oz += shift;
    res.sp *= double(ds);
    res.nz = cnz;
    res.ny = cny;
    res.nx = cnx;
}

// Query winding_tiles.json / winding-tiles-paged-v1 bounding box and voxel_um without decompressing NPZs.
inline void query_winding_manifest_dims(
    const std::string& manifest_path,
    size_t& full_nz, size_t& full_ny, size_t& full_nx,
    double& min_ox, double& min_oy, double& min_oz, double& voxel_um) {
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
    voxel_um = j.at("voxel_um").as_num();
    check(voxel_um > 0.0 && std::isfinite(voxel_um), "invalid voxel_um in winding manifest");

    bool first = true;
    double max_ex = 0.0, max_ey = 0.0, max_ez = 0.0;
    auto visit_tile = [&](const MiniJson& tj) {
        const auto& o = tj.at("origin_xyz").as_arr();
        const auto& s = tj.at("shape_zyx").as_arr();
        check(o.size() == 3 && s.size() == 3, "invalid tile origin/shape in manifest");
        const double ox = o[0].as_num(), oy = o[1].as_num(), oz = o[2].as_num();
        const size_t nz = s[0].as_sz(), ny = s[1].as_sz(), nx = s[2].as_sz();
        if (first) {
            min_ox = ox; min_oy = oy; min_oz = oz;
            max_ex = ox + double(nx) * voxel_um;
            max_ey = oy + double(ny) * voxel_um;
            max_ez = oz + double(nz) * voxel_um;
            first = false;
        } else {
            min_ox = std::min(min_ox, ox);
            min_oy = std::min(min_oy, oy);
            min_oz = std::min(min_oz, oz);
            max_ex = std::max(max_ex, ox + double(nx) * voxel_um);
            max_ey = std::max(max_ey, oy + double(ny) * voxel_um);
            max_ez = std::max(max_ez, oz + double(nz) * voxel_um);
        }
    };
    if (schema == "winding-tiles-v1") {
        for (const auto& tj : j.at("tiles").as_arr()) visit_tile(tj);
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
                visit_tile(pa[0]);
            }
        }
    }
    check(!first, "empty winding manifest");
    full_nz = static_cast<size_t>(std::llround((max_ez - min_oz) / voxel_um));
    full_ny = static_cast<size_t>(std::llround((max_ey - min_oy) / voxel_um));
    full_nx = static_cast<size_t>(std::llround((max_ex - min_ox) / voxel_um));
}

// Downsample fine Z-slice window [z_off, z_off + z_count) of src into dst coarse rows starting at cz_dst_off.
// Preserves full observed node weight (w_obs / obs_cnt) rather than diluting against empty air.
inline void downsample_slab_to_coarse(
    const BandIngestResult& src,
    size_t z_off, size_t z_count, size_t ds,
    size_t cny, size_t cnx, size_t cz_dst_off,
    BandIngestResult& dst) {
    const size_t slab_cnz = (z_count + ds - 1) / ds;
    const size_t fny = src.ny, fnx = src.nx, fpl = fny * fnx;
    const size_t cpl = cny * cnx;
    #pragma omp parallel for schedule(static)
    for (size_t lcz = 0; lcz < slab_cnz; ++lcz) {
        const size_t fz0 = z_off + lcz * ds;
        const size_t fz1 = std::min(z_off + z_count, fz0 + ds);
        const size_t dz_dst = cz_dst_off + lcz;
        for (size_t cy = 0; cy < cny; ++cy) {
            const size_t fy0 = cy * ds;
            const size_t fy1 = std::min(fny, fy0 + ds);
            for (size_t cx = 0; cx < cnx; ++cx) {
                const size_t fx0 = cx * ds;
                const size_t fx1 = std::min(fnx, fx0 + ds);
                double w_sum = 0.0, w_obs = 0.0;
                double tx_sum = 0.0, ty_sum = 0.0, tz_sum = 0.0;
                size_t vol = 0, obs_cnt = 0;
                for (size_t z = fz0; z < fz1; ++z) {
                    const size_t zb = z * fpl;
                    for (size_t y = fy0; y < fy1; ++y) {
                        const size_t yb = zb + y * fnx;
                        for (size_t x = fx0; x < fx1; ++x) {
                            const size_t fi = yb + x;
                            const double w = double(src.W[fi]);
                            w_sum += w;
                            ++vol;
                            if (src.O[fi]) {
                                ++obs_cnt;
                                w_obs += w;
                                tx_sum += w * double(src.Tx[fi]);
                                ty_sum += w * double(src.Ty[fi]);
                                tz_sum += w * double(src.Tz[fi]);
                            }
                        }
                    }
                }
                const size_t ci = dz_dst * cpl + cy * cnx + cx;
                dst.O[ci] = (obs_cnt > 0 && w_obs > 0.0) ? 1u : 0u;
                dst.W[ci] = dst.O[ci] ? static_cast<float>(w_obs / double(obs_cnt))
                                      : static_cast<float>(vol > 0 ? w_sum / double(vol) : 0.0);
                if (dst.O[ci]) {
                    const double inv_wo = 1.0 / w_obs;
                    dst.Tx[ci] = static_cast<float>(tx_sum * inv_wo);
                    dst.Ty[ci] = static_cast<float>(ty_sum * inv_wo);
                    dst.Tz[ci] = static_cast<float>(tz_sum * inv_wo);
                } else {
                    dst.Tx[ci] = 0.0f; dst.Ty[ci] = 0.0f; dst.Tz[ci] = 0.0f;
                }
            }
        }
    }
}

// Streaming fine-slab global coarse ingestion for whole-scroll 2-Level Schwarz solves.
// Runs apply_prob_peaks_inplace at full fine resolution on each slab+halo before coarsening.
inline BandIngestResult ingest_winding_manifest_downsampled(
    const std::string& manifest_path,
    size_t z0, size_t z1, size_t ds,
    bool confidence_weights = true,
    double unobserved_weight = 1e-4,
    double prob_threshold = 0.2,
    bool apply_prob_peaks = false) {
    check(ds >= 1 && ds <= 16, "downsample factor must be in [1, 16]");
    if (ds == 1) {
        auto res = ingest_winding_manifest_band(manifest_path, z0, z1, confidence_weights,
                                                unobserved_weight, prob_threshold, apply_prob_peaks);
        if (apply_prob_peaks) {
            apply_prob_peaks_inplace(res.nz, res.ny, res.nx, res.sp, res.P, res.O, res.Tx, res.Ty, res.Tz);
            res.P.clear();
            res.P.shrink_to_fit();
        }
        return res;
    }

    const auto pm = parse_winding_manifest(manifest_path);
    const size_t full_nz = pm.full_nz, full_ny = pm.full_ny, full_nx = pm.full_nx;
    const double min_ox = pm.min_ox, min_oy = pm.min_oy, min_oz = pm.min_oz, voxel_um = pm.voxel_um;
    check(z1 >= z0 + 2 && z1 <= full_nz, "invalid [z0, z1) for streaming coarse ingest");
    BandIngestWorkspace ws;

    const size_t cnz = (z1 - z0 + ds - 1) / ds;
    const size_t cny = (full_ny + ds - 1) / ds;
    const size_t cnx = (full_nx + ds - 1) / ds;
    check(cnz >= 2 && cny >= 2 && cnx >= 2, "streaming coarse dimensions must all be >= 2");

    BandIngestResult dst;
    dst.nz = cnz; dst.ny = cny; dst.nx = cnx;
    const double shift = 0.5 * double(ds - 1) * voxel_um;
    dst.ox = min_ox + shift;
    dst.oy = min_oy + shift;
    dst.oz = min_oz + double(z0) * voxel_um + shift;
    dst.sp = voxel_um * double(ds);
    const size_t cnodes = cnz * cny * cnx;
    dst.Tx.assign(cnodes, 0.0f);
    dst.Ty.assign(cnodes, 0.0f);
    dst.Tz.assign(cnodes, 0.0f);
    dst.W.assign(cnodes, static_cast<float>(unobserved_weight));
    dst.O.assign(cnodes, 0u);

    const size_t halo_fz = apply_prob_peaks ? static_cast<size_t>(std::ceil(500.0 / voxel_um)) : 0;
    const size_t slab_cz = std::max<size_t>(1, 32 / ds);
    for (size_t cz0 = 0; cz0 < cnz; cz0 += slab_cz) {
        const size_t cz1 = std::min(cnz, cz0 + slab_cz);
        const size_t fz0 = z0 + cz0 * ds;
        const size_t fz1 = std::min(z1, z0 + cz1 * ds);
        const size_t hz0 = (fz0 > halo_fz) ? (fz0 - halo_fz) : 0;
        const size_t hz1 = std::min(full_nz, fz1 + halo_fz);
        auto slab = ingest_winding_manifest_band_parsed(pm, hz0, hz1, ws, confidence_weights,
                                                        unobserved_weight, prob_threshold, apply_prob_peaks);
        if (apply_prob_peaks) {
            apply_prob_peaks_inplace(slab.nz, slab.ny, slab.nx, slab.sp,
                                     slab.P, slab.O, slab.Tx, slab.Ty, slab.Tz);
            slab.P.clear();
            slab.P.shrink_to_fit();
        }
        downsample_slab_to_coarse(slab, fz0 - hz0, fz1 - fz0, ds, cny, cnx, cz0, dst);
        dst.tiles_used += slab.tiles_used;
        dst.tiles_skipped_air += slab.tiles_skipped_air;
    }
    return dst;
}

// ============================================================================
// SPZOBS1 compact observed-only slab format (12 bytes per observed voxel)
// ============================================================================

inline uint16_t f32_to_f16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFu;
    if (((bits >> 23) & 0xFFu) == 0xFFu) {
        // Map NaN to 0 and Inf to max finite FP16 (65504).
        return (mant != 0u) ? static_cast<uint16_t>(sign) : static_cast<uint16_t>(sign | 0x7BFFu);
    }
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const int shift = 14 - exp;
        uint32_t half_m = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half_m & 1u))) ++half_m;
        return static_cast<uint16_t>(sign | half_m);
    }
    if (exp >= 31) {
        // Clamp overflow to max finite FP16 (65504).
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    uint32_t half_m = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) {
        ++half_m;
        if (half_m == 0x400u) {
            half_m = 0u;
            ++exp;
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | half_m);
}

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

#pragma pack(push, 1)
struct CompactHeader {
    char magic[8];
    uint32_t z0;
    uint32_t z1;
    uint32_t ny;
    uint32_t nx;
    uint64_t nnz_obs;
    double ox;
    double oy;
    double oz;
    double sp;
    double unobs_w;
    uint64_t flags;
};
struct CompactRecord {
    uint32_t xy_idx;
    uint16_t tx_h;
    uint16_t ty_h;
    uint16_t tz_h;
    uint16_t w_h;
};
#pragma pack(pop)
static_assert(sizeof(CompactHeader) == 80, "CompactHeader must be 80 bytes");
static_assert(sizeof(CompactRecord) == 12, "CompactRecord must be 12 bytes");

struct CompactSlabMeta {
    size_t z0 = 0, z1 = 0;
    std::string file;
    uint64_t nnz_obs = 0;
};

struct CompactManifest {
    size_t full_nz = 0, full_ny = 0, full_nx = 0;
    double ox = 0.0, oy = 0.0, oz = 0.0, sp = 1.0, unobs_w = 1e-4;
    bool prob_peaks = false;
    std::vector<CompactSlabMeta> slabs;
};

inline std::string json_escape_str(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 2);
    for (char ch : s) {
        if (ch == '\\' || ch == '"') o.push_back('\\');
        o.push_back(ch);
    }
    return o;
}

inline uint64_t write_compact_slab_slice(
    const std::string& path,
    size_t global_z0, size_t global_z1,
    size_t ny, size_t nx,
    double ox, double oy, double oz, double sp, double unobs_w,
    const BandIngestResult& band, size_t local_z_off,
    size_t dy_off = 0, size_t dx_off = 0, float sign_scale = 1.0f) {
    check(global_z1 >= global_z0 + 1, "write_compact_slab requires z1 > z0");
    check(global_z1 <= std::numeric_limits<uint32_t>::max() &&
              ny <= std::numeric_limits<uint32_t>::max() &&
              nx <= std::numeric_limits<uint32_t>::max(),
          "compact slab dimensions exceed uint32_t");
    const size_t pl = ny * nx;
    check(pl <= std::numeric_limits<uint32_t>::max(), "compact slab plane exceeds uint32_t xy_idx");
    const size_t nz = global_z1 - global_z0;
    check(local_z_off + nz <= band.nz && dy_off + band.ny <= ny && dx_off + band.nx <= nx,
          "compact slab source slice out of bounds");
    const size_t src_pl = band.ny * band.nx;

    std::vector<uint64_t> counts(nz, 0);
    #pragma omp parallel for schedule(static)
    for (size_t z = 0; z < nz; ++z) {
        const size_t base = (local_z_off + z) * src_pl;
        uint64_t cnt = 0;
        for (size_t xy = 0; xy < src_pl; ++xy) {
            if (band.O[base + xy]) ++cnt;
        }
        counts[z] = cnt;
    }
    std::vector<uint64_t> offsets(nz + 1, 0);
    for (size_t z = 0; z < nz; ++z) offsets[z + 1] = offsets[z] + counts[z];
    const uint64_t nnz = offsets[nz];
    CompactHeader hdr{};
    std::memcpy(hdr.magic, "SPZOBS1\0", 8);
    hdr.z0 = static_cast<uint32_t>(global_z0);
    hdr.z1 = static_cast<uint32_t>(global_z1);
    hdr.ny = static_cast<uint32_t>(ny);
    hdr.nx = static_cast<uint32_t>(nx);
    hdr.nnz_obs = nnz;
    hdr.ox = ox; hdr.oy = oy; hdr.oz = oz; hdr.sp = sp; hdr.unobs_w = unobs_w;
    hdr.flags = 0u;

    const std::string tmp = path + ".tmp";
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    check(bool(f), "open compact slab out failed: " + tmp);
    f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    f.write(reinterpret_cast<const char*>(offsets.data()),
            static_cast<std::streamsize>(offsets.size() * sizeof(uint64_t)));
    std::vector<CompactRecord> rec_buf;
    for (size_t z = 0; z < nz; ++z) {
        const size_t base = (local_z_off + z) * src_pl;
        rec_buf.clear();
        rec_buf.reserve(static_cast<size_t>(offsets[z + 1] - offsets[z]));
        for (size_t sy = 0; sy < band.ny; ++sy) {
            const size_t dst_row = (dy_off + sy) * nx + dx_off;
            const size_t src_row = base + sy * band.nx;
            for (size_t sx = 0; sx < band.nx; ++sx) {
                const size_t i = src_row + sx;
                if (!band.O[i]) continue;
                CompactRecord r{};
                r.xy_idx = static_cast<uint32_t>(dst_row + sx);
                r.tx_h = f32_to_f16(sign_scale * band.Tx[i]);
                r.ty_h = f32_to_f16(sign_scale * band.Ty[i]);
                r.tz_h = f32_to_f16(sign_scale * band.Tz[i]);
                r.w_h = f32_to_f16(band.W[i]);
                rec_buf.push_back(r);
            }
        }
        if (!rec_buf.empty()) {
            f.write(reinterpret_cast<const char*>(rec_buf.data()),
                    static_cast<std::streamsize>(rec_buf.size() * sizeof(CompactRecord)));
        }
    }
    f.close();
    check(bool(f), "write compact slab failed: " + tmp);
    std::filesystem::rename(tmp, path);
    return nnz;
}

inline uint64_t write_compact_slab(
    const std::string& path,
    size_t z0, size_t z1, size_t ny, size_t nx,
    double ox, double oy, double oz, double sp, double unobs_w,
    const BandIngestResult& band) {
    return write_compact_slab_slice(path, z0, z1, ny, nx, ox, oy, oz, sp, unobs_w, band, 0);
}

inline CompactManifest load_compact_manifest(const std::string& compact_dir) {
    const std::string mpath = compact_dir + "/compact_manifest.json";
    std::ifstream mf(mpath, std::ios::binary);
    check(bool(mf), "open compact manifest failed: " + mpath);
    std::ostringstream ms;
    ms << mf.rdbuf();
    const MiniJson j = parse_json(ms.str());
    check(j.at("schema").as_str() == "spzobs-manifest-v1", "invalid compact manifest schema");
    CompactManifest m;
    m.full_nz = j.at("full_nz").as_sz();
    m.full_ny = j.at("full_ny").as_sz();
    m.full_nx = j.at("full_nx").as_sz();
    m.ox = j.at("ox").as_num();
    m.oy = j.at("oy").as_num();
    m.oz = j.at("oz").as_num();
    m.sp = j.at("sp").as_num();
    m.unobs_w = j.at("unobs_w").as_num();
    m.prob_peaks = j.at("prob_peaks").as_bool();
    check(m.sp > 0.0 && std::isfinite(m.sp), "invalid sp in compact manifest");
    for (const auto& sj : j.at("slabs").as_arr()) {
        CompactSlabMeta sm;
        sm.z0 = sj.at("z0").as_sz();
        sm.z1 = sj.at("z1").as_sz();
        sm.file = sj.at("file").as_str();
        sm.nnz_obs = static_cast<uint64_t>(sj.at("nnz_obs").as_sz());
        check(sm.z1 > sm.z0 && sm.z1 <= m.full_nz, "invalid slab bounds in compact manifest");
        m.slabs.push_back(std::move(sm));
    }
    std::sort(m.slabs.begin(), m.slabs.end(), [](const CompactSlabMeta& a, const CompactSlabMeta& b) {
        return a.z0 < b.z0;
    });
    return m;
}

inline void save_compact_manifest(const std::string& compact_dir, const CompactManifest& m) {
    const std::string mpath = compact_dir + "/compact_manifest.json";
    const std::string tmp = mpath + ".tmp";
    std::ostringstream o;
    o << std::setprecision(15) << "{\n"
      << "  \"schema\": \"spzobs-manifest-v1\",\n"
      << "  \"full_nz\": " << m.full_nz << ",\n"
      << "  \"full_ny\": " << m.full_ny << ",\n"
      << "  \"full_nx\": " << m.full_nx << ",\n"
      << "  \"ox\": " << m.ox << ",\n"
      << "  \"oy\": " << m.oy << ",\n"
      << "  \"oz\": " << m.oz << ",\n"
      << "  \"sp\": " << m.sp << ",\n"
      << "  \"unobs_w\": " << m.unobs_w << ",\n"
      << "  \"prob_peaks\": " << (m.prob_peaks ? "true" : "false") << ",\n"
      << "  \"slabs\": [\n";
    for (size_t i = 0; i < m.slabs.size(); ++i) {
        const auto& s = m.slabs[i];
        o << "    {\"z0\": " << s.z0 << ", \"z1\": " << s.z1
          << ", \"file\": \"" << json_escape_str(s.file) << "\", \"nnz_obs\": " << s.nnz_obs << "}"
          << (i + 1 < m.slabs.size() ? "," : "") << "\n";
    }
    o << "  ]\n}\n";
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    check(bool(f), "open compact manifest out failed: " + tmp);
    const std::string txt = o.str();
    f.write(txt.data(), static_cast<std::streamsize>(txt.size()));
    f.close();
    check(bool(f), "write compact manifest failed: " + tmp);
    std::filesystem::rename(tmp, mpath);
}

inline void query_compact_manifest_dims(
    const std::string& compact_dir,
    size_t& full_nz, size_t& full_ny, size_t& full_nx,
    double& ox, double& oy, double& oz, double& sp) {
    const auto m = load_compact_manifest(compact_dir);
    full_nz = m.full_nz; full_ny = m.full_ny; full_nx = m.full_nx;
    ox = m.ox; oy = m.oy; oz = m.oz; sp = m.sp;
}

struct CompactGridSpec {
    bool enabled = false;
    size_t full_nz = 0, full_ny = 0, full_nx = 0;
    double ox = 0.0, oy = 0.0, oz = 0.0;
};

struct CompactPackResult {
    uint64_t bytes_written = 0;
    size_t slabs_written = 0;
    size_t global_z0 = 0;
    size_t global_z1 = 0;
    int sign_applied = 1;
    bool sign_aligned = false;
    size_t overlap_shared = 0;
    double overlap_cos = 1.0;
};

inline BandIngestResult ingest_compact_manifest_band(
    const std::string& compact_dir, size_t z0, size_t z1);

inline CompactPackResult pack_winding_manifest_to_compact(
    const std::string& manifest_path,
    size_t z0, size_t z1,
    const std::string& compact_dir,
    bool confidence_weights = true,
    double unobs_w = 1e-4,
    double prob_threshold = 0.2,
    bool apply_prob_peaks = false,
    size_t chunk_planes = 128,
    const CompactGridSpec& grid_spec = {},
    bool align_sign = false) {
    const auto pm = parse_winding_manifest(manifest_path);
    const size_t sb_nz = pm.full_nz, sb_ny = pm.full_ny, sb_nx = pm.full_nx;
    const double min_ox = pm.min_ox, min_oy = pm.min_oy, min_oz = pm.min_oz, voxel_um = pm.voxel_um;
    check(z1 >= z0 + 2 && z1 <= sb_nz, "invalid [z0, z1) for --pack-compact");
    check(chunk_planes >= 2, "chunk_planes must be >= 2");
    std::filesystem::create_directories(compact_dir);
    BandIngestWorkspace ws;

    CompactManifest m;
    const std::string mpath = compact_dir + "/compact_manifest.json";
    const bool has_existing = std::filesystem::is_regular_file(mpath);
    if (has_existing) {
        m = load_compact_manifest(compact_dir);
        check(std::abs(m.sp - voxel_um) <= 1e-9 &&
                  std::abs(m.unobs_w - unobs_w) <= 1e-12 && m.prob_peaks == apply_prob_peaks,
              "existing compact_manifest.json spacing/weight/prob_peaks mismatch");
        if (grid_spec.enabled) {
            check(m.full_nz == grid_spec.full_nz && m.full_ny == grid_spec.full_ny &&
                      m.full_nx == grid_spec.full_nx &&
                      std::abs(m.ox - grid_spec.ox) <= 1e-6 &&
                      std::abs(m.oy - grid_spec.oy) <= 1e-6 &&
                      std::abs(m.oz - grid_spec.oz) <= 1e-6,
                  "existing compact_manifest.json differs from --compact-grid");
        } else if (!align_sign) {
            check(m.full_nz == sb_nz && m.full_ny == sb_ny && m.full_nx == sb_nx &&
                      std::abs(m.ox - min_ox) <= 1e-9 && std::abs(m.oy - min_oy) <= 1e-9 &&
                      std::abs(m.oz - min_oz) <= 1e-9,
                  "existing compact_manifest.json metadata mismatch");
        }
    } else if (grid_spec.enabled) {
        check(grid_spec.full_nz >= 2 && grid_spec.full_ny >= 2 && grid_spec.full_nx >= 2,
              "invalid --compact-grid dimensions");
        m.full_nz = grid_spec.full_nz; m.full_ny = grid_spec.full_ny; m.full_nx = grid_spec.full_nx;
        m.ox = grid_spec.ox; m.oy = grid_spec.oy; m.oz = grid_spec.oz;
        m.sp = voxel_um; m.unobs_w = unobs_w; m.prob_peaks = apply_prob_peaks;
    } else {
        m.full_nz = sb_nz; m.full_ny = sb_ny; m.full_nx = sb_nx;
        m.ox = min_ox; m.oy = min_oy; m.oz = min_oz;
        m.sp = voxel_um; m.unobs_w = unobs_w; m.prob_peaks = apply_prob_peaks;
    }

    auto offset_idx = [&](double src_o, double dst_o, size_t src_n, size_t dst_n, const char* axis) -> size_t {
        const double rel = (src_o - dst_o) / voxel_um;
        const double rnd = std::round(rel);
        check(std::isfinite(rel) && rnd >= -1e-4 && rnd <= double(dst_n) && std::abs(rel - rnd) <= 1e-3,
              std::string("super-band origin not aligned to compact grid along ") + axis);
        const size_t off = static_cast<size_t>(std::max(0.0, rnd));
        check(off <= dst_n && src_n <= dst_n - off,
              std::string("super-band extent exceeds compact grid along ") + axis);
        return off;
    };
    const size_t dx = offset_idx(min_ox, m.ox, sb_nx, m.full_nx, "x");
    const size_t dy = offset_idx(min_oy, m.oy, sb_ny, m.full_ny, "y");
    const size_t dz = offset_idx(min_oz, m.oz, sb_nz, m.full_nz, "z");

    const size_t gz0 = dz + z0;
    const size_t gz1 = dz + z1;
    check(gz1 <= m.full_nz, "global packed Z range exceeds compact grid full_nz");

    const size_t halo_fz = apply_prob_peaks ? static_cast<size_t>(std::ceil(500.0 / voxel_um)) : 0;
    CompactPackResult res;
    res.global_z0 = gz0;
    res.global_z1 = gz1;

    size_t write_local_z0 = z0;
    if (align_sign && !m.slabs.empty()) {
        for (size_t i = 0; i + 1 < m.slabs.size(); ++i) {
            check(m.slabs[i].z1 == m.slabs[i + 1].z0,
                  "existing compact slabs must be contiguous before --align-sign");
        }
        const size_t prev_end = m.slabs.back().z1;
        check(gz1 > prev_end,
              "--align-sign target range [" + std::to_string(gz0) + "," + std::to_string(gz1) +
                  ") is already covered by existing slabs ending at z=" + std::to_string(prev_end));
        check(gz0 < prev_end,
              "--align-sign requires Z overlap with existing compact slabs ending at z=" +
                  std::to_string(prev_end) + " (got gz0=" + std::to_string(gz0) + ")");
        const size_t ov1 = prev_end;
        const size_t ov0 = std::max({gz0, m.slabs.front().z0, (ov1 > 32) ? (ov1 - 32) : size_t(0)});
        check(ov0 < ov1, "--align-sign empty overlap window");
        const size_t ov_nz = ov1 - ov0;
        const size_t loc_ov0 = ov0 - dz;
        const size_t loc_ov1 = ov1 - dz;
        const auto prev_ov = ingest_compact_manifest_band(compact_dir, ov0, ov1);
        size_t hz0 = (loc_ov0 > halo_fz) ? (loc_ov0 - halo_fz) : 0;
        size_t hz1 = std::min(sb_nz, loc_ov1 + halo_fz);
        if (hz1 - hz0 == 1) {
            if (hz0 > 0) --hz0;
            else ++hz1;
        }
        auto new_ov = ingest_winding_manifest_band_parsed(pm, hz0, hz1, ws, confidence_weights,
                                                          unobs_w, prob_threshold, apply_prob_peaks);
        if (apply_prob_peaks) {
            apply_prob_peaks_inplace(new_ov.nz, new_ov.ny, new_ov.nx, new_ov.sp,
                                     new_ov.P, new_ov.O, new_ov.Tx, new_ov.Ty, new_ov.Tz);
            new_ov.P.clear();
            new_ov.P.shrink_to_fit();
        }
        const size_t g_pl = m.full_ny * m.full_nx;
        const size_t s_pl = sb_ny * sb_nx;
        const size_t loc_off = loc_ov0 - hz0;
        double dot = 0.0, np2 = 0.0, nn2 = 0.0;
        size_t n_shared = 0;
        #pragma omp parallel for reduction(+:dot,np2,nn2,n_shared) schedule(static)
        for (size_t z = 0; z < ov_nz; ++z) {
            const size_t p_zb = z * g_pl;
            const size_t n_zb = (loc_off + z) * s_pl;
            for (size_t sy = 0; sy < sb_ny; ++sy) {
                const size_t p_rb = p_zb + (dy + sy) * m.full_nx + dx;
                const size_t n_rb = n_zb + sy * sb_nx;
                for (size_t sx = 0; sx < sb_nx; ++sx) {
                    const size_t pi = p_rb + sx;
                    const size_t ni = n_rb + sx;
                    if (!prev_ov.O[pi] || !new_ov.O[ni]) continue;
                    const double ww = double(prev_ov.W[pi]) * double(new_ov.W[ni]);
                    if (!(ww > 0.0)) continue;
                    const double px = double(prev_ov.Tx[pi]), py = double(prev_ov.Ty[pi]), pz = double(prev_ov.Tz[pi]);
                    const double nxv = double(new_ov.Tx[ni]), nyv = double(new_ov.Ty[ni]), nzv = double(new_ov.Tz[ni]);
                    dot += ww * (px * nxv + py * nyv + pz * nzv);
                    np2 += ww * (px * px + py * py + pz * pz);
                    nn2 += ww * (nxv * nxv + nyv * nyv + nzv * nzv);
                    ++n_shared;
                }
            }
        }
        check(n_shared > 0 && np2 > 0.0 && nn2 > 0.0,
              "--align-sign found zero shared observed voxels with non-zero gradient in overlap z=[" +
                  std::to_string(ov0) + "," + std::to_string(ov1) + ")");
        const double denom = std::sqrt(np2) * std::sqrt(nn2);
        check(denom > 0.0 && std::isfinite(denom), "--align-sign invalid overlap norm");
        const double cos_sim = dot / denom;
        check(std::isfinite(cos_sim) && std::abs(cos_sim) >= 0.2,
              "--align-sign ambiguous overlap correlation cos=" + std::to_string(cos_sim) +
                  " (n_shared=" + std::to_string(n_shared) + ", expected |cos| >= 0.2)");
        res.sign_applied = (dot < 0.0) ? -1 : 1;
        res.sign_aligned = true;
        res.overlap_shared = n_shared;
        res.overlap_cos = cos_sim;
        write_local_z0 = prev_end - dz;
        res.global_z0 = prev_end;
    }

    const float sign_scale = static_cast<float>(res.sign_applied);
    for (size_t s0 = write_local_z0; s0 < z1; s0 += chunk_planes) {
        const size_t s1 = std::min(z1, s0 + chunk_planes);
        const size_t gs0 = dz + s0;
        const size_t gs1 = dz + s1;
        for (const auto& sm : m.slabs) {
            const bool partial = (sm.z0 < gs0 && sm.z1 > gs0) || (sm.z0 < gs1 && sm.z1 > gs1);
            check(!partial, "packed slab z=[" + std::to_string(gs0) + "," + std::to_string(gs1) +
                                ") partially overlaps existing slab z=[" + std::to_string(sm.z0) +
                                "," + std::to_string(sm.z1) + ")");
        }
        size_t hz0 = (s0 > halo_fz) ? (s0 - halo_fz) : 0;
        size_t hz1 = std::min(sb_nz, s1 + halo_fz);
        if (hz1 - hz0 == 1) {
            if (hz0 > 0) --hz0;
            else ++hz1;
        }
        auto slab = ingest_winding_manifest_band_parsed(pm, hz0, hz1, ws, confidence_weights,
                                                        unobs_w, prob_threshold, apply_prob_peaks);
        if (apply_prob_peaks) {
            apply_prob_peaks_inplace(slab.nz, slab.ny, slab.nx, slab.sp,
                                     slab.P, slab.O, slab.Tx, slab.Ty, slab.Tz);
            slab.P.clear();
            slab.P.shrink_to_fit();
        }
        const std::string fname = "slab_" + std::to_string(gs0) + "_" + std::to_string(gs1) + ".spzobs";
        const std::string fpath = compact_dir + "/" + fname;
        const uint64_t nnz = write_compact_slab_slice(
            fpath, gs0, gs1, m.full_ny, m.full_nx,
            m.ox, m.oy, m.oz + double(gs0) * voxel_um, voxel_um, unobs_w,
            slab, s0 - hz0, dy, dx, sign_scale);
        res.bytes_written += std::filesystem::file_size(fpath);
        m.slabs.erase(std::remove_if(m.slabs.begin(), m.slabs.end(),
                                     [&](const CompactSlabMeta& sm) { return sm.z0 >= gs0 && sm.z1 <= gs1; }),
                      m.slabs.end());
        m.slabs.push_back({gs0, gs1, fname, nnz});
        std::sort(m.slabs.begin(), m.slabs.end(), [](const CompactSlabMeta& a, const CompactSlabMeta& b) {
            return a.z0 < b.z0;
        });
        save_compact_manifest(compact_dir, m);
        ++res.slabs_written;
    }
    return res;
}

inline void ingest_compact_manifest_band_into(
    const std::string& compact_dir, size_t z0, size_t z1, BandIngestResult& res) {
    const auto m = load_compact_manifest(compact_dir);
    check(z1 >= z0 + 1 && z1 <= m.full_nz, "invalid [z0, z1) for compact ingest");
    const size_t nz = z1 - z0, ny = m.full_ny, nx = m.full_nx, pl = ny * nx;
    const size_t nodes = nz * pl;

    res.nz = nz; res.ny = ny; res.nx = nx;
    res.ox = m.ox; res.oy = m.oy; res.oz = m.oz + double(z0) * m.sp; res.sp = m.sp;
    res.tiles_used = 0; res.tiles_skipped_air = 0;
    res.P.clear();
    if (res.Tx.size() != nodes) res.Tx.resize(nodes);
    if (res.Ty.size() != nodes) res.Ty.resize(nodes);
    if (res.Tz.size() != nodes) res.Tz.resize(nodes);
    if (res.W.size() != nodes) res.W.resize(nodes);
    if (res.O.size() != nodes) res.O.resize(nodes);
    const float unobs_f = static_cast<float>(m.unobs_w);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < nodes; ++i) {
        res.Tx[i] = 0.0f;
        res.Ty[i] = 0.0f;
        res.Tz[i] = 0.0f;
        res.W[i] = unobs_f;
        res.O[i] = 0u;
    }

    std::vector<uint8_t> covered(nz, 0u);
    for (const auto& sm : m.slabs) {
        if (sm.z1 <= z0 || sm.z0 >= z1) continue;
        const std::string spath = compact_dir + "/" + sm.file;
        const int fd = ::open(spath.c_str(), O_RDONLY);
        check(fd >= 0, "open compact slab failed: " + spath);
        struct stat st{};
        check(::fstat(fd, &st) == 0 && st.st_size >= static_cast<off_t>(sizeof(CompactHeader)),
              "short compact slab: " + spath);
        const size_t msz = static_cast<size_t>(st.st_size);
        void* map = ::mmap(nullptr, msz, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        check(map != MAP_FAILED, "mmap compact slab failed: " + spath);
        const auto* base_p = static_cast<const unsigned char*>(map);
        CompactHeader hdr{};
        std::memcpy(&hdr, base_p, sizeof(hdr));
        const bool ok_hdr = (std::memcmp(hdr.magic, "SPZOBS1\0", 8) == 0) &&
                            hdr.z0 == sm.z0 && hdr.z1 == sm.z1 && hdr.z1 > hdr.z0 &&
                            hdr.ny == ny && hdr.nx == nx;
        if (!ok_hdr) {
            ::munmap(map, msz);
            throw std::runtime_error("corrupt compact slab header: " + spath);
        }
        const size_t snz = hdr.z1 - hdr.z0;
        if (snz > (std::numeric_limits<size_t>::max() / sizeof(uint64_t)) - 1 ||
            hdr.nnz_obs > std::numeric_limits<size_t>::max() / sizeof(CompactRecord)) {
            ::munmap(map, msz);
            throw std::runtime_error("compact slab size overflow: " + spath);
        }
        const size_t off_bytes = (snz + 1) * sizeof(uint64_t);
        const size_t rec_bytes = static_cast<size_t>(hdr.nnz_obs) * sizeof(CompactRecord);
        if (msz < sizeof(CompactHeader) ||
            msz - sizeof(CompactHeader) < off_bytes ||
            msz - sizeof(CompactHeader) - off_bytes < rec_bytes) {
            ::munmap(map, msz);
            throw std::runtime_error("truncated compact slab: " + spath);
        }
        const auto* offs = reinterpret_cast<const uint64_t*>(base_p + sizeof(CompactHeader));
        const auto* recs = reinterpret_cast<const CompactRecord*>(base_p + sizeof(CompactHeader) + off_bytes);
        const size_t ov0 = std::max(z0, sm.z0);
        const size_t ov1 = std::min(z1, sm.z1);
        for (size_t z = ov0; z < ov1; ++z) {
            const size_t lz = z - sm.z0;
            if (!(offs[lz] <= offs[lz + 1] && offs[lz + 1] <= hdr.nnz_obs)) {
                ::munmap(map, msz);
                throw std::runtime_error("invalid compact slab plane offsets: " + spath);
            }
            covered[z - z0] = 1u;
        }
        #pragma omp parallel for schedule(static)
        for (size_t z = ov0; z < ov1; ++z) {
            const size_t lz = z - sm.z0;
            const size_t dz = z - z0;
            const uint64_t r0 = offs[lz], r1 = offs[lz + 1];
            const size_t dst_b = dz * pl;
            for (uint64_t ri = r0; ri < r1; ++ri) {
                const auto& r = recs[ri];
                if (r.xy_idx >= pl) continue;
                const size_t di = dst_b + r.xy_idx;
                res.Tx[di] = f16_to_f32(r.tx_h);
                res.Ty[di] = f16_to_f32(r.ty_h);
                res.Tz[di] = f16_to_f32(r.tz_h);
                res.W[di] = f16_to_f32(r.w_h);
                res.O[di] = 1u;
            }
        }
        ::munmap(map, msz);
    }
    for (size_t z = 0; z < nz; ++z) {
        check(covered[z] != 0u, "compact manifest missing coverage at z=" + std::to_string(z0 + z));
    }
}

inline BandIngestResult ingest_compact_manifest_band(
    const std::string& compact_dir, size_t z0, size_t z1) {
    BandIngestResult res;
    ingest_compact_manifest_band_into(compact_dir, z0, z1, res);
    return res;
}

inline BandIngestResult ingest_compact_manifest_downsampled(
    const std::string& compact_dir, size_t z0, size_t z1, size_t ds) {
    check(ds >= 1 && ds <= 16, "downsample factor must be in [1, 16]");
    if (ds == 1) return ingest_compact_manifest_band(compact_dir, z0, z1);
    const auto m = load_compact_manifest(compact_dir);
    check(z1 >= z0 + 2 && z1 <= m.full_nz, "invalid [z0, z1) for streaming compact coarse ingest");
    const size_t ny = m.full_ny, nx = m.full_nx, pl = ny * nx;
    const size_t cnz = (z1 - z0 + ds - 1) / ds;
    const size_t cny = (ny + ds - 1) / ds;
    const size_t cnx = (nx + ds - 1) / ds;
    check(cnz >= 2 && cny >= 2 && cnx >= 2, "streaming compact coarse dimensions must all be >= 2");
    const size_t cpl = cny * cnx;
    const size_t cnodes = cnz * cpl;

    BandIngestResult dst;
    dst.nz = cnz; dst.ny = cny; dst.nx = cnx;
    const double shift = 0.5 * double(ds - 1) * m.sp;
    dst.ox = m.ox + shift;
    dst.oy = m.oy + shift;
    dst.oz = m.oz + double(z0) * m.sp + shift;
    dst.sp = m.sp * double(ds);
    dst.Tx.resize(cnodes);
    dst.Ty.resize(cnodes);
    dst.Tz.resize(cnodes);
    dst.W.resize(cnodes);
    dst.O.resize(cnodes);

    // Direct sparse SPZOBS1 -> coarse accumulation in bounded coarse Z chunks
    // (eliminates repeated multi-GB dense fine slab allocations and single-thread page faults).
    const size_t chunk_cz = std::min<size_t>(
        cnz, std::max<size_t>(1, (size_t(1) << 25) / std::max<size_t>(1, cpl)));
    const size_t max_chunk_cells = chunk_cz * cpl;
    std::vector<double> acc_tx(max_chunk_cells), acc_ty(max_chunk_cells),
        acc_tz(max_chunk_cells), acc_w(max_chunk_cells);
    std::vector<uint32_t> acc_cnt(max_chunk_cells);
    std::vector<uint8_t> covered(z1 - z0, 0u);

    for (size_t cz_beg = 0; cz_beg < cnz; cz_beg += chunk_cz) {
        const size_t cz_end = std::min(cnz, cz_beg + chunk_cz);
        const size_t n_lcz = cz_end - cz_beg;
        const size_t chunk_cells = n_lcz * cpl;
        const size_t fz_beg = z0 + cz_beg * ds;
        const size_t fz_end = std::min(z1, z0 + cz_end * ds);

        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < chunk_cells; ++i) {
            acc_tx[i] = 0.0;
            acc_ty[i] = 0.0;
            acc_tz[i] = 0.0;
            acc_w[i] = 0.0;
            acc_cnt[i] = 0u;
        }

        for (const auto& sm : m.slabs) {
            if (sm.z1 <= fz_beg || sm.z0 >= fz_end) continue;
            const std::string spath = compact_dir + "/" + sm.file;
            const int fd = ::open(spath.c_str(), O_RDONLY);
            check(fd >= 0, "open compact slab failed: " + spath);
            struct stat st{};
            check(::fstat(fd, &st) == 0 && st.st_size >= static_cast<off_t>(sizeof(CompactHeader)),
                  "short compact slab: " + spath);
            const size_t msz = static_cast<size_t>(st.st_size);
            void* map = ::mmap(nullptr, msz, PROT_READ, MAP_PRIVATE, fd, 0);
            ::close(fd);
            check(map != MAP_FAILED, "mmap compact slab failed: " + spath);
            const auto* base_p = static_cast<const unsigned char*>(map);
            CompactHeader hdr{};
            std::memcpy(&hdr, base_p, sizeof(hdr));
            const bool ok_hdr = (std::memcmp(hdr.magic, "SPZOBS1\0", 8) == 0) &&
                                hdr.z0 == sm.z0 && hdr.z1 == sm.z1 && hdr.z1 > hdr.z0 &&
                                hdr.ny == ny && hdr.nx == nx;
            if (!ok_hdr) {
                ::munmap(map, msz);
                throw std::runtime_error("corrupt compact slab header: " + spath);
            }
            const size_t snz = hdr.z1 - hdr.z0;
            if (snz > (std::numeric_limits<size_t>::max() / sizeof(uint64_t)) - 1 ||
                hdr.nnz_obs > std::numeric_limits<size_t>::max() / sizeof(CompactRecord)) {
                ::munmap(map, msz);
                throw std::runtime_error("compact slab size overflow: " + spath);
            }
            const size_t off_bytes = (snz + 1) * sizeof(uint64_t);
            const size_t rec_bytes = static_cast<size_t>(hdr.nnz_obs) * sizeof(CompactRecord);
            if (msz < sizeof(CompactHeader) ||
                msz - sizeof(CompactHeader) < off_bytes ||
                msz - sizeof(CompactHeader) - off_bytes < rec_bytes) {
                ::munmap(map, msz);
                throw std::runtime_error("truncated compact slab: " + spath);
            }
            const auto* offs = reinterpret_cast<const uint64_t*>(base_p + sizeof(CompactHeader));
            const auto* recs = reinterpret_cast<const CompactRecord*>(base_p + sizeof(CompactHeader) + off_bytes);
            const size_t ov0 = std::max(fz_beg, sm.z0);
            const size_t ov1 = std::min(fz_end, sm.z1);
            for (size_t z = ov0; z < ov1; ++z) {
                const size_t lz = z - sm.z0;
                if (!(offs[lz] <= offs[lz + 1] && offs[lz + 1] <= hdr.nnz_obs)) {
                    ::munmap(map, msz);
                    throw std::runtime_error("invalid compact slab plane offsets: " + spath);
                }
                if (covered[z - z0] != 0u) {
                    ::munmap(map, msz);
                    throw std::runtime_error("overlapping compact slabs at z=" + std::to_string(z));
                }
                covered[z - z0] = 1u;
            }
            const size_t lcz0 = (ov0 - z0) / ds - cz_beg;
            const size_t lcz1 = (ov1 - 1 - z0) / ds - cz_beg + 1;
            #pragma omp parallel for schedule(dynamic, 1)
            for (size_t lcz = lcz0; lcz < lcz1; ++lcz) {
                const size_t z_a = std::max(ov0, z0 + (cz_beg + lcz) * ds);
                const size_t z_b = std::min(ov1, z0 + (cz_beg + lcz + 1) * ds);
                const size_t dst_z_off = lcz * cpl;
                for (size_t z = z_a; z < z_b; ++z) {
                    const size_t lz = z - sm.z0;
                    const uint64_t r0 = offs[lz], r1 = offs[lz + 1];
                    for (uint64_t ri = r0; ri < r1; ++ri) {
                        const auto& r = recs[ri];
                        if (r.xy_idx >= pl) continue;
                        const size_t fy = r.xy_idx / nx;
                        const size_t fx = r.xy_idx % nx;
                        const size_t ci = dst_z_off + (fy / ds) * cnx + (fx / ds);
                        const double w = double(f16_to_f32(r.w_h));
                        acc_w[ci] += w;
                        acc_tx[ci] += w * double(f16_to_f32(r.tx_h));
                        acc_ty[ci] += w * double(f16_to_f32(r.ty_h));
                        acc_tz[ci] += w * double(f16_to_f32(r.tz_h));
                        ++acc_cnt[ci];
                    }
                }
            }
            ::munmap(map, msz);
        }

        #pragma omp parallel for schedule(static)
        for (size_t lcz = 0; lcz < n_lcz; ++lcz) {
            const size_t cz = cz_beg + lcz;
            const size_t fz0 = z0 + cz * ds;
            const size_t fz1 = std::min(z1, fz0 + ds);
            const size_t dz_len = fz1 - fz0;
            for (size_t cy = 0; cy < cny; ++cy) {
                const size_t fy0 = cy * ds;
                const size_t dy_len = std::min(ny, fy0 + ds) - fy0;
                for (size_t cx = 0; cx < cnx; ++cx) {
                    const size_t fx0 = cx * ds;
                    const size_t dx_len = std::min(nx, fx0 + ds) - fx0;
                    const size_t vol = dz_len * dy_len * dx_len;
                    const size_t lci = lcz * cpl + cy * cnx + cx;
                    const size_t gci = cz * cpl + cy * cnx + cx;
                    const uint32_t obs_cnt = acc_cnt[lci];
                    const double w_obs = acc_w[lci];
                    if (obs_cnt > 0u && w_obs > 0.0) {
                        const double inv_wo = 1.0 / w_obs;
                        dst.O[gci] = 1u;
                        dst.W[gci] = static_cast<float>(w_obs / double(obs_cnt));
                        dst.Tx[gci] = static_cast<float>(acc_tx[lci] * inv_wo);
                        dst.Ty[gci] = static_cast<float>(acc_ty[lci] * inv_wo);
                        dst.Tz[gci] = static_cast<float>(acc_tz[lci] * inv_wo);
                    } else {
                        const size_t unobs_cnt = (vol > size_t(obs_cnt)) ? (vol - size_t(obs_cnt)) : 0;
                        const double w_sum = w_obs + double(unobs_cnt) * m.unobs_w;
                        dst.O[gci] = 0u;
                        dst.W[gci] = static_cast<float>(vol > 0 ? w_sum / double(vol) : 0.0);
                        dst.Tx[gci] = 0.0f;
                        dst.Ty[gci] = 0.0f;
                        dst.Tz[gci] = 0.0f;
                    }
                }
            }
        }
    }
    for (size_t z = 0; z < z1 - z0; ++z) {
        check(covered[z] != 0u, "compact manifest missing coverage at z=" + std::to_string(z0 + z));
    }
    return dst;
}

inline void write_npy_header_stream(std::ofstream& f, const std::string& descr,
                                    const std::vector<size_t>& shape) {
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
    check(hdr.size() <= 65535, "npy header exceeds v1.0 uint16 length");
    const char magic[6] = {'\x93', 'N', 'U', 'M', 'P', 'Y'};
    const uint8_t ver[2] = {1, 0};
    const uint16_t hl = static_cast<uint16_t>(hdr.size());
    f.write(magic, 6);
    f.write(reinterpret_cast<const char*>(ver), 2);
    f.write(reinterpret_cast<const char*>(&hl), 2);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    check(bool(f), "write npy header failed");
}

inline void write_compact_mask_npy(
    const std::string& compact_dir, size_t z0, size_t z1, const std::string& out_path) {
    auto m = load_compact_manifest(compact_dir);
    check(z1 >= z0 + 1 && z1 <= m.full_nz, "invalid [z0, z1) for --stitch-mask");
    std::sort(m.slabs.begin(), m.slabs.end(), [](const CompactSlabMeta& a, const CompactSlabMeta& b) {
        return a.z0 < b.z0;
    });
    const size_t nz = z1 - z0, ny = m.full_ny, nx = m.full_nx;
    check(ny == 0 || nx <= std::numeric_limits<size_t>::max() / ny, "mask plane overflow");
    const size_t pl = ny * nx;
    const std::string tmp_path = out_path + ".tmp";
    struct TmpGuard {
        std::string p;
        bool active = true;
        ~TmpGuard() {
            if (active) {
                std::error_code ec;
                std::filesystem::remove(p, ec);
            }
        }
    } tmp_guard{tmp_path, true};
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    check(bool(out), "open --stitch-mask tmp out failed: " + tmp_path);
    write_npy_header_stream(out, "|b1", {nz, ny, nx});

    std::vector<uint8_t> plane(pl, 0u);
    size_t next_z = z0;
    for (const auto& sm : m.slabs) {
        if (sm.z1 <= z0 || sm.z0 >= z1) continue;
        check(sm.z0 <= next_z, "compact manifest gap before z=" + std::to_string(next_z));
        const size_t ov0 = std::max(next_z, sm.z0);
        const size_t ov1 = std::min(z1, sm.z1);
        if (ov1 <= ov0) continue;
        const std::string spath = compact_dir + "/" + sm.file;
        const int fd = ::open(spath.c_str(), O_RDONLY);
        check(fd >= 0, "open compact slab failed: " + spath);
        struct stat st{};
        check(::fstat(fd, &st) == 0 && st.st_size >= static_cast<off_t>(sizeof(CompactHeader)),
              "short compact slab: " + spath);
        const size_t msz = static_cast<size_t>(st.st_size);
        void* map = ::mmap(nullptr, msz, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        check(map != MAP_FAILED, "mmap compact slab failed: " + spath);
        const auto* base_p = static_cast<const unsigned char*>(map);
        CompactHeader hdr{};
        std::memcpy(&hdr, base_p, sizeof(hdr));
        const bool ok_hdr = (std::memcmp(hdr.magic, "SPZOBS1\0", 8) == 0) &&
                            hdr.z0 == sm.z0 && hdr.z1 == sm.z1 && hdr.z1 > hdr.z0 &&
                            hdr.ny == ny && hdr.nx == nx;
        if (!ok_hdr) {
            ::munmap(map, msz);
            throw std::runtime_error("corrupt compact slab header: " + spath);
        }
        const size_t snz = hdr.z1 - hdr.z0;
        if (snz > (std::numeric_limits<size_t>::max() / sizeof(uint64_t)) - 1 ||
            hdr.nnz_obs > std::numeric_limits<size_t>::max() / sizeof(CompactRecord)) {
            ::munmap(map, msz);
            throw std::runtime_error("compact slab size overflow: " + spath);
        }
        const size_t off_bytes = (snz + 1) * sizeof(uint64_t);
        const size_t rec_bytes = static_cast<size_t>(hdr.nnz_obs) * sizeof(CompactRecord);
        if (msz < sizeof(CompactHeader) ||
            msz - sizeof(CompactHeader) < off_bytes ||
            msz - sizeof(CompactHeader) - off_bytes < rec_bytes) {
            ::munmap(map, msz);
            throw std::runtime_error("truncated compact slab: " + spath);
        }
        const auto* offs = reinterpret_cast<const uint64_t*>(base_p + sizeof(CompactHeader));
        const auto* recs = reinterpret_cast<const CompactRecord*>(base_p + sizeof(CompactHeader) + off_bytes);
        for (size_t z = ov0; z < ov1; ++z) {
            const size_t lz = z - sm.z0;
            if (!(offs[lz] <= offs[lz + 1] && offs[lz + 1] <= hdr.nnz_obs)) {
                ::munmap(map, msz);
                throw std::runtime_error("invalid compact slab plane offsets: " + spath);
            }
            std::fill(plane.begin(), plane.end(), uint8_t(0));
            const uint64_t r0 = offs[lz], r1 = offs[lz + 1];
            for (uint64_t ri = r0; ri < r1; ++ri) {
                const auto& r = recs[ri];
                if (r.xy_idx < pl) plane[r.xy_idx] = 1u;
            }
            out.write(reinterpret_cast<const char*>(plane.data()), static_cast<std::streamsize>(pl));
            check(bool(out), "write --stitch-mask plane failed: " + tmp_path);
        }
        ::munmap(map, msz);
        next_z = ov1;
    }
    check(next_z == z1, "compact manifest missing coverage ending at z=" + std::to_string(z1));
    out.flush();
    check(bool(out), "write --stitch-mask failed: " + tmp_path);
    out.close();
    std::filesystem::rename(tmp_path, out_path);
    tmp_guard.active = false;
}

}  // namespace wsm_ridge
