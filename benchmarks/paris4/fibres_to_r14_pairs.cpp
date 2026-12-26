// SPDX-License-Identifier: Apache-2.0
// Streaming C++20 + OpenMP R14/G14 symmetric pair generator and WSM triple-shield
// filter (interpolated support + winding chord path cuts + 50/50 mass balance).
//
// Reads SPZFIBR1 (`fibres.bin`), mmap'd Field A (`field.npy`), and mmap'd observed
// mask (`observed.npy`), and writes SPZPAIR1 (`pairs_r14_filtered.bin`) targeting
// `paris4_wsm_ridge_global_cuda` (note: post-rebalance weights may exceed 1.0f when
// mo > 2*ms > 0; CUDA solver accepts any finite w > 0).

#include "wsm_ridge_common.hpp"
#include "wsm_ridge_ingest.hpp"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using wsm_ridge::MappedNpy;
using wsm_ridge::PairRec;
using wsm_ridge::check;
using wsm_ridge::parse_double_strict;

struct R14Config {
    std::string fibres_path;
    std::string field_path;
    std::string mask_path;
    std::string compact_dir;
    std::string out_path;
    std::string stats_json_path;
    double src_sp = 8.64;
    double src_ox = 0.0, src_oy = 0.0, src_oz = 0.0;
    double grid_sp = 0.0;
    double grid_ox = 0.0, grid_oy = 0.0, grid_oz = 0.0;
    bool has_grid_meta = false;
    double cut_phase = 0.45;
    double soft_phase = 0.25;
    // Matches S3 interpolated-support policy (endpoints >= 0.30 and >= 50% chord >= 0.30).
    double min_obs_val = 0.30;
    double min_chord_obs_frac = 0.50;
    double lag0_um = 250.0;
    double lag1_um = 500.0;
    double scale0 = 1.0;
    double scale1 = 0.5;
    bool self_test = false;
};

struct Polyline {
    uint8_t family = 0;
    std::vector<float> xyz;  // 3 * count
};

struct FieldView {
    const float* f32 = nullptr;
    const double* f64 = nullptr;
    size_t nz = 0, ny = 0, nx = 0, pl = 0;
    double at(size_t i) const { return f32 ? double(f32[i]) : f64[i]; }
};

static inline double trilinear_field(const FieldView& f, double gz, double gy, double gx) {
    const size_t z0 = std::min(f.nz - 2, static_cast<size_t>(gz));
    const size_t y0 = std::min(f.ny - 2, static_cast<size_t>(gy));
    const size_t x0 = std::min(f.nx - 2, static_cast<size_t>(gx));
    const size_t z1 = z0 + 1, y1 = y0 + 1, x1 = x0 + 1;
    const double tz = gz - double(z0);
    const double ty = gy - double(y0);
    const double tx = gx - double(x0);
    auto g = [&](size_t cz, size_t cy, size_t cx) -> double {
        return f.at(cz * f.pl + cy * f.nx + cx);
    };
    const double v00 = g(z0, y0, x0) * (1.0 - tx) + g(z0, y0, x1) * tx;
    const double v01 = g(z0, y1, x0) * (1.0 - tx) + g(z0, y1, x1) * tx;
    const double v10 = g(z1, y0, x0) * (1.0 - tx) + g(z1, y0, x1) * tx;
    const double v11 = g(z1, y1, x0) * (1.0 - tx) + g(z1, y1, x1) * tx;
    const double v0 = v00 * (1.0 - ty) + v01 * ty;
    const double v1 = v10 * (1.0 - ty) + v11 * ty;
    return v0 * (1.0 - tz) + v1 * tz;
}

static inline double trilinear_mask(const uint8_t* m, size_t nz, size_t ny, size_t nx, size_t pl,
                                    double gz, double gy, double gx) {
    const size_t z0 = std::min(nz - 2, static_cast<size_t>(gz));
    const size_t y0 = std::min(ny - 2, static_cast<size_t>(gy));
    const size_t x0 = std::min(nx - 2, static_cast<size_t>(gx));
    const size_t z1 = z0 + 1, y1 = y0 + 1, x1 = x0 + 1;
    const double tz = gz - double(z0);
    const double ty = gy - double(y0);
    const double tx = gx - double(x0);
    auto g = [&](size_t cz, size_t cy, size_t cx) -> double {
        return m[cz * pl + cy * nx + cx] ? 1.0 : 0.0;
    };
    const double v00 = g(z0, y0, x0) * (1.0 - tx) + g(z0, y0, x1) * tx;
    const double v01 = g(z0, y1, x0) * (1.0 - tx) + g(z0, y1, x1) * tx;
    const double v10 = g(z1, y0, x0) * (1.0 - tx) + g(z1, y0, x1) * tx;
    const double v11 = g(z1, y1, x0) * (1.0 - tx) + g(z1, y1, x1) * tx;
    const double v0 = v00 * (1.0 - ty) + v01 * ty;
    const double v1 = v10 * (1.0 - ty) + v11 * ty;
    return v0 * (1.0 - tz) + v1 * tz;
}

static inline void interp_poly_point(const std::vector<float>& xyz, const std::vector<double>& arc,
                                     double s_target, float out[3]) {
    const size_t n = arc.size();
    if (s_target <= 0.0 || n <= 1) {
        out[0] = xyz[0]; out[1] = xyz[1]; out[2] = xyz[2];
        return;
    }
    if (s_target >= arc.back()) {
        out[0] = xyz[3 * (n - 1) + 0];
        out[1] = xyz[3 * (n - 1) + 1];
        out[2] = xyz[3 * (n - 1) + 2];
        return;
    }
    auto it = std::upper_bound(arc.begin(), arc.end(), s_target);
    size_t j = static_cast<size_t>(it - arc.begin());
    if (j == 0) j = 1;
    if (j >= n) j = n - 1;
    const size_t i = j - 1;
    const double ds = arc[j] - arc[i];
    const double t = (ds > 0.0) ? std::clamp((s_target - arc[i]) / ds, 0.0, 1.0) : 0.0;
    for (int d = 0; d < 3; ++d) {
        out[d] = static_cast<float>(double(xyz[3 * i + d]) * (1.0 - t) + double(xyz[3 * j + d]) * t);
    }
}

enum class FilterOutcome : uint8_t {
    Keep = 0,
    DropOutside = 1,
    DropSupport = 2,
    DropPhase = 3
};

static inline FilterOutcome evaluate_pair(
    const R14Config& cfg,
    const FieldView& field, const uint8_t* mask,
    const float pa[3], const float pb[3],
    double& out_factor, bool& out_attenuated) {
    out_factor = 1.0;
    out_attenuated = false;
    const double ax = (cfg.src_ox + double(pa[0]) * cfg.src_sp - cfg.grid_ox) / cfg.grid_sp;
    const double ay = (cfg.src_oy + double(pa[1]) * cfg.src_sp - cfg.grid_oy) / cfg.grid_sp;
    const double az = (cfg.src_oz + double(pa[2]) * cfg.src_sp - cfg.grid_oz) / cfg.grid_sp;
    const double bx = (cfg.src_ox + double(pb[0]) * cfg.src_sp - cfg.grid_ox) / cfg.grid_sp;
    const double by = (cfg.src_oy + double(pb[1]) * cfg.src_sp - cfg.grid_oy) / cfg.grid_sp;
    const double bz = (cfg.src_oz + double(pb[2]) * cfg.src_sp - cfg.grid_oz) / cfg.grid_sp;
    if (!std::isfinite(ax) || !std::isfinite(ay) || !std::isfinite(az) ||
        !std::isfinite(bx) || !std::isfinite(by) || !std::isfinite(bz)) {
        return FilterOutcome::DropOutside;
    }
    if (ax < 0.0 || ax > double(field.nx - 1) || ay < 0.0 || ay > double(field.ny - 1) ||
        az < 0.0 || az > double(field.nz - 1) || bx < 0.0 || bx > double(field.nx - 1) ||
        by < 0.0 || by > double(field.ny - 1) || bz < 0.0 || bz > double(field.nz - 1)) {
        return FilterOutcome::DropOutside;
    }

    // Match engine/src/workflow/winding_cut.hpp:159: 0.5-cell step, clamped in double before int cast.
    const double chord_cells = std::hypot(bx - ax, std::hypot(by - ay, bz - az));
    const int steps = static_cast<int>(std::clamp(std::ceil(chord_cells * 2.0), 2.0, 16.0));

    // Endpoint interpolated support check.
    const double obs_a = trilinear_mask(mask, field.nz, field.ny, field.nx, field.pl, az, ay, ax);
    const double obs_b = trilinear_mask(mask, field.nz, field.ny, field.nx, field.pl, bz, by, bx);
    if (obs_a < cfg.min_obs_val || obs_b < cfg.min_obs_val) {
        return FilterOutcome::DropSupport;
    }

    int obs_hits = 0;
    double w_min = std::numeric_limits<double>::infinity();
    double w_max = -std::numeric_limits<double>::infinity();
    double prev_w = 0.0;
    double tv = 0.0;
    for (int k = 0; k <= steps; ++k) {
        const double t = double(k) / double(steps);
        const double gx = ax + (bx - ax) * t;
        const double gy = ay + (by - ay) * t;
        const double gz = az + (bz - az) * t;
        const double mo = (k == 0)
            ? obs_a
            : ((k == steps) ? obs_b : trilinear_mask(mask, field.nz, field.ny, field.nx, field.pl, gz, gy, gx));
        if (mo >= cfg.min_obs_val) ++obs_hits;
        const double w = trilinear_field(field, gz, gy, gx);
        if (!std::isfinite(w)) return FilterOutcome::DropPhase;
        if (w < w_min) w_min = w;
        if (w > w_max) w_max = w;
        if (k > 0) tv += std::abs(w - prev_w);
        prev_w = w;
    }
    if (double(obs_hits) / double(steps + 1) < cfg.min_chord_obs_frac) {
        return FilterOutcome::DropSupport;
    }

    // Winding path-cut criterion matching engine/src/workflow/winding_cut.hpp: max(span, 0.75 * tv).
    const double phase_d = std::max(w_max - w_min, 0.75 * tv);
    if (phase_d >= cfg.cut_phase) {
        return FilterOutcome::DropPhase;
    }
    if (cfg.soft_phase > 0.0 && cfg.soft_phase < cfg.cut_phase && phase_d > cfg.soft_phase) {
        const double u = (phase_d - cfg.soft_phase) / (cfg.cut_phase - cfg.soft_phase);
        out_factor = 0.5 * (1.0 + std::cos(3.14159265358979323846 * u));
        out_attenuated = true;
        if (!(out_factor > 1e-6)) return FilterOutcome::DropPhase;
    }
    return FilterOutcome::Keep;
}

struct R14Stats {
    uint64_t fibres_read = 0;
    uint64_t fibres_skipped_nonfinite = 0;
    uint64_t orig_cand = 0, orig_kept = 0;
    uint64_t shift_cand = 0, shift_kept = 0;
    uint64_t drop_outside = 0, drop_support = 0, drop_phase = 0, attenuated = 0;
    double mass_orig[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
    double mass_shift[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
    double final_mass[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
    uint64_t total_written = 0;
};

static R14Stats run_r14_filter(const R14Config& cfg_in) {
    R14Config cfg = cfg_in;
    size_t cm_nz = 0, cm_ny = 0, cm_nx = 0;
    bool have_cm_dims = false;
    if (!cfg.compact_dir.empty()) {
        wsm_ridge::query_compact_manifest_dims(cfg.compact_dir, cm_nz, cm_ny, cm_nx,
                                               cfg.grid_ox, cfg.grid_oy, cfg.grid_oz, cfg.grid_sp);
        cfg.has_grid_meta = true;
        have_cm_dims = true;
    }
    check(cfg.has_grid_meta && std::isfinite(cfg.grid_sp) && cfg.grid_sp > 0.0 &&
              std::isfinite(cfg.grid_ox) && std::isfinite(cfg.grid_oy) && std::isfinite(cfg.grid_oz),
          "must supply finite --compact-dir or --grid-meta with grid_sp > 0");
    check(std::isfinite(cfg.src_sp) && cfg.src_sp > 0.0 &&
              std::isfinite(cfg.src_ox) && std::isfinite(cfg.src_oy) && std::isfinite(cfg.src_oz),
          "invalid --src-sp or --src-origin");
    check(std::isfinite(cfg.cut_phase) && cfg.cut_phase > 0.0 &&
              std::isfinite(cfg.soft_phase) && cfg.soft_phase >= 0.0 && cfg.soft_phase < cfg.cut_phase,
          "invalid --cut-phase / --soft-phase");
    check(std::isfinite(cfg.min_obs_val) && cfg.min_obs_val >= 0.0 && cfg.min_obs_val <= 1.0 &&
              std::isfinite(cfg.min_chord_obs_frac) && cfg.min_chord_obs_frac >= 0.0 &&
              cfg.min_chord_obs_frac <= 1.0,
          "invalid --min-obs-val / --min-chord-obs (expected [0, 1])");

    const MappedNpy field_arr(cfg.field_path, false);
    const MappedNpy mask_arr(cfg.mask_path, false);
    check(field_arr.shape().size() == 3 && mask_arr.shape().size() == 3, "field and mask must be 3D .npy");
    check(field_arr.shape() == mask_arr.shape(), "field and mask shape mismatch");
    check(field_arr.descr() == "<f4" || field_arr.descr() == "<f8",
          "field.npy dtype must be <f4 or <f8, got: " + field_arr.descr());
    check(mask_arr.meta().elem_size == 1, "mask must be 1-byte |b1 or |u1");
    const size_t nz = field_arr.shape()[0], ny = field_arr.shape()[1], nx = field_arr.shape()[2];
    check(nz >= 2 && ny >= 2 && nx >= 2, "field and mask dimensions must all be >= 2");
    if (have_cm_dims) {
        check(cm_nz == nz && cm_ny == ny && cm_nx == nx,
              "compact_manifest dimensions do not match field.npy shape");
    }
    FieldView field{};
    field.nz = nz; field.ny = ny; field.nx = nx; field.pl = ny * nx;
    if (field_arr.descr() == "<f4") field.f32 = field_arr.data<float>();
    else field.f64 = field_arr.data<double>();
    const uint8_t* mask_ptr = mask_arr.data<uint8_t>();

    const uint64_t fib_file_size = static_cast<uint64_t>(std::filesystem::file_size(cfg.fibres_path));
    check(fib_file_size >= 8, "short SPZFIBR1 file: " + cfg.fibres_path);
    std::ifstream in(cfg.fibres_path, std::ios::binary);
    check(bool(in), "open fibres.bin failed: " + cfg.fibres_path);
    char magic[8]{};
    in.read(magic, 8);
    check(bool(in) && std::memcmp(magic, "SPZFIBR1", 8) == 0, "bad SPZFIBR1 magic: " + cfg.fibres_path);
    uint64_t bytes_rem = fib_file_size - 8;

    const std::string pid_suf = "." + std::to_string(::getpid());
    const std::string orig_tmp = cfg.out_path + pid_suf + ".orig.tmp";
    const std::string shift_tmp = cfg.out_path + pid_suf + ".shift.tmp";
    const std::string final_tmp = cfg.out_path + pid_suf + ".final.tmp";
    struct TmpClean {
        std::string a, b, c;
        bool active = true;
        ~TmpClean() {
            if (active) {
                std::error_code ec;
                std::filesystem::remove(a, ec);
                std::filesystem::remove(b, ec);
                std::filesystem::remove(c, ec);
            }
        }
    } cleaner{orig_tmp, shift_tmp, final_tmp, true};

    std::ofstream f_orig(orig_tmp, std::ios::binary | std::ios::trunc);
    std::ofstream f_shift(shift_tmp, std::ios::binary | std::ios::trunc);
    check(bool(f_orig) && bool(f_shift), "open temp pair files failed");

    const double lags[2] = {cfg.lag0_um, cfg.lag1_um};
    const double scales[2] = {cfg.scale0, cfg.scale1};

    R14Stats st{};
    constexpr size_t kBatchFibres = 65536;
    std::vector<Polyline> batch;
    batch.reserve(kBatchFibres);

    auto process_batch = [&]() {
        const size_t nb = batch.size();
        if (nb == 0) return;
        std::vector<std::vector<PairRec>> out_orig(nb), out_shift(nb);
        uint64_t b_skip_nf = 0, b_oc = 0, b_ok = 0, b_sc = 0, b_sk = 0;
        uint64_t b_do = 0, b_ds = 0, b_dp = 0, b_att = 0;

        #pragma omp parallel for schedule(dynamic, 256) \
            reduction(+:b_skip_nf,b_oc,b_ok,b_sc,b_sk,b_do,b_ds,b_dp,b_att)
        for (size_t idx = 0; idx < nb; ++idx) {
            const Polyline& pl = batch[idx];
            const size_t count = pl.xyz.size() / 3;
            if (count < 2) continue;
            const uint8_t fam = pl.family;
            std::vector<double> arc(count, 0.0);
            bool all_fin = std::isfinite(pl.xyz[0]) && std::isfinite(pl.xyz[1]) && std::isfinite(pl.xyz[2]);
            for (size_t i = 1; i < count && all_fin; ++i) {
                const float x1 = pl.xyz[3 * i + 0], y1 = pl.xyz[3 * i + 1], z1 = pl.xyz[3 * i + 2];
                if (!std::isfinite(x1) || !std::isfinite(y1) || !std::isfinite(z1)) {
                    all_fin = false;
                    break;
                }
                const double dx = double(x1) - double(pl.xyz[3 * (i - 1) + 0]);
                const double dy = double(y1) - double(pl.xyz[3 * (i - 1) + 1]);
                const double dz = double(z1) - double(pl.xyz[3 * (i - 1) + 2]);
                const double seg = std::hypot(dx, std::hypot(dy, dz)) * cfg.src_sp;
                if (!std::isfinite(seg)) { all_fin = false; break; }
                arc[i] = arc[i - 1] + seg;
            }
            const double total_len = arc.back();
            if (!all_fin || !std::isfinite(total_len)) {
                ++b_skip_nf;
                continue;
            }
            auto& vo = out_orig[idx];
            auto& vs = out_shift[idx];

            for (int l = 0; l < 2; ++l) {
                const double h = lags[l];
                if (!(total_len >= h)) continue;
                const double base_w = scales[l];
                const uint32_t tag = static_cast<uint32_t>(fam) | (static_cast<uint32_t>(l) << 8);

                // Set 1: Disjoint pairs matching fibre_stream.cpp stepping, uniform initial weight * lag_scale.
                size_t a = 0;
                for (size_t i = 1; i < count; ++i) {
                    if (arc[i] - arc[a] < h) continue;
                    ++b_oc;
                    double fac = 1.0;
                    bool att = false;
                    const FilterOutcome oc = evaluate_pair(
                        cfg, field, mask_ptr, &pl.xyz[3 * a], &pl.xyz[3 * i], fac, att);
                    if (oc == FilterOutcome::Keep) {
                        PairRec r{};
                        std::memcpy(r.a, &pl.xyz[3 * a], 12);
                        std::memcpy(r.b, &pl.xyz[3 * i], 12);
                        r.w = static_cast<float>(base_w * fac);
                        r.tag = tag;
                        vo.push_back(r);
                        ++b_ok;
                        if (att) ++b_att;
                    } else if (oc == FilterOutcome::DropOutside) ++b_do;
                    else if (oc == FilterOutcome::DropSupport) ++b_ds;
                    else ++b_dp;
                    a = i;
                }

                // Set 2: G14/R14 symmetric overlapping pairs along arc (step <= h/3, centered if span < h/6).
                const double span = total_len - h;
                const double raw_cnt = (span >= h / 6.0) ? (std::ceil(span / (h / 3.0)) + 1.0) : 1.0;
                const size_t n_pts = static_cast<size_t>(std::min(raw_cnt, 1e7));
                for (size_t k = 0; k < n_pts; ++k) {
                    const double t0 = (n_pts > 1) ? (span * double(k) / double(n_pts - 1)) : (0.5 * span);
                    float pa[3], pb[3];
                    interp_poly_point(pl.xyz, arc, t0, pa);
                    interp_poly_point(pl.xyz, arc, t0 + h, pb);
                    ++b_sc;
                    double fac = 1.0;
                    bool att = false;
                    const FilterOutcome oc = evaluate_pair(cfg, field, mask_ptr, pa, pb, fac, att);
                    if (oc == FilterOutcome::Keep) {
                        PairRec r{};
                        std::memcpy(r.a, pa, 12);
                        std::memcpy(r.b, pb, 12);
                        r.w = static_cast<float>(base_w * fac);
                        r.tag = tag;
                        vs.push_back(r);
                        ++b_sk;
                        if (att) ++b_att;
                    } else if (oc == FilterOutcome::DropOutside) ++b_do;
                    else if (oc == FilterOutcome::DropSupport) ++b_ds;
                    else ++b_dp;
                }
            }
        }

        // Deterministic sequential write & mass accumulation (bit-identical across thread counts).
        for (size_t idx = 0; idx < nb; ++idx) {
            for (const auto& r : out_orig[idx]) {
                st.mass_orig[r.tag & 1u][(r.tag >> 8) & 1u] += double(r.w);
            }
            for (const auto& r : out_shift[idx]) {
                st.mass_shift[r.tag & 1u][(r.tag >> 8) & 1u] += double(r.w);
            }
            if (!out_orig[idx].empty()) {
                f_orig.write(reinterpret_cast<const char*>(out_orig[idx].data()),
                             static_cast<std::streamsize>(out_orig[idx].size() * sizeof(PairRec)));
            }
            if (!out_shift[idx].empty()) {
                f_shift.write(reinterpret_cast<const char*>(out_shift[idx].data()),
                              static_cast<std::streamsize>(out_shift[idx].size() * sizeof(PairRec)));
            }
        }
        check(bool(f_orig) && bool(f_shift), "write temp pair files failed");
        st.fibres_skipped_nonfinite += b_skip_nf;
        st.orig_cand += b_oc; st.orig_kept += b_ok;
        st.shift_cand += b_sc; st.shift_kept += b_sk;
        st.drop_outside += b_do; st.drop_support += b_ds;
        st.drop_phase += b_dp; st.attenuated += b_att;
        batch.clear();
    };

    while (bytes_rem > 0) {
        check(bytes_rem >= 5, "truncated SPZFIBR1 record header");
        uint8_t fam = 0;
        uint32_t count = 0;
        in.read(reinterpret_cast<char*>(&fam), 1);
        in.read(reinterpret_cast<char*>(&count), 4);
        check(bool(in), "I/O error reading SPZFIBR1 record header");
        check(fam <= 1u, "invalid SPZFIBR1 family (expected 0 or 1): " + std::to_string(int(fam)));
        bytes_rem -= 5;
        const uint64_t payload = uint64_t(count) * 12ULL;
        check(payload <= bytes_rem, "SPZFIBR1 record payload exceeds file size");
        Polyline pl;
        pl.family = fam;
        pl.xyz.resize(size_t(count) * 3);
        if (count > 0) {
            in.read(reinterpret_cast<char*>(pl.xyz.data()), static_cast<std::streamsize>(payload));
            check(bool(in), "I/O error reading SPZFIBR1 polyline payload");
            bytes_rem -= payload;
        }
        ++st.fibres_read;
        batch.push_back(std::move(pl));
        if (batch.size() >= kBatchFibres) process_batch();
    }
    check(!in.bad(), "I/O error at end of SPZFIBR1");
    process_batch();
    f_orig.close();
    f_shift.close();
    check(bool(f_orig) && bool(f_shift), "close temp pair files failed");

    // Compute exact R14/G14 50/50 mass balance multipliers per (family, lag).
    double mul_orig[2][2] = {{1.0, 1.0}, {1.0, 1.0}};
    double mul_shift[2][2] = {{1.0, 1.0}, {1.0, 1.0}};
    for (int f = 0; f < 2; ++f) {
        for (int l = 0; l < 2; ++l) {
            const double mo = st.mass_orig[f][l];
            const double ms = st.mass_shift[f][l];
            if (mo > 0.0 && ms > 0.0) {
                mul_orig[f][l] = 0.5;
                mul_shift[f][l] = 0.5 * (mo / ms);
            } else if (mo > 0.0) {
                mul_orig[f][l] = 1.0;
                mul_shift[f][l] = 0.0;
            } else if (ms > 0.0) {
                mul_orig[f][l] = 0.0;
                mul_shift[f][l] = 1.0;
            }
        }
    }

    // Stream Pass 2: emit balanced SPZPAIR1 atomically.
    std::ofstream out(final_tmp, std::ios::binary | std::ios::trunc);
    check(bool(out), "open final tmp SPZPAIR1 failed: " + final_tmp);
    out.write("SPZPAIR1", 8);
    constexpr size_t kChunk = 1u << 16;
    std::vector<PairRec> buf(kChunk);

    auto copy_scaled = [&](const std::string& src_path, const double mul[2][2]) {
        std::ifstream sf(src_path, std::ios::binary);
        check(bool(sf), "re-open temp pairs failed: " + src_path);
        for (;;) {
            sf.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(kChunk * sizeof(PairRec)));
            check(!sf.bad(), "I/O error reading temp pairs: " + src_path);
            const std::streamsize got = sf.gcount();
            if (got <= 0) break;
            check(got % static_cast<std::streamsize>(sizeof(PairRec)) == 0, "corrupt temp pair chunk");
            const size_t n = static_cast<size_t>(got) / sizeof(PairRec);
            for (size_t i = 0; i < n; ++i) {
                const int f = (buf[i].tag & 0xffu) == 0u ? 0 : 1;
                const int l = static_cast<int>((buf[i].tag >> 8) & 0xffu);
                const double m = (l >= 0 && l < 2) ? mul[f][l] : 0.0;
                buf[i].w = static_cast<float>(double(buf[i].w) * m);
                if (l >= 0 && l < 2) st.final_mass[f][l] += double(buf[i].w);
            }
            out.write(reinterpret_cast<const char*>(buf.data()), got);
            check(bool(out), "write final SPZPAIR1 failed");
            st.total_written += n;
        }
    };
    copy_scaled(orig_tmp, mul_orig);
    copy_scaled(shift_tmp, mul_shift);
    out.flush();
    out.close();
    check(bool(out), "flush/close final SPZPAIR1 failed");
    std::filesystem::rename(final_tmp, cfg.out_path);
    std::error_code ec;
    std::filesystem::remove(orig_tmp, ec);
    std::filesystem::remove(shift_tmp, ec);
    cleaner.active = false;
    return st;
}

static int run_self_test() {
    const std::string tdir = "/tmp/test_fibres_r14_" + std::to_string(::getpid());
    std::filesystem::create_directories(tdir);
    struct Guard {
        std::string d;
        ~Guard() { std::error_code ec; std::filesystem::remove_all(d, ec); }
    } guard{tdir};

    // Grid: 20 x 20 x 40 at 25 um spacing, non-zero origin (100, 200, 300) um; src_sp = 12.5 um.
    // W(z,y,x) = 0.0 except +0.8 turn jump for x >= 25 (tests hard path_cut >= 0.45),
    // and +0.35 turn ramp for y in [12, 16] (tests soft cosine attenuation between 0.25 and 0.45).
    const size_t nz = 20, ny = 20, nx = 40;
    std::vector<double> W(nz * ny * nx, 0.0);
    std::vector<uint8_t> M(nz * ny * nx, 1u);
    for (size_t z = 0; z < nz; ++z) {
        for (size_t y = 0; y < ny; ++y) {
            for (size_t x = 0; x < nx; ++x) {
                const size_t i = (z * ny + y) * nx + x;
                if (x >= 25) W[i] = 0.8;
                if (y >= 12) W[i] = std::max(W[i], 0.35 * std::min(1.0, double(y - 12) / 4.0));
                if (z >= 15) M[i] = 0u;  // air region for support test
            }
        }
    }
    const std::string fpath = tdir + "/field.npy";
    const std::string mpath = tdir + "/mask.npy";
    wsm_ridge::save_npy_f32(fpath, {nz, ny, nx}, W.data());
    {
        std::ofstream mf(mpath, std::ios::binary | std::ios::trunc);
        wsm_ridge::write_npy_header_stream(mf, "|b1", {nz, ny, nx});
        mf.write(reinterpret_cast<const char*>(M.data()), static_cast<std::streamsize>(M.size()));
    }

    auto make_fibres = [&](const std::string& p, bool reverse_clean) {
        std::ofstream ff(p, std::ios::binary | std::ios::trunc);
        ff.write("SPZFIBR1", 8);
        auto write_f = [&](uint8_t fam, const std::vector<std::array<float, 3>>& pts) {
            ff.write(reinterpret_cast<const char*>(&fam), 1);
            const uint32_t n = static_cast<uint32_t>(pts.size());
            ff.write(reinterpret_cast<const char*>(&n), 4);
            for (const auto& pt : pts) ff.write(reinterpret_cast<const char*>(pt.data()), 12);
        };
        // grid_origin=(100,200,300), src_origin=(100,200,300), grid_sp=25, src_sp=12.5 -> src_idx = 2 * grid_idx.
        std::vector<std::array<float, 3>> f1;
        for (int gx = 1; gx <= 24; ++gx) f1.push_back({float(2 * gx), 10.0f, 10.0f});
        if (reverse_clean) std::reverse(f1.begin(), f1.end());
        write_f(0, f1);
        std::vector<std::array<float, 3>> f2;
        for (int gx = 18; gx <= 34; ++gx) f2.push_back({float(2 * gx), 10.0f, 10.0f});
        write_f(0, f2);
        std::vector<std::array<float, 3>> f3;
        for (int gx = 1; gx <= 20; ++gx) f3.push_back({float(2 * gx), 10.0f, 34.0f});
        write_f(1, f3);
        std::vector<std::array<float, 3>> f4;
        for (int gy = 8; gy <= 19; ++gy) f4.push_back({10.0f, float(2 * gy), 10.0f});
        write_f(1, f4);
        // Fibre 5: contains NaN -> must be safely skipped without UB.
        write_f(0, {{2.0f, 2.0f, 2.0f}, {std::numeric_limits<float>::quiet_NaN(), 2.0f, 2.0f}});
    };

    const std::string fib_fwd = tdir + "/fibres_fwd.bin";
    const std::string fib_rev = tdir + "/fibres_rev.bin";
    make_fibres(fib_fwd, false);
    make_fibres(fib_rev, true);

    R14Config cfg;
    cfg.fibres_path = fib_fwd;
    cfg.field_path = fpath;
    cfg.mask_path = mpath;
    cfg.out_path = tdir + "/out_fwd.bin";
    cfg.src_ox = 100.0; cfg.src_oy = 200.0; cfg.src_oz = 300.0; cfg.src_sp = 12.5;
    cfg.grid_ox = 100.0; cfg.grid_oy = 200.0; cfg.grid_oz = 300.0; cfg.grid_sp = 25.0;
    cfg.has_grid_meta = true;
    const auto st = run_r14_filter(cfg);

    check(st.fibres_read == 5 && st.fibres_skipped_nonfinite == 1, "expected 5 fibres with 1 non-finite skipped");
    check(st.orig_kept >= 3 && st.shift_kept > st.orig_kept, "expected R14 shifted pairs > orig pairs");
    check(st.drop_support > 0, "expected air fibre dropped by support");
    check(st.drop_phase > 0, "expected jump fibre dropped by path_cuts");
    check(st.attenuated > 0, "expected soft-ramp fibre attenuated");
    for (int f = 0; f < 2; ++f) {
        for (int l = 0; l < 2; ++l) {
            if (st.mass_orig[f][l] > 0.0) {
                const double rel = std::abs(st.final_mass[f][l] - st.mass_orig[f][l]) / st.mass_orig[f][l];
                check(rel < 1e-5, "R14 mass balance mismatch: rel=" + std::to_string(rel));
            }
        }
    }
    const auto loaded = wsm_ridge::load_pairs_bin(cfg.out_path, 0.0, 255);
    check(loaded.size() == st.total_written, "loaded SPZPAIR1 count mismatch");
    // Verify individual 50/50 split between Set 1 (first orig_kept records) and Set 2 (remaining records).
    double split_o[2][2] = {{0, 0}, {0, 0}}, split_s[2][2] = {{0, 0}, {0, 0}};
    for (size_t i = 0; i < loaded.size(); ++i) {
        const auto& r = loaded[i];
        check(r.w > 0.0f && std::isfinite(r.w), "invalid output weight");
        check(!((r.a[0] < 49.0f && r.b[0] > 51.0f) || (r.b[0] < 49.0f && r.a[0] > 51.0f)),
              "cross-jump pair leaked past path_cuts!");
        const int f = r.tag & 1u, l = (r.tag >> 8) & 1u;
        if (i < st.orig_kept) split_o[f][l] += double(r.w);
        else split_s[f][l] += double(r.w);
    }
    for (int f = 0; f < 2; ++f) {
        for (int l = 0; l < 2; ++l) {
            if (st.mass_orig[f][l] > 0.0 && st.mass_shift[f][l] > 0.0) {
                const double target_half = 0.5 * st.mass_orig[f][l];
                check(std::abs(split_o[f][l] - target_half) / target_half < 1e-5, "Set 1 half-mass mismatch");
                check(std::abs(split_s[f][l] - target_half) / target_half < 1e-5, "Set 2 half-mass mismatch");
            }
        }
    }
    // Verify reversal symmetry on Set 2 counts and mass.
    R14Config cfg_rev = cfg;
    cfg_rev.fibres_path = fib_rev;
    cfg_rev.out_path = tdir + "/out_rev.bin";
    const auto st_rev = run_r14_filter(cfg_rev);
    check(st_rev.shift_kept == st.shift_kept &&
              std::abs(st_rev.mass_shift[0][0] - st.mass_shift[0][0]) < 1e-6 &&
              std::abs(st_rev.mass_shift[0][1] - st.mass_shift[0][1]) < 1e-6,
          "Set 2 reversal symmetry failed");

    std::cout << "FIBRES_R14_SELF_TEST=PASS orig=" << st.orig_kept
              << " shift=" << st.shift_kept << " drop_sup=" << st.drop_support
              << " drop_phase=" << st.drop_phase << " att=" << st.attenuated << "\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        R14Config cfg;
        auto need = [&](int& i, const char* f) -> std::string {
            check(i + 1 < argc, std::string("missing value for ") + f);
            return std::string(argv[++i]);
        };
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--self-test") cfg.self_test = true;
            else if (a == "--fibres") cfg.fibres_path = need(i, "--fibres");
            else if (a == "--field") cfg.field_path = need(i, "--field");
            else if (a == "--mask") cfg.mask_path = need(i, "--mask");
            else if (a == "--compact-dir") cfg.compact_dir = need(i, "--compact-dir");
            else if (a == "--out") cfg.out_path = need(i, "--out");
            else if (a == "--stats-json") cfg.stats_json_path = need(i, "--stats-json");
            else if (a == "--src-sp") cfg.src_sp = parse_double_strict(need(i, "--src-sp"), "--src-sp");
            else if (a == "--src-origin") {
                cfg.src_ox = parse_double_strict(need(i, "--src-origin"), "--src-origin ox");
                cfg.src_oy = parse_double_strict(need(i, "--src-origin"), "--src-origin oy");
                cfg.src_oz = parse_double_strict(need(i, "--src-origin"), "--src-origin oz");
            } else if (a == "--grid-meta") {
                cfg.grid_ox = parse_double_strict(need(i, "--grid-meta"), "--grid-meta ox");
                cfg.grid_oy = parse_double_strict(need(i, "--grid-meta"), "--grid-meta oy");
                cfg.grid_oz = parse_double_strict(need(i, "--grid-meta"), "--grid-meta oz");
                cfg.grid_sp = parse_double_strict(need(i, "--grid-meta"), "--grid-meta sp");
                cfg.has_grid_meta = true;
            } else if (a == "--cut-phase") cfg.cut_phase = parse_double_strict(need(i, "--cut-phase"), "--cut-phase");
            else if (a == "--soft-phase") cfg.soft_phase = parse_double_strict(need(i, "--soft-phase"), "--soft-phase");
            else if (a == "--min-obs-val") cfg.min_obs_val = parse_double_strict(need(i, "--min-obs-val"), "--min-obs-val");
            else if (a == "--min-chord-obs") cfg.min_chord_obs_frac = parse_double_strict(need(i, "--min-chord-obs"), "--min-chord-obs");
            else throw std::runtime_error("unknown option: " + a);
        }
        if (cfg.self_test) return run_self_test();
        check(!cfg.fibres_path.empty() && !cfg.field_path.empty() &&
                  !cfg.mask_path.empty() && !cfg.out_path.empty(),
              "required: --fibres --field --mask --out (--compact-dir or --grid-meta)");
        const auto t0 = std::chrono::steady_clock::now();
        const auto st = run_r14_filter(cfg);
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::ostringstream js;
        js << std::setprecision(10) << "{\n"
           << "  \"schema\": \"sprezzatura-r14-pairs-v1\",\n"
           << "  \"fibres_read\": " << st.fibres_read << ",\n"
           << "  \"fibres_skipped_nonfinite\": " << st.fibres_skipped_nonfinite << ",\n"
           << "  \"orig_cand\": " << st.orig_cand << ", \"orig_kept\": " << st.orig_kept << ",\n"
           << "  \"shift_cand\": " << st.shift_cand << ", \"shift_kept\": " << st.shift_kept << ",\n"
           << "  \"total_written\": " << st.total_written << ",\n"
           << "  \"drop_outside\": " << st.drop_outside << ",\n"
           << "  \"drop_support\": " << st.drop_support << ",\n"
           << "  \"drop_phase\": " << st.drop_phase << ",\n"
           << "  \"attenuated\": " << st.attenuated << ",\n"
           << "  \"cut_phase\": " << cfg.cut_phase << ", \"soft_phase\": " << cfg.soft_phase << ",\n"
           << "  \"min_obs_val\": " << cfg.min_obs_val << ", \"min_chord_obs_frac\": " << cfg.min_chord_obs_frac << ",\n"
           << "  \"mass_orig\": [[" << st.mass_orig[0][0] << ", " << st.mass_orig[0][1] << "], ["
           << st.mass_orig[1][0] << ", " << st.mass_orig[1][1] << "]],\n"
           << "  \"mass_shift\": [[" << st.mass_shift[0][0] << ", " << st.mass_shift[0][1] << "], ["
           << st.mass_shift[1][0] << ", " << st.mass_shift[1][1] << "]],\n"
           << "  \"final_mass\": [[" << st.final_mass[0][0] << ", " << st.final_mass[0][1] << "], ["
           << st.final_mass[1][0] << ", " << st.final_mass[1][1] << "]],\n"
           << "  \"wall_s\": " << dt << "\n}\n";
        std::cout << js.str();
        if (!cfg.stats_json_path.empty()) {
            std::ofstream jf(cfg.stats_json_path, std::ios::trunc);
            check(bool(jf), "write stats json failed: " + cfg.stats_json_path);
            jf << js.str();
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
