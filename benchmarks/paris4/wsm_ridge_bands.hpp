#pragma once
// Dynamic VRAM estimator, VRAM-/multi-GPU-aware band planner, and minimal
// JSON manifest / receipt I/O for Paris4 CUDA 3D MG-PCG + Huber solves.

#include "wsm_ridge_common.hpp"

#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace wsm_ridge {

struct VramEstimate {
    size_t phase1_bytes = 0;
    size_t phase2_bytes = 0;
    size_t peak_bytes = 0;
    double bytes_per_node = 0.0;
    size_t num_levels = 1;
    int coarsest_M = 0;
};

inline size_t checked_mul_sz(size_t a, size_t b, const char* what) {
    if (a == 0 || b == 0) return 0;
    check(a <= std::numeric_limits<size_t>::max() / b, std::string("VRAM overflow: ") + what);
    return a * b;
}

inline size_t checked_add_sz(size_t a, size_t b, const char* what) {
    check(a <= std::numeric_limits<size_t>::max() - b, std::string("VRAM overflow: ") + what);
    return a + b;
}

inline VramEstimate estimate_vram_bytes(
    size_t nz, size_t ny, size_t nx,
    const std::string& precision,
    const std::string& smoother,
    int coarse_max,
    double huber_wsm,
    double huber_pairs,
    int inpaint_passes,
    size_t active_pairs,
    const std::string& coarsen = "arith") {
    check(nz >= 2 && ny >= 2 && nx >= 2, "grid dims must be >= 2 for VRAM estimate");
    check(precision == "mixed" || precision == "fp64" || precision == "bf16", "invalid precision for VRAM estimate");
    check(smoother == "rbgs" || smoother == "jacobi", "invalid smoother for VRAM estimate");
    check(coarse_max >= 8 && coarse_max <= 4096, "coarse_max must be in [8, 4096]");

    const size_t plane = checked_mul_sz(ny, nx, "plane");
    const size_t nodes = checked_mul_sz(nz, plane, "nodes");
    const bool mixed = (precision == "mixed");
    const bool bf16 = (precision == "bf16");
    const bool use_jacobi = (smoother == "jacobi");
    const bool explicit_edges = (huber_wsm > 0.0);
    const bool galerkin = (coarsen == "galerkin");
    const size_t real_sz = bf16 ? 2 : (mixed ? 4 : 8);

    // Phase 1: upload T (SoA f32x3), W (f32), O (u8), optional inpaint double-buffer, RHS+sol.
    const size_t inpaint_b = checked_mul_sz(nodes, (inpaint_passes > 0) ? 31 : 17, "phase1_inpaint");
    const size_t rhs_b = checked_mul_sz(nodes, explicit_edges ? 56 : 32, "phase1_rhs");
    const size_t phase1 = std::max(inpaint_b, rhs_b);

    // Phase 2: L0 arrays + optional edges/Jacobi/pairs + coarse hierarchy + coarsest S.
    size_t p2 = 0;
    const size_t l0_per_node = bf16 ? 40 : (mixed ? 36 : 44); // bf16 keeps FP32 FPCG x,p,r,z,r_prev + 2B W_bf16
    p2 = checked_add_sz(p2, checked_mul_sz(nodes, l0_per_node, "l0_core"), "p2");
    if (explicit_edges) p2 = checked_add_sz(p2, checked_mul_sz(nodes, 24, "l0_edges"), "p2");
    if (use_jacobi) p2 = checked_add_sz(p2, checked_mul_sz(nodes, 2 * real_sz, "l0_jacobi"), "p2");
    if (active_pairs > 0) {
        size_t pair_b = checked_mul_sz(active_pairs, 16 * 8 + 16 * 4 + 4, "l0_pair_arrays");
        if (huber_pairs > 0.0) pair_b = checked_add_sz(pair_b, checked_mul_sz(active_pairs, 4, "l0_pair_base_w"), "p2");
        pair_b = checked_add_sz(pair_b, checked_mul_sz(active_pairs, real_sz, "l0_pair_dots"), "p2");
        pair_b = checked_add_sz(pair_b, checked_mul_sz(nodes, real_sz, "l0_pair_diag"), "p2");
        p2 = checked_add_sz(p2, pair_b, "p2");
    }

    size_t cz = nz, cy = ny, cx = nx, cnodes = nodes;
    size_t levels = 1;
    while (cnodes > static_cast<size_t>(coarse_max)) {
        const size_t nz_n = galerkin ? ((cz > 2) ? (cz / 2 + 1) : 2) : std::max<size_t>(2, (cz + 1) / 2);
        const size_t ny_n = galerkin ? ((cy > 2) ? (cy / 2 + 1) : 2) : std::max<size_t>(2, (cy + 1) / 2);
        const size_t nx_n = galerkin ? ((cx > 2) ? (cx / 2 + 1) : 2) : std::max<size_t>(2, (cx + 1) / 2);
        if (nz_n == cz && ny_n == cy && nx_n == cx) break;
        cz = nz_n; cy = ny_n; cx = nx_n;
        cnodes = checked_mul_sz(cz, checked_mul_sz(cy, cx, "cplane"), "cnodes");
        ++levels;

        const size_t mat_b = galerkin ? (14 * (bf16 ? 2 : 4)) : 12;
        const size_t lbytes = checked_mul_sz(cnodes, mat_b + (use_jacobi ? 4 : 2) * real_sz, "coarse_lvl");
        p2 = checked_add_sz(p2, lbytes, "p2");
        if (active_pairs > 0) {
            size_t cp = checked_mul_sz(active_pairs, 16 * 8 + 16 * 4 + 4 + real_sz, "coarse_pairs");
            cp = checked_add_sz(cp, checked_mul_sz(cnodes, real_sz, "coarse_pair_diag"), "p2");
            p2 = checked_add_sz(p2, cp, "p2");
        }
    }

    const int coarsest_M = (cnodes >= 2 && cnodes <= 4096) ? static_cast<int>(cnodes - 1) : 0;
    if (coarsest_M > 0) {
        const size_t s_elems = checked_mul_sz(static_cast<size_t>(coarsest_M), static_cast<size_t>(coarsest_M), "chol_S");
        p2 = checked_add_sz(p2, checked_mul_sz(s_elems, sizeof(double), "chol_S_bytes"), "p2");
    }

    VramEstimate est;
    est.phase1_bytes = phase1;
    est.phase2_bytes = p2;
    est.peak_bytes = std::max(phase1, p2);
    est.bytes_per_node = double(est.peak_bytes) / double(nodes);
    est.num_levels = levels;
    est.coarsest_M = coarsest_M;
    return est;
}

inline size_t find_max_feasible_nz(
    size_t ny, size_t nx, size_t upper_nz, size_t budget_bytes,
    const std::string& precision, const std::string& smoother,
    int coarse_max, double huber_wsm, double huber_pairs,
    int inpaint_passes, size_t active_pairs,
    const std::string& coarsen = "arith") {
    if (upper_nz < 2) return 0;
    const auto e2 = estimate_vram_bytes(2, ny, nx, precision, smoother, coarse_max,
                                        huber_wsm, huber_pairs, inpaint_passes, active_pairs, coarsen);
    if (e2.peak_bytes > budget_bytes) return 0;
    size_t lo = 2, hi = upper_nz, best = 2;
    while (lo <= hi) {
        const size_t mid = lo + (hi - lo) / 2;
        const auto em = estimate_vram_bytes(mid, ny, nx, precision, smoother, coarse_max,
                                            huber_wsm, huber_pairs, inpaint_passes, active_pairs, coarsen);
        if (em.peak_bytes <= budget_bytes) {
            best = mid;
            lo = mid + 1;
        } else {
            if (mid == 2) break;
            hi = mid - 1;
        }
    }
    return best;
}

struct GpuInfo {
    int id = 0;
    std::string name;
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    int sm_major = 0;
    int sm_minor = 0;
};

struct BandSpec {
    size_t band_id = 0;
    size_t z0 = 0;
    size_t z1 = 0;
    size_t nz = 0;
    size_t overlap_prev = 0;
    size_t overlap_next = 0;
    size_t est_vram_bytes = 0;
    double est_b_per_node = 0.0;
    int assigned_gpu = 0;
};

struct BandPlanRequest {
    size_t total_nz = 0;
    size_t ny = 0;
    size_t nx = 0;
    size_t z_begin = 0;
    size_t overlap_z = 8;
    size_t align_z = 8;
    size_t min_band_z = 44;
    size_t max_band_z = 0;
    size_t band_z_override = 0;
    size_t num_bands_override = 0;
    double vram_util = 0.78;
    size_t reserve_mb = 1024;
    size_t est_pairs_per_band = 0;
    std::string precision = "mixed";
    std::string smoother = "rbgs";
    std::string coarsen = "arith";
    int coarse_max = 512;
    double huber_wsm = 0.0;
    double huber_pairs = 0.0;
    int inpaint_passes = 0;
    std::vector<GpuInfo> gpus;
};

struct BandPlan {
    std::string schema = "wsm_band_plan_v1";
    size_t total_nz = 0;
    size_t ny = 0;
    size_t nx = 0;
    size_t z_begin = 0;
    size_t overlap_z = 8;
    size_t align_z = 8;
    size_t min_band_z = 44;
    size_t max_band_z = 0;
    double vram_util = 0.78;
    size_t reserve_mb = 1024;
    size_t est_pairs_per_band = 0;
    std::string precision = "mixed";
    std::string smoother = "rbgs";
    std::string coarsen = "arith";
    int coarse_max = 512;
    double huber_wsm = 0.0;
    double huber_pairs = 0.0;
    int inpaint_passes = 0;
    std::vector<GpuInfo> gpus;
    size_t vram_budget_bytes = 0;
    size_t nz_vram_max = 0;
    size_t nz_cap = 0;
    size_t chosen_band_z = 0;
    size_t num_bands = 0;
    std::vector<std::string> warnings;
    std::vector<BandSpec> bands;
};

inline std::vector<int> parse_devices_csv(const std::string& csv) {
    check(!csv.empty(), "empty --devices list");
    std::vector<int> out;
    size_t pos = 0;
    while (pos <= csv.size()) {
        const size_t comma = csv.find(',', pos);
        const std::string tok = (comma == std::string::npos) ? csv.substr(pos) : csv.substr(pos, comma - pos);
        check(!tok.empty(), "empty device ordinal in --devices: " + csv);
        const long long id = parse_i64_strict(tok, "--devices");
        check(id >= 0 && id <= 1024, "device ordinal out of range in --devices: " + tok);
        if (std::find(out.begin(), out.end(), static_cast<int>(id)) != out.end()) {
            throw std::runtime_error("duplicate device ordinal in --devices: " + tok);
        }
        out.push_back(static_cast<int>(id));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}

inline std::vector<GpuInfo> parse_sim_gpus(const std::string& spec) {
    const size_t colon = spec.find(':');
    check(colon != std::string::npos && colon > 0 && colon + 1 < spec.size(),
          "invalid --sim-gpus format (expected <count>:<vram_gb>): " + spec);
    const long long count = parse_i64_strict(spec.substr(0, colon), "--sim-gpus count");
    const double vram_gb = parse_double_strict(spec.substr(colon + 1), "--sim-gpus vram_gb");
    check(count >= 1 && count <= 256, "--sim-gpus count must be in [1, 256]");
    check(vram_gb >= 0.5 && vram_gb <= 4096.0, "--sim-gpus vram_gb must be in [0.5, 4096]");
    const size_t bytes = static_cast<size_t>(std::floor(vram_gb * 1e9));
    std::vector<GpuInfo> out;
    out.reserve(static_cast<size_t>(count));
    for (long long i = 0; i < count; ++i) {
        GpuInfo g;
        g.id = static_cast<int>(i);
        g.name = "Simulated GPU";
        g.free_bytes = bytes;
        g.total_bytes = bytes;
        out.push_back(std::move(g));
    }
    return out;
}

inline size_t ceil_div_sz(size_t num, size_t den) {
    return (num + den - 1) / den;
}

inline BandPlan compute_band_plan(const BandPlanRequest& req) {
    check(req.total_nz >= 2 && req.ny >= 2 && req.nx >= 2, "plan dims must be >= 2");
    check(!req.gpus.empty(), "at least one GPU is required for band planning");
    check(req.vram_util > 0.1 && req.vram_util <= 0.95, "--vram-util must be in (0.1, 0.95]");
    check(req.align_z >= 1, "--align-z must be >= 1");
    check(req.min_band_z >= 2, "--min-band-z must be >= 2");
    check(req.precision == "mixed" || req.precision == "fp64" || req.precision == "bf16", "invalid precision");
    check(req.smoother == "rbgs" || req.smoother == "jacobi", "invalid smoother");
    check(req.band_z_override == 0 || req.num_bands_override == 0,
          "cannot combine --band-z and --num-bands");

    size_t v_min = req.gpus[0].free_bytes;
    for (const auto& g : req.gpus) v_min = std::min(v_min, g.free_bytes);
    const size_t eff_reserve = std::min<size_t>(req.reserve_mb * (size_t(1) << 20), v_min / 6);
    const size_t scaled = static_cast<size_t>(std::floor(req.vram_util * double(v_min)));
    check(scaled > eff_reserve, "VRAM budget is non-positive after reserve");
    const size_t v_budget = scaled - eff_reserve;

    const size_t nz_vram_max = find_max_feasible_nz(
        req.ny, req.nx, req.total_nz, v_budget,
        req.precision, req.smoother, req.coarse_max,
        req.huber_wsm, req.huber_pairs, req.inpaint_passes, req.est_pairs_per_band, req.coarsen);
    check(nz_vram_max >= 2,
          "insufficient VRAM budget even for nz=2 (budget_gb=" +
              std::to_string(double(v_budget) / 1e9) + ")");

    const size_t nz_cap = (req.max_band_z > 0) ? std::min(nz_vram_max, req.max_band_z) : nz_vram_max;
    check(req.overlap_z < nz_cap && req.overlap_z <= nz_cap / 2,
          "--overlap-z (" + std::to_string(req.overlap_z) + ") exceeds half of feasible band height nz_cap=" +
              std::to_string(nz_cap));

    BandPlan plan;
    plan.total_nz = req.total_nz;
    plan.ny = req.ny;
    plan.nx = req.nx;
    plan.z_begin = req.z_begin;
    plan.overlap_z = req.overlap_z;
    plan.align_z = req.align_z;
    plan.min_band_z = req.min_band_z;
    plan.max_band_z = req.max_band_z;
    plan.vram_util = req.vram_util;
    plan.reserve_mb = req.reserve_mb;
    plan.est_pairs_per_band = req.est_pairs_per_band;
    plan.precision = req.precision;
    plan.smoother = req.smoother;
    plan.coarse_max = req.coarse_max;
    plan.huber_wsm = req.huber_wsm;
    plan.huber_pairs = req.huber_pairs;
    plan.inpaint_passes = req.inpaint_passes;
    plan.gpus = req.gpus;
    plan.vram_budget_bytes = v_budget;
    plan.nz_vram_max = nz_vram_max;
    plan.nz_cap = nz_cap;

    const size_t nz_floor = std::min(req.total_nz, std::min(req.min_band_z, nz_cap));
    if (nz_cap < req.min_band_z && req.total_nz >= req.min_band_z) {
        plan.warnings.push_back("vram_below_min_band_z");
    }

    size_t K = 1;
    size_t chosen_nz = req.total_nz;
    const size_t G = req.gpus.size();

    if (req.band_z_override > 0) {
        const size_t bz = req.band_z_override;
        check(bz >= 2, "--band-z must be >= 2");
        check(bz > req.overlap_z, "--band-z must be > --overlap-z");
        check(bz <= nz_vram_max,
              "--band-z=" + std::to_string(bz) + " exceeds VRAM limit nz_vram_max=" +
                  std::to_string(nz_vram_max) + " (budget_gb=" +
                  std::to_string(double(v_budget) / 1e9) + ")");
        chosen_nz = std::min(req.total_nz, bz);
        if (req.total_nz <= chosen_nz) {
            K = 1;
        } else {
            const size_t step = chosen_nz - req.overlap_z;
            K = 1 + ceil_div_sz(req.total_nz - chosen_nz, step);
        }
    } else if (req.num_bands_override > 0) {
        K = req.num_bands_override;
        check(K >= 1, "--num-bands must be >= 1");
        const size_t total_span = checked_add_sz(
            req.total_nz, checked_mul_sz(K - 1, req.overlap_z, "overlap_span"), "total_span");
        chosen_nz = (K == 1) ? req.total_nz : ceil_div_sz(total_span, K);
        check(chosen_nz <= nz_vram_max && chosen_nz > req.overlap_z,
              "--num-bands=" + std::to_string(K) + " yields band_z=" + std::to_string(chosen_nz) +
                  " exceeding nz_vram_max=" + std::to_string(nz_vram_max) +
                  "; increase --num-bands to >= " +
                  std::to_string((req.total_nz <= nz_vram_max)
                                     ? size_t(1)
                                     : (1 + ceil_div_sz(req.total_nz - nz_vram_max, nz_vram_max - req.overlap_z))));
    } else {
        const size_t K_min = (req.total_nz <= nz_cap)
                                 ? 1
                                 : (1 + ceil_div_sz(req.total_nz - nz_cap, nz_cap - req.overlap_z));
        const size_t floor_step = std::max<size_t>(1, (nz_floor > req.overlap_z) ? (nz_floor - req.overlap_z) : 1);
        const size_t K_max_phys = (req.total_nz <= nz_floor)
                                      ? 1
                                      : (1 + (req.total_nz - nz_floor) / floor_step);
        const size_t K_bal = ceil_div_sz(K_min, G) * G;
        if (K_bal <= K_max_phys) {
            K = K_bal;
        } else if (K_min <= K_max_phys) {
            K = K_max_phys;
        } else {
            K = K_min;
        }
        const size_t total_span = checked_add_sz(
            req.total_nz, checked_mul_sz(K - 1, req.overlap_z, "overlap_span"), "total_span");
        const size_t nz_raw = (K == 1) ? req.total_nz : ceil_div_sz(total_span, K);
        size_t step = (nz_raw > req.overlap_z) ? (nz_raw - req.overlap_z) : 1;
        if (req.align_z > 1 && K > 1) {
            const size_t step_aligned = ceil_div_sz(step, req.align_z) * req.align_z;
            if (step_aligned + req.overlap_z <= nz_cap) step = step_aligned;
        }
        chosen_nz = (K == 1) ? req.total_nz : std::min(req.total_nz, std::min(nz_cap, std::max(nz_raw, step + req.overlap_z)));
    }

    if (K > 1 && chosen_nz == req.total_nz) K = 1;
    plan.num_bands = K;
    plan.chosen_band_z = chosen_nz;
    plan.bands.reserve(K);

    const auto est = estimate_vram_bytes(chosen_nz, req.ny, req.nx,
                                         req.precision, req.smoother, req.coarse_max,
                                         req.huber_wsm, req.huber_pairs, req.inpaint_passes,
                                         req.est_pairs_per_band, req.coarsen);
    if (K == 1) {
        BandSpec b;
        b.band_id = 0;
        b.z0 = req.z_begin;
        b.z1 = req.z_begin + req.total_nz;
        b.nz = req.total_nz;
        b.est_vram_bytes = est.peak_bytes;
        b.est_b_per_node = est.bytes_per_node;
        b.assigned_gpu = req.gpus[0].id;
        plan.bands.push_back(b);
    } else {
        const size_t span = req.total_nz - chosen_nz;
        const size_t max_step = chosen_nz - req.overlap_z;
        std::vector<size_t> starts(K, 0);
        for (size_t i = 0; i < K; ++i) {
            if (i == 0) {
                starts[i] = 0;
            } else if (i + 1 == K) {
                starts[i] = span;
            } else {
                const double ideal = double(i) * double(span) / double(K - 1);
                size_t s = static_cast<size_t>(std::llround(ideal));
                if (req.align_z > 1) {
                    const size_t snapped = static_cast<size_t>(std::llround(ideal / double(req.align_z))) * req.align_z;
                    if (snapped <= span) s = snapped;
                }
                starts[i] = std::min(span, s);
            }
        }
        // Enforce non-decreasing starts and max_step <= chosen_nz - overlap_z while preserving starts[K-1] = span.
        starts[0] = 0;
        starts[K - 1] = span;
        for (size_t i = 1; i + 1 < K; ++i) {
            if (starts[i] < starts[i - 1]) starts[i] = starts[i - 1];
            if (starts[i] - starts[i - 1] > max_step) starts[i] = starts[i - 1] + max_step;
            if (starts[i] > span) starts[i] = span;
        }
        for (size_t i = K - 1; i > 0; --i) {
            if (starts[i] - starts[i - 1] > max_step) starts[i - 1] = starts[i] - max_step;
        }
        for (size_t i = 0; i < K; ++i) {
            BandSpec b;
            b.band_id = i;
            b.z0 = req.z_begin + starts[i];
            b.z1 = b.z0 + chosen_nz;
            b.nz = chosen_nz;
            b.est_vram_bytes = est.peak_bytes;
            b.est_b_per_node = est.bytes_per_node;
            b.assigned_gpu = req.gpus[i % G].id;
            plan.bands.push_back(b);
        }
        for (size_t i = 0; i < K; ++i) {
            if (i > 0) {
                check(plan.bands[i - 1].z1 >= plan.bands[i].z0, "internal band gap detected");
                plan.bands[i].overlap_prev = plan.bands[i - 1].z1 - plan.bands[i].z0;
            }
            if (i + 1 < K) {
                check(plan.bands[i].z1 >= plan.bands[i + 1].z0, "internal band gap detected");
                plan.bands[i].overlap_next = plan.bands[i].z1 - plan.bands[i + 1].z0;
            }
        }
    }
    return plan;
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
                    out += buf;
                } else {
                    out.push_back(c);
                }
        }
    }
    return out;
}

inline std::string format_band_id(size_t band_id) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "band_%04zu", band_id);
    return std::string(buf);
}

inline std::string format_band_plan_json(const BandPlan& p) {
    std::ostringstream os;
    os << std::setprecision(6);
    os << "{\n";
    os << "  \"schema\": \"" << json_escape(p.schema) << "\",\n";
    os << "  \"total_nz\": " << p.total_nz << ",\n";
    os << "  \"ny\": " << p.ny << ",\n";
    os << "  \"nx\": " << p.nx << ",\n";
    os << "  \"z_begin\": " << p.z_begin << ",\n";
    os << "  \"overlap_z\": " << p.overlap_z << ",\n";
    os << "  \"align_z\": " << p.align_z << ",\n";
    os << "  \"min_band_z\": " << p.min_band_z << ",\n";
    os << "  \"max_band_z\": " << p.max_band_z << ",\n";
    os << "  \"vram_util\": " << p.vram_util << ",\n";
    os << "  \"reserve_mb\": " << p.reserve_mb << ",\n";
    os << "  \"est_pairs_per_band\": " << p.est_pairs_per_band << ",\n";
    os << "  \"precision\": \"" << json_escape(p.precision) << "\",\n";
    os << "  \"smoother\": \"" << json_escape(p.smoother) << "\",\n";
    os << "  \"coarse_max\": " << p.coarse_max << ",\n";
    os << "  \"huber_wsm\": " << p.huber_wsm << ",\n";
    os << "  \"huber_pairs\": " << p.huber_pairs << ",\n";
    os << "  \"inpaint_passes\": " << p.inpaint_passes << ",\n";
    os << "  \"vram_budget_bytes\": " << p.vram_budget_bytes << ",\n";
    os << "  \"nz_vram_max\": " << p.nz_vram_max << ",\n";
    os << "  \"nz_cap\": " << p.nz_cap << ",\n";
    os << "  \"chosen_band_z\": " << p.chosen_band_z << ",\n";
    os << "  \"num_bands\": " << p.num_bands << ",\n";
    os << "  \"gpus\": [\n";
    for (size_t i = 0; i < p.gpus.size(); ++i) {
        const auto& g = p.gpus[i];
        os << "    {\"id\": " << g.id << ", \"name\": \"" << json_escape(g.name)
           << "\", \"free_bytes\": " << g.free_bytes << ", \"total_bytes\": " << g.total_bytes
           << ", \"sm_major\": " << g.sm_major << ", \"sm_minor\": " << g.sm_minor << "}"
           << (i + 1 < p.gpus.size() ? "," : "") << "\n";
    }
    os << "  ],\n";
    os << "  \"warnings\": [";
    for (size_t i = 0; i < p.warnings.size(); ++i) {
        if (i) os << ", ";
        os << "\"" << json_escape(p.warnings[i]) << "\"";
    }
    os << "],\n";
    os << "  \"bands\": [\n";
    for (size_t i = 0; i < p.bands.size(); ++i) {
        const auto& b = p.bands[i];
        os << "    {\"band_id\": " << b.band_id
           << ", \"z0\": " << b.z0
           << ", \"z1\": " << b.z1
           << ", \"nz\": " << b.nz
           << ", \"overlap_prev\": " << b.overlap_prev
           << ", \"overlap_next\": " << b.overlap_next
           << ", \"est_vram_bytes\": " << b.est_vram_bytes
           << ", \"est_b_per_node\": " << b.est_b_per_node
           << ", \"assigned_gpu\": " << b.assigned_gpu << "}"
           << (i + 1 < p.bands.size() ? "," : "") << "\n";
    }
    os << "  ]\n";
    os << "}\n";
    return os.str();
}

inline std::string format_band_plan_table(const BandPlan& p) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(2);
    const double per_band_gb = p.bands.empty() ? 0.0 : (double(p.bands[0].est_vram_bytes) / 1e9);
    const double per_band_bn = p.bands.empty() ? 0.0 : p.bands[0].est_b_per_node;
    os << "BAND_PLAN schema=" << p.schema
       << " dims=" << p.total_nz << "x" << p.ny << "x" << p.nx
       << " z_begin=" << p.z_begin
       << " gpus=" << p.gpus.size()
       << " budget_gb=" << (double(p.vram_budget_bytes) / 1e9)
       << " nz_vram_max=" << p.nz_vram_max
       << " band_z=" << p.chosen_band_z
       << " num_bands=" << p.num_bands
       << " est_vram_gb=" << per_band_gb
       << " b_per_node=" << per_band_bn
       << " prec=" << p.precision
       << " smoother=" << p.smoother
       << " pairs=" << p.est_pairs_per_band << "\n";
    for (const auto& w : p.warnings) {
        os << "  WARNING: " << w << "\n";
    }
    const size_t show = std::min<size_t>(p.bands.size(), 8);
    for (size_t i = 0; i < show; ++i) {
        const auto& b = p.bands[i];
        os << "  " << format_band_id(b.band_id)
           << " z=[" << b.z0 << "," << b.z1 << ")"
           << " nz=" << b.nz
           << " ov=(" << b.overlap_prev << "," << b.overlap_next << ")"
           << " vram_gb=" << (double(b.est_vram_bytes) / 1e9)
           << " gpu=" << b.assigned_gpu << "\n";
    }
    if (p.bands.size() > show) {
        const auto& b = p.bands.back();
        os << "  ... (" << (p.bands.size() - show - 1) << " middle bands omitted) ...\n";
        os << "  " << format_band_id(b.band_id)
           << " z=[" << b.z0 << "," << b.z1 << ")"
           << " nz=" << b.nz
           << " ov=(" << b.overlap_prev << "," << b.overlap_next << ")"
           << " vram_gb=" << (double(b.est_vram_bytes) / 1e9)
           << " gpu=" << b.assigned_gpu << "\n";
    }
    return os.str();
}

inline void write_text_file_atomic(const std::string& path, const std::string& content) {
    const std::filesystem::path dst(path);
    if (!dst.parent_path().empty()) {
        std::filesystem::create_directories(dst.parent_path());
    }
    const std::string tmp = path + ".tmp." + std::to_string(static_cast<long long>(::getpid()));
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        check(bool(f), "open temp file failed: " + tmp);
        f.write(content.data(), static_cast<std::streamsize>(content.size()));
        f.flush();
        check(bool(f), "write temp file failed: " + tmp);
    }
    check(std::rename(tmp.c_str(), path.c_str()) == 0, "atomic rename failed: " + tmp + " -> " + path);
}

inline void write_band_plan_json(const std::string& path, const BandPlan& plan) {
    write_text_file_atomic(path, format_band_plan_json(plan));
}

// Minimal strict JSON parser for our wsm_band_plan_v1 / wsm_band_receipt_v1 schemas.
struct MiniJson {
    using Array = std::vector<MiniJson>;
    using Object = std::map<std::string, MiniJson>;
    std::variant<std::nullptr_t, bool, double, std::string, Array, Object> val = nullptr;

    bool is_obj() const { return std::holds_alternative<Object>(val); }
    bool is_arr() const { return std::holds_alternative<Array>(val); }
    bool is_str() const { return std::holds_alternative<std::string>(val); }
    bool is_num() const { return std::holds_alternative<double>(val); }
    bool is_bool() const { return std::holds_alternative<bool>(val); }
    const Object& as_obj() const { check(is_obj(), "JSON expected object"); return std::get<Object>(val); }
    const Array& as_arr() const { check(is_arr(), "JSON expected array"); return std::get<Array>(val); }
    const std::string& as_str() const { check(is_str(), "JSON expected string"); return std::get<std::string>(val); }
    double as_num() const { check(is_num(), "JSON expected number"); return std::get<double>(val); }
    bool as_bool() const { check(is_bool(), "JSON expected bool"); return std::get<bool>(val); }

    const MiniJson& at(const std::string& key) const {
        const auto& o = as_obj();
        const auto it = o.find(key);
        check(it != o.end(), "missing JSON key: " + key);
        return it->second;
    }
    size_t as_sz() const {
        const double d = as_num();
        check(std::isfinite(d) && d >= 0.0, "JSON expected non-negative integer");
        return static_cast<size_t>(std::llround(d));
    }
    int as_int() const {
        const double d = as_num();
        check(std::isfinite(d), "JSON expected integer");
        return static_cast<int>(std::llround(d));
    }
};

class MiniJsonParser {
    const std::string& s_;
    size_t p_ = 0;

    void ws() {
        while (p_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[p_]))) ++p_;
    }
    char peek() const { check(p_ < s_.size(), "unexpected EOF in JSON"); return s_[p_]; }
    char next() { check(p_ < s_.size(), "unexpected EOF in JSON"); return s_[p_++]; }
    void expect(char c) {
        ws();
        check(next() == c, std::string("expected '") + c + "' in JSON");
    }

    std::string parse_str() {
        expect('"');
        std::string out;
        while (p_ < s_.size()) {
            const char c = next();
            if (c == '"') return out;
            if (c == '\\') {
                const char e = next();
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        check(p_ + 4 <= s_.size(), "truncated \\u escape in JSON");
                        unsigned code = 0;
                        for (int k = 0; k < 4; ++k) {
                            const char h = next();
                            code <<= 4;
                            if (h >= '0' && h <= '9') code |= unsigned(h - '0');
                            else if (h >= 'a' && h <= 'f') code |= unsigned(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') code |= unsigned(h - 'A' + 10);
                            else throw std::runtime_error("invalid \\u hex in JSON");
                        }
                        out.push_back(code < 128 ? static_cast<char>(code) : '?');
                        break;
                    }
                    default: throw std::runtime_error("invalid escape in JSON");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("unterminated string in JSON");
    }

    double parse_num() {
        ws();
        const char* start = s_.c_str() + p_;
        char* end = nullptr;
        const double v = std::strtod(start, &end);
        check(end > start && std::isfinite(v), "invalid number in JSON");
        p_ = static_cast<size_t>(end - s_.c_str());
        return v;
    }

public:
    explicit MiniJsonParser(const std::string& s) : s_(s) {}

    MiniJson parse_value() {
        ws();
        const char c = peek();
        MiniJson out;
        if (c == '{') {
            ++p_;
            MiniJson::Object o;
            ws();
            if (peek() == '}') { ++p_; out.val = std::move(o); return out; }
            while (true) {
                std::string k = parse_str();
                expect(':');
                o[std::move(k)] = parse_value();
                ws();
                const char sep = next();
                if (sep == '}') break;
                check(sep == ',', "expected ',' or '}' in JSON object");
            }
            out.val = std::move(o);
        } else if (c == '[') {
            ++p_;
            MiniJson::Array a;
            ws();
            if (peek() == ']') { ++p_; out.val = std::move(a); return out; }
            while (true) {
                a.push_back(parse_value());
                ws();
                const char sep = next();
                if (sep == ']') break;
                check(sep == ',', "expected ',' or ']' in JSON array");
            }
            out.val = std::move(a);
        } else if (c == '"') {
            out.val = parse_str();
        } else if (c == 't') {
            check(s_.compare(p_, 4, "true") == 0, "invalid literal in JSON");
            p_ += 4;
            out.val = true;
        } else if (c == 'f') {
            check(s_.compare(p_, 5, "false") == 0, "invalid literal in JSON");
            p_ += 5;
            out.val = false;
        } else if (c == 'n') {
            check(s_.compare(p_, 4, "null") == 0, "invalid literal in JSON");
            p_ += 4;
            out.val = nullptr;
        } else {
            out.val = parse_num();
        }
        return out;
    }

    void expect_end() {
        ws();
        check(p_ == s_.size(), "trailing bytes after JSON");
    }
};

inline MiniJson parse_json(const std::string& text) {
    MiniJsonParser parser(text);
    MiniJson v = parser.parse_value();
    parser.expect_end();
    return v;
}

inline BandPlan parse_band_plan_json(const std::string& text) {
    const MiniJson j = parse_json(text);
    BandPlan p;
    p.schema = j.at("schema").as_str();
    check(p.schema == "wsm_band_plan_v1", "unsupported band plan schema: " + p.schema);
    p.total_nz = j.at("total_nz").as_sz();
    p.ny = j.at("ny").as_sz();
    p.nx = j.at("nx").as_sz();
    p.z_begin = j.at("z_begin").as_sz();
    p.overlap_z = j.at("overlap_z").as_sz();
    p.align_z = j.at("align_z").as_sz();
    p.min_band_z = j.at("min_band_z").as_sz();
    p.max_band_z = j.at("max_band_z").as_sz();
    p.vram_util = j.at("vram_util").as_num();
    p.reserve_mb = j.at("reserve_mb").as_sz();
    p.est_pairs_per_band = j.at("est_pairs_per_band").as_sz();
    p.precision = j.at("precision").as_str();
    p.smoother = j.at("smoother").as_str();
    p.coarse_max = j.at("coarse_max").as_int();
    p.huber_wsm = j.at("huber_wsm").as_num();
    p.huber_pairs = j.at("huber_pairs").as_num();
    p.inpaint_passes = j.at("inpaint_passes").as_int();
    p.vram_budget_bytes = j.at("vram_budget_bytes").as_sz();
    p.nz_vram_max = j.at("nz_vram_max").as_sz();
    p.nz_cap = j.at("nz_cap").as_sz();
    p.chosen_band_z = j.at("chosen_band_z").as_sz();
    p.num_bands = j.at("num_bands").as_sz();
    for (const auto& gj : j.at("gpus").as_arr()) {
        GpuInfo g;
        g.id = gj.at("id").as_int();
        g.name = gj.at("name").as_str();
        g.free_bytes = gj.at("free_bytes").as_sz();
        g.total_bytes = gj.at("total_bytes").as_sz();
        g.sm_major = gj.at("sm_major").as_int();
        g.sm_minor = gj.at("sm_minor").as_int();
        p.gpus.push_back(std::move(g));
    }
    for (const auto& wj : j.at("warnings").as_arr()) {
        p.warnings.push_back(wj.as_str());
    }
    for (const auto& bj : j.at("bands").as_arr()) {
        BandSpec b;
        b.band_id = bj.at("band_id").as_sz();
        b.z0 = bj.at("z0").as_sz();
        b.z1 = bj.at("z1").as_sz();
        b.nz = bj.at("nz").as_sz();
        b.overlap_prev = bj.at("overlap_prev").as_sz();
        b.overlap_next = bj.at("overlap_next").as_sz();
        b.est_vram_bytes = bj.at("est_vram_bytes").as_sz();
        b.est_b_per_node = bj.at("est_b_per_node").as_num();
        b.assigned_gpu = bj.at("assigned_gpu").as_int();
        p.bands.push_back(b);
    }
    check(p.bands.size() == p.num_bands && !p.bands.empty(), "band count mismatch in plan JSON");
    return p;
}

inline BandPlan load_band_plan_json(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    check(bool(f), "open band plan failed: " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return parse_band_plan_json(ss.str());
}

inline void write_receipt_json_atomic(
    const std::string& path,
    const BandSpec& b,
    int gpu_id,
    double wall_s,
    const std::string& out_npy,
    const std::string& status) {
    std::ostringstream os;
    os << std::setprecision(6);
    os << "{\n"
       << "  \"schema\": \"wsm_band_receipt_v1\",\n"
       << "  \"band_id\": " << b.band_id << ",\n"
       << "  \"z0\": " << b.z0 << ",\n"
       << "  \"z1\": " << b.z1 << ",\n"
       << "  \"nz\": " << b.nz << ",\n"
       << "  \"gpu\": " << gpu_id << ",\n"
       << "  \"status\": \"" << json_escape(status) << "\",\n"
       << "  \"wall_s\": " << wall_s << ",\n"
       << "  \"out_npy\": \"" << json_escape(out_npy) << "\"\n"
       << "}\n";
    write_text_file_atomic(path, os.str());
}

inline bool receipt_is_done(const std::string& receipt_path, const BandSpec& b, const std::string& winding_path) {
    if (!std::filesystem::exists(receipt_path) || !std::filesystem::exists(winding_path)) return false;
    try {
        std::ifstream f(receipt_path, std::ios::binary);
        if (!f) return false;
        std::ostringstream ss;
        ss << f.rdbuf();
        const MiniJson j = parse_json(ss.str());
        return j.at("schema").as_str() == "wsm_band_receipt_v1" &&
               j.at("status").as_str() == "ok" &&
               j.at("band_id").as_sz() == b.band_id &&
               j.at("z0").as_sz() == b.z0 &&
               j.at("z1").as_sz() == b.z1 &&
               j.at("nz").as_sz() == b.nz &&
               std::filesystem::file_size(winding_path) > 0;
    } catch (...) {
        return false;
    }
}

}  // namespace wsm_ridge
