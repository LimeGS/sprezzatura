#include "wf/arrays.hpp"
#include "wf/mesh.hpp"
#include "wf/reconstruct.hpp"
#include "wf/sheet_extract.hpp"
#include "wf/slim_cpu.hpp"
#include "wf/surface_cuda.h"

#include <dlfcn.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace wf::flow;

namespace {

void check(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("surface_cuda_test: " + msg);
}

struct EnvGuard {
    std::string key;
    bool had_old = false;
    std::string old_val;
    explicit EnvGuard(const char* k, const char* v) : key(k) {
        if (const char* prev = std::getenv(k)) {
            had_old = true;
            old_val = prev;
        }
        if (v) ::setenv(k, v, 1);
        else ::unsetenv(k);
    }
    ~EnvGuard() {
        if (had_old) ::setenv(key.c_str(), old_val.c_str(), 1);
        else ::unsetenv(key.c_str());
    }
};

std::pair<Mesh, std::vector<Vec>> make_jagged_holed_tall_scroll() {
    // 60 mm tall x 18 mm wide curved scroll strip with deep sawtooth left/right cracks
    // (sum_xy_arc > 5 * w_cyl) and an internal hole forcing Tier-2 barrel-rectangle Tutte.
    constexpr int ny = 85;
    constexpr int nx = 29;
    constexpr double r_base = 9000.0;
    constexpr double h_um = 60000.0;
    constexpr double w_um = 18000.0;
    constexpr double dth_total = w_um / r_base;
    Mesh m;
    std::vector<Vec> nrm;
    std::vector<int> vid(static_cast<std::size_t>(ny * nx), -1);
    for (int y = 0; y < ny; ++y) {
        const double v = static_cast<double>(y) / static_cast<double>(ny - 1);
        const double z = v * h_um;
        const int tooth = (y % 2 == 0) ? 0 : 4;
        const int x_lo = tooth;
        const int x_hi = nx - 1 - tooth;
        for (int x = 0; x < nx; ++x) {
            if (x < x_lo || x > x_hi) continue;
            if (y >= 37 && y <= 46 && x >= 11 && x <= 17) continue;  // internal hole
            const double u = static_cast<double>(x) / static_cast<double>(nx - 1);
            const double th = (u - 0.5) * dth_total;
            const double r = r_base + 120.0 * std::sin(2.0 * 3.14159265358979323846 * v);
            vid[static_cast<std::size_t>(y * nx + x)] = static_cast<int>(m.vertices.size());
            m.vertices.push_back({r * std::cos(th), r * std::sin(th), z});
            const double nxv = std::cos(th), nyv = std::sin(th);
            nrm.push_back({nxv, nyv, 0.0});
        }
    }
    for (int y = 0; y + 1 < ny; ++y) {
        for (int x = 0; x + 1 < nx; ++x) {
            const int a = vid[static_cast<std::size_t>(y * nx + x)];
            const int b = vid[static_cast<std::size_t>(y * nx + x + 1)];
            const int c = vid[static_cast<std::size_t>((y + 1) * nx + x + 1)];
            const int d = vid[static_cast<std::size_t>((y + 1) * nx + x)];
            if (a >= 0 && b >= 0 && c >= 0) {
                m.faces.push_back({static_cast<std::size_t>(a), static_cast<std::size_t>(b), static_cast<std::size_t>(c)});
            }
            if (a >= 0 && c >= 0 && d >= 0) {
                m.faces.push_back({static_cast<std::size_t>(a), static_cast<std::size_t>(c), static_cast<std::size_t>(d)});
            }
        }
    }
    // Compact away any isolated tip vertices so the mesh is a clean 2-manifold with 1 internal hole.
    std::vector<int> remap(m.vertices.size(), -1);
    std::vector<Vec> cv;
    std::vector<Vec> cn;
    for (auto& f : m.faces) {
        for (std::size_t& vi : f) {
            if (remap[vi] < 0) {
                remap[vi] = static_cast<int>(cv.size());
                cv.push_back(m.vertices[vi]);
                cn.push_back(nrm[vi]);
            }
            vi = static_cast<std::size_t>(remap[vi]);
        }
    }
    m.vertices = std::move(cv);
    nrm = std::move(cn);
    return {std::move(m), std::move(nrm)};
}

struct SynData {
    Array field, mask, ct;
    Geometry geom;
    double mid_level = 0.0;
};

SynData make_open_cylinder(std::size_t nz, std::size_t ny, std::size_t nx, double sp) {
    SynData s;
    s.geom.origin = {0.0, 0.0, 0.0};
    s.geom.spacing = {sp, sp, sp};
    const std::size_t total = nz * ny * nx;
    s.field = {{nz, ny, nx}, std::vector<double>(total, 0.0), "<f8"};
    s.mask = {{nz, ny, nx}, std::vector<double>(total, 1.0), "<f8"};
    s.ct = {{nz, ny, nx}, std::vector<double>(total, 0.0), "<f8"};
    const double cy = 0.5 * static_cast<double>(ny - 1);
    const double cx = 0.5 * static_cast<double>(nx - 1);
    const double r_mid = 0.30 * static_cast<double>(std::min(ny, nx));
    const double pitch_cells = 3.5;
    s.mid_level = r_mid / pitch_cells;
    for (std::size_t z = 0; z < nz; ++z) {
        for (std::size_t y = 0; y < ny; ++y) {
            const double dy = static_cast<double>(y) - cy;
            for (std::size_t x = 0; x < nx; ++x) {
                const double dx = static_cast<double>(x) - cx;
                const double r = std::hypot(dx, dy);
                const std::size_t idx = (z * ny + y) * nx + x;
                s.field.data[idx] = r / pitch_cells;
                const double dr = (r - (r_mid + 0.15 * pitch_cells)) * sp;
                s.ct.data[idx] = 100.0 + 120.0 * std::exp(-0.5 * (dr * dr) / (14.0 * 14.0));
                if (dx < 0.0 && std::abs(dy) < 2.0) s.mask.data[idx] = 0.0;
            }
        }
    }
    return s;
}

std::pair<Mesh, std::vector<Vec>> make_curved_dome(int g) {
    Mesh dome;
    std::vector<Vec> dome_n;
    const auto ug = static_cast<std::size_t>(g);
    dome.vertices.reserve(ug * ug);
    dome_n.reserve(ug * ug);
    for (int y = 0; y < g; ++y) {
        const double v = (static_cast<double>(y) / static_cast<double>(g - 1) - 0.5) * 2.0;
        for (int x = 0; x < g; ++x) {
            const double u = (static_cast<double>(x) / static_cast<double>(g - 1) - 0.5) * 2.0;
            const double z = 0.65 * std::exp(-1.5 * (u * u + v * v));
            dome.vertices.push_back({u * 1000.0, v * 1000.0, z * 1000.0});
            const double dzdx = -3.0 * u * z;
            const double dzdy = -3.0 * v * z;
            const double len = std::hypot(dzdx, dzdy, 1.0);
            dome_n.push_back({-dzdx / len, -dzdy / len, 1.0 / len});
        }
    }
    for (int y = 0; y + 1 < g; ++y) {
        for (int x = 0; x + 1 < g; ++x) {
            const std::size_t a = static_cast<std::size_t>(y) * ug + static_cast<std::size_t>(x);
            const std::size_t b = a + 1;
            const std::size_t c = a + ug;
            const std::size_t d = c + 1;
            dome.faces.push_back({a, b, d});
            dome.faces.push_back({a, d, c});
        }
    }
    return {std::move(dome), std::move(dome_n)};
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: workflow_surface_cuda_test <libwf_surface_cuda.so>\n";
        return 2;
    }
    const Path plugin_path(argv[1]);

    void* handle = ::dlopen(plugin_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    check(handle != nullptr, std::string("dlopen failed: ") + (::dlerror() ? ::dlerror() : ""));
    auto info_fn = reinterpret_cast<int (*)(int, wf_surface_cuda_info_v1*, char*, size_t)>(
        ::dlsym(handle, "wf_surface_cuda_info"));
    auto ov_fn = reinterpret_cast<int (*)(const wf_cuda_overlap_in_v1*, wf_cuda_overlap_out_v1*, char*, size_t)>(
        ::dlsym(handle, "wf_cuda_overlap_check_v1"));
    check(info_fn != nullptr && ov_fn != nullptr, "missing required ABI symbols");

    wf_surface_cuda_info_v1 info{};
    info.struct_size = sizeof(info);
    char err[512]{};
    if (info_fn(-1, &info, err, sizeof(err)) != 0) {
        ::dlclose(handle);
        std::cout << "skipping GPU surface tests (no active CUDA device): " << err << "\n";
        return 0;
    }

    // 1. Surface Nets parity
    const auto syn = make_open_cylinder(20, 40, 40, 17.28);
    SurfaceNetsOptions sn_cpu;
    sn_cpu.require_mask = true;
    const auto cpu_sn = extract_surface_nets(syn.field, syn.mask, syn.geom, syn.mid_level, sn_cpu);
    SurfaceNetsOptions sn_gpu = sn_cpu;
    sn_gpu.cuda_surface = plugin_path;
    const auto gpu_sn = extract_surface_nets(syn.field, syn.mask, syn.geom, syn.mid_level, sn_gpu);
    check(cpu_sn.mesh.vertices.size() == gpu_sn.mesh.vertices.size(), "Surface Nets vertex count mismatch");
    check(cpu_sn.mesh.faces.size() == gpu_sn.mesh.faces.size(), "Surface Nets face count mismatch");

    // 2. CT Ray-Marching Sheet Lock parity
    SheetEvidence ev;
    ev.ct = &syn.ct;
    ev.ct_geometry = syn.geom;
    SheetLockOptions sl_cpu;
    sl_cpu.enabled = true;
    sl_cpu.pixel_lock = false;
    Mesh m_sl_cpu = cpu_sn.mesh;
    auto n_sl_cpu = cpu_sn.normals;
    const auto rep_sl_cpu = lock_mesh_to_sheet(m_sl_cpu, n_sl_cpu, syn.field, syn.geom, 1.0, ev, sl_cpu);

    SheetLockOptions sl_gpu = sl_cpu;
    sl_gpu.cuda_surface = plugin_path;
    Mesh m_sl_gpu = cpu_sn.mesh;
    auto n_sl_gpu = cpu_sn.normals;
    const auto rep_sl_gpu = lock_mesh_to_sheet(m_sl_gpu, n_sl_gpu, syn.field, syn.geom, 1.0, ev, sl_gpu);
    check(rep_sl_cpu.vertices_ct_locked == rep_sl_gpu.vertices_ct_locked, "Sheet Lock ct_locked mismatch");
    double max_sl_diff = 0.0;
    for (std::size_t i = 0; i < m_sl_cpu.vertices.size(); ++i) {
        max_sl_diff = std::max(max_sl_diff, std::hypot(m_sl_cpu.vertices[i][0] - m_sl_gpu.vertices[i][0],
                                                       m_sl_cpu.vertices[i][1] - m_sl_gpu.vertices[i][1],
                                                       m_sl_cpu.vertices[i][2] - m_sl_gpu.vertices[i][2]));
    }
    check(max_sl_diff < 1e-4, "Sheet Lock XYZ parity diff too large");
    check(rep_sl_gpu.max_abs_delta_sheets <= sl_gpu.max_shift_sheets + 1e-9, "Sheet Lock bound violated");

    // 3. LSCM + GPU LBVH OverlapCheck parity (FP64 and Mixed FP32/FP64)
    Mesh m_lscm_cpu = cpu_sn.mesh;
    seed_lscm(m_lscm_cpu);
    for (const std::string prec : {"fp64", "mixed"}) {
        Mesh m_lscm_gpu = cpu_sn.mesh;
        seed_lscm_cuda(m_lscm_gpu, plugin_path, prec);
        double max_uv_diff = 0.0;
        for (std::size_t i = 0; i < m_lscm_cpu.uv.size(); ++i) {
            max_uv_diff = std::max(max_uv_diff, std::hypot(m_lscm_cpu.uv[i][0] - m_lscm_gpu.uv[i][0],
                                                           m_lscm_cpu.uv[i][1] - m_lscm_gpu.uv[i][1]));
        }
        check(max_uv_diff < 1e-5, "GPU LSCM UV diff too large for " + prec);
    }

    // 4. LBVH OverlapCheck negative test (overlapping triangles must be caught!)
    {
        std::vector<std::int32_t> bad_faces = {0, 1, 2, 3, 4, 5};
        std::vector<double> bad_uv = {0.0, 0.0, 2.0, 0.0, 1.0, 2.0, 0.5, 0.5, 2.5, 0.5, 1.5, 2.5};
        wf_cuda_overlap_in_v1 oin{};
        oin.struct_size = sizeof(oin);
        oin.device = -1;
        oin.nv = 6;
        oin.nf = 2;
        oin.faces = bad_faces.data();
        oin.uv = bad_uv.data();
        oin.pair_budget = 10000;
        wf_cuda_overlap_out_v1 oout{};
        oout.struct_size = sizeof(oout);
        check(ov_fn(&oin, &oout, err, sizeof(err)) == 0, std::string("LBVH overlap error: ") + err);
        check(oout.has_overlap == 1, "LBVH missed overlapping triangle pair");
    }

    // 5. Multi-iteration curved dome Fibre-SLIM & SLIM v2 parity (FP64 and Mixed FP32/FP64)
    const auto [dome, dome_n] = make_curved_dome(48);
    FibreAlignOptions fa_cpu;
    fa_cpu.iterations = 30;
    fa_cpu.rtol = 1e-6;
    Mesh m_fa_cpu = dome;
    const auto rep_fa_cpu = flatten_fibre_aligned(m_fa_cpu, dome_n, fa_cpu);

    Mesh m_seed = dome;
    seed_lscm(m_seed);
    Mesh m_slm_cpu = m_seed;
    const auto rep_slm_cpu = refine_slim(m_slm_cpu, 30, 1e-6);

    for (const std::string prec : {"fp64", "mixed"}) {
        FibreAlignOptions fa_gpu = fa_cpu;
        fa_gpu.cuda_surface = plugin_path;
        fa_gpu.precision = prec;
        Mesh m_fa_gpu = dome;
        const auto rep_fa_gpu = flatten_fibre_aligned(m_fa_gpu, dome_n, fa_gpu);
        const double rel_fa = std::abs(rep_fa_cpu.final_energy - rep_fa_gpu.final_energy) /
                              std::max(1.0, rep_fa_cpu.final_energy);
        check(rep_fa_gpu.flipped_faces == 0 && rel_fa < 1e-5,
              "GPU Fibre-SLIM curved dome parity failed for " + prec);

        Mesh m_slm_gpu = m_seed;
        const auto rep_slm_gpu = refine_surface_cuda(m_slm_gpu, 30, 1e-6, plugin_path, prec);
        const double rel_slm = std::abs(rep_slm_cpu.final_energy - rep_slm_gpu.final_energy) /
                               std::max(1.0, rep_slm_cpu.final_energy);
        check(rep_slm_gpu.metric_pass == rep_slm_cpu.metric_pass && rel_slm < 1e-5,
              "GPU SLIM v2 curved dome parity failed for " + prec);
    }

    // 5b. GPU Fibre-SLIM with an internal hole (exercises hole-capped Tutte + virtual hole-cap scaffold on GPU!)
    {
        auto [holed, holed_n] = make_curved_dome(32);
        decltype(holed.faces) kept;
        kept.reserve(holed.faces.size());
        for (const auto& f : holed.faces) {
            bool in_hole = false;
            for (std::size_t vi : f) {
                const int x = static_cast<int>(vi % 32);
                const int y = static_cast<int>(vi / 32);
                if (x >= 13 && x <= 18 && y >= 13 && y <= 18) { in_hole = true; break; }
            }
            if (!in_hole) kept.push_back(f);
        }
        holed.faces = std::move(kept);
        FibreAlignOptions fa_h;
        fa_h.iterations = 25;
        fa_h.rtol = 1e-5;
        fa_h.cuda_surface = plugin_path;
        fa_h.precision = "fp64";
        const auto rep_h = flatten_fibre_aligned(holed, holed_n, fa_h);
        check(rep_h.components == 1 && rep_h.flipped_faces == 0 &&
              std::isfinite(rep_h.final_energy) && rep_h.final_energy <= rep_h.initial_energy + 1e-9,
              "GPU Fibre-SLIM hole-cap scaffold test failed");
    }

    // 6. GPU Smooth Rasterize parity
    const auto g_cpu = rasterize_smooth_grid(m_fa_cpu, dome_n, 25.0);
    const auto g_gpu = rasterize_smooth_grid(m_fa_cpu, dome_n, 25.0, 67'108'864, &plugin_path);
    check(g_cpu.mask.shape == g_gpu.mask.shape, "GPU raster shape mismatch");
    for (std::size_t i = 0; i < g_cpu.mask.data.size(); ++i) {
        const bool mc = g_cpu.mask.data[i] > 0.0;
        const bool mg = g_gpu.mask.data[i] > 0.0;
        check(mc == mg, "GPU raster mask mismatch");
        if (mc) {
            const double d_xyz = std::hypot(g_cpu.xyz.data[3 * i] - g_gpu.xyz.data[3 * i],
                                            g_cpu.xyz.data[3 * i + 1] - g_gpu.xyz.data[3 * i + 1],
                                            g_cpu.xyz.data[3 * i + 2] - g_gpu.xyz.data[3 * i + 2]);
            const double d_nrm = std::hypot(g_cpu.normals.data[3 * i] - g_gpu.normals.data[3 * i],
                                            g_cpu.normals.data[3 * i + 1] - g_gpu.normals.data[3 * i + 1],
                                            g_cpu.normals.data[3 * i + 2] - g_gpu.normals.data[3 * i + 2]);
            check(d_xyz < 1e-8 && d_nrm < 1e-8, "GPU raster interpolation mismatch");
        }
    }

    // 6a. Multi-strip GPU rasterize parity (force >= 5 row strips via VRAM budget env var).
    {
        const std::size_t h_r = g_gpu.mask.shape[0];
        const std::size_t w_r = g_gpu.mask.shape[1];
        check(h_r >= 6, "multi-strip GPU raster fixture too short to exercise >= 5 strips");
        const std::size_t strip_rows_cap = std::max<std::size_t>(1, h_r / 6);
        const std::size_t cap_bytes = w_r * 60ULL * strip_rows_cap;
        const std::string cap_str = std::to_string(cap_bytes);
        EnvGuard eg("WF_CUDA_RAST_MAX_VRAM_BYTES", cap_str.c_str());
        const auto g_striped = rasterize_smooth_grid(m_fa_cpu, dome_n, 25.0, 67'108'864, &plugin_path);
        check(g_striped.mask.shape == g_gpu.mask.shape, "multi-strip GPU raster shape mismatch");
        for (std::size_t i = 0; i < g_gpu.mask.data.size(); ++i) {
            check(g_striped.mask.data[i] == g_gpu.mask.data[i], "multi-strip GPU raster mask mismatch");
            if (g_gpu.mask.data[i] > 0.0) {
                for (std::size_t d = 0; d < 3; ++d) {
                    check(g_striped.xyz.data[3 * i + d] == g_gpu.xyz.data[3 * i + d],
                          "multi-strip GPU raster xyz not bit-exact");
                    check(g_striped.normals.data[3 * i + d] == g_gpu.normals.data[3 * i + d],
                          "multi-strip GPU raster normal not bit-exact");
                }
            }
        }
    }

    // 6b. Automatic CPU OOM fallback (WF_CUDA_RAST_MAX_VRAM_BYTES=0).
    {
        EnvGuard eg("WF_CUDA_RAST_MAX_VRAM_BYTES", "0");
        const auto g_fb = rasterize_smooth_grid(m_fa_cpu, dome_n, 25.0, 67'108'864, &plugin_path);
        check(g_fb.mask.shape == g_cpu.mask.shape, "CPU OOM fallback raster shape mismatch");
        for (std::size_t i = 0; i < g_cpu.mask.data.size(); ++i) {
            check(g_fb.mask.data[i] == g_cpu.mask.data[i], "CPU OOM fallback mask mismatch");
            if (g_cpu.mask.data[i] > 0.0) {
                for (std::size_t d = 0; d < 3; ++d) {
                    check(g_fb.xyz.data[3 * i + d] == g_cpu.xyz.data[3 * i + d],
                          "CPU OOM fallback xyz not bit-exact vs CPU");
                    check(g_fb.normals.data[3 * i + d] == g_cpu.normals.data[3 * i + d],
                          "CPU OOM fallback normal not bit-exact vs CPU");
                }
            }
        }
    }

    // 6c. GPU PCG jagged-border holed tall scroll strip (turn_-0082 torture test).
    {
        EnvGuard eg("WF_GPU_SLIM_PCG", "1");
        auto [jm, jn] = make_jagged_holed_tall_scroll();
        FibreAlignOptions jfa;
        jfa.iterations = 150;
        jfa.rtol = 1e-5;
        jfa.align_weight = 0.0;
        jfa.umbilicus = {{0.0, 0.0, -1000.0}, {0.0, 0.0, 61000.0}};
        jfa.cuda_surface = plugin_path;
        jfa.precision = "fp64";
        const auto jrep = flatten_fibre_aligned(jm, jn, jfa);
        check(jrep.components == 1 && jrep.flipped_faces == 0 && jrep.stretch_median < 0.20,
              "GPU PCG jagged tall holed scroll failed: comps=" + std::to_string(jrep.components) +
                  " flips=" + std::to_string(jrep.flipped_faces) +
                  " med=" + std::to_string(jrep.stretch_median));
    }

    // 7. End-to-end production extract-sheet GPU test (on-disk NPY field + CT + target_level + surface_cuda)
    {
        namespace fs = std::filesystem;
        const Path tmp = fs::temp_directory_path() / "wf_surface_cuda_e2e_test";
        std::error_code ec;
        fs::remove_all(tmp, ec);
        fs::create_directories(tmp);
        struct TmpCleanup {
            Path p;
            ~TmpCleanup() { std::error_code e; fs::remove_all(p, e); }
        } guard{tmp};

        const Path field_npy = tmp / "field.npy";
        const Path mask_npy = tmp / "mask.npy";
        const Path ct_npy = tmp / "ct.npy";
        save_array(field_npy, syn.field);
        save_array(mask_npy, syn.mask);
        save_array(ct_npy, syn.ct);

        // Also test lock_mesh_to_sheet directly with on-disk ct_path + target_level!
        SheetEvidence disk_ev;
        disk_ev.ct_path = ct_npy;
        disk_ev.ct_geometry = syn.geom;
        Mesh m_disk_cpu = cpu_sn.mesh, m_disk_gpu = cpu_sn.mesh;
        auto n_disk_cpu = cpu_sn.normals, n_disk_gpu = cpu_sn.normals;
        const auto rep_dc = lock_mesh_to_sheet(m_disk_cpu, n_disk_cpu, syn.field, syn.geom, 1.0,
                                               disk_ev, sl_cpu, std::nullopt, syn.mid_level);
        const auto rep_dg = lock_mesh_to_sheet(m_disk_gpu, n_disk_gpu, syn.field, syn.geom, 1.0,
                                               disk_ev, sl_gpu, std::nullopt, syn.mid_level);
        check(rep_dc.vertices_ct_locked == rep_dg.vertices_ct_locked, "Disk CT + target_level ct_locked mismatch");
        double max_disk_diff = 0.0;
        for (std::size_t i = 0; i < m_disk_cpu.vertices.size(); ++i) {
            max_disk_diff = std::max(max_disk_diff, std::hypot(
                m_disk_cpu.vertices[i][0] - m_disk_gpu.vertices[i][0],
                m_disk_cpu.vertices[i][1] - m_disk_gpu.vertices[i][1],
                m_disk_cpu.vertices[i][2] - m_disk_gpu.vertices[i][2]));
        }
        check(max_disk_diff < 1e-4, "Disk CT + target_level GPU sheet_lock parity diff too large");

        // Full extract-sheet config with surface_cuda pinned in JSON!
        const Path cfg_path = tmp / "extract_sheet.json";
        {
            std::ofstream out(cfg_path, std::ios::binary | std::ios::trunc);
            out << "{\n"
                << "  \"schema\": \"sprezzatura-sheet-extract-v1\",\n"
                << "  \"frame\": \"local/ct\",\n"
                << "  \"calibration\": \"test\",\n"
                << "  \"field\": \"field.npy\",\n"
                << "  \"mask\": \"mask.npy\",\n"
                << "  \"ct\": \"ct.npy\",\n"
                << "  \"grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [17.28, 17.28, 17.28]},\n"
                << "  \"sheet_step\": 1.0,\n"
                << "  \"level\": " << syn.mid_level << ",\n"
                << "  \"require_mask\": true,\n"
                << "  \"pitch_um\": 17.28,\n"
                << "  \"surface_cuda\": \"" << fs::canonical(plugin_path).string() << "\",\n"
                << "  \"surface_precision\": \"mixed\",\n"
                << "  \"sheet_lock\": {\"enabled\": true, \"pixel_lock\": false}\n"
                << "}\n";
        }
        const Path es_out = tmp / "extract_out";
        const std::string es_receipt = extract_sheet(cfg_path, es_out);
        check(es_receipt.find("\"flipped_faces\":0") != std::string::npos,
              "extract-sheet GPU run failed or produced flipped faces");
        check(fs::exists(es_out / "tifxyz" / "x.tif"), "extract-sheet GPU run missing TIFXYZ output");
    }

    ::dlclose(handle);
    return 0;
}
