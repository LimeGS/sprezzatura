#include "wf/arrays.hpp"
#include "wf/json.hpp"
#include "wf/render.hpp"
#include "wf/sheet_extract.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numbers>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace fs = std::filesystem;
using namespace wf::flow;

constexpr double kPi = std::numbers::pi;
constexpr double kTau = 2.0 * std::numbers::pi;

void check(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("sheet_extract test failed: " + msg);
}

struct TempDir {
    Path path;
    explicit TempDir(const char* name) {
        path = fs::temp_directory_path() / (std::string("wf_sheet_extract_") + name + "_" +
                                            std::to_string(reinterpret_cast<std::uintptr_t>(this)));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

double percentile(std::vector<double> vals, double q) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const double pos = std::clamp(q, 0.0, 1.0) * static_cast<double>(vals.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(pos));
    const std::size_t hi = std::min(lo + 1, vals.size() - 1);
    const double t = pos - static_cast<double>(lo);
    return vals[lo] * (1.0 - t) + vals[hi] * t;
}

double sample_trilinear(const Array& arr, const Geometry& g, const Vec& p) {
    const std::size_t nz = arr.shape[0], ny = arr.shape[1], nx = arr.shape[2];
    const double fx = std::clamp((p[0] - g.origin[0]) / g.spacing[0], 0.0, static_cast<double>(nx - 1));
    const double fy = std::clamp((p[1] - g.origin[1]) / g.spacing[1], 0.0, static_cast<double>(ny - 1));
    const double fz = std::clamp((p[2] - g.origin[2]) / g.spacing[2], 0.0, static_cast<double>(nz - 1));
    const std::size_t ix = std::min(static_cast<std::size_t>(std::floor(fx)), nx - 2);
    const std::size_t iy = std::min(static_cast<std::size_t>(std::floor(fy)), ny - 2);
    const std::size_t iz = std::min(static_cast<std::size_t>(std::floor(fz)), nz - 2);
    const double u = fx - static_cast<double>(ix);
    const double v = fy - static_cast<double>(iy);
    const double w = fz - static_cast<double>(iz);
    const auto at = [&](std::size_t z, std::size_t y, std::size_t x) {
        return arr.data[(z * ny + y) * nx + x];
    };
    const double c00 = at(iz, iy, ix) * (1 - u) + at(iz, iy, ix + 1) * u;
    const double c10 = at(iz, iy + 1, ix) * (1 - u) + at(iz, iy + 1, ix + 1) * u;
    const double c01 = at(iz + 1, iy, ix) * (1 - u) + at(iz + 1, iy, ix + 1) * u;
    const double c11 = at(iz + 1, iy + 1, ix) * (1 - u) + at(iz + 1, iy + 1, ix + 1) * u;
    return (c00 * (1 - v) + c10 * v) * (1 - w) + (c01 * (1 - v) + c11 * v) * w;
}

void verify_manifold(const Mesh& mesh, std::size_t& out_components, std::size_t& out_nonmanifold_edges,
                     std::size_t& out_nonmanifold_fans) {
    const std::size_t nv = mesh.vertices.size();
    const std::size_t nf = mesh.faces.size();
    std::map<std::pair<std::size_t, std::size_t>, std::vector<std::size_t>> edge_faces;
    std::vector<std::vector<std::size_t>> v_faces(nv);
    for (std::size_t fi = 0; fi < nf; ++fi) {
        const auto& f = mesh.faces[fi];
        for (int k = 0; k < 3; ++k) {
            const std::size_t a = f[k], b = f[(k + 1) % 3];
            edge_faces[{std::min(a, b), std::max(a, b)}].push_back(fi);
            v_faces[a].push_back(fi);
        }
    }
    out_nonmanifold_edges = 0;
    for (const auto& [e, fs] : edge_faces) {
        if (fs.size() > 2) ++out_nonmanifold_edges;
    }

    // Connected components of faces via shared edges.
    std::vector<std::uint8_t> seen(nf, 0);
    std::vector<std::size_t> q;
    out_components = 0;
    for (std::size_t start = 0; start < nf; ++start) {
        if (seen[start]) continue;
        ++out_components;
        q.clear();
        seen[start] = 1;
        q.push_back(start);
        for (std::size_t qi = 0; qi < q.size(); ++qi) {
            const auto& f = mesh.faces[q[qi]];
            for (int k = 0; k < 3; ++k) {
                const std::size_t a = f[k], b = f[(k + 1) % 3];
                for (std::size_t nfi : edge_faces[{std::min(a, b), std::max(a, b)}]) {
                    if (!seen[nfi]) {
                        seen[nfi] = 1;
                        q.push_back(nfi);
                    }
                }
            }
        }
    }

    // Vertex fan check.
    out_nonmanifold_fans = 0;
    for (std::size_t v = 0; v < nv; ++v) {
        const auto& inc = v_faces[v];
        if (inc.size() <= 1) continue;
        std::set<std::size_t> inc_set(inc.begin(), inc.end());
        std::set<std::size_t> visited;
        std::vector<std::size_t> stack{inc.front()};
        visited.insert(inc.front());
        while (!stack.empty()) {
            const std::size_t fi = stack.back();
            stack.pop_back();
            const auto& f = mesh.faces[fi];
            for (int k = 0; k < 3; ++k) {
                const std::size_t u = f[k];
                if (u == v) continue;
                for (std::size_t nfi : edge_faces[{std::min(u, v), std::max(u, v)}]) {
                    if (inc_set.contains(nfi) && visited.insert(nfi).second) {
                        stack.push_back(nfi);
                    }
                }
            }
        }
        if (visited.size() != inc_set.size()) ++out_nonmanifold_fans;
    }
}

Vec axis_at(const std::vector<Vec>& axis, double z) {
    const double t = (z - axis[0][2]) / (axis[1][2] - axis[0][2]);
    return {axis[0][0] + t * (axis[1][0] - axis[0][0]),
            axis[0][1] + t * (axis[1][1] - axis[0][1]),
            z};
}

void write_spzfibr1_file(const Path& path, const std::vector<FibrePolyline>& lines,
                         const Geometry& ct_geo) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write("SPZFIBR1", 8);
    for (const auto& l : lines) {
        const std::uint8_t fam = l.family;
        const std::uint32_t n = static_cast<std::uint32_t>(l.points_um.size());
        out.write(reinterpret_cast<const char*>(&fam), 1);
        out.write(reinterpret_cast<const char*>(&n), 4);
        for (const auto& p : l.points_um) {
            float v[3]{
                static_cast<float>((p[0] - ct_geo.origin[0]) / ct_geo.spacing[0]),
                static_cast<float>((p[1] - ct_geo.origin[1]) / ct_geo.spacing[1]),
                static_cast<float>((p[2] - ct_geo.origin[2]) / ct_geo.spacing[2]),
            };
            out.write(reinterpret_cast<const char*>(v), 12);
        }
    }
    check(bool(out), "failed writing SPZFIBR1 fixture");
}

void test_control1_surface_nets() {
    const std::size_t nz = 24, ny = 24, nx = 24;
    const Geometry g{{10.0, -5.0, 3.0}, {2.0, 2.0, 2.0}};

    // 1a) Oblique plane with 50% masked-out nodes.
    Array plane{{nz, ny, nx}, std::vector<double>(nz * ny * nx)};
    Array mask_cb{{nz, ny, nx}, std::vector<double>(nz * ny * nx)};
    Array mask_half{{nz, ny, nx}, std::vector<double>(nz * ny * nx)};
    const Vec n_exact_raw{0.6, 0.5, 0.62};
    const double n_len = std::hypot(n_exact_raw[0], n_exact_raw[1], n_exact_raw[2]);
    const Vec n_exact{n_exact_raw[0] / n_len, n_exact_raw[1] / n_len, n_exact_raw[2] / n_len};
    for (std::size_t iz = 0; iz < nz; ++iz) {
        for (std::size_t iy = 0; iy < ny; ++iy) {
            for (std::size_t ix = 0; ix < nx; ++ix) {
                const double x = g.origin[0] + static_cast<double>(ix) * g.spacing[0];
                const double y = g.origin[1] + static_cast<double>(iy) * g.spacing[1];
                const double z = g.origin[2] + static_cast<double>(iz) * g.spacing[2];
                const std::size_t idx = (iz * ny + iy) * nx + ix;
                plane.data[idx] = 0.6 * x + 0.5 * y + 0.62 * z - 45.0;
                mask_cb.data[idx] = ((ix + iy + iz) % 2 == 0) ? 1.0 : 0.0;
                mask_half.data[idx] = (ix < nx / 2) ? 1.0 : 0.0;
            }
        }
    }
    SurfaceNetsOptions opt;
    opt.require_mask = false;
    const auto full_ref = extract_surface_nets(plane, {}, g, 0.0, opt);
    const auto bridged = extract_surface_nets(plane, mask_cb, g, 0.0, opt);
    check(bridged.mesh.faces.size() == full_ref.mesh.faces.size(),
          "require_mask=false must bridge 50% masked-out checkerboard with 0 holes");

    SurfaceNetsOptions opt_masked;
    opt_masked.require_mask = true;
    const auto half = extract_surface_nets(plane, mask_half, g, 0.0, opt_masked);
    check(half.mesh.faces.size() < full_ref.mesh.faces.size(),
          "require_mask=true must respect mask");

    std::size_t comps = 0, nm_edges = 0, nm_fans = 0;
    verify_manifold(bridged.mesh, comps, nm_edges, nm_fans);
    check(comps == 1 && nm_edges == 0 && nm_fans == 0, "plane manifoldness failed");
    double max_res = 0.0, max_ang_deg = 0.0;
    for (std::size_t i = 0; i < bridged.mesh.vertices.size(); ++i) {
        max_res = std::max(max_res, std::abs(sample_trilinear(plane, g, bridged.mesh.vertices[i])));
        const double d = std::clamp(bridged.normals[i][0] * n_exact[0] +
                                    bridged.normals[i][1] * n_exact[1] +
                                    bridged.normals[i][2] * n_exact[2], -1.0, 1.0);
        max_ang_deg = std::max(max_ang_deg, std::acos(d) * (180.0 / kPi));
    }
    check(max_res < 1e-10, "plane Newton residual too large: " + std::to_string(max_res));
    check(max_ang_deg < 0.5, "plane normal angle error too large: " + std::to_string(max_ang_deg));

    // 1b) Cylinder + saddle.
    Array cyl{{nz, ny, nx}, std::vector<double>(nz * ny * nx)};
    Array saddle{{nz, ny, nx}, std::vector<double>(nz * ny * nx)};
    const double cx = g.origin[0] + 11.5 * g.spacing[0];
    const double cy = g.origin[1] + 11.5 * g.spacing[1];
    const double cz = g.origin[2] + 11.5 * g.spacing[2];
    for (std::size_t iz = 0; iz < nz; ++iz) {
        for (std::size_t iy = 0; iy < ny; ++iy) {
            for (std::size_t ix = 0; ix < nx; ++ix) {
                const double x = g.origin[0] + static_cast<double>(ix) * g.spacing[0] - cx;
                const double y = g.origin[1] + static_cast<double>(iy) * g.spacing[1] - cy;
                const double z = g.origin[2] + static_cast<double>(iz) * g.spacing[2] - cz;
                const std::size_t idx = (iz * ny + iy) * nx + ix;
                cyl.data[idx] = std::hypot(x, y) - 12.0;
                saddle.data[idx] = x * x - y * y + 8.0 * z;
            }
        }
    }
    const auto mcyl = extract_surface_nets(cyl, {}, g, 0.0, opt);
    verify_manifold(mcyl.mesh, comps, nm_edges, nm_fans);
    check(comps == 1 && nm_edges == 0 && nm_fans == 0, "cylinder manifoldness failed");
    double cyl_res = 0.0;
    for (const auto& v : mcyl.mesh.vertices) cyl_res = std::max(cyl_res, std::abs(sample_trilinear(cyl, g, v)));
    check(cyl_res < 1e-10, "cylinder Newton residual too large: " + std::to_string(cyl_res));

    const auto msad = extract_surface_nets(saddle, {}, g, 0.0, opt);
    verify_manifold(msad.mesh, comps, nm_edges, nm_fans);
    check(nm_edges == 0 && nm_fans == 0, "saddle manifoldness failed");
    double sad_res = 0.0;
    for (const auto& v : msad.mesh.vertices) sad_res = std::max(sad_res, std::abs(sample_trilinear(saddle, g, v)));
    check(sad_res < 1e-10, "saddle Newton residual too large: " + std::to_string(sad_res));
    std::cout << "control1 PASS: plane_res=" << max_res << " plane_ang=" << max_ang_deg
              << " cyl_res=" << cyl_res << " sad_res=" << sad_res << '\n';
}

void test_control2_multiturn_spiral() {
    const std::size_t nz = 18, ny = 48, nx = 48;
    const Geometry g{{0.0, 0.0, 0.0}, {4.0, 4.0, 4.0}};
    const std::vector<Vec> axis{{90.0, 92.0, -4.0}, {98.0, 96.0, 80.0}};
    const int h = 1;
    const double phase = 0.25;
    Array field{{nz, ny, nx}, std::vector<double>(nz * ny * nx)};
    for (std::size_t iz = 0; iz < nz; ++iz) {
        for (std::size_t iy = 0; iy < ny; ++iy) {
            for (std::size_t ix = 0; ix < nx; ++ix) {
                const double x = static_cast<double>(ix) * g.spacing[0];
                const double y = static_cast<double>(iy) * g.spacing[1];
                const double z = static_cast<double>(iz) * g.spacing[2];
                const Vec c = axis_at(axis, z);
                const double r = std::hypot(x - c[0], y - c[1]);
                double th = std::atan2(y - c[1], x - c[0]);
                if (th < 0.0) th += kTau;
                field.data[(iz * ny + iy) * nx + ix] =
                    (r - 16.0) / 14.0 + static_cast<double>(h) * (th / kTau);
            }
        }
    }
    SurfaceNetsOptions opt;
    opt.turn = TurnOptions{axis, h, phase, "mid", std::nullopt};
    opt.multi_turn = true;
    opt.turn_end = 3.0;
    opt.core_radius_cells = 1.5;
    const auto surf = extract_surface_nets(field, {}, g, 1.0, opt);
    std::size_t comps = 0, nm_edges = 0, nm_fans = 0;
    verify_manifold(surf.mesh, comps, nm_edges, nm_fans);
    check(comps == 1, "3-turn spiral must be 1 connected component, got " + std::to_string(comps));
    check(nm_edges == 0 && nm_fans == 0, "3-turn spiral must have 0 non-manifold edges/fans");

    // Check zero boundary edges near the +X seam in the interior Z/turn band.
    std::map<std::pair<std::size_t, std::size_t>, std::size_t> edge_cnt;
    for (const auto& f : surf.mesh.faces) {
        for (int k = 0; k < 3; ++k) {
            const std::size_t a = f[k], b = f[(k + 1) % 3];
            ++edge_cnt[{std::min(a, b), std::max(a, b)}];
        }
    }
    std::size_t seam_holes = 0;
    for (const auto& [e, cnt] : edge_cnt) {
        if (cnt != 1) continue;
        const Vec& a = surf.mesh.vertices[e.first];
        const Vec& b = surf.mesh.vertices[e.second];
        const Vec mid{0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])};
        if (mid[2] < 12.0 || mid[2] > 56.0) continue;
        const Vec c = axis_at(axis, mid[2]);
        const double r = std::hypot(mid[0] - c[0], mid[1] - c[1]);
        // Only interior turns near +X (exclude open outer/inner turn boundaries k=1 at th~0, k=3 at th~2pi).
        if (r > 38.0 && r < 58.0 && mid[0] > c[0] && std::abs(mid[1] - c[1]) < 6.0) ++seam_holes;
    }
    check(seam_holes == 0, "3-turn spiral has seam holes across +X: " + std::to_string(seam_holes));

    // Check outward radial orientation (0 inverted triangles).
    std::size_t inverted = 0;
    for (const auto& f : surf.mesh.faces) {
        const Vec& p0 = surf.mesh.vertices[f[0]];
        const Vec& p1 = surf.mesh.vertices[f[1]];
        const Vec& p2 = surf.mesh.vertices[f[2]];
        const Vec e1{p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
        const Vec e2{p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
        const Vec fn{e1[1] * e2[2] - e1[2] * e2[1],
                     e1[2] * e2[0] - e1[0] * e2[2],
                     e1[0] * e2[1] - e1[1] * e2[0]};
        const Vec mid{(p0[0] + p1[0] + p2[0]) / 3.0,
                      (p0[1] + p1[1] + p2[1]) / 3.0,
                      (p0[2] + p1[2] + p2[2]) / 3.0};
        const Vec c = axis_at(axis, mid[2]);
        if (fn[0] * (mid[0] - c[0]) + fn[1] * (mid[1] - c[1]) <= 0.0) ++inverted;
    }
    check(inverted == 0, "3-turn spiral has inverted triangles: " + std::to_string(inverted));
    std::cout << "control2 PASS: verts=" << surf.mesh.vertices.size()
              << " faces=" << surf.mesh.faces.size() << " comps=" << comps << '\n';
}

void test_control3_sheet_lock(const Path& dir) {
    const double sp = 9.6;
    const std::size_t nz = 52, ny = 36, nx = 36;
    const Geometry g{{0.0, 0.0, 0.0}, {sp, sp, sp}};
    const double pitch = 200.0;
    const double z0 = 200.0;  // W = 1.0
    const double drift = 0.22 * pitch;  // +44 um
    const double decoy_z = z0 + 0.65 * pitch;  // 330 um (stronger peak)

    auto z_true_fn = [&](double x, double y) {
        return z0 + drift + 20.0 * std::sin(kTau * x / 320.0) * std::sin(kTau * y / 320.0);
    };

    Array field{{nz, ny, nx}, std::vector<double>(nz * ny * nx)};
    Array ct{{nz, ny, nx}, std::vector<double>(nz * ny * nx)};
    const double sigma = 14.0;
    for (std::size_t iz = 0; iz < nz; ++iz) {
        for (std::size_t iy = 0; iy < ny; ++iy) {
            for (std::size_t ix = 0; ix < nx; ++ix) {
                const double x = static_cast<double>(ix) * sp;
                const double y = static_cast<double>(iy) * sp;
                const double z = static_cast<double>(iz) * sp;
                const std::size_t idx = (iz * ny + iy) * nx + ix;
                field.data[idx] = z / pitch;
                const double d_true = z - z_true_fn(x, y);
                const double d_decoy = z - decoy_z;
                const double v_true = 200.0 * std::exp(-0.5 * (d_true / sigma) * (d_true / sigma));
                const double v_decoy = 250.0 * std::exp(-0.5 * (d_decoy / sigma) * (d_decoy / sigma));
                ct.data[idx] = std::max(v_true, v_decoy);
            }
        }
    }

    auto surf = extract_surface_nets(field, {}, g, 1.0);
    SheetEvidence ev;
    ev.ct = &ct;
    ev.ct_geometry = g;
    SheetLockOptions sl;
    sl.max_shift_sheets = 0.35;
    sl.max_shift_um = 120.0;
    sl.ct_sigma_um = 14.0;
    sl.smoothness = 1.0;
    sl.irls_iterations = 4;
    sl.pixel_lock = true;
    sl.pixel_max_shift_um = 25.0;
    sl.pixel_smoothness = 1.0;
    sl.pixel_iterations = 24;

    auto report = lock_mesh_to_sheet(surf.mesh, surf.normals, field, g, 1.0, ev, sl);
    check(report.max_abs_delta_sheets <= 0.35 + 1e-9,
          "sheet lock jumped past max_shift_sheets: " + std::to_string(report.max_abs_delta_sheets));

    auto align_rep = flatten_fibre_aligned(surf.mesh, surf.normals);
    check(align_rep.flipped_faces == 0, "control3 flatten flipped faces");
    Grid grid = rasterize_smooth_grid(surf.mesh, surf.normals, sp);
    refine_grid_to_sheet(grid, field, g, 1.0, ev, sl, report);

    const std::size_t h = grid.mask.shape[0], w = grid.mask.shape[1];
    std::vector<double> errs;
    double ct_sum = 0.0;
    for (std::size_t r = 2; r + 2 < h; ++r) {
        for (std::size_t c = 2; c + 2 < w; ++c) {
            const std::size_t pid = r * w + c;
            if (!(grid.mask.data[pid] > 0.0)) continue;
            const Vec p{grid.xyz.data[pid * 3 + 0],
                        grid.xyz.data[pid * 3 + 1],
                        grid.xyz.data[pid * 3 + 2]};
            errs.push_back(std::abs(p[2] - z_true_fn(p[0], p[1])));
            ct_sum += sample_trilinear(ct, g, p);
        }
    }
    check(!errs.empty(), "control3 interior pixels empty");
    const double p95_err = percentile(errs, 0.95);
    const double mean_ct = ct_sum / static_cast<double>(errs.size());
    check(p95_err < 2.0, "sheet lock p95 error too large: " + std::to_string(p95_err));
    check(mean_ct > 190.0, "sheet lock mean CT below 95% peak: " + std::to_string(mean_ct));

    // Recto/verso SPZFIBR1 fibre locking test.
    std::vector<FibrePolyline> lines;
    for (int i = 2; i < 34; i += 4) {
        const double coord = static_cast<double>(i) * sp;
        FibrePolyline fv;
        fv.family = 0;  // V at -20 um
        for (int j = 2; j < 34; j += 2) fv.points_um.push_back({coord, static_cast<double>(j) * sp, z0 - 20.0});
        lines.push_back(std::move(fv));
        FibrePolyline fh;
        fh.family = 1;  // H at +20 um
        for (int j = 2; j < 34; j += 2) fh.points_um.push_back({static_cast<double>(j) * sp, coord, z0 + 20.0});
        lines.push_back(std::move(fh));
    }
    const Path fib_path = dir / "fibres.bin";
    write_spzfibr1_file(fib_path, lines, g);
    const auto loaded_fibs = read_spzfibr1(fib_path, g, "HV");
    check(loaded_fibs.size() == lines.size(), "SPZFIBR1 count mismatch");

    SheetEvidence ev_fib;
    ev_fib.ct = &ct;
    ev_fib.ct_geometry = g;
    ev_fib.fibres = loaded_fibs;

    auto surf_r = extract_surface_nets(field, {}, g, 1.0);
    SheetLockOptions sl_r = sl;
    sl_r.surface_side = "recto";
    sl_r.fibre_weight = 4.0;
    (void)lock_mesh_to_sheet(surf_r.mesh, surf_r.normals, field, g, 1.0, ev_fib, sl_r);
    std::vector<double> r_z;
    for (const auto& v : surf_r.mesh.vertices) {
        if (v[0] > 40.0 && v[0] < 290.0 && v[1] > 40.0 && v[1] < 290.0) r_z.push_back(v[2] - z0);
    }
    const double med_r = percentile(r_z, 0.5);
    check(std::abs(med_r - (-20.0)) < 1.0, "recto lock missed -20 um: " + std::to_string(med_r));

    auto surf_v = extract_surface_nets(field, {}, g, 1.0);
    SheetLockOptions sl_v = sl;
    sl_v.surface_side = "verso";
    sl_v.fibre_weight = 4.0;
    (void)lock_mesh_to_sheet(surf_v.mesh, surf_v.normals, field, g, 1.0, ev_fib, sl_v);
    std::vector<double> v_z;
    for (const auto& v : surf_v.mesh.vertices) {
        if (v[0] > 40.0 && v[0] < 290.0 && v[1] > 40.0 && v[1] < 290.0) v_z.push_back(v[2] - z0);
    }
    const double med_v = percentile(v_z, 0.5);
    check(std::abs(med_v - 20.0) < 1.0, "verso lock missed +20 um: " + std::to_string(med_v));

    std::cout << "control3 PASS: p95_err=" << p95_err << " um mean_ct=" << mean_ct
              << " recto=" << med_r << " verso=" << med_v << '\n';
}

void test_control4_fibre_aligned_slim() {
    // Developable S-folded cylindrical sheet (zero intrinsic curvature) with 10-degree skewed H/V fibres.
    const int nu = 24, nv = 20;
    const double du = 6.0, dv = 6.0;
    std::vector<double> sx(nu), sy(nu);
    double px = 0.0, py = 0.0;
    const int sub = 64;
    for (int i = 0; i < nu; ++i) {
        sx[i] = px;
        sy[i] = py;
        if (i + 1 < nu) {
            const double ds = du / static_cast<double>(sub);
            for (int s = 0; s < sub; ++s) {
                const double u = static_cast<double>(i) * du + (static_cast<double>(s) + 0.5) * ds;
                const double phi = 0.45 * std::sin(u / 32.0);
                px += std::cos(phi) * ds;
                py += std::sin(phi) * ds;
            }
        }
    }

    Mesh mesh;
    std::vector<Vec> normals;
    for (int j = 0; j < nv; ++j) {
        const double v = static_cast<double>(j) * dv;
        for (int i = 0; i < nu; ++i) {
            mesh.vertices.push_back({sx[i], sy[i], v});
            const double u = static_cast<double>(i) * du;
            const double phi = 0.45 * std::sin(u / 32.0);
            // Normal n = cross(tV, tH) with tV=(0,0,1), tH=(cos phi, sin phi, 0) -> (-sin phi, cos phi, 0).
            normals.push_back({-std::sin(phi), std::cos(phi), 0.0});
        }
    }
    for (int j = 0; j + 1 < nv; ++j) {
        for (int i = 0; i + 1 < nu; ++i) {
            const std::size_t a = static_cast<std::size_t>(j * nu + i);
            const std::size_t b = a + 1;
            const std::size_t c = a + static_cast<std::size_t>(nu) + 1;
            const std::size_t d = a + static_cast<std::size_t>(nu);
            mesh.faces.push_back({a, b, c});
            mesh.faces.push_back({a, c, d});
        }
    }

    // Add 10-degree rotated H/V fibres strictly tangent to the S-folded surface.
    const double skew = 10.0 * kPi / 180.0;
    const double cs = std::cos(skew), sn = std::sin(skew);
    std::vector<FibrePolyline> fibres;
    for (int j = 2; j < nv - 2; j += 4) {
        FibrePolyline hline;
        hline.family = 1;
        for (int i = 2; i < nu - 2; ++i) {
            const double u = static_cast<double>(i) * du;
            const double v = static_cast<double>(j) * dv;
            const double phi = 0.45 * std::sin(u / 32.0);
            const Vec tH{std::cos(phi), std::sin(phi), 0.0};
            const Vec tV{0.0, 0.0, 1.0};
            // Rotate frame by +10 deg: tH' = cos*tH - sin*tV, tV' = cos*tV + sin*tH.
            const Vec dir{cs * tH[0] - sn * tV[0], cs * tH[1] - sn * tV[1], cs * tH[2] - sn * tV[2]};
            hline.points_um.push_back({sx[i] - dir[0], sy[i] - dir[1], v - dir[2]});
            hline.points_um.push_back({sx[i] + dir[0], sy[i] + dir[1], v + dir[2]});
        }
        fibres.push_back(std::move(hline));
    }

    FibreAlignOptions fa;
    fa.align_weight = 0.5;
    fa.iterations = 80;
    fa.fibre_search_radius_um = 24.0;
    fa.frame_smooth_passes = 8;
    const auto rep = flatten_fibre_aligned(mesh, normals, fa, fibres);
    check(rep.flipped_faces == 0, "control4 flipped faces: " + std::to_string(rep.flipped_faces));
    check(rep.used_poisson_seed, "control4 should use Poisson seed");
    check(rep.ortho_error_deg_p95 < 1.0, "ortho_error too high: " + std::to_string(rep.ortho_error_deg_p95));
    check(rep.aspect_error_p95 < 0.02, "aspect_error too high: " + std::to_string(rep.aspect_error_p95));
    check(rep.stretch_p95 < 0.02, "stretch_p95 too high: " + std::to_string(rep.stretch_p95));
    check(rep.frame_angle_deg_p95 < 1.5, "frame_angle too high: " + std::to_string(rep.frame_angle_deg_p95));

    const Grid grid = rasterize_smooth_grid(mesh, normals, 3.0);
    const std::size_t h = grid.mask.shape[0], w = grid.mask.shape[1];
    double max_n_jump = 0.0;
    for (std::size_t r = 1; r + 1 < h; ++r) {
        for (std::size_t c = 1; c + 1 < w; ++c) {
            const std::size_t pid = r * w + c;
            if (!(grid.mask.data[pid] > 0.0) || !(grid.mask.data[pid + 1] > 0.0)) continue;
            const double d = std::clamp(
                grid.normals.data[pid * 3 + 0] * grid.normals.data[(pid + 1) * 3 + 0] +
                grid.normals.data[pid * 3 + 1] * grid.normals.data[(pid + 1) * 3 + 1] +
                grid.normals.data[pid * 3 + 2] * grid.normals.data[(pid + 1) * 3 + 2], -1.0, 1.0);
            max_n_jump = std::max(max_n_jump, std::acos(d) * (180.0 / kPi));
        }
    }
    check(max_n_jump < 5.0, "rasterized normal jump too large: " + std::to_string(max_n_jump));
    std::cout << "control4 PASS: stretch_p95=" << rep.stretch_p95
              << " ortho_deg=" << rep.ortho_error_deg_p95
              << " aspect=" << rep.aspect_error_p95
              << " frame_deg=" << rep.frame_angle_deg_p95
              << " max_n_jump=" << max_n_jump << '\n';
}

void test_control5_extract_sheet_cli(const Path& dir) {
    const std::size_t nz = 24, ny = 20, nx = 20;
    const Geometry g{{0.0, 0.0, 0.0}, {8.0, 8.0, 8.0}};
    Array field{{nz, ny, nx}, std::vector<double>(nz * ny * nx)};
    Array mask{{nz, ny, nx}, std::vector<double>(nz * ny * nx)};
    Array ct{{nz, ny, nx}, std::vector<double>(nz * ny * nx)};
    const double z_true = 104.0;
    for (std::size_t iz = 0; iz < nz; ++iz) {
        for (std::size_t iy = 0; iy < ny; ++iy) {
            for (std::size_t ix = 0; ix < nx; ++ix) {
                const double z = static_cast<double>(iz) * 8.0;
                const std::size_t idx = (iz * ny + iy) * nx + ix;
                field.data[idx] = z / 80.0;
                mask.data[idx] = ((iz + iy + ix) % 2 == 0) ? 1.0 : 0.0;
                const double d = z - z_true;
                ct.data[idx] = 220.0 * std::exp(-0.5 * (d / 12.0) * (d / 12.0));
            }
        }
    }
    const Path field_p = dir / "field.npy";
    const Path mask_p = dir / "mask.npy";
    const Path ct_p = dir / "ct.npy";
    save_array(field_p, field);
    save_array(mask_p, mask, "|b1");
    save_array(ct_p, ct);

    std::vector<FibrePolyline> lines;
    FibrePolyline fl;
    fl.family = 1;
    for (int i = 2; i < 18; i += 2) fl.points_um.push_back({static_cast<double>(i) * 8.0, 80.0, z_true});
    lines.push_back(fl);
    const Path fib_p = dir / "fibres_e2e.bin";
    write_spzfibr1_file(fib_p, lines, g);

    const Path cfg_p = dir / "extract.json";
    {
        std::ofstream out(cfg_p, std::ios::binary | std::ios::trunc);
        out << R"({
  "schema": "sprezzatura-sheet-extract-v1",
  "frame": "synthetic/e2e",
  "calibration": "8 um isotropic",
  "field": "field.npy",
  "mask": "mask.npy",
  "grid": {"origin_xyz": [0, 0, 0], "spacing_xyz": [8, 8, 8]},
  "sheet_step": 1.0,
  "level": 1.1,
  "require_mask": false,
  "ct": "ct.npy",
  "offsets_um": [-4, 0, 4],
  "fibres": "fibres_e2e.bin",
  "pitch_um": 8.0,
  "sheet_lock": {"max_shift_sheets": 0.35, "ct_sigma_um": 12.0},
  "fibre_align": {"align_weight": 0.25, "iterations": 60}
})";
    }

    const Path out_dir = dir / "out";
    const auto receipt = parse_json(extract_sheet(cfg_p, out_dir));
    check(receipt.at("status").str() == "COMPLETE", "extract_sheet status");
    check(receipt.at("physical_acceptance").boolean() == false, "physical_acceptance must be false");
    check(receipt.at("physical_review").str() == "unassessed", "physical_review must be unassessed");
    check(fs::is_regular_file(out_dir / "SHEET-EXTRACT.json"), "SHEET-EXTRACT.json missing");
    check(fs::is_regular_file(out_dir / "mesh.obj"), "mesh.obj missing");
    check(fs::is_regular_file(out_dir / "xyz.npy"), "xyz.npy missing");
    check(fs::is_regular_file(out_dir / "normals.npy"), "normals.npy missing");
    check(fs::is_regular_file(out_dir / "mask.npy"), "mask.npy missing");
    verify_tifxyz(out_dir / "tifxyz");
    std::cout << "control5 PASS: verts=" << receipt.at("vertices").size_value()
              << " covered=" << receipt.at("covered_pixels").size_value() << '\n';
}

void assert_strict_manifold(const Mesh& m, const char* label) {
    const std::size_t nv = m.vertices.size();
    const std::size_t nf = m.faces.size();
    check(nv > 0 && nf > 0, std::string(label) + ": empty mesh");
    struct Rec { std::uint64_t key; std::size_t fi; int off; };
    std::vector<Rec> recs;
    recs.reserve(nf * 3);
    for (std::size_t i = 0; i < nf; ++i) {
        const auto& f = m.faces[i];
        const Vec& a = m.vertices[f[0]];
        const Vec& b = m.vertices[f[1]];
        const Vec& c = m.vertices[f[2]];
        const Vec ab{b[0] - a[0], b[1] - a[1], b[2] - a[2]};
        const Vec ac{c[0] - a[0], c[1] - a[1], c[2] - a[2]};
        const Vec cr{ab[1] * ac[2] - ab[2] * ac[1],
                     ab[2] * ac[0] - ab[0] * ac[2],
                     ab[0] * ac[1] - ab[1] * ac[0]};
        check(std::hypot(cr[0], std::hypot(cr[1], cr[2])) > 0.0,
              std::string(label) + ": degenerate triangle");
        for (int j = 0; j < 3; ++j) {
            check(f[j] < nv, std::string(label) + ": face index out of range");
            const std::size_t u = std::min(f[j], f[(j + 1) % 3]);
            const std::size_t v = std::max(f[j], f[(j + 1) % 3]);
            recs.push_back({(std::uint64_t(u) << 32) | std::uint64_t(v), i, j});
        }
    }
    std::sort(recs.begin(), recs.end(), [](const Rec& a, const Rec& b) {
        return a.key < b.key || (a.key == b.key && a.fi < b.fi);
    });
    std::vector<std::size_t> parent(3 * nf);
    for (std::size_t i = 0; i < parent.size(); ++i) parent[i] = i;
    auto find = [&](std::size_t x) {
        while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
        return x;
    };
    auto unite = [&](std::size_t a, std::size_t b) {
        a = find(a); b = find(b);
        if (a != b) parent[b] = a;
    };
    for (std::size_t p = 0; p < recs.size();) {
        std::size_t q = p + 1;
        while (q < recs.size() && recs[q].key == recs[p].key) ++q;
        const std::size_t cnt = q - p;
        check(cnt <= 2, std::string(label) + ": nonmanifold mesh edge (degree " + std::to_string(cnt) + ")");
        if (cnt == 2) {
            const auto& r0 = recs[p];
            const auto& r1 = recs[p + 1];
            const auto& f0 = m.faces[r0.fi];
            const auto& f1 = m.faces[r1.fi];
            check(f0[r0.off] == f1[(r1.off + 1) % 3], std::string(label) + ": inconsistent triangle winding");
            check(f0[(r0.off + 2) % 3] != f1[(r1.off + 2) % 3], std::string(label) + ": duplicate triangle");
            unite(3 * r0.fi + r0.off, 3 * r1.fi + (r1.off + 1) % 3);
            unite(3 * r0.fi + (r0.off + 1) % 3, 3 * r1.fi + r1.off);
        }
        p = q;
    }
    const std::size_t absent = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> fan(nv, absent);
    for (std::size_t i = 0; i < 3 * nf; ++i) {
        const std::size_t v = m.faces[i / 3][i % 3];
        const std::size_t r = find(i);
        check(fan[v] == absent || fan[v] == r, std::string(label) + ": nonmanifold vertex fan");
        fan[v] = r;
    }
    for (std::size_t v = 0; v < nv; ++v) {
        check(fan[v] != absent, std::string(label) + ": unreferenced vertex");
    }
}

void test_control6_saddle_manifold() {
    const Geometry g{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}};
    auto set = [](Array& a, std::size_t x, std::size_t y, std::size_t z, double val) {
        a.data[(z * a.shape[1] + y) * a.shape[2] + x] = val;
    };
    SurfaceNetsOptions opt;
    opt.require_mask = false;

    // Case A: interior saddle face at z=2 shared by two cells that each merge both contour arcs
    // (isolated diagonal +1 corners at z=2 with mode-A saddle pairing force degree-4 edge {v0, v1}).
    Array fa{{5, 5, 5}, std::vector<double>(5 * 5 * 5, -1.0)};
    set(fa, 1, 1, 2, 1.2); set(fa, 2, 2, 2, 0.9);
    set(fa, 2, 1, 2, -0.8); set(fa, 1, 2, 2, -1.1);
    auto ea = extract_surface_nets(fa, {}, g, 0.0, opt);
    assert_strict_manifold(ea.mesh, "control6_interior_saddle");
    const auto rep_a = flatten_fibre_aligned(ea.mesh, ea.normals);
    check(rep_a.flipped_faces == 0, "control6 interior saddle flipped faces");
    for (const auto& uv : ea.mesh.uv) {
        check(std::isfinite(uv[0]) && std::isfinite(uv[1]), "control6 interior saddle nonfinite UV");
    }

    // Case B: boundary-clipped saddle (z=0..2) exposing both boundary splits and bowtie vertex fans.
    Array fb{{3, 5, 5}, std::vector<double>(3 * 5 * 5, -1.0)};
    set(fb, 1, 1, 1, 1.2); set(fb, 2, 2, 1, 0.9);
    set(fb, 2, 1, 1, -0.8); set(fb, 1, 2, 1, -1.1);
    set(fb, 1, 1, 0, 0.25); set(fb, 2, 2, 0, 0.15);
    auto eb = extract_surface_nets(fb, {}, g, 0.0, opt);
    assert_strict_manifold(eb.mesh, "control6_boundary_saddle");
    const auto rep_b = flatten_fibre_aligned(eb.mesh, eb.normals);
    check(rep_b.flipped_faces == 0, "control6 boundary saddle flipped faces");
    for (const auto& uv : eb.mesh.uv) {
        check(std::isfinite(uv[0]) && std::isfinite(uv[1]), "control6 boundary saddle nonfinite UV");
    }

    std::cout << "control6 PASS: a_verts=" << ea.mesh.vertices.size()
              << " a_faces=" << ea.mesh.faces.size()
              << " b_verts=" << eb.mesh.vertices.size()
              << " b_faces=" << eb.mesh.faces.size() << '\n';
}

void test_control7_high_aspect_and_stiff_slim() {
    // Case A: Closed pinched 3D bubble (18 verts, 32 faces, Euler=2) with ~100:1 pinched poles
    // so cut+convex-lens Tutte produces tiny minor singular values and extreme SLIM stiffness.
    {
        Mesh bubble;
        constexpr int kRings = 4;
        constexpr int kSegs = 4;
        const std::array<double, kRings> z_vals{-96.0, -25.0, 25.0, 96.0};
        const std::array<double, kRings> r_vals{0.05, 1.0, 1.0, 0.05};
        bubble.vertices.push_back({0.0, 0.0, -100.0});  // south pole (0)
        for (int r = 0; r < kRings; ++r) {
            for (int s = 0; s < kSegs; ++s) {
                const double ang = kTau * static_cast<double>(s) / static_cast<double>(kSegs);
                bubble.vertices.push_back({r_vals[r] * std::cos(ang),
                                           r_vals[r] * std::sin(ang),
                                           z_vals[r]});
            }
        }
        bubble.vertices.push_back({0.0, 0.0, 100.0});  // north pole (17)
        auto ring_v = [&](int r, int s) -> std::size_t {
            return 1 + static_cast<std::size_t>(r * kSegs + (s % kSegs));
        };
        for (int s = 0; s < kSegs; ++s) {
            bubble.faces.push_back({0, ring_v(0, s + 1), ring_v(0, s)});
        }
        for (int r = 0; r + 1 < kRings; ++r) {
            for (int s = 0; s < kSegs; ++s) {
                const std::size_t a = ring_v(r, s);
                const std::size_t b = ring_v(r, s + 1);
                const std::size_t c = ring_v(r + 1, s + 1);
                const std::size_t d = ring_v(r + 1, s);
                bubble.faces.push_back({a, b, c});
                bubble.faces.push_back({a, c, d});
            }
        }
        const std::size_t north = 1 + static_cast<std::size_t>(kRings * kSegs);
        for (int s = 0; s < kSegs; ++s) {
            bubble.faces.push_back({ring_v(kRings - 1, s), ring_v(kRings - 1, s + 1), north});
        }
        std::vector<Vec> normals(bubble.vertices.size(), {0.0, 0.0, 0.0});
        for (const auto& f : bubble.faces) {
            const Vec& p0 = bubble.vertices[f[0]];
            const Vec& p1 = bubble.vertices[f[1]];
            const Vec& p2 = bubble.vertices[f[2]];
            const Vec e1{p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
            const Vec e2{p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
            const Vec fn{e1[1] * e2[2] - e1[2] * e2[1],
                         e1[2] * e2[0] - e1[0] * e2[2],
                         e1[0] * e2[1] - e1[1] * e2[0]};
            for (int k = 0; k < 3; ++k) {
                normals[f[k]][0] += fn[0];
                normals[f[k]][1] += fn[1];
                normals[f[k]][2] += fn[2];
            }
        }
        for (auto& n : normals) {
            const double len = std::hypot(n[0], std::hypot(n[1], n[2]));
            if (len > 0.0) { n[0] /= len; n[1] /= len; n[2] /= len; }
            else n = {0.0, 0.0, 1.0};
        }
        FibreAlignOptions fa;
        fa.iterations = 40;
        const auto rep = flatten_fibre_aligned(bubble, normals, fa);
        check(rep.components == 1,
              "control7 bubble expected 1 chart, got " + std::to_string(rep.components));
        check(rep.flipped_faces == 0,
              "control7 bubble flipped faces: " + std::to_string(rep.flipped_faces));
        for (const auto& uv : bubble.uv) {
            check(std::isfinite(uv[0]) && std::isfinite(uv[1]), "control7 bubble nonfinite UV");
        }
        std::cout << "control7a PASS: charts=" << rep.components
                  << " stretch_p95=" << rep.stretch_p95 << '\n';
    }

    // Case B: High-aspect-ratio (~140:1) folded strip with a non-developable local overhang/crease
    // causing Poisson flips and unit-circle conformal underflow.
    {
        const int nu = 281;
        const int nv = 3;
        const double step = 5.0;
        Mesh strip;
        for (int j = 0; j < nv; ++j) {
            const double v = static_cast<double>(j) * step;
            for (int i = 0; i < nu; ++i) {
                const double u = static_cast<double>(i) * step;
                const double du_mid = u - 700.0;
                const double env = std::exp(-(du_mid * du_mid) / (2.0 * 18.0 * 18.0));
                const double x = u - (j == 1 ? 26.0 : 4.0) * std::sin(du_mid / 12.0) * env;
                const double y = (j == 1 ? 22.0 : 0.0) * env;
                const double z = v + (j == 1 ? 3.5 : 0.0) * env;
                strip.vertices.push_back({x, y, z});
            }
        }
        for (int j = 0; j + 1 < nv; ++j) {
            for (int i = 0; i + 1 < nu; ++i) {
                const std::size_t a = static_cast<std::size_t>(j * nu + i);
                const std::size_t b = a + 1;
                const std::size_t c = a + static_cast<std::size_t>(nu) + 1;
                const std::size_t d = a + static_cast<std::size_t>(nu);
                strip.faces.push_back({a, b, c});
                strip.faces.push_back({a, c, d});
            }
        }
        std::vector<Vec> normals(strip.vertices.size(), {0.0, 0.0, 0.0});
        for (const auto& f : strip.faces) {
            const Vec& p0 = strip.vertices[f[0]];
            const Vec& p1 = strip.vertices[f[1]];
            const Vec& p2 = strip.vertices[f[2]];
            const Vec e1{p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
            const Vec e2{p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
            const Vec fn{e1[1] * e2[2] - e1[2] * e2[1],
                         e1[2] * e2[0] - e1[0] * e2[2],
                         e1[0] * e2[1] - e1[1] * e2[0]};
            for (int k = 0; k < 3; ++k) {
                normals[f[k]][0] += fn[0];
                normals[f[k]][1] += fn[1];
                normals[f[k]][2] += fn[2];
            }
        }
        for (auto& n : normals) {
            const double len = std::hypot(n[0], std::hypot(n[1], n[2]));
            if (len > 0.0) { n[0] /= len; n[1] /= len; n[2] /= len; }
            else n = {0.0, 1.0, 0.0};
        }
        FibreAlignOptions fa;
        fa.iterations = 80;
        const auto rep = flatten_fibre_aligned(strip, normals, fa);
        check(rep.components == 1,
              "control7 strip expected 1 chart, got " + std::to_string(rep.components));
        check(rep.used_poisson_seed,
              "control7 strip expected Poisson seed");
        check(rep.flipped_faces == 0,
              "control7 strip flipped faces: " + std::to_string(rep.flipped_faces));
        for (const auto& uv : strip.uv) {
            check(std::isfinite(uv[0]) && std::isfinite(uv[1]), "control7 strip nonfinite UV");
        }
        check(rep.stretch_p95 < 0.25,
              "control7 strip stretch_p95 too high: " + std::to_string(rep.stretch_p95));
        std::cout << "control7b PASS: charts=" << rep.components
                  << " stretch_p95=" << rep.stretch_p95
                  << " used_poisson=" << rep.used_poisson_seed << '\n';
    }
}

void test_control8_whole_sheet_clean_lock(const Path& dir) {
    // 8a) Synthetic 3D winding cylinder with injected 1-voxel noise bubbles and a 1-voxel local handle pinch.
    // guide_smooth_sigma=1.5 + min_component_fraction=0.05 must yield 1 clean Poisson chart with 0 flips.
    {
        const std::size_t nz = 12, ny = 36, nx = 36;
        const Geometry g{{0.0, 0.0, 0.0}, {10.0, 10.0, 10.0}};
        const double cx = 175.0, cy = 175.0, r0 = 100.0, pitch = 40.0;
        Array field{{nz, ny, nx}, std::vector<double>(nz * ny * nx)};
        for (std::size_t iz = 0; iz < nz; ++iz) {
            for (std::size_t iy = 0; iy < ny; ++iy) {
                for (std::size_t ix = 0; ix < nx; ++ix) {
                    const double x = static_cast<double>(ix) * g.spacing[0];
                    const double y = static_cast<double>(iy) * g.spacing[1];
                    const double r = std::hypot(x - cx, y - cy);
                    field.data[(iz * ny + iy) * nx + ix] = (r - r0) / pitch;
                }
            }
        }
        auto set = [&](std::size_t z, std::size_t y, std::size_t x, double v) {
            field.data[(z * ny + y) * nx + x] = v;
        };
        // Inject 2 isolated 1-voxel noise bubbles far from the cylinder shell (opposite sign of surrounding field).
        set(5, 17, 17, 1.2);   // inside r < r0 (field < 0)
        set(6, 2, 2, -1.2);    // outside r > r0 (field > 0)
        // Inject a 1-voxel local spike crossing the isosurface to induce a local crease/handle pinch.
        set(5, 17, 27, -0.9);
        set(6, 18, 28, 0.9);

        SurfaceNetsOptions sn_raw;
        sn_raw.require_mask = false;
        const auto raw = extract_surface_nets(field, {}, g, 0.0, sn_raw);
        std::size_t raw_comps = 0, nm_e = 0, nm_f = 0;
        verify_manifold(raw.mesh, raw_comps, nm_e, nm_f);
        check(raw_comps >= 3, "control8a raw field expected >=3 components, got " + std::to_string(raw_comps));

        SurfaceNetsOptions sn_clean;
        sn_clean.require_mask = false;
        sn_clean.guide_smooth_sigma = 1.5;
        sn_clean.min_component_fraction = 0.05;
        auto clean = extract_surface_nets(field, {}, g, 0.0, sn_clean);
        assert_strict_manifold(clean.mesh, "control8a_clean");
        const auto rep = flatten_fibre_aligned(clean.mesh, clean.normals);
        check(rep.components == 1,
              "control8a expected 1 chart, got " + std::to_string(rep.components));
        check(rep.used_poisson_seed, "control8a expected Poisson seed");
        check(rep.flipped_faces == 0,
              "control8a flipped faces: " + std::to_string(rep.flipped_faces));
        check(rep.stretch_p95 < 0.05,
              "control8a stretch_p95 too high: " + std::to_string(rep.stretch_p95));

        const Path dir_8a = dir / "c8a";
        fs::create_directories(dir_8a);
        save_array(dir_8a / "field_8a.npy", field);
        const Path cfg_8a = dir_8a / "extract.json";
        {
            std::ofstream out(cfg_8a, std::ios::binary | std::ios::trunc);
            out << R"({
  "schema": "sprezzatura-sheet-extract-v1",
  "frame": "synthetic/c8a",
  "calibration": "10 um isotropic",
  "field": "field_8a.npy",
  "grid": {"origin_xyz": [0, 0, 0], "spacing_xyz": [10, 10, 10]},
  "sheet_step": 1.0,
  "level": 0.0,
  "require_mask": false,
  "guide_smooth_sigma": 1.5,
  "min_component_fraction": 0.05,
  "pitch_um": 10.0,
  "sheet_lock": false
})";
        }
        const Path out_8a = dir_8a / "out";
        const auto rec_8a = parse_json(extract_sheet(cfg_8a, out_8a));
        check(rec_8a.at("fibre_align").at("components").size_value() == 1,
              "control8a CLI expected 1 chart");
        const Array xyz_8a = load_array(out_8a / "xyz.npy");
        const Array nrm_8a = load_array(out_8a / "normals.npy");
        const Array msk_8a = load_array(out_8a / "mask.npy");
        const std::size_t gh = msk_8a.shape[0];
        const std::size_t gw = msk_8a.shape[1];
        auto g_xyz = [&](std::size_t p) -> Vec {
            return {xyz_8a.data[p * 3 + 0],
                    xyz_8a.data[p * 3 + 1],
                    xyz_8a.data[p * 3 + 2]};
        };
        auto g_nrm = [&](std::size_t p) -> Vec {
            return {nrm_8a.data[p * 3 + 0],
                    nrm_8a.data[p * 3 + 1],
                    nrm_8a.data[p * 3 + 2]};
        };
        int orient_8a = 0;
        std::size_t tris_8a = 0;
        auto check_tri_8a = [&](std::size_t a, std::size_t b, std::size_t c) {
            const Vec pa = g_xyz(a), pb = g_xyz(b), pc = g_xyz(c);
            const Vec u{pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]};
            const Vec v{pc[0] - pb[0], pc[1] - pb[1], pc[2] - pb[2]};
            const Vec fn{u[1] * v[2] - u[2] * v[1],
                         u[2] * v[0] - u[0] * v[2],
                         u[0] * v[1] - u[1] * v[0]};
            const double jac = std::hypot(fn[0], std::hypot(fn[1], fn[2]));
            check(jac > 0.0 && std::isfinite(jac), "control8a degenerate grid triangle");
            for (std::size_t q : {a, b, c}) {
                const Vec nq = g_nrm(q);
                const double al = (nq[0] * fn[0] + nq[1] * fn[1] + nq[2] * fn[2]) / jac;
                if (!orient_8a) orient_8a = al > 0.0 ? 1 : -1;
                check(std::isfinite(al) && orient_8a * al > 0.0,
                      "control8a inconsistent grid normal sign: " + std::to_string(al));
            }
            ++tris_8a;
        };
        for (std::size_t r = 1; r < gh; ++r) {
            for (std::size_t c = 1; c < gw; ++c) {
                const std::size_t a = (r - 1) * gw + c - 1;
                const std::size_t b = (r - 1) * gw + c;
                const std::size_t cc = r * gw + c;
                const std::size_t d = r * gw + c - 1;
                const bool ma = msk_8a.data[a] > 0.0;
                const bool mb = msk_8a.data[b] > 0.0;
                const bool mc = msk_8a.data[cc] > 0.0;
                const bool md = msk_8a.data[d] > 0.0;
                if (ma && mc) {
                    if (mb) check_tri_8a(a, b, cc);
                    if (md) check_tri_8a(cc, d, a);
                } else if (mb && md) {
                    if (ma) check_tri_8a(d, a, b);
                    if (mc) check_tri_8a(b, cc, d);
                }
            }
        }
        check(tris_8a > 0, "control8a empty rasterized triangulation");
        std::cout << "control8a PASS: raw_comps=" << raw_comps
                  << " clean_charts=" << rep.components
                  << " stretch_p95=" << rep.stretch_p95
                  << " grid_tris=" << tris_8a << '\n';
    }

    // 8b) Sheet-lock continuous clamp (no snap-to-zero cliff), anti-foldover normal guard,
    // and Stage-1 + Stage-2 target_level combined bound <= 0.35 + 1e-6 sheets.
    {
        const double sp = 10.0;
        const std::size_t nz = 32, ny = 24, nx = 24;
        const Geometry g{{0.0, 0.0, 0.0}, {sp, sp, sp}};
        const double pitch = 100.0;
        const double target_lvl = 1.5;
        const double z_lvl = target_lvl * pitch;  // 150 um
        Array field{{nz, ny, nx}, std::vector<double>(nz * ny * nx)};
        Array ct{{nz, ny, nx}, std::vector<double>(nz * ny * nx)};
        for (std::size_t iz = 0; iz < nz; ++iz) {
            const double z = static_cast<double>(iz) * sp;
            for (std::size_t iy = 0; iy < ny; ++iy) {
                for (std::size_t ix = 0; ix < nx; ++ix) {
                    const double x = static_cast<double>(ix) * sp;
                    const std::size_t idx = (iz * ny + iy) * nx + ix;
                    field.data[idx] = z / pitch;
                    // Left half sits at +0.30 sheets (within 0.35); right half puts a strong peak at +0.55 sheets
                    // so Stage-1 pushes right up against the 0.35 sheet bound and Stage-2 would compound if unguarded.
                    const double z_peak = (x < 120.0) ? (z_lvl + 30.0) : (z_lvl + 55.0);
                    const double d = z - z_peak;
                    ct.data[idx] = 200.0 * std::exp(-0.5 * (d / 10.0) * (d / 10.0));
                }
            }
        }
        auto surf = extract_surface_nets(field, {}, g, target_lvl);
        // Pre-lock face normals
        std::vector<Vec> f_n0(surf.mesh.faces.size());
        for (std::size_t fi = 0; fi < surf.mesh.faces.size(); ++fi) {
            const auto& f = surf.mesh.faces[fi];
            const Vec& p0 = surf.mesh.vertices[f[0]];
            const Vec& p1 = surf.mesh.vertices[f[1]];
            const Vec& p2 = surf.mesh.vertices[f[2]];
            const Vec e1{p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
            const Vec e2{p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
            const Vec cr{e1[1] * e2[2] - e1[2] * e2[1],
                         e1[2] * e2[0] - e1[0] * e2[2],
                         e1[0] * e2[1] - e1[1] * e2[0]};
            const double ln = std::hypot(cr[0], std::hypot(cr[1], cr[2]));
            f_n0[fi] = ln > 0.0 ? Vec{cr[0] / ln, cr[1] / ln, cr[2] / ln} : Vec{0.0, 0.0, 1.0};
        }

        SheetEvidence ev;
        ev.ct = &ct;
        ev.ct_geometry = g;
        SheetLockOptions sl;
        sl.max_shift_sheets = 0.35;
        sl.max_shift_um = 80.0;
        sl.ct_sigma_um = 10.0;
        sl.smoothness = 2.0;
        sl.anti_fold_min_cos = 0.35;
        sl.pixel_lock = true;
        sl.pixel_max_shift_um = 25.0;
        sl.pixel_smoothness = 1.0;
        sl.pixel_iterations = 24;

        auto lock_rep = lock_mesh_to_sheet(surf.mesh, surf.normals, field, g, 1.0, ev, sl,
                                           std::nullopt, target_lvl);
        check(lock_rep.max_abs_delta_sheets <= 0.35 + 1e-6,
              "control8b mesh lock exceeded 0.35 sheets: " + std::to_string(lock_rep.max_abs_delta_sheets));

        // Verify anti-foldover normal cosine on every face.
        double min_cos = 1.0;
        for (std::size_t fi = 0; fi < surf.mesh.faces.size(); ++fi) {
            const auto& f = surf.mesh.faces[fi];
            const Vec& p0 = surf.mesh.vertices[f[0]];
            const Vec& p1 = surf.mesh.vertices[f[1]];
            const Vec& p2 = surf.mesh.vertices[f[2]];
            const Vec e1{p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
            const Vec e2{p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
            const Vec cr{e1[1] * e2[2] - e1[2] * e2[1],
                         e1[2] * e2[0] - e1[0] * e2[2],
                         e1[0] * e2[1] - e1[1] * e2[0]};
            const double ln = std::hypot(cr[0], std::hypot(cr[1], cr[2]));
            check(ln > 1e-12, "control8b degenerate face after lock");
            const double cs = (cr[0] * f_n0[fi][0] + cr[1] * f_n0[fi][1] + cr[2] * f_n0[fi][2]) / ln;
            min_cos = std::min(min_cos, cs);
        }
        check(min_cos >= 0.35 - 1e-9, "control8b anti-fold normal cosine violated: " + std::to_string(min_cos));

        // Verify right half did not snap abruptly to 0 (continuous clamping kept it near +30..35 um).
        std::vector<double> right_z;
        for (const auto& v : surf.mesh.vertices) {
            if (v[0] > 140.0 && v[0] < 210.0 && v[1] > 40.0 && v[1] < 200.0) {
                right_z.push_back(v[2] - z_lvl);
            }
        }
        check(!right_z.empty(), "control8b right half empty");
        const double right_med = percentile(right_z, 0.5);
        check(right_med > 20.0 && right_med <= 35.0 + 1e-3,
              "control8b right half cliff/overshoot: " + std::to_string(right_med));

        auto align_rep = flatten_fibre_aligned(surf.mesh, surf.normals);
        check(align_rep.flipped_faces == 0, "control8b flatten flipped faces");
        Grid grid = rasterize_smooth_grid(surf.mesh, surf.normals, sp);
        refine_grid_to_sheet(grid, field, g, 1.0, ev, sl, lock_rep, std::nullopt, target_lvl);

        // Verify 100% of covered pixels satisfy |W(p) - target_lvl| <= 0.35 + 1e-6 after Stage 1 + Stage 2!
        const std::size_t n_px = grid.mask.data.size();
        double max_px_err = 0.0;
        for (std::size_t pid = 0; pid < n_px; ++pid) {
            if (!(grid.mask.data[pid] > 0.0)) continue;
            const Vec p{grid.xyz.data[pid * 3 + 0],
                        grid.xyz.data[pid * 3 + 1],
                        grid.xyz.data[pid * 3 + 2]};
            const double wv = sample_trilinear(field, g, p);
            max_px_err = std::max(max_px_err, std::abs(wv - target_lvl));
        }
        check(max_px_err <= 0.35 + 1e-6,
              "control8b Stage-2 pixel lock exceeded target_level bound: " + std::to_string(max_px_err));
        const std::size_t gh = grid.mask.shape[0];
        const std::size_t gw = grid.mask.shape[1];
        int orient_8b = 0;
        for (std::size_t r = 1; r < gh; ++r) {
            for (std::size_t c = 1; c < gw; ++c) {
                const std::size_t a = (r - 1) * gw + c - 1;
                const std::size_t b = (r - 1) * gw + c;
                const std::size_t cc = r * gw + c;
                const std::size_t d = r * gw + c - 1;
                const bool ma = grid.mask.data[a] > 0.0;
                const bool mb = grid.mask.data[b] > 0.0;
                const bool mc = grid.mask.data[cc] > 0.0;
                const bool md = grid.mask.data[d] > 0.0;
                auto chk = [&](std::size_t i0, std::size_t i1, std::size_t i2) {
                    const Vec p0{grid.xyz.data[i0 * 3 + 0], grid.xyz.data[i0 * 3 + 1], grid.xyz.data[i0 * 3 + 2]};
                    const Vec p1{grid.xyz.data[i1 * 3 + 0], grid.xyz.data[i1 * 3 + 1], grid.xyz.data[i1 * 3 + 2]};
                    const Vec p2{grid.xyz.data[i2 * 3 + 0], grid.xyz.data[i2 * 3 + 1], grid.xyz.data[i2 * 3 + 2]};
                    const Vec u{p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
                    const Vec v{p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]};
                    const Vec fn{u[1] * v[2] - u[2] * v[1],
                                 u[2] * v[0] - u[0] * v[2],
                                 u[0] * v[1] - u[1] * v[0]};
                    const double jac = std::hypot(fn[0], std::hypot(fn[1], fn[2]));
                    check(jac > 0.0 && std::isfinite(jac), "control8b degenerate grid triangle");
                    for (std::size_t q : {i0, i1, i2}) {
                        const double al = (grid.normals.data[q * 3 + 0] * fn[0] +
                                           grid.normals.data[q * 3 + 1] * fn[1] +
                                           grid.normals.data[q * 3 + 2] * fn[2]) / jac;
                        if (!orient_8b) orient_8b = al > 0.0 ? 1 : -1;
                        check(std::isfinite(al) && orient_8b * al > 0.0,
                              "control8b inconsistent grid normal sign: " + std::to_string(al));
                    }
                };
                if (ma && mc) {
                    if (mb) chk(a, b, cc);
                    if (md) chk(cc, d, a);
                } else if (mb && md) {
                    if (ma) chk(d, a, b);
                    if (mc) chk(b, cc, d);
                }
            }
        }
        std::cout << "control8b PASS: min_cos=" << min_cos
                  << " right_med_um=" << right_med
                  << " max_px_err_sheets=" << max_px_err << '\n';
    }

    // 8c) High-aspect-ratio (~80:1) open cylinder with a localized non-developable bump/overhang
    // exercising the constant-curvature circular-arc lens Tutte fallback (Tier 2).
    {
        const std::size_t nt = 400;
        const std::size_t nz = 5;
        const double r0 = 640.0;
        const double dz = 10.0;
        Mesh cyl;
        cyl.vertices.reserve(nt * nz);
        for (std::size_t iz = 0; iz < nz; ++iz) {
            const double z = static_cast<double>(iz) * dz;
            for (std::size_t it = 0; it < nt; ++it) {
                const double th = kTau * static_cast<double>(it) / static_cast<double>(nt);
                const double dth = th - kPi;
                const double dz_mid = z - 20.0;
                const double env = std::exp(-(dth * dth) / (2.0 * 0.03 * 0.03) -
                                            (dz_mid * dz_mid) / (2.0 * 8.0 * 8.0));
                const double rr = r0 + (iz == 2 ? 55.0 : 4.0) * env;
                const double th_off = th + (iz == 2 ? 0.055 : 0.0) * std::sin(dth / 0.020) * env;
                cyl.vertices.push_back({rr * std::cos(th_off), rr * std::sin(th_off), z});
            }
        }
        for (std::size_t iz = 0; iz + 1 < nz; ++iz) {
            for (std::size_t it = 0; it < nt; ++it) {
                const std::size_t itn = (it + 1) % nt;
                const std::size_t a = iz * nt + it;
                const std::size_t b = iz * nt + itn;
                const std::size_t c = (iz + 1) * nt + itn;
                const std::size_t d = (iz + 1) * nt + it;
                cyl.faces.push_back({a, b, c});
                cyl.faces.push_back({a, c, d});
            }
        }
        std::vector<Vec> normals(cyl.vertices.size(), {0.0, 0.0, 0.0});
        for (const auto& f : cyl.faces) {
            const Vec& p0 = cyl.vertices[f[0]];
            const Vec& p1 = cyl.vertices[f[1]];
            const Vec& p2 = cyl.vertices[f[2]];
            const Vec e1{p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
            const Vec e2{p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
            const Vec fn{e1[1] * e2[2] - e1[2] * e2[1],
                         e1[2] * e2[0] - e1[0] * e2[2],
                         e1[0] * e2[1] - e1[1] * e2[0]};
            for (int k = 0; k < 3; ++k) {
                normals[f[k]][0] += fn[0];
                normals[f[k]][1] += fn[1];
                normals[f[k]][2] += fn[2];
            }
        }
        for (auto& n : normals) {
            const double ln = std::hypot(n[0], std::hypot(n[1], n[2]));
            if (ln > 0.0) { n[0] /= ln; n[1] /= ln; n[2] /= ln; }
            else n = {1.0, 0.0, 0.0};
        }
        FibreAlignOptions fa;
        fa.iterations = 80;
        const auto rep = flatten_fibre_aligned(cyl, normals, fa);
        check(!rep.used_poisson_seed,
              "control8c expected Tier-2 Tutte fallback (Poisson should reject overhang)");
        check(rep.components == 1,
              "control8c expected 1 chart, got " + std::to_string(rep.components));
        check(rep.flipped_faces == 0,
              "control8c flipped faces: " + std::to_string(rep.flipped_faces));
        check(rep.stretch_p95 < 0.15,
              "control8c stretch_p95 too high: " + std::to_string(rep.stretch_p95));
        for (const auto& uv : cyl.uv) {
            check(std::isfinite(uv[0]) && std::isfinite(uv[1]), "control8c nonfinite UV");
        }
        std::cout << "control8c PASS: charts=" << rep.components
                  << " used_poisson=" << rep.used_poisson_seed
                  << " stretch_p95=" << rep.stretch_p95
                  << " iters=" << rep.iterations << '\n';
    }

    // 8d) Stage-2 pixel_lock sharp-spike stretch & corner-alignment guard.
    {
        const double sp = 10.0;
        const std::size_t nz = 32, ny = 16, nx = 16;
        const Geometry g{{0.0, 0.0, 0.0}, {sp, sp, sp}};
        const double pitch = 100.0;
        const double target_lvl = 1.5;
        const double z_lvl = target_lvl * pitch;
        Array field{{nz, ny, nx}, std::vector<double>(nz * ny * nx)};
        Array ct{{nz, ny, nx}, std::vector<double>(nz * ny * nx)};
        for (std::size_t iz = 0; iz < nz; ++iz) {
            const double z = static_cast<double>(iz) * sp;
            for (std::size_t iy = 0; iy < ny; ++iy) {
                for (std::size_t ix = 0; ix < nx; ++ix) {
                    const std::size_t idx = (iz * ny + iy) * nx + ix;
                    field.data[idx] = z / pitch;
                    const bool spike = (iy == 8 && ix == 8);
                    const double z_peak = spike ? (z_lvl + 28.0) : z_lvl;
                    const double d = z - z_peak;
                    ct.data[idx] = 200.0 * std::exp(-0.5 * (d / 8.0) * (d / 8.0));
                }
            }
        }
        auto run_spike = [&](double max_stretch) {
            Grid grid;
            grid.xyz = {{ny, nx, 3}, std::vector<double>(ny * nx * 3, 0.0), "<f8"};
            grid.normals = {{ny, nx, 3}, std::vector<double>(ny * nx * 3, 0.0), "<f8"};
            grid.mask = {{ny, nx}, std::vector<double>(ny * nx, 1.0), "|b1"};
            for (std::size_t r = 0; r < ny; ++r) {
                for (std::size_t c = 0; c < nx; ++c) {
                    const std::size_t pid = r * nx + c;
                    grid.xyz.data[pid * 3 + 0] = static_cast<double>(c) * sp;
                    grid.xyz.data[pid * 3 + 1] = static_cast<double>(r) * sp;
                    grid.xyz.data[pid * 3 + 2] = z_lvl;
                    // Test opposite initial normal orientation to guard against pass_sign inversion.
                    grid.normals.data[pid * 3 + 2] = -1.0;
                }
            }
            SheetEvidence ev;
            ev.ct = &ct;
            ev.ct_geometry = g;
            SheetLockOptions sl;
            sl.max_shift_sheets = 0.35;
            sl.ct_sigma_um = 8.0;
            sl.pixel_lock = true;
            sl.pixel_max_shift_um = 30.0;
            sl.pixel_smoothness = 0.05;
            sl.pixel_iterations = 24;
            sl.pixel_max_stretch = max_stretch;
            sl.anti_fold_min_cos = 0.35;
            SheetLockReport rep;
            refine_grid_to_sheet(grid, field, g, 1.0, ev, sl, rep, std::nullopt, target_lvl, sp);
            return grid;
        };

        auto measure_grid = [&](const Grid& grid, bool check_limits) {
            double max_st = 1.0;
            int orient = 0;
            for (std::size_t r = 1; r < ny; ++r) {
                for (std::size_t c = 1; c < nx; ++c) {
                    const std::size_t a = (r - 1) * nx + c - 1;
                    const std::size_t b = (r - 1) * nx + c;
                    const std::size_t cc = r * nx + c;
                    const std::size_t d = r * nx + c - 1;
                    auto chk = [&](std::size_t i0, std::size_t i1, std::size_t i2) {
                        const Vec p0{grid.xyz.data[i0 * 3 + 0], grid.xyz.data[i0 * 3 + 1], grid.xyz.data[i0 * 3 + 2]};
                        const Vec p1{grid.xyz.data[i1 * 3 + 0], grid.xyz.data[i1 * 3 + 1], grid.xyz.data[i1 * 3 + 2]};
                        const Vec p2{grid.xyz.data[i2 * 3 + 0], grid.xyz.data[i2 * 3 + 1], grid.xyz.data[i2 * 3 + 2]};
                        const Vec u{p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
                        const Vec v{p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]};
                        const Vec fn{u[1] * v[2] - u[2] * v[1],
                                     u[2] * v[0] - u[0] * v[2],
                                     u[0] * v[1] - u[1] * v[0]};
                        const double jac = std::hypot(fn[0], std::hypot(fn[1], fn[2]));
                        check(jac > 0.0 && std::isfinite(jac), "control8d degenerate triangle");
                        const double uu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
                        const double vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                        const double uv = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
                        const double major = std::sqrt(0.5 * (uu + vv + std::hypot(uu - vv, 2.0 * uv)));
                        const double st = std::max(major / sp, sp * major / jac);
                        max_st = std::max(max_st, st);
                        if (check_limits) {
                            check(st <= 1.45 + 1e-6, "control8d grid stretch exceeded 1.45: " + std::to_string(st));
                            for (std::size_t q : {i0, i1, i2}) {
                                const double al = (grid.normals.data[q * 3 + 0] * fn[0] +
                                                   grid.normals.data[q * 3 + 1] * fn[1] +
                                                   grid.normals.data[q * 3 + 2] * fn[2]) / jac;
                                if (!orient) orient = al > 0.0 ? 1 : -1;
                                check(std::isfinite(al) && orient * al > 0.0,
                                      "control8d inconsistent normal sign: " + std::to_string(al));
                            }
                        }
                    };
                    chk(a, b, cc);
                    chk(cc, d, a);
                }
            }
            return max_st;
        };

        const Grid grid_unbounded = run_spike(0.0);
        const double max_st_unbounded = measure_grid(grid_unbounded, false);
        check(max_st_unbounded > 1.45,
              "control8d expected unbounded stretch > 1.45, got " + std::to_string(max_st_unbounded));
        const Grid grid = run_spike(1.45);
        const double max_st = measure_grid(grid, true);
        const double spike_z = grid.xyz.data[(8 * nx + 8) * 3 + 2];
        check(spike_z > z_lvl + 5.0,
              "control8d spike shift wiped out under opposite normals: dz=" + std::to_string(spike_z - z_lvl));
        std::cout << "control8d PASS: unbounded_st=" << max_st_unbounded
                  << " capped_st=" << max_st
                  << " spike_dz=" << (spike_z - z_lvl) << '\n';
    }
}

}  // namespace

int main() {
    try {
        TempDir tmp("all");
        test_control1_surface_nets();
        test_control2_multiturn_spiral();
        test_control3_sheet_lock(tmp.path);
        test_control4_fibre_aligned_slim();
        test_control5_extract_sheet_cli(tmp.path);
        test_control6_saddle_manifold();
        test_control7_high_aspect_and_stiff_slim();
        test_control8_whole_sheet_clean_lock(tmp.path);
        std::cout << "workflow-sheet_extract: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
