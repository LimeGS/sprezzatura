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

}  // namespace

int main() {
    try {
        TempDir tmp("all");
        test_control1_surface_nets();
        test_control2_multiturn_spiral();
        test_control3_sheet_lock(tmp.path);
        test_control4_fibre_aligned_slim();
        test_control5_extract_sheet_cli(tmp.path);
        std::cout << "workflow-sheet_extract: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
