#include "wf/arrays.hpp"
#include "../src/workflow/turn_metric.hpp"
#include "../src/workflow/material_fit.hpp"
#include "../src/workflow/recto_edges.hpp"
#include "wf/fetch.hpp"
#include "wf/json.hpp"
#include "wf/render.hpp"
#include "wf/sheet_extract.hpp"
#include "wf/chunk_index.hpp"
#include "../src/workflow/surface_amg.hpp"
#include "../src/workflow/surface_pool.hpp"
#include "../src/workflow/loop_spatial_grid.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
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

namespace wf::flow::sheet_detail {
bool build_outer_scaf_scaffold_for_test(const std::vector<std::size_t>& outer_loop_in,
                                        std::vector<std::array<double, 2>>& uv,
                                        std::vector<std::array<std::size_t, 3>>& out_tris,
                                        std::size_t& pinned_ring_beg_out);

bool ear_clip_polygon_2d_for_test(const std::vector<std::size_t>& poly_ccw,
                                  const std::vector<std::array<double, 2>>& uv,
                                  std::vector<std::array<std::size_t, 3>>& out_tris,
                                  std::size_t max_verts,
                                  bool prioritize_quality);
}  // namespace wf::flow::sheet_detail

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

// Audit physical principal directions independently of SLIM energy or iteration status.
void test_turn_metric() {
    namespace tm = wf::flow::turn_metric;
    const double co = std::cos(std::numbers::pi / 60.0), si = std::sin(std::numbers::pi / 60.0);
    tm::Stats rotated;
    tm::measure(rotated, {co, si, 0}, {-si, co, 0}, 1.0, 0.01, 0);
    check(rotated.passes() && rotated.peak < 1e-12, "rotated isometry marked singular");
    tm::Stats shear;
    tm::measure(shear, {1,0,0}, {0.04,1,0}, 1, 0.01, 1);
    check(!shear.passes() && shear.expansion > 0.02 && shear.compression > 0.019,
          "near-unit horizontal and vertical edges can hide shear");
    Grid grid;
    constexpr std::size_t h = 12, w = 267;
    grid.mask = {{h,w},std::vector<double>(h*w,1.0),"|b1"};
    grid.xyz = grid.normals = {{h,w,3},std::vector<double>(3*h*w),"<f8"};
    for (std::size_t i=0;i<h*w;++i) {
        grid.xyz.data[3*i]=double(i%w);
        grid.xyz.data[3*i+1]=double(i/w);
        grid.normals.data[3*i+2]=1;
    }
    const auto flat=grid;
    check(tm::refine(grid,1,{}).passed() && grid.xyz.data==flat.xyz.data,"plane changed");
    grid.xyz.data[3*(5*w+8)]+=0.22;
    grid.xyz.data[3*(5*w+261)]-=0.18;
    grid.mask.data[4*w+60]=0;
    const auto mask=grid.mask.data;
    {
        namespace mf = wf::flow::material_fit;
        auto material = grid;
        mf::solve(material, 1, {32, 0.05});
        const auto stats = tm::audit(material, 1, 0.01);
        check(stats.peak < 0.22 && stats.peak >= 0.11 && !stats.normal_disagreements,
              "material improvement or displacement budget");
        for (std::size_t j = 0; j < h*w; ++j) {
            const auto d = tm::diff(tm::xyz(material.xyz, j), tm::xyz(grid.xyz, j));
            check(tm::dot3(d, d) <= 0.002500000001, "material trust region escaped");
        }
        check(material.mask.data == grid.mask.data && material.normals.data == grid.normals.data,
              "fit changed mask or sample normals");
        auto paired_grid = grid;
        auto pair = grid.xyz;
        for (std::size_t j = 0; j < h*w; ++j) pair.data[3*j+2] += 2;
        const auto paired_report = tm::refine(paired_grid,1,{},&pair);
        check(paired_report.changed >= 2, "paired transport not exercised");
        for (std::size_t j = 0; j < h*w; ++j) {
            const auto d = tm::diff(tm::xyz(pair, j), tm::xyz(paired_grid.xyz, j));
            check(d[0] == 0 && d[1] == 0 && std::abs(d[2]-2)<1.e-10, "paired barycentric map drift");
        }
    }
    const auto result=tm::refine(grid,1,{});
    check(result.blocks>=2 && result.changed>=2 && result.after.triangles==2*((h-1)*(w-1)-4),
          "missing block boundary or hole");
    check(result.before.peak>0.2 && result.after.peak<0.01 && result.passed() &&
          grid.mask.data==mask && result.before.triangles==result.material.triangles,
          "failed to recover flat sheet on identical support");
    grid=flat;
    for (std::size_t i=0;i<h*w;++i) grid.xyz.data[3*i]+=1e9;
    const Geometry g{};
    check(tm::audit(grid,1,.01).passes() && tm::audit(grid,1,.01,&g).singular>0,
          "TIFXYZ must account for float32 quantization");
    grid=flat;
    for (std::size_t i=0;i<h*w;++i) grid.normals.data[3*i+2]=-1;
    check(!tm::audit(grid,1,.01).passes(),"opposed normal must fail strict audit");
    grid=flat;
    grid.xyz.data[3]=1e-14;
    const auto tiny=tm::refine(grid,1,{});
    check(!tiny.passed() && tiny.before.triangles==tiny.material.triangles,"near singular face dropped");
    grid.xyz.data[3]=0;
    const auto singular=tm::refine(grid,1,{});
    check(!singular.passed() && singular.material.singular>0,"collapsed face passed");
    std::fill(grid.mask.data.begin(),grid.mask.data.end(),0);
    check(!tm::refine(grid,1,{}).passed(),"empty raster passed");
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

    // Recto/verso SPZFIBR1 fibre locking test (Herculaneum scroll anatomy:
    // recto = inner written face with horizontal/circumferential H fibres, family == 1;
    // verso = outer back face with vertical/axial V fibres, family == 0).
    std::vector<FibrePolyline> lines;
    for (int i = 2; i < 34; i += 4) {
        const double coord = static_cast<double>(i) * sp;
        FibrePolyline fh;
        fh.family = 1;  // H (recto) at -20 um
        for (int j = 2; j < 34; j += 2) fh.points_um.push_back({static_cast<double>(j) * sp, coord, z0 - 20.0});
        lines.push_back(std::move(fh));
        FibrePolyline fv;
        fv.family = 0;  // V (verso) at +20 um
        for (int j = 2; j < 34; j += 2) fv.points_um.push_back({coord, static_cast<double>(j) * sp, z0 + 20.0});
        lines.push_back(std::move(fv));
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
    const auto rep_r = lock_mesh_to_sheet(surf_r.mesh, surf_r.normals, field, g, 1.0, ev_fib, sl_r);
    std::vector<double> r_z;
    for (const auto& v : surf_r.mesh.vertices) {
        if (v[0] > 40.0 && v[0] < 290.0 && v[1] > 40.0 && v[1] < 290.0) r_z.push_back(v[2] - z0);
    }
    const double med_r = percentile(r_z, 0.5);
    check(std::abs(med_r - (-20.0)) < 1.0, "recto (H) lock missed -20 um: " + std::to_string(med_r));
    check(rep_r.surface_side == "recto", "recto report surface_side mismatch");
    check(rep_r.hv_paired_vertices > 0 && std::abs(rep_r.hv_normal_offset_um_median - (-40.0)) < 2.0,
          "recto H-V offset mismatch: " + std::to_string(rep_r.hv_normal_offset_um_median));
    check(rep_r.side_orientation_status == "unassessed",
          "no-umbilicus side_orientation_status must be unassessed: " + rep_r.side_orientation_status);

    auto surf_v = extract_surface_nets(field, {}, g, 1.0);
    SheetLockOptions sl_v = sl;
    sl_v.surface_side = "verso";
    sl_v.fibre_weight = 4.0;
    const auto rep_v = lock_mesh_to_sheet(surf_v.mesh, surf_v.normals, field, g, 1.0, ev_fib, sl_v);
    std::vector<double> v_z;
    for (const auto& v : surf_v.mesh.vertices) {
        if (v[0] > 40.0 && v[0] < 290.0 && v[1] > 40.0 && v[1] < 290.0) v_z.push_back(v[2] - z0);
    }
    const double med_v = percentile(v_z, 0.5);
    check(std::abs(med_v - 20.0) < 1.0, "verso (V) lock missed +20 um: " + std::to_string(med_v));
    check(rep_v.surface_side == "verso", "verso report surface_side mismatch");

    // Verify mid (with CT weight 0) stays centered between H (-20 um) and V (+20 um)
    // and guard against any recto/verso swap regression.
    auto surf_m = extract_surface_nets(field, {}, g, 1.0);
    SheetLockOptions sl_m = sl;
    sl_m.surface_side = "mid";
    sl_m.ct_weight = 0.0;
    sl_m.fibre_weight = 4.0;
    (void)lock_mesh_to_sheet(surf_m.mesh, surf_m.normals, field, g, 1.0, ev_fib, sl_m);
    std::vector<double> m_z;
    for (const auto& v : surf_m.mesh.vertices) {
        if (v[0] > 40.0 && v[0] < 290.0 && v[1] > 40.0 && v[1] < 290.0) m_z.push_back(v[2] - z0);
    }
    const double med_m = percentile(m_z, 0.5);
    check(std::abs(med_m) < 1.0 && med_r < med_m - 15.0 && med_v > med_m + 15.0,
          "recto/verso anatomical ordering violated: recto=" + std::to_string(med_r) +
              " mid=" + std::to_string(med_m) + " verso=" + std::to_string(med_v));

    // Umbilicus orientation check on a vertical sheet (x = x0, normals along +X):
    // umbilicus at x = 0 means inward = -X, so H at x0 - 20 and V at x0 + 20 is "consistent",
    // whereas swapping H/V to x0 + 20 / x0 - 20 must report "inverted".
    {
        Array uf({nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8");
        const double x0 = 17.5 * sp;
        for (std::size_t z = 0; z < nz; ++z)
            for (std::size_t y = 0; y < ny; ++y)
                for (std::size_t x = 0; x < nx; ++x)
                    uf.data[(z * ny + y) * nx + x] = 1.0 + (static_cast<double>(x) * sp - x0) / pitch;
        TurnOptions topt;
        topt.umbilicus = {{0.0, 17.5 * sp, 0.0}, {0.0, 17.5 * sp, static_cast<double>(nz - 1) * sp}};
        topt.h = 1;
        auto make_u_fibs = [&](double dx_h, double dx_v) {
            std::vector<FibrePolyline> out;
            for (int i = 2; i < 34; i += 4) {
                const double c = static_cast<double>(i) * sp;
                FibrePolyline fh; fh.family = 1;
                for (int j = 2; j < 34; j += 2) fh.points_um.push_back({x0 + dx_h, static_cast<double>(j) * sp, c});
                out.push_back(std::move(fh));
                FibrePolyline fv; fv.family = 0;
                for (int j = 2; j < 34; j += 2) fv.points_um.push_back({x0 + dx_v, c, static_cast<double>(j) * sp});
                out.push_back(std::move(fv));
            }
            return out;
        };
        SheetLockOptions sl_u = sl;
        sl_u.surface_side = "recto";
        sl_u.ct_weight = 0.0;
        sl_u.fibre_weight = 4.0;
        SheetEvidence ev_cons;
        ev_cons.fibres = make_u_fibs(-20.0, +20.0);
        auto su_cons = extract_surface_nets(uf, {}, g, 1.0);
        const auto rep_cons = lock_mesh_to_sheet(su_cons.mesh, su_cons.normals, uf, g, 1.0, ev_cons, sl_u, topt);
        check(rep_cons.side_orientation_status == "consistent",
              "expected consistent umbilicus orientation, got: " + rep_cons.side_orientation_status);
        SheetEvidence ev_inv;
        ev_inv.fibres = make_u_fibs(+20.0, -20.0);
        auto su_inv = extract_surface_nets(uf, {}, g, 1.0);
        const auto rep_inv = lock_mesh_to_sheet(su_inv.mesh, su_inv.normals, uf, g, 1.0, ev_inv, sl_u, topt);
        check(rep_inv.side_orientation_status == "inverted",
              "expected inverted umbilicus orientation, got: " + rep_inv.side_orientation_status);
    }

    std::cout << "control3 PASS: p95_err=" << p95_err << " um mean_ct=" << mean_ct
              << " recto(H)=" << med_r << " mid=" << med_m << " verso(V)=" << med_v << '\n';
}

void test_control4_fibre_aligned_slim() {
    {
        // With no smoothing, an observed diagonal H must still map to U.
        Mesh sheet;
        sheet.vertices = {{0,0,0}, {10,0,0}, {10,0,10}, {0,0,10}};
        sheet.faces = {{0,1,2}, {0,2,3}};
        const std::vector<Vec> n(4, Vec{0,-1,0});
        FibreAlignOptions option;
        option.frame_smooth_passes = 0;
        option.fibre_search_radius_um = 20;
        const FibrePolyline diagonal{1, {{0,0,0}, {10,0,10}}};
        const auto direct = flatten_fibre_aligned(sheet, n, option, {diagonal});
        check(direct.h_faces == 2 && std::abs(sheet.uv[2][1] - sheet.uv[0][1]) < 1e-4,
              "zero smoothing must use raw H observations");
    }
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

    // A single family supplies weaker local orientation evidence. Keep the
    // positive-X crossing in the same mesh, with a locally stiffer metric.
    fa.adaptive_hv = true;
    fa.border_weight = 16;
    fa.umbilicus = {{30,15,0},{30,15,120}};
    const auto weighted = flatten_fibre_aligned(mesh, normals, fa, fibres);
    check(weighted.flipped_faces == 0 && weighted.border_faces > 0 &&
          weighted.border_faces < mesh.faces.size() && weighted.weight_sum > 0 &&
          weighted.weight_sum < fa.align_weight * double(mesh.faces.size()), "local H/V and boundary weights");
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

    // 8e) Stage-1 mesh_max_stretch guard + Stage-2 convex ridge s1_maj damping (Low #5).
    {
        // Part 1: Stage-1 flat mesh with sharp single-vertex +35 um CT spike.
        const double sp = 10.0;
        const std::size_t nz = 32, ny = 12, nx = 12;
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
                    const bool spike = (iy == 6 && ix == 6);
                    const double z_peak = spike ? (z_lvl + 35.0) : z_lvl;
                    const double d = z - z_peak;
                    ct.data[idx] = 200.0 * std::exp(-0.5 * (d / 8.0) * (d / 8.0));
                }
            }
        }
        auto run_stage1 = [&](double mesh_max_st) {
            Mesh m;
            std::vector<Vec> nrms;
            for (std::size_t r = 0; r < ny; ++r) {
                for (std::size_t c = 0; c < nx; ++c) {
                    m.vertices.push_back({static_cast<double>(c) * sp, static_cast<double>(r) * sp, z_lvl});
                    nrms.push_back({0.0, 0.0, 1.0});
                }
            }
            for (std::size_t r = 1; r < ny; ++r) {
                for (std::size_t c = 1; c < nx; ++c) {
                    const std::size_t a = (r - 1) * nx + c - 1;
                    const std::size_t b = (r - 1) * nx + c;
                    const std::size_t cc = r * nx + c;
                    const std::size_t d = r * nx + c - 1;
                    m.faces.push_back({a, b, cc});
                    m.faces.push_back({cc, d, a});
                }
            }
            const std::vector<Vec> p0 = m.vertices;
            SheetEvidence ev;
            ev.ct = &ct;
            ev.ct_geometry = g;
            SheetLockOptions sl;
            sl.max_shift_sheets = 0.45;
            sl.max_shift_um = 60.0;
            sl.ct_sigma_um = 8.0;
            sl.smoothness = 0.05;
            sl.pixel_lock = false;
            sl.anti_fold_min_cos = 0.0;
            sl.mesh_max_stretch = mesh_max_st;
            (void)lock_mesh_to_sheet(m, nrms, field, g, 1.0, ev, sl, std::nullopt, target_lvl);
            double max_rel = 1.0;
            for (const auto& f : m.faces) {
                const Vec q0 = p0[f[0]], q1 = p0[f[1]], q2 = p0[f[2]];
                const Vec c0 = m.vertices[f[0]], c1 = m.vertices[f[1]], c2 = m.vertices[f[2]];
                const Vec e1{q1[0] - q0[0], q1[1] - q0[1], q1[2] - q0[2]};
                const Vec e2{q2[0] - q0[0], q2[1] - q0[1], q2[2] - q0[2]};
                const double x1 = std::hypot(e1[0], std::hypot(e1[1], e1[2]));
                const Vec u0{e1[0] / x1, e1[1] / x1, e1[2] / x1};
                const Vec qn{e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
                const double qnl = std::hypot(qn[0], std::hypot(qn[1], qn[2]));
                const Vec n0{qn[0] / qnl, qn[1] / qnl, qn[2] / qnl};
                const Vec v0{n0[1] * u0[2] - n0[2] * u0[1], n0[2] * u0[0] - n0[0] * u0[2], n0[0] * u0[1] - n0[1] * u0[0]};
                const double x2 = e2[0] * u0[0] + e2[1] * u0[1] + e2[2] * u0[2];
                const double y2 = e2[0] * v0[0] + e2[1] * v0[1] + e2[2] * v0[2];
                const Vec d1{c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2]};
                const Vec d2{c2[0] - c0[0], c2[1] - c0[1], c2[2] - c0[2]};
                const Vec gu{d1[0] / x1, d1[1] / x1, d1[2] / x1};
                const Vec gv{(d2[0] - x2 * gu[0]) / y2, (d2[1] - x2 * gu[1]) / y2, (d2[2] - x2 * gu[2]) / y2};
                const double g00 = gu[0] * gu[0] + gu[1] * gu[1] + gu[2] * gu[2];
                const double g01 = gu[0] * gv[0] + gu[1] * gv[1] + gu[2] * gv[2];
                const double g11 = gv[0] * gv[0] + gv[1] * gv[1] + gv[2] * gv[2];
                const Vec cx{gu[1] * gv[2] - gu[2] * gv[1], gu[2] * gv[0] - gu[0] * gv[2], gu[0] * gv[1] - gu[1] * gv[0]};
                const double det_g = std::hypot(cx[0], std::hypot(cx[1], cx[2]));
                const double smaj = std::sqrt(std::max(0.0, 0.5 * (g00 + g11 + std::hypot(g00 - g11, 2.0 * g01))));
                const double smin = smaj > 1e-30 ? det_g / smaj : 0.0;
                const double st = std::max(smaj, smin > 1e-30 ? 1.0 / smin : 1e30);
                max_rel = std::max(max_rel, st);
            }
            return std::pair<double, double>{max_rel, m.vertices[6 * nx + 6][2] - z_lvl};
        };
        const auto [m_unb, m_dz_unb] = run_stage1(0.0);
        const auto [m_cap, m_dz_cap] = run_stage1(1.45);
        check(m_unb > 1.45, "control8e stage1 expected unbounded > 1.45, got " + std::to_string(m_unb));
        check(m_cap <= 1.45 + 1e-6, "control8e stage1 capped exceeded 1.45: " + std::to_string(m_cap));
        check(m_dz_cap > 5.0 && m_dz_unb > m_dz_cap,
              "control8e stage1 spike shift unexpected: unb=" + std::to_string(m_dz_unb) +
              " cap=" + std::to_string(m_dz_cap));

        // Part 2: Stage-2 convex curved cylinder (R=35 um) with uniform +25 um outward CT peak (Low #5).
        const double R = 35.0;
        const double csp = 10.0;
        const std::size_t cnz = 12, cny = 20, cnx = 20;
        const Geometry cg{{-100.0, -100.0, 0.0}, {csp, csp, csp}};
        const double c_pitch = 100.0;
        const double c_lvl = 0.0;
        Array cfield{{cnz, cny, cnx}, std::vector<double>(cnz * cny * cnx)};
        Array cct{{cnz, cny, cnx}, std::vector<double>(cnz * cny * cnx)};
        for (std::size_t iz = 0; iz < cnz; ++iz) {
            for (std::size_t iy = 0; iy < cny; ++iy) {
                const double y = cg.origin[1] + static_cast<double>(iy) * csp;
                for (std::size_t ix = 0; ix < cnx; ++ix) {
                    const double x = cg.origin[0] + static_cast<double>(ix) * csp;
                    const double rad = std::hypot(x, y);
                    const std::size_t idx = (iz * cny + iy) * cnx + ix;
                    cfield.data[idx] = (rad - R) / c_pitch;
                    const double d = rad - (R + 25.0);
                    cct.data[idx] = 200.0 * std::exp(-0.5 * (d / 8.0) * (d / 8.0));
                }
            }
        }
        auto run_convex = [&](double px_max_st) {
            const std::size_t gh = 8, gw = 12;
            Grid gr;
            gr.xyz = {{gh, gw, 3}, std::vector<double>(gh * gw * 3, 0.0), "<f8"};
            gr.normals = {{gh, gw, 3}, std::vector<double>(gh * gw * 3, 0.0), "<f8"};
            gr.mask = {{gh, gw}, std::vector<double>(gh * gw, 1.0), "|b1"};
            for (std::size_t r = 0; r < gh; ++r) {
                for (std::size_t c = 0; c < gw; ++c) {
                    const double th = -0.8 + static_cast<double>(c) * (csp / R);
                    const double z = 20.0 + static_cast<double>(r) * csp;
                    const std::size_t pid = r * gw + c;
                    gr.xyz.data[pid * 3 + 0] = R * std::cos(th);
                    gr.xyz.data[pid * 3 + 1] = R * std::sin(th);
                    gr.xyz.data[pid * 3 + 2] = z;
                    gr.normals.data[pid * 3 + 0] = std::cos(th);
                    gr.normals.data[pid * 3 + 1] = std::sin(th);
                    gr.normals.data[pid * 3 + 2] = 0.0;
                }
            }
            SheetEvidence ev;
            ev.ct = &cct;
            ev.ct_geometry = cg;
            SheetLockOptions sl;
            sl.max_shift_sheets = 0.35;
            sl.max_shift_um = 40.0;
            sl.ct_sigma_um = 8.0;
            sl.pixel_lock = true;
            sl.pixel_max_shift_um = 30.0;
            sl.pixel_smoothness = 0.05;
            sl.pixel_iterations = 24;
            sl.pixel_max_stretch = px_max_st;
            sl.anti_fold_min_cos = 0.35;
            SheetLockReport rep;
            refine_grid_to_sheet(gr, cfield, cg, 1.0, ev, sl, rep, std::nullopt, c_lvl, csp);
            double max_maj = 1.0, max_min_inv = 1.0, max_st = 1.0;
            for (std::size_t r = 1; r < gh; ++r) {
                for (std::size_t c = 1; c < gw; ++c) {
                    const std::size_t a = (r - 1) * gw + c - 1;
                    const std::size_t b = (r - 1) * gw + c;
                    const std::size_t cc = r * gw + c;
                    const std::size_t d = r * gw + c - 1;
                    auto chk = [&](std::size_t i0, std::size_t i1, std::size_t i2) {
                        const Vec p0{gr.xyz.data[i0 * 3 + 0], gr.xyz.data[i0 * 3 + 1], gr.xyz.data[i0 * 3 + 2]};
                        const Vec p1{gr.xyz.data[i1 * 3 + 0], gr.xyz.data[i1 * 3 + 1], gr.xyz.data[i1 * 3 + 2]};
                        const Vec p2{gr.xyz.data[i2 * 3 + 0], gr.xyz.data[i2 * 3 + 1], gr.xyz.data[i2 * 3 + 2]};
                        const Vec u{p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
                        const Vec v{p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]};
                        const Vec fn{u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
                        const double jac = std::hypot(fn[0], std::hypot(fn[1], fn[2]));
                        const double uu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
                        const double vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                        const double uv = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
                        const double maj = std::sqrt(0.5 * (uu + vv + std::hypot(uu - vv, 2.0 * uv)));
                        const double sm = maj / csp;
                        const double si = csp * maj / jac;
                        max_maj = std::max(max_maj, sm);
                        max_min_inv = std::max(max_min_inv, si);
                        max_st = std::max(max_st, std::max(sm, si));
                    };
                    chk(a, b, cc);
                    chk(cc, d, a);
                }
            }
            return std::array<double, 3>{max_maj, max_min_inv, max_st};
        };
        const auto cv_unb = run_convex(0.0);
        const auto cv_cap = run_convex(1.45);
        check(cv_unb[0] > 1.45 && cv_unb[1] <= 1.45,
              "control8e convex expected pure s_maj > 1.45: maj=" + std::to_string(cv_unb[0]) +
              " min_inv=" + std::to_string(cv_unb[1]));
        check(cv_cap[2] <= 1.45 + 1e-6,
              "control8e convex capped exceeded 1.45: " + std::to_string(cv_cap[2]));
        std::cout << "control8e PASS: stage1=" << m_unb << "->" << m_cap
                  << " (dz=" << m_dz_cap << ") convex_maj=" << cv_unb[0] << "->" << cv_cap[2] << '\n';
    }
}

void test_control9_amg_and_z_bands(const Path& dir) {
    // 9a) Parallel aggregation AMG symmetry, SPD, and direct-vs-AMG flattening parity.
    {
        const std::size_t rows = 24, cols = 60;
        const std::size_t nv = rows * cols;
        std::vector<std::array<std::size_t, 2>> edges;
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t c = 0; c < cols; ++c) {
                const std::size_t id = r * cols + c;
                if (c + 1 < cols) edges.push_back({id, id + 1});
                if (r + 1 < rows) edges.push_back({id, id + cols});
                if (r + 1 < rows && c + 1 < cols) edges.push_back({id, id + cols + 1});
            }
        }
        detail::SurfaceAggHierarchy hier;
        hier.build(nv, edges, 64);
        check(hier.num_levels() >= 2, "control9a expected >= 2 AMG levels");

        // Scalar SPD check + symmetry.
        detail::ScalarSurfaceAmg samg;
        samg.prepare(hier);
        std::vector<double> sv(hier.l0_nnz(), 0.0);
        for (std::size_t i = 0; i < nv; ++i) sv[hier.levels[0].diag_slot[i]] = 1.0;
        for (const auto& e : edges) {
            const double w = 2.0;
            sv[hier.levels[0].diag_slot[e[0]]] += w;
            sv[hier.levels[0].diag_slot[e[1]]] += w;
            sv[hier.l0_slot(e[0], e[1])] -= w;
            sv[hier.l0_slot(e[1], e[0])] -= w;
        }
        samg.update_values(sv);
        std::vector<double> u(nv), v(nv), Mu(nv), Mv(nv), rhs(nv), x(nv);
        for (std::size_t i = 0; i < nv; ++i) {
            u[i] = std::sin(0.13 * static_cast<double>(i) + 0.5);
            v[i] = std::cos(0.17 * static_cast<double>(i) - 0.3);
            rhs[i] = std::sin(0.07 * static_cast<double>(i));
        }
        samg.apply_precond(u, Mu);
        samg.apply_precond(v, Mv);
        double uMv = 0.0, vMu = 0.0, uMu = 0.0;
        for (std::size_t i = 0; i < nv; ++i) {
            uMv += u[i] * Mv[i];
            vMu += v[i] * Mu[i];
            uMu += u[i] * Mu[i];
        }
        const double sym_s = std::abs(uMv - vMu) / std::max({std::abs(uMv), std::abs(vMu), 1.0});
        check(sym_s < 1e-12 && uMu > 0.0, "control9a scalar AMG symmetry/SPD failed: " + std::to_string(sym_s));
        const std::size_t s_iters = samg.solve(rhs, x, 1e-10, 400);
        check(s_iters < 100, "control9a scalar AMG took too many iters: " + std::to_string(s_iters));

        // Block 2x2 SPD check + symmetry.
        detail::Block2x2SurfaceAmg bamg;
        bamg.prepare(hier);
        std::vector<detail::Sym2> bv(hier.l0_nnz());
        for (std::size_t i = 0; i < nv; ++i) bv[hier.levels[0].diag_slot[i]] = {1.0, 0.1, 1.2};
        for (const auto& e : edges) {
            bv[hier.levels[0].diag_slot[e[0]]].xx += 2.0;
            bv[hier.levels[0].diag_slot[e[0]]].xy += 0.25;
            bv[hier.levels[0].diag_slot[e[0]]].yy += 2.5;
            bv[hier.levels[0].diag_slot[e[1]]].xx += 2.0;
            bv[hier.levels[0].diag_slot[e[1]]].xy += 0.25;
            bv[hier.levels[0].diag_slot[e[1]]].yy += 2.5;
            auto add_off = [&](std::size_t r, std::size_t c) {
                const std::size_t s = hier.l0_slot(r, c);
                bv[s].xx -= 2.0;
                bv[s].xy -= 0.25;
                bv[s].yy -= 2.5;
            };
            add_off(e[0], e[1]);
            add_off(e[1], e[0]);
        }
        bamg.update_values(bv);
        std::vector<std::array<double, 2>> bu(nv), bv2(nv), bMu(nv), bMv(nv), brhs(nv), bx(nv);
        for (std::size_t i = 0; i < nv; ++i) {
            bu[i] = {u[i], v[i]};
            bv2[i] = {v[i], -u[i]};
            brhs[i] = {rhs[i], u[i]};
        }
        bamg.apply_precond(bu, bMu);
        bamg.apply_precond(bv2, bMv);
        double buMv = 0.0, bvMu = 0.0, buMu = 0.0;
        for (std::size_t i = 0; i < nv; ++i) {
            buMv += bu[i][0] * bMv[i][0] + bu[i][1] * bMv[i][1];
            bvMu += bv2[i][0] * bMu[i][0] + bv2[i][1] * bMu[i][1];
            buMu += bu[i][0] * bMu[i][0] + bu[i][1] * bMu[i][1];
        }
        const double sym_b = std::abs(buMv - bvMu) / std::max({std::abs(buMv), std::abs(bvMu), 1.0});
        check(sym_b < 1e-12 && buMu > 0.0, "control9a block AMG symmetry/SPD failed: " + std::to_string(sym_b));
        const std::size_t b_iters = bamg.solve(brhs, bx, 1e-9, 400);
        check(b_iters < 100, "control9a block AMG took too many iters: " + std::to_string(b_iters));

        // Direct vs AMG flatten_fibre_aligned parity on a curved cylindrical patch.
        auto make_cyl = [&]() {
            Mesh m;
            std::vector<Vec> ns;
            const std::size_t nr = 18, nc = 28;
            const double R = 160.0;
            for (std::size_t r = 0; r < nr; ++r) {
                for (std::size_t c = 0; c < nc; ++c) {
                    const double th = -0.6 + 0.05 * static_cast<double>(c);
                    const double z = static_cast<double>(r) * 8.0;
                    m.vertices.push_back({R * std::cos(th), R * std::sin(th), z});
                    ns.push_back({std::cos(th), std::sin(th), 0.0});
                }
            }
            for (std::size_t r = 1; r < nr; ++r) {
                for (std::size_t c = 1; c < nc; ++c) {
                    const std::size_t a = (r - 1) * nc + c - 1;
                    const std::size_t b = (r - 1) * nc + c;
                    const std::size_t cc = r * nc + c;
                    const std::size_t d = r * nc + c - 1;
                    m.faces.push_back({a, b, cc});
                    m.faces.push_back({cc, d, a});
                }
            }
            return std::pair<Mesh, std::vector<Vec>>{std::move(m), std::move(ns)};
        };
        auto [md, nd] = make_cyl();
        auto [ma, na] = make_cyl();
        FibreAlignOptions fd; fd.solver = "direct";
        FibreAlignOptions fa; fa.solver = "amg";
        const auto rd = flatten_fibre_aligned(md, nd, fd);
        const auto ra = flatten_fibre_aligned(ma, na, fa);
        check(ra.flipped_faces == 0 && ra.converged, "control9a AMG flatten flipped or unconverged");
        check(std::abs(ra.stretch_p95 - rd.stretch_p95) < 0.01,
              "control9a AMG vs direct stretch_p95 mismatch: amg=" + std::to_string(ra.stretch_p95) +
              " dir=" + std::to_string(rd.stretch_p95));
        std::cout << "control9a PASS: levels=" << hier.num_levels()
                  << " sym_s=" << sym_s << " s_it=" << s_iters
                  << " sym_b=" << sym_b << " b_it=" << b_iters
                  << " amg_st95=" << ra.stretch_p95 << " dir_st95=" << rd.stretch_p95 << '\n';
    }

    // 9b) Overlapping Z-band extraction and stitching via extract_sheet with z_range.
    {
        const Path sub = dir / "zbands_test";
        fs::create_directories(sub);
        const std::size_t nz = 64, ny = 36, nx = 36;
        const double sp = 10.0;
        const double R = 110.0;
        Array field{{nz, ny, nx}, std::vector<double>(nz * ny * nx)};
        for (std::size_t iz = 0; iz < nz; ++iz) {
            for (std::size_t iy = 0; iy < ny; ++iy) {
                const double y = -50.0 + static_cast<double>(iy) * sp;
                for (std::size_t ix = 0; ix < nx; ++ix) {
                    const double x = -50.0 + static_cast<double>(ix) * sp;
                    const double rad = std::hypot(x, y);
                    field.data[(iz * ny + iy) * nx + ix] = (rad - R) / 100.0;
                }
            }
        }
        save_array(sub / "field.npy", field);
        const Path cfg_path = sub / "cfg.json";
        std::ofstream(cfg_path) << R"({
  "schema": "sprezzatura-sheet-extract-v1",
  "field": "field.npy",
  "grid": {"origin_xyz": [-50.0, -50.0, 0.0], "spacing_xyz": [10.0, 10.0, 10.0]},
  "sheet_step": 1.0,
  "level": 0.0,
  "z_range": [4, 60],
  "z_band_planes": 24,
  "z_overlap_planes": 8,
  "pitch_um": 10.0,
  "sheet_lock": false
})";
        const Path out_dir = sub / "out";
        const Json rec = parse_json(extract_sheet(cfg_path, out_dir));
        check(rec.has("z_bands") && rec.at("z_bands").array().size() == 3,
              "control9b expected 3 z_bands");
        double max_seam_p95 = 0.0;
        for (std::size_t bi = 0; bi < rec.at("z_bands").array().size(); ++bi) {
            const auto& bo = rec.at("z_bands").array()[bi];
            check(bo.at("converged").boolean(), "control9b band did not converge");
            check(bo.at("flipped_faces").size_value() == 0, "control9b band had flipped faces");
            if (bi > 0) {
                const double sp95 = bo.at("seam_err_um_p95").number();
                max_seam_p95 = std::max(max_seam_p95, sp95);
                check(sp95 < 2.5, "control9b seam p95 too high: " + std::to_string(sp95));
            }
        }
        const Array xyz = load_array(out_dir / "xyz.npy");
        const Array nrm = load_array(out_dir / "normals.npy");
        const Array msk = load_array(out_dir / "mask.npy");
        const std::size_t h = msk.shape[0], w = msk.shape[1];
        double max_st = 1.0;
        std::size_t align_neg = 0;
        int orient = 0;
        for (std::size_t r = 1; r < h; ++r) {
            for (std::size_t c = 1; c < w; ++c) {
                const std::size_t a = (r - 1) * w + c - 1;
                const std::size_t b = (r - 1) * w + c;
                const std::size_t cc = r * w + c;
                const std::size_t d = r * w + c - 1;
                auto chk = [&](std::size_t i0, std::size_t i1, std::size_t i2) {
                    const Vec p0{xyz.data[i0 * 3 + 0], xyz.data[i0 * 3 + 1], xyz.data[i0 * 3 + 2]};
                    const Vec p1{xyz.data[i1 * 3 + 0], xyz.data[i1 * 3 + 1], xyz.data[i1 * 3 + 2]};
                    const Vec p2{xyz.data[i2 * 3 + 0], xyz.data[i2 * 3 + 1], xyz.data[i2 * 3 + 2]};
                    const Vec u{p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
                    const Vec v{p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]};
                    const Vec fn{u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
                    const double jac = std::hypot(fn[0], std::hypot(fn[1], fn[2]));
                    check(jac > 0.0 && std::isfinite(jac), "control9b degenerate stitched tri");
                    const double uu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
                    const double vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                    const double uv = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
                    const double maj = std::sqrt(0.5 * (uu + vv + std::hypot(uu - vv, 2.0 * uv)));
                    max_st = std::max(max_st, std::max(maj / sp, sp * maj / jac));
                    for (std::size_t q : {i0, i1, i2}) {
                        const double al = (nrm.data[q * 3 + 0] * fn[0] +
                                           nrm.data[q * 3 + 1] * fn[1] +
                                           nrm.data[q * 3 + 2] * fn[2]) / jac;
                        if (!orient) orient = al > 0.0 ? 1 : -1;
                        if (!(orient * al > 0.0)) ++align_neg;
                    }
                };
                if (msk.data[a] > 0.0 && msk.data[cc] > 0.0) {
                    if (msk.data[b] > 0.0) chk(a, b, cc);
                    if (msk.data[d] > 0.0) chk(cc, d, a);
                } else if (msk.data[b] > 0.0 && msk.data[d] > 0.0) {
                    if (msk.data[a] > 0.0) chk(d, a, b);
                    if (msk.data[cc] > 0.0) chk(b, cc, d);
                }
            }
        }
        check(align_neg == 0, "control9b stitched align_neg=" + std::to_string(align_neg));
        check(max_st <= 1.45, "control9b stitched max_grid_stretch=" + std::to_string(max_st));
        std::cout << "control9b PASS: bands=3 grid=" << h << "x" << w
                  << " seam_p95_um=" << max_seam_p95 << " max_st=" << max_st << '\n';
    }

    // 9c) Closed 360-degree wavy cylinder with independent per-band seam cut & non-rigid drift.
    {
        const Path sub = dir / "zbands_ring_test";
        fs::create_directories(sub);
        const std::size_t nz = 64, ny = 48, nx = 48;
        const double sp = 10.0;
        const double cx = 0.5 * static_cast<double>(nx - 1) * sp;
        const double cy = 0.5 * static_cast<double>(ny - 1) * sp;
        Array field{{nz, ny, nx}, std::vector<double>(nz * ny * nx)};
        for (std::size_t iz = 0; iz < nz; ++iz) {
            const double z = static_cast<double>(iz) * sp;
            for (std::size_t iy = 0; iy < ny; ++iy) {
                const double y = static_cast<double>(iy) * sp - cy;
                for (std::size_t ix = 0; ix < nx; ++ix) {
                    const double x = static_cast<double>(ix) * sp - cx;
                    const double rad = std::hypot(x, y);
                    const double th = std::atan2(y, x);
                    const double target_r = 180.0 + 18.0 * std::sin(2.0 * th) + 8.0 * std::cos(3.0 * th + 0.04 * z);
                    field.data[(iz * ny + iy) * nx + ix] = (rad - target_r) / 100.0;
                }
            }
        }
        save_array(sub / "field.npy", field);
        const Path cfg_path = sub / "cfg.json";
        std::ofstream(cfg_path) << R"({
  "schema": "sprezzatura-sheet-extract-v1",
  "field": "field.npy",
  "grid": {"origin_xyz": [0.0, 0.0, 0.0], "spacing_xyz": [10.0, 10.0, 10.0]},
  "sheet_step": 1.0,
  "level": 0.0,
  "z_range": [4, 60],
  "z_band_planes": 24,
  "z_overlap_planes": 8,
  "pitch_um": 10.0,
  "sheet_lock": false
})";
        const Path out_dir = sub / "out";
        const Json rec = parse_json(extract_sheet(cfg_path, out_dir));
        check(rec.has("z_bands") && rec.at("z_bands").array().size() == 3,
              "control9c expected 3 z_bands");
        double max_seam_p95 = 0.0;
        std::size_t total_outliers = 0, total_chasm_skipped = 0;
        for (std::size_t bi = 0; bi < rec.at("z_bands").array().size(); ++bi) {
            const auto& bo = rec.at("z_bands").array()[bi];
            check(bo.at("converged").boolean(), "control9c band did not converge");
            check(bo.at("flipped_faces").size_value() == 0, "control9c band had flipped faces");
            check(bo.has("seam_outliers") && bo.has("seam_chasm_skipped"),
                  "control9c missing seam diagnostic fields");
            total_outliers += bo.at("seam_outliers").size_value();
            total_chasm_skipped += bo.at("seam_chasm_skipped").size_value();
            if (bi > 0) {
                const double sp95 = bo.at("seam_err_um_p95").number();
                max_seam_p95 = std::max(max_seam_p95, sp95);
                check(sp95 < 10.0, "control9c seam p95 too high: " + std::to_string(sp95));
            }
        }
        const Array xyz = load_array(out_dir / "xyz.npy");
        const Array nrm = load_array(out_dir / "normals.npy");
        const Array msk = load_array(out_dir / "mask.npy");
        const std::size_t h = msk.shape[0], w = msk.shape[1];
        std::size_t covered = 0;
        for (double m : msk.data) if (m > 0.0) ++covered;
        // Expected circumference ~ 2*pi*180 = 1131 um (~113 px), height ~ 560 um (~56 px) -> ~6300 px.
        const std::size_t expected_px = static_cast<std::size_t>(std::llround((2.0 * kPi * 180.0 / sp) * (56.0)));
        check(covered >= expected_px * 4 / 5,
              "control9c coverage too low: " + std::to_string(covered) + " < 80% of " + std::to_string(expected_px));
        double max_st = 1.0;
        std::size_t align_neg = 0;
        int orient = 0;
        for (std::size_t r = 1; r < h; ++r) {
            for (std::size_t c = 1; c < w; ++c) {
                const std::size_t a = (r - 1) * w + c - 1;
                const std::size_t b = (r - 1) * w + c;
                const std::size_t cc = r * w + c;
                const std::size_t d = r * w + c - 1;
                auto chk = [&](std::size_t i0, std::size_t i1, std::size_t i2) {
                    const Vec p0{xyz.data[i0 * 3 + 0], xyz.data[i0 * 3 + 1], xyz.data[i0 * 3 + 2]};
                    const Vec p1{xyz.data[i1 * 3 + 0], xyz.data[i1 * 3 + 1], xyz.data[i1 * 3 + 2]};
                    const Vec p2{xyz.data[i2 * 3 + 0], xyz.data[i2 * 3 + 1], xyz.data[i2 * 3 + 2]};
                    const Vec u{p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
                    const Vec v{p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]};
                    const Vec fn{u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
                    const double jac = std::hypot(fn[0], std::hypot(fn[1], fn[2]));
                    check(jac > 0.0 && std::isfinite(jac), "control9c degenerate stitched tri");
                    const double uu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
                    const double vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                    const double uv = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
                    const double maj = std::sqrt(0.5 * (uu + vv + std::hypot(uu - vv, 2.0 * uv)));
                    max_st = std::max(max_st, std::max(maj / sp, sp * maj / jac));
                    for (std::size_t q : {i0, i1, i2}) {
                        const double al = (nrm.data[q * 3 + 0] * fn[0] +
                                           nrm.data[q * 3 + 1] * fn[1] +
                                           nrm.data[q * 3 + 2] * fn[2]) / jac;
                        if (!orient) orient = al > 0.0 ? 1 : -1;
                        if (!(orient * al > 0.0)) ++align_neg;
                    }
                };
                if (msk.data[a] > 0.0 && msk.data[cc] > 0.0) {
                    if (msk.data[b] > 0.0) chk(a, b, cc);
                    if (msk.data[d] > 0.0) chk(cc, d, a);
                } else if (msk.data[b] > 0.0 && msk.data[d] > 0.0) {
                    if (msk.data[a] > 0.0) chk(d, a, b);
                    if (msk.data[cc] > 0.0) chk(b, cc, d);
                }
            }
        }
        check(align_neg == 0, "control9c stitched align_neg=" + std::to_string(align_neg));
        check(max_st <= 1.45, "control9c stitched max_grid_stretch=" + std::to_string(max_st));
        std::cout << "control9c PASS: bands=3 grid=" << h << "x" << w
                  << " covered=" << covered << " outliers=" << total_outliers
                  << " chasm_skip=" << total_chasm_skipped
                  << " seam_p95_um=" << max_seam_p95 << " max_st=" << max_st << '\n';
    }
}

void test_control10_hole_capped_and_handle_cut() {
    auto compute_v_normals = [](const Mesh& m) {
        std::vector<Vec> nrm(m.vertices.size(), {0.0, 0.0, 0.0});
        for (const auto& f : m.faces) {
            const Vec& p0 = m.vertices[f[0]];
            const Vec& p1 = m.vertices[f[1]];
            const Vec& p2 = m.vertices[f[2]];
            const Vec e1{p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
            const Vec e2{p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
            const Vec fn{e1[1] * e2[2] - e1[2] * e2[1],
                         e1[2] * e2[0] - e1[0] * e2[2],
                         e1[0] * e2[1] - e1[1] * e2[0]};
            for (int k = 0; k < 3; ++k) {
                nrm[f[k]][0] += fn[0];
                nrm[f[k]][1] += fn[1];
                nrm[f[k]][2] += fn[2];
            }
        }
        for (auto& n : nrm) {
            const double ln = std::hypot(n[0], std::hypot(n[1], n[2]));
            if (ln > 1e-24) { n[0] /= ln; n[1] /= ln; n[2] /= ln; }
            else n = {0.0, 0.0, 1.0};
        }
        return nrm;
    };

    // 10a) Genus-0 sheet with 3 internal holes: (i) moderate bump stays uncut on Tier-1 Poisson;
    // (ii) sharp S-fold overhang forces Tier-2 hole-capped convex-lens Tutte + virtual hole-cap scaffold SLIM.
    for (int mode = 0; mode < 2; ++mode) {
        const std::size_t nx = 36, ny = 36;
        const double sp = 10.0;
        Mesh m;
        m.vertices.reserve(nx * ny);
        for (std::size_t iy = 0; iy < ny; ++iy) {
            for (std::size_t ix = 0; ix < nx; ++ix) {
                const double x0 = static_cast<double>(ix) * sp;
                const double y0 = static_cast<double>(iy) * sp;
                const double dx = x0 - 175.0;
                const double dy = y0 - 175.0;
                const double env = std::exp(-(dx * dx + dy * dy) / (2.0 * 18.0 * 18.0));
                const double x = (mode == 0)
                                     ? (x0 + 26.0 * std::sin(dx / 9.0) * env)
                                     : (x0 + (iy == 18 ? 45.0 : 0.0) * std::sin(dx / 8.0) * env);
                const double z = (mode == 0 ? 38.0 : (iy == 18 ? 55.0 : 4.0)) * env;
                m.vertices.push_back({x, z, y0});
            }
        }
        auto is_hole_cell = [](std::size_t ix, std::size_t iy) {
            if (ix >= 6 && ix <= 9 && iy >= 6 && iy <= 9) return true;
            if (ix >= 24 && ix <= 27 && iy >= 8 && iy <= 11) return true;
            if (ix >= 10 && ix <= 13 && iy >= 24 && iy <= 27) return true;
            return false;
        };
        for (std::size_t iy = 0; iy + 1 < ny; ++iy) {
            for (std::size_t ix = 0; ix + 1 < nx; ++ix) {
                if (is_hole_cell(ix, iy)) continue;
                const std::size_t a = iy * nx + ix;
                const std::size_t b = iy * nx + ix + 1;
                const std::size_t c = (iy + 1) * nx + ix + 1;
                const std::size_t d = (iy + 1) * nx + ix;
                m.faces.push_back({a, b, c});
                m.faces.push_back({a, c, d});
            }
        }
        std::vector<std::size_t> remap(m.vertices.size(), std::numeric_limits<std::size_t>::max());
        Mesh compact;
        for (const auto& f : m.faces) {
            std::array<std::size_t, 3> nf{};
            for (int k = 0; k < 3; ++k) {
                if (remap[f[k]] == std::numeric_limits<std::size_t>::max()) {
                    remap[f[k]] = compact.vertices.size();
                    compact.vertices.push_back(m.vertices[f[k]]);
                }
                nf[k] = remap[f[k]];
            }
            compact.faces.push_back(nf);
        }
        const std::size_t orig_nv = compact.vertices.size();
        const auto normals = compute_v_normals(compact);
        FibreAlignOptions fa;
        fa.iterations = 80;
        const auto rep = flatten_fibre_aligned(compact, normals, fa);
        check(rep.components == 1, "control10a expected 1 component, got " + std::to_string(rep.components));
        check(rep.flipped_faces == 0, "control10a flipped faces: " + std::to_string(rep.flipped_faces));
        check(compact.vertices.size() == orig_nv,
              "control10a should not duplicate vertices with slit cuts: got " +
                  std::to_string(compact.vertices.size()) + " vs " + std::to_string(orig_nv));
        if (mode == 0) {
            check(rep.used_poisson_seed, "control10a(mild) expected Tier-1 Poisson");
        } else {
            check(!rep.used_poisson_seed, "control10a(overhang) expected Tier-2 hole-capped Tutte + scaffold");
        }
        check(rep.stretch_p95 < 0.35, "control10a stretch_p95 too high: " + std::to_string(rep.stretch_p95));
        const Grid g = rasterize_smooth_grid(compact, normals, sp);
        check(g.mask.shape.size() == 2 && g.mask.shape[0] > 10 && g.mask.shape[1] > 10,
              "control10a raster dimensions invalid");
        std::cout << "control10a[" << mode << "] PASS: comps=" << rep.components
                  << " verts=" << compact.vertices.size()
                  << " used_poisson=" << rep.used_poisson_seed
                  << " stretch_p95=" << rep.stretch_p95 << '\n';
    }

    // 10b) Genus-1 sheet (localized 1-cell arch/handle + internal hole): Erickson-Whittlesey
    // handle-only cutting reduces genus 1 -> 0 with minimal local cut and flattens as 1 chart.
    {
        const std::size_t nx = 24, ny = 24;
        const double sp = 10.0;
        Mesh m;
        for (std::size_t iy = 0; iy < ny; ++iy) {
            for (std::size_t ix = 0; ix < nx; ++ix) {
                m.vertices.push_back({static_cast<double>(ix) * sp, 0.0, static_cast<double>(iy) * sp});
            }
        }
        // Cut two 1x1 openings at (8,11) and (14,11) plus an unrelated internal hole at (18,5..6).
        for (std::size_t iy = 0; iy + 1 < ny; ++iy) {
            for (std::size_t ix = 0; ix + 1 < nx; ++ix) {
                if ((ix == 8 && iy == 11) || (ix == 14 && iy == 11)) continue;
                if (ix >= 18 && ix <= 19 && iy >= 5 && iy <= 6) continue;
                const std::size_t a = iy * nx + ix;
                const std::size_t b = iy * nx + ix + 1;
                const std::size_t c = (iy + 1) * nx + ix + 1;
                const std::size_t d = (iy + 1) * nx + ix;
                m.faces.push_back({a, b, c});
                m.faces.push_back({a, c, d});
            }
        }
        // Build a 4-sided tubular arch bridging the two 1x1 openings (8,11) and (14,11) in +Y.
        // Base ring A (CCW from inside opening): a0=(8,11), a1=(9,11), a2=(9,12), a3=(8,12).
        // Base ring B: b0=(14,11), b1=(15,11), b2=(15,12), b3=(14,12).
        // Opening A has boundary half-edges a0->a3->a2->a1->a0 in m; tube must match reverse a0->a1->a2->a3.
        // Opening B has boundary half-edges b0->b3->b2->b1->b0 in m; tube matches reverse b0->b1->b2->b3.
        auto vid = [&](std::size_t ix, std::size_t iy) { return iy * nx + ix; };
        const std::array<std::size_t, 4> ringA{vid(8, 11), vid(9, 11), vid(9, 12), vid(8, 12)};
        const std::array<std::size_t, 4> ringB{vid(15, 11), vid(14, 11), vid(14, 12), vid(15, 12)};
        // Mid arch ring above y = +25 um connecting A to B smoothly without self-intersection.
        const std::size_t m_base = m.vertices.size();
        m.vertices.push_back({115.0, 22.0, 110.0});
        m.vertices.push_back({115.0, 12.0, 110.0});
        m.vertices.push_back({115.0, 12.0, 120.0});
        m.vertices.push_back({115.0, 22.0, 120.0});
        const std::array<std::size_t, 4> ringM{m_base, m_base + 1, m_base + 2, m_base + 3};
        for (int k = 0; k < 4; ++k) {
            const int kn = (k + 1) % 4;
            // Ring A -> Ring M (oriented consistently with opening A: edge ringA[k] -> ringA[kn])
            m.faces.push_back({ringA[k], ringA[kn], ringM[kn]});
            m.faces.push_back({ringA[k], ringM[kn], ringM[k]});
            // Ring M -> Ring B (oriented consistently with opening B: edge ringB[kn] -> ringB[k])
            m.faces.push_back({ringM[k], ringM[kn], ringB[kn]});
            m.faces.push_back({ringM[k], ringB[kn], ringB[k]});
        }
        // Compact unused vertices.
        std::vector<std::size_t> remap(m.vertices.size(), std::numeric_limits<std::size_t>::max());
        Mesh compact;
        for (const auto& f : m.faces) {
            std::array<std::size_t, 3> nf{};
            for (int k = 0; k < 3; ++k) {
                if (remap[f[k]] == std::numeric_limits<std::size_t>::max()) {
                    remap[f[k]] = compact.vertices.size();
                    compact.vertices.push_back(m.vertices[f[k]]);
                }
                nf[k] = remap[f[k]];
            }
            compact.faces.push_back(nf);
        }
        const std::size_t orig_nv = compact.vertices.size();
        const auto normals = compute_v_normals(compact);
        FibreAlignOptions fa;
        fa.iterations = 60;
        const auto rep = flatten_fibre_aligned(compact, normals, fa);
        check(rep.components == 1, "control10b expected 1 component, got " + std::to_string(rep.components));
        check(rep.flipped_faces == 0, "control10b flipped faces: " + std::to_string(rep.flipped_faces));
        check(compact.vertices.size() <= orig_nv + 20,
              "control10b cut duplicated too many vertices: +" +
                  std::to_string(compact.vertices.size() - orig_nv));
        for (const auto& uv : compact.uv) {
            check(std::isfinite(uv[0]) && std::isfinite(uv[1]), "control10b nonfinite UV");
        }
        std::cout << "control10b PASS: comps=" << rep.components
                  << " added_verts=" << (compact.vertices.size() - orig_nv)
                  << " stretch_p95=" << rep.stretch_p95 << '\n';
    }

    // 10c) Raster crack-bridge pruning: two strips separated by a sub-pixel UV gap whose
    // adjacent pixels would bridge with inverted normal alignment get cleanly unmasked without
    // leaving orphaned pixels, while interior folds and oppositely oriented secondary charts are preserved.
    {
        Mesh m;
        // Strip A: u in [0, 40], v in [0, 40], flat at z = 0, normal +Z (x=u, y=v, z=0).
        // Strip B: u in [45, 85], v in [0, 40], x in [-20, 20] so bridging the UV gap (40..45) reverses dx/du < 0.
        const double sp = 10.0;
        auto add_quad = [&](double u0, double v0, double u1, double v1, double x0, double x1) {
            const std::size_t b = m.vertices.size();
            m.vertices.push_back({x0, v0, 0.0}); m.uv.push_back({u0, v0});
            m.vertices.push_back({x1, v0, 0.0}); m.uv.push_back({u1, v0});
            m.vertices.push_back({x1, v1, 0.0}); m.uv.push_back({u1, v1});
            m.vertices.push_back({x0, v1, 0.0}); m.uv.push_back({u0, v1});
            m.faces.push_back({b, b + 1, b + 2});
            m.faces.push_back({b, b + 2, b + 3});
        };
        add_quad(0.0, 0.0, 40.0, 40.0, 0.0, 40.0);
        add_quad(45.0, 0.0, 85.0, 40.0, -20.0, 20.0);
        std::vector<Vec> normals(m.vertices.size(), {0.0, 0.0, 1.0});
        const Grid g = rasterize_smooth_grid(m, normals, sp);
        const std::size_t h = g.mask.shape[0], w = g.mask.shape[1];
        std::vector<std::uint8_t> in_tri(h * w, 0);
        std::size_t neg = 0, good = 0;
        for (std::size_t r = 1; r < h; ++r) {
            for (std::size_t c = 1; c < w; ++c) {
                const std::size_t a = (r - 1) * w + c - 1;
                const std::size_t b = (r - 1) * w + c;
                const std::size_t cc = r * w + c;
                const std::size_t d = r * w + c - 1;
                auto chk = [&](std::size_t i0, std::size_t i1, std::size_t i2) {
                    in_tri[i0] = in_tri[i1] = in_tri[i2] = 1;
                    const Vec p0{g.xyz.data[i0 * 3], g.xyz.data[i0 * 3 + 1], g.xyz.data[i0 * 3 + 2]};
                    const Vec p1{g.xyz.data[i1 * 3], g.xyz.data[i1 * 3 + 1], g.xyz.data[i1 * 3 + 2]};
                    const Vec p2{g.xyz.data[i2 * 3], g.xyz.data[i2 * 3 + 1], g.xyz.data[i2 * 3 + 2]};
                    const Vec u{p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
                    const Vec v{p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]};
                    const double nz = u[0] * v[1] - u[1] * v[0];
                    if (nz <= 0.0) ++neg;
                    else ++good;
                };
                if (g.mask.data[a] > 0.0 && g.mask.data[cc] > 0.0) {
                    if (g.mask.data[b] > 0.0) chk(a, b, cc);
                    if (g.mask.data[d] > 0.0) chk(cc, d, a);
                } else if (g.mask.data[b] > 0.0 && g.mask.data[d] > 0.0) {
                    if (g.mask.data[a] > 0.0) chk(d, a, b);
                    if (g.mask.data[cc] > 0.0) chk(b, cc, d);
                }
            }
        }
        std::size_t orphans = 0;
        for (std::size_t pid = 0; pid < h * w; ++pid) {
            if (g.mask.data[pid] > 0.0 && !in_tri[pid]) ++orphans;
        }
        check(neg == 0, "control10c expected 0 inverted crack-bridge tris, got " + std::to_string(neg));
        check(orphans == 0, "control10c left orphaned covered pixels: " + std::to_string(orphans));
        check(good >= 20, "control10c pruned too many valid tris: " + std::to_string(good));

        // Negative test 1: continuous interior fold (no UV gap) must NOT be erased by pruning.
        {
            const std::size_t nx = 9, ny = 9;
            Mesh mf;
            for (std::size_t iy = 0; iy < ny; ++iy) {
                for (std::size_t ix = 0; ix < nx; ++ix) {
                    double x = static_cast<double>(ix) * sp;
                    if (ix == 4 && iy == 4) x -= 25.0;  // genuine interior fold in 3D with continuous UV
                    mf.vertices.push_back({x, static_cast<double>(iy) * sp, 0.0});
                    mf.uv.push_back({static_cast<double>(ix) * sp, static_cast<double>(iy) * sp});
                }
            }
            for (std::size_t iy = 0; iy + 1 < ny; ++iy) {
                for (std::size_t ix = 0; ix + 1 < nx; ++ix) {
                    const std::size_t a = iy * nx + ix;
                    mf.faces.push_back({a, a + 1, a + nx + 1});
                    mf.faces.push_back({a, a + nx + 1, a + nx});
                }
            }
            std::vector<Vec> fnrm(mf.vertices.size(), {0.0, 0.0, 1.0});
            const Grid gf = rasterize_smooth_grid(mf, fnrm, sp);
            std::size_t cov = 0;
            for (double v : gf.mask.data) if (v > 0.0) ++cov;
            check(cov == nx * ny,
                  "control10c(interior-fold) must not erase continuous interior fold: cov=" +
                      std::to_string(cov) + " expected=" + std::to_string(nx * ny));
        }

        // Negative test 2: oppositely oriented disconnected secondary chart must be preserved intact.
        {
            Mesh mc;
            auto add_oriented_quad = [&](double u0, double v0, double u1, double v1, double x0, double x1) {
                const std::size_t b = mc.vertices.size();
                mc.vertices.push_back({x0, v0, 0.0}); mc.uv.push_back({u0, v0});
                mc.vertices.push_back({x1, v0, 0.0}); mc.uv.push_back({u1, v0});
                mc.vertices.push_back({x1, v1, 0.0}); mc.uv.push_back({u1, v1});
                mc.vertices.push_back({x0, v1, 0.0}); mc.uv.push_back({u0, v1});
                mc.faces.push_back({b, b + 1, b + 2});
                mc.faces.push_back({b, b + 2, b + 3});
            };
            add_oriented_quad(0.0, 0.0, 50.0, 40.0, 0.0, 50.0);     // larger chart: +Z orientation
            add_oriented_quad(80.0, 0.0, 110.0, 40.0, 110.0, 80.0); // smaller chart: -Z orientation
            std::vector<Vec> cnrm(mc.vertices.size(), {0.0, 0.0, 1.0});
            const Grid gc = rasterize_smooth_grid(mc, cnrm, sp);
            std::size_t cov = 0;
            for (double v : gc.mask.data) if (v > 0.0) ++cov;
            // Chart 1 covers 6*5=30 pixels, Chart 2 covers 4*5=20 pixels => 50 total.
            check(cov == 50,
                  "control10c(secondary-chart) must preserve oppositely oriented chart: cov=" +
                      std::to_string(cov));
        }
        std::cout << "control10c PASS: good_tris=" << good << " neg_tris=" << neg
                  << " orphans=" << orphans << '\n';
    }

    // 10d) Raw-field jump_guard_turns enforcement under guide_smooth_sigma > 0:
    // a smooth ramp at x=4.5 stays intact while a 2-turn cliff at x=15.5 must be vetoed
    // even though guide_smooth_sigma=1.0 blurs the cliff below 0.5 turns/cell.
    {
        const std::size_t nz = 12, ny = 12, nx = 22;
        Array field{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
        for (std::size_t z = 0; z < nz; ++z) {
            for (std::size_t y = 0; y < ny; ++y) {
                for (std::size_t x = 0; x < nx; ++x) {
                    double v = 0.0;
                    if (x < 11) {
                        // Gentle smooth ramp crossing 0 at x=4.5 (span 0.2 turns/cell <= 0.5).
                        v = 0.2 * (static_cast<double>(x) - 4.5);
                    } else if (x < 16) {
                        // Plateau at +1.0, then sharp 2.0-turn cliff to -1.0 at x=16.
                        v = 1.0;
                    } else {
                        v = -1.0;
                    }
                    field.data[(z * ny + y) * nx + x] = v;
                }
            }
        }
        const Geometry geom{{0.0, 0.0, 0.0}, {10.0, 10.0, 10.0}};
        SurfaceNetsOptions opt_noguard;
        opt_noguard.require_mask = false;
        opt_noguard.guide_smooth_sigma = 1.0;
        opt_noguard.jump_guard_turns = 0.0;
        const auto m_noguard = extract_surface_nets(field, {}, geom, 0.0, opt_noguard);
        std::size_t noguard_cliff = 0;
        for (const auto& p : m_noguard.mesh.vertices) {
            if (p[0] > 120.0) ++noguard_cliff;
        }
        check(noguard_cliff > 0, "control10d baseline without jump_guard should extract smoothed cliff");

        SurfaceNetsOptions opt_guard = opt_noguard;
        opt_guard.jump_guard_turns = 0.5;
        const auto m_guard = extract_surface_nets(field, {}, geom, 0.0, opt_guard);
        std::size_t guard_ramp = 0, guard_cliff = 0;
        for (const auto& p : m_guard.mesh.vertices) {
            if (p[0] < 90.0) ++guard_ramp;
            if (p[0] > 120.0) ++guard_cliff;
        }
        check(guard_ramp > 0, "control10d jump_guard must preserve smooth ramp");
        check(guard_cliff == 0,
              "control10d jump_guard_turns must veto raw 2-turn cliff even when guide_smooth_sigma=1.0, got cliff_verts=" +
                  std::to_string(guard_cliff));
        std::cout << "control10d PASS: noguard_cliff=" << noguard_cliff
                  << " guard_ramp=" << guard_ramp << " guard_cliff=" << guard_cliff << '\n';
    }
}

void test_control11_single_turn_flattening(const Path& dir) {
    // Multi-Z-band 360-degree oval cylindrical single turn with CT peak ridge:
    // verifies default "auto" -> "turn-slim", "isospiral", "spiral", explicit "fibre-slim",
    // Z-band cosine stitching continuity, and invalid flattening option rejection.
    const std::size_t nz = 24, ny = 48, nx = 64;
    const double sp = 10.0;
    const double cx = 32.0 * sp, cy = 24.0 * sp;
    const double rx = 18.0 * sp, ry = 9.0 * sp;  // 2:1 oval cross-section
    const double sheet_pitch = 40.0;
    Array field{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
    Array ct{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 20.0), "<f8"};
    for (std::size_t z = 0; z < nz; ++z) {
        const double z_um = static_cast<double>(z) * sp;
        const double ripple = 1.0 + 0.04 * std::sin(2.0 * kPi * z_um / (static_cast<double>(nz) * sp));
        for (std::size_t y = 0; y < ny; ++y) {
            const double dy = static_cast<double>(y) * sp - cy;
            for (std::size_t x = 0; x < nx; ++x) {
                const double dx = static_cast<double>(x) * sp - cx;
                const double r = std::hypot(dx, dy);
                const double th = std::atan2(dy, dx);
                const double r_surf = ripple * (rx * ry) / std::hypot(ry * std::cos(th), rx * std::sin(th));
                const double th_pos = (th < 0.0) ? (th + 2.0 * kPi) : th;
                const std::size_t off = (z * ny + y) * nx + x;
                field.data[off] = -10.0 + (r - r_surf) / sheet_pitch + th_pos / (2.0 * kPi);
                const double dr = r - (r_surf + 3.0);  // CT peak 3 um outward from iso-surface
                ct.data[off] = 20.0 + 180.0 * std::exp(-0.5 * (dr / 6.0) * (dr / 6.0));
            }
        }
    }
    const Path cdir = dir / "c11_turn_slim";
    fs::create_directories(cdir);
    save_array(cdir / "field.npy", field);
    save_array(cdir / "ct.npy", ct);

    auto write_cfg = [&](const std::string& name, const std::string& flattening, bool with_turn, bool multi, bool late = false) {
        std::ofstream os(cdir / name);
        os << "{\n"
           << "  \"schema\": \"sprezzatura-sheet-extract-v1\",\n"
           << "  \"field\": \"field.npy\",\n"
           << "  \"ct\": \"ct.npy\",\n"
           << "  \"grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
           << "  \"ct_grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
           << "  \"sheet_step\": 1.0,\n"
           << "  \"level\": -10,\n";
        if (with_turn) {
            os << "  \"turn\": {\"umbilicus\": [[" << cx << ", " << cy << ", 0], [" << cx << ", " << cy
               << ", " << (static_cast<double>(nz - 1) * sp) << "]], \"h\": 1, \"phase\": 0.0},\n";
        }
        if (late) os << "  \"fibres\": \"late.bin\",\n";
        if (multi) os << "  \"multi_turn\": true, \"turn_end\": -9,\n";
        else os << "  \"multi_turn\": false,\n";
        os << "  \"flattening\": \"" << flattening << "\",\n"
           << "  \"z_band_planes\": 14,\n"
           << "  \"z_overlap_planes\": 4,\n"
           << "  \"pitch_um\": 5.0,\n"
           << "  \"offsets_um\": [0.0],\n"
           << "  \"sheet_lock\": {\"enabled\": true, \"max_shift_sheets\": 0.25},\n"
           << "  \"fibre_align\": {\"umbilicus\": [[" << cx << ", " << cy << ", 0], [" << cx << ", " << cy
           << ", " << (static_cast<double>(nz - 1) * sp) << "]], \"iterations\": 40, \"rtol\": 0.001}\n"
           << "}\n";
        return cdir / name;
    };

    // 1. Default "auto" -> "turn-slim" (stride=1 on small volume)
    double turn_slim_st95 = 0.0;
    {
        const Path cfg = write_cfg("auto.json", "auto", true, false);
        const Path out = cdir / "out_auto";
        const std::string res_s = extract_sheet(cfg, out);
        const Json rec = parse_json(res_s);
        check(rec.at("flattening").str() == "turn-slim", "auto single-turn must select turn-slim");
        check(rec.at("physical_acceptance").boolean() == false, "physical_acceptance must stay false");
        check(rec.at("physical_review").str() == "unassessed", "physical_review must stay unassessed");
        const auto& fa = rec.at("fibre_align");
        check(fa.at("components").size_value() == 1, "turn-slim must produce 1 component");
        check(fa.at("flipped_faces").size_value() == 0, "turn-slim must produce 0 flipped faces");
        check(fa.at("converged").boolean(), "turn-slim must converge");
        turn_slim_st95 = fa.at("stretch_p95").number();
        check(turn_slim_st95 < 0.15,
              "turn-slim stretch_p95 too high on 2:1 oval: " + std::to_string(turn_slim_st95));
        check(rec.at("covered_pixels").size_value() > 4000, "turn-slim covered_pixels too low");
        check(rec.at("sheet_lock").at("max_abs_delta_sheets").number() <= 0.2501,
              "sheet_lock exceeded max_shift_sheets");
        verify_tifxyz(out / "tifxyz");
    }

    {
        // A trace in the ROI after 200,000 unrelated traces must reach the solver.
        const FibrePolyline outside{0, {{cx, cy, -1000}, {cx, cy, -900}}};
        std::vector<FibrePolyline> lines(200000, outside);
        lines.push_back({0, {{cx, cy + ry, 20}, {cx, cy + ry, 210}}});
        lines.push_back({1, {{cx, cy, 100}, {cx + 10, cy, 100}}});
        write_spzfibr1_file(cdir / "late.bin", lines, {{0,0,0}, {sp,sp,sp}});
        const Path cfg = write_cfg("late.json", "turn-slim", true, false, true);
        const Json rec = parse_json(extract_sheet(cfg, cdir / "out_late"));
        check(rec.at("sheet_lock").at("vertices_fibre_locked").size_value() > 0,
              "turn-slim must inspect fibres beyond the prefix cap");
        const auto& fa = rec.at("fibre_align");
        const auto observed = fa.at("v_faces").size_value();
        check(fa.at("eligible_curves").size_value() == 2 && fa.at("used_curves").size_value() == 2 &&
              fa.at("h_faces").size_value() == 0 && observed > 0 && observed < rec.at("faces").size_value() &&
              fa.at("alignment_weight_sum").number() == 0.25 * double(observed),
              "turn-slim must penalize only observed faces");
    }

    // 2. "isospiral" and "spiral" modes: real non-zero distortion metrics + real Z-band cosine seam stitching
    double spiral_st95 = 0.0, isospiral_st95 = 0.0;
    for (const std::string mode : {"isospiral", "spiral"}) {
        const Path cfg = write_cfg(mode + ".json", mode, true, false);
        const Path out = cdir / ("out_" + mode);
        const Json rec = parse_json(extract_sheet(cfg, out));
        check(rec.at("flattening").str() == mode, "flattening receipt mismatch for " + mode);
        check(rec.at("fibre_align").at("components").size_value() == 1, mode + " must produce 1 component");
        check(rec.at("covered_pixels").size_value() > 4000, mode + " covered_pixels too low");
        const auto& zb = rec.at("z_bands").array();
        check(zb.size() == 2, mode + " expected 2 Z-bands");
        check(zb[1].at("seam_matches").size_value() > 100, mode + " expected non-trivial Z-band seam overlap");
        check(zb[1].at("seam_err_um_p95").number() < 5.0,
              mode + " Z-band seam error too high: " + std::to_string(zb[1].at("seam_err_um_p95").number()));
        const double st = rec.at("fibre_align").at("stretch_p95").number();
        if (mode == "spiral") spiral_st95 = st;
        else isospiral_st95 = st;
        verify_tifxyz(out / "tifxyz");
    }
    check(spiral_st95 > 0.10, "spiral on 2:1 oval must report real stretch_p95 > 0.10, got " + std::to_string(spiral_st95));
    check(isospiral_st95 < spiral_st95,
          "isospiral stretch_p95 (" + std::to_string(isospiral_st95) + ") should improve over spiral (" +
              std::to_string(spiral_st95) + ")");

    // 3. Explicit "fibre-slim" still works on single-turn, and "auto" with multi_turn selects "fibre-slim"
    {
        const Path cfg = write_cfg("fslim.json", "fibre-slim", true, false);
        const Path out = cdir / "out_fslim";
        const Json rec = parse_json(extract_sheet(cfg, out));
        check(rec.at("flattening").str() == "fibre-slim", "explicit fibre-slim mismatch");
        check(rec.at("covered_pixels").size_value() > 1000, "explicit fibre-slim covered_pixels too low");
    }
    {
        const Path cfg = write_cfg("multi_auto.json", "auto", true, true);
        const Path out = cdir / "out_multi_auto";
        const Json rec = parse_json(extract_sheet(cfg, out));
        check(rec.at("flattening").str() == "fibre-slim", "auto with multi_turn must select fibre-slim");
    }

    // 4. Forced barrel-rectangle Tutte fallback on a non-developable 12:1 cylindrical strip,
    //    3D S-fold overhang comparison (turn-slim vs spiral), inward CT peak check, and
    //    coarse_stride > 1 + finalize_banded_grid_lock + full-res jump_guard_turns end-to-end test.
    {
        // 4a) Crumpled 12:1 cylindrical strip with sharp interior pinch so Tier-1 Poisson folds and
        //     forces the aspect-matched barrel-rectangle Tutte path (!used_poisson_seed).
        Mesh strip;
        std::vector<Vec> snrm;
        const int n_th = 72, n_z = 9;
        const double r0 = 200.0;
        for (int iz = 0; iz < n_z; ++iz) {
            const double zv = static_cast<double>(iz) * 12.0;
            for (int it = 0; it < n_th; ++it) {
                const double th0 = (static_cast<double>(it) / static_cast<double>(n_th - 1)) * 1.8 * kPi;
                const double dt = th0 - 0.9 * kPi;
                const double env = std::exp(-(dt * dt) / 0.04);
                const double th = th0 + (iz == 4 ? 0.32 : 0.0) * std::sin(dt / 0.08) * env;
                const double rr = r0 * (1.0 + 0.15 * std::sin(3.0 * th0)) + (iz == 4 ? 55.0 : 4.0) * env;
                strip.vertices.push_back({rr * std::cos(th), rr * std::sin(th), zv});
                snrm.push_back({std::cos(th), std::sin(th), 0.0});
            }
        }
        for (int iz = 0; iz + 1 < n_z; ++iz) {
            for (int it = 0; it + 1 < n_th; ++it) {
                const std::size_t a = static_cast<std::size_t>(iz * n_th + it);
                const std::size_t b = a + 1;
                const std::size_t c = a + static_cast<std::size_t>(n_th) + 1;
                const std::size_t d = a + static_cast<std::size_t>(n_th);
                strip.faces.push_back({a, b, c});
                strip.faces.push_back({a, c, d});
            }
        }
        FibreAlignOptions bfa;
        bfa.umbilicus = {{0.0, 0.0, 0.0}, {0.0, 0.0, 100.0}};
        bfa.align_weight = 0.05;
        bfa.iterations = 80;
        bfa.rtol = 1e-4;
        const auto brep = flatten_fibre_aligned(strip, snrm, bfa, {});
        check(!brep.used_poisson_seed, "pinched high-curvature strip should exercise barrel-rectangle Tutte fallback");
        check(brep.components == 1 && brep.flipped_faces == 0 && brep.stretch_p95 < 0.60,
              "barrel-rectangle Tutte fallback must flatten cleanly in 1 piece, flips=" +
                  std::to_string(brep.flipped_faces) + " comps=" + std::to_string(brep.components));

        // 4b) Real 3D S-fold overhang (dtheta/ds < 0 on the middle leg of a 3-way radial fold):
        //     intrinsic turn-slim must unfold all 3 branches with more covered area and lower stretch than spiral.
        {
            const std::size_t sz_n = 14, sy_n = 56, sx_n = 56;
            const double ssp = 10.0;
            const double scx = 28.0 * ssp, scy = 28.0 * ssp;
            // Parametric smooth S-folded closed curve around (scx, scy) where theta reverses near t=pi
            const int n_pts = 512;
            std::vector<double> cx_p(n_pts), cy_p(n_pts), ct_p(n_pts);
            for (int i = 0; i < n_pts; ++i) {
                const double s = (static_cast<double>(i) / static_cast<double>(n_pts)) * 2.0 * kPi;
                const double th = s - 0.55 * std::sin(2.0 * s);  // dth/ds = 1 - 1.1*cos(2s) < 0 near s=0,pi!
                const double rr = 140.0 + 45.0 * std::sin(2.0 * s);
                cx_p[i] = scx + rr * std::cos(th);
                cy_p[i] = scy + rr * std::sin(th);
                ct_p[i] = s;
            }
            Array sf{{sz_n, sy_n, sx_n}, std::vector<double>(sz_n * sy_n * sx_n, 0.0), "<f8"};
            for (std::size_t y = 0; y < sy_n; ++y) {
                const double py = static_cast<double>(y) * ssp;
                for (std::size_t x = 0; x < sx_n; ++x) {
                    const double px = static_cast<double>(x) * ssp;
                    double best_d2 = std::numeric_limits<double>::infinity();
                    int best_i = 0;
                    for (int i = 0; i < n_pts; ++i) {
                        const double dx = px - cx_p[i], dy = py - cy_p[i];
                        const double d2 = dx * dx + dy * dy;
                        if (d2 < best_d2) { best_d2 = d2; best_i = i; }
                    }
                    const int i_prev = (best_i + n_pts - 1) % n_pts;
                    const int i_next = (best_i + 1) % n_pts;
                    const double tx = cx_p[i_next] - cx_p[i_prev];
                    const double ty = cy_p[i_next] - cy_p[i_prev];
                    // Outward normal for CCW curve is (+ty, -tx)
                    const double side = ((px - cx_p[best_i]) * ty - (py - cy_p[best_i]) * tx) >= 0.0 ? 1.0 : -1.0;
                    const double sd = side * std::sqrt(best_d2);
                    double th_raw = std::atan2(py - scy, px - scx);
                    if (th_raw < 0.0) th_raw += 2.0 * kPi;
                    const double wval = -5.0 + sd / 45.0 + th_raw / (2.0 * kPi);
                    for (std::size_t z = 0; z < sz_n; ++z) {
                        sf.data[(z * sy_n + y) * sx_n + x] = wval;
                    }
                }
            }
            save_array(cdir / "sfold_field.npy", sf);
            auto run_sf = [&](const std::string& mode) {
                const Path cfgp = cdir / ("sfold_" + mode + ".json");
                std::ofstream os(cfgp);
                os << "{\n"
                   << "  \"schema\": \"sprezzatura-sheet-extract-v1\",\n"
                   << "  \"field\": \"sfold_field.npy\",\n"
                   << "  \"grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
                   << "  \"sheet_step\": 1.0,\n"
                   << "  \"level\": -5,\n"
                   << "  \"turn\": {\"umbilicus\": [[" << scx << ", " << scy << ", 0], [" << scx << ", " << scy
                   << ", " << (static_cast<double>(sz_n - 1) * ssp) << "]], \"h\": 1, \"phase\": 0.0},\n"
                   << "  \"multi_turn\": false,\n"
                   << "  \"flattening\": \"" << mode << "\",\n"
                   << "  \"pitch_um\": 6.0,\n"
                   << "  \"sheet_lock\": {\"enabled\": false},\n"
                   << "  \"fibre_align\": {\"umbilicus\": [[" << scx << ", " << scy << ", 0], [" << scx << ", " << scy
                   << ", " << (static_cast<double>(sz_n - 1) * ssp) << "]]}\n"
                   << "}\n";
                os.close();
                return parse_json(extract_sheet(cfgp, cdir / ("out_sfold_" + mode)));
            };
            const Json r_ts = run_sf("turn-slim");
            const Json r_iso = run_sf("isospiral");
            const Json r_sp = run_sf("spiral");
            check(r_ts.at("fibre_align").at("components").size_value() == 1 &&
                      r_ts.at("fibre_align").at("flipped_faces").size_value() == 0,
                  "S-fold turn-slim must unfold in 1 piece with 0 flips");
            // Unlike raw spiral (which inflates pixel count at r < r_p95), isospiral is 1:1 arc-length
            // along single-valued r(theta); intrinsic turn-slim unfolds the 3-way S-fold overhang and
            // therefore recovers strictly more true-scale papyrus area than isospiral!
            check(r_ts.at("covered_pixels").size_value() > r_iso.at("covered_pixels").size_value(),
                  "S-fold turn-slim must recover more true-scale area than cylindrical isospiral: ts=" +
                      std::to_string(r_ts.at("covered_pixels").size_value()) + " iso=" +
                      std::to_string(r_iso.at("covered_pixels").size_value()));
            check(r_ts.at("fibre_align").at("stretch_p95").number() < 0.12 &&
                      r_ts.at("fibre_align").at("stretch_p95").number() <
                          r_sp.at("fibre_align").at("stretch_p95").number(),
                  "S-fold turn-slim must have low stretch_p95 (<0.12) and beat cylindrical spiral: ts=" +
                      std::to_string(r_ts.at("fibre_align").at("stretch_p95").number()) + " sp=" +
                      std::to_string(r_sp.at("fibre_align").at("stretch_p95").number()));
        }

        // 4c) Inward CT peak (3 um inside r_surf) must lock with positive CT gain under turn-slim.
        Array ct_in{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 20.0), "<f8"};
        for (std::size_t z = 0; z < nz; ++z) {
            const double z_um = static_cast<double>(z) * sp;
            const double ripple = 1.0 + 0.04 * std::sin(2.0 * kPi * z_um / (static_cast<double>(nz) * sp));
            for (std::size_t y = 0; y < ny; ++y) {
                const double dy = static_cast<double>(y) * sp - cy;
                for (std::size_t x = 0; x < nx; ++x) {
                    const double dx = static_cast<double>(x) * sp - cx;
                    const double r = std::hypot(dx, dy);
                    const double th = std::atan2(dy, dx);
                    const double r_surf = ripple * (rx * ry) / std::hypot(ry * std::cos(th), rx * std::sin(th));
                    const double dr = r - (r_surf - 3.0);
                    ct_in.data[(z * ny + y) * nx + x] = 20.0 + 180.0 * std::exp(-0.5 * (dr / 6.0) * (dr / 6.0));
                }
            }
        }
        save_array(cdir / "ct_in.npy", ct_in);
        std::ofstream os(cdir / "inward.json");
        os << "{\n"
           << "  \"schema\": \"sprezzatura-sheet-extract-v1\",\n"
           << "  \"field\": \"field.npy\",\n"
           << "  \"ct\": \"ct_in.npy\",\n"
           << "  \"grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
           << "  \"ct_grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
           << "  \"sheet_step\": 1.0,\n"
           << "  \"level\": -10,\n"
           << "  \"turn\": {\"umbilicus\": [[" << cx << ", " << cy << ", 0], [" << cx << ", " << cy
           << ", " << (static_cast<double>(nz - 1) * sp) << "]], \"h\": 1, \"phase\": 0.0},\n"
           << "  \"multi_turn\": false,\n"
           << "  \"flattening\": \"turn-slim\",\n"
           << "  \"pitch_um\": 5.0,\n"
           << "  \"offsets_um\": [0.0],\n"
           << "  \"sheet_lock\": {\"enabled\": true, \"max_shift_sheets\": 0.25},\n"
           << "  \"fibre_align\": {\"umbilicus\": [[" << cx << ", " << cy << ", 0], [" << cx << ", " << cy
           << ", " << (static_cast<double>(nz - 1) * sp) << "]], \"iterations\": 40, \"rtol\": 0.001}\n"
           << "}\n";
        os.close();
        const Json rec_in = parse_json(extract_sheet(cdir / "inward.json", cdir / "out_inward"));
        check(rec_in.at("sheet_lock").at("ct_lock_active").boolean(), "inward CT lock must be active");
        check(rec_in.at("sheet_lock").at("ct_gain_mean").number() > 0.0, "inward CT lock must yield positive gain");
        check(rec_in.at("fibre_align").at("components").size_value() == 1, "inward turn-slim must yield 1 component");

        // 4d) Coarse-stride (coarse_stride == 2) intrinsic turn-slim + banded Newton projection +
        //     full-res jump_guard_turns + finalize_banded_grid_lock on 2 Z-slabs with tilted surface.
        {
            // v_est = 1920 * 1.4 * (36 + 36) = 193,536 > 190,000 => coarse_stride == 2!
            const std::size_t bz = 1920, by = 36, bx = 36;
            const double bsp = 10.0;
            const double bcx = 18.0 * bsp, bcy = 18.0 * bsp;
            Array bf{{bz, by, bx}, std::vector<double>(bz * by * bx, 0.0), "<f8"};
            Array bct{{bz, by, bx}, std::vector<double>(bz * by * bx, 20.0), "<f8"};
            for (std::size_t z = 0; z < bz; ++z) {
                // Gentle Z-tilt so surface normals have n[2] != 0 across the slab boundary z=960
                const double r_surf = 100.0 + 10.0 * (static_cast<double>(z) / static_cast<double>(bz));
                const bool cliff_band = (z >= 400 && z < 440);
                for (std::size_t y = 0; y < by; ++y) {
                    const double dy = static_cast<double>(y) * bsp - bcy;
                    for (std::size_t x = 0; x < bx; ++x) {
                        const double dx = static_cast<double>(x) * bsp - bcx;
                        const double r = std::hypot(dx, dy);
                        double th = std::atan2(dy, dx);
                        if (th < 0.0) th += 2.0 * kPi;
                        double wv = -8.0 + (r - r_surf) / 50.0 + th / (2.0 * kPi);
                        // Inject a sharp 2-turn cliff inside z in [400, 440), x > bcx
                        if (cliff_band && dx > 0.0 && dy > 0.0) wv += (r > r_surf ? 2.0 : -2.0);
                        const std::size_t off = (z * by + y) * bx + x;
                        bf.data[off] = wv;
                        const double dr = r - (r_surf - 4.0);
                        bct.data[off] = 20.0 + 180.0 * std::exp(-0.5 * (dr / 6.0) * (dr / 6.0));
                    }
                }
            }
            save_array(cdir / "coarse_field.npy", bf);
            save_array(cdir / "coarse_ct.npy", bct);
            const Path cfg_c = cdir / "coarse_s2.json";
            std::ofstream cos_f(cfg_c);
            cos_f << "{\n"
                  << "  \"schema\": \"sprezzatura-sheet-extract-v1\",\n"
                  << "  \"field\": \"coarse_field.npy\",\n"
                  << "  \"ct\": \"coarse_ct.npy\",\n"
                  << "  \"grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
                  << "  \"ct_grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
                  << "  \"sheet_step\": 1.0,\n"
                  << "  \"level\": -8,\n"
                  << "  \"turn\": {\"umbilicus\": [[" << bcx << ", " << bcy << ", 0], [" << bcx << ", " << bcy
                  << ", " << (static_cast<double>(bz - 1) * bsp) << "]], \"h\": 1, \"phase\": 0.0},\n"
                  << "  \"multi_turn\": false,\n"
                  << "  \"flattening\": \"turn-slim\",\n"
                  << "  \"jump_guard_turns\": 0.5,\n"
                  << "  \"z_band_planes\": 960,\n"
                  << "  \"pitch_um\": 40.0,\n"
                  << "  \"offsets_um\": [0.0],\n"
                  << "  \"sheet_lock\": {\"enabled\": true, \"max_shift_sheets\": 0.25, \"side_offset_um\": 1.0},\n"
                  << "  \"fibre_align\": {\"umbilicus\": [[" << bcx << ", " << bcy << ", 0], [" << bcx << ", " << bcy
                  << ", " << (static_cast<double>(bz - 1) * bsp) << "]]}\n"
                  << "}\n";
            cos_f.close();
            const Json rc = parse_json(extract_sheet(cfg_c, cdir / "out_coarse_s2"));
            check(rc.at("flattening").str() == "turn-slim", "coarse_s2 flattening mismatch");
            check(rc.at("fibre_align").at("components").size_value() == 1, "coarse_s2 must yield 1 component");
            check(rc.at("fibre_align").at("flipped_faces").size_value() == 0, "coarse_s2 must yield 0 flips");
            check(rc.at("vertices").size_value() < 40000,
                  "coarse_s2 expected stride=2 downsampled mesh (<40k verts), got " +
                      std::to_string(rc.at("vertices").size_value()));
            const auto& sl = rc.at("sheet_lock");
            check(sl.at("ct_lock_active").boolean(), "coarse_s2 CT lock must be active");
            check(sl.at("ct_gain_mean").number() > 0.0, "coarse_s2 CT gain must be positive");
            check(sl.at("pixels_refined").size_value() > 3000, "coarse_s2 pixels_refined too low");
            check(sl.at("ct_profiles_attempted").size_value() == sl.at("pixels_refined").size_value(),
                  "coarse_s2 must not double-count slab-boundary pixels: attempted=" +
                      std::to_string(sl.at("ct_profiles_attempted").size_value()) + " refined=" +
                      std::to_string(sl.at("pixels_refined").size_value()));
            check(sl.at("max_abs_delta_sheets").number() <= 0.2505,
                  "coarse_s2 max_abs_delta_sheets exceeded bound: " +
                      std::to_string(sl.at("max_abs_delta_sheets").number()));
            check(rc.at("z_bands").array().size() == 2, "coarse_s2 expected 2 Z-slabs");
            check(rc.at("z_bands").array()[0].at("seam_matches").size_value() == 0,
                  "coarse_s2 seamless global UV must report 0 seam_matches");
            verify_tifxyz(cdir / "out_coarse_s2" / "tifxyz");
        }
    }

    // 5. Error handling: invalid flattening value, turn-slim without turn, and single-turn modes with multi_turn=true
    {
        bool threw_bad = false;
        try {
            const Path cfg = write_cfg("bad.json", "bogus-mode", true, false);
            (void)extract_sheet(cfg, cdir / "out_bad");
        } catch (const std::exception&) {
            threw_bad = true;
        }
        check(threw_bad, "invalid flattening value must throw");

        bool threw_noturn = false;
        try {
            const Path cfg = write_cfg("noturn.json", "turn-slim", false, false);
            (void)extract_sheet(cfg, cdir / "out_noturn");
        } catch (const std::exception&) {
            threw_noturn = true;
        }
        check(threw_noturn, "turn-slim without turn must throw");

        for (const std::string mode : {"turn-slim", "isospiral", "spiral"}) {
            bool threw_multi = false;
            try {
                const Path cfg = write_cfg("multi_" + mode + ".json", mode, true, true);
                (void)extract_sheet(cfg, cdir / ("out_multi_" + mode));
            } catch (const std::exception&) {
                threw_multi = true;
            }
            check(threw_multi, mode + " with multi_turn=true must throw");
        }
    }
    std::cout << "control11 PASS: turn-slim(st95=" << turn_slim_st95
              << "), isospiral(st95=" << isospiral_st95
              << "), spiral(st95=" << spiral_st95 << "), fibre-slim and validation\n";
}

// Control 12: Verify BrickSampler lossless fallback on Zarr v2 sparse .absent chunks with
// non-uint8 (negative/fractional) fill_value, plus multi-pass active-set finalize_banded_grid_lock.
void test_control12_bricksampler_and_activeset(const Path& root) {
    const Path cdir = root / "control12";
    fs::create_directories(cdir);

    // Build a 16x64x64 Zarr v2 CT with 1 chunk present (bright sheet ridge) and 1 confirmed
    // .absent chunk carrying a fractional negative fill_value (-1.25) on dtype "|u1".
    // BrickSampler must fall back losslessly to f64 without UB or truncation.
    const Path ct_zarr = cdir / "ct_sparse.zarr";
    fs::create_directories(ct_zarr / ".absent");
    {
        std::ofstream mf(ct_zarr / ".zarray", std::ios::binary);
        mf << R"({"zarr_format":2,"shape":[16,64,64],"chunks":[16,64,32],)"
              R"("dtype":"|u1","order":"C","compressor":null,"filters":null,"fill_value":-1.25})";
    }
    // Chunk 0.0.0: vertical planar sheet near x = 20 with sharp Gaussian ridge (sigma=1.5 vox).
    {
        std::vector<unsigned char> chunk(16 * 64 * 32, 10);
        for (std::size_t z = 0; z < 16; ++z) {
            for (std::size_t y = 0; y < 64; ++y) {
                for (std::size_t x = 0; x < 32; ++x) {
                    const double target_x = 20.0 + 2.5 * std::sin(static_cast<double>(y) * 0.25);
                    const double dx = static_cast<double>(x) - target_x;
                    const double val = 10.0 + 220.0 * std::exp(-0.5 * (dx / 1.5) * (dx / 1.5));
                    chunk[(z * 64 + y) * 32 + x] = static_cast<unsigned char>(std::clamp(std::round(val), 0.0, 255.0));
                }
            }
        }
        std::ofstream cf(ct_zarr / "0.0.0", std::ios::binary);
        cf.write(reinterpret_cast<const char*>(chunk.data()), static_cast<std::streamsize>(chunk.size()));
    }
    // Chunk 0.0.1: confirmed sparse absent -> fills with -1.25.
    {
        std::ofstream af(ct_zarr / ".absent/0.0.1", std::ios::binary);
    }

    // Winding field: linear along X so level 20.0 sits right inside chunk 0.0.0 with normal along +X
    // (whose normal scan profiles cross into chunk 0.0.1 near x=31 or sample chunk 0.0.0 cleanly).
    Array field{{16, 64, 64}, std::vector<double>(16 * 64 * 64, 0.0), "<f8"};
    for (std::size_t z = 0; z < 16; ++z)
        for (std::size_t y = 0; y < 64; ++y)
            for (std::size_t x = 0; x < 64; ++x)
                field.data[(z * 64 + y) * 64 + x] = static_cast<double>(x) * 0.1;  // 10 vox = 1 sheet

    const Geometry geo{{0.0, 0.0, 0.0}, {10.0, 10.0, 10.0}};
    const Path field_p = cdir / "field.npy";
    save_array(field_p, field);

    // Direct lock_mesh_to_sheet + refine_grid_to_sheet on the Zarr CT path (exercises BrickSampler
    // chunk-aligned LRU + lossless f64 fallback on negative fractional fill_value).
    SurfaceNetsOptions sn;
    sn.require_mask = false;
    auto ext = extract_surface_nets(field, {}, geo, 2.0, sn);
    check(ext.mesh.vertices.size() > 50, "control12 mesh too small");
    SheetEvidence ev;
    ev.ct_path = ct_zarr;
    ev.ct_geometry = geo;
    SheetLockOptions sl;
    sl.enabled = true;
    sl.max_shift_sheets = 0.45;
    sl.max_shift_um = 45.0;
    sl.pixel_lock = true;
    sl.pixel_max_shift_um = 45.0;
    sl.pixel_max_stretch = 1.25;  // tight stretch guard forces multi-pass active-set smoothing
    sl.anti_fold_min_cos = 0.25;
    const auto rep = lock_mesh_to_sheet(ext.mesh, ext.normals, field, geo, 1.0, ev, sl);
    check(rep.ct_lock_active && rep.ct_gain_mean > 0.0, "control12 BrickSampler Zarr lock gain <= 0");

    // Also probe BrickSampler directly across the 0.0.0 / 0.0.1 (.absent, fill=-1.25) boundary
    // via a sheet placed at x = 31.0 (level 3.1) so profiles sample -1.25 without UB.
    auto ext_bnd = extract_surface_nets(field, {}, geo, 3.1, sn);
    check(ext_bnd.mesh.vertices.size() > 50, "control12 boundary mesh too small");
    const auto rep_bnd = lock_mesh_to_sheet(ext_bnd.mesh, ext_bnd.normals, field, geo, 1.0, ev, sl);
    check(rep_bnd.ct_profiles_measured > 0 && std::isfinite(rep_bnd.ct_gain_mean),
          "control12 sparse .absent negative fractional fill_value failed");

    // Exercise active-set finalize_banded_grid_lock via coarse-to-fine turn-slim (coarse_stride == 2)
    // on a steep alternating radial-ridge cylindrical turn with tight pixel_max_stretch = 1.15
    // (forces multi-pass active-set frontier smoothing including passes >= 8).
    {
        const Path d2 = cdir / "turn_active";
        fs::create_directories(d2);
        // v_est = 1920 * 1.4 * (36 + 36) = 193,536 > 190,000 => coarse_stride == 2 -> finalize_banded_grid_lock
        const std::size_t nz = 1920, ny = 36, nx = 36;
        const double sp = 10.0;
        const double cx = 18.0 * sp, cy = 18.0 * sp;
        Array wf{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
        Array ct{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 10.0), "<f8"};
        for (std::size_t z = 0; z < nz; ++z) {
            // High-frequency radial ridge offset +/- 14 um every 4 Z planes to trigger multi-pass pixel stretch guard.
            const double ridge_off = 14.0 * (((z / 4) % 2 == 0) ? 1.0 : -1.0);
            for (std::size_t y = 0; y < ny; ++y) {
                const double dy = static_cast<double>(y) * sp - cy;
                for (std::size_t x = 0; x < nx; ++x) {
                    const double dx = static_cast<double>(x) * sp - cx;
                    const double r = std::hypot(dx, dy);
                    double th = std::atan2(dy, dx);
                    if (th < 0.0) th += 2.0 * kPi;
                    const double r_sheet = 100.0;
                    const std::size_t off = (z * ny + y) * nx + x;
                    wf.data[off] = -8.0 + (r - r_sheet) / 50.0 + th / (2.0 * kPi);
                    const double dr = r - (r_sheet + ridge_off);
                    ct.data[off] = 10.0 + 220.0 * std::exp(-0.5 * (dr / 6.0) * (dr / 6.0));
                }
            }
        }
        save_array(d2 / "wf.npy", wf);
        save_array(d2 / "ct.npy", ct);
        const Path cfg_p = d2 / "cfg.json";
        {
            std::ofstream f(cfg_p);
            f << "{\n"
              << "  \"schema\": \"sprezzatura-sheet-extract-v1\",\n"
              << "  \"field\": \"wf.npy\",\n"
              << "  \"ct\": \"ct.npy\",\n"
              << "  \"grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
              << "  \"ct_grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
              << "  \"sheet_step\": 1.0, \"level\": -8,\n"
              << "  \"turn\": {\"umbilicus\": [[" << cx << "," << cy << ",0],[" << cx << "," << cy << ","
              << (static_cast<double>(nz - 1) * sp) << "]], \"h\": 1, \"phase\": 0},\n"
              << "  \"flattening\": \"turn-slim\", \"require_mask\": false,\n"
              << "  \"z_band_planes\": 960, \"pitch_um\": 40.0, \"offsets_um\": [0.0],\n"
              << "  \"sheet_lock\": {\"enabled\": true, \"max_shift_sheets\": 0.4, \"pixel_lock\": true, \"pixel_max_stretch\": 1.15, \"anti_fold_min_cos\": 0.3}\n"
              << "}\n";
        }
        const std::string res_s = extract_sheet(cfg_p, d2 / "out");
        const Json rec = parse_json(res_s);
        check(rec.at("flattening").str() == "turn-slim", "control12 expected turn-slim");
        check(rec.at("z_bands").array().size() == 2 &&
                  rec.at("z_bands").array()[0].at("seam_matches").size_value() == 0,
              "control12 must execute coarse-stride turn-slim finalize_banded_grid_lock");
        check(rec.at("fibre_align").at("flipped_faces").size_value() == 0,
              "control12 turn-slim must yield 0 flipped faces");
        check(rec.at("sheet_lock").at("pixels_refined").size_value() > 3000,
              "control12 active-set refined pixel count too low");
        check(rec.at("sheet_lock").at("pixel_shift_um_p95").number() > 0.0,
              "control12 active-set pixel shift must be nonzero");
        verify_tifxyz(d2 / "out" / "tifxyz");
    }
    std::cout << "control12 PASS: BrickSampler sparse negative/fractional fill + active-set lock guard\n";
}

void test_recto_profiles() {
    using recto_edges::measure;
    recto_edges::Profile x{};
    std::fill(x.begin() + 13, x.begin() + 19, 160.0);
    auto p = measure(x, 80);
    check(p && p->contains_origin && p->recto == -2.5 && p->verso == 3.5, "recto opposed half heights");
    std::fill(x.begin() + 5, x.begin() + 10, 220.0);
    p = measure(x, 80);
    check(p && p->recto == -2.5 && p->gap_lower_bound == 2, "recto avoids brighter adjacent band");
    x[11] = 150;
    check(!measure(x, 80), "recto rejects contact");
    x[11] = std::numeric_limits<double>::quiet_NaN();
    check(!measure(x, 80), "recto rejects invalid samples");
    x.fill(0);
    std::fill(x.begin() + 11, x.begin() + 14, 160.0);
    p = measure(x, 80);
    check(p && !p->contains_origin, "recto reports source outside band");
    std::fill(x.begin() + 17, x.begin() + 20, 160.0);
    check(!measure(x, 80), "recto rejects tied bands");
    x.fill(160);
    check(!measure(x, 80), "recto rejects profiles without edges");
}

// Control 13: Verify multi-level batch mode (levels, level_range, batch_size, write_npy=false,
// tiff_compression_level=1), empty-level resilience, exact single-vs-batch parity, and validation.
void test_control13_batch_multilevel(const Path& root) {
    const Path cdir = root / "control13";
    fs::create_directories(cdir);

    // 1. Stride-1 multi-turn spiral volume containing turns 0 and 1, plus out-of-range turn 99 (EMPTY).
    {
        const Path d1 = cdir / "s1";
        fs::create_directories(d1);
        const std::size_t nz = 12, ny = 48, nx = 48;
        const double sp = 10.0;
        const double cx = 24.0 * sp, cy = 24.0 * sp;
        Array wf{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
        Array ct{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 15.0), "<f8"};
        for (std::size_t z = 0; z < nz; ++z) {
            for (std::size_t y = 0; y < ny; ++y) {
                const double dy = static_cast<double>(y) * sp - cy;
                for (std::size_t x = 0; x < nx; ++x) {
                    const double dx = static_cast<double>(x) * sp - cx;
                    const double r = std::hypot(dx, dy);
                    double th = std::atan2(dy, dx);
                    if (th < 0.0) th += 2.0 * kPi;
                    const std::size_t off = (z * ny + y) * nx + x;
                    // r=100 -> level 0, r=150 -> level 1 (50 um sheet spacing).
                    wf.data[off] = (r - 100.0) / 50.0 + th / (2.0 * kPi);
                    const double dr0 = r - 98.0;
                    const double dr1 = r - 152.0;
                    ct.data[off] = 15.0 + 180.0 * std::exp(-0.5 * (dr0 / 6.0) * (dr0 / 6.0))
                                        + 180.0 * std::exp(-0.5 * (dr1 / 6.0) * (dr1 / 6.0));
                }
            }
        }
        save_array(d1 / "wf.npy", wf);
        save_array(d1 / "ct.npy", ct);
        auto write_s1_cfg = [&](const std::string& fname, const std::string& level_line,
                                const std::string& extra_line = "", bool pixel_lock = true) -> Path {
            const Path p = d1 / fname;
            std::ofstream f(p);
            f << "{\n"
              << "  \"schema\": \"sprezzatura-sheet-extract-v1\",\n"
              << "  \"field\": \"wf.npy\",\n"
              << "  \"ct\": \"ct.npy\",\n"
              << "  \"grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
              << "  \"ct_grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
              << "  \"sheet_step\": 1.0,\n"
              << "  " << level_line << ",\n"
              << "  \"turn\": {\"umbilicus\": [[" << cx << "," << cy << ",0],[" << cx << "," << cy << ",110]], \"h\": 1, \"phase\": 0},\n"
              << "  \"flattening\": \"auto\", \"require_mask\": false,\n"
              << "  \"pitch_um\": 10.0, \"offsets_um\": [0.0],\n"
              << "  \"sheet_lock\": {\"enabled\": true, \"max_shift_sheets\": 0.25, \"pixel_lock\": "
              << (pixel_lock ? "true" : "false") << "}" << extra_line << "\n"
              << "}\n";
            return p;
        };
        const Json ref0 = parse_json(extract_sheet(write_s1_cfg("single0.json", "\"level\": 0"), d1 / "out_s0"));
        const Json ref1 = parse_json(extract_sheet(write_s1_cfg("single1.json", "\"level\": 1"), d1 / "out_s1"));
        const Json bat = parse_json(extract_sheet(
            write_s1_cfg("batch.json", "\"levels\": [0, 1, 99]", ",\n  \"batch_size\": 2"), d1 / "out_batch"));
        check(bat.at("mode").str() == "batch" && bat.at("status").str() == "COMPLETE", "control13 s1 batch status");
        check(bat.at("sheets_complete").size_value() == 2 && bat.at("sheets_empty").size_value() == 1,
              "control13 s1 expected 2 complete + 1 empty sheet");
        const auto& sh = bat.at("sheets").array();
        check(sh.size() == 3 && sh[0].at("status").str() == "COMPLETE" &&
                  sh[1].at("status").str() == "COMPLETE" && sh[2].at("status").str() == "EMPTY",
              "control13 s1 sheet statuses");
        check(sh[0].at("covered_pixels").size_value() == ref0.at("covered_pixels").size_value(),
              "control13 s1 level 0 covered_pixels parity");
        check(sh[1].at("covered_pixels").size_value() == ref1.at("covered_pixels").size_value(),
              "control13 s1 level 1 covered_pixels parity");
        const auto& metric = ref0.at("turn_metric");
        check(metric.at("limit").number() == 0.01 && metric.at("coarse_stride").size_value() == 1,
              "control13 default principal distortion limit and stride");
        check(sh[0].at("turn_metric").dump() == metric.dump() &&
              sh[1].at("turn_metric").dump() == ref1.at("turn_metric").dump() && !sh[2].has("turn_metric"),
              "control13 single and batch metric parity, no metric for empty sheets");
        const auto count = metric.at("locked_xyz").at("triangles").size_value();
        for (const auto* stage : {"locked_xyz", "material_uv", "export_xyz", "tifxyz"}) {
            const auto& stats = metric.at(stage);
            const double peak = stats.at("max_error").number();
            const auto& worst = stats.at("worst_row_col_half").array();
            const auto& shape = ref0.at("grid_shape").array();
            check(count > 0 && stats.at("triangles").size_value() == count &&
                  stats.at("singular").size_value() == 0 && std::isfinite(peak) &&
                  peak == std::max(stats.at("max_expansion").number(), stats.at("max_compression").number()) &&
                  stats.at("passed").boolean() == (peak <= metric.at("limit").number()) &&
                  stats.at("passed").boolean() == (stats.at("over_limit").size_value() == 0) &&
                  worst.size() == 3 && worst[0].size_value() + 1 < shape[0].size_value() &&
                  worst[1].size_value() + 1 < shape[1].size_value() && worst[2].size_value() < 2,
                  std::string("control13 inconsistent peak or support in ") + stage);
        }
        check(metric.at("passed").boolean() == (metric.at("material_uv").at("passed").boolean() &&
              metric.at("export_xyz").at("passed").boolean() && metric.at("tifxyz").at("passed").boolean()),
              "control13 gate must include material and both exports");

        for (const auto* coarse : {"1","2"}) {
            const std::string opt = std::string(R"(, "material_fit":{"iterations":4},"turn_metric":{"coarse_stride":)") + coarse + "}";
            const auto path = d1 / (std::string("paired_") + coarse);
            const auto summary = parse_json(extract_sheet(
                write_s1_cfg("paired.json", R"("level": 0)", opt), path));
            const auto batch = parse_json(extract_sheet(
                write_s1_cfg("paired_b.json", R"("levels": [0,1])", opt), path.string() + "_b"));
            const auto& paired = summary.at("turn_metric");
            check(batch.at("sheets").array()[0].at("turn_metric").dump() == paired.dump(),
                  "material single/batch mismatch");
            const auto sample = load_array(path / "xyz.npy"), offset = load_array(path / "material_to_sample_um.npy");
            const auto material = load_array(path / "material_xyz.npy"), valid = load_array(path / "mask.npy");
            check(sample.shape == offset.shape && offset.shape == material.shape && paired.has("material_fit"),
                  "paired receipt or array shape incorrect");
            for (std::size_t j = 0; j < sample.data.size(); ++j) if (valid.data[j/3])
                check(std::abs(material.data[j]+offset.data[j]-sample.data[j]) < 1.e-9, "sample drift");
        }
        // Disable optimization for a reproducible gate test on the locked cylinder.
        const Json warned = parse_json(extract_sheet(
            write_s1_cfg("warn.json", R"("level": 0)", R"(, "turn_metric":{"iterations":0,"limit":1e-6,"strict":false})"),
            d1 / "out_warn"));
        check(!warned.at("turn_metric").at("passed").boolean() &&
              warned.at("turn_metric").at("iterations_max").size_value() == 0 &&
              warned.at("turn_metric").at("export_xyz").at("over_limit").size_value() > 0 &&
              fs::is_regular_file(d1 / "out_warn" / "SHEET-EXTRACT.json"),
              "control13 non-strict mode must publish the failed audit");
        for (const bool batch : {false, true}) {
            const Path dest = d1 / (batch ? "strict_batch" : "strict_single");
            bool rejected = false;
            try {
                (void)extract_sheet(write_s1_cfg("strict.json", batch ? R"("levels": [0,1])" : R"("level": 0)",
                    R"(, "turn_metric":{"iterations":0,"limit":1e-6,"strict":true})"), dest);
            } catch (const std::exception& e) {
                rejected = std::string(e.what()).find("turn_metric") != std::string::npos;
            }
            check(rejected && !fs::exists(dest), "control13 strict rejection must roll back all outputs");

            const Json accepted = parse_json(extract_sheet(write_s1_cfg(
                "decimated.json", batch ? R"("levels": [0])" : R"("level": 0)",
                R"(, "turn_metric":{"coarse_stride":2,"limit":0.1,"strict":true})", false), dest));
            const Json sheet = batch ? read_json(dest / "sheet-0000" / "SHEET-EXTRACT.json") : accepted;
            const auto& lock = sheet.at("sheet_lock");
            check(sheet.at("turn_metric").at("coarse_stride").size_value() == 2 &&
                  sheet.at("turn_metric").at("passed").boolean() && sheet.at("covered_pixels").size_value() > 0 &&
                  lock.at("enabled").boolean() && !lock.at("ct_lock_active").boolean() &&
                  lock.at("ct_profiles_attempted").size_value() == 0 && lock.at("pixels_refined").size_value() == 0,
                  "control13 decimated pixel_lock=false must skip CT profiles in single and batch mode");
        }

        const Array xyz_ref0 = load_array(d1 / "out_s0" / "xyz.npy");
        const Array xyz_bat0 = load_array(d1 / "out_batch" / "sheet-0000" / "xyz.npy");
        check(xyz_ref0.shape == xyz_bat0.shape && xyz_ref0.data.size() == xyz_bat0.data.size(),
              "control13 s1 xyz shape parity");
        for (std::size_t i = 0; i < xyz_ref0.data.size(); ++i) {
            if (std::isnan(xyz_ref0.data[i])) check(std::isnan(xyz_bat0.data[i]), "control13 s1 nan parity");
            else check(xyz_ref0.data[i] == xyz_bat0.data[i], "control13 s1 xyz bit parity");
        }
        verify_tifxyz(d1 / "out_batch" / "sheet-0000" / "tifxyz");
        verify_tifxyz(d1 / "out_batch" / "sheet-0001" / "tifxyz");

        // Native recto mode uses the same field, with one isolated CT band.
        Array isolated = ct;
        for (std::size_t i = 0; i < isolated.data.size(); ++i) {
            const double dx = static_cast<double>(i % nx) * sp - cx;
            const double dy = static_cast<double>((i / nx) % ny) * sp - cy;
            isolated.data[i] = std::abs(std::hypot(dx, dy) - 100.0) < 21.0 ? 180 : 0;
        }
        save_array(d1 / "isolated.npy", isolated);
        auto recto_recipe = [&](const std::string& name, const std::string& mode, bool pixel, int stride) {
            Json::Object obj = read_json(write_s1_cfg(name, R"("level": 0)")).object();
            obj["ct"] = Json(std::string("isolated.npy"));
            obj["turn_metric"] = Json(Json::Object{{"coarse_stride", Json(Json::Number{std::to_string(stride)})}});
            obj["sheet_lock"] = Json(Json::Object{
                {"surface_side", Json(std::string("recto"))}, {"pixel_lock", Json(pixel)}, {"recto_edges", Json(mode)}});
            std::ofstream(d1 / name) << Json(std::move(obj)).dump();
            return d1 / name;
        };
        check(!ref0.at("sheet_lock").has("recto_edges"), "legacy output must omit recto diagnostics");
        for (const std::string mode : {"pair", "guarded"}) {
            const auto config = recto_recipe(mode + ".json", mode, false, 1);
            const auto out = parse_json(extract_sheet(config, d1 / ("out_" + mode)));
            const auto& lock = out.at("sheet_lock");
            const auto& record = lock.at("recto_edges");
            check(record.at("mode").str() == mode && record.at("pairs").size_value() > 0 &&
                  record.at("moved").size_value() > 0 && record.at("thickness_median_um").number() > 25 &&
                  lock.at("pixels_refined").size_value() == 0, "native opposed edges with no pixel relock");
            check(out.at("faces").size_value() == ref0.at("faces").size_value(), "recto preserves face count");
            check((mode == "guarded") == (record.at("perimeter_pinned").size_value() > 0),
                  "guarded mode pins the perimeter");
        }
        for (const auto& cfg : {recto_recipe("bad_pixel.json", "pair", true, 1),
                                recto_recipe("bad_stride.json", "guarded", false, 2),
                                recto_recipe("bad_mode.json", "unknown", false, 1)}) {
            bool rejected = false;
            const Path destination = d1 / ("bad_" + cfg.filename().string());
            try {
                (void)extract_sheet(cfg, destination);
            } catch (const std::invalid_argument& e) {
                rejected = std::string(e.what()).find("recto_edges") != std::string::npos;
            }
            check(rejected && !fs::exists(destination), "reject unsupported native recto configuration");
        }

        // Descending level_range [1, 0] preserves requested order.
        const Json bat_desc = parse_json(extract_sheet(
            write_s1_cfg("batch_desc.json", "\"level_range\": [1, 0]"), d1 / "out_batch_desc"));
        check(bat_desc.at("sheets_complete").size_value() == 2 &&
                  bat_desc.at("sheets").array()[0].at("level").number() == 1.0 &&
                  bat_desc.at("sheets").array()[1].at("level").number() == 0.0,
              "control13 s1 descending level_range ordering");

        // Error validations
        auto expect_throw = [&](const std::string& fname, const std::string& lline, const std::string& extra) {
            bool threw = false;
            try {
                (void)extract_sheet(write_s1_cfg(fname, lline, extra), d1 / ("out_" + fname));
            } catch (const std::exception&) {
                threw = true;
            }
            check(threw, "control13 expected throw for " + fname);
        };
        expect_throw("fit_invalid.json", R"("level": 0)", R"(, "material_fit":{"max_shift_px":-1})");
        expect_throw("fit_npy.json", R"("level": 0)", R"(, "write_npy":false, "material_fit":{})");
        expect_throw("zero_limit.json", R"("level": 0)", R"(, "turn_metric":{"limit":0})");
        expect_throw("unit_limit.json", R"("level": 0)", R"(, "turn_metric":{"limit":1})");
        expect_throw("dup.json", "\"levels\": [0, 0]", "");
        expect_throw("dup_neg0.json", "\"levels\": [0.0, -0.0]", "");
        expect_throw("both.json", "\"level\": 0, \"levels\": [0, 1]", "");
        expect_throw("overflow_rng.json", "\"level_range\": [-9223372036854775808, 9223372036854775807]", "");
        expect_throw("bad_c.json", "\"level\": 0", ",\n  \"tiff_compression_level\": 0");
        expect_throw("bad_bs.json", "\"level\": 0", ",\n  \"batch_size\": 2");
        expect_throw("bad_bs0.json", "\"levels\": [0, 1]", ",\n  \"batch_size\": 0");
        expect_throw("bad_flat.json", "\"levels\": [0, 1]", ",\n  \"flattening\": \"isospiral\"");
        // write_npy=false without ct must throw
        {
            const Path p_noct = d1 / "noct_nonpy.json";
            std::ofstream f(p_noct);
            f << "{\"schema\":\"sprezzatura-sheet-extract-v1\",\"field\":\"wf.npy\","
                 "\"grid\":{\"origin_xyz\":[0,0,0],\"spacing_xyz\":[10,10,10]},"
                 "\"sheet_step\":1.0,\"level\":0,\"write_npy\":false,"
                 "\"turn\":{\"umbilicus\":[[240,240,0],[240,240,110]],\"h\":1,\"phase\":0}}\n";
            f.close();
            bool threw = false;
            try { (void)extract_sheet(p_noct, d1 / "out_noct_nonpy"); }
            catch (const std::exception&) { threw = true; }
            check(threw, "control13 write_npy=false without ct must throw");
        }
    }

    // 2. Coarse-stride (coarse_stride == 2) batch with level_range [-9, -8], shared cfield + shared Z-slab wave,
    //    write_npy=false, tiff_compression_level=1, verified bit-exact against single-level level=-8.
    {
        const Path d2 = cdir / "s2";
        fs::create_directories(d2);
        const std::size_t bz = 1920, by = 36, bx = 36;
        const double bsp = 10.0;
        const double bcx = 18.0 * bsp, bcy = 18.0 * bsp;
        Array bf{{bz, by, bx}, std::vector<double>(bz * by * bx, 0.0), "<f8"};
        Array bct{{bz, by, bx}, std::vector<double>(bz * by * bx, 20.0), "<f8"};
        for (std::size_t z = 0; z < bz; ++z) {
            for (std::size_t y = 0; y < by; ++y) {
                const double dy = static_cast<double>(y) * bsp - bcy;
                for (std::size_t x = 0; x < bx; ++x) {
                    const double dx = static_cast<double>(x) * bsp - bcx;
                    const double r = std::hypot(dx, dy);
                    double th = std::atan2(dy, dx);
                    if (th < 0.0) th += 2.0 * kPi;
                    const std::size_t off = (z * by + y) * bx + x;
                    // r=85 -> level -9, r=125 -> level -8 (40 um sheet spacing).
                    bf.data[off] = -9.0 + (r - 85.0) / 40.0 + th / (2.0 * kPi);
                    const double dr9 = r - 83.0;
                    const double dr8 = r - 127.0;
                    bct.data[off] = 20.0 + 180.0 * std::exp(-0.5 * (dr9 / 6.0) * (dr9 / 6.0))
                                         + 180.0 * std::exp(-0.5 * (dr8 / 6.0) * (dr8 / 6.0));
                }
            }
        }
        save_array(d2 / "wf.npy", bf);
        save_array(d2 / "ct.npy", bct);
        auto write_s2_cfg = [&](const std::string& fname, const std::string& level_line,
                                const std::string& extra = "") -> Path {
            const Path p = d2 / fname;
            std::ofstream f(p);
            f << "{\n"
              << "  \"schema\": \"sprezzatura-sheet-extract-v1\",\n"
              << "  \"field\": \"wf.npy\",\n"
              << "  \"ct\": \"ct.npy\",\n"
              << "  \"grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
              << "  \"ct_grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
              << "  \"sheet_step\": 1.0,\n"
              << "  " << level_line << ",\n"
              << "  \"turn\": {\"umbilicus\": [[" << bcx << "," << bcy << ",0],[" << bcx << "," << bcy << ","
              << (static_cast<double>(bz - 1) * bsp) << "]], \"h\": 1, \"phase\": 0},\n"
              << "  \"flattening\": \"turn-slim\", \"require_mask\": false,\n"
              << "  \"z_band_planes\": 960, \"pitch_um\": 40.0, \"offsets_um\": [0.0],\n"
              << "  \"sheet_lock\": {\"enabled\": true, \"max_shift_sheets\": 0.25}" << extra << "\n"
              << "}\n";
            return p;
        };
        const Json ref8 = parse_json(extract_sheet(write_s2_cfg("single_m8.json", "\"level\": -8"), d2 / "out_m8"));
        const Json bat = parse_json(extract_sheet(
            write_s2_cfg("batch_s2.json", "\"level_range\": [-9, -8]",
                         ",\n  \"batch_size\": 2,\n  \"write_npy\": false,\n  \"tiff_compression_level\": 1"),
            d2 / "out_batch_s2"));
        check(bat.at("mode").str() == "batch" && bat.at("sheets_complete").size_value() == 2 &&
                  bat.at("sheets_empty").size_value() == 0,
              "control13 s2 batch counts");
        check(!bat.at("write_npy").boolean() && bat.at("tiff_compression_level").size_value() == 1,
              "control13 s2 receipt flags");
        const Path sh1 = d2 / "out_batch_s2" / "sheet-0001";
        check(!fs::exists(sh1 / "xyz.npy") && !fs::exists(sh1 / "mesh.obj") && fs::exists(sh1 / "tifxyz/VERIFIED.json"),
              "control13 s2 write_npy=false must omit npy/obj and keep verified tifxyz");
        verify_tifxyz(d2 / "out_batch_s2" / "sheet-0000" / "tifxyz");
        verify_tifxyz(sh1 / "tifxyz");
        const Json sub1 = read_json(sh1 / "SHEET-EXTRACT.json");
        check(sub1.at("covered_pixels").size_value() == ref8.at("covered_pixels").size_value(),
              "control13 s2 level -8 covered_pixels parity");
        check(std::abs(sub1.at("sheet_lock").at("ct_gain_mean").number() -
                       ref8.at("sheet_lock").at("ct_gain_mean").number()) < 1e-9,
              "control13 s2 level -8 ct_gain_mean parity");

        // All-vetoed sheet (coarse mesh exists, but full-res require_mask=true with zero mask clears all pixels)
        // must produce a consistent EMPTY receipt with grid_shape=[0,0], vertices=0, and no z_bands.
        Array zmask{{bz, by, bx}, std::vector<double>(bz * by * bx, 0.0), "|b1"};
        save_array(d2 / "zero_mask.npy", zmask, "|b1");
        const Path p_veto = d2 / "batch_veto.json";
        {
            std::ofstream f(p_veto);
            f << "{\n"
              << "  \"schema\": \"sprezzatura-sheet-extract-v1\",\n"
              << "  \"field\": \"wf.npy\", \"mask\": \"zero_mask.npy\", \"ct\": \"ct.npy\",\n"
              << "  \"grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
              << "  \"ct_grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
              << "  \"sheet_step\": 1.0, \"levels\": [-8],\n"
              << "  \"turn\": {\"umbilicus\": [[" << bcx << "," << bcy << ",0],[" << bcx << "," << bcy << ","
              << (static_cast<double>(bz - 1) * bsp) << "]], \"h\": 1, \"phase\": 0},\n"
              << "  \"flattening\": \"turn-slim\", \"require_mask\": true,\n"
              << "  \"z_band_planes\": 960, \"pitch_um\": 40.0, \"offsets_um\": [0.0],\n"
              << "  \"sheet_lock\": {\"enabled\": true, \"max_shift_sheets\": 0.25}\n"
              << "}\n";
        }
        const Json veto_bat = parse_json(extract_sheet(p_veto, d2 / "out_batch_veto"));
        check(veto_bat.at("sheets_complete").size_value() == 0 && veto_bat.at("sheets_empty").size_value() == 1,
              "control13 all-vetoed batch must report 1 empty sheet");
        const Json veto_sub = read_json(d2 / "out_batch_veto" / "sheet-0000" / "SHEET-EXTRACT.json");
        check(veto_sub.at("status").str() == "EMPTY" &&
                  veto_sub.at("vertices").size_value() == 0 &&
                  veto_sub.at("covered_pixels").size_value() == 0 &&
                  veto_sub.at("grid_shape").array()[0].size_value() == 0 &&
                  veto_sub.at("grid_shape").array()[1].size_value() == 0 &&
                  !veto_sub.has("z_bands"),
              "control13 all-vetoed EMPTY receipt inconsistency");
    }
    std::cout << "control13 PASS: multi-level batch mode (stride 1 & coarse stride 2), write_npy=false, zlib=1\n";
}

void test_control14_chunk_minmax_index(const Path& root) {
    const Path dir = root / "c14_chunk_idx";
    fs::create_directories(dir);

    // 1. Unit test ChunkMinMaxIndex on a synthetic Zarr v2 directory (non-aligned slabs + NaN + tamper).
    const Path zdir = dir / "field.zarr";
    fs::create_directories(zdir);
    const std::size_t nz = 20, ny = 32, nx = 32;
    const std::size_t cz = 8, cy = 8, cx = 8; // grid: 3 x 4 x 4 = 48 chunks
    {
        std::ofstream mf(zdir / ".zarray", std::ios::binary);
        mf << "{\"chunks\":[8,8,8],\"compressor\":null,\"dtype\":\"<f4\",\"fill_value\":0.0,"
           << "\"filters\":null,\"order\":\"C\",\"shape\":[20,32,32],\"zarr_format\":2}\n";
    }
    // Write raw uncompressed float32 chunks with linear ramp in X: W(z,y,x) = -20.0 + 0.5 * x (range [-20, -4.5])
    // Put a NaN in chunk (2, 3, 3) to verify non-finite chunks are never skipped.
    Array full{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
    for (std::size_t z = 0; z < nz; ++z) {
        for (std::size_t y = 0; y < ny; ++y) {
            for (std::size_t x = 0; x < nx; ++x) {
                double v = -20.0 + 0.5 * static_cast<double>(x);
                if (z == 19 && y == 31 && x == 31) v = std::numeric_limits<double>::quiet_NaN();
                full.data[(z * ny + y) * nx + x] = v;
            }
        }
    }
    const std::size_t gz = (nz + cz - 1) / cz, gy = (ny + cy - 1) / cy, gx = (nx + cx - 1) / cx;
    for (std::size_t iz = 0; iz < gz; ++iz) {
        for (std::size_t iy = 0; iy < gy; ++iy) {
            for (std::size_t ix = 0; ix < gx; ++ix) {
                std::vector<float> buf(cz * cy * cx, 0.0f);
                for (std::size_t dz = 0; dz < cz; ++dz) {
                    const std::size_t fz = iz * cz + dz;
                    if (fz >= nz) continue;
                    for (std::size_t dy = 0; dy < cy; ++dy) {
                        const std::size_t fy = iy * cy + dy;
                        if (fy >= ny) continue;
                        for (std::size_t dx = 0; dx < cx; ++dx) {
                            const std::size_t fx = ix * cx + dx;
                            if (fx >= nx) continue;
                            buf[(dz * cy + dy) * cx + dx] = static_cast<float>(full.data[(fz * ny + fy) * nx + fx]);
                        }
                    }
                }
                const std::string key = std::to_string(iz) + "." + std::to_string(iy) + "." + std::to_string(ix);
                std::ofstream cf(zdir / key, std::ios::binary);
                cf.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size() * sizeof(float)));
            }
        }
    }

    auto builder = ChunkMinMaxIndex::create_for_zarr(zdir, {nz, ny, nx}, {cz, cy, cx});
    check(builder.has_value() && !builder->is_complete(), "control14 builder created unpopulated");
    // Feed in 2 non-chunk-aligned slabs: [0, 11) and [11, 20)
    for (const auto& [b0, b1] : std::array<std::pair<std::size_t, std::size_t>, 2>{{{0, 11}, {11, 20}}}) {
        Array slab{{b1 - b0, ny, nx}, std::vector<double>((b1 - b0) * ny * nx, 0.0), "<f8"};
        std::copy(full.data.begin() + static_cast<std::ptrdiff_t>(b0 * ny * nx),
                  full.data.begin() + static_cast<std::ptrdiff_t>(b1 * ny * nx),
                  slab.data.begin());
        builder->update_from_slab(b0, b1, slab);
    }
    check(builder->is_complete(), "control14 non-aligned slabs must complete index");
    check(builder->save_for_zarr(zdir), "control14 save_for_zarr succeeded");
    check(fs::exists(ChunkMinMaxIndex::sidecar_path(zdir)), "control14 sidecar file exists");

    auto loaded = ChunkMinMaxIndex::load_for_zarr(zdir, {nz, ny, nx}, {cz, cy, cx});
    check(loaded.has_value() && loaded->is_complete(), "control14 load_for_zarr round-trip");
    // Target [-19.5, -18.5] only hits ix=0 ([-20, -16.5]) + halo ix=1; ix=2 is strictly skipped,
    // while chunk (2, 3, 3) has NaN so (2, 3, 3) and its 1-chunk halo remain active!
    const auto active = loaded->active_chunks_for_range(-19.5, -18.5);
    check(active[(0 * gy + 0) * gx + 0] == 1, "control14 overlapping chunk ix=0 active");
    check(active[(0 * gy + 0) * gx + 1] == 1, "control14 1-chunk halo ix=1 active");
    check(active[(0 * gy + 0) * gx + 2] == 0, "control14 far chunk (0,0,2) skipped");
    check(active[(0 * gy + 0) * gx + 3] == 0, "control14 far chunk (0,0,3) skipped");
    check(active[(2 * gy + 3) * gx + 3] == 1, "control14 NaN chunk (2,3,3) never skipped");

    // Wrong shape or tampered metadata must cleanly invalidate index.
    check(!ChunkMinMaxIndex::load_for_zarr(zdir, {nz + 1, ny, nx}, {cz, cy, cx}).has_value(),
          "control14 mismatched shape rejected");
    {
        std::ofstream mf(zdir / ".zarray", std::ios::binary | std::ios::app);
        mf << " ";
    }
    check(!ChunkMinMaxIndex::load_for_zarr(zdir, {nz, ny, nx}, {cz, cy, cx}).has_value(),
          "control14 tampered metadata SHA-256 rejected");

    // 2. End-to-end extract_sheet parity on a Zarr v2 spiral volume exercising coarse_stride=2:
    //    First run builds <zarr_dir>.chunk_minmax_v1.bin; second run reads it and skips far chunks.
    const Path e2e = dir / "e2e";
    fs::create_directories(e2e);
    // v_est = 1920 * 1.4 * (36 + 36) = 193,536 > 190,000 => coarse_stride == 2
    const std::size_t bz = 1920, by = 36, bx = 36;
    const std::size_t bcz = 480, bcy = 9, bcx_c = 9;
    const double bsp = 10.0;
    const double bcx = 18.0 * bsp, bcy_m = 18.0 * bsp;
    const Path fzarr = e2e / "wf.zarr";
    fs::create_directories(fzarr);
    {
        std::ofstream mf(fzarr / ".zarray", std::ios::binary);
        mf << "{\"chunks\":[480,9,9],\"compressor\":null,\"dtype\":\"<f4\",\"fill_value\":0.0,"
           << "\"filters\":null,\"order\":\"C\",\"shape\":[1920,36,36],\"zarr_format\":2}\n";
    }
    Array bct{{bz, by, bx}, std::vector<double>(bz * by * bx, 30.0), "<u1"};
    std::vector<float> bwf(bz * by * bx, 0.0f);
    for (std::size_t y = 0; y < by; ++y) {
        for (std::size_t x = 0; x < bx; ++x) {
            const double dx = static_cast<double>(x) * bsp - bcx;
            const double dy = static_cast<double>(y) * bsp - bcy_m;
            const double rr = std::hypot(dx, dy);
            const double th = std::atan2(dy, dx);
            const double w = -12.0 + rr / 22.0 + th / (2.0 * kPi);
            const double d8 = std::abs(w - (-8.0 + th / (2.0 * kPi)));
            const double ct_v = d8 < 0.2 ? 210.0 : 30.0;
            for (std::size_t z = 0; z < bz; ++z) {
                bwf[(z * by + y) * bx + x] = static_cast<float>(w);
                bct.data[(z * by + y) * bx + x] = ct_v;
            }
        }
    }
    for (std::size_t iz = 0; iz < bz / bcz; ++iz) {
        for (std::size_t iy = 0; iy < by / bcy; ++iy) {
            for (std::size_t ix = 0; ix < bx / bcx_c; ++ix) {
                std::vector<float> buf(bcz * bcy * bcx_c, 0.0f);
                for (std::size_t dz = 0; dz < bcz; ++dz)
                    for (std::size_t dy = 0; dy < bcy; ++dy)
                        for (std::size_t dx = 0; dx < bcx_c; ++dx)
                            buf[(dz * bcy + dy) * bcx_c + dx] =
                                bwf[((iz * bcz + dz) * by + (iy * bcy + dy)) * bx + (ix * bcx_c + dx)];
                std::ofstream cf(fzarr / (std::to_string(iz) + "." + std::to_string(iy) + "." + std::to_string(ix)),
                                 std::ios::binary);
                cf.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size() * sizeof(float)));
            }
        }
    }
    save_array(e2e / "ct.npy", bct, "<u1");
    const Path cfg_p = e2e / "cfg.json";
    {
        std::ofstream f(cfg_p);
        f << "{\n"
          << "  \"schema\": \"sprezzatura-sheet-extract-v1\",\n"
          << "  \"field\": \"wf.zarr\", \"ct\": \"ct.npy\",\n"
          << "  \"grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
          << "  \"ct_grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
          << "  \"sheet_step\": 1.0, \"level\": -8,\n"
          << "  \"turn\": {\"umbilicus\": [[" << bcx << "," << bcy_m << ",0],[" << bcx << "," << bcy_m << ","
          << (static_cast<double>(bz - 1) * bsp) << "]], \"h\": 1, \"phase\": 0},\n"
          << "  \"flattening\": \"turn-slim\", \"require_mask\": false,\n"
          << "  \"z_band_planes\": 960, \"pitch_um\": 40.0, \"offsets_um\": [0.0],\n"
          << "  \"write_npy\": false, \"tiff_compression_level\": 1,\n"
          << "  \"sheet_lock\": {\"enabled\": true, \"max_shift_sheets\": 0.25}\n"
          << "}\n";
    }
    // Run 1: builds sidecar index automatically.
    check(!fs::exists(ChunkMinMaxIndex::sidecar_path(fzarr)), "control14 sidecar absent before run 1");
    const Json r1 = parse_json(extract_sheet(cfg_p, e2e / "out1"));
    check(fs::exists(ChunkMinMaxIndex::sidecar_path(fzarr)), "control14 run 1 persisted sidecar index");
    // Run 2: uses sidecar index to skip far chunks and must match Run 1 identically.
    const Json r2 = parse_json(extract_sheet(cfg_p, e2e / "out2"));
    check(r1.at("covered_pixels").size_value() == r2.at("covered_pixels").size_value(),
          "control14 indexed vs unindexed covered_pixels parity");
    check(r1.at("vertices").size_value() == r2.at("vertices").size_value(),
          "control14 indexed vs unindexed vertices parity");
    check(std::abs(r1.at("sheet_lock").at("ct_gain_mean").number() -
                   r2.at("sheet_lock").at("ct_gain_mean").number()) < 1e-9,
          "control14 indexed vs unindexed ct_gain_mean parity");
    std::cout << "control14 PASS: ChunkMinMaxIndex persistence, invalidation, halo & extract_sheet parity\n";
}

void test_control15_grid_smooth_and_normal_orientation(const Path& dir) {
    // 1. Exact 2D masked Gaussian parity (with hole + unmasked NaN) and multi-strip boundary parity (h > 512).
    {
        const std::size_t h = 40, w = 48;
        Grid g;
        g.mask = {{h, w}, std::vector<double>(h * w, 1.0), "|b1"};
        g.xyz = {{h, w, 3}, std::vector<double>(h * w * 3, 0.0), "<f8"};
        g.normals = {{h, w, 3}, std::vector<double>(h * w * 3, 0.0), "<f8"};
        const double nan_v = std::numeric_limits<double>::quiet_NaN();
        for (std::size_t r = 0; r < h; ++r) {
            for (std::size_t c = 0; c < w; ++c) {
                const std::size_t pid = r * w + c;
                const bool hole = (r >= 15 && r <= 21 && c >= 18 && c <= 25);
                if (hole) {
                    g.mask.data[pid] = 0.0;
                    g.xyz.data[pid * 3 + 0] = nan_v;
                    g.xyz.data[pid * 3 + 1] = nan_v;
                    g.xyz.data[pid * 3 + 2] = nan_v;
                    continue;
                }
                const double x = static_cast<double>(c) * 8.64;
                const double y = static_cast<double>(r) * 8.64;
                const double z = 5.0 * std::sin(0.35 * static_cast<double>(c)) *
                                 std::cos(0.25 * static_cast<double>(r));
                g.xyz.data[pid * 3 + 0] = x;
                g.xyz.data[pid * 3 + 1] = y;
                g.xyz.data[pid * 3 + 2] = z;
                g.normals.data[pid * 3 + 2] = 1.0;
            }
        }
        const Array orig_xyz = g.xyz;
        const double sigma = 3.0;
        GridSmoothOptions opt;
        opt.sigma_px = sigma;
        opt.orient_normals = true;
        const GridSmoothReport rep = smooth_grid_and_orient_normals(g, opt, nullptr);
        check(rep.normals_oriented && rep.negative_edges_after == 0,
              "control15a expected zero negative edges after smoothing");
        check(rep.pixels_smoothed == h * w - 7 * 8, "control15a covered pixel count mismatch");

        const int rad = static_cast<int>(std::ceil(4.0 * sigma));
        const double inv_2s2 = 0.5 / (sigma * sigma);
        double max_err = 0.0;
        for (std::size_t r = 0; r < h; ++r) {
            for (std::size_t c = 0; c < w; ++c) {
                const std::size_t pid = r * w + c;
                if (!(g.mask.data[pid] > 0.0)) {
                    check(std::isnan(g.xyz.data[pid * 3 + 0]), "control15a unmasked pixel must stay untouched");
                    continue;
                }
                double sw = 0.0, sx = 0.0, sy = 0.0, sz = 0.0;
                for (int dr = -rad; dr <= rad; ++dr) {
                    const int rr = static_cast<int>(r) + dr;
                    if (rr < 0 || rr >= static_cast<int>(h)) continue;
                    for (int dc = -rad; dc <= rad; ++dc) {
                        const int cc = static_cast<int>(c) + dc;
                        if (cc < 0 || cc >= static_cast<int>(w)) continue;
                        const std::size_t q = static_cast<std::size_t>(rr) * w + static_cast<std::size_t>(cc);
                        if (!(g.mask.data[q] > 0.0)) continue;
                        const double kw = std::exp(-(dr * dr + dc * dc) * inv_2s2);
                        sw += kw;
                        sx += kw * orig_xyz.data[q * 3 + 0];
                        sy += kw * orig_xyz.data[q * 3 + 1];
                        sz += kw * orig_xyz.data[q * 3 + 2];
                    }
                }
                max_err = std::max(max_err, std::abs(g.xyz.data[pid * 3 + 0] - sx / sw));
                max_err = std::max(max_err, std::abs(g.xyz.data[pid * 3 + 1] - sy / sw));
                max_err = std::max(max_err, std::abs(g.xyz.data[pid * 3 + 2] - sz / sw));
            }
        }
        check(max_err < 1e-11, "control15a exact 2D masked Gaussian mismatch: " + std::to_string(max_err));
    }

    // 1b. Multi-strip boundary exactness: 3+ strips (h=1150), short final strip (h=515), and max sigma=64.
    {
        auto verify_strip_case = [&](std::size_t h, std::size_t w, double sigma,
                                     const std::vector<std::pair<std::size_t, std::size_t>>& row_ranges,
                                     double tol, const std::string& label) {
            Grid g;
            g.mask = {{h, w}, std::vector<double>(h * w, 1.0), "|b1"};
            g.xyz = {{h, w, 3}, std::vector<double>(h * w * 3, 0.0), "<f8"};
            g.normals = {{h, w, 3}, std::vector<double>(h * w * 3, 0.0), "<f8"};
            for (std::size_t r = 0; r < h; ++r) {
                for (std::size_t c = 0; c < w; ++c) {
                    const std::size_t pid = r * w + c;
                    g.xyz.data[pid * 3 + 0] = static_cast<double>(c) * 10.0 +
                                              1.5 * std::cos(0.13 * static_cast<double>(r));
                    g.xyz.data[pid * 3 + 1] = static_cast<double>(r) * 10.0 +
                                              1.2 * std::sin(0.19 * static_cast<double>(c));
                    g.xyz.data[pid * 3 + 2] = 4.0 * std::sin(0.21 * static_cast<double>(r) +
                                                             0.17 * static_cast<double>(c));
                    g.normals.data[pid * 3 + 2] = 1.0;
                }
            }
            const Array orig_xyz = g.xyz;
            GridSmoothOptions opt;
            opt.sigma_px = sigma;
            opt.orient_normals = true;
            const GridSmoothReport rep = smooth_grid_and_orient_normals(g, opt, nullptr);
            check(rep.negative_edges_after == 0, label + " expected 0 negative edges");

            const int rad = static_cast<int>(std::ceil(4.0 * sigma));
            const double inv_2s2 = 0.5 / (sigma * sigma);
            double seam_err = 0.0;
            for (const auto& [rb, re] : row_ranges) {
                for (std::size_t r = rb; r <= re; ++r) {
                    for (std::size_t c = 0; c < w; ++c) {
                        const std::size_t pid = r * w + c;
                        double sw = 0.0, sx = 0.0, sy = 0.0, sz = 0.0;
                        for (int dr = -rad; dr <= rad; ++dr) {
                            const int rr = static_cast<int>(r) + dr;
                            if (rr < 0 || rr >= static_cast<int>(h)) continue;
                            for (int dc = -rad; dc <= rad; ++dc) {
                                const int cc = static_cast<int>(c) + dc;
                                if (cc < 0 || cc >= static_cast<int>(w)) continue;
                                const std::size_t q = static_cast<std::size_t>(rr) * w + static_cast<std::size_t>(cc);
                                const double kw = std::exp(-(dr * dr + dc * dc) * inv_2s2);
                                sw += kw;
                                sx += kw * orig_xyz.data[q * 3 + 0];
                                sy += kw * orig_xyz.data[q * 3 + 1];
                                sz += kw * orig_xyz.data[q * 3 + 2];
                            }
                        }
                        const double rx = sx / sw, ry = sy / sw, rz = sz / sw;
                        seam_err = std::max(seam_err, std::abs(g.xyz.data[pid * 3 + 0] - rx) / std::max(1.0, std::abs(rx)));
                        seam_err = std::max(seam_err, std::abs(g.xyz.data[pid * 3 + 1] - ry) / std::max(1.0, std::abs(ry)));
                        seam_err = std::max(seam_err, std::abs(g.xyz.data[pid * 3 + 2] - rz) / std::max(1.0, std::abs(rz)));
                    }
                }
            }
            std::ostringstream oss;
            oss << std::scientific << seam_err;
            check(seam_err < tol, label + " relative seam error: " + oss.str());
        };
        // 3 strips (0..512, 512..1024, 1024..1150) exercising middle-strip commit + re-stage.
        verify_strip_case(1150, 24, 4.0, {{490, 535}, {1000, 1045}}, 1e-11, "control15b_3strip");
        // Short final strip (out_h = 3 < rad = 16).
        verify_strip_case(515, 20, 4.0, {{495, 514}}, 1e-11, "control15b_short_tail");
        // Max sigma = 64.0 (rad = 256, strip_h = 513).
        verify_strip_case(540, 10, 64.0, {{505, 539}}, 1e-10, "control15b_sigma64");
    }

    // 2. High-frequency radial jitter suppression on R=1500 um cylinder (d_normal_5x: >0.30 -> <0.05),
    //    explicit orient_normals=false behavior, and S-fold overhang continuity.
    {
        const std::size_t h = 160, w = 200;
        const double R = 1500.0;
        const double pitch = 8.64;
        const std::vector<Vec> axis{{0.0, 0.0, 0.0}, {0.0, 0.0, 2000.0}};

        Grid g_jit;
        g_jit.mask = {{h, w}, std::vector<double>(h * w, 1.0), "|b1"};
        g_jit.xyz = {{h, w, 3}, std::vector<double>(h * w * 3, 0.0), "<f8"};
        g_jit.normals = {{h, w, 3}, std::vector<double>(h * w * 3, 0.0), "<f8"};
        for (std::size_t r = 0; r < h; ++r) {
            const double z = static_cast<double>(r) * pitch;
            for (std::size_t c = 0; c < w; ++c) {
                const std::size_t pid = r * w + c;
                const double th = (static_cast<double>(c) * pitch) / R;
                // Deterministic pseudo-random +/- 3.5 um sandpaper jitter like pixel_lock noise.
                const std::uint64_t hsh = (pid * 6364136223846793005ULL + 1442695040888963407ULL) >> 33;
                const double jitter = (static_cast<double>(hsh % 1001) / 500.0 - 1.0) * 3.5;
                const double rad_p = R + jitter;
                g_jit.xyz.data[pid * 3 + 0] = rad_p * std::cos(th);
                g_jit.xyz.data[pid * 3 + 1] = rad_p * std::sin(th);
                g_jit.xyz.data[pid * 3 + 2] = z;
            }
        }
        // Compute unsmoothed centered-difference normals to measure raw 5 * d_normal.
        for (std::size_t r = 0; r < h; ++r) {
            for (std::size_t c = 0; c < w; ++c) {
                const std::size_t pid = r * w + c;
                const std::size_t cl = c > 0 ? c - 1 : c;
                const std::size_t cr = c + 1 < w ? c + 1 : c;
                const std::size_t ru = r > 0 ? r - 1 : r;
                const std::size_t rd = r + 1 < h ? r + 1 : r;
                const Vec du{
                    g_jit.xyz.data[(r * w + cr) * 3 + 0] - g_jit.xyz.data[(r * w + cl) * 3 + 0],
                    g_jit.xyz.data[(r * w + cr) * 3 + 1] - g_jit.xyz.data[(r * w + cl) * 3 + 1],
                    g_jit.xyz.data[(r * w + cr) * 3 + 2] - g_jit.xyz.data[(r * w + cl) * 3 + 2],
                };
                const Vec dv{
                    g_jit.xyz.data[(rd * w + c) * 3 + 0] - g_jit.xyz.data[(ru * w + c) * 3 + 0],
                    g_jit.xyz.data[(rd * w + c) * 3 + 1] - g_jit.xyz.data[(ru * w + c) * 3 + 1],
                    g_jit.xyz.data[(rd * w + c) * 3 + 2] - g_jit.xyz.data[(ru * w + c) * 3 + 2],
                };
                Vec n{du[1] * dv[2] - du[2] * dv[1], du[2] * dv[0] - du[0] * dv[2], du[0] * dv[1] - du[1] * dv[0]};
                const double len = std::hypot(n[0], std::hypot(n[1], n[2]));
                if (len > 1e-12) {
                    n[0] /= len; n[1] /= len; n[2] /= len;
                }
                // Deliberately invert ~35% of normals (including seed pixel 0) to test propagation.
                const double sgn = (pid == 0 || (pid % 3 == 0)) ? -1.0 : 1.0;
                g_jit.normals.data[pid * 3 + 0] = sgn * n[0];
                g_jit.normals.data[pid * 3 + 1] = sgn * n[1];
                g_jit.normals.data[pid * 3 + 2] = sgn * n[2];
            }
        }
        const Array orig_xyz_jit = g_jit.xyz;

        Grid g_raw = g_jit;
        GridSmoothOptions opt_orient;
        opt_orient.sigma_px = 0.0;
        opt_orient.orient_normals = true;
        const GridSmoothReport rep_raw = smooth_grid_and_orient_normals(g_raw, opt_orient, &axis);
        check(g_raw.xyz.data == orig_xyz_jit.data, "control15c orient-only must not modify XYZ");
        check(rep_raw.displacement_um_median == 0.0, "control15c orient-only displacement must be 0");
        check(rep_raw.negative_edges_before > 1000, "control15c expected injected flipped edges");
        check(rep_raw.negative_edges_after == 0, "control15c orient-only must eliminate negative edges");
        check(rep_raw.normal_outward_fraction > 0.99, "control15c outward vote failed");
        check(rep_raw.d_normal_5x_median > 0.30,
              "control15c raw jittered d_normal_5x expected >0.30, got " + std::to_string(rep_raw.d_normal_5x_median));

        // Explicit orient_normals=false with sigma>0 must NOT run MST orientation.
        Grid g_noor = g_jit;
        GridSmoothOptions opt_noor;
        opt_noor.sigma_px = 4.0;
        opt_noor.orient_normals = false;
        const GridSmoothReport rep_noor = smooth_grid_and_orient_normals(g_noor, opt_noor, &axis);
        check(!rep_noor.normals_oriented, "control15c orient_normals=false must stay false");
        check(rep_noor.uv_normal_sign == 1, "control15c orient_normals=false must keep uv_normal_sign=1");
        check(rep_noor.negative_edges_after > 1000,
              "control15c orient_normals=false should preserve locally flipped signs");

        GridSmoothOptions opt_s8;
        opt_s8.sigma_px = 8.0;
        opt_s8.orient_normals = true;
        const GridSmoothReport rep_s8 = smooth_grid_and_orient_normals(g_jit, opt_s8, &axis);
        check(rep_s8.negative_edges_after == 0, "control15c sigma=8 expected 0 negative edges");
        check(rep_s8.normal_outward_fraction > 0.999,
              "control15c sigma=8 expected outward normals, got " + std::to_string(rep_s8.normal_outward_fraction));
        check(rep_s8.d_normal_5x_median < 0.05,
              "control15c sigma=8 d_normal_5x should drop near physical ~0.03, got " +
                  std::to_string(rep_s8.d_normal_5x_median));
        // Measure interior displacement (outside the 4*sigma=32 px free boundary halo) and overall median.
        std::vector<double> interior_disp;
        for (std::size_t r = 32; r + 32 < h; ++r) {
            for (std::size_t c = 32; c + 32 < w; ++c) {
                const std::size_t pid = r * w + c;
                const double dx = g_jit.xyz.data[pid * 3 + 0] - orig_xyz_jit.data[pid * 3 + 0];
                const double dy = g_jit.xyz.data[pid * 3 + 1] - orig_xyz_jit.data[pid * 3 + 1];
                const double dz = g_jit.xyz.data[pid * 3 + 2] - orig_xyz_jit.data[pid * 3 + 2];
                interior_disp.push_back(std::sqrt(dx * dx + dy * dy + dz * dz));
            }
        }
        const double int_disp_med = percentile(interior_disp, 0.5);
        check(int_disp_med < 3.5, "control15c sigma=8 interior median displacement too large: " +
                                      std::to_string(int_disp_med));
        check(rep_s8.displacement_um_median < 6.0,
              "control15c sigma=8 overall median displacement too large: " +
                  std::to_string(rep_s8.displacement_um_median));

        // 2b. S-fold overhang test: normal bends backward in middle of strip so per-pixel radial sign
        //     would flip, yet MST propagation must keep 0 negative edges and outward open majority.
        Grid g_sfold;
        const std::size_t sh = 24, sw = 96;
        g_sfold.mask = {{sh, sw}, std::vector<double>(sh * sw, 1.0), "|b1"};
        g_sfold.xyz = {{sh, sw, 3}, std::vector<double>(sh * sw * 3, 0.0), "<f8"};
        g_sfold.normals = {{sh, sw, 3}, std::vector<double>(sh * sw * 3, 0.0), "<f8"};
        for (std::size_t c = 0; c < sw; ++c) {
            const double t = static_cast<double>(c) / static_cast<double>(sw - 1);
            // Smooth S-curve in (r, theta) that briefly reverses orientation in the middle fold.
            const double th = -0.35 + 0.70 * t - 0.14 * std::sin(2.0 * kPi * std::clamp((t - 0.35) / 0.30, 0.0, 1.0));
            const double rr = 400.0 + 40.0 * std::sin(kPi * std::clamp((t - 0.35) / 0.30, 0.0, 1.0));
            for (std::size_t r = 0; r < sh; ++r) {
                const std::size_t pid = r * sw + c;
                g_sfold.xyz.data[pid * 3 + 0] = rr * std::cos(th);
                g_sfold.xyz.data[pid * 3 + 1] = rr * std::sin(th);
                g_sfold.xyz.data[pid * 3 + 2] = static_cast<double>(r) * 10.0;
                g_sfold.normals.data[pid * 3 + 0] = ((c % 4 == 0) ? -1.0 : 1.0) * std::cos(th);
                g_sfold.normals.data[pid * 3 + 1] = ((c % 4 == 0) ? -1.0 : 1.0) * std::sin(th);
            }
        }
        GridSmoothOptions opt_sf;
        opt_sf.sigma_px = 1.5;
        opt_sf.orient_normals = true;
        const GridSmoothReport rep_sf = smooth_grid_and_orient_normals(g_sfold, opt_sf, &axis);
        check(rep_sf.negative_edges_after == 0, "control15d S-fold must maintain 0 negative edges");
        check(rep_sf.normal_outward_fraction > 0.65 && rep_sf.normal_outward_fraction < 0.95,
              "control15d S-fold expected outward majority with inward overhang, got " +
                  std::to_string(rep_sf.normal_outward_fraction));
        std::cout << "control15a-d PASS: d_normal_5x " << rep_raw.d_normal_5x_median
                  << " -> " << rep_s8.d_normal_5x_median
                  << " (int_disp=" << int_disp_med
                  << ", neg_edges " << rep_raw.negative_edges_before << " -> " << rep_s8.negative_edges_after
                  << ", sfold_out=" << rep_sf.normal_outward_fraction << ")\n";
    }

    // 3. End-to-end extract_sheet integration (dW/dr > 0, inward dW/dr < 0 + turn_metric strict,
    //    npy readback verification, orient_grid_normals=false / alone, batch mode, validation).
    {
        const Path sub = dir / "grid_smooth_e2e";
        fs::create_directories(sub);
        const std::size_t nz = 24, ny = 36, nx = 36;
        const double sp = 10.0;
        const double cx = 18.0 * sp, cy = 18.0 * sp;
        Array fld_pos{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
        Array fld_neg{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
        Array ct{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 30.0), "<u1"};
        for (std::size_t y = 0; y < ny; ++y) {
            for (std::size_t x = 0; x < nx; ++x) {
                const double dx = static_cast<double>(x) * sp - cx;
                const double dy = static_cast<double>(y) * sp - cy;
                const double rr = std::hypot(dx, dy);
                const double th = std::atan2(dy, dx);
                const double wv_pos = -12.0 + rr / 22.0 + th / (2.0 * kPi);
                const double wv_neg = 12.0 - rr / 22.0 + th / (2.0 * kPi);
                const double d8 = std::abs(wv_pos - (-8.0 + th / (2.0 * kPi)));
                const double ctv = d8 < 0.25 ? 200.0 : 30.0;
                for (std::size_t z = 0; z < nz; ++z) {
                    const std::size_t idx = (z * ny + y) * nx + x;
                    fld_pos.data[idx] = wv_pos;
                    fld_neg.data[idx] = wv_neg;
                    ct.data[idx] = ctv;
                }
            }
        }
        save_array(sub / "field.npy", fld_pos);
        save_array(sub / "field_neg.npy", fld_neg);
        save_array(sub / "ct.npy", ct, "<u1");

        auto write_cfg = [&](const Path& p, const std::string& fld_name, const std::string& level_spec,
                             const std::string& extra) {
            std::ofstream f(p);
            f << "{\n"
              << "  \"schema\": \"sprezzatura-sheet-extract-v1\",\n"
              << "  \"field\": \"" << fld_name << "\", \"ct\": \"ct.npy\",\n"
              << "  \"grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
              << "  \"ct_grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
              << "  \"sheet_step\": 1.0, " << level_spec << ",\n"
              << "  \"turn\": {\"umbilicus\": [[" << cx << "," << cy << ",0],[" << cx << "," << cy << ","
              << (static_cast<double>(nz - 1) * sp) << "]], \"h\": 1, \"phase\": 0},\n"
              << "  \"flattening\": \"turn-slim\", \"require_mask\": false,\n"
              << "  \"pitch_um\": 10.0, \"offsets_um\": [-10.0, 0.0, 10.0],\n"
              << "  \"sheet_lock\": {\"enabled\": true, \"max_shift_sheets\": 0.25}"
              << extra << "\n}\n";
        };

        auto verify_exported_npy = [&](const Path& out_dir, const Json& gs, const std::string& tag) {
            const Array xyz = load_array(out_dir / "xyz.npy");
            const Array nrm = load_array(out_dir / "normals.npy");
            const Array msk = load_array(out_dir / "mask.npy");
            const std::size_t gh = msk.shape[0];
            const std::size_t gw = msk.shape[1];
            std::size_t valid_cnt = 0, neg_edges = 0, rad_cnt = 0, out_cnt = 0;
            std::vector<double> dn_vals;
            auto unit_n = [&](std::size_t pid) -> Vec {
                const double nx_v = nrm.data[pid * 3 + 0];
                const double ny_v = nrm.data[pid * 3 + 1];
                const double nz_v = nrm.data[pid * 3 + 2];
                const double len = std::hypot(nx_v, std::hypot(ny_v, nz_v));
                check(std::abs(len - 1.0) < 1e-6, tag + " non-unit exported normal");
                return {nx_v / len, ny_v / len, nz_v / len};
            };
            for (std::size_t r = 0; r < gh; ++r) {
                for (std::size_t c = 0; c < gw; ++c) {
                    const std::size_t pid = r * gw + c;
                    if (!(msk.data[pid] > 0.0)) continue;
                    ++valid_cnt;
                    const Vec na = unit_n(pid);
                    const double rx = xyz.data[pid * 3 + 0] - cx;
                    const double ry = xyz.data[pid * 3 + 1] - cy;
                    if (std::hypot(rx, ry) > 1e-6) {
                        ++rad_cnt;
                        if (na[0] * rx + na[1] * ry > 0.0) ++out_cnt;
                    }
                    if (c + 1 < gw && msk.data[pid + 1] > 0.0) {
                        const Vec nb = unit_n(pid + 1);
                        if (na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2] < 0.0) ++neg_edges;
                    }
                    if (r + 1 < gh && msk.data[pid + gw] > 0.0) {
                        const Vec nb = unit_n(pid + gw);
                        if (na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2] < 0.0) ++neg_edges;
                    }
                    if (r > 0 && r + 1 < gh && c > 0 && c + 1 < gw &&
                        msk.data[pid - 1] > 0.0 && msk.data[pid + 1] > 0.0 &&
                        msk.data[pid - gw] > 0.0 && msk.data[pid + gw] > 0.0) {
                        const Vec nl = unit_n(pid - 1), nr = unit_n(pid + 1);
                        const Vec nu = unit_n(pid - gw), nd = unit_n(pid + gw);
                        double s2 = 0.0;
                        for (int k = 0; k < 3; ++k) {
                            const double d1 = 0.5 * (nr[k] - nl[k]);
                            const double d2 = 0.5 * (nd[k] - nu[k]);
                            s2 += d1 * d1 + d2 * d2;
                        }
                        dn_vals.push_back(5.0 * std::sqrt(s2));
                    }
                }
            }
            check(valid_cnt == gs.at("pixels_smoothed").size_value(),
                  tag + " pixels_smoothed mismatch vs xyz/mask readback");
            check(neg_edges == gs.at("negative_edges_after").size_value(),
                  tag + " negative_edges_after mismatch vs normals.npy readback");
            const double out_frac = rad_cnt > 0 ? static_cast<double>(out_cnt) / static_cast<double>(rad_cnt) : 0.0;
            check(std::abs(out_frac - gs.at("normal_outward_fraction").number()) < 1e-6,
                  tag + " normal_outward_fraction mismatch vs readback");
            if (!dn_vals.empty()) {
                const double med_dn = percentile(dn_vals, 0.5);
                check(std::abs(med_dn - gs.at("d_normal_5x_median").number()) < 1e-6,
                      tag + " d_normal_5x_median mismatch vs readback");
            }
        };

        // 3a) Default disabled omits grid_smooth.
        const Path cfg_default = sub / "cfg_default.json";
        write_cfg(cfg_default, "field.npy", "\"level\": -8", "");
        const Json r_def = parse_json(extract_sheet(cfg_default, sub / "out_default"));
        check(!r_def.has("grid_smooth"), "control15e default receipt must omit grid_smooth");

        // 3b) dW/dr > 0 with grid_smooth_sigma_px=4.0 + readback parity against receipt.
        const Path cfg_sm = sub / "cfg_smooth.json";
        write_cfg(cfg_sm, "field.npy", "\"level\": -8", ",\n  \"grid_smooth_sigma_px\": 4.0");
        const Path out_sm = sub / "out_smooth";
        const Json r_sm = parse_json(extract_sheet(cfg_sm, out_sm));
        check(r_sm.has("grid_smooth"), "control15e receipt missing grid_smooth");
        const auto& gs = r_sm.at("grid_smooth");
        check(std::abs(gs.at("sigma_px").number() - 4.0) < 1e-12, "control15e sigma_px mismatch");
        check(gs.at("normals_oriented").boolean(), "control15e normals_oriented should default true");
        check(gs.at("uv_normal_sign").integer() == 1, "control15e dW/dr>0 expected uv_normal_sign=1");
        check(gs.at("negative_edges_after").size_value() == 0, "control15e negative_edges_after must be 0");
        check(gs.at("normal_outward_fraction").number() > 0.95,
              "control15e normal_outward_fraction expected >0.95");
        check(r_sm.at("turn_metric").at("export_xyz").at("normal_disagreements").size_value() == 0,
              "control15e export_xyz normal_disagreements must be 0");
        check(r_sm.at("turn_metric").at("tifxyz").at("normal_disagreements").size_value() == 0,
              "control15e tifxyz normal_disagreements must be 0");
        verify_exported_npy(out_sm, gs, "control15e_pos");

        // 3c) Explicit orient_grid_normals=false with sigma>0, and orient_grid_normals=true alone.
        const Path cfg_noor = sub / "cfg_noor.json";
        write_cfg(cfg_noor, "field.npy", "\"level\": -8",
                  ",\n  \"grid_smooth_sigma_px\": 4.0,\n  \"orient_grid_normals\": false");
        const Json r_noor = parse_json(extract_sheet(cfg_noor, sub / "out_noor"));
        check(r_noor.has("grid_smooth") && !r_noor.at("grid_smooth").at("normals_oriented").boolean(),
              "control15e explicit orient_grid_normals=false must be honored");
        check(r_noor.at("grid_smooth").at("uv_normal_sign").integer() == 1,
              "control15e orient_grid_normals=false must report uv_normal_sign=1");

        const Path cfg_oronly = sub / "cfg_oronly.json";
        write_cfg(cfg_oronly, "field.npy", "\"level\": -8", ",\n  \"orient_grid_normals\": true");
        const Json r_oronly = parse_json(extract_sheet(cfg_oronly, sub / "out_oronly"));
        check(r_oronly.has("grid_smooth") &&
                  r_oronly.at("grid_smooth").at("sigma_px").number() == 0.0 &&
                  r_oronly.at("grid_smooth").at("normals_oriented").boolean() &&
                  r_oronly.at("grid_smooth").at("displacement_um_median").number() == 0.0 &&
                  r_oronly.at("grid_smooth").at("negative_edges_after").size_value() == 0,
              "control15e orient_grid_normals-only check failed");

        // 3d) Inward-gradient (dW/dr < 0) + turn-slim + turn_metric strict: true!
        const Path cfg_neg_or = sub / "cfg_neg_orient.json";
        write_cfg(cfg_neg_or, "field_neg.npy", "\"level\": 8",
                  ",\n  \"orient_grid_normals\": true,\n  \"turn_metric\": {\"limit\": 0.35, \"strict\": true}");
        const Path out_neg_or = sub / "out_neg_orient";
        const Json r_neg_or = parse_json(extract_sheet(cfg_neg_or, out_neg_or));
        check(r_neg_or.at("turn_metric").at("passed").boolean(),
              "control15e dW/dr<0 orient-only strict turn_metric must pass");
        check(r_neg_or.at("turn_metric").at("export_xyz").at("normal_disagreements").size_value() == 0 &&
                  r_neg_or.at("turn_metric").at("tifxyz").at("normal_disagreements").size_value() == 0,
              "control15e dW/dr<0 orient-only normal_disagreements must be 0");
        check(r_neg_or.at("grid_smooth").at("uv_normal_sign").integer() == -1,
              "control15e dW/dr<0 expected uv_normal_sign=-1");
        check(r_neg_or.at("grid_smooth").at("normal_outward_fraction").number() > 0.95,
              "control15e dW/dr<0 normals must face outward");
        verify_exported_npy(out_neg_or, r_neg_or.at("grid_smooth"), "control15e_neg_or");

        // Inward-gradient with gentle sigma=0.5 passes strict turn_metric with 0 normal_disagreements.
        const Path cfg_neg_sm_strict = sub / "cfg_neg_smooth_strict.json";
        write_cfg(cfg_neg_sm_strict, "field_neg.npy", "\"level\": 8",
                  ",\n  \"grid_smooth_sigma_px\": 0.5,\n  \"orient_grid_normals\": true,"
                  "\n  \"turn_metric\": {\"limit\": 0.50, \"strict\": true}");
        const Path out_neg_sm_strict = sub / "out_neg_smooth_strict";
        const Json r_neg_sm_strict = parse_json(extract_sheet(cfg_neg_sm_strict, out_neg_sm_strict));
        check(r_neg_sm_strict.at("turn_metric").at("passed").boolean(),
              "control15e dW/dr<0 sigma=0.5 strict turn_metric must pass");
        check(r_neg_sm_strict.at("turn_metric").at("export_xyz").at("normal_disagreements").size_value() == 0 &&
                  r_neg_sm_strict.at("turn_metric").at("tifxyz").at("normal_disagreements").size_value() == 0,
              "control15e dW/dr<0 sigma=0.5 normal_disagreements must be 0");
        check(r_neg_sm_strict.at("grid_smooth").at("uv_normal_sign").integer() == -1 &&
                  r_neg_sm_strict.at("grid_smooth").at("displacement_um_median").number() > 0.0,
              "control15e dW/dr<0 sigma=0.5 expected uv_normal_sign=-1 and positive smoothing displacement");
        verify_exported_npy(out_neg_sm_strict, r_neg_sm_strict.at("grid_smooth"), "control15e_neg_sm_strict");

        // Inward-gradient with larger sigma=2.0 has 0 normal_disagreements and 0 singular faces,
        // while honestly reporting boundary shrinkage in turn_metric.export_xyz.
        const Path cfg_neg_sm = sub / "cfg_neg_smooth.json";
        write_cfg(cfg_neg_sm, "field_neg.npy", "\"level\": 8",
                  ",\n  \"grid_smooth_sigma_px\": 2.0,\n  \"orient_grid_normals\": true,"
                  "\n  \"turn_metric\": {\"limit\": 0.50, \"strict\": false}");
        const Path out_neg_sm = sub / "out_neg_smooth";
        const Json r_neg_sm = parse_json(extract_sheet(cfg_neg_sm, out_neg_sm));
        check(r_neg_sm.at("turn_metric").at("export_xyz").at("normal_disagreements").size_value() == 0 &&
                  r_neg_sm.at("turn_metric").at("tifxyz").at("normal_disagreements").size_value() == 0 &&
                  r_neg_sm.at("turn_metric").at("export_xyz").at("singular").size_value() == 0,
              "control15e dW/dr<0 sigma=2.0 normal_disagreements and singular must be 0");
        check(r_neg_sm.at("grid_smooth").at("uv_normal_sign").integer() == -1 &&
                  r_neg_sm.at("grid_smooth").at("normal_outward_fraction").number() > 0.95,
              "control15e dW/dr<0 sigma=2.0 expected uv_normal_sign=-1 and outward normals");
        verify_exported_npy(out_neg_sm, r_neg_sm.at("grid_smooth"), "control15e_neg_sm");

        // 3e) Batch mode with nonempty + empty levels.
        const Path cfg_batch = sub / "cfg_batch.json";
        write_cfg(cfg_batch, "field.npy", "\"levels\": [-8, 50]", ",\n  \"grid_smooth_sigma_px\": 2.0");
        const Path out_batch = sub / "out_batch";
        const Json r_batch = parse_json(extract_sheet(cfg_batch, out_batch));
        const auto& b_sheets = r_batch.at("sheets").array();
        check(b_sheets.size() == 2, "control15e batch expected 2 sheets");
        check(b_sheets[0].at("status").str() == "COMPLETE" && b_sheets[0].has("grid_smooth") &&
                  b_sheets[0].at("grid_smooth").at("negative_edges_after").size_value() == 0,
              "control15e batch nonempty summary missing valid grid_smooth");
        check(b_sheets[1].at("status").str() == "EMPTY" && !b_sheets[1].has("grid_smooth"),
              "control15e batch empty summary must omit grid_smooth");
        const Json sub0 = read_json(out_batch / "sheet-0000" / "SHEET-EXTRACT.json");
        const Json sub1 = read_json(out_batch / "sheet-0001" / "SHEET-EXTRACT.json");
        check(sub0.has("grid_smooth") && !sub1.has("grid_smooth"),
              "control15e batch per-sheet receipts grid_smooth mismatch");
        verify_exported_npy(out_batch / "sheet-0000", sub0.at("grid_smooth"), "control15e_batch0");

        // 3f) Validation rejections (CLI JSON + direct C++ API).
        auto expect_cfg_throw = [&](const std::string& name, const std::string& extra) {
            const Path cp = sub / (name + ".json");
            write_cfg(cp, "field.npy", "\"level\": -8", extra);
            bool threw = false;
            try {
                (void)extract_sheet(cp, sub / ("out_" + name));
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            check(threw, "control15e expected invalid_argument for " + name);
        };
        expect_cfg_throw("bad_neg_sigma", ",\n  \"grid_smooth_sigma_px\": -1.0");
        expect_cfg_throw("bad_big_sigma", ",\n  \"grid_smooth_sigma_px\": 64.5");
        expect_cfg_throw("bad_sigma_mat", ",\n  \"grid_smooth_sigma_px\": 4.0,\n  \"material_fit\": {}");
        expect_cfg_throw("bad_orient_mat", ",\n  \"orient_grid_normals\": true,\n  \"material_fit\": {}");

        auto expect_api_throw = [&](Grid g_bad, GridSmoothOptions o_bad, const std::string& label) {
            bool threw = false;
            try {
                (void)smooth_grid_and_orient_normals(g_bad, o_bad, nullptr);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            check(threw, "control15e API expected invalid_argument for " + label);
        };
        Grid tiny_g;
        tiny_g.mask = {{2, 2}, std::vector<double>(4, 1.0), "|b1"};
        tiny_g.xyz = {{2, 2, 3}, std::vector<double>(12, 0.0), "<f8"};
        tiny_g.normals = {{2, 2, 3}, std::vector<double>(12, 0.0), "<f8"};
        expect_api_throw(tiny_g, {std::numeric_limits<double>::quiet_NaN(), true, 0.3}, "NaN sigma");
        expect_api_throw(tiny_g, {std::numeric_limits<double>::infinity(), true, 0.3}, "+inf sigma");
        expect_api_throw(tiny_g, {65.0, true, 0.3}, "sigma > 64");
        expect_api_throw(tiny_g, {1.0, true, 1.0}, "radial_seed_min_cos > 0.99");
        Grid ovf_g = tiny_g;
        ovf_g.mask.shape = {std::numeric_limits<std::size_t>::max() / 2, 4};
        expect_api_throw(ovf_g, {1.0, true, 0.3}, "h*w overflow");
        std::cout << "control15e PASS: extract_sheet e2e (+/-/batch/readback/validation)\n";
    }

    // 4. Degenerate, numerical, and topological boundary cases (control15f).
    {
        const double nan_v = std::numeric_limits<double>::quiet_NaN();
        const std::vector<Vec> axis{{0.0, 0.0, -100.0}, {0.0, 0.0, 500.0}};

        // 4a) h==1, w==1, h<rad, pixels_smoothed==0, disabled no-op bit-exactness.
        for (const auto& [dh, dw] : std::vector<std::pair<std::size_t, std::size_t>>{{1, 20}, {20, 1}, {5, 5}}) {
            Grid g;
            g.mask = {{dh, dw}, std::vector<double>(dh * dw, 1.0), "|b1"};
            g.xyz = {{dh, dw, 3}, std::vector<double>(dh * dw * 3, 0.0), "<f8"};
            g.normals = {{dh, dw, 3}, std::vector<double>(dh * dw * 3, 0.0), "<f8"};
            for (std::size_t i = 0; i < dh * dw; ++i) {
                g.xyz.data[i * 3 + 0] = 100.0 + static_cast<double>(i % dw) * 10.0;
                g.xyz.data[i * 3 + 1] = static_cast<double>(i / dw) * 10.0;
                g.xyz.data[i * 3 + 2] = 5.0 * std::sin(0.3 * static_cast<double>(i));
                g.normals.data[i * 3 + 0] = (i % 2 == 0) ? 1.0 : -1.0;
            }
            Grid g_noop = g;
            const auto rep_noop = smooth_grid_and_orient_normals(g_noop, {0.0, false, 0.3}, &axis);
            check(g_noop.xyz.data == g.xyz.data && g_noop.normals.data == g.normals.data &&
                      !rep_noop.normals_oriented && rep_noop.pixels_smoothed == 0,
                  "control15f disabled no-op altered grid");
            const auto rep = smooth_grid_and_orient_normals(g, {4.0, true, 0.3}, &axis);
            check(rep.pixels_smoothed == dh * dw && rep.negative_edges_after == 0,
                  "control15f small/1D grid failed");
            for (double v : g.xyz.data) check(std::isfinite(v), "control15f small grid nonfinite xyz");
            for (double v : g.normals.data) check(std::isfinite(v), "control15f small grid nonfinite nrm");
        }
        {
            Grid g_empty;
            g_empty.mask = {{8, 8}, std::vector<double>(64, 0.0), "|b1"};
            g_empty.xyz = {{8, 8, 3}, std::vector<double>(192, nan_v), "<f8"};
            g_empty.normals = {{8, 8, 3}, std::vector<double>(192, nan_v), "<f8"};
            const auto rep = smooth_grid_and_orient_normals(g_empty, {4.0, true, 0.3}, &axis);
            check(rep.pixels_smoothed == 0 && rep.normals_oriented, "control15f empty mask failed");
        }

        // 4b) mask>0 with NaN xyz, constant-XYZ degenerate tangents + NaN normals, large 1e200 normal, tiny sigma.
        {
            Grid g;
            g.mask = {{6, 6}, std::vector<double>(36, 1.0), "|b1"};
            g.xyz = {{6, 6, 3}, std::vector<double>(108, 42.0), "<f8"};
            g.normals = {{6, 6, 3}, std::vector<double>(108, nan_v), "<f8"};
            // Corrupt center pixel xyz with NaN while mask > 0.
            g.xyz.data[(3 * 6 + 3) * 3 + 0] = nan_v;
            // Put a huge finite normal {1e200, 0, 0} on pixel (0, 0).
            g.normals.data[0] = 1e200;
            g.normals.data[1] = 0.0;
            g.normals.data[2] = 0.0;
            Grid g_tiny = g;
            const auto rep_tiny = smooth_grid_and_orient_normals(g_tiny, {1e-200, false, 0.3}, nullptr);
            check(rep_tiny.pixels_smoothed == 35, "control15f NaN-xyz pixel must be excluded");
            check(std::abs(g_tiny.normals.data[0] - 1.0) < 1e-12 && g_tiny.normals.data[1] == 0.0 &&
                      g_tiny.normals.data[2] == 0.0,
                  "control15f 1e200 normal failed to normalize to {1,0,0}");
            // Neighbor of NaN-xyz pixel must remain finite 42.0 (no NaN leak, no kernel NaN).
            check(std::abs(g_tiny.xyz.data[(3 * 6 + 2) * 3 + 0] - 42.0) < 1e-12,
                  "control15f tiny sigma or NaN-xyz polluted neighbor");
            // Constant-XYZ + NaN normal falls back cleanly to {0, 0, 1}.
            check(std::abs(g_tiny.normals.data[(1 * 6 + 1) * 3 + 2] - 1.0) < 1e-12,
                  "control15f degenerate tangent + NaN normal fallback failed");
        }

        // 4c) Disconnected multi-component grid with opposite initial signs -> both oriented outward.
        {
            Grid g;
            g.mask = {{10, 20}, std::vector<double>(200, 0.0), "|b1"};
            g.xyz = {{10, 20, 3}, std::vector<double>(600, 0.0), "<f8"};
            g.normals = {{10, 20, 3}, std::vector<double>(600, 0.0), "<f8"};
            for (std::size_t r = 1; r < 9; ++r) {
                for (std::size_t c = 1; c < 19; ++c) {
                    if (c >= 8 && c <= 11) continue;  // 4-column gap separating two components
                    const std::size_t pid = r * 20 + c;
                    g.mask.data[pid] = 1.0;
                    const double th = static_cast<double>(c) * 0.05;
                    g.xyz.data[pid * 3 + 0] = 200.0 * std::cos(th);
                    g.xyz.data[pid * 3 + 1] = 200.0 * std::sin(th);
                    g.xyz.data[pid * 3 + 2] = static_cast<double>(r) * 10.0;
                    const double sgn = (c < 8) ? 1.0 : -1.0;
                    g.normals.data[pid * 3 + 0] = sgn * std::cos(th);
                    g.normals.data[pid * 3 + 1] = sgn * std::sin(th);
                }
            }
            const auto rep = smooth_grid_and_orient_normals(g, {0.0, true, 0.3}, &axis);
            check(rep.negative_edges_after == 0 && rep.normal_outward_fraction == 1.0,
                  "control15f multi-component outward orientation failed");
        }

        // 4d) Horizontal Z-plane with umbilicus (radial_strong == 0 fallback -> preserve_vote, uv_normal_sign=1).
        {
            Grid g;
            g.mask = {{12, 12}, std::vector<double>(144, 1.0), "|b1"};
            g.xyz = {{12, 12, 3}, std::vector<double>(432, 0.0), "<f8"};
            g.normals = {{12, 12, 3}, std::vector<double>(432, 0.0), "<f8"};
            for (std::size_t r = 0; r < 12; ++r) {
                for (std::size_t c = 0; c < 12; ++c) {
                    const std::size_t pid = r * 12 + c;
                    g.xyz.data[pid * 3 + 0] = 50.0 + static_cast<double>(c) * 10.0;
                    g.xyz.data[pid * 3 + 1] = 50.0 + static_cast<double>(r) * 10.0;
                    g.xyz.data[pid * 3 + 2] = 100.0;
                    // Majority +Z (except 20% flipped -Z).
                    g.normals.data[pid * 3 + 2] = (pid % 5 == 0) ? -1.0 : 1.0;
                }
            }
            const auto rep = smooth_grid_and_orient_normals(g, {0.0, true, 0.3}, &axis);
            check(rep.negative_edges_after == 0 && rep.uv_normal_sign == 1,
                  "control15f horizontal Z-plane fallback failed");
            for (std::size_t i = 0; i < 144; ++i) {
                check(g.normals.data[i * 3 + 2] > 0.99, "control15f horizontal plane must preserve majority +Z");
            }
        }

        // 4e) Non-orientable normal loop around a mask hole (180-deg twist along a closed 1-px ring).
        {
            // 5x5 grid with 3x3 hole in center => 16-pixel closed 4-connected ring.
            Grid g;
            g.mask = {{5, 5}, std::vector<double>(25, 0.0), "|b1"};
            g.xyz = {{5, 5, 3}, std::vector<double>(75, 0.0), "<f8"};
            g.normals = {{5, 5, 3}, std::vector<double>(75, 0.0), "<f8"};
            const std::vector<std::pair<std::size_t, std::size_t>> ring{
                {0,0},{0,1},{0,2},{0,3},{0,4},
                {1,4},{2,4},{3,4},{4,4},
                {4,3},{4,2},{4,1},{4,0},
                {3,0},{2,0},{1,0}
            };
            for (std::size_t k = 0; k < ring.size(); ++k) {
                const std::size_t pid = ring[k].first * 5 + ring[k].second;
                g.mask.data[pid] = 1.0;
                g.xyz.data[pid * 3 + 0] = static_cast<double>(ring[k].second) * 10.0;
                g.xyz.data[pid * 3 + 1] = static_cast<double>(ring[k].first) * 10.0;
                const double ang = kPi * static_cast<double>(k) / static_cast<double>(ring.size());
                g.normals.data[pid * 3 + 0] = std::cos(ang);
                g.normals.data[pid * 3 + 1] = std::sin(ang);
                g.normals.data[pid * 3 + 2] = 0.0;
            }
            const auto rep = smooth_grid_and_orient_normals(g, {0.0, true, 0.3}, nullptr);
            // Any 180-deg continuous twist on a cycle must leave exactly 1 negative edge on the loop cut.
            check(rep.negative_edges_after == 1,
                  "control15f Mobius ring expected 1 minimal cut edge, got " +
                      std::to_string(rep.negative_edges_after));
        }

        // 4f) Short/wide grid (h=3, w=4000) and sparse horizontal band must report non-zero d_normal_5x & disp.
        {
            const std::size_t sh = 3, sw = 4000;
            Grid g;
            g.mask = {{sh, sw}, std::vector<double>(sh * sw, 1.0), "|b1"};
            g.xyz = {{sh, sw, 3}, std::vector<double>(sh * sw * 3, 0.0), "<f8"};
            g.normals = {{sh, sw, 3}, std::vector<double>(sh * sw * 3, 0.0), "<f8"};
            for (std::size_t r = 0; r < sh; ++r) {
                for (std::size_t c = 0; c < sw; ++c) {
                    const std::size_t pid = r * sw + c;
                    const double th = static_cast<double>(c) * 0.004;
                    g.xyz.data[pid * 3 + 0] = 500.0 * std::cos(th);
                    g.xyz.data[pid * 3 + 1] = 500.0 * std::sin(th);
                    g.xyz.data[pid * 3 + 2] = static_cast<double>(r) * 10.0;
                    g.normals.data[pid * 3 + 0] = std::cos(th);
                    g.normals.data[pid * 3 + 1] = std::sin(th);
                }
            }
            const auto rep = smooth_grid_and_orient_normals(g, {2.0, true, 0.3}, &axis);
            check(rep.d_normal_5x_median > 0.01 && rep.displacement_um_median > 0.0,
                  "control15f short/wide grid silently zeroed d_normal_5x or displacement");
        }
        {
            const std::size_t sh = 300, sw = 40;
            Grid g;
            g.mask = {{sh, sw}, std::vector<double>(sh * sw, 0.0), "|b1"};
            g.xyz = {{sh, sw, 3}, std::vector<double>(sh * sw * 3, nan_v), "<f8"};
            g.normals = {{sh, sw, 3}, std::vector<double>(sh * sw * 3, nan_v), "<f8"};
            for (std::size_t r = 150; r <= 152; ++r) {
                for (std::size_t c = 0; c < sw; ++c) {
                    const std::size_t pid = r * sw + c;
                    const double th = static_cast<double>(c) * 0.05;
                    g.mask.data[pid] = 1.0;
                    g.xyz.data[pid * 3 + 0] = 200.0 * std::cos(th);
                    g.xyz.data[pid * 3 + 1] = 200.0 * std::sin(th);
                    g.xyz.data[pid * 3 + 2] = static_cast<double>(r) * 10.0;
                    g.normals.data[pid * 3 + 0] = std::cos(th);
                    g.normals.data[pid * 3 + 1] = std::sin(th);
                    g.normals.data[pid * 3 + 2] = 0.0;
                }
            }
            const auto rep = smooth_grid_and_orient_normals(g, {2.0, true, 0.3}, &axis);
            check(rep.d_normal_5x_median > 0.05 && rep.displacement_um_median > 0.0,
                  "control15f sparse horizontal band silently zeroed stats");
        }
        std::cout << "control15f PASS: degenerate, numerical, multi-comp, Mobius, and wide/sparse stats\n";
    }
}

void test_control16_phase_calibration_3d(const Path& dir) {
    const double sp = 10.0;
    const std::size_t nz = 24, ny = 72, nx = 72;
    const Geometry geo{{0.0, 0.0, 0.0}, {sp, sp, sp}};
    const double cx = 35.5 * sp, cy = 35.5 * sp;
    const double pitch = 50.0;  // 5 voxels per turn
    const double sheet_step = 1.016;
    const double target_phase = 0.68;
    const double H_z = static_cast<double>(nz - 1) * sp;
    TurnOptions turn;
    turn.umbilicus = {{cx, cy, -sp}, {cx, cy, H_z + sp}};
    turn.h = -1;
    turn.phase = target_phase;

    auto wrap_h = [](double d) -> double {
        double r = std::remainder(d, 1.0);
        if (r >= 0.5) r -= 1.0;
        if (r < -0.5) r += 1.0;
        return r;
    };

    auto build_warped_scroll = [&](bool inward_grad, double ang_amp, double z_amp,
                                   bool touching_half, Array& fld_out, Array& ct_out) {
        fld_out = {{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
        ct_out = {{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
        for (std::size_t iz = 0; iz < nz; ++iz) {
            const double z = static_cast<double>(iz) * sp;
            for (std::size_t iy = 0; iy < ny; ++iy) {
                const double y = static_cast<double>(iy) * sp;
                for (std::size_t ix = 0; ix < nx; ++ix) {
                    const double x = static_cast<double>(ix) * sp;
                    const double dx = x - cx, dy = y - cy;
                    const double r = std::hypot(dx, dy);
                    double th = std::atan2(dy, dx);
                    if (th < 0.0) th += kTau;
                    const double a = th / kTau;
                    const double L_true = inward_grad ? (10.0 - r / pitch + a) : (-10.0 + r / pitch + a);
                    const double dp_true = ang_amp * std::sin(th) + z_amp * std::cos(kPi * z / H_z);
                    const double L_raw = L_true + dp_true;
                    // L = W / sheet_step - h * a => W = sheet_step * (L + h * a)
                    const double W_raw = sheet_step * (L_raw + static_cast<double>(turn.h) * a);

                    const double u = wrap_h(L_true - target_phase);
                    // Physically: H fibres (recto) are always toward umbilicus (smaller r),
                    // V fibres (verso) are always outward (larger r).
                    const double r_signed_u = inward_grad ? -u : u;
                    const double w_h = std::max(0.0, -std::sin(kTau * r_signed_u));
                    const double w_v = std::max(0.0,  std::sin(kTau * r_signed_u));
                    const double h_tex = std::cos(kTau * z / 32.0);    // H runs along theta -> varies in Z
                    const double v_tex = std::cos(36.0 * th);          // V runs along Z -> varies in theta
                    const bool is_touching = touching_half && (th < kPi);
                    const double ct_base = is_touching ? 120.0 : (110.0 + 45.0 * std::cos(kTau * u) + 0.04 * r);
                    const double ctv = std::round(
                        std::clamp(ct_base + 28.0 * w_h * h_tex + 28.0 * w_v * v_tex, 5.0, 250.0));
                    const std::size_t idx = (iz * ny + iy) * nx + ix;
                    fld_out.data[idx] = W_raw;
                    ct_out.data[idx] = ctv;
                }
            }
        }
    };

    // 16a) Large >1-turn smooth 3D phase warp (ang_amp=0.70, z_amp=0.25 -> 1.9 turns peak-to-peak!)
    //      verified in CT mode (exact recovery across 360 deg + Z + ramp immunity).
    {
        Array fld, ct;
        build_warped_scroll(false, 0.70, 0.25, false, fld, ct);
        SheetEvidence ev;
        ev.ct = &ct;
        ev.ct_geometry = geo;

        PhaseCalibrationOptions opt;
        opt.enabled = true;
        opt.mode = "ct";
        opt.lattice_spacing_um = 50.0;
        opt.band_turns = 0.0;
        opt.smoothness = 0.25;
        opt.max_slope_ratio = 0.40;
        opt.hv_patch_radius = 3;

        const auto lat = calibrate_field_phase_3d(
            &fld, {}, nullptr, geo, Shape{nz, ny, nx}, 0, nz, sheet_step, turn, ev, opt);
        check(lat.probes_accepted > 200, "control16a too few probes accepted: " + std::to_string(lat.probes_accepted));
        check(lat.wrapped_error_before_rms > 0.25,
              "control16a expected large pre-calibration phase error, got " +
                  std::to_string(lat.wrapped_error_before_rms));
        check(lat.wrapped_error_after_rms < 0.05,
              "control16a failed to collapse 1.9-turn 3D warp: after_rms=" +
                  std::to_string(lat.wrapped_error_after_rms));
        check(lat.correction_turns_max_abs > 0.60 && lat.correction_turns_max_abs <= opt.max_correction_turns,
              "control16a unexpected max correction: " + std::to_string(lat.correction_turns_max_abs));
        check(lat.max_slope_ratio <= opt.max_slope_ratio + 1e-9, "control16a slope ratio exceeded bound");

        Array fld_cal = fld;
        apply_phase_calibration(fld_cal, geo, lat, sheet_step);
        // Verify calibrated field matches L_true (mod 1) across the entire probed interior annulus.
        std::vector<double> errs;
        for (std::size_t iz = 5; iz + 5 < nz; iz += 2) {
            for (std::size_t iy = 8; iy + 8 < ny; iy += 2) {
                const double y = static_cast<double>(iy) * sp;
                for (std::size_t ix = 8; ix + 8 < nx; ix += 2) {
                    const double x = static_cast<double>(ix) * sp;
                    const double r = std::hypot(x - cx, y - cy);
                    if (r < 130.0 || r > 220.0) continue;
                    double th = std::atan2(y - cy, x - cx);
                    if (th < 0.0) th += kTau;
                    const double a = th / kTau;
                    const double L_true = -10.0 + r / pitch + a;
                    const double L_cal = fld_cal.data[(iz * ny + iy) * nx + ix] / sheet_step -
                                         static_cast<double>(turn.h) * a;
                    errs.push_back(std::abs(wrap_h(L_cal - L_true)));
                }
            }
        }
        const double med_err = percentile(errs, 0.5);
        const double p95_err = percentile(errs, 0.95);
        check(med_err < 0.035 && p95_err < 0.085,
              "control16a calibrated L error too high: med=" + std::to_string(med_err) +
                  " p95=" + std::to_string(p95_err));
        std::cout << "control16a PASS: 1.9-turn 3D warp rms " << lat.wrapped_error_before_rms
                  << " -> " << lat.wrapped_error_after_rms
                  << " (med_err=" << med_err << ", p95_err=" << p95_err << " turns)\n";
    }

    // 16b) H/V quadrature validation (both dW/dr > 0 and dW/dr < 0) + zero-air-gap touching contact rescue!
    {
        for (bool inward : {false, true}) {
            Array fld, ct;
            build_warped_scroll(inward, 0.55, 0.15, false, fld, ct);
            SheetEvidence ev;
            ev.ct = &ct;
            ev.ct_geometry = geo;
            PhaseCalibrationOptions opt;
            opt.enabled = true;
            opt.mode = "validate";
            opt.lattice_spacing_um = 60.0;
            opt.band_turns = 0.0;
            opt.smoothness = 0.35;
            opt.hv_patch_radius = 3;
            const auto lat = calibrate_field_phase_3d(
                &fld, {}, nullptr, geo, Shape{nz, ny, nx}, 0, nz, sheet_step, turn, ev, opt);
            check(lat.hv_ct_paired > 50, "control16b expected >50 paired CT+HV probes");
            check(lat.hv_ct_agreement_rms < 0.08 && std::abs(lat.hv_ct_bias_turns) < 0.05 &&
                      lat.hv_consistent_fraction > 0.90,
                  "control16b CT vs H/V quadrature disagreement (inward=" + std::to_string(inward) +
                      "): rms=" + std::to_string(lat.hv_ct_agreement_rms) +
                      " bias=" + std::to_string(lat.hv_ct_bias_turns) +
                      " cons=" + std::to_string(lat.hv_consistent_fraction));
        }

        // Half-touching scroll (theta in [0, pi) has ZERO air gap, constant mean CT=120, H/V fibres only!).
        Array fld_t, ct_t;
        build_warped_scroll(false, 0.55, 0.10, true, fld_t, ct_t);
        SheetEvidence ev_t;
        ev_t.ct = &ct_t;
        ev_t.ct_geometry = geo;

        PhaseCalibrationOptions opt_fuse;
        opt_fuse.enabled = true;
        opt_fuse.mode = "fuse";
        opt_fuse.lattice_spacing_um = 60.0;
        opt_fuse.band_turns = 0.0;
        opt_fuse.smoothness = 0.35;
        opt_fuse.hv_patch_radius = 3;
        opt_fuse.hv_weight = 1.0;
        const auto lat_fuse = calibrate_field_phase_3d(
            &fld_t, {}, nullptr, geo, Shape{nz, ny, nx}, 0, nz, sheet_step, turn, ev_t, opt_fuse);
        check(lat_fuse.hv_rescued_nodes > 30,
              "control16b fuse mode expected >30 touching-contact nodes rescued by H/V, got " +
                  std::to_string(lat_fuse.hv_rescued_nodes));
        check(lat_fuse.wrapped_error_after_rms < 0.06,
              "control16b fuse mode residual too high: " + std::to_string(lat_fuse.wrapped_error_after_rms));

        // Pure H/V quadrature mode ("hv") must also recover the 0.55-turn warp across the whole scroll.
        PhaseCalibrationOptions opt_hv = opt_fuse;
        opt_hv.mode = "hv";
        const auto lat_hv = calibrate_field_phase_3d(
            &fld_t, {}, nullptr, geo, Shape{nz, ny, nx}, 0, nz, sheet_step, turn, ev_t, opt_hv);
        check(lat_hv.ct_probes_accepted == 0 && lat_hv.hv_rescued_nodes == 0 && lat_hv.hv_probes_accepted > 100,
              "control16b hv-only mode probe accounting mismatch");
        check(lat_hv.wrapped_error_before_rms > 0.20 && lat_hv.wrapped_error_after_rms < 0.06,
              "control16b hv-only mode failed to unwrap warp: " +
                  std::to_string(lat_hv.wrapped_error_before_rms) + " -> " +
                  std::to_string(lat_hv.wrapped_error_after_rms));
        std::cout << "control16b PASS: CT+HV validate (+/- dW/dr) & touching-contact rescue="
                  << lat_fuse.hv_rescued_nodes << " (hv_rms=" << lat_hv.wrapped_error_after_rms << ")\n";
    }

    // 16c) End-to-end extract_sheet integration (uncalibrated vs calibrated, coarse_stride=1 & 2,
    //      batch zero-crossing check, save_lattice, flat-CT safety, and invalid config rejections).
    {
        const Path sub = dir / "phase_cal_e2e";
        fs::create_directories(sub);
        Array fld, ct;
        build_warped_scroll(false, 0.55, 0.15, false, fld, ct);
        save_array(sub / "field.npy", fld);
        save_array(sub / "ct.npy", ct, "<u1");

        Array ct_flat{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 100.0), "<u1"};
        save_array(sub / "ct_flat.npy", ct_flat, "<u1");

        auto write_cfg = [&](const Path& p, const std::string& ct_name, const std::string& level_spec,
                             const std::string& extra) {
            std::ofstream f(p);
            f << "{\n"
              << "  \"schema\": \"sprezzatura-sheet-extract-v1\",\n"
              << "  \"field\": \"field.npy\", \"ct\": \"" << ct_name << "\",\n"
              << "  \"grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
              << "  \"ct_grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
              << "  \"sheet_step\": 1.016, " << level_spec << ",\n"
              << "  \"turn\": {\"umbilicus\": [[" << cx << "," << cy << ",-10],[" << cx << "," << cy << ","
              << (H_z + 10.0) << "]], \"h\": -1, \"phase\": 0.68},\n"
              << "  \"flattening\": \"turn-slim\", \"require_mask\": false,\n"
              << "  \"pitch_um\": 10.0, \"offsets_um\": [0.0],\n"
              << "  \"sheet_lock\": false"
              << extra << "\n}\n";
        };

        auto measure_sheet_phase_err = [&](const Path& sheet_dir) -> double {
            const Array xyz = load_array(sheet_dir / "xyz.npy");
            const Array msk = load_array(sheet_dir / "mask.npy");
            std::vector<double> rad_errs;
            const std::size_t np = msk.data.size();
            for (std::size_t i = 0; i < np; ++i) {
                if (!(msk.data[i] > 0.0)) continue;
                const double x = xyz.data[i * 3 + 0], y = xyz.data[i * 3 + 1];
                const double r = std::hypot(x - cx, y - cy);
                double th = std::atan2(y - cy, x - cx);
                if (th < 0.0) th += kTau;
                const double L_true = -10.0 + r / pitch + th / kTau;
                rad_errs.push_back(std::abs(wrap_h(L_true - target_phase)) * pitch);
            }
            check(!rad_errs.empty(), "control16c empty sheet mask");
            return percentile(rad_errs, 0.5);
        };

        // Baseline uncalibrated (sheet_lock=false): phase warp pulls sheet far off true CT peak.
        const Path cfg_raw = sub / "cfg_raw.json";
        write_cfg(cfg_raw, "ct.npy", "\"level\": -7", "");
        const Path out_raw = sub / "out_raw";
        const Json r_raw = parse_json(extract_sheet(cfg_raw, out_raw));
        check(!r_raw.has("phase_calibration"), "control16c default receipt must omit phase_calibration");
        const double raw_err_um = measure_sheet_phase_err(out_raw);
        check(raw_err_um > 12.0, "control16c expected large uncalibrated error, got " + std::to_string(raw_err_um));

        // Calibrated (coarse_stride=1, mode="validate", save_lattice=true, grid_smooth_sigma_px=2.0).
        const Path cfg_cal1 = sub / "cfg_cal1.json";
        write_cfg(cfg_cal1, "ct.npy", "\"level\": -7",
                  ",\n  \"grid_smooth_sigma_px\": 2.0,"
                  "\n  \"phase_calibration\": {\"enabled\": true, \"mode\": \"validate\","
                  " \"lattice_spacing_um\": 60.0, \"band_turns\": 3.0, \"smoothness\": 0.35,"
                  " \"hv_patch_radius\": 3, \"save_lattice\": true}");
        const Path out_cal1 = sub / "out_cal1";
        const Json r_cal1 = parse_json(extract_sheet(cfg_cal1, out_cal1));
        check(r_cal1.has("phase_calibration") && r_cal1.has("grid_smooth"),
              "control16c receipt missing phase_calibration or grid_smooth");
        const auto& pc1 = r_cal1.at("phase_calibration");
        check(pc1.at("mode").str() == "validate" &&
                  pc1.at("wrapped_error_after_rms").number() < 0.06 &&
                  pc1.at("hv_consistent_fraction").number() > 0.85,
              "control16c validate receipt diagnostics out of range");
        check(fs::is_regular_file(out_cal1 / "phase_lattice.npy"),
              "control16c save_lattice did not write phase_lattice.npy");
        const Array saved_lat = load_array(out_cal1 / "phase_lattice.npy");
        check(saved_lat.shape.size() == 3 &&
                  saved_lat.shape[0] == pc1.at("lattice_shape_zyx").array()[0].size_value() &&
                  saved_lat.shape[1] == pc1.at("lattice_shape_zyx").array()[1].size_value() &&
                  saved_lat.shape[2] == pc1.at("lattice_shape_zyx").array()[2].size_value(),
              "control16c saved phase_lattice.npy shape mismatch");
        const double cal1_err_um = measure_sheet_phase_err(out_cal1);
        check(cal1_err_um < 4.0 && cal1_err_um * 3.0 < raw_err_um,
              "control16c calibrated stride=1 error did not drop cleanly: " +
                  std::to_string(raw_err_um) + " -> " + std::to_string(cal1_err_um));

        // Calibrated streaming coarse_stride=2 path.
        const Path cfg_cal2 = sub / "cfg_cal2.json";
        write_cfg(cfg_cal2, "ct.npy", "\"level\": -7",
                  ",\n  \"turn_metric\": {\"coarse_stride\": 2},"
                  "\n  \"phase_calibration\": {\"enabled\": true, \"mode\": \"ct\","
                  " \"lattice_spacing_um\": 60.0, \"band_turns\": 3.0, \"smoothness\": 0.35}");
        const Path out_cal2 = sub / "out_cal2";
        const Json r_cal2 = parse_json(extract_sheet(cfg_cal2, out_cal2));
        check(r_cal2.has("phase_calibration") && !r_cal2.at("phase_calibration").has("hv_ct_paired"),
              "control16c ct-only receipt should omit H/V fields");
        const double cal2_err_um = measure_sheet_phase_err(out_cal2);
        check(cal2_err_um < 4.5, "control16c calibrated stride=2 error too high: " + std::to_string(cal2_err_um));

        // Batch mode (2 adjacent turns sharing one continuous phase lattice -> 0 crossings!).
        const Path cfg_batch = sub / "cfg_batch.json";
        write_cfg(cfg_batch, "ct.npy", "\"levels\": [-7, -6]",
                  ",\n  \"phase_calibration\": {\"enabled\": true, \"mode\": \"fuse\","
                  " \"lattice_spacing_um\": 60.0, \"band_turns\": 3.0, \"smoothness\": 0.35,"
                  " \"hv_patch_radius\": 3, \"save_lattice\": true}");
        const Path out_batch = sub / "out_batch";
        const Json r_batch = parse_json(extract_sheet(cfg_batch, out_batch));
        check(r_batch.has("phase_calibration") && fs::is_regular_file(out_batch / "phase_lattice.npy"),
              "control16c batch missing phase_calibration or phase_lattice.npy");
        const double b0_err = measure_sheet_phase_err(out_batch / "sheet-0000");
        const double b1_err = measure_sheet_phase_err(out_batch / "sheet-0001");
        check(b0_err < 4.5 && b1_err < 4.5,
              "control16c batch sheets phase error too high: " +
                  std::to_string(b0_err) + ", " + std::to_string(b1_err));
        // Verify adjacent calibrated turns maintain strict positive radial separation (0 crossings).
        auto mean_radius_at_angle = [&](const Path& sheet_dir) {
            const Array xyz = load_array(sheet_dir / "xyz.npy");
            const Array msk = load_array(sheet_dir / "mask.npy");
            std::array<double, 12> sum_r{};
            std::array<std::size_t, 12> cnt{};
            for (std::size_t i = 0; i < msk.data.size(); ++i) {
                if (!(msk.data[i] > 0.0)) continue;
                const double x = xyz.data[i * 3 + 0] - cx, y = xyz.data[i * 3 + 1] - cy;
                double th = std::atan2(y, x);
                if (th < 0.0) th += kTau;
                const std::size_t b = std::min<std::size_t>(11, static_cast<std::size_t>(th / kTau * 12.0));
                sum_r[b] += std::hypot(x, y);
                ++cnt[b];
            }
            std::array<double, 12> out_r{};
            for (std::size_t b = 0; b < 12; ++b) out_r[b] = cnt[b] > 0 ? (sum_r[b] / static_cast<double>(cnt[b])) : 0.0;
            return out_r;
        };
        const auto r0_bins = mean_radius_at_angle(out_batch / "sheet-0000");
        const auto r1_bins = mean_radius_at_angle(out_batch / "sheet-0001");
        for (std::size_t b = 0; b < 12; ++b) {
            check(r1_bins[b] - r0_bins[b] > 35.0,
                  "control16c adjacent batch turn separation collapsed in sector " + std::to_string(b));
        }

        // Flat-CT degenerate case: 0 probes accepted, no crash, delta_phi == 0.
        const Path cfg_flat = sub / "cfg_flat.json";
        write_cfg(cfg_flat, "ct_flat.npy", "\"level\": -7",
                  ",\n  \"phase_calibration\": {\"enabled\": true, \"mode\": \"fuse\","
                  " \"lattice_spacing_um\": 70.0, \"hv_patch_radius\": 3}");
        const Json r_flat = parse_json(extract_sheet(cfg_flat, sub / "out_flat"));
        check(r_flat.at("phase_calibration").at("probes_accepted").size_value() == 0 &&
                  r_flat.at("phase_calibration").at("correction_turns_max_abs").number() == 0.0,
              "control16c flat-CT expected 0 accepted probes and 0 correction");

        // Validation rejections.
        auto expect_cfg_throw = [&](const std::string& name, const std::string& extra) {
            const Path cp = sub / (name + ".json");
            write_cfg(cp, "ct.npy", "\"level\": -7", extra);
            bool threw = false;
            try {
                (void)extract_sheet(cp, sub / ("out_" + name));
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            check(threw, "control16c expected invalid_argument for " + name);
        };
        expect_cfg_throw("bad_mode", ",\n  \"phase_calibration\": {\"mode\": \"bogus\"}");
        expect_cfg_throw("bad_spacing", ",\n  \"phase_calibration\": {\"lattice_spacing_um\": 10.0}");
        expect_cfg_throw("bad_slope", ",\n  \"phase_calibration\": {\"max_slope_ratio\": 0.9}");
        expect_cfg_throw("bad_smooth_hi", ",\n  \"phase_calibration\": {\"smoothness\": 1e9}");
        expect_cfg_throw("bad_disabled_obj",
                         ",\n  \"phase_calibration\": {\"enabled\": false, \"mode\": \"bogus\"}");
        std::cout << "control16c PASS: e2e err " << raw_err_um << " -> " << cal1_err_um
                  << " um (stride2=" << cal2_err_um << ", batch=" << b0_err << "/" << b1_err << ")\n";
    }

    // 16d) Review regression suite: C1 thin-slab default spacing, h=+1 genuine spiral W(theta),
    //      M1 S-fold/hairpin global H/V polarity, M2 remote ZarrCache sparse CT prefetch,
    //      M3/M4 minimax recentering & one-sided slope/magnitude guards, 2nd-harmonic rejection,
    //      disconnected MST component alignment, and direct C++ API validation.
    {
        // C1: Default lattice_spacing_um=1000 on thin 24-slice slab (span_z=230 um << 1000 um).
        {
            Array fld, ct;
            build_warped_scroll(false, 0.35, 0.05, false, fld, ct);
            SheetEvidence ev;
            ev.ct = &ct;
            ev.ct_geometry = geo;
            PhaseCalibrationOptions opt_def;
            opt_def.enabled = true;  // default lattice_spacing_um = 1000.0
            const auto lat = calibrate_field_phase_3d(
                &fld, {}, nullptr, geo, Shape{nz, ny, nx}, 0, nz, sheet_step, turn, ev, opt_def);
            check(lat.probes_attempted > 0 && lat.probes_accepted > 0,
                  "control16d C1 default spacing on thin slab produced 0 probes");
            check(lat.delta_phi.shape[0] == 2 && lat.wrapped_error_after_rms < lat.wrapped_error_before_rms,
                  "control16d C1 cell-centered lattice failed to reduce error on thin slab");
        }

        // Genuine spiral turn.h = +1 (both dW/dr > 0 and dW/dr < 0) where W varies with theta.
        {
            TurnOptions turn_pos = turn;
            turn_pos.h = 1;
            for (bool inward : {false, true}) {
                Array fld{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
                Array ct{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
                for (std::size_t iz = 0; iz < nz; ++iz) {
                    const double z = static_cast<double>(iz) * sp;
                    for (std::size_t iy = 0; iy < ny; ++iy) {
                        const double y = static_cast<double>(iy) * sp;
                        for (std::size_t ix = 0; ix < nx; ++ix) {
                            const double x = static_cast<double>(ix) * sp;
                            const double dx = x - cx, dy = y - cy;
                            const double r = std::hypot(dx, dy);
                            double th = std::atan2(dy, dx);
                            if (th < 0.0) th += kTau;
                            const double a = th / kTau;
                            const double dp_true = 0.45 * std::sin(th) + 0.10 * std::cos(kPi * z / H_z);
                            // L = W / sheet_step - h * a (h = +1) => W = sheet_step * (L + a).
                            // With L_hel = const +/- r/pitch + a, W_raw genuinely varies with theta (+2*a)!
                            const double L_hel = inward ? (10.0 - r / pitch + a) : (-10.0 + r / pitch + a);
                            const double L_hel_raw = L_hel + dp_true;
                            const double W_raw = sheet_step * (L_hel_raw + static_cast<double>(turn_pos.h) * a);
                            const double u = wrap_h(L_hel - target_phase);
                            const double r_signed_u = inward ? -u : u;
                            const double w_h = std::max(0.0, -std::sin(kTau * r_signed_u));
                            const double w_v = std::max(0.0, std::sin(kTau * r_signed_u));
                            const double h_tex = std::cos(kTau * z / 32.0);
                            const double v_tex = std::cos(36.0 * th);
                            const double ctv = std::round(std::clamp(
                                110.0 + 45.0 * std::cos(kTau * u) + 28.0 * w_h * h_tex + 28.0 * w_v * v_tex,
                                5.0, 250.0));
                            const std::size_t idx = (iz * ny + iy) * nx + ix;
                            fld.data[idx] = W_raw;
                            ct.data[idx] = ctv;
                        }
                    }
                }
                SheetEvidence ev;
                ev.ct = &ct;
                ev.ct_geometry = geo;
                PhaseCalibrationOptions opt;
                opt.enabled = true;
                opt.mode = "validate";
                opt.lattice_spacing_um = 60.0;
                opt.band_turns = 0.0;
                opt.smoothness = 0.35;
                opt.hv_patch_radius = 3;
                const auto lat = calibrate_field_phase_3d(
                    &fld, {}, nullptr, geo, Shape{nz, ny, nx}, 0, nz, sheet_step, turn_pos, ev, opt);
                check(lat.hv_ct_paired > 50 && lat.hv_consistent_fraction > 0.90 &&
                          lat.wrapped_error_after_rms < 0.06,
                      "control16d h=+1 genuine spiral failed (inward=" + std::to_string(inward) +
                          "): rms=" + std::to_string(lat.wrapped_error_after_rms) +
                          " cons=" + std::to_string(lat.hv_consistent_fraction));
            }
        }

        // M1: S-fold/hairpin reversed middle limb where local dot(g_hat, r_hat) flips sign while
        //     topological sign(grad(W) . n_{H->V}) stays globally invariant -> H/V must stay in-phase!
        {
            Array fld{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
            Array ct{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
            for (std::size_t iz = 0; iz < nz; ++iz) {
                const double z = static_cast<double>(iz) * sp;
                for (std::size_t iy = 0; iy < ny; ++iy) {
                    const double y = static_cast<double>(iy) * sp;
                    for (std::size_t ix = 0; ix < nx; ++ix) {
                        const double x = static_cast<double>(ix) * sp;
                        const double dx = x - cx, dy = y - cy;
                        const double r = std::hypot(dx, dy);
                        double th = std::atan2(dy, dx);
                        if (th < 0.0) th += kTau;
                        const double a = th / kTau;
                        // Create a smooth S-fold buckle in sector theta in [0.15*pi, 0.45*pi] where
                        // dL/dr reverses sign locally on the middle limb while L stays monotonic
                        // along the true sheet normal everywhere.
                        const double dth = std::remainder(th - 0.30 * kPi, kTau);
                        const double s_env = std::exp(-0.5 * (dth / 0.22) * (dth / 0.22));
                        const double r_eff = r - 110.0 * s_env * std::sin((r - 200.0) / 55.0);
                        const double L_true = -10.0 + r_eff / pitch + a;
                        const double dp_true = 0.35 * std::sin(th);
                        const double W_raw = sheet_step * (L_true + dp_true + static_cast<double>(turn.h) * a);
                        const double u = wrap_h(L_true - target_phase);
                        // Topologically invariant H (recto, u < 0) -> V (verso, u > 0) along +grad(L_true).
                        const double w_h = std::max(0.0, -std::sin(kTau * u));
                        const double w_v = std::max(0.0, std::sin(kTau * u));
                        const double h_tex = std::cos(kTau * z / 32.0);
                        const double v_tex = std::cos(36.0 * th);
                        const double ctv = std::round(std::clamp(
                            110.0 + 45.0 * std::cos(kTau * u) + 28.0 * w_h * h_tex + 28.0 * w_v * v_tex,
                            5.0, 250.0));
                        const std::size_t idx = (iz * ny + iy) * nx + ix;
                        fld.data[idx] = W_raw;
                        ct.data[idx] = ctv;
                    }
                }
            }
            SheetEvidence ev;
            ev.ct = &ct;
            ev.ct_geometry = geo;
            PhaseCalibrationOptions opt;
            opt.enabled = true;
            opt.mode = "validate";
            opt.lattice_spacing_um = 55.0;
            opt.band_turns = 0.0;
            opt.smoothness = 0.35;
            opt.hv_patch_radius = 3;
            const auto lat = calibrate_field_phase_3d(
                &fld, {}, nullptr, geo, Shape{nz, ny, nx}, 0, nz, sheet_step, turn, ev, opt);
            check(lat.hv_ct_paired > 50 && lat.hv_consistent_fraction > 0.90 &&
                      lat.hv_ct_agreement_rms < 0.08,
                  "control16d M1 S-fold global H/V polarity failed: cons=" +
                      std::to_string(lat.hv_consistent_fraction) +
                      " rms=" + std::to_string(lat.hv_ct_agreement_rms));
        }

        // M3 & M4: Minimax recentering (negatively skewed smooth warp: mean=+0.55 -> round(mean)=+1
        //          would give [-1.22, -0.04] exceeding 1.08, whereas minimax k=0 gives [-0.22, +0.96]
        //          staying undamped!), strict one-sided max_slope_ratio damping, and tight max_correction_turns.
        {
            Array fld{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
            Array ct{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
            for (std::size_t iz = 0; iz < nz; ++iz) {
                for (std::size_t iy = 0; iy < ny; ++iy) {
                    const double y = static_cast<double>(iy) * sp;
                    for (std::size_t ix = 0; ix < nx; ++ix) {
                        const double x = static_cast<double>(ix) * sp;
                        const double r = std::hypot(x - cx, y - cy);
                        double th = std::atan2(y - cy, x - cx);
                        if (th < 0.0) th += kTau;
                        const double a = th / kTau;
                        const double L_true = -10.0 + r / pitch + a;
                        // Smooth negatively skewed warp: mean=+0.55, min=-0.22, max=+0.963.
                        const double dp_true = 0.55 + 0.42 * std::sin(th) + 0.35 * std::cos(2.0 * th);
                        const double W_raw = sheet_step * (L_true + dp_true + static_cast<double>(turn.h) * a);
                        const double u = wrap_h(L_true - target_phase);
                        const std::size_t idx = (iz * ny + iy) * nx + ix;
                        fld.data[idx] = W_raw;
                        ct.data[idx] = std::round(std::clamp(110.0 + 45.0 * std::cos(kTau * u), 5.0, 250.0));
                    }
                }
            }
            SheetEvidence ev;
            ev.ct = &ct;
            ev.ct_geometry = geo;
            PhaseCalibrationOptions opt_mm;
            opt_mm.enabled = true;
            opt_mm.mode = "ct";
            opt_mm.lattice_spacing_um = 60.0;
            opt_mm.band_turns = 0.0;
            opt_mm.smoothness = 0.35;
            opt_mm.max_correction_turns = 1.08;
            opt_mm.max_slope_ratio = 0.45;
            const auto lat_mm = calibrate_field_phase_3d(
                &fld, {}, nullptr, geo, Shape{nz, ny, nx}, 0, nz, sheet_step, turn, ev, opt_mm);
            check(!lat_mm.damped && lat_mm.correction_turns_max_abs <= 1.08 + 1e-9 &&
                      lat_mm.wrapped_error_after_rms < 0.07,
                  "control16d M3 minimax recentering triggered spurious damping: damped=" +
                      std::to_string(lat_mm.damped) + " max=" + std::to_string(lat_mm.correction_turns_max_abs) +
                      " rms=" + std::to_string(lat_mm.wrapped_error_after_rms));

            // M4: Tight max_slope_ratio=0.04 must trigger damping and strictly enforce bound.
            PhaseCalibrationOptions opt_sl = opt_mm;
            opt_sl.max_slope_ratio = 0.04;
            const auto lat_sl = calibrate_field_phase_3d(
                &fld, {}, nullptr, geo, Shape{nz, ny, nx}, 0, nz, sheet_step, turn, ev, opt_sl);
            check(lat_sl.damped && lat_sl.max_slope_ratio <= 0.04 + 1e-9,
                  "control16d M4 slope guard failed: damped=" + std::to_string(lat_sl.damped) +
                      " slope=" + std::to_string(lat_sl.max_slope_ratio));

            // Tight max_correction_turns=0.20 on a pure +0.40 constant offset must clamp cleanly.
            Array fld_c{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
            Array ct_c{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
            for (std::size_t iz = 0; iz < nz; ++iz) {
                for (std::size_t iy = 0; iy < ny; ++iy) {
                    const double y = static_cast<double>(iy) * sp;
                    for (std::size_t ix = 0; ix < nx; ++ix) {
                        const double x = static_cast<double>(ix) * sp;
                        const double r = std::hypot(x - cx, y - cy);
                        double th = std::atan2(y - cy, x - cx);
                        if (th < 0.0) th += kTau;
                        const double a = th / kTau;
                        const double L_true = -10.0 + r / pitch + a;
                        const std::size_t idx = (iz * ny + iy) * nx + ix;
                        fld_c.data[idx] = sheet_step * (L_true + 0.40 + static_cast<double>(turn.h) * a);
                        ct_c.data[idx] = std::round(std::clamp(
                            110.0 + 45.0 * std::cos(kTau * wrap_h(L_true - target_phase)), 5.0, 250.0));
                    }
                }
            }
            SheetEvidence ev_c;
            ev_c.ct = &ct_c;
            ev_c.ct_geometry = geo;
            PhaseCalibrationOptions opt_mc = opt_mm;
            opt_mc.max_correction_turns = 0.20;
            const auto lat_mc = calibrate_field_phase_3d(
                &fld_c, {}, nullptr, geo, Shape{nz, ny, nx}, 0, nz, sheet_step, turn, ev_c, opt_mc);
            check(lat_mc.damped && lat_mc.correction_turns_max_abs <= 0.20 + 1e-9,
                  "control16d M3 max_correction_turns guard failed: max=" +
                      std::to_string(lat_mc.correction_turns_max_abs));
        }

        // 2nd-harmonic rejection: pure cos(4*pi*u) (double frequency) must yield 0 CT probes.
        {
            Array fld, ct_unused;
            build_warped_scroll(false, 0.25, 0.0, false, fld, ct_unused);
            Array ct_2h{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
            for (std::size_t iz = 0; iz < nz; ++iz) {
                for (std::size_t iy = 0; iy < ny; ++iy) {
                    const double y = static_cast<double>(iy) * sp;
                    for (std::size_t ix = 0; ix < nx; ++ix) {
                        const double x = static_cast<double>(ix) * sp;
                        const double r = std::hypot(x - cx, y - cy);
                        double th = std::atan2(y - cy, x - cx);
                        if (th < 0.0) th += kTau;
                        const double L_true = -10.0 + r / pitch + th / kTau;
                        const double u = wrap_h(L_true - target_phase);
                        ct_2h.data[(iz * ny + iy) * nx + ix] =
                            std::round(std::clamp(110.0 + 45.0 * std::cos(2.0 * kTau * u), 5.0, 250.0));
                    }
                }
            }
            SheetEvidence ev;
            ev.ct = &ct_2h;
            ev.ct_geometry = geo;
            PhaseCalibrationOptions opt;
            opt.enabled = true;
            opt.mode = "ct";
            opt.lattice_spacing_um = 60.0;
            opt.band_turns = 0.0;
            const auto lat = calibrate_field_phase_3d(
                &fld, {}, nullptr, geo, Shape{nz, ny, nx}, 0, nz, sheet_step, turn, ev, opt);
            check(lat.ct_probes_accepted == 0 && lat.probes_accepted == 0,
                  "control16d 2nd-harmonic signal was not rejected: acc=" +
                      std::to_string(lat.ct_probes_accepted));
        }

        // Disconnected MST components (components >= 2): wide flat-CT gap splits scroll into two
        // halves; component-level integer alignment must keep both on the same branch!
        {
            Array fld, ct;
            build_warped_scroll(false, 0.55, 0.05, false, fld, ct);
            for (std::size_t iz = 0; iz < nz; ++iz) {
                for (std::size_t iy = 0; iy < ny; ++iy) {
                    const double y = static_cast<double>(iy) * sp;
                    if (std::abs(y - cy) < 130.0) {
                        for (std::size_t ix = 0; ix < nx; ++ix) {
                            ct.data[(iz * ny + iy) * nx + ix] = 100.0;
                        }
                    }
                }
            }
            SheetEvidence ev;
            ev.ct = &ct;
            ev.ct_geometry = geo;
            PhaseCalibrationOptions opt;
            opt.enabled = true;
            opt.mode = "ct";
            opt.lattice_spacing_um = 60.0;
            opt.band_turns = 0.0;
            opt.smoothness = 0.5;
            const auto lat = calibrate_field_phase_3d(
                &fld, {}, nullptr, geo, Shape{nz, ny, nx}, 0, nz, sheet_step, turn, ev, opt);
            check(lat.components >= 2 && lat.wrapped_error_after_rms < 0.08,
                  "control16d disconnected MST alignment failed: comps=" +
                      std::to_string(lat.components) + " rms=" + std::to_string(lat.wrapped_error_after_rms));
        }

        // M2: Streaming without coarse_filter (as in isospiral/spiral/banded fibre-slim) with
        //     band_turns > 0 must NOT prefetch out-of-band remote CT chunks!
        {
            const Path m2dir = dir / "phase_cal_m2";
            fs::create_directories(m2dir);
            Array fld, ct;
            build_warped_scroll(false, 0.30, 0.0, false, fld, ct);
            // Pack fld (f32) and ct (u8) into 12x8x8 Zarr v3 chunks (2x9x9 = 162 chunks total).
            const std::size_t cz_sz = 12, cy_sz = 8, cx_sz = 8;
            auto make_z3_meta = [&](const std::string& dt, const std::string& fv) {
                return std::string(
                    R"({"zarr_format":3,"node_type":"array","shape":[24,72,72],"data_type":")") + dt +
                    R"(","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[12,8,8]}},)"
                    R"("chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},)"
                    R"("codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"fill_value":)" +
                    fv + "}";
            };
            std::map<std::string, std::string> fld_store, ct_store;
            fld_store["zarr.json"] = make_z3_meta("float32", "0.0");
            ct_store["zarr.json"] = make_z3_meta("uint8", "0");
            for (std::size_t zc = 0; zc < nz / cz_sz; ++zc) {
                for (std::size_t yc = 0; yc < ny / cy_sz; ++yc) {
                    for (std::size_t xc = 0; xc < nx / cx_sz; ++xc) {
                        const std::string key =
                            "c/" + std::to_string(zc) + "/" + std::to_string(yc) + "/" + std::to_string(xc);
                        std::string fbuf(cz_sz * cy_sz * cx_sz * sizeof(float), '\0');
                        std::string cbuf(cz_sz * cy_sz * cx_sz, '\0');
                        std::size_t out_i = 0;
                        for (std::size_t dz = 0; dz < cz_sz; ++dz) {
                            for (std::size_t dy = 0; dy < cy_sz; ++dy) {
                                for (std::size_t dx = 0; dx < cx_sz; ++dx) {
                                    const std::size_t idx =
                                        ((zc * cz_sz + dz) * ny + (yc * cy_sz + dy)) * nx + (xc * cx_sz + dx);
                                    const float fv = static_cast<float>(fld.data[idx]);
                                    std::memcpy(fbuf.data() + out_i * sizeof(float), &fv, sizeof(float));
                                    cbuf[out_i] = static_cast<char>(
                                        static_cast<std::uint8_t>(std::clamp(ct.data[idx], 0.0, 255.0)));
                                    ++out_i;
                                }
                            }
                        }
                        fld_store[key] = std::move(fbuf);
                        ct_store[key] = std::move(cbuf);
                    }
                }
            }
            std::set<std::string> ct_chunks_fetched;
            auto make_tr = [](const std::map<std::string, std::string>& st, std::set<std::string>* rec) {
                return [&st, rec](const std::vector<detail::FetchRequest>& reqs,
                                  const detail::StatusBatchSink& sink) {
                    for (const auto& r : reqs) {
                        if (rec && r.key != "zarr.json") rec->insert(r.key);
                        const auto it = st.find(r.key);
                        if (it == st.end()) sink(r.key, detail::FetchResponse{404, {}});
                        else sink(r.key, detail::FetchResponse{200, it->second});
                    }
                };
            };
            RemoteZarrOptions ro_f;
            ro_f.url = "https://huggingface.co/datasets/LimeGS/test-m2/resolve/main/field.zarr";
            ro_f.cache_dir = m2dir / "f_cache";
            ro_f.online = true;
            RemoteZarrOptions ro_c;
            ro_c.url = "https://huggingface.co/datasets/LimeGS/test-m2/resolve/main/ct.zarr";
            ro_c.cache_dir = m2dir / "c_cache";
            ro_c.online = true;
            ZarrCache f_zc(ro_f, make_tr(fld_store, nullptr));
            ZarrCache c_zc(ro_c, make_tr(ct_store, &ct_chunks_fetched));

            SheetEvidence ev;
            ev.ct_path = c_zc.local_root();
            ev.ct_cache = &c_zc;
            ev.ct_geometry = geo;
            PhaseCalibrationOptions opt;
            opt.enabled = true;
            opt.mode = "ct";
            opt.lattice_spacing_um = 60.0;
            // Probe an out-of-range level band [-50, -50] ± 1.0 -> MUST fetch ZERO CT chunks!
            opt.band_turns = 1.0;
            const auto lat_oob = calibrate_field_phase_3d(
                nullptr, f_zc.local_root(), &f_zc, geo, Shape{nz, ny, nx}, 0, nz, sheet_step,
                turn, ev, opt, nullptr, nullptr, std::make_pair(-50.0, -50.0));
            check(lat_oob.probes_accepted == 0 && ct_chunks_fetched.empty(),
                  "control16d M2 fetched remote CT chunks for out-of-band streaming query: n=" +
                      std::to_string(ct_chunks_fetched.size()));

            // Now probe narrow inner band [-7.5, -7.5] ± 0.4 with tight max_pitch_um -> skips outer chunks!
            opt.max_pitch_um = 65.0;
            opt.hv_patch_radius = 2;
            opt.band_turns = 0.4;
            const auto lat_in = calibrate_field_phase_3d(
                nullptr, f_zc.local_root(), &f_zc, geo, Shape{nz, ny, nx}, 0, nz, sheet_step,
                turn, ev, opt, nullptr, nullptr, std::make_pair(-7.5, -7.5));
            check(lat_in.probes_accepted > 0 && ct_chunks_fetched.size() < 162,
                  "control16d M2 narrow streaming band failed sparsity: acc=" +
                      std::to_string(lat_in.probes_accepted) +
                      " ct_chunks=" + std::to_string(ct_chunks_fetched.size()));
        }

        // Mod2: Direct C++ API geometry & source validation.
        {
            Array fld, ct;
            build_warped_scroll(false, 0.25, 0.0, false, fld, ct);
            SheetEvidence ev;
            ev.ct = &ct;
            ev.ct_geometry = geo;
            PhaseCalibrationOptions opt;
            opt.enabled = true;
            auto expect_api_throw = [&](auto&& fn, const std::string& label) {
                bool threw = false;
                try {
                    fn();
                } catch (const std::invalid_argument&) {
                    threw = true;
                }
                check(threw, "control16d Mod2 expected invalid_argument for " + label);
            };
            Geometry bad_geo = geo;
            bad_geo.spacing[0] = 0.0;
            expect_api_throw([&] {
                (void)calibrate_field_phase_3d(&fld, {}, nullptr, bad_geo, Shape{nz, ny, nx},
                                               0, nz, sheet_step, turn, ev, opt);
            }, "zero field spacing");
            expect_api_throw([&] {
                (void)calibrate_field_phase_3d(nullptr, {}, nullptr, geo, Shape{nz, ny, nx},
                                               0, nz, sheet_step, turn, ev, opt);
            }, "missing field source");
            expect_api_throw([&] {
                (void)calibrate_field_phase_3d(&fld, {}, nullptr, geo, Shape{nz + 1, ny, nx},
                                               0, nz, sheet_step, turn, ev, opt);
            }, "resident shape mismatch");
        }
        std::cout << "control16d PASS: C1 thin-slab, h=+1 spiral, M1 S-fold H/V, M2 sparse prefetch, M3/M4 guards, 2nd-harm, multi-comp, API\n";
    }

    // 16e) Additional e2e pipeline coverage: z_range (z_lo > 0) stride 1 & 2, batch stride 2,
    //      isospiral / spiral / fibre-slim (single + banded + multi_turn), sheet_lock + require_mask,
    //      and cross-option rejections.
    {
        const Path sub = dir / "phase_cal_e2e";
        auto write_cfg_e = [&](const Path& p, const std::string& body) {
            std::ofstream f(p);
            f << "{\n  \"schema\": \"sprezzatura-sheet-extract-v1\",\n"
              << "  \"field\": \"field.npy\",\n"
              << "  \"grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
              << "  \"sheet_step\": 1.016, \"pitch_um\": 10.0, \"offsets_um\": [0.0],\n"
              << body << "\n}\n";
        };
        const std::string base_turn_ct =
            "  \"ct\": \"ct.npy\", \"ct_grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
            "  \"turn\": {\"umbilicus\": [[" + std::to_string(cx) + "," + std::to_string(cy) + ",-10],[" +
            std::to_string(cx) + "," + std::to_string(cy) + "," + std::to_string(H_z + 10.0) +
            "]], \"h\": -1, \"phase\": 0.68},\n";
        const std::string pc_fast =
            "  \"phase_calibration\": {\"enabled\": true, \"mode\": \"ct\","
            " \"lattice_spacing_um\": 60.0, \"band_turns\": 3.0, \"smoothness\": 0.35}";

        // Partial mask (zero out quadrant x < cx && y < cy) for require_mask=true test.
        Array pmask{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 1.0), "<u1"};
        for (std::size_t iz = 0; iz < nz; ++iz)
            for (std::size_t iy = 0; iy < ny / 2; ++iy)
                for (std::size_t ix = 0; ix < nx / 2; ++ix)
                    pmask.data[(iz * ny + iy) * nx + ix] = 0.0;
        save_array(sub / "mask_part.npy", pmask, "<u1");

        auto check_phase_err_e = [&](const Path& sheet_dir, double max_um, const std::string& tag) {
            const Array xyz = load_array(sheet_dir / "xyz.npy");
            const Array msk = load_array(sheet_dir / "mask.npy");
            std::vector<double> rad_errs;
            for (std::size_t i = 0; i < msk.data.size(); ++i) {
                if (!(msk.data[i] > 0.0)) continue;
                const double x = xyz.data[i * 3 + 0], y = xyz.data[i * 3 + 1];
                const double r = std::hypot(x - cx, y - cy);
                double th = std::atan2(y - cy, x - cx);
                if (th < 0.0) th += kTau;
                const double L_true = -10.0 + r / pitch + th / kTau;
                rad_errs.push_back(std::abs(wrap_h(L_true - target_phase)) * pitch);
            }
            check(!rad_errs.empty(), "control16e empty mask for " + tag);
            const double med = percentile(rad_errs, 0.5);
            check(med < max_um, "control16e " + tag + " median phase err too high: " + std::to_string(med));
        };

        // z_range [4, 20] (z_lo > 0) stride=1 and stride=2.
        const Path cfg_zr1 = sub / "cfg_zr1.json";
        write_cfg_e(cfg_zr1, base_turn_ct + "  \"level\": -7, \"z_range\": [4, 20], \"flattening\": \"turn-slim\",\n"
                    "  \"require_mask\": false, \"sheet_lock\": false,\n" + pc_fast);
        const Json r_zr1 = parse_json(extract_sheet(cfg_zr1, sub / "out_zr1"));
        check(r_zr1.at("phase_calibration").at("probes_accepted").size_value() > 0, "control16e zr1 0 probes");
        check_phase_err_e(sub / "out_zr1", 4.5, "zr1");

        const Path cfg_zr2 = sub / "cfg_zr2.json";
        write_cfg_e(cfg_zr2, base_turn_ct + "  \"level\": -7, \"z_range\": [4, 20], \"flattening\": \"turn-slim\",\n"
                    "  \"turn_metric\": {\"coarse_stride\": 2}, \"require_mask\": false, \"sheet_lock\": false,\n" + pc_fast);
        const Json r_zr2 = parse_json(extract_sheet(cfg_zr2, sub / "out_zr2"));
        check(r_zr2.at("phase_calibration").at("probes_accepted").size_value() > 0, "control16e zr2 0 probes");
        check_phase_err_e(sub / "out_zr2", 4.5, "zr2");

        // Batch mode with coarse_stride=2.
        const Path cfg_b2 = sub / "cfg_b2.json";
        write_cfg_e(cfg_b2, base_turn_ct + "  \"levels\": [-7, -6], \"flattening\": \"turn-slim\",\n"
                    "  \"turn_metric\": {\"coarse_stride\": 2}, \"require_mask\": false, \"sheet_lock\": false,\n" + pc_fast);
        const Json r_b2 = parse_json(extract_sheet(cfg_b2, sub / "out_b2"));
        check(r_b2.at("phase_calibration").at("probes_accepted").size_value() > 0, "control16e batch2 0 probes");
        check_phase_err_e(sub / "out_b2" / "sheet-0000", 4.5, "batch2-0");
        check_phase_err_e(sub / "out_b2" / "sheet-0001", 4.5, "batch2-1");

        // isospiral + sheet_lock: true + require_mask: true with partial mask.
        const Path cfg_iso = sub / "cfg_iso.json";
        write_cfg_e(cfg_iso, base_turn_ct + "  \"level\": -7, \"flattening\": \"isospiral\",\n"
                    "  \"mask\": \"mask_part.npy\", \"require_mask\": true, \"sheet_lock\": true,\n" + pc_fast);
        const Json r_iso = parse_json(extract_sheet(cfg_iso, sub / "out_iso"));
        check(r_iso.at("phase_calibration").at("probes_accepted").size_value() > 0, "control16e isospiral 0 probes");
        check_phase_err_e(sub / "out_iso", 5.5, "isospiral+lock+mask");

        // spiral flattening mode + phase_calibration.
        const Path cfg_sp = sub / "cfg_sp.json";
        write_cfg_e(cfg_sp, base_turn_ct + "  \"level\": -7, \"flattening\": \"spiral\",\n"
                    "  \"require_mask\": false, \"sheet_lock\": false,\n" + pc_fast);
        const Json r_sp = parse_json(extract_sheet(cfg_sp, sub / "out_sp"));
        check(r_sp.at("phase_calibration").at("probes_accepted").size_value() > 0, "control16e spiral 0 probes");
        check_phase_err_e(sub / "out_sp", 4.5, "spiral");

        // fibre-slim non-banded + multi_turn=true (open 270-deg sheet via mask_part.npy).
        const Path cfg_fs = sub / "cfg_fs.json";
        write_cfg_e(cfg_fs, base_turn_ct + "  \"level\": -7, \"multi_turn\": true, \"turn_end\": -6,\n"
                    "  \"flattening\": \"fibre-slim\", \"mask\": \"mask_part.npy\",\n"
                    "  \"require_mask\": true, \"sheet_lock\": false,\n" + pc_fast);
        const Json r_fs = parse_json(extract_sheet(cfg_fs, sub / "out_fs"));
        check(r_fs.at("phase_calibration").at("probes_accepted").size_value() > 0, "control16e fibre-slim 0 probes");
        check_phase_err_e(sub / "out_fs", 4.5, "fibre-slim");

        // fibre-slim banded (z_band_planes=16, z_overlap_planes=8) + multi_turn=true.
        const Path cfg_fb = sub / "cfg_fb.json";
        write_cfg_e(cfg_fb, base_turn_ct + "  \"level\": -7, \"multi_turn\": true, \"turn_end\": -6,\n"
                    "  \"flattening\": \"fibre-slim\", \"mask\": \"mask_part.npy\",\n"
                    "  \"z_band_planes\": 16, \"z_overlap_planes\": 8,\n"
                    "  \"require_mask\": true, \"sheet_lock\": false,\n" + pc_fast);
        const Json r_fb = parse_json(extract_sheet(cfg_fb, sub / "out_fb"));
        check(r_fb.at("phase_calibration").at("probes_accepted").size_value() > 0, "control16e fibre-slim banded 0 probes");
        check_phase_err_e(sub / "out_fb", 4.5, "fibre-slim-banded");

        // Explicit phase_calibration: false must omit receipt key.
        const Path cfg_off = sub / "cfg_off.json";
        write_cfg_e(cfg_off, base_turn_ct + "  \"level\": -7, \"flattening\": \"isospiral\",\n"
                    "  \"require_mask\": false, \"sheet_lock\": false, \"phase_calibration\": false");
        const Json r_off = parse_json(extract_sheet(cfg_off, sub / "out_off"));
        check(!r_off.has("phase_calibration"), "control16e explicit false emitted phase_calibration");

        // Cross-option rejections: missing turn, missing ct, combined with local_calibration.
        auto expect_e_throw = [&](const std::string& name, const std::string& body) {
            const Path cp = sub / (name + ".json");
            write_cfg_e(cp, body);
            bool threw = false;
            try {
                (void)extract_sheet(cp, sub / ("out_" + name));
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            check(threw, "control16e expected invalid_argument for " + name);
        };
        expect_e_throw("no_turn",
                       "  \"ct\": \"ct.npy\", \"ct_grid\": {\"origin_xyz\": [0,0,0], \"spacing_xyz\": [10,10,10]},\n"
                       "  \"level\": -7, \"phase_calibration\": true");
        expect_e_throw("no_ct",
                       "  \"turn\": {\"umbilicus\": [[" + std::to_string(cx) + "," + std::to_string(cy) +
                       ",-10],[" + std::to_string(cx) + "," + std::to_string(cy) + "," + std::to_string(H_z + 10.0) +
                       "]], \"h\": -1, \"phase\": 0.68},\n  \"level\": -7, \"phase_calibration\": true");
        expect_e_throw("with_local_cal",
                       base_turn_ct + "  \"mask\": \"mask_part.npy\", \"level\": -7, \"multi_turn\": true,\n"
                       "  \"turn_end\": -6, \"joint_checks\": true, \"local_calibration\": true,\n"
                       "  \"phase_calibration\": true");
        std::cout << "control16e PASS: z_range(1/2), batch stride=2, isospiral+lock+mask, fibre-slim banded+multi, false & cross-option rejections\n";
    }
}

void test_control16f_phase_calibration_v2_scroll_and_anchors(const Path&) {
    const double sp = 10.0;
    const std::size_t nz = 24, ny = 84, nx = 84;
    const Geometry geo{{0.0, 0.0, 0.0}, {sp, sp, sp}};
    const double cx = 41.5 * sp, cy = 41.5 * sp;
    const double pitch = 50.0;
    const double sheet_step = 1.016;
    const double target_phase = 0.68;
    const double H_z = static_cast<double>(nz - 1) * sp;
    TurnOptions turn;
    turn.umbilicus = {{cx, cy, -sp}, {cx, cy, H_z + sp}};
    turn.h = -1;
    turn.phase = target_phase;

    auto wrap_h = [](double d) -> double {
        double r = std::remainder(d, 1.0);
        if (r >= 0.5) r -= 1.0;
        if (r < -0.5) r += 1.0;
        return r;
    };

    // 16f-1) Scroll-adapted lattice: radial per-turn shear + angular warp + touching contact sector.
    {
        Array fld{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
        Array ct{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
        for (std::size_t iz = 0; iz < nz; ++iz) {
            const double z = static_cast<double>(iz) * sp;
            for (std::size_t iy = 0; iy < ny; ++iy) {
                const double y = static_cast<double>(iy) * sp;
                for (std::size_t ix = 0; ix < nx; ++ix) {
                    const double x = static_cast<double>(ix) * sp;
                    const double dx = x - cx, dy = y - cy;
                    const double r = std::hypot(dx, dy);
                    double th = std::atan2(dy, dx);
                    if (th < 0.0) th += kTau;
                    const double a = th / kTau;
                    const double L_true = -12.0 + r / pitch + a;
                    const double dp_true = 0.25 * std::sin(th) + 0.15 * std::sin(kTau * L_true / 4.0);
                    const double L_raw = L_true + dp_true;
                    const double W_raw = sheet_step * (L_raw + static_cast<double>(turn.h) * a);

                    const double u = wrap_h(L_true - target_phase);
                    const double w_h = std::max(0.0, -std::sin(kTau * u));
                    const double w_v = std::max(0.0,  std::sin(kTau * u));
                    const double h_tex = std::cos(kTau * z / 32.0);
                    const double v_tex = std::cos(36.0 * th);
                    const bool is_touching = (th < 0.5 * kPi);
                    const double ct_base = is_touching ? 120.0 : (105.0 + 55.0 * std::cos(kTau * u));
                    const double ctv = is_touching
                                           ? 120.0
                                           : std::round(std::clamp(
                                                 ct_base + 28.0 * w_h * h_tex + 28.0 * w_v * v_tex, 5.0, 250.0));
                    const std::size_t idx = (iz * ny + iy) * nx + ix;
                    fld.data[idx] = W_raw;
                    ct.data[idx] = ctv;
                }
            }
        }
        SheetEvidence ev;
        ev.ct = &ct;
        ev.ct_geometry = geo;
        PhaseCalibrationOptions opt;
        opt.enabled = true;
        opt.lattice_type = "scroll";
        opt.mode = "ct";
        opt.scroll_step_turns = 1.0;
        opt.scroll_tangent_step_um = 60.0;
        opt.scroll_z_step_um = 50.0;
        opt.band_turns = 0.0;
        opt.smoothness = 0.35;
        opt.max_slope_ratio = 0.40;
        opt.hv_patch_radius = 3;

        const auto lat = calibrate_field_phase_3d(
            &fld, {}, nullptr, geo, Shape{nz, ny, nx}, 0, nz, sheet_step, turn, ev, opt);
        check(lat.lattice_type == "scroll", "control16f-1 expected scroll lattice_type");
        check(lat.probes_accepted > 150,
              "control16f-1 too few accepted probes: " + std::to_string(lat.probes_accepted));
        check(lat.anchors_detected > 0 && lat.anchored_components >= 1,
              "control16f-1 expected reinforced open-sheet anchors > 0, got " +
                  std::to_string(lat.anchors_detected));
        check(lat.wrapped_error_after_rms < 0.05,
              "control16f-1 high residual after_rms=" + std::to_string(lat.wrapped_error_after_rms));
        check(lat.max_slope_ratio <= opt.max_slope_ratio + 1e-9,
              "control16f-1 slope ratio exceeded bound");

        Array fld_cal = fld;
        apply_phase_calibration(fld_cal, geo, lat, sheet_step);
        std::vector<double> errs;
        for (std::size_t iz = 3; iz + 3 < nz; ++iz) {
            for (std::size_t iy = 0; iy < ny; ++iy) {
                const double y = static_cast<double>(iy) * sp;
                for (std::size_t ix = 0; ix < nx; ++ix) {
                    const double x = static_cast<double>(ix) * sp;
                    const double r = std::hypot(x - cx, y - cy);
                    if (r < 120.0 || r > 340.0) continue;
                    double th = std::atan2(y - cy, x - cx);
                    if (th < 0.0) th += kTau;
                    const double a = th / kTau;
                    const double L_true = -12.0 + r / pitch + a;
                    const double L_cal = fld_cal.data[(iz * ny + iy) * nx + ix] / sheet_step -
                                         static_cast<double>(turn.h) * a;
                    errs.push_back(std::abs(wrap_h(L_cal - L_true)));
                }
            }
        }
        check(!errs.empty(), "control16f-1 empty error sample");
        const double med_err = percentile(errs, 0.5);
        check(med_err < 0.06,
              "control16f-1 calibrated median L error too high: " + std::to_string(med_err));

        // Also check reinforced anchors with H/V validation active.
        PhaseCalibrationOptions opt_v = opt;
        opt_v.mode = "validate";
        const auto lat_v = calibrate_field_phase_3d(
            &fld, {}, nullptr, geo, Shape{nz, ny, nx}, 0, nz, sheet_step, turn, ev, opt_v);
        check(lat_v.anchors_detected > 0 && lat_v.hv_consistent_fraction > 0.70,
              "control16f-1 validate anchors=" + std::to_string(lat_v.anchors_detected) +
                  " hv_cons=" + std::to_string(lat_v.hv_consistent_fraction));
        std::cout << "control16f-1 PASS: scroll shear+contact rms " << lat.wrapped_error_before_rms
                  << " -> " << lat.wrapped_error_after_rms << ", med_L_err=" << med_err
                  << ", anchors=" << lat.anchors_detected << ", hv_cons=" << lat_v.hv_consistent_fraction << "\n";
    }

    // 16f-2) S-fold / hairpin multi-limb injectivity: 3 limbs of level -7 with distinct dp_true.
    {
        const std::size_t fz = 16, fy = 64, fx = 96;
        const Geometry fgeo{{0.0, 0.0, 0.0}, {sp, sp, sp}};
        const double x0_mid = 475.0;
        const double Hz_f = static_cast<double>(fz - 1) * sp;
        TurnOptions turn_f;
        turn_f.umbilicus = {{-2000.0, -500.0, -sp}, {-2000.0, -500.0, Hz_f + sp}};
        turn_f.h = -1;
        turn_f.phase = target_phase;

        Array fld{{fz, fy, fx}, std::vector<double>(fz * fy * fx, 0.0), "<f8"};
        Array ct{{fz, fy, fx}, std::vector<double>(fz * fy * fx, 0.0), "<f8"};
        auto fold_L = [&](double x) {
            const double u = (x - x0_mid) / 180.0;
            return -7.0 + u - 2.2 * std::sin(1.6 * u);
        };
        auto fold_dp = [&](double x) {
            return 0.25 * (x - x0_mid) / 266.0;
        };
        for (std::size_t iz = 0; iz < fz; ++iz) {
            for (std::size_t iy = 0; iy < fy; ++iy) {
                const double y = static_cast<double>(iy) * sp;
                for (std::size_t ix = 0; ix < fx; ++ix) {
                    const double x = static_cast<double>(ix) * sp;
                    const double dx = x - turn_f.umbilicus[0][0];
                    const double dy = y - turn_f.umbilicus[0][1];
                    double th = std::atan2(dy, dx);
                    if (th < 0.0) th += kTau;
                    const double a = th / kTau;
                    const double L_true = fold_L(x);
                    const double dp_true = fold_dp(x);
                    const double W_raw = sheet_step * (L_true + dp_true + static_cast<double>(turn_f.h) * a);
                    const double ctv = std::round(
                        std::clamp(110.0 + 45.0 * std::cos(kTau * (L_true - target_phase)), 5.0, 250.0));
                    const std::size_t idx = (iz * fy + iy) * fx + ix;
                    fld.data[idx] = W_raw;
                    ct.data[idx] = ctv;
                }
            }
        }
        SheetEvidence ev;
        ev.ct = &ct;
        ev.ct_geometry = fgeo;
        PhaseCalibrationOptions opt;
        opt.enabled = true;
        opt.lattice_type = "scroll";
        opt.mode = "ct";
        opt.min_pitch_um = 25.0;
        opt.max_pitch_um = 600.0;
        opt.scroll_step_turns = 1.0;
        opt.scroll_tangent_step_um = 60.0;
        opt.scroll_z_step_um = 50.0;
        opt.band_turns = 0.0;
        opt.smoothness = 0.20;
        opt.max_slope_ratio = 0.40;
        opt.open_sheet_anchors = false;

        const auto lat = calibrate_field_phase_3d(
            &fld, {}, nullptr, fgeo, Shape{fz, fy, fx}, 0, fz, sheet_step, turn_f, ev, opt);
        check(lat.probes_accepted > 50,
              "control16f-2 too few S-fold probes accepted: " + std::to_string(lat.probes_accepted));
        Array fld_cal = fld;
        apply_phase_calibration(fld_cal, fgeo, lat, sheet_step);

        // Verify all 3 distinct limbs crossing L_true == -7 (near x=209, 475, 741) recover distinct dp.
        const double limb_xs[3] = {209.0, 475.0, 741.0};
        const std::size_t iz_m = fz / 2;
        const std::size_t iy_m = fy / 2;
        double rec_dp[3]{};
        for (int li = 0; li < 3; ++li) {
            const std::size_t ix = static_cast<std::size_t>(std::round(limb_xs[li] / sp));
            const double x = static_cast<double>(ix) * sp;
            const std::size_t idx = (iz_m * fy + iy_m) * fx + ix;
            rec_dp[li] = (fld.data[idx] - fld_cal.data[idx]) / sheet_step;
            const double err = std::abs(rec_dp[li] - fold_dp(x));
            check(err < 0.08,
                  "control16f-2 S-fold limb " + std::to_string(li) + " err=" + std::to_string(err) +
                      " rec=" + std::to_string(rec_dp[li]) + " exp=" + std::to_string(fold_dp(x)));
        }
        check(rec_dp[2] - rec_dp[0] > 0.35,
              "control16f-2 S-fold limbs collapsed to shared dp: " +
                  std::to_string(rec_dp[0]) + " vs " + std::to_string(rec_dp[2]));

        // M1 regression: tight S-fold (~178 um limb gap) with blk=4 (tangent_step_um=200 & 400).
        {
            auto tight_L = [&](double x) {
                const double u = (x - x0_mid) / 120.0;
                return -7.0 + u - 2.2 * std::sin(1.6 * u);
            };
            auto tight_dp = [&](double x) {
                return 0.25 * (x - x0_mid) / 178.0;
            };
            Array tfld{{fz, fy, fx}, std::vector<double>(fz * fy * fx, 0.0), "<f8"};
            Array tct{{fz, fy, fx}, std::vector<double>(fz * fy * fx, 0.0), "<f8"};
            for (std::size_t iz = 0; iz < fz; ++iz) {
                for (std::size_t iy = 0; iy < fy; ++iy) {
                    const double y = static_cast<double>(iy) * sp;
                    for (std::size_t ix = 0; ix < fx; ++ix) {
                        const double x = static_cast<double>(ix) * sp;
                        const double dx = x - turn_f.umbilicus[0][0];
                        const double dy = y - turn_f.umbilicus[0][1];
                        double th = std::atan2(dy, dx);
                        if (th < 0.0) th += kTau;
                        const double a = th / kTau;
                        const double Lt = tight_L(x);
                        const std::size_t idx = (iz * fy + iy) * fx + ix;
                        tfld.data[idx] = sheet_step * (Lt + tight_dp(x) + static_cast<double>(turn_f.h) * a);
                        tct.data[idx] = std::round(
                            std::clamp(110.0 + 45.0 * std::cos(kTau * (Lt - target_phase)), 5.0, 250.0));
                    }
                }
            }
            SheetEvidence tev;
            tev.ct = &tct;
            tev.ct_geometry = fgeo;
            const double t_xs[3] = {297.0, 475.0, 653.0};
            for (double ts : {200.0, 400.0}) {
                PhaseCalibrationOptions topt = opt;
                topt.min_pitch_um = 20.0;
                topt.scroll_tangent_step_um = ts;  // blk=4 on sp=10!
                const auto tlat = calibrate_field_phase_3d(
                    &tfld, {}, nullptr, fgeo, Shape{fz, fy, fx}, 0, fz, sheet_step, turn_f, tev, topt);
                Array tfld_cal = tfld;
                apply_phase_calibration(tfld_cal, fgeo, tlat, sheet_step);
                for (int li = 0; li < 3; ++li) {
                    const std::size_t ix = static_cast<std::size_t>(std::round(t_xs[li] / sp));
                    const double x = static_cast<double>(ix) * sp;
                    const std::size_t idx = (iz_m * fy + iy_m) * fx + ix;
                    const double rdp = (tfld.data[idx] - tfld_cal.data[idx]) / sheet_step;
                    const double err = std::abs(rdp - tight_dp(x));
                    check(err < 0.08,
                          "control16f-2 M1 tight S-fold (ts=" + std::to_string(ts) +
                              ") limb " + std::to_string(li) + " bleed err=" + std::to_string(err) +
                              " rdp=" + std::to_string(rdp) + " exp=" + std::to_string(tight_dp(x)));
                }
            }
        }
        std::cout << "control16f-2 PASS: S-fold 3-limb dp=" << rec_dp[0] << "/" << rec_dp[1] << "/" << rec_dp[2]
                  << " + M1 tight S-fold blk=4 (ts=200/400) OK\n";
    }

    // 16f-3) External 3D geometric anchors lock +1.15-turn integer branch (vs +0.15 wrapped).
    {
        const double offset_turns = 1.15;
        Array fld{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
        Array ct{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
        for (std::size_t iz = 0; iz < nz; ++iz) {
            for (std::size_t iy = 0; iy < ny; ++iy) {
                const double y = static_cast<double>(iy) * sp;
                for (std::size_t ix = 0; ix < nx; ++ix) {
                    const double x = static_cast<double>(ix) * sp;
                    const double dx = x - cx, dy = y - cy;
                    const double r = std::hypot(dx, dy);
                    double th = std::atan2(dy, dx);
                    if (th < 0.0) th += kTau;
                    const double a = th / kTau;
                    const double L_true = -12.0 + r / pitch + a;
                    const double W_raw = sheet_step * (L_true + offset_turns + static_cast<double>(turn.h) * a);
                    const double ctv = std::round(
                        std::clamp(105.0 + 55.0 * std::cos(kTau * (L_true - target_phase)), 5.0, 250.0));
                    const std::size_t idx = (iz * ny + iy) * nx + ix;
                    fld.data[idx] = W_raw;
                    ct.data[idx] = ctv;
                }
            }
        }
        std::vector<PhaseAnchor> ext_anchors;
        for (int k = 0; k < 3; ++k) {
            const double th = static_cast<double>(k) * (kTau / 3.0);
            const double r = 220.0;
            const double ax = cx + r * std::cos(th);
            const double ay = cy + r * std::sin(th);
            const double az = 0.5 * H_z;
            const double L_true_a = -12.0 + r / pitch + th / kTau;
            ext_anchors.push_back({{ax, ay, az}, L_true_a, 1.0});
        }
        SheetEvidence ev;
        ev.ct = &ct;
        ev.ct_geometry = geo;

        for (const std::string ltype : {"cartesian", "scroll"}) {
            PhaseCalibrationOptions opt_no_a;
            opt_no_a.enabled = true;
            opt_no_a.lattice_type = ltype;
            opt_no_a.lattice_spacing_um = 50.0;
            opt_no_a.scroll_step_turns = 1.0;
            opt_no_a.scroll_tangent_step_um = 60.0;
            opt_no_a.scroll_z_step_um = 50.0;
            opt_no_a.band_turns = 0.0;
            opt_no_a.smoothness = 0.35;
            const auto lat_no = calibrate_field_phase_3d(
                &fld, {}, nullptr, geo, Shape{nz, ny, nx}, 0, nz, sheet_step, turn, ev, opt_no_a);
            check(std::abs(lat_no.correction_turns_median - 0.15) < 0.06,
                  "control16f-3 periodic-only control unexpected median (" + ltype + "): " +
                      std::to_string(lat_no.correction_turns_median));

            PhaseCalibrationOptions opt_a = opt_no_a;
            opt_a.anchors = ext_anchors;
            const auto lat_a = calibrate_field_phase_3d(
                &fld, {}, nullptr, geo, Shape{nz, ny, nx}, 0, nz, sheet_step, turn, ev, opt_a);
            check(lat_a.anchors_external == 3,
                  "control16f-3 expected 3 external anchors (" + ltype + "), got " +
                      std::to_string(lat_a.anchors_external));
            check(std::abs(lat_a.correction_turns_median - offset_turns) < 0.05,
                  "control16f-3 failed +1.15 turn lock (" + ltype + "): got " +
                      std::to_string(lat_a.correction_turns_median));
            check(lat_a.anchor_integer_residual_rms < 0.05,
                  "control16f-3 high anchor residual (" + ltype + "): " +
                      std::to_string(lat_a.anchor_integer_residual_rms));
        }
        std::cout << "control16f-3 PASS: external anchors lock +1.15 turn branch (cartesian & scroll)\n";

        // M2 regression: external anchors beyond max_correction_turns MUST throw (never scale to 0),
        // and +1.35 +/- 0.30 under max_correction_turns=1.5 contracts deviations around mean_dp.
        {
            Array fld2{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
            Array fld135{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
            for (std::size_t iz = 0; iz < nz; ++iz) {
                for (std::size_t iy = 0; iy < ny; ++iy) {
                    const double y = static_cast<double>(iy) * sp;
                    for (std::size_t ix = 0; ix < nx; ++ix) {
                        const double x = static_cast<double>(ix) * sp;
                        const double dx = x - cx, dy = y - cy;
                        const double r = std::hypot(dx, dy);
                        double th = std::atan2(dy, dx);
                        if (th < 0.0) th += kTau;
                        const double a = th / kTau;
                        const double L_true = -12.0 + r / pitch + a;
                        const std::size_t idx = (iz * ny + iy) * nx + ix;
                        fld2.data[idx] = sheet_step * (L_true + 2.15 + static_cast<double>(turn.h) * a);
                        fld135.data[idx] = sheet_step * (L_true + 1.35 + 0.30 * std::sin(th) + static_cast<double>(turn.h) * a);
                    }
                }
            }
            for (const std::string ltype : {"cartesian", "scroll"}) {
                PhaseCalibrationOptions opt_m2;
                opt_m2.enabled = true;
                opt_m2.lattice_type = ltype;
                opt_m2.lattice_spacing_um = 50.0;
                opt_m2.scroll_step_turns = 1.0;
                opt_m2.scroll_tangent_step_um = 60.0;
                opt_m2.scroll_z_step_um = 50.0;
                opt_m2.band_turns = 0.0;
                opt_m2.smoothness = 0.35;
                opt_m2.max_correction_turns = 1.5;
                opt_m2.anchors = ext_anchors;
                bool threw_m2 = false;
                try {
                    (void)calibrate_field_phase_3d(
                        &fld2, {}, nullptr, geo, Shape{nz, ny, nx}, 0, nz, sheet_step, turn, ev, opt_m2);
                } catch (const std::runtime_error&) {
                    threw_m2 = true;
                }
                check(threw_m2, "control16f-3 M2 +2.15 external anchor > max_correction_turns did not throw (" + ltype + ")");

                const auto lat135 = calibrate_field_phase_3d(
                    &fld135, {}, nullptr, geo, Shape{nz, ny, nx}, 0, nz, sheet_step, turn, ev, opt_m2);
                check(lat135.correction_turns_max_abs <= 1.5 + 1e-9 &&
                          std::abs(lat135.correction_turns_median - 1.35) < 0.08,
                      "control16f-3 M2 +1.35+/-0.30 anchor lock violated (" + ltype + "): med=" +
                          std::to_string(lat135.correction_turns_median) +
                          " max=" + std::to_string(lat135.correction_turns_max_abs));
            }
        }

        // M4 regression: scroll_step_turns=2.0 + anisotropic z_step=30 != tangent_step=90.
        {
            Array fld_m4{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
            Array ct_m4{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
            for (std::size_t iz = 0; iz < nz; ++iz) {
                const double z = static_cast<double>(iz) * sp;
                for (std::size_t iy = 0; iy < ny; ++iy) {
                    const double y = static_cast<double>(iy) * sp;
                    for (std::size_t ix = 0; ix < nx; ++ix) {
                        const double x = static_cast<double>(ix) * sp;
                        const double dx = x - cx, dy = y - cy;
                        const double r = std::hypot(dx, dy);
                        double th = std::atan2(dy, dx);
                        if (th < 0.0) th += kTau;
                        const double a = th / kTau;
                        const double L_true = -12.0 + r / pitch + a;
                        const double dp_true = 0.25 * std::sin(th) + 0.08 * std::cos(kPi * z / H_z);
                        const std::size_t idx = (iz * ny + iy) * nx + ix;
                        fld_m4.data[idx] = sheet_step * (L_true + dp_true + static_cast<double>(turn.h) * a);
                        ct_m4.data[idx] = std::round(
                            std::clamp(105.0 + 55.0 * std::cos(kTau * (L_true - target_phase)), 5.0, 250.0));
                    }
                }
            }
            SheetEvidence ev_m4;
            ev_m4.ct = &ct_m4;
            ev_m4.ct_geometry = geo;
            PhaseCalibrationOptions opt_m4;
            opt_m4.enabled = true;
            opt_m4.lattice_type = "scroll";
            opt_m4.scroll_step_turns = 2.0;
            opt_m4.scroll_tangent_step_um = 90.0;
            opt_m4.scroll_z_step_um = 30.0;
            opt_m4.band_turns = 0.0;
            opt_m4.smoothness = 0.35;
            opt_m4.max_slope_ratio = 0.40;
            const auto lat_m4 = calibrate_field_phase_3d(
                &fld_m4, {}, nullptr, geo, Shape{nz, ny, nx}, 0, nz, sheet_step, turn, ev_m4, opt_m4);
            check(lat_m4.probes_accepted > 80 && lat_m4.wrapped_error_after_rms < 0.06,
                  "control16f-3 M4 wstep=2.0 anisotropic failed: acc=" +
                      std::to_string(lat_m4.probes_accepted) +
                      " rms=" + std::to_string(lat_m4.wrapped_error_after_rms));
            Array cal_m4 = fld_m4;
            apply_phase_calibration(cal_m4, geo, lat_m4, sheet_step);
            std::vector<double> m4_errs;
            for (std::size_t iz = 3; iz + 3 < nz; ++iz) {
                for (std::size_t iy = 0; iy < ny; ++iy) {
                    const double y = static_cast<double>(iy) * sp;
                    for (std::size_t ix = 0; ix < nx; ++ix) {
                        const double x = static_cast<double>(ix) * sp;
                        const double r = std::hypot(x - cx, y - cy);
                        if (r < 120.0 || r > 340.0) continue;
                        double th = std::atan2(y - cy, x - cx);
                        if (th < 0.0) th += kTau;
                        const double a = th / kTau;
                        const double L_true = -12.0 + r / pitch + a;
                        const double L_cal = cal_m4.data[(iz * ny + iy) * nx + ix] / sheet_step -
                                             static_cast<double>(turn.h) * a;
                        m4_errs.push_back(std::abs(wrap_h(L_cal - L_true)));
                    }
                }
            }
            check(percentile(m4_errs, 0.5) < 0.07,
                  "control16f-3 M4 median L err too high: " + std::to_string(percentile(m4_errs, 0.5)));
        }
    }

    // 16f-4) Edge-inconsistency veto & unanchored_policy ("fail" / "zero").
    {
        // Outlier quadrant (+0.45 turn jump) vetoed by max_edge_dphi_turns=0.25.
        Array fld{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
        Array ct{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
        for (std::size_t iz = 0; iz < nz; ++iz) {
            for (std::size_t iy = 0; iy < ny; ++iy) {
                const double y = static_cast<double>(iy) * sp;
                for (std::size_t ix = 0; ix < nx; ++ix) {
                    const double x = static_cast<double>(ix) * sp;
                    const double dx = x - cx, dy = y - cy;
                    const double r = std::hypot(dx, dy);
                    double th = std::atan2(dy, dx);
                    if (th < 0.0) th += kTau;
                    const double a = th / kTau;
                    const double L_true = -12.0 + r / pitch + a;
                    const double W_raw = sheet_step * (L_true + static_cast<double>(turn.h) * a);
                    const double outlier = (th < 0.5 * kPi) ? 0.45 : 0.0;
                    const double ctv = std::round(
                        std::clamp(105.0 + 55.0 * std::cos(kTau * (L_true - outlier - target_phase)), 5.0, 250.0));
                    const std::size_t idx = (iz * ny + iy) * nx + ix;
                    fld.data[idx] = W_raw;
                    ct.data[idx] = ctv;
                }
            }
        }
        SheetEvidence ev;
        ev.ct = &ct;
        ev.ct_geometry = geo;
        PhaseCalibrationOptions opt_veto;
        opt_veto.enabled = true;
        opt_veto.lattice_type = "scroll";
        opt_veto.scroll_step_turns = 1.0;
        opt_veto.scroll_tangent_step_um = 60.0;
        opt_veto.scroll_z_step_um = 50.0;
        opt_veto.band_turns = 0.0;
        opt_veto.smoothness = 0.5;
        opt_veto.max_edge_dphi_turns = 0.25;
        const auto lat_veto = calibrate_field_phase_3d(
            &fld, {}, nullptr, geo, Shape{nz, ny, nx}, 0, nz, sheet_step, turn, ev, opt_veto);
        check(lat_veto.mst_edges_rejected_dphi > 0,
              "control16f-4 expected mst_edges_rejected_dphi > 0");
        check(lat_veto.correction_turns_median < 0.08 && lat_veto.correction_turns_median > -0.08,
              "control16f-4 outlier corrupted main component median: " +
                  std::to_string(lat_veto.correction_turns_median));

        // Unanchored volume (CT always >= 85 -> valid CT probes, zero air-material-air anchors).
        Array ct_no_air{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
        for (std::size_t iz = 0; iz < nz; ++iz) {
            for (std::size_t iy = 0; iy < ny; ++iy) {
                const double y = static_cast<double>(iy) * sp;
                for (std::size_t ix = 0; ix < nx; ++ix) {
                    const double x = static_cast<double>(ix) * sp;
                    const double dx = x - cx, dy = y - cy;
                    const double r = std::hypot(dx, dy);
                    double th = std::atan2(dy, dx);
                    if (th < 0.0) th += kTau;
                    const double L_true = -12.0 + r / pitch + th / kTau;
                    ct_no_air.data[(iz * ny + iy) * nx + ix] =
                        std::round(115.0 + 30.0 * std::cos(kTau * (L_true - 0.15 - target_phase)));
                }
            }
        }
        SheetEvidence ev_na;
        ev_na.ct = &ct_no_air;
        ev_na.ct_geometry = geo;
        PhaseCalibrationOptions opt_u = opt_veto;
        opt_u.max_edge_dphi_turns = 0.30;
        opt_u.unanchored_policy = "fail";
        bool threw_fail = false;
        try {
            (void)calibrate_field_phase_3d(
                &fld, {}, nullptr, geo, Shape{nz, ny, nx}, 0, nz, sheet_step, turn, ev_na, opt_u);
        } catch (const std::runtime_error&) {
            threw_fail = true;
        }
        check(threw_fail, "control16f-4 unanchored_policy=fail did not throw");

        opt_u.unanchored_policy = "zero";
        const auto lat_z = calibrate_field_phase_3d(
            &fld, {}, nullptr, geo, Shape{nz, ny, nx}, 0, nz, sheet_step, turn, ev_na, opt_u);
        check(lat_z.anchors_detected == 0 && lat_z.unanchored_components > 0 &&
                  lat_z.correction_turns_max_abs == 0.0,
              "control16f-4 unanchored_policy=zero unexpected state: anc=" +
                  std::to_string(lat_z.anchors_detected) +
                  " unanc=" + std::to_string(lat_z.unanchored_components) +
                  " max_abs=" + std::to_string(lat_z.correction_turns_max_abs));
        std::cout << "control16f-4 PASS: mst_veto=" << lat_veto.mst_edges_rejected_dphi
                  << ", unanchored fail/zero OK\n";
    }
}

void test_control16g_phase_calibration_frozen_bundle_and_errors(const Path& dir) {
    const Path sub = dir / "phase_cal_frozen";
    fs::create_directories(sub);
    const double sp = 10.0;
    const std::size_t nz = 20, ny = 72, nx = 72;
    const double cx = 35.5 * sp, cy = 35.5 * sp;
    const double pitch = 50.0;
    const double sheet_step = 1.016;
    const double target_phase = 0.68;
    const double H_z = static_cast<double>(nz - 1) * sp;
    TurnOptions turn;
    turn.umbilicus = {{cx, cy, -sp}, {cx, cy, H_z + sp}};
    turn.h = -1;
    turn.phase = target_phase;

    Array fld{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
    Array ct{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
    for (std::size_t iz = 0; iz < nz; ++iz) {
        const double z = static_cast<double>(iz) * sp;
        for (std::size_t iy = 0; iy < ny; ++iy) {
            const double y = static_cast<double>(iy) * sp;
            for (std::size_t ix = 0; ix < nx; ++ix) {
                const double x = static_cast<double>(ix) * sp;
                const double dx = x - cx, dy = y - cy;
                const double r = std::hypot(dx, dy);
                double th = std::atan2(dy, dx);
                if (th < 0.0) th += kTau;
                const double a = th / kTau;
                const double L_true = -10.0 + r / pitch + a;
                const double dp_true = 0.30 * std::sin(th) + 0.12 * std::cos(kPi * z / H_z);
                const double W_raw = sheet_step * (L_true + dp_true + static_cast<double>(turn.h) * a);
                const double ctv = std::round(
                    std::clamp(105.0 + 55.0 * std::cos(kTau * (L_true - target_phase)), 5.0, 250.0));
                const std::size_t idx = (iz * ny + iy) * nx + ix;
                fld.data[idx] = W_raw;
                ct.data[idx] = ctv;
            }
        }
    }
    save_array(sub / "field.npy", fld);
    save_array(sub / "ct.npy", ct);

    auto write_cfg = [&](const Path& p, const std::string& body) {
        std::ofstream f(p);
        f << "{\n  \"schema\": \"sprezzatura-sheet-extract-v1\",\n"
          << "  \"field\": \"field.npy\",\n"
          << "  \"grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
          << "  \"sheet_step\": 1.016, \"pitch_um\": 10.0, \"offsets_um\": [0.0],\n"
          << "  \"turn\": {\"umbilicus\": [[" << cx << "," << cy << ",-10],["
          << cx << "," << cy << "," << (H_z + 10.0) << "]], \"h\": -1, \"phase\": 0.68},\n"
          << "  \"flattening\": \"turn-slim\", \"require_mask\": false, \"sheet_lock\": false,\n"
          << body << "\n}\n";
    };

    // 16g-1 & 16g-2 for both cartesian and scroll bundles.
    for (const std::string ltype : {"cartesian", "scroll"}) {
        const std::string pc_save =
            "  \"ct\": \"ct.npy\", \"ct_grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
            "  \"level\": -7,\n"
            "  \"phase_calibration\": {\"enabled\": true, \"mode\": \"ct\", \"lattice_type\": \"" + ltype + "\",\n"
            "    \"level_band\": [-10.0, -4.0], \"lattice_spacing_um\": 60.0,\n"
            "    \"scroll_step_turns\": 1.0, \"scroll_tangent_step_um\": 60.0, \"scroll_z_step_um\": 50.0,\n"
            "    \"smoothness\": 0.35, \"save_lattice\": true}";
        const Path bdir = sub / ("bundle_" + ltype);
        const Path cfg_b = sub / ("cfg_bundle_" + ltype + ".json");
        write_cfg(cfg_b, pc_save);
        const Json r_b = parse_json(extract_sheet(cfg_b, bdir));
        const Path man_path = bdir / "phase_lattice.json";
        check(fs::exists(man_path), "control16g missing phase_lattice.json for " + ltype);
        const std::string b_sha = r_b.at("phase_calibration").at("lattice_sha256").str();
        check(!b_sha.empty(), "control16g empty bundle lattice_sha256 for " + ltype);

        // Single & batch runs loading frozen bundle WITHOUT ct!
        const Path cfg_s = sub / ("cfg_single_" + ltype + ".json");
        write_cfg(cfg_s, "  \"level\": -7,\n  \"phase_calibration\": {\"enabled\": true, \"lattice\": \"bundle_" +
                             ltype + "/phase_lattice.json\"}");
        const Path out_s = sub / ("out_single_" + ltype);
        const Json r_s = parse_json(extract_sheet(cfg_s, out_s));

        const Path cfg_m = sub / ("cfg_batch_" + ltype + ".json");
        write_cfg(cfg_m, "  \"levels\": [-7, -6],\n  \"phase_calibration\": {\"enabled\": true, \"lattice\": \"bundle_" +
                             ltype + "/phase_lattice.json\"}");
        const Path out_m = sub / ("out_batch_" + ltype);
        const Json r_m = parse_json(extract_sheet(cfg_m, out_m));

        check(r_s.at("phase_calibration").at("loaded_from_file").boolean(),
              "control16g single missing loaded_from_file for " + ltype);
        check(r_m.at("phase_calibration").at("loaded_from_file").boolean(),
              "control16g batch missing loaded_from_file for " + ltype);
        check(r_s.at("phase_calibration").at("lattice_sha256").str() == b_sha &&
                  r_m.at("phase_calibration").at("lattice_sha256").str() == b_sha,
              "control16g SHA-256 mismatch across receipts for " + ltype);

        const Array xyz_s = load_array(out_s / "xyz.npy");
        const Array xyz_m = load_array(out_m / "sheet-0000" / "xyz.npy");
        check(xyz_s.shape == xyz_m.shape && xyz_s.data.size() == xyz_m.data.size(),
              "control16g shape mismatch single vs batch for " + ltype);
        double max_diff = 0.0;
        for (std::size_t i = 0; i < xyz_s.data.size(); ++i) {
            max_diff = std::max(max_diff, std::abs(xyz_s.data[i] - xyz_m.data[i]));
        }
        check(max_diff == 0.0,
              "control16g expected exact 0.0 um batch invariance for " + ltype +
                  ", got " + std::to_string(max_diff));

        // Verify pins recorded all bundle files.
        std::map<Path, std::string> pins;
        const auto loaded = load_phase_lattice_bundle(man_path, sheet_step, turn, &pins);
        check(loaded.loaded_from_file, "control16g loaded_from_file false");
        check(ltype == "scroll" ? (pins.size() == 6) : (pins.size() >= 2),
              "control16g unexpected pin count for " + ltype + ": " + std::to_string(pins.size()));

        // Security & integrity rejections helper.
        auto expect_inv = [&](auto&& fn, const std::string& label) {
            bool threw = false;
            try {
                fn();
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            check(threw, "control16g expected invalid_argument for " + ltype + "/" + label);
        };

        // M5 regression: coarse_stride=2 streaming batch invariance with blk=4 (scroll_tangent_step_um=160).
        if (ltype == "scroll") {
            const Path b4dir = sub / "bundle_scroll_b4";
            const Path cfg_b4 = sub / "cfg_bundle_scroll_b4.json";
            write_cfg(cfg_b4,
                      "  \"ct\": \"ct.npy\", \"ct_grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
                      "  \"level\": -7,\n"
                      "  \"phase_calibration\": {\"enabled\": true, \"mode\": \"ct\", \"lattice_type\": \"scroll\",\n"
                      "    \"level_band\": [-10.0, -4.0], \"scroll_step_turns\": 1.0,\n"
                      "    \"scroll_tangent_step_um\": 160.0, \"scroll_z_step_um\": 50.0,\n"
                      "    \"smoothness\": 0.35, \"save_lattice\": true}");
            (void)extract_sheet(cfg_b4, b4dir);

            const Path cfg_s2 = sub / "cfg_single_scroll_s2.json";
            write_cfg(cfg_s2, "  \"level\": -7, \"turn_metric\": {\"coarse_stride\": 2},\n"
                              "  \"phase_calibration\": {\"enabled\": true, \"lattice\": \"bundle_scroll_b4/phase_lattice.json\"}");
            const Path out_s2 = sub / "out_single_scroll_s2";
            (void)extract_sheet(cfg_s2, out_s2);

            const Path cfg_m2 = sub / "cfg_batch_scroll_s2.json";
            write_cfg(cfg_m2, "  \"levels\": [-7, -6], \"turn_metric\": {\"coarse_stride\": 2},\n"
                              "  \"phase_calibration\": {\"enabled\": true, \"lattice\": \"bundle_scroll_b4/phase_lattice.json\"}");
            const Path out_m2 = sub / "out_batch_scroll_s2";
            (void)extract_sheet(cfg_m2, out_m2);

            const Array xs2 = load_array(out_s2 / "xyz.npy");
            const Array xm2 = load_array(out_m2 / "sheet-0000" / "xyz.npy");
            check(xs2.shape == xm2.shape && xs2.data.size() == xm2.data.size(),
                  "control16g M5 coarse_stride=2 shape mismatch");
            double md2 = 0.0;
            std::size_t nan_mis = 0, nz_cnt = 0;
            for (std::size_t i = 0; i < xs2.data.size(); ++i) {
                const bool na = !std::isfinite(xs2.data[i]), nb = !std::isfinite(xm2.data[i]);
                if (na != nb) { ++nan_mis; continue; }
                if (na) continue;
                const double d = std::abs(xs2.data[i] - xm2.data[i]);
                if (d > 0.0) ++nz_cnt;
                md2 = std::max(md2, d);
            }
            std::ostringstream md_oss;
            md_oss << std::scientific << md2 << " (nz=" << nz_cnt << ", nan_mis=" << nan_mis << ")";
            check(md2 < 1e-10 && nan_mis == 0,
                  "control16g M5 expected <=1e-10 um invariance at stride=2 blk=4, got " + md_oss.str());
            std::cout << "control16g M5 PASS: stride=2 blk=4 max_diff=" << md_oss.str() << "\n";

            // M3: malformed/non-monotonic/bad-endpoint scroll_offsets & crafted overflow scroll_nz/scroll_nw.
            const Path odir = sub / "bad_offsets_scroll";
            fs::create_directories(odir);
            for (const auto& entry : fs::directory_iterator(b4dir)) {
                if (entry.is_regular_file()) fs::copy_file(entry.path(), odir / entry.path().filename());
            }
            Array bad_off = load_array(odir / "phase_scroll_offsets.npy");
            bad_off.data.back() = 0.0;  // bad endpoint & non-monotonic
            fs::remove(odir / "phase_scroll_offsets.npy");
            save_array(odir / "phase_scroll_offsets.npy", bad_off, "<u4");
            const std::string man_b4_txt = [&]() {
                std::ifstream mf(b4dir / "phase_lattice.json");
                std::ostringstream ss;
                ss << mf.rdbuf();
                return ss.str();
            }();
            const Json b4_doc = parse_json(man_b4_txt);
            Json::Object ovf_obj = b4_doc.object();
            ovf_obj["scroll_nz"] = Json(Json::Number{"1000000000000"});
            ovf_obj["scroll_nw"] = Json(Json::Number{"1000000000000"});
            const Path ovf_p = b4dir / "ovf_manifest.json";
            {
                std::ofstream of(ovf_p);
                of << Json(std::move(ovf_obj)).dump();
            }
            expect_inv([&] { (void)load_phase_lattice_bundle(ovf_p, sheet_step, turn); }, "scroll_overflow");

            // Save malformed scroll_offsets with valid SHA-256 via save_phase_lattice_bundle, then reload.
            const Path bad_sdir = sub / "bad_off_valid_sha";
            fs::create_directories(bad_sdir);
            PhaseCalibrationLattice bad_lat = loaded;
            bad_lat.scroll.slice_level_offsets.back() = 0;
            save_phase_lattice_bundle(bad_sdir, bad_lat, sheet_step, turn);
            expect_inv([&] { (void)load_phase_lattice_bundle(bad_sdir / "phase_lattice.json", sheet_step, turn); },
                       "scroll_offsets_nonmonotonic_endpoint");

            // Check tampered value_scale <= 0 rejection on scroll.
            Array tmp_f = fld;
            const Geometry g0{{0.0, 0.0, 0.0}, {sp, sp, sp}};
            expect_inv([&] { apply_phase_calibration(tmp_f, g0, loaded, 0.0); }, "value_scale_zero");
            expect_inv([&] { apply_phase_calibration(tmp_f, g0, loaded, -1.0); }, "value_scale_neg");

            bool threw_off = false;
            try {
                (void)load_phase_lattice_bundle(odir / "phase_lattice.json", sheet_step, turn);
            } catch (const std::runtime_error&) {
                threw_off = true;
            }
            check(threw_off, "control16g M3 tampered scroll_offsets did not throw");
        } else {
            // M3: Cartesian anchor_mask tamper & value_scale <= 0 rejection.
            const Path am_dir = sub / "tamper_am_cartesian";
            fs::create_directories(am_dir);
            for (const auto& entry : fs::directory_iterator(bdir)) {
                if (entry.is_regular_file()) fs::copy_file(entry.path(), am_dir / entry.path().filename());
            }
            const Path am_p = am_dir / "phase_anchor_mask.npy";
            {
                std::fstream af(am_p, std::ios::in | std::ios::out | std::ios::binary);
                af.seekg(-1, std::ios::end);
                char byte = 0;
                af.read(&byte, 1);
                byte ^= 0x01;
                af.seekp(-1, std::ios::end);
                af.write(&byte, 1);
            }
            bool threw_am = false;
            try {
                (void)load_phase_lattice_bundle(am_dir / "phase_lattice.json", sheet_step, turn);
            } catch (const std::runtime_error&) {
                threw_am = true;
            }
            check(threw_am, "control16g M3 tampered anchor_mask did not throw");
            Array tmp_f = fld;
            const Geometry g0{{0.0, 0.0, 0.0}, {sp, sp, sp}};
            expect_inv([&] { apply_phase_calibration(tmp_f, g0, loaded, 0.0); }, "value_scale_zero");
            expect_inv([&] { apply_phase_calibration(tmp_f, g0, loaded, -1.0); }, "value_scale_neg");
        }

        // Security & integrity rejections.
        expect_inv([&] { (void)load_phase_lattice_bundle(man_path, sheet_step + 0.01, turn); }, "sheet_step");
        TurnOptions bad_h = turn;
        bad_h.h = 1;
        expect_inv([&] { (void)load_phase_lattice_bundle(man_path, sheet_step, bad_h); }, "turn.h");
        TurnOptions bad_ph = turn;
        bad_ph.phase = 0.25;
        expect_inv([&] { (void)load_phase_lattice_bundle(man_path, sheet_step, bad_ph); }, "turn.phase");
        TurnOptions bad_u = turn;
        bad_u.umbilicus[0][0] += 1.0;
        expect_inv([&] { (void)load_phase_lattice_bundle(man_path, sheet_step, bad_u); }, "umbilicus");

        // Tamper 1 byte in array file -> MUST throw std::runtime_error SHA-256 mismatch.
        const Path tdir = sub / ("tamper_" + ltype);
        fs::create_directories(tdir);
        for (const auto& entry : fs::directory_iterator(bdir)) {
            if (entry.is_regular_file()) fs::copy_file(entry.path(), tdir / entry.path().filename());
        }
        const Path arr_p = tdir / (ltype == "scroll" ? "phase_scroll_dp.npy" : "phase_lattice.npy");
        {
            std::fstream af(arr_p, std::ios::in | std::ios::out | std::ios::binary);
            af.seekg(-1, std::ios::end);
            char byte = 0;
            af.read(&byte, 1);
            byte ^= 0x01;
            af.seekp(-1, std::ios::end);
            af.write(&byte, 1);
        }
        bool threw_sha = false;
        try {
            (void)load_phase_lattice_bundle(tdir / "phase_lattice.json", sheet_step, turn);
        } catch (const std::runtime_error&) {
            threw_sha = true;
        }
        check(threw_sha, "control16g tampered array did not throw for " + ltype);

        // Path traversal filename in manifest -> MUST throw invalid_argument.
        const std::string man_txt = [&]() {
            std::ifstream mf(man_path);
            std::ostringstream ss;
            ss << mf.rdbuf();
            return ss.str();
        }();
        const std::string target_fn = (ltype == "scroll" ? "phase_scroll_dp.npy" : "phase_lattice.npy");
        std::string trav_txt = man_txt;
        const auto pos = trav_txt.find(target_fn);
        check(pos != std::string::npos, "control16g filename not found in manifest");
        trav_txt.replace(pos, target_fn.size(), "../" + target_fn);
        const Path trav_p = bdir / ("trav_" + ltype + ".json");
        {
            std::ofstream tf(trav_p);
            tf << trav_txt;
        }
        expect_inv([&] { (void)load_phase_lattice_bundle(trav_p, sheet_step, turn); }, "path_traversal");
    }

    // Invalid config keys (including removed hv_smooth_sigma_px!).
    auto expect_cfg_inv = [&](const std::string& name, const std::string& pc_json) {
        const Path cp = sub / ("bad_" + name + ".json");
        write_cfg(cp, "  \"ct\": \"ct.npy\", \"ct_grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
                      "  \"level\": -7, \"phase_calibration\": " + pc_json);
        bool threw = false;
        try {
            (void)extract_sheet(cp, sub / ("out_bad_" + name));
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "control16g expected invalid_argument for config " + name);
    };
    expect_cfg_inv("lattice_type", "{\"lattice_type\": \"hex\"}");
    expect_cfg_inv("scroll_step_zero", "{\"lattice_type\": \"scroll\", \"scroll_step_turns\": 0}");
    expect_cfg_inv("max_edge_dphi", "{\"max_edge_dphi_turns\": 0.8}");
    expect_cfg_inv("radial_scale", "{\"radial_smoothness_scale\": 2.0}");
    expect_cfg_inv("unanchored", "{\"unanchored_policy\": \"skip\"}");
    expect_cfg_inv("hv_smooth_removed", "{\"hv_smooth_sigma_px\": 1.0}");

    std::cout << "control16g PASS: exact 0.0 um batch invariance, tamper/mismatch/traversal & invalid config rejections (cartesian & scroll)\n";
}

void test_control16h_phase_calibration_v21_unwrapping_and_local_guards(const Path& dir) {
    const Path sub = dir / "phase_cal_v21";
    fs::create_directories(sub);
    constexpr double sp = 10.0;
    constexpr double pitch = 100.0;
    constexpr double sheet_step = 1.016;
    constexpr double target_phase = 0.68;
    const std::size_t nz = 14, ny = 72, nx = 72;
    const double cx = 360.0, cy = 360.0;
    const Geometry geo{{0.0, 0.0, 0.0}, {sp, sp, sp}};
    TurnOptions turn;
    turn.umbilicus = {{cx, cy, -sp}, {cx, cy, static_cast<double>(nz) * sp}};
    turn.h = -1;
    turn.phase = target_phase;

    auto make_base_scroll = [&](auto&& dp_fn, auto&& ct_mod_fn, Array& fld, Array& ct) {
        fld = Array{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
        ct = Array{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
        for (std::size_t iz = 0; iz < nz; ++iz) {
            const double z = static_cast<double>(iz) * sp;
            for (std::size_t iy = 0; iy < ny; ++iy) {
                const double y = static_cast<double>(iy) * sp;
                for (std::size_t ix = 0; ix < nx; ++ix) {
                    const double x = static_cast<double>(ix) * sp;
                    const double dx = x - cx, dy = y - cy;
                    const double r = std::hypot(dx, dy);
                    double th = std::atan2(dy, dx);
                    if (th < 0.0) th += kTau;
                    const double a = th / kTau;
                    const double L_true = -12.0 + r / pitch + a;
                    const double dp = dp_fn(x, y, z, r, th, L_true);
                    const double W_raw = sheet_step * (L_true + dp + static_cast<double>(turn.h) * a);
                    double ctv = std::round(std::clamp(110.0 + 55.0 * std::cos(kTau * (L_true - target_phase)), 5.0, 250.0));
                    ctv = ct_mod_fn(x, y, z, r, th, ctv);
                    const std::size_t idx = (iz * ny + iy) * nx + ix;
                    fld.data[idx] = W_raw;
                    ct.data[idx] = ctv;
                }
            }
        }
    };

    auto base_scroll_opt = [&]() {
        PhaseCalibrationOptions opt;
        opt.enabled = true;
        opt.lattice_type = "scroll";
        opt.mode = "ct";
        opt.scroll_step_turns = 1.0;
        opt.scroll_tangent_step_um = 60.0;
        opt.scroll_z_step_um = 50.0;
        opt.band_turns = 0.0;
        opt.smoothness = 0.35;
        opt.max_slope_ratio = 0.40;
        opt.max_correction_turns = 1.5;
        return opt;
    };

    // 16h-1: Noisy residue scroll -> cycle-consistent Edge-IRLS prevents multivuelta drift & protects anchors.
    {
        Array fld, ct;
        make_base_scroll(
            [&](double, double, double, double, double th, double) {
                return 0.55 * std::sin(th);
            },
            [&](double, double, double z, double r, double th, double ctv) {
                // Corrupt ~10% localized residue pockets in CT phase to stress unwrapping.
                if (th > 0.4 && th < 0.75 && r > 180.0 && r < 270.0) {
                    return 255.0 - ctv;
                }
                if (th > 3.2 && th < 3.55 && z > 30.0 && z < 90.0 && r > 190.0 && r < 260.0) {
                    return std::round(std::clamp(110.0 + 55.0 * std::sin(0.25 * r + 7.0 * th), 5.0, 250.0));
                }
                return ctv;
            },
            fld, ct);
        SheetEvidence ev;
        ev.ct = &ct;
        ev.ct_geometry = geo;
        const auto opt = base_scroll_opt();
        const auto lat = calibrate_field_phase_3d(
            &fld, {}, nullptr, geo, Shape{nz, ny, nx}, 0, nz, sheet_step, turn, ev, opt);
        check(lat.unwrapped_outside_limit_nodes == 0,
              "control16h-1 expected 0 unwrapped nodes outside limit, got " +
                  std::to_string(lat.unwrapped_outside_limit_nodes));
        check(lat.wrapped_error_after_rms < 0.12 &&
                  lat.wrapped_error_after_rms < lat.wrapped_error_before_rms,
              "control16h-1 residual did not drop below 0.12: " +
                  std::to_string(lat.wrapped_error_before_rms) + " -> " +
                  std::to_string(lat.wrapped_error_after_rms));
        check(lat.irls_anchor_int_jumps == 0,
              "control16h-1 open anchors suffered IRLS int jumps");
        check(lat.anchors_detected > 0 && std::abs(lat.open_anchor_dp_median) <= 0.50,
              "control16h-1 open anchor median escaped [-0.5, 0.5]: " +
                  std::to_string(lat.open_anchor_dp_median));
        // Verify unwrapped accuracy against ground truth 0.55*sin(th) on uncorrupted bulk nodes.
        std::vector<double> diffs, abs_errs;
        for (std::size_t nid = 0; nid < lat.scroll.node_dp.size(); ++nid) {
            if (lat.scroll.node_mask[nid] < 2) continue;
            const double x = lat.scroll.node_xyz[3 * nid + 0];
            const double y = lat.scroll.node_xyz[3 * nid + 1];
            const double z = lat.scroll.node_xyz[3 * nid + 2];
            const double r = std::hypot(x - cx, y - cy);
            double th = std::atan2(y - cy, x - cx);
            if (th < 0.0) th += kTau;
            const bool in_p1 = (th > 0.35 && th < 0.80 && r > 170.0 && r < 280.0);
            const bool in_p2 = (th > 3.15 && th < 3.60 && z > 25.0 && z < 95.0 && r > 180.0 && r < 270.0);
            if (in_p1 || in_p2) continue;
            diffs.push_back(lat.scroll.node_dp[nid] - 0.55 * std::sin(th));
        }
        check(diffs.size() >= 50, "control16h-1 expected >= 50 uncorrupted bulk nodes");
        const double int_off = std::round(percentile(diffs, 0.5));
        for (double d : diffs) abs_errs.push_back(std::abs(d - int_off));
        const double err_med = percentile(abs_errs, 0.5);
        const double err_p95 = percentile(abs_errs, 0.95);
        check(err_med < 0.10 && err_p95 < 0.25,
              "control16h-1 unwrapped error too large (med=" + std::to_string(err_med) +
                  ", p95=" + std::to_string(err_p95) + ")");
        std::cout << "control16h-1 PASS: noisy residue scroll rms " << lat.wrapped_error_before_rms
                  << " -> " << lat.wrapped_error_after_rms
                  << ", unwrapped=[" << lat.unwrapped_min << "," << lat.unwrapped_max
                  << "], oa_med=" << lat.open_anchor_dp_median
                  << ", bulk_err med/p95=" << err_med << "/" << err_p95 << "\n";
    }

    // 16h-2: Extreme +1.9 tail + isolated zero-probe pocket -> no minimax flip, isolated stays 0.0, local tail clamp.
    {
        Array fld, ct;
        make_base_scroll(
            [&](double, double, double, double, double th, double) {
                // Clean bulk sits at +0.25 turns; pure-tangential triangle lobe on the 135-deg diagonal peaks at +1.90.
                const double dth = std::abs(std::remainder(th - 2.356194490192345, kTau));
                if (dth < 1.10) return 0.25 + 1.65 * (1.0 - dth / 1.10);
                return 0.25;
            },
            [&](double x, double y, double, double, double, double ctv) {
                // Keep Q1 corner island flat CT (isolated by NaN moat) and an unmoated Q4 flat corner
                // wide enough for the radial probe scan so connected inactive nodes extrapolate smoothly.
                if (x >= 575.0 && y >= 575.0) return 110.0;
                if (x >= 530.0 && y <= 190.0) return 110.0;
                return ctv;
            },
            fld, ct);
        // Carve a NaN moat isolating the flat-CT corner island (x >= 615 && y >= 615) both tangentially
        // (along k=-8) and radially (blocking k=-9 at r=275 um) from the active scroll.
        for (std::size_t iz = 0; iz < nz; ++iz) {
            for (std::size_t iy = 0; iy < ny; ++iy) {
                const double y = static_cast<double>(iy) * sp;
                for (std::size_t ix = 0; ix < nx; ++ix) {
                    const double x = static_cast<double>(ix) * sp;
                    const double r = std::hypot(x - cx, y - cy);
                    double th = std::atan2(y - cy, x - cx);
                    if (th < 0.0) th += kTau;
                    const bool tang_moat = (x >= 575.0 && y >= 575.0 && (x < 615.0 || y < 615.0));
                    const bool rad_moat = (r >= 245.0 && r <= 305.0 && th >= 0.48 && th <= 1.09);
                    if (tang_moat || rad_moat) {
                        fld.data[(iz * ny + iy) * nx + ix] = std::numeric_limits<double>::quiet_NaN();
                    }
                }
            }
        }
        SheetEvidence ev;
        ev.ct = &ct;
        ev.ct_geometry = geo;
        auto opt = base_scroll_opt();
        opt.scroll_tangent_step_um = 35.0;
        opt.max_correction_turns = 1.5;
        opt.max_slope_ratio = 0.45;
        opt.max_edge_dphi_turns = 0.50;
        const auto lat = calibrate_field_phase_3d(
            &fld, {}, nullptr, geo, Shape{nz, ny, nx}, 0, nz, sheet_step, turn, ev, opt);
        check(lat.anchors_detected > 0, "control16h-2 expected open anchors > 0");
        check(lat.recenter_k_pick == 0.0,
              "control16h-2 minimax flipped recenter_k_pick to " + std::to_string(lat.recenter_k_pick));
        check(std::abs(lat.open_anchor_dp_median - 0.25) < 0.12,
              "control16h-2 open anchor median drifted from +0.25: " +
                  std::to_string(lat.open_anchor_dp_median));
        check(lat.open_anchor_abs_gt_half_frac < 0.48,
              "control16h-2 too many open anchors > 0.5: " +
                  std::to_string(lat.open_anchor_abs_gt_half_frac));
        check(lat.tail_nodes_clamped > 0,
              "control16h-2 expected local tail clamping on +1.9 pocket");
        check(lat.correction_turns_max_abs <= 1.5 + 1e-9,
              "control16h-2 max_abs exceeded 1.5: " + std::to_string(lat.correction_turns_max_abs));
        // Confirm isolated zero-probe corner-island nodes stay strictly 0.0 and connected inactive nodes extrapolate.
        std::size_t iso_count = 0, conn_inact_count = 0;
        for (std::size_t nid = 0; nid < lat.scroll.node_dp.size(); ++nid) {
            const double x = lat.scroll.node_xyz[3 * nid + 0];
            const double y = lat.scroll.node_xyz[3 * nid + 1];
            if (lat.scroll.node_mask[nid] != 0) continue;
            if (x >= 620.0 && y >= 620.0) {
                ++iso_count;
                check(lat.scroll.node_dp[nid] == 0.0,
                      "control16h-2 isolated zero-probe node leaked nonzero dp=" +
                          std::to_string(lat.scroll.node_dp[nid]));
            } else if (x >= 580.0 && y <= 140.0) {
                ++conn_inact_count;
                check(lat.scroll.node_dp[nid] != 0.0 &&
                          std::abs(lat.scroll.node_dp[nid] - 0.25) < 0.15,
                      "control16h-2 connected inactive node failed smooth extrapolation dp=" +
                          std::to_string(lat.scroll.node_dp[nid]));
            }
        }
        check(iso_count > 0, "control16h-2 expected isolated zero-probe nodes > 0");
        check(conn_inact_count > 0, "control16h-2 expected connected inactive nodes > 0");
        std::cout << "control16h-2 PASS: no minimax jump (k_pick=" << lat.recenter_k_pick
                  << ", oa_med=" << lat.open_anchor_dp_median
                  << ", tail_clamped=" << lat.tail_nodes_clamped
                  << ", iso_zero=" << iso_count
                  << ", conn_extrap=" << conn_inact_count << ")\n";
    }

    // 16h-3: Single localized steep radial compression edge -> local guard enforces <= 0.25 without global RMS collapse.
    PhaseCalibrationLattice lat_16h3;
    {
        Array fld, ct;
        make_base_scroll(
            [&](double, double, double, double r, double th, double) {
                double dp = 0.45 * std::sin(th);
                // Smooth step inside a narrow diagonal sector creating >0.40 compression jump across 1 turn while keeping loc_pitch >= 50 um.
                if (th > 0.55 && th < 1.00 && r > 220.0) {
                    const double s = std::clamp((r - 220.0) / 65.0, 0.0, 1.0);
                    dp += 0.65 * s;
                }
                return dp;
            },
            [&](double, double, double, double, double, double ctv) { return ctv; },
            fld, ct);
        SheetEvidence ev;
        ev.ct = &ct;
        ev.ct_geometry = geo;
        auto opt = base_scroll_opt();
        opt.max_slope_ratio = 0.25;
        opt.max_edge_dphi_turns = 0.50;
        lat_16h3 = calibrate_field_phase_3d(
            &fld, {}, nullptr, geo, Shape{nz, ny, nx}, 0, nz, sheet_step, turn, ev, opt);
        check(lat_16h3.max_slope_ratio <= 0.25 + 1e-9,
              "control16h-3 slope exceeded 0.25: " + std::to_string(lat_16h3.max_slope_ratio));
        check(lat_16h3.damped && lat_16h3.slope_edges_clamped > 0,
              "control16h-3 expected local slope clamp to fire");
        check(lat_16h3.wrapped_error_after_rms < 0.12 &&
                  lat_16h3.wrapped_error_after_rms < lat_16h3.wrapped_error_before_rms,
              "control16h-3 global RMS collapsed: " +
                  std::to_string(lat_16h3.wrapped_error_before_rms) + " -> " +
                  std::to_string(lat_16h3.wrapped_error_after_rms));
        std::cout << "control16h-3 PASS: local slope clamp (edges=" << lat_16h3.slope_edges_clamped
                  << ", max_slope=" << lat_16h3.max_slope_ratio
                  << ", rms " << lat_16h3.wrapped_error_before_rms
                  << " -> " << lat_16h3.wrapped_error_after_rms << ")\n";
    }

    // 16h-4: One-sided radial expansion (-0.35/turn) stays undamped; compression (+0.50/turn) clamps locally.
    {
        auto run_ramp = [&](double slope_per_turn) {
            Array fld, ct;
            make_base_scroll(
                [&](double, double, double, double r, double, double) {
                    const double w_rel = std::clamp((r - 120.0) / pitch, 0.0, 2.0);
                    return slope_per_turn * (w_rel - 1.0);
                },
                [&](double, double, double, double, double, double ctv) { return ctv; },
                fld, ct);
            SheetEvidence ev;
            ev.ct = &ct;
            ev.ct_geometry = geo;
            auto opt = base_scroll_opt();
            opt.max_slope_ratio = 0.25;
            opt.max_edge_dphi_turns = 0.50;
            opt.smoothness = 0.10;
            return calibrate_field_phase_3d(
                &fld, {}, nullptr, geo, Shape{nz, ny, nx}, 0, nz, sheet_step, turn, ev, opt);
        };
        const auto lat_exp = run_ramp(-0.35);
        const auto lat_cmp = run_ramp(+0.50);
        check(!lat_exp.damped && lat_exp.slope_edges_clamped == 0 &&
                  lat_exp.wrapped_error_after_rms < 0.12,
              "control16h-4 radial expansion erroneously triggered slope guard or lost fit: damped=" +
                  std::to_string(lat_exp.damped) + " edges=" + std::to_string(lat_exp.slope_edges_clamped) +
                  " rms=" + std::to_string(lat_exp.wrapped_error_after_rms));
        check(lat_cmp.damped && lat_cmp.slope_edges_clamped > 0 &&
                  lat_cmp.max_slope_ratio <= 0.25 + 1e-9,
              "control16h-4 radial compression failed to trigger local slope guard: damped=" +
                  std::to_string(lat_cmp.damped) + " edges=" + std::to_string(lat_cmp.slope_edges_clamped) +
                  " slope=" + std::to_string(lat_cmp.max_slope_ratio));
        std::cout << "control16h-4 PASS: one-sided expansion undamped (0) vs compression clamped ("
                  << lat_cmp.slope_edges_clamped << ", max_slope=" << lat_cmp.max_slope_ratio << ")\n";
    }

    // 16h-5: Distinct nonzero sentinel round-trip, legacy omit defaults, negative validation & receipt keys.
    {
        const Path bdir = sub / "bundle_v21";
        fs::create_directories(bdir);
        PhaseCalibrationLattice lat_sent = lat_16h3;
        lat_sent.irls_int_jumps = 7;
        lat_sent.irls_anchor_int_jumps = 2;
        lat_sent.unwrapped_outside_limit_nodes = 13;
        lat_sent.slope_edges_clamped = 19;
        lat_sent.tail_nodes_clamped = 5;
        lat_sent.unwrapped_min = -0.73;
        lat_sent.unwrapped_max = 1.42;
        lat_sent.irls_wrapped_error_rms = 0.043;
        lat_sent.recenter_r_bar = -0.07;
        lat_sent.recenter_k_pick = 1.0;
        lat_sent.open_anchor_dp_p05 = -0.31;
        lat_sent.open_anchor_dp_median = 0.14;
        lat_sent.open_anchor_dp_p95 = 0.62;
        lat_sent.open_anchor_abs_gt_half_frac = 0.19;
        save_phase_lattice_bundle(bdir, lat_sent, sheet_step, turn,
                                  std::make_pair(-12.0, -7.0), std::make_pair(std::size_t{0}, nz));
        const auto rt = load_phase_lattice_bundle(bdir / "phase_lattice.json", sheet_step, turn);
        check(rt.irls_int_jumps == 7 &&
                  rt.irls_anchor_int_jumps == 2 &&
                  rt.unwrapped_outside_limit_nodes == 13 &&
                  rt.slope_edges_clamped == 19 &&
                  rt.tail_nodes_clamped == 5 &&
                  std::abs(rt.unwrapped_min - (-0.73)) < 1e-12 &&
                  std::abs(rt.unwrapped_max - 1.42) < 1e-12 &&
                  std::abs(rt.irls_wrapped_error_rms - 0.043) < 1e-12 &&
                  std::abs(rt.recenter_r_bar - (-0.07)) < 1e-12 &&
                  std::abs(rt.recenter_k_pick - 1.0) < 1e-12 &&
                  std::abs(rt.open_anchor_dp_median - 0.14) < 1e-12 &&
                  std::abs(rt.open_anchor_dp_p05 - (-0.31)) < 1e-12 &&
                  std::abs(rt.open_anchor_dp_p95 - 0.62) < 1e-12 &&
                  std::abs(rt.open_anchor_abs_gt_half_frac - 0.19) < 1e-12,
              "control16h-5 sentinel stage diagnostics round-trip mismatch");

        const std::vector<std::string> kDiagKeys = {
            "irls_int_jumps", "irls_anchor_int_jumps", "unwrapped_outside_limit_nodes",
            "slope_edges_clamped", "tail_nodes_clamped", "unwrapped_min", "unwrapped_max",
            "irls_wrapped_error_rms", "recenter_r_bar", "recenter_k_pick",
            "open_anchor_dp_median", "open_anchor_dp_p05", "open_anchor_dp_p95",
            "open_anchor_abs_gt_half_frac"
        };
        const std::string man_raw = [&]() {
            std::ifstream mf(bdir / "phase_lattice.json");
            std::ostringstream ss;
            ss << mf.rdbuf();
            return ss.str();
        }();
        const Json base_doc = parse_json(man_raw);
        {
            Json::Object leg = base_doc.object();
            for (const auto& k : kDiagKeys) leg.erase(k);
            const Path leg_p = bdir / "legacy_manifest.json";
            std::ofstream of(leg_p);
            of << Json(std::move(leg)).dump();
            of.close();
            const auto rl = load_phase_lattice_bundle(leg_p, sheet_step, turn);
            check(rl.irls_int_jumps == 0 && rl.irls_anchor_int_jumps == 0 &&
                      rl.unwrapped_outside_limit_nodes == 0 && rl.slope_edges_clamped == 0 &&
                      rl.tail_nodes_clamped == 0 && rl.unwrapped_min == 0.0 &&
                      rl.unwrapped_max == 0.0 && rl.irls_wrapped_error_rms == 0.0 &&
                      rl.recenter_r_bar == 0.0 && rl.recenter_k_pick == 0.0 &&
                      rl.open_anchor_dp_median == 0.0 && rl.open_anchor_dp_p05 == 0.0 &&
                      rl.open_anchor_dp_p95 == 0.0 && rl.open_anchor_abs_gt_half_frac == 0.0,
                  "control16h-5 legacy omit defaults mismatch");
        }
        auto expect_bad_man = [&](const std::string& tag, auto&& mutate) {
            Json::Object obj = base_doc.object();
            mutate(obj);
            const Path bp = bdir / ("bad_" + tag + ".json");
            std::ofstream of(bp);
            of << Json(std::move(obj)).dump();
            of.close();
            bool threw = false;
            try {
                (void)load_phase_lattice_bundle(bp, sheet_step, turn);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            check(threw, "control16h-5 expected invalid_argument for " + tag);
        };
        expect_bad_man("neg_rms", [](Json::Object& o) { o["irls_wrapped_error_rms"] = Json(Json::Number{"-0.1"}); });
        expect_bad_man("frac_gt_1", [](Json::Object& o) { o["open_anchor_abs_gt_half_frac"] = Json(Json::Number{"1.2"}); });
        expect_bad_man("unw_order", [](Json::Object& o) {
            o["unwrapped_min"] = Json(Json::Number{"2.0"});
            o["unwrapped_max"] = Json(Json::Number{"1.0"});
        });
        expect_bad_man("oa_order", [](Json::Object& o) {
            o["open_anchor_dp_p05"] = Json(Json::Number{"0.5"});
            o["open_anchor_dp_median"] = Json(Json::Number{"0.1"});
        });
        expect_bad_man("r_bar_range", [](Json::Object& o) { o["recenter_r_bar"] = Json(Json::Number{"0.75"}); });

        // Verify SHEET-EXTRACT.json receipt emits all 14 stage diagnostic keys.
        Array rfld, rct;
        make_base_scroll(
            [&](double, double, double, double, double th, double) { return 0.25 * std::sin(th); },
            [&](double, double, double, double, double, double ctv) { return ctv; },
            rfld, rct);
        save_array(sub / "rfld.npy", rfld);
        save_array(sub / "rct.npy", rct);
        const Path cfg_r = sub / "cfg_receipt.json";
        {
            std::ofstream cf(cfg_r);
            cf << "{\n  \"schema\": \"sprezzatura-sheet-extract-v1\",\n"
               << "  \"field\": \"rfld.npy\", \"ct\": \"rct.npy\",\n"
               << "  \"grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
               << "  \"ct_grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
               << "  \"sheet_step\": 1.016, \"pitch_um\": 10.0, \"offsets_um\": [0.0], \"level\": -9,\n"
               << "  \"turn\": {\"umbilicus\": [[" << cx << "," << cy << ",-10],["
               << cx << "," << cy << "," << (static_cast<double>(nz) * sp) << "]], \"h\": -1, \"phase\": 0.68},\n"
               << "  \"flattening\": \"turn-slim\", \"require_mask\": false, \"sheet_lock\": false,\n"
               << "  \"phase_calibration\": {\"enabled\": true, \"mode\": \"ct\", \"lattice_type\": \"scroll\",\n"
               << "    \"scroll_step_turns\": 1.0, \"scroll_tangent_step_um\": 60.0, \"scroll_z_step_um\": 50.0,\n"
               << "    \"band_turns\": 0, \"smoothness\": 0.35}\n}\n";
        }
        const Json rec = parse_json(extract_sheet(cfg_r, sub / "receipt_out"));
        const auto& pcj = rec.at("phase_calibration");
        for (const auto& k : kDiagKeys) {
            check(pcj.has(k), "control16h-5 receipt missing phase_calibration." + k);
        }
        std::cout << "control16h-5 PASS: 14 nonzero sentinels, legacy omit defaults, negative checks & receipt keys OK\n";
    }

    // 16h-6: Positive minimax gate (scroll & cartesian), cartesian 0.60 non-trigger, and Stage-3A anchor pinning.
    {
        auto run_mm = [&](const std::string& ltype, double bulk, double peak, double lim) {
            Array fld, ct;
            make_base_scroll(
                [&](double, double, double, double, double th, double) {
                    const double dth = std::abs(std::remainder(th - 2.356194490192345, kTau));
                    if (dth < 0.85) return bulk + (peak - bulk) * (1.0 - dth / 0.85);
                    return bulk;
                },
                [&](double, double, double, double, double, double ctv) { return ctv; },
                fld, ct);
            SheetEvidence ev;
            ev.ct = &ct;
            ev.ct_geometry = geo;
            auto opt = base_scroll_opt();
            opt.lattice_type = ltype;
            opt.lattice_spacing_um = 50.0;
            opt.scroll_tangent_step_um = 35.0;
            opt.smoothness = 0.05;
            opt.max_correction_turns = lim;
            opt.max_slope_ratio = 0.50;
            opt.max_edge_dphi_turns = 0.50;
            return calibrate_field_phase_3d(
                &fld, {}, nullptr, geo, Shape{nz, ny, nx}, 0, nz, sheet_step, turn, ev, opt);
        };
        auto fmt_diag = [](const PhaseCalibrationLattice& l) {
            return "k_pick=" + std::to_string(l.recenter_k_pick) +
                   " oa_med=" + std::to_string(l.open_anchor_dp_median) +
                   " max_abs=" + std::to_string(l.correction_turns_max_abs) +
                   " unw=[" + std::to_string(l.unwrapped_min) + "," +
                   std::to_string(l.unwrapped_max) + "]" +
                   " damped=" + std::to_string(l.damped) +
                   " tail=" + std::to_string(l.tail_nodes_clamped);
        };
        const auto sc_trig = run_mm("scroll", 0.44, 1.12, 0.95);
        check(sc_trig.recenter_k_pick == 1.0 && !sc_trig.damped && sc_trig.tail_nodes_clamped == 0,
              "control16h-6 scroll positive minimax failed: " + fmt_diag(sc_trig));
        const auto ct_trig = run_mm("cartesian", 0.32, 0.96, 0.80);
        check(ct_trig.recenter_k_pick == 1.0 && ct_trig.correction_turns_max_abs <= 0.80 + 1e-9 &&
                  std::abs(ct_trig.open_anchor_dp_median - (-0.68)) < 0.08,
              "control16h-6 cartesian positive minimax failed: " + fmt_diag(ct_trig));
        const auto ct_keep = run_mm("cartesian", 0.12, 0.96, 0.80);
        check(ct_keep.recenter_k_pick == 0.0,
              "control16h-6 cartesian 0.60 gate erroneously flipped: " + fmt_diag(ct_keep));

        // Stage-3A compliance==0 external anchor pinning inside a steep compression zone.
        Array fld, ct;
        make_base_scroll(
            [&](double, double, double, double r, double, double) {
                const double w_rel = std::clamp((r - 120.0) / pitch, 0.0, 2.0);
                return 0.50 * (w_rel - 1.0);
            },
            [&](double, double, double, double, double, double ctv) { return ctv; },
            fld, ct);
        SheetEvidence ev;
        ev.ct = &ct;
        ev.ct_geometry = geo;
        auto opt = base_scroll_opt();
        opt.max_slope_ratio = 0.25;
        opt.max_edge_dphi_turns = 0.50;
        opt.smoothness = 0.10;
        PhaseAnchor anc;
        anc.xyz = {cx + 220.0, cy, 0.5 * static_cast<double>(nz) * sp};
        anc.target_level = -12.0 + 220.0 / pitch;
        anc.weight = 1.0;
        opt.anchors.push_back(anc);
        const auto lat_pin = calibrate_field_phase_3d(
            &fld, {}, nullptr, geo, Shape{nz, ny, nx}, 0, nz, sheet_step, turn, ev, opt);
        check(lat_pin.anchors_external == 1 && lat_pin.slope_edges_clamped > 0 &&
                  lat_pin.anchor_integer_residual_rms < 0.05,
              "control16h-6 external anchor slipped under Stage-3A: ext=" +
                  std::to_string(lat_pin.anchors_external) + " edges=" +
                  std::to_string(lat_pin.slope_edges_clamped) + " ares=" +
                  std::to_string(lat_pin.anchor_integer_residual_rms));
        std::cout << "control16h-6 PASS: minimax gate (scroll=" << sc_trig.recenter_k_pick
                  << ", cart_trig=" << ct_trig.recenter_k_pick
                  << ", cart_keep=" << ct_keep.recenter_k_pick
                  << ") & Stage-3A anchor pin (edges=" << lat_pin.slope_edges_clamped
                  << ", ares=" << lat_pin.anchor_integer_residual_rms << ")\n";
    }
}

struct TestEnvGuard {
    std::string key;
    bool had_old = false;
    std::string old_val;
    explicit TestEnvGuard(const char* k, const char* v) : key(k) {
        if (const char* prev = std::getenv(k)) {
            had_old = true;
            old_val = prev;
        }
        if (v) ::setenv(k, v, 1);
        else ::unsetenv(k);
    }
    ~TestEnvGuard() {
        if (had_old) ::setenv(key.c_str(), old_val.c_str(), 1);
        else ::unsetenv(key.c_str());
    }
};

void test_control17_lattice_out_and_stage2_and_chunk_index(const Path& dir) {
    const Path sub = dir / "ctrl17_lattice_out";
    fs::create_directories(sub);

    // Build a synthetic scroll field + CT matching control16g.
    constexpr double sp = 10.0;
    constexpr double pitch = 100.0;
    constexpr double sheet_step = 1.016;
    constexpr double target_phase = 0.68;
    const std::size_t nz = 12, ny = 64, nx = 64;
    const double cx = 320.0, cy = 320.0;
    Array fld{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
    Array ct{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
    for (std::size_t iz = 0; iz < nz; ++iz) {
        for (std::size_t iy = 0; iy < ny; ++iy) {
            const double dy = static_cast<double>(iy) * sp - cy;
            for (std::size_t ix = 0; ix < nx; ++ix) {
                const double dx = static_cast<double>(ix) * sp - cx;
                const double r = std::hypot(dx, dy);
                double th = std::atan2(dy, dx);
                if (th < 0.0) th += kTau;
                const double a = th / kTau;
                const double L_true = -10.0 + r / pitch + a;
                const double dp = 0.18 * std::sin(th);
                const std::size_t idx = (iz * ny + iy) * nx + ix;
                fld.data[idx] = sheet_step * (L_true + dp - a);
                ct.data[idx] = std::round(std::clamp(110.0 + 55.0 * std::cos(kTau * (L_true - target_phase)), 5.0, 250.0));
            }
        }
    }
    save_array(sub / "field.npy", fld);
    save_array(sub / "ct.npy", ct);

    auto write_cfg = [&](const Path& p, const std::string& extra) {
        std::ofstream os(p);
        os << "{\n"
           << "  \"schema\": \"sprezzatura-sheet-extract-v1\",\n"
           << "  \"frame\": \"local/ct\", \"calibration\": \"test\",\n"
           << "  \"field\": \"field.npy\",\n"
           << "  \"grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
           << "  \"ct\": \"ct.npy\",\n"
           << "  \"ct_grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
           << "  \"sheet_step\": 1.016, \"pitch_um\": 10.0, \"level\": -7,\n"
           << "  \"turn\": {\"h\": -1, \"phase\": 0.68, \"umbilicus\": [[320, 320, -10], [320, 320, 130]]},\n"
           << "  \"flattening\": \"turn-slim\",\n"
           << "  \"sheet_lock\": {\"enabled\": true, \"pixel_lock\": true, \"pixel_max_shift_um\": 25.0},\n"
           << "  \"write_npy\": true,\n"
           << extra << "\n}\n";
    };

    TurnOptions turn;
    turn.h = -1;
    turn.phase = target_phase;
    turn.umbilicus = {{cx, cy, -sp}, {cx, cy, 130.0}};

    // D1: Happy path lattice_out and exact reload invariance.
    const Path lat_dir = sub / "lat_happy";
    const Path out_happy = sub / "out";
    const Path cfg_happy = sub / "cfg_happy.json";
    write_cfg(cfg_happy,
              "  \"z_band_planes\": 8, \"z_overlap_planes\": 4,\n"
              "  \"phase_calibration\": {\"enabled\": true, \"lattice_type\": \"scroll\", \"mode\": \"ct\",\n"
              "    \"scroll_step_turns\": 1.0, \"scroll_tangent_step_um\": 60.0, \"scroll_z_step_um\": 50.0,\n"
              "    \"band_turns\": 0.0, \"smoothness\": 0.35, \"lattice_out\": \"lat_happy\"}");
    const Json r_happy = parse_json(extract_sheet(cfg_happy, out_happy));
    const std::string sha_happy = r_happy.at("phase_calibration").at("lattice_sha256").str();
    check(!sha_happy.empty(), "control17 empty lattice_sha256 on out_happy");
    check(fs::exists(lat_dir / "phase_lattice.json") && fs::exists(lat_dir / "phase_scroll_dp.npy"),
          "control17 lattice_out missing bundle files");
    const auto reloaded = load_phase_lattice_bundle(lat_dir / "phase_lattice.json", sheet_step, turn);
    check(reloaded.loaded_from_file && !reloaded.scroll.node_dp.empty(),
          "control17 reloaded lattice_out bundle invalid");

    // Reloading frozen bundle must produce 0.0 max XYZ diff and identical lattice_sha256.
    const Path out_reload = sub / "out_reload";
    const Path cfg_reload = sub / "cfg_reload.json";
    write_cfg(cfg_reload,
              "  \"z_band_planes\": 8, \"z_overlap_planes\": 4,\n"
              "  \"phase_calibration\": {\"enabled\": true, \"lattice\": \"lat_happy/phase_lattice.json\"}");
    const Json r_reload = parse_json(extract_sheet(cfg_reload, out_reload));
    check(r_reload.at("phase_calibration").at("lattice_sha256").str() == sha_happy,
          "control17 lattice_sha256 mismatch between lattice_out and reload");
    const Array xyz_h = load_array(out_happy / "xyz.npy");
    const Array xyz_r = load_array(out_reload / "xyz.npy");
    check(xyz_h.shape == xyz_r.shape && xyz_h.data.size() == xyz_r.data.size(),
          "control17 reload xyz shape mismatch");
    for (std::size_t i = 0; i < xyz_h.data.size(); ++i) {
        if (std::isnan(xyz_h.data[i])) check(std::isnan(xyz_r.data[i]), "control17 reload NaN mismatch");
        else check(xyz_h.data[i] == xyz_r.data[i], "control17 reload xyz diff != 0.0");
    }

    // D2: Crash-survival: guaranteed post-calibration failure rolls back output while preserving lattice_out!
    const Path lat_crash = sub / "lat_crash";
    const Path out_crash = sub / "out_crash";
    const Path cfg_crash = sub / "cfg_crash.json";
    write_cfg(cfg_crash,
              "  \"turn_metric\": {\"iterations\": 0, \"limit\": 1e-6, \"strict\": true},\n"
              "  \"phase_calibration\": {\"enabled\": true, \"lattice_type\": \"scroll\", \"mode\": \"ct\",\n"
              "    \"scroll_step_turns\": 1.0, \"scroll_tangent_step_um\": 60.0, \"scroll_z_step_um\": 50.0,\n"
              "    \"band_turns\": 0.0, \"smoothness\": 0.35, \"lattice_out\": \"lat_crash\"}");
    bool crash_threw = false;
    try {
        (void)extract_sheet(cfg_crash, out_crash);
    } catch (const std::exception&) {
        crash_threw = true;
    }
    check(crash_threw, "control17 strict turn_metric failure did not throw");
    check(!fs::exists(out_crash), "control17 output directory must not exist after rollback");
    check(fs::exists(lat_crash / "phase_lattice.json") && fs::exists(lat_crash / "phase_scroll_dp.npy"),
          "control17 lattice_out must survive post-calibration failure");
    const auto crash_reloaded = load_phase_lattice_bundle(lat_crash / "phase_lattice.json", sheet_step, turn);
    check(crash_reloaded.loaded_from_file && !crash_reloaded.scroll.node_dp.empty(),
          "control17 crash-survived lattice_out bundle failed to reload");

    // D3: Invalid lattice_out configurations rejected up front.
    auto expect_throw = [&](const std::string& label, const std::string& pc_json, const Path& target_out) {
        const Path cp = sub / ("bad_lo_" + label + ".json");
        write_cfg(cp, "  \"phase_calibration\": " + pc_json);
        bool threw = false;
        try {
            (void)extract_sheet(cp, target_out);
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "control17 expected rejection for " + label);
    };
    expect_throw("both", "{\"enabled\": true, \"lattice\": \"lat_happy/phase_lattice.json\", \"lattice_out\": \"lat_x\"}", sub / "o_both");
    expect_throw("exists", "{\"enabled\": true, \"lattice_out\": \"lat_happy\"}", sub / "o_exists");
    expect_throw("same_out", "{\"enabled\": true, \"lattice_out\": \"same_dir\"}", sub / "same_dir");
    expect_throw("nested_in_out", "{\"enabled\": true, \"lattice_out\": \"nest_out/lat\"}", sub / "nest_out");
    expect_throw("out_in_lat", "{\"enabled\": true, \"lattice_out\": \"rev_lat\"}", sub / "rev_lat" / "out");

    // Verify whitespace-prefixed negative values cannot wrap strtoull to max cap.
    {
        const std::size_t expected_default =
            std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, 64);
        for (const char* bad : {"\t-1", "\n-1", " -5", "+8", "12abc", "0"}) {
            TestEnvGuard eg("WF_SURFACE_THREADS", bad);
            check(detail::surface_thread_cap() == expected_default,
                  std::string("control17 WF_SURFACE_THREADS accepted invalid value: ") + bad);
        }
    }

    // Sibling prefix (out_lat vs out) must be accepted (no false string-prefix collision!).
    const Path lat_sib = sub / "sib_lat";
    const Path out_sib = sub / "sib";
    const Path cfg_sib = sub / "cfg_sib.json";
    write_cfg(cfg_sib,
              "  \"phase_calibration\": {\"enabled\": true, \"lattice_type\": \"scroll\", \"mode\": \"ct\",\n"
              "    \"scroll_step_turns\": 1.0, \"scroll_tangent_step_um\": 60.0, \"scroll_z_step_um\": 50.0,\n"
              "    \"band_turns\": 0.0, \"smoothness\": 0.35, \"lattice_out\": \"sib_lat\"}");
    (void)extract_sheet(cfg_sib, out_sib);
    check(fs::exists(lat_sib / "phase_lattice.json") && fs::exists(out_sib / "SHEET-EXTRACT.json"),
          "control17 non-overlapping sibling prefix rejected");

    // E1: Stage-2 active raw-W range filtering matches unfiltered pre-calibrated field (0.0 max XYZ diff).
    {
        Array fld_pre = fld;
        apply_phase_calibration(fld_pre, Geometry{{0.0, 0.0, 0.0}, {sp, sp, sp}}, reloaded, sheet_step);
        save_array(sub / "field_precal.npy", fld_pre);
        const Path cfg_pre = sub / "cfg_precal.json";
        std::ofstream os(cfg_pre);
        os << "{\n"
           << "  \"schema\": \"sprezzatura-sheet-extract-v1\",\n"
           << "  \"frame\": \"local/ct\", \"calibration\": \"test\",\n"
           << "  \"field\": \"field_precal.npy\",\n"
           << "  \"grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
           << "  \"ct\": \"ct.npy\",\n"
           << "  \"ct_grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
           << "  \"sheet_step\": 1.016, \"pitch_um\": 10.0, \"level\": -7,\n"
           << "  \"turn\": {\"h\": -1, \"phase\": 0.68, \"umbilicus\": [[320, 320, -10], [320, 320, 130]]},\n"
           << "  \"flattening\": \"turn-slim\",\n"
           << "  \"sheet_lock\": {\"enabled\": true, \"pixel_lock\": true, \"pixel_max_shift_um\": 25.0},\n"
           << "  \"write_npy\": true,\n"
           << "  \"z_band_planes\": 8, \"z_overlap_planes\": 4\n}\n";
        os.close();
        const Path out_pre = sub / "out_precal";
        (void)extract_sheet(cfg_pre, out_pre);
        const Array xyz_pre = load_array(out_pre / "xyz.npy");
        check(xyz_pre.shape == xyz_h.shape && xyz_pre.data.size() == xyz_h.data.size(),
              "control17 precal vs range-filtered xyz shape mismatch");
        for (std::size_t i = 0; i < xyz_pre.data.size(); ++i) {
            if (std::isnan(xyz_pre.data[i])) check(std::isnan(xyz_h.data[i]), "control17 precal NaN mismatch");
            else check(xyz_pre.data[i] == xyz_h.data[i], "control17 precal vs range-filtered xyz diff != 0.0");
        }
    }

    // E2: ChunkMinMaxIndex::update_from_slab parallel parity (WF_SURFACE_THREADS=1 vs =8).
    {
        const Path zdir = sub / "cmm_dummy";
        fs::create_directories(zdir);
        {
            std::ofstream mz(zdir / "zarr.json");
            mz << "{\"zarr_format\":3,\"node_type\":\"array\",\"shape\":[16,32,32]}";
        }
        Array vol{{16, 32, 32}, std::vector<double>(16 * 32 * 32, 0.0), "<f8"};
        for (std::size_t z = 0; z < 16; ++z) {
            for (std::size_t y = 0; y < 32; ++y) {
                for (std::size_t x = 0; x < 32; ++x) {
                    const std::size_t i = (z * 32 + y) * 32 + x;
                    double val = static_cast<double>(static_cast<int>((z * 7 + y * 3 + x) % 29) - 14);
                    if (z == 3 && y == 10 && x == 5) val = std::numeric_limits<double>::quiet_NaN();
                    if (z == 12 && y == 25 && x == 19) val = std::numeric_limits<double>::infinity();
                    vol.data[i] = val;
                }
            }
        }
        auto run_idx = [&](const char* nt) {
            TestEnvGuard eg("WF_SURFACE_THREADS", nt);
            auto idx = ChunkMinMaxIndex::create_for_zarr(zdir, {16, 32, 32}, {8, 8, 8});
            check(idx.has_value(), "control17 ChunkMinMaxIndex::create_for_zarr returned nullopt");
            idx->update_from_slab(0, 16, vol);
            return *idx;
        };
        const auto i1 = run_idx("1");
        const auto i8 = run_idx("8");
        check(i1.is_complete() && i8.is_complete() && i1.entries.size() == i8.entries.size(),
              "control17 ChunkMinMaxIndex incomplete or size mismatch");
        for (std::size_t k = 0; k < i1.entries.size(); ++k) {
            check(i1.entries[k].min_val == i8.entries[k].min_val &&
                      i1.entries[k].max_val == i8.entries[k].max_val &&
                      i1.entries[k].flags == i8.entries[k].flags,
                  "control17 ChunkMinMaxIndex parallel parity mismatch at " + std::to_string(k));
        }
    }

    // F: CPU jagged-border tall holed scroll strip (turn_-0082 torture test).
    {
        constexpr int ny_j = 85;
        constexpr int nx_j = 29;
        constexpr double r_base = 9000.0;
        constexpr double h_um = 60000.0;
        constexpr double w_um = 18000.0;
        constexpr double dth_total = w_um / r_base;
        Mesh jm;
        std::vector<Vec> jn;
        std::vector<int> vid(static_cast<std::size_t>(ny_j * nx_j), -1);
        for (int y = 0; y < ny_j; ++y) {
            const double v = static_cast<double>(y) / static_cast<double>(ny_j - 1);
            const double z = v * h_um;
            const int tooth = (y % 2 == 0) ? 0 : 4;
            const int x_lo = tooth;
            const int x_hi = nx_j - 1 - tooth;
            for (int x = 0; x < nx_j; ++x) {
                if (x < x_lo || x > x_hi) continue;
                if (y >= 37 && y <= 46 && x >= 11 && x <= 17) continue;
                const double u = static_cast<double>(x) / static_cast<double>(nx_j - 1);
                const double th = (u - 0.5) * dth_total;
                const double r = r_base + 120.0 * std::sin(kTau * v);
                vid[static_cast<std::size_t>(y * nx_j + x)] = static_cast<int>(jm.vertices.size());
                jm.vertices.push_back({r * std::cos(th), r * std::sin(th), z});
                jn.push_back({std::cos(th), std::sin(th), 0.0});
            }
        }
        for (int y = 0; y + 1 < ny_j; ++y) {
            for (int x = 0; x + 1 < nx_j; ++x) {
                const int a = vid[static_cast<std::size_t>(y * nx_j + x)];
                const int b = vid[static_cast<std::size_t>(y * nx_j + x + 1)];
                const int c = vid[static_cast<std::size_t>((y + 1) * nx_j + x + 1)];
                const int d = vid[static_cast<std::size_t>((y + 1) * nx_j + x)];
                if (a >= 0 && b >= 0 && c >= 0) {
                    jm.faces.push_back({static_cast<std::size_t>(a), static_cast<std::size_t>(b), static_cast<std::size_t>(c)});
                }
                if (a >= 0 && c >= 0 && d >= 0) {
                    jm.faces.push_back({static_cast<std::size_t>(a), static_cast<std::size_t>(c), static_cast<std::size_t>(d)});
                }
            }
        }
        std::vector<int> remap(jm.vertices.size(), -1);
        std::vector<Vec> cv, cn;
        for (auto& f : jm.faces) {
            for (std::size_t& vi : f) {
                if (remap[vi] < 0) {
                    remap[vi] = static_cast<int>(cv.size());
                    cv.push_back(jm.vertices[vi]);
                    cn.push_back(jn[vi]);
                }
                vi = static_cast<std::size_t>(remap[vi]);
            }
        }
        jm.vertices = std::move(cv);
        jn = std::move(cn);
        FibreAlignOptions jfa;
        jfa.iterations = 150;
        jfa.rtol = 1e-5;
        jfa.align_weight = 0.0;
        jfa.umbilicus = {{0.0, 0.0, -1000.0}, {0.0, 0.0, 61000.0}};
        const auto jrep = flatten_fibre_aligned(jm, jn, jfa);
        double jm_area_3d = 0.0;
        for (const auto& f : jm.faces) {
            const auto e1 = Vec{jm.vertices[f[1]][0] - jm.vertices[f[0]][0],
                                jm.vertices[f[1]][1] - jm.vertices[f[0]][1],
                                jm.vertices[f[1]][2] - jm.vertices[f[0]][2]};
            const auto e2 = Vec{jm.vertices[f[2]][0] - jm.vertices[f[0]][0],
                                jm.vertices[f[2]][1] - jm.vertices[f[0]][1],
                                jm.vertices[f[2]][2] - jm.vertices[f[0]][2]};
            const Vec cx = {e1[1] * e2[2] - e1[2] * e2[1],
                            e1[2] * e2[0] - e1[0] * e2[2],
                            e1[0] * e2[1] - e1[1] * e2[0]};
            jm_area_3d += 0.5 * std::sqrt(cx[0] * cx[0] + cx[1] * cx[1] + cx[2] * cx[2]);
        }
        double ju_lo = 1e30, ju_hi = -1e30, jv_lo = 1e30, jv_hi = -1e30;
        for (const auto& p : jm.uv) {
            ju_lo = std::min(ju_lo, p[0]);
            ju_hi = std::max(ju_hi, p[0]);
            jv_lo = std::min(jv_lo, p[1]);
            jv_hi = std::max(jv_hi, p[1]);
        }
        const double j_bbox_area = (ju_hi - ju_lo) * (jv_hi - jv_lo);
        check(jrep.components == 1 && jrep.flipped_faces == 0 &&
                  jrep.stretch_median < 0.15 && jrep.aspect_error_p95 < 0.20 &&
                  j_bbox_area > 0.5 * jm_area_3d && j_bbox_area < 4.0 * jm_area_3d,
              "control17 jagged tall holed scroll failed: comps=" + std::to_string(jrep.components) +
                  " flips=" + std::to_string(jrep.flipped_faces) +
                  " med=" + std::to_string(jrep.stretch_median) +
                  " aspect95=" + std::to_string(jrep.aspect_error_p95) +
                  " bbox_ratio=" + std::to_string(j_bbox_area / std::max(1.0, jm_area_3d)));

        // Regression for bulk-only bounded (s_u, s_v) pre-scaling: reuse control10a(overhang)'s
        // Tier-2 hole-capped Tutte mesh (!used_poisson_seed) plus a true ~1e-4-aspect sliver
        // boundary triangle flush along the bottom edge of face 0 (zero orphan vertices), and
        // confirm the sheet does NOT inflate globally.
        {
            const std::size_t nx = 36, ny = 36;
            const double sp = 10.0;
            Mesh sm;
            sm.vertices.reserve(nx * ny + 1);
            for (std::size_t iy = 0; iy < ny; ++iy) {
                for (std::size_t ix = 0; ix < nx; ++ix) {
                    const double x0 = static_cast<double>(ix) * sp;
                    const double y0 = static_cast<double>(iy) * sp;
                    const double dx = x0 - 175.0;
                    const double dy = y0 - 175.0;
                    const double env = std::exp(-(dx * dx + dy * dy) / (2.0 * 18.0 * 18.0));
                    const double x = x0 + (iy == 18 ? 45.0 : 0.0) * std::sin(dx / 8.0) * env;
                    const double z = (iy == 18 ? 55.0 : 4.0) * env;
                    sm.vertices.push_back({x, z, y0});
                }
            }
            auto is_hole_cell = [](std::size_t ix, std::size_t iy) {
                if (ix >= 6 && ix <= 9 && iy >= 6 && iy <= 9) return true;
                if (ix >= 24 && ix <= 27 && iy >= 8 && iy <= 11) return true;
                if (ix >= 10 && ix <= 13 && iy >= 24 && iy <= 27) return true;
                return false;
            };
            for (std::size_t iy = 0; iy + 1 < ny; ++iy) {
                for (std::size_t ix = 0; ix + 1 < nx; ++ix) {
                    if (is_hole_cell(ix, iy)) continue;
                    const std::size_t a = iy * nx + ix;
                    const std::size_t b = iy * nx + ix + 1;
                    const std::size_t c = (iy + 1) * nx + ix + 1;
                    const std::size_t d = (iy + 1) * nx + ix;
                    sm.faces.push_back({a, b, c});
                    sm.faces.push_back({a, c, d});
                }
            }
            // Attach a flush ~1e-4-aspect sliver triangle along bottom edge {va, vb} of face 0.
            const std::size_t va = sm.faces[0][0];
            const std::size_t vb = sm.faces[0][1];
            const Vec pa = sm.vertices[va];
            const Vec pb = sm.vertices[vb];
            const double edge_len = std::sqrt((pb[0] - pa[0]) * (pb[0] - pa[0]) +
                                              (pb[1] - pa[1]) * (pb[1] - pa[1]) +
                                              (pb[2] - pa[2]) * (pb[2] - pa[2]));
            const Vec vc = {0.5 * (pa[0] + pb[0]),
                            0.5 * (pa[1] + pb[1]),
                            0.5 * (pa[2] + pb[2]) - std::max(1e-3, 1e-4 * edge_len)};
            sm.faces.push_back({vb, va, sm.vertices.size()});
            sm.vertices.push_back(vc);
            std::vector<Vec> sn(sm.vertices.size(), {0.0, 0.0, 0.0});
            double sm_area_3d = 0.0;
            for (const auto& f : sm.faces) {
                const Vec e1 = {sm.vertices[f[1]][0] - sm.vertices[f[0]][0],
                                sm.vertices[f[1]][1] - sm.vertices[f[0]][1],
                                sm.vertices[f[1]][2] - sm.vertices[f[0]][2]};
                const Vec e2 = {sm.vertices[f[2]][0] - sm.vertices[f[0]][0],
                                sm.vertices[f[2]][1] - sm.vertices[f[0]][1],
                                sm.vertices[f[2]][2] - sm.vertices[f[0]][2]};
                const Vec cx = {e1[1] * e2[2] - e1[2] * e2[1],
                                e1[2] * e2[0] - e1[0] * e2[2],
                                e1[0] * e2[1] - e1[1] * e2[0]};
                sm_area_3d += 0.5 * std::sqrt(cx[0] * cx[0] + cx[1] * cx[1] + cx[2] * cx[2]);
                for (std::size_t vi : f) {
                    sn[vi][0] += cx[0];
                    sn[vi][1] += cx[1];
                    sn[vi][2] += cx[2];
                }
            }
            for (auto& n : sn) {
                const double ln = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
                if (ln > 1e-12) { n[0] /= ln; n[1] /= ln; n[2] /= ln; }
            }
            FibreAlignOptions sfa;
            sfa.iterations = 80;
            const auto srep = flatten_fibre_aligned(sm, sn, sfa);
            double su_lo = 1e30, su_hi = -1e30, sv_lo = 1e30, sv_hi = -1e30;
            for (const auto& p : sm.uv) {
                su_lo = std::min(su_lo, p[0]);
                su_hi = std::max(su_hi, p[0]);
                sv_lo = std::min(sv_lo, p[1]);
                sv_hi = std::max(sv_hi, p[1]);
            }
            const double s_bbox_area = (su_hi - su_lo) * (sv_hi - sv_lo);
            check(!srep.used_poisson_seed && srep.components == 1 && srep.flipped_faces == 0 &&
                      srep.stretch_median < 0.15 && srep.stretch_p95 < 0.35 &&
                      s_bbox_area > 0.5 * sm_area_3d && s_bbox_area < 4.0 * sm_area_3d,
                  "control17 sliver boundary triggered global UV blow-up: poisson=" +
                      std::to_string(srep.used_poisson_seed) +
                      " flips=" + std::to_string(srep.flipped_faces) +
                      " med=" + std::to_string(srep.stretch_median) +
                      " p95=" + std::to_string(srep.stretch_p95) +
                      " bbox_ratio=" + std::to_string(s_bbox_area / std::max(1.0, sm_area_3d)));
            std::cout << "control17 sliver Tier-2 PASS: poisson=" << srep.used_poisson_seed
                      << " med=" << srep.stretch_median << " p95=" << srep.stretch_p95
                      << " bbox_ratio=" << (s_bbox_area / std::max(1.0, sm_area_3d)) << "\n";
        }
        std::cout << "control17 PASS: lattice_out (happy/crash/reject), range parity, ChunkMinMaxIndex parallel parity, jagged tall scroll (med="
                  << jrep.stretch_median << ", aspect95=" << jrep.aspect_error_p95 << ", bbox_ratio="
                  << (j_bbox_area / std::max(1.0, jm_area_3d)) << ")\n";
    }
}

void test_pixel_lock_stride_and_parallel_partition(const Path& dir) {
    const Path d = dir / "c18_pixel_lock_stride";
    fs::create_directories(d);
    // Synthetic cylindrical scroll shell with a radial CT peak displaced by +10 um from W=0.
    constexpr std::size_t nz = 18, ny = 48, nx = 48;
    constexpr double sp = 10.0;
    constexpr double cx = 240.0, cy = 240.0, r0 = 120.0, pitch = 80.0;
    Array wf{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
    Array ct{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 20.0), "<f8"};
    for (std::size_t z = 0; z < nz; ++z) {
        for (std::size_t y = 0; y < ny; ++y) {
            for (std::size_t x = 0; x < nx; ++x) {
                const double px = static_cast<double>(x) * sp;
                const double py = static_cast<double>(y) * sp;
                const double dx = px - cx, dy = py - cy;
                const double r = std::hypot(dx, dy);
                double th = std::atan2(dy, dx);
                if (th < 0.0) th += 6.28318530717958647692;
                const double wv = (r - r0) / pitch + th / 6.28318530717958647692;
                const std::size_t idx = (z * ny + y) * nx + x;
                wf.data[idx] = wv;
                // Place CT layer peak +12 um outward from W_local == 0.
                const double dr = (r - r0) - 12.0;
                ct.data[idx] = 20.0 + 180.0 * std::exp(-0.5 * (dr / 14.0) * (dr / 14.0));
            }
        }
    }
    save_array(d / "wf.npy", wf);
    save_array(d / "ct.npy", ct);

    auto write_cfg = [&](const std::string& name, const std::string& lv_line,
                         const std::string& lock_extra, const std::string& z_extra = "") -> Path {
        const Path p = d / name;
        std::ofstream f(p);
        f << "{\n"
          << "  \"schema\": \"sprezzatura-sheet-extract-v1\",\n"
          << "  \"field\": \"wf.npy\",\n"
          << "  \"ct\": \"ct.npy\",\n"
          << "  \"grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
          << "  \"ct_grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
          << "  \"sheet_step\": 1.0,\n"
          << "  " << lv_line << ",\n"
          << "  \"turn\": {\"umbilicus\": [[" << cx << "," << cy << ",0],[" << cx << "," << cy << ",200]], \"h\": 1, \"phase\": 0},\n"
          << "  \"flattening\": \"turn-slim\", \"require_mask\": false,\n"
          << "  \"pitch_um\": 10.0, \"offsets_um\": [0.0]" << z_extra << ",\n"
          << "  \"sheet_lock\": {\"enabled\": true, \"max_shift_sheets\": 0.35, \"max_shift_um\": 35.0, "
          << "\"pixel_lock\": true, \"pixel_max_shift_um\": 35.0" << lock_extra << "}\n"
          << "}\n";
        return p;
    };

    // Full-res reference (stride=1)
    const Path out1 = d / "out_s1";
    const Json r1 = parse_json(extract_sheet(write_cfg("s1.json", "\"level\": 0", ", \"pixel_lock_stride\": 1"), out1));
    const Array xyz1 = load_array(out1 / "xyz.npy");
    const Array m1 = load_array(out1 / "mask.npy");
    const std::size_t cov1 = r1.at("covered_pixels").size_value();
    check(cov1 > 0 && r1.at("sheet_lock").at("ct_lock_active").boolean() &&
              r1.at("sheet_lock").at("ct_gain_mean").number() > 0.0,
          "c18 stride=1 reference lock failed");

    for (const int stride : {2, 4, 8}) {
        const std::string extra = ", \"pixel_lock_stride\": " + std::to_string(stride);
        const Path os_single = d / ("out_s" + std::to_string(stride));
        const Json rs = parse_json(extract_sheet(
            write_cfg("s" + std::to_string(stride) + ".json", "\"level\": 0", extra,
                      ", \"z_band_planes\": 8, \"z_overlap_planes\": 4"),
            os_single));
        const auto& sl = rs.at("sheet_lock");
        check(sl.at("ct_lock_active").boolean() && sl.at("ct_gain_mean").number() > 0.0,
              "c18 stride=" + std::to_string(stride) + " CT lock inactive");
        check(rs.at("covered_pixels").size_value() == cov1 &&
                  sl.at("pixels_refined").size_value() == cov1,
              "c18 stride=" + std::to_string(stride) + " pixels_refined mismatch");
        check(sl.at("max_abs_delta_sheets").number() <= 0.3501,
              "c18 stride=" + std::to_string(stride) + " exceeded max_shift_sheets");

        const Array xyzs = load_array(os_single / "xyz.npy");
        const Array ms = load_array(os_single / "mask.npy");
        check(xyzs.shape == xyz1.shape && ms.shape == m1.shape, "c18 shape mismatch");
        std::vector<double> diffs;
        for (std::size_t pid = 0; pid < m1.data.size(); ++pid) {
            if (!(m1.data[pid] > 0.0 && ms.data[pid] > 0.0)) continue;
            const double dx = xyzs.data[pid * 3 + 0] - xyz1.data[pid * 3 + 0];
            const double dy = xyzs.data[pid * 3 + 1] - xyz1.data[pid * 3 + 1];
            const double dz = xyzs.data[pid * 3 + 2] - xyz1.data[pid * 3 + 2];
            diffs.push_back(std::sqrt(dx * dx + dy * dy + dz * dz));
        }
        check(!diffs.empty(), "c18 empty diffs");
        std::nth_element(diffs.begin(), diffs.begin() + static_cast<std::ptrdiff_t>(diffs.size() / 2), diffs.end());
        const double med_diff = diffs[diffs.size() / 2];
        const double max_med = (stride == 8) ? 10.0 : 5.0;
        check(med_diff < max_med,
              "c18 stride=" + std::to_string(stride) + " median XYZ diff too large: " + std::to_string(med_diff));

        // Batch mode parity check
        const Path os_bat = d / ("out_b" + std::to_string(stride));
        const Json rb = parse_json(extract_sheet(
            write_cfg("b" + std::to_string(stride) + ".json", "\"levels\": [0]", extra,
                      ", \"batch_size\": 1, \"z_band_planes\": 8, \"z_overlap_planes\": 4"),
            os_bat));
        const auto& bsh = rb.at("sheets").array()[0];
        const Json bsub = read_json(os_bat / bsh.at("dir").str() / "SHEET-EXTRACT.json");
        check(bsh.at("status").str() == "COMPLETE" &&
                  bsh.at("covered_pixels").size_value() == cov1 &&
                  bsub.at("sheet_lock").at("pixels_refined").size_value() == cov1 &&
                  bsub.at("sheet_lock").at("ct_gain_mean").number() > 0.0,
              "c18 batch stride=" + std::to_string(stride) + " failed");
    }

    // Direct non-banded refine_grid_to_sheet path with pixel_lock_stride=4.
    {
        const Path os_nb4 = d / "out_nb4";
        const Json rnb4 = parse_json(extract_sheet(
            write_cfg("nb4.json", "\"level\": 0", ", \"pixel_lock_stride\": 4"), os_nb4));
        check(rnb4.at("covered_pixels").size_value() == cov1 &&
                  rnb4.at("sheet_lock").at("pixels_refined").size_value() == cov1 &&
                  rnb4.at("sheet_lock").at("ct_lock_active").boolean(),
              "c18 non-banded pixel_lock_stride=4 failed");
    }

    // Reject invalid strides (0, 9) and recto_edges + pixel_lock_stride > 1.
    for (const int bad : {0, 9}) {
        bool rejected = false;
        try {
            (void)extract_sheet(
                write_cfg("bad_" + std::to_string(bad) + ".json", "\"level\": 0",
                          ", \"pixel_lock_stride\": " + std::to_string(bad)),
                d / ("out_bad_" + std::to_string(bad)));
        } catch (const std::exception&) {
            rejected = true;
        }
        check(rejected, "c18 invalid pixel_lock_stride=" + std::to_string(bad) + " must be rejected");
    }
    {
        bool rejected = false;
        const Path p = d / "bad_recto.json";
        std::ofstream f(p);
        f << "{\n"
          << "  \"schema\": \"sprezzatura-sheet-extract-v1\",\n"
          << "  \"field\": \"wf.npy\", \"ct\": \"ct.npy\",\n"
          << "  \"grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
          << "  \"ct_grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
          << "  \"level\": 0, \"pitch_um\": 10.0, \"flattening\": \"turn-slim\",\n"
          << "  \"turn\": {\"umbilicus\": [[" << cx << "," << cy << ",0],[" << cx << "," << cy << ",200]], \"h\": 1, \"phase\": 0},\n"
          << "  \"sheet_lock\": {\"enabled\": true, \"pixel_lock\": false, \"surface_side\": \"recto\", \"recto_edges\": \"pair\", \"pixel_lock_stride\": 2}\n"
          << "}\n";
        try {
            (void)extract_sheet(p, d / "out_bad_recto");
        } catch (const std::exception&) {
            rejected = true;
        }
        check(rejected, "c18 recto_edges + pixel_lock_stride>1 must be rejected");
    }
    std::cout << "control18 pixel_lock_stride (1/2/4 single+batch, bounds, rejections) PASS\n";

    // control18b: Sparse Zarr v3 FieldBrickSampler exact parity vs dense NPY (full Z, z_range sub-crop, stride 1/4, batch, phase_cal).
    {
        const Path zdir = d / "wf.zarr";
        fs::create_directories(zdir);
        constexpr std::size_t cz_sz = 6, cy_sz = 16, cx_sz = 16;
        {
            std::ofstream mz(zdir / "zarr.json");
            mz << R"({"zarr_format":3,"node_type":"array","shape":[18,48,48],"data_type":"float64",)"
               << R"("chunk_grid":{"name":"regular","configuration":{"chunk_shape":[6,16,16]}},)"
               << R"("chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},)"
               << R"("codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"fill_value":0.0})";
        }
        for (std::size_t zc = 0; zc < nz / cz_sz; ++zc) {
            for (std::size_t yc = 0; yc < ny / cy_sz; ++yc) {
                for (std::size_t xc = 0; xc < nx / cx_sz; ++xc) {
                    const Path cp = zdir / "c" / std::to_string(zc) / std::to_string(yc) / std::to_string(xc);
                    fs::create_directories(cp.parent_path());
                    std::ofstream out(cp, std::ios::binary);
                    for (std::size_t dz = 0; dz < cz_sz; ++dz) {
                        for (std::size_t dy = 0; dy < cy_sz; ++dy) {
                            for (std::size_t dx = 0; dx < cx_sz; ++dx) {
                                const std::size_t idx =
                                    ((zc * cz_sz + dz) * ny + (yc * cy_sz + dy)) * nx + (xc * cx_sz + dx);
                                const double v = wf.data[idx];
                                out.write(reinterpret_cast<const char*>(&v), sizeof(double));
                            }
                        }
                    }
                }
            }
        }
        auto write_zcfg = [&](const std::string& name, const std::string& lv_line,
                              const std::string& lock_extra, const std::string& extra = "") -> Path {
            const Path p = d / name;
            std::ofstream f(p);
            f << "{\n"
              << "  \"schema\": \"sprezzatura-sheet-extract-v1\",\n"
              << "  \"field\": \"wf.zarr\",\n"
              << "  \"ct\": \"ct.npy\",\n"
              << "  \"grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
              << "  \"ct_grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
              << "  \"sheet_step\": 1.0,\n"
              << "  " << lv_line << ",\n"
              << "  \"turn\": {\"umbilicus\": [[" << cx << "," << cy << ",0],[" << cx << "," << cy << ",200]], \"h\": 1, \"phase\": 0},\n"
              << "  \"flattening\": \"turn-slim\", \"require_mask\": false,\n"
              << "  \"pitch_um\": 10.0, \"offsets_um\": [0.0]" << extra << ",\n"
              << "  \"sheet_lock\": {\"enabled\": true, \"max_shift_sheets\": 0.35, \"max_shift_um\": 35.0, "
              << "\"pixel_lock\": true, \"pixel_max_shift_um\": 35.0" << lock_extra << "}\n"
              << "}\n";
            return p;
        };

        // Full Z-range exact parity (stride=1 sparse Zarr vs dense NPY).
        const Path oz1 = d / "out_z1";
        const Json rz1 = parse_json(extract_sheet(write_zcfg("z1.json", "\"level\": 0", ", \"pixel_lock_stride\": 1"), oz1));
        check(rz1.at("covered_pixels").size_value() == cov1, "c18b sparse Zarr covered_pixels mismatch");
        check(std::abs(rz1.at("sheet_lock").at("ct_gain_mean").number() -
                       r1.at("sheet_lock").at("ct_gain_mean").number()) < 1e-9,
              "c18b sparse Zarr ct_gain_mean mismatch");
        {
            const Array xyzz = load_array(oz1 / "xyz.npy");
            const Array mz = load_array(oz1 / "mask.npy");
            double max_d = 0.0;
            for (std::size_t pid = 0; pid < m1.data.size(); ++pid) {
                if (!(m1.data[pid] > 0.0)) continue;
                check(mz.data[pid] > 0.0, "c18b mask mismatch");
                const double dx = xyzz.data[pid * 3 + 0] - xyz1.data[pid * 3 + 0];
                const double dy = xyzz.data[pid * 3 + 1] - xyz1.data[pid * 3 + 1];
                const double dz = xyzz.data[pid * 3 + 2] - xyz1.data[pid * 3 + 2];
                max_d = std::max(max_d, std::sqrt(dx * dx + dy * dy + dz * dz));
            }
            check(max_d < 1e-6, "c18b sparse Zarr vs dense NPY max |dXYZ|=" + std::to_string(max_d));
        }

        // Sub-range z_range=[2, 16] exact parity (sparse Zarr vs dense NPY) + stride=4 + batch.
        const Path od_zr = d / "out_d_zr";
        const Json rd_zr = parse_json(extract_sheet(
            write_cfg("d_zr.json", "\"level\": 0", ", \"pixel_lock_stride\": 1", ", \"z_range\": [2, 16], \"z_band_planes\": 8, \"z_overlap_planes\": 4"),
            od_zr));
        const Path oz_zr = d / "out_z_zr";
        const Json rz_zr = parse_json(extract_sheet(
            write_zcfg("z_zr.json", "\"level\": 0", ", \"pixel_lock_stride\": 1", ", \"z_range\": [2, 16], \"z_band_planes\": 8, \"z_overlap_planes\": 4"),
            oz_zr));
        check(rz_zr.at("covered_pixels").size_value() == rd_zr.at("covered_pixels").size_value(),
              "c18b z_range covered_pixels mismatch");
        {
            const Array xyzd = load_array(od_zr / "xyz.npy");
            const Array md = load_array(od_zr / "mask.npy");
            const Array xyzz = load_array(oz_zr / "xyz.npy");
            const Array mz = load_array(oz_zr / "mask.npy");
            double max_d = 0.0;
            for (std::size_t pid = 0; pid < md.data.size(); ++pid) {
                check((md.data[pid] > 0.0) == (mz.data[pid] > 0.0), "c18b z_range mask mismatch");
                if (!(md.data[pid] > 0.0)) continue;
                const double dx = xyzz.data[pid * 3 + 0] - xyzd.data[pid * 3 + 0];
                const double dy = xyzz.data[pid * 3 + 1] - xyzd.data[pid * 3 + 1];
                const double dz = xyzz.data[pid * 3 + 2] - xyzd.data[pid * 3 + 2];
                max_d = std::max(max_d, std::sqrt(dx * dx + dy * dy + dz * dz));
            }
            check(max_d < 1e-6, "c18b z_range sparse vs dense max |dXYZ|=" + std::to_string(max_d));
        }
        const Path oz_b4 = d / "out_z_b4";
        const Json rz_b4 = parse_json(extract_sheet(
            write_zcfg("z_b4.json", "\"levels\": [0]", ", \"pixel_lock_stride\": 4",
                       ", \"batch_size\": 1, \"z_range\": [2, 16], \"z_band_planes\": 8, \"z_overlap_planes\": 4, \"phase_calibration\": {\"enabled\": true, \"mode\": \"ct\", \"lattice_spacing_um\": 100.0}"),
            oz_b4));
        const auto& zbsh = rz_b4.at("sheets").array()[0];
        const Json zbsub = read_json(oz_b4 / zbsh.at("dir").str() / "SHEET-EXTRACT.json");
        check(zbsh.at("status").str() == "COMPLETE" &&
                  zbsub.at("sheet_lock").at("ct_lock_active").boolean() &&
                  zbsub.at("sheet_lock").at("pixels_refined").size_value() == zbsh.at("covered_pixels").size_value(),
              "c18b batch sparse Zarr + phase_cal + stride=4 failed");

        // Float32 Zarr v3 sparse + phase_calibration compact f32 brick packing parity vs dense float32 NPY (< 1e-3 um).
        const Path zdir32 = d / "wf32.zarr";
        fs::create_directories(zdir32);
        {
            std::ofstream mz(zdir32 / "zarr.json");
            mz << R"({"zarr_format":3,"node_type":"array","shape":[18,48,48],"data_type":"float32",)"
               << R"("chunk_grid":{"name":"regular","configuration":{"chunk_shape":[6,16,16]}},)"
               << R"("chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},)"
               << R"("codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"fill_value":0.0})";
        }
        Array wf32{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f4"};
        for (std::size_t i = 0; i < wf.data.size(); ++i) wf32.data[i] = static_cast<double>(static_cast<float>(wf.data[i]));
        save_array(d / "wf32.npy", wf32, "<f4");
        for (std::size_t zc = 0; zc < nz / cz_sz; ++zc) {
            for (std::size_t yc = 0; yc < ny / cy_sz; ++yc) {
                for (std::size_t xc = 0; xc < nx / cx_sz; ++xc) {
                    const Path cp = zdir32 / "c" / std::to_string(zc) / std::to_string(yc) / std::to_string(xc);
                    fs::create_directories(cp.parent_path());
                    std::ofstream out(cp, std::ios::binary);
                    for (std::size_t dz = 0; dz < cz_sz; ++dz) {
                        for (std::size_t dy = 0; dy < cy_sz; ++dy) {
                            for (std::size_t dx = 0; dx < cx_sz; ++dx) {
                                const std::size_t idx =
                                    ((zc * cz_sz + dz) * ny + (yc * cy_sz + dy)) * nx + (xc * cx_sz + dx);
                                const float v = static_cast<float>(wf32.data[idx]);
                                out.write(reinterpret_cast<const char*>(&v), sizeof(float));
                            }
                        }
                    }
                }
            }
        }
        auto write_f32_cfg = [&](const std::string& name, const std::string& field_name) -> Path {
            const Path p = d / name;
            std::ofstream f(p);
            f << "{\n"
              << "  \"schema\": \"sprezzatura-sheet-extract-v1\",\n"
              << "  \"field\": \"" << field_name << "\", \"ct\": \"ct.npy\",\n"
              << "  \"grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
              << "  \"ct_grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
              << "  \"sheet_step\": 1.0, \"level\": 0,\n"
              << "  \"turn\": {\"umbilicus\": [[" << cx << "," << cy << ",0],[" << cx << "," << cy << ",200]], \"h\": 1, \"phase\": 0},\n"
              << "  \"flattening\": \"turn-slim\", \"require_mask\": false,\n"
              << "  \"pitch_um\": 10.0, \"offsets_um\": [0.0],\n"
              << "  \"z_range\": [2, 16], \"z_band_planes\": 8, \"z_overlap_planes\": 4,\n"
              << "  \"phase_calibration\": {\"enabled\": true, \"mode\": \"ct\", \"lattice_spacing_um\": 100.0},\n"
              << "  \"sheet_lock\": {\"enabled\": true, \"max_shift_sheets\": 0.35, \"max_shift_um\": 35.0, "
              << "\"pixel_lock\": true, \"pixel_max_shift_um\": 35.0, \"pixel_lock_stride\": 1}\n"
              << "}\n";
            return p;
        };
        const Path od32 = d / "out_d32";
        const Path oz32 = d / "out_z32";
        const Json rd32 = parse_json(extract_sheet(write_f32_cfg("d32.json", "wf32.npy"), od32));
        const Json rz32 = parse_json(extract_sheet(write_f32_cfg("z32.json", "wf32.zarr"), oz32));
        check(rz32.at("covered_pixels").size_value() == rd32.at("covered_pixels").size_value(),
              "c18b f32 sparse+phase_cal covered_pixels mismatch");
        {
            const Array xyzd = load_array(od32 / "xyz.npy");
            const Array md = load_array(od32 / "mask.npy");
            const Array xyzz = load_array(oz32 / "xyz.npy");
            const Array mz = load_array(oz32 / "mask.npy");
            double max_d = 0.0;
            for (std::size_t pid = 0; pid < md.data.size(); ++pid) {
                check((md.data[pid] > 0.0) == (mz.data[pid] > 0.0), "c18b f32 mask mismatch");
                if (!(md.data[pid] > 0.0)) continue;
                const double dx = xyzz.data[pid * 3 + 0] - xyzd.data[pid * 3 + 0];
                const double dy = xyzz.data[pid * 3 + 1] - xyzd.data[pid * 3 + 1];
                const double dz = xyzz.data[pid * 3 + 2] - xyzd.data[pid * 3 + 2];
                max_d = std::max(max_d, std::sqrt(dx * dx + dy * dy + dz * dz));
            }
            check(max_d < 1e-3, "c18b f32 sparse+phase_cal vs dense max |dXYZ|=" + std::to_string(max_d));
        }

        // ZarrCache-backed field_cache with chunk_shape [6,16,16] (< 32, clamped in BrickSampler to [32,32,32]):
        // verifies field_cache->ensure_chunks / prefetch_chunks use chunk indices, NOT brick indices.
        {
            const std::string z_url =
                "https://huggingface.co/datasets/LimeGS/PHerc.1447-winding-field/resolve/main/c18b/wf.zarr";
            const std::string z_meta = [&]() {
                std::ifstream mf(zdir / "zarr.json");
                return std::string((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
            }();
            std::map<std::string, std::string> store;
            store["zarr.json"] = z_meta;
            for (std::size_t zc = 0; zc < nz / cz_sz; ++zc) {
                for (std::size_t yc = 0; yc < ny / cy_sz; ++yc) {
                    for (std::size_t xc = 0; xc < nx / cx_sz; ++xc) {
                        const std::string key =
                            "c/" + std::to_string(zc) + "/" + std::to_string(yc) + "/" + std::to_string(xc);
                        std::ifstream cf(zdir / key, std::ios::binary);
                        store[key] = std::string((std::istreambuf_iterator<char>(cf)),
                                                 std::istreambuf_iterator<char>());
                    }
                }
            }
            std::size_t field_chunk_dls = 0;
            const detail::StatusBatchTransport tr = [&](const std::vector<detail::FetchRequest>& reqs,
                                                        const detail::StatusBatchSink& sink) {
                for (const auto& r : reqs) {
                    const auto it = store.find(r.key);
                    if (it == store.end()) sink(r.key, detail::FetchResponse{404, {}});
                    else {
                        if (r.key != "zarr.json") ++field_chunk_dls;
                        sink(r.key, detail::FetchResponse{200, it->second});
                    }
                }
            };
            const Path p_rem = d / "z_remote.json";
            {
                std::ofstream f(p_rem);
                f << "{\n"
                  << "  \"schema\": \"sprezzatura-sheet-extract-v1\",\n"
                  << "  \"cache_dir\": \"z_rem_cache\", \"online\": true,\n"
                  << "  \"field\": {\"url\": \"" << z_url << "\", \"format\": \"v3\"},\n"
                  << "  \"ct\": \"ct.npy\",\n"
                  << "  \"grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
                  << "  \"ct_grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
                  << "  \"sheet_step\": 1.0, \"level\": 0, \"pitch_um\": 10.0,\n"
                  << "  \"turn\": {\"umbilicus\": [[" << cx << "," << cy << ",0],[" << cx << "," << cy << ",200]], \"h\": 1, \"phase\": 0},\n"
                  << "  \"flattening\": \"turn-slim\", \"require_mask\": false,\n"
                  << "  \"z_range\": [2, 16], \"z_band_planes\": 8, \"z_overlap_planes\": 4,\n"
                  << "  \"offsets_um\": [0.0],\n"
                  << "  \"sheet_lock\": {\"enabled\": true, \"max_shift_sheets\": 0.35, \"max_shift_um\": 35.0, "
                  << "\"pixel_lock\": true, \"pixel_max_shift_um\": 35.0, \"pixel_lock_stride\": 1}\n"
                  << "}\n";
            }
            const Path o_rem = d / "out_z_rem";
            const Json r_rem = parse_json(detail::extract_sheet_with_transport(p_rem, o_rem, tr));
            check(field_chunk_dls > 0 && r_rem.at("covered_pixels").size_value() == rd_zr.at("covered_pixels").size_value(),
                  "c18b remote ZarrCache chunk-vs-brick mismatch");
            const Array xyzd = load_array(od_zr / "xyz.npy");
            const Array md = load_array(od_zr / "mask.npy");
            const Array xyzr = load_array(o_rem / "xyz.npy");
            const Array mr = load_array(o_rem / "mask.npy");
            double max_d = 0.0;
            for (std::size_t pid = 0; pid < md.data.size(); ++pid) {
                check((md.data[pid] > 0.0) == (mr.data[pid] > 0.0), "c18b remote mask mismatch");
                if (!(md.data[pid] > 0.0)) continue;
                const double dx = xyzr.data[pid * 3 + 0] - xyzd.data[pid * 3 + 0];
                const double dy = xyzr.data[pid * 3 + 1] - xyzd.data[pid * 3 + 1];
                const double dz = xyzr.data[pid * 3 + 2] - xyzd.data[pid * 3 + 2];
                max_d = std::max(max_d, std::sqrt(dx * dx + dy * dy + dz * dz));
            }
            check(max_d < 1e-6, "c18b remote ZarrCache vs dense max |dXYZ|=" + std::to_string(max_d));
        }
        std::cout << "control18b sparse FieldBrickSampler (full Z, z_range, stride=1/4, batch+phase_cal, f32 compact, ZarrCache chunk!=brick) PASS\n";
    }

    // control18c: real float32 neighbor collapse separation (anisotropic spacing, min(origin, min_covered),
    // sign preservation, unique count, and zero collisions after separation).
    {
        Geometry ct_geo;
        ct_geo.origin = {100.0, 200.0, 300.0};
        ct_geo.spacing = {10.0, 8.64, 12.0};  // min_element = 8.64 (anisotropic test!)
        const double step = 8.64;
        // Include a covered pixel below ct_geo.origin[0] to exercise origin = min(ct_geo.origin, min_covered).
        Grid g;
        g.mask = {{2, 3}, std::vector<double>(6, 1.0), "|b1"};
        const double bx = 50.0, by = 5440.5 * step + 200.0, bz = 20640.0 * step + 300.0;
        g.xyz = {{2, 3, 3}, {
            bx, by, bz,                         // (0,0): below ct_geo.origin[0]!
            bx + 100.0, by, bz,                 // (0,1): colliding pair A
            bx + 100.0, by, bz,                 // (0,2): identical to (0,1)
            bx, by + 50.0, bz,                  // (1,0): colliding pair B (1/100 ULP apart!)
            bx, by + 50.0 + 0.0001, bz,         // (1,1): rounds equal to (1,0) in float32
            bx + 100.0, by + 50.0, bz,          // (1,2): clean neighbor
        }, "<f8"};
        std::size_t passes = 0;
        double max_nudge = 0.0;
        const std::size_t n_sep = sheet_detail::separate_float32_collapsed_neighbors(g, ct_geo, &passes, &max_nudge);
        check(n_sep == 2 && passes >= 1 && max_nudge > 0.0 && max_nudge < 1.0,
              "c18c unexpected separation count/nudge: n=" + std::to_string(n_sep) +
                  " passes=" + std::to_string(passes) + " max_nudge=" + std::to_string(max_nudge));
        // Verify encoding matches render.cpp (origin = min(ct_geo.origin, min_covered), step = min_element(spacing)).
        std::array<double, 3> orig = {
            std::min(ct_geo.origin[0], g.xyz.data[0]),
            ct_geo.origin[1],
            ct_geo.origin[2],
        };
        auto enc = [&](std::size_t pid) {
            return std::array<float, 3>{
                static_cast<float>((g.xyz.data[pid * 3 + 0] - orig[0]) / step),
                static_cast<float>((g.xyz.data[pid * 3 + 1] - orig[1]) / step),
                static_cast<float>((g.xyz.data[pid * 3 + 2] - orig[2]) / step),
            };
        };
        for (std::size_t r = 0; r < 2; ++r) {
            for (std::size_t c = 0; c < 3; ++c) {
                const std::size_t pid = r * 3 + c;
                const auto e = enc(pid);
                check(e[0] >= 0.0f && e[1] >= 0.0f && e[2] >= 0.0f, "c18c sign preservation violated");
                if (c > 0) check(e != enc(pid - 1), "c18c horizontal neighbor still collapsed");
                if (r > 0) check(e != enc(pid - 3), "c18c vertical neighbor still collapsed");
            }
        }
        // Second call must be a zero-op.
        check(sheet_detail::separate_float32_collapsed_neighbors(g, ct_geo) == 0,
              "c18c second pass was not a no-op");
        std::cout << "control18c float32 collapse separation (anisotropic, origin<ct, sign, no-op) PASS\n";
    }
}

void test_control19_flattening_p0_p1(const Path& dir) {
    auto build_arc_strip = [](std::size_t nu, std::size_t nv, double r_base, double z_span,
                              double theta_span, double bulge_amp,
                              Mesh& mesh, std::vector<Vec>& normals) {
        mesh.vertices.clear();
        mesh.faces.clear();
        normals.clear();
        mesh.vertices.reserve(nu * nv);
        normals.reserve(nu * nv);
        for (std::size_t j = 0; j < nv; ++j) {
            const double vf = static_cast<double>(j) / static_cast<double>(nv - 1);
            const double z = vf * z_span;
            for (std::size_t i = 0; i < nu; ++i) {
                const double uf = static_cast<double>(i) / static_cast<double>(nu - 1);
                const double th = uf * theta_span;
                const double r = r_base + bulge_amp * std::sin(kPi * vf) * std::sin(3.0 * kPi * uf);
                mesh.vertices.push_back({r * std::cos(th), r * std::sin(th), z});
                normals.push_back({std::cos(th), std::sin(th), 0.0});
            }
        }
        for (std::size_t j = 0; j + 1 < nv; ++j) {
            for (std::size_t i = 0; i + 1 < nu; ++i) {
                const std::size_t a = j * nu + i;
                const std::size_t b = a + 1;
                const std::size_t c = a + nu + 1;
                const std::size_t d = a + nu;
                mesh.faces.push_back({a, b, c});
                mesh.faces.push_back({a, c, d});
            }
        }
    };

    // 19a: High-aspect curved cylindrical arc with Anderson Acceleration AA(5) vs non-AA parity.
    {
        Mesh m_aa, m_no;
        std::vector<Vec> n_aa, n_no;
        build_arc_strip(120, 12, 1000.0, 200.0, 220.0 * kPi / 180.0, 12.0, m_aa, n_aa);
        m_no = m_aa;
        n_no = n_aa;
        FibreAlignOptions fa;
        fa.umbilicus = {{0.0, 0.0, 0.0}, {0.0, 0.0, 200.0}};
        fa.align_weight = 0.0;
        fa.iterations = 300;
        fa.rtol = 1e-5;
        fa.outer_scaffold = true;
        fa.check_uv_overlaps = true;
        fa.allow_bisect = false;
        fa.anderson = true;
        const auto r_aa = flatten_fibre_aligned(m_aa, n_aa, fa);
        fa.anderson = false;
        const auto r_no = flatten_fibre_aligned(m_no, n_no, fa);
        check(r_aa.components == 1 && r_aa.flipped_faces == 0, "c19a AA must be 1 comp, 0 flips");
        check(!r_aa.uv_overlap_detected && r_aa.uv_overlap_charts == 0, "c19a AA overlap detected");
        check(r_aa.bisected_charts == 0, "c19a must not bisect cylindrical arc");
        check(r_aa.stretch_p95 < 0.05, "c19a AA stretch_p95 too high: " + std::to_string(r_aa.stretch_p95));
        check(r_aa.seed_method == "poisson" || r_aa.seed_method == "cylindrical" || r_aa.seed_method == "tutte",
              "c19a unexpected seed_method: " + r_aa.seed_method);
        check(r_no.flipped_faces == 0 && !r_no.uv_overlap_detected, "c19a non-AA must be clean");
        check(r_aa.final_energy <= r_no.final_energy * 1.05 + 1e-6,
              "c19a AA final energy regressed vs non-AA");
        std::cout << "control19a arc+AA(5) PASS (seed=" << r_aa.seed_method
                  << " aa_acc=" << r_aa.anderson_accepted
                  << " st95=" << r_aa.stretch_p95 << ")\n";
    }

    // 19b: Concave 300-deg horseshoe strip with outer SCAF scaffold and overlap verification.
    {
        Mesh m;
        std::vector<Vec> n;
        build_arc_strip(90, 10, 600.0, 220.0, 300.0 * kPi / 180.0, 30.0, m, n);
        FibreAlignOptions fa;
        fa.umbilicus = {{0.0, 0.0, 0.0}, {0.0, 0.0, 220.0}};
        fa.align_weight = 0.0;
        fa.iterations = 300;
        fa.rtol = 1e-5;
        fa.outer_scaffold = true;
        fa.check_uv_overlaps = true;
        fa.allow_bisect = false;
        const auto rep = flatten_fibre_aligned(m, n, fa);
        check(rep.components == 1 && rep.flipped_faces == 0, "c19b must be 1 comp, 0 flips");
        check(!rep.uv_overlap_detected && rep.uv_overlap_charts == 0, "c19b overlap detected with outer SCAF");
        check(rep.bisected_charts == 0, "c19b unexpected bisection");
        check(rep.stretch_p95 < 0.15, "c19b stretch_p95 too high: " + std::to_string(rep.stretch_p95));
        std::cout << "control19b outer-SCAF+overlap PASS (seed=" << rep.seed_method
                  << " st95=" << rep.stretch_p95 << ")\n";
    }

    // 19c: Pre-SLIM max_edge_ratio bridge excision (guarded <= 5% of faces).
    {
        Mesh m;
        std::vector<Vec> n;
        const std::size_t nu = 12, nv = 6;
        for (std::size_t j = 0; j < nv; ++j) {
            for (std::size_t i = 0; i < nu; ++i) {
                const double x = static_cast<double>(i) * 10.0 + (i >= nu / 2 ? 200.0 : 0.0);
                m.vertices.push_back({x, static_cast<double>(j) * 10.0, 0.0});
                n.push_back({0.0, 0.0, 1.0});
            }
        }
        for (std::size_t j = 0; j + 1 < nv; ++j) {
            for (std::size_t i = 0; i + 1 < nu; ++i) {
                if (i == nu / 2 - 1 && j != 0) continue;  // leave only 2 long bridge triangles (j=0)
                const std::size_t a = j * nu + i;
                m.faces.push_back({a, a + 1, a + nu + 1});
                m.faces.push_back({a, a + nu + 1, a + nu});
            }
        }
        Mesh m_off = m;
        std::vector<Vec> n_off = n;
        FibreAlignOptions fa;
        fa.align_weight = 0.0;
        fa.max_edge_ratio = 3.5;
        const auto r_cut = flatten_fibre_aligned(m, n, fa);
        check(r_cut.pruned_bridge_faces == 2,
              "c19c expected 2 pruned bridge faces, got " + std::to_string(r_cut.pruned_bridge_faces));
        check(r_cut.components == 2 && r_cut.flipped_faces == 0 && !r_cut.uv_overlap_detected,
              "c19c pruned mesh must split cleanly into 2 components with 0 flips/overlaps");

        fa.max_edge_ratio = 0.0;
        const auto r_off = flatten_fibre_aligned(m_off, n_off, fa);
        check(r_off.pruned_bridge_faces == 0 && r_off.components == 1,
              "c19c max_edge_ratio=0 must preserve bridge faces");

        fa.max_edge_ratio = 1.0;
        bool rejected = false;
        try {
            (void)flatten_fibre_aligned(m_off, n_off, fa);
        } catch (const std::exception&) {
            rejected = true;
        }
        check(rejected, "c19c max_edge_ratio=1.0 must throw");
        std::cout << "control19c max_edge_ratio bridge excision PASS\n";
    }

    // 19d: turn-slim CLI receipt fields + smooth regularized Newton snap with local phase blip.
    {
        const std::size_t nz = 20, ny = 48, nx = 64;
        const double sp = 10.0;
        const double cx = 32.0 * sp, cy = 24.0 * sp;
        const double rx = 18.0 * sp, ry = 12.0 * sp;
        const double sheet_pitch = 40.0;
        Array field{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f8"};
        Array ct{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 20.0), "<f8"};
        for (std::size_t z = 0; z < nz; ++z) {
            for (std::size_t y = 0; y < ny; ++y) {
                const double dy = static_cast<double>(y) * sp - cy;
                for (std::size_t x = 0; x < nx; ++x) {
                    const double dx = static_cast<double>(x) * sp - cx;
                    const double r = std::hypot(dx, dy);
                    const double th = std::atan2(dy, dx);
                    const double r_surf = (rx * ry) / std::hypot(ry * std::cos(th), rx * std::sin(th));
                    const double th_pos = (th < 0.0) ? (th + 2.0 * kPi) : th;
                    const std::size_t off = (z * ny + y) * nx + x;
                    double w = -10.0 + (r - r_surf) / sheet_pitch + th_pos / (2.0 * kPi);
                    // Inject isolated single-voxel phase perturbation near +Y side.
                    if (z == 10 && y == 36 && x == 32) w += 0.6;
                    field.data[off] = w;
                    const double dr = r - r_surf;
                    ct.data[off] = 20.0 + 180.0 * std::exp(-0.5 * (dr / 6.0) * (dr / 6.0));
                }
            }
        }
        const Path cdir = dir / "c19d_newton";
        fs::create_directories(cdir);
        save_array(cdir / "field.npy", field);
        save_array(cdir / "ct.npy", ct);
        const Path cfg = cdir / "cfg.json";
        std::ofstream os(cfg);
        os << "{\n"
           << "  \"schema\": \"sprezzatura-sheet-extract-v1\",\n"
           << "  \"field\": \"field.npy\",\n"
           << "  \"ct\": \"ct.npy\",\n"
           << "  \"grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
           << "  \"ct_grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
           << "  \"sheet_step\": 1.0,\n"
           << "  \"level\": -10,\n"
           << "  \"turn\": {\"umbilicus\": [[" << cx << ", " << cy << ", 0], [" << cx << ", " << cy
           << ", " << (static_cast<double>(nz - 1) * sp) << "]], \"h\": 1, \"phase\": 0.0},\n"
           << "  \"flattening\": \"turn-slim\",\n"
           << "  \"pitch_um\": 5.0,\n"
           << "  \"offsets_um\": [0.0],\n"
           << "  \"sheet_lock\": {\"enabled\": true, \"max_shift_sheets\": 0.25},\n"
           << "  \"fibre_align\": {\"outer_scaffold\": true, \"check_uv_overlaps\": true, \"anderson\": true, \"max_edge_ratio\": 3.5}\n"
           << "}\n";
        os.close();
        const std::string res_s = extract_sheet(cfg, cdir / "out");
        const Json rec = parse_json(res_s);
        check(rec.at("physical_acceptance").boolean() == false, "c19d physical_acceptance must be false");
        const auto& fa = rec.at("fibre_align");
        check(fa.has("seed_method") && fa.has("pruned_bridge_faces") && fa.has("bisected_charts") &&
                  fa.has("anderson_accepted") && fa.has("uv_overlap_detected") && fa.has("uv_overlap_charts"),
              "c19d missing P0+P1 receipt fields");
        check(fa.at("components").size_value() == 1 && fa.at("flipped_faces").size_value() == 0,
              "c19d must produce 1 component with 0 flips");
        check(!fa.at("uv_overlap_detected").boolean(), "c19d unexpected UV overlap");
        std::cout << "control19d turn-slim receipt + smooth Newton snap PASS\n";
    }

    // 19e: conformal-underflow appendix pocket detachment (0 faces lost) + sub-micron sliver floor.
    {
        // Build a developable (K == 0) cylindrical sheet with a localized S-fold overhang
        // along x (so Tier-1.5 Cylindrical rejects cleanly on >2% reversed atan2 faces), plus
        // a closed blind narrow-neck 3D balloon sleeve attached to an inner 2x2 hole rim
        // (violating the Euclidean isoperimetric inequality by >10x so Tutte compresses its
        // tip below min_minor_sv < 2e-3), and a 0.02 um clipping-sliver triangle on +X.
        const int ny = 64, nx = 64;
        const double z_max = 15750.0;
        const double r0 = 9000.0;
        const double ds = 250.0;
        std::vector<double> px(static_cast<std::size_t>(nx), 0.0);
        std::vector<double> py(static_cast<std::size_t>(nx), -r0);
        std::vector<double> phi(static_cast<std::size_t>(nx), 0.0);
        for (int x = 0; x < nx; ++x) {
            const double u = static_cast<double>(x) / static_cast<double>(nx - 1);
            if (u > 0.10 && u < 0.34) {
                const double s = std::sin(kPi * (u - 0.10) / 0.24);
                phi[static_cast<std::size_t>(x)] = 0.85 * kPi * s * s;
            }
            if (x > 0) {
                const double pm = 0.5 * (phi[static_cast<std::size_t>(x - 1)] + phi[static_cast<std::size_t>(x)]);
                px[static_cast<std::size_t>(x)] = px[static_cast<std::size_t>(x - 1)] + ds * std::cos(pm);
                py[static_cast<std::size_t>(x)] = py[static_cast<std::size_t>(x - 1)] + ds * std::sin(pm);
            }
        }
        Mesh m;
        std::vector<Vec> nrm;
        std::vector<int> vid(static_cast<std::size_t>(ny * nx), -1);
        for (int y = 0; y < ny; ++y) {
            const double v = static_cast<double>(y) / static_cast<double>(ny - 1);
            const double z = v * z_max;
            for (int x = 0; x < nx; ++x) {
                if (x == 32 && y == 32) continue;
                const auto ux = static_cast<std::size_t>(x);
                const double nx_v = std::sin(phi[ux]);
                const double ny_v = -std::cos(phi[ux]);
                vid[static_cast<std::size_t>(y * nx + x)] = static_cast<int>(m.vertices.size());
                m.vertices.push_back({px[ux], py[ux], z});
                nrm.push_back({nx_v, ny_v, 0.0});
            }
        }
        // Leave a 2x2 cell square hole at (x=31..32, y=31..32) to attach the narrow-neck sleeve.
        for (int y = 0; y + 1 < ny; ++y) {
            for (int x = 0; x + 1 < nx; ++x) {
                if ((x == 31 || x == 32) && (y == 31 || y == 32)) continue;
                const auto a = static_cast<std::size_t>(vid[static_cast<std::size_t>(y * nx + x)]);
                const auto b = static_cast<std::size_t>(vid[static_cast<std::size_t>(y * nx + x + 1)]);
                const auto c = static_cast<std::size_t>(vid[static_cast<std::size_t>((y + 1) * nx + x + 1)]);
                const auto d = static_cast<std::size_t>(vid[static_cast<std::size_t>((y + 1) * nx + x)]);
                m.faces.push_back({a, b, c});
                m.faces.push_back({a, c, d});
            }
        }
        // Attach an 8-edge neck rising radially outward (+r) into a wide 3000x3000 um sleeve
        // box capped to a blind tip so total sleeve area >> neck_perimeter^2 / (4*pi).
        const std::array<std::size_t, 8> base_ring{
            static_cast<std::size_t>(vid[31 * nx + 31]),
            static_cast<std::size_t>(vid[31 * nx + 32]),
            static_cast<std::size_t>(vid[31 * nx + 33]),
            static_cast<std::size_t>(vid[32 * nx + 33]),
            static_cast<std::size_t>(vid[33 * nx + 33]),
            static_cast<std::size_t>(vid[33 * nx + 32]),
            static_cast<std::size_t>(vid[33 * nx + 31]),
            static_cast<std::size_t>(vid[32 * nx + 31]),
        };
        auto vadd = [](const Vec& p, const Vec& q) { return Vec{p[0] + q[0], p[1] + q[1], p[2] + q[2]}; };
        auto vsub = [](const Vec& p, const Vec& q) { return Vec{p[0] - q[0], p[1] - q[1], p[2] - q[2]}; };
        auto vscale = [](const Vec& p, double s) { return Vec{p[0] * s, p[1] * s, p[2] * s}; };
        auto vcross = [](const Vec& p, const Vec& q) {
            return Vec{p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]};
        };
        auto vnorm = [](const Vec& p, const Vec& fb) {
            const double l = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
            return l > 1e-18 ? Vec{p[0] / l, p[1] / l, p[2] / l} : fb;
        };
        auto add_ring = [&](double rad_off, double half_span, bool invert_nrm) -> std::vector<std::size_t> {
            // 8 points around the perimeter of [-half_span, +half_span]^2.
            Vec center{0.0, 0.0, 0.0};
            for (std::size_t vi : base_ring) center = vadd(center, m.vertices[vi]);
            center = vscale(center, 1.0 / 8.0);
            Vec rhat = vnorm({center[0], center[1], 0.0}, {1.0, 0.0, 0.0});
            Vec that{-rhat[1], rhat[0], 0.0};
            Vec zhat{0.0, 0.0, 1.0};
            const Vec rn = invert_nrm ? vscale(rhat, -1.0) : rhat;
            const std::array<std::pair<double, double>, 8> offs{{
                {-half_span, -half_span}, {0.0, -half_span}, { half_span, -half_span}, { half_span, 0.0},
                { half_span,  half_span}, {0.0,  half_span}, {-half_span,  half_span}, {-half_span, 0.0},
            }};
            std::vector<std::size_t> ring;
            ring.reserve(8);
            for (int k = 0; k < 8; ++k) {
                const auto [dt, dz] = offs[static_cast<std::size_t>(k)];
                ring.push_back(m.vertices.size());
                m.vertices.push_back(vadd(center, vadd(vscale(rhat, rad_off), vadd(vscale(that, dt), vscale(zhat, dz)))));
                nrm.push_back(rn);
            }
            return ring;
        };
        // Build 17 stacked 8-vertex rings widening immediately at ring 0 (so even ring 0
        // has Tutte minor_sv < 5e-2 and all 280 sleeve faces detach cleanly at base_ring),
        // capped at a blind tip.
        std::vector<std::size_t> prev(base_ring.begin(), base_ring.end());
        std::vector<std::pair<double, double>> prof;
        prof.reserve(17);
        for (int i = 0; i < 16; ++i) prof.push_back({200.0 + 250.0 * static_cast<double>(i), 6500.0});
        prof.push_back({4250.0, 30.0});
        for (std::size_t ri = 0; ri < prof.size(); ++ri) {
            const auto& [roff, hspan] = prof[ri];
            auto cur = add_ring(roff, hspan, ri >= 2);
            for (int k = 0; k < 8; ++k) {
                const int kn = (k + 1) % 8;
                m.faces.push_back({prev[static_cast<std::size_t>(k)],
                                   prev[static_cast<std::size_t>(kn)],
                                   cur[static_cast<std::size_t>(kn)]});
                m.faces.push_back({prev[static_cast<std::size_t>(k)],
                                   cur[static_cast<std::size_t>(kn)],
                                   cur[static_cast<std::size_t>(k)]});
            }
            prev = std::move(cur);
        }
        // Close the distal tip into a blind balloon pocket (280 faces total, 16 <= 280 <= nf/16).
        {
            Vec center{0.0, 0.0, 0.0};
            for (std::size_t vi : base_ring) center = vadd(center, m.vertices[vi]);
            center = vscale(center, 1.0 / 8.0);
            const Vec rhat = vnorm({center[0], center[1], 0.0}, {1.0, 0.0, 0.0});
            const std::size_t v_tip = m.vertices.size();
            m.vertices.push_back(vadd(center, vscale(rhat, 4300.0)));
            nrm.push_back(vscale(rhat, -1.0));
            for (int k = 0; k < 8; ++k) {
                const int kn = (k + 1) % 8;
                m.faces.push_back({prev[static_cast<std::size_t>(k)],
                                   prev[static_cast<std::size_t>(kn)],
                                   v_tip});
            }
        }
        // Add a sub-micron (0.02 um) clipping-sliver triangle on the +X border.
        const std::size_t ba = static_cast<std::size_t>(vid[5 * nx + (nx - 1)]);
        const std::size_t bb = static_cast<std::size_t>(vid[6 * nx + (nx - 1)]);
        const Vec mid = vscale(vadd(m.vertices[ba], m.vertices[bb]), 0.5);
        const Vec tang = vnorm(vsub(m.vertices[bb], m.vertices[ba]), {0.0, 0.0, 1.0});
        const Vec out_dir = vnorm(vcross(tang, nrm[ba]), {1.0, 0.0, 0.0});
        const std::size_t v_sliver = m.vertices.size();
        m.vertices.push_back(vadd(mid, vscale(out_dir, 0.02)));
        nrm.push_back(nrm[ba]);
        m.faces.push_back({ba, v_sliver, bb});

        const std::size_t orig_faces = m.faces.size();
        FibreAlignOptions fa;
        fa.align_weight = 0.0;
        fa.iterations = 300;
        fa.rtol = 1e-5;
        fa.outer_scaffold = true;
        fa.check_uv_overlaps = true;
        fa.max_edge_ratio = 0.0;  // keep all faces; test pocket detachment directly
        fa.umbilicus = {{0.0, 0.0, -1000.0}, {0.0, 0.0, z_max + 1000.0}};
        const auto rep = flatten_fibre_aligned(m, nrm, fa);
        check(m.faces.size() == orig_faces,
              "c19e must preserve all faces (0 deleted): got " + std::to_string(m.faces.size()) +
                  " vs " + std::to_string(orig_faces));
        check(rep.flipped_faces == 0, "c19e flipped_faces != 0: " + std::to_string(rep.flipped_faces));
        check(rep.bisected_charts == 0, "c19e unexpected bisection: " + std::to_string(rep.bisected_charts));
        check(!rep.uv_overlap_detected, "c19e unexpected UV overlap");
        check(rep.components >= 2,
              "c19e expected appendix pocket detached into >= 2 components, got " + std::to_string(rep.components));
        check(rep.stretch_median < 0.15,
              "c19e stretch_median too high: " + std::to_string(rep.stretch_median));
        check(rep.stretch_p95 < 0.35,
              "c19e stretch_p95 too high: " + std::to_string(rep.stretch_p95));
        std::cout << "control19e appendix pocket detachment + sliver floor PASS (comps="
                  << rep.components << " med=" << rep.stretch_median
                  << " p95=" << rep.stretch_p95 << ")\n";
    }

    // 19f: Normal-clamped grid_smooth (multi-strip accordion fold guard, sign invariance, validation).
    {
        const std::size_t h = 540, w = 24;
        const double pitch = 17.28;
        auto make_accordion = [&]() -> Grid {
            Grid g;
            g.mask = {{h, w}, std::vector<double>(h * w, 1.0), "|b1"};
            g.xyz = {{h, w, 3}, std::vector<double>(h * w * 3, 0.0), "<f8"};
            g.normals = {{h, w, 3}, std::vector<double>(h * w * 3, 0.0), "<f8"};
            for (std::size_t r = 0; r < h; ++r) {
                const double y = static_cast<double>(r) * pitch;
                const double phase = 2.0 * kPi * static_cast<double>(r) / 12.0;
                const double z = 120.0 * std::sin(phase);
                const double dz_dy = (120.0 * 2.0 * kPi / (12.0 * pitch)) * std::cos(phase);
                const double nlen = std::hypot(dz_dy, 1.0);
                for (std::size_t c = 0; c < w; ++c) {
                    const std::size_t pid = r * w + c;
                    const double jit = ((r + c) & 1u) ? 1.5 : -1.5;
                    g.xyz.data[pid * 3 + 0] = static_cast<double>(c) * pitch + jit;
                    g.xyz.data[pid * 3 + 1] = y;
                    g.xyz.data[pid * 3 + 2] = z;
                    g.normals.data[pid * 3 + 0] = 0.0;
                    g.normals.data[pid * 3 + 1] = -dz_dy / nlen;
                    g.normals.data[pid * 3 + 2] = 1.0 / nlen;
                }
            }
            return g;
        };
        const Grid orig = make_accordion();
        Grid g_uncapped = make_accordion();
        GridSmoothOptions opt_u;
        opt_u.sigma_px = 6.0;
        opt_u.orient_normals = true;
        const GridSmoothReport rep_u = smooth_grid_and_orient_normals(g_uncapped, opt_u, nullptr);
        double max_dn_u = 0.0;
        for (std::size_t pid = 0; pid < h * w; ++pid) {
            const double dx = g_uncapped.xyz.data[pid * 3 + 0] - orig.xyz.data[pid * 3 + 0];
            const double dy = g_uncapped.xyz.data[pid * 3 + 1] - orig.xyz.data[pid * 3 + 1];
            const double dz = g_uncapped.xyz.data[pid * 3 + 2] - orig.xyz.data[pid * 3 + 2];
            const double dn = dx * orig.normals.data[pid * 3 + 0] +
                              dy * orig.normals.data[pid * 3 + 1] +
                              dz * orig.normals.data[pid * 3 + 2];
            max_dn_u = std::max(max_dn_u, std::abs(dn));
        }
        check(max_dn_u > 40.0 && rep_u.max_normal_shift_um == 0.0 && rep_u.normal_clamped_pixels == 0,
              "c19f uncapped accordion should cut >40 um: got " + std::to_string(max_dn_u));

        Grid g_cap = make_accordion();
        GridSmoothOptions opt_c = opt_u;
        opt_c.max_normal_shift_um = 8.0;
        const GridSmoothReport rep_c = smooth_grid_and_orient_normals(g_cap, opt_c, nullptr);
        double max_dn_c = 0.0;
        double max_dx_diff = 0.0;
        for (std::size_t pid = 0; pid < h * w; ++pid) {
            const double dx = g_cap.xyz.data[pid * 3 + 0] - orig.xyz.data[pid * 3 + 0];
            const double dy = g_cap.xyz.data[pid * 3 + 1] - orig.xyz.data[pid * 3 + 1];
            const double dz = g_cap.xyz.data[pid * 3 + 2] - orig.xyz.data[pid * 3 + 2];
            const double dn = dx * orig.normals.data[pid * 3 + 0] +
                              dy * orig.normals.data[pid * 3 + 1] +
                              dz * orig.normals.data[pid * 3 + 2];
            max_dn_c = std::max(max_dn_c, std::abs(dn));
            max_dx_diff = std::max(
                max_dx_diff, std::abs(g_cap.xyz.data[pid * 3 + 0] - g_uncapped.xyz.data[pid * 3 + 0]));
        }
        check(max_dn_c <= 8.0 + 1e-6,
              "c19f clamped normal shift exceeded 8 um: " + std::to_string(max_dn_c));
        check(rep_c.normal_clamped_pixels > 0 && rep_c.max_normal_shift_um == 8.0,
              "c19f expected normal_clamped_pixels > 0");
        check(max_dx_diff < 1e-11,
              "c19f tangential X smoothing changed under normal clamp: " + std::to_string(max_dx_diff));

        // Sign invariance: flipped inward-wound normals (-n0) produce identical clamped positions.
        Grid g_flip = make_accordion();
        for (double& v : g_flip.normals.data) v = -v;
        const GridSmoothReport rep_f = smooth_grid_and_orient_normals(g_flip, opt_c, nullptr);
        double max_flip_diff = 0.0;
        for (std::size_t i = 0; i < g_flip.xyz.data.size(); ++i) {
            max_flip_diff = std::max(max_flip_diff, std::abs(g_flip.xyz.data[i] - g_cap.xyz.data[i]));
        }
        check(max_flip_diff < 1e-12 && rep_f.normal_clamped_pixels == rep_c.normal_clamped_pixels,
              "c19f flipped-normal sign invariance failed: diff=" + std::to_string(max_flip_diff));

        // Degenerate zero pre-smoothing normal stays finite without crashing.
        Grid g_zero_n = make_accordion();
        const std::size_t zpid = 20 * w + 10;
        g_zero_n.normals.data[zpid * 3 + 0] = 0.0;
        g_zero_n.normals.data[zpid * 3 + 1] = 0.0;
        g_zero_n.normals.data[zpid * 3 + 2] = 0.0;
        (void)smooth_grid_and_orient_normals(g_zero_n, opt_c, nullptr);
        for (double v : g_zero_n.xyz.data) check(std::isfinite(v), "c19f degenerate zero normal produced nonfinite xyz");

        // Zero sigma with orient_normals=true ignores max_normal_shift_um in report.
        Grid g_zs = make_accordion();
        GridSmoothOptions opt_zs;
        opt_zs.sigma_px = 0.0;
        opt_zs.orient_normals = true;
        opt_zs.max_normal_shift_um = 5.0;
        const GridSmoothReport rep_zs = smooth_grid_and_orient_normals(g_zs, opt_zs, nullptr);
        check(rep_zs.max_normal_shift_um == 0.0 && rep_zs.normal_clamped_pixels == 0,
              "c19f sigma_px=0 should clear max_normal_shift_um in report");

        // API validation: negative and NaN max_normal_shift_um throw on untouched grid.
        Grid g_val = make_accordion();
        auto expect_api_throw = [&](double bad_cap, const char* lbl) {
            GridSmoothOptions opt_bad = opt_c;
            opt_bad.max_normal_shift_um = bad_cap;
            bool threw = false;
            try {
                (void)smooth_grid_and_orient_normals(g_val, opt_bad, nullptr);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            check(threw, std::string("c19f invalid max_normal_shift_um must throw: ") + lbl);
        };
        expect_api_throw(-1.0, "negative");
        expect_api_throw(std::numeric_limits<double>::quiet_NaN(), "nan");
        std::cout << "control19f normal-clamped grid_smooth PASS (h=" << h << " uncapped=" << max_dn_u
                  << "um clamped=" << max_dn_c << "um n_clamped=" << rep_c.normal_clamped_pixels << ")\n";
    }

    // 19g: turn-slim coarse cmask + sparse Zarr v3 require_mask (different chunk shapes, z_range,
    // remote wave-bounded ZarrCache, multi-slab Stage 2, f32 Zarr mask, NPY fallback, receipt).
    {
        const Path zdir = dir / "c19g_coarse_mask";
        fs::create_directories(zdir);
        const std::size_t nz = 24, ny = 48, nx = 48;
        const double sp = 10.0;
        const double cx = 23.5 * sp, cy = 23.5 * sp;
        const double r0 = 140.0, pitch = 40.0;
        Array fld{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "<f4"};
        Array msk{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0), "|u1"};
        Array ct{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 20.0), "<f8"};
        for (std::size_t z = 0; z < nz; ++z) {
            const bool obs = (z >= 4 && z < 20);
            for (std::size_t y = 0; y < ny; ++y) {
                const double dy = static_cast<double>(y) * sp - cy;
                for (std::size_t x = 0; x < nx; ++x) {
                    const double dx = static_cast<double>(x) * sp - cx;
                    const double r = std::hypot(dx, dy);
                    double th = std::atan2(dy, dx);
                    if (th < 0.0) th += kTau;
                    double r_target = r0 + 8.0 * std::sin(6.0 * th);
                    if (!obs) {
                        // High-curvature end-cap dome closing inward toward r=0 outside observed Z slabs.
                        const double dz = (z < 4) ? static_cast<double>(4 - z) : static_cast<double>(z - 19);
                        const double frac = std::min(1.0, dz / 3.5);
                        r_target = r0 * std::sqrt(std::max(0.0, 1.0 - 0.92 * frac * frac));
                    }
                    const std::size_t off = (z * ny + y) * nx + x;
                    fld.data[off] = static_cast<double>(static_cast<float>(
                        (r - r_target) / pitch + th / kTau));
                    msk.data[off] = obs ? 1.0 : 0.0;
                    const double dr = r - r_target;
                    ct.data[off] = obs ? (20.0 + 180.0 * std::exp(-0.5 * (dr / 6.0) * (dr / 6.0))) : 0.0;
                }
            }
        }
        auto write_zarr3 = [&](const Path& root, const Array& arr, const std::string& dt,
                               std::size_t cz_sz, std::size_t cy_sz, std::size_t cx_sz,
                               const std::string& fill_s, bool is_u8) -> std::map<std::string, std::string> {
            std::map<std::string, std::string> store;
            fs::create_directories(root);
            std::ostringstream meta_os;
            meta_os << R"({"zarr_format":3,"node_type":"array","shape":[)" << nz << "," << ny << "," << nx
                    << R"(],"data_type":")" << dt
                    << R"(","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[)"
                    << cz_sz << "," << cy_sz << "," << cx_sz
                    << R"(]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},)"
                    << R"("codecs":[{"name":"bytes")"
                    << (is_u8 ? "" : R"(,"configuration":{"endian":"little"})")
                    << R"(}],"fill_value":)" << fill_s << "}";
            const std::string meta = meta_os.str();
            {
                std::ofstream mf(root / "zarr.json");
                mf << meta;
            }
            store["zarr.json"] = meta;
            for (std::size_t zc = 0; zc < (nz + cz_sz - 1) / cz_sz; ++zc) {
                for (std::size_t yc = 0; yc < (ny + cy_sz - 1) / cy_sz; ++yc) {
                    for (std::size_t xc = 0; xc < (nx + cx_sz - 1) / cx_sz; ++xc) {
                        const std::string key =
                            "c/" + std::to_string(zc) + "/" + std::to_string(yc) + "/" + std::to_string(xc);
                        const Path cp = root / key;
                        fs::create_directories(cp.parent_path());
                        std::string bytes;
                        bytes.reserve(cz_sz * cy_sz * cx_sz * (is_u8 ? 1u : sizeof(float)));
                        for (std::size_t dz = 0; dz < cz_sz; ++dz) {
                            const std::size_t iz = zc * cz_sz + dz;
                            for (std::size_t dy = 0; dy < cy_sz; ++dy) {
                                const std::size_t iy = yc * cy_sz + dy;
                                for (std::size_t dx = 0; dx < cx_sz; ++dx) {
                                    const std::size_t ix = xc * cx_sz + dx;
                                    const double val = (iz < nz && iy < ny && ix < nx)
                                                           ? arr.data[(iz * ny + iy) * nx + ix]
                                                           : 0.0;
                                    if (is_u8) {
                                        const auto u = static_cast<std::uint8_t>(val > 0.0 ? 1 : 0);
                                        bytes.push_back(static_cast<char>(u));
                                    } else {
                                        const float f = static_cast<float>(val);
                                        bytes.append(reinterpret_cast<const char*>(&f), sizeof(float));
                                    }
                                }
                            }
                        }
                        std::ofstream cf(cp, std::ios::binary);
                        cf.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
                        store[key] = std::move(bytes);
                    }
                }
            }
            return store;
        };
        // Deliberately DIFFERENT chunk shapes: field [6,16,16] vs mask [8,12,12].
        const auto fld_store = write_zarr3(zdir / "field.zarr", fld, "float32", 6, 16, 16, "0.0", false);
        const auto msk_store = write_zarr3(zdir / "mask.zarr", msk, "uint8", 8, 12, 12, "0", true);
        (void)write_zarr3(zdir / "mask_f32.zarr", msk, "float32", 8, 12, 12, "0.0", false);
        save_array(zdir / "mask.npy", msk);
        save_array(zdir / "ct.npy", ct);

        auto write_cfg = [&](const std::string& name, const std::string& level_s,
                             std::size_t stride, const std::string& extra,
                             const std::string& field_json = "\"field.zarr\"",
                             const std::string& mask_json = "\"mask.zarr\"") -> Path {
            const Path cp = zdir / name;
            std::ofstream os(cp);
            os << "{\n"
               << "  \"schema\": \"sprezzatura-sheet-extract-v1\",\n"
               << "  \"field\": " << field_json << ",\n"
               << "  \"mask\": " << mask_json << ",\n"
               << "  \"ct\": \"ct.npy\",\n"
               << "  \"grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
               << "  \"ct_grid\": {\"origin_xyz\": [0, 0, 0], \"spacing_xyz\": [10, 10, 10]},\n"
               << "  \"sheet_step\": 1.0,\n"
               << "  " << level_s << ",\n"
               << "  \"turn\": {\"umbilicus\": [[" << cx << "," << cy << ",-10],[" << cx << "," << cy
               << ",250]], \"h\": 1, \"phase\": 0.0},\n"
               << "  \"flattening\": \"turn-slim\",\n"
               << "  \"require_mask\": true,\n"
               << "  \"turn_metric\": {\"iterations\": 0, \"coarse_stride\": " << stride << "},\n"
               << "  \"pitch_um\": 10.0, \"offsets_um\": [0.0],\n"
               << "  \"sheet_lock\": {\"enabled\": true, \"max_shift_sheets\": 0.25, \"max_shift_um\": 25.0, "
               << "\"pixel_lock\": true, \"pixel_max_shift_um\": 25.0}\n"
               << extra << "}\n";
            return cp;
        };
        auto check_z_bounds = [&](const Path& out_sub, const std::string& lbl) {
            const Array xyz = load_array(out_sub / "xyz.npy");
            const Array m = load_array(out_sub / "mask.npy");
            for (std::size_t pid = 0; pid < m.data.size(); ++pid) {
                if (!(m.data[pid] > 0.0)) continue;
                const double zv = xyz.data[pid * 3 + 2];
                check(zv >= 39.5 && zv <= 190.5,
                      lbl + " unobserved end-cap pixel leaked through require_mask: z=" + std::to_string(zv));
            }
        };

        const Path o_s1 = zdir / "out_s1";
        const Path o_s2 = zdir / "out_s2";
        const Path o_s2_zs = zdir / "out_s2_zs";
        const Path o_b2 = zdir / "out_b2";
        const Json r_s1 = parse_json(extract_sheet(write_cfg("s1.json", "\"level\": 0", 1, ""), o_s1));
        const Json r_s2 = parse_json(extract_sheet(
            write_cfg("s2.json", "\"level\": 0", 2,
                      ",\n  \"grid_smooth_sigma_px\": 4.0,\n  \"grid_smooth_max_normal_um\": 1.5\n"),
            o_s2));
        const Json r_s2_zs = parse_json(extract_sheet(
            write_cfg("s2_zs.json", "\"level\": 0", 2,
                      ",\n  \"grid_smooth_sigma_px\": 0.0,\n  \"orient_grid_normals\": true,\n  \"grid_smooth_max_normal_um\": 3.0\n"),
            o_s2_zs));
        const Json r_b2 = parse_json(extract_sheet(write_cfg("b2.json", "\"levels\": [0]", 2, ""), o_b2));
        check(r_s2.at("fibre_align").at("stretch_p95").number() < 0.20,
              "c19g stride=2 unmasked dome should have been clipped before SLIM: p95=" +
                  std::to_string(r_s2.at("fibre_align").at("stretch_p95").number()));
        check(r_s2.at("fibre_align").at("flipped_faces").size_value() == 0,
              "c19g stride=2 flipped_faces != 0");
        check(r_s2.has("grid_smooth") &&
                  r_s2.at("grid_smooth").at("max_normal_shift_um").number() == 1.5 &&
                  r_s2.at("grid_smooth").at("normal_clamped_pixels").size_value() > 0,
              "c19g expected grid_smooth normal_clamped_pixels > 0");
        check(r_s2_zs.has("grid_smooth") &&
                  !r_s2_zs.at("grid_smooth").has("max_normal_shift_um") &&
                  !r_s2_zs.at("grid_smooth").has("normal_clamped_pixels"),
              "c19g sigma_px=0 should omit max_normal_shift_um and normal_clamped_pixels from receipt");
        const auto& b2s0 = r_b2.at("sheets").array()[0];
        check(b2s0.at("stretch_p95").number() < 0.20 &&
                  b2s0.at("flipped_faces").size_value() == 0,
              "c19g batch stride=2 fibre_align check failed");
        const std::size_t c1 = r_s1.at("covered_pixels").size_value();
        const std::size_t c2 = r_s2.at("covered_pixels").size_value();
        const std::size_t cb2 = b2s0.at("covered_pixels").size_value();
        check(c1 > 0 && c2 * 100 >= c1 * 80 && c2 == cb2,
              "c19g coverage mismatch: s1=" + std::to_string(c1) +
                  " s2=" + std::to_string(c2) + " b2=" + std::to_string(cb2));
        check_z_bounds(o_s2, "c19g s2");
        check_z_bounds(o_b2 / "sheet-0000", "c19g b2");

        // z_range [2, 22] (z_lo > 0) + multi-slab Stage 2 + local vs remote wave-bounded ZarrCache.
        const std::string zr_extra =
            ",\n  \"z_range\": [2, 22],\n  \"z_band_planes\": 8,\n  \"z_overlap_planes\": 4\n";
        const Path o_zr_loc = zdir / "out_zr_loc";
        const Json r_zr_loc = parse_json(
            extract_sheet(write_cfg("zr_loc.json", "\"level\": 0", 2, zr_extra), o_zr_loc));
        check_z_bounds(o_zr_loc, "c19g zr_loc");

        std::size_t field_chunk_dls = 0;
        std::size_t mask_chunk_dls = 0;
        const detail::StatusBatchTransport tr = [&](const std::vector<detail::FetchRequest>& reqs,
                                                    const detail::StatusBatchSink& sink) {
            for (const auto& r : reqs) {
                const bool is_mask = (r.url.find("/mask.zarr/") != std::string::npos);
                const auto& st = is_mask ? msk_store : fld_store;
                const auto it = st.find(r.key);
                if (it == st.end()) {
                    sink(r.key, detail::FetchResponse{404, {}});
                } else {
                    if (r.key != "zarr.json") {
                        if (is_mask) ++mask_chunk_dls;
                        else ++field_chunk_dls;
                    }
                    sink(r.key, detail::FetchResponse{200, it->second});
                }
            }
        };
        const Path o_zr_rem = zdir / "out_zr_rem";
        const Json r_zr_rem = parse_json(detail::extract_sheet_with_transport(
            write_cfg("zr_rem.json", "\"level\": 0", 2,
                      ",\n  \"cache_dir\": \"c19g_rem_cache\",\n  \"online\": true" + zr_extra,
                      R"({"url": "https://huggingface.co/datasets/LimeGS/PHerc.1447-winding-field/resolve/main/c19g/field.zarr", "format": "v3", "max_cache_bytes": 0})",
                      R"({"url": "https://huggingface.co/datasets/LimeGS/PHerc.1447-winding-field/resolve/main/c19g/mask.zarr", "format": "v3", "max_cache_bytes": 8192})"),
            o_zr_rem, tr));
        check(field_chunk_dls > 0 && mask_chunk_dls > 0 &&
                  r_zr_rem.at("covered_pixels").size_value() == r_zr_loc.at("covered_pixels").size_value(),
              "c19g remote ZarrCache z_range/multi-slab mismatch");
        check_z_bounds(o_zr_rem, "c19g zr_rem");

        // Non-uint8 (float32) Zarr mask and Zarr-field + local-NPY-mask dense fallback.
        const Path o_f32m = zdir / "out_f32m";
        const Path o_npym = zdir / "out_npym";
        const Json r_f32m = parse_json(extract_sheet(
            write_cfg("f32m.json", "\"level\": 0", 2, "", "\"field.zarr\"", "\"mask_f32.zarr\""), o_f32m));
        const Json r_npym = parse_json(extract_sheet(
            write_cfg("npym.json", "\"level\": 0", 2, "", "\"field.zarr\"", "\"mask.npy\""), o_npym));
        check(r_f32m.at("covered_pixels").size_value() == cb2 &&
                  r_npym.at("covered_pixels").size_value() == cb2,
              "c19g f32/npy mask coverage mismatch: f32=" +
                  std::to_string(r_f32m.at("covered_pixels").size_value()) +
                  " npy=" + std::to_string(r_npym.at("covered_pixels").size_value()) +
                  " expected=" + std::to_string(cb2));
        check_z_bounds(o_f32m, "c19g f32m");
        check_z_bounds(o_npym, "c19g npym");

        // Negative/material_fit JSON validation rejections.
        auto expect_cfg_throw = [&](const std::string& nm, const std::string& extra) {
            bool threw = false;
            try {
                (void)extract_sheet(write_cfg(nm + ".json", "\"level\": 0", 2, extra), zdir / ("out_" + nm));
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            check(threw, "c19g expected invalid_argument for " + nm);
        };
        expect_cfg_throw("bad_neg_cap", ",\n  \"grid_smooth_max_normal_um\": -2.0\n");
        expect_cfg_throw("bad_cap_mat", ",\n  \"grid_smooth_max_normal_um\": 5.0,\n  \"material_fit\": {}\n");
        std::cout << "control19g turn-slim coarse cmask + sparse Zarr require_mask (chunk!=mask, z_range, remote, f32, npy) PASS (s1="
                  << c1 << " s2=" << c2 << " clamped=" << r_s2.at("grid_smooth").at("normal_clamped_pixels").size_value()
                  << " p95=" << r_s2.at("fibre_align").at("stretch_p95").number()
                  << " mask_dls=" << mask_chunk_dls << ")\n";
    }
}

void test_adaptive_loop_spatial_grid() {
    using detail::LoopEdgeGrid2D;
    using detail::LoopSpatialWorkspace;
    using detail::LoopUV;
    using detail::ScopedPool;
    using detail::hole_loop_ccd_step;
    using detail::hole_loops_valid_2d;
    using detail::signed_loop_area2_2d;
    using detail::validate_hole_loops_topology;

    // 1. Adaptive (gx, gy) dimensions across square, wide, tall, and degenerate spans.
    {
        auto build_box_grid = [](double sx, double sy, std::size_t n_edges) {
            LoopEdgeGrid2D g;
            g.reserve_for(n_edges);
            for (std::size_t i = 0; i < n_edges; ++i) {
                const double t0 = static_cast<double>(i) / static_cast<double>(n_edges);
                const double t1 = static_cast<double>(i + 1) / static_cast<double>(n_edges);
                g.edges.push_back({t0 * sx, t0 * sy, t1 * sx, t1 * sy, i, i + 1, 0, static_cast<std::uint32_t>(i), 0.0});
            }
            g.build();
            return g;
        };

        const auto g_sq = build_box_grid(100.0, 100.0, 400);
        check(g_sq.gx == g_sq.gy && g_sq.gx > 1, "adaptive grid square expected gx == gy > 1");
        check(static_cast<std::size_t>(g_sq.gx) * static_cast<std::size_t>(g_sq.gy) <= LoopEdgeGrid2D::kMaxCells,
              "adaptive grid square exceeded kMaxCells");

        const auto g_wide = build_box_grid(2000.0, 10.0, 8000);
        check(g_wide.gx > 10 * g_wide.gy && g_wide.gy >= 1,
              "adaptive grid wide ribbon did not adapt aspect ratio");
        check(static_cast<std::size_t>(g_wide.gx) * static_cast<std::size_t>(g_wide.gy) <= LoopEdgeGrid2D::kMaxCells,
              "adaptive grid wide exceeded kMaxCells");

        const auto g_tall = build_box_grid(10.0, 2000.0, 8000);
        check(g_tall.gy > 10 * g_tall.gx && g_tall.gx >= 1,
              "adaptive grid tall ribbon did not adapt aspect ratio");
        check(static_cast<std::size_t>(g_tall.gx) * static_cast<std::size_t>(g_tall.gy) <= LoopEdgeGrid2D::kMaxCells,
              "adaptive grid tall exceeded kMaxCells");

        const auto g_deg = build_box_grid(500.0, 0.0, 200);
        check(g_deg.gx >= 1 && g_deg.gy == 1 &&
                  static_cast<std::size_t>(g_deg.gx) * static_cast<std::size_t>(g_deg.gy) <= LoopEdgeGrid2D::kMaxCells,
              "adaptive grid degenerate 0-height span failed");
    }

    // Helper: build a high-aspect-ratio outer loop + interior hole loops (> 600 edges so parallel path activates).
    auto make_multi_loop_scene = [](std::size_t nx, std::size_t num_holes,
                                    std::vector<LoopUV>& uv,
                                    std::vector<std::vector<std::size_t>>& loops,
                                    std::vector<double>& signs) {
        uv.clear();
        loops.clear();
        signs.clear();
        const double H = 20.0;
        const double dx = 2.0;
        // Outer CCW rectangle with nx subdivisions along top & bottom and 4 along left & right.
        std::vector<std::size_t> outer;
        for (std::size_t i = 0; i < nx; ++i) {
            outer.push_back(uv.size());
            uv.push_back({static_cast<double>(i) * dx, 0.0});
        }
        for (std::size_t j = 0; j < 4; ++j) {
            outer.push_back(uv.size());
            uv.push_back({static_cast<double>(nx) * dx, static_cast<double>(j) * (H / 4.0)});
        }
        for (std::size_t i = nx; i > 0; --i) {
            outer.push_back(uv.size());
            uv.push_back({static_cast<double>(i) * dx, H});
        }
        for (std::size_t j = 4; j > 0; --j) {
            outer.push_back(uv.size());
            uv.push_back({0.0, static_cast<double>(j) * (H / 4.0)});
        }
        loops.push_back(outer);
        signs.push_back(signed_loop_area2_2d(outer, uv) >= 0.0 ? 1.0 : -1.0);

        // Interior CW square holes along the ribbon.
        const double stride = (static_cast<double>(nx) * dx - 20.0) / static_cast<double>(std::max<std::size_t>(1, num_holes));
        for (std::size_t h = 0; h < num_holes; ++h) {
            const double cx = 10.0 + static_cast<double>(h) * stride;
            const double cy = (h % 2 == 0) ? 7.0 : 13.0;
            const double r = 1.5;
            const std::size_t base = uv.size();
            uv.push_back({cx - r, cy - r});
            uv.push_back({cx - r, cy + r});
            uv.push_back({cx + r, cy + r});
            uv.push_back({cx + r, cy - r});
            std::vector<std::size_t> hole{base, base + 1, base + 2, base + 3};
            loops.push_back(hole);
            signs.push_back(signed_loop_area2_2d(hole, uv) >= 0.0 ? 1.0 : -1.0);
        }
    };

    // 2. Oversized swept boxes routed to overflow + exact parity between LoopEdgeGrid2D::query and exhaustive O(N^2) scan.
    {
        LoopEdgeGrid2D g;
        constexpr std::size_t kN = 400;
        g.reserve_for(kN + 4);
        for (std::size_t i = 0; i < kN; ++i) {
            const double x = static_cast<double>(i) * 2.0;
            const double y = static_cast<double>(i % 10) * 1.0;
            g.edges.push_back({x, y, x + 1.5, y + 0.8, i, i + 1, 0, static_cast<std::uint32_t>(i), 0.0});
        }
        // Oversized swept boxes that span > kMaxEdgeCells cells.
        g.edges.push_back({10.0, 0.0, 750.0, 9.5, 0, 1, 1, 0, 0.0});
        g.edges.push_back({100.0, 1.0, 600.0, 8.0, 1, 2, 1, 1, 0.0});
        g.build(LoopEdgeGrid2D::kMaxEdgeCells);
        check(!g.overflow.empty(), "expected oversized boxes to be routed to overflow list");

        std::vector<std::uint32_t> seen(g.edges.size(), 0);
        std::uint32_t stamp = 0;
        for (std::size_t qi = 0; qi < g.edges.size(); qi += 7) {
            const auto& q = g.edges[qi];
            std::vector<std::uint32_t> got;
            g.query(q.x0, q.y0, q.x1, q.y1, seen, stamp, [&](std::uint32_t ei) {
                const auto& e = g.edges[ei];
                if (q.x1 < e.x0 || e.x1 < q.x0 || q.y1 < e.y0 || e.y1 < q.y0) return;
                got.push_back(ei);
            });
            std::vector<std::uint32_t> expected;
            for (std::uint32_t ei = 0; ei < static_cast<std::uint32_t>(g.edges.size()); ++ei) {
                const auto& e = g.edges[ei];
                if (q.x1 < e.x0 || e.x1 < q.x0 || q.y1 < e.y0 || e.y1 < q.y0) continue;
                expected.push_back(ei);
            }
            std::sort(got.begin(), got.end());
            const std::size_t got_before_unique = got.size();
            got.erase(std::unique(got.begin(), got.end()), got.end());
            check(got.size() == got_before_unique, "LoopEdgeGrid2D::query returned duplicate edge indices");
            check(got == expected, "LoopEdgeGrid2D::query mismatch vs exhaustive AABB scan");
        }
    }

    // 3. Exhaustive parity for hole_loops_valid_2d & hole_loop_ccd_step + buffer reuse + parallel determinism.
    {
        std::vector<LoopUV> uv;
        std::vector<std::vector<std::size_t>> loops;
        std::vector<double> signs;
        make_multi_loop_scene(300, 20, uv, loops, signs);  // 608 + 80 = 688 edges (> 2 * kLoopSpatialQueryGrain)

        std::size_t total_edges = 0;
        for (const auto& lp : loops) total_edges += lp.size();
        check(total_edges >= 2 * detail::kLoopSpatialQueryGrain, "expected >= 512 edges for parallel test");
        check(validate_hole_loops_topology(loops, uv.size()), "valid multi-loop topology rejected");

        ScopedPool pool(4);
        LoopSpatialWorkspace ws;
        ws.prepare(total_edges, pool.size());

        // Valid baseline.
        check(hole_loops_valid_2d(loops, signs, uv, &ws, nullptr, false), "valid loops rejected (seq, unvalidated)");
        check(hole_loops_valid_2d(loops, signs, uv, &ws, &pool, true), "valid loops rejected (par, validated)");

        // Snapshot buffer pointers and capacities to verify zero reallocations across repeated calls.
        const auto* edges_ptr = ws.grid.edges.data();
        const auto* ptr_ptr = ws.grid.ptr.data();
        const auto* cur_ptr = ws.grid.cur.data();
        const auto* idx_ptr = ws.grid.idx.data();
        const auto* ovf_ptr = ws.grid.overflow.data();
        const auto* seen0_ptr = ws.workers[0].seen.data();
        const std::size_t edges_cap = ws.grid.edges.capacity();
        const std::size_t ptr_cap = ws.grid.ptr.capacity();
        const std::size_t cur_cap = ws.grid.cur.capacity();
        const std::size_t idx_cap = ws.grid.idx.capacity();
        const std::size_t ovf_cap = ws.grid.overflow.capacity();

        // Repeated validity and CCD checks must reuse all workspace buffers with zero reallocations.
        std::vector<LoopUV> du(uv.size(), {0.0, 0.0});
        for (int iter = 0; iter < 5; ++iter) {
            std::vector<LoopUV> uv_p = uv;
            for (std::size_t i = 0; i < uv_p.size(); ++i) {
                uv_p[i][0] += 0.01 * std::sin(static_cast<double>(i + iter));
                uv_p[i][1] += 0.01 * std::cos(static_cast<double>(i + iter));
                du[i] = {0.05 * std::cos(static_cast<double>(i)), 0.05 * std::sin(static_cast<double>(i))};
            }
            check(hole_loops_valid_2d(loops, signs, uv_p, &ws, &pool, true),
                  "perturbed valid loops rejected");
            const double t_ccd = hole_loop_ccd_step(loops, uv_p, du, &ws, &pool, true);
            check(t_ccd == 1.0, "small non-colliding CCD step unexpectedly capped");
            check(ws.grid.edges.data() == edges_ptr && ws.grid.edges.capacity() == edges_cap,
                  "ws.grid.edges reallocated");
            check(ws.grid.ptr.data() == ptr_ptr && ws.grid.ptr.capacity() == ptr_cap,
                  "ws.grid.ptr reallocated");
            check(ws.grid.cur.data() == cur_ptr && ws.grid.cur.capacity() == cur_cap,
                  "ws.grid.cur reallocated");
            check(ws.grid.idx.data() == idx_ptr && ws.grid.idx.capacity() == idx_cap,
                  "ws.grid.idx reallocated");
            check(ws.grid.overflow.data() == ovf_ptr && ws.grid.overflow.capacity() == ovf_cap,
                  "ws.grid.overflow reallocated");
            check(ws.workers[0].seen.data() == seen0_ptr, "ws.workers[0].seen reallocated");
        }

        // Rejection tests with topology_validated = true (zero unordered_set path).
        {
            // Non-finite coordinate.
            auto uv_nan = uv;
            uv_nan[loops[1][0]][0] = std::numeric_limits<double>::quiet_NaN();
            check(!hole_loops_valid_2d(loops, signs, uv_nan, &ws, &pool, true), "NaN coordinate not rejected");

            // Inverted loop area.
            auto signs_inv = signs;
            signs_inv[1] = -signs_inv[1];
            check(!hole_loops_valid_2d(loops, signs_inv, uv, &ws, &pool, true), "inverted loop area not rejected");

            // Degenerate 180-degree hinge fold.
            auto uv_hinge = uv;
            const std::size_t h_va = loops[1][0];
            const std::size_t h_vb = loops[1][1];
            const std::size_t h_vc = loops[1][2];
            uv_hinge[h_vc] = {0.5 * (uv_hinge[h_va][0] + uv_hinge[h_vb][0]),
                              0.5 * (uv_hinge[h_va][1] + uv_hinge[h_vb][1])};
            check(!hole_loops_valid_2d(loops, signs, uv_hinge, &ws, &pool, true), "degenerate hinge not rejected");

            // Self-intersection between hole and outer boundary.
            auto uv_hit = uv;
            uv_hit[loops[1][0]][1] = -5.0;  // push hole vertex across bottom outer edge
            check(!hole_loops_valid_2d(loops, signs, uv_hit, &ws, &pool, true), "self-intersection not rejected");

            // Duplicate vertex rejected by validate_hole_loops_topology and unvalidated hole_loops_valid_2d.
            auto loops_dup = loops;
            loops_dup[1][2] = loops_dup[1][0];
            check(!validate_hole_loops_topology(loops_dup, uv.size()), "duplicate vertex not rejected by topology check");
            check(!hole_loops_valid_2d(loops_dup, signs, uv, &ws, &pool, false),
                  "duplicate vertex not rejected by unvalidated hole_loops_valid_2d");
        }

        // Exact CCD parity vs exhaustive O(N^2) check, including an oversized swept edge routed to overflow.
        {
            std::vector<LoopUV> du_hit(uv.size(), {0.0, 0.0});
            // Move one hole vertex downward through the bottom outer boundary (collision around t ~ 0.5).
            du_hit[loops[1][0]] = {0.0, -11.0};
            // Move another hole edge across the full width of the ribbon so its swept box spans > 64 cells (overflow).
            du_hit[loops[2][0]] = {450.0, 0.0};
            du_hit[loops[2][1]] = {450.0, 0.0};

            // Independent exhaustive O(N^2) CCD reference.
            auto exhaustive_ccd = [&]() -> double {
                auto solve_roots = [&](std::size_t va, std::size_t vb, std::size_t vc, auto&& cb) {
                    const double e1x = uv[vb][0] - uv[va][0], e1y = uv[vb][1] - uv[va][1];
                    const double e2x = uv[vc][0] - uv[va][0], e2y = uv[vc][1] - uv[va][1];
                    const double d1x = du_hit[vb][0] - du_hit[va][0], d1y = du_hit[vb][1] - du_hit[va][1];
                    const double d2x = du_hit[vc][0] - du_hit[va][0], d2y = du_hit[vc][1] - du_hit[va][1];
                    const double c_q = e1x * e2y - e1y * e2x;
                    const double b_q = (e1x * d2y - e1y * d2x) + (d1x * e2y - d1y * e2x);
                    const double a_q = d1x * d2y - d1y * d2x;
                    if (std::abs(a_q) <= 1e-15 * (std::abs(b_q) + std::abs(c_q))) {
                        if (std::abs(b_q) > 0.0) {
                            const double r = -c_q / b_q;
                            if (std::isfinite(r) && r > 0.0) cb(r);
                        }
                    } else {
                        const double disc = b_q * b_q - 4.0 * a_q * c_q;
                        if (disc >= 0.0 && std::isfinite(disc)) {
                            const double s = std::sqrt(disc);
                            const double q_cit = -0.5 * (b_q + (b_q >= 0.0 ? s : -s));
                            if (std::abs(a_q) > 0.0) {
                                const double r1 = q_cit / a_q;
                                if (std::isfinite(r1) && r1 > 0.0) cb(r1);
                            }
                            if (std::abs(q_cit) > 0.0) {
                                const double r2 = c_q / q_cit;
                                if (std::isfinite(r2) && r2 > 0.0) cb(r2);
                            } else {
                                const double r2 = (-b_q + (b_q >= 0.0 ? s : -s)) / (2.0 * a_q);
                                if (std::isfinite(r2) && r2 > 0.0) cb(r2);
                            }
                        }
                    }
                };
                double tmax = 1.0;
                for (const auto& lp : loops) {
                    const std::size_t m = lp.size();
                    for (std::size_t i = 0; i < m; ++i) {
                        const std::size_t va = lp[i], vb = lp[(i + 1) % m];
                        const double e0x = uv[vb][0] - uv[va][0], e0y = uv[vb][1] - uv[va][1];
                        const double dex = du_hit[vb][0] - du_hit[va][0], dey = du_hit[vb][1] - du_hit[va][1];
                        const double l0_2 = e0x * e0x + e0y * e0y;
                        const double dde = dex * dex + dey * dey;
                        if (l0_2 > 0.0 && dde > 1e-30 * l0_2) {
                            const double tm = -(e0x * dex + e0y * dey) / dde;
                            if (std::isfinite(tm) && tm > 0.0 && 0.8 * tm < tmax) {
                                const double ex = e0x + tm * dex, ey = e0y + tm * dey;
                                if (ex * ex + ey * ey <= 1e-18 * l0_2) tmax = std::min(tmax, 0.8 * tm);
                            }
                        }
                        const std::size_t vp = lp[(i + m - 1) % m];
                        solve_roots(vp, va, vb, [&](double r) {
                            if (0.8 * r >= tmax) return;
                            const double ux = (uv[vp][0] - uv[va][0]) + r * (du_hit[vp][0] - du_hit[va][0]);
                            const double uy = (uv[vp][1] - uv[va][1]) + r * (du_hit[vp][1] - du_hit[va][1]);
                            const double wx = (uv[vb][0] - uv[va][0]) + r * (du_hit[vb][0] - du_hit[va][0]);
                            const double wy = (uv[vb][1] - uv[va][1]) + r * (du_hit[vb][1] - du_hit[va][1]);
                            const double lu = std::hypot(ux, uy), lw = std::hypot(wx, wy);
                            if (lu == 0.0 || lw == 0.0 || (ux * wx + uy * wy) >= -1e-7 * lu * lw) {
                                tmax = std::min(tmax, 0.8 * r);
                            }
                        });
                    }
                }
                for (const auto& l1 : loops) {
                    for (std::size_t vv : l1) {
                        for (const auto& l2 : loops) {
                            const std::size_t m2 = l2.size();
                            for (std::size_t j = 0; j < m2; ++j) {
                                const std::size_t va = l2[j], vb = l2[(j + 1) % m2];
                                if (vv == va || vv == vb) continue;
                                const double e0x = uv[vb][0] - uv[va][0], e0y = uv[vb][1] - uv[va][1];
                                const double l0_2_e = e0x * e0x + e0y * e0y;
                                solve_roots(va, vb, vv, [&](double r) {
                                    if (0.8 * r >= tmax) return;
                                    const double abx = (uv[vb][0] - uv[va][0]) + r * (du_hit[vb][0] - du_hit[va][0]);
                                    const double aby = (uv[vb][1] - uv[va][1]) + r * (du_hit[vb][1] - du_hit[va][1]);
                                    const double avx = (uv[vv][0] - uv[va][0]) + r * (du_hit[vv][0] - du_hit[va][0]);
                                    const double avy = (uv[vv][1] - uv[va][1]) + r * (du_hit[vv][1] - du_hit[va][1]);
                                    const double ab2 = abx * abx + aby * aby;
                                    const double dot_av = avx * abx + avy * aby;
                                    if (ab2 <= 1e-18 * l0_2_e ||
                                        (dot_av >= -1e-7 * ab2 && dot_av <= (1.0 + 1e-7) * ab2)) {
                                        tmax = std::min(tmax, 0.8 * r);
                                    }
                                });
                            }
                        }
                    }
                }
                return std::max(0.0, tmax);
            };

            const double t_ref = exhaustive_ccd();
            const double t_seq = hole_loop_ccd_step(loops, uv, du_hit, &ws, nullptr, true);
            check(!ws.grid.overflow.empty(), "expected oversized swept CCD edge in overflow list");
            const double t_par = hole_loop_ccd_step(loops, uv, du_hit, &ws, &pool, true);
            check(t_ref > 0.0 && t_ref < 1.0, "expected CCD step cap strictly in (0, 1)");
            check(t_seq == t_ref, "adaptive CCD step mismatch vs exhaustive reference");
            check(t_par == t_seq, "parallel CCD step mismatch vs sequential");
        }
    }

    std::cout << "adaptive_loop_spatial_grid: PASS\n";
}

void test_scaffold_grid_and_ear_clip_scaling() {
    using UV2 = std::array<double, 2>;
    using Tri3 = std::array<std::size_t, 3>;
    auto tri_det2 = [](const UV2& a, const UV2& b, const UV2& c) noexcept -> double {
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    };
    auto poly_area2 = [](const std::vector<std::size_t>& poly, const std::vector<UV2>& uv) noexcept -> double {
        double a2 = 0.0;
        const std::size_t n = poly.size();
        for (std::size_t i = 0; i < n; ++i) {
            const UV2& p0 = uv[poly[i]];
            const UV2& p1 = uv[poly[(i + 1) % n]];
            a2 += p0[0] * p1[1] - p1[0] * p0[1];
        }
        return a2;
    };
    auto verify_triangulation = [&](const std::vector<std::size_t>& poly,
                                    const std::vector<UV2>& uv,
                                    const std::vector<Tri3>& tris,
                                    const std::string& label) {
        check(tris.size() == poly.size() - 2, label + ": expected m - 2 triangles");
        double sum_a2 = 0.0;
        for (const auto& t : tris) {
            const double d = tri_det2(uv[t[0]], uv[t[1]], uv[t[2]]);
            check(std::isfinite(d) && d > 0.0, label + ": non-positive triangle det");
            sum_a2 += d;
        }
        const double ref_a2 = poly_area2(poly, uv);
        check(std::abs(sum_a2 - ref_a2) <= 1e-8 * std::max(1.0, std::abs(ref_a2)),
              label + ": triangulated area mismatch");
    };

    // 1. Correctness of build_outer_scaf_scaffold: simple, concave, self-intersecting, pinched, non-finite.
    {
        std::vector<UV2> uv = {{0.0, 0.0}, {2.0, 0.0}, {2.0, 1.0}, {1.0, 0.5}, {0.0, 2.0}};
        std::vector<std::size_t> loop = {0, 1, 2, 3, 4};
        std::vector<Tri3> tris;
        std::size_t pin_beg = 0;
        check(sheet_detail::build_outer_scaf_scaffold_for_test(loop, uv, tris, pin_beg),
              "outer_scaf simple concave loop should succeed");
        check(!tris.empty() && pin_beg < uv.size(), "outer_scaf simple concave produced empty scaffold");
        for (const auto& t : tris) {
            check(tri_det2(uv[t[0]], uv[t[1]], uv[t[2]]) > 0.0, "outer_scaf flipped scaffold face");
        }
    }
    {
        // Self-intersecting bowtie (figure-8)
        std::vector<UV2> uv = {{0.0, 0.0}, {2.0, 2.0}, {2.0, 0.0}, {0.0, 2.0}};
        std::vector<std::size_t> loop = {0, 1, 2, 3};
        std::vector<Tri3> tris;
        std::size_t pin_beg = 0;
        check(!sheet_detail::build_outer_scaf_scaffold_for_test(loop, uv, tris, pin_beg),
              "outer_scaf self-intersecting bowtie must be rejected");
    }
    {
        // Pinched loop: distinct non-adjacent vertex indices sharing the same UV coordinate
        std::vector<UV2> uv = {{0.0, 0.0}, {2.0, 0.0}, {1.0, 1.0}, {2.0, 2.0}, {0.0, 2.0}, {1.0, 1.0}};
        std::vector<std::size_t> loop = {0, 1, 2, 3, 4, 5};
        std::vector<Tri3> tris;
        std::size_t pin_beg = 0;
        check(!sheet_detail::build_outer_scaf_scaffold_for_test(loop, uv, tris, pin_beg),
              "outer_scaf pinched loop must be rejected");
    }
    {
        // Non-finite vertex coordinates (NaN and Inf)
        std::vector<UV2> uv_nan = {{0.0, 0.0}, {1.0, 0.0}, {std::numeric_limits<double>::quiet_NaN(), 1.0}, {0.0, 1.0}};
        std::vector<std::size_t> loop = {0, 1, 2, 3};
        std::vector<Tri3> tris;
        std::size_t pin_beg = 0;
        check(!sheet_detail::build_outer_scaf_scaffold_for_test(loop, uv_nan, tris, pin_beg),
              "outer_scaf NaN coordinate must be rejected");
        std::vector<UV2> uv_inf = {{0.0, 0.0}, {1.0, 0.0}, {std::numeric_limits<double>::infinity(), 1.0}, {0.0, 1.0}};
        check(!sheet_detail::build_outer_scaf_scaffold_for_test(loop, uv_inf, tris, pin_beg),
              "outer_scaf Inf coordinate must be rejected");
    }

    // 2. Correctness of ear_clip_polygon_2d in both modes + invalid inputs.
    {
        std::vector<UV2> uv = {{0.0, 0.0}, {4.0, 0.0}, {4.0, 1.0}, {1.5, 1.0}, {1.5, 3.0}, {4.0, 3.0}, {4.0, 4.0}, {0.0, 4.0}};
        std::vector<std::size_t> poly = {0, 1, 2, 3, 4, 5, 6, 7};
        std::vector<Tri3> tris_first, tris_qual;
        check(sheet_detail::ear_clip_polygon_2d_for_test(poly, uv, tris_first, 4096, false),
              "ear_clip first-ear C-poly failed");
        verify_triangulation(poly, uv, tris_first, "ear_clip first-ear C-poly");
        check(sheet_detail::ear_clip_polygon_2d_for_test(poly, uv, tris_qual, 4096, true),
              "ear_clip quality C-poly failed");
        verify_triangulation(poly, uv, tris_qual, "ear_clip quality C-poly");
        // CW (inverted) polygon must fail
        std::vector<std::size_t> cw_poly(poly.rbegin(), poly.rend());
        std::vector<Tri3> tris_cw;
        check(!sheet_detail::ear_clip_polygon_2d_for_test(cw_poly, uv, tris_cw, 4096, true),
              "ear_clip CW polygon must fail");
        // Non-finite coordinate must fail
        auto uv_bad = uv;
        uv_bad[3][0] = std::numeric_limits<double>::quiet_NaN();
        check(!sheet_detail::ear_clip_polygon_2d_for_test(poly, uv_bad, tris_cw, 4096, false),
              "ear_clip NaN coordinate must fail");
    }

    // 3. Scaling microbenchmarks & regression checks on the three synthetic cases.
    auto ms_since = [](std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };

    // Case A: 10,000-vertex jagged outer boundary via build_outer_scaf_scaffold
    double outer_10k_ms = 0.0;
    {
        const std::size_t m = 10000;
        std::vector<UV2> uv(m);
        std::vector<std::size_t> loop(m);
        for (std::size_t i = 0; i < m; ++i) {
            const double th = kTau * static_cast<double>(i) / static_cast<double>(m);
            const double r = 10.0 + 0.4 * std::sin(40.0 * th) + ((i & 1u) ? 0.05 : -0.05);
            uv[i] = {r * std::cos(th), r * std::sin(th)};
            loop[i] = i;
        }
        std::vector<Tri3> tris;
        std::size_t pin_beg = 0;
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = sheet_detail::build_outer_scaf_scaffold_for_test(loop, uv, tris, pin_beg);
        outer_10k_ms = ms_since(t0);
        check(ok && !tris.empty() && pin_beg < uv.size(), "10k outer scaffold failed");
        for (const auto& t : tris) {
            check(tri_det2(uv[t[0]], uv[t[1]], uv[t[2]]) > 0.0, "10k outer scaffold flipped face");
        }
        // Baseline O(m^2) scan is ~640 ms; indexed LoopEdgeGrid2D should stay well below 60 ms (>10x speedup).
        check(outer_10k_ms < 60.0,
              "10k outer scaffold regression: took " + std::to_string(outer_10k_ms) + " ms (limit 60 ms)");
    }

    // Case B: 4,000-vertex serrated concave hull pocket via ear_clip_polygon_2d (first-ear mode)
    double pocket_4k_ms = 0.0;
    {
        const std::size_t m = 4000;
        std::vector<UV2> uv(m);
        std::vector<std::size_t> poly(m);
        for (std::size_t i = 0; i < m; ++i) {
            const double t = static_cast<double>(i) / static_cast<double>(m - 1);
            const double x = 10.0 * t;
            const double base_y = -3.0 * t * (1.0 - t);
            const double tooth = (i > 0 && i < m - 1 && (i & 1u)) ? (0.5 * t * (1.0 - t)) : 0.0;
            uv[i] = {x, base_y + tooth};
            poly[i] = i;
        }
        std::vector<Tri3> tris;
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = sheet_detail::ear_clip_polygon_2d_for_test(poly, uv, tris, m + 1, false);
        pocket_4k_ms = ms_since(t0);
        check(ok, "4k concave pocket ear_clip failed");
        verify_triangulation(poly, uv, tris, "4k concave pocket");
        // Baseline unpruned reflex scan is ~39 ms; dynamic reflex + spatial grid should stay well under 10 ms (>10x speedup).
        check(pocket_4k_ms < 10.0,
              "4k concave pocket regression: took " + std::to_string(pocket_4k_ms) + " ms (limit 10 ms)");
    }

    // Case C: 2,000-vertex non-star-shaped curved hole via ear_clip_polygon_2d (quality-priority mode)
    double hole_2k_ms = 0.0;
    {
        const std::size_t half = 1000;
        const std::size_t m = 2 * half;
        std::vector<UV2> uv(m);
        std::vector<std::size_t> poly(m);
        for (std::size_t i = 0; i < half; ++i) {
            const double t = static_cast<double>(i) / static_cast<double>(half - 1);
            const double th = 1.5 * kPi * t;
            uv[i] = {10.0 * std::cos(th), 10.0 * std::sin(th)};
            poly[i] = i;
        }
        for (std::size_t i = 0; i < half; ++i) {
            const double t = 1.0 - static_cast<double>(i) / static_cast<double>(half - 1);
            const double th = 1.5 * kPi * t;
            const double r = 9.0 + 0.1 * std::sin(20.0 * th);
            uv[half + i] = {r * std::cos(th), r * std::sin(th)};
            poly[half + i] = half + i;
        }
        std::vector<Tri3> tris;
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = sheet_detail::ear_clip_polygon_2d_for_test(poly, uv, tris, 2048, true);
        hole_2k_ms = ms_since(t0);
        check(ok, "2k non-star-shaped hole ear_clip (quality mode) failed");
        verify_triangulation(poly, uv, tris, "2k non-star-shaped hole");
        check(hole_2k_ms < 20.0,
              "2k non-star-shaped hole regression: took " + std::to_string(hole_2k_ms) + " ms (limit 20 ms)");
    }

    std::cout << "scaffold_grid_and_ear_clip_scaling PASS (outer_10k=" << outer_10k_ms
              << " ms, pocket_4k=" << pocket_4k_ms
              << " ms, hole_2k=" << hole_2k_ms << " ms)\n";
}

}  // namespace

int main() {
    try {
        TempDir tmp("all");
        test_turn_metric();
        test_recto_profiles();
        test_adaptive_loop_spatial_grid();
        test_control1_surface_nets();
        test_control2_multiturn_spiral();
        test_control3_sheet_lock(tmp.path);
        test_control4_fibre_aligned_slim();
        test_control5_extract_sheet_cli(tmp.path);
        test_control6_saddle_manifold();
        test_control7_high_aspect_and_stiff_slim();
        test_control8_whole_sheet_clean_lock(tmp.path);
        test_control9_amg_and_z_bands(tmp.path);
        test_control10_hole_capped_and_handle_cut();
        test_control11_single_turn_flattening(tmp.path);
        test_control12_bricksampler_and_activeset(tmp.path);
        test_control13_batch_multilevel(tmp.path);
        test_control14_chunk_minmax_index(tmp.path);
        test_control15_grid_smooth_and_normal_orientation(tmp.path);
        test_control16_phase_calibration_3d(tmp.path);
        test_control16f_phase_calibration_v2_scroll_and_anchors(tmp.path);
        test_control16g_phase_calibration_frozen_bundle_and_errors(tmp.path);
        test_control16h_phase_calibration_v21_unwrapping_and_local_guards(tmp.path);
        test_control17_lattice_out_and_stage2_and_chunk_index(tmp.path);
        test_pixel_lock_stride_and_parallel_partition(tmp.path);
        test_control19_flattening_p0_p1(tmp.path);
        test_scaffold_grid_and_ear_clip_scaling();
        std::cout << "workflow-sheet_extract: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
