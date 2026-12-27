// Comprehensive adversarial & regression tests for multi-turn extraction, audit,
// CT/HV tracking, CT-first surfaces, hybrid fusion, and physical contact vetoes.
#include "wf/arrays.hpp"
#include "wf/fetch.hpp"
#include "wf/multi_turn.hpp"
#include "wf/multi_turn/ct_raster.hpp"
#include "wf/multi_turn/ct_surfaces.hpp"
#include "wf/multi_turn/hybrid.hpp"
#include "wf/multi_turn/track_3d.hpp"
#include "wf/multi_turn/turn_cut.hpp"
#include "wf/multi_turn/turn_maps.hpp"
#include "wf/sheet_extract.hpp"
#include "wf/surface_audit.hpp"

#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;
using namespace wf::flow;

namespace {
constexpr double kTau = 2.0 * std::numbers::pi;

void must(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("multi_turn_test FAILED: " + msg);
}

void write_spzfibr1(const Path& path,
                    const std::vector<std::pair<std::uint8_t, std::vector<std::array<float, 3>>>>& lines) {
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write("SPZFIBR1", 8);
    for (const auto& [fam, pts] : lines) {
        const std::uint32_t n = static_cast<std::uint32_t>(pts.size());
        out.put(static_cast<char>(fam));
        out.write(reinterpret_cast<const char*>(&n), 4);
        for (const auto& p : pts) out.write(reinterpret_cast<const char*>(p.data()), sizeof(p));
    }
}

void test_dda_material_long_segments(const Path& dir) {
    // P0-2: Streaming 3D DDA must handle >14 crossings without buffer cap, while catching interior troughs.
    Array ct_arr{{4, 72, 72}, std::vector<double>(4 * 72 * 72, 200.0)};
    const Path p_ct = dir / "dda_solid.npy";
    save_array(p_ct, ct_arr, "<f4");
    const track_3d::Volume ct(
        parse_json("{\"path\":\"" + p_ct.string() + "\"}"),
        parse_json(R"({"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1]})"));
    must(ct.material({2.5, 2.5, 1.5}, {11.0, 11.0, 1.5}, 80.0), "DDA rejected solid 12-vox diagonal");
    must(ct.material({1.5, 5.5, 1.5}, {65.5, 5.5, 1.5}, 80.0), "DDA rejected solid 64-vox axial");
    must(ct.material({2.5, 2.5, 1.5}, {60.5, 60.5, 1.5}, 80.0), "DDA rejected solid 82-vox diagonal");

    // Poke a 1-voxel dark hole at (33, 5, 1) and test axial + near-plane edge cases.
    ct_arr.data[(1 * 72 + 5) * 72 + 33] = 0.0;
    const Path p_hole = dir / "dda_hole.npy";
    save_array(p_hole, ct_arr, "<f4");
    const track_3d::Volume ct_hole(
        parse_json("{\"path\":\"" + p_hole.string() + "\"}"),
        parse_json(R"({"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1]})"));
    must(!ct_hole.material({1.5, 5.0, 1.0}, {65.5, 5.0, 1.0}, 80.0), "DDA missed interior dark voxel");
    must(!ct_hole.material({1.99999999999999, 5.0, 1.0}, {65.5, 5.0, 1.0}, 80.0),
         "DDA skipped planes when starting near a grid boundary");
    std::cout << "[PASS] test_dda_material_long_segments\n";
}

void test_ct_project_sloped_and_air(const Path& dir) {
    // P1-2 & P0-3: Project exact on-surface query on slope=1.8 in Z AND dark-guide air candidate.
    const std::size_t nz = 12, ny = 28, nx = 12;
    Array ct_arr{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0)};
    for (std::size_t z = 1; z < nz - 1; ++z) {
        const double yc = 4.0 + 1.8 * double(z);
        for (std::size_t y = 1; y < ny - 1; ++y) {
            if (std::abs(double(y) - yc) <= 2.2) {
                for (std::size_t x = 1; x < nx - 1; ++x)
                    ct_arr.data[(z * ny + y) * nx + x] = 140.0 + double(x);
            }
        }
    }
    const Path p_ct = dir / "slope_z_ct.npy";
    save_array(p_ct, ct_arr, "<f4");
    std::vector<std::pair<std::uint8_t, std::vector<std::array<float, 3>>>> lines;
    for (int rep = 0; rep < 2; ++rep)
        for (int k = 0; k < 6; ++k) {
            std::vector<std::array<float, 3>> hline, vline;
            for (int x = 2; x <= 9; ++x) hline.push_back({float(x), float(4.0 + 1.8 * (3 + k)), float(3 + k)});
            for (int z = 2; z <= 8; ++z) vline.push_back({float(3 + k), float(4.0 + 1.8 * z), float(z)});
            lines.push_back({1, hline});
            lines.push_back({0, vline});
        }
    const Path p_fib = dir / "slope_z_fib.bin";
    write_spzfibr1(p_fib, lines);
    const track_3d::Volume vol(
        parse_json("{\"path\":\"" + p_ct.string() + "\"}"),
        parse_json(R"({"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1]})"));
    const track_3d::Fibres hv(vol, p_fib, 80.0);
    ct_surfaces::Surface surf(vol, hv, 80.0);

    const Vec q_exact{5.5, 4.0 + 1.8 * 5.9, 5.9};
    const auto m = ct_surfaces::project(surf, q_exact, true);
    must(m.id > 0 && m.distance < 0.5 && !m.from_air,
         "Missed exact on-surface query at slope=1.8 in Z (id=" + std::to_string(m.id) +
             ", dist=" + std::to_string(m.distance) + ")");

    // Query displaced 3 voxels into dark air above the surface -> generates tagged air candidate!
    const Vec q_air{5.5, 4.0 + 1.8 * 5.5 + 3.0, 5.5};
    must(vol(q_air) < 80.0, "Expected q_air to lie in dark air");
    const auto m_air = ct_surfaces::project(surf, q_air, true);
    must(m_air.id > 0 && m_air.from_air && m_air.distance <= 3.5, "Failed to generate tagged air candidate");
    const auto m_no_air = ct_surfaces::project(surf, q_air, false);
    must(m_no_air.id == 0, "Air projection should be disabled when allow_air_candidates=false");
    std::cout << "[PASS] test_ct_project_sloped_and_air\n";
}

void test_turn_cut_bend_and_cross_tile_contacts(const Path& dir) {
    // P1-5: 90-degree sideways step-jump must report 90 deg bend (not 0 deg).
    turn_cut::Sample b{{0, 0, 0}, 1, 0}, l{{1, 0, 0}, 1, 0}, r{{1, 1, 0}, 2, 0}, a{{2, 1, 0}, 2, 0};
    const double bend = turn_cut::crossing_bend_deg(l, r, &b, &a);
    must(std::abs(bend - 90.0) < 1e-6, "turn_cut missed 90-deg sideways jump: got " + std::to_string(bend));

    // P0-4: Cross-tile 3D intersection must fail audit_atlas_contacts.
    const Path cdir = dir / "cross_tile";
    fs::create_directories(cdir);
    Array ct{{12, 100, 100}, std::vector<double>(12 * 100 * 100, 120.0)};
    save_array(cdir / "ct.npy", ct, "<f4");
    auto make_tile = [&](const std::string& name, double slope, double y0) {
        const std::size_t rows = 7, cols = 10;
        Grid g;
        g.xyz = {{rows, cols, 3}, std::vector<double>(rows * cols * 3, 0.0)};
        g.normals = {{rows, cols, 3}, std::vector<double>(rows * cols * 3, 0.0)};
        g.mask = {{rows, cols}, std::vector<double>(rows * cols, 1.0)};
        const double nlen = std::hypot(slope, 1.0);
        for (std::size_t r_i = 0; r_i < rows; ++r_i)
            for (std::size_t c_i = 0; c_i < cols; ++c_i) {
                const double x = 45.0 + double(c_i);
                const std::size_t i = r_i * cols + c_i;
                g.xyz.data[3 * i + 0] = x;
                g.xyz.data[3 * i + 1] = y0 + slope * (x - 50.0);
                g.xyz.data[3 * i + 2] = 2.0 + double(r_i);
                g.normals.data[3 * i + 0] = -slope / nlen;
                g.normals.data[3 * i + 1] = 1.0 / nlen;
                g.normals.data[3 * i + 2] = 0.0;
            }
        const Path tdir = cdir / name;
        fs::create_directories(tdir);
        export_tifxyz(tdir, g, Geometry{{0, 0, 0}, {1, 1, 1}}, cdir / "ct.npy", {0.0});
        return tdir;
    };
    const Path t0 = make_tile("t0", +0.02, 70.0);
    const Path t1 = make_tile("t1", -0.02, 70.0);
    const Path t2 = make_tile("t2", +0.02, 85.0);
    auto write_manifest = [&](const Path& mp, const Path& a_dir, const Path& b_dir) {
        Json m(Json::Object{
            {"grid_shape", parse_json("[7, 20]")},
            {"sheets", Json(Json::List{
                Json(Json::Object{{"tag", Json(std::string("a"))}, {"tifxyz", Json(a_dir.filename().string())},
                                  {"sha256", Json(artifact_hash(a_dir))}, {"row_range", parse_json("[0,7]")},
                                  {"col_range", parse_json("[0,10]")}}),
                Json(Json::Object{{"tag", Json(std::string("b"))}, {"tifxyz", Json(b_dir.filename().string())},
                                  {"sha256", Json(artifact_hash(b_dir))}, {"row_range", parse_json("[0,7]")},
                                  {"col_range", parse_json("[10,20]")}})})}});
        std::ofstream f(mp);
        f << m.dump() << "\n";
    };
    const Path mp_bad = cdir / "bad.json";
    write_manifest(mp_bad, t0, t1);
    bool caught = false;
    try { (void)audit_atlas_contacts(mp_bad); }
    catch (const std::exception& e) { caught = std::string(e.what()).find("contact") != std::string::npos; }
    must(caught, "audit_atlas_contacts failed to reject intersecting tiles");

    const Path mp_ok = cdir / "ok.json";
    write_manifest(mp_ok, t0, t2);
    const auto ok_res = parse_json(audit_atlas_contacts(mp_ok));
    must(ok_res.at("status").str() == "NUMERICAL_CHECKS_PASSED", "Disjoint tiles failed audit_atlas_contacts");
    std::cout << "[PASS] test_turn_cut_bend_and_cross_tile_contacts\n";
}

void test_filament_support_and_collinear_hv_and_support_class(const Path& dir) {
    // P1-04: Two 3x3 rectangles connected by a 1-pixel filament (V on left, H on right).
    const std::size_t rows = 5, cols = 9;
    Array code{{rows, cols}, std::vector<double>(rows * cols, 0.0)};
    std::vector<track_3d::Ray> rays(rows * cols);
    for (std::size_t r = 1; r <= 3; ++r)
        for (std::size_t c = 0; c <= 2; ++c) code.data[r * cols + c] = 1.0;
    for (std::size_t r = 1; r <= 3; ++r)
        for (std::size_t c = 6; c <= 8; ++c) code.data[r * cols + c] = 1.0;
    // 1-pixel filament connecting (2,3), (2,4), (2,5) with NO triangles!
    for (std::size_t c = 3; c <= 5; ++c) code.data[2 * cols + c] = 1.0;
    rays[2 * cols + 1].anchors = 1; // V only in left rectangle
    rays[2 * cols + 7].anchors = 2; // H only in right rectangle
    track_3d::retain_supported_faces(code, rays);
    std::size_t survivors = 0;
    for (double v : code.data) survivors += (v == 1.0);
    must(survivors == 0, "1-pixel filament leaked H/V support between disconnected triangle components");

    // P1-05: Unified 8-corner stencil support classification (0, epsilon, 0.5, 1.0).
    Array mask{{3, 3, 3}, std::vector<double>(27, 0.0)};
    mask.data[(0 * 3 + 0) * 3 + 0] = 1.0; // 1 corner observed
    const Path p_m = dir / "mask_support.npy";
    save_array(p_m, mask, "|b1");
    const track_3d::Volume mv(
        parse_json("{\"path\":\"" + p_m.string() + "\"}"),
        parse_json(R"({"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1]})"));
    must(mv.support_class({1.5, 1.5, 1.5}) == SupportClass::absent, "Expected absent");
    must(mv.support_class({0.99, 0.99, 0.99}) == SupportClass::partial, "Expected partial for epsilon weight");
    must(mv.support_class({0.01, 0.0, 0.0}) == SupportClass::partial, "Near-corner interior should be partial");
    must(mv.support_class({0.0, 0.0, 0.0}) == SupportClass::complete,
         "Exact observed grid node should be complete (matching surface_audit)");
    mask.data.assign(27, 1.0);
    const Path p_mf = dir / "mask_support_full.npy";
    save_array(p_mf, mask, "|b1");
    const track_3d::Volume mv_full(
        parse_json("{\"path\":\"" + p_mf.string() + "\"}"),
        parse_json(R"({"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1]})"));
    must(mv_full.support_class({0.5, 0.5, 0.5}) == SupportClass::complete, "Expected complete");

    // P1-08: Collinear duplicate H & V fibres must NOT produce dual-family anchor support (bits == 3).
    Array ct{{10, 12, 16}, std::vector<double>(10 * 12 * 16, 0.0)};
    for (std::size_t z = 1; z < 9; ++z)
        for (std::size_t x = 1; x < 15; ++x)
            for (std::size_t y = 4; y <= 7; ++y) ct.data[(z * 12 + y) * 16 + x] = 140.0 + double(x);
    const Path p_ct = dir / "collinear_ct.npy";
    save_array(p_ct, ct, "<f4");
    std::vector<std::pair<std::uint8_t, std::vector<std::array<float, 3>>>> lines;
    // Duplicate straight horizontal lines along X labeled as BOTH V (0) and H (1)!
    for (int z = 2; z <= 7; ++z) {
        std::vector<std::array<float, 3>> line;
        for (int x = 2; x <= 13; ++x) line.push_back({float(x), 5.5f, float(z)});
        lines.push_back({0, line});
        lines.push_back({1, line});
    }
    const Path p_fib = dir / "collinear_fib.bin";
    write_spzfibr1(p_fib, lines);
    const track_3d::Volume ctv(
        parse_json("{\"path\":\"" + p_ct.string() + "\"}"),
        parse_json(R"({"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1]})"));
    const track_3d::Fibres hv(ctv, p_fib, 80.0);
    const int bits = hv.anchor(ctv, {7.0, 5.5, 4.0}, {0.0, 1.0, 0.0});
    must(bits != 3, "Collinear duplicate H/V traces fabricated dual-family anchor support");
    ct_surfaces::Surface surf(ctv, hv, 80.0);
    const auto nd = surf.find(surf.charts[0], 7, 4, 5.5);
    must(!surf.supported(nd), "ct_surfaces accepted collinear duplicate H/V traces as dual-family");
    std::cout << "[PASS] test_filament_support_and_collinear_hv_and_support_class\n";
}

void test_paired_single_noisy_anchor(const Path& dir) {
    // P1-4: 1 noisy anchor on Band 1 among 6 clean anchors on Band 0 must not wipe out the group.
    const std::size_t nz = 5, ny = 18, nx = 20;
    Array ct_arr{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0)};
    for (std::size_t z = 0; z < nz; ++z)
        for (std::size_t x = 0; x < nx; ++x) {
            for (std::size_t y = 3; y <= 5; ++y) ct_arr.data[(z * ny + y) * nx + x] = 140.0 + double(x);
            for (std::size_t y = 11; y <= 13; ++y) ct_arr.data[(z * ny + y) * nx + x] = 140.0 + double(x);
        }
    const Path p_ct = dir / "pair_noisy_ct.npy";
    save_array(p_ct, ct_arr, "<f4");
    std::vector<std::pair<std::uint8_t, std::vector<std::array<float, 3>>>> lines;
    lines.push_back({1, {{4.f, 4.f, 2.f}, {5.f, 4.f, 2.f}}});
    lines.push_back({0, {{4.f, 4.f, 2.f}, {4.f, 4.f, 3.f}}});
    lines.push_back({1, {{4.f, 12.f, 2.f}, {5.f, 12.f, 2.f}}});
    lines.push_back({0, {{4.f, 12.f, 2.f}, {4.f, 12.f, 3.f}}});
    for (int k = 0; k < 20; ++k) {
        lines.push_back({1, {{1.f, 4.f, 1.f}, {2.f, 4.f, 1.f}, {3.f, 4.f, 1.f}, {4.f, 4.f, 1.f}, {5.f, 4.f, 1.f}}});
        lines.push_back({0, {{1.f, 4.f, 0.f}, {1.f, 4.f, 1.f}, {1.f, 4.f, 2.f}}});
    }
    const Path p_fib = dir / "pair_noisy_fib.bin";
    write_spzfibr1(p_fib, lines);
    const track_3d::Volume ct(
        parse_json("{\"path\":\"" + p_ct.string() + "\"}"),
        parse_json(R"({"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1]})"));
    const track_3d::Fibres hv(ct, p_fib, 80.0);
    const std::size_t rows = 3, cols = 16;
    std::vector<track_3d::Ray> rays(rows * cols);
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t c = 0; c < cols; ++c)
            rays[r * cols + c] = {{2.0 + double(c), 4.0, 1.0 + double(r)}, {0, 1, 0}, 0, true, true, {0, 1, 0}};
    for (std::size_t c : {0, 1, 2, 13, 14, 15}) rays[cols + c].anchors = 3;
    rays[cols + 8].p[1] = 12.0;
    rays[cols + 8].anchors = 1;
    track_3d::paired::Graph g(rays, cols, ct, hv, 1.0, 16);
    std::size_t assigned = 0;
    for (std::size_t gid = 1; gid < g.groups.size(); ++gid) assigned += g.groups[gid].assigned();
    must(assigned == 1, "Single noisy anchor collapsed valid paired group");
    std::cout << "[PASS] test_paired_single_noisy_anchor\n";
}

void test_contact_counterexamples_and_touchgrad_and_hybrid_integrity(const Path& dir) {
    // P0-1 / P1-01: Mandatory regression for BOTH our CE-A/CE-B AND the second reviewer's exact touchgrad!
    // Also P1-07: hybrid rejects tampered track_flat_ct and NaN flags.
    const auto old_cwd = fs::current_path();

    // --- Part A: Exact `touchgrad` counterexample from peer review #2 ---
    // Two solids of thickness 4 touching at X=26, Y=24 for all Z:
    // A: Y >= 24 + max(X-26, 0)/2 (4 vox thick upward), B: Y <= 24 - max(26-X, 0)/2 (4 vox thick downward).
    // Guide: Y = 24 - 2*tanh((X-26)/12) follows A on left, switches to B on right!
    {
        const Path cdir = dir / "touchgrad";
        fs::create_directories(cdir);
        const std::size_t nz = 21, ny = 48, nx = 54;
        Array ct{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0)};
        auto yA_c = [](double x) { return 24.0 + 0.5 * std::max(x - 26.0, 0.0) + 2.0; };
        auto yB_c = [](double x) { return 24.0 - 0.5 * std::max(26.0 - x, 0.0) - 2.0; };
        auto yGuide = [](double x) { return 24.0 - 2.0 * std::tanh((x - 26.0) / 12.0); };
        for (std::size_t z = 0; z < nz; ++z)
            for (std::size_t y = 0; y < ny; ++y)
                for (std::size_t x = 0; x < nx; ++x) {
                    const double dyA = double(y) - (24.0 + 0.5 * std::max(double(x) - 26.0, 0.0));
                    const double dyB = (24.0 - 0.5 * std::max(26.0 - double(x), 0.0)) - double(y);
                    const bool inA = (dyA >= -0.5 && dyA <= 3.5);
                    const bool inB = (dyB >= -0.5 && dyB <= 3.5);
                    if (inA || inB) ct.data[(z * ny + y) * nx + x] = 140.0 + 0.3 * double(x);
                }
        save_array(cdir / "ct.npy", ct, "<f4");
        auto angle_at = [](double x, double y) {
            double a = std::atan2(y - (-500.0), x - 26.0) / kTau;
            return a < 0 ? a + 1.0 : a;
        };
        Array w{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0)};
        Array m{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 1.0)};
        for (std::size_t z = 0; z < nz; ++z)
            for (std::size_t y = 0; y < ny; ++y)
                for (std::size_t x = 0; x < nx; ++x)
                    w.data[(z * ny + y) * nx + x] = 2.0 + angle_at(double(x), double(y)) + (double(y) - yGuide(double(x))) / 8.0;
        save_array(cdir / "field.npy", w, "<f4");
        save_array(cdir / "mask.npy", m, "|b1");

        // Separate H/V fibres on left (x<=20) and right (x>=32), NO polyline crossing the contact X=26!
        std::vector<std::pair<std::uint8_t, std::vector<std::array<float, 3>>>> lines;
        auto add_side = [&](int x0, int x1, auto yfn) {
            for (int z = 2; z <= 18; z += 2) {
                std::vector<std::array<float, 3>> hl;
                for (int x = x0; x <= x1; ++x) hl.push_back({float(x), float(yfn(x)), float(z)});
                lines.push_back({1, hl});
            }
            for (int x = x0 + 1; x <= x1 - 1; x += 2) {
                std::vector<std::array<float, 3>> vl;
                for (int z = 2; z <= 18; ++z) vl.push_back({float(x), float(yfn(x)), float(z)});
                lines.push_back({0, vl});
            }
        };
        add_side(2, 20, yA_c);
        add_side(32, 50, yB_c);
        add_side(2, 20, yB_c);
        add_side(32, 50, yA_c);
        // P1-C regression: vertical Z-aligned V-fibre sitting right at the pinch X=26 must NOT
        // falsely act as a longitudinal bridge across the contact!
        {
            std::vector<std::array<float, 3>> vpinch;
            for (int z = 2; z <= 18; ++z) vpinch.push_back({26.0f, 24.0f, float(z)});
            lines.push_back({0, vpinch});
        }
        write_spzfibr1(cdir / "fibres.bin", lines);

        const std::size_t rows = 17, cols = 49;
        Grid g;
        g.xyz = {{rows, cols, 3}, std::vector<double>(rows * cols * 3, 0.0)};
        g.normals = {{rows, cols, 3}, std::vector<double>(rows * cols * 3, 0.0)};
        g.mask = {{rows, cols}, std::vector<double>(rows * cols, 1.0)};
        for (std::size_t r = 0; r < rows; ++r)
            for (std::size_t c = 0; c < cols; ++c) {
                const double x = 2.0 + double(c);
                const double y = yGuide(x);
                const double dydx = yGuide(x + 0.5) - yGuide(x - 0.5);
                const double nlen = std::hypot(dydx, 1.0);
                const std::size_t i = r * cols + c;
                g.xyz.data[3 * i + 0] = x;
                g.xyz.data[3 * i + 1] = y;
                g.xyz.data[3 * i + 2] = 2.0 + double(r);
                g.normals.data[3 * i + 0] = -dydx / nlen;
                g.normals.data[3 * i + 1] = 1.0 / nlen;
                g.normals.data[3 * i + 2] = 0.0;
            }
        const Path tdir = cdir / "tifxyz";
        fs::create_directories(tdir);
        export_tifxyz(tdir, g, Geometry{{0, 0, 0}, {1, 1, 1}}, cdir / "ct.npy", {0.0});
        auto make_manifest = [&](const Path& root, const Path& tdir_in) {
            return Json(Json::Object{
                {"schema", Json(std::string("sprezzatura-joint-atlas-v1"))},
                {"ct", Json(Json::Object{{"path", Json((root / "ct.npy").string())}, {"sha256", Json(artifact_hash(root / "ct.npy"))}})},
                {"field", Json(Json::Object{{"path", Json((root / "field.npy").string())}, {"sha256", Json(artifact_hash(root / "field.npy"))}})},
                {"mask", Json(Json::Object{{"path", Json((root / "mask.npy").string())}, {"sha256", Json(artifact_hash(root / "mask.npy"))}})},
                {"fibres", Json(Json::Object{{"path", Json((root / "fibres.bin").string())}, {"sha256", Json(artifact_hash(root / "fibres.bin"))}})},
                {"grid", parse_json(R"({"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1]})")},
                {"ct_grid", parse_json(R"({"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1]})")},
                {"sheet_step", parse_json("1.0")}, {"pitch_um", parse_json("1.0")},
                {"level", parse_json("1")}, {"turn_end", parse_json("3")},
                {"turn", parse_json(R"({"umbilicus":[[26,-500,0],[26,-500,20]],"h":1,"phase":0.0})")},
                {"grid_shape", parse_json("[17,49]")}, {"covered_pixels", parse_json("833")},
                {"sheets", Json(Json::List{Json(Json::Object{
                    {"tag", Json(std::string("full"))}, {"tifxyz", Json(std::string("tifxyz"))},
                    {"sha256", Json(artifact_hash(tdir_in))}, {"row_range", parse_json("[0,17]")},
                    {"col_range", parse_json("[0,49]")}})})}});
        };
        const Json man = make_manifest(cdir, tdir);
        const Path mpath = cdir / "manifest.json";
        { std::ofstream f(mpath); f << man.dump() << "\n"; }
        const Path d10 = cdir / "v10", d11 = cdir / "v11", d12 = cdir / "v12";
        fs::create_directories(d10); fs::create_directories(d11); fs::create_directories(d12);
        std::string s10, s11, s12;
        {
            fs::current_path(d10);
            std::ostringstream cap; auto* old = std::cout.rdbuf(cap.rdbuf());
            run_joint_track_3d(mpath, true, 80.0, true, 0.02, true);
            std::cout.rdbuf(old); s10 = cap.str();
            std::ofstream(d10 / "tracking.json") << s10;
        }
        {
            fs::current_path(d11);
            std::ostringstream cap; auto* old = std::cout.rdbuf(cap.rdbuf());
            run_joint_ct_surfaces(mpath, 80.0);
            std::cout.rdbuf(old); s11 = cap.str();
            std::ofstream(d11 / "report.json") << s11;
        }
        {
            fs::current_path(d12);
            std::ostringstream cap; auto* old = std::cout.rdbuf(cap.rdbuf());
            run_joint_hybrid(mpath, d10, d11, 0.02);
            std::cout.rdbuf(old); s12 = cap.str();
            std::ofstream(d12 / "report.json") << s12;
        }
        fs::current_path(old_cwd);
        const auto j10 = parse_json(s10), j12 = parse_json(s12);
        const auto code12 = load_array(d12 / "track_code.npy");
        // Verify ZERO rows bridge across the contact X=26 (column 24) in the validated raster!
        std::size_t rows_crossing = 0;
        for (std::size_t r = 0; r < rows; ++r) {
            bool all_live = true;
            for (std::size_t c = 18; c <= 30; ++c)
                if (code12.data[r * cols + c] != 1.0) all_live = false;
            rows_crossing += all_live;
        }
        must(j10.at("contact_vetoes").size_value() > 0 && j10.at("withheld").size_value() > 0,
             "touchgrad contact was not vetoed");
        must(rows_crossing == 0, "touchgrad layer switch still bridged across contact: rows=" + std::to_string(rows_crossing));
        // P1-B regression: exploratory_xyz_um must have NaN wherever exploratory_code != 1 (no leaked coords).
        const auto exp_code = load_array(d12 / "exploratory_code.npy");
        const auto exp_xyz = load_array(d12 / "exploratory_xyz_um.npy");
        for (std::size_t i = 0; i < exp_code.data.size(); ++i) {
            if (exp_code.data[i] != 1.0) {
                must(!std::isfinite(exp_xyz.data[3 * i]), "Leaked non-NaN coordinate in exploratory_xyz_um");
            }
        }
        std::cout << "[PASS] touchgrad counterexample vetoed (incl. V-fibre at pinch): contact_vetoes="
                  << j10.at("contact_vetoes").size_value() << " rows_crossing=" << rows_crossing << "/17\n";

        // P1-07: Tampered track_flat_ct (changed to 0) and NaN in track_flags MUST be rejected by hybrid!
        const Path d10_tamper = cdir / "v10_tamper";
        fs::copy(d10, d10_tamper);
        auto ct_mod = load_array(d10_tamper / "track_flat_ct.npy");
        for (double& v : ct_mod.data) if (std::isfinite(v)) { v = 0.0; break; }
        fs::remove(d10_tamper / "track_flat_ct.npy");
        save_array(d10_tamper / "track_flat_ct.npy", ct_mod, "<f4");
        bool ct_rejected = false;
        const Path d12_t = cdir / "v12_t";
        fs::create_directories(d12_t);
        {
            fs::current_path(d12_t);
            try { run_joint_hybrid(mpath, d10_tamper, d11, 0.02); }
            catch (const std::exception& e) { ct_rejected = std::string(e.what()).find("track_flat_ct") != std::string::npos; }
        }
        fs::current_path(old_cwd);
        must(ct_rejected, "Hybrid accepted tampered track_flat_ct");

        const Path d10_nan = cdir / "v10_nan";
        fs::copy(d10, d10_nan);
        auto fl_mod = load_array(d10_nan / "track_flags.npy");
        fl_mod.data[0] = NAN;
        fs::remove(d10_nan / "track_flags.npy");
        save_array(d10_nan / "track_flags.npy", fl_mod, "<f4");
        bool nan_rejected = false;
        const Path d12_n = cdir / "v12_n";
        fs::create_directories(d12_n);
        {
            fs::current_path(d12_n);
            try { run_joint_hybrid(mpath, d10_nan, d11, 0.02); }
            catch (const std::exception& e) { nan_rejected = std::string(e.what()).find("track_flags") != std::string::npos; }
        }
        fs::current_path(old_cwd);
        must(nan_rejected, "Hybrid accepted NaN in track_flags");
        std::cout << "[PASS] hybrid integrity checks (tampered flat_ct + NaN flags)\n";

        // --- Part B: Positive control — continuous H-fibre polyline bridging contact on Sheet A ---
        // Same touching CT geometry, but guide stays on Sheet A AND continuous H-fibres bridge X=2..50!
        const Path pdir = dir / "touchgrad_bridged_ok";
        fs::create_directories(pdir);
        save_array(pdir / "ct.npy", ct, "<f4");
        Array w_ok{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0)};
        for (std::size_t z = 0; z < nz; ++z)
            for (std::size_t y = 0; y < ny; ++y)
                for (std::size_t x = 0; x < nx; ++x)
                    w_ok.data[(z * ny + y) * nx + x] = 2.0 + angle_at(double(x), double(y)) + (double(y) - yA_c(double(x))) / 8.0;
        save_array(pdir / "field.npy", w_ok, "<f4");
        save_array(pdir / "mask.npy", m, "|b1");
        // P3-10 stronger positive control: V-fibres ONLY on the flanks (x<=20 and x>=32),
        // NO V-fibres inside the contact, ONLY continuous H-fibres bridging X=2..50 on Sheet A!
        std::vector<std::pair<std::uint8_t, std::vector<std::array<float, 3>>>> ok_lines;
        for (int z = 2; z <= 18; z += 2) {
            std::vector<std::array<float, 3>> hl;
            for (int x = 2; x <= 50; ++x) hl.push_back({float(x), float(yA_c(x)), float(z)});
            ok_lines.push_back({1, hl});
        }
        for (int x = 4; x <= 20; x += 2) {
            std::vector<std::array<float, 3>> vl;
            for (int z = 2; z <= 18; ++z) vl.push_back({float(x), float(yA_c(x)), float(z)});
            ok_lines.push_back({0, vl});
        }
        for (int x = 32; x <= 48; x += 2) {
            std::vector<std::array<float, 3>> vl;
            for (int z = 2; z <= 18; ++z) vl.push_back({float(x), float(yA_c(x)), float(z)});
            ok_lines.push_back({0, vl});
        }
        write_spzfibr1(pdir / "fibres.bin", ok_lines);
        Grid g_ok = g;
        // Parameterize Sheet A by unit arc length so edge stretch stays 1.00 across the bend at X=26.
        std::vector<double> x_arc(cols);
        x_arc[0] = 2.0;
        for (std::size_t c = 1; c < cols; ++c) {
            const double xp = x_arc[c - 1];
            const double slope = (xp >= 26.0) ? 0.5 : 0.0;
            x_arc[c] = xp + 1.0 / std::hypot(1.0, slope);
        }
        for (std::size_t r = 0; r < rows; ++r)
            for (std::size_t c = 0; c < cols; ++c) {
                const double x = x_arc[c];
                const double y = yA_c(x);
                const double dydx = yA_c(x + 0.5) - yA_c(x - 0.5);
                const double nlen = std::hypot(dydx, 1.0);
                const std::size_t i = r * cols + c;
                g_ok.xyz.data[3 * i + 0] = x;
                g_ok.xyz.data[3 * i + 1] = y;
                g_ok.xyz.data[3 * i + 2] = 2.0 + double(r);
                g_ok.normals.data[3 * i + 0] = -dydx / nlen;
                g_ok.normals.data[3 * i + 1] = 1.0 / nlen;
                g_ok.normals.data[3 * i + 2] = 0.0;
            }
        const Path tdir_ok = pdir / "tifxyz";
        fs::create_directories(tdir_ok);
        export_tifxyz(tdir_ok, g_ok, Geometry{{0, 0, 0}, {1, 1, 1}}, pdir / "ct.npy", {0.0});
        const Json man_ok = make_manifest(pdir, tdir_ok);
        const Path mpath_ok = pdir / "manifest.json";
        { std::ofstream f(mpath_ok); f << man_ok.dump() << "\n"; }
        const Path d10_ok = pdir / "v10";
        fs::create_directories(d10_ok);
        std::string s10_ok;
        {
            fs::current_path(d10_ok);
            std::ostringstream cap; auto* old = std::cout.rdbuf(cap.rdbuf());
            run_joint_track_3d(mpath_ok, true, 80.0, true, 0.02, true);
            std::cout.rdbuf(old); s10_ok = cap.str();
        }
        fs::current_path(old_cwd);
        const auto j10_ok = parse_json(s10_ok);
        const auto code_ok = load_array(d10_ok / "track_code.npy");
        std::size_t ok_crossing = 0;
        for (std::size_t r = 0; r < rows; ++r) {
            bool all_live = true;
            for (std::size_t c = 18; c <= 30; ++c)
                if (code_ok.data[r * cols + c] != 1.0) all_live = false;
            ok_crossing += all_live;
        }
        must(j10_ok.at("tracked").size_value() > 700 && j10_ok.at("contact_vetoes").size_value() == 0 &&
                 ok_crossing == rows,
             "Continuous fibre-bridged positive control failed: tracked=" +
                 std::to_string(j10_ok.at("tracked").size_value()) +
                 " vetoes=" + std::to_string(j10_ok.at("contact_vetoes").size_value()) +
                 " crossing=" + std::to_string(ok_crossing));
        std::cout << "[PASS] positive control (bridged continuous sheet preserved): tracked="
                  << j10_ok.at("tracked").size_value() << "/833 crossing=" << ok_crossing << "/17 vetoes=0\n";

        // --- Part C: Gradual cumulative winding-residual drift detection (Criterion 6) ---
        // Single flat sheet, anchors ONLY at left (x<=8) and right (x>=42), NO bridging fibre.
        // Winding residual creeps linearly from -0.20 to +0.20 across x=10..40 (0.013 turns/step << 0.25!).
        const Path ddir = dir / "gradual_drift";
        fs::create_directories(ddir);
        Array ct_d{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0)};
        Array w_d{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0)};
        for (std::size_t z = 0; z < nz; ++z)
            for (std::size_t y = 0; y < ny; ++y)
                for (std::size_t x = 0; x < nx; ++x) {
                    if (y >= 22 && y <= 26) ct_d.data[(z * ny + y) * nx + x] = 150.0;
                    const double frac = std::clamp((double(x) - 10.0) / 30.0, 0.0, 1.0);
                    const double drift = -0.22 + 0.44 * frac;
                    w_d.data[(z * ny + y) * nx + x] = 2.0 + angle_at(double(x), double(y)) + drift + (double(y) - 24.0) / 10.0;
                }
        save_array(ddir / "ct.npy", ct_d, "<f4");
        save_array(ddir / "field.npy", w_d, "<f4");
        save_array(ddir / "mask.npy", m, "|b1");
        std::vector<std::pair<std::uint8_t, std::vector<std::array<float, 3>>>> d_lines;
        auto add_flat = [&](int x0, int x1) {
            for (int z = 2; z <= 18; z += 2) {
                std::vector<std::array<float, 3>> hl;
                for (int x = x0; x <= x1; ++x) hl.push_back({float(x), 24.0f, float(z)});
                d_lines.push_back({1, hl});
            }
            for (int x = x0 + 1; x <= x1 - 1; x += 2) {
                std::vector<std::array<float, 3>> vl;
                for (int z = 2; z <= 18; ++z) vl.push_back({float(x), 24.0f, float(z)});
                d_lines.push_back({0, vl});
            }
        };
        add_flat(2, 8);
        add_flat(42, 50);
        write_spzfibr1(ddir / "fibres.bin", d_lines);
        Grid g_d = g;
        for (std::size_t r = 0; r < rows; ++r)
            for (std::size_t c = 0; c < cols; ++c) {
                const std::size_t i = r * cols + c;
                g_d.xyz.data[3 * i + 0] = 2.0 + double(c);
                g_d.xyz.data[3 * i + 1] = 24.0;
                g_d.xyz.data[3 * i + 2] = 2.0 + double(r);
                g_d.normals.data[3 * i + 0] = 0.0;
                g_d.normals.data[3 * i + 1] = 1.0;
                g_d.normals.data[3 * i + 2] = 0.0;
            }
        const Path tdir_d = ddir / "tifxyz";
        fs::create_directories(tdir_d);
        export_tifxyz(tdir_d, g_d, Geometry{{0, 0, 0}, {1, 1, 1}}, ddir / "ct.npy", {0.0});
        const Json man_d = make_manifest(ddir, tdir_d);
        const Path mpath_d = ddir / "manifest.json";
        { std::ofstream f(mpath_d); f << man_d.dump() << "\n"; }
        const Path d10_d = ddir / "v10";
        fs::create_directories(d10_d);
        std::string s10_d;
        {
            fs::current_path(d10_d);
            std::ostringstream cap; auto* old = std::cout.rdbuf(cap.rdbuf());
            run_joint_track_3d(mpath_d, true, 80.0, true, 0.02, true);
            std::cout.rdbuf(old); s10_d = cap.str();
        }
        fs::current_path(old_cwd);
        const auto j10_d = parse_json(s10_d);
        must(j10_d.at("gradual_drift_vetoes").size_value() > 0, "Gradual 0.40-turn cumulative drift escaped detection");
        std::cout << "[PASS] gradual cumulative drift vetoed: drift_vetoes="
                  << j10_d.at("gradual_drift_vetoes").size_value() << "\n";
    }
}

void test_sheet_lock_decoupled_and_border_weight_sweep(const Path& dir) {
    // P1-03: sheet_lock with max_shift_sheets=0.005 on 8.64 um CT must STILL measure CT profiles (ct_lock_active=true)
    // while strictly clamping realized displacement to <= 0.005 sheets!
    const std::size_t nz = 12, ny = 24, nx = 24;
    const double sp = 8.64; // PHerc1447 voxel pitch!
    Array field{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0)};
    Array mask{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 1.0)};
    Array ct{{nz, ny, nx}, std::vector<double>(nz * ny * nx, 0.0)};
    // Sheet spacing = 100 um -> 1 sheet = 100 um. Put W = y_um / 100.0, peak CT at y_um = 102.0 (2 um off W=1.0).
    for (std::size_t z = 0; z < nz; ++z)
        for (std::size_t y = 0; y < ny; ++y)
            for (std::size_t x = 0; x < nx; ++x) {
                const double y_um = double(y) * sp;
                field.data[(z * ny + y) * nx + x] = y_um / 100.0;
                const double d = y_um - 102.0;
                ct.data[(z * ny + y) * nx + x] = 50.0 + 150.0 * std::exp(-(d * d) / (2.0 * 14.0 * 14.0));
            }
    const Geometry geo{{0, 0, 0}, {sp, sp, sp}};
    auto ext = extract_surface_nets(field, mask, geo, 1.0);
    SheetEvidence ev;
    ev.ct = &ct;
    ev.ct_geometry = geo;
    SheetLockOptions slo;
    slo.enabled = true;
    slo.max_shift_sheets = 0.005; // 0.5 um clamp << 4.32 um sampling step!
    const auto rep = lock_mesh_to_sheet(ext.mesh, ext.normals, field, geo, 1.0, ev, slo);
    must(rep.ct_profiles_attempted > 0 && rep.ct_profiles_measured > 0 && rep.ct_lock_active,
         "sheet_lock remained inactive at max_shift_sheets=0.005");
    must(rep.vertices_ct_locked > 0, "sheet_lock found 0 CT peaks at 0.005 turns");
    must(rep.max_abs_delta_sheets <= 0.005 + 1e-6, "sheet_lock exceeded 0.005 turns clamp");
    std::cout << "[PASS] sheet_lock decoupled at 0.005 turns: measured=" << rep.ct_profiles_measured
              << "/" << rep.ct_profiles_attempted << " locked=" << rep.vertices_ct_locked
              << " max_delta_sheets=" << rep.max_abs_delta_sheets << "\n";

    // P1-1: Empirical BORDER_WEIGHT sweep (0, 1, 4, 16, 64) on 20-deg skewed papyrus crossing +X!
    Mesh mesh;
    const std::size_t nu = 40, nv = 20;
    const double R = 100.0;
    for (std::size_t j = 0; j < nv; ++j)
        for (std::size_t i = 0; i < nu; ++i) {
            const double ang = -0.3 + 0.6 * double(i) / double(nu - 1);
            mesh.vertices.push_back({R * std::cos(ang), R * std::sin(ang), 5.0 * double(j)});
        }
    for (std::size_t j = 0; j + 1 < nv; ++j)
        for (std::size_t i = 0; i + 1 < nu; ++i) {
            const std::size_t a = j * nu + i;
            mesh.faces.push_back({a, a + 1, a + nu + 1});
            mesh.faces.push_back({a, a + nu + 1, a + nu});
        }
    std::vector<Vec> normals(mesh.vertices.size());
    for (std::size_t k = 0; k < mesh.vertices.size(); ++k) {
        const double len = std::hypot(mesh.vertices[k][0], mesh.vertices[k][1]);
        normals[k] = {mesh.vertices[k][0] / len, mesh.vertices[k][1] / len, 0.0};
    }
    const double skew = 20.0 * std::numbers::pi / 180.0;
    std::vector<FibrePolyline> fibres;
    for (int k = 0; k < 25; ++k) {
        const double ang0 = -0.25 + 0.5 * double(k) / 24.0;
        const double z0 = 2.0 + 90.0 * double(k) / 24.0;
        FibrePolyline vf, hf;
        vf.family = 0; hf.family = 1;
        for (int s = 0; s < 10; ++s) {
            const double ds = 4.0 * double(s);
            vf.points_um.push_back({R * std::cos(ang0 + (ds * std::sin(skew)) / R),
                                    R * std::sin(ang0 + (ds * std::sin(skew)) / R), 10.0 + ds * std::cos(skew)});
            hf.points_um.push_back({R * std::cos(-0.25 + (ds * std::cos(skew)) / R),
                                    R * std::sin(-0.25 + (ds * std::cos(skew)) / R), z0 - ds * std::sin(skew)});
        }
        fibres.push_back(std::move(vf));
        fibres.push_back(std::move(hf));
    }
    std::cout << "[SWEEP] BORDER_WEIGHT on 20-deg skewed papyrus crossing +X:\n";
    for (double bw : {0.0, 1.0, 4.0, 16.0, 64.0}) {
        FibreAlignOptions fa;
        fa.align_weight = 0.25;
        fa.adaptive_hv = true;
        fa.border_weight = bw;
        fa.umbilicus = {{0, 0, 0}, {0, 0, 100}};
        fa.fibre_search_radius_um = 25.0;
        Mesh m = mesh;
        const auto r = flatten_fibre_aligned(m, normals, fa, fibres);
        std::cout << "  bw=" << std::setw(2) << bw << ": stretch_p95=" << r.stretch_p95
                  << " stretch_max=" << r.stretch_max
                  << " frame_angle_p95=" << r.frame_angle_deg_p95 << " deg"
                  << " stop=" << r.stop_reason << " converged=" << r.converged << "\n";
        must(r.flipped_faces == 0 && r.frame_angle_deg_p95 < 1.0 && r.stretch_p95 < 0.01,
             "BORDER_WEIGHT degraded skewed fibre alignment");
    }

    // P1-06: jump_guard_turns vetoes cells with >0.5 turn jump without requiring require_mask=true,
    // while keeping smooth faces on the non-jump half intact!
    Array jf = field;
    for (std::size_t z = 0; z < nz; ++z)
        for (std::size_t y = 12; y < ny; ++y)
            for (std::size_t x = 12; x < nx; ++x)
                jf.data[(z * ny + y) * nx + x] += 1.0; // 1-turn discontinuity on x>=12, y=11..12!
    SurfaceNetsOptions sn_no_guard, sn_guard;
    sn_no_guard.require_mask = false;
    sn_guard.require_mask = false;
    sn_guard.jump_guard_turns = 0.5;
    const auto m_un = extract_surface_nets(jf, mask, geo, 1.5, sn_no_guard);
    const auto m_gd = extract_surface_nets(jf, mask, geo, 1.5, sn_guard);
    must(m_un.mesh.faces.size() > m_gd.mesh.faces.size() && m_gd.mesh.faces.size() > 0,
         "jump_guard_turns failed to selectively veto 1-turn jump cells");
    std::cout << "[PASS] jump_guard_turns selectively vetoed jump cells (" << m_un.mesh.faces.size()
              << " -> " << m_gd.mesh.faces.size() << " faces)\n";

    // P1-02 & Criterion 7: Post-tracking cut evaluator requires ONE connected triangulated component
    // bridging ALL turn joins; disconnected components covering join 1 and join 2 separately -> NO_VALID_CUT!
    {
        const Json ax_meta = parse_json(R"({
            "level": 1, "turn_end": 3, "pitch_um": 1.0,
            "turn": {"umbilicus": [[0,0,0],[0,0,10]], "h": 1, "phase": 0.0}
        })");
        // Parameterize 3-turn Archimedes spiral by unit arc length (step = 1.000 == pitch_um).
        std::vector<double> turn_col;
        double cur_turn = 1.0;
        while (cur_turn < 3.92) {
            turn_col.push_back(cur_turn);
            const double rad = 10.0 + 2.0 * cur_turn;
            const double ds_dturn = std::hypot(2.0, kTau * rad);
            cur_turn += 1.0 / ds_dturn;
        }
        const std::size_t r_cnt = 5, c_cnt = turn_col.size();
        Array xyz{{r_cnt, c_cnt, 3}, std::vector<double>(r_cnt * c_cnt * 3, 0.0)};
        Array code{{r_cnt, c_cnt}, std::vector<double>(r_cnt * c_cnt, 1.0)};
        Array owner{{r_cnt, c_cnt}, std::vector<double>(r_cnt * c_cnt, 1.0)};
        std::size_t mid_turn2_col = c_cnt / 2;
        for (std::size_t r = 0; r < r_cnt; ++r)
            for (std::size_t c = 0; c < c_cnt; ++c) {
                const double turns = turn_col[c];
                const double theta = turns * kTau;
                const double rad = 10.0 + 2.0 * turns;
                const std::size_t idx = r * c_cnt + c;
                xyz.data[3 * idx + 0] = rad * std::cos(theta);
                xyz.data[3 * idx + 1] = rad * std::sin(theta);
                xyz.data[3 * idx + 2] = double(r);
                owner.data[idx] = std::floor(turns);
                if (r == 0 && turns >= 2.48 && turns <= 2.52) mid_turn2_col = c;
            }
        // Continuous 3-turn sheet -> must find a valid cut bridged by 1 component!
        const auto ok_cut = turn_cut::evaluate_on_final_mask(ax_meta, xyz, code, owner);
        must(ok_cut.has_valid_cut && ok_cut.single_component_bridges_all && ok_cut.spanning_components >= 1,
             "Expected valid post-tracking cut on continuous 3-turn spiral");

        // Break rows 1..4 in turn 2 leaving ONLY 1 row grazing across -> P1-E requires >=2 rows
        // within the SAME spanning component, so a 1-row graze must still return NO_VALID_CUT!
        for (std::size_t r = 1; r < r_cnt; ++r)
            for (std::size_t c = mid_turn2_col - 3; c <= mid_turn2_col + 3; ++c) code.data[r * c_cnt + c] = 9.0;
        const auto graze_cut = turn_cut::evaluate_on_final_mask(ax_meta, xyz, code, owner);
        must(!graze_cut.has_valid_cut, "Post-tracking cut accepted a 1-row single-component graze");

        // Break row 0 as well (fully disconnected components) -> NO_VALID_CUT!
        for (std::size_t c = mid_turn2_col - 3; c <= mid_turn2_col + 3; ++c) code.data[c] = 9.0;
        const auto bad_cut = turn_cut::evaluate_on_final_mask(ax_meta, xyz, code, owner);
        must(!bad_cut.has_valid_cut && !bad_cut.single_component_bridges_all && bad_cut.spanning_components == 0,
             "Post-tracking cut failed to return NO_VALID_CUT when joins lie in disconnected components");
        std::cout << "[PASS] post-tracking cut evaluator: continuous=" << ok_cut.selected_angle
                  << " deg (spanning=" << ok_cut.spanning_components
                  << "), 1-row-graze=NO_VALID_CUT, disconnected=NO_VALID_CUT\n";
    }
    (void)dir;
}

void test_remote_zarr_streaming_extract_sheet(const Path& dir) {
    // End-to-end streaming extract_sheet over remote HuggingFace Zarr v3 field+mask + S3 Zarr v2 CT
    // with z_band_planes background prefetch, sparse 404 chunks, sheet_lock, export_tifxyz, and
    // offline cache-only replay (0 network calls on second run!).
    const Path rdir = dir / "remote_stream";
    fs::create_directories(rdir);
    const std::size_t nz = 18, ny = 16, nx = 16;
    const std::size_t cz = 6, cy = 8, cx = 8;

    const std::string field_meta =
        R"({"zarr_format":3,"node_type":"array","shape":[18,16,16],)"
        R"("chunk_grid":{"name":"regular","configuration":{"chunk_shape":[6,8,8]}},)"
        R"("chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},)"
        R"("data_type":"float32","fill_value":0.0,)"
        R"("codecs":[{"name":"bytes","configuration":{"endian":"little"}}]})";
    const std::string mask_meta =
        R"({"zarr_format":3,"node_type":"array","shape":[18,16,16],)"
        R"("chunk_grid":{"name":"regular","configuration":{"chunk_shape":[6,8,8]}},)"
        R"("chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},)"
        R"("data_type":"uint8","fill_value":0,)"
        R"("codecs":[{"name":"bytes"}]})";
    const std::string ct_meta =
        R"({"zarr_format":2,"shape":[18,16,16],"chunks":[6,8,8],"dtype":"|u1",)"
        R"("order":"C","filters":null,"compressor":null,"fill_value":0})";

    std::map<std::string, std::string> remote_objects;
    const std::string field_url =
        "https://huggingface.co/datasets/LimeGS/PHerc.1447-winding-field/resolve/main/wsm_fibres/field_wsm_fibres.zarr/";
    const std::string mask_url =
        "https://huggingface.co/datasets/LimeGS/PHerc.1447-winding-field/resolve/main/wsm_fibres/observed.zarr/";
    const std::string ct_url =
        "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1447/volumes/test.zarr/0/";
    remote_objects[field_url + "zarr.json"] = field_meta;
    remote_objects[mask_url + "zarr.json"] = mask_meta;
    remote_objects[ct_url + ".zarray"] = ct_meta;

    for (std::size_t bz = 0; bz < nz / cz; ++bz)
        for (std::size_t by = 0; by < ny / cy; ++by)
            for (std::size_t bx = 0; bx < nx / cx; ++bx) {
                std::string fbuf(cz * cy * cx * sizeof(float), '\0');
                std::string mbuf(cz * cy * cx, '\0');
                std::string cbuf(cz * cy * cx, '\0');
                for (std::size_t lz = 0; lz < cz; ++lz)
                    for (std::size_t ly = 0; ly < cy; ++ly)
                        for (std::size_t lx = 0; lx < cx; ++lx) {
                            const std::size_t y = by * cy + ly;
                            const std::size_t idx = (lz * cy + ly) * cx + lx;
                            const float wv = static_cast<float>(y) / 4.0f; // level 2.0 -> y = 8.0
                            std::memcpy(fbuf.data() + idx * sizeof(float), &wv, sizeof(float));
                            mbuf[idx] = 1;
                            const double dy = static_cast<double>(y) - 8.2;
                            const double iv = 40.0 + 180.0 * std::exp(-(dy * dy) / 6.0);
                            cbuf[idx] = static_cast<char>(static_cast<unsigned char>(std::clamp(iv, 0.0, 255.0)));
                        }
                const std::string k3 = "c/" + std::to_string(bz) + "/" + std::to_string(by) + "/" + std::to_string(bx);
                const std::string k2 = std::to_string(bz) + "." + std::to_string(by) + "." + std::to_string(bx);
                remote_objects[field_url + k3] = std::move(fbuf);
                // Omit one unused corner chunk in mask to exercise sparse 404 fill!
                if (!(bz == 0 && by == 0 && bx == 0)) remote_objects[mask_url + k3] = std::move(mbuf);
                remote_objects[ct_url + k2] = std::move(cbuf);
            }

    std::atomic<std::size_t> total_fetches{0};
    const detail::StatusBatchTransport transport =
        [&](const std::vector<detail::FetchRequest>& reqs, const detail::StatusBatchSink& sink) {
            for (const auto& r : reqs) {
                ++total_fetches;
                const auto it = remote_objects.find(r.url);
                if (it == remote_objects.end()) sink(r.key, detail::FetchResponse{404, {}});
                else sink(r.key, detail::FetchResponse{200, it->second});
            }
        };

    const Path cfg_path = rdir / "extract_remote.json";
    {
        std::ofstream f(cfg_path);
        f << R"({
            "schema": "sprezzatura-sheet-extract-v1",
            "cache_dir": "zarr_cache",
            "online": true,
            "field": {"url": "https://huggingface.co/datasets/LimeGS/PHerc.1447-winding-field/resolve/main/wsm_fibres/field_wsm_fibres.zarr"},
            "mask": {"url": "https://huggingface.co/datasets/LimeGS/PHerc.1447-winding-field/resolve/main/wsm_fibres/observed.zarr"},
            "ct": {"url": "s3://vesuvius-challenge-open-data/PHerc1447/volumes/test.zarr/0"},
            "grid": {"origin_xyz": [0, 0, 0], "spacing_xyz": [10, 10, 10]},
            "ct_grid": {"origin_xyz": [0, 0, 0], "spacing_xyz": [10, 10, 10]},
            "sheet_step": 1.0,
            "level": 2.0,
            "pitch_um": 10.0,
            "offsets_um": [0.0],
            "z_band_planes": 10,
            "z_overlap_planes": 4,
            "sheet_lock": {"enabled": true, "max_shift_sheets": 0.2, "pixel_lock": false}
        })";
    }
    const Path out1 = rdir / "out_online";
    const std::string rep1_s = detail::extract_sheet_with_transport(cfg_path, out1, transport);
    const Json rep1 = parse_json(rep1_s);
    must(rep1.at("status").str() == "COMPLETE", "Remote streaming extract_sheet did not complete");
    must(rep1.at("covered_pixels").size_value() > 50, "Remote streaming extract_sheet produced empty grid");
    must(rep1.at("z_bands").array().size() == 3, "Expected 3 Z bands for 18 planes (band=10, overlap=4)");
    must(rep1.at("remote_sources").at("field").at("format").str() == "v3" &&
             rep1.at("remote_sources").at("ct").at("format").str() == "v2" &&
             rep1.at("remote_sources").at("mask").at("chunks_absent").size_value() == 1,
         "Unexpected remote_sources provenance in SHEET-EXTRACT.json");
    must(fs::exists(out1 / "tifxyz" / "layers" / "0000.tif"), "Remote streaming extract_sheet missing TIFXYZ layer");
    const std::size_t online_fetches = total_fetches.load();
    must(online_fetches > 10, "Expected remote chunks to be downloaded on first run");

    // Second run with online=false (strict offline cache replay!) must succeed with ZERO network calls!
    const Path cfg_off = rdir / "extract_offline.json";
    {
        std::ofstream f(cfg_off);
        f << R"({
            "schema": "sprezzatura-sheet-extract-v1",
            "cache_dir": "zarr_cache",
            "online": false,
            "field": {"url": "https://huggingface.co/datasets/LimeGS/PHerc.1447-winding-field/resolve/main/wsm_fibres/field_wsm_fibres.zarr"},
            "mask": {"url": "https://huggingface.co/datasets/LimeGS/PHerc.1447-winding-field/resolve/main/wsm_fibres/observed.zarr"},
            "ct": {"url": "s3://vesuvius-challenge-open-data/PHerc1447/volumes/test.zarr/0"},
            "grid": {"origin_xyz": [0, 0, 0], "spacing_xyz": [10, 10, 10]},
            "ct_grid": {"origin_xyz": [0, 0, 0], "spacing_xyz": [10, 10, 10]},
            "sheet_step": 1.0,
            "level": 2.0,
            "pitch_um": 10.0,
            "offsets_um": [0.0],
            "z_band_planes": 10,
            "z_overlap_planes": 4,
            "sheet_lock": {"enabled": true, "max_shift_sheets": 0.2, "pixel_lock": false}
        })";
    }
    const Path out2 = rdir / "out_offline";
    const std::string rep2_s = extract_sheet(cfg_off, out2);
    const Json rep2 = parse_json(rep2_s);
    must(rep2.at("covered_pixels").size_value() == rep1.at("covered_pixels").size_value() &&
             rep2.at("remote_sources").at("field").at("chunks_downloaded").size_value() == 0 &&
             rep2.at("remote_sources").at("ct").at("chunks_downloaded").size_value() == 0 &&
             rep2.at("remote_sources").at("field").at("chunks_hit").size_value() > 0,
         "Offline cached extract_sheet did not reuse local disk cache cleanly");
    std::cout << "[PASS] remote Zarr v3/v2 streaming + band prefetch + offline cache replay ("
              << online_fetches << " -> 0 network fetches)\n";
}

} // namespace

int main() {
    const Path dir = fs::temp_directory_path() / "wf_multi_turn_regression";
    fs::remove_all(dir);
    fs::create_directories(dir);
    std::cout << std::fixed << std::setprecision(4);
    test_dda_material_long_segments(dir);
    test_ct_project_sloped_and_air(dir);
    test_turn_cut_bend_and_cross_tile_contacts(dir);
    test_filament_support_and_collinear_hv_and_support_class(dir);
    test_paired_single_noisy_anchor(dir);
    test_contact_counterexamples_and_touchgrad_and_hybrid_integrity(dir);
    test_sheet_lock_decoupled_and_border_weight_sweep(dir);
    test_remote_zarr_streaming_extract_sheet(dir);
    fs::remove_all(dir);
    std::cout << "ALL workflow-multi_turn REGRESSION TESTS PASSED.\n";
    return 0;
}
