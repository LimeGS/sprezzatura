#include "wf/arrays.hpp"
#include "wf/mesh.hpp"
#include "wf/slabs.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

using namespace wf::flow;

namespace {
constexpr auto nan_value = std::numeric_limits<double>::quiet_NaN();

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void near(double actual, double expected, double tol = 1e-8) {
    check(std::isfinite(actual) && std::abs(actual-expected) <= tol, "coordinate mismatch");
}

template <typename F>
void rejects(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid mesh or raster request accepted");
}

Mesh square() {
    return {{{0,0,0},{2,0,0},{2,2,0},{0,2,0}},{{0,1,2},{0,2,3}},{{0,0},{2,0},{2,2},{0,2}}};
}

double distance(const Vec& a, const Vec& b) {
    return std::hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2]);
}

void check_lengths(const Mesh& m) {
    check(m.vertices.size() == m.uv.size(),"missing UVs");
    for (const auto& f : m.faces) {
        for (int i = 0; i < 3; ++i) {
            const auto a = f[i], b = f[(i+1)%3];
            near(std::hypot(m.uv[a][0]-m.uv[b][0],m.uv[a][1]-m.uv[b][1]),
                 distance(m.vertices[a],m.vertices[b]));
        }
    }
}

void jump_guards() {
    const Geometry geometry{{0,0,0},{1,1,1}};
    Array smooth{{4,5,5},{}}, jump{{4,5,5},{}};
    for (int z = 0; z < 4; ++z)
        for (int y = 0; y < 5; ++y)
            for (int x = 0; x < 5; ++x) {
                smooth.data.push_back(x);
                jump.data.push_back(x <= 2 ? x : x + 5);
            }
    std::size_t cut = 99;
    const auto kept = guard_jumps(smooth, {}, 2.0, &cut);
    check(cut == 0 && kept.shape == smooth.shape &&
          std::all_of(kept.data.begin(), kept.data.end(), [](double v) { return v == 1.0; }),
          "jump guard changed a smooth field");
    const auto guarded = guard_jumps(jump, {}, 2.0, &cut);
    check(cut == 40, "jump guard missed the jump cell");
    for (std::size_t k = 0; k < guarded.data.size(); ++k) {
        const auto x = k % 5;
        check(guarded.data[k] == ((x == 2 || x == 3) ? 0.0 : 1.0), "jump guard cleared the wrong nodes");
    }
    const Mesh bridged = extract_mesh(jump, {}, geometry, 4.0);
    check(!bridged.faces.empty(), "jump fixture has no bridge");
    const Mesh clean = extract_mesh(jump, guarded, geometry, 0.5);
    check(!clean.faces.empty(), "jump guard removed the clean sheet");
    for (const auto& p : clean.vertices) check(p[0] < 2, "guarded mesh crosses the jump cell");
    check(extract_mesh(jump, guarded, geometry, 0.5).vertices == extract_mesh(jump, {}, geometry, 0.5).vertices,
          "jump guard changed a clean sheet");
    rejects([&] { guard_jumps(jump, {}, 0.0); });
    rejects([&] { guard_jumps(jump, Array{{2,2,2},std::vector<double>(8,1.0)}, 1.0); });
}

void surface_cell_guards_and_stretch() {
    const Geometry geometry{{0,0,0},{1,1,1}};
    Array smooth{{4,5,6},{}}, jump{{4,5,6},{}}, target{{4,5,6,3},{}};
    for (int z = 0; z < 4; ++z)
        for (int y = 0; y < 5; ++y)
            for (int x = 0; x < 6; ++x) {
                smooth.data.push_back(double(x));
                jump.data.push_back(x <= 1 ? double(x) : double(x) + 5.0);
                // x == 2, 3 orthogonal; x == 4, 5 flipped relative to (+1, 0, 0).
                if (x == 4 || x == 5) target.data.insert(target.data.end(), {-1.0, 0.0, 0.0});
                else target.data.insert(target.data.end(), {1.0, 0.0, 0.0});
            }
    std::size_t cut = 0;
    const auto cos_only = guard_surface_cells(smooth, {}, geometry, 0.0, target, 0.5, &cut);
    check(cut == 40, "normal cosine guard missed flipped cell");
    for (std::size_t k = 0; k < cos_only.data.size(); ++k) {
        const auto x = k % 6;
        check(cos_only.data[k] == ((x == 4 || x == 5) ? 0.0 : 1.0),
              "normal cosine guard cleared wrong nodes");
    }
    const auto both = guard_surface_cells(jump, {}, geometry, 2.0, target, 0.5, &cut);
    check(cut == 80, "combined surface guard count mismatch");
    for (std::size_t k = 0; k < both.data.size(); ++k) {
        const auto x = k % 6;
        check(both.data[k] == (x == 0 || x == 3 ? 1.0 : 0.0), "combined surface guard wrong nodes");
    }
    Array aligned{{4,5,6,3},{}};
    for (std::size_t i = 0; i < 4 * 5 * 6; ++i) aligned.data.insert(aligned.data.end(), {1.0, 0.0, 0.0});
    (void)guard_surface_cells(smooth, {}, geometry, 0.0, aligned, 0.5, &cut);
    check(cut == 0, "surface guard excised aligned field");

    rejects([&] { guard_surface_cells(smooth, {}, geometry, 0.0, aligned, std::nullopt); });
    rejects([&] { guard_surface_cells(smooth, {}, geometry, 0.0, aligned, 1.1); });
    rejects([&] { guard_surface_cells(smooth, {}, geometry, 0.0, Array{{4,5,6},std::vector<double>(120, 1.0)}, 0.5); });

    const auto flat_s = lscm_face_stretch(square());
    check(flat_s.size() == 2 && *std::max_element(flat_s.begin(), flat_s.end()) < 1e-8,
          "planar stretch nonzero");
    const Mesh tent{
        {{0,0,0},{2,0,0},{2,2,0},{0,2,0},{1,1,3}},
        {{0,1,4},{1,2,4},{2,3,4},{3,0,4}},
        {}
    };
    const auto tent_s = lscm_face_stretch(tent);
    check(tent_s.size() == 4 && *std::max_element(tent_s.begin(), tent_s.end()) > 0.2,
          "curved tent stretch too small");
    const Mesh multi{{{0,0,0},{1,0,0},{0,1,0},{3,0,0},{4,0,0},{3,1,0}}, {{0,1,2},{3,4,5}}, {}};
    rejects([&] { (void)lscm_face_stretch(multi); });
}

void planes() {
    const Geometry geometry{{10,-20,32},{2,3,4}};
    Array field{{4,5,3},{}};
    for (int z = 0; z < 4; ++z)
        for (int y = 0; y < 5; ++y)
            for (int x = 0; x < 3; ++x) field.data.push_back(x);
    for (double level : {0.0,0.25,1.0,1.5}) {
        Mesh m = extract_mesh(field,{},geometry,level);
        double area = 0;
        for (const auto& p : m.vertices) near(p[0],10+2*level);
        for (const auto& f : m.faces) {
            const auto &a = m.vertices[f[0]], &b = m.vertices[f[1]], &c = m.vertices[f[2]];
            const double signed_area = (b[1]-a[1])*(c[2]-a[2])-(b[2]-a[2])*(c[1]-a[1]);
            check(signed_area > 0,"plane points downhill");
            area += signed_area/2;
        }
        near(area,144);
        flatten(m);
        check_lengths(m);
        const Grid g = rasterize(m,13,13);
        check(g.mask.data.size() == 169,"canvas dimensions");
        for (std::size_t i = 0; i < g.mask.data.size(); ++i) {
            near(g.mask.data[i],1);
            near(g.xyz.data[3*i],10+2*level);
            near(g.xyz.data[3*i+1],-20.0+static_cast<double>(i%13));
            near(g.xyz.data[3*i+2],32.0+static_cast<double>(i/13));
            near(g.normals.data[3*i],1);
        }
    }
    for (std::size_t i = 0; i < field.data.size(); ++i)
        field.data[i] = 0.25*(i%3) + 0.125*((i/3)%5) - 0.5*(i/15);
    const auto oblique = extract_mesh(field,{},geometry,-0.179);
    for (const auto& p : oblique.vertices)
        near((p[0]-10)/8+(p[1]+20)/24-(p[2]-32)/8,-0.179);
    auto copy = oblique;
    flatten(copy);
    check_lengths(copy);

    Array mask{field.shape,std::vector<double>(field.data.size(),1)};
    for (std::size_t i = 0; i < field.data.size(); ++i) {
        field.data[i] = i%3;
        if ((i/3)%5 == 2) {
            mask.data[i] = 0;
            field.data[i] = nan_value;
        }
    }
    auto split = extract_mesh(field,mask,geometry,0.5);
    for (const auto& p : split.vertices)
        check(p[1] <= -17 || p[1] >= -11, "unsupported cell filled");
    flatten(split);
    check_lengths(split);
    rejects([&]{ extract_mesh(field,{},geometry,0.5); });
    rejects([&]{ extract_mesh(field,mask,geometry,5); });
    rejects([&]{ extract_mesh(field,mask,geometry,nan_value); });
    rejects([&]{ extract_mesh(field,mask,{{0,0,0},{1,0,1}},0.5); });
    mask.data[0] = 2;
    rejects([&]{ extract_mesh(field,mask,geometry,0.5); });
    mask.data.pop_back();
    rejects([&]{ extract_mesh(field,mask,geometry,0.5); });
    field.shape[2] = std::numeric_limits<std::size_t>::max();
    rejects([&]{ extract_mesh(field,{},geometry,0.5); });
}

void cylinder() {
    // A flat projection of this open half cylinder cannot recover width.
    Mesh m;
    for (unsigned i = 0; i <= 24; ++i) {
        const double angle = std::acos(-1.0)*i/24;
        for (unsigned j = 0; j <= 5; ++j) {
            m.vertices.push_back({3*std::cos(angle),3*std::sin(angle),j*0.7});
            if (!i || !j) continue;
            const auto k = m.vertices.size()-1;
            m.faces.push_back({k-7,k-1,k});
            m.faces.push_back({k-7,k,k-6});
        }
    }
    flatten(m);
    check_lengths(m);
    const auto a = m.uv[0], b = m.uv[144];
    near(std::hypot(a[0]-b[0],a[1]-b[1]),24*6*std::sin(std::acos(-1.0)/48));
    const auto g = rasterize(m,0.25);
    check(std::count(g.mask.data.begin(),g.mask.data.end(),1.0) > 450,"cylinder support lost");
    for (std::size_t i = 0; i < g.mask.data.size(); ++i) {
        if (!g.mask.data[i]) continue;
        const double x = g.xyz.data[3*i], y = g.xyz.data[3*i+1];
        const auto& n = g.normals.data;
        near(std::hypot(n[3*i],n[3*i+1],n[3*i+2]),1);
        check(x*n[3*i] + y*n[3*i+1] > 2.95,"incorrect cylinder normals");
    }
    const auto old = m.uv;
    flatten(m);
    check(m.uv == old,"unstable UV mapping");
}

void rasters() {
    auto m = square();
    const auto grid = rasterize(m,1.0);
    check(grid.xyz.shape == std::vector<std::size_t>{3,3,3},"wrong XYZ pitch");
    for (std::size_t i = 0; i < 9; ++i) {
        near(grid.xyz.data[3*i],i%3);
        near(grid.xyz.data[3*i+1],i/3);
        near(grid.normals.data[3*i+2],1);
    }
    const auto sparse = rasterize(m,3,4);
    for (std::size_t i = 9; i < 12; ++i) {
        near(sparse.mask.data[i],0);
        check(std::isnan(sparse.xyz.data[3*i]) && std::isnan(sparse.normals.data[3*i+1]),
              "hole filled");
    }
    rejects([&]{ rasterize(m,-1.0); });
    rejects([&]{ rasterize(m,nan_value); });
    rejects([&]{ rasterize(m,1,3); });
    rejects([&]{ rasterize(m,100'000,100'000); });
    m.uv[3] = {1,0};
    rejects([&]{ rasterize(m,5,5); });
    m = square();
    m.uv[3] = {0,4};
    rejects([&]{ rasterize(m,5,5); });
    m = square();
    m.uv[1][1] = nan_value;
    rejects([&]{ rasterize(m,5,5); });
    m.uv.clear();
    rejects([&]{ rasterize(m,5,5); });

    // A nonlocal overlap lies between sampled pixels. Continuous tests
    // must detect it independently of the selected pitch.
    m = square();
    m.vertices.insert(m.vertices.end(),{{0.1,0.2,3},{0.2,0.2,3},{0.1,0.3,3}});
    m.uv.insert(m.uv.end(),{{0.1,0.2},{0.2,0.2},{0.1,0.3}});
    m.faces.push_back({4,5,6});
    rejects([&]{ rasterize(m,2,2); });
    m.uv[4] = {2,2};
    m.uv[5] = {2.1,2};
    m.uv[6] = {2,2.1};
    rejects([&]{ rasterize(m,2,2); });
}

void boundary_samples() {
    auto m = square();
    m.faces = {{0,1,3},{1,2,3}};
    for (auto& v : m.vertices) {
        v[0] += 10;
        v[1] -= 20;
        v[2] = 32;
    }
    // The chart accepts a rounding-level contact. It must not extrapolate
    // past the corner, which would shift the origin of the TIFXYZ frame.
    m.uv[0][1] = 1e-12;
    const auto g = rasterize(m,3,3);
    check(g.mask.data[0] == 1 && g.xyz.data[0] == 10 && g.xyz.data[1] == -20 &&
          g.xyz.data[2] == 32, "edge extrapolation outside the physical mesh");
    m.uv[0][1] = 1e-6;
    check(rasterize(m,3,3).mask.data[0] == 0, "filled outer margin");
}

void translated_uv() {
    auto m = square();
    const auto centered = rasterize(m,5,5);
    // The endpoints are exactly representable at this offset. The half-unit
    // pitch is smaller than the spacing between consecutive absolute UVs.
    for (auto& uv : m.uv) {
        uv[0] += 0x1p53;
        uv[1] -= 0x1p53;
    }
    Array rows;
    const auto shifted = rasterize_faces(m,0.5,rows);
    check(shifted.mask.data == centered.mask.data, "translation changed support");
    check(shifted.xyz.data == centered.xyz.data, "translation changed the XYZ grid");
    check(shifted.normals.data == centered.normals.data, "translation changed normals");
    for (std::size_t i=0; i<rows.data.size(); ++i)
        check(rows.data[i] == double(i/5 > i%5), "translation changed the first covering face");
}

void bad_topology() {
    auto m = square();
    std::swap(m.faces[0][0],m.faces[0][1]);
    const auto saved = m.uv;
    rejects([&]{ flatten(m); });
    check(m.uv == saved, "failed flatten modified input");
    m = square();
    m.faces[0][1] = 42;
    rejects([&]{ flatten(m); });
    m = square();
    m.vertices[2] = m.vertices[0];
    rejects([&]{ flatten(m); });
    m = square();
    m.vertices.push_back({1,1,3});
    m.faces.push_back({0,2,4});
    rejects([&]{ flatten(m); });
    m = square();
    m.vertices.insert(m.vertices.end(),{{0,-1,0},{-1,0,0}});
    m.faces.push_back({0,5,4});
    rejects([&]{ flatten(m); });
    Mesh tetra{{{0,0,0},{1,0,0},{0,1,0},{0,0,1}},{{0,1,2},{0,3,1},{0,2,3},{1,3,2}},{}};
    rejects([&]{ flatten(tetra); });
}

void objects(const Path& root) {
    auto m = square();
    m.vertices[0][0] = 0.012345678901234567;
    const Path file = root/"sheet.obj";
    write_obj(file,m);
    rejects([&]{ write_obj(file,square()); });
    const auto loaded = read_obj(file);
    check(loaded.vertices == m.vertices && loaded.faces == m.faces && loaded.uv == m.uv,
          "OBJ roundtrip changed mesh");
    const Path fixture = root/"fixture.obj";
    auto save_face = [&](const std::string& face) {
        std::ofstream out(fixture);
        out << "o triangle\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 1\n"
               "vt 0 0\nvt 1 0\nvt 0 1\nf " << face;
    };
    save_face("-3/1/1 -2/2/1 -1/3/1 # ok");
    check(read_obj(fixture).uv.size() == 3, "relative OBJ indexing");
    save_face("1//1 2//1 3//1");
    check(read_obj(fixture).uv.empty(), "normal-only OBJ");
    for (const auto* bad : {"1 2", "1 2 3 1","1 0 3","-1 -2 -4","1 2 4","1 2 3/1",
                            "1/1 2/2 3/9","1//1 2//1 3//0","1/1 2/2 3/3/","1 2 3/","a b c"}) {
        save_face(bad);
        rejects([&]{ read_obj(fixture); });
    }
    {
        std::ofstream out(fixture, std::ios::binary);
        out << "v +1.25 +0.5 -0.25\n"
            << "v 0 +1.5 0\n"
            << "v +1 +1 +0.5\n"
            << "# " << std::string(7000, 'c') << "\n"
            << "f 1 2 3\n";
    }
    {
        const auto parsed = wf::flow::read_obj(fixture);
        check(parsed.vertices.size() == 3 && parsed.faces.size() == 1, "signed and long comment OBJ");
        check(parsed.vertices[0][0] == 1.25 && parsed.vertices[0][1] == 0.5 &&
                  parsed.vertices[0][2] == -0.25,
              "signed OBJ coordinates");
    }
    {
        std::ofstream out(fixture, std::ios::binary);
        out << "v 0 0 0\nv 1 0 0\nv 0 1 0\n# " << std::string(8192, 'c') << "\nf 1 2 3\n";
    }
    rejects([&]{ read_obj(fixture); });
}

void parallel_seam_and_large_lscm(const wf::flow::Path& root) {
    constexpr std::size_t nz = 11;
    constexpr std::size_t ny = 129;
    constexpr std::size_t nx = 129;
    wf::flow::Array field;
    field.shape = {nz, ny, nx};
    field.data.resize(nz * ny * nx, 0.0);
    wf::flow::Array mask;
    mask.shape = {nz, ny, nx};
    mask.dtype = "|b1";
    mask.data.resize(nz * ny * nx, 0.0);

    for (std::size_t iz = 0; iz < nz; ++iz) {
        for (std::size_t iy = 0; iy < ny; ++iy) {
            for (std::size_t ix = 0; ix < nx; ++ix) {
                const std::size_t idx = (iz * ny + iy) * nx + ix;
                field.data[idx] = 0.35 * (static_cast<double>(iz) - 5.0) +
                                  0.08 * (static_cast<double>(iy) - 64.0) +
                                  1.8 * std::sin(0.08 * static_cast<double>(ix)) +
                                  1.4 * std::cos(0.31 * static_cast<double>(iz)) - 0.5;
                const double rx = static_cast<double>(ix) - 64.0;
                const double ry = static_cast<double>(iy) - 64.0;
                const bool supported = !(iz == 0 || iy == 0 || ix == nx - 1 || (rx * rx + ry * ry < 100.0));
                mask.data[idx] = supported ? 1.0 : 0.0;
            }
        }
    }

    const wf::flow::Path field_path = root / "slab_field.npy";
    const wf::flow::Path mask_path = root / "slab_mask.npy";
    wf::flow::save_array(field_path, field, "<f8");
    wf::flow::save_array(mask_path, mask, "|b1");

    const wf::flow::Geometry geom{{10.0, -5.0, 2.0}, {1.5, 2.0, 2.5}};
    const auto ref = wf::flow::extract_mesh(field, mask, geom, 0.0);
    check(!ref.vertices.empty() && !ref.faces.empty(), "reference curved slab mesh non-empty");
    for (const std::size_t slab_cells : {std::size_t{1}, std::size_t{2}, std::size_t{6}, std::size_t{7}}) {
        const auto slab = wf::flow::extract_slabs(field_path, mask_path, geom, 0.0, slab_cells);
        check(slab.vertices == ref.vertices, "slab vertices bit-identical to extract_mesh");
        check(slab.faces == ref.faces, "slab faces bit-identical to extract_mesh");
    }

    wf::flow::Mesh two_sheet;
    constexpr std::size_t sx = 36;
    constexpr std::size_t sy = 32;
    for (std::size_t comp = 0; comp < 2; ++comp) {
        const std::size_t base = two_sheet.vertices.size();
        const double comp_d = static_cast<double>(comp);
        for (std::size_t iy = 0; iy < sy; ++iy) {
            for (std::size_t ix = 0; ix < sx; ++ix) {
                const double u = static_cast<double>(ix);
                const double v = static_cast<double>(iy);
                const double z = 0.6 * std::sin(0.12 * u) * std::cos(0.14 * v) + 5.0 * comp_d;
                two_sheet.vertices.push_back({u + 60.0 * comp_d, v, z});
                if (ix > 0 && iy > 0) {
                    const std::size_t k = base + iy * sx + ix;
                    two_sheet.faces.push_back({k - sx - 1, k - sx, k});
                    two_sheet.faces.push_back({k - sx - 1, k, k - 1});
                }
            }
        }
    }
    check(two_sheet.vertices.size() > 2000, "two-component LSCM vertex count > 2000");
    wf::flow::flatten(two_sheet);
    check(two_sheet.uv.size() == two_sheet.vertices.size(), "two-component flatten UV size");
    check(wf::flow::check_chart(two_sheet, true), "two-component check_chart strict");
    const auto grid = wf::flow::rasterize(two_sheet, 0.5);
    check(grid.xyz.shape.size() == 3 && grid.mask.shape[0] > 0 && grid.mask.shape[1] > 0, "two-component raster");
    const wf::flow::Path obj_path = root / "two_sheet.obj";
    wf::flow::write_obj(obj_path, two_sheet);
    const auto roundtrip = wf::flow::read_obj(obj_path);
    check(roundtrip.vertices.size() == two_sheet.vertices.size(), "OBJ roundtrip vertex count");
    check(roundtrip.faces == two_sheet.faces, "OBJ roundtrip faces");
    check(roundtrip.uv.size() == two_sheet.uv.size(), "OBJ roundtrip UV count");
}
} // namespace

int main() {
    char temporary[] = "mesh-test-XXXXXX";
    if (!mkdtemp(temporary)) return 2;
    int result = 0;
    try {
        jump_guards();
        surface_cell_guards_and_stretch();
        planes();
        cylinder();
        rasters();
        boundary_samples();
        translated_uv();
        bad_topology();
        objects(temporary);
        parallel_seam_and_large_lscm(temporary);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        result = 1;
    }
    std::filesystem::remove_all(temporary);
    return result;
}
