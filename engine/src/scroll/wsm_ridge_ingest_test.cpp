#include "wsm_ridge_ingest.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace {

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const std::string& tag) {
        path = std::filesystem::temp_directory_path() /
               ("spz_wsm_ingest_test_" + tag + "_" + std::to_string(static_cast<long long>(::getpid())));
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

void write_file(const std::filesystem::path& p, const std::string& body) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    wsm_ridge::check(bool(f), "failed to write test file: " + p.string());
    f << body;
    wsm_ridge::check(bool(f), "failed to flush test file: " + p.string());
}

void assert_matches_parsed(const std::string& manifest_path,
                           size_t exp_nz, size_t exp_ny, size_t exp_nx,
                           double exp_ox, double exp_oy, double exp_oz,
                           double exp_voxel_um) {
    const auto pm = wsm_ridge::parse_winding_manifest(manifest_path);
    size_t q_nz = 0, q_ny = 0, q_nx = 0;
    double q_ox = 0.0, q_oy = 0.0, q_oz = 0.0, q_voxel_um = 0.0;
    wsm_ridge::query_winding_manifest_dims(manifest_path, q_nz, q_ny, q_nx, q_ox, q_oy, q_oz, q_voxel_um);

    wsm_ridge::check(q_nz == pm.full_nz && q_nz == exp_nz, "full_nz mismatch");
    wsm_ridge::check(q_ny == pm.full_ny && q_ny == exp_ny, "full_ny mismatch");
    wsm_ridge::check(q_nx == pm.full_nx && q_nx == exp_nx, "full_nx mismatch");
    wsm_ridge::check(q_ox == pm.min_ox && std::abs(q_ox - exp_ox) < 1e-12, "min_ox mismatch");
    wsm_ridge::check(q_oy == pm.min_oy && std::abs(q_oy - exp_oy) < 1e-12, "min_oy mismatch");
    wsm_ridge::check(q_oz == pm.min_oz && std::abs(q_oz - exp_oz) < 1e-12, "min_oz mismatch");
    wsm_ridge::check(q_voxel_um == pm.voxel_um && std::abs(q_voxel_um - exp_voxel_um) < 1e-12,
                     "voxel_um mismatch");
}

void test_v1_manifest() {
    TempDir td("v1");
    const auto mpath = td.path / "winding_tiles.json";
    // Tile NPZ paths intentionally do not exist on disk to prove no NPZ decompression occurs.
    write_file(mpath, R"({
  "schema": "winding-tiles-v1",
  "voxel_um": 7.91,
  "tiles": [
    {"path": "missing_tile_0.npz", "origin_xyz": [158.2, 79.1, 316.4], "shape_zyx": [10, 12, 8]},
    {"path": "missing_tile_1.npz", "origin_xyz": [79.1, 118.65, 355.95], "shape_zyx": [14, 10, 12]}
  ],
  "tile_signs": [1, -1]
})");
    // min_ox = 79.1 (10 vox), max_ex = max(158.2 + 8*7.91, 79.1 + 12*7.91) = max(221.48, 174.02) = 221.48 -> full_nx = 18
    // min_oy = 79.1 (10 vox), max_ey = max(79.1 + 12*7.91, 118.65 + 10*7.91) = max(174.02, 197.75) = 197.75 -> full_ny = 15
    // min_oz = 316.4 (40 vox), max_ez = max(316.4 + 10*7.91, 355.95 + 14*7.91) = max(395.5, 466.69) = 466.69 -> full_nz = 19
    assert_matches_parsed(mpath.string(), 19, 15, 18, 79.1, 79.1, 316.4, 7.91);
}

void test_paged_v1_manifest() {
    TempDir td("paged");
    const auto mpath = td.path / "winding_tiles_paged.json";
    write_file(mpath, R"({
  "schema": "winding-tiles-paged-v1",
  "voxel_um": 12.5,
  "pages": ["signed-tiles-0.json", "signed-tiles-1.json"]
})");
    write_file(td.path / "signed-tiles-0.json", R"([
  [{"path": "missing_p0_t0.npz", "origin_xyz": [100.0, 200.0, 300.0], "shape_zyx": [8, 6, 4]}, 1]
])");
    write_file(td.path / "signed-tiles-1.json", R"([
  [{"path": "missing_p1_t0.npz", "origin_xyz": [50.0, 225.0, 350.0], "shape_zyx": [12, 10, 6]}, -1]
])");
    // min_ox = 50, max_ex = max(150, 125) = 150 -> full_nx = (150 - 50) / 12.5 = 8
    // min_oy = 200, max_ey = max(275, 350) = 350 -> full_ny = (350 - 200) / 12.5 = 12
    // min_oz = 300, max_ez = max(400, 500) = 500 -> full_nz = (500 - 300) / 12.5 = 16
    assert_matches_parsed(mpath.string(), 16, 12, 8, 50.0, 200.0, 300.0, 12.5);
}

void test_malformed_manifest_rejected() {
    TempDir td("malformed");
    const auto mpath = td.path / "missing_signs.json";
    write_file(mpath, R"({
  "schema": "winding-tiles-v1",
  "voxel_um": 10.0,
  "tiles": [
    {"path": "tile_0.npz", "origin_xyz": [0.0, 0.0, 0.0], "shape_zyx": [4, 4, 4]}
  ]
})");
    bool threw = false;
    try {
        size_t nz = 0, ny = 0, nx = 0;
        double ox = 0.0, oy = 0.0, oz = 0.0, vum = 0.0;
        wsm_ridge::query_winding_manifest_dims(mpath.string(), nz, ny, nx, ox, oy, oz, vum);
    } catch (const std::exception&) {
        threw = true;
    }
    wsm_ridge::check(threw, "expected query_winding_manifest_dims to reject manifest missing tile_signs");

    const auto mismatch_path = td.path / "mismatch_signs.json";
    write_file(mismatch_path, R"({
  "schema": "winding-tiles-v1",
  "voxel_um": 10.0,
  "tiles": [
    {"path": "tile_0.npz", "origin_xyz": [0.0, 0.0, 0.0], "shape_zyx": [4, 4, 4]},
    {"path": "tile_1.npz", "origin_xyz": [40.0, 0.0, 0.0], "shape_zyx": [4, 4, 4]}
  ],
  "tile_signs": [1]
})");
    threw = false;
    try {
        size_t nz = 0, ny = 0, nx = 0;
        double ox = 0.0, oy = 0.0, oz = 0.0, vum = 0.0;
        wsm_ridge::query_winding_manifest_dims(mismatch_path.string(), nz, ny, nx, ox, oy, oz, vum);
    } catch (const std::exception&) {
        threw = true;
    }
    wsm_ridge::check(threw, "expected query_winding_manifest_dims to reject tile/sign count mismatch");
}

}  // namespace

int main() {
    try {
        test_v1_manifest();
        test_paged_v1_manifest();
        test_malformed_manifest_rejected();
        std::cout << "WSM_RIDGE_INGEST_TEST=PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "WSM_RIDGE_INGEST_TEST=FAIL: " << e.what() << "\n";
        return 1;
    }
}
