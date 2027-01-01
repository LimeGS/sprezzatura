#include "wf/reconstruct.hpp"
#include "wf/arrays.hpp"
#include "wf/json.hpp"
#include "wf/pipeline.hpp"

#include "inference_fixtures.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {
namespace fs = std::filesystem;
using wf::flow::Array;
using wf::flow::Json;
using wf::flow::Path;
using wf::flow::ReconstructOptions;
using wf::flow::RunOptions;
using wf::flow::parse_json;
using wf::flow::read_json;
using wf::flow::reconstruct;
using wf::flow::save_array;

void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error("reconstruct_test: " + message);
}

template <class Fn>
void reject(Fn&& fn, const std::string& needle, const std::string& label) {
    try {
        fn();
    } catch (const std::exception& e) {
        if (std::string(e.what()).find(needle) != std::string::npos) return;
        throw std::runtime_error(label + ": expected '" + needle + "', got '" + e.what() + "'");
    }
    throw std::runtime_error(label + ": expected rejection '" + needle + "'");
}

struct TempDir {
    Path path;
    TempDir() {
        std::string pattern = (fs::temp_directory_path() / "spz-reconstruct-XXXXXX").string();
        check(::mkdtemp(pattern.data()) != nullptr, "mkdtemp failed");
        path = pattern;
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

Path write_planar_ct(const Path& file, std::size_t nz, std::size_t ny, std::size_t nx) {
    Array ct{{nz, ny, nx}, std::vector<double>(nz * ny * nx)};
    for (std::size_t i = 0; i < ct.data.size(); ++i) ct.data[i] = (i % 4 < 2) ? 255.0 : 0.0;
    save_array(file, ct, "|u1");
    return file;
}

Path write_radial_ct(const Path& file, std::size_t nz, std::size_t ny, std::size_t nx) {
    Array ct{{nz, ny, nx}, std::vector<double>(nz * ny * nx)};
    const double cy = 0.5 * static_cast<double>(ny - 1);
    const double cx = 0.5 * static_cast<double>(nx - 1);
    for (std::size_t z = 0; z < nz; ++z) {
        for (std::size_t y = 0; y < ny; ++y) {
            for (std::size_t x = 0; x < nx; ++x) {
                const double r = std::hypot(static_cast<double>(x) - cx, static_cast<double>(y) - cy);
                ct.data[(z * ny + y) * nx + x] = std::sin(2.0 * std::numbers::pi * r / 4.0) > 0.0 ? 255.0 : 0.0;
            }
        }
    }
    save_array(file, ct, "|u1");
    return file;
}

std::string dummy_binary_sha() {
    return std::string(64, 'a');
}

void test_validations(const Path& dir) {
    const Path ct = dir / "val.npy";
    write_planar_ct(ct, 6, 8, 32);
    RunOptions run;
    run.binary_sha256 = dummy_binary_sha();

    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.z_range = {0, 4};
        o.crop = {0, 4, 0, 8, 0, 32};
        run.output = dir / "bad-region";
        reject([&] { (void)reconstruct(o, run); }, "z_range and crop", "both z_range and crop");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.guards = "extreme";
        run.output = dir / "bad-guards";
        reject([&] { (void)reconstruct(o, run); }, "guards must be off or safe", "invalid guards");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.spiral = true;
        o.pitch_um = 2.0;
        run.output = dir / "bad-spiral-pitch";
        reject([&] { (void)reconstruct(o, run); }, "pitch-um", "spiral with pitch_um");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.spiral = true;
        o.flattening = "fibre-slim";
        run.output = dir / "bad-spiral-fibre-slim";
        reject([&] { (void)reconstruct(o, run); }, "fibre-slim", "spiral with fibre-slim");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        run.until = "bogus";
        run.output = dir / "bad-until";
        reject([&] { (void)reconstruct(o, run); }, "until must be", "invalid until");
        run.until.clear();
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.stitch = true;
        run.output = dir / "bad-stitch";
        reject([&] { (void)reconstruct(o, run); }, "stitch requires", "stitch without spiral/levels");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.fibres_model = ct;
        o.fibres_afv = ct;
        run.output = dir / "bad-fibres";
        reject([&] { (void)reconstruct(o, run); }, "fibres_model and fibres_afv", "both fibre sources");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.wsm = ct;
        o.provider = "/bin/sh";
        o.wsm_ratio = 0;
        run.output = dir / "bad-wsm-ratio";
        reject([&] { (void)reconstruct(o, run); }, "wsm_ratio must be in [1, 64]", "wsm_ratio 0");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.spiral = true;
        o.levels = {1.0, 1.5};
        o.audit = true;
        run.output = dir / "bad-spiral-levels";
        reject([&] { (void)reconstruct(o, run); }, "spiral --levels must be integers", "non-integer spiral levels");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.wsm = ct;
        o.wsm_sha256 = inference::digest(ct);
        o.provider = "/bin/sh";
        o.wsm_window = 6;
        o.wsm_overlap = 6;
        o.wsm_ratio = 2;
        run.output = dir / "bad-wsm-overlap";
        reject([&] { (void)reconstruct(o, run); }, "WSM overlap must be smaller", "wsm_overlap >= wsm_window");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        run.output = dir / ".";
        reject([&] { (void)reconstruct(o, run); }, "named output directory", "dot output");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        RunOptions bad_sha = run;
        bad_sha.binary_sha256 = "short";
        bad_sha.output = dir / "bad-sha";
        reject([&] { (void)reconstruct(o, bad_sha); }, "executable SHA-256", "bad binary_sha256");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 0.0;
        run.output = dir / "bad-vox";
        reject([&] { (void)reconstruct(o, run); }, "voxel_um must be positive", "zero voxel_um");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.sheet_step = -1.0;
        run.output = dir / "bad-step";
        reject([&] { (void)reconstruct(o, run); }, "sheet_step must be positive", "neg sheet_step");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.tracer = "magic";
        run.output = dir / "bad-tracer";
        reject([&] { (void)reconstruct(o, run); }, "tracer must be ridge or qual", "bad tracer");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.flattening = "bogus";
        run.output = dir / "bad-flat";
        reject([&] { (void)reconstruct(o, run); }, "flattening must be", "bad flattening");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.surface_side = "top";
        run.output = dir / "bad-side";
        reject([&] { (void)reconstruct(o, run); }, "surface_side must be", "bad surface_side");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.tiff_compression_level = 0;
        run.output = dir / "bad-tiff";
        reject([&] { (void)reconstruct(o, run); }, "tiff_compression_level", "bad tiff_compression_level");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.recto_edges = "weird";
        run.output = dir / "bad-recto-edges";
        reject([&] { (void)reconstruct(o, run); }, "recto_edges must be", "bad recto_edges");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.recto_threshold = 50.0;
        run.output = dir / "bad-recto-thresh";
        reject([&] { (void)reconstruct(o, run); }, "recto_threshold requires", "recto_threshold without recto_edges");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.turn_metric_limit = 1.0;
        run.output = dir / "bad-tml";
        reject([&] { (void)reconstruct(o, run); }, "turn_metric_limit must be in (0, 1)", "bad turn_metric_limit");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.fibres_geometry = ct;
        run.output = dir / "bad-afv-geo";
        reject([&] { (void)reconstruct(o, run); }, "fibres_geometry requires fibres_afv", "fibres_geometry without afv");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.level = 1.0;
        o.levels = {1.0, 2.0};
        run.output = dir / "bad-level-multi";
        reject([&] { (void)reconstruct(o, run); }, "at most one of level", "level and levels");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.level = 1.0;
        o.spiral = true;
        run.output = dir / "bad-level-spiral";
        reject([&] { (void)reconstruct(o, run); }, "cannot combine level with spiral", "level with spiral");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.spiral = true;
        o.flattening = "cuda-slim";
        run.output = dir / "bad-spiral-cuda";
        reject([&] { (void)reconstruct(o, run); }, "does not use --cudss", "spiral cuda-slim");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.write_npy = false;
        o.stitch = true;
        o.levels = {1.0, 2.0};
        run.output = dir / "bad-es-stitch";
        reject([&] { (void)reconstruct(o, run); }, "cannot be combined with --stitch", "extract-sheet stitch");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.flattening = "turn-slim";
        run.output = dir / "bad-turn-slim-axis";
        reject([&] { (void)reconstruct(o, run); }, "require --spiral or --umbilicus", "turn-slim without axis");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.handedness = 2;
        run.output = dir / "bad-h";
        reject([&] { (void)reconstruct(o, run); }, "handedness must be", "bad handedness");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.columns = 10;
        run.output = dir / "bad-cols";
        reject([&] { (void)reconstruct(o, run); }, "columns must be at least 20", "bad columns");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.turns = 0;
        run.output = dir / "bad-turns";
        reject([&] { (void)reconstruct(o, run); }, "turns must be at least 1", "bad turns");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.stitch_tolerance_um = 0.0;
        run.output = dir / "bad-stitch-tol";
        reject([&] { (void)reconstruct(o, run); }, "stitch_tolerance_um", "bad stitch_tolerance_um");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.spiral = true;
        o.stitch = true;
        o.turns = 1;
        run.output = dir / "bad-spiral-stitch-1";
        reject([&] { (void)reconstruct(o, run); }, "at least two turns", "spiral stitch 1 turn");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.flattening = "cuda-slim";
        run.output = dir / "bad-cuda-slim";
        reject([&] { (void)reconstruct(o, run); }, "cuda-slim requires", "cuda-slim without cudss");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.flattening = "lscm";
        o.cudss = ct;
        run.output = dir / "bad-lscm-cudss";
        reject([&] { (void)reconstruct(o, run); }, "--cudss applies only", "cudss with lscm");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.surface_precision = "fp16";
        run.output = dir / "bad-prec";
        reject([&] { (void)reconstruct(o, run); }, "surface_precision", "bad surface_precision");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.offsets_um.clear();
        run.output = dir / "bad-offs";
        reject([&] { (void)reconstruct(o, run); }, "offsets_um must not be empty", "empty offsets");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.z_range = {0, 99};
        run.output = dir / "bad-bounds";
        reject([&] { (void)reconstruct(o, run); }, "outside CT bounds", "z_range out of bounds");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.z_range = {0, 1};
        run.output = dir / "bad-extent";
        reject([&] { (void)reconstruct(o, run); }, "extent must be at least 2", "z_range extent < 2");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        run.until = "fibres";
        run.output = dir / "bad-until-fib";
        reject([&] { (void)reconstruct(o, run); }, "until=fibres requires", "until fibres without model");
        run.until = "winding";
        run.output = dir / "bad-until-wsm";
        reject([&] { (void)reconstruct(o, run); }, "until=winding requires", "until winding without wsm");
        run.until = "calibrate";
        run.output = dir / "bad-until-cal";
        reject([&] { (void)reconstruct(o, run); }, "until=calibrate requires", "until calibrate without spiral");
        run.until.clear();
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.field_spacing_um = 1.5;
        run.output = dir / "bad-fspacing";
        reject([&] { (void)reconstruct(o, run); }, "integer multiple", "non-integer field_spacing_um");
    }
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.wsm = ct;
        run.output = dir / "bad-no-prov";
        reject([&] { (void)reconstruct(o, run); }, "missing model worker provider", "wsm missing provider");
        o.provider = "relative_worker";
        reject([&] { (void)reconstruct(o, run); }, "absolute executable path", "wsm relative provider");
        o.provider = "/bin/sh";
        o.wsm_sha256 = "nothex";
        reject([&] { (void)reconstruct(o, run); }, "invalid 64-hex", "wsm bad sha256");
        o.wsm_sha256 = "wsm-v3";
        reject([&] { (void)reconstruct(o, run); }, "SHA-256 mismatch", "wsm-v3 alias mismatch");
    }
    {
        const Path ct2d = dir / "bad2d.npy";
        save_array(ct2d, Array{{4, 4}, std::vector<double>(16, 1.0)}, "|u1");
        ReconstructOptions o;
        o.ct = ct2d;
        o.voxel_um = 1.0;
        run.output = dir / "bad-rank2";
        reject([&] { (void)reconstruct(o, run); }, "rank-3 ZYX", "2D ct");
    }
}

void test_classical_replay_and_continue(const Path& dir) {
    const Path ct = write_planar_ct(dir / "planar.npy", 6, 8, 32);

    // 1) Full classical CT -> field -> LSCM -> render -> audit -> idempotent replay
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.frame = "synthetic/planar";
        o.sheet_step = 1.0;
        o.level = 2.15;
        o.pitch_um = 1.0;
        o.offsets_um = {-1.0, 0.0, 1.0};
        o.slab_cells = 2;
        o.audit = true;
        o.max_error_sheets = 0.01;
        o.max_stretch = 1.05;

        RunOptions run;
        run.output = dir / "classical";
        run.binary_sha256 = dummy_binary_sha();

        const auto first = parse_json(reconstruct(o, run));
        check(first.at("status").str() == "COMPLETE", "classical status");
        check(first.at("stages").at("field").at("global_converged").boolean(), "classical converged");
        check(first.at("stages").at("audit").at("status").str() == "NUMERICAL_CHECKS_PASSED", "classical audit");
        check(fs::is_regular_file(run.output / "RECONSTRUCT.json"), "RECONSTRUCT.json written");
        check(fs::is_regular_file(run.output / "audit" / "AUDIT.json"), "AUDIT.json written");

        const auto replay = parse_json(reconstruct(o, run));
        check(replay.at("status").str() == "COMPLETE" &&
                  replay.at("stages").at("field").at("field_sha256").str() ==
                      first.at("stages").at("field").at("field_sha256").str(),
              "classical idempotent replay");
    }

    // 2) Stage stop (--until field) with crop + safe guards, then continue to CPU SLIM
    {
        ReconstructOptions o;
        o.ct = write_planar_ct(dir / "planar_big.npy", 8, 10, 32);
        o.voxel_um = 1.0;
        o.frame = "synthetic/cropped";
        o.crop = {1, 7, 1, 9, 0, 32};
        o.guards = "safe";
        o.min_target_cosine = 0.25;
        o.robust_delta = 1.0;

        RunOptions run;
        run.output = dir / "staged";
        run.binary_sha256 = dummy_binary_sha();
        run.until = "field";

        const auto stage1 = parse_json(reconstruct(o, run));
        check(stage1.at("status").str() == "COMPLETE" && stage1.at("stage").str() == "field", "until field");
        check(!fs::exists(run.output / "products"), "products absent after until=field");

        run.until.clear();
        o.level = 2.15;
        o.flattening = "slim";
        o.pitch_um = 1.0;
        o.offsets_um = {-0.5, 0.0, 0.5};
        o.slab_cells = 2;
        o.audit = true;
        o.max_error_sheets = 0.05;
        o.max_stretch = 1.5;

        const auto stage2 = parse_json(reconstruct(o, run));
        check(stage2.at("status").str() == "COMPLETE", "continue to slim surfaces + audit");
        check(stage2.at("stages").at("surfaces").at("flattening").str() == "slim", "slim recorded");
        check(stage2.at("stages").at("field").at("field_sha256").str() ==
                  stage1.at("stages").at("field").at("field_sha256").str(),
              "field reused across continuation");
    }
}

void test_spiral_slice(const Path& dir) {
    const Path ct = write_radial_ct(dir / "radial.npy", 6, 48, 48);
    ReconstructOptions o;
    o.ct = ct;
    o.voxel_um = 1.0;
    o.frame = "synthetic/radial";
    o.z_range = {1, 6};
    o.sheet_step = 1.0;
    o.spiral = true;
    o.turns = 2;
    o.umbilicus = {{23.5, 23.5, 0.0}, {23.5, 23.5, 6.0}};
    o.handedness = 1;
    o.phase = 0.25;
    o.columns = 64;
    o.stitch = true;
    o.stitch_tolerance_um = 0.5;
    o.offsets_um = {0.0};
    o.slab_cells = 2;
    o.audit = true;

    RunOptions run;
    run.output = dir / "spiral";
    run.binary_sha256 = dummy_binary_sha();

    // Run --spiral past field through surfaces + spiral-quality audit using a smooth
    // radial ramp CT (so Otsu/gradient orientation is consistent radially outward).
    {
        const std::size_t nz = 6, ny = 48, nx = 48;
        Array ramp{{nz, ny, nx}, std::vector<double>(nz * ny * nx)};
        const double cy = 0.5 * static_cast<double>(ny - 1);
        const double cx = 0.5 * static_cast<double>(nx - 1);
        for (std::size_t z = 0; z < nz; ++z) {
            for (std::size_t y = 0; y < ny; ++y) {
                for (std::size_t x = 0; x < nx; ++x) {
                    const double r = std::hypot(static_cast<double>(x) - cx, static_cast<double>(y) - cy);
                    ramp.data[(z * ny + y) * nx + x] = std::round(std::clamp(r * 8.0, 0.0, 255.0));
                }
            }
        }
        const Path ramp_ct = dir / "radial_ramp.npy";
        save_array(ramp_ct, ramp, "|u1");

        ReconstructOptions sp = o;
        sp.ct = ramp_ct;
        sp.z_range = {1, 5};
        sp.sheet_step = 1.0;
        sp.levels = {-1.0};
        sp.phase = 0.25;
        sp.columns = 64;
        sp.stitch = false;
        sp.slab_cells.reset();
        sp.audit = true;
        RunOptions sp_run;
        sp_run.output = dir / "spiral_full";
        sp_run.binary_sha256 = dummy_binary_sha();

        const auto sp_res = parse_json(reconstruct(sp, sp_run));
        check(sp_res.at("status").str() == "COMPLETE", "spiral full surfaces + audit");
        const auto surf_cfg = read_json(sp_run.output / "configs" / "surfaces.json");
        check(surf_cfg.at("surface").at("flattening").str() == "spiral",
              "spiral surfaces.json must set flattening=spiral");
        check(!surf_cfg.at("surface").has("pitch_um"),
              "spiral surfaces.json must omit pitch_um");
        check(sp_res.at("stages").at("surfaces").at("flattening").str() == "spiral",
              "spiral receipt must record flattening=spiral");
        check(fs::is_regular_file(sp_run.output / "spiral_quality" / "SPIRAL-QUALITY.json"),
              "spiral-quality receipt created");
    }
}

void test_sheet_lock_fibre_slim(const Path& dir) {
    ReconstructOptions o;
    o.ct = write_planar_ct(dir / "planar_sl.npy", 6, 8, 32);
    o.voxel_um = 1.0;
    o.frame = "synthetic/sheet-lock";
    o.level = 2.15;
    o.flattening = "fibre-slim";
    o.sheet_lock = true;
    o.offsets_um = {-0.5, 0.0, 0.5};

    RunOptions run;
    run.output = dir / "sheet_lock_run";
    run.binary_sha256 = dummy_binary_sha();

    const auto res = parse_json(reconstruct(o, run));
    check(res.at("status").str() == "COMPLETE", "sheet-lock fibre-slim reconstruct status");
    check(res.at("stages").at("surfaces").at("flattening").str() == "fibre-slim",
          "fibre-slim flattening recorded");
    const auto surf_cfg = read_json(run.output / "configs" / "surfaces.json");
    check(surf_cfg.at("surface").at("extractor").str() == "surface-nets",
          "sheet-lock must emit extractor=surface-nets");
    check(surf_cfg.at("surface").at("unmasked_guide").boolean() == true,
          "sheet-lock must emit unmasked_guide=true");
    check(surf_cfg.at("surface").at("sheet_lock").boolean() == true,
          "sheet-lock must emit sheet_lock=true");
    check(fs::is_regular_file(run.output / "products" / "render" / "data" / "tifxyz" / "VERIFIED.json"),
          "verified tifxyz created for sheet-lock fibre-slim");
}

void test_extract_sheet_and_advanced_options(const Path& dir) {
    const Path ct = write_planar_ct(dir / "planar_adv.npy", 6, 8, 32);

    // 1) Extract-sheet path via write_npy=false + solver knobs + guards + audit + replay + config-change reject.
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.origin_xyz = {1.0, 2.0, 3.0};
        o.frame = "synthetic/adv-es";
        o.calibration = "custom calibration";
        o.sheet_step = 1.0;
        o.threshold = 128.0;
        o.field_spacing_um = 1.0;
        o.chunk = 16;
        o.halo = 1;
        o.preconditioner = "amg";
        o.rtol = 1e-6;
        o.maxiter = 50;
        o.local_rtol = 1e-8;
        o.local_maxiter = 200;
        o.guards = "safe";
        o.robust_delta = 0.5;
        o.min_normal_rate = 0.1;
        o.jump_guard_turns = 0.5;
        o.min_target_cosine = 0.5;
        o.max_sheet_fraction = 0.45;
        o.flattening = "fibre-slim";
        o.sheet_lock = true;
        o.surface_side = "verso";
        o.pixel_lock = true;
        o.tiff_compression_level = 3;
        o.write_npy = false;
        o.offsets_um = {-0.5, 0.0, 0.5};

        RunOptions run;
        run.output = dir / "es_planar";
        run.binary_sha256 = dummy_binary_sha();
        run.until = "surfaces";

        const auto r1 = parse_json(reconstruct(o, run));
        check(r1.at("status").str() == "COMPLETE" && r1.at("stage").str() == "surfaces",
              "es_planar until=surfaces");
        const auto es_cfg = read_json(run.output / "configs" / "extract_sheet.json");
        check(!es_cfg.at("write_npy").boolean(), "extract_sheet write_npy=false");
        check(es_cfg.at("tiff_compression_level").size_value() == 3, "extract_sheet tiff_compression_level=3");
        check(es_cfg.at("sheet_lock").at("surface_side").str() == "verso", "extract_sheet surface_side=verso");
        check(es_cfg.at("sheet_lock").at("pixel_lock").boolean(), "extract_sheet pixel_lock=true");
        check(fs::is_regular_file(run.output / "products" / "SHEET-EXTRACT.json"), "SHEET-EXTRACT.json written");
        check(!fs::exists(run.output / "products" / "xyz.npy"), "write_npy=false omits xyz.npy");

        // Replay with audit=true reuses SHEET-EXTRACT.json and runs audit-surface.
        run.until.clear();
        o.audit = true;
        o.max_error_sheets = 0.4;
        o.max_stretch = 3.0;
        const auto r2 = parse_json(reconstruct(o, run));
        check(r2.at("status").str() == "COMPLETE", "es_planar replay with audit");
        check(r2.at("stages").at("audit").at("kind").str() == "audit-surface", "es_planar audit-surface");

        // Replay again reuses existing AUDIT.json.
        const auto r3 = parse_json(reconstruct(o, run));
        check(r3.at("status").str() == "COMPLETE", "es_planar second replay");

        // Mutating an option in the same output directory triggers write_immutable_json rejection.
        o.frame = "synthetic/mutated";
        reject([&] { (void)reconstruct(o, run); }, "reconstruct config changed", "mutated config replay");
    }

    // 2) Standard (non-extract-sheet) sheet_lock object form (surface_side + pixel_lock) + tiff_compression_level.
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.frame = "synthetic/std-sl-obj";
        o.level = 2.15;
        o.flattening = "fibre-slim";
        o.sheet_lock = true;
        o.surface_side = "verso";
        o.pixel_lock = true;
        o.tiff_compression_level = 2;
        o.offsets_um = {0.0};
        o.guards = "safe";
        o.jump_guard_turns = 0.5;
        o.min_target_cosine = 0.5;
        o.max_sheet_fraction = 0.45;
        o.slab_cells = 2;

        RunOptions run;
        run.output = dir / "std_sl_obj";
        run.binary_sha256 = dummy_binary_sha();
        run.until = "surfaces";
        const auto r1 = parse_json(reconstruct(o, run));
        check(r1.at("status").str() == "COMPLETE", "std_sl_obj until=surfaces");
        const auto scfg = read_json(run.output / "configs" / "surfaces.json");
        check(scfg.at("surface").at("sheet_lock").is_object(), "sheet_lock object emitted");
        check(scfg.at("surface").at("tiff_compression_level").size_value() == 2, "tiff_compression_level emitted");

        // Continue with audit=true reuses existing render via verify(child).
        run.until.clear();
        o.audit = true;
        o.max_error_sheets = 0.4;
        o.max_stretch = 3.0;
        const auto r2 = parse_json(reconstruct(o, run));
        check(r2.at("status").str() == "COMPLETE", "std_sl_obj replay verify + audit");
    }

    // 3) Multi-level non-spiral batch with audit=true -> hits verify-tifxyz audit branch.
    {
        ReconstructOptions o;
        o.ct = ct;
        o.voxel_um = 1.0;
        o.frame = "synthetic/batch-levels";
        o.levels = {1.65, 2.65};
        o.pitch_um = 1.0;
        o.offsets_um = {0.0};
        o.slab_cells = 2;
        o.audit = true;

        RunOptions run;
        run.output = dir / "batch_nonspiral";
        run.binary_sha256 = dummy_binary_sha();
        const auto res = parse_json(reconstruct(o, run));
        check(res.at("status").str() == "COMPLETE", "batch nonspiral status");
        check(res.at("stages").at("audit").at("kind").str() == "verify-tifxyz", "batch audit verify-tifxyz");
    }

    // 4) Smooth radial ramp CT for turn-slim, isospiral, level_range, batch_size, recto_edges, turn_metric,
    //    and spiral auto-calibration / auto-turns / spiral-quality replay.
    const std::size_t nz = 6, ny = 48, nx = 48;
    Array ramp{{nz, ny, nx}, std::vector<double>(nz * ny * nx)};
    const double cy = 0.5 * static_cast<double>(ny - 1);
    const double cx = 0.5 * static_cast<double>(nx - 1);
    for (std::size_t z = 0; z < nz; ++z) {
        for (std::size_t y = 0; y < ny; ++y) {
            for (std::size_t x = 0; x < nx; ++x) {
                const double r = std::hypot(static_cast<double>(x) - cx, static_cast<double>(y) - cy);
                ramp.data[(z * ny + y) * nx + x] = std::round(std::clamp(r * 8.0, 0.0, 255.0));
            }
        }
    }
    const Path ramp_ct = dir / "radial_adv.npy";
    save_array(ramp_ct, ramp, "|u1");

    // 4a) turn-slim with recto_edges="pair", recto_threshold, turn_metric_limit, turn_metric_strict=false, write_npy=false
    {
        ReconstructOptions o;
        o.ct = ramp_ct;
        o.voxel_um = 1.0;
        o.z_range = {1, 5};
        o.frame = "synthetic/turn-slim";
        o.sheet_step = 1.0;
        o.umbilicus = {{23.5, 23.5, 0.0}, {23.5, 23.5, 6.0}};
        o.handedness = 1;
        o.phase = 0.25;
        o.level = -1.0;
        o.flattening = "turn-slim";
        o.sheet_lock = true;
        o.surface_side = "recto";
        o.pixel_lock = false;
        o.recto_edges = "pair";
        o.recto_threshold = 40.0;
        o.turn_metric_limit = 0.5;
        o.turn_metric_strict = false;
        o.write_npy = false;
        o.tiff_compression_level = 1;
        o.offsets_um = {0.0};

        RunOptions run;
        run.output = dir / "es_turn_slim";
        run.binary_sha256 = dummy_binary_sha();
        run.until = "surfaces";
        const auto res = parse_json(reconstruct(o, run));
        check(res.at("status").str() == "COMPLETE", "turn-slim reconstruct");
        check(res.at("stages").at("surfaces").at("flattening").str() == "turn-slim", "turn-slim flattening");
        const auto es_cfg = read_json(run.output / "configs" / "extract_sheet.json");
        check(es_cfg.at("sheet_lock").at("recto_edges").str() == "pair", "recto_edges emitted");
        check(es_cfg.at("turn_metric").at("limit").number() == 0.5, "turn_metric limit emitted");
    }

    // 4b) turn-slim batch via level_range + batch_size + audit=true
    {
        ReconstructOptions o;
        o.ct = ramp_ct;
        o.voxel_um = 1.0;
        o.z_range = {1, 5};
        o.frame = "synthetic/level-range";
        o.sheet_step = 1.0;
        o.umbilicus = {{23.5, 23.5, 0.0}, {23.5, 23.5, 6.0}};
        o.handedness = 1;
        o.phase = 0.25;
        o.level_range = {-1, -1};
        o.batch_size = 1;
        o.flattening = "turn-slim";
        o.write_npy = false;
        o.offsets_um = {0.0};
        o.audit = true;

        RunOptions run;
        run.output = dir / "es_level_range";
        run.binary_sha256 = dummy_binary_sha();
        const auto res = parse_json(reconstruct(o, run));
        check(res.at("status").str() == "COMPLETE", "level_range reconstruct");
        check(res.at("stages").at("audit").at("kind").str() == "verify-tifxyz", "level_range audit verify-tifxyz");
        const auto es_cfg = read_json(run.output / "configs" / "extract_sheet.json");
        check(es_cfg.at("batch_size").size_value() == 1, "batch_size emitted");
        check(es_cfg.at("level_range").array().size() == 2, "level_range emitted");
    }

    // 4c) isospiral flattening via levels
    {
        ReconstructOptions o;
        o.ct = ramp_ct;
        o.voxel_um = 1.0;
        o.z_range = {1, 5};
        o.frame = "synthetic/isospiral";
        o.sheet_step = 1.0;
        o.umbilicus = {{23.5, 23.5, 0.0}, {23.5, 23.5, 6.0}};
        o.handedness = 1;
        o.phase = 0.25;
        o.level = -1.0;
        o.flattening = "isospiral";
        o.write_npy = false;
        o.offsets_um = {0.0};

        RunOptions run;
        run.output = dir / "es_isospiral";
        run.binary_sha256 = dummy_binary_sha();
        run.until = "surfaces";
        const auto res = parse_json(reconstruct(o, run));
        check(res.at("status").str() == "COMPLETE", "isospiral reconstruct");
        check(res.at("stages").at("surfaces").at("flattening").str() == "isospiral", "isospiral flattening");
    }

    // 4d) Spiral with supplied umbilicus + handedness, until="calibrate" -> then replay with auto-levels (turns=2) + stitch + audit + audit replay!
    const Path rings_ct = dir / "radial_rings.npy";
    {
        Array rings{{nz, ny, nx}, std::vector<double>(nz * ny * nx)};
        for (std::size_t z = 0; z < nz; ++z)
            for (std::size_t y = 0; y < ny; ++y)
                for (std::size_t x = 0; x < nx; ++x) {
                    const double r = std::hypot(static_cast<double>(x) - cx, static_cast<double>(y) - cy);
                    rings.data[(z * ny + y) * nx + x] =
                        std::sin(2.0 * std::numbers::pi * r / 8.0) > 0.0 ? 255.0 : 0.0;
                }
        save_array(rings_ct, rings, "|u1");
    }
    {
        ReconstructOptions o;
        o.ct = rings_ct;
        o.voxel_um = 1.0;
        o.z_range = {1, 5};
        o.frame = "synthetic/spiral-cal";
        o.sheet_step = 1.0;
        o.spiral = true;
        o.umbilicus = {{23.5, 23.5, 0.0}, {23.5, 23.5, 6.0}};
        o.handedness = 1;
        o.phase = 0.25;
        o.turns = 2;
        o.columns = 64;
        o.stitch = false;
        o.offsets_um = {0.0};
        o.audit = true;

        RunOptions run;
        run.output = dir / "spiral_cal_supplied";
        run.binary_sha256 = dummy_binary_sha();
        run.until = "calibrate";
        const auto r_cal = parse_json(reconstruct(o, run));
        check(r_cal.at("status").str() == "COMPLETE" && r_cal.at("stage").str() == "calibrate",
              "spiral until=calibrate");
        check(r_cal.at("stages").at("calibration").at("status").str() == "SUPPLIED", "calibration SUPPLIED");

        // Continue with empty levels (auto-computed from median_observed_field) through surfaces + spiral-quality audit.
        run.until.clear();
        const auto r_full = parse_json(reconstruct(o, run));
        check(r_full.at("status").str() == "COMPLETE", "spiral auto-level full");
        check(r_full.at("stages").at("audit").at("kind").str() == "spiral-quality", "spiral-quality audit");
        // Replay reuses SPIRAL-QUALITY.json.
        const auto r_rep = parse_json(reconstruct(o, run));
        check(r_rep.at("status").str() == "COMPLETE", "spiral-quality replay");
    }

    // 4e) Spiral auto-calibration: (i) umbilicus omitted with handedness=1 succeeds + replays;
    //     (ii) handedness omitted without fibres hits calibration-did-not-determine-handedness error.
    const Path cal_ct = dir / "radial_cal80.npy";
    {
        const std::size_t cnz = 6, cny = 80, cnx = 80;
        Array r80{{cnz, cny, cnx}, std::vector<double>(cnz * cny * cnx)};
        for (std::size_t z = 0; z < cnz; ++z)
            for (std::size_t y = 0; y < cny; ++y)
                for (std::size_t x = 0; x < cnx; ++x) {
                    const double r = std::hypot(static_cast<double>(x) - 39.5, static_cast<double>(y) - 39.5);
                    r80.data[(z * cny + y) * cnx + x] =
                        std::sin(2.0 * std::numbers::pi * r / 4.0) > 0.0 ? 255.0 : 0.0;
                }
        save_array(cal_ct, r80, "|u1");
    }
    {
        ReconstructOptions o;
        o.ct = cal_ct;
        o.voxel_um = 1000.0;
        o.chunk = 80;
        o.frame = "synthetic/spiral-autocal";
        o.sheet_step = 1.0;
        o.spiral = true;
        o.handedness = 1;
        o.phase = 0.25;

        RunOptions run;
        run.output = dir / "spiral_autocal";
        run.binary_sha256 = dummy_binary_sha();
        run.until = "calibrate";
        const auto r1 = parse_json(reconstruct(o, run));
        check(r1.at("status").str() == "COMPLETE" &&
                  r1.at("stages").at("calibration").at("status").str() == "COMPLETE",
              "spiral auto calibration");
        // Replay reuses SPIRAL-CALIBRATION.json.
        const auto r2 = parse_json(reconstruct(o, run));
        check(r2.at("status").str() == "COMPLETE", "spiral auto calibration replay");
    }
    {
        ReconstructOptions o;
        o.ct = rings_ct;
        o.voxel_um = 1.0;
        o.z_range = {1, 5};
        o.frame = "synthetic/spiral-no-h";
        o.sheet_step = 1.0;
        o.spiral = true;
        o.umbilicus = {{23.5, 23.5, 0.0}, {23.5, 23.5, 6.0}};
        RunOptions run;
        run.output = dir / "spiral_no_h";
        run.binary_sha256 = dummy_binary_sha();
        run.until = "calibrate";
        reject([&] { (void)reconstruct(o, run); }, "did not determine handedness", "autocal without handedness");
    }
}

void test_extract_sheet_spiral_audit(const Path& dir) {
    const std::size_t nz = 6, ny = 48, nx = 48;
    const double cy = 0.5 * static_cast<double>(ny - 1);
    const double cx = 0.5 * static_cast<double>(nx - 1);
    const Path rings_ct = dir / "es_spiral_rings.npy";
    {
        Array rings{{nz, ny, nx}, std::vector<double>(nz * ny * nx)};
        for (std::size_t z = 0; z < nz; ++z)
            for (std::size_t y = 0; y < ny; ++y)
                for (std::size_t x = 0; x < nx; ++x) {
                    const double r = std::hypot(static_cast<double>(x) - cx, static_cast<double>(y) - cy);
                    rings.data[(z * ny + y) * nx + x] =
                        std::sin(2.0 * std::numbers::pi * r / 8.0) > 0.0 ? 255.0 : 0.0;
                }
        save_array(rings_ct, rings, "|u1");
    }

    auto make_base = [&] {
        ReconstructOptions o;
        o.ct = rings_ct;
        o.voxel_um = 1.0;
        o.z_range = {1, 5};
        o.frame = "synthetic/es-spiral-audit";
        o.sheet_step = 1.0;
        o.spiral = true;
        o.flattening = "turn-slim";
        o.umbilicus = {{23.5, 23.5, 0.0}, {23.5, 23.5, 6.0}};
        o.handedness = 1;
        o.phase = 0.25;
        o.write_npy = false;
        o.offsets_um = {0.0};
        o.audit = true;
        return o;
    };

    // 1) Default single level (omitted level flags) -> products/tifxyz
    std::int64_t default_turn = 0;
    {
        ReconstructOptions o = make_base();
        RunOptions run;
        run.output = dir / "es_spiral_single";
        run.binary_sha256 = dummy_binary_sha();

        const auto res = parse_json(reconstruct(o, run));
        check(res.at("status").str() == "COMPLETE", "es spiral single-level status");
        check(res.at("stages").at("audit").at("kind").str() == "spiral-quality",
              "es spiral single-level audit kind");
        check(fs::is_regular_file(run.output / "spiral_quality" / "SPIRAL-QUALITY.json"),
              "es spiral single-level SPIRAL-QUALITY.json written");

        const auto es_cfg = read_json(run.output / "configs" / "extract_sheet.json");
        default_turn = static_cast<std::int64_t>(std::llround(es_cfg.at("level").number()));
        const auto sq_cfg = read_json(run.output / "configs" / "spiral_quality.json");
        const auto& turns = sq_cfg.at("turns").array();
        check(turns.size() == 1, "es spiral single-level turns count");
        check(turns[0].at("turn").integer() == default_turn, "es spiral single-level turn key");
        check(turns[0].at("tifxyz").str() == (run.output / "products" / "tifxyz").string(),
              "es spiral single-level tifxyz path");
        const auto sq_rep = read_json(run.output / "spiral_quality" / "SPIRAL-QUALITY.json");
        check(sq_rep.at("per_turn").array().size() == 1 &&
                  sq_rep.at("per_turn").array()[0].at("turn").integer() == default_turn,
              "es spiral single-level SPIRAL-QUALITY per_turn");

        // Idempotent replay reuses SPIRAL-QUALITY.json.
        const auto replay = parse_json(reconstruct(o, run));
        check(replay.at("status").str() == "COMPLETE", "es spiral single-level replay");
    }

    // 2) Explicit --levels -> products/sheet-XXXX/tifxyz
    {
        ReconstructOptions o = make_base();
        o.levels = {static_cast<double>(default_turn - 1), static_cast<double>(default_turn)};
        RunOptions run;
        run.output = dir / "es_spiral_levels";
        run.binary_sha256 = dummy_binary_sha();

        const auto res = parse_json(reconstruct(o, run));
        check(res.at("status").str() == "COMPLETE", "es spiral levels status");
        check(res.at("stages").at("audit").at("kind").str() == "spiral-quality",
              "es spiral levels audit kind");
        check(fs::is_regular_file(run.output / "spiral_quality" / "SPIRAL-QUALITY.json"),
              "es spiral levels SPIRAL-QUALITY.json written");

        const auto sq_cfg = read_json(run.output / "configs" / "spiral_quality.json");
        const auto& turns = sq_cfg.at("turns").array();
        check(turns.size() == 2, "es spiral levels turns count");
        check(turns[0].at("turn").integer() == default_turn - 1, "es spiral levels turn[0]");
        check(turns[0].at("tifxyz").str() ==
                  (run.output / "products" / "sheet-0000" / "tifxyz").string(),
              "es spiral levels tifxyz[0]");
        check(turns[1].at("turn").integer() == default_turn, "es spiral levels turn[1]");
        check(turns[1].at("tifxyz").str() ==
                  (run.output / "products" / "sheet-0001" / "tifxyz").string(),
              "es spiral levels tifxyz[1]");
        const auto sq_rep = read_json(run.output / "spiral_quality" / "SPIRAL-QUALITY.json");
        check(sq_rep.at("per_turn").array().size() == 2 &&
                  sq_rep.at("per_turn").array()[0].at("turn").integer() == default_turn - 1 &&
                  sq_rep.at("per_turn").array()[1].at("turn").integer() == default_turn,
              "es spiral levels SPIRAL-QUALITY per_turn");
    }

    // 3) --level-range -> expanded integer turns under products/sheet-XXXX/tifxyz
    {
        ReconstructOptions o = make_base();
        o.level_range = {default_turn - 1, default_turn};
        RunOptions run;
        run.output = dir / "es_spiral_level_range";
        run.binary_sha256 = dummy_binary_sha();

        const auto res = parse_json(reconstruct(o, run));
        check(res.at("status").str() == "COMPLETE", "es spiral level_range status");
        check(res.at("stages").at("audit").at("kind").str() == "spiral-quality",
              "es spiral level_range audit kind");
        check(fs::is_regular_file(run.output / "spiral_quality" / "SPIRAL-QUALITY.json"),
              "es spiral level_range SPIRAL-QUALITY.json written");

        const auto sq_cfg = read_json(run.output / "configs" / "spiral_quality.json");
        const auto& turns = sq_cfg.at("turns").array();
        check(turns.size() == 2, "es spiral level_range turns count");
        check(turns[0].at("turn").integer() == default_turn - 1, "es spiral level_range turn[0]");
        check(turns[0].at("tifxyz").str() ==
                  (run.output / "products" / "sheet-0000" / "tifxyz").string(),
              "es spiral level_range tifxyz[0]");
        check(turns[1].at("turn").integer() == default_turn, "es spiral level_range turn[1]");
        check(turns[1].at("tifxyz").str() ==
                  (run.output / "products" / "sheet-0001" / "tifxyz").string(),
              "es spiral level_range tifxyz[1]");
        const auto sq_rep = read_json(run.output / "spiral_quality" / "SPIRAL-QUALITY.json");
        check(sq_rep.at("per_turn").array().size() == 2 &&
                  sq_rep.at("per_turn").array()[0].at("turn").integer() == default_turn - 1 &&
                  sq_rep.at("per_turn").array()[1].at("turn").integer() == default_turn,
              "es spiral level_range SPIRAL-QUALITY per_turn");
    }
}

void test_nn_pipeline(const Path& cli, const Path& worker) {
    using namespace inference;
    Workspace ws;
    synthetic_ct();
    fibre_checkpoint("qual-nw.pt", false, "network_weights");
    winding_checkpoint("ramp.pt", Model::ramp);

    const std::string qual_pin = digest("qual-nw.pt");
    const std::string wsm_pin = digest("ramp.pt");

    // 1) Mismatched WSM pin must fail before inference.
    const std::string wrong_pin(64, '0');
    {
        Args bad{cli, "reconstruct",
                 "--ct", "ct.npy",
                 "--voxel-um", "8",
                 "--frame", "synthetic/ramp",
                 "--provider", worker,
                 "--device", "cpu",
                 "--wsm", "ramp.pt",
                 "--wsm-sha256", wrong_pin,
                 "--wsm-window", "32",
                 "--wsm-ratio", "2",
                 "--fibres-model", "qual-nw.pt",
                 "--fibres-sha256", qual_pin,
                 "--fibres-window", "64",
                 "--fibres-border", "16",
                 "--pair-lags", "32",
                 "--output", "bad-pin"};
        (void)run(bad, {}, {}, 120, "SHA-256 mismatch");
        check(!fs::exists("bad-pin/winding/winding-surface/winding_tiles.json"),
              "bad WSM pin must not publish tiles");
    }

    // 2) Full 5-stage neural reconstruct in ONE command with two distinct checkpoints
    //    while parent SPREZZATURA_NN_CHECKPOINT_SHA256 conflicts with both.
    Args ok{cli, "reconstruct",
            "--ct", "ct.npy",
            "--voxel-um", "8",
            "--frame", "synthetic/ramp",
            "--provider", worker,
            "--device", "cpu",
            "--wsm", "ramp.pt",
            "--wsm-sha256", wsm_pin,
            "--wsm-window", "32",
            "--wsm-ratio", "2",
            "--fibres-model", "qual-nw.pt",
            "--fibres-sha256", qual_pin,
            "--fibres-window", "64",
            "--fibres-border", "16",
            "--pair-lags", "32",
            "--guards", "safe",
            "--offsets", "-8,0,8",
            "--slab-cells", "4",
            "--audit",
            "--max-error-sheets", "0.25",
            "--max-stretch", "2.0",
            "--output", "full-nn"};
    const auto out = parse_json(run(ok, wrong_pin, {}, 180));
    check(out.at("status").str() == "COMPLETE", "full NN reconstruct status");
    check(out.at("stages").at("fibres").at("checkpoint_sha256").str() == qual_pin, "fibres pin recorded");
    check(out.at("stages").at("winding").at("checkpoint_sha256").str() == wsm_pin, "WSM pin recorded");
    check(out.at("stages").at("field").at("global_converged").boolean(), "field converged");
    check(out.at("stages").at("field").at("stencil_rows").size_value() > 0, "fibre pairs reached solver");
    check(fs::is_regular_file("full-nn/fibres/pairs.bin"), "pairs.bin created");
    check(fs::is_regular_file("full-nn/winding/winding-surface/winding_tiles.json"), "winding_tiles.json created");
    check(fs::is_regular_file("full-nn/audit/AUDIT.json"), "audit/AUDIT.json created");
    check(fs::is_regular_file("full-nn/RECONSTRUCT.json"), "RECONSTRUCT.json created");

    // 3) Re-running on sealed winding/ with a mismatched --wsm-sha256 must fail.
    Args sealed_bad = ok;
    for (std::size_t i = 0; i + 1 < sealed_bad.size(); ++i)
        if (sealed_bad[i] == "--wsm-sha256") sealed_bad[i + 1] = wrong_pin;
    (void)run(sealed_bad, {}, {}, 120, "SHA-256 mismatch");

    // 4) Multi-window winding reconstruct emits contiguous grid IDs and real overlap edges.
    {
        Array ct_multi{{32, 32, 48}, std::vector<double>(32 * 32 * 48)};
        for (std::size_t z = 0; z < 32; ++z)
            for (std::size_t y = 0; y < 32; ++y)
                for (std::size_t x = 0; x < 48; ++x)
                    ct_multi.data[(z * 32 + y) * 48 + x] =
                        ((x == 23 || x == 39) && std::abs(static_cast<int>(y) - 16) <= 4)
                            ? 240.0
                            : static_cast<double>(10 + 3 * x + z);
        save_array("ct_multi.npy", ct_multi, "|u1");
        Args multi{cli, "reconstruct",
                   "--ct", "ct_multi.npy",
                   "--voxel-um", "8",
                   "--frame", "synthetic/ramp-multi",
                   "--provider", worker,
                   "--device", "cpu",
                   "--wsm", "ramp.pt",
                   "--wsm-sha256", wsm_pin,
                   "--wsm-window", "32",
                   "--wsm-overlap", "8",
                   "--wsm-ratio", "2",
                   "--until", "winding",
                   "--output", "multi-wsm"};
        const auto mout = parse_json(run(multi, {}, {}, 180));
        check(mout.at("status").str() == "COMPLETE", "multi-wsm status");
        check(mout.at("stages").at("winding").at("windows").size_value() == 2, "multi-wsm window count");
        const auto plan = read_json("multi-wsm/winding/winding-surface/PLAN.json");
        const auto& wins = plan.at("windows").array();
        check(wins.size() == 2 &&
                  wins[0].at("id").str() == "w00000_00000_00000" &&
                  wins[1].at("id").str() == "w00000_00000_00001",
              "multi-wsm contiguous grid IDs");
        const auto tiles = read_json("multi-wsm/winding/winding-surface/winding_tiles.json");
        check(tiles.at("sync").at("overlap_edges").size_value() == 1, "multi-wsm overlap_edges == 1");
        check(tiles.at("sync").at("frustrated_edges").size_value() == 0, "multi-wsm frustrated_edges == 0");
    }

    // 5) Default wsm_air_max == 0 skips all-zero uint8 windows; negative disables air skipping.
    {
        Array ct_air{{32, 32, 64}, std::vector<double>(32 * 32 * 64, 0.0)};
        for (std::size_t z = 0; z < 32; ++z)
            for (std::size_t y = 0; y < 32; ++y)
                for (std::size_t x = 0; x < 32; ++x)
                    ct_air.data[(z * 32 + y) * 64 + x] =
                        (x == 23 && std::abs(static_cast<int>(y) - 16) <= 4)
                            ? 240.0
                            : static_cast<double>(10 + 3 * x + z);
        save_array("ct_air.npy", ct_air, "|u1");

        Args def_air{cli, "reconstruct",
                     "--ct", "ct_air.npy",
                     "--voxel-um", "8",
                     "--frame", "synthetic/air-default",
                     "--provider", worker,
                     "--device", "cpu",
                     "--wsm", "ramp.pt",
                     "--wsm-sha256", wsm_pin,
                     "--wsm-window", "32",
                     "--wsm-overlap", "8",
                     "--wsm-ratio", "2",
                     "--until", "winding",
                     "--output", "air-default"};
        const auto dout = parse_json(run(def_air, {}, {}, 180));
        check(dout.at("status").str() == "COMPLETE", "air-default status");
        const auto dplan = read_json("air-default/winding/winding-surface/PLAN.json");
        check(dplan.has("air_max") && dplan.at("air_max").number() == 0.0, "air-default PLAN air_max == 0");
        const auto dtiles = read_json("air-default/winding/winding-surface/winding_tiles.json");
        check(dtiles.at("sync").at("overlap_edges").size_value() > 0, "air-default overlap_edges > 0");
        const auto& dwins = dplan.at("windows").array();
        check(dwins.size() == 3, "air-default expected 3 windows");
        const auto dprob_air = wf::flow::load_npz(
            "air-default/winding/winding-surface/tiles/w00000_00000_00002.npz", "surface_prob");
        double dmax_air = 0.0;
        for (double v : dprob_air.data) dmax_air = std::max(dmax_air, std::abs(v));
        check(dmax_air == 0.0, "air-default trailing zero window must be skipped as air");

        Args no_air = def_air;
        no_air.back() = "air-disabled";
        no_air.push_back("--wsm-air-max");
        no_air.push_back("-1");
        const auto nout = parse_json(run(no_air, {}, {}, 180));
        check(nout.at("status").str() == "COMPLETE", "air-disabled status");
        const auto nplan = read_json("air-disabled/winding/winding-surface/PLAN.json");
        check(!nplan.has("air_max"), "air-disabled PLAN must omit air_max");
        const auto nprob_air = wf::flow::load_npz(
            "air-disabled/winding/winding-surface/tiles/w00000_00000_00002.npz", "surface_prob");
        double nmax_air = 0.0;
        for (double v : nprob_air.data) nmax_air = std::max(nmax_air, std::abs(v));
        check(nmax_air > 0.0, "air-disabled trailing zero window must be inferred");
    }
}

} // namespace

int main(int argc, char** argv) try {
    if (argc == 4 && std::string(argv[1]) == "--nn") {
        test_nn_pipeline(fs::canonical(argv[2]), fs::canonical(argv[3]));
        return 0;
    }
    check(argc == 1, "usage: workflow_reconstruct_test [--nn CLI WORKER]");
    TempDir tmp;
    test_validations(tmp.path);
    test_classical_replay_and_continue(tmp.path);
    test_spiral_slice(tmp.path);
    test_sheet_lock_fibre_slim(tmp.path);
    test_extract_sheet_and_advanced_options(tmp.path);
    test_extract_sheet_spiral_audit(tmp.path);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
