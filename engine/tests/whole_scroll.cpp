#include "wf/whole_scroll.hpp"
#include "wf/arrays.hpp"
#include "wf/json.hpp"
#include "wf/pipeline.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {
namespace fs = std::filesystem;
using wf::flow::Array;
using wf::flow::Json;
using wf::flow::Path;
using wf::flow::RunOptions;
using wf::flow::WholeScrollExtractOptions;
using wf::flow::WholeScrollSolveOptions;
using wf::flow::compute_observed_field_range;
using wf::flow::parse_json;
using wf::flow::read_json;
using wf::flow::save_array;
using wf::flow::whole_scroll_extract;
using wf::flow::whole_scroll_solve;

constexpr const char* kFakeSha =
    "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

void check(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("whole_scroll_test: " + msg);
}

template <class Fn>
void reject(Fn&& fn, const std::string& needle, const std::string& label) {
    try {
        fn();
    } catch (const std::exception& e) {
        if (std::string(e.what()).find(needle) != std::string::npos) return;
        throw std::runtime_error(label + ": expected '" + needle + "', got '" + e.what() + "'");
    }
    throw std::runtime_error(label + ": expected error containing '" + needle + "'");
}

struct TempDir {
    Path path;
    TempDir() {
        std::string pattern = (fs::temp_directory_path() / "spz-whole-scroll-XXXXXX").string();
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

void write_text(const Path& p, const std::string& text) {
    fs::create_directories(p.parent_path());
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << text;
}

std::string read_text(const Path& p) {
    std::ifstream in(p, std::ios::binary);
    check(bool(in), "cannot read " + p.string());
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

Array make_curved_field(std::size_t nz, std::size_t ny, std::size_t nx) {
    Array a;
    a.shape = {nz, ny, nx};
    a.data.resize(nz * ny * nx);
    for (std::size_t z = 0; z < nz; ++z) {
        for (std::size_t y = 0; y < ny; ++y) {
            for (std::size_t x = 0; x < nx; ++x) {
                const double dy = static_cast<double>(y) - 0.5 * static_cast<double>(ny - 1);
                const double dx = static_cast<double>(x) - 0.5 * static_cast<double>(nx - 1);
                a.data[(z * ny + y) * nx + x] =
                    static_cast<double>(z) + 0.04 * dy * dx / static_cast<double>(nx);
            }
        }
    }
    return a;
}

Array make_ones_mask(std::size_t nz, std::size_t ny, std::size_t nx) {
    Array a;
    a.shape = {nz, ny, nx};
    a.data.assign(nz * ny * nx, 1.0);
    return a;
}

Array make_constant_ct(std::size_t nz, std::size_t ny, std::size_t nx, double val) {
    Array a;
    a.shape = {nz, ny, nx};
    a.data.assign(nz * ny * nx, val);
    return a;
}

// Writes a tiny executable POSIX shell stub for sprezzatura-scroll-cuda that logs argv
// and copies pre-created field/mask/compact_manifest files into the requested targets.
Path make_mock_solver(const Path& dir, const Path& log_file,
                      const Path& src_field, const Path& src_mask,
                      std::size_t nz, std::size_t ny, std::size_t nx) {
    const Path stub = dir / "mock_scroll_cuda.sh";
    std::string script =
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "printf '%s\\n' \"$*\" >> " + log_file.string() + "\n"
        "pack_dir=''\n"
        "schwarz_dir=''\n"
        "stitch_out=''\n"
        "stitch_mask=''\n"
        "args=(\"$@\")\n"
        "i=0\n"
        "while ((i < ${#args[@]})); do\n"
        "  case \"${args[$i]}\" in\n"
        "    --pack-compact) pack_dir=\"${args[$((i+1))]}\"; i=$((i+2)) ;;\n"
        "    --schwarz-bands) schwarz_dir=\"${args[$((i+1))]}\"; i=$((i+2)) ;;\n"
        "    --stitch-out) stitch_out=\"${args[$((i+1))]}\"; i=$((i+2)) ;;\n"
        "    --stitch-mask) stitch_mask=\"${args[$((i+1))]}\"; i=$((i+2)) ;;\n"
        "    *) i=$((i+1)) ;;\n"
        "  esac\n"
        "done\n"
        "if [[ -n $pack_dir ]]; then\n"
        "  mkdir -p \"$pack_dir\"\n"
        "  cat > \"$pack_dir/compact_manifest.json\" <<'EOF'\n"
        "{\"schema\":\"spzobs1-manifest-v1\",\"full_nz\":" + std::to_string(nz) +
        ",\"full_ny\":" + std::to_string(ny) + ",\"full_nx\":" + std::to_string(nx) +
        ",\"sp\":1.0,\"ox\":0.0,\"oy\":0.0,\"oz\":0.0,\"slabs\":[]}\n"
        "EOF\n"
        "fi\n"
        "if [[ -n $schwarz_dir ]]; then\n"
        "  mkdir -p \"$schwarz_dir\"\n"
        "  cp -f " + src_field.string() + " \"$stitch_out\"\n"
        "  cp -f " + src_mask.string() + " \"$stitch_mask\"\n"
        "  printf '%s\\n' '{\"schema\":\"wsm_schwarz_summary_v1\",\"num_bands\":1}' > \"$schwarz_dir/SCHWARZ_SUMMARY.json\"\n"
        "fi\n";
    write_text(stub, script);
    check(::chmod(stub.c_str(), 0755) == 0, "chmod mock solver failed");
    return stub;
}

void test_field_range() {
    TempDir tmp;
    const Path f = tmp.path / "field.npy";
    const Path m = tmp.path / "mask.npy";
    Array field;
    field.shape = {4, 4, 4};
    field.data.resize(64);
    Array mask = make_ones_mask(4, 4, 4);
    for (std::size_t i = 0; i < 64; ++i) field.data[i] = static_cast<double>(i);
    // Masked-out extreme outliers and NaN must be ignored.
    field.data[0] = -1.0e9;
    mask.data[0] = 0.0;
    field.data[63] = 1.0e9;
    mask.data[63] = 0.0;
    field.data[1] = std::numeric_limits<double>::quiet_NaN();
    save_array(f, field, "<f4");
    save_array(m, mask, "<u1");

    const Json r = compute_observed_field_range(f, m);
    check(r.at("count").size_value() == 61, "expected 61 finite observed voxels");
    check(std::abs(r.at("min").number() - 2.0) < 1e-6, "unexpected min");
    check(std::abs(r.at("max").number() - 62.0) < 1e-6, "unexpected max");
    check(std::abs(r.at("span").number() - 60.0) < 1e-6, "unexpected span");
    check(r.at("p05").number() >= 2.0 && r.at("p95").number() <= 62.0, "quantiles out of bounds");
    check(r.at("p05").number() < r.at("p50").number() && r.at("p50").number() < r.at("p95").number(),
          "quantiles not monotonic");
}

void test_validation() {
    TempDir tmp;
    const Path ct = tmp.path / "ct.npy";
    save_array(ct, make_constant_ct(8, 8, 8, 128.0), "<u1");
    const Path log = tmp.path / "log.txt";
    const Path f = tmp.path / "f.npy";
    const Path m = tmp.path / "m.npy";
    save_array(f, make_curved_field(8, 8, 8), "<f4");
    save_array(m, make_ones_mask(8, 8, 8), "<u1");
    const Path solver = make_mock_solver(tmp.path, log, f, m, 8, 8, 8);
    const Path compact = tmp.path / "compact";
    fs::create_directories(compact);
    const Path plan = tmp.path / "PLAN.json";
    write_text(plan, "{}");

    RunOptions run;
    run.output = tmp.path / "out";
    run.binary_sha256 = kFakeSha;

    {
        WholeScrollSolveOptions o;
        o.ct = ct;
        o.cuda_solver = solver;
        reject([&] { (void)whole_scroll_solve(o, run); }, "exactly one", "no source");
    }
    {
        WholeScrollSolveOptions o;
        o.ct = ct;
        o.cuda_solver = solver;
        o.plan = plan;
        o.compact_dir = compact;
        reject([&] { (void)whole_scroll_solve(o, run); }, "exactly one", "two sources");
    }
    {
        WholeScrollSolveOptions o;
        o.ct = ct;
        o.cuda_solver = solver;
        o.compact_dir = compact;
        o.devices = "0,bad";
        reject([&] { (void)whole_scroll_solve(o, run); }, "invalid --devices", "bad devices");
    }
    {
        WholeScrollSolveOptions o;
        o.ct = ct;
        o.cuda_solver = solver;
        o.compact_dir = compact;
        o.out_dtype = "bf16";
        reject([&] { (void)whole_scroll_solve(o, run); }, "invalid --out-dtype", "bad dtype");
    }
    {
        WholeScrollSolveOptions o;
        o.ct = ct;
        o.cuda_solver = solver;
        o.compact_dir = compact;
        o.rtol = 1.5;
        reject([&] { (void)whole_scroll_solve(o, run); }, "invalid --rtol", "bad rtol");
    }
    {
        WholeScrollSolveOptions o;
        o.ct = ct;
        o.cuda_solver = solver;
        o.compact_dir = compact;
        o.vram_util = 0.05;
        reject([&] { (void)whole_scroll_solve(o, run); }, "invalid --vram-util", "bad vram-util");
    }
    {
        WholeScrollSolveOptions o;
        o.ct = ct;
        o.cuda_solver = solver;
        o.compact_dir = compact;
        reject([&] { (void)whole_scroll_solve(o, run); }, "--ct-voxel-um is required", "missing voxel");
    }
    {
        WholeScrollSolveOptions o;
        o.ct = ct;
        o.cuda_solver = solver;
        o.plan = plan;
        reject([&] { (void)whole_scroll_solve(o, run); }, "missing --checkpoint", "missing checkpoint");
    }
    {
        const Path run_dir = tmp.path / "fake_run";
        fs::create_directories(run_dir);
        write_text(run_dir / "PHASE_A_RECEIPT.json",
                   R"({"ct":{"path":"x","sha256":"0"},"ct_grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1]},"grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1]},"field":{"path":"f","sha256":"0"},"mask":{"path":"m","sha256":"0"},"field_range":{"min":0,"max":10,"p05":1,"p95":9}})");
        WholeScrollExtractOptions e;
        e.run_dir = run_dir;
        e.levels = "auto:0";
        RunOptions erun = run;
        erun.output = run_dir / "sheets";
        reject([&] { (void)whole_scroll_extract(e, erun); }, "invalid auto:N", "bad auto:0");

        e.levels = "1,2";
        erun.output = run_dir;
        reject([&] { (void)whole_scroll_extract(e, erun); }, "must not equal or contain", "output equals run");
    }
}

void test_solve_and_extract_e2e() {
    TempDir tmp;
    constexpr std::size_t kZ = 12, kY = 12, kX = 12;
    const Path ct = tmp.path / "ct.npy";
    const Path src_field = tmp.path / "src_field.npy";
    const Path src_mask = tmp.path / "src_mask.npy";
    save_array(ct, make_constant_ct(kZ, kY, kX, 128.0), "<u1");
    save_array(src_field, make_curved_field(kZ, kY, kX), "<f4");
    save_array(src_mask, make_ones_mask(kZ, kY, kX), "<u1");

    const Path log_file = tmp.path / "solver_calls.log";
    const Path mock_solver = make_mock_solver(tmp.path, log_file, src_field, src_mask, kZ, kY, kX);

    // 1. Compact-dir solve with pairs + Huber + IRLS.
    const Path compact = tmp.path / "compact_in";
    fs::create_directories(compact);
    write_text(compact / "compact_manifest.json",
               R"({"schema":"spzobs1-manifest-v1","full_nz":12,"full_ny":12,"full_nx":12,"sp":1.0,"ox":0.0,"oy":0.0,"oz":0.0,"slabs":[]})");
    const Path pairs = tmp.path / "pairs.bin";
    write_text(pairs, "SPZPAIR1-DUMMY");

    RunOptions run_a;
    run_a.output = tmp.path / "run_compact";
    run_a.binary_sha256 = kFakeSha;

    WholeScrollSolveOptions so;
    so.ct = ct;
    so.compact_dir = compact;
    so.ct_voxel_um = 1.0;
    so.ct_origin_xyz = {2.0, 3.0, 4.0};
    so.pairs = pairs;
    so.alpha_fib = 25.0;
    so.min_pair_weight = 0.2;
    so.huber_wsm = 0.5;
    so.huber_pairs = 0.25;
    so.max_lag = 64;
    so.irls_steps = 2;
    so.cuda_solver = mock_solver;
    so.devices = "0,1";
    so.out_dtype = "fp32";

    const Json receipt = parse_json(whole_scroll_solve(so, run_a));
    check(receipt.at("schema").str() == "sprezzatura-whole-scroll-phase-a-v1", "phase A schema");
    check(!receipt.at("physical_acceptance").boolean(), "physical_acceptance must be false");
    check(receipt.at("physical_review").str() == "unassessed", "physical_review must be unassessed");
    check(receipt.at("pairs").at("alpha_fib").number() == 25.0, "pairs alpha_fib");
    check(fs::is_regular_file(run_a.output / "PHASE_A_RECEIPT.json"), "receipt file missing");
    check(fs::is_regular_file(run_a.output / "field_range.json"), "field_range file missing");
    const std::string calls = read_text(log_file);
    check(calls.find("--from-compact") != std::string::npos, "missing --from-compact");
    check(calls.find("--pairs-file " + fs::canonical(pairs).string()) != std::string::npos,
          "missing --pairs-file");
    check(calls.find("--src-origin 2 3 4 25 0.2 0.5 2 32 64 0.25") != std::string::npos,
          "unexpected Huber/pairs args: " + calls);

    // 2. Winding manifest v1 and paged-v1 pack invocations.
    const Path mv1 = tmp.path / "winding_v1.json";
    write_text(mv1,
               R"({"schema":"winding-tiles-v1","frame":"test","voxel_um":2.0,"tiles":[{"origin_xyz":[0,0,10],"shape_zyx":[4,12,12]},{"origin_xyz":[0,0,18],"shape_zyx":[8,12,12]}]})");
    fs::remove(log_file);
    {
        WholeScrollSolveOptions mo;
        mo.ct = ct;
        mo.winding_manifest = mv1;
        mo.ct_voxel_um = 1.0;
        mo.cuda_solver = mock_solver;
        RunOptions rm = run_a;
        rm.output = tmp.path / "run_mv1";
        const Json r = parse_json(whole_scroll_solve(mo, rm));
        check(r.at("frame").str() == "test", "manifest v1 frame");
        const std::string mc = read_text(log_file);
        check(mc.find("--from-winding " + fs::canonical(mv1).string() + " 0 12 --pack-compact") != std::string::npos,
              "unexpected v1 m_nz args: " + mc);
    }

    const Path mpdir = tmp.path / "paged";
    fs::create_directories(mpdir);
    write_text(mpdir / "winding_tiles.json",
               R"({"schema":"winding-tiles-paged-v1","frame":"paged_f","voxel_um":2.0,"pages":["h0","h1"]})");
    write_text(mpdir / "signed-tiles-0.json",
               R"([[{"origin_xyz":[0,0,20],"shape_zyx":[4,12,12]},1]])");
    write_text(mpdir / "signed-tiles-1.json",
               R"([[{"origin_xyz":[0,0,28],"shape_zyx":[8,12,12]},-1]])");
    fs::remove(log_file);
    {
        WholeScrollSolveOptions mo;
        mo.ct = ct;
        mo.winding_manifest = mpdir / "winding_tiles.json";
        mo.ct_voxel_um = 1.0;
        mo.cuda_solver = mock_solver;
        RunOptions rm = run_a;
        rm.output = tmp.path / "run_paged";
        const Json r = parse_json(whole_scroll_solve(mo, rm));
        check(r.at("frame").str() == "paged_f", "paged manifest frame");
        const std::string mc = read_text(log_file);
        check(mc.find(" 0 12 --pack-compact") != std::string::npos, "unexpected paged m_nz args: " + mc);
    }

    // 3. Real in-process Phase B extract + verify_tifxyz + audit_surface.
    WholeScrollExtractOptions eo;
    eo.run_dir = run_a.output;
    eo.levels = "auto:2";
    eo.z_band_planes = 0;
    eo.sheet_lock = false;
    eo.audit = true;
    eo.max_error_sheets = 0.05;
    eo.max_stretch = 2.0;

    RunOptions run_b;
    run_b.output = run_a.output / "sheets";
    run_b.binary_sha256 = kFakeSha;

    const Json summary = parse_json(whole_scroll_extract(eo, run_b));
    check(summary.at("schema").str() == "sprezzatura-whole-scroll-phase-b-v1", "phase B schema");
    check(summary.at("count").size_value() >= 2, "expected >= 2 extracted sheets");
    check(summary.at("audit_failures").size_value() == 0, "expected 0 audit failures");
    check(!summary.at("physical_acceptance").boolean(), "phase B physical_acceptance must be false");
    check(summary.at("physical_review").str() == "unassessed", "phase B physical_review");
    for (const auto& s : summary.at("sheets").array()) {
        check(s.at("verify").str() == "PASS", "sheet verify != PASS");
        check(s.at("audit").str() == "NUMERICAL_CHECKS_PASSED", "sheet audit failed");
    }

    // 4. Audit failure path: reuse valid receipt with tight error/stretch limits.
    {
        RunOptions run_fail;
        run_fail.output = tmp.path / "sheets_fail";
        run_fail.binary_sha256 = kFakeSha;
        eo.max_error_sheets = 1e-9;
        eo.max_stretch = 1.00001;
        reject([&] { (void)whole_scroll_extract(eo, run_fail); }, "sheet audit(s) failed", "audit failure");
        const Json fail_summary = read_json(run_fail.output / "EXTRACT_SUMMARY.json");
        check(fail_summary.at("audit_failures").size_value() > 0, "expected audit_failures > 0");
        bool saw_fail = false;
        for (const auto& s : fail_summary.at("sheets").array()) {
            const std::string st = s.at("audit").str();
            if (st == "FAILED" || st == "REVIEW_REQUIRED") saw_fail = true;
        }
        check(saw_fail, "expected FAILED or REVIEW_REQUIRED status in EXTRACT_SUMMARY.json");
    }
}

} // namespace

int main() {
    test_field_range();
    test_validation();
    test_solve_and_extract_e2e();
    std::cout << "whole_scroll tests passed\n";
    return 0;
}
