#include "wf/benchmark.hpp"
#include "wf/json.hpp"

#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using namespace wf::flow;
namespace fs = std::filesystem;

void check(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("benchmark_test: " + msg);
}

struct TempDir {
    Path path;
    explicit TempDir(const std::string& tag) {
        const auto base = fs::temp_directory_path() / ("spz_bench_test_" + tag);
        fs::remove_all(base);
        fs::create_directories(base);
        path = base;
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void test_synthetic_cpu_stages() {
    TempDir td("cpu");
    BenchmarkOptions opt;
    opt.mode = "synthetic";
    opt.seconds = 0.5;
    opt.field_nodes = 24;
    opt.mesh_nodes = 28;
    opt.scroll_shape = {24300, 6400, 6400};
    opt.voxel_um = 8.64;
    opt.field_spacing_um = 17.28;
    opt.scroll_turns = 50;
    opt.sheet_lock = true;
    opt.flattening = "fibre-slim";

    RunOptions run;
    run.output = td.path / "bench_out";
    run.binary_sha256 = std::string(64, 'a');

    const Json doc = parse_json(benchmark(opt, run));
    check(doc.at("schema").str() == "sprezzatura-benchmark-v1", "schema mismatch");
    check(doc.at("status").str() == "COMPLETE", "expected COMPLETE status");
    check(doc.at("scope").str() == "performance_benchmark_only", "scope mismatch");
    check(doc.at("physical_review").str() == "unassessed", "physical_review mismatch");
    check(fs::is_regular_file(run.output / "BENCHMARK.json"), "missing BENCHMARK.json");

    const auto& stages = doc.at("stages");
    check(stages.at("winding").at("status").str() == "SKIPPED", "winding should be SKIPPED without --wsm");
    check(stages.at("fibres").at("status").str() == "SKIPPED", "fibres should be SKIPPED without --fibres-model");

    const auto& fld = stages.at("field");
    check(fld.at("status").str() == "OK", "field status");
    check(fld.at("passes").size_value() >= 1, "field passes");
    check(fld.at("scroll_iterations_assumed").size_value() == 60, "amg default scroll_iterations should be 60");
    check(fld.at("avg_iterations_per_pass").number() >= 1.0, "field avg_iterations_per_pass");
    check(fld.at("node_iterations_per_second").number() > 0.0, "field rate");
    check(fld.at("scroll_seconds").number() > 0.0, "field scroll eta");

    const auto& msh = stages.at("mesh");
    check(msh.at("status").str() == "OK", "mesh status");
    check(msh.at("sheet_lock").boolean() == true, "mesh sheet_lock");
    check(msh.at("vertices_total").size_value() > 0, "mesh vertices_total");
    check(msh.at("faces_per_second").number() > 0.0, "mesh faces rate");
    check(msh.at("per_turn_seconds").number() > 0.0, "mesh per_turn eta");
    check(msh.at("lock_seconds").number() >= 0.0, "mesh lock_seconds");

    const auto& slm = stages.at("slim");
    check(slm.at("status").str() == "OK", "slim status");
    check(slm.at("flattening").str() == "fibre-slim", "slim flattening");
    check(slm.at("faces_per_second").number() > 0.0, "slim faces rate");
    check(slm.at("pixels_per_second").number() > 0.0, "slim raster rate");
    check(slm.at("per_turn_seconds").number() > 0.0, "slim per_turn eta");

    const auto& presets = doc.at("scroll_presets").array();
    check(presets.size() == 3, "expected 3 scroll presets");
    check(presets[0].at("name").str() == "PHerc1447", "first preset PHerc1447");
    check(doc.at("eta_summary").at("winding_hours_mean").is_null(), "unmeasured winding should be null");
    check(doc.at("eta_summary").at("fibres_hours_mean").is_null(), "unmeasured fibres should be null");
    check(doc.at("eta_summary").at("field_hours").number() > 0.0, "eta field_hours");
    check(doc.at("eta_summary").at("phase_b_per_turn_minutes").number() > 0.0, "eta phase_b_per_turn_minutes");
    check(doc.at("eta_summary").at("stages_included").array().size() == 3, "3 stages included");
    check(doc.at("eta_summary").at("stages_missing").array().size() == 2, "2 stages missing");
}

void test_lscm_and_slim_modes() {
    TempDir td("modes");
    for (const char* mode_c : {"slim", "lscm"}) {
        const std::string mode(mode_c);
        BenchmarkOptions opt;
        opt.stages = {"slim"};
        opt.seconds = 0.5;
        opt.mesh_nodes = 28;
        opt.flattening = mode;
        RunOptions run;
        run.output = td.path / ("out_" + mode);
        run.binary_sha256 = std::string(64, 'b');
        const Json doc = parse_json(benchmark(opt, run));
        check(doc.at("stages").at("slim").at("status").str() == "OK", "failed flattening mode " + mode);
        check(doc.at("stages").at("slim").at("flattening").str() == mode, "flattening name " + mode);
        check(doc.at("stages").at("slim").at("last_stretch_p95").is_null(), "non-fibre-slim stretch should be null");
    }
}

void test_cancellation_reports_cancelled() {
    TempDir td("cancel");
    BenchmarkOptions opt;
    opt.stages = {"field", "mesh"};
    opt.seconds = 0.5;
    opt.field_nodes = 24;
    opt.mesh_nodes = 28;
    RunOptions run;
    run.output = td.path / "out_cancel";
    run.binary_sha256 = std::string(64, 'd');
    run.stop = []() { return true; };
    const Json doc = parse_json(benchmark(opt, run));
    check(doc.at("status").str() == "CANCELLED", "expected CANCELLED top status");
    check(doc.at("stages").at("field").at("status").str() == "CANCELLED", "expected field CANCELLED");
    check(doc.at("stages").at("mesh").at("status").str() == "CANCELLED", "expected mesh CANCELLED");
}

void test_validation_rejects_bad_inputs() {
    TempDir td("invalid");
    auto expect_throw = [&](BenchmarkOptions opt, const std::string& name) {
        RunOptions run;
        run.output = td.path / name;
        run.binary_sha256 = std::string(64, 'c');
        bool threw = false;
        try {
            (void)benchmark(opt, run);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "expected invalid_argument for " + name);
    };

    {
        BenchmarkOptions o;
        o.stages = {"unknown"};
        expect_throw(o, "bad_stage");
    }
    {
        BenchmarkOptions o;
        o.seconds = 0.1;
        expect_throw(o, "bad_seconds");
    }
    {
        BenchmarkOptions o;
        o.mode = "real";
        expect_throw(o, "real_no_ct");
    }
    {
        BenchmarkOptions o;
        o.occupied = 1.5;
        expect_throw(o, "bad_occupied");
    }
    {
        BenchmarkOptions o;
        o.flattening = "cuda-slim";
        expect_throw(o, "cudss_missing");
    }
    {
        BenchmarkOptions o;
        o.scroll_shape = {0, 64, 64};
        expect_throw(o, "bad_scroll_shape");
    }
    {
        BenchmarkOptions o;
        o.scroll_iterations = 0;
        expect_throw(o, "bad_scroll_iterations");
    }
    {
        BenchmarkOptions o;
        o.pitch_um = -1.0;
        expect_throw(o, "bad_pitch");
    }
    {
        BenchmarkOptions o;
        o.solver_device = "cuda:0";
        o.preconditioner = "amg";
        expect_throw(o, "cuda_amg");
    }
    {
        BenchmarkOptions o;
        o.wsm_stride = 161;
        o.wsm_ratio = 2;
        expect_throw(o, "wsm_stride_unaligned");
    }
    {
        BenchmarkOptions o;
        o.fibres_window = 96;
        expect_throw(o, "fibres_window_not_mult64");
    }
    {
        BenchmarkOptions o;
        o.tracer = "ridge";
        o.fibres_border = 4;
        expect_throw(o, "ridge_border_too_small");
    }
}

}  // namespace

int main() {
    try {
        test_synthetic_cpu_stages();
        test_lscm_and_slim_modes();
        test_cancellation_reports_cancelled();
        test_validation_rejects_bad_inputs();
        std::cout << "workflow_benchmark_test: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
