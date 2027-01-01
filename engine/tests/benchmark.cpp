#include "wf/benchmark.hpp"
#include "wf/events.hpp"
#include "wf/json.hpp"
#include "../src/workflow/subprocess_exec.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>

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
    check(fld.at("solver_backend").str() == "wf_cpu", "field solver_backend should be wf_cpu");
    check(fld.at("passes").size_value() >= 1, "field passes");
    check(fld.at("scroll_iterations_assumed").size_value() == 60, "amg default scroll_iterations should be 60");
    check(fld.at("prepare_seconds").number() == 0.0, "wf_cpu prepare_seconds should not count synthetic fixture gen");
    check(fld.at("scroll_seconds_prepare").number() == 0.0, "wf_cpu scroll_seconds_prepare should be 0");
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

void test_paris4_cuda_solver_mock() {
    TempDir td("cuda_mock");
    const Path mock = td.path / "mock_paris4_cuda.sh";
    {
        std::ofstream out(mock);
        out << "#!/bin/sh\n"
            << "nz=$2; ny=$3; nx=$4\n"
            << "nodes=$((nz * ny * nx))\n"
            << "echo \"BENCH device=\\\"MockGPU\\\" dims=${nz}x${ny}x${nx} nodes=${nodes} "
               "prec=mixed smoother=rbgs coarsen=arith graph=1 levels=6 M=127 iters=40 "
               "true_rel=0.0025 setup_s=0.01 pcg_s=0.20 total_s=0.21 vram_gb=0.65 "
               "stream_gbps=1450 est_eff_gbps=980\"\n";
    }
    check(::chmod(mock.c_str(), 0755) == 0, "chmod mock cuda solver");

    BenchmarkOptions opt;
    opt.stages = {"field"};
    opt.seconds = 0.5;
    opt.solver_device = "cuda:0";
    opt.cuda_solver = mock;
    opt.scroll_shape = {24300, 6400, 6400};
    opt.voxel_um = 8.64;
    opt.field_spacing_um = 17.28;

    RunOptions run;
    run.output = td.path / "bench_cuda_mock";
    run.binary_sha256 = std::string(64, 'e');

    const Json doc = parse_json(benchmark(opt, run));
    check(doc.at("status").str() == "COMPLETE", "mock cuda COMPLETE");
    const auto& fld = doc.at("stages").at("field");
    check(fld.at("status").str() == "OK", "mock cuda field OK");
    check(fld.at("solver_backend").str() == "paris4_cuda_mg_pcg", "mock cuda solver_backend");
    check(fld.at("preconditioner").str() == "schwarz-cuda", "mock cuda auto preconditioner");
    check(fld.at("nodes").size_value() == 64ULL * 512ULL * 512ULL, "mock cuda default 64x512x512 grid");
    check(fld.at("scroll_iterations_assumed").size_value() == 300, "mock cuda default 300 iters");
    check(fld.at("last_converged").boolean() == false, "mock cuda last_converged false at 0.0025");
    check(std::abs(fld.at("stream_gbps").number() - 1450.0) < 1e-3, "mock cuda stream_gbps");
    check(std::abs(fld.at("effective_gbps").number() - 980.0) < 1e-3, "mock cuda effective_gbps");
    const double expected_nips = static_cast<double>(64ULL * 512ULL * 512ULL) * 40.0 / 0.20;
    check(std::abs(fld.at("node_iterations_per_second").number() - expected_nips) / expected_nips < 1e-4,
          "mock cuda node_iterations_per_second");
    const double target_h = doc.at("eta_summary").at("field_hours").number();
    const double preset0_h = doc.at("scroll_presets").array()[0].at("field_hours").number();
    check(std::abs(target_h - preset0_h) < 0.02, "target and PHerc1447 preset field_hours should match");

    // Verify true_rel <= 1e-12 sets last_converged = true, and device name containing key-like text does not break parser.
    const Path mock_conv = td.path / "mock_paris4_conv.sh";
    {
        std::ofstream out(mock_conv);
        out << "#!/bin/sh\n"
            << "nz=$2; ny=$3; nx=$4\n"
            << "nodes=$((nz * ny * nx))\n"
            << "echo \"BENCH device=\\\"GPU pcg_s=999\\\" dims=${nz}x${ny}x${nx} nodes=${nodes} "
               "prec=mixed smoother=rbgs coarsen=arith graph=1 levels=3 M=63 iters=12 "
               "true_rel=1e-13 setup_s=0.005 pcg_s=0.10 total_s=0.105 vram_gb=0.02 "
               "stream_gbps=1450 est_eff_gbps=980\"\n";
    }
    check(::chmod(mock_conv.c_str(), 0755) == 0, "chmod mock conv");
    BenchmarkOptions opt_conv = opt;
    opt_conv.cuda_solver = mock_conv;
    opt_conv.field_nodes = 32;
    RunOptions run_conv = run;
    run_conv.output = td.path / "bench_cuda_conv";
    const Json doc_conv = parse_json(benchmark(opt_conv, run_conv));
    check(doc_conv.at("stages").at("field").at("last_converged").boolean() == true,
          "mock cuda last_converged true at 1e-13");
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
        o.solver_device = "cuda:abc";
        expect_throw(o, "bad_solver_device");
    }
    {
        BenchmarkOptions o;
        o.solver_device = "cuda:01";
        expect_throw(o, "leading_zero_solver_device");
    }
    {
        BenchmarkOptions o;
        o.solver_device = "cpu";
        o.preconditioner = "schwarz-cuda";
        expect_throw(o, "cpu_schwarz_cuda");
    }
    {
        BenchmarkOptions o;
        o.solver_device = "cuda:0";
        o.preconditioner = "schwarz-cuda";
        o.cuda_solver = "none";
        expect_throw(o, "schwarz_cuda_without_binary");
    }
    {
        BenchmarkOptions o;
        o.cuda_solver = td.path / "missing_cuda_solver";
        expect_throw(o, "missing_cuda_solver");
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

void test_subprocess_exec_helper() {
    TempDir td("subproc_exec");

    // 1. Normal exit captures stdout and stderr.
    {
        SubprocessExecOptions opts;
        opts.error_prefix = "unit-test";
        const SubprocessResult res = run_subprocess_capture(
            "/bin/sh", {"-c", "printf 'hello-out\\n'; printf 'hello-err\\n' >&2"}, opts);
        check(!res.cancelled, "normal exit should not be cancelled");
        check(res.exit_code == 0, "normal exit code should be 0");
        check(res.output.find("hello-out") != std::string::npos, "missing stdout");
        check(res.output.find("hello-err") != std::string::npos, "missing stderr");
    }

    // 2. Non-zero exit preserves exit code and output.
    {
        SubprocessExecOptions opts;
        opts.error_prefix = "unit-test";
        const SubprocessResult res = run_subprocess_capture(
            "/bin/sh", {"-c", "printf 'boom-msg\\n' >&2; exit 7"}, opts);
        check(!res.cancelled, "non-zero exit should not be cancelled");
        check(res.exit_code == 7, "expected exit code 7");
        check(res.output.find("boom-msg") != std::string::npos, "missing non-zero output");
    }

    // 3. Head vs RollingTail capture limits.
    {
        const std::string payload = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
        SubprocessExecOptions head_opts;
        head_opts.error_prefix = "unit-test";
        head_opts.max_capture_bytes = 16;
        head_opts.capture_mode = SubprocessCaptureMode::Head;
        const SubprocessResult head_res = run_subprocess_capture(
            "/bin/sh", {"-c", "printf '%s' '" + payload + "'"}, head_opts);
        check(!head_res.cancelled && head_res.exit_code == 0, "head capture exit");
        check(head_res.output == payload.substr(0, 16),
              "head capture mismatch: got '" + head_res.output + "'");

        SubprocessExecOptions tail_opts;
        tail_opts.error_prefix = "unit-test";
        tail_opts.max_capture_bytes = 16;
        tail_opts.capture_mode = SubprocessCaptureMode::RollingTail;
        const SubprocessResult tail_res = run_subprocess_capture(
            "/bin/sh",
            {"-c", "printf '0123456789'; sleep 0.02; printf 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'"},
            tail_opts);
        check(!tail_res.cancelled && tail_res.exit_code == 0, "rolling-tail capture exit");
        check(tail_res.output == payload.substr(payload.size() - 16),
              "rolling-tail capture mismatch: got '" + tail_res.output + "'");
    }

    // 4. Cancellation (SIGTERM) + trailing partial-line streaming flush.
    {
        const Path log_file = td.path / "subproc.events.jsonl";
        events::Limits lim;
        lim.watchdog = false;
        lim.install_crash_handler = false;
        events::open(log_file, "subprocess_exec_test", std::string(64, 'f'), td.path, lim);
        SubprocessResult res;
        try {
            const auto start = std::chrono::steady_clock::now();
            SubprocessExecOptions opts;
            opts.error_prefix = "unit-test";
            opts.capture_mode = SubprocessCaptureMode::RollingTail;
            opts.stream_log_component = "test.subproc";
            opts.stop = [start]() {
                return std::chrono::steady_clock::now() - start > std::chrono::milliseconds(150);
            };
            res = run_subprocess_capture(
                "/bin/sh", {"-c", "printf 'first-line\\ntrailing-no-newline'; exec sleep 30"}, opts);
        } catch (...) {
            events::close("failed", 1);
            throw;
        }
        events::close("ok", 0);
        check(res.cancelled, "expected SIGTERM cancellation");
        std::ifstream in(log_file);
        const std::string log_text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        check(log_text.find("first-line") != std::string::npos, "missing streamed complete line");
        check(log_text.find("trailing-no-newline") != std::string::npos,
              "missing flushed trailing partial line on cancellation");
    }

    // 5. Cancellation escalates from SIGTERM to SIGKILL when child ignores SIGTERM.
    {
        const auto start = std::chrono::steady_clock::now();
        SubprocessExecOptions opts;
        opts.error_prefix = "unit-test";
        opts.stop = [start]() {
            return std::chrono::steady_clock::now() - start > std::chrono::milliseconds(80);
        };
        const SubprocessResult res = run_subprocess_capture(
            "/bin/sh", {"-c", "trap '' TERM; sleep 30"}, opts);
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
        check(res.cancelled, "expected SIGKILL escalation cancellation");
        check(elapsed_ms < 5000, "SIGKILL escalation took too long");
    }

    // 6. Spawn failure throws with error_prefix.
    {
        bool threw = false;
        try {
            SubprocessExecOptions opts;
            opts.error_prefix = "unit-test";
            (void)run_subprocess_capture(td.path / "no_such_binary", {}, opts);
        } catch (const std::runtime_error& e) {
            threw = std::string(e.what()).find("unit-test: posix_spawn() failed") != std::string::npos;
        }
        check(threw, "expected runtime_error with error_prefix on spawn failure");
    }
}

}  // namespace

int main() {
    try {
        test_synthetic_cpu_stages();
        test_lscm_and_slim_modes();
        test_cancellation_reports_cancelled();
        test_paris4_cuda_solver_mock();
        test_validation_rejects_bad_inputs();
        test_subprocess_exec_helper();
        std::cout << "workflow_benchmark_test: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
