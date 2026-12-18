// CPU only. Exercise the actual ABI, scalar kernels and line search, replacing
// cuDSS with LP64 LAPACK's band Cholesky on the seven bounded test meshes.
#include "../../tools/ci/direct_slim.hpp"

#include <cmath>
#include <iostream>

using namespace slim;
namespace {
extern "C" void wf_slim_set_test_solver(void (*)(int, int, const int*, const int*, const double*,
                                                const double*, double*, int*));
extern "C" void dpbsv_(const char*, const int*, const int*, const int*, double*, const int*,
                       double*, const int*, int*);

void band_solve(int n, int, const int* ptr, const int* cols, const double* values,
                const double* rhs, double* solution, int* completed) {
    int band = 0;
    for (int i = 0; i < n; ++i) band = std::max(band, cols[ptr[i+1]-1] - i);
    const int stride = band + 1, one = 1;
    Values matrix(size_t(n)*stride);
    for (int i = 0; i < n; ++i)
        for (int j = ptr[i]; j < ptr[i+1]; ++j)
            matrix[size_t(cols[j])*stride + band + i - cols[j]] = values[j];
    std::copy_n(rhs, n, solution);
    int info = 0;
    dpbsv_("U", &n, &band, &one, matrix.data(), &stride, solution, &n, &info);
    *completed = info == 0;
}

void rejects(auto fn) {
    try { fn(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("accepted invalid SLIM evidence");
}

string order;
template<char Label>
int sample(const wf_slim_input_v1* in, wf_slim_output_v1* out, char* error, size_t size) {
    order += Label;
    const int status = wf_slim_solve_v1(in, out, error, size);
    if (status) return status;
    // Hand-counted one-step chart and synthetic times; never report these as device data.
    out->upload_bytes = 868;
    out->array_bytes = 1476;
    out->download_bytes = out->trace ? 552 : 88;
    out->host_setup_s = out->compile_s = .5;
    out->setup_s = out->iteration_s = 2;
    out->assembly_s = out->factor_s = out->search_s = .5;
    out->seconds = Label == 'c' ? 5 : 10;
    if (order == "xx") out->trace[0] += 0.1;
    if (order == "tt") out->seconds = 3; // Each phase fits, but their sum does not.
    return 0;
}

void review_regressions() {
    const auto charts = fixtures();
    string accepted;
    const auto expect_failure = [&](const string& name, auto fn) {
        try { fn(); }
        catch (const std::exception&) { return; }
        accepted += " " + name;
    };
    const auto& one = charts[0];
    auto diagnostic = solve(wf_slim_solve_v1, one, 32);
    auto balanced = diagnostic;
    balanced.trace[56] += 0.1;
    balanced.trace[57] -= 0.1;
    expect_failure("balanced-face-energies", [&] { dense_check(one, balanced); });
    diagnostic.report.clipped = 1;
    expect_failure("clipped-diagnostic", [&] { dense_check(one, diagnostic); });
    expect_failure("clipped-profile", [&] { quality(one, diagnostic); });
    auto step = solve(sample<'c'>, one);
    for (uint64_t count : {0,1}) {
        step.report.accepted = count;
        step.report.backtracks = count ? 11 : 12;
        step.report.download_bytes = 176; // Twelve trials, with no diagnostic trace.
        counters(one, step);
        step.report.backtracks = count ? 12 : 11;
        step.report.download_bytes = count ? 184 : 168;
        expect_failure(count ? "accepted-12" : "rejected-11", [&] { counters(one, step); });
    }
    auto converged = solve(wf_slim_solve_v1, charts[1]);
    auto changed = converged;
    changed.history[1] += 1e-9;
    expect_failure("energy-1e-9", [&] { quality(charts[1], changed); });
    changed = converged;
    changed.uv[2] += 2e-9;
    expect_failure("UV-2e-9", [&] { quality(charts[1], changed); });
    order.clear();
    expect_failure("repeat-trace", [&] { direct(one, sample<'x'>); });
    require(order == "xx", "missing trace repetition");
    order.clear();
    expect_failure("repeat-timers", [&] { direct(one, sample<'t'>); });
    require(order == "tt", "missing timing repetition");
    require(accepted.empty(), "accepted invalid evidence:" + accepted);
}

void crop_checks() {
    const string obj = "v 0 0 0\nv 1 0 0\nv 0 0 1\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n";
    const oracle::Workspace scratch;
    const auto path = scratch.root / "seed.obj";
    oracle::write(path, obj);
    const auto hash = oracle::sha(obj);
    const auto mesh = seed_mesh(pinned(path, hash));
    oracle::write(path, obj + "\n");
    rejects([&] { pinned(path, hash); });
    rejects([] { seed_mesh(""); });
    for (string bad : {"2/1", "4/4", "2/2/2", "-1/-1"})
        rejects([&] { seed_mesh(string(obj).replace(obj.find("2/2"), 3, bad)); });
    rejects([&] { seed_mesh("v 0 nan 1\n" + obj); });
    rejects([&] { seed_mesh(obj + "v 0 0 1\nvt 0 0\n"); });

    string header = "{'descr': '<f8', 'fortran_order': False, 'shape': (3, 2), }";
    header.resize(117, ' ');
    const string npy = string("\x93NUMPY\x01\x00\x76\x00", 10) + header + "\n" +
                       string(reinterpret_cast<const char*>(mesh.seed.data()), 6*sizeof(double));
    require(reference_uv(npy, 3) == mesh.seed, "NPY decode");
    rejects([&] { reference_uv(npy, 4); });
    rejects([&] { reference_uv(npy + "x", 3); });
    rejects([&] { reference_uv(string(npy).replace(npy.find("f8"), 2, "f4"), 3); });
    const auto crop = observations("0306B-native");
    require(crop.at("rows")[0].at("receipt").at("steps") == 200, "missing exhausted case");
    const Json recorded{{"steps", 200}, {"converged", false}, {"energy_first", 9.}, {"energy_last", 8.}};
    Json receipt = recorded;
    receipt.update({{"backend", "cpp-cudss-direct-v1"}, {"precision", "float64"}, {"faces", 1}, {"charts", 1}});
    auto compare = [&](const Values& uv, Json r) { return compare_mesh(mesh, uv, mesh.seed, .01, r, recorded); };
    require(compare(mesh.seed, receipt).at("outside") == 0, "identical crop");
    auto moved = compare({1,0, 2,0, 1,1}, receipt);
    require(moved.at("outside") == 3 && moved.at("max_abs_uv_um") == 1 &&
            moved.at("p99_um") == 1 && close(moved.at("rms_um"), std::sqrt(.5), 1e-15), "crop errors");
    rejects([&] { compare({0,1, 1,0, 0,0}, receipt); });
    rejects([&] { compare({0,0, 1,0}, receipt); });
    for (const auto& [key, value] : Json::object_t{{"backend", "historical"}, {"precision", "float32"},
             {"steps", 199}, {"converged", true}, {"energy_last", 9}, {"faces", 2}, {"charts", 2}}) {
        Json changed = receipt;
        changed[key] = value;
        rejects([&] { compare(mesh.seed, changed); });
    }
    auto triangle = mesh;
    triangle.seed = {0,0, 1.3,0, 0,.7};
    receipt.update({{"steps", 3}, {"converged", true}, {"energy_first", energy(triangle, triangle.seed)}});
    const Values uv{10,2, 10,3, 9,2};
    require(planar(triangle, uv, receipt).at("final_energy") == 8, "planar minimum");
    rejects([&] { planar(triangle, triangle.seed, receipt); });
    rejects([&] { planar(triangle, {9,2, 10,3, 10,2}, receipt); });
    for (const auto& [key, value] : Json::object_t{{"backend", "flatboi"}, {"energy_last", 7},
                                                 {"steps", 1}, {"converged", false}}) {
        auto changed = receipt;
        changed[key] = value;
        rejects([&] { planar(triangle, uv, changed); });
    }
}

void perf_checks() {
    auto row = timings({});
    row.update({{"seconds", 10}, {"setup_s", 3}, {"iteration_s", 6}, {"factor_s", 5}, {"compile_s", 1}});
    const auto limits = bounds({row}).at("ceiling_if_only_this_phase_changes");
    require(limits.at("factor_s") == 2 && limits.at("iteration_s") == 2.5, "wrong phase bounds");
    rejects([] { bounds({}); });
    for (const auto& [key, value] : Json::object_t{{"iteration_s", 8}, {"compile_s", 4},
             {"search_s", 2}, {"host_setup_s", -1}, {"seconds", NAN}}) {
        auto bad = row;
        bad[key] = value;
        rejects([&] { bounds({bad}); });
    }
    std::vector<Json> samples;
    for (auto [total, setup] : {std::pair{10,9}, {11,1}, {14,6}}) {
        auto sample = timings({});
        sample.update({{"seconds", total}, {"setup_s", setup}, {"iteration_s", 1}});
        samples.push_back(sample);
    }
    require(bounds(samples).at("ceiling_if_only_this_phase_changes").at("setup_s") == 11./8,
            "must pair residuals within a sample");
    const auto one = fixtures().front();
    const auto report = measure(one, sample<'c'>, sample<'b'>);
    require(order == "cbbccbbccbbccbbccbbccbbccb" && report.at("ratio_of_medians") == 2 &&
            report.at("paired_ratios") == Values(12, 2) && report.at("samples").at("candidate").size() == 12,
            "alternating samples and warmup exclusion");
    require(direct(one, sample<'c'>).at("direct").at("repeat_identical") == true, "diagnostic repeat");
}

void oracle_checks() {
    const auto charts = fixtures();
    const int sizes[]{2,2,2,2,544,762,18432};
    require(charts.size() == std::size(sizes), "fixture count");
    for (size_t i = 0; i < charts.size(); ++i) {
        const auto& mesh = charts[i];
        require(mesh.nf() == size_t(sizes[i]), "fixture shape");
        auto result = solve(wf_slim_solve_v1, mesh, i == 0 ? 32 : 0);
        const auto metrics = quality(mesh, result);
        require(result.report.converged == bool(mesh.tolerance) && result.report.clipped == (i == 2) &&
                result.report.backtracks == (i == 3), mesh.name + " search decisions");
        if (i == 0) {
            const auto dense = dense_check(mesh, result);
            require(close(dense.at("initial_energy"), 11.915153640744286, 1e-11) &&
                    close(dense.at("final_energy"), 8.07089892927445, 1e-11) &&
                    dense.at("backward_error").get<double>() < 1e-12, "dense oracle");
            for (int index : {0,32,40,48,56,57}) {
                auto bad = result;
                bad.trace[index] += 0.1;
                rejects([&] { dense_check(mesh, bad); });
            }
            auto& r = result.report;
            r.upload_bytes = 868;
            r.array_bytes = 1476;
            r.download_bytes = 552;
            r.compile_s = 1e-12;
            counters(mesh, result);
            ++r.backtracks;
            r.download_bytes = 640;
            counters(mesh, result);
            for (auto member : {&wf_slim_output_v1::array_bytes, &wf_slim_output_v1::upload_bytes,
                                &wf_slim_output_v1::download_bytes}) {
                auto bad = result;
                bad.report.*member = 0;
                rejects([&] { counters(mesh, bad); });
            }
        } else if (i == 1) {
            require(result.report.iterations == 9 && result.report.accepted == 9, "full steps");
            same_result(result, solve(wf_slim_solve_v1, mesh));
            auto bad = result;
            bad.uv[0] = std::nextafter(bad.uv[0], 1.);
            rejects([&] { same_result(result, bad); });
            bad = result;
            bad.history[1] = bad.history[0];
            rejects([&] { quality(mesh, bad); });
            rejects([&] { same_result(result, bad); });
            bad = result;
            bad.history[1] += 1e-4;
            rejects([&] { quality(mesh, bad); });
            bad = result;
            bad.report.converged = 0;
            rejects([&] { quality(mesh, bad); });
            rejects([&] { same_result(result, bad); });
        } else if (i == 4) {
            require(std::abs(metrics.at("final_energy").get<double>() - 8) < 1e-5, "cylinder");
        } else if (i == 6) {
            require(mesh.n() == 9409 &&
                    std::abs(metrics.at("final_energy").get<double>() - 8.00051277984696) < 1e-8,
                    "rolled sheet");
        }
        std::cout << mesh.name << ": " << result.report.iterations << " CPU steps\n";
    }
}
} // namespace

int main() try {
    wf_slim_set_test_solver(band_solve);
    crop_checks();
    perf_checks();
    review_regressions();
    oracle_checks();
    std::cout << "SLIM CPU checks passed; CUDA NOT_RUN\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
