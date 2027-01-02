#include "wf/solve.hpp"
#include "wf/arrays.hpp"
#include "../src/workflow/session_grid.hpp"
#include "wf/prepared.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string_view>
#include <unistd.h>

namespace {
using namespace wf::flow;

void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

template<class F> void rejects(F call, std::string_view token) {
    try {
        call();
    } catch (const std::exception& e) {
        if (std::string_view(e.what()).find(token) == std::string_view::npos)
            throw std::runtime_error("unexpected rejection: " + std::string(e.what()));
        return;
    }
    throw std::runtime_error("invalid request succeeded: " + std::string(token));
}

struct Directory {
    Path path;
    Directory() {
        auto name = (std::filesystem::temp_directory_path() / "wf-solve-XXXXXX").string();
        check(mkdtemp(name.data()), "cannot create test output");
        path = name;
    }
    ~Directory() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
};

std::string read(const Path& path) {
    std::ifstream input(path);
    check(input.good(), "missing prepared input");
    return {std::istreambuf_iterator<char>(input), {}};
}

Observations line(std::size_t n, double gradient = 2) {
    Observations o;
    o.target.shape = {1, 1, n, 3};
    o.weights.shape = o.mask.shape = {1, 1, n};
    o.weights.data.resize(n, 1);
    o.mask.data.resize(n, 1);
    for (std::size_t i = 0; i < n; ++i)
        o.target.data.insert(o.target.data.end(), {gradient, 0, 0});
    return o;
}

void close(double value, double target, double tolerance = 1e-10) {
    check(std::isfinite(value) && std::abs(value - target) <= tolerance,
          "solution disagrees with independent field");
}

void parity(const Observations& o, const Geometry& g, const Constraints& c) {
    Directory root;
    const auto rows = root.path / "input";
    prepare_rows(rows, o, g, c);
    auto problem = wf::Problem::load_file(rows.c_str());
    const auto state = problem.advance(problem.initial(), 400);
    check(problem.verify(state).converged, "prepared verification failed");
    const auto solution = solve(o, g, {.rtol = 1e-12}, c);
    check(solution.converged && solution.field.data.size() == state.field.size(), "resident solve failed");
    for (std::size_t i = 0; i < state.field.size(); ++i) close(solution.field.data[i], state.field[i]);
    const auto report = verify_field(o, g, solution.field, 1e-11, c);
    close(report.scale, solution.scale);
    close(report.residual, solution.residual);
    check(!report.max_anchor_error && report.converged, "independent verification failed");
    const auto paged = root.path / "paged";
    prepare_rows(paged, o, g, c, true);
    check(read(rows) == read(paged) && read(rows) == problem.canonical(), "noncanonical prepared rows");
    auto replay = wf::Problem::load_paged_file(rows.c_str(), false);
    check(!problem.paged() && replay.paged() && replay.digest() == problem.digest(),
          "paged replay changed the resident problem");
    check(replay.verify(state).converged, "resident cursor failed replay");
    auto spilled = wf::Problem::load_file(paged.c_str(), true);
    const auto full = spilled.advance_until(spilled.initial_paged(), 400, {});
    check(spilled.verify(full).converged, "paged verification failed");
    for (std::size_t i = 0; i < state.field.size(); ++i) close(full.field[i], state.field[i]);
}

// An edge average can hide a subnormal input. Check each value before averaging.
void test_staged_arithmetic() {
    Directory dir;
    auto obs = line(8);
    const Shape shape{2,2,2};
    obs.target.shape = {2,2,2,3};
    obs.weights.shape = obs.mask.shape = {2,2,2};
    auto target = dir.path/"target.npy", weights = dir.path/"weights.npy", mask = dir.path/"mask.npy";
    save_array(target, obs.target);
    save_array(weights, obs.weights);
    save_array(mask, obs.mask, "|b1");
    const double tiny = std::numeric_limits<double>::denorm_min();
    auto bad = obs.target;
    bad.data.back() = tiny;
    save_array(dir.path/"bad-target.npy", bad);
    bad = obs.weights;
    bad.data.back() = tiny;
    save_array(dir.path/"bad-weights.npy", bad);
    rejects([&]{ session_grid::stage_grid(dir.path, shape, dir.path/"bad-target.npy", weights, mask); },
            "subnormal arithmetic");
    rejects([&]{ session_grid::stage_grid(dir.path, shape, target, dir.path/"bad-weights.npy", mask); },
            "subnormal arithmetic");
    const auto out = dir.path/"stage";
    std::filesystem::create_directory(out);
    const auto grid = session_grid::stage_grid(out, shape, target, weights, mask);
    for (const auto geometry : {Geometry{{0,0,tiny}, {1,1,1}}, Geometry{{0,0,0}, {1,1,tiny}}}) {
        rejects([&]{ session_grid::prepare_grid_rows(out/"problem.rows", shape, geometry, grid); },
                "subnormal arithmetic");
        check(!std::filesystem::exists(out/"problem.rows"), "published invalid geometry");
    }
}

// Cross the strip boundary in each dimension. Exact equality detects
// changes in halo ownership, gauge placement and the order of reduction.
void test_session_grid() {
    const Geometry geometry{{-3, 2, 7}, {0.5, 3, 1.25}};
    const SolveOptions options{.rtol = 1e-12};
    for (auto shape : {Shape{3,4,8193}, Shape{3,4098,2}, Shape{4098,2,2}}) {
        Directory dir;
        const auto prep = dir.path / "prep", out = dir.path / "out";
        std::filesystem::create_directory(prep);
        std::filesystem::create_directory(out);
        const auto count = shape[0] * shape[1] * shape[2];
        auto obs = line(count);
        obs.weights.shape.assign(shape.begin(), shape.end());
        obs.mask.shape = obs.target.shape = obs.weights.shape;
        obs.target.shape.push_back(3);
        Array values{obs.weights.shape, std::vector<double>(count)};
        wf::PagedVector pending(count);
        for (std::size_t i = 0; i < count; ++i) {
            obs.mask.data[i] = i % 7 != 2;
            obs.weights.data[i] = 1.0 + (i % 5) / 7.0;
            for (std::size_t d = 0; d < 3; ++d)
                obs.target.data[3*i+d] = static_cast<double>((i+d) % 11) / 9.0 - 0.5;
            values.data[i] = i ? static_cast<double>(i % 37) / 13 : 0.125;
            pending[i] = values.data[i];
        }
        save_array(prep/"weights.npy", obs.weights);
        save_array(prep/"target.npy", obs.target);
        save_array(prep/"observed.npy", obs.mask, "|b1");
        const auto paged = dir.path / "paged";
        std::filesystem::create_directory(paged);
        const auto grid = session_grid::stage_grid(paged, shape, prep/"target.npy",
                                                   prep/"weights.npy", prep/"observed.npy");
        check(grid.observed == static_cast<std::size_t>(std::count(obs.mask.data.begin(),
              obs.mask.data.end(), 1.0)), "paged mask count changed");
        prepare_rows(prep/"problem.rows", obs, geometry, {}, true);
        session_grid::prepare_grid_rows(paged/"problem.rows", shape, geometry, grid);
        for (auto name : {"problem.rows", "target.npy", "weights.npy", "observed.npy"})
            check(read(prep/name) == read(paged/name), "paged preparation changed payload");
        auto invalid_weights = obs.weights;
        invalid_weights.data.back() = 0;
        save_array(prep/"bad.npy", invalid_weights);
        rejects([&]{ session_grid::stage_grid(dir.path, shape, prep/"target.npy",
                                              prep/"bad.npy", prep/"observed.npy"); },
                "expected positive finite value");
        auto expected = verify_field(obs, geometry, values, options);
        check(expected.max_anchor_error == 0.125 && !expected.converged, "expected broken anchor");
        auto compare = [&](const Verification& actual) {
            check(expected.residual == actual.residual && expected.rhs_norm == actual.rhs_norm &&
                  expected.max_anchor_error == actual.max_anchor_error && expected.scale == actual.scale &&
                  expected.converged == actual.converged, "strip changed independent verification");
        };
        compare(session_grid::verify(prep, out, shape, geometry, options, &pending));
        session_grid::save_field(out/"field.npy", shape, pending);
        save_array(dir.path/"reference.npy", values);
        check(read(out/"field.npy") == read(dir.path/"reference.npy"), "paged encoding differs");
        save_array(out/"observed.npy", obs.mask, "|b1");
        compare(session_grid::verify(prep, out, shape, geometry, options));
        Constraints anchors;
        anchors.fixed = {obs.weights.shape, std::vector<double>(count, std::numeric_limits<double>::quiet_NaN())};
        for (int pins = 0; pins <= 2; ++pins) {
            if (pins == 1) anchors.fixed.data.back() = -3.5;
            if (pins == 2) anchors.fixed.data[1] = 0;
            const std::string name = pins == 0 ? "free" : pins == 1 ? "pins" : "two";
            const auto path = prep / (name + ".npy");
            save_array(path, anchors.fixed);
            const auto staged = dir.path / name;
            std::filesystem::create_directory(staged);
            const auto anchored = session_grid::stage_grid(staged, shape, prep/"target.npy",
                prep/"weights.npy", prep/"observed.npy", path);
            prepare_rows(staged/"resident.rows", obs, geometry, anchors, true);
            session_grid::prepare_grid_rows(staged/"problem.rows", shape, geometry, anchored);
            check(read(staged/"resident.rows") == read(staged/"problem.rows"),
                  "paged hard anchors changed canonical prepared rows");
            expected = verify_field(obs, geometry, values, options, anchors);
            compare(session_grid::verify(prep, out, shape, geometry, options, &pending, path));
            compare(session_grid::verify(prep, out, shape, geometry, options, nullptr, path));
        }
        // An earlier anchor must not suppress validation in the last strip.
        auto bad_pins = anchors.fixed;
        for (const auto bad : {std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::denorm_min()}) {
            bad_pins.data.back() = bad;
            const auto path = prep / (std::isinf(bad) ? "infinite.npy" : "subnormal.npy");
            save_array(path, bad_pins);
            rejects([&]{ session_grid::stage_grid(dir.path, shape, prep/"target.npy",
                                                  prep/"weights.npy", prep/"observed.npy", path); },
                    std::isinf(bad) ? "nonfinite arithmetic" : "subnormal arithmetic");
        }
        rejects([&]{ session_grid::stage_grid(dir.path, shape, prep/"target.npy",
                    prep/"weights.npy", prep/"observed.npy", prep/"target.npy"); },
                "grid shape mismatch");
        const auto reference = prep / "prior.npy";
        anchors.reference = obs.weights;
        save_array(reference, anchors.reference);
        for (int mode = 0; mode < 5; ++mode) {
            const auto weight = prep / ("weight" + std::to_string(mode) + ".npy");
            anchors.reference_weight = {obs.weights.shape, std::vector<double>(count, 0)};
            if (mode == 1) anchors.reference_weight.data.back() = 1.75;
            if (mode == 2) anchors.reference_weight = obs.weights;
            if (mode >= 3) anchors.reference_weight = {{}, {mode == 3 ? 0.0 : 2.25}};
            save_array(weight, anchors.reference_weight);
            for (bool fixed : {false, true}) {
                const auto path = prep / (fixed ? "pins.npy" : "free.npy");
                anchors.fixed = load_array(path);
                const auto staged = dir.path / ("prior" + std::to_string(mode) + (fixed ? "-fixed" : "-free"));
                std::filesystem::create_directory(staged);
                const auto prior = session_grid::stage_grid(staged, shape, prep/"target.npy",
                    prep/"weights.npy", prep/"observed.npy", path, reference, weight);
                prepare_rows(staged/"resident.rows", obs, geometry, anchors, true);
                session_grid::prepare_grid_rows(staged/"problem.rows", shape, geometry, prior);
                check(read(staged/"resident.rows") == read(staged/"problem.rows"),
                      "paged references changed canonical prepared rows");
                expected = verify_field(obs, geometry, values, options, anchors);
                compare(session_grid::verify(prep, out, shape, geometry, options, &pending,
                                             path, reference, weight));
                compare(session_grid::verify(prep, out, shape, geometry, options, nullptr,
                                             path, reference, weight));
            }
        }
        const auto invalid = prep / "negative.npy";
        anchors.reference_weight = obs.weights;
        anchors.reference_weight.data.back() = -1;
        save_array(invalid, anchors.reference_weight);
        rejects([&]{ session_grid::verify(prep, out, shape, geometry, options, nullptr,
                                          {}, reference, invalid); }, "negative reference weight");
        auto invalid_prior = [&](const Path& value, const Path& penalty, const char* error) {
            rejects([&]{ session_grid::stage_grid(dir.path, shape, prep/"target.npy",
                prep/"weights.npy", prep/"observed.npy", prep/"pins.npy", value, penalty); }, error);
        };
        invalid_prior(reference, invalid, "negative reference weight");
        save_array(prep/"negative-scalar.npy", Array{{}, {-1.0}});
        invalid_prior(reference, prep/"negative-scalar.npy", "negative reference weight");
        invalid_prior(reference, {}, "incomplete reference");
        invalid_prior(reference, prep/"target.npy", "grid shape mismatch");
        invalid_prior(prep/"target.npy", invalid, "grid shape mismatch");
        anchors.reference.data.back() = std::numeric_limits<double>::infinity();
        save_array(prep/"bad-prior.npy", anchors.reference);
        invalid_prior(prep/"bad-prior.npy", prep/"weight0.npy", "nonfinite arithmetic");
        std::filesystem::remove(out/"observed.npy");
        obs.mask.data.back() = 1 - obs.mask.data.back();
        save_array(out/"observed.npy", obs.mask, "|b1");
        rejects([&]{ session_grid::verify(prep, out, shape, geometry, options); }, "support changed");
    }
}

void test_line() {
    auto o = line(3);
    o.mask.data[1] = 0;
    Geometry g{{1, -4, 10}, {0.5, 2, 1}};
    Directory root;
    const auto rows = root.path / "seed.rows";
    prepare_rows(rows, o, g);
    const std::string encoding = "WFROWS1 1 1 3 1 2\n0 0\n1 1 2 0 -1 1 1\n1 1 2 1 -1 2 1\n";
    check(read(rows) == encoding, "incorrect edge order or gauge");
    rejects([&]{ prepare_rows(rows, o, g); }, "publish");
    check(read(rows) == encoding, "overwrote existing prepared input");
    auto paused = solve(o, g, {.maxiter = 0});
    check(!paused.converged && !paused.iterations, "zero budget reported convergence");
    close(paused.residual, 1);
    close(paused.scale, 1);
    Constraints c;
    c.fixed = Array{{1,1,3}, {7, NAN, NAN}};
    for (const auto* policy : {"jacobi", "amg", "spectral"}) {
        auto run = solve(o, g, {.preconditioner = policy, .rtol = 1e-12}, c);
        check(run.converged && run.iterations, "preconditioned line solve failed");
        close(run.field.data[0], 7, 0);
        close(run.field.data[1], 8);
        close(run.field.data[2], 9);
        const auto good = verify_field(o, g, run.field, 1e-10, c);
        close(good.scale, std::sqrt(50.));
        check(good.converged && !good.max_anchor_error, "line verification failed");
        run.field.data[0] += 1;
        const auto bad = verify_field(o, g, run.field, 1e-10, c);
        check(!bad.converged && bad.max_anchor_error == 1, "mutated anchor accepted");
        run.field.data[0] -= 1;
        run.field.data[1] += 1;
        check(!verify_field(o, g, run.field, 1e-10, c).converged, "mutated field accepted");
    }
    const auto single = solve(o, g, {.dtype = "float32", .rtol = 1e-5}, c);
    check(single.converged, "FP32 failed");
    close(single.field.data[2], 9, 1e-4);
    c.initial = {{1,1,3}, {-1,8,9}};
    const auto warm = solve(o, g, {.maxiter = 0}, c);
    check(warm.converged && !warm.iterations && warm.field.data[0] == 7, "initial iterate ignored");
    rejects([&]{ prepare_rows(root.path / "bad", o, g, c); }, "initial iterate");
    check(std::distance(std::filesystem::directory_iterator(root.path),
                        std::filesystem::directory_iterator{}) == 1, "temporary file leaked");

    auto one = line(1);
    const auto empty = solve(one, {}, {});
    check(empty.converged && !empty.iterations && empty.scale == 1, "empty free system");
    const auto wrong = verify_field(one, {}, Array{{1,1,1}, {1}}, 1e-6);
    check(!wrong.converged && wrong.residual == 0 && wrong.max_anchor_error == 1,
          "verification checked only free equations");
}

void test_anisotropic() {
    const Geometry g{{-0.5, 8, -2}, {0.25, 2, 4}};
    const std::vector<std::size_t> shape{2,3,4};
    auto o = line(24);
    o.target.shape = {2,3,4,3};
    o.weights.shape = o.mask.shape = shape;
    for (std::size_t i = 0; i < 24; ++i) {
        o.target.data[3*i+1] = -1;
        o.target.data[3*i+2] = 0.125;
        o.weights.data[i] = 1 + (i % 4);
    }
    const auto result = solve(o, g, {.rtol = 1e-12});
    check(result.converged, "anisotropic solve failed");
    for (int i = 0; i < 24; ++i)
        close(result.field.data[i], 0.5 * (i % 4) - 2 * ((i / 4) % 3) + 0.5 * (i / 12));
    parity(o, g, {});
}

void test_constraints() {
    auto o = line(4, 1);
    Constraints c;
    c.nodes = {{2,2}, {2,2, 0,1}};
    c.coefficients = {{2,2}, {0.25,0.75, -1,1}};
    c.weights = {{2}, {2,3}};
    c.targets = {{2}, {9,1}};
    c.groups = {{2}, {-1,-1}};
    auto result = solve(o, {}, {.rtol = 1e-12}, c);
    check(result.converged, "absolute rows");
    for (int i = 0; i < 4; ++i) close(result.field.data[i], i + 7);
    parity(o, {}, c);

    // The relative contrast [2,1] - [1,0] anchors the constant mode.
    c.groups = {{2}, {80,80}};
    result = solve(o, {}, {.rtol = 1e-12}, c);
    for (int i = 0; i < 4; ++i) close(result.field.data[i], i + 7);
    parity(o, {}, c);

    // Interleaved, unequal-weight groups with duplicate and cancelled slots.
    c.nodes = {{6,2}, {0,1, 1,1, 0,1, 3,0, 1,2, 0,3}};
    c.coefficients = {{6,2}, {1,0, 1,-1, 0.25,0.75, 0.5,0.5, 1,-1, 1,-1}};
    c.weights = {{6}, {1,2,3,4,2,0}};
    c.targets = {{6}, {1,0,4,-1,2,0}};
    c.groups = {{6}, {12,8,12,12,8,-1}};
    c.pairs = {{3,2}, {0,3, 2,2, 0,3}};
    c.pair_weight = 0.625;
    c.fixed = {{1,1,4}, {NAN, 1, NAN, NAN}};
    c.reference = {{1,1,4}, {1, -3, 7, 5}};
    c.reference_weight = {{1,1,4}, {3, 0, 2, 1}};
    parity(o, {}, c);
    c.fixed = {};
    c.reference_weight = {{}, {1.25}};
    parity(o, {}, c);
    c.reference = c.reference_weight = {};
    result = solve(o, {}, {.rtol = 1e-12}, c);
    check(result.field.data[0] == 0 && result.converged, "relative groups need zero gauge");
    parity(o, {}, c);

    const auto two = line(2, 1);
    Constraints pair;
    pair.pairs = {{2,2}, {0,1, 0,1}};
    pair.pair_weight = 2;
    result = solve(two, {}, {}, pair);
    close(result.field.data[1], 0.2);
    parity(two, {}, pair);

    // A previously stored WFROWS1 digest depends on first-positive
    // encounter order, even when the numeric group IDs run backwards.
    Constraints labels;
    labels.nodes = {{5,1}, {0,0,1,1,2}};
    labels.coefficients = {{5,1}, {1,1,1,1,1}};
    labels.weights = {{5}, {0,1,1,1,1}};
    labels.groups = {{5}, {2,20,2,20,2}};
    Directory dir;
    const auto output = dir.path / "labels";
    prepare_rows(output, line(3), {}, labels);
    check(read(output).ends_with("0.5 0 2 0 1 1 -1\n0.5 0 2 1 1 2 -1\n"),
          "prepared groups lost first positive encounter order");

    Constraints csr;
    csr.indptr = {{4}, {0,1,1,3}};
    csr.nodes = {{3}, {2,0,1}};
    csr.coefficients = {{3}, {1,-1,1}};
    csr.targets = {{3}, {9,0,1}};
    auto ragged = solve(o, {}, {.rtol = 1e-12}, csr);
    for (int i = 0; i < 4; ++i) close(ragged.field.data[i], i + 7);
    parity(o, {}, csr);
    csr.nodes.data[2] = 0;
    rejects([&]{ solve(o, {}, {}, csr); }, "sorted and distinct");
    csr.indptr.data[2] = 0;
    rejects([&]{ solve(o, {}, {}, csr); }, "CSR row offsets");
    csr.indptr.data[2] = 1.5;
    rejects([&]{ solve(o, {}, {}, csr); }, "CSR row offsets");
}

void test_certificates() {
    const auto o = line(2, 1);
    Constraints c;
    c.pairs = {{1,2}, {0,1}};
    c.pair_weight = 2;
    SolveOptions options{.rtol = 1e-4, .field_atol = 1e-8};
    auto run = solve_certified(o, {}, options, c);
    check(run.converged && run.field_error_bound <= options.field_atol, "field gate failed");
    close(run.field.data[1], 1. / 3);
    auto report = verify_field(o, {}, run.field, options, c);
    check(report.converged && report.field_error_bound <= options.field_atol, "field recheck failed");
    run.field.data[1] += 1e-6;
    report = verify_field(o, {}, run.field, options, c);
    check(!report.converged && report.residual < options.rtol &&
          report.field_error_bound >= 1e-6, "field gate ignored");
    options.field_atol = 1e-30;
    run = solve_certified(o, {}, options, c);
    check(!run.converged && run.field_error_bound > options.field_atol,
          "unattainable field error accepted");
    rejects([&]{ solve_certified(o, {}, {}); }, "positive field_atol");
}

void test_schwarz() {
    const auto o = line(17, 0.25);
    Constraints c;
    c.pairs = {{1,2}, {0,16}};
    c.pair_weight = 1;
    const auto baseline = solve(o, {}, {.rtol = 1e-12}, c);
    check(baseline.converged, "reference solve for Schwarz failed");
    SolveOptions options{.rtol = 1e-9, .field_atol = 1e-7, .local_rtol = 1e-12,
                         .chunk = 4, .halo = 1, .coarse_factor = 2};
    std::vector<std::size_t> progress;
    auto stopped=solve_schwarz(o,{},options,c,[&](std::size_t i,double) {
        progress.push_back(i);
        return i ? -1 : 0;
    });
    check(!stopped && progress==std::vector<std::size_t>{0,1},"Schwarz progress or abort");
    rejects([&] {
        solve_schwarz(o,{},options,c,[](std::size_t,double) -> int {throw std::runtime_error("observer exception");});
    },"observer exception");
    for (bool aggregation : {false, true}) {
        options.coarse_kind = aggregation ? "aggregation" : "trilinear";
        options.preconditioner = aggregation ? "amg" : "jacobi";
        options.restricted = aggregation;
        options.reuse_local = !aggregation;
        const auto run = solve_schwarz(o, {}, options, c);
        check(run.converged && run.iterations && run.field_error_bound <= options.field_atol,
              "Schwarz field solve failed");
        for (std::size_t i = 0; i < 17; ++i)
            close(run.field.data[i], baseline.field.data[i], options.field_atol);
        options.method = "schwarz";
        const auto report = verify_field(o, {}, run.field, options, c);
        check(report.converged, "Schwarz verification failed");
    }
    options.halo = 0;
    rejects([&]{ solve(o, {}, options, c); }, "halo");
    options.halo = 1;
    options.coarse_kind = "bad";
    rejects([&]{ solve_schwarz(o, {}, options, c); }, "Schwarz options");
    c.reference = {{1,1,17}, std::vector<double>(17, 1)};
    rejects([&]{ solve_schwarz(o, {}, {}, c); }, "discrete pairs");
}

void test_relations() {
    const auto o = line(2, 0);
    Constraints c;
    c.fixed = {{1,1,2}, {0,NAN}};
    c.nodes = {{1,1}, {1}};
    c.coefficients = {{1,1}, {1}};
    c.targets = {{}, {20}};
    c.weights = {{}, {2}};
    SolveOptions options{.rtol = 1e-10, .field_atol = 1e-7, .robust_delta = 1.5,
                         .outer_iterations = 100};
    auto run = solve_relations(o, {}, options, c);
    check(run.converged && run.iterations > 1, "Huber IRLS failed");
    close(run.field.data[1], 3, 1e-8);
    options.method = "relations";
    auto report = verify_field(o, {}, run.field, options, c);
    check(report.converged && report.field_error_bound <= options.field_atol, "Huber verification failed");
    close(report.scale, 3);
    check(!verify_field(o, {}, run.field, options.rtol, c).converged, "Huber score reduced to L2");

    // Two repeated, inlying observations at node 0. The third row at
    // node 1 is saturated. The lower hinge adds 8 - x to the score.
    c.nodes = {{3,1}, {0,0,1}};
    c.coefficients = {{3,1}, {1,1,1}};
    c.targets = {{3}, {0,0,20}};
    c.weights = {};
    c.groups = {{3}, {7,7,7}};
    c.lower_nodes = {{2,2}, {0,1,0,1}};
    c.lower_coefficients = {{2,2}, {-1,1,1,-1}};
    c.lower_targets = {{2}, {8,-30}};
    options.robust_delta = 2;
    run = solve(o, {}, options, c);
    check(run.converged, "profiled Huber and hinge solve failed");
    close(run.field.data[1], 5, 1e-8);
    report = verify_field(o, {}, run.field, options, c);
    check(report.converged && report.field_error_bound <= options.field_atol,
          "grouped Huber certificate failed");
    close(report.scale, 10);
    run.field.data[1] += 0.5;
    report = verify_field(o, {}, run.field, options, c);
    check(!report.converged && report.field_error_bound >= 0.49, "mutated Huber field accepted");
    close(report.residual, 1, 1e-8);
    c.nodes = c.coefficients = c.targets = c.groups = {};
    options.robust_delta = 0;
    run = solve(o, {}, options, c);
    close(run.field.data[1], 4);
    check(verify_field(o, {}, run.field, options, c).converged, "hinge verification failed");
    Directory dir;
    rejects([&]{ prepare_rows(dir.path / "bad", o, {}, c); }, "lower-bound");
    rejects([&]{ solve(o, {}, {}, c); }, "require relations");
    rejects([&]{ verify_field(o, {}, run.field, 1e-8, c); }, "require relations");
    c.fixed = {};
    c.lower_nodes = {{1,1}, {1}};
    c.lower_coefficients = {{1,1}, {1}};
    c.lower_nodes.shape = c.lower_coefficients.shape = {1};
    c.lower_indptr = {{2}, {0,1}};
    c.lower_targets = {{}, {5}};
    rejects([&]{ solve(o, {}, options, c); }, "no uniform");
    options.field_atol = 0;
    run = solve(o, {}, options, c);
    close(run.field.data[0], 5);
    close(run.field.data[1], 5);
    check(verify_field(o, {}, run.field, options, c).converged, "false gauge for absolute hinge");
}

void test_many_grids() {
    // Dyadic samples keep duplicate and zero slots exactly representable.
    // Compare the field solver, the independent verifier and the prepared
    // normal equations on the same anisotropic problems.
    std::mt19937 rng(445175);
    const auto sample = [&] { return (static_cast<int>(rng() % 65) - 32) / 16.; };
    const auto weight = [&] { return (1 + rng() % 24) / 8.; };
    Directory dir;
    for (std::size_t t = 0; t < 150; ++t) {
        const std::size_t z = 2 + rng() % 2, y = 2 + rng() % 4, x = 1 + rng() % 4, n = z*y*x;
        const Geometry g{{0,0,0}, {weight(),weight(),weight()}};
        Observations o;
        Constraints c;
        o.target.shape = {z,y,x,3};
        o.weights.shape = o.mask.shape = c.fixed.shape = {z,y,x};
        for (std::size_t i = 0; i < n; ++i) {
            o.target.data.insert(o.target.data.end(), {sample(),sample(),sample()});
            o.weights.data.push_back(weight());
            o.mask.data.push_back(rng() % 2);
            c.fixed.data.push_back(!i || rng() % 10 == 0 ? sample() : NAN);
        }
        c.nodes.shape = c.coefficients.shape = {12,3};
        c.weights.shape = c.targets.shape = c.groups.shape = {12};
        c.pairs.shape = {4,2};
        for (int j = 0; j < 8; ++j) c.pairs.data.push_back(rng() % n);
        for (int j = 0; j < 12; ++j) {
            const auto a = rng() % n;
            for (int k = 0; k < 3; ++k) c.nodes.data.push_back((a + k) % n);
            c.coefficients.data.insert(c.coefficients.data.end(), {1.,sample(),sample()});
            c.weights.data.push_back(weight());
            c.targets.data.push_back(sample());
            c.groups.data.push_back(j % 3 ? (j % 2 ? 7 : 200) : -1);
        }
        SolveOptions options{.rtol = 1e-9, .field_atol = 1e-5, .outer_iterations = 100};
        const auto checked_field = [&] {
            auto run = solve(o, g, options, c);
            const auto report = verify_field(o, g, run.field, options, c);
            check(run.converged && report.converged, "mixed grid failed acceptance");
            close(run.scale, report.scale, 1e-10 * report.scale);
            close(run.residual, report.residual, 1e-10 * report.scale);
            return std::move(run.field);
        };
        const auto field = checked_field();
        const auto path = dir.path / std::to_string(t);
        prepare_rows(path, o, g, c);
        auto problem = wf::Problem::load_file(path.c_str());
        const auto state = problem.advance(problem.initial(), 400);
        check(problem.verify(state).converged, "mixed prepared grid failed");
        for (std::size_t i = 0; i < n; ++i) close(field.data[i], state.field[i], options.field_atol);
        c.lower_nodes = c.nodes;
        c.lower_coefficients = c.coefficients;
        c.lower_targets = c.targets;
        options.method = "relations";
        options.robust_delta = 0.75;
        checked_field();
    }
}

void test_rejections() {
    auto o = line(4);
    const auto bad = [&](const SolveOptions& options, const Constraints& c = {}) {
        return solve(o, {}, options, c);
    };
    rejects([&]{ bad({.device = "cpu:1"}); }, "cpu or cuda");
    rejects([&]{ bad({.device = "cuda:-1"}); }, "ordinal");
    rejects([&]{ bad({.device = "cuda:00"}); }, "ordinal");
    rejects([&]{ bad({.method = "unused"}); }, "method");
    rejects([&]{ bad({.method = "schwarz", .field_atol = -1}); }, "field_atol");
    rejects([&]{ bad({.dtype = "float32", .method = "relations"}); }, "CPU float64");
    rejects([&]{ bad({.device = "cuda", .field_atol = 1}); }, "CPU float64");
    rejects([&]{ bad({.method = "relations", .outer_iterations = 0}); }, "outer");
    rejects([&]{ bad({.device = "cuda:0", .preconditioner = "amg"}); }, "Jacobi");
    rejects([&]{ bad({.preconditioner = "amg", .dtype = "float32"}); }, "Jacobi");
    rejects([&]{ bad({.dtype = "float16"}); }, "float32");
    rejects([&]{ bad({.rtol = 0}); }, "positive");
    unsetenv("WF_CUDA_LIBRARY");
    rejects([&]{ bad({.device = "cuda:0"}); }, "WF_CUDA_LIBRARY");
    setenv("WF_CUDA_LIBRARY", "relative-cuda.so", 1);
    rejects([&]{ bad({.device = "cuda:0"}); }, "WF_CUDA_LIBRARY");
    unsetenv("WF_CUDA_LIBRARY");
    o.mask.data[0] = 2;
    rejects([&]{ bad({}); }, "mask");
    o.mask.data[0] = 1;
    o.weights.data[1] = 0;
    rejects([&]{ bad({}); }, "positive");
    o.weights.data[1] = 1;
    o.target.data.pop_back();
    rejects([&]{ bad({}); }, "gradient");
    o.target.data.push_back(0);
    Constraints c;
    c.reference = {{1,1,4}, {1,2,3,4}};
    rejects([&]{ bad({}, c); }, "together");
    c.reference = {};
    c.pairs = {{1,2}, {2,4}};
    rejects([&]{ bad({}, c); }, "index");
    c.pairs = {};
    c.nodes = {{1,2}, {1,1}};
    c.coefficients = {{1,2}, {1,1e-20}};
    rejects([&]{ bad({}, c); }, "inexact");
    c.coefficients = {{1,2}, {1,-1}};
    c.targets = {{}, {2}};
    Directory dir;
    const auto path = dir.path / "problem";
    rejects([&]{ prepare_rows(path, o, {}, c); }, "nonzero constant");
    c.groups = {{1}, {-2}};
    rejects([&]{ bad({}, c); }, "group");
    c.groups = {};
    c.nodes.data[1] = 1.5;
    rejects([&]{ bad({}, c); }, "index");
    c.nodes.data[1] = 2;
    c.coefficients.data[1] = -1 + std::numeric_limits<double>::epsilon();
    rejects([&]{ bad({}, c); }, "gauge");
    c.nodes = {{514,1}, std::vector<double>(514, 0)};
    c.coefficients = {{514,1}, std::vector<double>(514, 1)};
    c.groups = {{514}, std::vector<double>(514, 0)};
    rejects([&]{ prepare_rows(path, o, {}, c); }, "group row budget");
    check(!std::filesystem::exists(path), "rejected rows were published");
    auto big = line(65537);
    rejects([&]{ prepare_rows(path, big, {}); }, "node limit");
    prepare_rows(path, big, {}, {}, true);
    rejects([&]{ (void)wf::Problem::load_paged_file(path.c_str(), false); }, "invalid count");
    check(wf::Problem::load_file(path.c_str(), true).nodes() == 65537,
          "admissible spill problem failed");
    std::filesystem::remove(path);

    // Output width limit (65,536) is checked after cancelling shared columns in a contrast.
    auto make_cancelling = [](std::size_t shared) {
        constexpr std::size_t width = 36000;
        Constraints rows;
        rows.nodes = {{2, width}, std::vector<double>(2 * width)};
        rows.coefficients = {{2, width}, std::vector<double>(2 * width, 1.0)};
        rows.groups = {{2}, {0.0, 0.0}};
        rows.weights = {{2}, {1.0, 1.0}};
        rows.targets = {{2}, {0.0, 0.0}};
        const std::size_t second_base = width - shared;
        for (std::size_t i = 0; i < width; ++i) {
            rows.nodes.data[i] = static_cast<double>(i);
            rows.nodes.data[width + i] = static_cast<double>(second_base + i);
        }
        return rows;
    };
    auto wide_ok = make_cancelling(6000);   // 60,000 surviving nonzero terms
    auto wide_bad = make_cancelling(3000);  // 66,000 surviving nonzero terms
    auto wide_grid = line(70000);
    prepare_rows(path, wide_grid, {}, wide_ok, true);
    check(std::filesystem::exists(path), "post-cancellation contrast within width limit failed");
    std::filesystem::remove(path);
    rejects([&]{ prepare_rows(path, wide_grid, {}, wide_bad, true); }, "prepared stencil too wide");
    check(!std::filesystem::exists(path), "oversized contrast was published");
}
}  // namespace

int main() {
    try {
        test_line();
        test_staged_arithmetic();
        test_session_grid();
        test_anisotropic();
        test_constraints();
        test_certificates();
        test_schwarz();
        test_relations();
        test_many_grids();
        test_rejections();
    } catch (const std::exception& failure) {
        std::cerr << failure.what() << '\n';
        return 1;
    }
}
