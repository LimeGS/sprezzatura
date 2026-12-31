#include "wf/field.h"
#include "wf/global.h"
#include "wf/relations.h"
#include "wf/schwarz.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using Vector = std::vector<double>;

void check(bool value, const char* detail) {
    if (!value) throw std::runtime_error(detail);
}

void close(double actual, double expected, const char* detail) {
    check(std::abs(actual - expected) <= 1e-11 * std::max(1.0, std::abs(expected)), detail);
}

struct Block {
    Vector weights, target, fixed, field;
    wf_field_input_v1 input{};

    explicit Block(std::size_t x, std::size_t y = 1, std::size_t z = 1)
        : weights(x * y * z, 1), target(3 * weights.size()), fixed(weights.size(), NAN),
          field(weights.size()) {
        input.shape_zyx[0] = z;
        input.shape_zyx[1] = y;
        input.shape_zyx[2] = x;
        input.nodes = weights.size();
        input.spacing_xyz[0] = input.spacing_xyz[1] = input.spacing_xyz[2] = 1;
        input.weights = weights.data();
        input.target_xyz = target.data();
        input.fixed = fixed.data();
        input.device = -1;
        input.rtol = 1e-12;
        input.maxiter = 300;
    }

    void rejects(const wf_field_input_v1& request) {
        wf_field_report_v1 report{};
        char error[256] = {};
        const auto status = wf_field_solve_v1(&request, field.data(), field.size(), &report, error);
        check(status != 0 && error[0], "invalid field request accepted or missing error");
    }

    wf_field_report_v1 solve_fp32() {
        char error[256] = {};
        wf_field_report_v1 report{};
        const auto status = wf_field_solve_fp32_v1(&input, field.data(), field.size(), &report, error);
        check(status == 0 && !error[0], error);
        return report;
    }

    wf_field_report_v1 solve() {
        char error[256] = {};
        wf_field_report_v1 report{};
        const auto status = wf_field_solve_v1(&input, field.data(), field.size(), &report, error);
        check(status == 0 && !error[0], error);
        return report;
    }
};

void mixed_system() {
    // Let u=x[1], v=x[2]. After eliminating x[0]=2 and x[3]=-1:
    // 2(u-4)^2 + 5(u-2)^2 + 6(v-1)^2 + 3(v-5)^2       [grid]
    // + (u-v)^2 + (v+1)^2/2 + 2(v+3)^2                 [pairs and reference]
    // + u^2 + 2(u+v+5)^2 plus constants                [absolute and centered].
    // The centered term includes an exterior-only row with weight 6.
    Block b(2, 2);
    auto& p = b.input;
    b.fixed[0] = 2;
    b.fixed[3] = -1;
    const double weight[] = {1, 3, 5, 7}, initial[] = {123, 3, -4, 99};
    const double target[] = {1, 1, 0, 1, -1, 0, -2, 1, 0, 0, -1, 0};
    const double ref[] = {9, 6, -3, 0}, rw[] = {1, 0, 2, 3};
    const std::size_t pairs[] = {1, 2, 1, 2, 1, 1, 3, 2};
    const std::size_t offsets[] = {0, 2, 5, 5, 6}, indices[] = {0, 1, 1, 2, 3, 2};
    const double data[] = {.5, .5, 1, 1, -1, 1};
    const double weights[] = {4, 3, 6, 9}, targets[] = {1, 0, 4, 1000};
    const std::int64_t groups[] = {-1, 71, 71, 456};
    p.weights = weight;
    p.initial = initial;
    p.target_xyz = target;
    p.spacing_xyz[0] = 2;
    p.spacing_xyz[1] = 3;
    p.reference = ref;
    p.reference_weight = rw;
    p.pairs = pairs;
    p.pair_count = 4;
    p.pair_weight = .5;
    p.rows = 4;
    p.nnz = 6;
    p.indptr = offsets;
    p.indices = indices;
    p.data = data;
    p.row_weights = weights;
    p.targets = targets;
    p.groups = groups;

    // Independent reduced system H=[[11,1],[1,14.5]], b=[8,4.5].
    for (std::size_t budget = 0; budget <= 2; ++budget) {
        p.maxiter = budget;
        const auto info = b.solve();
        const auto u = b.field[1], v = b.field[2];
        check(info.iterations == budget && info.converged == (budget == 2), "budget handling");
        check(b.field[0] == 2 && b.field[3] == -1, "hard values lost");
        close(info.residual_scale, std::hypot(8, 4.5), "reduced RHS scale");
        close(info.residual_norm, std::hypot(8 - 11 * u - v, 4.5 - u - 14.5 * v),
              "true residual");
        if (budget == 0) {
            check(u == 3 && v == -4, "initial iterate lost");
        } else if (budget == 1) {
            const auto du = -21.0 / 11, dv = 59.5 / 14.5;
            const auto alpha = (-21 * du + 59.5 * dv) / (11 * du * du + 2 * du * dv + 14.5 * dv * dv);
            close(u, 3 + alpha * du, "Jacobi step u");
            close(v, -4 + alpha * dv, "Jacobi step v");
        } else {
            close(u, 223.0 / 317, "coupled field u");
            close(v, 83.0 / 317, "coupled field v");
        }
    }
    p.rtol = 1e-5;
    p.maxiter = 10;
    const auto info = b.solve_fp32();
    const auto u = b.field[1], v = b.field[2];
    check(info.converged && info.iterations == 2, "FP32 mixed solve");
    check(std::abs(u - 223.0 / 317) < 1e-6 && std::abs(v - 83.0 / 317) < 1e-6, "FP32 coupled field");
    close(info.residual_norm, std::hypot(8 - 11 * u - v, 4.5 - u - 14.5 * v), "FP32 true residual");
}

void fp32_contract() {
    Block b(2);
    b.fixed[0] = 1 + std::ldexp(1.0, -28);
    b.target[0] = b.target[3] = 1;
    b.input.maxiter = 3;
    // A binary32 recurrence reaches zero, but the true residual is
    // 2^-28 because the original anchor cannot be narrowed exactly.
    auto info = b.solve_fp32();
    check(!info.converged && info.iterations == 3 && info.residual_norm == std::ldexp(1.0, -28),
          "FP32 recurrence cannot certify the unrounded system");
    check(b.field[0] == b.fixed[0] && b.field[1] == 2, "FP32 exact anchor");
    b.input.rtol = 1e-6;
    info = b.solve_fp32();
    check(info.converged && info.iterations == 1, "FP32 attainable tolerance");
    const double initial[] = {27, 1.0 + std::ldexp(1.0, -29)};
    b.input.initial = initial;
    b.input.maxiter = 0;
    info = b.solve_fp32();
    check(!info.iterations && !info.converged && b.field[1] == 1, "FP32 zero budget");
    check(info.residual_norm == b.fixed[0], "FP32 zero-budget true residual");
    check(wf_field_solve_fp32_v1(&b.input, b.field.data(), 1, &info, nullptr), "FP32 capacity");
    b.input.device = 0;
    check(wf_field_solve_fp32_v1(&b.input, b.field.data(), 2, &info, nullptr), "FP32 CPU device");
    b.input.device = -1;
    b.weights[0] = b.weights[1] = 1e-46;
    check(wf_field_solve_fp32_v1(&b.input, b.field.data(), 2, &info, nullptr), "lost FP32 weight");
}

void anisotropic_ramp() {
    Block b(5, 4, 3);
    b.input.spacing_xyz[0] = 2;
    b.input.spacing_xyz[1] = 3;
    b.input.spacing_xyz[2] = 4;
    b.fixed[0] = 10;
    for (std::size_t i = 0; i < b.field.size(); ++i) {
        b.weights[i] = 1 + i % 9;
        b.target[3 * i] = .25;
        b.target[3 * i + 1] = -.5;
        b.target[3 * i + 2] = 1;
    }
    const auto info = b.solve();
    check(info.converged && info.iterations > 0, "nonuniform grid convergence");
    for (std::size_t i = 0; i < b.field.size(); ++i)
        close(b.field[i], 10 + .5 * (i % 5) - 1.5 * (i / 5 % 4) + 4.0 * (i / 20),
              "nonuniform XYZ grid ramp");
}

void extreme_units() {
    for (const auto scale : {1e-200, 1e200}) {
        for (const bool scale_step : {false, true}) {
            Block b(5);
            const auto step = scale_step ? scale : 1.0;
            b.fixed[0] = 0;
            for (std::size_t i = 0; i < 5; ++i) {
                b.target[3 * i] = step;
                b.weights[i] = scale_step ? 1 : scale;
            }
            const auto info = b.solve();
            check(info.converged && info.iterations == 4 && info.residual_scale == scale,
                  "lost extreme-scale right hand side or curvature");
            for (std::size_t i = 0; i < 5; ++i)
                close(b.field[i] / step, i, "extreme-scale ramp");
        }
    }
}

void fixed_and_initial() {
    Block b(2);
    b.fixed[0] = -0.0;
    b.fixed[1] = 2.375;
    const double initial[] = {123, 0x1p54};
    b.input.initial = initial;
    auto info = b.solve();
    check(info.converged && !info.iterations && info.residual_norm == 0 && info.residual_scale == 1,
          "all fixed nodes");
    check(b.field == b.fixed && std::signbit(b.field[0]), "fixed values changed");
    b.fixed[1] = NAN;
    info = b.solve();
    check(info.converged && info.iterations == 1 && b.field[1] == 0 && info.residual_scale == 1,
          "zero right hand side from nonzero initial guess");

    // In binary64, 1 - 2^54 rounds to -2^54. After the first update the
    // recurrence is zero, yet the true residual is one. A restart is needed.
    b.target[0] = b.target[3] = 1;
    b.input.maxiter = 1;
    info = b.solve();
    check(!info.converged && info.iterations == 1 && info.residual_norm == 1 && b.field[1] == 0,
          "accepted spurious recurrent convergence");
    b.input.maxiter = 2;
    info = b.solve();
    check(info.converged && info.iterations == 2 && info.residual_norm == 0 && b.field[1] == 1,
          "failed to restart from the true residual");
    check(initial[1] == 0x1p54 && std::isnan(b.fixed[1]), "input mutation");
    b.input.initial = b.field.data();  // Use a separate output buffer for this warm start.
    double result[2]{};
    b.input.maxiter = 0;
    check(!wf_field_solve_v1(&b.input, result, 2, &info, nullptr) &&
          info.converged && info.iterations == 0 && result[1] == 1,
          "exact initial field with no budget");
}

void gauges() {
    Block b(2);
    auto& p = b.input;
    b.rejects(p);  // A raw ABI caller must supply the implicit zero pin too.
    const double values[] = {-100, 7.5};
    double rw[] = {0, 0};
    p.reference = values;
    p.reference_weight = rw;
    b.rejects(p);
    rw[1] = 3;
    auto info = b.solve();
    check(info.converged, "sparse reference gauge");
    for (auto x : b.field) close(x, 7.5, "implicit recentering of reference solution");

    p.reference = p.reference_weight = nullptr;
    const std::size_t offsets[] = {0, 1, 3, 3};
    std::size_t columns[] = {1, 0, 1};
    double data[] = {1, 1, 1};
    double weights[] = {1, 1, 0}, targets[] = {0, 10, 100};
    std::int64_t groups[] = {29, 29, 29};
    p.rows = p.nnz = 3;
    p.indptr = offsets;
    p.indices = columns;
    p.data = data;
    p.row_weights = weights;
    p.targets = targets;
    p.groups = groups;
    info = b.solve();
    check(info.converged, "grouped observation gauge");
    for (auto x : b.field) close(x, 10, "implicit recentering of grouped solution");

    // A difference below the row-sum error cannot certify a gauge.
    data[1] = 0x1p-54;
    b.rejects(p);
    data[1] = 1;
    weights[1] = 0;
    b.rejects(p);
    groups[0] = -1;
    targets[0] = -3.5;
    info = b.solve();
    check(info.converged, "absolute constraint gauge");
    for (auto x : b.field) close(x, -3.5, "absolute level lost");
    b.fixed[0] = 0;
    columns[1] = 1;
    b.rejects(p);
    columns[2] = 0;
    b.rejects(p);
    columns[1] = 0;
    columns[2] = 2;
    b.rejects(p);
    columns[2] = 1;
    groups[0] = -2;
    b.rejects(p);
    groups[0] = -1;
    weights[0] = -1;
    b.rejects(p);
    weights[0] = 1;
    p.nnz = 2;
    b.rejects(p);
    p.nnz = 3;
    const std::size_t bad_offsets[] = {0, 1, 0, 3};
    p.indptr = bad_offsets;
    b.rejects(p);
    p.indptr = nullptr;
    b.rejects(p);
}

void preconditioned() {
    Block b(7, 3, 2);  // Covers arbitrary DCT lengths and a point gauge.
    b.fixed[0] = 2;
    for (std::size_t i = 0; i < b.field.size(); ++i) b.target[3 * i] = 1;
    wf_field_report_v1 report{};
    wf_field_preconditioner_v1 metadata{};
    char error[256]{};
    auto attempt = [&](int policy, wf_field_preconditioner_v1* receipt) {
        return wf_field_solve_preconditioned_v1(&b.input, policy, b.field.data(),
                                                 b.field.size(), &report, receipt, error);
    };
    check(attempt(-1, &metadata) && attempt(WF_FIELD_AMG, nullptr), "invalid preconditioner accepted");
    for (auto policy : {WF_FIELD_AMG, WF_FIELD_SPECTRAL}) {
        check(!attempt(policy, &metadata), error);
        check(report.converged && report.iterations == 1, "inexact constant block inverse");
        for (std::size_t i = 0; i < b.field.size(); ++i)
            close(b.field[i], 2 + i % 7, "preconditioned ramp");
    }
    check(metadata.spectral_kind == WF_SPECTRAL_POINT && metadata.alpha == 1, "spectral receipt");
    b.fixed[1] = 3;
    check(attempt(WF_FIELD_SPECTRAL, &metadata), "partial spectral mask accepted");
    check(!attempt(WF_FIELD_AMG, &metadata) && report.converged, "AMG partial mask");
}

void certified() {
    Block b(2);
    b.fixed[0] = 1e16;
    b.target[0] = b.target[3] = 1;
    char error[256]{};
    wf_field_report_v1 report{};
    wf_field_preconditioner_v1 metadata{};
    wf_field_accuracy_v1 bound{};
    auto solve = [&](double atol) {
        return wf_field_solve_certified_v1(&b.input, WF_FIELD_JACOBI, atol, b.field.data(),
                                            b.field.size(), &report, &metadata, &bound, error);
    };
    check(solve(0) && solve(INFINITY), "invalid absolute tolerance");
    check(!solve(0.01), error);
    check(report.converged && !bound.accepted && report.residual_norm == 0 &&
          bound.nominal == 1 && bound.error_upper >= 1, "lost physical residual");
    b.fixed[0] = 2;
    check(!solve(0.01), error);
    check(bound.accepted && bound.error_upper <= 0.01 && b.field[1] == 3, "ramp not certified");
}

void nonlinear() {
    Block b(5);
    b.fixed[0] = b.fixed[1] = b.fixed[3] = 0;
    b.fixed[4] = 10;
    const size_t offsets[] = {0, 1, 2, 3, 4, 5};
    const double coefficients[] = {1, 1, 1, 1, 1}, weights[] = {10, 10, 10, 10, 10};
    const double targets[] = {0, 0, 0, 0, 0};
    const int64_t groups[] = {0, 0, 0, 0, 0};
    auto& p = b.input;
    p.rows = p.nnz = 5;
    p.indptr = p.indices = offsets;
    p.data = coefficients;
    p.row_weights = weights;
    p.targets = targets;
    p.groups = groups;
    p.rtol = 1e-10;
    char error[256]{};
    double factors[5]{};
    wf_relation_iteration_v1 history[100]{};
    wf_relation_report_v1 report{};
    auto solve = [&](size_t capacity) {
        return wf_relations_solve_v1(&p, nullptr, 1, 1e-8, 100, WF_FIELD_JACOBI, b.field.data(),
                                     5, factors, 5, history, capacity, &report, error);
    };
    check(solve(99), "short relation history accepted");
    check(!solve(100), error);
    // For the profiled center c and free node x, 4c-x=1 and 12x-10c=0.
    check(report.converged && report.iterations > 1 && report.iterations <= 100 &&
          history[report.iterations - 1].measured && factors[4] < 0.11 &&
          std::abs(b.field[2] - 5.0 / 19) <= report.bound && report.bound <= 1e-8,
          "profiled Huber result");
    const auto outer=report.iterations;
    size_t counts[100]{};
    check(!wf_relations_solve_history_v1(&p, nullptr, 1, 1e-8, 100, WF_FIELD_JACOBI, b.field.data(),
                                         5, factors, 5, history, counts, 100, &report, error), error);
    check(report.iterations==outer && counts[outer-1]==report.inner.iterations, "inconsistent relation counts");
    for (size_t i=0;i<outer;++i) check(counts[i]==1,"one free node requires one PCG update");
}

void schwarz() {
    wf_field_input_v1 defaults{};
    wf_schwarz_options_v1 local{};
    int policy = -1;
    check(!wf_solver_profile_v1("python-v1", "schwarz", &defaults, &policy, &local)
          && defaults.rtol == 1e-6 && defaults.maxiter == 50 && policy == WF_FIELD_AMG
          && local.local_rtol == 1e-8 && local.coarse_factor == 8, "Python Schwarz profile");
    check(!wf_solver_profile_v1("native-v1", "pcg", &defaults, &policy, nullptr)
          && defaults.rtol == 1e-8 && defaults.maxiter == 4000 && policy == WF_FIELD_JACOBI,
          "native PCG profile");
    check(wf_solver_profile_v1("other", "pcg", &defaults, &policy, nullptr)
          && wf_solver_profile_v1("native-v1", "schwarz", &defaults, &policy, nullptr),
          "invalid solver profile");
    Block b(12);
    b.fixed[0] = 2;
    for (size_t i = 0; i < b.field.size(); ++i) b.target[3 * i] = 1;
    wf_schwarz_options_v1 options{4, 1, 2, 128, 50, 1e-10, 1e-7,
                                  WF_SCHWARZ_TRILINEAR, WF_FIELD_AMG, 1, 1};
    wf_schwarz_report_v1 report{};
    char error[256]{};
    auto solve = [&](wf_schwarz_callback_v1 callback) {
        return wf_schwarz_solve_v1(&b.input, &options, b.field.data(), b.field.size(),
                                   &report, callback, nullptr, error);
    };
    check(solve([](void*, size_t, double) { return 1; }), "ignored cancellation");
    check(solve([](void*, size_t i, double) { return i==1 ? -1 : 0; }), "ignored positive-iteration cancellation");
    check(!solve(nullptr), error);
    options.preconditioner=WF_FIELD_AUTO;
    check(!solve(nullptr), error);
    check(report.reason == WF_SCHWARZ_CONVERGED && report.tiles == 3 &&
          report.coarse_size && report.field_error_bound <= options.field_atol, "Schwarz solve");
    for (size_t i = 0; i < b.field.size(); ++i)
        check(std::abs(b.field[i] - (2 + i)) <= report.field_error_bound, "Schwarz bound");
}

void accelerated() {
    // Odd axis lengths, unequal weights and two nonzero anchors. The
    // manufactured linear field solves every edge equation separately.
    Block b(31, 17, 13);
    b.fixed[0] = 2;
    b.fixed.back() = 32;
    for (size_t i = 0; i < b.field.size(); ++i) {
        b.weights[i] = 0.125 + static_cast<double>(i % 13);
        b.target[3*i] = 1;
    }
    b.input.maxiter = 2000;
    b.input.rtol = 1.e-10;
    const auto solve = [&](int policy) {
        wf_field_report_v1 report{};
        wf_field_preconditioner_v1 metadata{};
        char error[256]{};
        check(!wf_field_solve_preconditioned_v1(&b.input,policy,b.field.data(),b.field.size(),
                                                 &report,&metadata,error),error);
        return report;
    };
    for (const auto policy : {WF_FIELD_JACOBI, WF_FIELD_AUTO, WF_FIELD_GEOMETRIC}) {
        const auto result = solve(policy);
        check(result.converged && result.iterations, "grid convergence");
        for (size_t i = 0; i < b.field.size(); ++i)
            check(std::abs(b.field[i] - (2 + double(i%31))) < 1.e-6, "grid solution");
        check(b.field.front()==2 && b.field.back()==32, "changed anchors");
        const auto saved = b.field;
        b.input.initial = saved.data();
        b.input.maxiter = 0;
        const auto fresh = solve(WF_FIELD_JACOBI);
        check(fresh.converged && !fresh.iterations && fresh.residual_norm == result.residual_norm,
              "reported residual differs from original operator");
        b.input.initial = nullptr;
        b.input.maxiter = 2000;
    }
    b.input.maxiter = 1;
    check(!solve(WF_FIELD_JACOBI).converged,"one step cannot solve the ramp");
    const size_t pair[]{1,b.field.size()-2};
    b.input.pairs = pair;
    b.input.pair_count = 1;
    b.input.pair_weight = 3;
    b.input.maxiter = 2000;
    check(solve(WF_FIELD_AUTO).converged && std::abs(b.field[1]-3)>0.1,"pair fallback");

    // Exact subnormal products can otherwise escape FE_UNDERFLOW.
    Block tiny(4096);
    tiny.fixed[0]=0;
    tiny.weights[3]=tiny.weights[4]=2*std::numeric_limits<double>::min();
    tiny.target[6]=1;
    tiny.target[15]=-0.5;
    for (size_t i=0;i<100;++i)
        tiny.target[3*(100+i)]=20*std::sin(3.141592653589793*double(i)/99);
    tiny.input.maxiter=1;
    tiny.rejects(tiny.input);

    Block large(53,31,23);
    large.fixed[0]=1;
    large.input.maxiter=5;
    for(size_t i=0;i<large.field.size();++i) large.target[3*i]=1;
    const auto first=large.solve();
    const auto saved=large.field;
    const auto again=large.solve();
    check(!first.converged && first.iterations==5 && first.residual_norm==again.residual_norm &&
          saved==large.field,"threaded grid replay");
}

void global_residual() {
    auto verify = [](double slope, double target, double seam, double offset, double gauge_error) {
        wf_global_v1 state{};
        state.shape[0] = 4;
        state.shape[1] = 5;
        state.shape[2] = 9;
        state.chunk = 3;
        state.rtol = 1e-6;
        state.gauge_offset = offset;
        state.use_offset = offset != 0;
        char error[256]{};
        size_t key[3], lo[3], hi[3];
        for (size_t k = 0; k < 12; ++k) {
            check(!state.converged, "partial global traversal accepted");
            check(!wf_global_next_v1(&state, key, lo, hi, error), error);
            check(key[0] == k / 6 && key[1] == k / 3 % 2 && key[2] == k % 3, "global order");
            Block b(hi[2] - lo[2], hi[1] - lo[1], hi[0] - lo[0]);
            auto& p = b.input;
            p.initial = b.field.data();
            p.spacing_xyz[1] = 2;
            p.spacing_xyz[2] = 3;
            std::vector<uint8_t> observed(p.nodes);
            for (size_t i = 0; i < p.nodes; ++i) {
                const auto x = lo[2] + i % p.shape_zyx[2];
                const auto y = lo[1] + i / p.shape_zyx[2] % p.shape_zyx[1];
                const auto z = lo[0] + i / p.shape_zyx[2] / p.shape_zyx[1];
                observed[i] = !(z % 2 && y % 3 == 0);
                b.target[3 * i] = target;
                const auto value = slope * static_cast<double>(x) + (x == 3 ? seam : 0);
                b.field[i] = offset ? static_cast<float>(value - offset) + offset : value;
                if (!x && !y && !z) {
                    b.fixed[i] = 0;
                    b.field[i] += gauge_error;
                }
            }
            wf_global_norm_v1 region{};
            check(wf_global_add_v1(&state, &p, &p, observed.data(), p.nodes - 1, &region, error) == 1 &&
                  state.completed == k, "short support advanced global cursor");
            check(!wf_global_add_v1(&state, &p, &p, observed.data(), p.nodes, &region, error), error);
        }
        check(wf_global_next_v1(&state, key, lo, hi, error) == 2, "unfinished global traversal");
        check(state.total.free_nodes == 179 && state.total.observed_nodes == 144, "halo counted twice");
        return state;
    };
    const auto ramp = verify(1, 1, 0, 0, 0);
    check(ramp.converged && ramp.total.norm == 0, "global ramp");
    // Two boundary planes supply the RHS, except for the fixed origin.
    check(std::abs(ramp.total.rhs_norm - std::sqrt(39.0)) < 1e-13, "global RHS");
    const auto seam = verify(1, 1, 0.05, 0, 0);
    // Each of 20 X lines contributes three defects: -0.05, 0.10 and -0.05.
    check(!seam.converged && std::abs(seam.total.norm - 0.05 * std::sqrt(120.0)) < 1e-13, "missed seam");
    check(verify(1, 0, 0, 0, 0).relative == -1, "nonzero residual with zero RHS");
    const auto zero = verify(0, 0, 0, 0, 0);
    check(zero.converged && zero.relative == 0, "zero residual with zero RHS");
    const auto encoded = verify(1, 1, 0, 0.35, 0);
    check(encoded.converged && encoded.fixed_error > 0 && encoded.storage_error == 0, "encoded gauge");
    check(!verify(1, 1, 0, 0.35, 1e-12).converged, "altered encoded gauge");
}

void invalid_arguments() {
    Block b(1);
    b.fixed[0] = 0;
    const auto& valid = b.input;
    const auto result = b.solve();
    check(result.converged && !result.iterations && b.field[0] == 0, "singleton grid");
    wf_field_report_v1 report{};
    double x;
    check(wf_field_solve_v1(nullptr, &x, 1, &report, nullptr) &&
          wf_field_solve_v1(&valid, nullptr, 1, &report, nullptr) &&
          wf_field_solve_v1(&valid, &x, 0, &report, nullptr) &&
          wf_field_solve_v1(&valid, &x, 1, nullptr, nullptr), "invalid ABI buffers");
    auto reject = [&](auto change) {
        auto p = valid;
        change(p);
        b.rejects(p);
    };
    reject([](auto& p) { p.device = 0; });
    reject([](auto& p) { p.nodes = 0; });
    reject([](auto& p) { p.shape_zyx[1] = 0; });
    reject([](auto& p) { p.shape_zyx[1] = 2; });
    reject([](auto& p) { p.shape_zyx[2] = std::size_t(-1); });
    reject([](auto& p) { p.fixed = nullptr; });
    reject([](auto& p) { p.weights = nullptr; });
    reject([](auto& p) { p.target_xyz = nullptr; });
    reject([](auto& p) { p.reference = p.weights; });
    reject([](auto& p) { p.reference_weight = p.weights; });
    reject([](auto& p) { p.spacing_xyz[2] = 0; });
    reject([](auto& p) { p.rtol = 0; });
    reject([](auto& p) { p.rtol = NAN; });
    reject([](auto& p) { p.pair_count = 1; });
    reject([](auto& p) { p.pair_weight = -1; });
    const std::size_t outside[] = {0, 1};
    reject([&](auto& p) {
        p.pair_count = 1;
        p.pairs = outside;
    });
    reject([](auto& p) { p.rows = 1; });
    reject([](auto& p) { p.nnz = 1; });
    reject([](auto& p) { p.rows = std::size_t(-1); });
    const double infinite = INFINITY, negative = -1;
    reject([&](auto& p) { p.fixed = &infinite; });
    reject([&](auto& p) { p.initial = &infinite; });
    reject([&](auto& p) {
        p.reference = p.weights;
        p.reference_weight = &negative;
    });
    b.weights[0] = 0;
    b.rejects(valid);
    b.weights[0] = std::numeric_limits<double>::denorm_min();
    b.rejects(valid);
    b.weights[0] = 1;
    b.target[1] = NAN;
    b.rejects(valid);
    Block large(2);
    large.fixed[0] = 0;
    large.weights[0] = large.weights[1] = 4;
    large.target[0] = large.target[3] = std::numeric_limits<double>::max();
    large.rejects(large.input);
}
void amg_csr_regression() {
    // 32x32x32 uniform grid AMG parity and latency regression check.
    Block b(32, 32, 32);
    b.fixed[0] = 0.0;
    for (std::size_t i = 0; i < b.field.size(); ++i) b.target[3 * i] = 1.0;
    b.input.rtol = 1e-8;
    b.input.maxiter = 500;
    wf_field_report_v1 report{};
    wf_field_preconditioner_v1 metadata{};
    char error[256]{};
    const auto start = std::chrono::steady_clock::now();
    check(!wf_field_solve_preconditioned_v1(&b.input, WF_FIELD_AMG, b.field.data(),
                                             b.field.size(), &report, &metadata, error),
          error);
    const auto elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    check(report.converged && report.iterations == 20, "32x32x32 AMG convergence parity");
    check(report.residual_norm / report.residual_scale <= 1e-8, "32x32x32 AMG residual tolerance");
    for (std::size_t i = 0; i < b.field.size(); ++i) {
        check(std::abs(b.field[i] - static_cast<double>(i % 32)) < 1e-6, "32x32x32 AMG ramp parity");
    }
#if defined(NDEBUG) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
    // Baseline std::map traversal takes ~1700-1900 ms on 32x32x32; CSR path runs ~630 ms.
    check(elapsed_ms < 1200.0, "32x32x32 AMG CSR latency regression");
#else
    (void)elapsed_ms;
#endif

    // Verify Schwarz aggregation coarse correction with CSR prolongators and reused scratch buffers.
    Block s(12, 6, 6);
    s.fixed[0] = 2.0;
    for (std::size_t i = 0; i < s.field.size(); ++i) s.target[3 * i] = 1.0;
    s.input.rtol = 1e-8;
    s.input.maxiter = 50;
    wf_schwarz_options_v1 options{6, 1, 2, 128, 200, 1e-10, 1e-6,
                                  WF_SCHWARZ_AGGREGATION, WF_FIELD_AMG, 1, 1};
    wf_schwarz_report_v1 sreport{};
    check(!wf_schwarz_solve_v1(&s.input, &options, s.field.data(), s.field.size(),
                               &sreport, nullptr, nullptr, error),
          error);
    check(sreport.reason == WF_SCHWARZ_CONVERGED && sreport.coarse_size > 0 &&
          sreport.field_error_bound <= options.field_atol, "Schwarz aggregation CSR solve");
    for (std::size_t i = 0; i < s.field.size(); ++i) {
        check(std::abs(s.field[i] - (2.0 + static_cast<double>(i % 12))) <= sreport.field_error_bound,
              "Schwarz aggregation ramp parity");
    }
}
}  // namespace

int main() {
    mixed_system();
    fp32_contract();
    anisotropic_ramp();
    extreme_units();
    fixed_and_initial();
    gauges();
    preconditioned();
    certified();
    nonlinear();
    schwarz();
    accelerated();
    global_residual();
    invalid_arguments();
    amg_csr_regression();
}
