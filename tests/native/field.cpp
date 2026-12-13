#include "wf/field.h"

#include <algorithm>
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
}  // namespace

int main() {
    mixed_system();
    anisotropic_ramp();
    extreme_units();
    fixed_and_initial();
    gauges();
    invalid_arguments();
}
