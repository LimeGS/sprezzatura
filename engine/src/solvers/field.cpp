#include "wf/field.hpp"

#include "arithmetic.hpp"
#include "accuracy.hpp"
#include "field_preconditioners.hpp"

#include <algorithm>
#include <cstdio>
#include <utility>

namespace wf {
namespace {
using namespace arithmetic;

double peak(const Vector& v) {
    double result = 0;
    for (double x : v) result = std::max(result, std::abs(x));
    return result;
}

// As in Core, repeat reductions in scaled units when binary64 squares or
// products can overflow or lose significant bits to gradual underflow.
double norm2(const Vector& v) {
    double sum = 0;
    for (double x : v) sum += x * x;
    const double length = std::sqrt(sum);
    if (std::isfinite(length) && length > 1e-145) return length;
    const auto scale = peak(v);
    if (scale == 0) return 0;
    sum = 0;
    for (double x : v) {
        const auto y = x / scale;
        sum += y * y;
    }
    return checked(scale * std::sqrt(sum));
}

struct Product {
    double value;
    int exponent;
};

Product positive_dot(const Vector& a, const Vector& b) {
    double sum = 0;
    for (std::size_t i = 0; i < a.size(); ++i) sum += a[i] * b[i];
    int exponent = 0;
    if (!std::isfinite(sum) || std::abs(sum) < 1e-290) {
        const double left = peak(a), right = peak(b);
        require(left > 0 && right > 0, "zero field PCG curvature");
        int ea, eb;
        const auto ma = std::frexp(left, &ea), mb = std::frexp(right, &eb);
        sum = 0;
        for (std::size_t i = 0; i < a.size(); ++i) sum += (a[i] / left) * (b[i] / right);
        sum = sum * ma * mb;
        exponent = ea + eb;
    }
    require(checked(sum) > 0, "nonpositive field PCG curvature");
    return {sum, exponent};
}

double ratio(Product a, Product b) {
    if (a.exponent == b.exponent) return divide(a.value, b.value);
    int ea, eb;
    const auto ma = std::frexp(a.value, &ea), mb = std::frexp(b.value, &eb);
    const auto result = checked(std::ldexp(ma / mb, ea + a.exponent - eb - b.exponent));
    require(result > 0, "underflow in field PCG step");
    return result;
}

Vector residual(const FieldSystem& system, const Vector& x) {
    auto r = system.matvec(x);
    for (std::size_t i = 0; i < r.size(); ++i) r[i] = checked(system.rhs[i] - r[i]);
    return r;
}

wf_field_report_v1 solve(const wf_field_input_v1& input, double* output, int policy,
                         wf_field_preconditioner_v1& metadata, double field_atol = 0,
                         wf_field_accuracy_v1* accuracy = nullptr) {
    FieldSystem system(input);
    const auto precondition = detail::field_preconditioner(input, system, policy, metadata);
    if (!accuracy) return detail::run_pcg(input, system, precondition, output);
    accuracy->factor = detail::field_factor(input);
    const double tolerance = accuracy->factor ? field_atol / accuracy->factor
                                               : std::numeric_limits<double>::infinity();
    const auto report = detail::run_pcg(input, system, precondition, output, tolerance);
    accuracy->threshold = std::min(input.rtol * report.residual_scale, tolerance);
    accuracy->residual_upper = detail::residual_upper(input, output, &accuracy->nominal);
    accuracy->error_upper = detail::error_upper(accuracy->factor, accuracy->residual_upper);
    accuracy->accepted = report.converged && accuracy->error_upper <= field_atol;
    return report;
}
}  // namespace

wf_field_report_v1 detail::run_pcg(const wf_field_input_v1& input, FieldSystem& system,
                                   const Cycle& precondition, double* output, double tolerance) {
    auto x = std::move(system.initial);
    const double rhs_norm = norm2(system.rhs);
    const double scale = rhs_norm ? rhs_norm : 1;
    const double threshold = std::min(input.rtol * scale, tolerance);
    auto r = residual(system, x);
    double length = norm2(r);
    std::size_t iterations = 0;
    Vector z(input.nodes), p;
    Product previous{};
    bool restart = true;
    while (iterations < input.maxiter && length > threshold) {
        if (precondition) {
            z = precondition(r);
        } else {
            for (std::size_t i = 0; i < x.size(); ++i) z[i] = multiply(r[i], system.inverse[i]);
        }
        const auto rz = positive_dot(r, z);
        if (restart) {
            p = z;
        } else {
            const double beta = ratio(rz, previous);
            for (std::size_t i = 0; i < x.size(); ++i)
                p[i] = checked(multiply(beta, p[i]) + z[i]);
        }
        previous = rz;
        const auto ap = system.matvec(p);
        const double alpha = ratio(rz, positive_dot(p, ap));
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] = checked(x[i] + multiply(alpha, p[i]));
            r[i] = checked(r[i] - multiply(alpha, ap[i]));
        }
        ++iterations;
        length = norm2(r);
        // The recurrence can drift. Only a fresh residual can stop the solve,
        // including on the last allowed iteration. Restart if it fails.
        restart = length <= threshold || iterations == input.maxiter;
        if (restart) {
            r = residual(system, x);
            length = norm2(r);
        }
    }
    require(std::isfinite(length / scale), "nonfinite relative field residual");
    for (std::size_t i = 0; i < x.size(); ++i)
        output[i] = system.fixed[i] ? system.fixed_values[i] : x[i];
    return {iterations, length, scale, length <= threshold};
}
}  // namespace wf

extern "C" int wf_field_solve_preconditioned_v1(const wf_field_input_v1* input, int policy,
                                                double* output, size_t capacity, wf_field_report_v1* report,
                                                wf_field_preconditioner_v1* metadata, char error[256]) {
    if (error) error[0] = '\0';
    try {
        wf::arithmetic::require(input && report && output && metadata && capacity >= input->nodes,
                                "invalid field solve buffers");
        wf::arithmetic::require(input->device == -1, "CPU field solve requires device -1");
        *metadata = {};
        *report = wf::solve(*input, output, policy, *metadata);
        return 0;
    } catch (const std::exception& e) {
        if (error) std::snprintf(error, 256, "%s", e.what());
    } catch (...) {
        if (error) std::snprintf(error, 256, "unknown field solve failure");
    }
    return 1;
}

extern "C" int wf_field_solve_v1(const wf_field_input_v1* input, double* output,
                                 size_t capacity, wf_field_report_v1* report, char error[256]) {
    wf_field_preconditioner_v1 metadata{};
    return wf_field_solve_preconditioned_v1(input, WF_FIELD_JACOBI, output, capacity,
                                             report, &metadata, error);
}

extern "C" int wf_field_solve_certified_v1(const wf_field_input_v1* input, int policy, double field_atol,
                                            double* output, size_t capacity, wf_field_report_v1* report,
                                            wf_field_preconditioner_v1* metadata, wf_field_accuracy_v1* accuracy,
                                            char error[256]) {
    if (error) *error = 0;
    try {
        wf::arithmetic::require(input && report && output && metadata && accuracy && capacity >= input->nodes,
                                "invalid certified field buffers");
        wf::arithmetic::require(input->device == -1 && field_atol > 0 && std::isfinite(field_atol),
                                "CPU certification requires positive finite field_atol");
        *metadata = {};
        *accuracy = {};
        *report = wf::solve(*input, output, policy, *metadata, field_atol, accuracy);
        return 0;
    } catch (const std::exception& e) {
        if (error) std::snprintf(error, 256, "%s", e.what());
    } catch (...) {
        if (error) std::snprintf(error, 256, "unknown field certification failure");
    }
    return 1;
}
