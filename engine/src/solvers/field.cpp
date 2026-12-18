#include "error_text.hpp"
#include "wf/field.hpp"

#include "arithmetic.hpp"
#include "accuracy.hpp"
#include "field_preconditioners.hpp"
#include "field_fp32.hpp"
#include "grid_pcg.hpp"
#include "field_replay.hpp"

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
        int ea = 0, eb = 0;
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
    int ea = 0, eb = 0;
    const auto ma = std::frexp(a.value, &ea), mb = std::frexp(b.value, &eb);
    const auto result = checked(std::ldexp(ma / mb, ea + a.exponent - eb - b.exponent));
    require(result > 0, "underflow in field PCG step");
    return result;
}

Vector residual(const FieldSystem& system, std::span<const double> x,
                const detail::FieldReplay* extra=nullptr) {
    auto r = extra ? extra->apply(system,x) : system.matvec(x);
    for (std::size_t i = 0; i < r.size(); ++i) r[i] = checked(system.rhs[i] - r[i]);
    return r;
}

// Keep the binary32 Krylov space separate from the original operator.
// In particular, comparing a rounded right-hand side to a rounded product
// can report convergence for a solution outside the requested tolerance.
wf_field_report_v1 solve_fp32(const wf_field_input_v1& input, double* output) {
    namespace f32 = detail::fp32;
    f32::check_environment();
    FieldSystem system(input);
    f32::Operator op(input, system);
    const auto inverse = f32::convert(system.inverse);
    Vector{}.swap(system.inverse);
    auto x = f32::convert(system.initial);
    Vector{}.swap(system.initial);
    f32::Values r(input.nodes), z(input.nodes), p(input.nodes), ap(input.nodes);
    const double rhs_norm = norm2(system.rhs);
    const double scale = rhs_norm ? rhs_norm : 1;
    const double threshold = multiply(input.rtol, scale);
    std::size_t iterations = 0;
    const auto refresh = [&]() {
        std::copy(x.begin(), x.end(), output);
        const auto exact = residual(system, {output, input.nodes});
        const double length = norm2(exact);
        if (iterations < input.maxiter && length > threshold)
            std::transform(exact.begin(), exact.end(), r.begin(), f32::narrow);
        return length;
    };
    double length = refresh();
    bool restart = true;
    double previous = 0;
    while (iterations < input.maxiter && length > threshold) {
        for (std::size_t i = 0; i < input.nodes; ++i)
            z[i] = f32::product(inverse[i], r[i]);
        const auto rz = f32::dot(r, z);
        require(rz > 0, "nonpositive FP32 preconditioned product");
        if (restart) {
            p = z;
        } else {
            const auto beta = f32::narrow(rz / previous);
            for (std::size_t i = 0; i < input.nodes; ++i)
                p[i] = f32::checked(z[i] + f32::product(beta, p[i]));
        }
        previous = rz;
        op.apply(p, ap, z);  // The direction has consumed z. Reuse its storage for the CSR adjoint.
        const auto curvature = f32::dot(p, ap);
        require(curvature > 0, "nonpositive FP32 field PCG curvature");
        const auto alpha = f32::narrow(rz / curvature);
        for (std::size_t i = 0; i < input.nodes; ++i) {
            x[i] = f32::checked(x[i] + f32::product(alpha, p[i]));
            r[i] = f32::checked(r[i] - f32::product(alpha, ap[i]));
        }
        ++iterations;
        length = std::sqrt(f32::dot(r, r));
        restart = length <= threshold || iterations == input.maxiter;
        if (restart) length = refresh();
    }
    require(std::isfinite(length / scale), "nonfinite relative field residual");
    for (std::size_t i = 0; i < input.nodes; ++i)
        output[i] = system.fixed[i] ? system.fixed_values[i] : x[i];
    return {iterations, length, scale, length <= threshold};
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

static wf_field_report_v1 iterate(const wf_field_input_v1& input, FieldSystem& system,
                                  const detail::Cycle& precondition, double* output, double tolerance,
                                  const detail::FieldReplay* extra) {
    const bool regular = detail::GridPCG::supported() && !precondition && !extra && !input.pair_count && !system.constraints &&
                         system.reference_weight.empty() && input.nodes>=4096 && input.shape_zyx[2]>=8;
    auto x = regular ? system.initial : std::move(system.initial);
    const double rhs_norm = norm2(system.rhs);
    const double scale = rhs_norm ? rhs_norm : 1;
    const double threshold = std::min(input.rtol * scale, tolerance);
    auto r = residual(system, x,extra);
    double length = norm2(r);
    std::size_t iterations = 0;
    if (regular && length>threshold && input.maxiter) {
        detail::GridPCG solver(input,system);
        auto result=solver.solve(x,r,scale,threshold,input.maxiter,[&] {
            r=residual(system,x);
            return norm2(r);
        });
        if (result) {
            require(std::isfinite(result->residual_norm/scale),"nonfinite relative field residual");
            for (std::size_t i=0;i<x.size();++i)
                output[i]=system.fixed[i] ? system.fixed_values[i] : x[i];
            return *result;
        }
        x=std::move(system.initial);
        r=residual(system,x);
        length=norm2(r);
    }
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
        const auto ap = extra ? extra->apply(system,p) : system.matvec(p);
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
            r = residual(system, x,extra);
            length = norm2(r);
        }
    }
    require(std::isfinite(length / scale), "nonfinite relative field residual");
    for (std::size_t i = 0; i < x.size(); ++i)
        output[i] = system.fixed[i] ? system.fixed_values[i] : x[i];
    return {iterations, length, scale, length <= threshold};
}

wf_field_report_v1 detail::run_pcg(const wf_field_input_v1& input, FieldSystem& system,
                                   const Cycle& precondition, double* output, double tolerance) {
    return iterate(input,system,precondition,output,tolerance,nullptr);
}

wf_field_report_v1 detail::replay_solve(const wf_field_input_v1& input,double* output,
                                         const FieldReplay& extra, int policy, const ScanRows& rows) {
    require(input.device == -1 && output && rows, "row replay requires CPU and a row source");
    auto system = extra.prepare(input);
    wf_field_preconditioner_v1 metadata{};
    auto precondition = field_preconditioner(input, system, policy, metadata, rows);
    return iterate(input, system, precondition, output, std::numeric_limits<double>::infinity(), &extra);
}
}  // namespace wf

extern "C" int wf_field_solve_preconditioned_v1(const wf_field_input_v1* input, int policy,
                                                double* output, size_t capacity, wf_field_report_v1* report,
                                                wf_field_preconditioner_v1* metadata, char error[256]) {
    return wf::detail::abi_call(error, "unknown field solve failure", [&] {
        wf::arithmetic::require(input && report && output && metadata && capacity >= input->nodes,
                                "invalid field solve buffers");
        wf::arithmetic::require(input->device == -1, "CPU field solve requires device -1");
        *metadata = {};
        *report = wf::solve(*input, output, policy, *metadata);
    });
}

extern "C" int wf_field_solve_v1(const wf_field_input_v1* input, double* output,
                                 size_t capacity, wf_field_report_v1* report, char error[256]) {
    wf_field_preconditioner_v1 metadata{};
    return wf_field_solve_preconditioned_v1(input, WF_FIELD_JACOBI, output, capacity,
                                             report, &metadata, error);
}

extern "C" int wf_field_solve_fp32_v1(const wf_field_input_v1* input, double* output,
                                      size_t capacity, wf_field_report_v1* report, char error[256]) {
    return wf::detail::abi_call(error, "unknown FP32 field solve failure", [&] {
        wf::arithmetic::require(input && report && output && capacity >= input->nodes,
                                "invalid FP32 field solve buffers");
        wf::arithmetic::require(input->device == -1, "CPU field solve requires device -1");
        *report = wf::solve_fp32(*input, output);
    });
}

extern "C" int wf_field_solve_certified_v1(const wf_field_input_v1* input, int policy, double field_atol,
                                            double* output, size_t capacity, wf_field_report_v1* report,
                                            wf_field_preconditioner_v1* metadata, wf_field_accuracy_v1* accuracy,
                                            char error[256]) {
    return wf::detail::abi_call(error, "unknown field certification failure", [&] {
        wf::arithmetic::require(input && report && output && metadata && accuracy && capacity >= input->nodes,
                                "invalid certified field buffers");
        wf::arithmetic::require(input->device == -1 && field_atol > 0 && std::isfinite(field_atol),
                                "CPU certification requires positive finite field_atol");
        *metadata = {};
        *accuracy = {};
        *report = wf::solve(*input, output, policy, *metadata, field_atol, accuracy);
    });
}
