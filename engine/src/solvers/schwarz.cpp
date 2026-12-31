#include "error_text.hpp"
#include "wf/schwarz.h"

#include "accuracy.hpp"
#include "arithmetic.hpp"
#include "field_preconditioners.hpp"
#include "wf/coarse.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <numeric>
#include <string_view>
#include <utility>

extern "C" int wf_solver_profile_v1(const char* name, const char* method, wf_field_input_v1* field,
                                     int* policy, wf_schwarz_options_v1* local) {
    if (!name || !method || !field || !policy) return 1;
    const std::string_view profile(name), solver(method);
    const bool python = profile == "python-v1", schwarz = solver == "schwarz";
    if ((!python && profile != "native-v1") ||
        (schwarz ? !local : solver != "pcg" && solver != "relations")) return 1;
    field->rtol = python ? (schwarz ? 1e-6 : 1e-5) : 1e-8;
    field->maxiter = python && schwarz ? 50 : 4000;
    *policy = python && schwarz ? WF_FIELD_AMG : WF_FIELD_JACOBI;
    if (schwarz)
        *local = {32, 4, python ? 8U : 0U, 200000, 4000, python ? 1e-8 : 1e-3,
                  0, WF_SCHWARZ_TRILINEAR, *policy, 0, 1};
    return 0;
}

namespace {
using namespace wf::arithmetic;
using wf::FieldSystem;
using wf::ShapeZYX;
using wf::Vector;
using wf::detail::Cycle;
using Field = wf_field_input_v1;
using Settings = wf_schwarz_options_v1;
using Report = wf_schwarz_report_v1;
using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// Work in homogeneous units. A large exponent can otherwise overflow
// an AMG product, or discard the entire right-hand side in a dot product.
int rescale(Field& p, Vector& weights) {
    auto [low, high] = std::minmax_element(p.weights, p.weights + p.nodes);
    double a = *low, b = *high;
    if (p.pair_weight) {
        a = std::min(a, p.pair_weight);
        b = std::max(b, p.pair_weight);
    }
    require(a > 0 && std::isfinite(b), "invalid field weights");
    const int exponent = std::ilogb(b);
    if (std::abs(exponent) < 330 || (exponent > 0 && std::ilogb(a) - exponent < -1022)) return 0;
    weights.resize(p.nodes);
    for (size_t i = 0; i < p.nodes; ++i) weights[i] = std::ldexp(p.weights[i], -exponent);
    p.weights = weights.data();
    p.pair_weight = std::ldexp(p.pair_weight, -exponent);
    return exponent;
}

struct Product {
    double mantissa;
    int exponent;
};

// Polak-Ribiere needs signed products. Recompute a problematic dot
// product with exact powers of two before forming the step ratio.
Product product(const Vector& a, const Vector& b) {
    double sum = std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
    int ea = 0, eb = 0, exponent = 0;
    if (!std::isnormal(sum)) {
        double left = 0, right = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            left = std::max(left, std::abs(a[i]));
            right = std::max(right, std::abs(b[i]));
        }
        std::frexp(left, &ea);
        std::frexp(right, &eb);
        sum = 0;
        for (size_t i = 0; i < a.size(); ++i) sum += std::ldexp(a[i], -ea) * std::ldexp(b[i], -eb);
    }
    return {std::frexp(sum, &exponent), exponent + ea + eb};
}

double ratio(Product a, Product b) {
    return std::ldexp(a.mantissa / b.mantissa, a.exponent - b.exponent);
}

void call(int status, const char* error) {
    if (status) throw std::runtime_error(error);
}

// Reuse the streamed solver's trilinear Galerkin assembly on a single
// owned box. Discrete pairs enter it as two-coefficient, independent rows.
Cycle trilinear(Field p, const FieldSystem& system, const Settings& options, Report& report) {
    wf_coarse_v1* raw = nullptr;
    size_t shape[3], origin[3]{};
    char error[256]{};
    call(wf_coarse_create_v1(p.shape_zyx, options.coarse_factor, &raw, shape, error), error);
    std::shared_ptr<wf_coarse_v1> space(raw, wf_coarse_destroy_v1);
    const size_t n = shape[0] * shape[1] * shape[2];
    wf_coarse_box_v1 box{};
    std::copy_n(p.shape_zyx, 3, box.hi);
    std::vector<uint8_t> free(p.nodes);
    for (size_t i = 0; i < p.nodes; ++i) free[i] = !system.fixed[i];
    p.rows = p.pair_count;
    p.nnz = 2 * p.rows;
    std::vector<size_t> offsets(p.rows + 1);
    Vector coefficients(p.nnz), weights(p.rows, p.pair_weight);
    std::vector<int64_t> groups(p.rows, -1);
    for (size_t i = 0; i < p.rows; ++i) {
        offsets[i + 1] = 2 * (i + 1);
        coefficients[2 * i] = 1;
        coefficients[2 * i + 1] = -1;
    }
    p.indptr = offsets.data();
    p.indices = p.pairs;
    p.data = coefficients.data();
    p.row_weights = weights.data();
    p.groups = groups.data();
    p.pair_count = 0;
    call(wf_coarse_add_v1(raw, origin, &box, &p, free.data(), nullptr, error), error);
    wf_coarse_setup_v1 setup{};
    call(wf_coarse_factor_v1(raw, options.direct_coarse_limit, 0, &setup, error), error);
    report.coarse_size = setup.active;
    report.coarse_nnz = setup.nnz;
    report.coarse_iterative = setup.iterative;
    return [space, box, free = std::move(free), n](const Vector& r) {
        char message[256]{};
        double norms[2]{};
        Vector rhs(n), x(n), z(r.size());
        call(wf_coarse_restrict_v1(space.get(), &box, r.size(), r.data(), free.data(),
                                   nullptr, rhs.data(), n, norms, message), message);
        wf_coarse_result_v1 result{};
        call(wf_coarse_solve_v1(space.get(), rhs.data(), n, 0, x.data(), &result, message), message);
        call(wf_coarse_prolong_v1(space.get(), &box, nullptr, x.data(), n, z.data(), z.size(),
                                  message), message);
        return z;
    };
}

struct AggregationState {
    std::vector<size_t> free;
    std::vector<wf::detail::CsrMatrix> levels;
    Cycle solve;
    std::vector<Vector> restricted;
    std::vector<Vector> prolonged;

    AggregationState(std::vector<size_t> nodes, std::vector<wf::detail::CsrMatrix> transfers,
                     Cycle solver, size_t coarse_size)
        : free(std::move(nodes)), levels(std::move(transfers)), solve(std::move(solver)) {
        restricted.reserve(levels.size() + 1);
        restricted.emplace_back(free.size());
        for (size_t k = 0; k < levels.size(); ++k) {
            const size_t next_size = k + 1 < levels.size() ? levels[k + 1].rows() : coarse_size;
            restricted.emplace_back(next_size);
        }
        prolonged.reserve(levels.size());
        for (const auto& level : levels) prolonged.emplace_back(level.rows());
    }
};

Cycle aggregation(const Field& p, const FieldSystem& system, const Settings& options, Report& report) {
    wf_field_preconditioner_v1 metadata{};
    std::vector<size_t> free;
    auto matrix = wf::detail::field_matrix(p, system, free, metadata);
    size_t target = matrix.size();
    for (int d = 0; d < 3; ++d) target /= options.coarse_factor;
    auto levels = wf::detail::aggregate_space(matrix, std::max<size_t>(1, target));
    report.coarse_size = matrix.size();
    report.coarse_iterative = matrix.size() > options.direct_coarse_limit;
    auto solve = wf::detail::factor_space(matrix, options.direct_coarse_limit, report.coarse_nnz);
    auto state = std::make_shared<AggregationState>(
        std::move(free), std::move(levels), std::move(solve), matrix.size());
    // Compose transfer applications using CSR prolongators and reused scratch vectors.
    return [state = std::move(state)](const Vector& r) {
        const auto count = state->free.size();
        auto& b0 = state->restricted[0];
        for (size_t i = 0; i < count; ++i) b0[i] = r[state->free[i]];
        for (size_t k = 0; k < state->levels.size(); ++k) {
            const auto& p_k = state->levels[k];
            const auto& src = state->restricted[k];
            auto& dst = state->restricted[k + 1];
            std::fill(dst.begin(), dst.end(), 0.0);
            for (size_t i = 0; i < p_k.rows(); ++i) {
                const double bi = src[i];
                for (size_t e = p_k.row_ptr[i]; e < p_k.row_ptr[i + 1]; ++e) {
                    const auto j = p_k.col_idx[e];
                    dst[j] = checked(dst[j] + multiply(p_k.values[e], bi));
                }
            }
        }
        Vector x = state->solve(state->restricted.back());
        for (size_t k = state->levels.size(); k-- > 0;) {
            const auto& p_k = state->levels[k];
            const auto& src = (k + 1 == state->levels.size()) ? x : state->prolonged[k + 1];
            auto& dst = state->prolonged[k];
            for (size_t i = 0; i < p_k.rows(); ++i) {
                double sum = 0.0;
                for (size_t e = p_k.row_ptr[i]; e < p_k.row_ptr[i + 1]; ++e) {
                    sum = checked(sum + multiply(p_k.values[e], src[p_k.col_idx[e]]));
                }
                dst[i] = sum;
            }
        }
        const auto& fine = state->levels.empty() ? x : state->prolonged[0];
        Vector out(r.size());
        for (size_t i = 0; i < count; ++i) out[state->free[i]] = fine[i];
        return out;
    };
}

// Freeze the mask and operator, never the boundary values. Each visit
// injects new interface data and the current values of remote pair endpoints.
struct Tile {
    std::vector<size_t> indices;
    std::vector<uint8_t> write;
    std::vector<wf::NodePair> cut;
    std::unique_ptr<FieldSystem> system;
    Vector source;
    Cycle precondition;
    Field problem{};

    Tile(const Field& p, const Settings& options, ShapeZYX key, double tolerance) {
        ShapeZYX low, high, lo, hi;
        Field local{};
        local.nodes = 1;
        for (size_t d = 0; d < 3; ++d) {
            low[d] = key[d] * options.chunk;
            high[d] = low[d] + std::min(options.chunk, p.shape_zyx[d] - low[d]);
            lo[d] = low[d] - std::min(options.halo, low[d]);
            hi[d] = high[d] + std::min(options.halo, p.shape_zyx[d] - high[d]);
            local.shape_zyx[d] = hi[d] - lo[d];
            local.nodes *= local.shape_zyx[d];
            local.spacing_xyz[d] = p.spacing_xyz[d];
        }
        local.rtol = tolerance;
        local.maxiter = options.local_maxiter;
        local.device = -1;
        local.pair_weight = p.pair_weight;
        problem = local;
        Vector fixed(local.nodes), target(3 * local.nodes), weight(local.nodes);
        indices.reserve(local.nodes);
        write.reserve(local.nodes);
        for (size_t z = lo[0]; z < hi[0]; ++z)
            for (size_t y = lo[1]; y < hi[1]; ++y)
                for (size_t x = lo[2]; x < hi[2]; ++x) {
                    const ShapeZYX point{z, y, x};
                    const auto node = (z * p.shape_zyx[1] + y) * p.shape_zyx[2] + x;
                    const auto i = indices.size();
                    indices.push_back(node);
                    std::copy_n(p.target_xyz + 3 * node, 3, target.data() + 3 * i);
                    weight[i] = p.weights[node];
                    bool owned = true, internal = false;
                    for (size_t d = 0; d < 3; ++d) {
                        owned &= point[d] >= low[d] && point[d] < high[d];
                        internal |= (point[d] == lo[d] && lo[d]) ||
                                    (point[d] + 1 == hi[d] && hi[d] < p.shape_zyx[d]);
                    }
                    write.push_back(!options.restricted || owned);
                    if (!internal && std::isnan(p.fixed[node])) fixed[i] = p.fixed[node];
                }
        local.fixed = fixed.data();
        local.weights = weight.data();
        local.target_xyz = target.data();

        auto position = [&](size_t node) {
            size_t i = 0, stride = 1;
            for (size_t d = 3; d-- > 0;) {
                const auto c = node % p.shape_zyx[d];
                if (c < lo[d] || c >= hi[d]) return local.nodes;
                node /= p.shape_zyx[d];
                i += (c - lo[d]) * stride;
                stride *= local.shape_zyx[d];
            }
            return i;
        };
        std::vector<size_t> pairs;
        for (size_t k = 0; k < p.pair_count; ++k) {
            const auto u = p.pairs[2 * k], v = p.pairs[2 * k + 1];
            const auto a = position(u), b = position(v);
            if (a != local.nodes && b != local.nodes) {
                pairs.push_back(a);
                pairs.push_back(b);
            } else if (a != local.nodes) cut.push_back({a, v});
            else if (b != local.nodes) cut.push_back({b, u});
        }
        local.pairs = pairs.data();
        local.pair_count = pairs.size() / 2;
        // problem has no borrowed pointers after setup. Retain this count
        // so a cached tile with internal pairs uses the complete operator.
        problem.pair_count = local.pair_count;
        Vector penalty, zero;
        if (!cut.empty()) {
            penalty.resize(local.nodes);
            zero.resize(local.nodes);
            for (auto pair : cut) penalty[pair[0]] = checked(penalty[pair[0]] + p.pair_weight);
            local.reference_weight = penalty.data();
            local.reference = zero.data();
        }
        // Assemble with zero boundary values. The source, inverse and cycle
        // can all be reused; only the reduced RHS and starting field change.
        system = std::make_unique<FieldSystem>(local);
        source = std::move(system->rhs);
        wf_field_preconditioner_v1 metadata{};
        precondition = wf::detail::field_preconditioner(local, *system, options.preconditioner, metadata);
    }

    void apply(Vector& field, Report& report) {
        auto& s = *system;
        s.initial.resize(indices.size());
        for (size_t i = 0; i < indices.size(); ++i) {
            const auto value = field[indices[i]];
            if (s.fixed[i]) s.fixed_values[i] = value;
            s.initial[i] = s.fixed[i] ? 0 : value;
        }
        s.rhs = source;
        for (auto [i, j] : cut)
            if (!s.fixed[i]) s.rhs[i] = checked(s.rhs[i] + multiply(problem.pair_weight, field[j]));
        auto out = s.grid.matvec(s.fixed_values);
        for (size_t i = 0; i < out.size(); ++i)
            if (!s.fixed[i]) s.rhs[i] = checked(s.rhs[i] - out[i]);
        const auto result = wf::detail::run_pcg(problem, s, precondition, out.data());
        ++report.local_solves;
        report.local_iterations += result.iterations;
        if (!result.converged) ++report.nonconverged;
        for (size_t i = 0; i < out.size(); ++i)
            if (write[i]) field[indices[i]] = out[i];
    }
};

struct Sweep {
    ShapeZYX grid;
    Cycle coarse;
    std::vector<std::unique_ptr<Tile>> tiles;

    Sweep(const Field& p, const Settings& options, Report& report) {
        report.tiles = 1;
        for (size_t d = 0; d < 3; ++d) {
            grid[d] = 1 + (p.shape_zyx[d] - 1) / options.chunk;
            report.tiles *= grid[d];
        }
        require(report.tiles == 1 || options.halo, "multiple tiles require a positive halo");
    }

    Vector apply(const Field& p, const FieldSystem& system, const Settings& options,
                 const Vector& x, const Vector& r, Report& report) {
        auto trial = coarse ? coarse(r) : Vector(p.nodes);
        for (size_t i = 0; i < p.nodes; ++i)
            trial[i] = system.fixed[i] ? system.fixed_values[i] : checked(trial[i] + x[i]);
        const auto start = Clock::now();
        if (tiles.empty()) {
            // Parity order, stable ZYX within each colour. Successive crops
            // see all prior updates, including through nonlocal pairs.
            for (size_t c = 0; c < 8; ++c)
                for (size_t z = c >> 2; z < grid[0]; z += 2)
                    for (size_t y = (c >> 1) & 1; y < grid[1]; y += 2)
                        for (size_t i = c & 1; i < grid[2]; i += 2) {
                            auto tile = std::make_unique<Tile>(p, options, ShapeZYX{z, y, i}, report.local_rtol);
                            tile->apply(trial, report);
                            if (options.reuse_local) tiles.push_back(std::move(tile));
                        }
        } else {
            for (const auto& tile : tiles) tile->apply(trial, report);
        }
        report.local_seconds += seconds(start);
        for (size_t i = 0; i < p.nodes; ++i) trial[i] = system.fixed[i] ? 0 : checked(trial[i] - x[i]);
        ++report.sweeps;
        return trial;
    }
};

Report solve(Field p, const Settings options, double* output, wf_schwarz_callback_v1 callback,
             wf_schwarz_history_v1 receive, void* context) {
    require(p.device == -1 && p.nodes && p.nodes <= std::vector<wf::XYZ>().max_size() &&
            p.weights && p.fixed && p.target_xyz && !p.rows && !p.nnz && !p.reference && !p.reference_weight,
            "Schwarz requires a CPU grid with discrete pairs");
    require(p.pair_count <= std::vector<wf::NodePair>().max_size() && (!p.pair_count || p.pairs) &&
            p.pair_weight >= 0 && std::isfinite(p.pair_weight), "invalid Schwarz pairs");
    require(options.chunk && options.coarse_factor != 1 &&
            (options.coarse_kind == WF_SCHWARZ_TRILINEAR || options.coarse_kind == WF_SCHWARZ_AGGREGATION) &&
            (options.preconditioner == WF_FIELD_AMG || options.preconditioner == WF_FIELD_JACOBI ||
             options.preconditioner == WF_FIELD_GEOMETRIC || options.preconditioner == WF_FIELD_AUTO) &&
            (options.reuse_local == 0 || options.reuse_local == 1) &&
            (options.restricted == 0 || options.restricted == 1) &&
            options.local_rtol > 0 && std::isfinite(options.local_rtol) &&
            options.field_atol >= 0 && std::isfinite(options.field_atol), "invalid Schwarz options");
    std::vector<size_t> pairs;
    for (size_t i = 0; i < p.pair_count; ++i) {
        const auto a = p.pairs[2 * i], b = p.pairs[2 * i + 1];
        require(a < p.nodes && b < p.nodes, "pair outside grid");
        if (a != b && p.pair_weight) {
            pairs.push_back(a);
            pairs.push_back(b);
        }
    }
    p.pairs = pairs.data();
    p.pair_count = pairs.size() / 2;
    if (pairs.empty()) p.pair_weight = 0;
    Vector weights;
    const int exponent = rescale(p, weights);
    // An observer may reuse the caller's arrays on the same thread. Both
    // later tile rebuilds and the final certificate must see the same data.
    // Pairs are already owned. The initial iterate is read before callbacks.
    Vector target, pins, history;
    if (callback) {
        target.assign(p.target_xyz, p.target_xyz + 3 * p.nodes);
        pins.assign(p.fixed, p.fixed + p.nodes);
        if (weights.empty()) weights.assign(p.weights, p.weights + p.nodes);
        p.target_xyz = target.data();
        p.fixed = pins.data();
        p.weights = weights.data();
    }
    FieldSystem system(p);
    Vector x = std::move(system.initial);
    p.initial = nullptr;
    const double scale = norm(system.rhs);
    const double factor = options.field_atol ? wf::detail::field_factor(p) : 0;
    Report report{};
    report.reason = WF_SCHWARZ_MAXITER;
    report.residual_scale = scale ? std::ldexp(scale, exponent) : 1;
    report.local_rtol = options.local_rtol;
    if (factor && scale)
        report.local_rtol = std::min(report.local_rtol, std::max(std::numeric_limits<double>::min(),
                                      options.field_atol / factor / scale / 100));
    Sweep sweep(p, options, report);
    auto residual = [&] {
        auto r = system.matvec(x);
        for (size_t i = 0; i < p.nodes; ++i) r[i] = checked(system.rhs[i] - r[i]);
        return r;
    };
    auto measure = [&](const Vector& r) {
        const auto length = norm(r);
        report.residual_norm = std::ldexp(length, exponent);
        report.relative_residual = scale ? length / scale : report.residual_norm;
        return report.relative_residual <= p.rtol && (!factor || length * factor <= options.field_atol);
    };
    auto progress = [&] {
        if (receive) history.push_back(report.relative_residual);
        if (callback) require(!callback(context, report.iterations, report.relative_residual),
                              "Schwarz callback aborted");
    };
    auto r = residual();
    bool accepted = measure(r);
    progress();
    if (!accepted && p.maxiter && options.coarse_factor) {
        const auto start = Clock::now();
        sweep.coarse = options.coarse_kind == WF_SCHWARZ_TRILINEAR
                           ? trilinear(p, system, options, report)
                           : aggregation(p, system, options, report);
        report.coarse_seconds = seconds(start);
    }
    Product previous{};
    Vector direction, previous_r;
    while (!accepted && report.iterations < p.maxiter) {
        auto z = sweep.apply(p, system, options, x, r, report);
        const auto rz = product(r, z);
        if (!(rz.mantissa > 0)) {
            report.reason = WF_SCHWARZ_BREAKDOWN;
            break;
        }
        if (direction.empty()) {
            direction = std::move(z);
        } else {
            for (size_t i = 0; i < p.nodes; ++i) previous_r[i] = checked(r[i] - previous_r[i]);
            const auto beta = ratio(product(z, previous_r), previous);
            if (!std::isfinite(beta)) {
                report.reason = WF_SCHWARZ_BREAKDOWN;
                break;
            }
            for (size_t i = 0; i < p.nodes; ++i) direction[i] = checked(z[i] + beta * direction[i]);
        }
        auto q = system.matvec(direction);
        const auto curvature = product(direction, q);
        if (!(curvature.mantissa > 0)) {
            report.reason = WF_SCHWARZ_BREAKDOWN;
            break;
        }
        const auto alpha = ratio(rz, curvature);
        if (!std::isfinite(alpha)) {
            report.reason = WF_SCHWARZ_BREAKDOWN;
            break;
        }
        previous = rz;
        previous_r = r;
        for (size_t i = 0; i < p.nodes; ++i) {
            x[i] = checked(x[i] + alpha * direction[i]);
            r[i] = checked(r[i] - alpha * q[i]);
        }
        ++report.iterations;
        if (measure(r) || report.iterations == p.maxiter) {
            // Reject a false recursive convergence, restart within the same budget.
            r = residual();
            accepted = measure(r);
            direction.clear();
        }
        progress();
    }
    accepted = measure(residual());
    for (size_t i = 0; i < p.nodes; ++i) output[i] = system.fixed[i] ? system.fixed_values[i] : x[i];
    if (options.field_atol) {
        double nominal = 0;
        const auto upper = wf::detail::residual_upper(p, output, &nominal);
        report.field_error_bound = wf::detail::error_upper(factor, upper);
        report.field_residual_norm = std::ldexp(nominal, exponent);
        report.field_residual_upper = std::ldexp(upper, exponent);
        accepted = report.relative_residual <= p.rtol && report.field_error_bound <= options.field_atol;
        if (!accepted && report.relative_residual <= p.rtol) report.reason = WF_SCHWARZ_FIELD_ACCURACY;
    }
    if (accepted) report.reason = WF_SCHWARZ_CONVERGED;
    if (receive) {
        history.back() = report.relative_residual;
        require(!receive(context, history.size(), history.data()), "Schwarz history delivery failed");
    }
    return report;
}

int run(const Field* input, const Settings* options, double* output, size_t capacity,
        Report* report, wf_schwarz_callback_v1 callback, wf_schwarz_history_v1 receive,
        void* context, char error[256]) noexcept {
    return wf::detail::abi_call(error, "unknown Schwarz solve failure", [&] {
        require(input && options && output && report && capacity >= input->nodes, "invalid Schwarz buffers");
        *report = solve(*input, *options, output, callback, receive, context);
    });
}
}  // namespace

extern "C" int wf_schwarz_solve_v1(const Field* input, const Settings* options, double* output,
                                   size_t capacity, Report* report, wf_schwarz_callback_v1 callback,
                                   void* context, char error[256]) {
    return run(input, options, output, capacity, report, callback, nullptr, context, error);
}

extern "C" int wf_schwarz_solve_history_v1(const Field* input, const Settings* options, double* output,
                                           size_t capacity, Report* report, wf_schwarz_history_v1 receive,
                                           void* context, char error[256]) {
    if (!receive) {
        wf::detail::fail(error, "missing Schwarz history receiver");
        return 1;
    }
    return run(input, options, output, capacity, report, nullptr, receive, context, error);
}
