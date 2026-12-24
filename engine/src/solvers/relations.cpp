#include "error_text.hpp"
#include "wf/relations.h"

#include "accuracy.hpp"
#include "arithmetic.hpp"
#include "wf/restrict.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <numeric>
#include <vector>

namespace {
using namespace wf::arithmetic;
using Field = wf_field_input_v1;
using Index = std::size_t;
using Label = std::int64_t;
using Vector = std::vector<double>;
using Members = std::vector<Index>;
constexpr double inf = std::numeric_limits<double>::infinity();

struct Range {
    double lo{}, hi{};
};

Range outward(double lo, double hi) {
    lo = std::nextafter(lo, -inf);
    hi = std::nextafter(hi, inf);
    if (!std::isfinite(lo) || !std::isfinite(hi))
        throw std::overflow_error("unbounded relation interval");
    return {lo, hi};
}

Range operator+(Range a, Range b) { return outward(a.lo + b.lo, a.hi + b.hi); }
Range operator-(Range a, Range b) { return outward(a.lo - b.hi, a.hi - b.lo); }

Range operator*(Range a, double w) {
    if (w < 0) std::swap(a.lo, a.hi);
    return outward(a.lo * w, a.hi * w);
}

// Keep the CSR structure unchanged across IRLS steps. Inactive lower bounds
// have zero mass; robust factors always multiply the original weights.
struct Rows {
    Index count;
    Members offsets{0}, columns;
    std::vector<Label> groups;
    Vector data, targets, weights, effective;
    std::map<Label, Members> members;

    Rows(const Field& p, const Field* lower) : count(p.rows) {
        append(p, false);
        if (lower) {
            require(lower->nodes == p.nodes, "separation grid mismatch");
            append(*lower, true);
        }
        effective = weights;
    }

    void append(const Field& p, bool lower) {
        require(p.rows < offsets.max_size() - offsets.size() && p.nnz <= data.max_size() - data.size(),
                "oversized relation matrix");
        if (!p.rows) {
            require(!p.nnz, "relation terms without rows");
            return;
        }
        require(p.indptr && p.row_weights && p.targets && p.groups && (!p.nnz || (p.indices && p.data))
                && !p.indptr[0] && p.indptr[p.rows] == p.nnz, "invalid relation CSR buffers");
        for (Index i = 0; i < p.rows; ++i) {
            const auto begin = p.indptr[i], end = p.indptr[i + 1];
            require(begin <= end && end <= p.nnz, "invalid relation offsets");
            for (Index j = begin; j < end; ++j) {
                require(p.indices[j] < p.nodes && (j == begin || p.indices[j - 1] < p.indices[j]),
                        "invalid relation column");
                columns.push_back(p.indices[j]);
                data.push_back(checked(p.data[j]));
            }
            offsets.push_back(data.size());
            targets.push_back(checked(p.targets[i]));
            require(checked(p.row_weights[i]) >= 0, "negative relation weight");
            weights.push_back(p.row_weights[i]);
            const auto group = p.groups[i];
            require(group >= -1 && (!lower || group == -1), "invalid relation group");
            if (group >= 0) members[group].push_back(i);
            groups.push_back(group);
        }
    }

    void bind(Field& p) const {
        p.rows = weights.size();
        p.nnz = data.size();
        p.indptr = offsets.data();
        p.indices = columns.data();
        p.data = data.data();
        p.row_weights = effective.data();
        p.targets = targets.data();
        p.groups = groups.data();
    }

    bool anchored() const {
        std::vector<Label> ptr(offsets.begin(), offsets.end());
        int result = 0;
        char error[256]{};
        if (wf_constraint_gauge_v1(weights.size(), 0, data.size(), ptr.data(), data.data(),
                                   effective.data(), groups.data(), &result, error))
            throw std::invalid_argument(error);
        return result != 0;
    }

    double apply(Index i, const double* x) const {
        double result = 0;
        for (Index j = offsets[i]; j < offsets[i + 1]; ++j)
            result = checked(result + multiply(data[j], x[columns[j]]));
        return result;
    }

    // The active set is based on the signed inequality, including rows of
    // zero weight. Keep it distinct from the effective mass used by PCG.
    Index activate(const double* x, std::vector<bool>& active, bool& changed) {
        changed = false;
        Index n = 0;
        for (Index i = count; i < weights.size(); ++i) {
            const bool below = apply(i, x) < targets[i];
            changed |= active[i - count] != below;
            active[i - count] = below;
            n += below;
            effective[i] = below ? weights[i] : 0;
        }
        return n;
    }

    // A weighted median brackets a Huber center within one delta. Find
    // the zero of the monotone clipped score in dimensionless coordinates.
    // Clipping the offsets first avoids a search scale set by an outlier.
    double huber(Vector& d, Members order, double delta) const {
        std::stable_sort(order.begin(), order.end(), [&](Index i, Index j) { return d[i] < d[j]; });
        double peak = 0;
        for (auto i : order) peak = std::max(peak, weights[i]);
        if (!peak) return 0;
        double total = 0, cumulative = 0;
        for (auto i : order) total += weights[i] / peak;
        double median = 0;
        for (auto i : order) {
            cumulative += weights[i] / peak;
            if (cumulative >= total * 0.5) {
                median = d[i];
                break;
            }
        }
        Vector clipped;
        clipped.reserve(order.size());
        for (auto i : order) {
            d[i] = checked(d[i] - median);
            clipped.push_back(std::clamp(d[i] / delta, -2.0, 2.0));
        }
        const auto score = [&](double u) {
            double sum = 0;
            for (Index j = 0; j < order.size(); ++j)
                sum += (weights[order[j]] / peak) * std::clamp(clipped[j] - u, -1.0, 1.0);
            return sum;
        };
        double center = 0;
        if (score(0) != 0) {
            if (score(-1) <= 0) center = -1;
            else if (score(1) >= 0) center = 1;
            else {
                double lo = -1, hi = 1;
                for (int step = 0; step < 64; ++step) {
                    center = std::midpoint(lo, hi);
                    if (center == lo || center == hi) break;
                    auto balance = score(center);
                    if (balance == 0) break;
                    if (balance > 0) lo = center;
                    else hi = center;
                }
            }
        }
        const auto shift = multiply(center, delta);
        for (auto i : order) d[i] = checked(d[i] - shift);
        return checked(median + shift);
    }

    Vector deviations(const double* x, double delta, Vector* centers = nullptr,
                      const double* center_weights = nullptr) const {
        Vector d(weights.size());
        for (Index i = 0; i < d.size(); ++i) d[i] = checked(apply(i, x) - targets[i]);
        for (const auto& [group, rows] : members) {
            if (delta) {
                const double center = huber(d, rows, delta);
                if (centers)
                    for (auto i : rows) (*centers)[i] = center;
            } else {
                double sum = 0, mass = 0;
                for (auto i : rows) {
                    const double w = center_weights ? center_weights[i] : weights[i];
                    sum = checked(sum + multiply(w, d[i]));
                    mass = checked(mass + w);
                }
                if (mass) {
                    double mean = divide(sum, mass);
                    for (auto i : rows) d[i] = checked(d[i] - mean);
                }
            }
        }
        return d;
    }

    // Enclose the negative gradient for terms outside the persistent
    // quadratic. Each trial center can be inexact. Moving it to a true
    // root changes all scores in the same direction and by at most the
    // absolute imbalance of the trial scores in total.
    double upper(const Field& core, const double* x, const Vector& centers, double delta) const {
        try {
            Vector lo(core.nodes), hi(core.nodes);
            const auto& w = weights;
            std::vector<Range> score(w.size());
            std::map<Label, Range> balance;
            const Index start = delta ? 0 : count;
            for (Index i = start; i < w.size(); ++i) {
                if (!w[i]) continue;
                Range r{-targets[i], -targets[i]};
                for (Index j = offsets[i]; j < offsets[i + 1]; ++j) {
                    const auto value = x[columns[j]];
                    r = r + Range{value, value} * data[j];
                }
                if (i < count) {
                    r = r - Range{centers[i], centers[i]};
                    r = {std::clamp(r.lo, -delta, delta), std::clamp(r.hi, -delta, delta)};
                } else {
                    r = {std::min(0.0, r.lo), std::min(0.0, r.hi)};
                }
                score[i] = r * w[i];
                if (groups[i] >= 0) {
                    auto& total = balance[groups[i]];
                    total = total + score[i];
                }
            }
            for (Index i = start; i < w.size(); ++i) {
                if (!w[i]) continue;
                if (groups[i] >= 0) {
                    const auto sum = balance.at(groups[i]);
                    score[i] = score[i] - Range{std::min(sum.lo, 0.0), std::max(sum.hi, 0.0)};
                }
                for (Index j = offsets[i]; j < offsets[i + 1]; ++j) {
                    const auto node = columns[j];
                    const auto value = Range{lo[node], hi[node]} - score[i] * data[j];
                    lo[node] = value.lo;
                    hi[node] = value.hi;
                }
            }
            return wf::detail::residual_upper(core, x, nullptr, lo.data(), hi.data());
        } catch (const std::overflow_error&) {
            return inf;
        }
    }

    double reweight(const Vector& d, double delta, double* factors) {
        double change = 0;
        if (delta) {
            for (Index i = 0; i < count; ++i) {
                const auto factor = divide(delta, std::max(std::abs(d[i]), delta));
                change = std::max(change, std::abs(factors[i] - factor));
                factors[i] = factor;
                effective[i] = multiply(weights[i], factor);
            }
        }
        return change;
    }

    void add_residual(Vector& out, const Vector& d, double delta) const {
        Vector extra(out.size());
        for (Index i = 0; i < weights.size(); ++i) {
            const auto value = i >= count ? std::min(d[i], 0.0)
                             : delta ? std::clamp(d[i], -delta, delta) : d[i];
            const auto score = multiply(weights[i], value);
            for (Index j = offsets[i]; j < offsets[i + 1]; ++j) {
                auto& entry = extra[columns[j]];
                entry = checked(entry - multiply(data[j], score));
            }
        }
        for (Index i = 0; i < out.size(); ++i) out[i] = checked(out[i] + extra[i]);
    }
};

// The inner solve has validated the field buffers before this is called.
// Measure edge misfits before divergence. Subtracting an assembled RHS
// from A*x can discard small gradients next to large Dirichlet values.
double stationary_norm(const Field& p, bool pin, const double* x, const Rows& rows,
                       const Vector& d, double delta) {
    Vector r(p.nodes);
    Index stride = p.nodes;
    for (std::size_t a = 0; a < 3; ++a) {
        const Index block = stride, k = 2 - a;
        stride /= p.shape_zyx[a];
        for (Index end = p.nodes; end; end -= block) {
            for (Index j = end; j > end - block + stride; --j) {
                const auto hi = j - 1, lo = hi - stride;
                const double mean = 0.5 * p.target_xyz[3 * lo + k] + 0.5 * p.target_xyz[3 * hi + k];
                const double weight = 0.5 * p.weights[lo] + 0.5 * p.weights[hi];
                const auto step = multiply(mean, p.spacing_xyz[k]);
                const auto flux = multiply(checked(step - checked(x[hi] - x[lo])), weight);
                r[lo] = checked(r[lo] - flux);
                r[hi] = checked(r[hi] + flux);
            }
        }
    }
    for (std::size_t pass = 0; pass < 2; ++pass)
        for (Index i = 0; i < p.pair_count; ++i) {
            auto a = p.pairs[2 * i + pass], b = p.pairs[2 * i + 1 - pass];
            r[a] = checked(r[a] - multiply(p.pair_weight, checked(x[a] - x[b])));
        }
    if (p.reference)
        for (Index i = 0; i < p.nodes; ++i)
            r[i] = checked(r[i] + multiply(p.reference_weight[i], checked(p.reference[i] - x[i])));
    rows.add_residual(r, d, delta);
    for (Index i = 0; i < p.nodes; ++i)
        if (std::isfinite(p.fixed[i]) || (pin && !i)) r[i] = 0;
    return norm(r);
}

void solve(const Field& p, const Field* lower, double delta, double atol, Index budget, int policy,
           double* output, double* factors, wf_relation_iteration_v1* history,
           Index* inner_counts, wf_relation_report_v1& report) {
    require(p.nodes && p.nodes <= Vector().max_size() && p.fixed && p.device == -1 &&
            bool(p.reference) == bool(p.reference_weight), "invalid CPU relation field");
    require(checked(delta) >= 0 && checked(atol) >= 0 && budget && budget <= std::vector<wf_relation_iteration_v1>().max_size(),
            "invalid relation policy");
    Rows rows(p, lower);
    const bool nonlinear = lower || delta;
    Vector baseline(p.nodes), guess(p.nodes);
    bool anchored = false;
    for (Index i = 0; i < p.nodes; ++i) {
        if (!std::isnan(p.fixed[i])) {
            baseline[i] = checked(p.fixed[i]);
            anchored = true;
        }
        if (p.reference_weight && p.reference_weight[i] > 0) anchored = true;
        if (p.initial) guess[i] = checked(p.initial[i]);
    }
    const bool pin = !anchored && !rows.anchored();
    Vector pinned;
    if (!anchored) {
        pinned.assign(p.fixed, p.fixed + p.nodes);
        pinned.front() = 0;
    }
    Field core = p;
    if (pin) core.fixed = pinned.data();
    if (delta) core.rows = core.nnz = 0;
    if (atol && !pin && !anchored && !core.rows)
        throw std::invalid_argument("absolute Huber or hinge rows alone give no uniform field-error bound");
    double factor = 0;
    Vector centers(atol && delta ? p.rows : 0);
    std::vector<bool> active(rows.weights.size() - rows.count);
    bool changed = false;
    rows.activate(guess.data(), active, changed);
    std::fill_n(factors, p.rows, 1.0);
    Field frozen = p;
    rows.bind(frozen);
    frozen.initial = guess.data();
    for (Index i = 0; i < budget; ++i) {
        report.zero_gauge = !anchored && (pin || !rows.anchored());
        frozen.fixed = report.zero_gauge ? pinned.data() : p.fixed;
        char error[256]{};
        if (!nonlinear && atol) {
            wf_field_accuracy_v1 accuracy{};
            if (wf_field_solve_certified_v1(&frozen, policy, atol, output, p.nodes, &report.inner,
                                             &report.preconditioner, &accuracy, error))
                throw std::runtime_error(error);
            report.field_norm = accuracy.nominal;
            report.upper = accuracy.residual_upper;
            report.bound = accuracy.error_upper;
        } else if (wf_field_solve_preconditioned_v1(&frozen, policy, output, p.nodes,
                                                     &report.inner, &report.preconditioner, error)) {
            throw std::runtime_error(error);
        }
        if (nonlinear && atol && !i) factor = wf::detail::field_factor(core);
        auto& item = history[i];
        item = {};
        report.iterations = i + 1;
        const auto& inner = report.inner;
        if (inner_counts) inner_counts[i] = inner.iterations;
        if (!nonlinear) {
            report.norm = inner.residual_norm;
            report.scale = inner.residual_scale;
            report.converged = inner.converged && (!atol || report.bound <= atol);
            item.measured = 1;
            item.relative_residual = report.norm / report.scale;
            break;
        }
        item.active = rows.activate(output, active, changed);
        auto d = rows.deviations(output, delta, atol ? &centers : nullptr);
        item.weight_change = rows.reweight(d, delta, factors);
        if (item.weight_change <= 1e-3 || changed || i + 1 == budget || !inner.converged) {
            report.norm = stationary_norm(p, pin, output, rows, d, delta);
            if (!report.scale) {
                const auto* x = baseline.data();
                report.scale = stationary_norm(p, pin, x, rows, rows.deviations(x, delta), delta);
                if (!report.scale) report.scale = 1;
            }
            item.measured = 1;
            item.relative_residual = report.norm / report.scale;
            report.converged = inner.converged && item.relative_residual <= p.rtol;
            if (atol) {
                report.field_norm = report.norm;
                report.upper = rows.upper(core, output, centers, delta);
                report.bound = wf::detail::error_upper(factor, report.upper);
                report.converged &= report.bound <= atol;
            }
            if (report.converged || !inner.converged) break;
            // The frozen RHS can have a very different scale from the
            // gradient of the original objective. Tighten its own tolerance.
            double desired = p.rtol * report.scale;
            if (factor) desired = std::min(desired, atol / factor);
            desired = 0.5 * desired / inner.residual_scale;
            frozen.rtol = std::max(std::numeric_limits<double>::min(), std::min(frozen.rtol, desired));
        }
        std::copy_n(output, p.nodes, guess.data());
    }
}
}  // namespace

extern "C" int wf_robust_weights_v1(const Field* field, const double* x, Index nodes,
                                     double delta, const double* center_weights, Index center_count,
                                     double* effective, double* factors, Index capacity, char* error) {
    return wf::detail::abi_call(error, "native robust weighting failed", [&] {
        require(field && field->device == -1 && x && nodes && nodes == field->nodes &&
                nodes <= Vector().max_size(), "invalid robust field");
        require(checked(delta) > 0, "expected a positive Huber threshold");
        require(center_count == (center_weights ? field->rows : 0), "invalid center weight count");
        require(capacity >= field->rows && (!field->rows || (effective && factors && effective != factors)),
                "invalid robust output buffers");
        Rows rows(*field, nullptr);
        for (Index i = 0; i < nodes; ++i) checked(x[i]);
        for (Index i = 0; i < center_count; ++i)
            require(checked(center_weights[i]) >= 0, "negative center weight");
        if (!field->rows) return;
        auto d = rows.deviations(x, center_weights ? 0 : delta, nullptr, center_weights);
        std::fill_n(factors, field->rows, 1.0);
        rows.reweight(d, delta, factors);
        std::copy(rows.effective.begin(), rows.effective.end(), effective);
    });
}

extern "C" int wf_relations_solve_v1(const Field* field, const Field* lower, double delta, double field_atol,
                                     Index outer_iterations, int policy, double* output, Index capacity,
                                     double* factors, Index factor_count, wf_relation_iteration_v1* history,
                                     Index history_count, wf_relation_report_v1* report, char* error) {
    return wf_relations_solve_history_v1(field, lower, delta, field_atol, outer_iterations, policy, output,
                                         capacity, factors, factor_count, history, nullptr, history_count, report, error);
}

extern "C" int wf_relations_solve_history_v1(
    const Field* field, const Field* lower, double delta, double field_atol, Index outer_iterations,
    int policy, double* output, Index capacity, double* factors, Index factor_count,
    wf_relation_iteration_v1* history, Index* inner_counts, Index history_count,
    wf_relation_report_v1* report, char* error) {
    return wf::detail::abi_call(error, "native relation solve failed", [&] {
        require(field && output && history && report && capacity >= field->nodes &&
                (!field->rows || factors) && factor_count >= field->rows &&
                history_count >= outer_iterations, "invalid relation output buffers");
        *report = {};
        solve(*field, lower, delta, field_atol, outer_iterations, policy, output, factors, history, inner_counts, *report);
    });
}
