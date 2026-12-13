#pragma once

#include "wf/field.hpp"

#include "gauge.hpp"
#include "grid_edges.hpp"

#include <algorithm>
#include <limits>
#include <map>

namespace wf::detail::fp32 {
using Values = std::vector<float>;
using arithmetic::require;

inline void check_environment() {
    static_assert(std::numeric_limits<float>::is_iec559);
    require_constraint_arithmetic();
    volatile float least = std::numeric_limits<float>::denorm_min();
    require(std::bit_cast<std::uint32_t>(least + least) == 2, "FP32 requires gradual underflow");
}

inline float checked(float x) {
    if (!std::isfinite(x)) throw std::overflow_error("nonfinite FP32 arithmetic");
    if (std::fpclassify(x) == FP_SUBNORMAL) throw std::underflow_error("subnormal FP32 arithmetic");
    return x;
}

inline float narrow(double value) {
    if (std::abs(value) > std::numeric_limits<float>::max())
        throw std::overflow_error("value exceeds FP32 range");
    if (value && std::abs(value) < std::numeric_limits<float>::min())
        throw std::underflow_error("FP32 conversion underflow");
    return checked(static_cast<float>(value));
}

inline Values convert(std::span<const double> source) {
    Values result;
    result.reserve(source.size());
    for (const double x : source) result.push_back(narrow(x));
    return result;
}

inline float product(float a, float b) {
    const auto result = checked(a * b);
    if (!result && a && b) throw std::underflow_error("FP32 product underflow");
    return result;
}

// Each product of two normal binary32 values fits exactly in binary64.
// Use the same fixed order for both the norm and Krylov dot products.
inline double dot(const Values& a, const Values& b) {
    double total = 0;
    for (std::size_t i = 0; i < a.size(); ++i) total += static_cast<double>(a[i]) * b[i];
    return total;
}

// FieldSystem has already validated the caller-owned CSR and pair buffers.
// Bind these immutable indices only during this call. Keep the original
// system for the separate binary64 true-residual check.
class Operator {
public:
    Operator(const wf_field_input_v1& p, const FieldSystem& system)
        : input_(p), fixed_(system.fixed), edges_(convert(system.grid.edge_weights())),
          reference_(convert(system.reference_weight)),
          lambda_(p.pair_count ? narrow(p.pair_weight) : 0),
          coefficients_(convert({p.data, p.nnz})), weights_(convert({p.row_weights, p.rows})),
          values_(p.rows) {
        for (std::size_t i = 0; i < p.rows; ++i) {
            if (p.groups[i] == -1) continue;
            auto& group = groups_[p.groups[i]];
            group.members.push_back(i);
            group.mass = checked(group.mass + weights_[i]);
        }
        if (std::none_of(fixed_.begin(), fixed_.end(), [](auto f) { return f != 0; }) &&
            std::none_of(reference_.begin(), reference_.end(), [](float w) { return w > 0; })) {
            // A row such as [1, -1 + 2^-30] loses its only absolute witness
            // after narrowing. Never let a rounded singular solve pass.
            const auto row = [&](std::size_t i) {
                return std::span(p.data, p.nnz).subspan(p.indptr[i], p.indptr[i + 1] - p.indptr[i]);
            };
            require(absolute_witness<float>(p.rows, p.row_weights, p.groups, row), "lost FP32 constraint gauge");
            Values response(p.nodes), adjoint(p.nodes);
            apply(Values(p.nodes, 1), response, adjoint);
            require(std::any_of(response.begin(), response.end(), [](float x) { return x != 0; }),
                    "lost FP32 normal-equation gauge");
        }
    }

    void apply(const Values& x, Values& out, Values& adjoint) {
        const auto& p = input_;
        std::fill(out.begin(), out.end(), 0);
        const ShapeZYX shape{p.shape_zyx[0], p.shape_zyx[1], p.shape_zyx[2]};
        detail::edges(shape, p.nodes, [&](auto edge, auto lo, auto hi, auto) {
            const auto flux = product(checked(x[hi] - x[lo]), edges_[edge]);
            out[lo] = checked(out[lo] - flux);
            out[hi] = checked(out[hi] + flux);
        });

        // Keep the same ordered pair scatter as GridOperator. Recompute
        // pair fluxes to avoid allocating a vector for each pair.
        if (lambda_) {
            for (unsigned endpoint : {0u, 1u}) {
                for (std::size_t i = 0; i < p.pair_count; ++i) {
                    const auto a = p.pairs[2 * i + endpoint], b = p.pairs[2 * i + 1 - endpoint];
                    out[a] = checked(out[a] + product(lambda_, checked(x[a] - x[b])));
                }
            }
        }
        if (p.rows) {
            std::fill(adjoint.begin(), adjoint.end(), 0);
            add_constraints(x, adjoint);
        }
        for (std::size_t i = 0; i < p.nodes; ++i) {
            if (p.rows) out[i] = checked(out[i] + adjoint[i]);
            if (!reference_.empty()) out[i] = checked(out[i] + product(reference_[i], x[i]));
            if (fixed_[i]) out[i] = 0;
        }
    }

private:
    struct Group {
        float mass = 0;
        std::vector<std::size_t> members;
    };

    void add_constraints(const Values& x, Values& out) {
        const auto& p = input_;
        for (std::size_t i = 0; i < p.rows; ++i) {
            float value = 0;
            for (auto j = p.indptr[i]; j < p.indptr[i + 1]; ++j)
                value = checked(value + product(coefficients_[j], x[p.indices[j]]));
            values_[i] = product(value, weights_[i]);
        }
        for (const auto& [id, group] : groups_) {
            if (!group.mass) continue;
            float total = 0;
            for (auto i : group.members) total = checked(total + values_[i]);
            const auto mean = checked(total / group.mass);
            require(mean || !total, "FP32 group mean underflow");
            for (auto i : group.members)
                values_[i] = checked(values_[i] - product(weights_[i], mean));
        }
        for (std::size_t i = 0; i < p.rows; ++i) {
            for (auto j = p.indptr[i]; j < p.indptr[i + 1]; ++j) {
                auto& result = out[p.indices[j]];
                result = checked(result + product(coefficients_[j], values_[i]));
            }
        }
    }

    const wf_field_input_v1& input_;
    const std::vector<std::uint8_t>& fixed_;
    Values edges_, reference_;
    float lambda_;
    Values coefficients_, weights_, values_;
    std::map<std::int64_t, Group> groups_;
};
}  // namespace wf::detail::fp32
