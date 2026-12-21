#include "wf/consensus.hpp"

#include "arithmetic.hpp"

#include <algorithm>
#include <unordered_map>
#include <utility>

namespace wf {
using namespace arithmetic;
namespace {
void validate(std::span<const double> values, std::size_t expected) {
    require(values.size() == expected, "incorrect constraint buffer size");
    for (auto x : values) checked(x);
}

// Retain the FastTwoSum remainders until all repeated slots have been
// combined. Core rejects any coefficient that cannot be represented exactly.
double coalesced(std::span<const Term> terms) {
    if (terms.size() == 1) return terms.front().coefficient;
    Vector parts;
    for (const auto& term : terms) {
        auto x = term.coefficient;
        std::size_t keep = 0;
        for (auto y : parts) {
            if (std::abs(x) < std::abs(y)) std::swap(x, y);
            const auto sum = checked(x + y);
            const auto remainder = checked(y - (sum - x));
            if (remainder != 0) parts[keep++] = remainder;
            x = sum;
        }
        parts.resize(keep);
        if (x != 0) parts.push_back(x);
    }
    // Cancellation can leave several partials whose final sum is exact.
    // Fold from the largest down, preserving the FastTwoSum magnitude order.
    double total = 0;
    for (auto it = parts.rbegin(); it != parts.rend(); ++it) {
        double term = *it;
        if (std::abs(total) < std::abs(term)) std::swap(total, term);
        const auto sum = checked(total + term);
        require(term == sum - total, "inexact sum of duplicate constraint coefficients");
        total = sum;
    }
    return total;
}

void canonicalize(Row& row, std::size_t nodes) {
    require(checked(row.weight) >= 0, "negative constraint weight");
    checked(row.target);
    auto& terms = row.terms;
    for (auto term : terms) {
        require(term.index < nodes, "constraint node outside grid");
        checked(term.coefficient);
    }
    std::stable_sort(terms.begin(), terms.end(),
                     [](Term a, Term b) { return a.index < b.index; });
    std::size_t keep = 0;
    for (std::size_t i = 0; i < terms.size();) {
        auto end = i + 1;
        while (end < terms.size() && terms[end].index == terms[i].index) ++end;
        const auto value = coalesced(std::span(terms).subspan(i, end - i));
        if (value != 0) terms[keep++] = {terms[i].index, value};
        i = end;
    }
    terms.resize(keep);
}
}  // namespace

ConsensusOperator::ConsensusOperator(std::size_t nodes, std::span<const Row> rows,
                                     std::span<const std::int64_t> groups)
    : nodes_(nodes) {
    require(nodes <= Vector().max_size(), "oversized constraint domain");
    require(groups.empty() || groups.size() == rows.size(), "incorrect constraint group count");
    rows_.reserve(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
        auto& row = rows_.emplace_back(rows[i]);
        canonicalize(row, nodes);
        if (groups.empty() || groups[i] == -1) continue;
        require(groups[i] >= 0, "invalid constraint group");
        auto& group = groups_[groups[i]];
        group.members.push_back(i);
        group.mass = checked(group.mass + row.weight);
    }
}

Vector ConsensusOperator::apply(std::span<const double> field) const {
    validate(field, nodes());
    Vector out(rows());
    for (std::size_t i = 0; i < rows(); ++i)
        for (auto [node, a] : rows_[i].terms)
            out[i] = checked(out[i] + multiply(a, field[node]));
    return out;
}

Vector ConsensusOperator::adjoint(std::span<const double> values) const {
    validate(values, rows());
    Vector out(nodes()), correction(nodes());
    for (std::size_t i = 0; i < rows(); ++i)
        for (auto [node, a] : rows_[i].terms)
            accumulate(out[node], correction[node], multiply(a, values[i]));
    for (std::size_t i = 0; i < nodes(); ++i) out[i] = checked(out[i] + correction[i]);
    return out;
}

Vector ConsensusOperator::center(Vector values, bool weighted,
                                 std::span<const double> center_weights) const {
    // Keep Core's order: weight first, then subtract the weighted mean
    // contribution. Unweighted residuals instead subtract the mean directly.
    if (weighted)
        for (std::size_t i = 0; i < rows(); ++i)
            values[i] = multiply(rows_[i].weight, values[i]);
    for (const auto& [id, group] : groups_) {
        double mass = group.mass;
        if (!center_weights.empty()) {
            mass = 0;
            for (auto i : group.members) mass = checked(mass + center_weights[i]);
        }
        if (mass == 0) continue;
        double total = 0;
        for (auto i : group.members) {
            const auto w = center_weights.empty() ? rows_[i].weight : center_weights[i];
            const auto v = weighted ? values[i] : multiply(w, values[i]);
            total = checked(total + v);
        }
        const auto mean = divide(total, mass);
        for (auto i : group.members) {
            const auto delta = weighted ? multiply(rows_[i].weight, mean) : mean;
            values[i] = checked(values[i] - delta);
        }
    }
    return values;
}

Vector ConsensusOperator::center_weight(std::span<const double> values) const {
    validate(values, rows());
    return center(Vector(values.begin(), values.end()), true);
}

Vector ConsensusOperator::matvec(std::span<const double> field) const {
    return adjoint(center(apply(field), true));
}

Vector ConsensusOperator::rhs() const {
    Vector targets;
    targets.reserve(rows());
    for (const auto& row : rows_) targets.push_back(row.target);
    return adjoint(center(std::move(targets), true));
}

Vector ConsensusOperator::diagonal() const {
    Vector out(nodes());
    for (const auto& row : rows_) {
        if (row.weight == 0) continue;
        for (auto [node, a] : row.terms)
            out[node] = checked(out[node] + multiply(row.weight, multiply(a, a)));
    }
    // Each eliminated center contributes one negative rank-one correction.
    // Shared interpolation nodes must be accumulated before squaring.
    Vector correction(nodes());
    for (const auto& [id, group] : groups_) {
        if (group.mass == 0) continue;
        std::unordered_map<std::size_t, double> sums;
        for (auto i : group.members) {
            const auto& row = rows_[i];
            for (auto [node, a] : row.terms) {
                auto& sum = sums[node];
                sum = checked(sum + multiply(row.weight, a));
            }
        }
        for (auto [node, value] : sums)
            correction[node] = checked(correction[node] + multiply(value, divide(value, group.mass)));
    }
    for (std::size_t node = 0; node < nodes(); ++node) {
        const auto d = checked(out[node] - correction[node]);
        require(d >= -1e-8, "negative quadratic diagonal");
        out[node] = std::max(0.0, d);
    }
    return out;
}

Vector ConsensusOperator::differences(std::span<const double> field) const {
    auto r = apply(field);
    for (std::size_t i = 0; i < rows(); ++i) r[i] = checked(r[i] - rows_[i].target);
    return r;
}

Vector ConsensusOperator::residual(std::span<const double> field) const {
    return center(differences(field), false);
}

Vector ConsensusOperator::residual(std::span<const double> field,
                                   std::span<const double> center_weights) const {
    validate(center_weights, rows());
    for (const auto w : center_weights) require(w >= 0, "negative center weight");
    return center(differences(field), false, center_weights);
}

double ConsensusOperator::energy(std::span<const double> field) const {
    const auto r = residual(field);
    double value = 0;
    for (std::size_t i = 0; i < rows(); ++i)
        value = checked(value + multiply(multiply(rows_[i].weight, r[i]), r[i]));
    return value;
}

ConsensusOperator ConsensusOperator::restrict(std::span<const std::size_t> local_nodes,
                                              std::span<const double> previous) const {
    validate(previous, nodes());
    std::unordered_map<std::size_t, std::size_t> index;
    for (std::size_t j = 0; j < local_nodes.size(); ++j)
        require(local_nodes[j] < nodes() && index.emplace(local_nodes[j], j).second,
                "invalid or repeated local node");
    std::vector<std::int64_t> ids(rows(), -1);
    for (const auto& [id, group] : groups_)
        for (auto i : group.members) ids[i] = id;
    std::vector<Row> restricted;
    restricted.reserve(rows());
    for (const auto& row : rows_) {
        Row local{row.weight, row.target, {}};
        double exterior = 0;
        for (auto [node, a] : row.terms) {
            auto it = index.find(node);
            if (it == index.end()) exterior = checked(exterior + multiply(a, previous[node]));
            else local.terms.push_back({it->second, a});
        }
        local.target = checked(row.target - exterior);
        restricted.push_back(std::move(local));
    }
    return ConsensusOperator(local_nodes.size(), restricted, ids);
}
}  // namespace wf
