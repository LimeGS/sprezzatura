#include "wf/field.hpp"

#include "arithmetic.hpp"

#include <algorithm>
#include <limits>
#include <map>

namespace wf {
using namespace arithmetic;
namespace {
GridOperator make_grid(const wf_field_input_v1& p) {
    require(p.nodes && p.nodes <= std::vector<XYZ>().max_size() &&
            p.target_xyz && p.weights && p.fixed, "invalid field buffers");
    require((p.reference == nullptr) == (p.reference_weight == nullptr),
            "reference and reference_weight must be supplied together");
    require(checked(p.rtol) > 0, "rtol must be positive");
    require(p.pair_count <= std::vector<NodePair>().max_size() && (!p.pair_count || p.pairs),
            "invalid field pair buffer");
    std::vector<NodePair> pairs(p.pair_count);
    for (std::size_t i = 0; i < p.pair_count; ++i)
        pairs[i] = {p.pairs[2 * i], p.pairs[2 * i + 1]};
    const ShapeZYX shape{p.shape_zyx[0], p.shape_zyx[1], p.shape_zyx[2]};
    return GridOperator(shape, {p.weights, p.nodes}, pairs, p.pair_weight);
}

std::optional<ConsensusOperator> make_constraints(const wf_field_input_v1& p) {
    require(p.rows <= std::vector<Row>().max_size() && p.nnz <= std::vector<Term>().max_size(),
            "oversized field constraints");
    if (!p.rows) {
        require(!p.nnz, "unexpected constraint entries without rows");
        return std::nullopt;
    }
    require(p.indptr && p.row_weights && p.targets && p.groups && (!p.nnz || (p.indices && p.data)),
            "missing field constraint buffers");
    require(!p.indptr[0] && p.indptr[p.rows] == p.nnz, "invalid field CSR endpoints");
    std::vector<Row> rows;
    rows.reserve(p.rows);
    for (std::size_t i = 0; i < p.rows; ++i) {
        const auto begin = p.indptr[i], end = p.indptr[i + 1];
        require(begin <= end && end <= p.nnz, "invalid field CSR offsets");
        // An empty row still changes a fitted group offset after restriction.
        auto& row = rows.emplace_back(Row{p.row_weights[i], p.targets[i], {}});
        row.terms.reserve(end - begin);
        for (auto j = begin; j < end; ++j) {
            require(j == begin || p.indices[j] > p.indices[j - 1],
                    "field CSR columns must be sorted and unique");
            row.terms.push_back({p.indices[j], p.data[j]});
        }
    }
    return ConsensusOperator(p.nodes, rows, {p.groups, p.rows});
}

// The caller must supply an explicit gauge. In its absence, require an
// absolute witness beyond the row-sum rounding error, as in Core. A nonzero
// floating-point response to ones alone can be a centering artifact.
bool absolute_witness(const wf_field_input_v1& p) {
    struct Bounds {
        double lower = -std::numeric_limits<double>::infinity();
        double upper = std::numeric_limits<double>::infinity();
        double lower_weight = 0, upper_weight = 0;
    };
    std::map<std::int64_t, Bounds> groups;
    const auto floor = std::sqrt(std::numeric_limits<double>::denorm_min());
    for (std::size_t i = 0; i < p.rows; ++i) {
        const double w = p.row_weights[i];
        if (!w) continue;
        double sum = 0, magnitude = 0;
        const auto begin = p.indptr[i], end = p.indptr[i + 1];
        for (auto j = begin; j < end; ++j) {
            sum = checked(sum + p.data[j]);
            magnitude = checked(magnitude + std::abs(p.data[j]));
        }
        const double error = (end - begin + 2) * std::numeric_limits<double>::epsilon() * magnitude;
        if (p.groups[i] < 0) {
            if (std::sqrt(w) * (std::abs(sum) - error) >= floor) return true;
        } else {
            auto& g = groups[p.groups[i]];
            if (sum - error >= g.lower) {
                g.lower = sum - error;
                g.lower_weight = w;
            }
            if (sum + error <= g.upper) {
                g.upper = sum + error;
                g.upper_weight = w;
            }
        }
    }
    // Two distinct responses within the same group anchor the uniform mode.
    for (const auto& [id, g] : groups) {
        const auto mass = std::min(g.lower_weight, g.upper_weight);
        if (std::sqrt(mass) * ((g.lower - g.upper) / std::sqrt(2.0)) >= floor) return true;
    }
    return false;
}

Vector gradient_rhs(const GridOperator& grid, const wf_field_input_v1& p) {
    std::vector<XYZ> target(p.nodes);
    for (std::size_t i = 0; i < p.nodes; ++i)
        std::copy_n(p.target_xyz + 3 * i, 3, target[i].begin());
    return grid.rhs(target, {p.spacing_xyz[0], p.spacing_xyz[1], p.spacing_xyz[2]});
}

void add(Vector& out, const Vector& term, double sign = 1) {
    require(term.size() == out.size(), "inconsistent field operator size");
    for (std::size_t i = 0; i < out.size(); ++i)
        out[i] = checked(out[i] + sign * term[i]);
}
}  // namespace

FieldSystem::FieldSystem(const wf_field_input_v1& p)
    : grid(make_grid(p)), constraints(make_constraints(p)), fixed(p.nodes), fixed_values(p.nodes),
      rhs(gradient_rhs(grid, p)), inverse(grid.diagonal()), initial(p.nodes) {
    if (constraints) add(rhs, constraints->rhs());
    if (p.reference_weight) reference_weight.resize(p.nodes);
    bool anchored = false, nonzero_fixed = false;
    for (std::size_t i = 0; i < p.nodes; ++i) {
        const auto x = p.initial ? checked(p.initial[i]) : 0.0;
        if (std::isnan(p.fixed[i])) {
            initial[i] = x;
        } else {
            fixed[i] = 1;
            fixed_values[i] = checked(p.fixed[i]);
            anchored = true;
            if (p.fixed[i] != 0) nonzero_fixed = true;
        }
        if (p.reference_weight) {
            const double w = checked(p.reference_weight[i]);
            require(w >= 0, "negative reference weight");
            if (w > 0) anchored = true;
            reference_weight[i] = w;
            rhs[i] = checked(rhs[i] + multiply(checked(p.reference[i]), w));
            inverse[i] = checked(inverse[i] + w);
        }
    }
    if (!anchored) {
        require(constraints && absolute_witness(p), "missing or unresolved absolute constraint gauge");
        const auto response = constraints->matvec(Vector(p.nodes, 1));
        require(std::any_of(response.begin(), response.end(), [](double x) { return x != 0; }),
                "absolute constraint gauge lost in normal equations");
    }

    // Subtract both fixed-column products before masking the fixed equations.
    // The reference diagonal has no off-diagonal entries to eliminate.
    if (nonzero_fixed) {
        add(rhs, grid.matvec(fixed_values), -1);
        if (constraints) add(rhs, constraints->matvec(fixed_values), -1);
    }
    if (constraints) add(inverse, constraints->diagonal());
    for (std::size_t i = 0; i < p.nodes; ++i) {
        if (fixed[i]) {
            rhs[i] = 0;
            inverse[i] = 1;
        } else {
            require(inverse[i] > 0, "nonpositive free field diagonal");
            inverse[i] = divide(1, inverse[i]);
        }
    }
}

Vector FieldSystem::matvec(std::span<const double> x) const {
    require(fixed.size() == x.size() && (reference_weight.empty() || reference_weight.size() == x.size()),
            "inconsistent field vector size");
    auto result = grid.matvec(x);
    if (constraints) add(result, constraints->matvec(x));
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (!reference_weight.empty())
            result[i] = checked(result[i] + multiply(reference_weight[i], x[i]));
        if (fixed[i]) result[i] = 0;
    }
    return result;
}
}  // namespace wf
