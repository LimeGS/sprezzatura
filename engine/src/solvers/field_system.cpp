#include "wf/field.hpp"

#include "arithmetic.hpp"
#include "gauge.hpp"
#include "field_replay.hpp"

#include <algorithm>

namespace wf {
using namespace arithmetic;
namespace {
GridOperator make_grid(const wf_field_input_v1& p) {
    require(p.nodes && p.nodes <= std::vector<XYZ>().max_size() &&
            p.target_xyz && p.weights, "invalid field buffers");
    require((p.reference == nullptr) == (p.reference_weight == nullptr),
            "reference and reference_weight must be supplied together");
    require(p.pair_count <= std::vector<NodePair>().max_size() && (!p.pair_count || p.pairs),
            "invalid field pair buffer");
    std::vector<NodePair> pairs(p.pair_count);
    for (std::size_t i = 0; i < p.pair_count; ++i)
        pairs[i] = {p.pairs[2 * i], p.pairs[2 * i + 1]};
    const ShapeZYX shape{p.shape_zyx[0], p.shape_zyx[1], p.shape_zyx[2]};
    return GridOperator(shape, {p.weights, p.nodes}, pairs, p.pair_weight);
}

GridOperator make_solver_grid(const wf_field_input_v1& p) {
    require(p.fixed, "invalid field buffers");
    require(checked(p.rtol) > 0, "rtol must be positive");
    return make_grid(p);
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

FieldSystem::FieldSystem(const wf_field_input_v1& p) : FieldSystem(p,nullptr) {}

FieldSystem::FieldSystem(const wf_field_input_v1& p, const detail::FieldReplay* extra)
    : grid(make_solver_grid(p)), constraints(make_constraints(p)), fixed(p.nodes), fixed_values(p.nodes),
      rhs(gradient_rhs(grid, p)), inverse(grid.diagonal()), initial(p.nodes) {
    require(!extra || !constraints,"conflicting field row sources");
    if (extra) add(rhs,extra->rhs(false));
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
        const auto row = [&](size_t i) {
            return std::span(p.data, p.nnz).subspan(p.indptr[i], p.indptr[i + 1] - p.indptr[i]);
        };
        Vector response;
        if (extra) {
            require(extra->anchor(), "missing or unresolved absolute constraint gauge");
            response = extra->matvec(Vector(p.nodes, 1));
        } else {
            if (!constraints.has_value() || !absolute_witness(p.rows, p.row_weights, p.groups, row)) {
                throw std::invalid_argument("missing or unresolved absolute constraint gauge");
            }
            response = constraints->matvec(Vector(p.nodes, 1));
        }
        require(std::any_of(response.begin(), response.end(), [](double x) { return x != 0; }),
                "absolute constraint gauge lost in normal equations");
    }

    // Subtract both fixed-column products before masking the fixed equations.
    // The reference diagonal has no off-diagonal entries to eliminate.
    if (nonzero_fixed) {
        add(rhs, grid.matvec(fixed_values), -1);
        if (extra) add(rhs,extra->matvec(fixed_values),-1);
        if (constraints) add(rhs, constraints->matvec(fixed_values), -1);
    }
    if (extra) add(inverse,extra->diagonal());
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

Vector field_residual(const wf_field_input_v1& p, std::span<const double> values) {
    return detail::replay_residual(p,values,nullptr,false);
}

Vector detail::replay_residual(const wf_field_input_v1& p,std::span<const double> values,
                               const FieldReplay* extra,bool fixed_only) {
    require(!p.reference && !p.pair_count && values.size() == p.nodes, "invalid crop residual input");
    const auto grid = make_grid(p);
    auto rhs = gradient_rhs(grid, p);
    auto product = grid.matvec(values);
    if (const auto rows = make_constraints(p)) {
        add(rhs, rows->rhs());
        add(product, rows->matvec(values));
    }
    if (extra) {
        add(rhs,extra->rhs(fixed_only));
        add(product,extra->matvec(values));
    }
    add(rhs, product, -1);
    return rhs;
}

Vector FieldSystem::matvec(std::span<const double> x) const {
    return matvec(x,nullptr);
}

Vector FieldSystem::matvec(std::span<const double> x, const detail::FieldReplay* extra) const {
    require(fixed.size() == x.size() && (reference_weight.empty() || reference_weight.size() == x.size()),
            "inconsistent field vector size");
    auto result = grid.matvec(x);
    if (extra) add(result,extra->matvec(x));
    if (constraints) add(result, constraints->matvec(x));
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (!reference_weight.empty())
            result[i] = checked(result[i] + multiply(reference_weight[i], x[i]));
        if (fixed[i]) result[i] = 0;
    }
    return result;
}
}  // namespace wf
