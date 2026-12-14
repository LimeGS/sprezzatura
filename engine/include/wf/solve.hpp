#pragma once

#include "wf/workflow.hpp"

namespace wf::flow {

// Empty default arrays omit a term. Fixed values use NaN for free nodes.
// Nodal arrays are ZYX. Pairs contain two flat indices per observation.
// Sparse stencils use [rows, slots] indices and coefficients. Broadcast
// weights and targets from scalars or use one entry per row. A group of
// -1 is absolute, all other rows share a fitted offset with their group.
struct Constraints {
    Array fixed, pairs, reference, reference_weight;
    Array nodes, coefficients, weights, targets, groups, initial;
    double pair_weight = 3.0;
    // Squared penalties for violations of lower_coefficients * x >= lower_targets.
    Array lower_nodes, lower_coefficients, lower_weights, lower_targets;
    // Optional CSR row pointers select flat, sorted, unique columns.
    Array indptr, lower_indptr;
};

// rhs_norm is the free norm at zero free values with anchors enforced.
// scale equals rhs_norm when positive and one otherwise. A disabled error
// bound is NaN. With field_atol enabled, convergence also requires that bound.
struct Verification {
    double residual, scale, max_anchor_error;
    bool converged;
    double field_error_bound = std::numeric_limits<double>::quiet_NaN();
    double rhs_norm = 0;
};

// The workflow borrows the arrays until return. Invalid requests and backend
// failures raise exceptions. Inspect Solution::converged after a normal return.
Solution solve(const Observations&, const Geometry&, const SolveOptions&, const Constraints& = {});
Solution solve_schwarz(const Observations&, const Geometry&, SolveOptions, const Constraints& = {});
Solution solve_relations(const Observations&, const Geometry&, SolveOptions, const Constraints& = {});
Solution solve_certified(const Observations&, const Geometry&, const SolveOptions&, const Constraints& = {});

// Evaluate the original grid, references, pairs and unexpanded consensus
// equations at the supplied field. This check does not invoke a solver.
// The rtol overload checks the quadratic problem. Use the options overload
// for the relations score or the additional field-error bound.
Verification verify_field(const Observations&, const Geometry&, const Array& field,
                          double rtol, const Constraints& = {});
Verification verify_field(const Observations&, const Geometry&, const Array& field,
                          const SolveOptions&, const Constraints& = {});

// Publish a new WFROWS1 input without replacing an existing file. The
// optional spill profile increases the existing native parser limits.
// Keep the mask and physical geometry alongside the prepared input.
void prepare_rows(const Path& output, const Observations&, const Geometry&,
                  const Constraints& = {}, bool spill = false);

}  // namespace wf::flow
