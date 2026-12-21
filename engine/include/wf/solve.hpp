#pragma once
/// @file
/// @brief Resident field solves and field verification.
///
/// Guide: docs/ref/native-solve.md

#include "wf/workflow.hpp"
#include <functional>
#include <optional>

namespace wf::flow {

/// Empty default arrays omit a term. Fixed values use NaN for free nodes.
/// Nodal arrays are ZYX. Pairs contain two flat indices per observation.
/// Sparse stencils use [rows, slots] indices and coefficients. Broadcast
/// weights and targets from scalars or use one entry per row. A group of
/// -1 is absolute, all other rows share a fitted offset with their group.
struct Constraints {
    Array fixed;  ///< Fixed values. NaN marks a free node.
    Array pairs;  ///< Node pairs, two flat indices per pair.
    Array reference;  ///< Reference field.
    Array reference_weight;  ///< Weights of the reference term.
    Array nodes;  ///< Stencil nodes [rows, slots].
    Array coefficients;  ///< Stencil coefficients [rows, slots].
    Array weights;  ///< Row weights, scalar or one per row.
    Array targets;  ///< Row targets, scalar or one per row.
    Array groups;  ///< Consensus group of each row. -1 is absolute.
    Array initial;  ///< Starting field.
    double pair_weight = 3.0;  ///< Weight of every pair.
    /// Squared penalties for violations of lower_coefficients * x >= lower_targets.
    Array lower_nodes;
    Array lower_coefficients;  ///< Lower-bound coefficients.
    Array lower_weights;  ///< Lower-bound weights.
    Array lower_targets;  ///< Lower-bound targets.
    /// Optional CSR row pointers select flat, sorted, unique columns.
    Array indptr;
    Array lower_indptr;  ///< CSR row pointers of the lower-bound rows.
};

/// rhs_norm is the free norm at zero free values with anchors enforced.
/// scale equals rhs_norm when positive and one otherwise. A disabled error
/// bound is NaN. With field_atol enabled, convergence also requires that bound.
struct Verification {
    double residual;  ///< Free residual norm.
    double scale;  ///< Scale of the relative test.
    double max_anchor_error;  ///< Largest difference between a fixed node and its value.
    bool converged;  ///< True if the tests passed.
    double field_error_bound = std::numeric_limits<double>::quiet_NaN();  ///< Field-error bound, NaN when disabled.
    double rhs_norm = 0;  ///< Free norm at zero free values with anchors enforced.
};

/// The workflow borrows the arrays until return. Invalid requests and backend
/// failures raise exceptions. Inspect Solution::converged after a normal return.
Solution solve(const Observations&, const Geometry&, const SolveOptions&, const Constraints& = {});
/// Two-level Schwarz solve with options.chunk, halo and coarse settings.
Solution solve_schwarz(const Observations&, const Geometry&, SolveOptions, const Constraints& = {});
/// Report the relative residual from iteration zero. A nonzero callback
/// return aborts the solve and returns nullopt. Callback exceptions propagate.
std::optional<Solution> solve_schwarz(const Observations&, const Geometry&, SolveOptions, const Constraints&,
                                      const std::function<int(std::size_t,double)>& progress);
/// Robust relations solve (Huber rows and lower bounds).
Solution solve_relations(const Observations&, const Geometry&, SolveOptions, const Constraints& = {});
/// Solve and require the field-error certificate of options.field_atol.
Solution solve_certified(const Observations&, const Geometry&, const SolveOptions&, const Constraints& = {});

/// Evaluate consensus-v1 rows at a ZYX field. Publish residual.npy and the
/// energy receipt in a new directory. Center weights affect only residuals.
std::string evaluate_consensus(const Path& config, const Path& output);

/// Evaluate the original grid, references, pairs and unexpanded consensus
/// equations at the supplied field. This check does not invoke a solver.
/// The rtol overload checks the quadratic problem. Use the options overload
/// for the relations score or the additional field-error bound.
Verification verify_field(const Observations&, const Geometry&, const Array& field,
                          double rtol, const Constraints& = {});
/// Check the field with the options: relations score and optional field-error bound.
Verification verify_field(const Observations&, const Geometry&, const Array& field,
                          const SolveOptions&, const Constraints& = {});

/// Publish a new WFROWS1 input without replacing an existing file. The
/// optional spill profile increases the existing native parser limits.
/// Keep the mask and physical geometry alongside the prepared input.
void prepare_rows(const Path& output, const Observations&, const Geometry&,
                  const Constraints& = {}, bool spill = false);

}  // namespace wf::flow
