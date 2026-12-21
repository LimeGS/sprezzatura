#pragma once
/// @file
/// @brief Robust (Huber) relation solves and their row weights.
///
/// Part of the versioned C SDK. The comments below state the buffer,
/// ownership and status rules of each call.

#include "wf/field.h"

#ifdef __cplusplus
extern "C" {
#endif

/// One outer iteration of a relation solve.
typedef struct {
    double weight_change;      ///< Change of the robust row weights in this iteration.
    double relative_residual;  ///< Relative residual of the original objective.
    size_t active;             ///< Active lower-bound rows.
    int measured;  ///< relative_residual is defined only when the true gradient was evaluated
} wf_relation_iteration_v1;

/// inner reports the last frozen system. Use the outer converged flag for
/// the original objective. iterations counts outer updates.
typedef struct {
    wf_field_report_v1 inner;                   ///< Report of the last inner solve.
    wf_field_preconditioner_v1 preconditioner;  ///< Preconditioner of the last inner solve.
    size_t iterations;                          ///< Outer updates performed.
    double norm;                                ///< Residual norm of the original objective.
    double scale;                               ///< Scale of norm for the relative test.
    double field_norm;  ///< Nominal residual of the certificate. Set when field_atol > 0.
    double upper;       ///< Residual upper bound of the certificate. Set when field_atol > 0.
    double bound;       ///< Field-error bound of the certificate. Set when field_atol > 0.
    int converged;      ///< Nonzero if the original objective converged.
    int zero_gauge;     ///< zero_gauge describes the last inner solve
} wf_relation_report_v1;

/// Evaluate Huber row weights at a supplied field without an iterative solve.
/// Read only nodes, device (-1), and the observation CSR from field. Supply
/// nodes finite values in x and a positive delta. Pass NULL and 0 for the
/// profiled Huber centers, or supply rows nonnegative center weights to use
/// weighted means. Absolute observations (group -1) are never centered.
/// effective and factors each hold rows doubles. The shared capacity is the
/// smaller buffer length. Keep both outputs disjoint from each other and the
/// inputs. Zero on success. On failure discard both outputs.
WF_NODISCARD int wf_robust_weights_v1(const wf_field_input_v1* field, const double* x, size_t nodes,
                                      double delta, const double* center_weights, size_t center_count,
                                      double* effective, double* factors, size_t capacity,
                                      char error[256]);

/// CPU FP64 profiled Huber loss and squared lower-bound hinges. field supplies
/// the original quadratic rows, prescribed anchors (NaN for free) and the PCG
/// budget. Do not add an implicit anchor. The solver selects the gauge of
/// each frozen quadratic separately from the gauge of the full objective.
/// For optional lower, supply nodes and CSR fields with every group set to -1.
/// delta=0 selects quadratic observations. policy is a WF_FIELD_* value.
/// field_atol=0 disables the optional uniform field-error certificate.
/// Supply disjoint writable arrays for field->nodes output values, field->rows
/// final robust factors and outer_iterations history entries. On failure discard
/// all outputs. On success use report->iterations entries of history.
WF_NODISCARD int wf_relations_solve_v1(const wf_field_input_v1* field, const wf_field_input_v1* lower,
                                       double delta, double field_atol, size_t outer_iterations,
                                       int policy, double* output, size_t capacity, double* factors,
                                       size_t factor_count, wf_relation_iteration_v1* history,
                                        size_t history_count, wf_relation_report_v1* report,
                                        char error[256]);

/// As wf_relations_solve_v1, with one inner iteration count per outer update.
/// Supply a disjoint inner_counts array sharing history_count capacity with
/// history, or NULL to omit counts. Read only report->iterations entries.
WF_NODISCARD int wf_relations_solve_history_v1(
    const wf_field_input_v1* field, const wf_field_input_v1* lower,
    double delta, double field_atol, size_t outer_iterations, int policy,
    double* output, size_t capacity, double* factors, size_t factor_count,
    wf_relation_iteration_v1* history, size_t* inner_counts, size_t history_count,
    wf_relation_report_v1* report, char error[256]);

#ifdef __cplusplus
}
#endif
