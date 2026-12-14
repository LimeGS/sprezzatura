#pragma once

#include "wf/field.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double weight_change, relative_residual;
    size_t active;
    int measured;  // relative_residual is defined only when the true gradient was evaluated
} wf_relation_iteration_v1;

// inner reports the last frozen system. Use the outer converged flag for
// the original objective. iterations counts outer updates.
typedef struct {
    wf_field_report_v1 inner;
    wf_field_preconditioner_v1 preconditioner;
    size_t iterations;
    double norm, scale;
    double field_norm, upper, bound;  // populated for field_atol > 0
    int converged, zero_gauge;  // zero_gauge describes the last inner solve
} wf_relation_report_v1;

// CPU FP64 profiled Huber loss and squared lower-bound hinges. field supplies
// the original quadratic rows, prescribed anchors (NaN for free) and the PCG
// budget. Do not add an implicit anchor. The solver selects the gauge of
// each frozen quadratic separately from the gauge of the full objective.
// For optional lower, supply nodes and CSR fields with every group set to -1.
// delta=0 selects quadratic observations. policy is a WF_FIELD_* value.
// field_atol=0 disables the optional uniform field-error certificate.
// Supply disjoint writable arrays for field->nodes output values, field->rows
// final robust factors and outer_iterations history entries. On failure discard
// all outputs. On success use report->iterations entries of history.
int wf_relations_solve_v1(const wf_field_input_v1* field, const wf_field_input_v1* lower,
                          double delta, double field_atol, size_t outer_iterations, int policy,
                          double* output, size_t capacity, double* factors, size_t factor_count,
                          wf_relation_iteration_v1* history, size_t history_count,
                          wf_relation_report_v1* report, char error[256]);

#ifdef __cplusplus
}
#endif
