#pragma once

#include "wf/field.h"

#ifdef __cplusplus
extern "C" {
#endif

// CPU binary64, resident grid and discrete pairs only. The fixed buffer
// includes any implicit zero gauge. A zero coarse factor disables the coarse
// level. A zero field_atol disables the additional field error certificate.
enum { WF_SCHWARZ_TRILINEAR = 0, WF_SCHWARZ_AGGREGATION = 1 };
enum {
    WF_SCHWARZ_CONVERGED, WF_SCHWARZ_MAXITER, WF_SCHWARZ_BREAKDOWN, WF_SCHWARZ_FIELD_ACCURACY
};
typedef struct {
    size_t chunk, halo, coarse_factor, direct_coarse_limit, local_maxiter;
    double local_rtol, field_atol;
    int coarse_kind, preconditioner, restricted, reuse_local;
} wf_schwarz_options_v1;

typedef struct {
    size_t iterations, sweeps, tiles, local_solves, local_iterations, nonconverged;
    size_t coarse_size, coarse_nnz;
    double relative_residual, residual_norm, residual_scale;
    double field_residual_norm, field_residual_upper, field_error_bound;
    double local_rtol, local_seconds, coarse_seconds;
    int reason, coarse_iterative;
} wf_schwarz_report_v1;

// Synchronous on the calling thread, including the starting residual at
// iteration zero. With a callback the solver snapshots the problem before
// reporting progress. The original inputs must stay valid until return.
// Return nonzero to abort. The report always uses a freshly
// assembled final residual and supersedes the last recursive residual.
typedef int (*wf_schwarz_callback_v1)(void* context, size_t iteration, double relative_residual);

// Ownership and output capacity as for wf_field_solve_v1. Callback may be
// NULL. On failure return nonzero and discard the output and report.
// On success inspect reason. Only WF_SCHWARZ_CONVERGED means that the
// solver met the requested convergence tests.
int wf_schwarz_solve_v1(const wf_field_input_v1* input, const wf_schwarz_options_v1* options,
                        double* output, size_t capacity, wf_schwarz_report_v1* report,
                        wf_schwarz_callback_v1 callback, void* context, char error[256]);

// A single synchronous delivery after the solve avoids crossing language
// boundaries for each iteration. The history has iterations + 1 entries
// and ends with the freshly measured final residual. Its storage is valid
// only during delivery. A nonzero return from the receiver rejects delivery.
typedef int (*wf_schwarz_history_v1)(void* context, size_t count, const double* history);
int wf_schwarz_solve_history_v1(const wf_field_input_v1* input, const wf_schwarz_options_v1* options,
                                double* output, size_t capacity, wf_schwarz_report_v1* report,
                                wf_schwarz_history_v1 receive, void* context, char error[256]);

#ifdef __cplusplus
}
#endif
