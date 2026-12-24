#pragma once
/// @file
/// @brief Resident two-level Schwarz field solve on the CPU.
///
/// Part of the versioned C SDK. The comments below state the buffer,
/// ownership and status rules of each call.

#include "wf/field.h"

#ifdef __cplusplus
extern "C" {
#endif

/// CPU binary64, resident grid and discrete pairs only. The fixed buffer
/// includes any implicit zero gauge. A zero coarse factor disables the coarse
/// level. A zero field_atol disables the additional field error certificate.
/// Coarse space kind.
enum {
    WF_SCHWARZ_TRILINEAR = 0,   ///< Trilinear interpolation.
    WF_SCHWARZ_AGGREGATION = 1  ///< Piecewise-constant aggregation.
};
/// Value of wf_schwarz_report_v1::reason.
enum {
    WF_SCHWARZ_CONVERGED,      ///< All requested convergence tests passed.
    WF_SCHWARZ_MAXITER,        ///< The iteration budget ran out.
    WF_SCHWARZ_BREAKDOWN,      ///< The outer Krylov iteration broke down.
    WF_SCHWARZ_FIELD_ACCURACY  ///< The residual passed but the field-error certificate failed.
};
/// Options of wf_schwarz_solve_v1.
typedef struct {
    size_t chunk;                ///< Tile edge length in nodes.
    size_t halo;                 ///< Tile overlap in nodes.
    size_t coarse_factor;        ///< Coarsening ratio. Zero disables the coarse level.
    size_t direct_coarse_limit;  ///< Largest coarse system factored directly.
    size_t local_maxiter;        ///< Iteration budget of each local solve.
    double local_rtol;           ///< Relative tolerance of each local solve.
    double field_atol;           ///< Field-error certificate tolerance. Zero disables it.
    int coarse_kind;             ///< WF_SCHWARZ_TRILINEAR or WF_SCHWARZ_AGGREGATION.
    int preconditioner;          ///< CPU field policy except explicit spectral.
    int restricted;              ///< 1 writes only owned nodes of each tile (restricted Schwarz).
    int reuse_local;             ///< 1 keeps local tile setups between iterations.
} wf_schwarz_options_v1;

/// Select resident defaults before applying overrides. name is "native-v1" or
/// "python-v1"; method is "pcg", "relations" or "schwarz". Set only field's
/// rtol and maxiter, the policy and (for Schwarz) all local options. Names
/// are NUL-terminated. local is required only for Schwarz. Return zero on
/// success; invalid arguments return one without modifying the outputs.
WF_NODISCARD int wf_solver_profile_v1(const char* name, const char* method, wf_field_input_v1* field,
                                      int* policy, wf_schwarz_options_v1* local);

/// Report of wf_schwarz_solve_v1.
typedef struct {
    size_t iterations;            ///< Outer iterations.
    size_t sweeps;                ///< Tile sweeps.
    size_t tiles;                 ///< Tiles per sweep.
    size_t local_solves;          ///< Local solves performed.
    size_t local_iterations;      ///< Total local iterations.
    size_t nonconverged;          ///< Local solves that exhausted their budget.
    size_t coarse_size;           ///< Coarse unknowns.
    size_t coarse_nnz;            ///< Coarse operator nonzeros.
    double relative_residual;     ///< Final residual_norm / residual_scale.
    double residual_norm;         ///< Freshly assembled final residual norm.
    double residual_scale;        ///< Right-hand side norm of the relative test.
    double field_residual_norm;   ///< Nominal residual of the field certificate.
    double field_residual_upper;  ///< Residual upper bound of the field certificate.
    double field_error_bound;     ///< Field-error bound of the certificate.
    double local_rtol;            ///< Local tolerance used.
    double local_seconds;         ///< Time in local solves.
    double coarse_seconds;        ///< Time in the coarse level.
    int reason;                   ///< One of WF_SCHWARZ_CONVERGED ... WF_SCHWARZ_FIELD_ACCURACY.
    int coarse_iterative;         ///< 1 if the coarse system used an iterative cycle.
} wf_schwarz_report_v1;

/// Synchronous on the calling thread, including the starting residual at
/// iteration zero. With a callback the solver snapshots the problem before
/// reporting progress. The original inputs must stay valid until return.
/// Return nonzero to abort. The report always uses a freshly
/// assembled final residual and supersedes the last recursive residual.
typedef int (*wf_schwarz_callback_v1)(void* context, size_t iteration, double relative_residual);

/// Ownership and output capacity as for wf_field_solve_v1. Callback may be
/// NULL. On failure return nonzero and discard the output and report.
/// On success inspect reason. Only WF_SCHWARZ_CONVERGED means that the
/// solver met the requested convergence tests.
WF_NODISCARD int wf_schwarz_solve_v1(const wf_field_input_v1* input,
                                     const wf_schwarz_options_v1* options, double* output,
                                     size_t capacity, wf_schwarz_report_v1* report,
                                     wf_schwarz_callback_v1 callback, void* context,
                                     char error[256]);

/// A single synchronous delivery after the solve avoids crossing language
/// boundaries for each iteration. The history has iterations + 1 entries
/// and ends with the freshly measured final residual. Its storage is valid
/// only during delivery. A nonzero return from the receiver rejects delivery.
typedef int (*wf_schwarz_history_v1)(void* context, size_t count, const double* history);
/// wf_schwarz_solve_v1 with one history delivery instead of a per-iteration callback.
WF_NODISCARD int wf_schwarz_solve_history_v1(const wf_field_input_v1* input,
                                             const wf_schwarz_options_v1* options, double* output,
                                             size_t capacity, wf_schwarz_report_v1* report,
                                             wf_schwarz_history_v1 receive, void* context,
                                             char error[256]);

#ifdef __cplusplus
}
#endif
