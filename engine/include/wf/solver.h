#pragma once
/// @file
/// @brief Solve a serialized WFROWS1 problem in one call.
///
/// Part of the versioned C SDK. The comments below state the buffer,
/// ownership and status rules of each call.
#include "wf/attributes.h"

#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

/// All buffers belong to the caller and must be disjoint. Capacity counts
/// doubles. Input is a length-delimited WFROWS1 byte sequence. Only error is
/// meaningful on failure. No allocation or exception crosses this boundary.
typedef struct {
    size_t nodes;              ///< Nodes of the problem.
    size_t rows;               ///< Constraint rows of the problem.
    size_t iterations;         ///< Iterations performed.
    size_t amg_levels;         ///< AMG hierarchy levels, zero without AMG.
    double residual_norm;      ///< Verified true residual norm.
    double relative_residual;  ///< residual_norm relative to the right-hand side.
    double energy;             ///< Objective energy of the returned field.
    double rtol;               ///< Relative tolerance the engine applied.
    int converged;             ///< Nonzero if the residual test passed.
    char problem_sha256[65];   ///< SHA-256 of the canonical problem, hexadecimal.
    char error[256];           ///< Failure text. Meaningful only on failure.
} wf_report_v1;

/// Width zero selects PCG. For Schwarz, factor zero disables the coarse pass.
/// Returns zero after true residual verification (also on budget exhaustion).
WF_NODISCARD int wf_solve_rows_v1(const char* data, size_t length, size_t budget,
                                  size_t width, size_t workers, size_t factor, int amg,
                                  double* field, size_t capacity, wf_report_v1* report);

#ifdef __cplusplus
}
#endif
