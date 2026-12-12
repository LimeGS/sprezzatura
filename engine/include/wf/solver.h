#pragma once
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

// All buffers belong to the caller and must be disjoint. Capacity counts
// doubles. Input is a length-delimited WFROWS1 byte sequence. Only error is
// meaningful on failure. No allocation or exception crosses this boundary.
typedef struct {
    size_t nodes, rows, iterations, amg_levels;
    double residual_norm, relative_residual, energy, rtol;
    int converged;
    char problem_sha256[65];
    char error[256];
} wf_report_v1;

// Width zero selects PCG. For Schwarz, factor zero disables the coarse pass.
// Returns zero after true residual verification (also on budget exhaustion).
int wf_solve_rows_v1(const char* data, size_t length, size_t budget,
                     size_t width, size_t workers, size_t factor, int amg,
                     double* field, size_t capacity, wf_report_v1* report);

#ifdef __cplusplus
}
#endif
