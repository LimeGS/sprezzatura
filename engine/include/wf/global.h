#pragma once

#include "wf/field.h"

#ifdef __cplusplus
extern "C" {
#endif

// Streaming CLI residual over a stored ZYX field. The reported ratio is
// nominal FP64, independent of the optional outward interval certificate.
typedef struct {
    size_t free_nodes, observed_nodes;
    double norm, rhs_norm;
} wf_global_norm_v1;

typedef struct {
    size_t shape[3], chunk;
    double rtol, gauge_offset;
    int use_offset;
    // Zero-initialize all remaining fields. Only wf_global_add_v1 advances.
    size_t completed;
    wf_global_norm_v1 total;
    // For a zero reference norm, relative is 0 for zero residual and -1
    // otherwise. Read converged after the complete traversal.
    double fixed_error, storage_error, relative;
    int converged;
} wf_global_v1;

// Fill a ZYX chunk key and its one-node halo bounds. Return 2 when done.
// A ready crop returns 0. Failure returns 1. Errors use 256 bytes.
int wf_global_next_v1(const wf_global_v1* state, size_t key[3], size_t lo[3],
                      size_t hi[3], char error[256]);

// Evaluate the current crop, counting each owned node once. initial is the
// decoded field, fixed is NaN for free nodes. The two CSR restrictions must
// refer to the stored and zero-free reference field respectively. All other
// observations are shared. Observed has count uint8 flags in ZYX order.
// Return 0 after updating state. On failure return 1, leave the cursor
// unchanged and discard the region output.
int wf_global_add_v1(wf_global_v1* state, const wf_field_input_v1* current,
                     const wf_field_input_v1* reference, const uint8_t* observed,
                     size_t count, wf_global_norm_v1* region, char error[256]);

#ifdef __cplusplus
}
#endif
