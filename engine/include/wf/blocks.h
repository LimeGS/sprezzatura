#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Contiguous host memory, ZYX order. Inputs are borrowed until return.
// For status-returning calls, a nonzero status invalidates all outputs.
// Error buffers have 256 bytes. The ABI query returns a version number.
uint32_t wf_engine_abi_v1(void);

typedef struct {
    size_t shape[3], chunk, visit_count;
    const int64_t* visit;  // Per-chunk commit stamps. -1 means outside the plan.
    int64_t stamp;         // A negative stamp disables coarse updates.
    int zero_gauge;
} wf_block_geometry_v1;

// The input field is private to the caller and updated in place. The declared
// and interpolated arrays are optional, each of length count if present.
// Fixed entries of the output contain physical anchors or frozen halo values.
int wf_prepare_crop_v1(const wf_block_geometry_v1* geometry, const size_t lo[3],
                       const size_t hi[3], size_t count, const double* declared,
                       const double* interpolated, double* field, double* fixed,
                       char error[256]);

// Override stale checkpoint values at prescribed nodes. When coarse updates
// are enabled, emit up to count destination indices and 3*count ZYX entries.
// Requests may contain repeated nodes and destinations stay in request order.
int wf_exterior_v1(const wf_block_geometry_v1* geometry, size_t count, const int64_t* flat,
                   const double* declared, double* field, size_t* pending_count,
                   int64_t* destinations, int64_t* zyx, char error[256]);
int wf_apply_exterior_v1(size_t count, double* field, size_t pending_count,
                         const int64_t* destinations, const double* interpolated, char error[256]);

// Gather dense (indices == NULL) or compact fixed data into request order.
// Compact indices are strictly ascending. Unknown fixed values are NaN.
int wf_gather_fixed_v1(size_t n, const int64_t* indices, const double* values,
                       size_t count, const int64_t* local, const int64_t* order,
                       size_t capacity, double* output, char error[256]);

typedef struct {
    size_t sweep, next_block, nonconverged, damped;
    double largest_change, minimum_step;
    int anchors_checked;
} wf_block_progress_v1;

// Stage the next cursor without modifying the durable state. Only publication
// makes the returned progress visible to a restart.
int wf_record_block_v1(wf_block_progress_v1* progress, size_t sweep, size_t block,
                       size_t blocks, size_t first_exact, int converged, int allow_exhausted,
                       double change, double step, char error[256]);

#ifdef __cplusplus
}
#endif
