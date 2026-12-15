#pragma once
/// @file
/// @brief Streaming global residual of a stored field, chunk by chunk.
///
/// Part of the versioned C SDK. The comments below state the buffer,
/// ownership and status rules of each call.

#include "wf/field.h"

#ifdef __cplusplus
extern "C" {
#endif

/// Streaming CLI residual over a stored ZYX field. The reported ratio is
/// nominal FP64, independent of the optional outward interval certificate.
typedef struct {
    size_t free_nodes;      ///< Owned free nodes counted.
    size_t observed_nodes;  ///< Owned nodes with a nonzero observed flag.
    double norm;            ///< Residual norm over free nodes.
    double rhs_norm;        ///< Norm of the zero-free reference residual over free nodes.
} wf_global_norm_v1;

/// State of a global traversal. Set shape, chunk, rtol and the gauge fields.
typedef struct {
    size_t shape[3];        ///< Grid shape, ZYX.
    size_t chunk;           ///< Chunk edge length in nodes.
    double rtol;            ///< Relative residual tolerance.
    double gauge_offset;    ///< Offset stored at the zero gauge node when use_offset is set.
    int use_offset;         ///< Nonzero if node 0 is stored as float32(-offset) + offset.
    /// Zero-initialize all remaining fields. Only wf_global_add_v1 advances.
    size_t completed;
    wf_global_norm_v1 total;  ///< Totals over the completed chunks.
    double fixed_error;     ///< Largest difference between a fixed node and its declared value.
    double storage_error;   ///< Largest fixed-node error against the stored gauge value.
    /// total.norm / total.rhs_norm. For a zero reference norm, relative is 0
    /// for zero residual and -1 otherwise.
    double relative;
    /// Nonzero if every chunk is complete, storage_error is zero and
    /// total.norm <= rtol * total.rhs_norm. Read it after the complete traversal.
    int converged;
} wf_global_v1;

/// Fill a ZYX chunk key and its one-node halo bounds. Return 2 when done.
/// A ready crop returns 0. Failure returns 1. Errors use 256 bytes.
WF_NODISCARD int wf_global_next_v1(const wf_global_v1* state, size_t key[3], size_t lo[3],
                                   size_t hi[3], char error[256]);

/// Evaluate the current crop, counting each owned node once. initial is the
/// decoded field, fixed is NaN for free nodes. The two CSR restrictions must
/// refer to the stored and zero-free reference field respectively. All other
/// observations are shared. Observed has count uint8 flags in ZYX order.
/// Return 0 after updating state. On failure return 1, leave the cursor
/// unchanged and discard the region output.
WF_NODISCARD int wf_global_add_v1(wf_global_v1* state, const wf_field_input_v1* current,
                                  const wf_field_input_v1* reference, const uint8_t* observed,
                                  size_t count, wf_global_norm_v1* region, char error[256]);

#ifdef __cplusplus
}
#endif
