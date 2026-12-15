#pragma once
/// @file
/// @brief Block sweep geometry, crop preparation and the durable sweep cursor.
///
/// Part of the versioned C SDK. The comments below state the buffer,
/// ownership and status rules of each call.

#include "wf/attributes.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Contiguous host memory, ZYX order. Inputs are borrowed until return.
/// For status-returning calls, a nonzero status invalidates all outputs.
/// Error buffers have 256 bytes. The ABI query returns a version number.
WF_NODISCARD uint32_t wf_engine_abi_v1(void);

/// Geometry of one block sweep over a ZYX grid.
typedef struct {
    size_t shape[3];     ///< Grid shape in nodes, ZYX.
    size_t chunk;        ///< Block edge length in nodes.
    size_t visit_count;  ///< Number of entries in visit. Equals the number of chunks.
    const int64_t* visit;  ///< Per-chunk commit stamps. -1 means outside the plan.
    int64_t stamp;         ///< A negative stamp disables coarse updates.
    int zero_gauge;      ///< Nonzero pins node (0, 0, 0) to zero.
} wf_block_geometry_v1;

/// The input field is private to the caller and updated in place. The declared
/// and interpolated arrays are optional, each of length count if present.
/// Fixed entries of the output contain physical anchors or frozen halo values.
WF_NODISCARD int wf_prepare_crop_v1(const wf_block_geometry_v1* geometry, const size_t lo[3],
                                    const size_t hi[3], size_t count, const double* declared,
                                    const double* interpolated, double* field, double* fixed,
                                    char error[256]);

/// Override stale checkpoint values at prescribed nodes. When coarse updates
/// are enabled, emit up to count destination indices and 3*count ZYX entries.
/// Requests may contain repeated nodes and destinations stay in request order.
WF_NODISCARD int wf_exterior_v1(const wf_block_geometry_v1* geometry, size_t count, const int64_t* flat,
                                const double* declared, double* field, size_t* pending_count,
                                int64_t* destinations, int64_t* zyx, char error[256]);
/// Write the interpolated coarse values for the destinations that
/// wf_exterior_v1 emitted. field has count entries.
WF_NODISCARD int wf_apply_exterior_v1(size_t count, double* field, size_t pending_count,
                                      const int64_t* destinations, const double* interpolated,
                                      char error[256]);

/// Gather dense (indices == NULL) or compact fixed data into request order.
/// Compact indices are strictly ascending. Unknown fixed values are NaN.
WF_NODISCARD int wf_gather_fixed_v1(size_t n, const int64_t* indices, const double* values,
                                    size_t count, const int64_t* local, const int64_t* order,
                                    size_t capacity, double* output, char error[256]);

/// Durable cursor and statistics of the current sweep.
typedef struct {
    size_t sweep;           ///< Current sweep number.
    size_t next_block;      ///< Next block to solve in this sweep.
    size_t nonconverged;    ///< Blocks in this sweep that exhausted their budget.
    size_t damped;          ///< Blocks in this sweep that took a step below one.
    double largest_change;  ///< Largest block change in this sweep.
    double minimum_step;    ///< Smallest accepted step in this sweep, in [0, 1].
    int anchors_checked;    ///< Nonzero after a complete sweep at or after first_exact.
} wf_block_progress_v1;

/// Stage the next cursor without modifying the durable state. Only publication
/// makes the returned progress visible to a restart.
WF_NODISCARD int wf_record_block_v1(wf_block_progress_v1* progress, size_t sweep, size_t block,
                                    size_t blocks, size_t first_exact, int converged,
                                    int allow_exhausted, double change, double step, char error[256]);

#ifdef __cplusplus
}
#endif
