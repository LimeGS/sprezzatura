#pragma once
/// @file
/// @brief Restrict constraint archives to blocks and check their gauge.
///
/// Part of the versioned C SDK. The comments below state the buffer,
/// ownership and status rules of each call.

#include "wf/attributes.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Input arrays are contiguous and aligned. Caller-owned outputs must be
/// disjoint. Each error buffer needs 256 bytes, including its terminator.
/// Only empty arrays may be NULL. Nonzero return codes invalidate all outputs.

/// Sort flat ZYX nodes stably by chunk. Inputs and order/local have count
/// elements. Provide count key triples and count+1 starts. Only *chunks keys
/// and *chunks+1 starts are written. Partial edge chunks use their true shape.
int wf_node_plan_v1(const int64_t shape[3], int64_t chunk, const int64_t* flat,
                    size_t count, int64_t* keys, int64_t* starts, int64_t* order,
                    int64_t* local, size_t* chunks, char error[256]);

/// Fold repeated nodes into the first nonzero slot per row. Each buffer has
/// rows * width entries. Reject nodes outside [0, count), nonfinite inputs
/// and sums that cannot be represented exactly in binary64.
WF_NODISCARD int wf_stencil_fold_v1(int64_t count, size_t rows, size_t width,
                                    const int64_t* nodes, const double* original,
                                    double* output, char error[256]);

/// Input is an immutable, pre-coalesced stencil archive. Original slots decide
/// which rows touch a crop, including rows that cancel after coalescing.
/// The optional sorted posting list contains one (node, row) per original
/// nonzero slot. Matrix dimensions are rows x width. Groups use -1 for
/// independent rows. All coordinates and node numbers are in ZYX order.
typedef struct {
    int64_t shape[3];             ///< Grid shape, ZYX.
    size_t rows;                  ///< Number of rows.
    size_t width;                 ///< Slots per row.
    const int64_t* nodes;         ///< Node of each slot, rows * width.
    const double* original;       ///< Slot coefficients before coalescing, rows * width.
    const double* coefficients;   ///< Coalesced slot coefficients, rows * width.
    const double* weights;        ///< Weight of each row.
    const double* targets;        ///< Target of each row.
    const int64_t* groups;        ///< Consensus group of each row. -1 is independent.
    size_t postings;              ///< Entries of the posting list, or 0.
    const int64_t* posted_nodes;  ///< Node of each posting, sorted.
    const int64_t* posted_rows;   ///< Row of each posting.
} wf_stencils_v1;

/// Opaque owner of the arrays of a wf_stencil_view_v1.
typedef struct wf_stencil_plan_v1 wf_stencil_plan_v1;

/// Views remain valid until the plan is destroyed. CSR columns are sorted,
/// row order matches the archive and full consensus groups are retained.
/// Exterior slots are indexed in the selected rows x original width array.
typedef struct {
    size_t rows;                         ///< Selected rows.
    size_t nnz;                          ///< Nonzeros of the local CSR.
    size_t exterior;                     ///< Exterior slots.
    const int64_t* source_rows;          ///< Archive row of each selected row.
    const int64_t* indptr;               ///< Row offsets, rows + 1 entries.
    const int64_t* indices;              ///< Local column of each nonzero.
    const double* data;                  ///< Coefficient of each nonzero.
    const double* weights;               ///< Weight of each row.
    const double* targets;               ///< Target of each row.
    const int64_t* groups;               ///< Consensus group of each row.
    const int64_t* outside_rows;         ///< Selected row of each exterior slot.
    const int64_t* outside_slots;        ///< Slot index of each exterior slot.
    const int64_t* outside_nodes;        ///< Global node of each exterior slot.
    const double* outside_coefficients;  ///< Coefficient of each exterior slot.
} wf_stencil_view_v1;

/// Select the rows of source that touch the box [low, high) and fill view.
WF_NODISCARD int wf_stencil_plan_create_v1(const wf_stencils_v1* source,
                                           const int64_t low[3], const int64_t high[3],
                                           wf_stencil_plan_v1** plan, wf_stencil_view_v1* view,
                                           char error[256]);
/// Free a plan and invalidate its view. NULL is ignored.
void wf_stencil_plan_free_v1(wf_stencil_plan_v1* plan);

/// Shift targets from a fresh exterior snapshot. Each exterior array has count
/// entries. The targets and output have rows entries each.
WF_NODISCARD int wf_stencil_targets_v1(size_t rows, size_t width, const double* targets,
                                       size_t count, const int64_t* slots,
                                       const double* coefficients, const double* values,
                                       double* output, char error[256]);

/// A zero width denotes CSR with rows+1 indptr entries. Otherwise the matrix
/// has rows x width coefficients including zero padding. The output is one for
/// a reliable absolute witness, zero for proven shift invariance. A failure
/// to distinguish these cases returns an error. Discard anchored on error.
WF_NODISCARD int wf_constraint_gauge_v1(size_t rows, size_t width, size_t count,
                                        const int64_t* indptr, const double* data,
                                        const double* weights, const int64_t* groups,
                                        int* anchored, char error[256]);

/// Same original coefficients and buffers. Check the FP32 summation envelope
/// before restricting a full-domain constraint archive to Dirichlet blocks.
WF_NODISCARD int wf_constraint_gauge_fp32_v1(size_t rows, size_t width, size_t count,
                                             const int64_t* indptr, const double* data,
                                             const double* weights, const int64_t* groups,
                                             int* anchored, char error[256]);

/// Stack two local CSR inventories with independent consensus namespaces.
/// The caller concatenates data, columns, weights and values verbatim. Output
/// capacities are left.rows + right.rows (+1 for indptr) and the combined
/// exterior count. Each input must already have dense local group labels.
typedef struct {
    size_t rows;                   ///< Number of rows.
    size_t nnz;                    ///< Number of nonzeros.
    size_t exterior;               ///< Number of exterior slots.
    const int64_t* indptr;         ///< Row offsets, rows + 1 entries.
    const int64_t* groups;         ///< Dense local group of each row.
    const int64_t* exterior_rows;  ///< Row of each exterior slot.
} wf_row_layout_v1;

/// Write the stacked indptr, groups and exterior rows of left then right.
WF_NODISCARD int wf_stencil_stack_v1(const wf_row_layout_v1* left, const wf_row_layout_v1* right,
                                     int64_t* indptr, int64_t* groups, int64_t* exterior_rows,
                                     char error[256]);

#ifdef __cplusplus
}
#endif
