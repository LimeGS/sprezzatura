#pragma once
/// @file
/// @brief Weighted sparse consensus constraints evaluated on the CPU.
///
/// Part of the versioned C SDK. The comments below state the buffer,
/// ownership and status rules of each call.

#include "wf/attributes.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Opaque immutable set of weighted sparse constraint rows.
typedef struct wf_consensus wf_consensus;

/// Operation selector of wf_consensus_eval_v1, with input -> output sizes.
enum wf_consensus_operation_v1 {
    WF_CONSENSUS_APPLY = 0,          ///< nodes -> rows
    WF_CONSENSUS_ADJOINT = 1,        ///< rows -> nodes
    WF_CONSENSUS_CENTER_WEIGHT = 2,  ///< rows -> rows
    WF_CONSENSUS_MATVEC = 3,         ///< nodes -> nodes
    WF_CONSENSUS_RHS = 4,            ///< empty -> nodes
    WF_CONSENSUS_DIAGONAL = 5,       ///< empty -> nodes
    WF_CONSENSUS_RESIDUAL = 6,       ///< nodes -> rows
    WF_CONSENSUS_ENERGY = 7          ///< nodes -> scalar
};

/// Buffers are caller-owned and disjoint. Sizes count elements. Only empty
/// buffers may be NULL. Every error buffer needs 256 bytes, including the NUL.
/// Creation and restriction return NULL on failure and copy their inputs.
/// indptr has rows+1 entries, indices and data have nnz entries, and weights,
/// targets and groups have rows entries each. Use group -1 for absolute rows.
WF_NODISCARD wf_consensus* wf_consensus_create_v1(size_t nodes, size_t rows, size_t nnz,
                                                  const size_t* indptr, const size_t* indices,
                                                  const double* data, const double* weights,
                                                  const double* targets, const int64_t* groups,
                                                  char* error);

/// The independent result preserves the row count and uses count local nodes.
/// previous contains length values for the full input domain. Exterior-only
/// rows influence group means even when the restricted row has no columns.
WF_NODISCARD wf_consensus* wf_consensus_restrict_v1(const wf_consensus* handle, size_t count,
                                                    const size_t* local_nodes, size_t length,
                                                    const double* previous, char* error);

/// Returns zero on success. Only error is meaningful on failure.
WF_NODISCARD int wf_consensus_eval_v1(const wf_consensus* handle, int op, const double* input,
                                      size_t length, double* output, size_t capacity, char* error);

/// Compute an unweighted residual with caller-selected group means. Pass one
/// field value per node and one finite nonnegative center weight per row.
/// A zero-mass group keeps its raw differences. The energy weights do not
/// change. Output holds at least rows doubles. Return zero on success.
WF_NODISCARD int wf_consensus_residual_v1(const wf_consensus* handle, const double* field,
                                          size_t nodes, const double* center_weights, size_t rows,
                                          double* output, size_t capacity, char* error);

/// Immutable handles may be shared. Free once after all outstanding calls return.
void wf_consensus_free_v1(wf_consensus* handle);

#ifdef __cplusplus
}
#endif
