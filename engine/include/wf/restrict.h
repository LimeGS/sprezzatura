#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Input arrays are contiguous and aligned. Caller-owned outputs must be
// disjoint. Each error buffer needs 256 bytes, including its terminator.
// Only empty arrays may be NULL. Nonzero return codes invalidate all outputs.

// Sort flat ZYX nodes stably by chunk. Inputs and order/local have count
// elements. Provide count key triples and count+1 starts. Only *chunks keys
// and *chunks+1 starts are written. Partial edge chunks use their true shape.
int wf_node_plan_v1(const int64_t shape[3], int64_t chunk, const int64_t* flat,
                    size_t count, int64_t* keys, int64_t* starts, int64_t* order,
                    int64_t* local, size_t* chunks, char error[256]);

// Input is an immutable, pre-coalesced Core archive. Original slots decide
// which rows touch a crop, including rows that cancel after coalescing.
// The optional sorted posting list contains one (node, row) per original
// nonzero slot. Matrix dimensions are rows x width. Groups use -1 for
// independent rows. All coordinates and node numbers are in ZYX order.
typedef struct {
    int64_t shape[3];
    size_t rows, width;
    const int64_t* nodes;
    const double* original;
    const double* coefficients;
    const double* weights;
    const double* targets;
    const int64_t* groups;
    size_t postings;
    const int64_t* posted_nodes;
    const int64_t* posted_rows;
} wf_stencils_v1;

typedef struct wf_stencil_plan_v1 wf_stencil_plan_v1;

// Views remain valid until the plan is destroyed. CSR columns are sorted,
// row order matches the archive and full consensus groups are retained.
// Exterior slots are indexed in the selected rows x original width array.
typedef struct {
    size_t rows, nnz, exterior;
    const int64_t* source_rows;
    const int64_t* indptr;
    const int64_t* indices;
    const double* data;
    const double* weights;
    const double* targets;
    const int64_t* groups;
    const int64_t* outside_rows;
    const int64_t* outside_slots;
    const int64_t* outside_nodes;
    const double* outside_coefficients;
} wf_stencil_view_v1;

int wf_stencil_plan_create_v1(const wf_stencils_v1* source,
                              const int64_t low[3], const int64_t high[3],
                              wf_stencil_plan_v1** plan, wf_stencil_view_v1* view,
                              char error[256]);
void wf_stencil_plan_free_v1(wf_stencil_plan_v1* plan);

// Shift targets from a fresh exterior snapshot. Each exterior array has count
// entries. The targets and output have rows entries each.
int wf_stencil_targets_v1(size_t rows, size_t width, const double* targets,
                          size_t count, const int64_t* slots, const double* coefficients,
                          const double* values, double* output, char error[256]);

// A zero width denotes CSR with rows+1 indptr entries. Otherwise the matrix
// has rows x width coefficients including zero padding. The output is one for
// a reliable absolute witness, zero for proven shift invariance. A failure
// to distinguish these cases returns an error. Discard anchored on error.
int wf_constraint_gauge_v1(size_t rows, size_t width, size_t count,
                           const int64_t* indptr, const double* data, const double* weights,
                           const int64_t* groups, int* anchored, char error[256]);

// Same original coefficients and buffers. Check the FP32 summation envelope
// before restricting a full-domain constraint archive to Dirichlet blocks.
int wf_constraint_gauge_fp32_v1(size_t rows, size_t width, size_t count,
                                const int64_t* indptr, const double* data, const double* weights,
                                const int64_t* groups, int* anchored, char error[256]);

// Stack two local CSR inventories with independent consensus namespaces.
// The caller concatenates data, columns, weights and values verbatim. Output
// capacities are left.rows + right.rows (+1 for indptr) and the combined
// exterior count. Each input must already have dense local group labels.
typedef struct {
    size_t rows, nnz, exterior;
    const int64_t* indptr;
    const int64_t* groups;
    const int64_t* exterior_rows;
} wf_row_layout_v1;

int wf_stencil_stack_v1(const wf_row_layout_v1* left, const wf_row_layout_v1* right,
                        int64_t* indptr, int64_t* groups, int64_t* exterior_rows,
                        char error[256]);

#ifdef __cplusplus
}
#endif
