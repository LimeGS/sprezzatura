#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// One FP64 Jacobi-PCG solve. Caller owns all contiguous host buffers until
// return. Flatten ZYX in C order. All node arrays have nodes entries except
// target_xyz (3 * nodes interleaved triples). fixed uses NaN for free nodes.
// The caller declares the gauge, including any implicit zero anchor. No
// backend adds an anchor. Optional initial is zero when NULL. reference and
// reference_weight are either both NULL or both dense nodal arrays.
typedef struct {
    size_t shape_zyx[3], nodes;
    double spacing_xyz[3];
    const double *target_xyz, *weights, *fixed, *initial;
    const double *reference, *reference_weight;
    size_t pair_count;
    const size_t* pairs;  // 2 * pair_count
    double pair_weight;
    // CSR with sorted unique columns in each row. For nonzero rows, indptr
    // has rows+1 entries. indices and data have nnz entries. The remaining
    // arrays have rows entries. Group -1 denotes an absolute observation.
    size_t rows, nnz;
    const size_t *indptr, *indices;
    const double *data, *row_weights, *targets;
    const int64_t* groups;
    double rtol;
    size_t maxiter;
    int device;  // -1 for libwf_solver, explicit CUDA ordinal for libwf_cuda
} wf_field_input_v1;

typedef struct {
    size_t iterations;
    double residual_norm, residual_scale;
    int converged;  // zero means budget exhausted, one means true residual passed
} wf_field_report_v1;

// Zero on success, including budget exhaustion. On failure return nonzero
// and discard outputs. Output buffers must not overlap inputs or each other.
// capacity is measured in doubles. A non-NULL error buffer holds 256 bytes.
int wf_field_solve_v1(const wf_field_input_v1* input, double* output,
                      size_t capacity, wf_field_report_v1* report, char error[256]);

#ifdef __cplusplus
}
#endif
