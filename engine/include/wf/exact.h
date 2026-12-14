#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Host-only small-grid verification. All arrays are contiguous, in C order.
// target_xyz stores three doubles per node. weights, saved and fixed have
// nodes doubles. NaN in fixed means a free equation. Other values are finite.
// Original stencil slots are rows by width. Use rows=0 without constraints.
// Nonnegative group IDs share a weighted mean. -1 denotes an absolute row.
typedef struct {
    size_t shape_zyx[3], nodes;
    double spacing_xyz[3], rtol;
    const double *target_xyz, *weights, *saved, *fixed;
    size_t rows, width;
    const size_t* indices;
    const double *coefficients, *row_weights, *targets;
    const int64_t* groups;
} wf_exact_input_v1;

typedef struct {
    // Infinity indicates overflow of a displayed norm. The relative residual
    // is NaN for an exactly zero reference. Neither affects the exact test.
    double residual_norm, reference_norm, relative_residual;
    int converged, zero_reference;
} wf_exact_report_v1;

// Compare the squared free residual with rtol^2 times the squared reference
// norm before rounding displayed values. A zero reference requires zero residual.
// Returns zero on success. Discard the report on any error. The caller
// supplies at most 4096 nodes and 8192 stencil slots, and an optional
// 256-byte message buffer. The call never retains the input arrays.
int wf_exact_verify_v1(const wf_exact_input_v1* input, wf_exact_report_v1* report, char error[256]);

#ifdef __cplusplus
}
#endif
