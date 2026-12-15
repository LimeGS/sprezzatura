#pragma once
/// @file
/// @brief Exact rational verification of a small field solve.
///
/// Part of the versioned C SDK. The comments below state the buffer,
/// ownership and status rules of each call.

#include "wf/attributes.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Host-only small-grid verification. All arrays are contiguous, in C order.
/// target_xyz stores three doubles per node. weights, saved and fixed have
/// nodes doubles. NaN in fixed means a free equation. Other values are finite.
/// Original stencil slots are rows by width. Use rows=0 without constraints.
/// Nonnegative group IDs share a weighted mean. -1 denotes an absolute row.
typedef struct {
    size_t shape_zyx[3];         ///< Grid shape, ZYX.
    size_t nodes;                ///< Number of nodes, product of shape_zyx.
    double spacing_xyz[3];       ///< Positive grid spacing, XYZ.
    double rtol;                 ///< Relative residual tolerance.
    const double* target_xyz;    ///< Target gradient, three doubles per node.
    const double* weights;       ///< Nodal weights.
    const double* saved;         ///< Saved field to verify.
    const double* fixed;         ///< Fixed values. NaN marks a free node.
    size_t rows;                 ///< Number of stencil rows.
    size_t width;                ///< Slots per row.
    const size_t* indices;       ///< Node of each slot, rows * width.
    const double* coefficients;  ///< Coefficient of each slot, rows * width.
    const double* row_weights;   ///< Weight of each row.
    const double* targets;       ///< Target of each row.
    const int64_t* groups;       ///< Consensus group of each row.
} wf_exact_input_v1;

/// Report of wf_exact_verify_v1.
typedef struct {
    /// Infinity indicates overflow of a displayed norm. The relative residual
    /// is NaN for an exactly zero reference. Neither affects the exact test.
    double residual_norm;      ///< Free residual norm of the saved field.
    double reference_norm;     ///< Free residual norm of the reference: zero free values, declared fixed values.
    double relative_residual;  ///< residual_norm / reference_norm.
    int converged;             ///< Nonzero if the exact test passed.
    int zero_reference;        ///< Nonzero if the reference is exactly zero.
} wf_exact_report_v1;

/// Compare the squared free residual with rtol^2 times the squared reference
/// norm before rounding displayed values. A zero reference requires zero residual.
/// Returns zero on success. Discard the report on any error. The caller
/// supplies at most 4096 nodes and 8192 stencil slots, and an optional
/// 256-byte message buffer. The call never retains the input arrays.
WF_NODISCARD int wf_exact_verify_v1(const wf_exact_input_v1* input, wf_exact_report_v1* report,
                                    char error[256]);

#ifdef __cplusplus
}
#endif
