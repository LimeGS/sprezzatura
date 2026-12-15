#pragma once
/// @file
/// @brief Compact cell description of CSR rows for CUDA field solves.
///
/// Part of the versioned C SDK. The comments below state the buffer,
/// ownership and status rules of each call.

#include "wf/field.h"

#ifdef __cplusplus
extern "C" {
#endif

/// Marks an absent point in wf_field_cells_v1::first and wf_field_cells_v1::second.
#define WF_FIELD_CELL_NONE UINT32_MAX

/// Optional compact description of CSR rows in a field input. A point is one
/// 2x2x2 cell stencil. Its lower corner is the flat ZYX node base. Corner c
/// is the node base + (c >> 2 & 1) * Y * X + (c >> 1 & 1) * X + (c & 1) and
/// has coefficient weights[8 * point + c]. All eight corners lie on the grid.
/// Row i with first[i] != WF_FIELD_CELL_NONE equals point first[i] minus
/// point second[i]. A second index of WF_FIELD_CELL_NONE omits that point.
/// Such a row has group -1. Each point serves at most one row as first and
/// at most one row as second, and no point is unused. Rows with first[i]
/// equal to WF_FIELD_CELL_NONE stay in the CSR arrays only.
///
/// The CSR arrays in the input remain the definition of every row. The
/// solver compares each described row with its CSR row and rejects any
/// difference. Where both points share a node, the CSR entry is the exact
/// binary64 difference. The caller owns all buffers until return.
typedef struct {
    size_t points;            ///< Number of cell points.
    const uint32_t* base;     ///< Lower corner node of each point, points entries
    const double* weights;    ///< 8 * points
    size_t rows;              ///< equals the input row count
    const uint32_t* first;    ///< First point of each row, rows entries
    const uint32_t* second;   ///< Subtracted point of each row, rows entries
} wf_field_cells_v1;

/// Field solve with the rows described by cells.
/// Only libwf_cuda exports these functions. They follow the buffer, status
/// and report contract of wf_field_solve_v1 and wf_field_solve_fp32_v1. The
/// device evaluates search products of the described rows from the points.
/// The host evaluates each fresh binary64 residual from the CSR arrays.
WF_NODISCARD int wf_field_solve_cells_v1(const wf_field_input_v1* input, const wf_field_cells_v1* cells,
                                         double* output, size_t capacity,
                                         wf_field_report_v1* report, char error[256]);
/// Binary32 variant of wf_field_solve_cells_v1, as for wf_field_solve_fp32_v1.
WF_NODISCARD int wf_field_solve_cells_fp32_v1(const wf_field_input_v1* input,
                                              const wf_field_cells_v1* cells, double* output,
                                              size_t capacity, wf_field_report_v1* report,
                                              char error[256]);

#ifdef __cplusplus
}
#endif
