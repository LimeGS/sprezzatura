#pragma once
/// @file
/// @brief Energy guard, residual and interval checks on binary64 field crops.
///
/// Part of the versioned C SDK. The comments below state the buffer,
/// ownership and status rules of each call.

#include "wf/field.h"

#ifdef __cplusplus
extern "C" {
#endif

/// Host-only operations on binary64 field crops. Coordinates are ZYX. For all
/// calls use contiguous non-overlapping arrays owned by the caller. On error
/// discard outputs. A non-null error buffer must hold 256 bytes. The field
/// input uses initial for the current field and finite fixed values for pins.
/// No pair or reference penalties are accepted (use the CSR rows).
/// Placement of a crop and its owned box in the full grid.
typedef struct {
    size_t grid[3];    ///< Full grid shape, ZYX.
    size_t origin[3];  ///< Crop start in the full grid, ZYX.
    size_t begin[3];   ///< Owned box start, relative to the crop.
    size_t end[3];     ///< Owned box end (exclusive), relative to the crop.
} wf_energy_box_v1;

/// Original fixed-width rows in global coordinates, including entire groups.
/// Keep rows with no local coefficients. During a local guard, exterior holds
/// each nonzero outside slot's global node and value in row-major order.
typedef struct {
    size_t rows;                    ///< Number of rows.
    size_t width;                   ///< Slots per row.
    const int64_t* nodes;           ///< Global node of each slot, rows * width.
    const int64_t* groups;          ///< Consensus group of each row. -1 is absolute.
    const double* coefficients;     ///< Coefficient of each slot, rows * width.
    const double* weights;          ///< Weight of each row.
    const double* targets;          ///< Target of each row.
    size_t exterior_count;          ///< Number of exterior slots.
    const int64_t* exterior;        ///< Global node of each exterior slot.
    const double* exterior_values;  ///< Field value at each exterior slot.
} wf_energy_rows_v1;

/// Result of wf_energy_finish_v1.
typedef struct {
    double step;            ///< Accepted fraction of the full step, in [0, 1].
    double change;          ///< Largest absolute change of an owned node.
    double normal_upper;    ///< Upper bound of the energy change with the ordinary encoding.
    double lossless_upper;  ///< Upper bound of the energy change with lossless values.
    /// 0 = guard disabled, 1 = ordinary, 2 = lossless, 3 = retained baseline.
    int decision;
    int has_exact;          ///< Nonzero if exact marks entries for lossless storage.
} wf_energy_update_v1;

/// Core, exact and delta have capacity entries (the owned volume). Core is
/// both the full-step proposal and the pre-encoding output. Delta refers to
/// the decoded field for guarded updates. Infinite bounds never authorize a move.
/// Finish the update of one owned box: apply the energy guard when guard is
/// nonzero and damp the step when damp is nonzero.
///
WF_NODISCARD int wf_energy_finish_v1(const wf_field_input_v1* field, const wf_energy_box_v1* box,
                                     const wf_energy_rows_v1* original, int guard, int damp,
                                     double* core, uint8_t* exact, double* delta, size_t capacity,
                                     wf_energy_update_v1* result, char error[256]);

/// Mask, current values and output have field->nodes elements. No gauge is
/// required to measure a residual. The current values already include pins.
WF_NODISCARD int wf_energy_residual_v1(const wf_field_input_v1* field, const uint8_t* mask,
                                       double* output, size_t capacity, char error[256]);

/// For a global check, read each active original node once. Use the sorted
/// unique keys from wf_energy_keys_v1 (capacity >= rows * width) for both
/// the stored field and the reference. Intervals have two doubles per key.
WF_NODISCARD int wf_energy_keys_v1(const wf_energy_rows_v1* rows, int64_t* keys, size_t capacity,
                                   size_t* count, char error[256]);
/// Compute an interval enclosure of each key's reaction from values (one
/// per key). intervals receives the lower and upper bound of each key.
WF_NODISCARD int wf_energy_reaction_v1(const wf_energy_rows_v1* rows, const int64_t* keys,
                                       size_t count, const double* values, double* intervals,
                                       char error[256]);

/// Reaction enclosures of the active original nodes, one entry per key.
typedef struct {
    size_t count;              ///< Number of keys.
    const int64_t* keys;       ///< Sorted unique keys from wf_energy_keys_v1.
    const double* current;     ///< Intervals of the stored field, two per key.
    const double* reference;   ///< Intervals of the reference, two per key.
} wf_energy_reactions_v1;

/// Accumulated state of a global energy check. Zero it before the first crop.
typedef struct {
    double norm;            ///< Nominal residual norm.
    double reference_norm;  ///< Nominal norm of the zero-free reference.
    double upper;           ///< Upper bound of the residual norm from the reaction enclosures.
    double lower;           ///< Lower bound of the reference norm from the reaction enclosures.
    double anchor_error;    ///< Largest error at a fixed node.
    size_t anchors;         ///< Number of fixed nodes checked.
    int converged;          ///< Nonzero if anchor_error is zero and upper <= rtol * lower.
} wf_energy_check_v1;

/// Initialize state to zero and visit each owned box exactly once. The
/// reference supplies the independently restricted CSR rows at zero free
/// values. These rows give nominal norms only. The interval check always
/// uses original reaction enclosures computed before exterior folding.
WF_NODISCARD int wf_energy_check_crop_v1(const wf_field_input_v1* field,
                                         const wf_field_input_v1* reference,
                                         const wf_energy_box_v1* box,
                                         const wf_energy_reactions_v1* reactions,
                                         wf_energy_check_v1* state, char error[256]);

#ifdef __cplusplus
}
#endif
