#pragma once

#include "wf/field.h"

#ifdef __cplusplus
extern "C" {
#endif

// Host-only operations on binary64 field crops. Coordinates are ZYX. For all
// calls use contiguous non-overlapping arrays owned by the caller. On error
// discard outputs. A non-null error buffer must hold 256 bytes. The field
// input uses initial for the current field and finite fixed values for pins.
// No pair or reference penalties are accepted (use the CSR rows).
typedef struct {
    size_t grid[3], origin[3];  // full shape and crop start
    size_t begin[3], end[3];   // half-open owned box relative to the crop
} wf_energy_box_v1;

// Original fixed-width rows in global coordinates, including entire groups.
// Keep rows with no local coefficients. During a local guard, exterior holds
// each nonzero outside slot's global node and value in row-major order.
typedef struct {
    size_t rows, width;
    const int64_t *nodes, *groups;
    const double *coefficients, *weights, *targets;
    size_t exterior_count;
    const int64_t* exterior;
    const double* exterior_values;
} wf_energy_rows_v1;

typedef struct {
    double step, change, normal_upper, lossless_upper;
    // 0 = guard disabled, 1 = ordinary, 2 = lossless, 3 = retained baseline.
    int decision, has_exact;
} wf_energy_update_v1;

// Core, exact and delta have capacity entries (the owned volume). Core is
// both the full-step proposal and the pre-encoding output. Delta refers to
// the decoded field for guarded updates. Infinite bounds never authorize a move.
int wf_energy_finish_v1(const wf_field_input_v1* field, const wf_energy_box_v1* box,
                        const wf_energy_rows_v1* original, int guard, int damp,
                        double* core, uint8_t* exact, double* delta, size_t capacity,
                        wf_energy_update_v1* result, char error[256]);

// Mask, current values and output have field->nodes elements. No gauge is
// required to measure a residual. The current values already include pins.
int wf_energy_residual_v1(const wf_field_input_v1* field, const uint8_t* mask,
                          double* output, size_t capacity, char error[256]);

// For a global check, read each active original node once. Use the sorted
// unique keys from wf_energy_keys_v1 (capacity >= rows * width) for both
// the stored field and the reference. Intervals have two doubles per key.
int wf_energy_keys_v1(const wf_energy_rows_v1* rows, int64_t* keys, size_t capacity,
                      size_t* count, char error[256]);
int wf_energy_reaction_v1(const wf_energy_rows_v1* rows, const int64_t* keys,
                          size_t count, const double* values, double* intervals,
                          char error[256]);

typedef struct {
    size_t count;
    const int64_t* keys;
    const double *current, *reference;
} wf_energy_reactions_v1;

typedef struct {
    double norm, reference_norm, upper, lower, anchor_error;
    size_t anchors;
    int converged;
} wf_energy_check_v1;

// Initialize state to zero and visit each owned box exactly once. The
// reference supplies the independently restricted CSR rows at zero free
// values. These rows give nominal norms only. The interval check always
// uses original reaction enclosures computed before exterior folding.
int wf_energy_check_crop_v1(const wf_field_input_v1* field, const wf_field_input_v1* reference,
                            const wf_energy_box_v1* box, const wf_energy_reactions_v1* reactions,
                            wf_energy_check_v1* state, char error[256]);

#ifdef __cplusplus
}
#endif
