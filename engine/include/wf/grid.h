#pragma once
#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// All arrays are aligned, contiguous and caller-owned. Counts are in scalar
// elements. Outputs must not alias inputs. Zero means success, 1 means error
// (discard outputs). An optional error buffer holds at least 256 bytes.
typedef struct wf_grid_v1 wf_grid_v1;
enum wf_grid_operation_v1 {
    WF_GRID_EDGE_WEIGHTS = 0,
    WF_GRID_GRADIENT = 1,
    WF_GRID_ADJOINT = 2,
    WF_GRID_MATVEC = 3,
    WF_GRID_DIAGONAL = 4,
    WF_GRID_RHS = 5
};

// Copies input weights and flattened index pairs. Immutable until destroyed.
// The caller must finish all concurrent reads before destroying the handle.
int wf_grid_create_v1(const size_t shape_zyx[3], const double* weights, size_t nodes,
                      const size_t* pairs, size_t indices, double pair_weight,
                      wf_grid_v1** out, char error[256]);
void wf_grid_destroy_v1(wf_grid_v1* grid);

// Gradient consumes nodes and produces edges. Adjoint reverses these counts.
// Matvec consumes and produces nodes. RHS consumes XYZ triples per node and
// positive XYZ spacing. Edge weights and diagonal consume no input.
int wf_grid_apply_v1(const wf_grid_v1* grid, int operation, const double* input,
                     size_t count, const double* spacing_xyz, double* output,
                     size_t capacity, char error[256]);

typedef struct {
    size_t shape_zyx[3];
    double origin_xyz[3], spacing_xyz[3];
    const bool* support;  // NULL with size zero, or one bool per node
    size_t support_size;
} wf_physical_grid_v1;

typedef struct {
    size_t indices[8];
    double coefficients[8];
} wf_stencil_v1;

// Returns 2 for an uncovered point. Read out only on status 0. Set
// constraint to 1 for an exact unit sum. The Z corner bit changes fastest.
int wf_grid_stencil_v1(const wf_physical_grid_v1* grid, const double point_xyz[3],
                       int constraint, wf_stencil_v1* out, char error[256]);

// Each point has three coordinates. Both outputs have points elements.
// Uncovered samples have valid=0 and value=0.
int wf_grid_sample_v1(const wf_physical_grid_v1* grid, const double* field,
                      size_t nodes, const double* xyz, size_t coordinates,
                      double* values, uint8_t* valid, size_t points, char error[256]);

#ifdef __cplusplus
}
#endif
