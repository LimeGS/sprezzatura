#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
enum wf_ct_type { WF_U8, WF_U16, WF_F32, WF_F64 };

// Caller owns aligned, non-overlapping, C-contiguous native-endian buffers.
// shape_zyx, origin_xyz, spacing_xyz each have three elements. CT has
// product(shape_zyx) elements. Optional support has one byte per voxel.
// XYZ and unit normals each have 3*pixels doubles. A nonfinite point is
// uncovered. The two outputs have layers*pixels elements, layer-major.
// Success is 0. Discard outputs on invalid input (1).
int wf_ct_stack_v1(const void* ct, int type, const size_t* shape_zyx,
                   const uint8_t* support, const double* origin_xyz,
                   const double* spacing_xyz, const double* xyz, const double* normals,
                   size_t pixels, const double* offsets, size_t layers,
                   float* values, uint8_t* valid);
#ifdef __cplusplus
}
#endif
