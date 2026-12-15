#pragma once
/// @file
/// @brief Sample CT layers along a surface, from a resident volume or a chunked reader.
///
/// Part of the versioned C SDK. The comments below state the buffer,
/// ownership and status rules of each call.
#include "wf/attributes.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
/// Element type of a resident CT volume.
enum wf_ct_type {
    WF_U8,   ///< uint8_t
    WF_U16,  ///< uint16_t
    WF_F32,  ///< float
    WF_F64   ///< double
};

/// Sample layers of a resident CT volume along a surface. Each layer is offset
/// along the unit normal of each pixel by the matching entry of offsets.
///
/// Caller owns aligned, non-overlapping, C-contiguous native-endian buffers.
/// shape_zyx, origin_xyz, spacing_xyz each have three elements. CT has
/// product(shape_zyx) elements. Optional support has one byte per voxel.
/// XYZ and unit normals each have 3*pixels doubles. A nonfinite point is
/// uncovered. The two outputs have layers*pixels elements, layer-major.
/// Express points, offsets, origin and spacing in the same world units.
/// A sample needs support at every corner with positive interpolation weight.
/// Success is 0. Discard outputs on invalid input (1).
WF_NODISCARD int wf_ct_stack_v1(const void* ct, int type, const size_t* shape_zyx,
                                const uint8_t* support, const double* origin_xyz,
                                const double* spacing_xyz, const double* xyz, const double* normals,
                                size_t pixels, const double* offsets, size_t layers,
                                float* values, uint8_t* valid);

/// Fill one C-order ZYX box [lo, hi) with native Float64 values. Each extent
/// is in [1,33]. The callback can use NaN for a missing voxel. It runs
/// synchronously. Do not retain the borrowed buffers or throw exceptions.
/// Return nonzero to abort the whole request (I/O or integrity failure).
typedef int (*wf_ct_read_v1)(void* context, const size_t* lo, const size_t* hi,
                             double* crop);

/// Same coordinates, layout and ownership as wf_ct_stack_v1. The source may
/// exceed addressable RAM. Only the cells touched by positive interpolation
/// weights and their enclosing boxes within the same chunks are requested.
/// Each shape axis is in [2,2^52], and each chunk extent must be nonzero.
/// Returns 0 on success, 1 for invalid input, 2 on reader failure, or 3 for
/// scratch allocation failure. Discard both outputs on any nonzero status.
WF_NODISCARD int wf_ct_crop_stack_v1(wf_ct_read_v1 read, void* context,
                                     const size_t* shape_zyx, const size_t* chunks_zyx,
                                     const double* origin_xyz, const double* spacing_xyz,
                                     const double* xyz, const double* normals, size_t pixels,
                                     const double* offsets, size_t layers, float* values,
                                     uint8_t* valid);
#ifdef __cplusplus
}
#endif
