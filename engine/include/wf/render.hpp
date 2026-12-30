#pragma once
/// @file
/// @brief TIFXYZ and CT layer export.
///
/// Guide: docs/ref/native-render.md

#include "wf/workflow.hpp"

namespace wf::flow {

/// The input grid, CT origin/spacing and depth offsets are in micrometres.
/// Pass an existing, empty private directory. An error can leave partial files.
/// Verify the product with verify_tifxyz before publishing the staging tree.
/// compression_level selects zlib deflate level in [1, 9] (default 6).
void export_tifxyz(const Path& directory, const Grid& grid, const Geometry& ct_geometry,
                   const Array& ct, const std::vector<double>& offsets,
                   int compression_level = 6);
/// The path overload reads local NPY or Zarr v2 crops instead of a resident CT.
void export_tifxyz(const Path& directory, const Grid& grid, const Geometry& ct_geometry,
                   const Path& ct_path, const std::vector<double>& offsets,
                   int compression_level = 6);
/// Check a TIFXYZ directory. Throws on any defect.
void verify_tifxyz(const Path& directory);

/// Clear each covered pixel whose largest absolute depth offset exceeds
/// max_sheet_fraction of the local sheet spacing sheet_step / |grad field|.
/// The gradient uses central differences at one field spacing, or one-sided
/// differences at the support boundary. A pixel without a gradient is cleared.
/// The default constructed mask denotes full field support. Returns the
/// number of cleared pixels. XYZ and normals are not changed.
std::size_t clear_render_offsets(Grid& grid, const Array& field, const Array& mask, const Geometry& geometry,
                                 double sheet_step, const std::vector<double>& offsets,
                                 double max_sheet_fraction);
/// Streamed overload of clear_render_offsets that reads the ZYX field and
/// optional binary mask in Z slabs of at most slab_cells + 5 planes.
/// Omit mask with Path{} for full field support.
std::size_t clear_render_offsets(Grid& grid, const Path& field, const Path& mask,
                                 const Geometry& geometry, double sheet_step,
                                 const std::vector<double>& offsets,
                                 double max_sheet_fraction, std::size_t slab_cells);

/// Read a verified native product for resampling. Recover physical XYZ from
/// the float32 voxel coordinates, retaining holes and normal directions.
Grid read_tifxyz(const Path& directory);

}  // namespace wf::flow
