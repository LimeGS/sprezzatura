#pragma once

#include "wf/workflow.hpp"

namespace wf::flow {

// The input grid, CT origin/spacing and depth offsets are in micrometres.
// Publish only to a fresh private staging directory. A complete product
// must pass verify_tifxyz before its parent publishes the staging tree.
void export_tifxyz(const Path& directory, const Grid& grid, const Geometry& ct_geometry,
                   const Array& ct, const std::vector<double>& offsets);
// The path overload reads local NPY or Zarr v2 crops instead of a resident CT.
void export_tifxyz(const Path& directory, const Grid& grid, const Geometry& ct_geometry,
                   const Path& ct_path, const std::vector<double>& offsets);
void verify_tifxyz(const Path& directory);

// Read a verified native product for resampling. Recover physical XYZ from
// the float32 voxel coordinates, retaining holes and normal directions.
Grid read_tifxyz(const Path& directory);

}  // namespace wf::flow
