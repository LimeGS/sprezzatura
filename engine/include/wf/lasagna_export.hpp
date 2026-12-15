#pragma once
/// @file
/// @brief Export normals, densities and tangents as OME-Zarr channels.
///
/// Guide: docs/guides/surfaces/native-product-export.md
#include "wf/workflow.hpp"

namespace wf::flow {
/// Export physical normals, densities and optional tangents as OME-Zarr channels.
std::string export_lasagna(const Path& config,const Path& output);
}
