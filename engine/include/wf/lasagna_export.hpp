#pragma once
#include "wf/workflow.hpp"

namespace wf::flow {
// Export physical normals, densities and optional tangents as OME-Zarr channels.
std::string export_lasagna(const Path& config,const Path& output);
}
