#pragma once

#include "wf/workflow.hpp"

namespace wf::flow {
// Original face order and XYZ are preserved. For every face corner,
// parent[mesh.faces[i][j]] equals the input index at that corner.
struct Disk {
    Mesh mesh;
    std::vector<std::size_t> parent, boundary;
};
Disk cut_component(const Mesh& source);
// Map a single connected component. Check orientation and contacts before
// returning any UVs. A seed still needs the raster distortion check.
Disk prepare_disk(const Mesh& source, const std::string& method);
std::string prepare_chart(const Path& config, const Path& output);
} // namespace wf::flow
