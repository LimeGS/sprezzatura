#pragma once
/// @file
/// @brief Prepare one chart from a triangle mesh.
///
/// Guide: docs/guides/surfaces/native-disk.md

#include "wf/workflow.hpp"

namespace wf::flow {
/// Original face order and XYZ are preserved. For every face corner,
/// parent[mesh.faces[i][j]] equals the input index at that corner.
/// A mesh component cut to a topological disk.
struct Disk {
    Mesh mesh;                          ///< Cut mesh, with UVs after prepare_disk.
    std::vector<std::size_t> parent;    ///< Input vertex of each output vertex.
    std::vector<std::size_t> boundary;  ///< Boundary loop of the disk, as output vertices.
};
/// Cut one connected component to a disk without assigning UVs.
Disk cut_component(const Mesh& source);
/// Map a single connected component. Check orientation and contacts before
/// returning any UVs. A seed still needs the raster distortion check.
Disk prepare_disk(const Mesh& source, const std::string& method);
/// Run prepare-chart: map a mesh component and write the chart to output.
std::string prepare_chart(const Path& config, const Path& output);
} // namespace wf::flow
