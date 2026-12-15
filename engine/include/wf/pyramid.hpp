#pragma once
/// @file
/// @brief Reduce a mesh and build a Deep Zoom pyramid.
///
/// Guide: docs/guides/surfaces/native-pyramid.md
#include "wf/workflow.hpp"

namespace wf::flow {
/// A component holds RENDER.json and png/Y-X.png. Publish a new DZI directory.
std::string build_pyramid(const Path& component, const Path& output);

/// Coordinates in micrometres. Decimation precedes UV assignment.
struct DecimatedMesh {
    Mesh mesh;            ///< Decimated mesh.
    std::string receipt;  ///< Receipt of the decimation.
};
/// Decimate a mesh by factor.
DecimatedMesh decimate_mesh(const Mesh& source, std::size_t factor);
/// Decimate an OBJ file by factor into output.
std::string decimate_obj(const Path& input, const Path& output, std::size_t factor);
} // namespace wf::flow
