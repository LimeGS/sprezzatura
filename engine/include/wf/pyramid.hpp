#pragma once
#include "wf/workflow.hpp"

namespace wf::flow {
// A component holds RENDER.json and png/Y-X.png. Publish a new DZI directory.
std::string build_pyramid(const Path& component, const Path& output);

// Coordinates in micrometres. Decimation precedes UV assignment.
struct DecimatedMesh {
    Mesh mesh;
    std::string receipt;
};
DecimatedMesh decimate_mesh(const Mesh& source, std::size_t factor);
std::string decimate_obj(const Path& input, const Path& output, std::size_t factor);
} // namespace wf::flow
