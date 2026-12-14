#pragma once
#include "wf/workflow.hpp"

namespace wf::flow {
struct HandleCuts {
    Mesh mesh;
    std::vector<std::size_t> parent;
    // Each seam is a list of original undirected edges. A boundary loop
    // can join two endpoints without adding its edges to the seam.
    std::vector<std::vector<std::array<std::size_t,2>>> seams;
    std::vector<double> lengths;
};
HandleCuts cut_handles(const Mesh& mesh);
std::vector<bool> handle_collars(const Mesh& mesh, double collar=0.25);
std::string prepare_handles(const Path& input, const Path& output, double collar=0.25);
} // namespace wf::flow
