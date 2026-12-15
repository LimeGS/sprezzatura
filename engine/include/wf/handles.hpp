#pragma once
/// @file
/// @brief Cut sheet handles before flattening.
///
/// Guide: docs/guides/surfaces/native-handles.md
#include "wf/workflow.hpp"

namespace wf::flow {
/// A mesh cut open along its handle seams.
struct HandleCuts {
    Mesh mesh;                        ///< Cut mesh.
    std::vector<std::size_t> parent;  ///< Input vertex of each output vertex.
    /// Each seam is a list of original undirected edges. A boundary loop
    /// can join two endpoints without adding its edges to the seam.
    std::vector<std::vector<std::array<std::size_t,2>>> seams;
    std::vector<double> lengths;      ///< Length of each seam in micrometres.
};
/// Cut every handle of a mesh along short seams.
HandleCuts cut_handles(const Mesh& mesh);
/// Collar flag per face: faces near a seam, within collar times its length.
std::vector<bool> handle_collars(const Mesh& mesh, double collar=0.25);
/// Cut the handles of an OBJ and write the cut mesh, collar mask and seams to output.
std::string prepare_handles(const Path& input, const Path& output, double collar=0.25);
} // namespace wf::flow
