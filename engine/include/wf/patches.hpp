#pragma once
/// @file
/// @brief Register and weld UV patches.
///
/// Guide: docs/guides/surfaces/native-patches.md
#include "wf/workflow.hpp"

#include <map>

namespace wf::flow {
/// UV coordinate pair.
using PatchUV=std::array<double,2>;
/// UV target per local vertex.
using PatchTargets=std::map<std::size_t,PatchUV>;
/// One UV chart of a patch set.
struct PatchChart {
    Mesh mesh;  ///< Chart mesh with UV.
    std::vector<std::size_t> source_ids; ///< Immutable original vertex IDs.
};
/// Shared seam between two charts.
struct PatchLink {
    std::size_t i;  ///< First chart.
    std::size_t j;  ///< Second chart.
    double length;  ///< Seam length.
    std::vector<std::array<std::size_t,2>> vertices; ///< Local vertex on i, local vertex on j.
};
/// Result of seam_links.
struct PatchLinks {
    std::vector<PatchLink> links;  ///< Seams between charts.
    std::size_t shared_edges=0;  ///< Edges shared by two charts.
    std::size_t unmatched_edges=0;  ///< Boundary edges without a partner.
    std::size_t ambiguous_edges=0;  ///< Edges with more than one candidate partner.
};
/// Rigid UV poses of the charts in one component.
struct PatchFit {
    std::map<std::size_t,Vec> poses; ///< Angle in radians, U translation, V translation.
    double initial_cost=0;  ///< Cost before the fit.
    double cost=0;  ///< Cost after the fit.
    std::size_t iterations=0;  ///< Iterations performed.
    bool converged=false;  ///< True if the fit converged.
};

/// Result of assemble_patches.
struct PatchAssembly {
    PatchLinks seams;  ///< Seams between the charts.
    std::vector<PatchFit> registrations;  ///< Pose fit of each component.
    std::vector<PatchUV> translations; ///< One placement offset per component.
    std::vector<std::vector<PatchUV>> uv; ///< One set of final UVs per input chart.
};

/// Find the shared seams of the charts by original vertex IDs.
PatchLinks seam_links(std::span<const PatchChart> charts);
/// Fit rigid UV poses that close the seams of one component.
PatchFit fit_poses(std::span<const PatchChart> charts,std::span<const PatchLink> links,
                   std::span<const std::size_t> component);
/// Native mesh and UV units are micrometres. Pass 9.6 for historical L2 grids.
std::map<std::size_t,PatchTargets> seam_targets(std::span<const PatchChart> charts,
    std::span<const PatchLink> links,const PatchFit& fit,double world_unit_um=1);
/// Apply the pose and extend target displacements through the chart.
/// Check orientation, overlap and distortion before accepting the result.
std::vector<PatchUV> weld_chart(const Mesh& chart,const Vec& pose,const PatchTargets& targets);
/// Fit each connected component and place disconnected components side by side.
PatchAssembly assemble_patches(std::span<const PatchChart> charts,double world_unit_um=1);
} // namespace wf::flow
