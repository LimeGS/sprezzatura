#pragma once
#include "wf/workflow.hpp"

#include <map>

namespace wf::flow {
using PatchUV=std::array<double,2>;
using PatchTargets=std::map<std::size_t,PatchUV>;
struct PatchChart {
    Mesh mesh;
    std::vector<std::size_t> source_ids; // Immutable original vertex IDs.
};
struct PatchLink {
    std::size_t i,j;
    double length;
    std::vector<std::array<std::size_t,2>> vertices; // Local vertex on i, local vertex on j.
};
struct PatchLinks {
    std::vector<PatchLink> links;
    std::size_t shared_edges=0,unmatched_edges=0,ambiguous_edges=0;
};
struct PatchFit {
    std::map<std::size_t,Vec> poses; // Angle in radians, U translation, V translation.
    double initial_cost=0,cost=0;
    std::size_t iterations=0;
    bool converged=false;
};

struct PatchAssembly {
    PatchLinks seams;
    std::vector<PatchFit> registrations;
    std::vector<PatchUV> translations; // One placement offset per component.
    std::vector<std::vector<PatchUV>> uv; // One set of final UVs per input chart.
};

PatchLinks seam_links(std::span<const PatchChart> charts);
PatchFit fit_poses(std::span<const PatchChart> charts,std::span<const PatchLink> links,
                   std::span<const std::size_t> component);
// Native mesh and UV units are micrometres. Pass 9.6 for historical L2 grids.
std::map<std::size_t,PatchTargets> seam_targets(std::span<const PatchChart> charts,
    std::span<const PatchLink> links,const PatchFit& fit,double world_unit_um=1);
// Apply the pose and extend target displacements through the chart.
// Check orientation, overlap and distortion before accepting the result.
std::vector<PatchUV> weld_chart(const Mesh& chart,const Vec& pose,const PatchTargets& targets);
// Fit each connected component and place disconnected components side by side.
PatchAssembly assemble_patches(std::span<const PatchChart> charts,double world_unit_um=1);
} // namespace wf::flow
