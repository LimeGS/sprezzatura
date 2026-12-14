#pragma once

#include "wf/spiral.hpp"
#include "wf/turn.hpp"

namespace wf::flow {
struct StitchedSheet {
    Grid grid;
    Mesh mesh;
    std::size_t recovered_nodes{}, seam_faces{};
};

// Input grids must be native open projections in the order of levels.
// The output columns always follow the signed winding sense, k to k+h.
StitchedSheet stitch_turns(std::vector<Grid> grids, const std::vector<double>& levels,
                           const Array& field, const Array& mask, const Geometry& geometry,
                           double step, const TurnOptions& turn, const SpiralOptions& projection,
                           double tolerance_um);
} // namespace wf::flow
