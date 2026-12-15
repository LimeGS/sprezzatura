#pragma once
/// @file
/// @brief Continuous multi-turn sheets.
///
/// Guide: docs/guides/surfaces/native-stitch.md

#include "wf/spiral.hpp"
#include "wf/turn.hpp"

namespace wf::flow {
/// Result of stitch_turns.
struct StitchedSheet {
    Grid grid;                     ///< Continuous multi-turn grid.
    Mesh mesh;                     ///< Mesh of the grid.
    std::size_t recovered_nodes{}; ///< Nodes filled at the turn cuts.
    std::size_t seam_faces{};      ///< Faces that cross a turn seam.
};

/// Input grids must be native open projections in the order of levels.
/// The output columns always follow the signed winding sense, k to k+h.
StitchedSheet stitch_turns(std::vector<Grid> grids, const std::vector<double>& levels,
                           const Array& field, const Array& mask, const Geometry& geometry,
                           double step, const TurnOptions& turn, const SpiralOptions& projection,
                           double tolerance_um);
} // namespace wf::flow
