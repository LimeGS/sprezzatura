#pragma once
/// @file
/// @brief Bounded extraction along Z.
///
/// Guide: docs/guides/surfaces/native-slabs.md

#include "wf/stitch.hpp"

namespace wf::flow {
/// Process scalar ZYX NPY/Zarr volumes in ascending Z. Each read contains
/// at most slab_cells+1 planes. The output mesh and topology stay resident.
/// Omit mask with Path{} for full support. With turn, level is the signed
/// integer turn index. Geometry describes the first sample of the full grid.
Mesh extract_slabs(const Path& field, const Path& mask, const Geometry& geometry,
                   double level, std::size_t slab_cells, double sheet_step = 1,
                   const std::optional<TurnOptions>& turn = std::nullopt);

/// Signed chart recovery reads one original field plane per requested row.
/// Neighbour extraction uses the same slab size as the requested turn.
std::size_t recover_turn_cut(Grid& tail, Grid& head, const Path& field, const Path& mask,
                             const Geometry& geometry, double step, double head_k,
                             const TurnOptions& options, const SpiralOptions& projection,
                             double tolerance_um);
/// Path overload of recover_turn_neighbors that reads slab_cells planes at a time.
std::size_t recover_turn_neighbors(Grid& grid, const Path& field, const Path& mask,
                                   const Geometry& geometry, double step, double k,
                                   const TurnOptions& options, const SpiralOptions& projection,
                                   double tolerance_um, bool recover_head, bool recover_tail,
                                   std::size_t slab_cells);
/// Path overload of stitch_turns that reads the field in slabs.
StitchedSheet stitch_turns(std::vector<Grid> grids, const std::vector<double>& levels,
                           const Path& field, const Path& mask, const Geometry& geometry,
                           double step, const TurnOptions& turn, const SpiralOptions& projection,
                           double tolerance_um);
} // namespace wf::flow
