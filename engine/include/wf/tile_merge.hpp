#pragma once
/// @file
/// @brief Merge field tiles on the CPU.
///
/// Guide: docs/ref/native-tile-merge.md

#include "wf/workflow.hpp"

#include <optional>

namespace wf::flow {

/// All tile origins are global ZYX node indices. The field stores turns.
/// A missing mask means fully observed. A finite masked value still contributes
/// to blending and seam metrics, but never to the overlap fit.
struct Tile {
    Shape lo;      ///< Global origin of the tile, ZYX.
    Array field;   ///< Tile field in turns.
    Array mask;    ///< Optional binary observed mask.
};

/// Options of merge_tiles.
struct MergeOptions {
    std::string join = "overlap";  ///< `overlap`, `coarse` or `none`.
    bool align_signs = true; ///< winding-surface overlap join only
    double coarse_sigma_mm = 0.5;  ///< Smoothing of the coarse join in mm. Zero disables it.
    std::optional<Geometry> prior_geometry{};  ///< Geometry of the prior when it differs from the grid.
    const Array* phase = nullptr; ///< optional caller-owned global phase weights in [0,1]
};

/// Corrected seam statistics between two overlapping tiles.
struct TileSeam {
    std::size_t first{};      ///< First tile.
    std::size_t second{};     ///< Second tile.
    std::size_t nodes{};      ///< Nodes in the overlap.
    std::size_t over_half{};  ///< Nodes whose difference is at least 0.5 turns.
    std::size_t over_four{};  ///< Nodes whose difference is at least 4 turns.
    double median{};          ///< Median absolute difference in turns.
    double p95{};             ///< 95th percentile of the absolute difference in turns.
};

/// Result of merge_tiles.
struct Merged {
    Array field;              ///< Merged field in turns.
    Array mask;               ///< Union of observed nodes.
    std::vector<int> signs;   ///< Sign applied to each tile.
    std::vector<std::array<double, 4>> affine; ///< constant, tilt in normalized ZYX
    std::vector<std::string> anchors; ///< per tile
    std::size_t pairs{};          ///< Intersecting tile pairs.
    std::size_t frustrated{};     ///< Sign edges that the chosen signs violate.
    std::size_t components{};     ///< Connected components of the tile graph.
    std::size_t observed{};       ///< Observed output nodes.
    std::size_t stored{};         ///< Output nodes with stored values.
    double worst_p95_abs_dW{};    ///< Largest seam p95 of the absolute difference.
    double worst_rms_before{};    ///< Largest overlap RMS difference before correction.
    double worst_rms_after{};     ///< Largest overlap RMS difference after correction.
    std::vector<TileSeam> seams;  ///< Seam statistics per intersecting pair.
    double concentration{};       ///< Circular concentration of the weighted phase, in [0, 1].
    std::optional<double> phase_offset;  ///< Calibrated phase offset in [0, 1), with phase weights.
    std::vector<double> levels;   ///< Interior levels at the phase offset, with phase weights.
};

/// CPU in-memory merge. Supply an empty prior for unanchored overlap joins.
/// Spacings and origins use micrometres. A merge cannot certify convergence.
Merged merge_tiles(const std::vector<Tile>& tiles, Shape shape, const Geometry& geometry,
                   const Array& prior, std::size_t overlap, const MergeOptions& options = {});

} // namespace wf::flow
