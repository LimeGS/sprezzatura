#pragma once
/// @file
/// @brief Classical and prediction-based field observations.
///
/// Guide: docs/ref/native-observations.md

#include "wf/workflow.hpp"

namespace wf::flow {

/// CT and prediction lattices are ZYX. XYZ origin and spacing are in micrometres.
/// One turn spans sheet_step raw field units. The target has units of raw field
/// per micrometre. Masked-out nodes carry zero target and the background weight.
Observations classical(const Array& ct, const Geometry& geometry, double sheet_step);
/// Classical observations with an explicit CT threshold.
Observations classical(const Array& ct, const Geometry& geometry, double sheet_step,
                       double threshold);
/// Otsu threshold of a CT volume.
double classical_threshold(const Array& ct);

/// Orient calibrated XYZ unit normals on a ZYX grid using the global axis.
/// The raw weights and mask carry physical density and support, respectively.
Observations orient_maps(Observations raw, const Geometry& geometry, double sheet_step);

/// Aligned, frozen winding-surface predictions. ZYX probability is dimensionless
/// in [0, 1]. ZYX phase uses turns. Normals are ZYX by 3, XYZ last.
/// Supply sign +1 or -1. When `confidence_weights` is true, valid nodes carry
/// continuous probability- and vector-coherence weights instead of unit weight.
/// Unsupported nodes carry `unobserved_weight`, which must lie in (0, 1]. A
/// smaller value decouples air and gaps from the gradient prior.
Observations winding(const Array& probability, const Array& normal, const Array& phase,
                     const Geometry& geometry, double sheet_step, int sign = 1,
                     bool confidence_weights = false, double unobserved_weight = 1.e-3f);

/// One aligned winding-surface prediction tile.
struct WindingTile {
    const Array& probability;  ///< Surface probability, ZYX.
    const Array& normal;       ///< Unit normals, ZYX by 3, XYZ last.
    const Array& phase;        ///< Phase in turns, ZYX.
    Shape offset_zyx;          ///< Tile origin in the output grid, ZYX.
    /// Reduced whole-scroll tiles: stored phase gradient [Z,Y,X,3] XYZ, with the
    /// normals already oriented. Null for a full tile.
    const Array* gradient = nullptr;
    const Array* feather = nullptr;  ///< Stored blend feather [Z,Y,X] of a reduced tile, or null.
    /// A global sign (+1 or -1), or 0. When every tile has one, no synchronisation runs.
    int sign = 0;
};

/// The first tile of each connected component fixes its phase gauge.
/// All tiles must lie on this same lattice and jointly cover every output node.
/// Borrowed arrays stay valid throughout the call. The optional signs vector
/// receives one sign per input tile, in input order, only after assembly succeeds.
/// When `robust_sync` is true, sign agreement ignores overlap nodes with a
/// probability below 0.2, squares the probability weights and ties tiles with
/// a strong outward XY coherence to a shared gauge. Unsupported nodes carry
/// `unobserved_weight`, which must lie in (0, 1].
Observations winding_tiles(std::span<const WindingTile> tiles, Shape output_shape,
                           const Geometry& geometry, double sheet_step,
                           std::vector<int>* signs = nullptr,
                           bool confidence_weights = false,
                           bool robust_sync = false,
                           double unobserved_weight = 1.e-3f);

/// Propagate observed target gradients into unobserved gaps (`mask == 0`) via
/// `passes` iterations of masked 6-neighbour harmonic averaging. Observed nodes
/// (`mask != 0`) stay bit-for-bit unchanged. `passes == 0` is a no-op.
void inpaint_target(Observations& obs, std::size_t passes);

} // namespace wf::flow
