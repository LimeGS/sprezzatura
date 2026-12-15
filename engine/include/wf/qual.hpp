#pragma once
/// @file
/// @brief Qual fibre constraints for a local volume.
///
/// Guide: docs/native-qual-workflow.md

#include "wf/workflow.hpp"

namespace wf::flow {

/// Fibre constraint rows traced from Qual probabilities.
struct QualResult {
    std::size_t curves{};  ///< Traced curves.
    std::size_t seeds{};   ///< Seeds tried.
    Array nodes;           ///< Stencil nodes of each row.
    Array coefficients;    ///< Stencil coefficients of each row.
    Array weights;         ///< Weight of each row.
};

/// The acquisition grid must fit 256^3 source nodes in total and contain
/// at least two complete pooling cells on each axis (factor 2 or 4).
bool qual_grid_supported(Shape shape, int downsample) noexcept;

/// V, H probabilities on the observation grid in [2,Z,Y,X] order.
/// Each output row compares two trilinear field samples along a validated fibre.
/// Targets default to zero and the rows do not belong to consensus groups.
/// Supply finite nonnegative pair weights. Empty support returns zero rows.
/// Exceeding 1,048,576 pairs throws without returning a partial constraint set.
QualResult qual_constraints(const Array& probability, const Geometry& geometry,
                            double weight = 3., int downsample = 2);

/// Trace the original, validity-masked probability channels on map_grid.
/// Clip validated physical segments to the field and build stencils there.
/// Seed and curve counts describe the whole input, before clipping.
QualResult qual_constraints(const Array& probability, const Geometry& map_grid,
                            Shape field_shape, const Geometry& field_grid,
                            double weight = 3., int downsample = 2);

} // namespace wf::flow
