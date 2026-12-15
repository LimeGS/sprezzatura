#pragma once
/// @file
/// @brief Cylindrical projection of one indexed sheet.
///
/// Guide: docs/guides/surfaces/native-spiral.md

#include "wf/workflow.hpp"

#include <limits>

namespace wf::flow {

/// One angular sweep on an indexed sheet. Positions and distances use
/// micrometres. The seam uses radians from +X towards +Y. Supply at least
/// two rows. The axis samples must span every requested row in increasing Z.
struct SpiralOptions {
    std::vector<Vec> umbilicus;  ///< Axis samples in micrometres, XYZ, increasing Z.
    std::size_t columns = 6400;  ///< Angular columns of the sweep.
    std::size_t rows = 0;  ///< Rows of the output grid.
    double z_start = 0;  ///< Height of row zero in micrometres.
    double z_step = 1;  ///< Positive height step between rows in micrometres.
    double seam_radians = 0;  ///< Seam angle in radians from +X towards +Y.
    double min_radius = 0;  ///< Smallest accepted radius, inclusive.
    double max_radius = std::numeric_limits<double>::infinity();  ///< Largest accepted radius, inclusive.
    double min_area_mm2 = 0;     ///< Smallest connected area in mm^2.
    double smoothing_um = 1000;  ///< Axis smoothing in micrometres.
};

/// Check the options. Throws on invalid values.
void validate_spiral(const SpiralOptions& options);
/// Project a mesh onto the cylindrical grid.
Grid spiral_grid(const Mesh& mesh, const SpiralOptions& options);

} // namespace wf::flow
