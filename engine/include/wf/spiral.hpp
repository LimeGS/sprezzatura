#pragma once

#include "wf/workflow.hpp"

#include <limits>

namespace wf::flow {

// One angular sweep on an indexed sheet. Positions and distances use
// micrometres. The seam uses radians from +X towards +Y. Supply at least
// two rows. The axis samples must span every requested row in increasing Z.
struct SpiralOptions {
    std::vector<Vec> umbilicus;
    std::size_t columns = 6400, rows = 0;
    double z_start = 0, z_step = 1, seam_radians = 0;
    double min_radius = 0, max_radius = std::numeric_limits<double>::infinity();
    double min_area_mm2 = 0, smoothing_um = 1000;
};

void validate_spiral(const SpiralOptions& options);
Grid spiral_grid(const Mesh& mesh, const SpiralOptions& options);

} // namespace wf::flow
