#pragma once

#include "wf/workflow.hpp"

#include <optional>

namespace wf::flow {

// All tile origins are global ZYX node indices. The field stores turns.
// A missing mask means fully observed. A finite masked value still contributes
// to blending and seam metrics, but never to the overlap fit.
struct Tile {
    Shape lo;
    Array field, mask;
};

struct MergeOptions {
    std::string join = "overlap";
    bool align_signs = true; // winding-surface overlap join only
    double coarse_sigma_mm = 0.5;
    std::optional<Geometry> prior_geometry{};
    const Array* phase = nullptr; // optional caller-owned global phase weights in [0,1]
};

struct TileSeam {
    std::size_t first{}, second{}, nodes{}, over_half{}, over_four{};
    double median{}, p95{};
};

struct Merged {
    Array field, mask;
    std::vector<int> signs;
    std::vector<std::array<double, 4>> affine; // constant, tilt in normalized ZYX
    std::vector<std::string> anchors; // per tile
    std::size_t pairs{}, frustrated{}, components{}, observed{}, stored{};
    double worst_p95_abs_dW{}, worst_rms_before{}, worst_rms_after{};
    std::vector<TileSeam> seams;
    double concentration{};
    std::optional<double> phase_offset;
    std::vector<double> levels;
};

// CPU in-memory merge. Supply an empty prior for unanchored overlap joins.
// Spacings and origins use micrometres. A merge cannot certify convergence.
Merged merge_tiles(const std::vector<Tile>& tiles, Shape shape, const Geometry& geometry,
                   const Array& prior, std::size_t overlap, const MergeOptions& options = {});

} // namespace wf::flow
