#pragma once

#include "wf/json.hpp"

#include <optional>

namespace wf::flow {

// Unwrap the field on an open angular chart before extracting an isosurface.
// Axis samples are physical XYZ, sorted by Z. h is the signed winding sense.
struct TurnOptions {
    std::vector<Vec> umbilicus;
    int h = 0;
    double phase = 0.5;
    std::string surface_side = "mid";
    std::optional<double> hv_offset_sheets;
};

struct TurnField {
    Array field, mask; // turns and binary support in ZYX order
};

TurnOptions parse_turn(const Json& input);
double turn_level(double turn_index, const TurnOptions& options);
TurnField derive_turn_field(Array field, Array mask, const Geometry& geometry,
                            double sheet_step, const TurnOptions& options);
Mesh extract_turn(const Array& field, const Array& mask, const Geometry& geometry,
                  double sheet_step, double turn_index, const TurnOptions& options);

struct SpiralOptions;
void validate_cut_geometry(const Shape& shape, const Geometry& geometry,
                           const TurnOptions& options, const SpiralOptions& projection);
// The last columns at k-h and the first columns at k share a signed chart.
// Pass distinct grids. Recovery fills gaps in place and returns the total
// number of newly supported projected grid nodes. Tolerance uses micrometres.
std::size_t recover_turn_cut(Grid& tail, Grid& head, const Array& field, const Array& mask,
                             const Geometry& geometry, double step, double head_k,
                             const TurnOptions& options, const SpiralOptions& projection,
                             double tolerance_um);
std::size_t recover_turn_neighbors(Grid& grid, const Array& field, const Array& mask,
                                   const Geometry& geometry, double step, double k,
                                   const TurnOptions& options, const SpiralOptions& projection,
                                   double tolerance_um, bool recover_head, bool recover_tail);

} // namespace wf::flow
