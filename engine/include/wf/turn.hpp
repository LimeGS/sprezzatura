#pragma once
/// @file
/// @brief Extract open spiral turns.
///
/// Guide: docs/guides/surfaces/native-turn.md

#include "wf/json.hpp"

#include <optional>

namespace wf::flow {

/// Unwrap the field on an open angular chart before extracting an isosurface.
/// Axis samples are physical XYZ, sorted by Z. h is the signed winding sense.
struct TurnOptions {
    std::vector<Vec> umbilicus;  ///< Axis samples in micrometres, XYZ, increasing Z.
    int h = 0;  ///< Signed winding sense, +1 or -1.
    double phase = 0.5;  ///< Phase in [0, 1) added to the turn index.
    std::string surface_side = "mid";  ///< `mid`, `recto` or `verso`.
    std::optional<double> hv_offset_sheets;  ///< Signed recto/verso offset in sheets, magnitude below one.
};

/// Unwrapped turn field on the open angular chart.
struct TurnField {
    Array field;  ///< Field in turns.
    Array mask; ///< turns and binary support in ZYX order
};

/// Read the turn options of a recipe.
TurnOptions parse_turn(const Json& input);
/// Isosurface level of turn turn_index: k + phase + side offset.
double turn_level(double turn_index, const TurnOptions& options);
/// Unwrap the field into turns and exclude the core and the cut.
TurnField derive_turn_field(Array field, Array mask, const Geometry& geometry,
                            double sheet_step, const TurnOptions& options);
/// Extract the open mesh of one turn.
Mesh extract_turn(const Array& field, const Array& mask, const Geometry& geometry,
                  double sheet_step, double turn_index, const TurnOptions& options);

struct SpiralOptions;
/// Check that the cut and the projection grid are compatible.
void validate_cut_geometry(const Shape& shape, const Geometry& geometry,
                           const TurnOptions& options, const SpiralOptions& projection);
/// The last columns at k-h and the first columns at k share a signed chart.
/// Pass distinct grids. Recovery fills gaps in place and returns the total
/// number of newly supported projected grid nodes. Tolerance uses micrometres.
std::size_t recover_turn_cut(Grid& tail, Grid& head, const Array& field, const Array& mask,
                             const Geometry& geometry, double step, double head_k,
                             const TurnOptions& options, const SpiralOptions& projection,
                             double tolerance_um);
/// Fill gaps at the head and tail of a turn from its neighbours. Returns the newly supported nodes.
std::size_t recover_turn_neighbors(Grid& grid, const Array& field, const Array& mask,
                                   const Geometry& geometry, double step, double k,
                                   const TurnOptions& options, const SpiralOptions& projection,
                                   double tolerance_um, bool recover_head, bool recover_tail);

} // namespace wf::flow
