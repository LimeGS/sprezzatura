#pragma once
/// @file
/// @brief Qual fibre constraints for a local volume.
///
/// Guide: docs/guides/field/native-qual-workflow.md

#include "wf/workflow.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <vector>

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

/// Sheet lock: cut every traced fibre where it may have changed sheet.
/// The sheet normal comes from the two probability channels alone. No field,
/// surface model or other product is an input. Disabled by default.
struct SheetLock {
    bool enabled = false;  ///< Apply the lock.
    // Normal: cross product of the dominant V and H directions and the main
    // axis of the slab tensor of V-H must agree. Lengths are tracing cells.
    double slab_sigma = 3.;      ///< Smoothing of the V-H slab tensor, tracing cells.
    double signed_sigma = .5;    ///< Smoothing of the signed V-H difference, tracing cells.
    double agree_degrees = 20.;  ///< Largest angle between the two normal estimates.
    double slab_ratio = 2.;      ///< Least ratio of the slab tensor's main to next eigenvalue.
    double cross_min = .6;       ///< Least norm of the V by H direction cross product.
    double family_weight = .01;  ///< Least local weight of each family for a normal.
    int normal_step = 2;  ///< One normal per this many tracing cells on each axis (1 to 8).
    // Path rules, applied before a raw path marks coverage.
    double off_plane_degrees = 20.;  ///< Largest angle of a step out of the sheet plane.
    double drift_limit = 1.;  ///< Largest drift along the normal within a window, tracing cells.
    int drift_window = 12;    ///< Points in the drift window.
    int drop = 4;             ///< Points removed on each side of a cut.
    int min_points = 8;       ///< Least points of a kept stretch.
    bool seed_normal = true;  ///< Start no trace at a seed without a normal.
    // Neighbour consensus, in the physical unit of the geometry (micrometres).
    bool consensus = true;     ///< Apply the neighbour consensus cut.
    double radius = 250.;      ///< Search radius of neighbours.
    double layer = 150.;       ///< Largest distance along the normal of a neighbour.
    double shift = 35.;        ///< Shift along the normal that counts as a sheet change.
    double drop_length = 100.; ///< Length removed around a consensus cut.
    double sample = 35.;       ///< Spacing of the consensus samples along a curve.
    double min_length = 150.;  ///< Least length of a kept stretch.
    double agreement = 2./3.;  ///< Least share of neighbours that must agree on a shift.
    std::array<double,2> windows{300., 600.};  ///< Lengths of the shift windows along a curve.
    int min_neighbours = 3;    ///< Least neighbours for a consensus decision.
};

/// One traced fibre.
struct QualCurve {
    int family{};             ///< 0 vertical, 1 horizontal.
    std::vector<Vec> points;  ///< Physical XYZ points.
};

/// Validated curves and the lock's counters.
struct QualCurves {
    std::vector<QualCurve> curves;  ///< Kept curves.
    std::size_t seeds{};            ///< Seeds tried.
    // Removed stretches by rule: no normal, off plane, drift along the normal,
    // and neighbour consensus. All are zero when the lock is disabled.
    std::size_t no_normal{};  ///< Stretches removed for lack of a normal.
    std::size_t off_plane{};  ///< Stretches removed off the sheet plane.
    std::size_t drift{};      ///< Stretches removed for drift along the normal.
    std::size_t consensus{};  ///< Stretches removed by neighbour consensus.
    std::size_t skipped_seeds{};  ///< Seeds that started no trace for lack of a normal.
    double normal_coverage{};  ///< Share of tracing cells with both families nearby that got a normal.
};

/// Trace both channels and return the validated curves instead of field rows.
/// The grid limits of qual_constraints apply. `workers` (1 to 64) sets the
/// threads that prepare the lattices and trace the two families. The curves
/// and their order do not depend on it.
QualCurves qual_curves(const Array& probability, const Geometry& geometry,
                       int downsample = 2, const SheetLock& lock = {},
                       std::size_t workers = 1);
/// Traces one block that already lies on the tracing lattice. The two maps hold
/// lattice[0]*lattice[1]*lattice[2] bytes in ZYX order, as the pooling kernel
/// writes them. The geometry locates the first acquisition sample of the block.
/// The optional acquisition maps hold the uint8 probabilities at the source
/// pitch, downsample times as many samples per axis. With them each segment
/// passes the family check on both lattices, as in qual_curves. Without them
/// the check uses the tracing lattice only.
QualCurves qual_lattice_curves(const std::uint8_t* vertical, const std::uint8_t* horizontal,
                               Shape lattice, const Geometry& source, int downsample = 2,
                               const SheetLock& lock = {}, std::size_t workers = 1,
                               const std::uint8_t* source_vertical = nullptr,
                               const std::uint8_t* source_horizontal = nullptr);

/// qual_constraints with the sheet lock and worker threads. A disabled lock
/// gives the same rows as the overload without it, for any worker count.
QualResult qual_constraints(const Array& probability, const Geometry& map_grid,
                            Shape field_shape, const Geometry& field_grid,
                            double weight, int downsample, const SheetLock& lock,
                            std::size_t workers = 1);

/// Cut curves where at least `agreement` of `min_neighbours` or more same-family
/// neighbours shift by more than `shift` along the sheet normal, in one direction,
/// within one of the windows. normal(point, out) returns false without a normal.
/// Works on any curves in one physical frame, including an imported AFV.
std::vector<QualCurve> sheet_neighbour_cut(std::vector<QualCurve> curves,
    const std::function<bool(const Vec&, Vec&)>& normal, const SheetLock& lock,
    std::size_t* cuts = nullptr);

} // namespace wf::flow
