#pragma once

#include "wf/workflow.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <vector>

namespace wf::flow {

struct QualResult {
    std::size_t curves{}, seeds{};
    Array nodes, coefficients, weights;
};

// The acquisition grid must fit 256^3 source nodes in total and contain
// at least two complete pooling cells on each axis (factor 2 or 4).
bool qual_grid_supported(Shape shape, int downsample) noexcept;

// V, H probabilities on the observation grid in [2,Z,Y,X] order.
// Each output row compares two trilinear field samples along a validated fibre.
// Targets default to zero and the rows do not belong to consensus groups.
// Supply finite nonnegative pair weights. Empty support returns zero rows.
// Exceeding 1,048,576 pairs throws without returning a partial constraint set.
QualResult qual_constraints(const Array& probability, const Geometry& geometry,
                            double weight = 3., int downsample = 2);

// Trace the original, validity-masked probability channels on map_grid.
// Clip validated physical segments to the field and build stencils there.
// Seed and curve counts describe the whole input, before clipping.
QualResult qual_constraints(const Array& probability, const Geometry& map_grid,
                            Shape field_shape, const Geometry& field_grid,
                            double weight = 3., int downsample = 2);

// Sheet lock: cut every traced fibre where it may have changed sheet.
// The sheet normal comes from the two probability channels alone. No field,
// surface model or other product is an input. Disabled by default.
struct SheetLock {
    bool enabled = false;
    // Normal: cross product of the dominant V and H directions and the main
    // axis of the slab tensor of V-H must agree. Lengths are tracing cells.
    double slab_sigma = 3., signed_sigma = .5, agree_degrees = 20.;
    double slab_ratio = 2., cross_min = .6, family_weight = .01;
    // One normal per normal_step tracing cells on each axis (1 to 8).
    int normal_step = 2;
    // Path rules, applied before a raw path marks coverage.
    double off_plane_degrees = 20., drift_limit = 1.;
    int drift_window = 12, drop = 4, min_points = 8;
    // Start no trace at a seed without a normal.
    bool seed_normal = true;
    // Neighbour consensus, in the physical unit of the geometry (micrometres).
    bool consensus = true;
    double radius = 250., layer = 150., shift = 35., drop_length = 100.;
    double sample = 35., min_length = 150., agreement = 2./3.;
    std::array<double,2> windows{300., 600.};
    int min_neighbours = 3;
};

struct QualCurve {
    int family{};             // 0 vertical, 1 horizontal
    std::vector<Vec> points;  // physical XYZ
};

struct QualCurves {
    std::vector<QualCurve> curves;
    std::size_t seeds{};
    // Removed stretches by rule: no normal, off plane, drift along the normal,
    // and neighbour consensus. All are zero when the lock is disabled.
    std::size_t no_normal{}, off_plane{}, drift{}, consensus{};
    // Seeds that started no trace because they have no normal (seed_normal).
    std::size_t skipped_seeds{};
    // Share of tracing cells with both families nearby that received a normal.
    double normal_coverage{};
};

// Trace both channels and return the validated curves instead of field rows.
// The grid limits of qual_constraints apply. `workers` (1 to 64) sets the
// threads that prepare the lattices and trace the two families. The curves
// and their order do not depend on it.
QualCurves qual_curves(const Array& probability, const Geometry& geometry,
                       int downsample = 2, const SheetLock& lock = {},
                       std::size_t workers = 1);
// Traces one block that already lies on the tracing lattice. The two maps hold
// lattice[0]*lattice[1]*lattice[2] bytes in ZYX order, as the pooling kernel
// writes them. The geometry locates the first acquisition sample of the block.
// The optional acquisition maps hold the uint8 probabilities at the source
// pitch, downsample times as many samples per axis. With them each segment
// passes the family check on both lattices, as in qual_curves. Without them
// the check uses the tracing lattice only.
QualCurves qual_lattice_curves(const std::uint8_t* vertical, const std::uint8_t* horizontal,
                               Shape lattice, const Geometry& source, int downsample = 2,
                               const SheetLock& lock = {}, std::size_t workers = 1,
                               const std::uint8_t* source_vertical = nullptr,
                               const std::uint8_t* source_horizontal = nullptr);

// qual_constraints with the sheet lock and worker threads. A disabled lock
// gives the same rows as the overload without it, for any worker count.
QualResult qual_constraints(const Array& probability, const Geometry& map_grid,
                            Shape field_shape, const Geometry& field_grid,
                            double weight, int downsample, const SheetLock& lock,
                            std::size_t workers = 1);

// Cut curves where at least `agreement` of `min_neighbours` or more same-family
// neighbours shift by more than `shift` along the sheet normal, in one direction,
// within one of the windows. normal(point, out) returns false without a normal.
// Works on any curves in one physical frame, including an imported AFV.
std::vector<QualCurve> sheet_neighbour_cut(std::vector<QualCurve> curves,
    const std::function<bool(const Vec&, Vec&)>& normal, const SheetLock& lock,
    std::size_t* cuts = nullptr);

} // namespace wf::flow
