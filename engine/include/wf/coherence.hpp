#pragma once
/// @file
/// @brief Compile fibre and separation constraints.
///
/// Guide: docs/guides/field/native-coherence.md
#include "wf/grid.hpp"
#include "wf/solve.hpp"
#include <cstdint>

namespace wf::flow {

/// Support and charts borrow flat ZYX arrays for the duration of a call.
/// Coordinate units are those of the supplied physical grid.
struct CoherenceGrid {
    PhysicalGrid grid;  ///< Physical grid of the field.
    std::span<const bool> support{};  ///< Optional support, one flag per node.
    std::span<const std::int64_t> charts{};  ///< Optional chart label per node.
};
/// One observed fibre polyline.
struct FibreTrace {
    std::uint64_t fibre_id;  ///< Fibre ID. It seeds pair selection.
    std::vector<Vec> points_xyz;  ///< Points in physical XYZ.
    std::vector<bool> break_before{};  ///< break_before[i] starts a new segment at point i. Empty means no breaks.
};
/// Directed minimum separation: field(b) - field(a) >= min_difference_sheets * sheet_step.
struct SeparationRelation {
    Vec a_xyz;  ///< First point, XYZ.
    Vec b_xyz;  ///< Second point, XYZ.
    double min_difference_sheets;  ///< Positive minimum difference in sheets.
    std::string authority;  ///< Declared source of the relation.
    std::string order_authority;  ///< Declared source of the order.
};
/// Sparse rows that a coherence compiler produced.
struct CoherenceRows {
    std::size_t nodes=0;  ///< Number of field nodes.
    std::vector<Row> rows;  ///< Observation rows.
    std::vector<std::int64_t> groups;  ///< Consensus group of each row. -1 is absolute.
    /// Trace of the normal matrix of the rows.
    double trace() const;
};
/// Result of match_trace.
struct TraceMatch {
    double trace_before;  ///< Trace before scaling.
    double trace_after;  ///< Trace after scaling.
    double scale;  ///< Applied weight scale.
};
/// Audit of a fibre compilation.
struct FibreAudit {
    std::vector<std::uint64_t> fibre_ids;  ///< Retained fibre IDs.
    std::vector<std::uint64_t> pair_fibre_ids;  ///< Fibre ID of each pair row.
    std::size_t segments=0;                  ///< Usable segments.
    std::size_t pair_rows=0;                 ///< Pair rows emitted.
    std::size_t samples=0;                   ///< Resampled points.
    std::size_t unsupported_samples=0;       ///< Resampled points outside support.
    std::size_t unsupported_input_points=0;  ///< Input points outside support.
    std::size_t unusable_fibres=0;           ///< Fibres with no usable segment.
    double pitch_mm=0;  ///< Sampling pitch in millimetres.
    double pair_weight=0;  ///< Initial pair weight.
    double trace_budget=0;  ///< Trace that the pair rows were matched to.
    TraceMatch pair_trace_normalization{};  ///< Trace normalization of the pair rows.
    Vec max_sample_xyz{};  ///< Largest sample coordinate, XYZ.
    std::vector<Vec> a_xyz;  ///< First endpoint of each pair, XYZ.
    std::vector<Vec> b_xyz;  ///< Second endpoint of each pair, XYZ.
};
/// Both compiled forms of a fibre set. Use one of them.
struct CompiledFibres {
    CoherenceRows pair;  ///< Up to eight pairs per segment.
    CoherenceRows consensus;  ///< One observation per sample with a common offset per segment.
    FibreAudit audit;  ///< Audit of the compilation.
};

/// A negative label denotes an invalid sample. Edge i ends at point i.
std::vector<std::int64_t> observed_points(std::span<const Vec> points,const CoherenceGrid& grid);
/// Edge i is observed when the segment ending at point i stays in support and in one chart.
std::vector<bool> observed_edges(std::span<const Vec> points,const CoherenceGrid& grid);
/// Choose pair endpoints along a fibre from its arclength distances. fibre_id seeds the choice.
std::vector<NodePair> sample_arclength_pairs(std::span<const double> distances_mm,std::uint64_t fibre_id);
/// Nearest-node pair rows between matching points of a and b.
CoherenceRows nodal_pair_constraints(std::span<const Vec> a,std::span<const Vec> b,
                                      const PhysicalGrid& grid,double weight);
/// Replace weights only after a successful trace calculation.
TraceMatch match_trace(CoherenceRows& rows,double target_trace);
/// Compile fibres into pair and consensus rows. voxel_mm converts coordinate units to millimetres.
CompiledFibres compile_fibres(std::span<const FibreTrace> fibres,const CoherenceGrid& grid,
                               double voxel_mm,double pitch_mm=.15,double pair_weight=.1);
/// Compile directed separations into lower-bound rows. Directed cycles fail.
CoherenceRows compile_separation(std::span<const SeparationRelation> relations,
                                 const CoherenceGrid& grid,double sheet_step,double weight=1);
/// Pack one observation family and optional lower bounds for solve_relations.
Constraints coherence_constraints(const CoherenceRows& observations,const CoherenceRows& lower={});
}
