#pragma once
#include "wf/grid.hpp"
#include "wf/solve.hpp"
#include <cstdint>

namespace wf::flow {

// Support and charts borrow flat ZYX arrays for the duration of a call.
// Coordinate units are those of the supplied physical grid.
struct CoherenceGrid {
    PhysicalGrid grid;
    std::span<const bool> support{};
    std::span<const std::int64_t> charts{};
};
struct FibreTrace {
    std::uint64_t fibre_id;
    std::vector<Vec> points_xyz;
    std::vector<bool> break_before{};
};
struct SeparationRelation {
    Vec a_xyz, b_xyz;
    double min_difference_sheets;
    std::string authority, order_authority;
};
struct CoherenceRows {
    std::size_t nodes=0;
    std::vector<Row> rows;
    std::vector<std::int64_t> groups;
    double trace() const;
};
struct TraceMatch {
    double trace_before, trace_after, scale;
};
struct FibreAudit {
    std::vector<std::uint64_t> fibre_ids, pair_fibre_ids;
    std::size_t segments=0, pair_rows=0, samples=0, unsupported_samples=0,
                unsupported_input_points=0, unusable_fibres=0;
    double pitch_mm=0, pair_weight=0, trace_budget=0;
    TraceMatch pair_trace_normalization{};
    Vec max_sample_xyz{};
    std::vector<Vec> a_xyz, b_xyz;
};
struct CompiledFibres {
    CoherenceRows pair, consensus;
    FibreAudit audit;
};

// A negative label denotes an invalid sample. Edge i ends at point i.
std::vector<std::int64_t> observed_points(std::span<const Vec> points,const CoherenceGrid& grid);
std::vector<bool> observed_edges(std::span<const Vec> points,const CoherenceGrid& grid);
std::vector<NodePair> sample_arclength_pairs(std::span<const double> distances_mm,std::uint64_t fibre_id);
CoherenceRows nodal_pair_constraints(std::span<const Vec> a,std::span<const Vec> b,
                                      const PhysicalGrid& grid,double weight);
// Replace weights only after a successful trace calculation.
TraceMatch match_trace(CoherenceRows& rows,double target_trace);
CompiledFibres compile_fibres(std::span<const FibreTrace> fibres,const CoherenceGrid& grid,
                               double voxel_mm,double pitch_mm=.15,double pair_weight=.1);
CoherenceRows compile_separation(std::span<const SeparationRelation> relations,
                                 const CoherenceGrid& grid,double sheet_step,double weight=1);
// Pack one observation family and optional lower bounds for solve_relations.
Constraints coherence_constraints(const CoherenceRows& observations,const CoherenceRows& lower={});
}
