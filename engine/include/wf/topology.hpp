#pragma once
#include "wf/workflow.hpp"

#include <cstdint>
#include <map>
#include <optional>

namespace wf::flow::topology {
using Label=std::int64_t;
using Mask=std::span<const std::uint8_t>;
using Pair=std::array<std::size_t,2>;

// The one-node halo only fills observed, unclaimed nodes with one neighbour label.
std::vector<Label> chart_domains(Shape shape,std::span<const Label> labels,Mask observed={});
struct Charts {
    std::vector<Label> domains;
    std::size_t chart_count{},material_nodes{},unresolved_material_nodes{},eligible_nodes{},
                interpolation_domain_nodes{},interpolation_halo_nodes{},candidate_edges{},cut_edges{};
    double patch_size_mm{};
    static constexpr auto authority="prediction_geometry_not_winding_identity";
};
Charts geometry_charts(const Array& probability,const Array& directors,Vec spacing_mm,
                       Mask support={},double patch_size_mm=5);

// Return half-open index ranges. Exclude singletons and unknown samples.
std::vector<Pair> split_segments(std::span<const Vec> points,Mask valid={},
                                 std::span<const Label> charts={},Mask break_before={});
struct Samples { std::vector<Vec> points; std::vector<double> weights_mm; };
Samples sample_segment(std::span<const Vec> points,double voxel_mm,double pitch_mm=0.15);
struct Transition { Label from,to; double difference; };
std::map<Label,double> chart_offsets(std::span<const Transition> transitions,double tolerance=1e-8);

struct Ambiguous {
    Pair indices;
    double gap_mm;
    static constexpr auto reason="faces_delamination_unknown_or_unresolved_gap";
};
struct Profiles {
    std::vector<Pair> accepted;
    std::vector<Ambiguous> ambiguous;
    std::size_t roundoff_clipped{};
    static constexpr auto authority="prediction_geometry_not_physical_truth";
};
Profiles profile_relations(std::span<const double> offsets_mm,std::span<const double> probability,
                           double min_gap_mm=0.12,double max_gap_mm=0.30);
struct Relation {
    Vec a_xyz,b_xyz;
    double physical_gap_mm;
    std::size_t source_profile_node;
    static constexpr auto authority=Profiles::authority;
    static constexpr auto order_authority="declared_reference_prior_not_truth";
    static constexpr double min_difference_sheets=0.5;
};
struct Inventory {
    std::vector<Relation> relations;
    std::size_t ambiguous_profiles{},unresolved_order{},sampled_profiles{};
    double profile_step_mm{};
    std::uint64_t seed{};
    static constexpr auto scope="native_prediction_profile_hypotheses";
};
// Origin, spacing and returned endpoints are in source voxels, in XYZ order.
Inventory build_transversal_inventory(const Array& probability,const Array& directors,
        Vec origin,Vec spacing,double voxel_mm,const Array* reference=nullptr,
        std::size_t max_profiles=2000,std::uint64_t seed=20261012,Mask support={},
        std::optional<double> profile_step_mm={});
} // namespace wf::flow::topology

namespace wf::flow {
std::string field_topology(const Path& config,const Path& output);
} // namespace wf::flow
