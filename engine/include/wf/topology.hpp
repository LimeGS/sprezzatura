#pragma once
/// @file
/// @brief Local charts and transverse profiles of a probability map.
///
/// Guide: docs/guides/surfaces/native-topology.md
#include "wf/workflow.hpp"

#include <cstdint>
#include <map>
#include <optional>

/// Geometry charts, curve segments and transverse profile relations.
namespace wf::flow::topology {
/// Chart label. -1 means no chart.
using Label=std::int64_t;
/// Borrowed binary mask, one byte per node or point.
using Mask=std::span<const std::uint8_t>;
/// Two indices, for example a half-open range.
using Pair=std::array<std::size_t,2>;

/// The one-node halo only fills observed, unclaimed nodes with one neighbour label.
std::vector<Label> chart_domains(Shape shape,std::span<const Label> labels,Mask observed={});
/// Geometry charts of a probability map, from geometry_charts.
struct Charts {
    std::vector<Label> domains;                ///< Chart ID per node, ZYX. -1 means no chart.
    std::size_t chart_count{};                 ///< Number of charts.
    std::size_t material_nodes{};              ///< Nodes counted as material.
    std::size_t unresolved_material_nodes{};   ///< Material nodes without a chart.
    std::size_t eligible_nodes{};              ///< Nodes eligible for a chart.
    std::size_t interpolation_domain_nodes{};  ///< Nodes in the interpolation domain.
    std::size_t interpolation_halo_nodes{};    ///< Nodes that the one-node halo claimed.
    std::size_t candidate_edges{};             ///< Edges considered for joining nodes.
    std::size_t cut_edges{};                   ///< Edges cut by direction or patch limits.
    double patch_size_mm{};                    ///< Physical patch size in millimetres.
    /// Declared meaning of the charts.
    static constexpr auto authority="prediction_geometry_not_winding_identity";
};
/// Build geometry charts from material probability and tangent directors.
Charts geometry_charts(const Array& probability,const Array& directors,Vec spacing_mm,
                       Mask support={},double patch_size_mm=5);

/// Return half-open index ranges. Exclude singletons and unknown samples.
std::vector<Pair> split_segments(std::span<const Vec> points,Mask valid={},
                                 std::span<const Label> charts={},Mask break_before={});
/// Equally spaced samples of a segment.
struct Samples {
    std::vector<Vec> points;          ///< Sample positions in voxel coordinates.
    std::vector<double> weights_mm;   ///< Trapezoidal weight of each sample in millimetres.
};
/// Resample a segment at pitch_mm. voxel_mm converts coordinate units to millimetres.
Samples sample_segment(std::span<const Vec> points,double voxel_mm,double pitch_mm=0.15);
/// Offset difference observed between two charts.
struct Transition {
    Label from;         ///< Source chart.
    Label to;           ///< Target chart.
    double difference;  ///< Offset of to minus offset of from.
};
/// Offset per chart: zero for the first chart of each connected group. Contradictory cycles throw.
std::map<Label,double> chart_offsets(std::span<const Transition> transitions,double tolerance=1e-8);

/// A rejected peak pair of a profile.
struct Ambiguous {
    Pair indices;   ///< Sample indices of the two peaks.
    double gap_mm;  ///< Distance between the peaks in millimetres.
    /// Why the pair was rejected.
    static constexpr auto reason="faces_delamination_unknown_or_unresolved_gap";
};
/// Peak pairs of one transverse profile, from profile_relations.
struct Profiles {
    std::vector<Pair> accepted;         ///< Accepted peak pairs as sample indices.
    std::vector<Ambiguous> ambiguous;   ///< Rejected peak pairs.
    std::size_t roundoff_clipped{};     ///< Probabilities clipped into [0, 1] after roundoff.
    /// Declared meaning of the relations.
    static constexpr auto authority="prediction_geometry_not_physical_truth";
};
/// Find accepted and rejected peak pairs along one transverse profile.
Profiles profile_relations(std::span<const double> offsets_mm,std::span<const double> probability,
                           double min_gap_mm=0.12,double max_gap_mm=0.30);
/// An ordered transverse relation between two sheets.
struct Relation {
    Vec a_xyz;                         ///< Lower endpoint in source voxels, XYZ.
    Vec b_xyz;                         ///< Upper endpoint in source voxels, XYZ.
    double physical_gap_mm;            ///< Gap between the peaks in millimetres.
    std::size_t source_profile_node;   ///< Flat ZYX node where the profile started.
    static constexpr auto authority=Profiles::authority;  ///< Declared meaning of the relation.
    /// Declared source of the order.
    static constexpr auto order_authority="declared_reference_prior_not_truth";
    static constexpr double min_difference_sheets=0.5;    ///< Minimum separation in sheets.
};
/// Result of build_transversal_inventory.
struct Inventory {
    std::vector<Relation> relations;    ///< Relations whose order the reference resolves.
    std::size_t ambiguous_profiles{};   ///< Rejected peak pairs (historical name).
    std::size_t unresolved_order{};     ///< Accepted gaps without a resolved order.
    std::size_t sampled_profiles{};     ///< Profiles sampled.
    double profile_step_mm{};           ///< Step along each profile in millimetres.
    std::uint64_t seed{};               ///< Seed of the profile sampling.
    /// Declared scope of the inventory.
    static constexpr auto scope="native_prediction_profile_hypotheses";
};
/// Origin, spacing and returned endpoints are in source voxels, in XYZ order.
Inventory build_transversal_inventory(const Array& probability,const Array& directors,
        Vec origin,Vec spacing,double voxel_mm,const Array* reference=nullptr,
        std::size_t max_profiles=2000,std::uint64_t seed=20261012,Mask support={},
        std::optional<double> profile_step_mm={});
} // namespace wf::flow::topology

namespace wf::flow {
/// Run the field-topology command: write charts.npy and TOPOLOGY.json to output.
std::string field_topology(const Path& config,const Path& output);
} // namespace wf::flow
