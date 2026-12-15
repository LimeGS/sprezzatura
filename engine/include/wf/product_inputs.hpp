#pragma once
/// @file
/// @brief Prepare product inputs: geometry, levels, mesh summaries and fibre pairs.
///
/// Guide: docs/guides/surfaces/native-product-inputs.md
#include "wf/grid.hpp"
#include "wf/json.hpp"

namespace wf::flow {

/// Coordinates use XYZ micrometres. Array shapes and ROI bounds use ZYX.
struct LasagnaInputGeometry {
    Shape shape_zyx;  ///< Sampled array shape, ZYX.
    Shape source_start_zyx;  ///< First source voxel of the ROI, ZYX.
    Shape roi_offset_zyx;  ///< ROI offset in the sampled grid, ZYX.
    Vec spacing_xyz;  ///< Sampled spacing in micrometres, XYZ.
    std::size_t stride;  ///< Sampling stride in source voxels.
};
/// Build the input geometry of a sampled ROI.
LasagnaInputGeometry input_geometry(Shape source, Shape roi_lo, Shape sampled_shape,
                                    std::size_t stride, Vec sampled_spacing);
/// Return false if the metadata lacks a multiscale declaration. Reject a
/// declaration that conflicts with the selected channel or base frame.
bool check_ome(const Json& attributes,std::string_view selected,std::size_t scale,
               const Geometry& base);
/// Layer offsets in micrometres that cover thickness_um at pitch_um.
std::vector<double> layer_offsets(double thickness_um,double pitch_um);
/// Field levels chosen by select_levels.
struct LevelSelection {
    std::vector<double> levels;  ///< Selected levels.
    double concentration;  ///< Circular concentration of the weighted phase, in [0, 1].
};
/// Choose levels from the weighted phase of the supported field, or use explicit_levels.
LevelSelection select_levels(const Array& field,const Array& supported,const Array& phase_weights,
                             std::span<const double> explicit_levels={});

/// Topology summary of a level mesh.
struct MeshSummary {
    std::size_t vertices=0;  ///< Vertices.
    std::size_t faces=0;  ///< Faces.
    std::size_t components=0;  ///< Connected components.
    std::size_t boundary_edges=0;  ///< Edges with one face.
    std::size_t nonmanifold_edges=0;  ///< Edges with more than two faces.
    std::size_t inconsistent_edges=0;  ///< Edges whose two faces have opposite orientation.
    std::size_t duplicate_faces=0;  ///< Repeated faces.
    double area_world2=0;  ///< Total area in squared world units.
};
/// Count the topology defects of a level mesh.
MeshSummary summarize_mesh(const Mesh& level);

/// Two endpoints of a pair, XYZ.
using EndpointPair=std::array<Vec,2>;
/// Cumulative length starts at zero. Scale each edge before accumulation.
std::vector<double> curve_arclength(std::span<const Vec> points,double scale=1);
/// Closed bounds and pitch use the input XYZ units. Keep one series per
/// retained edge, or return its ordered adjacent pairs without bridging gaps.
std::vector<std::vector<Vec>> spline_samples(std::span<const Vec> points,Vec low,Vec high,
                                             double pitch,std::size_t max_pairs=1U<<20);
/// Ordered adjacent pairs of the spline samples, without bridging gaps.
std::vector<EndpointPair> spline_pairs(std::span<const Vec> points,Vec low,Vec high,
                                       double pitch,std::size_t max_pairs=1U<<20);
/// Historical spline support uses voxel XYZ on a flat ZYX mask. Return
/// half-open ranges of original points after dropping unsupported edges.
std::vector<NodePair> supported_pieces(std::span<const Vec> points,Shape shape,
                                       std::span<const bool> support,std::size_t max_probes=1U<<24);
/// Input is one ordered polyline. Lag is arclength in the same units as XYZ.
std::vector<EndpointPair> chain_pairs(std::span<const Vec> points,double lag,double stride_fraction=.5);

/// Import the immutable historical posting lists. The caller pins PAIRS.json.
/// candidates returns a conservative superset for the requested grid box.
class LongPairs {
    Shape shape_{}, buckets_{};
    std::size_t width_=0;
    std::vector<EndpointPair> pairs_;
    std::vector<std::size_t> keys_;
    std::vector<std::size_t> starts_;
    std::vector<std::size_t> rows_;
public:
    /// Open the posting lists under root after checking the manifest digest.
    LongPairs(const Path& root,const PhysicalGrid& grid,std::string_view manifest_sha256);
    /// Pair IDs that may intersect the grid box [lo, hi).
    std::vector<std::size_t> candidates(Shape lo,Shape hi) const;
    /// Read the pairs with the given IDs.
    std::vector<EndpointPair> read(std::span<const std::size_t> ids) const;
};

/// Tick coordinates of one historical piece.
struct PieceTrace {
    Array nodes_tick_z;  ///< Z tick of each node.
    Array cells_tick_z_index;  ///< Z tick index of each cell.
};
/// Verify the manifest and pinned geometry payloads. This is a read-only
/// trace importer. It does not attest historical SQLite mesh databases.
Json open_pieces(const Path& root,std::string_view manifest_sha256);
/// Read the trace of one piece after checking the manifest digest.
PieceTrace piece_trace(const Path& root,std::string_view name,std::string_view manifest_sha256);
}
