#pragma once
#include "wf/grid.hpp"
#include "wf/json.hpp"

namespace wf::flow {

// Coordinates use XYZ micrometres. Array shapes and ROI bounds use ZYX.
struct LasagnaInputGeometry {
    Shape shape_zyx, source_start_zyx, roi_offset_zyx;
    Vec spacing_xyz;
    std::size_t stride;
};
LasagnaInputGeometry input_geometry(Shape source, Shape roi_lo, Shape sampled_shape,
                                    std::size_t stride, Vec sampled_spacing);
// Return false if the metadata lacks a multiscale declaration. Reject a
// declaration that conflicts with the selected channel or base frame.
bool check_ome(const Json& attributes,std::string_view selected,std::size_t scale,
               const Geometry& base);
std::vector<double> layer_offsets(double thickness_um,double pitch_um);
struct LevelSelection {
    std::vector<double> levels;
    double concentration;
};
LevelSelection select_levels(const Array& field,const Array& supported,const Array& phase_weights,
                             std::span<const double> explicit_levels={});

struct MeshSummary {
    std::size_t vertices=0, faces=0, components=0, boundary_edges=0;
    std::size_t nonmanifold_edges=0, inconsistent_edges=0, duplicate_faces=0;
    double area_world2=0;
};
MeshSummary summarize_mesh(const Mesh& level);

using EndpointPair=std::array<Vec,2>;
// Cumulative length starts at zero. Scale each edge before accumulation.
std::vector<double> curve_arclength(std::span<const Vec> points,double scale=1);
// Closed bounds and pitch use the input XYZ units. Keep one series per
// retained edge, or return its ordered adjacent pairs without bridging gaps.
std::vector<std::vector<Vec>> spline_samples(std::span<const Vec> points,Vec low,Vec high,
                                             double pitch,std::size_t max_pairs=1U<<20);
std::vector<EndpointPair> spline_pairs(std::span<const Vec> points,Vec low,Vec high,
                                       double pitch,std::size_t max_pairs=1U<<20);
// Historical spline support uses voxel XYZ on a flat ZYX mask. Return
// half-open ranges of original points after dropping unsupported edges.
std::vector<NodePair> supported_pieces(std::span<const Vec> points,Shape shape,
                                       std::span<const bool> support,std::size_t max_probes=1U<<24);
// Input is one ordered polyline. Lag is arclength in the same units as XYZ.
std::vector<EndpointPair> chain_pairs(std::span<const Vec> points,double lag,double stride_fraction=.5);

// Import the immutable historical posting lists. The caller pins PAIRS.json.
// candidates returns a conservative superset for the requested grid box.
class LongPairs {
    Shape shape_{}, buckets_{};
    std::size_t width_=0;
    std::vector<EndpointPair> pairs_;
    std::vector<std::size_t> keys_, starts_, rows_;
public:
    LongPairs(const Path& root,const PhysicalGrid& grid,std::string_view manifest_sha256);
    std::vector<std::size_t> candidates(Shape lo,Shape hi) const;
    std::vector<EndpointPair> read(std::span<const std::size_t> ids) const;
};

struct PieceTrace {
    Array nodes_tick_z, cells_tick_z_index;
};
// Verify the manifest and pinned geometry payloads. This is a read-only
// trace importer. It does not attest historical SQLite mesh databases.
Json open_pieces(const Path& root,std::string_view manifest_sha256);
PieceTrace piece_trace(const Path& root,std::string_view name,std::string_view manifest_sha256);
}
