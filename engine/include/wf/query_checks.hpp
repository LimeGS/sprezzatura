#pragma once
/// @file
/// @brief Check a guide projection or query winding tiles.
///
/// Guide: docs/guides/surfaces/native-query-checks.md

#include "wf/guide.hpp"

#include <functional>
#include <optional>

namespace wf::flow {

/// Closed interval [low, high].
struct Interval {
    double low;  ///< Lower bound.
    double high;  ///< Upper bound.
};

/// Trilinear residual on a segment within one cell. Corner and endpoint
/// coordinates follow ZYX storage order, with X changing fastest.
Interval segment_value_interval(const std::array<double,8>& values,
                                const std::array<Interval,3>& start_zyx,
                                const std::array<Interval,3>& end_zyx,
                                double t, double level);

/// One sampled guide ray of a projection precheck.
struct ProjectionSample {
    std::size_t row;  ///< Guide row.
    std::size_t column;  ///< Guide column.
    double exit_distance_um;  ///< Distance at which the ray leaves the search radius, in micrometres.
    Vec origin_um;  ///< Ray origin in micrometres, XYZ.
    Vec direction;  ///< Unit ray direction, XYZ.
    GuideRay result;  ///< Projection result of the ray.
};
/// Result of precheck_projection.
struct ProjectionPrecheck {
    std::size_t visible_nodes=0;  ///< Reader-visible guide nodes.
    std::size_t uv_windows=0;  ///< UV windows checked.
    std::size_t selected_nodes=0;  ///< Nodes selected for rays.
    double radius_um=0;  ///< Search radius in micrometres.
    double tolerance_um=0;  ///< Projection tolerance in micrometres.
    std::vector<ProjectionSample> samples;  ///< Sampled rays.
    /// Index in samples. An absent witness never certifies the full grid.
    std::optional<std::size_t> failure;
};
/// Supply the sampled, unprojected guide. A mask value of one marks a
/// reader-visible node belonging to at least one complete UV cell.
ProjectionPrecheck precheck_projection(const Array& field, const Array& mask,
    const Geometry& geometry, const Grid& guide, std::size_t stride, double level,
    std::size_t tile_pixels=256, const std::function<bool()>& stop={});

/// Placement of one winding tile.
struct TileRegion {
    Geometry geometry;  ///< Tile grid placement.
    Shape shape_zyx;  ///< Tile shape, ZYX.
    int sign;  ///< Phase sign of the tile, 1 or -1.
};
/// Phase-aligned arrays of one winding tile.
struct TilePayload {
    Array probability;  ///< Surface probability.
    Array normal_xyz;  ///< Unit normal, XYZ.
    Array phase;  ///< Winding phase.
    Array embedding{};     ///< Optional AFV embedding.
    Array feather{};       ///< Optional feather weights.
    Array gradient_xyz{};  ///< Optional phase gradient, XYZ.
};
/// A tile that a query matched.
struct TileMatch {
    std::size_t index;  ///< Original tile ID.
    TileRegion region;  ///< Tile placement.
    TilePayload data;  ///< Oriented tile arrays.
};
/// Metadata-only index. The loader supplies phase-aligned, unsigned data
/// for one original tile ID. The returned tile owns the oriented arrays.
class WindingQueryIndex {
    struct Box { Vec low, high; };
    struct Node { Box box; std::size_t begin, end, left=0, right=0; };
    std::vector<TileRegion> regions_;
    std::vector<Box> boxes_;
    std::vector<Node> nodes_;
    std::vector<std::size_t> order_;
    std::size_t build(std::size_t begin, std::size_t end);
public:
    /// Index the tile boxes.
    explicit WindingQueryIndex(std::span<const TileRegion> regions);
    /// IDs of the tiles whose box intersects [low_xyz, high_xyz].
    std::vector<std::size_t> query_box(Vec low_xyz, Vec high_xyz) const;
    /// Load and orient every tile that contains at least one point.
    std::vector<TileMatch> query_points(std::span<const Vec> points,
        const std::function<TilePayload(std::size_t)>& load) const;
};

} // namespace wf::flow
