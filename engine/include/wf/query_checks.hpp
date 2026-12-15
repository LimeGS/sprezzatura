#pragma once

#include "wf/guide.hpp"

#include <functional>
#include <optional>

namespace wf::flow {

struct Interval {
    double low, high;
};

// Trilinear residual on a segment within one cell. Corner and endpoint
// coordinates follow ZYX storage order, with X changing fastest.
Interval segment_value_interval(const std::array<double,8>& values,
                                const std::array<Interval,3>& start_zyx,
                                const std::array<Interval,3>& end_zyx,
                                double t, double level);

struct ProjectionSample {
    std::size_t row, column;
    double exit_distance_um;
    Vec origin_um, direction;
    GuideRay result;
};
struct ProjectionPrecheck {
    std::size_t visible_nodes=0, uv_windows=0, selected_nodes=0;
    double radius_um=0, tolerance_um=0;
    std::vector<ProjectionSample> samples;
    // Index in samples. An absent witness never certifies the full grid.
    std::optional<std::size_t> failure;
};
// Supply the sampled, unprojected guide. A mask value of one marks a
// reader-visible node belonging to at least one complete UV cell.
ProjectionPrecheck precheck_projection(const Array& field, const Array& mask,
    const Geometry& geometry, const Grid& guide, std::size_t stride, double level,
    std::size_t tile_pixels=256, const std::function<bool()>& stop={});

struct TileRegion {
    Geometry geometry;
    Shape shape_zyx;
    int sign;
};
struct TilePayload {
    Array probability, normal_xyz, phase;
    Array embedding{}, feather{}, gradient_xyz{};
};
struct TileMatch {
    std::size_t index;
    TileRegion region;
    TilePayload data;
};
// Metadata-only index. The loader supplies phase-aligned, unsigned data
// for one original tile ID. The returned tile owns the oriented arrays.
class WindingQueryIndex {
    struct Box { Vec low, high; };
    struct Node { Box box; std::size_t begin, end, left=0, right=0; };
    std::vector<TileRegion> regions_;
    std::vector<Box> boxes_;
    std::vector<Node> nodes_;
    std::vector<std::size_t> order_;
    std::size_t build(std::size_t begin, std::size_t end);
public:
    explicit WindingQueryIndex(std::span<const TileRegion> regions);
    std::vector<std::size_t> query_box(Vec low_xyz, Vec high_xyz) const;
    std::vector<TileMatch> query_points(std::span<const Vec> points,
        const std::function<TilePayload(std::size_t)>& load) const;
};

} // namespace wf::flow
