#pragma once
#include "wf/json.hpp"

#include <functional>
#include <cstdint>
#include <optional>

namespace wf::flow {
using SheetEdge=std::array<std::size_t,2>;
using SheetUV=std::array<double,2>;
struct SheetCalibration {
    Mesh mesh;
    SheetUV removed_origin{},z_direction{};
    double scale=0,xyz_edge_sum=0,uv_edge_sum=0,z_correlation=0;
    std::size_t unique_edges=0;
};
struct SheetAnchor {
    SheetUV uv{};
    Vec xyz{};
    SheetEdge edge{};
    double weight=0,angle=0;
};
struct SheetQuality {
    std::vector<unsigned char> display,scientific;
    double display_fraction=0,scientific_fraction=0,invalid_fraction=0;
    std::optional<double> p95_metric_error;
};

// Scaling alone also accepts sheets at constant Z. The orientation fit
// requires a nonzero height gradient.
SheetCalibration scale_uv_to_world(const Mesh& mesh);
SheetCalibration calibrate_sheet(const Mesh& mesh);
SheetAnchor reference_anchor(const Mesh& mesh,std::span<const Vec> centerline,double z);
SheetQuality sheet_quality(const Mesh& mesh);
std::vector<SheetEdge> domain_edges(const Mesh& mesh,std::span<const unsigned char> eligible);

// A trusted caller supplies the original level in database row order.
// The principal mesh may duplicate vertices at the cut. Preserve its row map.
struct SheetLevel {
    Mesh mesh;
    std::vector<std::size_t> vertex_ids,face_ids;
};
struct PreparedSheet {
    SheetLevel principal,disconnected;
    std::vector<std::size_t> vertex_rows,face_rows;
    std::vector<Vec> centerline;
    double w=0;
    std::size_t level=0;
    std::string database_sha256,manifest_sha256;
};
struct SheetCheck {
    SheetCalibration calibration;
    SheetAnchor anchor;
    SheetQuality quality;
    bool passes_native_metric=false;
};
PreparedSheet load_prepared_sheet(const Path& root,const std::string& prepared_sha256);
SheetCheck validate_sheet(const PreparedSheet& prepared,const SheetLevel& source,
                          const Mesh& solved,double reference_z);

// Enumerate conservative bounding-box candidates in source order. The callback
// receives a borrowed batch. An exact coverage predicate is still required.
class SheetPixelBounds {
    using Box=std::array<std::uint32_t,4>;
    std::vector<Box> blocks_,wide_;
    std::vector<std::array<std::uint16_t,4>> narrow_;
    std::size_t width_,height_,group_,count_;
    Box leaf(std::size_t i) const;
public:
    SheetPixelBounds(const Mesh& mesh,SheetUV top_left,double pitch,std::size_t width,
                     std::size_t height,std::size_t leaf_bytes=8<<20);
    void batches(std::size_t x,std::size_t y,std::size_t width,std::size_t height,
                 const std::function<void(std::span<const std::size_t>)>& emit) const;
};
struct SheetCoverage {
    std::size_t source_faces=0,mapped_faces=0,components=0;
    double source_area=0,mapped_area=0,coverage_fraction=0;
};
SheetCoverage sheet_coverage(const Mesh& source,std::span<const std::size_t> mapped_face_rows,
                             std::span<const std::size_t> component_ids);

// Read a Cartesian product in ZYX order. Each axis may repeat or reorder indices.
Array sample_volume(const Path& source,const std::array<std::vector<std::size_t>,3>& indices_zyx);
// Matrix CT ledgers must be checkpointed SQLite snapshots. The current
// ledger can add chunks but cannot lose or change any prior entry.
Json verify_level(const Path& level,const Json& identity,const Path& current_ct_ledger);
// Confirm absent chunk paths in an immutable local CT root before resume.
void verify_missing_ct(const Path& ct_root,const Json& level_record);

// Publish a new UV warm start. Pin IDENTITY.json and the previous LATEST.json.
// An empty latest digest requires that no checkpoint has been published.
Json publish_checkpoint(const Path& root,const Path& original,const Mesh& solved,
                        const std::string& identity_sha256,const std::string& previous_latest_sha256,
                        std::size_t iterations,double energy,bool converged);
} // namespace wf::flow
