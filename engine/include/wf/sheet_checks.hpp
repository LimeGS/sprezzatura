#pragma once
/// @file
/// @brief Check a constant-W sheet and its flattening.
///
/// Guide: docs/guides/surfaces/native-sheet-checks.md
#include "wf/json.hpp"

#include <functional>
#include <cstdint>
#include <optional>

namespace wf::flow {
/// Undirected mesh edge as two vertex indices.
using SheetEdge=std::array<std::size_t,2>;
/// UV coordinate pair.
using SheetUV=std::array<double,2>;
/// Result of scale_uv_to_world or calibrate_sheet.
struct SheetCalibration {
    Mesh mesh;  ///< Mesh with calibrated UV coordinates.
    SheetUV removed_origin{};  ///< Minimum U and V removed before scaling.
    SheetUV z_direction{};     ///< UV direction of the height gradient before rotation.
    double scale=0;  ///< Ratio of total XYZ edge length to total UV edge length.
    double xyz_edge_sum=0;  ///< Total XYZ length of the unique edges.
    double uv_edge_sum=0;  ///< Total UV length of the unique edges.
    double z_correlation=0;  ///< Correlation of V with height after the fit.
    std::size_t unique_edges=0;  ///< Number of undirected edges counted once.
};
/// Reference point of a sheet at a requested Z.
struct SheetAnchor {
    SheetUV uv{};  ///< UV of the anchor.
    Vec xyz{};  ///< XYZ of the anchor.
    SheetEdge edge{};  ///< Source edge that contains the anchor.
    double weight=0;  ///< Interpolation fraction along the edge.
    double angle=0;  ///< Angle from positive X around the centerline.
};
/// Per-triangle quality masks of a flattened sheet.
struct SheetQuality {
    std::vector<unsigned char> display;  ///< 1 for each triangle that passes the display test.
    std::vector<unsigned char> scientific;  ///< 1 for each triangle that passes the scientific test.
    double display_fraction=0;  ///< Area fraction that passes the display test.
    double scientific_fraction=0;  ///< Area fraction that passes the scientific test.
    double invalid_fraction=0;  ///< Area fraction with an invalid map.
    std::optional<double> p95_metric_error;  ///< 95th percentile of valid face errors, if any face is valid.
};

/// Scaling alone also accepts sheets at constant Z. The orientation fit
/// requires a nonzero height gradient.
SheetCalibration scale_uv_to_world(const Mesh& mesh);
/// Scale UV to world units and rotate the height gradient onto positive V.
SheetCalibration calibrate_sheet(const Mesh& mesh);
/// Intersect the sheet with height z and choose the anchor nearest positive X around the centerline.
SheetAnchor reference_anchor(const Mesh& mesh,std::span<const Vec> centerline,double z);
/// Compute the display and scientific masks of each triangle.
SheetQuality sheet_quality(const Mesh& mesh);
/// Boundary edges of the eligible, positively oriented UV triangles.
std::vector<SheetEdge> domain_edges(const Mesh& mesh,std::span<const unsigned char> eligible);

/// A trusted caller supplies the original level in database row order.
/// The principal mesh may duplicate vertices at the cut. Preserve its row map.
struct SheetLevel {
    Mesh mesh;  ///< Level mesh.
    std::vector<std::size_t> vertex_ids;  ///< Original database vertex ID of each vertex.
    std::vector<std::size_t> face_ids;  ///< Original database face ID of each face.
};
/// A historical prepared sheet read by load_prepared_sheet.
struct PreparedSheet {
    SheetLevel principal;  ///< Principal connected mesh.
    SheetLevel disconnected;  ///< Disconnected source inventory.
    std::vector<std::size_t> vertex_rows;  ///< Source row of each principal vertex.
    std::vector<std::size_t> face_rows;  ///< Source row of each principal face.
    std::vector<Vec> centerline;  ///< Scroll centerline, XYZ.
    double w=0;  ///< Normalized W level.
    std::size_t level=0;  ///< Level index.
    std::string database_sha256;  ///< SHA-256 of the mesh database.
    std::string manifest_sha256;  ///< SHA-256 of the manifest.
};
/// Result of validate_sheet.
struct SheetCheck {
    SheetCalibration calibration;  ///< Calibration of the solved mesh.
    SheetAnchor anchor;  ///< Reference anchor at reference_z.
    SheetQuality quality;  ///< Quality masks of the solved mesh.
    bool passes_native_metric=false;  ///< True if the native contact metric accepts the map. False needs more work before rasterization.
};
/// Read a historical prepared sheet after checking its trusted SHA-256.
PreparedSheet load_prepared_sheet(const Path& root,const std::string& prepared_sha256);
/// Check a solved mesh against the prepared sheet and its source level.
SheetCheck validate_sheet(const PreparedSheet& prepared,const SheetLevel& source,
                          const Mesh& solved,double reference_z);

/// Enumerate conservative bounding-box candidates in source order. The callback
/// receives a borrowed batch. An exact coverage predicate is still required.
class SheetPixelBounds {
    using Box=std::array<std::uint32_t,4>;
    std::vector<Box> blocks_;
    std::vector<Box> wide_;
    std::vector<std::array<std::uint16_t,4>> narrow_;
    std::size_t width_;
    std::size_t height_;
    std::size_t group_;
    std::size_t count_;
    Box leaf(std::size_t i) const;
public:
    /// Index the UV triangles of mesh on a pixel grid of the given pitch.
    SheetPixelBounds(const Mesh& mesh,SheetUV top_left,double pitch,std::size_t width,
                     std::size_t height,std::size_t leaf_bytes=8<<20);
    /// Emit candidate face batches for the pixel window [x, x+width) x [y, y+height).
    void batches(std::size_t x,std::size_t y,std::size_t width,std::size_t height,
                 const std::function<void(std::span<const std::size_t>)>& emit) const;
};
/// Area coverage of a mapped sheet against its source.
struct SheetCoverage {
    std::size_t source_faces=0;  ///< Faces in the source.
    std::size_t mapped_faces=0;  ///< Source faces that the map covers.
    std::size_t components=0;  ///< Connected components of the map.
    double source_area=0;  ///< Total source area.
    double mapped_area=0;  ///< Area of the mapped faces.
    double coverage_fraction=0;  ///< mapped_area / source_area.
};
/// Measure which source faces a map covers.
SheetCoverage sheet_coverage(const Mesh& source,std::span<const std::size_t> mapped_face_rows,
                             std::span<const std::size_t> component_ids);

/// Read a Cartesian product in ZYX order. Each axis may repeat or reorder indices.
Array sample_volume(const Path& source,const std::array<std::vector<std::size_t>,3>& indices_zyx);
/// Matrix CT ledgers must be checkpointed SQLite snapshots. The current
/// ledger can add chunks but cannot lose or change any prior entry.
Json verify_level(const Path& level,const Json& identity,const Path& current_ct_ledger);
/// Confirm absent chunk paths in an immutable local CT root before resume.
void verify_missing_ct(const Path& ct_root,const Json& level_record);

/// Publish a new UV warm start. Pin IDENTITY.json and the previous LATEST.json.
/// An empty latest digest requires that no checkpoint has been published.
Json publish_checkpoint(const Path& root,const Path& original,const Mesh& solved,
                        const std::string& identity_sha256,const std::string& previous_latest_sha256,
                        std::size_t iterations,double energy,bool converged);
} // namespace wf::flow
