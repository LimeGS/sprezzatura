#pragma once
/// @file
/// @brief Grid orientation, scroll product geometry and staging.
///
/// Guide: docs/ref/native-orientation.md

#include "wf/json.hpp"

#include <functional>
#include <map>
#include <optional>

namespace wf::flow {
/// Half-open column interval [first, last).
using ColumnRange=std::array<std::size_t,2>;
/// Row and column order of a displayed surface grid. See docs/native-orientation.md.
struct GridLayout {
    bool reverse_columns=false;  ///< Reverse the column order.
    bool reverse_rows=false;  ///< Reverse the row order.
    /// Spiral order: rows follow increasing Z, columns follow increasing angle.
    static GridLayout spiral();
    /// Catalog order: clockwise winding reverses columns, a bottom-to-top scan reverses rows.
    static GridLayout catalog(const std::string& outward_sense,std::optional<bool> top_to_bottom);
    /// Read `grid_orientation` from a document. A missing key selects spiral order.
    static GridLayout from_metadata(const Json& meta);
    /// Reorder rows and columns. Applying it twice restores the input.
    Array apply(const Array& grid) const;
    /// Map half-open column intervals of a grid of the given width.
    std::vector<ColumnRange> column_ranges(std::span<const ColumnRange> ranges,std::size_t width) const;
};
/// Build the `grid_orientation` document for the given winding sense and scan direction.
Json orientation_metadata(const std::string& outward_sense,std::optional<bool> top_to_bottom,
                          std::optional<bool> left_handed={});

/// These positions and geometry use the same source units. UVs do not change.
struct PhysicalMesh {
    Mesh mesh;  ///< Mesh in source units.
    Geometry geometry;  ///< Grid placement in source units.
    std::vector<Vec> umbilicus;  ///< Umbilicus points in source units.
};
/// Scale positions, origin, spacing and umbilicus by voxel_um. Indices and UV stay unchanged.
PhysicalMesh micrometre_mesh(PhysicalMesh input,double voxel_um);
/// Sorted ZYX CT chunk indices that cover the triangle bounds plus margin voxels.
std::vector<Shape> mesh_ct_chunks(const Mesh& mesh,const Geometry& volume,Shape shape,
                                  Shape chunks,std::size_t margin=1);
/// Publish a viewer site for the level renders under renders.
std::string scroll_site(const Path& renders,const Path& output,const std::string& title);

/// Human-assisted seed chosen by choose_human_seed.
struct HumanSeed {
    ColumnRange row_column;  ///< Row and column of the seed.
    Vec xyz;  ///< Seed position, XYZ.
    Vec center;  ///< Physical center of the ROI, XYZ.
    Array excluded;  ///< Exclusion mask around the seed.
};
/// Choose the interior point closest to the physical center, at least 16 grid steps from the edge.
HumanSeed choose_human_seed(const Array& xyz,const Geometry& geometry,Shape shape);
/// One chart index per source face. All chart directories are labels only.
std::size_t save_cuts(const Mesh& mesh,std::span<const std::size_t> owners,
                      std::span<const std::string> directories,const Path& output);

/// One probability tile for materialize_predictions.
struct ProbabilityTile {
    Shape offset_zyx;  ///< Tile origin in the grid, ZYX.
    Array probabilities;  ///< Probabilities, ZYX2.
    Array support;        ///< Binary support, ZYX.
};
/// Assemble disjoint tiles that cover shape into one float32 prediction array.
void materialize_predictions(std::span<const ProbabilityTile> tiles,Shape shape,const Path& output);

/// A native single-level mesh store. Shared keys identify the same world vertex.
class MeshStore {
    std::map<std::string,std::size_t> ids;
    Mesh combined;
public:
    /// Add a mesh tile with one key per vertex. A shared key must have identical coordinates.
    void add(const Mesh& part,std::span<const std::string> keys);
    /// Publish the level as OBJ and triangle blocks. Returns the receipt digest.
    std::string finish(const Path& output) const;
};
/// Stream verified XYZ triangle batches (N x 3 x 3) from a store.
void stream_triangles(const Path& store,const std::string& receipt_sha256,std::size_t batch,
                      const std::function<void(const Array&)>& consumer);

/// Per-chunk value ranges of a field, from load_ranges.
struct FieldRanges {
    Shape shape;  ///< Field shape, ZYX.
    Shape chunk;  ///< Chunk shape, ZYX.
    Array limits;  ///< Minimum and maximum of each chunk.
    std::string field_hash;  ///< SHA-256 of the field.
    std::string mask_hash;  ///< SHA-256 of the mask, or empty.
    /// Union of the chunk extrema that intersect [lower, upper). Empty if no node is supported.
    std::optional<std::array<double,2>> tile_bounds(Shape lower,Shape upper) const;
    /// Check the crop bounds and the full source hashes before reuse.
    void validate_region(const Path& field,const Path& mask,Shape lower,Shape upper) const;
};
/// Index the chunk value ranges of a field and optional mask. Returns the receipt digest.
std::string build_ranges(const Path& field,const Path& mask,Shape chunk,const Path& output);
/// Load a range index after checking its receipt and the source hashes.
FieldRanges load_ranges(const Path& directory,const std::string& receipt_sha256,
                        const Path& field,const Path& mask);
} // namespace wf::flow
