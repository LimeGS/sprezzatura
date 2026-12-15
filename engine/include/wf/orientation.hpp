#pragma once

#include "wf/json.hpp"

#include <functional>
#include <map>
#include <optional>

namespace wf::flow {
using ColumnRange=std::array<std::size_t,2>;
struct GridLayout {
    bool reverse_columns=false, reverse_rows=false;
    static GridLayout spiral();
    static GridLayout catalog(const std::string& outward_sense,std::optional<bool> top_to_bottom);
    static GridLayout from_metadata(const Json& meta);
    Array apply(const Array& grid) const;
    std::vector<ColumnRange> column_ranges(std::span<const ColumnRange> ranges,std::size_t width) const;
};
Json orientation_metadata(const std::string& outward_sense,std::optional<bool> top_to_bottom,
                          std::optional<bool> left_handed={});

// These positions and geometry use the same source units. UVs do not change.
struct PhysicalMesh {
    Mesh mesh;
    Geometry geometry;
    std::vector<Vec> umbilicus;
};
PhysicalMesh micrometre_mesh(PhysicalMesh input,double voxel_um);
std::vector<Shape> mesh_ct_chunks(const Mesh& mesh,const Geometry& volume,Shape shape,
                                  Shape chunks,std::size_t margin=1);
std::string scroll_site(const Path& renders,const Path& output,const std::string& title);

struct HumanSeed {
    ColumnRange row_column;
    Vec xyz,center;
    Array excluded;
};
HumanSeed choose_human_seed(const Array& xyz,const Geometry& geometry,Shape shape);
// One chart index per source face. All chart directories are labels only.
std::size_t save_cuts(const Mesh& mesh,std::span<const std::size_t> owners,
                      std::span<const std::string> directories,const Path& output);

struct ProbabilityTile {
    Shape offset_zyx;
    Array probabilities,support; // ZYX2, ZYX
};
void materialize_predictions(std::span<const ProbabilityTile> tiles,Shape shape,const Path& output);

// A native single-level mesh store. Shared keys identify the same world vertex.
class MeshStore {
    std::map<std::string,std::size_t> ids;
    Mesh combined;
public:
    void add(const Mesh& part,std::span<const std::string> keys);
    std::string finish(const Path& output) const;
};
void stream_triangles(const Path& store,const std::string& receipt_sha256,std::size_t batch,
                      const std::function<void(const Array&)>& consumer);

struct FieldRanges {
    Shape shape,chunk;
    Array limits;
    std::string field_hash,mask_hash;
    std::optional<std::array<double,2>> tile_bounds(Shape lower,Shape upper) const;
    void validate_region(const Path& field,const Path& mask,Shape lower,Shape upper) const;
};
std::string build_ranges(const Path& field,const Path& mask,Shape chunk,const Path& output);
FieldRanges load_ranges(const Path& directory,const std::string& receipt_sha256,
                        const Path& field,const Path& mask);
} // namespace wf::flow
