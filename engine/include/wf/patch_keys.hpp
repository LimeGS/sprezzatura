#pragma once
#include "wf/json.hpp"
#include <functional>

namespace wf::flow {
struct PatchMesh {
    Path root;
    std::string digest;
    Json manifest, range;
};
struct PatchLevel {
    Mesh mesh;
    std::vector<std::int64_t> vertex_ids, face_ids;
};
// The SHA-256 identifies the outer RANGE.json or the standalone MESH.json.
// Keep input files immutable throughout the operation.
PatchMesh open_mesh(const Path& root,std::string_view digest);
// Limit applies to packed numeric arrays. SQLite uses a separate page cache.
PatchLevel read_level(const PatchMesh& source,std::int64_t level,std::size_t max_bytes);

enum class PatchKeyKind { vertices, faces };
// The callback borrows key bytes only until it returns.
using PatchKeySink=std::function<void(std::int64_t,std::string_view)>;
void iter_pairs(const PatchMesh& source,PatchKeyKind kind,std::span<const std::int64_t> ids,
                const PatchKeySink& sink);
// Publish a new directory with map.npz, keys.sqlite and MAPPING.json.
Json write_key_mapping(const PatchMesh& source,std::int64_t level,const Path& map_npz,
                       const Path& output);
void iter_keys(const Path& root,std::string_view mapping_sha256,PatchKeyKind kind,
               const PatchKeySink& sink);
}
