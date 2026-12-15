#pragma once
/// @file
/// @brief Import historical mesh levels and patch keys.
///
/// Guide: docs/guides/surfaces/native-patch-keys.md
#include "wf/json.hpp"
#include <functional>

namespace wf::flow {
/// An opened historical mesh source.
struct PatchMesh {
    Path root;  ///< Source directory.
    std::string digest;  ///< Trusted SHA-256 of RANGE.json or MESH.json.
    Json manifest;  ///< Mesh manifest.
    Json range;  ///< Range wrapper, or null for a standalone mesh.
};
/// One level of a historical mesh.
struct PatchLevel {
    Mesh mesh;  ///< Level mesh.
    std::vector<std::int64_t> vertex_ids;  ///< Original vertex IDs.
    std::vector<std::int64_t> face_ids;  ///< Original face IDs.
};
/// The SHA-256 identifies the outer RANGE.json or the standalone MESH.json.
/// Keep input files immutable throughout the operation.
PatchMesh open_mesh(const Path& root,std::string_view digest);
/// Limit applies to packed numeric arrays. SQLite uses a separate page cache.
PatchLevel read_level(const PatchMesh& source,std::int64_t level,std::size_t max_bytes);

/// Which keys to read.
enum class PatchKeyKind { vertices, faces };
/// The callback borrows key bytes only until it returns.
using PatchKeySink=std::function<void(std::int64_t,std::string_view)>;
/// Read the patch keys of the given IDs in ID order.
void iter_pairs(const PatchMesh& source,PatchKeyKind kind,std::span<const std::int64_t> ids,
                const PatchKeySink& sink);
/// Publish a new directory with map.npz, keys.sqlite and MAPPING.json.
Json write_key_mapping(const PatchMesh& source,std::int64_t level,const Path& map_npz,
                       const Path& output);
/// Read the keys of a published mapping after checking its digest.
void iter_keys(const Path& root,std::string_view mapping_sha256,PatchKeyKind kind,
               const PatchKeySink& sink);
}
