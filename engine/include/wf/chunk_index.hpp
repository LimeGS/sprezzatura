#pragma once
/// @file
/// @brief Persistent per-chunk [min, max] spatial index for Zarr winding-field volumes.

#include "wf/workflow.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace wf::flow {

/// Per-chunk value envelope stored in the sidecar spatial index.
struct ChunkRange {
    float min_val = std::numeric_limits<float>::infinity();  ///< Minimum finite voxel value observed in this chunk.
    float max_val = -std::numeric_limits<float>::infinity(); ///< Maximum finite voxel value observed in this chunk.
    std::uint32_t flags = 0;    ///< Bit 0: populated; Bit 1: contains non-finite values.
    std::uint32_t reserved = 0; ///< Reserved for future use (must be 0).
};

/// Persistent sidecar [min, max] index over a 3D Zarr array's regular chunk grid.
///
/// Stored atomically as a sibling file `<zarr_dir>.chunk_minmax_v1.bin` (never mutating
/// the Zarr directory itself) and bound to the Zarr directory's metadata SHA-256
/// (`.zarray` or `zarr.json`), shape, and chunk shape. Any metadata change, corruption,
/// or dimension mismatch invalidates the index cleanly.
class ChunkMinMaxIndex {
public:
    static constexpr std::uint32_t kFlagPopulated = 1u << 0; ///< Chunk envelope has observed all of its Z-planes.
    static constexpr std::uint32_t kFlagNonFinite = 1u << 1; ///< Chunk contains at least one NaN or Inf voxel.

    Shape shape{0, 0, 0};       ///< Full 3D array shape `[nz, ny, nx]`.
    Shape chunk_shape{0, 0, 0}; ///< Regular Zarr chunk shape `[cz, cy, cx]`.
    Shape grid_dims{0, 0, 0};   ///< Chunk grid dimensions `[gz, gy, gx]`.
    std::string meta_sha256;    ///< Hex SHA-256 digest of the Zarr metadata file.
    std::vector<ChunkRange> entries; ///< C-order [gz, gy, gx].

    /// True if the index has no entries.
    bool empty() const noexcept { return entries.empty(); }

    /// True if every chunk in the 3D grid has been populated.
    bool is_complete() const noexcept;

    /// Sibling sidecar file path (`<zarr_dir>.chunk_minmax_v1.bin`).
    static Path sidecar_path(const Path& zarr_dir);

    /// Load and validate an existing sidecar index for a local Zarr directory.
    /// Returns std::nullopt if missing, unreadable, corrupted, or mismatched.
    static std::optional<ChunkMinMaxIndex> load_for_zarr(
        const Path& zarr_dir, const Shape& expected_shape, const Shape& expected_chunks);

    /// Initialize an unpopulated index bound to a local Zarr directory's metadata digest.
    /// Returns std::nullopt if zarr_dir is not a valid Zarr v2/v3 directory or shape/chunks are invalid.
    static std::optional<ChunkMinMaxIndex> create_for_zarr(
        const Path& zarr_dir, const Shape& shape, const Shape& chunks);

    /// Merge min/max statistics from a loaded full-XY slab covering [b0, b1) x [0, ny) x [0, nx).
    /// Handles arbitrary slab boundaries (even non-aligned with chunk_shape[0]); a Z-chunk's
    /// entries are marked kFlagPopulated once all Z-planes of that chunk have been observed.
    void update_from_slab(std::size_t b0, std::size_t b1, const Array& slab);

    /// Atomically persist the sidecar index to `<zarr_dir>.chunk_minmax_v1.bin`.
    /// Non-fatal: returns false if the parent directory is read-only or I/O fails.
    bool save_for_zarr(const Path& zarr_dir) const noexcept;

    /// Compute a C-order [gz, gy, gx] mask of chunks that MUST be read for target raw field
    /// range [raw_lo, raw_hi]. Marks a chunk active if it overlaps [raw_lo, raw_hi], is
    /// unpopulated, contains non-finite values, or is within a 1-chunk 26-connected halo
    /// of any such chunk.
    std::vector<std::uint8_t> active_chunks_for_range(double raw_lo, double raw_hi) const;

private:
    std::vector<std::size_t> z_planes_seen_;
};

} // namespace wf::flow
