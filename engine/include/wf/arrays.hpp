#pragma once
/// @file
/// @brief Native numeric arrays: NPY and Zarr reading and writing.
///
/// Guide: docs/ref/native-arrays.md

#include "wf/workflow.hpp"
#include <memory>

namespace wf::flow {

/// Numeric NPY files or local Zarr v2 and regular unsharded v3 arrays.
/// The caller owns the C-order result. Integer conversion must be exact.
Array load_array(const Path& path);
/// Load member key of an NPZ archive.
Array load_npz(const Path& path, const std::string& key);
/// Member names of an NPZ archive.
std::vector<std::string> npz_keys(const Path& path);

/// Create an NPY file, without overwriting an existing path. Set dtype explicitly
/// to narrow the result. Boolean and integer output require exact values.
void save_array(const Path& path, const Array& array, const std::string& dtype = "<f8");

/// Read a half-open crop [lo, hi) without materializing the entire source.
/// Bounds have the same order as the stored shape, including any channel axis.
std::vector<std::size_t> array_shape(const Path& path);
/// Three-dimensional crop.
Array load_crop(const Path& path, Shape lo, Shape hi);
/// Crop with one bound per stored axis.
Array load_crop(const Path& path, std::span<const std::size_t> lo,
                std::span<const std::size_t> hi);

/// Keep the source immutable.
/// The reader owns the shape and chunk references. Each crop owns its data.
/// Thread-safe: concurrent crop() and bytes() calls can share the Zarr chunk cache safely.
/// The cache retains a byte-budgeted LRU of decoded Zarr chunks between calls,
/// sized to one decoded Z-layer (clamped between 64 MiB and min(512 MiB, usable memory / 8),
/// overridable via WF_ZARR_CACHE_MIB, and capped at 8 MiB under tight RLIMIT_AS, keeping at least one chunk).
class ArrayReader {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    /// Open an NPY file or a local Zarr v2 or regular unsharded v3 array.
    explicit ArrayReader(const Path& path);
    ~ArrayReader();
    ArrayReader(const ArrayReader&) = delete;
    ArrayReader& operator=(const ArrayReader&) = delete;
    /// Stored shape.
    const std::vector<std::size_t>& shape() const;
    const std::vector<std::size_t>& chunks() const; ///< empty for NPY
    /// True when the source is a local rank-three C-order uint8 Zarr array.
    bool is_c_order_u8_3d() const;
    /// Read the crop [lo, hi).
    /// Thread-safe: concurrent calls can share the Zarr chunk cache safely.
    Array crop(Shape lo, Shape hi) const;
    /// Read the crop [lo, hi) with one bound per stored axis.
    /// Thread-safe: concurrent calls can share the Zarr chunk cache safely.
    Array crop(std::span<const std::size_t> lo, std::span<const std::size_t> hi) const;
    /// Rank-three C-order uint8 sources only. Writes (hi-lo) bytes in ZYX order.
    /// Thread-safe: concurrent calls can share the Zarr chunk cache safely.
    /// An absent Zarr chunk yields zeros if the fill value is zero or null.
    void bytes(Shape lo, Shape hi, unsigned char* output) const;
    /// Reads of absent Zarr chunks that bytes() answered with zeros so far.
    std::size_t absent_chunk_reads() const;
};

} // namespace wf::flow
