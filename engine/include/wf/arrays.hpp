#pragma once
/// @file
/// @brief Native numeric arrays: NPY and Zarr reading and writing.
///
/// Guide: docs/native-arrays.md

#include "wf/workflow.hpp"
#include <memory>

namespace wf::flow {

/// Numeric arrays only. File input is NPY, directory input is a Zarr v2 array.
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

/// Keep the source immutable. Use one consumer per reader, even for const crops.
/// The reader owns the shape and chunk references. Each crop owns its data.
/// The cache retains at most one decoded Zarr chunk between calls.
class ArrayReader {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    /// Open an NPY file or a Zarr v2 directory.
    explicit ArrayReader(const Path& path);
    ~ArrayReader();
    ArrayReader(const ArrayReader&) = delete;
    ArrayReader& operator=(const ArrayReader&) = delete;
    /// Stored shape.
    const std::vector<std::size_t>& shape() const;
    const std::vector<std::size_t>& chunks() const; ///< empty for NPY
    /// Read the crop [lo, hi).
    Array crop(Shape lo, Shape hi) const;
};

} // namespace wf::flow
