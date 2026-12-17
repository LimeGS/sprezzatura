#pragma once
/// @file
/// @brief Reader of PyTorch zip checkpoints. It runs no Python and no pickled code.
///
/// Guide: docs/guides/field/native-networks.md

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace wf::nn {

/// One tensor of a checkpoint as float32 in C order.
struct Array {
    std::vector<std::size_t> shape;
    std::vector<float> data;
};

/// Tensors and scalar leaves of a checkpoint. A name is the path of the leaf:
/// dictionary keys and list indices joined with '/'.
struct Checkpoint {
    std::map<std::string, Array> tensors;
    std::map<std::string, std::string> scalars;  ///< Numbers, booleans and strings as text.
    std::string sha256;                          ///< Digest of the whole file.
    std::set<std::string> nonscalar_config;       ///< Present configuration keys without a scalar value.
};

/// Reads the tensors whose name `wanted` accepts. The reader interprets the
/// pickle stream as data: it builds containers, numbers, strings and tensor
/// records and treats every other object as opaque. It refuses compressed
/// archives and big-endian archives.
Checkpoint read_checkpoint(const std::filesystem::path& file,
                           const std::function<bool(const std::string&)>& wanted,
                           const std::function<void(const Checkpoint&)>& authenticate = {});

} // namespace wf::nn
