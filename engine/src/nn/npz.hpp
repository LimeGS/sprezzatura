#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace wf::nn {

/// An uncompressed NPZ archive of little-endian arrays in C order.
class Npz {
    struct Member {
        std::string name;
        std::uint32_t crc, size, offset;
    };
    std::vector<std::uint8_t> bytes;
    std::vector<Member> members;
public:
    /// Pre-allocate output buffer capacity to avoid repeated reallocations.
    void reserve(std::size_t expected_bytes) { bytes.reserve(expected_bytes); }
    /// `descr` is the NumPy type ("<f4", "<f8", "<f2"); `data` holds the elements.
    void add(const std::string& key, const char* descr, const std::vector<std::size_t>& shape, const void* data,
             std::size_t byte_count);
    std::vector<std::uint8_t> finish();
};

} // namespace wf::nn
