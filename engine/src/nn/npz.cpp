#include "npz.hpp"

#include <zlib.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace wf::nn {
namespace {

std::uint32_t crc32_update(std::uint32_t crc, const std::uint8_t* data, std::size_t count) {
    constexpr std::size_t chunk = 1u << 30;
    unsigned long state = crc;
    while (count > 0) {
        const std::size_t n = std::min(count, chunk);
        state = ::crc32(state, data, static_cast<uInt>(n));
        data += n;
        count -= n;
    }
    return static_cast<std::uint32_t>(state);
}

void put(std::vector<std::uint8_t>& out, std::uint64_t value, int width) {
    for (int i = 0; i < width; ++i) out.push_back(std::uint8_t(value >> (8*i)));
}

void append_bytes(std::vector<std::uint8_t>& out, const void* data, std::size_t count) {
    if (!count) return;
    const std::size_t pos = out.size();
    out.resize(pos + count);
    std::memcpy(out.data() + pos, data, count);
}

} // namespace

void Npz::add(const std::string& key, const char* descr, const std::vector<std::size_t>& shape, const void* data,
              std::size_t byte_count) {
    std::string header = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': (";
    for (std::size_t i = 0; i < shape.size(); ++i) header += std::to_string(shape[i]) + (shape.size() == 1 ? "," : i+1 < shape.size() ? ", " : "");
    header += "), }";
    while ((10+header.size()+1)%64) header += ' ';
    header += '\n';
    if (header.size() > 0xffffu) throw std::runtime_error("NPZ member header too large");
    const std::size_t prefix_len = 10 + header.size();
    if (byte_count > 0xfffffff0u - prefix_len)
        throw std::runtime_error("NPZ member too large");
    const std::size_t body_size = prefix_len + byte_count;
    const std::string name = key + ".npy";
    if (name.size() > 0xffffu) throw std::runtime_error("NPZ member name too large");
    const std::size_t local_total = 30 + name.size() + body_size;
    if (bytes.size() > 0xfffffff0u - local_total)
        throw std::runtime_error("NPZ member too large");

    const std::uint8_t npy_prefix[10]{0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0,
                                      std::uint8_t(header.size() & 0xffu),
                                      std::uint8_t((header.size() >> 8) & 0xffu)};
    const auto* raw = static_cast<const std::uint8_t*>(data);
    std::uint32_t crc = crc32_update(0u, npy_prefix, sizeof npy_prefix);
    crc = crc32_update(crc, reinterpret_cast<const std::uint8_t*>(header.data()), header.size());
    crc = crc32_update(crc, raw, byte_count);

    Member member{name, crc, std::uint32_t(body_size), std::uint32_t(bytes.size())};
    if (bytes.capacity() < bytes.size() + local_total + 128)
        bytes.reserve(bytes.size() + local_total + 128);
    put(bytes, 0x04034b50, 4);
    put(bytes, 20, 2);
    put(bytes, 0, 2);
    put(bytes, 0, 2);
    put(bytes, 0, 2);
    put(bytes, 0x21, 2);  // 1980-01-01
    put(bytes, member.crc, 4);
    put(bytes, member.size, 4);
    put(bytes, member.size, 4);
    put(bytes, name.size(), 2);
    put(bytes, 0, 2);
    append_bytes(bytes, name.data(), name.size());
    append_bytes(bytes, npy_prefix, sizeof npy_prefix);
    append_bytes(bytes, header.data(), header.size());
    append_bytes(bytes, raw, byte_count);
    members.push_back(std::move(member));
}

std::vector<std::uint8_t> Npz::finish() {
    if (members.size() > 0xffffu) throw std::runtime_error("too many NPZ members");
    const std::size_t start = bytes.size();
    for (const auto& m : members) {
        put(bytes, 0x02014b50, 4);
        put(bytes, 20, 2);
        put(bytes, 20, 2);
        put(bytes, 0, 2);
        put(bytes, 0, 2);
        put(bytes, 0, 2);
        put(bytes, 0x21, 2);
        put(bytes, m.crc, 4);
        put(bytes, m.size, 4);
        put(bytes, m.size, 4);
        put(bytes, m.name.size(), 2);
        put(bytes, 0, 2);
        put(bytes, 0, 2);
        put(bytes, 0, 2);
        put(bytes, 0, 2);
        put(bytes, 0, 4);
        put(bytes, m.offset, 4);
        bytes.insert(bytes.end(), m.name.begin(), m.name.end());
    }
    const std::size_t size = bytes.size()-start;
    if (bytes.size() > 0xfffffff0u) throw std::runtime_error("NPZ archive too large");
    put(bytes, 0x06054b50, 4);
    put(bytes, 0, 2);
    put(bytes, 0, 2);
    put(bytes, members.size(), 2);
    put(bytes, members.size(), 2);
    put(bytes, size, 4);
    put(bytes, start, 4);
    put(bytes, 0, 2);
    auto out = std::move(bytes);
    bytes.clear();
    members.clear();
    return out;
}

} // namespace wf::nn
