#include "npz.hpp"

#include <array>
#include <stdexcept>

namespace wf::nn {
namespace {

std::uint32_t crc32(const std::uint8_t* data, std::size_t count) {
    static const auto table = [] {
        std::array<std::uint32_t, 256> t{};
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = c & 1 ? 0xedb88320u ^ c >> 1 : c >> 1;
            t[i] = c;
        }
        return t;
    }();
    std::uint32_t c = 0xffffffffu;
    for (std::size_t i = 0; i < count; ++i) c = table[(c ^ data[i]) & 255] ^ c >> 8;
    return c ^ 0xffffffffu;
}

void put(std::vector<std::uint8_t>& out, std::uint64_t value, int width) {
    for (int i = 0; i < width; ++i) out.push_back(std::uint8_t(value >> (8*i)));
}

} // namespace

void Npz::add(const std::string& key, const char* descr, const std::vector<std::size_t>& shape, const void* data,
              std::size_t byte_count) {
    std::string header = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': (";
    for (std::size_t i = 0; i < shape.size(); ++i) header += std::to_string(shape[i]) + (shape.size() == 1 ? "," : i+1 < shape.size() ? ", " : "");
    header += "), }";
    while ((10+header.size()+1)%64) header += ' ';
    header += '\n';
    std::vector<std::uint8_t> body{0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
    put(body, header.size(), 2);
    body.insert(body.end(), header.begin(), header.end());
    const auto* raw = static_cast<const std::uint8_t*>(data);
    body.insert(body.end(), raw, raw+byte_count);
    if (header.size() > 0xffffu || body.size() > 0xfffffff0u || bytes.size() > 0xfffffff0u-body.size())
        throw std::runtime_error("NPZ member too large");
    const std::string name = key + ".npy";
    if (name.size() > 0xffffu) throw std::runtime_error("NPZ member name too large");
    Member member{name, crc32(body.data(), body.size()), std::uint32_t(body.size()), std::uint32_t(bytes.size())};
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
    bytes.insert(bytes.end(), name.begin(), name.end());
    bytes.insert(bytes.end(), body.begin(), body.end());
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
