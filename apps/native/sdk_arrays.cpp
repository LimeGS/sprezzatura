#include "sdk_arrays.hpp"
#include "wf/checkpoint.h"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>

#ifdef WF_SDK_ZLIB
#include <zlib.h>
#endif

namespace sdk {
namespace {
using View = std::string_view;
using Dims = std::vector<std::size_t>;
static_assert(std::endian::native == std::endian::little);

void require(bool ok, const char* message = "invalid checkpoint NPZ") {
    if (!ok) throw std::runtime_error(message);
}

std::uint64_t number(View bytes, std::size_t pos, std::size_t width, bool big = false) {
    require(pos <= bytes.size() && width <= bytes.size() - pos);
    std::uint64_t value = 0;
    for (std::size_t i = 0; i < width; ++i)
        value = (value << 8) | static_cast<unsigned char>(bytes[pos + (big ? i : width - i - 1)]);
    return value;
}

struct Array {
    View type, data;
    Dims shape;
    bool fortran = false;
};

// Only numeric NPY literals. Check dimensions against the caller's bounds
// before using them for allocation or indexing.
Array array(View raw) {
    require(raw.size() >= 10 && raw.starts_with("\x93NUMPY") && raw[7] == 0
            && (raw[6] == 1 || raw[6] == 2), "unsupported checkpoint NPY header");
    const std::size_t prefix = raw[6] == 1 ? 10 : 12;
    const auto length = number(raw, 8, prefix - 8);
    require(length <= 10000 && prefix + length <= raw.size(), "invalid checkpoint NPY length");
    View text = raw.substr(prefix, length);
    auto skip = [&] { text.remove_prefix(std::min(text.size(), text.find_first_not_of(" \t\r\n"))); };
    auto take = [&](View token) {
        skip();
        if (!text.starts_with(token)) return false;
        text.remove_prefix(token.size());
        return true;
    };
    auto quoted = [&] {
        skip();
        require(!text.empty() && (text.front() == '\'' || text.front() == '"'));
        const auto end = text.find(text.front(), 1);
        require(end != View::npos);
        auto value = text.substr(1, end - 1);
        text.remove_prefix(end + 1);
        return value;
    };
    Array a;
    a.data = raw.substr(prefix + length);
    unsigned fields = 0;
    require(take("{"));
    for (int i = 0; i < 3; ++i) {
        require(!i || take(","));
        auto key = quoted();
        require(take(":"));
        if (key == "descr") {
            a.type = quoted();
            fields |= 1;
        } else if (key == "fortran_order") {
            a.fortran = take("True");
            require(a.fortran || take("False"));
            fields |= 2;
        } else {
            require(key == "shape" && take("("));
            fields |= 4;
            while (!take(")")) {
                std::size_t n{};
                const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), n);
                require(ec == std::errc{} && a.shape.size() < 3
                        && (text.front() != '0' || end == text.data() + 1));
                text.remove_prefix(static_cast<std::size_t>(end - text.data()));
                a.shape.push_back(n);
                if (!take(",")) {
                    require(a.shape.size() > 1 && take(")"));
                    break;
                }
            }
        }
    }
    take(",");
    require(fields == 7 && take("}"));
    skip();
    require(text.empty(), "invalid checkpoint NPY literal");
    return a;
}

std::string unpack(View input, std::size_t size, std::uint64_t method, std::uint64_t crc) {
    std::string output;
    if (method == 0) {
        require(input.size() == size);
        output.assign(input);
    } else {
#ifdef WF_SDK_ZLIB
        require(method == 8 && size < UINT32_MAX && input.size() <= UINT32_MAX);
        output.resize(size + 1);
        z_stream stream{};
        stream.next_in = reinterpret_cast<Bytef*>(const_cast<char*>(input.data()));
        stream.avail_in = static_cast<uInt>(input.size());
        stream.next_out = reinterpret_cast<Bytef*>(output.data());
        stream.avail_out = static_cast<uInt>(output.size());
        require(inflateInit2(&stream, -MAX_WBITS) == Z_OK);
        const int status = inflate(&stream, Z_FINISH);
        const int closed = inflateEnd(&stream);
        require(status == Z_STREAM_END && closed == Z_OK && !stream.avail_in && stream.total_out == size);
        output.resize(size);
#else
        throw std::runtime_error("compressed checkpoint NPZ requires zlib");
#endif
    }
#ifdef WF_SDK_ZLIB
    require(crc32(0, reinterpret_cast<const Bytef*>(output.data()), static_cast<uInt>(size)) == crc);
#else
    std::uint32_t check = UINT32_MAX;
    for (char c : output) {
        check ^= static_cast<unsigned char>(c);
        for (int i = 0; i < 8; ++i) check = (check >> 1) ^ ((check & 1) ? 0xedb88320u : 0u);
    }
    require(~check == crc);
#endif
    return output;
}

// NumPy uses ZIP64 local sizes even with an ordinary ZIP32 directory.
std::map<View, std::string> members(View raw, std::size_t count) {
    const auto end = raw.rfind("PK\x05\x06");
    require(end != View::npos && end + 22 <= raw.size() && end + 22 + number(raw, end + 20, 2) == raw.size()
            && number(raw, end + 4, 4) == 0 && number(raw, end + 8, 2) == 3 && number(raw, end + 10, 2) == 3);
    const auto start = number(raw, end + 16, 4);
    require(start + number(raw, end + 12, 4) == end);
    std::map<View, std::string> result;
    std::array<std::pair<std::size_t, std::size_t>, 3> ranges{};
    auto pos = start;
    for (auto& range : ranges) {
        require(pos + 46 <= end && number(raw, pos, 4) == 0x02014b50 && !number(raw, pos + 34, 2));
        const auto flags = number(raw, pos + 8, 2), method = number(raw, pos + 10, 2);
        const auto crc = number(raw, pos + 16, 4), packed = number(raw, pos + 20, 4);
        const auto size = number(raw, pos + 24, 4), length = number(raw, pos + 28, 2);
        const auto local = number(raw, pos + 42, 4);
        require(!(flags & ~std::uint64_t{0x80e}) && pos + 46 + length <= end && local + 30 + length <= start);
        const View name = raw.substr(pos + 46, length);
        require(name == "delta.npy" || name == "offset.npy" || name == "observed.npy",
                "checkpoint NPZ members differ");
        const auto limit = name == "offset.npy" ? 8 : name == "observed.npy" ? (count + 7) / 8 : count * 8;
        require(!result.contains(name) && size <= limit + 10016, "invalid checkpoint member size");
        require(number(raw, local, 4) == 0x04034b50 && number(raw, local + 6, 2) == flags
                && number(raw, local + 8, 2) == method && number(raw, local + 26, 2) == length
                && raw.substr(local + 30, length) == name);
        const auto extra = local + 30 + length;
        const auto data = extra + number(raw, local + 28, 2);
        require(data + packed <= start);
        if (!(flags & 8)) {
            require(number(raw, local + 14, 4) == crc);
            auto local_size = number(raw, local + 22, 4), local_packed = number(raw, local + 18, 4);
            for (auto p = extra; p < data;) {
                const auto bytes = number(raw, p + 2, 2);
                require(p + 4 + bytes <= data);
                if (number(raw, p, 2) == 1) {
                    require(bytes == 16 && local_size == UINT32_MAX && local_packed == UINT32_MAX);
                    local_size = number(raw, p + 4, 8);
                    local_packed = number(raw, p + 12, 8);
                }
                p += 4 + bytes;
            }
            require(local_size == size && local_packed == packed);
        }
        range = {local, data + packed};
        result.emplace(name, unpack(raw.substr(data, packed), size, method, crc));
        pos += 46 + length + number(raw, pos + 30, 2) + number(raw, pos + 32, 2);
    }
    std::sort(ranges.begin(), ranges.end());
    require(pos == end && ranges[0].second <= ranges[1].first && ranges[1].second <= ranges[2].first);
    return result;
}

template<class T>
void validate(const Array& delta, wf_checkpoint_chunk_v1& chunk) {
    require(delta.data.size() == chunk.count * sizeof(T));
    std::vector<T> values(chunk.count);
    for (std::size_t i = 0; i < chunk.count; ++i) {
        const auto [z, y, x] = chunk.shape;
        const auto source = delta.fortran ? (i / x / y) + z * ((i / x) % y + y * (i % x)) : i;
        std::memcpy(&values[i], delta.data.data() + source * sizeof(T), sizeof(T));
    }
    chunk.delta = values.data();
    chunk.width = sizeof(T);
    char error[256]{};
    if (wf_checkpoint_validate_v1(&chunk, error)) throw std::runtime_error(error);
}
} // namespace

void validate_chunk(View raw, const Shape& dims) {
    wf_checkpoint_chunk_v1 chunk{};
    for (std::size_t i = 0; i < 3; ++i) chunk.shape[i] = static_cast<std::size_t>(dims[i]);
    chunk.count = chunk.shape[0] * chunk.shape[1] * chunk.shape[2];
    require(chunk.count <= (SIZE_MAX - 10016) / 8);
    const auto files = members(raw, chunk.count);
    const auto delta = array(files.at("delta.npy")), offset = array(files.at("offset.npy"));
    const auto mask = array(files.at("observed.npy"));
    require(delta.shape == Dims(chunk.shape, chunk.shape + 3) && offset.shape.empty()
            && (offset.type == "<f8" || offset.type == "=f8") && offset.data.size() == 8
            && (mask.type == "|u1" || mask.type == "<u1" || mask.type == ">u1" || mask.type == "=u1")
            && mask.shape == Dims{mask.data.size()}, "checkpoint array shape/dtype differs");
    std::memcpy(&chunk.offset, offset.data.data(), 8);
    chunk.observed = reinterpret_cast<const std::uint8_t*>(mask.data.data());
    chunk.mask_bytes = mask.data.size();
    if (delta.type == "<f4" || delta.type == "=f4") validate<float>(delta, chunk);
    else {
        require(delta.type == "<f8" || delta.type == "=f8", "checkpoint array shape/dtype differs");
        validate<double>(delta, chunk);
    }
}

std::vector<std::int64_t> decode_order(View raw, std::size_t total) {
    const auto a = array(raw);
    require(a.shape.size() == 2 && a.shape[0] && a.shape[0] <= total && a.shape[1] == 3
            && a.type.size() == 3 && View("<>=|").find(a.type[0]) != View::npos
            && (a.type[1] == 'i' || a.type[1] == 'u') && View("1248").find(a.type[2]) != View::npos,
            "invalid checkpoint order");
    const auto width = static_cast<std::size_t>(a.type[2] - '0');
    require(a.data.size() == a.shape[0] * 3 * width, "invalid checkpoint order size");
    std::vector<std::int64_t> keys(a.shape[0] * 3);
    for (std::size_t i = 0; i < keys.size(); ++i) {
        const auto index = a.fortran ? (i % 3) * a.shape[0] + i / 3 : i;
        const auto value = number(a.data, index * width, width, a.type[0] == '>');
        require(value <= INT64_MAX && (a.type[1] != 'i' || value < (std::uint64_t{1} << (8 * width - 1))),
                "invalid checkpoint order coordinate");
        keys[i] = static_cast<std::int64_t>(value);
    }
    return keys;
}
} // namespace sdk
