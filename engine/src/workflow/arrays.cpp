#include "arrays_detail.hpp"
#include "session_grid.hpp"
#include "sweep_scratch.hpp"
#include "system_error.hpp"
#include "../solvers/arithmetic.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <fcntl.h>
#include <map>
#include <memory>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <zlib.h>

namespace wf::flow::arrays {

static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(sizeof(std::size_t) >= 8);

File::File(const Path& path) {
    require(path.native().find('\0') == std::string::npos, "invalid array path");
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW);
    if (fd_ < 0) throw std::runtime_error("cannot open array file: " + path.string());
    struct stat st{};
    if (::fstat(fd_, &st) || !S_ISREG(st.st_mode) || st.st_size < 0) {
        ::close(fd_);
        throw std::runtime_error("array input must be a regular file: " + path.string());
    }
    size_ = static_cast<std::size_t>(st.st_size);
}

File::~File() { ::close(fd_); }

void File::read_into(std::size_t offset, unsigned char* dst, std::size_t count) const {
    require(offset <= size_ && count <= size_ - offset, "truncated array file");
    for (std::size_t done = 0; done < count;) {
        const auto n = ::pread(fd_, dst + done, count - done,
                               static_cast<off_t>(offset + done));
        if (n < 0 && errno == EINTR) continue;
        require(n > 0, "array read failed");
        done += static_cast<std::size_t>(n);
    }
}

Bytes File::read(std::size_t offset, std::size_t count) const {
    require(offset <= size_ && count <= size_ - offset, "truncated array file");
    Bytes result(count);
    read_into(offset, result.data(), count);
    return result;
}

std::size_t product(Span shape, std::size_t maximum) {
    require(shape.size() <= max_rank, "array rank exceeds limit");
    std::size_t result = 1;
    bool empty = false;
    for (const auto dimension : shape) {
        if (!dimension) empty = true;
        else {
            require(dimension <= maximum / result, "array shape exceeds limit");
            result *= dimension;
        }
    }
    return empty ? 0 : result;
}

std::size_t resident_values(std::size_t memory_bytes, const char* override_text) {
    if (override_text && *override_text) {
        const std::string_view text(override_text);
        std::size_t value = 0;
        const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
        require(parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size()
                && text.front() != '0' && value >= max_values && value <= resident_ceiling,
                "WF_MAX_ARRAY_VALUES must be a decimal count from 67108864 to 4294967296");
        return value;
    }
    // One array may use a quarter of the memory: memory / 4 bytes / 8 bytes per value.
    return std::clamp(memory_bytes / 32, max_values, resident_ceiling);
}

namespace {

// Physical memory, reduced to the control-group limit when one applies.
std::size_t usable_memory() {
    std::size_t bytes = 0;
    const auto pages = sysconf(_SC_PHYS_PAGES), size = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && size > 0
        && static_cast<std::size_t>(pages) <= SIZE_MAX / static_cast<std::size_t>(size))
        bytes = static_cast<std::size_t>(pages) * static_cast<std::size_t>(size);
    for (const char* path : {"/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"}) {
        char text[32] = {};
        const int fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) continue;
        const auto got = read(fd, text, sizeof text - 1);
        close(fd);
        std::size_t limit = 0;
        if (got > 0 && std::from_chars(text, text + got, limit).ec == std::errc{} && limit
            && (!bytes || limit < bytes))
            bytes = limit;
    }
    return bytes;
}

}  // namespace

std::size_t resident_values() {
    static const std::size_t limit = resident_values(usable_memory(), std::getenv("WF_MAX_ARRAY_VALUES"));
    return limit;
}

Dims strides(Span shape, bool fortran) {
    Dims out(shape.size());
    std::size_t stride = 1;
    for (std::size_t i = 0; i < shape.size(); ++i) {
        auto axis = fortran ? i : shape.size() - 1 - i;
        out[axis] = stride;
        stride *= shape[axis];
    }
    return out;
}

Box::Box(const Dims& extent, Span lower, Span upper) {
    if (lower.empty() && upper.empty()) {
        lo.resize(extent.size());
        hi = extent;
    } else {
        require(lower.size() == extent.size() && upper.size() == extent.size(),
                "array crop rank mismatch");
        lo.assign(lower.begin(), lower.end());
        hi.assign(upper.begin(), upper.end());
    }
    for (std::size_t i = 0; i < extent.size(); ++i) {
        require(lo[i] <= hi[i] && hi[i] <= extent[i], "array crop outside source");
        shape.push_back(hi[i] - lo[i]);
    }
    count = product(shape, resident_values());
}

Type::Type(const std::string& descriptor) : name(descriptor) {
    if (name == "?" || name == "|?") name = "|b1";
    if (name.size() == 2 && std::string_view("biuf").find(name[0]) != std::string_view::npos)
        name.insert(name.begin(), name[1] == '1' ? '|' : '<');
    require(name.size() == 3, "unsupported array dtype");
    kind = name[1];
    width = static_cast<std::size_t>(name[2] - '0');
    require((kind == 'b' && width == 1)
            || ((kind == 'i' || kind == 'u') && (width == 1 || width == 2 || width == 4 || width == 8))
            || (kind == 'f' && (width == 2 || width == 4 || width == 8)),
            "array dtype must be boolean, integer or real");
    require(name[0] == '<' || name[0] == '>' || (name[0] == '|' && width == 1),
            "array byte order must be explicit");
    if (width == 1) name[0] = '|';
    big = name[0] == '>';
}

double Type::decode(const unsigned char* ptr) const {
    std::uint64_t value = 0;
    for (std::size_t i = 0; i < width; ++i)
        value |= std::uint64_t(ptr[big ? width - 1 - i : i]) << (8 * i);
    if (kind == 'f') {
        if (width == 8) return std::bit_cast<double>(value);
        if (width == 4) return std::bit_cast<float>(static_cast<std::uint32_t>(value));
        const int exponent = static_cast<int>((value >> 10) & 31);
        const int fraction = static_cast<int>(value & 1023);
        if (exponent == 31) {
            if (fraction) return std::numeric_limits<double>::quiet_NaN();
            return (value & 32768) ? -INFINITY : INFINITY;
        }
        const auto magnitude = exponent ? std::ldexp(1024.0 + fraction, exponent - 25)
                                        : std::ldexp(double(fraction), -24);
        return (value & 32768) ? -magnitude : magnitude;
    }
    if (kind == 'b' && value > 1) throw std::runtime_error("invalid boolean array element");
    bool negative = kind == 'i' && (value >> (8 * width - 1));
    if (negative) {
        value = 0 - value;
        if (width != 8) value &= (std::uint64_t{1} << (8 * width)) - 1;
    }
    if (value && std::bit_width(value >> std::countr_zero(value)) > 53)
        throw std::runtime_error("array integer loses precision in binary64");
    return negative ? -double(value) : double(value);
}

void Type::encode(double v, unsigned char* ptr) const {
    std::uint64_t bits = 0;
    if (kind == 'f') {
        if (width == 8) bits = std::bit_cast<std::uint64_t>(v);
        else {
            if (std::isfinite(v) && std::abs(v) > std::numeric_limits<float>::max())
                throw std::runtime_error("array value overflows float32");
            bits = std::bit_cast<std::uint32_t>(static_cast<float>(v));
        }
    } else {
        const double bound = std::ldexp(1., kind == 'b' ? 1 : int(width * 8) - (kind == 'i'));
        if (!(v >= (kind == 'i' ? -bound : 0.) && v < bound && std::trunc(v) == v))
            throw std::runtime_error("invalid integer or boolean array output");
        bits = v < 0 ? static_cast<std::uint64_t>(static_cast<std::int64_t>(v))
                     : static_cast<std::uint64_t>(v);
    }
    for (std::size_t i = 0; i < width; ++i) ptr[i] = static_cast<unsigned char>(bits >> (8 * i));
}

namespace {

std::uint64_t number(View bytes, std::size_t offset, unsigned width) {
    require(offset <= bytes.size() && width <= bytes.size() - offset, "truncated binary header");
    std::uint64_t value = 0;
    for (unsigned i = 0; i < width; ++i)
        value |= std::uint64_t(bytes[offset + i]) << (8 * i);
    return value;
}

struct Header {
    Type type;
    Dims shape;
    bool fortran;
    std::size_t offset;
};

// NPY uses a literal dictionary. Only accept the three fields of a numeric
// array. In particular, never evaluate Python or deserialize object arrays.
class Literal {
    std::string_view text;
    void space() {
        while (!text.empty() && (text.front() == ' ' || text.front() == '\t'))
            text.remove_prefix(1);
    }
    bool take(std::string_view token) {
        space();
        if (!text.starts_with(token)) return false;
        text.remove_prefix(token.size());
        return true;
    }
    void expect(std::string_view token) { require(take(token), "invalid NPY literal"); }
    std::string quoted() {
        space();
        require(!text.empty() && (text.front() == '\'' || text.front() == '"'), "invalid NPY string");
        const char quote = text.front();
        text.remove_prefix(1);
        const auto end = text.find(quote);
        require(end != std::string_view::npos, "unterminated NPY string");
        std::string result(text.substr(0, end));
        text.remove_prefix(end + 1);
        return result;
    }
    Dims dimensions() {
        Dims shape;
        expect("(");
        if (take(")")) return shape;
        for (;;) {
            space();
            std::size_t n{};
            auto parsed = std::from_chars(text.data(), text.data() + text.size(), n);
            require(parsed.ec == std::errc() && shape.size() < max_rank, "invalid NPY shape");
            require(parsed.ptr == text.data() + 1 || text.front() != '0', "invalid NPY dimension");
            text.remove_prefix(static_cast<std::size_t>(parsed.ptr - text.data()));
            shape.push_back(n);
            if (take(")")) {
                require(shape.size() > 1, "NPY shape is not a tuple");
                return shape;
            }
            expect(",");
            if (take(")")) return shape;
        }
    }
public:
    explicit Literal(std::string_view source) : text(source) {}
    Header parse(std::size_t offset) {
        std::string descriptor;
        Dims shape;
        bool fortran = false;
        unsigned mask = 0;
        expect("{");
        for (unsigned i = 0; i < 3; ++i) {
            if (i) expect(",");
            const auto key = quoted();
            expect(":");
            if (key == "descr") { descriptor = quoted(); mask |= 1; }
            else if (key == "shape") { shape = dimensions(); mask |= 2; }
            else if (key == "fortran_order") {
                if (take("True")) fortran = true;
                else expect("False");
                mask |= 4;
            } else throw std::runtime_error("unknown NPY field");
        }
        take(",");
        expect("}");
        space();
        require(text.empty() && mask == 7, "malformed or duplicate NPY field");
        return {Type(descriptor), std::move(shape), fortran, offset};
    }
};

Header npy(View raw, std::size_t size) {
    constexpr unsigned char magic[] = {147, 'N', 'U', 'M', 'P', 'Y'};
    require(raw.size() >= 10 && std::equal(std::begin(magic), std::end(magic), raw.begin())
            && raw[6] >= 1 && raw[6] <= 3 && raw[7] == 0, "unsupported NPY header");
    const unsigned width = raw[6] == 1 ? 2u : 4u;
    const auto length = number(raw, 8, width);
    const auto offset = 8 + std::size_t{width} + length;
    require(length > 0 && length <= max_header && offset <= raw.size() && offset % 16 == 0
            && raw[offset - 1] == '\n', "invalid NPY header length");
    auto header = Literal({reinterpret_cast<const char*>(raw.data() + 8 + width), length - 1}).parse(offset);
    require(offset <= size && product(header.shape, std::numeric_limits<std::size_t>::max() / header.type.width)
            * header.type.width == size - offset, "NPY body length mismatch");
    return header;
}

Header npy(const File& file) {
    return npy(file.read(0, std::min(file.size(), max_header + 12)), file.size());
}

template<class Read> Array decode_npy(const Header& h, Span lo, Span hi, Read read) {
    const Box box(h.shape, lo, hi);
    Array result{box.shape, std::vector<double>(box.count), h.type.name};
    if (!box.count) return result;
    const auto src = strides(h.shape, h.fortran);
    const auto dst = strides(box.shape, false);
    const auto rank = h.shape.size();
    // Combine whole adjacent axes into a single read, including the common
    // case of contiguous arrays. Bound the read buffer regardless of shape.
    std::size_t run = 1, axes = 0;
    for (; axes < rank; ++axes) {
        const auto axis = h.fortran ? axes : rank - 1 - axes;
        run *= box.shape[axis];
        if (box.shape[axis] != h.shape[axis]) break;
    }
    const auto width = h.type.width;
    for (std::size_t base = 0; base < box.count; base += run) {
        std::size_t start = 0, index = base;
        for (std::size_t k = 0; k < rank; ++k) {
            const auto axis = h.fortran ? k : rank - 1 - k;
            start += (box.lo[axis] + index % box.shape[axis]) * src[axis];
            index /= box.shape[axis];
        }
        for (std::size_t i = 0; i < run;) {
            auto count = std::min(run - i, std::size_t{131072});
            const auto bytes = read(h.offset + (start + i) * width, count * width);
            for (std::size_t j = 0; j < count; ++j) {
                std::size_t out = base + i + j;
                if (h.fortran && rank > 1) {
                    std::size_t q = out;
                    out = 0;
                    for (std::size_t d = 0; d < rank; ++d) {
                        out += (q % box.shape[d]) * dst[d];
                        q /= box.shape[d];
                    }
                }
                result.data[out] = h.type.decode(bytes.data() + j * width);
            }
            i += count;
        }
    }
    return result;
}

class Output {
    Path filename;
    int fd;
public:
    explicit Output(const Path& path) : filename(path.string() + ".tmp.XXXXXX") {
        require(path.native().find('\0') == std::string::npos, "invalid output path");
        std::string location = filename.string();
        fd = ::mkstemp(location.data());
        wf::sys::require_io(fd >= 0, "cannot stage NPY output");
        filename = location;
    }
    ~Output() {
        if (fd >= 0) ::close(fd);
        ::unlink(filename.c_str());
    }
    Output(const Output&) = delete;
    Output& operator=(const Output&) = delete;
    void append(const void* data, std::size_t size) {
        auto p = static_cast<const unsigned char*>(data);
        while (size) {
            const auto n = ::write(fd, p, size);
            if (n < 0 && errno == EINTR) continue;
            wf::sys::require_io(n > 0, "cannot write NPY output");
            size -= static_cast<std::size_t>(n);
            p += n;
        }
    }
    void publish(const Path& path) {
        wf::sys::require_io(::fsync(fd) == 0, "cannot synchronize NPY file");
        const auto rc = ::close(fd);
        fd = -1;
        wf::sys::require_io(rc == 0, "cannot close NPY file");
        require(::link(filename.c_str(), path.c_str()) == 0, "cannot publish NPY file without replacement");
    }
};

} // namespace

template<class Data>
void save(const Path& path, Span shape, const Data& data, const Type& type) {
    require(!type.big && !(type.kind == 'f' && type.width == 2), "unsupported output dtype");
    require(product(shape, resident_values()) == data.size(), "NPY output shape mismatch");
    std::string header = "{'descr': '" + type.name + "', 'fortran_order': False, 'shape': (";
    for (auto n : shape) header += std::to_string(n) + ", ";
    if (!shape.empty()) header.resize(header.size() - (shape.size() == 1 ? 1 : 2));
    header += "), }";
    if (!shape.empty()) header.append(21 - std::to_string(shape[0]).size(), ' ');
    header.append(64 - (10 + header.size() + 1) % 64, ' ');
    header.push_back('\n');
    const unsigned char prefix[] = {147, 'N', 'U', 'M', 'P', 'Y', 1, 0,
        static_cast<unsigned char>(header.size()), static_cast<unsigned char>(header.size() >> 8)};
    Output file(path);
    file.append(prefix, sizeof(prefix));
    file.append(header.data(), header.size());
    Bytes buffer(65536);
    std::size_t used = 0;
    for (std::size_t i = 0; i < data.size(); ++i) {
        type.encode(data[i], buffer.data() + used);
        used += type.width;
        if (used == buffer.size()) {
            file.append(buffer.data(), used);
            used = 0;
        }
    }
    file.append(buffer.data(), used);
    file.publish(path);
}

Bytes inflate_exact(View input, std::size_t expected, int window) {
    require(expected && expected <= max_payload && input.size() <= (max_payload + (1 << 20)),
            "compressed array exceeds budget");
    z_stream stream{};
    require(inflateInit2(&stream, window) == Z_OK, "cannot initialize inflater");
    struct End {
        z_stream* stream;
        explicit End(z_stream* s) : stream(s) {}
        End(const End&) = delete;
        End& operator=(const End&) = delete;
        ~End() { inflateEnd(stream); }
    } end{&stream};
    stream.next_in = const_cast<unsigned char*>(input.data());
    stream.avail_in = static_cast<uInt>(input.size());
    Bytes result;
    // Grow only when the stream actually produces more bytes.
    for (;;) {
        const auto before = result.size();
        result.resize(std::min(expected + 1, before + (256 << 10)));
        stream.next_out = result.data() + before;
        stream.avail_out = static_cast<uInt>(result.size() - before);
        const auto rc = inflate(&stream, Z_NO_FLUSH);
        require(stream.total_out <= expected, "compressed array larger than declared");
        if (rc == Z_STREAM_END) {
            require(stream.total_out == expected && stream.avail_in == 0,
                    "compressed array length mismatch");
            result.resize(expected);
            return result;
        }
        require(rc == Z_OK && !stream.avail_out && stream.total_out > before, "bad compressed array");
    }
}

namespace {

struct Member {
    std::size_t start, compressed, size;
    unsigned method;
    std::uint32_t checksum;
};

// np.savez uses ZIP64 size fields in local headers even for small members.
// The central directory is ordinary ZIP32 for the bounded archives accepted here.
std::map<std::string, Member> directory(const File& file) {
    require(file.size() >= 22 && file.size() <= 0xffffffffULL, "NPZ size outside bounds");
    const auto end = file.read(file.size() - 22, 22);
    const auto count = number(end, 10, 2);
    const auto bytes = number(end, 12, 4);
    const auto start = number(end, 16, 4);
    require(number(end, 0, 4) == 0x06054b50 && number(end, 4, 4) == 0
            && number(end, 8, 2) == count && number(end, 20, 2) == 0
            && count <= 4096 && bytes <= (1 << 20) && start + bytes == file.size() - 22,
            "unsupported NPZ central directory");
    const auto central = file.read(start, bytes);
    std::map<std::string, Member> entries;
    std::vector<std::pair<std::size_t, std::size_t>> ranges;
    std::size_t pos = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const auto entry = View(central).subspan(pos);
        require(number(entry, 0, 4) == 0x02014b50 && number(entry, 34, 2) == 0,
                "invalid NPZ entry");
        const auto flags = number(entry, 8, 2);
        const auto method = number(entry, 10, 2);
        const auto crc = number(entry, 16, 4);
        const auto compressed = number(entry, 20, 4);
        const auto size = number(entry, 24, 4);
        const auto length = number(entry, 28, 2);
        const auto row_size = 46 + length + number(entry, 30, 2) + number(entry, 32, 2);
        const auto local = number(entry, 42, 4);
        require((flags & ~std::uint64_t{0x806}) == 0 && (method == 0 || method == 8)
                && size >= 10 && size <= max_payload && (method || compressed == size)
                && compressed > 0 && compressed <= max_payload + (1 << 20)
                && row_size <= entry.size() && length > 4 && length <= 1024,
                "unsupported NPZ metadata or compression");
        std::string filename(reinterpret_cast<const char*>(entry.data() + 46), length);
        require(filename.ends_with(".npy") && filename.find_first_of("/\\") == std::string::npos
                && filename.find('\0') == std::string::npos, "NPZ requires flat NPY keys");
        const auto head = file.read(local, 30);
        const auto extra = number(head, 28, 2);
        require(number(head, 0, 4) == 0x04034b50 && number(head, 6, 2) == flags
                && number(head, 8, 2) == method && number(head, 14, 4) == crc
                && number(head, 26, 2) == length && extra <= 1024, "inconsistent NPZ headers");
        const auto metadata = file.read(local + 30, length + extra);
        require(length <= metadata.size() &&
                std::equal(metadata.begin(), metadata.begin() + static_cast<std::ptrdiff_t>(length),
                           entry.begin() + 46),
                "inconsistent NPZ filename");
        auto local_size = number(head, 22, 4);
        auto local_compressed = number(head, 18, 4);
        auto fields = View(metadata).subspan(length);
        while (!fields.empty()) {
            const auto key = number(fields, 0, 2);
            const auto n = number(fields, 2, 2);
            require(n + 4 <= fields.size(), "invalid NPZ extra fields");
            if (key == 1) {
                require(local_size == 0xffffffff && local_compressed == 0xffffffff && n == 16,
                        "invalid NPZ ZIP64 sizes");
                local_size = number(fields, 4, 8);
                local_compressed = number(fields, 12, 8);
            }
            fields = fields.subspan(4 + n);
        }
        const auto begin = local + 30 + length + extra;
        require(begin + compressed <= start && size == local_size && compressed == local_compressed,
                "inconsistent NPZ size");
        ranges.emplace_back(local, begin + compressed);
        filename.resize(length - 4);
        require(entries.emplace(filename, Member{begin, compressed, size, static_cast<unsigned>(method),
                static_cast<std::uint32_t>(crc)}).second, "duplicate NPZ key");
        pos += row_size;
    }
    require(pos == bytes, "inconsistent NPZ directory length");
    std::sort(ranges.begin(), ranges.end());
    std::size_t next = 0;
    for (const auto& [begin, after] : ranges) {
        require(begin == next, "overlap or gap between NPZ members");
        next = after;
    }
    require(next == start, "unexpected content before NPZ directory");
    return entries;
}

// Read stored and raw DEFLATE members with the same bounded decoder.
template<class Sink>
void read_member(const File& file, const Member& member, Sink&& sink) {
    constexpr std::size_t block = 65536;
    Bytes buffer(member.method ? block : 0);
    std::size_t consumed = 0, written = 0;
    uLong checksum = 0;
    const auto append = [&](Bytef* data, std::size_t count) {
        require(count <= member.size - written, "oversized NPZ member");
        sink(data, count);
        checksum = crc32(checksum, data, static_cast<uInt>(count));
        written += count;
    };
    z_stream stream{};
    if (member.method) require(inflateInit2(&stream, -MAX_WBITS) == Z_OK, "cannot initialize inflater");
    struct End {
        z_stream* stream;
        explicit End(z_stream* s) : stream(s) {}
        End(const End&) = delete;
        End& operator=(const End&) = delete;
        ~End() { if (stream) inflateEnd(stream); }
    } end{member.method ? &stream : nullptr};
    while (consumed < member.compressed) {
        auto data = file.read(member.start + consumed, std::min(block, member.compressed - consumed));
        consumed += data.size();
        if (!member.method) {
            append(data.data(), data.size());
            continue;
        }
        stream.next_in = data.data();
        stream.avail_in = static_cast<uInt>(data.size());
        for (;;) {
            stream.next_out = buffer.data();
            stream.avail_out = static_cast<uInt>(block);
            const auto rc = inflate(&stream, Z_NO_FLUSH);
            append(buffer.data(), block - stream.avail_out);
            if (rc == Z_STREAM_END) {
                require(!stream.avail_in && consumed == member.compressed, "trailing NPZ data");
                break;
            }
            require(rc == Z_OK, "invalid compressed NPZ member");
            if (!stream.avail_in && consumed < member.compressed) break;
        }
    }
    require(written == member.size && checksum == member.checksum, "NPZ checksum or size mismatch");
}

} // namespace

PagedArchive unpack_npz(const Path& path, const Path& parent, std::initializer_list<std::string> names) {
    const File file(path);
    const auto entries = directory(file);
    require(entries.size() == names.size(), "unexpected NPZ members");
    const auto scratch = std::make_shared<disk::Scratch>(parent);
    PagedArchive archive;
    // ZIP32 sizes and the directory's entry limit bound the sum below 2^44.
    static_assert(sizeof(off_t) >= 8);
    std::size_t end = 0;
    for (const auto& name : names) {
        const auto it = entries.find(name);
        require(it != entries.end(), "missing NPZ key: " + name);
        const auto start = end;
        read_member(file, it->second, [&](Bytef* data, std::size_t size) {
            scratch->transfer(true, static_cast<off_t>(end), data, size);
            end += size;
        });
        const auto read = [scratch, start, size = end - start](std::size_t offset, std::size_t count) {
            require(offset <= size && count <= size - offset, "truncated array file");
            Bytes bytes(count);
            scratch->transfer(false, static_cast<off_t>(start + offset), bytes.data(), count);
            return bytes;
        };
        const auto size = end - start;
        const auto header = npy(read(0, std::min(size, max_header + 12)), size);
        archive.emplace(name, PagedMember{header.shape, [read, header](Span lo, Span hi) {
            return decode_npy(header, lo, hi, read);
        }});
    }
    return archive;
}
} // namespace wf::flow::arrays

namespace wf::flow {

std::vector<std::size_t> array_shape(const Path& path) {
    if (std::filesystem::is_directory(path)) return arrays::zarr_shape(path);
    return arrays::npy(arrays::File(path)).shape;
}

Array load_crop(const Path& path, std::span<const std::size_t> lo, std::span<const std::size_t> hi) {
    if (std::filesystem::is_directory(path)) return arrays::zarr_crop(path, lo, hi);
    const arrays::File file(path);
    return arrays::decode_npy(arrays::npy(file), lo, hi,
        [&](std::size_t start, std::size_t count) { return file.read(start, count); });
}

void arrays::npy_bytes(const Path& path, Span lo, Span hi, unsigned char* output) {
    const File file(path);
    const auto h = npy(file);
    require(h.shape.size() == 3 && !h.fortran && h.type.kind == 'u' && h.type.width == 1,
            "expected a C-order rank-three uint8 NPY array");
    const Box box(h.shape, lo, hi);
    if (!box.count) return;
    const auto row = box.shape[1]*h.shape[2];
    for (std::size_t z = box.lo[0]; z < box.hi[0]; ++z) {
        // One read per plane covers the selected rows at full width.
        const auto block = file.read(h.offset + (z*h.shape[1]+box.lo[1])*h.shape[2], row);
        for (std::size_t y = 0; y < box.shape[1]; ++y)
            std::copy_n(block.data() + y*h.shape[2] + box.lo[2], box.shape[2],
                        output + ((z-box.lo[0])*box.shape[1]+y)*box.shape[2]);
    }
}

Array load_crop(const Path& path, Shape lo, Shape hi) {
    return load_crop(path, arrays::Span(lo), arrays::Span(hi));
}

Array load_array(const Path& path) {
    return load_crop(path, arrays::Span{}, arrays::Span{});
}

static arrays::Bytes npz_data(const Path& path, const std::string& key,
                              std::size_t limit = arrays::max_payload) {
    using namespace arrays;
    const File file(path);
    const auto entries = directory(file);
    const auto it = entries.find(key);
    require(it != entries.end(), "missing NPZ key: " + key);
    const Member& member = it->second;
    require(member.size <= limit, "NPZ member too large: " + key);
    Bytes data;
    data.reserve(member.size);
    read_member(file, member, [&](const Bytef* bytes, std::size_t n) {
        data.insert(data.end(), bytes, bytes + n);
    });
    return data;
}

Array load_npz(const Path& path, const std::string& key) {
    return arrays::bounded_npz(path, key, arrays::max_payload);
}

Array arrays::bounded_npz(const Path& path, const std::string& key, std::size_t limit) {
    auto data = npz_data(path,key,limit);
    return decode_npy(npy(data, data.size()), {}, {},
        [&](std::size_t start, std::size_t count) { return View(data).subspan(start, count); });
}

// Keep the bounded NPZ member at its original element width. A single decoded
// vector is the working set, including for channel-first and Fortran arrays.
std::function<std::vector<double>(std::size_t)> arrays::npz_vectors(
    const Path& path, const std::string& key, Shape shape) {
    const auto data = std::make_shared<const Bytes>(npz_data(path,key));
    const auto h = npy(*data, data->size());
    require(h.shape.size() == 4, "expected rank-four NPZ vector field");
    const bool last = std::equal(shape.begin(),shape.end(),h.shape.begin());
    require(last || std::equal(shape.begin(),shape.end(),h.shape.begin()+1),
            "NPZ vector field differs from tile");
    const auto channels = last ? h.shape.back() : h.shape.front();
    const auto count = product(shape,resident_values());
    require(count && channels && channels <= resident_values(), "invalid NPZ vector field size");
    // Check the complete field even if a later AFV curve samples only a
    // handful of vectors. No expanded volume is allocated during validation.
    for (auto pos=h.offset; pos<data->size(); pos+=h.type.width) {
        const auto v=h.type.decode(data->data()+pos);
        if (!(std::abs(v)<=std::numeric_limits<float>::max()))
            throw std::runtime_error("invalid FP32 vector field value");
    }
    const auto stride = strides(h.shape,h.fortran);
    return [=](std::size_t index) {
        require(index < count, "NPZ vector index outside tile");
        std::size_t start = 0;
        for (std::size_t d = 3; d-- > 0;) {
            start += index % shape[d] * stride[last ? d : d+1];
            index /= shape[d];
        }
        std::vector<double> values(channels);
        for (std::size_t c=0; c<channels; ++c) {
            const auto pos = start + c * (last ? stride.back() : stride.front());
            values[c] = h.type.decode(data->data()+h.offset+pos*h.type.width);
        }
        return values;
    };
}

std::vector<std::string> npz_keys(const Path& path) {
    std::vector<std::string> result;
    for (const auto& item : arrays::directory(arrays::File(path))) result.push_back(item.first);
    return result;
}

void save_array(const Path& path, const Array& array, const std::string& dtype) {
    arrays::save(path, array.shape, array.data, arrays::Type(dtype));
}

// Keep canonical NPY encoding and the original per-array admission limits.
// Decode whole X runs where possible, using one open descriptor per input.
session_grid::ObservedGrid session_grid::stage_grid(const Path& dir, Shape shape,
        const Path& target, const Path& weights, const Path& mask, const Path& fixed,
        const Path& reference, const Path& penalty) {
    using namespace arrays;
    const auto count = product(shape, resident_values());
    require(count && count <= spill_nodes, "prepared node limit exceeded");
    ObservedGrid result;
    for (auto& channel : result.target) channel = PagedVector(count);
    result.weights = PagedVector(count);
    const auto read = [&](const File& file, const Dims& dims, auto emit) {
        const auto header = npy(file);
        require(header.shape == dims, "prepared grid shape mismatch");
        const auto total = product(dims, resident_values());
        const auto [nz, ny, nx] = shape;
        constexpr std::size_t strip = 8192;
        const auto dz = std::max<std::size_t>(1, strip / (ny * nx));
        const auto dy = std::max<std::size_t>(1, strip / nx);
        std::size_t index = 0;
        for (std::size_t z = 0; z < nz; z += dz)
            for (std::size_t y = 0; y < ny; y += dy)
                for (std::size_t x = 0; x < nx; x += strip) {
                    Dims lo{z, y, x}, hi{std::min(nz, z+dz), std::min(ny, y+dy), std::min(nx, x+strip)};
                    if (dims.size() == 4) {
                        lo.push_back(0);
                        hi.push_back(3);
                    }
                    const auto tile = decode_npy(header, lo, hi,
                        [&](std::size_t start, std::size_t size) { return file.read(start, size); });
                    for (double v : tile.data) emit(index++, v);
                }
        require(index == total, "incomplete staged grid");
    };
    const Dims dims(shape.begin(), shape.end()), xyz{shape[0], shape[1], shape[2], 3};
    read(File(target), xyz, [&](std::size_t i, double v) {
        result.target[i%3][i/3] = arithmetic::checked(v);
    });
    read(File(weights), dims, [&](std::size_t i, double v) {
        require(arithmetic::checked(v) > 0, "expected positive finite value");
        result.weights[i] = v;
    });
    PagedVector support(count);
    read(File(mask), dims, [&](std::size_t i, double v) {
        require(v == 0 || v == 1, "invalid mask");
        result.observed += v == 1;
        support[i] = v;
    });
    if (!fixed.empty()) {
        result.fixed = PagedVector(count);
        read(File(fixed), dims, [&](std::size_t i, double v) {
            if (!std::isnan(v)) {
                arithmetic::checked(v);
                ++result.anchors;
            }
            result.fixed[i] = v;
        });
    }
    require(reference.empty() == penalty.empty(), "incomplete reference");
    if (!reference.empty()) {
        result.reference = PagedVector(count);
        read(File(reference), dims, [&](std::size_t i, double v) {
            result.reference[i] = arithmetic::checked(v);
        });
        const File file(penalty);
        const auto header = npy(file);
        if (header.shape.empty()) {
            const auto scalar = decode_npy(header, {}, {}, [&](std::size_t start, std::size_t size) {
                return file.read(start, size);
            });
            const double value = arithmetic::checked(scalar.data.at(0));
            require(value >= 0, "negative reference weight");
            result.penalty = PagedVector(1);
            result.penalty[0] = value;
            result.penalties = value > 0 ? count : 0;
        } else {
            result.penalty = PagedVector(count);
            read(file, dims, [&](std::size_t i, double v) {
                require(arithmetic::checked(v) >= 0, "negative reference weight");
                result.penalty[i] = v;
                result.penalties += v > 0;
            });
        }
    }
    struct Channels {
        const ObservedGrid& grid;
        std::size_t size() const { return grid.weights.size() * 3; }
        double operator[](std::size_t i) const { return grid.target[i%3][i/3]; }
    };
    save(dir/"target.npy", xyz, Channels{result}, Type("<f8"));
    save(dir/"weights.npy", dims, result.weights, Type("<f8"));
    save(dir/"observed.npy", dims, support, Type("|b1"));
    return result;
}

void session_grid::save_field(const Path& path, Shape shape, const PagedVector& values) {
    arrays::save(path, shape, values, arrays::Type("<f8"));
}

} // namespace wf::flow
