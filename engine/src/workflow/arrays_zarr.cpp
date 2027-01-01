#include "arrays_detail.hpp"
#include "surface_pool.hpp"
#include "wf/json.hpp"

#include <array>
#include <atomic>
#include <charconv>
#include <cstdlib>
#include <dlfcn.h>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <string_view>
#include <zlib.h>

namespace wf::flow::arrays {
namespace {

constexpr std::size_t chunk_limit = 256u << 20;

struct Layout {
    Type type;
    Dims shape, chunks;
    std::string codec, separator;
    bool fortran;
    std::size_t bytes;
    bool zero_fill = false; // an absent chunk holds zeros
    bool has_fill_numeric = false;
    double fill_numeric = 0.0;
    bool delta = false;
    std::size_t shuffle = 0;
    bool prefix = false; // Zarr v3 default chunk keys start with "c".
    bool crc32c = false;
    bool zstd_checksum = false;
    Dims stride = strides(chunks, fortran);
};

Dims dimensions(const Json& input) {
    const auto& values = input.array();
    require(!values.empty() && values.size() <= max_rank, "invalid Zarr rank");
    Dims result;
    for (const auto& entry : values) {
        const auto n = entry.size_value();
        require(n && n <= (std::size_t{1} << 52), "invalid Zarr dimension");
        result.push_back(n);
    }
    return result;
}

Layout metadata_v2(const Json& meta) {
    require(meta.at("zarr_format").integer() == 2, "expected Zarr v2 metadata");
    Type type(meta.at("dtype").str());
    auto shape = dimensions(meta.at("shape"));
    auto chunks = dimensions(meta.at("chunks"));
    require(shape.size() == chunks.size(), "Zarr chunk rank mismatch");
    const auto n = product(chunks, chunk_limit / type.width);
    const auto& order = meta.at("order").str();
    const auto separator = meta.has("dimension_separator") ? meta.at("dimension_separator").str() : ".";
    require((order == "C" || order == "F") && (separator == "." || separator == "/"),
            "unsupported Zarr layout");
    const auto& compressor = meta.at("compressor");
    std::string codec;
    if (!compressor.is_null()) {
        codec = compressor.at("id").str();
        require(codec == "zlib" || codec == "gzip" || codec == "blosc" || codec == "zstd" || codec == "lz4",
                "unsupported Zarr compressor");
    }
    const bool zero_fill = !meta.has("fill_value") || meta.at("fill_value").is_null() ||
        (meta.at("fill_value").is_number() && meta.at("fill_value").number() == 0);
    bool has_fill_numeric = false;
    double fill_numeric = 0.0;
    if (!meta.has("fill_value") || meta.at("fill_value").is_null()) {
        has_fill_numeric = true;
        fill_numeric = 0.0;
    } else if (meta.at("fill_value").is_number()) {
        has_fill_numeric = true;
        fill_numeric = meta.at("fill_value").number();
    } else if (meta.at("fill_value").is_bool()) {
        has_fill_numeric = true;
        fill_numeric = meta.at("fill_value").boolean() ? 1.0 : 0.0;
    } else if (meta.at("fill_value").is_string() && type.kind == 'f') {
        const auto& fv = meta.at("fill_value").str();
        if (fv == "NaN") { has_fill_numeric = true; fill_numeric = std::numeric_limits<double>::quiet_NaN(); }
        else if (fv == "Infinity") { has_fill_numeric = true; fill_numeric = std::numeric_limits<double>::infinity(); }
        else if (fv == "-Infinity") { has_fill_numeric = true; fill_numeric = -std::numeric_limits<double>::infinity(); }
    }
    Layout layout{type, std::move(shape), std::move(chunks), codec, separator, order == "F",
                  n * type.width, zero_fill, has_fill_numeric, fill_numeric};
    // Admit only length-preserving transforms. The compressed size bound and
    // the exact padded extent apply before and after each filter.
    const auto& filters = meta.at("filters");
    if (!filters.is_null()) for (const auto& filter : filters.array()) {
        const auto& id = filter.at("id").str();
        if (id == "delta") {
            require(!layout.delta && !layout.shuffle && (type.kind == 'u' || type.kind == 'i') &&
                    Type(filter.at("dtype").str()).name == type.name &&
                    (!filter.has("astype") || Type(filter.at("astype").str()).name == type.name) &&
                    filter.object().size() == (filter.has("astype") ? 3u : 2u),
                    "unsupported Zarr delta filter");
            layout.delta = true;
        } else if (id == "shuffle") {
            const auto width = filter.has("elementsize") ? filter.at("elementsize").size_value() : 4u;
            require(!layout.shuffle && width && width <= 8 && layout.bytes % width == 0 &&
                    filter.object().size() == (filter.has("elementsize") ? 2u : 1u),
                    "unsupported Zarr shuffle filter");
            layout.shuffle = width;
        } else throw std::runtime_error("unsupported Zarr filter");
    }
    return layout;
}

void keys(const Json& value, std::initializer_list<std::string_view> allowed) {
    for (const auto& entry : value.object())
        require(std::find(allowed.begin(), allowed.end(), entry.first) != allowed.end(),
                "unsupported Zarr v3 metadata key: " + entry.first);
}

const Json& configuration(const Json& item, std::initializer_list<std::string_view> allowed) {
    static const Json empty(Json::Object{});
    keys(item, {"name", "configuration"});
    const auto& config = item.has("configuration") ? item.at("configuration") : empty;
    keys(config, allowed);
    return config;
}

Type bytes_type(const Json& codec, const std::string& dtype) {
    static const std::map<std::string, std::string> types{
        {"bool", "b1"}, {"int8", "i1"}, {"int16", "i2"}, {"int32", "i4"}, {"int64", "i8"},
        {"uint8", "u1"}, {"uint16", "u2"}, {"uint32", "u4"}, {"uint64", "u8"},
        {"float16", "f2"}, {"float32", "f4"}, {"float64", "f8"}};
    const auto it = types.find(dtype);
    require(it != types.end(), "unsupported Zarr v3 data type");
    require(codec.at("name").str() == "bytes", "expected Zarr v3 bytes codec");
    const auto& config = configuration(codec, {"endian"});
    require(it->second.back() == '1' || config.has("endian"), "missing Zarr v3 byte order");
    const auto endian = config.has("endian") ? config.at("endian").str() : "little";
    require(endian == "little" || endian == "big", "invalid Zarr v3 byte order");
    return Type((endian == "big" ? ">" : "<") + it->second);
}

void check_blosc(const Json& codec) {
    const auto& config = configuration(codec, {"typesize", "cname", "clevel", "shuffle", "blocksize"});
    if (config.has("typesize"))
        require(config.at("typesize").size_value() > 0, "invalid Blosc element size");
    if (config.has("clevel"))
        require(config.at("clevel").size_value() <= 9, "invalid Blosc compression level");
    if (config.has("blocksize")) (void)config.at("blocksize").size_value();
    if (config.has("cname")) {
        const auto& name = config.at("cname").str();
        require(name == "lz4" || name == "lz4hc" || name == "blosclz" || name == "snappy" ||
                name == "zlib" || name == "zstd", "unknown Blosc compressor");
    }
    if (config.has("shuffle")) {
        const auto& shuffle = config.at("shuffle").str();
        require(shuffle == "noshuffle" || shuffle == "shuffle" || shuffle == "bitshuffle",
                "invalid Blosc shuffle");
    }
}

bool zero_fill_v3(const Type& type, const Json& fill) {
    if (type.kind == 'b') return !fill.boolean();
    if (type.kind == 'f') {
        if (fill.is_number()) return fill.number() == 0;
        require(fill.str() == "NaN" || fill.str() == "Infinity" || fill.str() == "-Infinity",
                "invalid Zarr floating fill");
        return false;
    }
    if (type.kind == 'u') {
        const auto value = fill.size_value();
        require(value <= (std::numeric_limits<std::uint64_t>::max() >> (64 - type.width * 8)),
                "invalid Zarr unsigned fill");
        return value == 0;
    }
    const auto value = fill.integer();
    const auto limit = std::numeric_limits<std::int64_t>::max() >> (64 - type.width * 8);
    require(value >= -limit - 1 && value <= limit, "invalid Zarr signed fill");
    return value == 0;
}

double numeric_fill_v3(const Type& type, const Json& fill) {
    if (type.kind == 'b') return fill.boolean() ? 1.0 : 0.0;
    if (type.kind == 'f') {
        if (fill.is_number()) return fill.number();
        const auto& s = fill.str();
        if (s == "NaN") return std::numeric_limits<double>::quiet_NaN();
        if (s == "Infinity") return std::numeric_limits<double>::infinity();
        if (s == "-Infinity") return -std::numeric_limits<double>::infinity();
        throw std::runtime_error("invalid Zarr floating fill");
    }
    if (type.kind == 'u') return static_cast<double>(fill.size_value());
    return static_cast<double>(fill.integer());
}

Layout metadata_v3(const Json& meta) {
    keys(meta, {"zarr_format", "node_type", "shape", "chunk_grid", "chunk_key_encoding",
                "data_type", "fill_value", "codecs", "attributes", "dimension_names",
                "storage_transformers"});
    require(meta.at("zarr_format").integer() == 3 && meta.at("node_type").str() == "array",
            "expected a Zarr v3 array");
    require(!meta.has("storage_transformers") || meta.at("storage_transformers").array().empty(),
            "unsupported Zarr storage transformer");
    auto shape = dimensions(meta.at("shape"));
    if (meta.has("attributes")) (void)meta.at("attributes").object();
    if (meta.has("dimension_names") && !meta.at("dimension_names").is_null()) {
        const auto& axes = meta.at("dimension_names").array();
        require(axes.size() == shape.size(), "wrong Zarr dimension name count");
        for (const auto& axis : axes) require(axis.is_null() || axis.is_string(), "invalid axis name");
    }
    const auto& grid = meta.at("chunk_grid");
    require(grid.at("name").str() == "regular", "expected a regular Zarr chunk grid");
    auto chunks = dimensions(configuration(grid, {"chunk_shape"}).at("chunk_shape"));
    require(shape.size() == chunks.size(), "Zarr chunk rank mismatch");
    const auto& key = meta.at("chunk_key_encoding");
    const bool prefix = key.at("name").str() == "default";
    require(prefix || key.at("name").str() == "v2", "unsupported Zarr chunk keys");
    const auto& config = configuration(key, {"separator"});
    const auto separator = config.has("separator") ? config.at("separator").str() : (prefix ? "/" : ".");
    require(separator == "." || separator == "/", "invalid Zarr chunk separator");

    // An optional transpose, a fixed-width serializer, at most one compressor
    // and a final checksum.
    // Reject other pipelines before reading any chunks, including sparse ones.
    const auto& codecs = meta.at("codecs").array();
    require(!codecs.empty() && codecs.size() <= 4, "unsupported Zarr v3 codec count");
    const std::size_t serializer = codecs.front().at("name").str() == "transpose" ? 1 : 0;
    require(serializer < codecs.size(), "missing Zarr v3 bytes codec");
    auto type = bytes_type(codecs[serializer], meta.at("data_type").str());
    const auto bytes = product(chunks, chunk_limit / type.width) * type.width;
    const bool zf = zero_fill_v3(type, meta.at("fill_value"));
    const double fn = numeric_fill_v3(type, meta.at("fill_value"));
    Layout layout{type, std::move(shape), std::move(chunks), {}, separator, false, bytes, zf, true, fn};
    layout.prefix = prefix;
    if (serializer) {
        // Axis i in the serialized chunk stores logical axis order[i].
        // Map logical coordinates directly to offsets without a second chunk.
        const auto& order = configuration(codecs.front(), {"order"}).at("order").array();
        require(order.size() == layout.chunks.size(), "invalid Zarr transpose rank");
        layout.stride.assign(order.size(), 0);
        std::size_t step = 1;
        for (auto i = order.size(); i-- > 0;) {
            const auto axis = order[i].size_value();
            require(axis < order.size() && !layout.stride[axis], "invalid Zarr transpose order");
            layout.stride[axis] = step;
            step *= layout.chunks[axis]; // Full padded size checked above.
        }
    }
    for (std::size_t i = serializer + 1; i < codecs.size(); ++i) {
        const auto& codec = codecs[i];
        const auto& name = codec.at("name").str();
        if (name == "crc32c") {
            configuration(codec, {});
            require(i + 1 == codecs.size(), "Zarr CRC32C must be last");
            layout.crc32c = true;
            continue;
        }
        require(layout.codec.empty(), "multiple Zarr v3 compressors");
        if (name == "gzip") {
            const auto& gzip = configuration(codec, {"level"});
            require(!gzip.has("level") || gzip.at("level").size_value() <= 9, "invalid gzip level");
        } else if (name == "zstd") {
            const auto& zstd = configuration(codec, {"level", "checksum"});
            if (zstd.has("level")) (void)zstd.at("level").integer();
            layout.zstd_checksum = zstd.has("checksum") && zstd.at("checksum").boolean();
        } else if (name == "blosc") {
            check_blosc(codec);
        } else throw std::runtime_error("unsupported Zarr v3 compressor");
        layout.codec = name;
    }
    return layout;
}

Layout metadata(const Path& root) {
    const bool v3 = std::filesystem::exists(std::filesystem::symlink_status(root / "zarr.json"));
    require(!v3 || !std::filesystem::exists(std::filesystem::symlink_status(root / ".zarray")),
            "ambiguous Zarr metadata");
    const File file(root / (v3 ? "zarr.json" : ".zarray"));
    require(file.size() && file.size() <= (1 << 20), "invalid Zarr metadata size");
    const auto bytes = file.read(0, file.size());
    const Json meta = parse_json({reinterpret_cast<const char*>(bytes.data()), bytes.size()});
    return v3 ? metadata_v3(meta) : metadata_v2(meta);
}

// These codecs are optional on hosts that only process NumPy files.
// Resolve a fixed system library name, never a path supplied by array metadata.
class Library {
    void* handle_;
public:
    explicit Library(const char* name) : handle_(dlopen(name, RTLD_NOW | RTLD_LOCAL)) {
        if (!handle_) throw std::runtime_error(std::string("missing Zarr codec library: ") + name);
    }
    ~Library() { dlclose(handle_); }
    Library(const Library&) = delete;
    Library& operator=(const Library&) = delete;
    template<class Function> Function symbol(const char* name) const {
        auto p = reinterpret_cast<Function>(dlsym(handle_, name));
        if (!p) throw std::runtime_error(std::string("missing Zarr codec function: ") + name);
        return p;
    }
};

Bytes blosc(View input, std::size_t n) {
#ifdef __APPLE__
    static const Library lib("libblosc.1.dylib");
#else
    static const Library lib("libblosc.so.1");
#endif
    static const auto validate = lib.symbol<int(*)(const void*, std::size_t, std::size_t*)>(
        "blosc_cbuffer_validate");
    static const auto decode = lib.symbol<int(*)(const void*, void*, std::size_t, int)>(
        "blosc_decompress_ctx");
    std::size_t actual = 0;
    require(input.size() >= 16 && validate(input.data(), input.size(), &actual) == 0 && actual == n,
            "invalid Blosc chunk");
    Bytes output(n);
    require(decode(input.data(), output.data(), n, 1) == static_cast<int>(n),
            "Blosc decompression failed");
    return output;
}

Bytes zstd(View input, std::size_t n) {
#ifdef __APPLE__
    static const Library lib("libzstd.1.dylib");
#else
    static const Library lib("libzstd.so.1");
#endif
    static const auto frame = lib.symbol<std::size_t(*)(const void*, std::size_t)>(
        "ZSTD_findFrameCompressedSize");
    static const auto decode = lib.symbol<std::size_t(*)(void*, std::size_t, const void*, std::size_t)>(
        "ZSTD_decompress");
    require(frame(input.data(), input.size()) == input.size(), "bad Zstandard frame");
    Bytes output(n);
    require(decode(output.data(), n, input.data(), input.size()) == n, "bad Zstandard chunk size");
    return output;
}

Bytes lz4(View input, std::size_t n) {
    // numcodecs stores a little-endian decoded byte count, then one LZ4 block.
    require(input.size() > 4, "missing LZ4 block");
    std::uint32_t declared = 0;
    for (unsigned i = 0; i < 4; ++i) declared |= std::uint32_t(input[i]) << (8 * i);
    require(declared == n, "bad LZ4 chunk size");
#ifdef __APPLE__
    static const Library lib("liblz4.1.dylib");
#else
    static const Library lib("liblz4.so.1");
#endif
    static const auto decode = lib.symbol<int(*)(const char*, char*, int, int)>("LZ4_decompress_safe");
    Bytes output(n);
    const auto actual = decode(reinterpret_cast<const char*>(input.data() + 4),
                               reinterpret_cast<char*>(output.data()),
                               static_cast<int>(input.size() - 4), static_cast<int>(n));
    require(actual == static_cast<int>(n), "invalid LZ4 block");
    return output;
}

std::filesystem::file_type chunk_entry(const Path& path) {
    // Some libraries return not_found for ENOTDIR as well as ENOENT.
    // A broken key hierarchy is never a sparse, omitted chunk.
    std::error_code ec;
    const auto type = std::filesystem::symlink_status(path, ec).type();
    if (ec && !(ec == std::errc::no_such_file_or_directory && type == std::filesystem::file_type::not_found))
        throw std::filesystem::filesystem_error("cannot inspect Zarr chunk", path, ec);
    return type;
}

Path chunk_path(const Path& root, const Layout& layout, const Dims& index) {
    Path file_name = root;
    std::string name = layout.prefix ? "c" : "";
    for (auto number : index) {
        if (!name.empty()) {
            if (layout.separator == ".") name += '.';
            else {
                file_name /= name;
                const auto type = chunk_entry(file_name);
                require(type == std::filesystem::file_type::directory || type == std::filesystem::file_type::not_found,
                        "invalid Zarr chunk directory");
                name.clear();
            }
        }
        name += std::to_string(number);
    }
    return file_name / name;
}

bool is_confirmed_absent_chunk(const Path& root, const Layout& layout, const Dims& index) {
    if (!layout.has_fill_numeric) return false;
    const Path absent_root = root / ".absent";
    if (chunk_entry(absent_root) != std::filesystem::file_type::directory) return false;
    Path p = absent_root;
    std::string name = layout.prefix ? "c" : "";
    for (auto number : index) {
        if (!name.empty()) {
            if (layout.separator == ".") name += '.';
            else {
                p /= name;
                const auto t = chunk_entry(p);
                if (t == std::filesystem::file_type::not_found) return false;
                require(t == std::filesystem::file_type::directory, "invalid Zarr absent directory");
                name.clear();
            }
        }
        name += std::to_string(number);
    }
    return chunk_entry(p / name) == std::filesystem::file_type::regular;
}

void verify_crc32c(Bytes& bytes) {
    // Reflected Castagnoli polynomial. Zarr appends the checksum in little-endian order.
    static constexpr auto table = [] {
        std::array<std::uint32_t, 256> entries{};
        for (std::uint32_t i = 0; i < entries.size(); ++i) {
            auto crc = i;
            for (int j = 0; j < 8; ++j) crc = (crc >> 1) ^ ((crc & 1) ? 0x82f63b78u : 0u);
            entries[i] = crc;
        }
        return entries;
    }();
    require(bytes.size() > 4, "missing Zarr CRC32C payload");
    const auto count = bytes.size() - 4;
    std::uint32_t expected = 0;
    for (unsigned i = 0; i < 4; ++i) expected |= std::uint32_t(bytes[count+i]) << (8*i);
    bytes.resize(count);
    std::uint32_t crc = 0xffffffffu;
    for (auto value : bytes) crc = table[(crc ^ value) & 255] ^ (crc >> 8);
    require(~crc == expected, "Zarr CRC32C mismatch");
}

Bytes decompress_chunk(const Path& root, const Layout& layout, const Dims& index) {
    const File file(chunk_path(root, layout, index));
    require(file.size() && file.size() <= chunk_limit + (1 << 20), "bad Zarr chunk length");
    if (layout.codec.empty())
        require(file.size() == layout.bytes + (layout.crc32c ? 4 : 0), "raw Zarr chunk size mismatch");
    auto bytes = file.read(0, file.size());
    if (layout.crc32c) verify_crc32c(bytes);
    if (layout.codec.empty()) return bytes;
    if (layout.codec == "blosc") return blosc(bytes, layout.bytes);
    if (layout.zstd_checksum)
        require(bytes.size() >= 5 && (bytes[4] & 4), "missing Zstandard content checksum");
    if (layout.codec == "zstd") return zstd(bytes, layout.bytes);
    if (layout.codec == "lz4") return lz4(bytes, layout.bytes);
    return inflate_exact(bytes, layout.bytes, layout.codec == "gzip" ? MAX_WBITS + 16 : MAX_WBITS);
}

Bytes read_chunk(const Path& root, const Layout& layout, const Dims& index) {
    auto bytes = decompress_chunk(root, layout, index);
    // Undo filters on the complete physical chunk before indexing or cropping.
    if (layout.shuffle > 1) {
        Bytes restored(bytes.size());
        const auto count = bytes.size() / layout.shuffle;
        for (std::size_t lane = 0; lane < layout.shuffle; ++lane)
            for (std::size_t i = 0; i < count; ++i)
                restored[i * layout.shuffle + lane] = bytes[lane * count + i];
        bytes = std::move(restored);
    }
    if (layout.delta) {
        // Add modulo the stored width, including for signed integers. A new
        // chunk begins with an absolute value and has no inter-chunk carry.
        const auto width = layout.type.width;
        for (std::size_t offset = width; offset < bytes.size(); offset += width) {
            unsigned carry = 0;
            for (std::size_t i = 0; i < width; ++i) {
                const auto p = offset + (layout.type.big ? width - 1 - i : i);
                const unsigned sum = bytes[p - width] + bytes[p] + carry;
                bytes[p] = static_cast<unsigned char>(sum);
                carry = sum >> 8;
            }
        }
    }
    return bytes;
}

bool advance(Dims& cursor, const Dims& lo, const Dims& hi) {
    for (std::size_t i = cursor.size(); i-- > 0;) {
        if (++cursor[i] < hi[i]) return true;
        cursor[i] = lo[i];
    }
    return false;
}

} // namespace

std::size_t zarr_cache_budget(Span shape, Span chunks, std::size_t chunk_bytes,
                              std::size_t memory_bytes, bool address_constrained,
                              const char* override_text) {
    constexpr std::size_t constrained_ceiling = std::size_t{8} << 20;
    constexpr std::size_t default_floor = std::size_t{64} << 20;
    constexpr std::size_t default_ceiling = std::size_t{512} << 20;
    constexpr std::size_t max_override_mib = std::numeric_limits<std::size_t>::max() >> 20;

    if (override_text && *override_text) {
        const std::string_view text(override_text);
        std::size_t mib = 0;
        const auto parsed = std::from_chars(text.data(), text.data() + text.size(), mib);
        if (parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() && mib >= 1) {
            const std::size_t bytes = std::min(mib, max_override_mib) << 20;
            return address_constrained ? std::min(bytes, constrained_ceiling) : bytes;
        }
    }

    if (address_constrained) return constrained_ceiling;

    std::size_t ceiling = default_ceiling;
    if (memory_bytes > 0) ceiling = std::min(ceiling, memory_bytes / 8);
    const std::size_t upper = std::max(default_floor, ceiling);

    if (shape.size() < 3 || shape.size() != chunks.size() || chunk_bytes == 0) {
        return default_floor;
    }

    std::size_t layer_bytes = chunk_bytes;
    for (std::size_t d = 1; d < shape.size(); ++d) {
        if (chunks[d] == 0) return default_floor;
        const std::size_t count = (shape[d] + chunks[d] - 1) / chunks[d];
        if (count == 0) return default_floor;
        if (count > upper / layer_bytes) {
            layer_bytes = upper;
            break;
        }
        layer_bytes *= count;
    }
    return std::clamp(layer_bytes, default_floor, upper);
}

Dims zarr_shape(const Path& path) {
    return metadata(path).shape;
}

struct Cache {
    struct Entry {
        Dims index;
        std::shared_ptr<const Bytes> bytes;
    };
    std::size_t max_bytes =
        wf::flow::detail::surface_address_constrained() ? (8u << 20) : (64u << 20);
    std::size_t total_bytes = 0;
    std::mutex mu;
    std::list<Entry> lru;
    std::map<Dims, std::list<Entry>::iterator> map;

    std::shared_ptr<const Bytes> find(const Dims& chunk) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = map.find(chunk);
        if (it == map.end()) return {};
        if (it->second != lru.begin()) lru.splice(lru.begin(), lru, it->second);
        return it->second->bytes;
    }

    std::shared_ptr<const Bytes> get_or_read(const Path& path, const Layout& layout, const Dims& chunk) {
        {
            std::lock_guard<std::mutex> lk(mu);
            auto it = map.find(chunk);
            if (it != map.end()) {
                if (it->second != lru.begin()) lru.splice(lru.begin(), lru, it->second);
                return it->second->bytes;
            }
        }
        auto data = std::make_shared<Bytes>(read_chunk(path, layout, chunk));
        const std::size_t sz = data->size();
        std::lock_guard<std::mutex> lk(mu);
        auto it = map.find(chunk);
        if (it != map.end()) {
            if (it->second != lru.begin()) lru.splice(lru.begin(), lru, it->second);
            return it->second->bytes;
        }
        lru.push_front(Entry{chunk, data});
        try {
            map.emplace(chunk, lru.begin());
        } catch (...) {
            lru.pop_front();
            throw;
        }
        total_bytes += sz;
        while (total_bytes > max_bytes && lru.size() > 1) {
            total_bytes -= lru.back().bytes->size();
            map.erase(lru.back().index);
            lru.pop_back();
        }
        return data;
    }
};

static Array zarr_read(const Path& path, const Layout& layout, Span lo, Span hi, Cache* cache) {
    const Box box(layout.shape, lo, hi);
    Array array{box.shape, std::vector<double>(box.count), layout.type.name};
    if (!box.count) return array;

    const auto rank = box.shape.size();
    const auto& source_stride = layout.stride;
    const auto output_stride = strides(box.shape, false);
    Dims first(rank), last(rank), counts(rank);
    std::size_t total_chunks = 1;
    for (std::size_t d = 0; d < rank; ++d) {
        first[d] = box.lo[d] / layout.chunks[d];
        last[d] = 1 + (box.hi[d] - 1) / layout.chunks[d];
        counts[d] = last[d] - first[d];
        total_chunks *= counts[d];
    }

    auto chunk_at = [&](std::size_t ci) -> Dims {
        Dims chunk(rank);
        std::size_t rem = ci;
        for (std::size_t d = rank; d-- > 0;) {
            chunk[d] = first[d] + (rem % counts[d]);
            rem /= counts[d];
        }
        return chunk;
    };

    auto process_chunk = [&](const Dims& chunk) {
        Dims start(rank), low(rank), high(rank);
        for (std::size_t d = 0; d < rank; ++d) {
            start[d] = chunk[d] * layout.chunks[d];
            low[d] = std::max(box.lo[d], start[d]);
            high[d] = std::min(box.hi[d], start[d] + layout.chunks[d]);
        }
        const auto width = high.back() - low.back();
        high.back() = low.back() + 1;
        std::shared_ptr<const Bytes> cached_bytes =
            cache ? cache->find(chunk) : std::shared_ptr<const Bytes>{};
        Bytes local_bytes;
        const Bytes* bytes_ptr = cached_bytes.get();
        if (!bytes_ptr) {
            const bool sparse_absent =
                chunk_entry(chunk_path(path, layout, chunk)) == std::filesystem::file_type::not_found &&
                is_confirmed_absent_chunk(path, layout, chunk);
            if (sparse_absent) {
                auto row = low;
                do {
                    std::size_t dst = 0;
                    for (std::size_t d = 0; d < rank; ++d) dst += (row[d] - box.lo[d]) * output_stride[d];
                    std::fill_n(array.data.data() + dst, width, layout.fill_numeric);
                } while (advance(row, low, high));
                return;
            }
            if (cache) {
                cached_bytes = cache->get_or_read(path, layout, chunk);
                bytes_ptr = cached_bytes.get();
            } else {
                local_bytes = read_chunk(path, layout, chunk);
                bytes_ptr = &local_bytes;
            }
        }
        const auto& bytes = *bytes_ptr;
        // Copy whole output scan lines. Zarr pads the high edge of partial
        // chunks to the full declared shape, including in Fortran order.
        auto row = low;
        do {
            std::size_t src = 0, dst = 0;
            for (std::size_t d = 0; d < rank; ++d) {
                src += (row[d] - start[d]) * source_stride[d];
                dst += (row[d] - box.lo[d]) * output_stride[d];
            }
            for (std::size_t i = 0; i < width; ++i, src += source_stride.back())
                array.data[dst + i] = layout.type.decode(bytes.data() + src * layout.type.width);
        } while (advance(row, low, high));
    };

    if (total_chunks == 1 || box.count < 65536 || layout.bytes > (64u << 20)) {
        for (std::size_t ci = 0; ci < total_chunks; ++ci) process_chunk(chunk_at(ci));
    } else {
        wf::flow::detail::parallel_chunks(
            total_chunks, 1, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
                for (std::size_t ci = beg; ci < end; ++ci) process_chunk(chunk_at(ci));
            });
    }
    return array;
}

// Writers omit chunks that hold only the fill value. Accept that for zero
// fill only, and only on this byte path.
static bool chunk_present(const Path& root, const Layout& layout, const Dims& index) {
    return chunk_entry(chunk_path(root, layout, index)) != std::filesystem::file_type::not_found;
}

static void zarr_bytes(const Path& path, const Layout& layout, Span lo, Span hi,
                       unsigned char* output, std::atomic<std::size_t>& absent, Cache& cache) {
    require(layout.shape.size() == 3 && !layout.fortran && layout.type.kind == 'u' &&
            layout.type.width == 1, "expected a C-order rank-three uint8 Zarr array");
    const Box box(layout.shape, lo, hi);
    if (!box.count) return;
    Dims first(3), last(3), counts(3);
    std::size_t total_chunks = 1;
    for (std::size_t d = 0; d < 3; ++d) {
        first[d] = box.lo[d] / layout.chunks[d];
        last[d] = 1 + (box.hi[d] - 1) / layout.chunks[d];
        counts[d] = last[d] - first[d];
        total_chunks *= counts[d];
    }

    auto chunk_at = [&](std::size_t ci) -> Dims {
        Dims chunk(3);
        std::size_t rem = ci;
        for (std::size_t d = 3; d-- > 0;) {
            chunk[d] = first[d] + (rem % counts[d]);
            rem /= counts[d];
        }
        return chunk;
    };

    auto process_chunk = [&](const Dims& chunk) {
        Dims start(3), low(3), high(3);
        for (std::size_t d = 0; d < 3; ++d) {
            start[d] = chunk[d] * layout.chunks[d];
            low[d] = std::max(box.lo[d], start[d]);
            high[d] = std::min(box.hi[d], start[d] + layout.chunks[d]);
        }
        const auto width = high[2] - low[2];
        const bool on_disk = chunk_present(path, layout, chunk);
        const bool confirmed_absent = !on_disk && is_confirmed_absent_chunk(path, layout, chunk);
        const bool use_fill = !on_disk && (layout.zero_fill || confirmed_absent);
        unsigned char fill_byte = 0;
        if (use_fill) {
            if (confirmed_absent && !layout.zero_fill) {
                require(layout.has_fill_numeric &&
                        layout.fill_numeric >= 0.0 && layout.fill_numeric <= 255.0 &&
                        double(static_cast<unsigned char>(layout.fill_numeric)) == layout.fill_numeric,
                        "sparse Zarr chunk requires integer uint8 fill_value");
                fill_byte = static_cast<unsigned char>(layout.fill_numeric);
            }
            ++absent;
        }
        const std::shared_ptr<const Bytes> cached_bytes =
            use_fill ? std::shared_ptr<const Bytes>{} : cache.get_or_read(path, layout, chunk);
        const auto* src_data = cached_bytes ? cached_bytes->data() : nullptr;
        for (auto z = low[0]; z < high[0]; ++z)
            for (auto y = low[1]; y < high[1]; ++y) {
                auto* dst = output + ((z-box.lo[0])*box.shape[1] + (y-box.lo[1]))*box.shape[2]
                          + (low[2]-box.lo[2]);
                if (use_fill) {
                    std::fill_n(dst, width, fill_byte);
                    continue;
                }
                const auto src = (z-start[0])*layout.stride[0] + (y-start[1])*layout.stride[1]
                               + (low[2]-start[2])*layout.stride[2];
                if (layout.stride[2] == 1) std::copy_n(src_data + src, width, dst);
                else for (std::size_t i = 0; i < width; ++i)
                    dst[i] = src_data[src + i * layout.stride[2]];
            }
    };

    if (total_chunks == 1 || box.count < 65536 || layout.bytes > (64u << 20)) {
        for (std::size_t ci = 0; ci < total_chunks; ++ci) process_chunk(chunk_at(ci));
    } else {
        wf::flow::detail::parallel_chunks(
            total_chunks, 1, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
                for (std::size_t ci = beg; ci < end; ++ci) process_chunk(chunk_at(ci));
            });
    }
}

Array zarr_crop(const Path& path, Span lo, Span hi) {
    return zarr_read(path, metadata(path), lo, hi, nullptr);
}

} // namespace wf::flow::arrays

namespace wf::flow {

struct ArrayReader::Impl {
    Path path;
    arrays::Dims extent, chunks;
    std::unique_ptr<arrays::Layout> zarr;
    arrays::Cache cache;
    mutable std::atomic<std::size_t> absent{0};
    explicit Impl(const Path& input) : path(input) {
        if (std::filesystem::is_directory(path)) {
            zarr = std::make_unique<arrays::Layout>(arrays::metadata(path));
            extent = zarr->shape;
            chunks = zarr->chunks;
            cache.max_bytes = arrays::zarr_cache_budget(
                zarr->shape, zarr->chunks, zarr->bytes,
                arrays::usable_memory(),
                wf::flow::detail::surface_address_constrained(),
                std::getenv("WF_ZARR_CACHE_MIB"));
        } else extent = array_shape(path);
    }
};
ArrayReader::ArrayReader(const Path& path) : impl_(std::make_unique<Impl>(path)) {}
ArrayReader::~ArrayReader() = default;
const arrays::Dims& ArrayReader::shape() const { return impl_->extent; }
const arrays::Dims& ArrayReader::chunks() const { return impl_->chunks; }
bool ArrayReader::is_c_order_u8_3d() const {
    if (!impl_->zarr) return false;
    const auto& z = *impl_->zarr;
    if (z.shape.size() != 3 || z.fortran || z.type.kind != 'u' || z.type.width != 1) return false;
    return z.zero_fill ||
           (z.has_fill_numeric && z.fill_numeric >= 0.0 && z.fill_numeric <= 255.0 &&
            double(static_cast<unsigned char>(z.fill_numeric)) == z.fill_numeric);
}
void ArrayReader::bytes(Shape lo, Shape hi, unsigned char* output) const {
    if (!impl_->zarr) arrays::npy_bytes(impl_->path, arrays::Span(lo), arrays::Span(hi), output);
    else arrays::zarr_bytes(impl_->path, *impl_->zarr, arrays::Span(lo), arrays::Span(hi), output,
                            impl_->absent, impl_->cache);
}
std::size_t ArrayReader::absent_chunk_reads() const { return impl_->absent.load(); }
Array ArrayReader::crop(std::span<const std::size_t> lo, std::span<const std::size_t> hi) const {
    if (!impl_->zarr) return load_crop(impl_->path, lo, hi);
    return arrays::zarr_read(impl_->path, *impl_->zarr, lo, hi, &impl_->cache);
}
Array ArrayReader::crop(Shape lo, Shape hi) const {
    return crop(arrays::Span(lo), arrays::Span(hi));
}

} // namespace wf::flow
