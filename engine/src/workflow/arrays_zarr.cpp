#include "arrays_detail.hpp"
#include "wf/json.hpp"

#include <atomic>
#include <dlfcn.h>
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
    bool delta = false;
    std::size_t shuffle = 0;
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

Layout metadata(const Path& root) {
    const File file(root / ".zarray");
    require(file.size() && file.size() <= (1 << 20), "invalid Zarr metadata size");
    const auto bytes = file.read(0, file.size());
    const Json meta = parse_json({reinterpret_cast<const char*>(bytes.data()), bytes.size()});
    require(meta.at("zarr_format").integer() == 2, "only Zarr v2 arrays are supported");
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
    Layout layout{type, std::move(shape), std::move(chunks), codec, separator, order == "F",
                  n * type.width, zero_fill};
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

Bytes decompress_chunk(const Path& root, const Layout& layout, const Dims& index) {
    Path file_name = root;
    std::string name;
    for (auto number : index) {
        if (!name.empty()) {
            if (layout.separator == ".") name += '.';
            else {
                file_name /= name;
                require(!std::filesystem::is_symlink(file_name), "Zarr chunk directory is a symlink");
                name.clear();
            }
        }
        name += std::to_string(number);
    }
    const File file(file_name / name);
    require(file.size() && file.size() <= chunk_limit + (1 << 20), "bad Zarr chunk length");
    if (layout.codec.empty()) require(file.size() == layout.bytes, "raw Zarr chunk size mismatch");
    auto bytes = file.read(0, file.size());
    if (layout.codec.empty()) return bytes;
    if (layout.codec == "blosc") return blosc(bytes, layout.bytes);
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

Dims zarr_shape(const Path& path) {
    return metadata(path).shape;
}

struct Cache {
    Dims index;
    Bytes bytes;
};

static Array zarr_read(const Path& path, const Layout& layout, Span lo, Span hi, Cache& cache) {
    const Box box(layout.shape, lo, hi);
    Array array{box.shape, std::vector<double>(box.count), layout.type.name};
    if (!box.count) return array;

    const auto rank = box.shape.size();
    const auto source_stride = strides(layout.chunks, layout.fortran);
    const auto output_stride = strides(box.shape, false);
    Dims first(rank), last(rank), start(rank), low(rank), high(rank);
    for (std::size_t d = 0; d < rank; ++d) {
        first[d] = box.lo[d] / layout.chunks[d];
        last[d] = 1 + (box.hi[d] - 1) / layout.chunks[d];
    }
    auto chunk = first;
    do {
        if (cache.index != chunk) {
            cache.index.clear();
            cache.bytes = read_chunk(path, layout, chunk);
            cache.index = chunk;
        }
        const auto& bytes = cache.bytes;
        for (std::size_t d = 0; d < rank; ++d) {
            start[d] = chunk[d] * layout.chunks[d];
            low[d] = std::max(box.lo[d], start[d]);
            high[d] = std::min(box.hi[d], start[d] + layout.chunks[d]);
        }
        // Copy whole output scan lines. Zarr pads the high edge of partial
        // chunks to the full declared shape, including in Fortran order.
        const auto width = high.back() - low.back();
        high.back() = low.back() + 1;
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
    } while (advance(chunk, first, last));
    return array;
}

// Writers omit chunks that hold only the fill value. Accept that for zero
// fill only, and only on this byte path.
static bool chunk_present(const Path& root, const Layout& layout, const Dims& index) {
    Path file = root;
    std::string name;
    for (auto number : index) {
        if (!name.empty()) {
            if (layout.separator == ".") name += '.';
            else {
                file /= name;
                name.clear();
            }
        }
        name += std::to_string(number);
    }
    // Only a missing entry means an omitted chunk. Any other failure is an error.
    std::error_code ec;
    const auto status = std::filesystem::symlink_status(file / name, ec);
    if (status.type() == std::filesystem::file_type::not_found) return false;
    require(!ec, "cannot inspect Zarr chunk: " + (file / name).string());
    return true;
}

static void zarr_bytes(const Path& path, const Layout& layout, Span lo, Span hi,
                       unsigned char* output, std::atomic<std::size_t>& absent) {
    require(layout.shape.size() == 3 && !layout.fortran && layout.type.kind == 'u' &&
            layout.type.width == 1, "expected a C-order rank-three uint8 Zarr array");
    const Box box(layout.shape, lo, hi);
    if (!box.count) return;
    Dims first(3), last(3), start(3), low(3), high(3);
    for (std::size_t d = 0; d < 3; ++d) {
        first[d] = box.lo[d] / layout.chunks[d];
        last[d] = 1 + (box.hi[d] - 1) / layout.chunks[d];
    }
    auto chunk = first;
    do {
        for (std::size_t d = 0; d < 3; ++d) {
            start[d] = chunk[d] * layout.chunks[d];
            low[d] = std::max(box.lo[d], start[d]);
            high[d] = std::min(box.hi[d], start[d] + layout.chunks[d]);
        }
        const auto width = high[2] - low[2];
        const bool present = !layout.zero_fill || chunk_present(path, layout, chunk);
        if (!present) ++absent;
        const Bytes bytes = present ? read_chunk(path, layout, chunk) : Bytes{};
        for (auto z = low[0]; z < high[0]; ++z)
            for (auto y = low[1]; y < high[1]; ++y) {
                auto* dst = output + ((z-box.lo[0])*box.shape[1] + (y-box.lo[1]))*box.shape[2]
                          + (low[2]-box.lo[2]);
                if (!present) {
                    std::fill_n(dst, width, static_cast<unsigned char>(0));
                    continue;
                }
                const auto src = ((z-start[0])*layout.chunks[1] + (y-start[1]))*layout.chunks[2]
                               + (low[2]-start[2]);
                std::copy_n(bytes.data() + src, width, dst);
            }
    } while (advance(chunk, first, last));
}

Array zarr_crop(const Path& path, Span lo, Span hi) {
    Cache cache;
    return zarr_read(path, metadata(path), lo, hi, cache);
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
        } else extent = array_shape(path);
    }
};
ArrayReader::ArrayReader(const Path& path) : impl_(std::make_unique<Impl>(path)) {}
ArrayReader::~ArrayReader() = default;
const arrays::Dims& ArrayReader::shape() const { return impl_->extent; }
const arrays::Dims& ArrayReader::chunks() const { return impl_->chunks; }
void ArrayReader::bytes(Shape lo, Shape hi, unsigned char* output) const {
    if (!impl_->zarr) arrays::npy_bytes(impl_->path, arrays::Span(lo), arrays::Span(hi), output);
    else arrays::zarr_bytes(impl_->path, *impl_->zarr, arrays::Span(lo), arrays::Span(hi), output,
                            impl_->absent);
}
std::size_t ArrayReader::absent_chunk_reads() const { return impl_->absent.load(); }
Array ArrayReader::crop(Shape lo, Shape hi) const {
    if (!impl_->zarr) return load_crop(impl_->path, lo, hi);
    return arrays::zarr_read(impl_->path, *impl_->zarr, lo, hi, impl_->cache);
}

} // namespace wf::flow
