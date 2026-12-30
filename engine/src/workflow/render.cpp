#include "arrays_detail.hpp"
#include "surface_pool.hpp"
#include "wf/render.hpp"
#include "system_error.hpp"
#include "render_detail.hpp"

#include "wf/arrays.hpp"
#include "wf/grid.hpp"
#include "wf/ct.h"
#include "wf/json.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iomanip>
#include <locale>
#include <map>
#include <memory>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <type_traits>

#include <openssl/evp.h>
#include <unistd.h>
#include <zlib.h>

namespace wf::flow {
namespace {
namespace fs = std::filesystem;
using Bytes = std::vector<unsigned char>;
struct Closer { void operator()(FILE* f) const { std::fclose(f); } };
using File = std::unique_ptr<FILE, Closer>;
using Index = std::size_t;
constexpr Index side = 256, tile_pixels = side * side;
constexpr Index max_pixels = 16'777'216;
constexpr auto hole = std::numeric_limits<double>::quiet_NaN();

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(std::string("TIFXYZ: ") + message);
}

struct Size {
    Index h, w;
    Size(Index height, Index width) : h(height), w(width) {
        require(h >= 2 && h <= 65536 && w >= 2 && w <= 65536 && w <= max_pixels / h,
                "shape exceeds the native raster budget");
    }
    Index pixels() const { return h * w; }
    Index cols() const { return (w + side - 1) / side; }
    Index tiles() const { return cols() * ((h + side - 1) / side); }
    Index index(Index tile, Index slot) const {
        auto y = (tile / cols()) * side + slot / side;
        auto x = (tile % cols()) * side + slot % side;
        return y < h && x < w ? y * w + x : pixels();
    }
};

File open_file(const Path& path, bool create) {
    if (!create) {
        require(fs::is_regular_file(fs::symlink_status(path)) && fs::hard_link_count(path) == 1,
                "missing or linked product file");
    }
    File f(std::fopen(path.c_str(), create ? "wbx" : "rb"));
    if (!f) throw std::runtime_error("TIFXYZ: cannot open " + path.string());
    return f;
}

void write(File& f, const void* p, Index n) {
    wf::sys::require_io(std::fwrite(p, 1, n, f.get()) == n, "short file write");
}

void finish(File& f) {
    wf::sys::require_io(std::fflush(f.get()) == 0 && ::fsync(::fileno(f.get())) == 0, "sync failed");
    require(std::fclose(f.release()) == 0, "close failed");
}

void write_text(const Path& path, const std::string& data) {
    auto f = open_file(path, true);
    write(f, data.data(), data.size());
    finish(f);
}

std::string checksum(const Path& path) {
    auto f = open_file(path, false);
    require(fs::file_size(path) <= (1ULL << 30), "oversized product");
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> md(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    require(md && EVP_DigestInit_ex(md.get(), EVP_sha256(), nullptr) == 1, "digest initialization");
    unsigned char buffer[16384];
    while (auto n = std::fread(buffer, 1, sizeof buffer, f.get()))
        require(EVP_DigestUpdate(md.get(), buffer, n) == 1, "digest update");
    require(!std::ferror(f.get()) && std::feof(f.get()), "digest read failed");
    unsigned char bytes[32];
    unsigned len = 0;
    require(EVP_DigestFinal_ex(md.get(), bytes, &len) == 1 && len == 32, "digest failure");
    constexpr char digits[] = "0123456789abcdef";
    std::string result;
    for (auto b : bytes) {
        result += digits[b >> 4];
        result += digits[b & 15];
    }
    return result;
}

// Emit the same numeric plane layout as the tiled field writer. Restrict
// decoding to this single little-endian, single-channel TIFF profile.
void put(Bytes& b, std::uint32_t value, int count = 4) {
    for (int i = 0; i < count; ++i) b.push_back(static_cast<unsigned char>(value >> (8 * i)));
}

std::uint32_t get(const unsigned char* data) {
    return std::uint32_t(data[0]) | (std::uint32_t(data[1]) << 8)
        | (std::uint32_t(data[2]) << 16) | (std::uint32_t(data[3]) << 24);
}

constexpr Index table = 8 + 2 + 11 * 12 + 4 + 2; // header, IFD, no next page, alignment
Index header_size(Size s) { return table + (s.tiles() == 1 ? 0 : 8 * s.tiles()); }

Bytes header(Size s, bool mask, const std::vector<std::uint32_t>& lengths) {
    const auto count = s.tiles();
    Index pos = header_size(s);
    Bytes b{'I', 'I', 42, 0, 8, 0, 0, 0, 11, 0};
    auto tag = [&](int id, int type, Index val, Index n = 1) {
        put(b, id, 2);
        put(b, type, 2);
        put(b, n);
        put(b, val);
    };
    tag(256, 4, s.w);
    tag(257, 4, s.h);
    tag(258, 3, mask ? 8 : 32);
    tag(259, 3, 8);
    tag(262, 3, 1);
    tag(277, 3, 1);
    tag(322, 4, side);
    tag(323, 4, side);
    tag(324, 4, table, count);
    tag(325, 4, count == 1 ? lengths.front() : table + 4 * count, count);
    tag(339, 3, mask ? 1 : 3);
    put(b, 0);
    put(b, 0, 2);
    if (count > 1) {
        for (auto length : lengths) {
            put(b, pos);
            pos += length;
        }
        for (auto length : lengths) put(b, length);
    }
    return b;
}

// Note: Visit may be invoked concurrently from worker threads for disjoint pixel indices p.
template <typename T, class Visit>
void decode(const Path& path, Size s, T padding, Visit visit) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, std::uint8_t>);
    auto f = open_file(path, false);
    auto read = [&](Bytes& bytes) {
        require(std::fread(bytes.data(), 1, bytes.size(), f.get()) == bytes.size(), "truncated TIFF");
    };
    Bytes h(header_size(s));
    read(h);
    std::vector<std::uint32_t> lengths(s.tiles());
    Index total = h.size();
    for (Index i = 0; i < lengths.size(); ++i) {
        auto offset = s.tiles() == 1 ? 10 + 9 * 12 + 8 : table + 4 * (s.tiles() + i);
        lengths[i] = get(&h[offset]);
        require(lengths[i] && lengths[i] <= compressBound(tile_pixels * sizeof(T)),
                "invalid compressed tile size");
        total += lengths[i];
    }
    require(total == fs::file_size(path) && h == header(s, sizeof(T) == 1, lengths),
            "TIFF dimensions, offsets, tags or length mismatch");
    constexpr Index kTileBatch = 256;
    if (lengths.size() < 4 || detail::surface_address_constrained()) {
        Bytes raw(tile_pixels * sizeof(T));
        for (Index i = 0; i < lengths.size(); ++i) {
            Bytes encoded(lengths[i]);
            read(encoded);
            uLong encoded_len = encoded.size(), n = raw.size();
            require(uncompress2(raw.data(), &n, encoded.data(), &encoded_len) == Z_OK
                    && encoded_len == encoded.size() && n == raw.size(), "bad deflate stream");
            for (Index j = 0; j < tile_pixels; ++j) {
                T value;
                if constexpr (sizeof(T) == 1) value = raw[j];
                else value = std::bit_cast<float>(get(&raw[4*j]));
                const auto p = s.index(i, j);
                if (p < s.pixels()) visit(p, value);
                else require(value == padding, "invalid edge padding");
            }
        }
        return;
    }
    std::vector<Bytes> enc_batch;
    enc_batch.reserve(kTileBatch);
    for (Index base = 0; base < lengths.size(); base += kTileBatch) {
        const Index batch_n = std::min(kTileBatch, lengths.size() - base);
        enc_batch.resize(batch_n);
        for (Index k = 0; k < batch_n; ++k) {
            enc_batch[k].resize(lengths[base + k]);
            read(enc_batch[k]);
        }
        detail::parallel_chunks(batch_n, 1, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
            Bytes raw(tile_pixels * sizeof(T));
            for (std::size_t k = beg; k < end; ++k) {
                const Index i = base + k;
                const auto& encoded = enc_batch[k];
                uLong encoded_len = encoded.size(), n = raw.size();
                require(uncompress2(raw.data(), &n, encoded.data(), &encoded_len) == Z_OK
                        && encoded_len == encoded.size() && n == raw.size(), "bad deflate stream");
                for (Index j = 0; j < tile_pixels; ++j) {
                    T value;
                    if constexpr (sizeof(T) == 1) value = raw[j];
                    else value = std::bit_cast<float>(get(&raw[4*j]));
                    const auto p = s.index(i, j);
                    if (p < s.pixels()) visit(p, value);
                    else require(value == padding, "invalid edge padding");
                }
            }
        });
    }
}

// Note: Sample may be invoked concurrently from worker threads for disjoint pixel indices p.
template <typename T, class Sample>
void plane(const Path& path, Size s, T padding, int compression_level, Sample sample) {
    require(compression_level >= 1 && compression_level <= 9, "TIFF compression level must be in [1, 9]");
    auto f = open_file(path, true);
    std::vector<std::uint32_t> lengths;
    lengths.reserve(s.tiles());
    require(std::fseek(f.get(), static_cast<long>(header_size(s)), SEEK_SET) == 0, "TIFF seek failed");
    constexpr Index kTileBatch = 256;
    if (s.tiles() < 4 || detail::surface_address_constrained()) {
        Bytes raw;
        raw.reserve(tile_pixels * sizeof(T));
        Bytes encoded(compressBound(tile_pixels * sizeof(T)));
        for (Index i = 0; i < s.tiles(); ++i) {
            raw.clear();
            for (Index j = 0; j < tile_pixels; ++j) {
                const auto p = s.index(i, j);
                T value = p == s.pixels() ? padding : sample(p);
                if constexpr (sizeof(T) == 1) raw.push_back(value);
                else put(raw, std::bit_cast<std::uint32_t>(value));
            }
            uLong length = encoded.size();
            require(compress2(encoded.data(), &length, raw.data(), raw.size(), compression_level) == Z_OK,
                    "deflate failed");
            lengths.push_back(static_cast<std::uint32_t>(length));
            write(f, encoded.data(), length);
        }
    } else {
        const auto bound = compressBound(tile_pixels * sizeof(T));
        std::vector<Bytes> enc_batch;
        enc_batch.reserve(kTileBatch);
        for (Index base = 0; base < s.tiles(); base += kTileBatch) {
            const Index batch_n = std::min(kTileBatch, s.tiles() - base);
            enc_batch.resize(batch_n);
            detail::parallel_chunks(batch_n, 1, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
                Bytes raw;
                raw.reserve(tile_pixels * sizeof(T));
                for (std::size_t k = beg; k < end; ++k) {
                    const Index i = base + k;
                    raw.clear();
                    for (Index j = 0; j < tile_pixels; ++j) {
                        const auto p = s.index(i, j);
                        T value = p == s.pixels() ? padding : sample(p);
                        if constexpr (sizeof(T) == 1) raw.push_back(value);
                        else put(raw, std::bit_cast<std::uint32_t>(value));
                    }
                    auto& encoded = enc_batch[k];
                    encoded.resize(bound);
                    uLong length = bound;
                    require(compress2(encoded.data(), &length, raw.data(), raw.size(), compression_level) == Z_OK,
                            "deflate failed");
                    encoded.resize(length);
                }
            });
            for (Index k = 0; k < batch_n; ++k) {
                lengths.push_back(static_cast<std::uint32_t>(enc_batch[k].size()));
                write(f, enc_batch[k].data(), enc_batch[k].size());
            }
        }
    }
    const auto h = header(s, sizeof(T) == 1, lengths);
    require(std::fseek(f.get(), 0, SEEK_SET) == 0, "TIFF rewind failed");
    write(f, h.data(), h.size());
    finish(f);
    decode(path, s, padding, [&](Index i, T value) {
        const T expected = sample(i);
        require(std::memcmp(&value, &expected, sizeof(T)) == 0, "TIFF readback differs");
    });
}

using Files = std::map<std::string, std::string>;
constexpr const char* axes[] = {"x.tif", "y.tif", "z.tif"};

void validate_ct(const Geometry& ct, const std::vector<Index>& dims) {
    require(dims.size() == 3, "expected a ZYX CT volume");
    for (Index i = 0; i < 3; ++i) {
        require(std::isfinite(ct.origin[i]) && std::isfinite(ct.spacing[i]) && ct.spacing[i] > 0,
                "invalid CT origin or spacing");
        require(dims[i] >= 2 && dims[i] <= (1ULL << 52), "invalid CT dimension");
    }
}

void validate_offsets(const std::vector<double>& offsets) {
    require(!offsets.empty() && offsets.size() <= 1024,
            "empty or oversized depth stack");
    for (double d : offsets) require(std::isfinite(d), "invalid depth offset");
}

double unit(const Geometry& ct) {
    return *std::min_element(ct.spacing.begin(), ct.spacing.end());
}

double norm(const double* v) { return std::hypot(v[0], v[1], v[2]); }

Vec validate_grid(Size s, const Grid& grid, const Geometry& ct) {
    const std::vector<Index> shape{s.h, s.w, 3};
    require(grid.xyz.shape == shape && grid.normals.shape == shape
            && grid.xyz.data.size() == 3 * s.pixels() && grid.normals.data.size() == 3 * s.pixels()
            && grid.mask.data.size() == s.pixels(), "invalid XYZ, normals or mask shape");
    auto origin = ct.origin;
    bool any = false;
    const std::size_t max_nt = detail::surface_max_threads();
    std::vector<std::uint8_t> tl_any(max_nt, 0);
    std::vector<Vec> tl_origin(max_nt, ct.origin);
    detail::parallel_chunks(s.h, 16, [&](std::size_t tid, std::size_t, std::size_t rb, std::size_t re) {
        bool loc_any = false;
        Vec loc_origin = ct.origin;
        for (Index r = rb; r < re; ++r) {
            const Index row_off = r * s.w;
            for (Index c = 0; c < s.w; ++c) {
                const Index i = row_off + c;
                if (grid.mask.data[i] == 0) continue;
                require(grid.mask.data[i] == 1, "mask must contain only 0 or 1");
                loc_any = true;
                require(std::abs(norm(&grid.normals.data[3*i]) - 1) <= 1e-7, "invalid unit normal");
                for (Index k = 0; k < 3; ++k) {
                    const double v = grid.xyz.data[3*i+k];
                    require(std::isfinite(v), "nonfinite covered point");
                    loc_origin[k] = std::min(loc_origin[k], v);
                }
            }
        }
        tl_any[tid] = loc_any ? 1 : 0;
        tl_origin[tid] = loc_origin;
    });
    for (std::size_t t = 0; t < max_nt; ++t) {
        if (tl_any[t]) any = true;
        for (Index k = 0; k < 3; ++k) origin[k] = std::min(origin[k], tl_origin[t][k]);
    }
    require(any, "empty geometry");
    return origin;
}

float as_float(double value) {
    require(std::isfinite(value) && std::abs(value) <= std::numeric_limits<float>::max(),
            "coordinate is not representable");
    return static_cast<float>(value);
}

std::string layer(Index i, bool mask) {
    return "layers/" + std::to_string(10000 + i).substr(1) + (mask ? "-mask.tif" : ".tif");
}

std::set<std::string> inventory(Index layers) {
    std::set<std::string> names{"mask.tif", "meta.json"};
    for (const auto* axis : axes) {
        names.insert(axis);
        names.insert(std::string("normal-") + axis);
    }
    for (Index i = 0; i < layers; ++i) {
        names.insert(layer(i, true));
        names.insert(layer(i, false));
    }
    return names;
}

template<class V>
std::string list(const V& values) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(17) << '[';
    for (Index i = 0; i < values.size(); ++i) out << (i ? "," : "") << values[i];
    return out.str() + ']';
}

std::string receipt(const Path& dir, Index layers) {
    const auto name_set = inventory(layers);
    std::vector<std::string> names(name_set.begin(), name_set.end());
    std::vector<std::string> hashes(names.size());
    detail::parallel_chunks(names.size(), 1, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
        for (std::size_t i = beg; i < end; ++i) hashes[i] = checksum(dir / names[i]);
    });
    Json::Object files;
    for (std::size_t i = 0; i < names.size(); ++i) files.emplace(names[i], Json(std::move(hashes[i])));
    return "{\"schema\":\"sprezzatura-tifxyz-receipt-v1\","
           "\"status\":\"TIFXYZ_READBACK_VERIFIED\",\"physical_acceptance\":false,\"files\":"
         + Json(std::move(files)).dump() + "}\n";
}

// The writer verifies every encoded component by reading its TIFF back.
// Reconstruct exactly those float32 values in bounded batches for sampling.
Vec encoded_xyz(const Grid& grid, Index i, const Vec& origin, double step) {
    Vec value{};
    for (Index k=0; k<3; ++k) value[k]=as_float((grid.xyz.data[3*i+k]-origin[k])/step);
    return value;
}

std::string metadata(const Path& dir, const Grid& grid, Size s, const Vec& origin,
                     const Geometry& ct, const std::vector<Index>& dims,
                     const std::vector<double>& offsets, const std::vector<Index>& kept,
                     bool physical = false) {
    auto coordinates = [&](Index i) -> Vec {
        if (physical) return encoded_xyz(grid, i, origin, unit(ct));
        return {grid.xyz.data[3*i],grid.xyz.data[3*i+1],grid.xyz.data[3*i+2]};
    };
    struct RowMeta {
        Vec lo{std::numeric_limits<double>::infinity(),
               std::numeric_limits<double>::infinity(),
               std::numeric_limits<double>::infinity()};
        Vec hi{0.0, 0.0, 0.0};
        Index count = 0;
        std::array<Index, 2> edges{};
        std::array<double, 2> distance{};
    };
    std::vector<RowMeta> rows(s.h);
    detail::parallel_chunks(s.h, 16, [&](std::size_t, std::size_t, std::size_t rb, std::size_t re) {
        for (Index r = rb; r < re; ++r) {
            RowMeta rm;
            const Index row_off = r * s.w;
            for (Index c = 0; c < s.w; ++c) {
                const Index i = row_off + c;
                if (!grid.mask.data[i]) continue;
                ++rm.count;
                const auto p = coordinates(i);
                for (Index k = 0; k < 3; ++k) {
                    rm.lo[k] = std::min(rm.lo[k], p[k]);
                    rm.hi[k] = std::max(rm.hi[k], p[k]);
                }
                for (Index axis = 0; axis < 2; ++axis) {
                    if (axis == 0 ? c == 0 : r == 0) continue;
                    const auto j = i - (axis == 0 ? 1 : s.w);
                    if (!grid.mask.data[j]) continue;
                    const auto q = coordinates(j);
                    const double d = std::hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
                    require(d > 0, "float32 output collapses neighbouring nodes");
                    rm.distance[axis] += d;
                    ++rm.edges[axis];
                }
            }
            rows[r] = rm;
        }
    });
    Vec hi{}, lo{};
    lo.fill(std::numeric_limits<double>::infinity());
    Index count = 0;
    std::array<Index, 2> edges{};
    std::array<double, 2> distance{};
    for (Index r = 0; r < s.h; ++r) {
        const RowMeta& rm = rows[r];
        count += rm.count;
        for (Index k = 0; k < 3; ++k) {
            lo[k] = std::min(lo[k], rm.lo[k]);
            hi[k] = std::max(hi[k], rm.hi[k]);
        }
        for (Index axis = 0; axis < 2; ++axis) {
            edges[axis] += rm.edges[axis];
            distance[axis] += rm.distance[axis];
        }
    }
    require(edges[0] && edges[1], "need covered neighbours in both raster directions");
    const std::array<double, 2> scale{edges[0] / distance[0], edges[1] / distance[1]};
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(17)
        << "{\"format\":\"tifxyz\",\"type\":\"seg\",\"schema\":\"sprezzatura-tifxyz-v1\""
        << ",\"dtype\":\"float32\",\"axis_order\":\"XYZ\",\"invalid_xyz_sentinel\":-1"
        << ",\"coordinate_units\":\"output voxels of " << unit(ct) << " um\""
        << ",\"voxel_um\":" << unit(ct) << ",\"output_origin_xyz_um\":" << list(origin)
        << ",\"ct_origin_xyz_um\":" << list(ct.origin) << ",\"ct_spacing_xyz_um\":" << list(ct.spacing)
        << ",\"ct_shape_zyx\":" << list(dims) << ",\"shape_yx\":[" << s.h << ',' << s.w << ']'
        << ",\"scale\":" << list(scale)
        << ",\"scale_convention\":\"column,row cells per voxel from mean adjacent distances\""
        << ",\"bbox\":[" << list(lo) << ',' << list(hi) << "],\"geometry_pixels\":" << count
        << ",\"depth_offsets_um\":" << list(offsets) << ",\"ct_pixels\":" << list(kept)
        << ",\"physical_acceptance\":false";
    std::string binding = out.str();
    const std::array<const char*, 4> bind_names{axes[0], axes[1], axes[2], "mask.tif"};
    std::array<std::string, 4> bind_hashes{};
    detail::parallel_chunks(bind_names.size(), 1, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
        for (std::size_t i = beg; i < end; ++i) bind_hashes[i] = checksum(dir / bind_names[i]);
    });
    for (const auto& bh : bind_hashes) binding += bh;
    unsigned char digest[32];
    require(EVP_Digest(binding.data(), binding.size(), digest, nullptr, EVP_sha256(), nullptr) == 1,
            "cannot derive segment identifier");
    out << ",\"uuid\":\"" << std::hex << std::setfill('0');
    for (auto byte : digest) out << std::setw(2) << unsigned(byte);
    out << "\"}\n";
    return out.str();
}

Grid decode_grid(const Path& dir, Size s) {
    Grid grid;
    grid.mask.shape = {s.h, s.w};
    grid.mask.dtype = "|b1";
    grid.mask.data.resize(s.pixels());
    decode(dir / "mask.tif", s, std::uint8_t{0}, [&](Index p, std::uint8_t b) {
        require(b == 0 || b == 255, "nonbinary mask");
        grid.mask.data[p] = b != 0;
    });
    grid.xyz.shape = grid.normals.shape = {s.h, s.w, 3};
    grid.xyz.data.resize(3 * s.pixels(), hole);
    grid.normals.data.resize(3 * s.pixels(), hole);
    for (Index k = 0; k < 3; ++k) {
        decode(dir / axes[k], s, -1.f, [&](Index p, float value) {
            if (grid.mask.data[p]) {
                require(std::isfinite(value) && value >= 0, "invalid XYZ");
                grid.xyz.data[3*p+k] = value;
            } else require(value == -1, "XYZ hole mismatch");
        });
        decode(dir / (std::string("normal-") + axes[k]), s, 0.f, [&](Index p, float value) {
            if (grid.mask.data[p]) grid.normals.data[3*p+k] = value;
            else require(value == 0, "normal hole mismatch");
        });
    }
    return grid;
}

void to_physical(Grid& grid, const Vec& origin, double voxel_um) {
    detail::parallel_chunks(grid.mask.data.size(), 16384, [&](std::size_t, std::size_t, std::size_t pb, std::size_t pe) {
        for (Index p = pb; p < pe; ++p) {
            if (!grid.mask.data[p]) continue;
            const double n = norm(&grid.normals.data[3*p]);
            require(std::abs(n - 1) <= 2e-7, "invalid encoded normal");
            for (Index k = 0; k < 3; ++k) {
                auto i = 3*p+k;
                grid.normals.data[i] /= n;
                grid.xyz.data[i] = grid.xyz.data[i] * voxel_um + origin[k];
                require(std::isfinite(grid.xyz.data[i]), "nonfinite decoded XYZ");
            }
        }
    });
}

Vec vector3(const Json& values) {
    const auto& a = values.array();
    require(a.size() == 3, "expected XYZ triple");
    return {a[0].number(), a[1].number(), a[2].number()};
}

void check_files(const Path& dir, Index layers) {
    auto expected = inventory(layers);
    expected.insert("VERIFIED.json");
    expected.insert("layers");
    for (const auto& file : fs::recursive_directory_iterator(dir)) {
        const auto local = file.path().lexically_relative(dir).generic_string();
        require(expected.erase(local) == 1 && (local == "layers"
                ? fs::is_directory(file.symlink_status())
                : fs::is_regular_file(file.symlink_status()) && file.hard_link_count() == 1),
                "unexpected file or link in product");
    }
    require(expected.empty(), "incomplete file inventory");
}
struct CropSource {
    const ArrayReader& reader;
    std::exception_ptr error{};

    static int read(void* context, const Index* lo, const Index* hi, double* buffer) noexcept {
        auto& source = *static_cast<CropSource*>(context);
        try {
            const auto crop = source.reader.crop({lo[0], lo[1], lo[2]}, {hi[0], hi[1], hi[2]});
            require(crop.data.size() == (hi[0]-lo[0]) * (hi[1]-lo[1]) * (hi[2]-lo[2]),
                    "CT crop dimensions changed");
            std::copy(crop.data.begin(), crop.data.end(), buffer);
            return 0;
        } catch (...) {
            source.error = std::current_exception();
            return 1;
        }
    }
};

template <class Sample>
void render(const Path& directory, const Grid& grid, const Geometry& ct_geometry,
            const std::vector<Index>& dims, const std::vector<double>& offsets,
            int compression_level, Sample sample) {
    require(compression_level >= 1 && compression_level <= 9, "TIFF compression level must be in [1, 9]");
    require(grid.mask.shape.size() == 2, "expected H x W mask");
    const Size s(grid.mask.shape[0], grid.mask.shape[1]);
    validate_offsets(offsets);
    const auto origin = validate_grid(s, grid, ct_geometry);
    const auto step = unit(ct_geometry);
    fs::create_directories(directory);
    require(fs::is_directory(fs::symlink_status(directory)) && fs::is_empty(directory)
            && fs::create_directory(directory / "layers"), "output must be a fresh directory");
    plane(directory / "mask.tif", s, std::uint8_t{0}, compression_level, [&](Index i) {
        return grid.mask.data[i] ? 255 : 0;
    });
    for (Index k = 0; k < 3; ++k) {
        plane(directory / axes[k], s, -1.f, compression_level, [&](Index i) {
            return grid.mask.data[i] ? as_float((grid.xyz.data[3*i+k] - origin[k]) / step) : -1.f;
        });
        plane(directory / (std::string("normal-") + axes[k]), s, 0.f, compression_level, [&](Index i) {
            return grid.mask.data[i] ? as_float(grid.normals.data[3*i+k]) : 0.f;
        });
    }

    // Keep only one intensity plane and its support mask. The rounded
    // coordinates never need a second full-resolution double-precision grid.
    std::vector<Index> kept(offsets.size());
    std::vector<float> values(s.pixels());
    std::vector<std::uint8_t> valid(s.pixels());
    const Index num_batches = (s.pixels() + tile_pixels - 1) / tile_pixels;
    for (Index k = 0; k < offsets.size(); ++k) {
        auto run_batches = [&](std::size_t tid, std::size_t b_beg, std::size_t b_end) {
            Grid decoded;
            for (std::size_t b = b_beg; b < b_end; ++b) {
                const Index base = b * tile_pixels;
                const Index count = std::min(tile_pixels, s.pixels() - base);
                decoded.xyz.data.resize(3 * count);
                decoded.normals.data.resize(3 * count);
                decoded.mask.data.resize(count);
                for (Index i = 0; i < count; ++i) {
                    const bool covered = grid.mask.data[base + i] != 0;
                    decoded.mask.data[i] = covered;
                    const auto point = covered ? encoded_xyz(grid, base + i, origin, step) : Vec{hole, hole, hole};
                    for (Index d = 0; d < 3; ++d) {
                        decoded.xyz.data[3 * i + d] = point[d];
                        decoded.normals.data[3 * i + d] = covered ?
                            as_float(grid.normals.data[3 * (base + i) + d]) : hole;
                    }
                }
                to_physical(decoded, origin, step);
                sample(tid, decoded, offsets[k], values.data() + base, valid.data() + base);
            }
        };
        if (num_batches < 2 || detail::surface_address_constrained()) {
            run_batches(0, 0, num_batches);
        } else {
            detail::parallel_chunks(num_batches, 1,
                                    [&](std::size_t tid, std::size_t, std::size_t b_beg, std::size_t b_end) {
                run_batches(tid, b_beg, b_end);
            });
        }
        kept[k] = std::count(valid.begin(), valid.end(), 1);
        plane(directory / layer(k, false), s, 0.f, compression_level, [&](Index i) { return values[i]; });
        plane(directory / layer(k, true), s, std::uint8_t{0}, compression_level, [&](Index i) {
            return valid[i] ? 255 : 0;
        });
    }
    require(std::any_of(kept.begin(), kept.end(), [](Index n) { return n > 0; }),
            "no CT samples on the requested layers");
    const auto meta = metadata(directory, grid, s, origin, ct_geometry, dims, offsets, kept, true);
    write_text(directory / "meta.json", meta);
    write_text(directory / "VERIFIED.json", receipt(directory, offsets.size()));
}
}  // namespace

void export_tifxyz(const Path& directory, const Grid& grid, const Geometry& ct_geometry,
                   const Array& ct, const std::vector<double>& offsets, int compression_level) {
    validate_ct(ct_geometry, ct.shape);
    Index elements = 1;
    for (auto n : ct.shape) {
        require(n <= ct.data.size() / elements, "truncated CT volume");
        elements *= n;
    }
    require(elements == ct.data.size(), "invalid CT storage size");
    render(directory, grid, ct_geometry, ct.shape, offsets, compression_level,
           [&](std::size_t, const Grid& g, double offset, float* values, std::uint8_t* valid) {
        require(wf_ct_stack_v1(ct.data.data(), WF_F64, ct.shape.data(), nullptr,
                               ct_geometry.origin.data(), ct_geometry.spacing.data(),
                               g.xyz.data.data(), g.normals.data.data(), g.mask.data.size(),
                               &offset, 1, values, valid) == 0, "CT sample failed");
    });
}

void export_tifxyz(const Path& directory, const Grid& grid, const Geometry& ct_geometry,
                   const Path& ct_path, const std::vector<double>& offsets, int compression_level) {
    const ArrayReader probe(ct_path);
    const auto& dims = probe.shape();
    validate_ct(ct_geometry, dims);
    const auto& chunks = probe.chunks().empty() ? dims : probe.chunks();
    require(chunks.size() == 3, "invalid CT chunk dimensions");
    const std::size_t max_nt = detail::surface_max_threads();
    std::vector<std::unique_ptr<ArrayReader>> readers(max_nt);
    render(directory, grid, ct_geometry, dims, offsets, compression_level,
           [&](std::size_t tid, const Grid& g, double offset, float* values, std::uint8_t* valid) {
        auto& rdr = readers[tid];
        if (!rdr) rdr = std::make_unique<ArrayReader>(ct_path);
        CropSource source{*rdr};
        auto error = wf_ct_crop_stack_v1(CropSource::read, &source, dims.data(), chunks.data(),
                                         ct_geometry.origin.data(), ct_geometry.spacing.data(),
                                         g.xyz.data.data(), g.normals.data.data(), g.mask.data.size(),
                                         &offset, 1, values, valid);
        if (source.error) std::rethrow_exception(source.error);
        require(error == 0, "CT crop sampling failed");
    });
}

Grid read_tifxyz(const Path& directory) {
    require(fs::is_directory(fs::symlink_status(directory))
            && fs::is_regular_file(fs::symlink_status(directory / "meta.json")),
            "missing product or invalid path");
    const auto meta = read_json(directory / "meta.json");
    const auto& dims = meta.at("shape_yx").array();
    require(dims.size() == 2, "invalid metadata shape");
    const Size s(dims[0].size_value(), dims[1].size_value());
    std::vector<double> offsets;
    for (const auto& offset : meta.at("depth_offsets_um").array()) offsets.push_back(offset.number());
    validate_offsets(offsets);
    check_files(directory, offsets.size());
    const auto recorded = read_json(directory / "VERIFIED.json");
    require(recorded.dump() == parse_json(receipt(directory, offsets.size())).dump(),
            "receipt or product hashes differ");
    const auto origin = vector3(meta.at("output_origin_xyz_um"));
    const Geometry ct{vector3(meta.at("ct_origin_xyz_um")), vector3(meta.at("ct_spacing_xyz_um"))};
    std::vector<Index> shape;
    for (const auto& size : meta.at("ct_shape_zyx").array()) shape.push_back(size.size_value());
    validate_ct(ct, shape);
    auto grid = decode_grid(directory, s);
    std::vector<Index> kept(offsets.size());
    std::vector<std::uint8_t> valid(s.pixels());
    for (Index k = 0; k < offsets.size(); ++k) {
        decode(directory / layer(k, true), s, std::uint8_t{0}, [&](Index i, std::uint8_t b) {
            require(b == 0 || (b == 255 && grid.mask.data[i] == 1), "invalid CT mask");
            valid[i] = b;
        });
        kept[k] = static_cast<Index>(std::count(valid.begin(), valid.end(), std::uint8_t{255}));
        decode(directory / layer(k, false), s, 0.f, [&](Index i, float v) {
            require(valid[i] ? std::isfinite(v) : std::isnan(v), "CT value and mask disagree");
        });
    }
    require(std::any_of(kept.begin(), kept.end(), [](Index n) { return n > 0; }),
            "empty CT stack");
    require(meta.dump() == parse_json(metadata(directory, grid, s, origin, ct, shape, offsets, kept)).dump(),
            "metadata and delivered grid differ");
    to_physical(grid, origin, unit(ct));
    return grid;
}

std::vector<float> render_detail::intensity(const Path& directory, const Grid& grid, Index k) {
    const Size s(grid.mask.shape.at(0), grid.mask.shape.at(1));
    require(k<1024, "invalid layer index");
    std::vector<float> plane(s.pixels());
    decode(directory / layer(k,false), s, 0.f, [&](Index i, float v) { plane[i]=v; });
    return plane;
}

void verify_tifxyz(const Path& directory) {
    (void)read_tifxyz(directory);
}

namespace {
template <class Value>
bool pixel_clears_offsets(XYZ p, const Geometry& geometry, double reach, double limit_scale, Value&& value) {
    bool ok = std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
    const auto centre = ok ? value(p) : std::nullopt;
    double squared = 0;
    for (Index a = 0; a < 3 && ok; ++a) {
        const double h = geometry.spacing[a];
        XYZ up = p, down = p;
        up[a] += h;
        down[a] -= h;
        const auto fu = value(up), fd = value(down);
        double d = 0;
        if (fu && fd) d = (*fu - *fd) / (2 * h);
        else if (fu && centre) d = (*fu - *centre) / h;
        else if (fd && centre) d = (*centre - *fd) / h;
        else ok = false;
        squared += d * d;
    }
    const double gradient = std::sqrt(squared);
    return ok && std::isfinite(gradient) && gradient > 0 && reach <= limit_scale / gradient;
}

double validate_clearance(const Grid& grid, const std::vector<Index>& field_shape,
                          const Geometry& geometry, double sheet_step,
                          const std::vector<double>& offsets, double max_sheet_fraction) {
    require(field_shape.size() == 3 && field_shape[0] >= 2 && field_shape[1] >= 2 && field_shape[2] >= 2,
            "clearance requires a ZYX field");
    const Index pixels = grid.mask.data.size();
    require(grid.xyz.data.size() == 3 * pixels && grid.mask.shape.size() == 2 &&
            grid.mask.shape[0] > 0 && grid.mask.shape[1] > 0 &&
            pixels / grid.mask.shape[0] == grid.mask.shape[1] &&
            grid.mask.shape[0] * grid.mask.shape[1] == pixels,
            "invalid XYZ or mask shape");
    for (double m : grid.mask.data) require(m == 0 || m == 1, "mask must contain only 0 or 1");
    require(std::isfinite(sheet_step) && sheet_step != 0, "clearance requires a finite nonzero sheet step");
    require(std::isfinite(max_sheet_fraction) && max_sheet_fraction > 0 && max_sheet_fraction <= 1,
            "max_sheet_fraction must be in (0, 1]");
    for (Index a = 0; a < 3; ++a)
        require(std::isfinite(geometry.origin[a]) && std::isfinite(geometry.spacing[a]) && geometry.spacing[a] > 0,
                "invalid field geometry");
    double reach = 0;
    for (double o : offsets) {
        require(std::isfinite(o), "nonfinite offset");
        reach = std::max(reach, std::abs(o));
    }
    return reach;
}
}  // namespace

std::size_t clear_render_offsets(Grid& grid, const Array& field, const Array& mask, const Geometry& geometry,
                                 double sheet_step, const std::vector<double>& offsets,
                                 double max_sheet_fraction) {
    const double reach = validate_clearance(grid, field.shape, geometry, sheet_step, offsets, max_sheet_fraction);
    const Index nz = field.shape[0], ny = field.shape[1], nx = field.shape[2];
    require(field.data.size() / nz / ny == nx && field.data.size() == nz * ny * nx,
            "clearance requires a ZYX field");
    const bool empty_mask = mask.shape.empty() && mask.data.empty();
    require(empty_mask || (mask.shape == field.shape && mask.data.size() == field.data.size()),
            "clearance mask must match the field");
    std::unique_ptr<bool[]> owned;
    std::span<const bool> support;
    if (!empty_mask) {
        owned = std::make_unique<bool[]>(mask.data.size());
        for (Index k = 0; k < mask.data.size(); ++k) {
            require(mask.data[k] == 0 || mask.data[k] == 1, "invalid support bit");
            owned[k] = mask.data[k] != 0;
        }
        support = {owned.get(), mask.data.size()};
    }
    if (reach == 0) return 0;
    const PhysicalGrid world{{nz, ny, nx}, geometry.origin, geometry.spacing};
    const auto value = [&](XYZ p) { return world.interpolate(field.data, p, support); };
    const double limit_scale = max_sheet_fraction * std::abs(sheet_step);
    const Index pixels = grid.mask.data.size();
    Index cleared = 0;
    for (Index i = 0; i < pixels; ++i) {
        if (grid.mask.data[i] == 0) continue;
        const XYZ p{grid.xyz.data[3*i], grid.xyz.data[3*i+1], grid.xyz.data[3*i+2]};
        if (pixel_clears_offsets(p, geometry, reach, limit_scale, value)) continue;
        grid.mask.data[i] = 0;
        ++cleared;
    }
    return cleared;
}

std::size_t clear_render_offsets(Grid& grid, const Path& field, const Path& mask,
                                 const Geometry& geometry, double sheet_step,
                                 const std::vector<double>& offsets,
                                 double max_sheet_fraction, std::size_t slab_cells) {
    require(slab_cells > 0, "clearance requires a positive slab depth");
    const ArrayReader field_reader(field);
    std::optional<ArrayReader> mask_reader;
    if (!mask.empty()) mask_reader.emplace(mask);
    const double reach =
        validate_clearance(grid, field_reader.shape(), geometry, sheet_step, offsets, max_sheet_fraction);
    const Index nz = field_reader.shape()[0], ny = field_reader.shape()[1], nx = field_reader.shape()[2];
    require(!mask_reader || mask_reader->shape() == field_reader.shape(), "clearance mask must match the field");
    if (reach == 0) return 0;
    const Index plane = ny * nx;
    const Index max_planes = std::max<Index>(6, arrays::resident_values() / std::max<Index>(1, plane));
    const Index step_z = std::max<Index>(1, std::min(slab_cells, max_planes - 5));
    const PhysicalGrid world{{nz, ny, nx}, geometry.origin, geometry.spacing};
    const double limit_scale = max_sheet_fraction * std::abs(sheet_step);
    std::vector<std::vector<Index>> buckets(nz - 1);
    const Index pixels = grid.mask.data.size();
    Index cleared = 0;
    for (Index i = 0; i < pixels; ++i) {
        if (grid.mask.data[i] == 0) continue;
        const XYZ p{grid.xyz.data[3*i], grid.xyz.data[3*i+1], grid.xyz.data[3*i+2]};
        const bool ok = std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
        if (!ok || !world.point_stencil(p)) {
            grid.mask.data[i] = 0;
            ++cleared;
            continue;
        }
        const double gz = std::clamp((p[2] - geometry.origin[2]) / geometry.spacing[2], 0.0, double(nz - 2));
        buckets[std::min<Index>(static_cast<Index>(gz), nz - 2)].push_back(i);
    }
    for (Index z0 = 0; z0 < nz - 1; z0 += step_z) {
        const Index z1 = std::min(nz - 1, z0 + step_z);
        bool any = false;
        for (Index z = z0; z < z1 && !any; ++z) any = !buckets[z].empty();
        if (!any) continue;
        const Index crop_lo = z0 > 1 ? z0 - 2 : 0;
        const Index crop_hi = std::min(nz, z1 + 3);
        const auto sub_f = field_reader.crop({crop_lo, 0, 0}, {crop_hi, ny, nx});
        const std::optional<Array> sub_m =
            mask_reader ? std::optional<Array>{mask_reader->crop({crop_lo, 0, 0}, {crop_hi, ny, nx})} : std::nullopt;
        if (sub_m)
            for (double m : sub_m->data) require(m == 0 || m == 1, "invalid support bit");
        const Index lo_offset = crop_lo * plane;
        const Index local_nodes = (crop_hi - crop_lo) * plane;
        const auto value = [&](XYZ q) -> std::optional<double> {
            const auto terms = world.point_stencil(q);
            if (!terms) return std::nullopt;
            double result = 0;
            for (auto [idx, weight] : *terms) {
                if (weight == 0) continue;
                require(idx >= lo_offset && idx - lo_offset < local_nodes, "slabbed render stencil out of bounds");
                const Index local = idx - lo_offset;
                if (sub_m && sub_m->data[local] == 0) return std::nullopt;
                if (!std::isfinite(sub_f.data[local])) return std::nullopt;
                result += sub_f.data[local] * weight;
            }
            return std::isfinite(result) ? std::optional{result} : std::nullopt;
        };
        for (Index z = z0; z < z1; ++z)
            for (Index i : buckets[z]) {
                const XYZ p{grid.xyz.data[3*i], grid.xyz.data[3*i+1], grid.xyz.data[3*i+2]};
                if (pixel_clears_offsets(p, geometry, reach, limit_scale, value)) continue;
                grid.mask.data[i] = 0;
                ++cleared;
            }
    }
    return cleared;
}
}  // namespace wf::flow
