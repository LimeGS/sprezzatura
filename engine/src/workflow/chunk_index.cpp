#include "wf/chunk_index.hpp"

#include "surface_pool.hpp"
#include "wf/session.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <unistd.h>

namespace wf::flow {
namespace {
namespace fs = std::filesystem;

constexpr std::array<char, 8> kMagic = {'S', 'P', 'Z', 'C', 'M', 'M', '0', '1'};
constexpr std::size_t kHeaderBytes = 8 + 3 * 8 + 3 * 8 + 3 * 8 + 64; // 144 bytes
constexpr std::size_t kEntryBytes = 16;
constexpr std::size_t kMaxMetaBytes = 16u << 20;

void write_u64_le(unsigned char* dst, std::uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) dst[i] = static_cast<unsigned char>((v >> (8 * i)) & 0xFFu);
}

std::uint64_t read_u64_le(const unsigned char* src) noexcept {
    std::uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<std::uint64_t>(src[i]) << (8 * i);
    return v;
}

void write_u32_le(unsigned char* dst, std::uint32_t v) noexcept {
    for (int i = 0; i < 4; ++i) dst[i] = static_cast<unsigned char>((v >> (8 * i)) & 0xFFu);
}

std::uint32_t read_u32_le(const unsigned char* src) noexcept {
    std::uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<std::uint32_t>(src[i]) << (8 * i);
    return v;
}

void write_f32_le(unsigned char* dst, float v) noexcept {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    write_u32_le(dst, bits);
}

float read_f32_le(const unsigned char* src) noexcept {
    const std::uint32_t bits = read_u32_le(src);
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

std::string zarr_metadata_sha256(const Path& zarr_dir) {
    std::error_code ec;
    if (!fs::is_directory(zarr_dir, ec)) return {};
    Path meta = zarr_dir / "zarr.json";
    if (!fs::is_regular_file(meta, ec)) {
        meta = zarr_dir / ".zarray";
        if (!fs::is_regular_file(meta, ec)) return {};
    }
    const auto sz = fs::file_size(meta, ec);
    if (ec || sz == 0 || sz > kMaxMetaBytes) return {};
    std::ifstream in(meta, std::ios::binary);
    if (!in) return {};
    std::string buf(static_cast<std::size_t>(sz), '\0');
    if (!in.read(buf.data(), static_cast<std::streamsize>(buf.size()))) return {};
    return sha256(buf);
}

bool valid_dims(const Shape& shape, const Shape& chunks, Shape& grid_dims, std::size_t& total_chunks) {
    for (int d = 0; d < 3; ++d) {
        if (shape[static_cast<std::size_t>(d)] == 0 || chunks[static_cast<std::size_t>(d)] == 0) return false;
        grid_dims[static_cast<std::size_t>(d)] =
            (shape[static_cast<std::size_t>(d)] + chunks[static_cast<std::size_t>(d)] - 1) /
            chunks[static_cast<std::size_t>(d)];
    }
    if (grid_dims[0] > std::numeric_limits<std::size_t>::max() / grid_dims[1]) return false;
    const std::size_t gyz = grid_dims[0] * grid_dims[1];
    if (gyz > std::numeric_limits<std::size_t>::max() / grid_dims[2]) return false;
    total_chunks = gyz * grid_dims[2];
    // Cap at 64M chunks (~1 GiB index) as a sanity guard against malformed metadata.
    return total_chunks > 0 && total_chunks <= (64u << 20);
}

} // namespace

Path ChunkMinMaxIndex::sidecar_path(const Path& zarr_dir) {
    // Strip trailing directory separators so "/a/b/field.zarr/" -> "/a/b/field.zarr.chunk_minmax_v1.bin".
    Path clean = zarr_dir.lexically_normal();
    if (!clean.has_filename() && clean.has_parent_path()) clean = clean.parent_path();
    Path out = clean;
    out += ".chunk_minmax_v1.bin";
    return out;
}

bool ChunkMinMaxIndex::is_complete() const noexcept {
    if (entries.empty()) return false;
    for (const auto& e : entries) {
        if ((e.flags & kFlagPopulated) == 0u) return false;
    }
    return true;
}

std::optional<ChunkMinMaxIndex> ChunkMinMaxIndex::create_for_zarr(
    const Path& zarr_dir, const Shape& shape, const Shape& chunks) {
    const std::string digest = zarr_metadata_sha256(zarr_dir);
    if (digest.size() != 64) return std::nullopt;
    Shape gdims{0, 0, 0};
    std::size_t total = 0;
    if (!valid_dims(shape, chunks, gdims, total)) return std::nullopt;

    ChunkMinMaxIndex idx;
    idx.shape = shape;
    idx.chunk_shape = chunks;
    idx.grid_dims = gdims;
    idx.meta_sha256 = digest;
    idx.entries.assign(total, ChunkRange{});
    idx.z_planes_seen_.assign(gdims[0], 0);
    return idx;
}

std::optional<ChunkMinMaxIndex> ChunkMinMaxIndex::load_for_zarr(
    const Path& zarr_dir, const Shape& expected_shape, const Shape& expected_chunks) {
    const std::string digest = zarr_metadata_sha256(zarr_dir);
    if (digest.size() != 64) return std::nullopt;
    Shape gdims{0, 0, 0};
    std::size_t total = 0;
    if (!valid_dims(expected_shape, expected_chunks, gdims, total)) return std::nullopt;

    const Path p = sidecar_path(zarr_dir);
    std::error_code ec;
    if (!fs::is_regular_file(p, ec)) return std::nullopt;
    const std::uint64_t expected_size =
        static_cast<std::uint64_t>(kHeaderBytes) + static_cast<std::uint64_t>(total) * kEntryBytes;
    if (fs::file_size(p, ec) != expected_size || ec) return std::nullopt;

    std::ifstream in(p, std::ios::binary);
    if (!in) return std::nullopt;
    std::array<unsigned char, kHeaderBytes> hdr{};
    if (!in.read(reinterpret_cast<char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()))) return std::nullopt;
    if (std::memcmp(hdr.data(), kMagic.data(), kMagic.size()) != 0) return std::nullopt;

    std::size_t off = 8;
    for (int d = 0; d < 3; ++d, off += 8) {
        if (read_u64_le(hdr.data() + off) != expected_shape[static_cast<std::size_t>(d)]) return std::nullopt;
    }
    for (int d = 0; d < 3; ++d, off += 8) {
        if (read_u64_le(hdr.data() + off) != expected_chunks[static_cast<std::size_t>(d)]) return std::nullopt;
    }
    for (int d = 0; d < 3; ++d, off += 8) {
        if (read_u64_le(hdr.data() + off) != gdims[static_cast<std::size_t>(d)]) return std::nullopt;
    }
    if (std::memcmp(hdr.data() + off, digest.data(), 64) != 0) return std::nullopt;

    std::vector<unsigned char> raw(total * kEntryBytes);
    if (!in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()))) return std::nullopt;

    ChunkMinMaxIndex idx;
    idx.shape = expected_shape;
    idx.chunk_shape = expected_chunks;
    idx.grid_dims = gdims;
    idx.meta_sha256 = digest;
    idx.entries.resize(total);
    for (std::size_t i = 0; i < total; ++i) {
        const unsigned char* e = raw.data() + i * kEntryBytes;
        idx.entries[i].min_val = read_f32_le(e + 0);
        idx.entries[i].max_val = read_f32_le(e + 4);
        idx.entries[i].flags = read_u32_le(e + 8);
        idx.entries[i].reserved = read_u32_le(e + 12);
    }
    return idx;
}

void ChunkMinMaxIndex::update_from_slab(std::size_t b0, std::size_t b1, const Array& slab) {
    if (entries.empty() || b1 <= b0 || b1 > shape[0]) return;
    if (slab.shape.size() != 3 || slab.shape[0] != (b1 - b0) ||
        slab.shape[1] != shape[1] || slab.shape[2] != shape[2]) {
        return;
    }
    const std::size_t cz_sz = chunk_shape[0];
    const std::size_t cy_sz = chunk_shape[1];
    const std::size_t cx_sz = chunk_shape[2];
    const std::size_t ny = shape[1];
    const std::size_t nx = shape[2];
    const std::size_t gy = grid_dims[1];
    const std::size_t gx = grid_dims[2];

    if (z_planes_seen_.size() != grid_dims[0]) z_planes_seen_.assign(grid_dims[0], 0);

    detail::parallel_chunks(gy, 1, [&](std::size_t, std::size_t, std::size_t cy_beg, std::size_t cy_end) {
        for (std::size_t fz = b0; fz < b1; ++fz) {
            const std::size_t cz = fz / cz_sz;
            const std::size_t lz = fz - b0;
            const double* plane = slab.data.data() + lz * ny * nx;
            const std::size_t z_base = cz * gy * gx;
            for (std::size_t cy = cy_beg; cy < cy_end; ++cy) {
                const std::size_t y0 = cy * cy_sz;
                const std::size_t y1 = std::min(ny, y0 + cy_sz);
                const std::size_t zy_base = z_base + cy * gx;
                for (std::size_t fy = y0; fy < y1; ++fy) {
                    const double* row = plane + fy * nx;
                    for (std::size_t cx = 0; cx < gx; ++cx) {
                        const std::size_t x0 = cx * cx_sz;
                        const std::size_t x1 = std::min(nx, x0 + cx_sz);
                        ChunkRange& cr = entries[zy_base + cx];
                        float lo = cr.min_val;
                        float hi = cr.max_val;
                        std::uint32_t fl = cr.flags;
                        for (std::size_t fx = x0; fx < x1; ++fx) {
                            const double v = row[fx];
                            if (std::isfinite(v)) {
                                const float fv = static_cast<float>(v);
                                if (std::isfinite(fv)) {
                                    if (fv < lo) lo = fv;
                                    if (fv > hi) hi = fv;
                                } else {
                                    fl |= kFlagNonFinite;
                                }
                            } else {
                                fl |= kFlagNonFinite;
                            }
                        }
                        cr.min_val = lo;
                        cr.max_val = hi;
                        cr.flags = fl;
                    }
                }
            }
        }
    });
    for (std::size_t fz = b0; fz < b1; ++fz) {
        const std::size_t cz = fz / cz_sz;
        const std::size_t z_base = cz * gy * gx;
        ++z_planes_seen_[cz];
        const std::size_t expected_z = std::min(shape[0], (cz + 1) * cz_sz) - cz * cz_sz;
        if (z_planes_seen_[cz] >= expected_z) {
            for (std::size_t cy = 0; cy < gy; ++cy) {
                for (std::size_t cx = 0; cx < gx; ++cx) {
                    entries[z_base + cy * gx + cx].flags |= kFlagPopulated;
                }
            }
        }
    }
}

bool ChunkMinMaxIndex::save_for_zarr(const Path& zarr_dir) const noexcept {
    if (entries.empty() || meta_sha256.size() != 64) return false;
    try {
        static std::atomic<std::uint64_t> tmp_seq{0};
        const Path dst = sidecar_path(zarr_dir);
        Path tmp = dst;
        tmp += ".tmp." + std::to_string(static_cast<long>(::getpid())) + "." +
               std::to_string(tmp_seq.fetch_add(1, std::memory_order_relaxed));
        std::array<unsigned char, kHeaderBytes> hdr{};
        std::memcpy(hdr.data(), kMagic.data(), kMagic.size());
        std::size_t off = 8;
        for (int d = 0; d < 3; ++d, off += 8) write_u64_le(hdr.data() + off, shape[static_cast<std::size_t>(d)]);
        for (int d = 0; d < 3; ++d, off += 8) write_u64_le(hdr.data() + off, chunk_shape[static_cast<std::size_t>(d)]);
        for (int d = 0; d < 3; ++d, off += 8) write_u64_le(hdr.data() + off, grid_dims[static_cast<std::size_t>(d)]);
        std::memcpy(hdr.data() + off, meta_sha256.data(), 64);

        std::vector<unsigned char> raw(entries.size() * kEntryBytes);
        for (std::size_t i = 0; i < entries.size(); ++i) {
            unsigned char* e = raw.data() + i * kEntryBytes;
            write_f32_le(e + 0, entries[i].min_val);
            write_f32_le(e + 4, entries[i].max_val);
            write_u32_le(e + 8, entries[i].flags);
            write_u32_le(e + 12, entries[i].reserved);
        }

        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            if (!out) return false;
            out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
            out.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
            out.flush();
            if (!out) {
                std::error_code ec;
                fs::remove(tmp, ec);
                return false;
            }
        }
        std::error_code ec;
        fs::rename(tmp, dst, ec);
        if (ec) {
            fs::remove(tmp, ec);
            return false;
        }
        return true;
    } catch (...) {
        return false;
    }
}

std::vector<std::uint8_t> ChunkMinMaxIndex::active_chunks_for_range(double raw_lo, double raw_hi) const {
    const std::size_t gz = grid_dims[0];
    const std::size_t gy = grid_dims[1];
    const std::size_t gx = grid_dims[2];
    const std::size_t total = gz * gy * gx;
    std::vector<std::uint8_t> core(total, 0);
    if (entries.size() != total || total == 0) return core;

    const double lo = std::min(raw_lo, raw_hi);
    const double hi = std::max(raw_lo, raw_hi);

    for (std::size_t i = 0; i < total; ++i) {
        const auto& e = entries[i];
        if ((e.flags & kFlagPopulated) == 0u || (e.flags & kFlagNonFinite) != 0u) {
            core[i] = 1;
            continue;
        }
        if (!std::isfinite(e.min_val) || !std::isfinite(e.max_val) || e.min_val > e.max_val) {
            // Empty, corrupted, or non-finite chunk: conservatively keep active.
            core[i] = 1;
            continue;
        }
        // Widen by 1 float32 ULP in each direction so float64->float32 rounding never drops a boundary chunk.
        const double emin = static_cast<double>(
            std::nextafter(e.min_val, -std::numeric_limits<float>::infinity()));
        const double emax = static_cast<double>(
            std::nextafter(e.max_val, std::numeric_limits<float>::infinity()));
        if (emax >= lo && emin <= hi) {
            core[i] = 1;
        }
    }

    // 1-chunk 26-connected halo dilation guarantees zero missed boundary crossings and exact
    // coarse-cell stencil values around every isosurface crossing.
    std::vector<std::uint8_t> active(total, 0);
    for (std::size_t z = 0; z < gz; ++z) {
        const std::size_t z0 = (z > 0) ? (z - 1) : 0;
        const std::size_t z1 = std::min(gz - 1, z + 1);
        for (std::size_t y = 0; y < gy; ++y) {
            const std::size_t y0 = (y > 0) ? (y - 1) : 0;
            const std::size_t y1 = std::min(gy - 1, y + 1);
            for (std::size_t x = 0; x < gx; ++x) {
                if (!core[(z * gy + y) * gx + x]) continue;
                const std::size_t x0 = (x > 0) ? (x - 1) : 0;
                const std::size_t x1 = std::min(gx - 1, x + 1);
                for (std::size_t nz = z0; nz <= z1; ++nz)
                    for (std::size_t ny = y0; ny <= y1; ++ny)
                        for (std::size_t nx = x0; nx <= x1; ++nx)
                            active[(nz * gy + ny) * gx + nx] = 1;
            }
        }
    }
    return active;
}

} // namespace wf::flow
