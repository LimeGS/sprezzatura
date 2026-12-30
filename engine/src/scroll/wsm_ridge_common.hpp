#pragma once
// Shared I/O, SPZPAIR1 stencil builder, and strict CLI parsing for the
// Paris4 global 3D geometric multigrid PCG + Huber solver (CPU and CUDA).

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace wsm_ridge {

inline void check(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

inline void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct NpyMeta {
    std::vector<size_t> shape;
    std::string descr;
    bool fortran_order = false;
    size_t data_offset = 0;
    size_t elem_size = 0;
    size_t elem_count = 0;
};

inline size_t npy_elem_size(const std::string& descr) {
    if (descr == "<f8" || descr == "<i8" || descr == "<u8") return 8;
    if (descr == "<f4" || descr == "<i4" || descr == "<u4") return 4;
    if (descr == "<f2" || descr == "<i2" || descr == "<u2") return 2;
    if (descr == "<u1" || descr == "|u1" || descr == "<i1" || descr == "|i1" || descr == "|b1") return 1;
    throw std::runtime_error("unsupported npy descr: " + descr);
}

inline NpyMeta parse_npy_header(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    check(bool(f), "open failed: " + path);
    char magic[6]{};
    f.read(magic, 6);
    check(bool(f) && std::memcmp(magic, "\x93NUMPY", 6) == 0, "bad npy magic: " + path);
    uint8_t maj = 0, minv = 0;
    f.read(reinterpret_cast<char*>(&maj), 1);
    f.read(reinterpret_cast<char*>(&minv), 1);
    check(bool(f), "short npy version: " + path);
    uint32_t hlen = 0;
    size_t prefix = 0;
    if (maj == 1) {
        uint16_t h16 = 0;
        f.read(reinterpret_cast<char*>(&h16), 2);
        check(bool(f), "short npy v1 header len: " + path);
        hlen = h16;
        prefix = 10;
    } else if (maj == 2 || maj == 3) {
        f.read(reinterpret_cast<char*>(&hlen), 4);
        check(bool(f), "short npy v2/v3 header len: " + path);
        prefix = 12;
    } else {
        throw std::runtime_error("unsupported npy major version in: " + path);
    }
    check(hlen > 0 && hlen <= (16u << 20), "invalid npy header len: " + path);
    std::string hdr(hlen, '\0');
    f.read(hdr.data(), static_cast<std::streamsize>(hlen));
    check(bool(f), "short npy header: " + path);

    NpyMeta out;
    out.data_offset = prefix + hlen;

    const auto dp = hdr.find("'descr'");
    const auto dp2 = (dp == std::string::npos) ? hdr.find("\"descr\"") : dp;
    check(dp2 != std::string::npos, "missing descr in npy header: " + path);
    const auto q1 = hdr.find_first_of("'\"", dp2 + 7);
    check(q1 != std::string::npos, "malformed descr in npy header: " + path);
    const char quote = hdr[q1];
    const auto q2 = hdr.find(quote, q1 + 1);
    check(q2 != std::string::npos, "unterminated descr in npy header: " + path);
    out.descr = hdr.substr(q1 + 1, q2 - q1 - 1);
    out.elem_size = npy_elem_size(out.descr);

    const auto fp = hdr.find("fortran_order");
    if (fp != std::string::npos) {
        const auto true_pos = hdr.find("True", fp);
        const auto comma_pos = hdr.find(',', fp);
        if (true_pos != std::string::npos && (comma_pos == std::string::npos || true_pos < comma_pos)) {
            out.fortran_order = true;
        }
    }
    check(!out.fortran_order, "fortran_order=True npy unsupported: " + path);

    const auto sp = hdr.find("shape");
    check(sp != std::string::npos, "missing shape in npy header: " + path);
    const auto p1 = hdr.find('(', sp);
    const auto p2 = hdr.find(')', p1);
    check(p1 != std::string::npos && p2 != std::string::npos, "malformed shape in npy header: " + path);
    const std::string ss = hdr.substr(p1 + 1, p2 - p1 - 1);
    size_t pos = 0;
    size_t elems = 1;
    while (pos < ss.size()) {
        while (pos < ss.size() && (ss[pos] == ' ' || ss[pos] == ',' || ss[pos] == '\t')) ++pos;
        if (pos >= ss.size()) break;
        size_t e = pos;
        while (e < ss.size() && ss[e] >= '0' && ss[e] <= '9') ++e;
        check(e > pos, "non-integer shape dim in npy header: " + path);
        const size_t dim = std::stoull(ss.substr(pos, e - pos));
        check(dim == 0 || elems <= std::numeric_limits<size_t>::max() / dim, "npy shape overflow: " + path);
        out.shape.push_back(dim);
        elems *= dim;
        pos = e;
    }
    out.elem_count = elems;
    return out;
}

class MappedNpy {
    int fd_ = -1;
    void* map_ = MAP_FAILED;
    size_t map_size_ = 0;
    NpyMeta meta_{};

public:
    MappedNpy() = default;
    explicit MappedNpy(const std::string& path, bool sequential = true) {
        meta_ = parse_npy_header(path);
        check(meta_.elem_count <= std::numeric_limits<size_t>::max() / meta_.elem_size,
              "npy byte size overflow: " + path);
        const size_t payload_bytes = meta_.elem_count * meta_.elem_size;
        check(meta_.data_offset <= std::numeric_limits<size_t>::max() - payload_bytes,
              "npy file size overflow: " + path);
        const size_t expected_size = meta_.data_offset + payload_bytes;

        fd_ = ::open(path.c_str(), O_RDONLY);
        check(fd_ >= 0, "open(O_RDONLY) failed: " + path + " (" + std::strerror(errno) + ")");
        struct stat st{};
        check(::fstat(fd_, &st) == 0, "fstat failed: " + path);
        check(st.st_size >= 0 && static_cast<size_t>(st.st_size) >= expected_size,
              "short npy file: " + path);
        map_size_ = static_cast<size_t>(st.st_size);
        if (map_size_ > 0) {
            map_ = ::mmap(nullptr, map_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
            check(map_ != MAP_FAILED, "mmap failed: " + path + " (" + std::strerror(errno) + ")");
            if (sequential) ::madvise(map_, map_size_, MADV_SEQUENTIAL);
        }
    }

    ~MappedNpy() {
        if (map_ != MAP_FAILED && map_size_ > 0) ::munmap(map_, map_size_);
        if (fd_ >= 0) ::close(fd_);
    }

    MappedNpy(const MappedNpy&) = delete;
    MappedNpy& operator=(const MappedNpy&) = delete;

    MappedNpy(MappedNpy&& o) noexcept
        : fd_(o.fd_), map_(o.map_), map_size_(o.map_size_), meta_(std::move(o.meta_)) {
        o.fd_ = -1;
        o.map_ = MAP_FAILED;
        o.map_size_ = 0;
    }

    MappedNpy& operator=(MappedNpy&& o) noexcept {
        if (this != &o) {
            if (map_ != MAP_FAILED && map_size_ > 0) ::munmap(map_, map_size_);
            if (fd_ >= 0) ::close(fd_);
            fd_ = o.fd_;
            map_ = o.map_;
            map_size_ = o.map_size_;
            meta_ = std::move(o.meta_);
            o.fd_ = -1;
            o.map_ = MAP_FAILED;
            o.map_size_ = 0;
        }
        return *this;
    }

    const NpyMeta& meta() const { return meta_; }
    const std::vector<size_t>& shape() const { return meta_.shape; }
    const std::string& descr() const { return meta_.descr; }

    const void* raw_data() const {
        if (map_ == MAP_FAILED) return nullptr;
        return static_cast<const char*>(map_) + meta_.data_offset;
    }

    template <typename T>
    const T* data() const {
        check(sizeof(T) == meta_.elem_size, "npy element size mismatch for descr " + meta_.descr);
        return reinterpret_cast<const T*>(raw_data());
    }

    // Read element i as double for <f8 or <f4 (useful for tests/mixed fixtures).
    double as_double(size_t i) const {
        if (meta_.descr == "<f8") return static_cast<const double*>(raw_data())[i];
        if (meta_.descr == "<f4") return static_cast<double>(static_cast<const float*>(raw_data())[i]);
        throw std::runtime_error("expected <f8 or <f4 npy, got: " + meta_.descr);
    }

    uint8_t as_u8(size_t i) const {
        check(meta_.elem_size == 1, "expected 1-byte npy, got: " + meta_.descr);
        return static_cast<const uint8_t*>(raw_data())[i];
    }
};

inline void save_npy_f64(const std::string& path, const std::vector<size_t>& shape, const double* data) {
    std::string shp = "(";
    size_t elems = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) shp += ", ";
        shp += std::to_string(shape[i]);
        check(shape[i] == 0 || elems <= std::numeric_limits<size_t>::max() / shape[i],
              "save_npy_f64 shape overflow");
        elems *= shape[i];
    }
    if (shape.size() == 1) shp += ",";
    shp += ")";
    std::string hdr = "{'descr': '<f8', 'fortran_order': False, 'shape': " + shp + ", }";
    while ((10 + hdr.size() + 1) % 64 != 0) hdr.push_back(' ');
    hdr.push_back('\n');
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    check(bool(f), "open npy out failed: " + path);
    const char magic[6] = {'\x93', 'N', 'U', 'M', 'P', 'Y'};
    const uint8_t ver[2] = {1, 0};
    const uint16_t hl = static_cast<uint16_t>(hdr.size());
    f.write(magic, 6);
    f.write(reinterpret_cast<const char*>(ver), 2);
    f.write(reinterpret_cast<const char*>(&hl), 2);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    const char* p = reinterpret_cast<const char*>(data);
    size_t rem = elems * sizeof(double);
    while (rem > 0) {
        const size_t chunk = std::min<size_t>(rem, 64ULL << 20);
        f.write(p, static_cast<std::streamsize>(chunk));
        p += chunk;
        rem -= chunk;
    }
    check(bool(f), "write npy failed: " + path);
}

inline void save_npy_f32(const std::string& path, const std::vector<size_t>& shape, const double* data) {
    std::string shp = "(";
    size_t elems = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) shp += ", ";
        shp += std::to_string(shape[i]);
        check(shape[i] == 0 || elems <= std::numeric_limits<size_t>::max() / shape[i],
              "save_npy_f32 shape overflow");
        elems *= shape[i];
    }
    if (shape.size() == 1) shp += ",";
    shp += ")";
    std::string hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': " + shp + ", }";
    while ((10 + hdr.size() + 1) % 64 != 0) hdr.push_back(' ');
    hdr.push_back('\n');
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    check(bool(f), "open npy out failed: " + path);
    const char magic[6] = {'\x93', 'N', 'U', 'M', 'P', 'Y'};
    const uint8_t ver[2] = {1, 0};
    const uint16_t hl = static_cast<uint16_t>(hdr.size());
    f.write(magic, 6);
    f.write(reinterpret_cast<const char*>(ver), 2);
    f.write(reinterpret_cast<const char*>(&hl), 2);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    constexpr size_t kChunkElems = 16ULL << 20;  // 64 MiB buffer
    std::vector<float> buf(std::min(elems, kChunkElems));
    size_t off = 0;
    while (off < elems) {
        const size_t n = std::min(elems - off, buf.size());
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (n >= 32768)
#endif
        for (size_t i = 0; i < n; ++i) buf[i] = static_cast<float>(data[off + i]);
        f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(n * sizeof(float)));
        off += n;
    }
    check(bool(f), "write npy failed: " + path);
}

struct PairRec {
    float a[3], b[3], w;
    uint32_t tag;
};
static_assert(sizeof(PairRec) == 32);

struct PairStencil64 {
    uint64_t idx[16];
    float c[16];
    float base_w;
    float w;
};

inline std::vector<PairRec> load_pairs_bin_zrange(
    const std::string& pairs_path, double min_w, int max_lag,
    double src_sp, double src_oz, double z_lo_um, double z_hi_um, bool filter_z) {
    if (filter_z) {
        check(src_sp > 0.0 && std::isfinite(src_sp) && std::isfinite(src_oz) &&
                  std::isfinite(z_lo_um) && std::isfinite(z_hi_um) && z_lo_um <= z_hi_um,
              "invalid Z filter bounds for load_pairs_bin_zrange");
    }
    std::ifstream pf(pairs_path, std::ios::binary);
    check(bool(pf), "open pairs failed: " + pairs_path);
    char magic[8]{};
    pf.read(magic, 8);
    check(bool(pf) && std::memcmp(magic, "SPZPAIR1", 8) == 0, "bad pairs magic: " + pairs_path);
    pf.seekg(0, std::ios::end);
    const std::streamoff end_pos = pf.tellg();
    check(end_pos >= 8, "truncated pairs file: " + pairs_path);
    const size_t sz = static_cast<size_t>(end_pos) - 8;
    check(sz % sizeof(PairRec) == 0, "pairs file size not multiple of 32: " + pairs_path);
    pf.seekg(8);
    const size_t nrec = sz / sizeof(PairRec);
    std::vector<PairRec> out;
    if (!filter_z) out.reserve(nrec);
    constexpr size_t kChunk = 1u << 16;
    std::vector<PairRec> buf(std::min(nrec, kChunk));
    size_t rem = nrec;
    while (rem > 0) {
        const size_t take = std::min(rem, buf.size());
        pf.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(take * sizeof(PairRec)));
        check(bool(pf), "short pairs read: " + pairs_path);
        for (size_t i = 0; i < take; ++i) {
            const PairRec& r = buf[i];
            const int lag = static_cast<int>((r.tag >> 8) & 0xffu);
            if (!(static_cast<double>(r.w) >= min_w && r.w > 0.0f && lag <= max_lag)) continue;
            if (filter_z) {
                const double az = src_oz + double(r.a[2]) * src_sp;
                const double bz = src_oz + double(r.b[2]) * src_sp;
                if (!std::isfinite(az) || !std::isfinite(bz)) continue;
                if (az < z_lo_um || az > z_hi_um || bz < z_lo_um || bz > z_hi_um) continue;
            }
            out.push_back(r);
        }
        rem -= take;
    }
    return out;
}

inline std::vector<PairRec> load_pairs_bin(const std::string& pairs_path, double min_w, int max_lag) {
    return load_pairs_bin_zrange(pairs_path, min_w, max_lag, 1.0, 0.0, 0.0, 0.0, false);
}

// Single streaming pass over SPZPAIR1 computing per-Z-plane lower-endpoint histogram for exact
// per-band VRAM planning without loading the entire scroll's pairs into one band.
inline void scan_pairs_bin_z_hist(
    const std::string& pairs_path, double min_w, int max_lag,
    double src_sp, double src_oz, double z_base_um, double sp, size_t total_nz,
    std::vector<size_t>& per_plane_counts, size_t& total_in_range) {
    check(total_nz >= 2 && sp > 0.0 && std::isfinite(sp) &&
              src_sp > 0.0 && std::isfinite(src_sp) &&
              std::isfinite(src_oz) && std::isfinite(z_base_um),
          "invalid Z range for scan_pairs_bin_z_hist");
    per_plane_counts.assign(total_nz, 0);
    total_in_range = 0;
    std::ifstream pf(pairs_path, std::ios::binary);
    check(bool(pf), "open pairs failed: " + pairs_path);
    char magic[8]{};
    pf.read(magic, 8);
    check(bool(pf) && std::memcmp(magic, "SPZPAIR1", 8) == 0, "bad pairs magic: " + pairs_path);
    pf.seekg(0, std::ios::end);
    const std::streamoff end_pos = pf.tellg();
    check(end_pos >= 8, "truncated pairs file: " + pairs_path);
    const size_t sz = static_cast<size_t>(end_pos) - 8;
    check(sz % sizeof(PairRec) == 0, "pairs file size not multiple of 32: " + pairs_path);
    pf.seekg(8);
    const size_t nrec = sz / sizeof(PairRec);
    const double eps = 1e-4 * sp;
    const double z_lo_all = z_base_um - eps;
    const double z_hi_all = z_base_um + double(total_nz - 1) * sp + eps;
    constexpr size_t kChunk = 1u << 16;
    std::vector<PairRec> buf(std::min(nrec, kChunk));
    size_t rem = nrec;
    while (rem > 0) {
        const size_t take = std::min(rem, buf.size());
        pf.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(take * sizeof(PairRec)));
        check(bool(pf), "short pairs read: " + pairs_path);
        for (size_t i = 0; i < take; ++i) {
            const PairRec& r = buf[i];
            const int lag = static_cast<int>((r.tag >> 8) & 0xffu);
            if (!(static_cast<double>(r.w) >= min_w && r.w > 0.0f && lag <= max_lag)) continue;
            const double az = src_oz + double(r.a[2]) * src_sp;
            const double bz = src_oz + double(r.b[2]) * src_sp;
            if (!std::isfinite(az) || !std::isfinite(bz)) continue;
            const double lo_z = std::min(az, bz);
            const double hi_z = std::max(az, bz);
            if (lo_z < z_lo_all || hi_z > z_hi_all) continue;
            const double rel = (lo_z - z_base_um) / sp;
            const size_t p_lo = (rel <= 0.0) ? 0 : std::min(total_nz - 1, static_cast<size_t>(std::floor(rel + 1e-9)));
            ++per_plane_counts[p_lo];
            ++total_in_range;
        }
        rem -= take;
    }
}

// Single streaming pass partitioning SPZPAIR1 into per-band SPZPAIR1 files using bounded RAM
// and at most one open output file descriptor at a time (immune to RLIMIT_NOFILE).
inline std::vector<std::string> partition_pairs_bin_for_bands(
    const std::string& pairs_path, double min_w, int max_lag,
    double src_sp, double src_oz, double min_oz, double sp,
    const std::vector<std::pair<size_t, size_t>>& band_z_ranges,
    const std::string& out_dir, std::vector<size_t>& band_counts) {
    check(sp > 0.0 && std::isfinite(sp) && src_sp > 0.0 && std::isfinite(src_sp) &&
              std::isfinite(src_oz) && std::isfinite(min_oz),
          "invalid spacing/origin for partition_pairs_bin_for_bands");
    const size_t nb = band_z_ranges.size();
    band_counts.assign(nb, 0);
    std::vector<std::string> paths(nb);
    if (nb == 0) return paths;
    std::filesystem::create_directories(out_dir);

    struct BandZBox {
        double lo = 0.0;
        double hi = 0.0;
    };
    std::vector<BandZBox> boxes(nb);
    const double eps = 1e-4 * sp;
    for (size_t b = 0; b < nb; ++b) {
        check(band_z_ranges[b].second >= band_z_ranges[b].first + 2, "invalid band Z range for pair partition");
        check(b == 0 || (band_z_ranges[b].first >= band_z_ranges[b - 1].first &&
                         band_z_ranges[b].second >= band_z_ranges[b - 1].second),
              "band Z ranges must be monotonically ordered for pair partition");
        boxes[b].lo = min_oz + double(band_z_ranges[b].first) * sp - eps;
        boxes[b].hi = min_oz + double(band_z_ranges[b].second - 1) * sp + eps;
        paths[b] = out_dir + "/pairs_b" + std::to_string(b) + ".bin";
    }
    std::vector<uint8_t> initialized(nb, 0u);
    std::vector<std::vector<PairRec>> pending(nb);
    constexpr size_t kFlushRecs = 4096;  // 128 KiB per band flush chunk
    auto flush_band = [&](size_t b) {
        if (pending[b].empty()) return;
        std::ofstream out;
        if (!initialized[b]) {
            out.open(paths[b], std::ios::binary | std::ios::trunc);
            check(bool(out), "open partitioned pairs out failed: " + paths[b]);
            out.write("SPZPAIR1", 8);
            initialized[b] = 1u;
        } else {
            out.open(paths[b], std::ios::binary | std::ios::app);
            check(bool(out), "append partitioned pairs out failed: " + paths[b]);
        }
        out.write(reinterpret_cast<const char*>(pending[b].data()),
                  static_cast<std::streamsize>(pending[b].size() * sizeof(PairRec)));
        out.close();
        check(bool(out), "write partitioned pairs failed: " + paths[b]);
        band_counts[b] += pending[b].size();
        pending[b].clear();
    };

    std::ifstream pf(pairs_path, std::ios::binary);
    check(bool(pf), "open pairs failed: " + pairs_path);
    char magic[8]{};
    pf.read(magic, 8);
    check(bool(pf) && std::memcmp(magic, "SPZPAIR1", 8) == 0, "bad pairs magic: " + pairs_path);
    pf.seekg(0, std::ios::end);
    const std::streamoff end_pos = pf.tellg();
    check(end_pos >= 8, "truncated pairs file: " + pairs_path);
    const size_t sz = static_cast<size_t>(end_pos) - 8;
    check(sz % sizeof(PairRec) == 0, "pairs file size not multiple of 32: " + pairs_path);
    pf.seekg(8);
    const size_t nrec = sz / sizeof(PairRec);

    constexpr size_t kChunk = 1u << 16;
    std::vector<PairRec> buf(std::min(nrec, kChunk));
    size_t rem = nrec;
    while (rem > 0) {
        const size_t take = std::min(rem, buf.size());
        pf.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(take * sizeof(PairRec)));
        check(bool(pf), "short pairs read: " + pairs_path);
        for (size_t i = 0; i < take; ++i) {
            const PairRec& r = buf[i];
            const int lag = static_cast<int>((r.tag >> 8) & 0xffu);
            if (!(static_cast<double>(r.w) >= min_w && r.w > 0.0f && lag <= max_lag)) continue;
            const double az = src_oz + double(r.a[2]) * src_sp;
            const double bz = src_oz + double(r.b[2]) * src_sp;
            if (!std::isfinite(az) || !std::isfinite(bz)) continue;
            const double lo_z = std::min(az, bz);
            const double hi_z = std::max(az, bz);
            // bands are sorted by z0 (boxes[b].lo is non-decreasing): binary search first band with boxes[b].hi >= hi_z.
            size_t b_first = static_cast<size_t>(
                std::lower_bound(boxes.begin(), boxes.end(), hi_z,
                                 [](const BandZBox& bx, double v) { return bx.hi < v; }) - boxes.begin());
            for (size_t b = b_first; b < nb && boxes[b].lo <= lo_z; ++b) {
                if (lo_z >= boxes[b].lo && hi_z <= boxes[b].hi) {
                    pending[b].push_back(r);
                    if (pending[b].size() >= kFlushRecs) flush_band(b);
                }
            }
        }
        rem -= take;
    }
    for (size_t b = 0; b < nb; ++b) {
        flush_band(b);
        if (band_counts[b] == 0) {
            std::error_code ec;
            std::filesystem::remove(paths[b], ec);
            paths[b] = "none";
        }
    }
    return paths;
}

inline bool build_trilin_pair(const PairRec& rec, double src_sp,
                              double ox, double oy, double oz,
                              double spx, double spy, double spz,
                              size_t nz, size_t ny, size_t nx,
                              double alpha_fib, PairStencil64& out,
                              double src_ox = 0.0, double src_oy = 0.0, double src_oz = 0.0) {
    if (nx < 2 || ny < 2 || nz < 2) return false;
    const double pts[2][3] = {
        {(src_ox + double(rec.a[0]) * src_sp - ox) / spx,
         (src_oy + double(rec.a[1]) * src_sp - oy) / spy,
         (src_oz + double(rec.a[2]) * src_sp - oz) / spz},
        {(src_ox + double(rec.b[0]) * src_sp - ox) / spx,
         (src_oy + double(rec.b[1]) * src_sp - oy) / spy,
         (src_oz + double(rec.b[2]) * src_sp - oz) / spz}
    };
    const size_t plane = ny * nx;
    int k = 0;
    for (int side = 0; side < 2; ++side) {
        const double fx = pts[side][0], fy = pts[side][1], fz = pts[side][2];
        if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(fz)) return false;
        if (fx < 0.0 || fx > double(nx - 1) || fy < 0.0 || fy > double(ny - 1) || fz < 0.0 || fz > double(nz - 1))
            return false;
        const size_t x0 = std::min(nx - 2, static_cast<size_t>(fx));
        const size_t y0 = std::min(ny - 2, static_cast<size_t>(fy));
        const size_t z0 = std::min(nz - 2, static_cast<size_t>(fz));
        const double tx = fx - double(x0), ty = fy - double(y0), tz = fz - double(z0);
        const double sgn = (side == 0) ? 1.0 : -1.0;
        for (size_t dz = 0; dz < 2; ++dz) {
            const double wz = dz ? tz : (1.0 - tz);
            for (size_t dy = 0; dy < 2; ++dy) {
                const double wy = wz * (dy ? ty : (1.0 - ty));
                for (size_t dx = 0; dx < 2; ++dx) {
                    out.idx[k] = static_cast<uint64_t>((z0 + dz) * plane + (y0 + dy) * nx + (x0 + dx));
                    out.c[k] = static_cast<float>(sgn * wy * (dx ? tx : (1.0 - tx)));
                    ++k;
                }
            }
        }
    }
    out.base_w = static_cast<float>(alpha_fib * double(rec.w));
    out.w = out.base_w;
    return true;
}

struct SolverConfig {
    std::string dir;
    std::string pairs_path;
    std::string out_path;
    double alpha_fib = 0.0;
    double min_w = 0.0;
    double huber_wsm = 0.0;
    int irls_steps = 1;
    int inpaint_passes = 0;
    int max_lag = 255;
    double huber_pairs = 0.0;
    double ox = 17203.2;
    double oy = 11059.2;
    double oz = 82944.0;
    double sp = 38.4;
    double src_sp = 9.6;
    double src_ox = 0.0;
    double src_oy = 0.0;
    double src_oz = 0.0;

    int device = 0;
    std::string precision = "mixed";  // mixed | fp64 | bf16
    std::string smoother = "rbgs";      // rbgs | jacobi
    std::string coarsen = "arith";      // arith | harmonic | galerkin
    int vcycle_sweeps = 1;
    int coarse_max = 512;
    double rtol = 1e-8;
    double irls_rtol = 1e-5;
    int irls_maxiter = 120;
    int maxiter = 400;
    int check_every = 10;
    bool cuda_graph = true;
    bool fmg = false;
    std::string init_sol_path;
    bool init_sol_phys = false;
    double init_src_ox = 0.0;
    double init_src_oy = 0.0;
    double init_src_oz = 0.0;
    double init_src_sp = 0.0;
    std::string from_winding_manifest;
    size_t from_z0 = 0;
    size_t from_z1 = 0;
    bool confidence_weights = true;
    double unobserved_weight = 1e-4;
    bool prob_peaks = false;
    std::string prob_npy_path;
    std::string ct_pitch_path;
    std::string z_lo_pin_path;
    std::string z_hi_pin_path;
    size_t downsample = 1;
    bool persistent_bands = true;
    bool schwarz_bands = false;
    int schwarz_sweeps = 2;
    size_t coarse_ds = 0;  // 0 = auto

    uint8_t pin_flags() const {
        return static_cast<uint8_t>((!z_lo_pin_path.empty() ? 1u : 0u) |
                                    (!z_hi_pin_path.empty() ? 2u : 0u));
    }
    bool self_test = false;
    bool benchmark = false;
    bool profile = false;
    size_t bench_nz = 44;
    size_t bench_ny = 1024;
    size_t bench_nx = 1024;

    bool plan_bands = false;
    size_t plan_nz = 0;
    size_t plan_ny = 0;
    size_t plan_nx = 0;
    std::string plan_out_path;
    bool output_json = false;
    bool run_bands = false;
    std::string run_plan_path;
    std::string run_bands_root;
    std::string run_out_root;
    std::string devices_csv;
    std::string sim_gpus_spec;
    std::string pairs_file = "pairs.bin";
    size_t z_begin = 0;
    size_t overlap_z = 8;
    size_t align_z = 8;
    size_t min_band_z = 44;
    size_t max_band_z = 0;
    size_t band_z = 0;
    size_t num_bands = 0;
    size_t est_pairs = 0;
    size_t vram_reserve_mb = 1024;
    double vram_util = 0.78;
    bool force = false;
    bool dry_run = false;
    bool skip_vram_check = false;
    std::string out_dtype = "fp64";
    std::string pack_compact_dir;
    bool compact_grid_set = false;
    size_t compact_grid_nz = 0;
    size_t compact_grid_ny = 0;
    size_t compact_grid_nx = 0;
    double compact_grid_ox = 0.0;
    double compact_grid_oy = 0.0;
    double compact_grid_oz = 0.0;
    bool align_sign = false;
    std::string from_compact_dir;
    std::string stitch_out_path;
    std::string stitch_mask_path;
    bool cleanup_bands = false;
    bool show_help = false;
};

inline double parse_double_strict(const std::string& s, const char* name) {
    check(!s.empty(), std::string("empty value for ") + name);
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(s.c_str(), &end);
    check(errno == 0 && end == s.c_str() + s.size() && std::isfinite(v),
          std::string("invalid float for ") + name + ": " + s);
    return v;
}

inline long long parse_i64_strict(const std::string& s, const char* name) {
    check(!s.empty(), std::string("empty value for ") + name);
    char* end = nullptr;
    errno = 0;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    check(errno == 0 && end == s.c_str() + s.size(),
          std::string("invalid integer for ") + name + ": " + s);
    return v;
}

inline bool is_nonneg_int_token(const std::string& s) {
    if (s.empty()) return false;
    for (char ch : s) {
        if (ch < '0' || ch > '9') return false;
    }
    return true;
}

inline const char* cli_usage() {
    return "usage: <dir> <pairs.bin> <out.npy> <alpha_fib> <min_w> <huber_wsm> <irls_steps> "
           "[inpaint_passes] [max_lag] [huber_pairs] [ox oy oz sp] [options]\n"
           "options:\n"
           "  --device <int>           CUDA device ordinal (default 0)\n"
           "  --precision mixed|fp64|bf16 inner precision (default mixed; bf16 uses FPCG)\n"
           "  --smoother rbgs|jacobi   MG smoother (default rbgs)\n"
           "  --coarsen arith|harmonic|galerkin coarse-weight homogenization (default arith)\n"
           "  --vcycle-sweeps <int>    fine pre/post sweeps (default 1)\n"
           "  --coarse-max <int>       max coarsest nodes (default 512, max 4096)\n"
           "  --rtol <double>          relative residual tolerance (default 1e-8)\n"
           "  --irls-rtol <double>     early IRLS outer rtol (default 1e-5)\n"
           "  --irls-maxiter <int>     early IRLS outer max PCG iters (default 120)\n"
           "  --fmg 0|1                enable Full Multigrid warm-start (default 0)\n"
           "  --init-sol <path.npy>    warm-start initial solution (same or coarser shape)\n"
           "  --from-winding M Z0 Z1   ingest winding_tiles.json directly for Z in [Z0, Z1)\n"
           "  --pack-compact <dir>     pack --from-winding range into SPZOBS1 compact slabs (12 B/obs)\n"
           "  --compact-grid NZ NY NX OX OY OZ declare global lattice when packing Z super-bands\n"
           "  --align-sign             correlate Z overlap with existing SPZOBS1 slabs to align +/-1 sign\n"
           "  --from-compact D Z0 Z1   ingest SPZOBS1 compact manifest dir D for Z in [Z0, Z1)\n"
           "  --out-dtype fp64|fp32    output winding.npy dtype (default fp64)\n"
           "  --confidence-weights 0|1 match scroll prepare confidence weights (default 1)\n"
           "  --unobserved-weight <d>  weight of unobserved nodes in (0, 1] (default 1e-4)\n"
           "  --prob-peaks             apply 1D surface_prob peak-density pitch scaling\n"
           "  --prob-npy <path.npy>    surface_prob volume for --prob-peaks without --from-winding\n"
           "  --ct-pitch <ct.npy>      GPU blind CT-guided local pitch scaling before inpaint\n"
           "  --z-lo-pin <2d.npy>      Dirichlet boundary plane for z == 0\n"
           "  --z-hi-pin <2d.npy>      Dirichlet boundary plane for z == nz - 1\n"
           "  --downsample <int>       W-weighted KxKxK coarsening factor in [1, 16] after --from-winding\n"
           "  --schwarz-bands <odir>   automated streaming-coarse + multi-GPU Red-Black 2-Level Schwarz\n"
           "  --schwarz-sweeps <int>   Red-Black fine Schwarz exchange sweeps in [0, 16] (default 2)\n"
           "  --coarse-ds <int>        coarse downsampling factor in [0, 16] (default 0=auto)\n"
           "  --stitch-out <path.npy>  stream cosine-blended --schwarz-bands field to one .npy file\n"
           "  --stitch-mask <path.npy> stream --from-compact observed mask (|b1) to one .npy file\n"
           "  --cleanup-bands          remove per-band winding.npy files and pins after --stitch-out\n"
           "  --fork-bands             use fork/exec per band instead of persistent GPU workers\n"
           "  --check-every <int>      graph replay batch size (default 10)\n"
           "  --cuda-graph 0|1         enable CUDA Graph capture (default 1)\n"
           "  --src-sp <double>        source spacing in um for pairs (default 9.6)\n"
           "  --src-origin <ox oy oz>  source CT origin in um for pairs (default 0 0 0)\n"
           "  --self-test              run built-in numerical verification suite\n"
           "  --benchmark [nz ny nx]   run synthetic performance benchmark\n"
           "  --profile                print per-phase CUDA timings and GPU STREAM bandwidth in --benchmark\n"
           "  --skip-vram-check        disable pre-allocation cudaMemGetInfo guard\n"
           "  --plan-bands NZ NY NX    plan dynamic Z bands from GPU VRAM & count\n"
           "  --run-bands PLAN BDIR ODIR  run planned bands across GPUs with resume receipts\n"
           "  --plan-out <path>        write band plan JSON manifest atomically\n"
           "  --json                   print band plan as JSON\n"
           "  --devices <csv>          GPU ordinals for planning/execution (e.g. 0,1)\n"
           "  --sim-gpus G:GB          simulate G GPUs with GB VRAM each in --plan-bands\n"
           "  --z-begin <int>          global starting Z index (default 0)\n"
           "  --overlap-z <int>        minimum overlap between adjacent bands (default 8)\n"
           "  --align-z <int>          stride alignment for Z bands (default 8)\n"
           "  --min-band-z <int>       preferred minimum band height in Z (default 44)\n"
           "  --max-band-z <int>       optional cap on band height in Z (default 0=none)\n"
           "  --band-z <int>           explicit band height override\n"
           "  --num-bands <int>        explicit band count override\n"
           "  --vram-util <double>     target fraction of free VRAM in (0.1, 0.95] (default 0.78)\n"
           "  --reserve-mb <int>       extra VRAM headroom in MiB (default 1024)\n"
           "  --est-pairs <int>        estimated active SPZPAIR1 pairs/band for planning\n"
           "  --huber-wsm <double>     named huber_wsm for --plan-bands VRAM budget\n"
           "  --huber-pairs <double>   named huber_pairs for --plan-bands VRAM budget\n"
           "  --inpaint-passes <int>   named inpaint_passes for --plan-bands VRAM budget\n"
           "  --pairs-file <name|path> pairs file per band dir, shared path, or none (default pairs.bin)\n"
           "  --force                  re-run bands even if RECEIPT.json says ok\n"
           "  --dry-run                print --run-bands commands without launching\n";
}

inline SolverConfig parse_cli(int argc, char** argv) {
    SolverConfig cfg;
    std::vector<std::string> pos;
    auto need_val = [&](int& i, const char* flag) -> std::string {
        check(i + 1 < argc, std::string("missing value for ") + flag);
        return std::string(argv[++i]);
    };

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            cfg.show_help = true;
            return cfg;
        } else if (arg == "--device") {
            cfg.device = static_cast<int>(parse_i64_strict(need_val(i, "--device"), "--device"));
        } else if (arg == "--precision") {
            cfg.precision = need_val(i, "--precision");
            check(cfg.precision == "mixed" || cfg.precision == "fp64" || cfg.precision == "bf16",
                  "invalid --precision (expected mixed|fp64|bf16): " + cfg.precision);
        } else if (arg == "--smoother") {
            cfg.smoother = need_val(i, "--smoother");
            check(cfg.smoother == "rbgs" || cfg.smoother == "jacobi",
                  "invalid --smoother (expected rbgs|jacobi): " + cfg.smoother);
        } else if (arg == "--coarsen") {
            cfg.coarsen = need_val(i, "--coarsen");
            check(cfg.coarsen == "harmonic" || cfg.coarsen == "arith" || cfg.coarsen == "galerkin",
                  "invalid --coarsen (expected harmonic|arith|galerkin): " + cfg.coarsen);
        } else if (arg == "--vcycle-sweeps") {
            cfg.vcycle_sweeps = static_cast<int>(parse_i64_strict(need_val(i, "--vcycle-sweeps"), "--vcycle-sweeps"));
            check(cfg.vcycle_sweeps >= 1 && cfg.vcycle_sweeps <= 16, "--vcycle-sweeps must be in [1, 16]");
        } else if (arg == "--coarse-max") {
            cfg.coarse_max = static_cast<int>(parse_i64_strict(need_val(i, "--coarse-max"), "--coarse-max"));
            check(cfg.coarse_max >= 8 && cfg.coarse_max <= 4096, "--coarse-max must be in [8, 4096]");
        } else if (arg == "--rtol") {
            cfg.rtol = parse_double_strict(need_val(i, "--rtol"), "--rtol");
            check(cfg.rtol > 0.0 && cfg.rtol < 1.0, "--rtol must be in (0, 1)");
        } else if (arg == "--irls-rtol") {
            cfg.irls_rtol = parse_double_strict(need_val(i, "--irls-rtol"), "--irls-rtol");
            check(cfg.irls_rtol > 0.0 && cfg.irls_rtol < 1.0, "--irls-rtol must be in (0, 1)");
        } else if (arg == "--irls-maxiter") {
            cfg.irls_maxiter = static_cast<int>(parse_i64_strict(need_val(i, "--irls-maxiter"), "--irls-maxiter"));
            check(cfg.irls_maxiter >= 1, "--irls-maxiter must be >= 1");
        } else if (arg == "--fmg") {
            const long long f = parse_i64_strict(need_val(i, "--fmg"), "--fmg");
            check(f == 0 || f == 1, "--fmg must be 0 or 1");
            cfg.fmg = (f != 0);
        } else if (arg == "--init-sol") {
            cfg.init_sol_path = need_val(i, "--init-sol");
        } else if (arg == "--from-winding") {
            cfg.from_winding_manifest = need_val(i, "--from-winding");
            check(!cfg.from_winding_manifest.empty(), "--from-winding manifest path must be non-empty");
            const long long z0 = parse_i64_strict(need_val(i, "--from-winding"), "from_z0");
            const long long z1 = parse_i64_strict(need_val(i, "--from-winding"), "from_z1");
            check(z0 >= 0 && z1 >= z0 + 2, "--from-winding requires 0 <= Z0 and Z1 >= Z0 + 2");
            cfg.from_z0 = static_cast<size_t>(z0);
            cfg.from_z1 = static_cast<size_t>(z1);
        } else if (arg == "--pack-compact") {
            cfg.pack_compact_dir = need_val(i, "--pack-compact");
            check(!cfg.pack_compact_dir.empty(), "--pack-compact dir must be non-empty");
        } else if (arg == "--compact-grid") {
            cfg.compact_grid_set = true;
            const long long gnz = parse_i64_strict(need_val(i, "--compact-grid"), "compact_grid_nz");
            const long long gny = parse_i64_strict(need_val(i, "--compact-grid"), "compact_grid_ny");
            const long long gnx = parse_i64_strict(need_val(i, "--compact-grid"), "compact_grid_nx");
            check(gnz >= 2 && gny >= 2 && gnx >= 2, "--compact-grid NZ NY NX must be >= 2");
            cfg.compact_grid_nz = static_cast<size_t>(gnz);
            cfg.compact_grid_ny = static_cast<size_t>(gny);
            cfg.compact_grid_nx = static_cast<size_t>(gnx);
            cfg.compact_grid_ox = parse_double_strict(need_val(i, "--compact-grid"), "compact_grid_ox");
            cfg.compact_grid_oy = parse_double_strict(need_val(i, "--compact-grid"), "compact_grid_oy");
            cfg.compact_grid_oz = parse_double_strict(need_val(i, "--compact-grid"), "compact_grid_oz");
        } else if (arg == "--align-sign") {
            cfg.align_sign = true;
        } else if (arg == "--from-compact") {
            cfg.from_compact_dir = need_val(i, "--from-compact");
            check(!cfg.from_compact_dir.empty(), "--from-compact dir must be non-empty");
            const long long z0 = parse_i64_strict(need_val(i, "--from-compact"), "from_z0");
            const long long z1 = parse_i64_strict(need_val(i, "--from-compact"), "from_z1");
            check(z0 >= 0 && z1 >= z0 + 2, "--from-compact requires 0 <= Z0 and Z1 >= Z0 + 2");
            cfg.from_z0 = static_cast<size_t>(z0);
            cfg.from_z1 = static_cast<size_t>(z1);
        } else if (arg == "--out-dtype") {
            cfg.out_dtype = need_val(i, "--out-dtype");
            check(cfg.out_dtype == "fp64" || cfg.out_dtype == "fp32",
                  "invalid --out-dtype (expected fp64|fp32): " + cfg.out_dtype);
        } else if (arg == "--confidence-weights") {
            const long long cw = parse_i64_strict(need_val(i, "--confidence-weights"), "--confidence-weights");
            check(cw == 0 || cw == 1, "--confidence-weights must be 0 or 1");
            cfg.confidence_weights = (cw != 0);
        } else if (arg == "--unobserved-weight") {
            cfg.unobserved_weight = parse_double_strict(need_val(i, "--unobserved-weight"), "--unobserved-weight");
            check(cfg.unobserved_weight > 0.0 && cfg.unobserved_weight <= 1.0,
                  "--unobserved-weight must be in (0, 1]");
        } else if (arg == "--prob-peaks") {
            cfg.prob_peaks = true;
        } else if (arg == "--prob-npy") {
            cfg.prob_npy_path = need_val(i, "--prob-npy");
        } else if (arg == "--ct-pitch") {
            cfg.ct_pitch_path = need_val(i, "--ct-pitch");
        } else if (arg == "--z-lo-pin") {
            cfg.z_lo_pin_path = need_val(i, "--z-lo-pin");
        } else if (arg == "--z-hi-pin") {
            cfg.z_hi_pin_path = need_val(i, "--z-hi-pin");
        } else if (arg == "--downsample") {
            const long long ds = parse_i64_strict(need_val(i, "--downsample"), "--downsample");
            check(ds >= 1 && ds <= 16, "--downsample must be in [1, 16]");
            cfg.downsample = static_cast<size_t>(ds);
        } else if (arg == "--schwarz-bands") {
            cfg.schwarz_bands = true;
            cfg.run_out_root = need_val(i, "--schwarz-bands");
        } else if (arg == "--schwarz-sweeps") {
            const long long sw = parse_i64_strict(need_val(i, "--schwarz-sweeps"), "--schwarz-sweeps");
            check(sw >= 0 && sw <= 16, "--schwarz-sweeps must be in [0, 16]");
            cfg.schwarz_sweeps = static_cast<int>(sw);
        } else if (arg == "--coarse-ds") {
            const long long cds = parse_i64_strict(need_val(i, "--coarse-ds"), "--coarse-ds");
            check(cds >= 0 && cds <= 16, "--coarse-ds must be in [0, 16]");
            cfg.coarse_ds = static_cast<size_t>(cds);
        } else if (arg == "--stitch-out") {
            cfg.stitch_out_path = need_val(i, "--stitch-out");
            check(!cfg.stitch_out_path.empty(), "--stitch-out path must be non-empty");
        } else if (arg == "--stitch-mask") {
            cfg.stitch_mask_path = need_val(i, "--stitch-mask");
            check(!cfg.stitch_mask_path.empty(), "--stitch-mask path must be non-empty");
        } else if (arg == "--cleanup-bands") {
            cfg.cleanup_bands = true;
        } else if (arg == "--fork-bands") {
            cfg.persistent_bands = false;
        } else if (arg == "--maxiter") {
            cfg.maxiter = static_cast<int>(parse_i64_strict(need_val(i, "--maxiter"), "--maxiter"));
            check(cfg.maxiter >= 1, "--maxiter must be >= 1");
        } else if (arg == "--check-every") {
            cfg.check_every = static_cast<int>(parse_i64_strict(need_val(i, "--check-every"), "--check-every"));
            check(cfg.check_every >= 1 && cfg.check_every <= 1000, "--check-every must be in [1, 1000]");
        } else if (arg == "--cuda-graph") {
            const long long g = parse_i64_strict(need_val(i, "--cuda-graph"), "--cuda-graph");
            check(g == 0 || g == 1, "--cuda-graph must be 0 or 1");
            cfg.cuda_graph = (g != 0);
        } else if (arg == "--src-sp") {
            cfg.src_sp = parse_double_strict(need_val(i, "--src-sp"), "--src-sp");
            check(cfg.src_sp > 0.0, "--src-sp must be > 0");
        } else if (arg == "--src-origin") {
            cfg.src_ox = parse_double_strict(need_val(i, "--src-origin"), "--src-origin ox");
            cfg.src_oy = parse_double_strict(need_val(i, "--src-origin"), "--src-origin oy");
            cfg.src_oz = parse_double_strict(need_val(i, "--src-origin"), "--src-origin oz");
        } else if (arg == "--self-test") {
            cfg.self_test = true;
        } else if (arg == "--profile") {
            cfg.profile = true;
        } else if (arg == "--skip-vram-check") {
            cfg.skip_vram_check = true;
        } else if (arg == "--json") {
            cfg.output_json = true;
        } else if (arg == "--force") {
            cfg.force = true;
        } else if (arg == "--dry-run") {
            cfg.dry_run = true;
        } else if (arg == "--plan-out") {
            cfg.plan_out_path = need_val(i, "--plan-out");
        } else if (arg == "--devices") {
            cfg.devices_csv = need_val(i, "--devices");
        } else if (arg == "--sim-gpus") {
            cfg.sim_gpus_spec = need_val(i, "--sim-gpus");
        } else if (arg == "--pairs-file") {
            cfg.pairs_file = need_val(i, "--pairs-file");
        } else if (arg == "--z-begin") {
            const long long v = parse_i64_strict(need_val(i, "--z-begin"), "--z-begin");
            check(v >= 0, "--z-begin must be >= 0");
            cfg.z_begin = static_cast<size_t>(v);
        } else if (arg == "--overlap-z") {
            const long long v = parse_i64_strict(need_val(i, "--overlap-z"), "--overlap-z");
            check(v >= 0, "--overlap-z must be >= 0");
            cfg.overlap_z = static_cast<size_t>(v);
        } else if (arg == "--align-z") {
            const long long v = parse_i64_strict(need_val(i, "--align-z"), "--align-z");
            check(v >= 1, "--align-z must be >= 1");
            cfg.align_z = static_cast<size_t>(v);
        } else if (arg == "--min-band-z") {
            const long long v = parse_i64_strict(need_val(i, "--min-band-z"), "--min-band-z");
            check(v >= 2, "--min-band-z must be >= 2");
            cfg.min_band_z = static_cast<size_t>(v);
        } else if (arg == "--max-band-z") {
            const long long v = parse_i64_strict(need_val(i, "--max-band-z"), "--max-band-z");
            check(v >= 0, "--max-band-z must be >= 0");
            cfg.max_band_z = static_cast<size_t>(v);
        } else if (arg == "--band-z") {
            const long long v = parse_i64_strict(need_val(i, "--band-z"), "--band-z");
            check(v >= 2, "--band-z must be >= 2");
            cfg.band_z = static_cast<size_t>(v);
        } else if (arg == "--num-bands") {
            const long long v = parse_i64_strict(need_val(i, "--num-bands"), "--num-bands");
            check(v >= 1, "--num-bands must be >= 1");
            cfg.num_bands = static_cast<size_t>(v);
        } else if (arg == "--est-pairs") {
            const long long v = parse_i64_strict(need_val(i, "--est-pairs"), "--est-pairs");
            check(v >= 0, "--est-pairs must be >= 0");
            cfg.est_pairs = static_cast<size_t>(v);
        } else if (arg == "--reserve-mb") {
            const long long v = parse_i64_strict(need_val(i, "--reserve-mb"), "--reserve-mb");
            check(v >= 0, "--reserve-mb must be >= 0");
            cfg.vram_reserve_mb = static_cast<size_t>(v);
        } else if (arg == "--vram-util") {
            cfg.vram_util = parse_double_strict(need_val(i, "--vram-util"), "--vram-util");
            check(cfg.vram_util > 0.1 && cfg.vram_util <= 0.95, "--vram-util must be in (0.1, 0.95]");
        } else if (arg == "--huber-wsm") {
            cfg.huber_wsm = parse_double_strict(need_val(i, "--huber-wsm"), "--huber-wsm");
            check(cfg.huber_wsm >= 0.0, "--huber-wsm must be >= 0");
        } else if (arg == "--huber-pairs") {
            cfg.huber_pairs = parse_double_strict(need_val(i, "--huber-pairs"), "--huber-pairs");
            check(cfg.huber_pairs >= 0.0, "--huber-pairs must be >= 0");
        } else if (arg == "--inpaint-passes") {
            cfg.inpaint_passes = static_cast<int>(parse_i64_strict(need_val(i, "--inpaint-passes"), "--inpaint-passes"));
            check(cfg.inpaint_passes >= 0, "--inpaint-passes must be >= 0");
        } else if (arg == "--plan-bands") {
            cfg.plan_bands = true;
            cfg.plan_nz = static_cast<size_t>(parse_i64_strict(need_val(i, "--plan-bands"), "plan_nz"));
            cfg.plan_ny = static_cast<size_t>(parse_i64_strict(need_val(i, "--plan-bands"), "plan_ny"));
            cfg.plan_nx = static_cast<size_t>(parse_i64_strict(need_val(i, "--plan-bands"), "plan_nx"));
            check(cfg.plan_nz >= 2 && cfg.plan_ny >= 2 && cfg.plan_nx >= 2,
                  "--plan-bands dims must be >= 2");
        } else if (arg == "--run-bands") {
            cfg.run_bands = true;
            cfg.run_plan_path = need_val(i, "--run-bands");
            cfg.run_bands_root = need_val(i, "--run-bands");
            cfg.run_out_root = need_val(i, "--run-bands");
        } else if (arg == "--benchmark") {
            cfg.benchmark = true;
            if (i + 3 < argc && is_nonneg_int_token(argv[i + 1]) &&
                is_nonneg_int_token(argv[i + 2]) && is_nonneg_int_token(argv[i + 3])) {
                cfg.bench_nz = static_cast<size_t>(parse_i64_strict(argv[++i], "bench_nz"));
                cfg.bench_ny = static_cast<size_t>(parse_i64_strict(argv[++i], "bench_ny"));
                cfg.bench_nx = static_cast<size_t>(parse_i64_strict(argv[++i], "bench_nx"));
                check(cfg.bench_nz >= 2 && cfg.bench_ny >= 2 && cfg.bench_nx >= 2,
                      "--benchmark dims must be >= 2");
            }
        } else if (arg.rfind("--", 0) == 0) {
            throw std::runtime_error("unknown option: " + arg);
        } else {
            pos.push_back(arg);
        }
    }

    const int modes = int(cfg.self_test) + int(cfg.benchmark) + int(cfg.plan_bands) +
                      int(cfg.run_bands) + int(cfg.schwarz_bands) + int(!cfg.pack_compact_dir.empty());
    check(modes <= 1, "cannot combine --self-test, --benchmark, --plan-bands, --run-bands, --schwarz-bands, and --pack-compact");
    check(cfg.from_winding_manifest.empty() || cfg.from_compact_dir.empty(),
          "cannot combine --from-winding and --from-compact");
    check(cfg.from_compact_dir.empty() || (!cfg.prob_peaks && cfg.ct_pitch_path.empty()),
          "--from-compact cannot be combined with --prob-peaks or --ct-pitch (apply --prob-peaks during --pack-compact)");
    check(cfg.pack_compact_dir.empty() || !cfg.from_winding_manifest.empty(),
          "--pack-compact requires --from-winding M Z0 Z1");
    check(!cfg.compact_grid_set || !cfg.pack_compact_dir.empty(),
          "--compact-grid requires --pack-compact");
    check(!cfg.align_sign || !cfg.pack_compact_dir.empty(),
          "--align-sign requires --pack-compact");
    check(!(cfg.prob_peaks && !cfg.ct_pitch_path.empty()), "cannot combine --prob-peaks and --ct-pitch");
    check(cfg.downsample == 1 || !cfg.from_winding_manifest.empty() || !cfg.from_compact_dir.empty(),
          "--downsample > 1 requires --from-winding or --from-compact");
    check(!cfg.schwarz_bands || !cfg.from_winding_manifest.empty() || !cfg.from_compact_dir.empty(),
          "--schwarz-bands requires --from-winding M Z0 Z1 or --from-compact D Z0 Z1");
    check(!cfg.schwarz_bands || cfg.coarsen != "galerkin",
          "--schwarz-bands is incompatible with --coarsen galerkin (use arith or harmonic)");
    check(cfg.stitch_out_path.empty() || cfg.schwarz_bands,
          "--stitch-out requires --schwarz-bands");
    check(cfg.stitch_mask_path.empty() || (cfg.schwarz_bands && !cfg.from_compact_dir.empty()),
          "--stitch-mask requires --schwarz-bands and --from-compact");
    check(!cfg.cleanup_bands || !cfg.stitch_out_path.empty(),
          "--cleanup-bands requires --stitch-out");
    check(cfg.pin_flags() == 0u || cfg.coarsen != "galerkin",
          "--z-lo-pin/--z-hi-pin are incompatible with --coarsen galerkin (use arith or harmonic)");
    check((!cfg.self_test && !cfg.benchmark && !cfg.plan_bands && !cfg.run_bands &&
           !cfg.schwarz_bands && cfg.pack_compact_dir.empty()) ||
              (cfg.pin_flags() == 0u && cfg.downsample == 1),
          "--z-lo-pin/--z-hi-pin/--downsample are only supported for single-band solves");

    if (cfg.self_test || cfg.benchmark || cfg.plan_bands || !cfg.pack_compact_dir.empty()) {
        check(pos.empty(), "unexpected positional arguments with --self-test/--benchmark/--plan-bands/--pack-compact");
        return cfg;
    }

    if (cfg.run_bands || cfg.schwarz_bands) {
        check(pos.empty() || pos.size() == 4 || pos.size() == 5 || pos.size() == 6 ||
                  pos.size() == 7 || pos.size() == 11,
              "with --run-bands expected 0, 4, 5, 6, 7, or 11 positional solver arguments");
        if (pos.size() >= 4) {
            cfg.alpha_fib = parse_double_strict(pos[0], "alpha_fib");
            cfg.min_w = parse_double_strict(pos[1], "min_w");
            cfg.huber_wsm = parse_double_strict(pos[2], "huber_wsm");
            cfg.irls_steps = static_cast<int>(parse_i64_strict(pos[3], "irls_steps"));
            check(cfg.alpha_fib >= 0.0 && cfg.huber_wsm >= 0.0 && cfg.irls_steps >= 1,
                  "invalid negative alpha_fib/huber_wsm or irls_steps < 1");
        }
        if (pos.size() >= 5) {
            cfg.inpaint_passes = static_cast<int>(parse_i64_strict(pos[4], "inpaint_passes"));
            check(cfg.inpaint_passes >= 0, "inpaint_passes must be >= 0");
        }
        if (pos.size() >= 6) {
            cfg.max_lag = static_cast<int>(parse_i64_strict(pos[5], "max_lag"));
            check(cfg.max_lag >= 0 && cfg.max_lag <= 255, "max_lag must be in [0, 255]");
        }
        if (pos.size() >= 7) {
            cfg.huber_pairs = parse_double_strict(pos[6], "huber_pairs");
            check(cfg.huber_pairs >= 0.0, "huber_pairs must be >= 0");
        }
        if (pos.size() == 11) {
            cfg.ox = parse_double_strict(pos[7], "ox");
            cfg.oy = parse_double_strict(pos[8], "oy");
            cfg.oz = parse_double_strict(pos[9], "oz");
            cfg.sp = parse_double_strict(pos[10], "sp");
            check(cfg.sp > 0.0, "sp must be > 0");
        }
        return cfg;
    }

    check(pos.size() >= 7, cli_usage());
    check(pos.size() == 7 || pos.size() == 8 || pos.size() == 9 || pos.size() == 10 || pos.size() == 14,
          "expected 7, 8, 9, 10, or 14 positional arguments");
    cfg.dir = pos[0];
    cfg.pairs_path = pos[1];
    cfg.out_path = pos[2];
    cfg.alpha_fib = parse_double_strict(pos[3], "alpha_fib");
    cfg.min_w = parse_double_strict(pos[4], "min_w");
    cfg.huber_wsm = parse_double_strict(pos[5], "huber_wsm");
    cfg.irls_steps = static_cast<int>(parse_i64_strict(pos[6], "irls_steps"));
    check(cfg.alpha_fib >= 0.0 && cfg.huber_wsm >= 0.0 && cfg.irls_steps >= 1,
          "invalid negative alpha_fib/huber_wsm or irls_steps < 1");
    if (pos.size() >= 8) {
        cfg.inpaint_passes = static_cast<int>(parse_i64_strict(pos[7], "inpaint_passes"));
        check(cfg.inpaint_passes >= 0, "inpaint_passes must be >= 0");
    }
    if (pos.size() >= 9) {
        cfg.max_lag = static_cast<int>(parse_i64_strict(pos[8], "max_lag"));
        check(cfg.max_lag >= 0 && cfg.max_lag <= 255, "max_lag must be in [0, 255]");
    }
    if (pos.size() >= 10) {
        cfg.huber_pairs = parse_double_strict(pos[9], "huber_pairs");
        check(cfg.huber_pairs >= 0.0, "huber_pairs must be >= 0");
    }
    if (pos.size() == 14) {
        cfg.ox = parse_double_strict(pos[10], "ox");
        cfg.oy = parse_double_strict(pos[11], "oy");
        cfg.oz = parse_double_strict(pos[12], "oz");
        cfg.sp = parse_double_strict(pos[13], "sp");
        check(cfg.sp > 0.0, "sp must be > 0");
    }
    return cfg;
}

}  // namespace wsm_ridge
