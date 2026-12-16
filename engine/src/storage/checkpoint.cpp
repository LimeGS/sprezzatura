#include "../solvers/error_text.hpp"
#include "wf/checkpoint.h"
#include "wf/session.hpp"

#include <fcntl.h>
#include <openssl/rand.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace {
using Chunk = wf_checkpoint_chunk_v1;
using Bytes = std::string_view;

struct Budget : std::runtime_error {
    Budget() : runtime_error("field checkpoint exceeds storage cap or free-space reserve") {}
};

template<class F> int invoke(char* error, F fn) noexcept {
    auto failure = [error](int status, const char* message) {
        wf::detail::fail(error, message);
        return status;
    };
    try {
        fn();
        return 0;
    } catch (const std::invalid_argument& e) {
        return failure(1, e.what());
    } catch (const Budget& e) {
        return failure(2, e.what());
    } catch (const std::system_error& e) {
        return failure(-e.code().value(), e.what());
    } catch (const std::exception& e) {
        return failure(3, e.what());
    } catch (...) {
        return failure(3, "checkpoint operation failed");
    }
}

void require(bool valid, const char* message) {
    if (!valid) throw std::invalid_argument(message);
}

// Reproduce the contiguous binary64 pairwise reduction used by the existing
// codec on the locked CPU runtime. The split point is always a multiple of eight.
double partial_sum(const double* x, size_t n) {
    if (n < 8) {
        double sum = -0.0;
        for (size_t i = 0; i < n; ++i) sum += x[i];
        return sum;
    }
    if (n > 128) {
        const auto mid = (n / 2) & ~size_t(7);
        return partial_sum(x, mid) + partial_sum(x + mid, n - mid);
    }
    double a[8];
    std::copy_n(x, 8, a);
    size_t i = 8;
    for (; i + 8 <= n; i += 8) {
        for (size_t k = 0; k < 8; ++k) a[k] += x[i + k];
    }
    double sum = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
    for (; i < n; ++i) sum += x[i];
    return sum;
}

float narrow(double x) {
    constexpr float limit = std::numeric_limits<float>::max();
    if (x > limit) return x < 0x1.ffffffp127 ? limit : INFINITY;
    if (x < -limit) return x > -0x1.ffffffp127 ? -limit : -INFINITY;
    return static_cast<float>(x);
}

struct Encoding {
    double offset;
    double error;
    bool lossless;
};

Encoding encode(const double* x, const uint8_t* exact, size_t n, float* delta, double* decoded) {
    require(x && n && n <= SIZE_MAX / sizeof(double), "invalid checkpoint inputs");
    size_t first = n;
    for (size_t i = 0; i < n; ++i) {
        require(std::isfinite(x[i]), "nonfinite owned core values");
        if (exact && exact[i] && first == n) first = i;
    }
    const double mean = partial_sum(x, n) / static_cast<double>(n);
    const double anchor = first == n ? 0.0 : x[first];
    const double offsets[] = {mean, anchor + double(narrow(mean - anchor)), anchor};
    for (int step = 0; step < (first == n ? 1 : 3); ++step) {
        const double offset = offsets[step];
        if (!std::isfinite(offset)) continue;
        double maximum = 0.0;
        size_t i = 0;
        for (; i < n; ++i) {
            const float value = narrow(x[i] - offset);
            const double restored = double(value) + offset;
            const double error = std::abs(restored - x[i]);
            if (!std::isfinite(error) || (exact && exact[i] && error != 0.0)) break;
            maximum = std::max(maximum, error);
            if (delta) delta[i] = value;
            if (decoded) decoded[i] = restored;
        }
        if (i == n) return {offset, maximum, false};
    }
    require(first != n, "nonfinite checkpoint encoding/decoding");
    if (decoded) std::copy_n(x, n, decoded);
    return {0.0, 0.0, true};
}

size_t mask_size(size_t n) { return n / 8 + (n % 8 != 0); }

void geometry(const size_t* shape, size_t n) {
    require(shape && n && n <= SIZE_MAX / sizeof(double), "invalid checkpoint shape");
    size_t product = 1;
    for (int d = 0; d < 3; ++d) {
        require(shape[d] && shape[d] <= n / product, "invalid checkpoint shape");
        product *= shape[d];
    }
    require(product == n, "checkpoint size differs");
}

void layout(const Chunk* c) {
    require(c && c->delta && (c->width == 4 || c->width == 8), "invalid checkpoint arrays");
    geometry(c->shape, c->count);
    require(!c->mask_bytes || (c->observed && c->mask_bytes == mask_size(c->count)),
            "invalid checkpoint observation mask");
    require(c->width != 8 || c->offset == 0, "lossless checkpoint values require a zero offset");
    require(std::isfinite(c->offset), "nonfinite decoded checkpoint");
}

double sample(const Chunk& c, size_t i) {
    if (c.width == 8) return static_cast<const double*>(c.delta)[i];
    return static_cast<const float*>(c.delta)[i] + c.offset;
}

void copy_box(const Chunk& c, const size_t* origin, const size_t* low,
              const size_t* shape, void* out, bool observed) {
    size_t start[3], dest[3], length[3];
    for (int d = 0; d < 3; ++d) {
        start[d] = std::max(origin[d], low[d]) - origin[d];
        dest[d] = std::max(origin[d], low[d]) - low[d];
        if (start[d] >= c.shape[d] || dest[d] >= shape[d]) return;
        length[d] = std::min(c.shape[d] - start[d], shape[d] - dest[d]);
    }
    for (size_t z = 0; z < length[0]; ++z) {
        for (size_t y = 0; y < length[1]; ++y) {
            auto i = ((z + start[0]) * c.shape[1] + y + start[1]) * c.shape[2] + start[2];
            auto j = ((z + dest[0]) * shape[1] + y + dest[1]) * shape[2] + dest[2];
            for (size_t x = 0; x < length[2]; ++x, ++i, ++j) {
                if (observed) {
                    static_cast<uint8_t*>(out)[j] = c.mask_bytes && (c.observed[i / 8] & (128u >> (i % 8)));
                } else {
                    static_cast<double*>(out)[j] = sample(c, i);
                }
            }
        }
    }
}
}  // namespace

void wf::preview_core(const double* values, const uint8_t* exact, size_t count, double* output) {
    require(output && output != values, "invalid checkpoint preview buffer");
    encode(values, exact, count, nullptr, output);
}

int wf_checkpoint_encode_v1(const double* values, const uint8_t* exact, size_t count,
                            float* delta, double* offset, double* error_max, int* lossless,
                            char error[256]) {
    return invoke(error, [&] {
        require(delta && offset && error_max && lossless, "missing checkpoint output");
        const auto result = encode(values, exact, count, delta, nullptr);
        *offset = result.offset;
        *error_max = result.error;
        *lossless = result.lossless;
    });
}

int wf_checkpoint_preview_v1(const double* values, const uint8_t* exact, size_t count,
                             double* output, char error[256]) {
    return invoke(error, [&] { wf::preview_core(values, exact, count, output); });
}

int wf_checkpoint_pack_v1(const uint8_t* support, size_t count, uint8_t* packed,
                          size_t capacity, char error[256]) {
    return invoke(error, [&] {
        require(support && packed && capacity == mask_size(count), "invalid checkpoint mask buffers");
        std::fill_n(packed, capacity, 0);
        for (size_t i = 0; i < count; ++i) {
            if (support[i]) packed[i / 8] = static_cast<uint8_t>(packed[i / 8] | (128u >> (i % 8)));
        }
    });
}

int wf_checkpoint_validate_v1(const Chunk* c, char error[256]) {
    return invoke(error, [&] {
        layout(c);
        for (size_t i = 0; i < c->count; ++i) {
            require(std::isfinite(sample(*c, i)), "nonfinite decoded checkpoint");
        }
        if (c->mask_bytes && c->count % 8) {
            require(!(c->observed[c->mask_bytes - 1] & ((1u << (8 - c->count % 8)) - 1)),
                    "nonzero observation padding bits");
        }
    });
}

int wf_checkpoint_box_v1(const Chunk* c, const size_t origin[3], const size_t low[3],
                         const size_t shape[3], void* result, size_t count, int observed,
                         char error[256]) {
    return invoke(error, [&] {
        layout(c);
        geometry(shape, count);
        require(origin && low && result && (observed == 0 || observed == 1), "invalid checkpoint box");
        copy_box(*c, origin, low, shape, result, observed);
    });
}

int wf_checkpoint_gather_v1(const Chunk* c, const int64_t* local, const int64_t* order,
                            size_t entries, double* result, size_t count, char error[256]) {
    return invoke(error, [&] {
        layout(c);
        require(local && order && result && count <= SIZE_MAX / sizeof(double), "invalid checkpoint node arrays");
        for (size_t i = 0; i < entries; ++i) {
            require(local[i] >= 0 && size_t(local[i]) < c->count && order[i] >= 0 && size_t(order[i]) < count,
                    "checkpoint gather index outside field");
            result[order[i]] = sample(*c, size_t(local[i]));
        }
    });
}

namespace {
namespace fs = std::filesystem;

int checked(int result, const char* operation) {
    if (result < 0) throw std::system_error(errno, std::generic_category(), operation);
    return result;
}

struct File {
    int fd;
    explicit File(int descriptor) : fd(checked(descriptor, "open checkpoint member")) {}
    ~File() { close(fd); }
    File(const File&) = delete;
    File& operator=(const File&) = delete;

    struct stat info() const {
        struct stat value{};
        checked(fstat(fd, &value), "stat checkpoint member");
        return value;
    }

    bool owns(int parent, const char* name) const {
        struct stat linked{};
        checked(fstatat(parent, name, &linked, AT_SYMLINK_NOFOLLOW), "stat checkpoint path");
        const auto owned = info();
        return linked.st_dev == owned.st_dev && linked.st_ino == owned.st_ino;
    }
};

bool hex(Bytes s) { return !s.empty() && s.find_first_not_of("0123456789abcdef") == Bytes::npos; }

bool generation(Bytes name) {
    if (!name.ends_with(".npz")) return false;
    name.remove_suffix(4);
    for (int i = 0; i < 3; ++i) {
        const size_t n = name.find_first_not_of("0123456789");
        if (!n || n == Bytes::npos || (n > 1 && name.front() == '0')) return false;
        name.remove_prefix(n);
        const Bytes sep = i == 2 ? ".g" : "-";
        if (!name.starts_with(sep)) return false;
        name.remove_prefix(sep.size());
    }
    return hex(name);
}

bool correction(Bytes name) {
    constexpr Bytes prefix = "COARSE_CORRECTION.";
    return name == "COARSE_CORRECTION.npy" ||
           (name.size() == prefix.size() + 68 && name.starts_with(prefix) &&
            name.ends_with(".npy") && hex(name.substr(prefix.size(), 64)));
}

constexpr auto manifest_file = "CHECKPOINT.json";

std::string temporary() {
    std::array<unsigned char, 16> bytes{};
    if (RAND_bytes(bytes.data(), bytes.size()) != 1) throw std::runtime_error("random name generation failed");
    std::string s = ".checkpoint.";
    for (auto b : bytes) {
        constexpr char digits[] = "0123456789abcdef";
        s += digits[b >> 4];
        s += digits[b & 15];
    }
    return s + ".pending";
}

struct Buffer {
    std::unique_ptr<char[]> data;
    size_t size;
    operator Bytes() const { return {data.get(), size}; }
};

Buffer load(int dir, const char* name, const size_t* expected) {
    File input(openat(dir, name, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
    const auto st = input.info();
    require(S_ISREG(st.st_mode) && st.st_size >= 0 && uintmax_t(st.st_size) <= SIZE_MAX,
            "checkpoint member must be a regular file");
    const auto size = static_cast<size_t>(st.st_size);
    require(!expected || size == *expected, "checkpoint chunk size differs");
    auto bytes = std::make_unique_for_overwrite<char[]>(size);
    size_t pos = 0;
    char last = 0;
    while (true) {
        const ssize_t n = read(input.fd, pos == size ? &last : bytes.get() + pos,
                               pos == size ? 1 : std::min(size - pos, size_t(1 << 20)));
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) checked(-1, "read checkpoint file");
        require((pos == size) == (n == 0), "checkpoint chunk size changed");
        if (!n) break;
        pos += size_t(n);
    }
    return {std::move(bytes), size};
}

Buffer verified(int dir, const char* name, const char* digest, const size_t* expected) {
    require(name && digest && std::strlen(digest) == 64 && hex(digest), "invalid checkpoint digest");
    require(generation(name) || correction(name) || Bytes(name) == "COARSE_OPERATOR.npz",
            "invalid checkpoint member name");
    auto bytes = load(dir, name, expected);
    require(wf::sha256(bytes) == digest, "checkpoint chunk hash differs");
    return bytes;
}

void write_all(int fd, Bytes data) {
    while (!data.empty()) {
        const ssize_t n = write(fd, data.data(), std::min(data.size(), size_t(1 << 20)));
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) checked(-1, "write checkpoint member");
        if (!n) throw std::runtime_error("short checkpoint write");
        data.remove_prefix(static_cast<size_t>(n));
    }
}

void publish_file(int dir, const char* name, Bytes bytes, bool immutable) {
    struct stat st{};
    if (fstatat(dir, name, &st, AT_SYMLINK_NOFOLLOW) == 0) {
        require(S_ISREG(st.st_mode), "checkpoint target must be a regular file");
        if (immutable) throw std::system_error(EEXIST, std::generic_category(), "immutable generation exists");
    } else if (errno != ENOENT) {
        checked(-1, "stat checkpoint target");
    }
    const std::string pending = temporary();
    File stage(openat(dir, pending.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600));
    write_all(stage.fd, bytes);
    checked(fsync(stage.fd), "sync checkpoint member");
    if (immutable) {
        // linkat never overwrites an unexpected generation, even in a race.
        checked(linkat(dir, pending.c_str(), dir, name, 0), "publish immutable generation");
        checked(unlinkat(dir, pending.c_str(), 0), "unlink checkpoint stage");
    } else {
        checked(renameat(dir, pending.c_str(), dir, name), "replace checkpoint member");
    }
    checked(fsync(dir), "sync checkpoint directory");
}

int open_root(const fs::path& root, bool resume) {
    if (!resume) {
        if (mkdir(root.c_str(), 0700) != 0) {
            if (errno != EEXIST) checked(-1, "create checkpoint root");
            // A supervisor may have created the directory and nothing but its lock.
            const auto existed = [] {
                throw std::system_error(EEXIST, std::generic_category(), "checkpoint root exists");
            };
            if (!fs::is_directory(fs::symlink_status(root))) existed();
            auto it = fs::directory_iterator(root);
            if (it == fs::directory_iterator{} || it->path().filename() != ".supervisor.lock" ||
                !fs::is_regular_file(it->symlink_status()) || it->file_size() != 0) existed();
            if (++it != fs::directory_iterator{}) existed();
        }
        const auto parent = root.has_parent_path() ? root.parent_path() : fs::path(".");
        File base(open(parent.c_str(), O_DIRECTORY | O_RDONLY | O_CLOEXEC));
        checked(fsync(base.fd), "sync checkpoint parent");
    }
    return open(root.c_str(), O_DIRECTORY | O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
}

void admit(const fs::path& root, int dir, uint64_t additional, const uint64_t* cap, uint64_t reserve) {
    if (cap) {
        if (additional > *cap) throw Budget();
        auto remaining = *cap - additional;
        for (const auto& entry : fs::recursive_directory_iterator(root)) {
            struct stat st{};
            checked(lstat(entry.path().c_str(), &st), "inspect checkpoint storage");
            if (S_ISDIR(st.st_mode)) continue;
            if (st.st_size < 0 || uint64_t(st.st_size) > remaining) throw Budget();
            remaining -= uint64_t(st.st_size);
        }
    }
    struct statvfs stats{};
    checked(fstatvfs(dir, &stats), "inspect free space");
    if (reserve > UINT64_MAX - additional || !stats.f_frsize) throw Budget();
    const uint64_t needed = additional + reserve;
    const uint64_t units = needed / stats.f_frsize + (needed % stats.f_frsize != 0);
    if (units > stats.f_bavail) throw Budget();
}
}  // namespace

struct wf_checkpoint_writer_v1 {
    const pid_t owner = getpid();
    fs::path root;
    File directory;
    File lease;
    std::mutex publication;
    std::string current;
    bool existing;

    wf_checkpoint_writer_v1(const char* path, bool resume)
        : root(path), directory(open_root(root, resume)),
          lease(openat(directory.fd, ".writer.lock",
                       O_CREAT | O_RDWR | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, 0600)),
          existing(resume) {
        require(S_ISREG(lease.info().st_mode), "writer lease must be a regular file");
        if (flock(lease.fd, LOCK_EX | LOCK_NB) != 0) {
            if (errno == EWOULDBLOCK) throw std::runtime_error("field store already has a writer");
            checked(-1, "lock checkpoint writer");
        }
    }

    void check_process() const {
        if (owner != getpid()) throw std::runtime_error("inherited checkpoint writer");
    }

    void check() const {
        check_process();
        if (!directory.owns(AT_FDCWD, root.c_str()) || !lease.owns(directory.fd, ".writer.lock")) {
            throw std::runtime_error("field store ownership changed");
        }
    }

    Buffer manifest() {
        require(existing, "no published checkpoint");
        auto raw = load(directory.fd, manifest_file, nullptr);
        const auto hash = wf::sha256(raw);
        if (current.empty()) current = hash;
        require(current == hash, "checkpoint changed during writer lease");
        return raw;
    }

    void publish(Bytes raw, const char* name, Bytes chunk) {
        check_process();
        std::lock_guard lock(publication);
        check();
        const auto hash = wf::sha256(raw);
        if (existing) {
            require(!current.empty(), "read checkpoint before resuming");
            manifest();
        }
        if (name) {
            require(generation(name) && !chunk.empty(), "invalid immutable generation");
            publish_file(directory.fd, name, chunk, true);
        }
        // The previous checkpoint stays authoritative until every new
        // generation is durable. An interrupted stage is never a manifest.
        check();
        publish_file(directory.fd, manifest_file, raw, !existing);
        current = hash;
        existing = true;
    }
};

using Writer = wf_checkpoint_writer_v1;

int wf_checkpoint_open_v1(const char* root, int resume, Writer** writer, char error[256]) {
    return invoke(error, [&] {
        require(root && *root && writer && (resume == 0 || resume == 1), "invalid checkpoint configuration");
        auto opened = std::make_unique<Writer>(root, resume);
        opened->check();
        *writer = opened.release();
    });
}

void wf_checkpoint_close_v1(Writer* w) { delete w; }

int wf_checkpoint_check_v1(Writer* w, char error[256]) {
    return invoke(error, [&] {
        require(w, "no checkpoint writer");
        w->check();
    });
}

int wf_checkpoint_admit_v1(Writer* w, uint64_t additional, const uint64_t* cap,
                           uint64_t reserve, char error[256]) {
    return invoke(error, [&] {
        require(w, "no checkpoint writer");
        w->check_process();
        std::lock_guard lock(w->publication);
        w->check();
        admit(w->root, w->directory.fd, additional, cap, reserve);
    });
}

int wf_checkpoint_read_v1(Writer* w, const char* name, const char* digest,
                          const size_t* expected, void** data, size_t* size, char error[256]) {
    return invoke(error, [&] {
        require(w && name && data && size, "invalid checkpoint read arguments");
        w->check();
        Buffer raw{};
        if (Bytes(name) == manifest_file) {
            std::lock_guard lock(w->publication);
            require(!digest && !expected, "invalid manifest read");
            raw = w->manifest();
        } else {
            raw = verified(w->directory.fd, name, digest, expected);
        }
        *size = raw.size;
        *data = raw.data.release();
    });
}

void wf_checkpoint_free_v1(void* data) { delete[] static_cast<char*>(data); }

int wf_checkpoint_write_v1(Writer* w, const char* name, const void* data, size_t size, char error[256]) {
    return invoke(error, [&] {
        require(w && name && data && size, "invalid checkpoint write arguments");
        const bool immutable = generation(name);
        require(immutable || Bytes(name) == "COARSE_OPERATOR.npz" || Bytes(name) == "STATUS.json",
                "invalid checkpoint write target");
        w->check_process();
        std::lock_guard lock(w->publication);
        w->check();
        publish_file(w->directory.fd, name, {static_cast<const char*>(data), size}, immutable);
    });
}

int wf_checkpoint_correction_v1(Writer* w, const void* data, size_t size, char digest[65], char error[256]) {
    return invoke(error, [&] {
        require(w && data && size && digest, "invalid correction write arguments");
        const Bytes raw(static_cast<const char*>(data), size);
        const auto hash = wf::sha256(raw);
        const auto name = "COARSE_CORRECTION." + hash + ".npy";
        w->check_process();
        std::lock_guard lock(w->publication);
        w->check();
        struct stat st{};
        if (fstatat(w->directory.fd, name.c_str(), &st, AT_SYMLINK_NOFOLLOW) == 0) {
            verified(w->directory.fd, name.c_str(), hash.c_str(), &size);
        } else {
            if (errno != ENOENT) checked(-1, "inspect coarse correction");
            publish_file(w->directory.fd, name.c_str(), raw, true);
        }
        std::memcpy(digest, hash.c_str(), 65);
    });
}

int wf_checkpoint_publish_v1(Writer* w, const void* manifest, size_t length, const char* name,
                             const void* data, size_t size, char error[256]) {
    return invoke(error, [&] {
        require(w && manifest && length && (name ? data && size : !data && !size),
                "invalid checkpoint publication arguments");
        w->publish({static_cast<const char*>(manifest), length}, name,
                   data ? Bytes(static_cast<const char*>(data), size) : Bytes{});
    });
}

int wf_checkpoint_retire_v1(Writer* w, const char* name, const char* digest, size_t size, char error[256]) {
    return invoke(error, [&] {
        require(w && name && generation(name), "invalid retired generation");
        w->check_process();
        std::lock_guard lock(w->publication);
        w->check();
        verified(w->directory.fd, name, digest, &size);
        checked(unlinkat(w->directory.fd, name, 0), "retire checkpoint generation");
        checked(fsync(w->directory.fd), "sync checkpoint directory");
    });
}
