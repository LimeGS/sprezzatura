#pragma once
#include "wf/json.hpp"

#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <dirent.h>
#include <fcntl.h>
#include <filesystem>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>

namespace wf::flow::safe_io {

class UniqueFd {
    int fd_ = -1;

public:
    UniqueFd() noexcept = default;
    explicit UniqueFd(int fd) noexcept : fd_(fd) {}
    ~UniqueFd() { reset(); }
    UniqueFd(const UniqueFd&) = delete;
    UniqueFd& operator=(const UniqueFd&) = delete;
    UniqueFd(UniqueFd&& other) noexcept : fd_(other.release()) {}
    UniqueFd& operator=(UniqueFd&& other) noexcept {
        if (this != &other) reset(other.release());
        return *this;
    }

    int get() const noexcept { return fd_; }
    explicit operator bool() const noexcept { return fd_ >= 0; }
    int release() noexcept {
        const int fd = fd_;
        fd_ = -1;
        return fd;
    }
    void reset(int fd = -1) noexcept {
        if (fd_ >= 0) (void)::close(fd_);
        fd_ = fd;
    }
};

namespace detail {
inline Path normalize_clean(const Path& path, const char* invalid_msg) {
    if (path.empty() || path.native().find('\0') != std::string::npos ||
        std::find(path.begin(), path.end(), "..") != path.end()) {
        throw std::invalid_argument(invalid_msg);
    }
    auto result = std::filesystem::absolute(path).lexically_normal();
    if (!result.has_filename() && result != result.root_path()) {
        result = result.parent_path();
    }
    return result;
}

inline void check_no_symlinks(const Path& path, const char* link_msg) {
    Path current;
    for (const auto& part : path) {
        current /= part;
        struct stat st{};
        if (::lstat(current.c_str(), &st) != 0) {
            if (errno == ELOOP) throw std::invalid_argument(link_msg);
            throw std::system_error(errno, std::generic_category(), current.string());
        }
        if (S_ISLNK(st.st_mode)) throw std::invalid_argument(link_msg);
    }
}

[[noreturn]] inline void throw_open_error(int err, const Path& path, const char* link_msg) {
    if (err == ELOOP) throw std::invalid_argument(link_msg);
    if (err == ENOTDIR) throw std::invalid_argument("expected local directory: " + path.string());
    throw std::system_error(err, std::generic_category(), path.string());
}

inline void validate_leaf_name(const std::string& filename) {
    if (filename.empty() || filename == "." || filename == ".." ||
        filename.find('/') != std::string::npos || filename.find('\0') != std::string::npos) {
        throw std::invalid_argument("invalid local filename");
    }
}

inline std::string read_open_fd(int fd, const Path& label, std::uint64_t max_bytes) {
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        throw std::system_error(errno, std::generic_category(), label.string());
    }
    if (!S_ISREG(st.st_mode)) throw std::invalid_argument("expected local file: " + label.string());
    if (st.st_size < 0) throw std::invalid_argument("invalid file size");
    const auto reported = static_cast<std::uint64_t>(st.st_size);
    if (max_bytes && reported > max_bytes) {
        throw std::invalid_argument("local file exceeds size limit: " + label.string());
    }
    std::string out;
    out.reserve(static_cast<std::size_t>(reported));
    std::array<char, 65536> buf{};
    for (;;) {
        const ssize_t n = ::read(fd, buf.data(), buf.size());
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::system_error(errno, std::generic_category(), label.string());
        }
        if (n == 0) break;
        const auto got = static_cast<std::size_t>(n);
        if (max_bytes && (got > max_bytes || out.size() > max_bytes - got)) {
            throw std::invalid_argument("local file exceeds size limit: " + label.string());
        }
        out.append(buf.data(), got);
    }
    return out;
}

inline std::string hash_open_fd(int fd, const Path& label) {
    using Ctx = std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)>;
    Ctx ctx(EVP_MD_CTX_new(), &EVP_MD_CTX_free);
    if (!ctx || EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1) {
        throw std::runtime_error("cannot initialize SHA-256");
    }
    std::array<unsigned char, 65536> buf{};
    for (;;) {
        const ssize_t n = ::read(fd, buf.data(), buf.size());
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::system_error(errno, std::generic_category(), label.string());
        }
        if (n == 0) break;
        if (EVP_DigestUpdate(ctx.get(), buf.data(), static_cast<std::size_t>(n)) != 1) {
            throw std::runtime_error("cannot hash file");
        }
    }
    std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
    unsigned len = 0;
    if (EVP_DigestFinal_ex(ctx.get(), digest.data(), &len) != 1) {
        throw std::runtime_error("cannot finalize SHA-256");
    }
    static constexpr char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(len * 2U);
    for (unsigned i = 0; i < len; ++i) {
        out.push_back(hex[digest[i] >> 4U]);
        out.push_back(hex[digest[i] & 0x0fU]);
    }
    return out;
}
}  // namespace detail

inline Path normalize_confined_path(const Path& root, const Path& target, const char* msg = "invalid local path") {
    const auto norm_root = detail::normalize_clean(root, msg);
    const auto norm_target = detail::normalize_clean(target, msg);
    const auto rel = norm_target.lexically_relative(norm_root);
    if (rel.empty() || *rel.begin() == "..") {
        throw std::invalid_argument("path outside confined root");
    }
    return norm_target;
}

inline UniqueFd open_dir_confined(const Path& root, const Path& target, const char* link_msg = "symlink in local path") {
    const auto norm_root = detail::normalize_clean(root, "invalid local root");
    const auto norm_target = normalize_confined_path(norm_root, target);
    detail::check_no_symlinks(norm_root, link_msg);
    UniqueFd dir(::open(norm_root.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
    if (!dir) detail::throw_open_error(errno, norm_root, link_msg);

    const auto rel = norm_target.lexically_relative(norm_root);
    Path walked = norm_root;
    for (const auto& part : rel) {
        if (part.empty() || part == ".") continue;
        if (part == ".." || part.native().find('/') != std::string::npos) {
            throw std::invalid_argument("invalid local path traversal");
        }
        walked /= part;
        UniqueFd next(::openat(dir.get(), part.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
        if (!next) detail::throw_open_error(errno, walked, link_msg);
        dir = std::move(next);
    }
    return dir;
}

inline UniqueFd open_file_at(int dir_fd, const char* leaf, const Path& label,
                             bool require_single_link = false, std::uint64_t max_bytes = 0,
                             struct stat* out_stat = nullptr) {
    detail::validate_leaf_name(leaf ? std::string(leaf) : std::string());
    UniqueFd fd(::openat(dir_fd, leaf, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC));
    if (!fd) detail::throw_open_error(errno, label, "symlink in local path");
    struct stat st{};
    if (::fstat(fd.get(), &st) != 0) {
        throw std::system_error(errno, std::generic_category(), label.string());
    }
    if (!S_ISREG(st.st_mode)) {
        throw std::invalid_argument("expected local regular file");
    }
    if (require_single_link && st.st_nlink != 1) {
        throw std::invalid_argument("expected a local file without links");
    }
    if (st.st_size < 0 || (max_bytes && static_cast<std::uint64_t>(st.st_size) > max_bytes)) {
        throw std::invalid_argument("local file exceeds size limit");
    }
    if (out_stat) *out_stat = st;
    return fd;
}

inline UniqueFd open_file_confined(const Path& root, const Path& target,
                                   bool require_single_link = false, std::uint64_t max_bytes = 0,
                                   struct stat* out_stat = nullptr) {
    const auto norm_root = detail::normalize_clean(root, "invalid local root");
    const auto norm_target = normalize_confined_path(norm_root, target);
    if (norm_target == norm_root) throw std::invalid_argument("expected local regular file");
    auto parent = open_dir_confined(norm_root, norm_target.parent_path());
    const auto leaf = norm_target.filename().string();
    return open_file_at(parent.get(), leaf.c_str(), norm_target, require_single_link, max_bytes, out_stat);
}

inline std::string read_confined_bytes(const Path& root, const Path& target,
                                       bool require_single_link = false, std::uint64_t max_bytes = 0) {
    auto fd = open_file_confined(root, target, require_single_link, max_bytes);
    return detail::read_open_fd(fd.get(), target, max_bytes);
}

inline Json read_confined_json(const Path& root, const Path& target,
                               bool require_single_link = false, std::uint64_t max_bytes = (16U << 20)) {
    return parse_json(read_confined_bytes(root, target, require_single_link, max_bytes));
}

inline Json read_json_at(int dir_fd, const char* leaf, const Path& label,
                         bool require_single_link = false, std::uint64_t max_bytes = (16U << 20)) {
    auto fd = open_file_at(dir_fd, leaf, label, require_single_link, max_bytes);
    return parse_json(detail::read_open_fd(fd.get(), label, max_bytes));
}

inline std::string hash_confined_file(const Path& root, const Path& target,
                                      bool require_single_link = false, std::uint64_t max_bytes = 0) {
    auto fd = open_file_confined(root, target, require_single_link, max_bytes);
    return detail::hash_open_fd(fd.get(), target);
}

inline void walk_confined_tree(
    const Path& root, const Path& target, bool require_single_link,
    const std::function<void(const Path&, const struct stat&, int parent_fd, const char* leaf)>& on_file) {
    const auto norm_root = detail::normalize_clean(root, "invalid local root");
    const auto norm_target = normalize_confined_path(norm_root, target);
    const char* link_msg = "link or special file in directory";

    auto walk_dir = [&](auto& self, UniqueFd dir_fd, const Path& current) -> void {
        const int raw = dir_fd.release();
        std::unique_ptr<DIR, int (*)(DIR*)> dir(::fdopendir(raw), &::closedir);
        if (!dir) {
            (void)::close(raw);
            throw std::system_error(errno, std::generic_category(), current.string());
        }
        for (;;) {
            errno = 0;
            const struct dirent* ent = ::readdir(dir.get());
            if (!ent) {
                if (errno != 0) throw std::system_error(errno, std::generic_category(), current.string());
                break;
            }
            const std::string_view name(ent->d_name);
            if (name == "." || name == "..") continue;
            struct stat st{};
            if (::fstatat(dirfd(dir.get()), ent->d_name, &st, AT_SYMLINK_NOFOLLOW) != 0) {
                throw std::system_error(errno, std::generic_category(), (current / ent->d_name).string());
            }
            const Path child = current / ent->d_name;
            if (S_ISLNK(st.st_mode)) throw std::invalid_argument(link_msg);
            if (S_ISDIR(st.st_mode)) {
                UniqueFd sub(::openat(dirfd(dir.get()), ent->d_name,
                                      O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
                if (!sub) detail::throw_open_error(errno, child, link_msg);
                self(self, std::move(sub), child);
            } else if (S_ISREG(st.st_mode)) {
                if (require_single_link && st.st_nlink != 1) {
                    throw std::invalid_argument("expected a local file without links");
                }
                if (on_file) on_file(child, st, dirfd(dir.get()), ent->d_name);
            } else {
                throw std::invalid_argument(link_msg);
            }
        }
    };

    if (norm_target == norm_root) {
        walk_dir(walk_dir, open_dir_confined(norm_root, norm_root), norm_root);
        return;
    }

    auto parent = open_dir_confined(norm_root, norm_target.parent_path());
    const auto leaf = norm_target.filename().string();
    detail::validate_leaf_name(leaf);
    UniqueFd fd(::openat(parent.get(), leaf.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC));
    if (!fd) detail::throw_open_error(errno, norm_target, "symlink in local path");
    struct stat st{};
    if (::fstat(fd.get(), &st) != 0) {
        throw std::system_error(errno, std::generic_category(), norm_target.string());
    }
    if (S_ISDIR(st.st_mode)) {
        walk_dir(walk_dir, std::move(fd), norm_target);
        return;
    }
    if (S_ISREG(st.st_mode)) {
        if (require_single_link && st.st_nlink != 1) {
            throw std::invalid_argument("expected a local file without links");
        }
        if (on_file) on_file(norm_target, st, parent.get(), leaf.c_str());
        return;
    }
    throw std::invalid_argument("expected local file or directory");
}

inline void write_new_file_confined(const Path& dir, const std::string& filename,
                                    std::string_view bytes, mode_t mode = 0600,
                                    bool sync_file = false) {
    detail::validate_leaf_name(filename);
    auto parent = open_dir_confined(dir, dir);
    UniqueFd fd(::openat(parent.get(), filename.c_str(),
                         O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, mode));
    if (!fd) detail::throw_open_error(errno, dir / filename, "symlink in output path");
    if (::fchmod(fd.get(), mode) != 0) {
        throw std::system_error(errno, std::generic_category(), (dir / filename).string());
    }
    std::size_t off = 0;
    while (off < bytes.size()) {
        const ssize_t n = ::write(fd.get(), bytes.data() + off, bytes.size() - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::system_error(errno, std::generic_category(), (dir / filename).string());
        }
        if (n == 0) throw std::runtime_error("short write on local file");
        off += static_cast<std::size_t>(n);
    }
    if (sync_file && ::fsync(fd.get()) != 0) {
        throw std::system_error(errno, std::generic_category(), (dir / filename).string());
    }
    if (::close(fd.release()) != 0) {
        throw std::system_error(errno, std::generic_category(), (dir / filename).string());
    }
}

}  // namespace wf::flow::safe_io
