#include "wf/session.hpp"

#include "../decimal.hpp"

#include <fcntl.h>
#include <openssl/evp.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstdint>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <locale>
#include <mutex>
#include <stdexcept>
#include <system_error>

namespace wf {
namespace {
int check(int result, const char* operation) {
    if (result < 0) throw std::system_error(errno, std::generic_category(), operation);
    return result;
}

struct File {
    int fd;
    explicit File(int descriptor) : fd(check(descriptor, "open")) {}
    ~File() { if (fd >= 0) close(fd); }
    File(const File&) = delete;
    File& operator=(const File&) = delete;
};

// Both problem input and checkpoint replay are regular files opened once.
// Read at most their original extent and reject truncation or growth.
class InputBuffer final : public std::streambuf {
    File file_;
    std::array<char, 16384> buffer_;
    std::size_t size_, position_ = 0;

    int_type underflow() override {
        auto count = std::min(buffer_.size(), size_ - position_);
        // At the original EOF, one additional byte would indicate growth.
        ssize_t n = 0;
        do {
            n = pread(file_.fd, buffer_.data(), count ? count : 1, static_cast<off_t>(position_));
        } while (n < 0 && errno == EINTR);
        if (n < 0) throw std::system_error(errno, std::generic_category(), "read");
        if (!count && !n) return traits_type::eof();
        if (!count || !n) throw std::runtime_error("file size changed");
        position_ += static_cast<std::size_t>(n);
        setg(buffer_.data(), buffer_.data(), buffer_.data() + n);
        return traits_type::to_int_type(*gptr());
    }

public:
    InputBuffer(int dir, const char* name, std::size_t limit)
        : file_(openat(dir, name, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)) {
        struct stat st{};
        check(fstat(file_.fd, &st), "stat");
        if (!S_ISREG(st.st_mode) || st.st_size < 0 || static_cast<std::uintmax_t>(st.st_size) > limit)
            throw std::runtime_error("expected bounded regular file");
        size_ = static_cast<std::size_t>(st.st_size);
    }

    std::string read_all() {
        std::string result(size_, '\0');
        if (sgetn(result.data(), static_cast<std::streamsize>(size_)) != static_cast<std::streamsize>(size_)
            || sgetc() != traits_type::eof()) throw std::runtime_error("short read");
        return result;
    }

    std::string checksum();
};

// WFSEED1 transfers only the field. Its header binds the exact canonical
// problem and the fixed-size payload is little-endian IEEE binary64 in C order.
template<class V> V read_seed(const Problem& p, const char* path) {
    const auto expected = "WFSEED1 " + p.digest() + "\n";
    InputBuffer input(AT_FDCWD, path, expected.size() + p.nodes() * sizeof(double));
    std::string header(expected.size(), '\0');
    if (input.sgetn(header.data(), static_cast<std::streamsize>(header.size())) != static_cast<std::streamsize>(header.size())
        || header != expected) throw std::invalid_argument("seed problem mismatch");
    V x(p.nodes());
    for (std::size_t i = 0; i < p.nodes(); ++i) {
        std::array<unsigned char, 8> bytes{};
        if (input.sgetn(reinterpret_cast<char*>(bytes.data()), 8) != 8)
            throw std::invalid_argument("short seed field");
        std::uint64_t bits = 0;
        for (std::size_t j = 0; j < 8; ++j) bits |= std::uint64_t(bytes[j]) << (j * 8);
        x[i] = std::bit_cast<double>(bits);
    }
    if (input.sgetc() != std::char_traits<char>::eof())
        throw std::invalid_argument("unexpected seed data");
    return x;
}

void write_all(int fd, std::string_view bytes) {
    while (!bytes.empty()) {
        const auto n = write(fd, bytes.data(), bytes.size());
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw std::runtime_error("checkpoint write failed");
        bytes.remove_prefix(static_cast<std::size_t>(n));
    }
}

File start_stage(int dir) {
    // Under exclusive directory lock, any staging file is from an interrupted writer.
    if (unlinkat(dir, ".stage", 0) < 0 && errno != ENOENT) check(-1, "remove stale stage");
    return File(openat(dir, ".stage", O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600));
}

void commit(int dir, const File& file, const char* target) {
    check(fsync(file.fd), "sync file");
    check(renameat(dir, ".stage", dir, target), "publish");
    check(fsync(dir), "sync directory");
}

template<class S> void encode(std::ostream& out, const Problem& p, const S& s) {
    out.imbue(std::locale::classic());
    out << std::setprecision(17);
    if (p.coarse_factor()) out << "WFSCHWARZ2 " << p.block_size() << ' ' << p.coarse_factor() << ' ';
    else if (p.block_size()) out << "WFSCHWARZ1 " << p.block_size() << ' ';
    else out << (p.amg_levels() ? "WFAMG1 " : "WFPCG1 ");
    out << p.digest() << ' ' << s.iterations << '\n';
    for (const auto* v : {&s.field, &s.residual, &s.direction}) {
        for (std::size_t i = 0; i < v->size(); ++i) out << (*v)[i] << ' ';
        out << '\n';
    }
    if (!out) throw std::runtime_error("checkpoint encoding failed");
}
}  // namespace

std::string read_problem(const char* path) {
    return InputBuffer(AT_FDCWD, path, problem_byte_limit).read_all();
}

Problem Problem::load_file(const char* path, bool spill) {
    InputBuffer in(AT_FDCWD, path, spill ? spill_byte_limit : problem_byte_limit);
    return parse_input(in, spill, spill);
}

Problem Problem::load_paged_file(const char* path, bool spill_limits) {
    InputBuffer in(AT_FDCWD, path, spill_limits ? spill_byte_limit : problem_byte_limit);
    return parse_input(in, spill_limits, true);
}

State Problem::seed(const char* path) const {
    auto s = from_field(read_seed<Vector>(*this, path));
    verify(s);
    return s;
}

PagedState Problem::seed_paged(const char* path) const {
    auto s = from_field(read_seed<PagedVector>(*this, path));
    verify(s);
    return s;
}

namespace {
using Digest = std::array<unsigned char, 32>;
std::string hex_string(const Digest& digest) {
    std::string hex;
    for (auto byte : digest) {
        constexpr auto alphabet = "0123456789abcdef";
        hex += alphabet[byte >> 4];
        hex += alphabet[byte & 15];
    }
    return hex;
}

// Bound canonicalization memory even when the input expands at 17 digits.
class HashBuffer final : public std::streambuf {
    int fd_;
    std::array<char, 16384> bytes_;
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx_{EVP_MD_CTX_new(), &EVP_MD_CTX_free};
    int_type overflow(int_type ch) override {
        const auto buffered = static_cast<std::size_t>(pptr() - pbase());
        if (EVP_DigestUpdate(ctx_.get(), pbase(), buffered) != 1)
            return traits_type::eof();
        if (fd_ >= 0) write_all(fd_, std::string_view(pbase(), buffered));
        setp(bytes_.data(), bytes_.data() + bytes_.size());
        if (!traits_type::eq_int_type(ch, traits_type::eof())) sputc(traits_type::to_char_type(ch));
        return traits_type::not_eof(ch);
    }
public:
    explicit HashBuffer(int fd = -1) : fd_(fd) {
        if (!ctx_ || EVP_DigestInit_ex(ctx_.get(), EVP_sha256(), nullptr) != 1)
            throw std::runtime_error("SHA256 unavailable");
        setp(bytes_.data(), bytes_.data() + bytes_.size());
    }
    std::string finish() {
        Digest hash{};
        unsigned length = 0;
        if (overflow(traits_type::eof()) == traits_type::eof()
            || EVP_DigestFinal_ex(ctx_.get(), hash.data(), &length) != 1 || length != hash.size())
            throw std::runtime_error("SHA256 failed");
        return hex_string(hash);
    }
};

std::string InputBuffer::checksum() {
    HashBuffer hash;
    std::ostream out(&hash);
    while (sgetc() != traits_type::eof()) {
        const auto n = egptr() - gptr();
        out.write(gptr(), n);
        if (!out) throw std::runtime_error("checkpoint digest failed");
        gbump(static_cast<int>(n));
    }
    setg(nullptr, nullptr, nullptr);
    position_ = 0;
    return hash.finish();
}

template<class S> std::string checkpoint_digest(const Problem& p, const S& s, int fd = -1) {
    HashBuffer buffer(fd);
    std::ostream out(&buffer);
    encode(out, p, s);
    return buffer.finish();
}

// A checkpoint contains three vectors of 17-digit finite binary64 values.
// At most 24 characters per number plus a separator, then a small header.
std::size_t checkpoint_limit(const Problem& p) {
    return 256 + 25 * 3 * p.nodes();
}
}  // namespace

std::string Problem::canonical_digest() const {
    HashBuffer buffer;
    std::ostream stream(&buffer);
    write_canonical(stream);
    return buffer.finish();
}

std::string sha256(std::string_view bytes) {
    Digest digest{};
    std::size_t length = 0;
    if (EVP_Q_digest(nullptr, "SHA256", nullptr, bytes.data(), bytes.size(), digest.data(), &length) != 1
        || length != digest.size()) throw std::runtime_error("SHA256 unavailable");
    return hex_string(digest);
}

// A new workspace must not become visible until its first CURRENT is
// durable. Keep the directory lock across the rename, including when two
// writers race to start the same run. Never replace an empty foreign folder.
struct Session::Lease {
    const pid_t owner = getpid();
    int directory = -1;
    const bool read_only;
    bool fresh;
    std::filesystem::path target;
    std::string staging;
    std::mutex access;
    std::string current, problem;
    std::size_t cursor = 0, width = 0, factor = 0, levels = 0;

    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    Lease(const char* path, bool create, bool reader)
        : read_only(reader), fresh(create), target(std::filesystem::absolute(path)) {
        if (!target.has_filename()) target = target.parent_path();
        if (!create) return;
        if (reader || std::filesystem::exists(std::filesystem::symlink_status(target)))
            throw std::runtime_error("create new session: path already exists or read-only");
#if defined(__APPLE__) || defined(__linux__)
        staging = (target.parent_path() / ".wf-init-XXXXXX").string();
        if (!mkdtemp(staging.data()))
            throw std::system_error(errno, std::generic_category(), "stage new session");
#else
        check(mkdir(target.c_str(), 0700), "create new session");
        File base(open(target.parent_path().c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
        check(fsync(base.fd), "sync session parent");
#endif
    }

    const char* path() const { return staging.empty() ? target.c_str() : staging.c_str(); }

    bool owns_directory() const {
        struct stat held{}, named{};
        return !fstat(directory, &held) && !lstat(path(), &named)
            && held.st_dev == named.st_dev && held.st_ino == named.st_ino;
    }

    ~Lease() {
        if (owner == getpid() && !staging.empty() && owns_directory()) {
            std::error_code ignored;
            std::filesystem::remove_all(staging, ignored);
        }
        if (directory >= 0) close(directory);
    }

    // A fork inherits the same flock. Reject it before taking a mutex that
    // another thread in the parent could have held at the time of the fork.
    void check_process() const {
        if (owner != getpid()) throw std::runtime_error("inherited session handle");
    }

    void check_owner() const {
        if (!owns_directory()) throw std::runtime_error("session ownership changed");
    }

    void check_base(const Problem& p) const {
        check_owner();
        if (fresh) {
            struct stat st{};
            if (!fstatat(directory, "CURRENT", &st, AT_SYMLINK_NOFOLLOW) || errno != ENOENT)
                throw std::runtime_error("unexpected checkpoint pointer");
        } else if (current.empty() || current != InputBuffer(directory, "CURRENT", 64).read_all()
                   || problem != p.digest() || width != p.block_size()
                   || factor != p.coarse_factor() || levels != p.amg_levels()) {
            throw std::runtime_error("load the same session, problem and solver before publishing");
        }
    }

    void remember(const Problem& p, const std::string& hash, std::size_t iterations) {
        problem = p.digest();
        width = p.block_size();
        factor = p.coarse_factor();
        levels = p.amg_levels();
        cursor = iterations;
        current = hash;
        fresh = false;
    }

    void install() {
        if (staging.empty()) return;
        const auto parent = target.parent_path();
        File base(open(parent.empty() ? "." : parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
#if defined(__APPLE__)
        check(renamex_np(staging.c_str(), target.c_str(), RENAME_EXCL), "install session");
#elif defined(__linux__)
        check(renameat2(AT_FDCWD, staging.c_str(), AT_FDCWD, target.c_str(), RENAME_NOREPLACE),
              "install session");
#endif
        staging.clear();
        check(fsync(base.fd), "sync session parent");
    }
};

Session::Session(const char* path, bool create, bool read_only)
    : lease_(std::make_unique<Lease>(path, create, read_only)) {
    lease_->directory = check(open(lease_->path(), O_DIRECTORY | O_RDONLY | O_NOFOLLOW | O_CLOEXEC),
                              "open session");
    check(flock(lease_->directory, LOCK_NB | (read_only ? LOCK_SH : LOCK_EX)), "session lock");
}

Session::~Session() = default;

State Session::load(const Problem& p, std::string* generation) const {
    return load_state<State>(p, generation);
}

PagedState Session::load_paged(const Problem& p, std::string* generation) const {
    return load_state<PagedState>(p, generation);
}

template<class S> S Session::load_state(const Problem& p, std::string* generation) const {
    lease_->check_process();
    std::lock_guard lock(lease_->access);
    lease_->check_owner();
    if (lease_->fresh) throw std::runtime_error("no published checkpoint");
    const auto hash = lease_->current.empty()
        ? InputBuffer(lease_->directory, "CURRENT", 64).read_all() : lease_->current;
    auto state = decode<S>(p, hash);
    lease_->check_owner();
    if (hash != InputBuffer(lease_->directory, "CURRENT", 64).read_all())
        throw std::runtime_error("checkpoint changed during session");
    lease_->remember(p, hash, state.iterations);
    if (generation) *generation = hash;
    return state;
}

State Session::restart(const Problem& p, const std::string& hash, std::size_t& previous) const {
    return restart_state<State>(p, hash, previous);
}

PagedState Session::restart_paged(const Problem& p, const std::string& hash, std::size_t& previous) const {
    return restart_state<PagedState>(p, hash, previous);
}

template<class S> S Session::restart_state(const Problem& p, const std::string& hash,
                                           std::size_t& previous) const {
    lease_->check_process();
    std::lock_guard lock(lease_->access);
    lease_->check_owner();
    if (!lease_->read_only) throw std::logic_error("restart requires a read-only source");
    std::size_t cursor = 0;
    auto field = [&] {
        auto old = decode<S>(p, hash);
        cursor = old.iterations;
        return std::move(old.field);
    }();
    // Drop both old recurrence vectors before allocating their replacements.
    auto state = p.from_field(std::move(field));
    p.verify(state);
    lease_->check_owner();
    previous = cursor;
    return state;
}

template<class S> S Session::decode(const Problem& p, const std::string& hash) const {
    if (hash.size() != 64 || hash.find_first_not_of("0123456789abcdef") != std::string::npos)
        throw std::runtime_error("invalid checkpoint pointer");
    InputBuffer input(lease_->directory, hash.c_str(), checkpoint_limit(p));
    if (input.checksum() != hash) throw std::runtime_error("checkpoint checksum mismatch");
    // The longest canonical token is the 64-byte problem digest. Bound
    // integer extraction as well as decimals, even across input refills.
    constexpr auto eof = std::char_traits<char>::eof();
    std::array<char, 64> buffer;
    auto token = [&](char separator) {
        std::size_t size = 0;
        for (auto ch = input.sbumpc(); ch != separator; ch = input.sbumpc()) {
            if (ch == eof || size == buffer.size())
                throw std::runtime_error("invalid checkpoint data");
            buffer[size++] = static_cast<char>(ch);
        }
        return std::string_view(buffer.data(), size);
    };
    auto count = [&](char separator) {
        const auto word = token(separator);
        std::size_t value = 0;
        const auto end = word.data() + word.size();
        const auto [ptr, ec] = std::from_chars(word.data(), end, value);
        if (ec != std::errc{} || ptr != end) throw std::runtime_error("invalid checkpoint count");
        return value;
    };
    const auto tag = token(' ');
    if (p.block_size()) {
        if (tag != (p.coarse_factor() ? "WFSCHWARZ2" : "WFSCHWARZ1")
            || count(' ') != p.block_size()
            || (p.coarse_factor() && count(' ') != p.coarse_factor()))
            throw std::runtime_error("incompatible Schwarz partition");
    } else if (tag != (p.amg_levels() ? "WFAMG1" : "WFPCG1")) {
        throw std::runtime_error("incompatible solver");
    }
    // Reject the wrong solver, problem or cursor before allocating three
    // resident vectors or opening any recurrence scratch files.
    if (token(' ') != p.digest()) throw std::runtime_error("incompatible checkpoint");
    const auto iterations = count('\n');
    if (iterations > iteration_limit) throw std::runtime_error("invalid checkpoint cursor");
    using V = decltype(S::field);
    S s{iterations, V(p.nodes()), V(p.nodes()), V(p.nodes())};
    for (auto* v : {&s.field, &s.residual, &s.direction}) {
        for (std::size_t i = 0; i < v->size(); ++i) {
            double x = 0.0;
            const auto word = token(' ');
            if (word.size() > 24 || !parse_decimal(word, x))
                throw std::runtime_error("invalid checkpoint value");
            (*v)[i] = x;
        }
        if (input.sbumpc() != '\n') throw std::runtime_error("invalid checkpoint data");
    }
    if (input.sgetc() != eof) throw std::runtime_error("trailing checkpoint data");
    p.verify(s);
    if (checkpoint_digest(p, s) != hash) throw std::runtime_error("noncanonical checkpoint");
    return s;
}

std::string Session::publish(const Problem& p, const State& s) const {
    return publish_state(p, s);
}

std::string Session::publish(const Problem& p, const PagedState& s) const {
    return publish_state(p, s);
}

template<class S> std::string Session::publish_state(const Problem& p, const S& s) const {
    lease_->check_process();
    if (lease_->read_only) throw std::logic_error("read-only session");
    std::lock_guard lock(lease_->access);
    lease_->check_base(p);
    if ((lease_->fresh && s.iterations != 0) || s.iterations < lease_->cursor)
        throw std::runtime_error("invalid publication cursor");
    const int directory = lease_->directory;
    p.verify(s);
    if (!lease_->fresh && s.iterations == lease_->cursor) {
        if (checkpoint_digest(p, s) != lease_->current)
            throw std::runtime_error("conflicting checkpoint at same cursor");
        if (InputBuffer(directory, lease_->current.c_str(), checkpoint_limit(p)).checksum() != lease_->current)
            throw std::runtime_error("existing generation damaged");
        lease_->check_base(p);
        return lease_->current;
    }
    // Hash bytes as they reach the staging file. The old CURRENT remains
    // visible until the generation is durable, including on a short write.
    File generation = start_stage(directory);
    const auto hash = checkpoint_digest(p, s, generation.fd);
    struct stat st{};
    if (fstatat(directory, hash.c_str(), &st, AT_SYMLINK_NOFOLLOW) == 0) {
        if (InputBuffer(directory, hash.c_str(), checkpoint_limit(p)).checksum() != hash)
            throw std::runtime_error("existing generation damaged");
    } else {
        if (errno != ENOENT) check(-1, "stat generation");
        commit(directory, generation, hash.c_str());
    }
    File pointer = start_stage(directory);
    write_all(pointer.fd, hash);
    lease_->check_base(p);
    commit(directory, pointer, "CURRENT");
    lease_->install();
    lease_->remember(p, hash, s.iterations);
    return hash;
}
}  // namespace wf
