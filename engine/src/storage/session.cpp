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
        ssize_t n;
        do {
            n = pread(file_.fd, buffer_.data(), count ? count : 1, position_);
        } while (n < 0 && errno == EINTR);
        if (n < 0) throw std::system_error(errno, std::generic_category(), "read");
        if (!count && !n) return traits_type::eof();
        if (!count || !n) throw std::runtime_error("file size changed");
        position_ += n;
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
        if (sgetn(result.data(), size_) != static_cast<std::streamsize>(size_)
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
    if (input.sgetn(header.data(), header.size()) != static_cast<std::streamsize>(header.size())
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
        bytes.remove_prefix(n);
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
    return parse_input(in, spill);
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
        if (EVP_DigestUpdate(ctx_.get(), pbase(), pptr() - pbase()) != 1)
            return traits_type::eof();
        if (fd_ >= 0) write_all(fd_, std::string_view(pbase(), pptr() - pbase()));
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
struct Session::InitialDirectory {
    std::filesystem::path target;
    std::string staging;

    explicit InitialDirectory(const char* path) : target(path) {
        if (!target.has_filename()) target = target.parent_path();
        if (target.empty() || std::filesystem::exists(std::filesystem::symlink_status(target)))
            throw std::runtime_error("create new session: path already exists or is empty");
        target = std::filesystem::absolute(target);
        staging = (target.parent_path() / ".wf-init-XXXXXX").string();
        if (!mkdtemp(staging.data()))
            throw std::system_error(errno, std::generic_category(), "stage new session");
    }

    ~InitialDirectory() {
        if (!staging.empty()) {
            std::error_code ignored;
            std::filesystem::remove_all(staging, ignored);
        }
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

Session::Session(const char* path, bool create, bool read_only) : read_only_(read_only) {
    if (create) {
#if defined(__APPLE__) || defined(__linux__)
        initial_ = std::make_unique<InitialDirectory>(path);
        path = initial_->staging.c_str();
#else
        check(mkdir(path, 0700), "create new session");
        auto parent = std::filesystem::path(path).parent_path();
        File base(open(parent.empty() ? "." : parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
        check(fsync(base.fd), "sync session parent");
#endif
    }
    File dir(open(path, O_DIRECTORY | O_RDONLY | O_NOFOLLOW | O_CLOEXEC));
    check(flock(dir.fd, LOCK_NB | (read_only ? LOCK_SH : LOCK_EX)), "session lock");
    directory_ = dir.fd;
    dir.fd = -1;
}

Session::~Session() { close(directory_); }

State Session::load(const Problem& p, std::string* generation) const {
    return load_state<State>(p, generation);
}

PagedState Session::load_paged(const Problem& p, std::string* generation) const {
    return load_state<PagedState>(p, generation);
}

template<class S> S Session::load_state(const Problem& p, std::string* generation) const {
    const auto hash = InputBuffer(directory_, "CURRENT", 64).read_all();
    if (hash.size() != 64 || hash.find_first_not_of("0123456789abcdef") != std::string::npos)
        throw std::runtime_error("invalid checkpoint pointer");
    InputBuffer input(directory_, hash.c_str(), checkpoint_limit(p));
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
        std::size_t value;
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
            double x;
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
    if (generation) *generation = hash;
    return s;
}

std::string Session::publish(const Problem& p, const State& s) const {
    return publish_state(p, s);
}

std::string Session::publish(const Problem& p, const PagedState& s) const {
    return publish_state(p, s);
}

template<class S> std::string Session::publish_state(const Problem& p, const S& s) const {
    if (read_only_) throw std::logic_error("read-only session");
    p.verify(s);
    // Hash bytes as they reach the staging file. The old CURRENT remains
    // visible until the generation is durable, including on a short write.
    File generation = start_stage(directory_);
    const auto hash = checkpoint_digest(p, s, generation.fd);
    struct stat st{};
    if (fstatat(directory_, hash.c_str(), &st, AT_SYMLINK_NOFOLLOW) == 0) {
        if (InputBuffer(directory_, hash.c_str(), checkpoint_limit(p)).checksum() != hash)
            throw std::runtime_error("existing generation damaged");
    } else {
        if (errno != ENOENT) check(-1, "stat generation");
        commit(directory_, generation, hash.c_str());
    }
    File pointer = start_stage(directory_);
    write_all(pointer.fd, hash);
    commit(directory_, pointer, "CURRENT");
    if (initial_) initial_->install();
    return hash;
}
}  // namespace wf
