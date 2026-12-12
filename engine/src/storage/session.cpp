#include "wf/session.hpp"

#include <fcntl.h>
#include <openssl/evp.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <filesystem>
#include <iomanip>
#include <locale>
#include <sstream>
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

std::string read_file(int dir, const char* name, std::size_t limit) {
    File file(openat(dir, name, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC));
    struct stat st{};
    check(fstat(file.fd, &st), "stat");
    if (!S_ISREG(st.st_mode) || st.st_size < 0 || static_cast<std::size_t>(st.st_size) > limit)
        throw std::runtime_error("expected bounded regular file");
    std::string result(st.st_size, '\0');
    for (std::size_t pos = 0; pos < result.size();) {
        auto n = read(file.fd, result.data() + pos, result.size() - pos);
        if (n <= 0) throw std::runtime_error("short read");
        pos += n;
    }
    return result;
}

void stage(int dir, const char* target, std::string_view bytes) {
    // Under exclusive directory lock, any staging file is from an interrupted writer.
    if (unlinkat(dir, ".stage", 0) < 0 && errno != ENOENT) check(-1, "remove stale stage");
    File file(openat(dir, ".stage", O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600));
    while (!bytes.empty()) {
        const auto n = write(file.fd, bytes.data(), bytes.size());
        if (n <= 0) throw std::runtime_error("checkpoint write failed");
        bytes.remove_prefix(n);
    }
    check(fsync(file.fd), "sync file");
    check(renameat(dir, ".stage", dir, target), "publish");
    check(fsync(dir), "sync directory");
}

std::string encode(const Problem& p, const State& s) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(17);
    if (p.coarse_factor()) out << "WFSCHWARZ2 " << p.block_size() << ' ' << p.coarse_factor() << ' ';
    else if (p.block_size()) out << "WFSCHWARZ1 " << p.block_size() << ' ';
    else out << "WFPCG1 ";
    out << p.digest() << ' ' << s.iterations << '\n';
    for (const auto* v : {&s.field, &s.residual, &s.direction}) {
        for (double x : *v) out << x << ' ';
        out << '\n';
    }
    if (!out) throw std::runtime_error("checkpoint encoding failed");
    return out.str();
}
}  // namespace

std::string read_problem(const char* path) {
    return read_file(AT_FDCWD, path, problem_byte_limit);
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
    std::array<char, 16384> bytes_;
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx_{EVP_MD_CTX_new(), &EVP_MD_CTX_free};
    int_type overflow(int_type ch) override {
        if (EVP_DigestUpdate(ctx_.get(), pbase(), pptr() - pbase()) != 1)
            return traits_type::eof();
        setp(bytes_.data(), bytes_.data() + bytes_.size());
        if (!traits_type::eq_int_type(ch, traits_type::eof())) sputc(traits_type::to_char_type(ch));
        return traits_type::not_eof(ch);
    }
public:
    HashBuffer() {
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

Session::Session(const char* path, bool create, bool read_only) : read_only_(read_only) {
    if (create) {
        check(mkdir(path, 0700), "create new session");
        auto parent = std::filesystem::path(path).parent_path();
        File base(open(parent.empty() ? "." : parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
        check(fsync(base.fd), "sync session parent");
    }
    File dir(open(path, O_DIRECTORY | O_RDONLY | O_NOFOLLOW | O_CLOEXEC));
    check(flock(dir.fd, LOCK_NB | (read_only ? LOCK_SH : LOCK_EX)), "session lock");
    directory_ = dir.fd;
    dir.fd = -1;
}

Session::~Session() { close(directory_); }

State Session::load(const Problem& p, std::string* generation) const {
    const auto hash = read_file(directory_, "CURRENT", 64);
    if (hash.size() != 64 || hash.find_first_not_of("0123456789abcdef") != std::string::npos)
        throw std::runtime_error("invalid checkpoint pointer");
    auto bytes = read_file(directory_, hash.c_str(), 8 * 1024 * 1024);
    if (sha256(bytes) != hash) throw std::runtime_error("checkpoint checksum mismatch");
    std::istringstream in(bytes);
    in.imbue(std::locale::classic());
    std::string tag, id;
    State s{0, Vector(p.nodes()), Vector(p.nodes()), Vector(p.nodes())};
    in >> tag;
    if (p.block_size()) {
        std::size_t width;
        std::size_t factor;
        if (tag != (p.coarse_factor() ? "WFSCHWARZ2" : "WFSCHWARZ1")
            || !(in >> width) || width != p.block_size()
            || (p.coarse_factor() && (!(in >> factor) || factor != p.coarse_factor())))
            throw std::runtime_error("incompatible Schwarz partition");
    } else if (tag != "WFPCG1") {
        throw std::runtime_error("incompatible solver");
    }
    if (!(in >> id >> s.iterations) || id != p.digest())
        throw std::runtime_error("incompatible checkpoint");
    for (auto* v : {&s.field, &s.residual, &s.direction}) {
        for (auto& x : *v) {
            if (!(in >> x)) throw std::runtime_error("invalid checkpoint data");
        }
    }
    p.verify(s);
    if (encode(p, s) != bytes) throw std::runtime_error("noncanonical checkpoint");
    if (generation) *generation = hash;
    return s;
}

std::string Session::publish(const Problem& p, const State& s) const {
    if (read_only_) throw std::logic_error("read-only session");
    p.verify(s);
    const auto bytes = encode(p, s);
    const auto hash = sha256(bytes);
    struct stat st{};
    if (fstatat(directory_, hash.c_str(), &st, AT_SYMLINK_NOFOLLOW) == 0) {
        if (read_file(directory_, hash.c_str(), bytes.size()) != bytes)
            throw std::runtime_error("existing generation damaged");
    } else {
        if (errno != ENOENT) check(-1, "stat generation");
        stage(directory_, hash.c_str(), bytes);
    }
    stage(directory_, "CURRENT", hash);
    return hash;
}
}  // namespace wf
