#include "wf/fetch.hpp"
#include "system_error.hpp"
#include "wf/arrays.hpp"
#include "wf/json.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <memory>
#include <openssl/evp.h>
#include <set>
#include <stdexcept>
#include <string_view>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(WF_CURL) && WF_CURL
#include <curl/curl.h>
#endif

namespace wf::flow {
namespace {
namespace fs = std::filesystem;
constexpr std::size_t metadata_limit = 1 << 20;
constexpr std::size_t chunk_limit = 257u << 20;
constexpr std::size_t default_budget = std::size_t{8} << 30;
constexpr std::string_view bucket = "s3://vesuvius-challenge-open-data/";
constexpr std::string_view origin = "https://vesuvius-challenge-open-data.s3.amazonaws.com/";

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

std::string sha256(std::string_view bytes) {
    std::array<unsigned char, 32> digest{};
    unsigned count = 0;
    require(EVP_Digest(bytes.data(), bytes.size(), digest.data(), &count, EVP_sha256(), nullptr) == 1
            && count == digest.size(), "SHA-256 failed");
    std::string result;
    constexpr auto digits = "0123456789abcdef";
    for (auto n : digest) {
        result += digits[n >> 4];
        result += digits[n & 15];
    }
    return result;
}

void digest_format(const Json& val) {
    const auto& text = val.str();
    require(text.size() == 64 && text.find_first_not_of("0123456789abcdef") == std::string::npos,
            "expected a lowercase SHA-256");
}

std::string base_url(std::string_view url) {
    if (url.starts_with(bucket)) url.remove_prefix(bucket.size());
    else if (url.starts_with(origin)) url.remove_prefix(origin.size());
    else throw std::invalid_argument("fetch requires the public Vesuvius S3 bucket");
    constexpr std::string_view safe = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-";
    require(!url.empty() && url.size() <= 2048 && !url.ends_with('/'), "invalid array object path");
    auto tail = url;
    while (!tail.empty()) {
        const auto part = tail.substr(0, tail.find('/'));
        require(!part.empty() && part != "." && part != ".." && part.size() <= 255
                && part.find_first_not_of(safe) == std::string_view::npos, "invalid S3 object path");
        if (part.size() == tail.size()) break;
        tail.remove_prefix(part.size() + 1);
    }
    return std::string(origin) + std::string(url) + "/";
}

Shape coordinate(const Json& value) {
    const auto& v = value.array();
    require(v.size() == 3, "expected ZYX crop bounds");
    return {v[0].size_value(), v[1].size_value(), v[2].size_value()};
}

struct File {
    int fd;
    explicit File(int value) : fd(value) { wf::sys::require_io(fd >= 0, "cannot open fetch object"); }
    ~File() { ::close(fd); }
    File(const File&) = delete;
    File& operator=(const File&) = delete;
};

File folder(const Path& path) {
    return File(::open(path.c_str(), O_DIRECTORY | O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
}

std::string contents(const Path& path, std::size_t limit) {
    require(path.native().find('\0') == std::string::npos, "invalid fetch input path");
    File file(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
    struct stat info{};
    require(::fstat(file.fd, &info) == 0 && S_ISREG(info.st_mode) && info.st_size > 0
            && static_cast<std::size_t>(info.st_size) <= limit, "invalid or oversized fetch input");
    std::string result(static_cast<std::size_t>(info.st_size), '\0');
    for (std::size_t i = 0; i < result.size();) {
        const auto n = ::read(file.fd, result.data() + i, result.size() - i);
        if (n < 0 && errno == EINTR) continue;
        require(n > 0, "truncated fetch input");
        i += static_cast<std::size_t>(n);
    }
    return result;
}

void sync(const Path& directory) {
    wf::sys::require_io(::fsync(folder(directory).fd) == 0, "cannot sync fetch directory");
}

void ensure_directory(const Path& path) {
    if (::mkdir(path.c_str(), 0700) == 0) sync(path.parent_path());
    else require(errno == EEXIST && fs::is_directory(fs::symlink_status(path)),
                 "expected private staging directory");
}

// A killed transfer can leave a temporary file in the private cache. It
// never becomes part of the published array or a cache hit.
void publish(const Path& cache, const Path& target, std::string_view bytes) {
    auto name = (cache / ".incoming-XXXXXX").string();
    File file(::mkstemp(name.data()));
    struct Remove {
        const std::string& path;
        ~Remove() { ::unlink(path.c_str()); }
    } remove{name};
    while (!bytes.empty()) {
        const auto n = ::write(file.fd, bytes.data(), bytes.size());
        if (n < 0 && errno == EINTR) continue;
        wf::sys::require_io(n > 0, "cannot write fetched data");
        bytes.remove_prefix(static_cast<std::size_t>(n));
    }
    wf::sys::require_io(::fsync(file.fd) == 0 && ::link(name.c_str(), target.c_str()) == 0,
            "failed to publish fetched object");
    sync(target.parent_path());
}

void install(const Path& stage, const Path& target) {
#if defined(__APPLE__)
    require(::renamex_np(stage.c_str(), target.c_str(), RENAME_EXCL) == 0, "cannot publish Zarr array");
#elif defined(__linux__)
    require(::renameat2(AT_FDCWD, stage.c_str(), AT_FDCWD, target.c_str(), RENAME_NOREPLACE) == 0,
            "cannot publish Zarr array");
#else
    throw std::runtime_error("atomic Zarr publication requires Linux or macOS");
#endif
    sync(target.parent_path());
    sync(stage.parent_path());
}

void verify_inventory(const Path& root, std::set<std::string> expected) {
    for (const auto& item : fs::recursive_directory_iterator(root)) {
        const auto key = item.path().lexically_relative(root).generic_string();
        const auto type = item.symlink_status();
        require(expected.erase(key) == 1 && (fs::is_directory(type) || fs::is_regular_file(type)),
                "unexpected entry in fetched Zarr array");
    }
    require(expected.empty(), "incomplete fetched Zarr array");
}

#if defined(WF_CURL) && WF_CURL
struct Buffer {
    std::size_t limit;
    std::string data;
    static std::size_t write(char* p, std::size_t size, std::size_t count, void* ctx) noexcept {
        auto& b = *static_cast<Buffer*>(ctx);
        if (!size || count > (b.limit - b.data.size()) / size) return 0;
        try { b.data.append(p, size * count); }
        catch (...) { return 0; }
        return size * count;
    }
};

std::string download(const std::string& url, std::size_t limit) {
    static const auto initialized = curl_global_init(CURL_GLOBAL_DEFAULT);
    require(initialized == CURLE_OK, "cannot initialize libcurl");
    std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> handle(curl_easy_init(), curl_easy_cleanup);
    require(handle != nullptr, "cannot create HTTPS transport");
    Buffer buffer{limit, {}};
    auto set = [&](CURLoption option, auto value) {
        require(curl_easy_setopt(handle.get(), option, value) == CURLE_OK, "unsupported libcurl option");
    };
    set(CURLOPT_URL, url.c_str());
    set(CURLOPT_FOLLOWLOCATION, 0L);
    set(CURLOPT_SSL_VERIFYPEER, 1L);
    set(CURLOPT_SSL_VERIFYHOST, 2L);
    set(CURLOPT_NOSIGNAL, 1L);
    set(CURLOPT_CONNECTTIMEOUT, 15L);
    set(CURLOPT_TIMEOUT, 300L);
    set(CURLOPT_FAILONERROR, 1L);
    set(CURLOPT_MAXFILESIZE_LARGE, static_cast<curl_off_t>(limit));
    set(CURLOPT_WRITEFUNCTION, Buffer::write);
    set(CURLOPT_WRITEDATA, &buffer);
    const auto status = curl_easy_perform(handle.get());
    if (status != CURLE_OK) throw std::runtime_error(std::string("HTTPS fetch failed: ")
                                                    + curl_easy_strerror(status));
    long code = 0;
    require(curl_easy_getinfo(handle.get(), CURLINFO_RESPONSE_CODE, &code) == CURLE_OK && code == 200,
            "HTTPS response must be 200");
    return std::move(buffer.data);
}
#endif
} // namespace

void detail::stage_zarr(const Path& manifest, const Path& output, const Transport& transport) {
    const auto spec = parse_json(contents(manifest, 16 << 20));
    const std::set<std::string> allowed{"schema", "source", "zarray_sha256", "lo_zyx", "hi_zyx",
                                        "chunks", "max_bytes"};
    for (const auto& item : spec.object())
        require(allowed.contains(item.first), "unexpected fetch setting");
    require(spec.at("schema").str() == "sprezzatura-zarr-fetch-v1", "unsupported fetch schema");
    const auto url = base_url(spec.at("source").str());
    digest_format(spec.at("zarray_sha256"));
    const auto lo = coordinate(spec.at("lo_zyx"));
    const auto hi = coordinate(spec.at("hi_zyx"));
    for (unsigned d = 0; d < 3; ++d) require(lo[d] < hi[d], "empty Zarr crop");
    const auto& pins = spec.at("chunks").object();
    require(!pins.empty() && pins.size() <= 100000, "invalid chunk count");
    for (const auto& [key, sha] : pins) {
        require(key.size() <= 64 && key.find_first_not_of("0123456789./") == std::string::npos,
                "invalid Zarr key");
        digest_format(sha);
    }
    auto budget = spec.has("max_bytes") ? spec.at("max_bytes").size_value() : default_budget;
    require(budget > 0, "empty fetch budget");
    const auto receipt = spec.dump() + "\n";
    require(receipt.size() <= (16 << 20), "oversized fetch receipt");

    require(output.has_filename() && output.filename() != "." && output.filename() != ".."
            && output.native().find('\0') == std::string::npos, "invalid output directory");
    const auto target = fs::absolute(output);
    const auto parent = target.parent_path();
    const auto status = fs::symlink_status(target);
    const bool existing = fs::exists(status);
    require(!existing || fs::is_directory(status), "destination must be a directory");
    const auto cache = parent / (".wf-fetch-" + sha256(receipt));
    require(target != cache, "output conflicts with cache");
    const auto root = existing ? target : cache / "data";
    if (!existing) {
        if (!transport && !fs::is_directory(fs::symlink_status(cache)))
            throw std::runtime_error("offline fetch requires a verified cache or --online");
        ensure_directory(cache);
    }
    const auto lock = folder(existing ? target : cache);
    require(::flock(lock.fd, (existing ? LOCK_SH : LOCK_EX) | LOCK_NB) == 0, "fetch cache is busy");
    if (!existing) ensure_directory(root);

    auto get = [&](const std::string& name, const std::string& digest, std::size_t limit) {
        const auto path = root / name;
        limit = std::min(limit, budget);
        require(limit > 0, "fetch exceeds byte budget");
        const bool cached = fs::exists(fs::symlink_status(path));
        if (!cached) require(!existing && bool(transport), "missing object in local Zarr cache");
        auto bytes = cached ? contents(path, limit) : transport(url + name, limit);
        require(!bytes.empty() && bytes.size() <= limit, "fetched object outside budget");
        if (sha256(bytes) != digest) throw std::runtime_error("SHA-256 mismatch for " + name);
        if (!cached) publish(cache, path, bytes);
        budget -= bytes.size();
    };
    get(".zarray", spec.at("zarray_sha256").str(), metadata_limit);
    const auto meta = parse_json(contents(root / ".zarray", metadata_limit));
    const auto sep = meta.has("dimension_separator") ? meta.at("dimension_separator").str() : ".";
    const ArrayReader reader(root);
    require(reader.shape().size() == 3, "fetch requires a 3D ZYX array");
    Shape first{}, last{};
    std::size_t count = 1;
    for (std::size_t i = 0; i < 3; ++i) {
        require(hi[i] <= reader.shape()[i], "fetch crop outside array");
        first[i] = lo[i] / reader.chunks()[i];
        last[i] = 1 + (hi[i] - 1) / reader.chunks()[i];
        require(last[i] - first[i] <= pins.size() / count, "incomplete chunk inventory");
        count *= last[i] - first[i];
    }
    require(count == pins.size(), "unexpected chunk inventory");
    std::set<std::string> inventory{".zarray", "FETCH.json"};
    for (auto z = first[0]; z < last[0]; ++z)
        for (auto y = first[1]; y < last[1]; ++y) {
            const auto prefix = std::to_string(z) + sep + std::to_string(y);
            if (sep == "/") {
                inventory.insert(std::to_string(z));
                inventory.insert(prefix);
            }
            for (auto x = first[2]; x < last[2]; ++x) {
                const auto name = prefix + sep + std::to_string(x);
                require(pins.contains(name), "missing expected chunk digest");
                inventory.insert(name);
            }
        }
    for (const auto& [name, sha] : pins) {
        // The complete pin set has been matched against generated keys.
        if (sep == "/") {
            auto p = (root / name).parent_path();
            for (const auto& dir : {p.parent_path(), p}) {
                if (!existing) ensure_directory(dir);
                else require(fs::is_directory(fs::symlink_status(dir)), "invalid cached Zarr path");
            }
        }
        get(name, sha.str(), chunk_limit);
    }
    const auto record = root / "FETCH.json";
    if (!existing && !fs::exists(fs::symlink_status(record))) publish(cache, record, receipt);
    require(contents(record, 16 << 20) == receipt, "fetch receipt mismatch");
    verify_inventory(root, std::move(inventory));
    if (!existing) {
        install(root, target);
        std::error_code ignored;
        fs::remove(cache, ignored); // Only remove an empty private staging directory.
    }
}

void fetch_zarr(const Path& manifest, const Path& output, bool online) {
    if (!online) return detail::stage_zarr(manifest, output, {});
#if defined(WF_CURL) && WF_CURL
    detail::stage_zarr(manifest, output, download);
#else
    throw std::runtime_error("online fetching requires the optional libcurl build");
#endif
}

} // namespace wf::flow
