#include "wf/fetch.hpp"
#include "system_error.hpp"
#include "wf/arrays.hpp"
#include "wf/events.hpp"
#include "wf/json.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <fcntl.h>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <openssl/evp.h>
#include <queue>
#include <set>
#include <stdexcept>
#include <string_view>
#include <sys/file.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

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

std::size_t io_worker_count() {
    const unsigned hw = std::thread::hardware_concurrency();
    return std::clamp<std::size_t>(hw ? hw : 4, 2, 16);
}

bool deduct_budget(std::atomic<std::size_t>& rem, std::size_t amount) {
    std::size_t cur = rem.load(std::memory_order_relaxed);
    while (cur >= amount) {
        if (rem.compare_exchange_weak(cur, cur - amount, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            return true;
        }
    }
    return false;
}

std::string sha256(std::string_view bytes) {
    std::array<unsigned char, 32> digest{};
    unsigned count = 0;
    require(EVP_Digest(bytes.data(), bytes.size(), digest.data(), &count, EVP_sha256(), nullptr) == 1
            && count == digest.size(), "SHA-256 failed");
    std::string result;
    result.reserve(64);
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

struct FileStatSig {
    dev_t dev = 0;
    ino_t ino = 0;
    off_t size = 0;
    std::int64_t mtime_ns = 0;
    bool operator==(const FileStatSig&) const = default;
};

std::int64_t stat_mtime_ns(const struct stat& st) noexcept {
#ifdef __APPLE__
    return static_cast<std::int64_t>(st.st_mtimespec.tv_sec) * 1'000'000'000LL +
           static_cast<std::int64_t>(st.st_mtimespec.tv_nsec);
#else
    return static_cast<std::int64_t>(st.st_mtim.tv_sec) * 1'000'000'000LL +
           static_cast<std::int64_t>(st.st_mtim.tv_nsec);
#endif
}

FileStatSig file_stat_sig(const struct stat& st) noexcept {
    return FileStatSig{st.st_dev, st.st_ino, st.st_size, stat_mtime_ns(st)};
}

struct LstatInfo {
    bool exists = false;
    bool is_reg = false;
    std::size_t size = 0;
    FileStatSig sig{};
};

LstatInfo lstat_path(const Path& path, const char* err_msg) {
    struct stat st{};
    if (::lstat(path.c_str(), &st) == 0) {
        const bool is_reg = S_ISREG(st.st_mode) && st.st_size >= 0;
        const std::size_t sz = is_reg ? static_cast<std::size_t>(st.st_size) : 0u;
        return LstatInfo{true, is_reg, sz, is_reg ? file_stat_sig(st) : FileStatSig{}};
    }
    if (errno == ENOENT || errno == ENOTDIR) {
        return LstatInfo{};
    }
    wf::sys::require_io(false, err_msg);
    return LstatInfo{};
}

std::string contents_with_sig(const Path& path, std::size_t limit, FileStatSig* out_sig) {
    require(path.native().find('\0') == std::string::npos, "invalid fetch input path");
    File file(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
    struct stat info{};
    require(::fstat(file.fd, &info) == 0 && S_ISREG(info.st_mode) && info.st_size > 0
            && static_cast<std::size_t>(info.st_size) <= limit, "invalid or oversized fetch input");
    if (out_sig) *out_sig = file_stat_sig(info);
    std::string result(static_cast<std::size_t>(info.st_size), '\0');
    for (std::size_t i = 0; i < result.size();) {
        const auto n = ::read(file.fd, result.data() + i, result.size() - i);
        if (n < 0 && errno == EINTR) continue;
        require(n > 0, "truncated fetch input");
        i += static_cast<std::size_t>(n);
    }
    return result;
}

std::string contents(const Path& path, std::size_t limit) {
    return contents_with_sig(path, limit, nullptr);
}

void sync(const Path& directory) {
    wf::sys::require_io(::fsync(folder(directory).fd) == 0, "cannot sync fetch directory");
}

void ensure_directory(const Path& path, bool sync_parent = true) {
    if (::mkdir(path.c_str(), 0700) == 0) {
        if (sync_parent) sync(path.parent_path());
    } else {
        require(errno == EEXIST && fs::is_directory(fs::symlink_status(path)),
                "expected private staging directory");
    }
}

// A killed transfer can leave a temporary file in the private cache. It
// never becomes part of the published array or a cache hit.
// Atomic publish replacing any existing file (safe across concurrent ZarrCache readers/writers).
void publish_replace(const Path& staging, const Path& target, std::string_view bytes, bool sync_parent = true) {
    auto name = (staging / ".incoming-XXXXXX").string();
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
    wf::sys::require_io(::fsync(file.fd) == 0, "cannot sync fetched object");
    wf::sys::require_io(::rename(name.c_str(), target.c_str()) == 0,
                        "failed to install fetched object");
    if (sync_parent) sync(target.parent_path());
}

void publish(const Path& cache, const Path& target, std::string_view bytes, bool sync_parent = true) {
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
    if (sync_parent) sync(target.parent_path());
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

bool loopback_http_test_enabled() {
    const char* env = std::getenv("WF_TEST_ALLOW_LOOPBACK_HTTP");
    return env && std::string_view(env) == "1";
}

#if defined(WF_CURL) && WF_CURL
constexpr std::size_t default_concurrency = 32;
constexpr std::size_t max_concurrency = 128;
constexpr int max_retries = 3;

std::size_t fetch_concurrency() {
    const char* raw = std::getenv("WF_FETCH_CONCURRENCY");
    if (!raw || !*raw) return default_concurrency;
    const std::string_view sv(raw);
    if ((sv.size() > 1 && sv.front() == '0') || sv.find_first_not_of("0123456789") != std::string_view::npos) {
        throw std::invalid_argument("WF_FETCH_CONCURRENCY must be an integer in 1..128");
    }
    std::size_t v = 0;
    const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), v);
    if (ec != std::errc{} || ptr != sv.data() + sv.size() || v < 1 || v > max_concurrency) {
        throw std::invalid_argument("WF_FETCH_CONCURRENCY must be an integer in 1..128");
    }
    return v;
}

struct Buffer {
    static constexpr std::size_t max_non_payload_bytes = 1u << 20;
    std::size_t limit = 0;
    std::string data;
    bool oversized = false;
    CURL* handle = nullptr;
    std::size_t skipped_non_payload = 0;

    static bool is_non_payload_status(const Buffer& b) noexcept {
        long status = 0;
        return b.handle && curl_easy_getinfo(b.handle, CURLINFO_RESPONSE_CODE, &status) == CURLE_OK &&
               (status < 200 || status >= 300);
    }

    static std::size_t write(char* p, std::size_t size, std::size_t count, void* ctx) noexcept {
        auto& b = *static_cast<Buffer*>(ctx);
        if (!size) return 0;
        if (count > std::numeric_limits<std::size_t>::max() / size) {
            b.oversized = true;
            return 0;
        }
        const std::size_t total = size * count;
        if (is_non_payload_status(b)) {
            if (total > max_non_payload_bytes - b.skipped_non_payload) {
                b.oversized = true;
                return 0;
            }
            b.skipped_non_payload += total;
            return total;
        }
        if (total > b.limit - b.data.size()) {
            b.oversized = true;
            return 0;
        }
        try { b.data.append(p, total); }
        catch (...) { return 0; }
        return total;
    }

    static std::size_t header(char* p, std::size_t size, std::size_t count, void* ctx) noexcept {
        auto& b = *static_cast<Buffer*>(ctx);
        if (!size || count > std::numeric_limits<std::size_t>::max() / size) {
            b.oversized = true;
            return 0;
        }
        const std::size_t total = size * count;
        if (is_non_payload_status(b)) return total;
        std::string_view line(p, total);
        constexpr std::string_view prefix = "content-length:";
        if (line.size() >= prefix.size()) {
            bool match = true;
            for (std::size_t i = 0; i < prefix.size(); ++i) {
                const char c = line[i];
                const char lc = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
                if (lc != prefix[i]) { match = false; break; }
            }
            if (match) {
                auto v = line.substr(prefix.size());
                while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.remove_prefix(1);
                while (!v.empty() && (v.back() == '\r' || v.back() == '\n' || v.back() == ' ' || v.back() == '\t'))
                    v.remove_suffix(1);
                std::size_t cl = 0;
                const auto [ptr, ec] = std::from_chars(v.data(), v.data() + v.size(), cl);
                if (ec == std::errc{} && ptr == v.data() + v.size()) {
                    if (cl > b.limit) {
                        b.oversized = true;
                        return 0;
                    }
                    try {
                        if (cl > b.data.capacity()) b.data.reserve(cl);
                    } catch (...) {
                        return 0;
                    }
                }
            }
        }
        return total;
    }
};

void ensure_curl_global_init() {
    static const auto initialized = curl_global_init(CURL_GLOBAL_DEFAULT);
    require(initialized == CURLE_OK, "cannot initialize libcurl");
}

void configure_easy(CURL* handle, const std::string& url, Buffer& buffer) {
    buffer.handle = handle;
    auto set = [&](CURLoption option, auto value) {
        require(curl_easy_setopt(handle, option, value) == CURLE_OK, "unsupported libcurl option");
    };
    const bool allow_loopback_http =
        loopback_http_test_enabled() && url.starts_with("http://127.0.0.1:");
    set(CURLOPT_URL, url.c_str());
    // Use HTTP/1.1 keep-alive so concurrent handles open parallel TCP sockets instead of
    // multiplexing every chunk onto a single high-RTT HTTP/2 connection.
    (void)curl_easy_setopt(handle, CURLOPT_HTTP_VERSION, static_cast<long>(CURL_HTTP_VERSION_1_1));
    set(CURLOPT_FOLLOWLOCATION, 0L);
#if defined(LIBCURL_VERSION_NUM) && LIBCURL_VERSION_NUM >= 0x075500
    set(CURLOPT_PROTOCOLS_STR, allow_loopback_http ? "http" : "https");
    set(CURLOPT_REDIR_PROTOCOLS_STR, allow_loopback_http ? "http" : "https");
#else
    set(CURLOPT_PROTOCOLS, static_cast<long>(allow_loopback_http ? CURLPROTO_HTTP : CURLPROTO_HTTPS));
    set(CURLOPT_REDIR_PROTOCOLS, static_cast<long>(allow_loopback_http ? CURLPROTO_HTTP : CURLPROTO_HTTPS));
#endif
    if (!allow_loopback_http) {
        set(CURLOPT_SSL_VERIFYPEER, 1L);
        set(CURLOPT_SSL_VERIFYHOST, 2L);
    }
    set(CURLOPT_NOSIGNAL, 1L);
    (void)curl_easy_setopt(handle, CURLOPT_TCP_NODELAY, 1L);
    // Performance hint only: libcurl 8.5.x may reject changing CURLOPT_BUFFERSIZE on reused handles.
    (void)curl_easy_setopt(handle, CURLOPT_BUFFERSIZE, static_cast<long>(512u << 10));
    set(CURLOPT_CONNECTTIMEOUT, 15L);
    set(CURLOPT_TIMEOUT, 300L);
    set(CURLOPT_MAXFILESIZE_LARGE, static_cast<curl_off_t>(buffer.limit));
    set(CURLOPT_HEADERFUNCTION, Buffer::header);
    set(CURLOPT_HEADERDATA, &buffer);
    set(CURLOPT_WRITEFUNCTION, Buffer::write);
    set(CURLOPT_WRITEDATA, &buffer);
}

bool is_transient_curl_error(CURLcode code) {
    switch (code) {
        case CURLE_COULDNT_CONNECT:
        case CURLE_OPERATION_TIMEDOUT:
        case CURLE_GOT_NOTHING:
        case CURLE_RECV_ERROR:
        case CURLE_SEND_ERROR:
        case CURLE_PARTIAL_FILE:
#ifdef CURLE_HTTP2
        case CURLE_HTTP2:
#endif
#ifdef CURLE_HTTP2_STREAM
        case CURLE_HTTP2_STREAM:
#endif
            return true;
        default:
            return false;
    }
}

bool is_transient_http_status(long code) {
    return code == 429 || code == 500 || code == 502 || code == 503 || code == 504;
}

class CurlMultiPool {
    static constexpr std::size_t max_idle = 2;
    std::mutex mu_;
    std::vector<CURLM*> idle_;

public:
    CurlMultiPool() { idle_.reserve(max_idle); }

    struct Checkout {
        CurlMultiPool* pool = nullptr;
        CURLM* handle = nullptr;
        Checkout() = default;
        Checkout(CurlMultiPool* p, CURLM* h) : pool(p), handle(h) {}
        Checkout(const Checkout&) = delete;
        Checkout& operator=(const Checkout&) = delete;
        Checkout(Checkout&& o) noexcept : pool(o.pool), handle(o.handle) {
            o.pool = nullptr;
            o.handle = nullptr;
        }
        Checkout& operator=(Checkout&& o) noexcept {
            if (this != &o) {
                reset();
                pool = o.pool;
                handle = o.handle;
                o.pool = nullptr;
                o.handle = nullptr;
            }
            return *this;
        }
        void discard() noexcept {
            if (!handle) return;
            curl_multi_cleanup(handle);
            pool = nullptr;
            handle = nullptr;
        }
        void reset() noexcept {
            if (!handle) return;
            if (pool) {
                pool->release(handle);
            } else {
                curl_multi_cleanup(handle);
            }
            pool = nullptr;
            handle = nullptr;
        }
        ~Checkout() { reset(); }
        CURLM* get() const noexcept { return handle; }
    };

    ~CurlMultiPool() {
        for (CURLM* m : idle_) curl_multi_cleanup(m);
    }

    static Checkout acquire_or_create(CurlMultiPool* pool, std::size_t concurrency) {
        CURLM* m = nullptr;
        if (pool) {
            std::lock_guard<std::mutex> lk(pool->mu_);
            if (!pool->idle_.empty()) {
                m = pool->idle_.back();
                pool->idle_.pop_back();
            }
        }
        if (!m) {
            m = curl_multi_init();
            require(m != nullptr, "cannot create HTTPS multi transport");
        }
        (void)curl_multi_setopt(m, CURLMOPT_PIPELINING, CURLPIPE_NOTHING);
        (void)curl_multi_setopt(m, CURLMOPT_MAX_HOST_CONNECTIONS, static_cast<long>(concurrency));
        (void)curl_multi_setopt(m, CURLMOPT_MAXCONNECTS,
                                static_cast<long>(std::max<std::size_t>(concurrency * 2, 64)));
        return Checkout{pool, m};
    }

    void release(CURLM* m) noexcept {
        if (!m) return;
        try {
            std::lock_guard<std::mutex> lk(mu_);
            if (idle_.size() < max_idle) {
                idle_.push_back(m);
                return;
            }
        } catch (...) {
        }
        curl_multi_cleanup(m);
    }
};

struct BatchTransferOptions {
    bool allow_redirects = false;
    bool hf_auth = false;
    bool allow_range = false;
    bool passthrough_404 = false;
    bool structured_retry_logging = false;
    bool detailed_status_error = false;
    CurlMultiPool* pool = nullptr;
    detail::RedirectCache* redir_cache = nullptr;
};

void download_batch_impl(const std::vector<detail::FetchRequest>& requests,
                         const detail::StatusBatchSink& sink,
                         const BatchTransferOptions& opts) {
    if (requests.empty()) return;
    ensure_curl_global_init();

    std::string auth_header;
    if (opts.hf_auth) {
        const char* tok = std::getenv("HF_TOKEN");
        if (!tok || !*tok) tok = std::getenv("HUGGING_FACE_HUB_TOKEN");
        if (tok && *tok) {
            std::string_view sv(tok);
            while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n'))
                sv.remove_prefix(1);
            while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n'))
                sv.remove_suffix(1);
            if (!sv.empty()) {
                require(sv.find('\r') == std::string_view::npos && sv.find('\n') == std::string_view::npos,
                        "invalid HF_TOKEN header characters");
                auth_header = "Authorization: Bearer " + std::string(sv);
            }
        }
    }
    struct SlistGuard {
        curl_slist* list = nullptr;
        ~SlistGuard() { if (list) curl_slist_free_all(list); }
    } headers;
    if (!auth_header.empty()) {
        headers.list = curl_slist_append(headers.list, auth_header.c_str());
        require(headers.list != nullptr, "cannot allocate HTTP auth header");
    }

    const std::size_t max_conc = fetch_concurrency();
    const std::size_t concurrency = std::min<std::size_t>(max_conc, requests.size());
    const std::size_t pool_conc = opts.pool ? max_conc : concurrency;
    auto multi_guard = CurlMultiPool::acquire_or_create(opts.pool, pool_conc);
    CURLM* multi = multi_guard.get();

    bool multi_failed = false;
    struct MultiDiscardGuard {
        CurlMultiPool::Checkout& guard;
        bool& failed;
        ~MultiDiscardGuard() {
            if (failed) guard.discard();
        }
    } multi_discard{multi_guard, multi_failed};

    using Steady = std::chrono::steady_clock;
    struct Pending {
        std::size_t req_index = 0;
        int attempt = 0;
        Steady::time_point ready_at{};
        bool force_origin = false;
        bool operator>(const Pending& o) const { return ready_at > o.ready_at; }
    };
    struct Slot {
        CURL* handle = nullptr;
        Buffer buffer;
        std::size_t req_index = 0;
        int attempt = 0;
        bool active = false;
        bool used_cached_redirect = false;
        bool force_origin = false;
        std::string cached_target;
    };
    std::vector<Slot> slots(concurrency);
    struct SlotCleanup {
        CURLM* m;
        std::vector<Slot>& s;
        ~SlotCleanup() {
            for (auto& sl : s) {
                if (sl.handle) {
                    if (sl.active) curl_multi_remove_handle(m, sl.handle);
                    curl_easy_cleanup(sl.handle);
                }
            }
        }
    } cleanup{multi, slots};

    std::priority_queue<Pending, std::vector<Pending>, std::greater<Pending>> retry_queue;
    std::size_t next_req = 0;
    std::size_t in_flight = 0;

    auto launch = [&](Slot& sl, std::size_t req_idx, int attempt, bool force_origin) {
        if (!sl.handle) {
            sl.handle = curl_easy_init();
            require(sl.handle != nullptr, "cannot create HTTPS transport");
        } else {
            curl_easy_reset(sl.handle);
        }
        sl.req_index = req_idx;
        sl.attempt = attempt;
        sl.force_origin = force_origin;
        sl.cached_target.clear();
        sl.buffer = Buffer{requests[req_idx].limit, {}, false};
        std::optional<std::string> cached_url;
        if (opts.allow_redirects && opts.redir_cache && !force_origin &&
            opts.allow_range && !requests[req_idx].range.empty()) {
            cached_url = opts.redir_cache->get(requests[req_idx].url);
        }
        if (cached_url) {
            // Direct CDN hit: disable redirects and never attach origin Authorization headers.
            sl.used_cached_redirect = true;
            sl.cached_target = *cached_url;
            configure_easy(sl.handle, sl.cached_target, sl.buffer);
        } else {
            sl.used_cached_redirect = false;
            configure_easy(sl.handle, requests[req_idx].url, sl.buffer);
            if (opts.allow_redirects) {
                require(curl_easy_setopt(sl.handle, CURLOPT_FOLLOWLOCATION, 1L) == CURLE_OK, "unsupported libcurl option");
                require(curl_easy_setopt(sl.handle, CURLOPT_MAXREDIRS, 5L) == CURLE_OK, "unsupported libcurl option");
                require(curl_easy_setopt(sl.handle, CURLOPT_UNRESTRICTED_AUTH, 0L) == CURLE_OK, "unsupported libcurl option");
                // Disable CURLOPT_MAXFILESIZE_LARGE across redirects so intermediate 3xx redirect
                // HTML bodies (e.g. 966-byte HF 302) do not abort small Range fetches (< 1 KB);
                // Buffer::header / Buffer::write strictly enforce buffer.limit on 200/206 payloads.
                require(curl_easy_setopt(sl.handle, CURLOPT_MAXFILESIZE_LARGE, curl_off_t{0}) == CURLE_OK,
                        "unsupported libcurl option");
            }
            if (headers.list) {
                require(curl_easy_setopt(sl.handle, CURLOPT_HTTPHEADER, headers.list) == CURLE_OK, "unsupported libcurl option");
            }
        }
        if (opts.allow_range && !requests[req_idx].range.empty()) {
            require(curl_easy_setopt(sl.handle, CURLOPT_RANGE, requests[req_idx].range.c_str()) == CURLE_OK,
                    "unsupported libcurl range option");
        }
        require(curl_easy_setopt(sl.handle, CURLOPT_PRIVATE, &sl) == CURLE_OK, "unsupported libcurl option");
        require(curl_multi_add_handle(multi, sl.handle) == CURLM_OK, "cannot enqueue HTTPS transfer");
        sl.active = true;
        ++in_flight;
    };

    auto refill = [&]() {
        const auto now = Steady::now();
        for (auto& sl : slots) {
            if (sl.active) continue;
            if (!retry_queue.empty() && retry_queue.top().ready_at <= now) {
                const auto p = retry_queue.top();
                retry_queue.pop();
                launch(sl, p.req_index, p.attempt, p.force_origin);
            } else if (next_req < requests.size()) {
                launch(sl, next_req++, 0, false);
            }
        }
    };

    refill();
    while (in_flight > 0 || !retry_queue.empty() || next_req < requests.size()) {
        int running = 0;
        const CURLMcode mc = curl_multi_perform(multi, &running);
        if (mc != CURLM_OK) {
            multi_failed = true;
            throw std::runtime_error(std::string("HTTPS multi fetch failed: ") + curl_multi_strerror(mc));
        }

        int msgs = 0;
        while (CURLMsg* msg = curl_multi_info_read(multi, &msgs)) {
            if (msg->msg != CURLMSG_DONE) continue;
            Slot* sl = nullptr;
            (void)curl_easy_getinfo(msg->easy_handle, CURLINFO_PRIVATE, &sl);
            const CURLcode result = msg->data.result;
            long http_code = 0;
            (void)curl_easy_getinfo(msg->easy_handle, CURLINFO_RESPONSE_CODE, &http_code);
            const bool used_cached = sl->used_cached_redirect;
            const bool keep_force_origin = sl->force_origin;
            const long expected_ok = (opts.allow_range && !requests[sl->req_index].range.empty()) ? 206L : 200L;

            if (used_cached && (result != CURLE_OK || http_code != expected_ok || sl->buffer.oversized)) {
                curl_multi_remove_handle(multi, sl->handle);
                sl->active = false;
                --in_flight;
                if (opts.redir_cache) opts.redir_cache->erase_if_eq(requests[sl->req_index].url, sl->cached_target);
                retry_queue.push({sl->req_index, sl->attempt, Steady::now(), true});
                continue;
            }
            if (!used_cached && result == CURLE_OK && http_code == expected_ok && !sl->buffer.oversized &&
                opts.allow_redirects && opts.redir_cache && opts.allow_range && !requests[sl->req_index].range.empty()) {
                long redirs = 0;
                char* eff = nullptr;
                if (curl_easy_getinfo(sl->handle, CURLINFO_REDIRECT_COUNT, &redirs) == CURLE_OK && redirs > 0 &&
                    curl_easy_getinfo(sl->handle, CURLINFO_EFFECTIVE_URL, &eff) == CURLE_OK && eff != nullptr) {
                    opts.redir_cache->put(requests[sl->req_index].url, std::string(eff));
                }
            }
            curl_multi_remove_handle(multi, sl->handle);
            sl->active = false;
            --in_flight;

            if (opts.passthrough_404 && http_code == 404) {
                sink(requests[sl->req_index].key, detail::FetchResponse{404, {}});
                continue;
            }
            // Check non-200/206 HTTP status before Buffer::oversized so 429/5xx error bodies are retried properly.
            if (http_code != 0 && http_code != expected_ok) {
                if (is_transient_http_status(http_code) && sl->attempt < max_retries) {
                    const auto delay = std::chrono::milliseconds(100 << sl->attempt);
                    if (opts.structured_retry_logging) {
                        events::log_warn("fetch", "transient HTTP status " + std::to_string(http_code) +
                                         " for " + requests[sl->req_index].key + "; retrying",
                                         R"({"key":)" + quote_json(requests[sl->req_index].key) +
                                         R"(,"http_status":)" + std::to_string(http_code) +
                                         R"(,"retry":)" + std::to_string(sl->attempt + 1) +
                                         R"(,"delay_ms":)" + std::to_string(delay.count()) + "}");
                    }
                    retry_queue.push({sl->req_index, sl->attempt + 1, Steady::now() + delay, keep_force_origin});
                    continue;
                }
                if (opts.structured_retry_logging) {
                    events::log_error("fetch", "HTTP status " + std::to_string(http_code) +
                                      " for " + requests[sl->req_index].key);
                }
                if (opts.detailed_status_error) {
                    throw std::runtime_error("HTTPS response status " + std::to_string(http_code) +
                                             " for " + requests[sl->req_index].key);
                }
                throw std::runtime_error("HTTPS response must be " + std::to_string(expected_ok));
            }
            if (sl->buffer.oversized) {
                throw std::runtime_error("fetched object outside budget");
            }
            if (result != CURLE_OK) {
                if (is_transient_curl_error(result) && sl->attempt < max_retries) {
                    const auto delay = std::chrono::milliseconds(100 << sl->attempt);
                    if (opts.structured_retry_logging) {
                        events::log_warn("fetch", std::string("transient HTTPS error (") +
                                         curl_easy_strerror(result) + ") for " + requests[sl->req_index].key + "; retrying",
                                         R"({"key":)" + quote_json(requests[sl->req_index].key) +
                                         R"(,"curl_error":)" + quote_json(curl_easy_strerror(result)) +
                                         R"(,"retry":)" + std::to_string(sl->attempt + 1) +
                                         R"(,"delay_ms":)" + std::to_string(delay.count()) + "}");
                    }
                    retry_queue.push({sl->req_index, sl->attempt + 1, Steady::now() + delay, keep_force_origin});
                    continue;
                }
                if (opts.structured_retry_logging) {
                    events::log_error("fetch", std::string("HTTPS fetch failed (") +
                                      curl_easy_strerror(result) + ") for " + requests[sl->req_index].key);
                }
                throw std::runtime_error(std::string("HTTPS fetch failed: ") + curl_easy_strerror(result));
            }
            if (http_code != expected_ok) {
                throw std::runtime_error("HTTPS response must be " + std::to_string(expected_ok));
            }
            sink(requests[sl->req_index].key, detail::FetchResponse{http_code, std::move(sl->buffer.data)});
        }

        refill();
        if (in_flight == 0 && !retry_queue.empty()) {
            const auto now = Steady::now();
            if (retry_queue.top().ready_at > now) {
                const auto wait_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    retry_queue.top().ready_at - now).count();
                std::this_thread::sleep_for(std::chrono::milliseconds(std::max<long long>(1, wait_ms)));
            }
            refill();
            continue;
        }
        if (in_flight > 0) {
            int timeout_ms = 200;
            if (!retry_queue.empty()) {
                const auto now = Steady::now();
                const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    retry_queue.top().ready_at - now).count();
                timeout_ms = static_cast<int>(std::clamp<long long>(rem_ms, 1, 200));
            }
            const CURLMcode pc = curl_multi_poll(multi, nullptr, 0, timeout_ms, nullptr);
            if (pc != CURLM_OK) {
                multi_failed = true;
                throw std::runtime_error(std::string("HTTPS poll failed: ") + curl_multi_strerror(pc));
            }
        }
    }
}

void download_batch(const std::vector<detail::FetchRequest>& requests, const detail::BatchSink& sink) {
    BatchTransferOptions opts;
    opts.structured_retry_logging = true;
    download_batch_impl(
        requests,
        [&sink](const std::string& key, detail::FetchResponse&& response) {
            sink(key, std::move(response.bytes));
        },
        opts);
}

void download_batch_status(const std::vector<detail::FetchRequest>& requests,
                           const detail::StatusBatchSink& sink,
                           bool allow_redirects, bool hf_auth,
                           CurlMultiPool* pool = nullptr,
                           detail::RedirectCache* redir_cache = nullptr) {
    BatchTransferOptions opts;
    opts.allow_redirects = allow_redirects;
    opts.hf_auth = hf_auth;
    opts.allow_range = true;
    opts.passthrough_404 = true;
    opts.structured_retry_logging = false;
    opts.detailed_status_error = true;
    opts.pool = pool;
    opts.redir_cache = redir_cache;
    download_batch_impl(requests, sink, opts);
}
#endif

struct ParsedManifest {
    std::string url;
    bool is_v3 = false;
    std::string meta_name = ".zarray";
    std::string meta_sha;
    Shape lo;
    Shape hi;
    std::map<std::string, std::string> pins;
    std::size_t budget = default_budget;
    std::string receipt;
};

ParsedManifest parse_manifest(const Path& manifest) {
    const auto spec = parse_json(contents(manifest, 16 << 20));
    const std::set<std::string> allowed{"schema", "source", "zarray_sha256", "zarr_json_sha256",
                                        "lo_zyx", "hi_zyx", "chunks", "max_bytes"};
    for (const auto& item : spec.object())
        require(allowed.contains(item.first), "unexpected fetch setting");
    require(spec.at("schema").str() == "sprezzatura-zarr-fetch-v1", "unsupported fetch schema");
    require(spec.has("zarray_sha256") != spec.has("zarr_json_sha256"),
            "specify exactly one of zarray_sha256 or zarr_json_sha256");
    ParsedManifest out;
    out.url = base_url(spec.at("source").str());
    out.is_v3 = spec.has("zarr_json_sha256");
    out.meta_name = out.is_v3 ? "zarr.json" : ".zarray";
    const auto& meta_pin = spec.at(out.is_v3 ? "zarr_json_sha256" : "zarray_sha256");
    digest_format(meta_pin);
    out.meta_sha = meta_pin.str();
    out.lo = coordinate(spec.at("lo_zyx"));
    out.hi = coordinate(spec.at("hi_zyx"));
    for (unsigned d = 0; d < 3; ++d) require(out.lo[d] < out.hi[d], "empty Zarr crop");
    const auto& pins = spec.at("chunks").object();
    require(!pins.empty() && pins.size() <= 100000, "invalid chunk count");
    for (const auto& [key, sha] : pins) {
        const std::string_view sv = key;
        const std::string_view tail =
            (out.is_v3 && (sv.starts_with("c/") || sv.starts_with("c."))) ? sv.substr(2) : sv;
        require(!tail.empty() && key.size() <= 64 &&
                    tail.find_first_not_of("0123456789./") == std::string_view::npos,
                "invalid Zarr key");
        digest_format(sha);
        out.pins.emplace(key, sha.str());
    }
    out.budget = spec.has("max_bytes") ? spec.at("max_bytes").size_value() : default_budget;
    require(out.budget > 0, "empty fetch budget");
    out.receipt = spec.dump() + "\n";
    require(out.receipt.size() <= (16 << 20), "oversized fetch receipt");
    return out;
}

std::set<std::string> validate_chunk_inventory(const Path& root, const ParsedManifest& m,
                                               const std::string& sep, bool prefix_c) {
    const ArrayReader reader(root);
    require(reader.shape().size() == 3, "fetch requires a 3D ZYX array");
    Shape first{}, last{};
    std::size_t count = 1;
    for (std::size_t i = 0; i < 3; ++i) {
        require(m.hi[i] <= reader.shape()[i], "fetch crop outside array");
        first[i] = m.lo[i] / reader.chunks()[i];
        last[i] = 1 + (m.hi[i] - 1) / reader.chunks()[i];
        require(last[i] - first[i] <= m.pins.size() / count, "incomplete chunk inventory");
        count *= last[i] - first[i];
    }
    require(count == m.pins.size(), "unexpected chunk inventory");
    std::set<std::string> inventory{m.meta_name, "FETCH.json"};
    if (prefix_c && sep == "/") inventory.insert("c");
    for (auto z = first[0]; z < last[0]; ++z)
        for (auto y = first[1]; y < last[1]; ++y) {
            const std::string pfx_c = prefix_c ? ("c" + sep) : std::string{};
            const auto z_part = pfx_c + std::to_string(z);
            const auto prefix = z_part + sep + std::to_string(y);
            if (sep == "/") {
                inventory.insert(z_part);
                inventory.insert(prefix);
            }
            for (auto x = first[2]; x < last[2]; ++x) {
                const auto name = prefix + sep + std::to_string(x);
                require(m.pins.contains(name), "missing expected chunk digest");
                inventory.insert(name);
            }
        }
    return inventory;
}

void parse_manifest_encoding(const Json& meta, bool is_v3, std::string& sep, bool& prefix_c) {
    if (!is_v3) {
        prefix_c = false;
        sep = meta.has("dimension_separator") ? meta.at("dimension_separator").str() : ".";
        require(sep == "." || sep == "/", "invalid Zarr dimension_separator");
        return;
    }
    require(meta.at("zarr_format").integer() == 3 && meta.at("node_type").str() == "array",
            "expected Zarr v3 array metadata");
    const auto& enc = meta.at("chunk_key_encoding");
    const std::string enc_name = enc.at("name").str();
    require(enc_name == "default" || enc_name == "v2", "unsupported Zarr v3 chunk_key_encoding");
    prefix_c = (enc_name == "default");
    sep = (enc.has("configuration") && enc.at("configuration").has("separator"))
              ? enc.at("configuration").at("separator").str()
              : (prefix_c ? "/" : ".");
    require(sep == "." || sep == "/", "invalid Zarr v3 chunk separator");
}

void ensure_chunk_parents(const Path& root, const std::string& rel_name, bool existing,
                          std::set<Path>* touched = nullptr, bool sync_each = true) {
    const Path rel_parent = Path(rel_name).parent_path();
    if (rel_parent.empty()) return;
    Path cur = root;
    for (const auto& part : rel_parent) {
        cur /= part;
        if (!existing) {
            ensure_directory(cur, sync_each);
            if (touched) touched->insert(cur);
        } else {
            require(fs::is_directory(fs::symlink_status(cur)), "invalid cached Zarr path");
        }
    }
}

} // namespace

void detail::stage_zarr(const Path& manifest, const Path& output, const Transport& transport) {
    const auto m = parse_manifest(manifest);
    auto budget = m.budget;

    require(output.has_filename() && output.filename() != "." && output.filename() != ".."
            && output.native().find('\0') == std::string::npos, "invalid output directory");
    const auto target = fs::absolute(output);
    const auto parent = target.parent_path();
    const auto status = fs::symlink_status(target);
    const bool existing = fs::exists(status);
    require(!existing || fs::is_directory(status), "destination must be a directory");
    const auto cache = parent / (".wf-fetch-" + sha256(m.receipt));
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
        auto bytes = cached ? contents(path, limit) : transport(m.url + name, limit);
        require(!bytes.empty() && bytes.size() <= limit, "fetched object outside budget");
        if (sha256(bytes) != digest) throw std::runtime_error("SHA-256 mismatch for " + name);
        if (!cached) publish(cache, path, bytes);
        budget -= bytes.size();
    };
    get(m.meta_name, m.meta_sha, metadata_limit);
    const auto meta = parse_json(contents(root / m.meta_name, metadata_limit));
    std::string sep;
    bool prefix_c = false;
    parse_manifest_encoding(meta, m.is_v3, sep, prefix_c);
    auto inventory = validate_chunk_inventory(root, m, sep, prefix_c);
    events::Stage watched("fetch");
    std::size_t done = 0;
    const std::size_t total = m.pins.size();
    const std::size_t step = std::max<std::size_t>(1, total / 20);
    for (const auto& [name, sha] : m.pins) {
        if (sep == "/") ensure_chunk_parents(root, name, existing);
        get(name, sha, chunk_limit);
        ++done;
        if (done % step == 0 || done == total) events::progress("fetch", done, total);
    }
    const auto record = root / "FETCH.json";
    if (!existing && !fs::exists(fs::symlink_status(record))) publish(cache, record, m.receipt);
    require(contents(record, 16 << 20) == m.receipt, "fetch receipt mismatch");
    verify_inventory(root, std::move(inventory));
    if (!existing) {
        install(root, target);
        std::error_code ignored;
        fs::remove(cache, ignored);
    }
    events::log_info("fetch", "Zarr fetch verified and installed",
                     R"({"chunks":)" + std::to_string(total) +
                     R"(,"bytes":)" + std::to_string(m.budget - budget) +
                     R"(,"output":)" + quote_json(target.string()) + "}");
    watched.done("ok");
}

void detail::stage_zarr_batch(const Path& manifest, const Path& output, const BatchTransport& transport) {
    const auto m = parse_manifest(manifest);
    std::atomic<std::size_t> remaining_budget{m.budget};

    require(output.has_filename() && output.filename() != "." && output.filename() != ".."
            && output.native().find('\0') == std::string::npos, "invalid output directory");
    const auto target = fs::absolute(output);
    const auto parent = target.parent_path();
    const auto status = fs::symlink_status(target);
    const bool existing = fs::exists(status);
    require(!existing || fs::is_directory(status), "destination must be a directory");
    const auto cache = parent / (".wf-fetch-" + sha256(m.receipt));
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

    // 1. Fetch or verify metadata (.zarray or zarr.json) first so inventory is validated before any chunk request (VOL-007).
    {
        const auto zpath = root / m.meta_name;
        const std::size_t zlimit = std::min(metadata_limit, remaining_budget.load(std::memory_order_acquire));
        require(zlimit > 0, "fetch exceeds byte budget");
        const bool cached = fs::exists(fs::symlink_status(zpath));
        if (!cached) require(!existing && bool(transport), "missing object in local Zarr cache");
        std::string bytes;
        if (cached) {
            bytes = contents(zpath, zlimit);
        } else {
            bool got = false;
            transport({{m.meta_name, m.url + m.meta_name, zlimit}}, [&](const std::string& key, std::string&& data) {
                require(key == m.meta_name && !got, "unexpected metadata batch response");
                bytes = std::move(data);
                got = true;
            });
            require(got, "missing Zarr metadata response");
        }
        require(!bytes.empty() && bytes.size() <= zlimit, "fetched object outside budget");
        if (sha256(bytes) != m.meta_sha) throw std::runtime_error("SHA-256 mismatch for " + m.meta_name);
        require(deduct_budget(remaining_budget, bytes.size()), "fetch exceeds byte budget");
        if (!cached) publish(cache, zpath, bytes);
    }

    const auto meta = parse_json(contents(root / m.meta_name, metadata_limit));
    std::string sep;
    bool prefix_c = false;
    parse_manifest_encoding(meta, m.is_v3, sep, prefix_c);
    auto inventory = validate_chunk_inventory(root, m, sep, prefix_c);

    // 2. Pre-create or validate slash-separated parent directories once (avoiding O(N) dir fsyncs).
    std::set<Path> touched_dirs;
    if (!existing) touched_dirs.insert(root);
    if (sep == "/") {
        for (const auto& [name, sha] : m.pins) {
            (void)sha;
            ensure_chunk_parents(root, name, existing, &touched_dirs, false);
        }
    }

    // 3. Partition cached vs missing chunks.
    struct Item {
        std::string name;
        std::string sha;
    };
    std::vector<Item> cached_items;
    std::vector<Item> missing_items;
    cached_items.reserve(m.pins.size());
    for (const auto& [name, sha] : m.pins) {
        if (fs::exists(fs::symlink_status(root / name))) cached_items.push_back({name, sha});
        else missing_items.push_back({name, sha});
    }
    events::Stage watched("fetch");
    events::log_info("fetch", "staging pinned Zarr chunks",
                     R"({"chunks_total":)" + std::to_string(m.pins.size()) +
                     R"(,"cached":)" + std::to_string(cached_items.size()) +
                     R"(,"missing":)" + std::to_string(missing_items.size()) +
                     R"(,"budget_bytes":)" + std::to_string(m.budget) +
                     R"(,"existing":)" + (existing ? "true" : "false") + "}");
    if (!missing_items.empty()) {
        require(!existing && bool(transport), "missing object in local Zarr cache");
    }

    // 4. Verify all cached chunks in parallel across I/O threads with atomic byte accounting.
    std::atomic<std::size_t> completed_chunks{0};
    const std::size_t total_chunks = m.pins.size();
    const std::size_t progress_step = std::max<std::size_t>(1, total_chunks / 20);
    const std::size_t workers = io_worker_count();
    if (!cached_items.empty()) {
        std::atomic<std::size_t> next_idx{0};
        std::atomic<bool> failed{false};
        std::mutex err_mu;
        std::exception_ptr first_error;
        const std::size_t nthreads = std::min(workers, cached_items.size());
        std::vector<std::thread> pool;
        pool.reserve(nthreads);
        struct CacheJoiner {
            std::atomic<bool>& f;
            std::vector<std::thread>& p;
            ~CacheJoiner() {
                f.store(true, std::memory_order_release);
                for (auto& th : p) if (th.joinable()) th.join();
            }
        } joiner{failed, pool};
        for (std::size_t t = 0; t < nthreads; ++t) {
            pool.emplace_back([&]() {
                try {
                    for (;;) {
                        if (failed.load(std::memory_order_acquire)) break;
                        const std::size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= cached_items.size()) break;
                        const auto& it = cached_items[idx];
                        const std::size_t avail = remaining_budget.load(std::memory_order_acquire);
                        const std::size_t lim = std::min(chunk_limit, avail);
                        require(lim > 0, "fetch exceeds byte budget");
                        auto bytes = contents(root / it.name, lim);
                        require(!bytes.empty() && bytes.size() <= lim, "fetched object outside budget");
                        if (sha256(bytes) != it.sha) throw std::runtime_error("SHA-256 mismatch for " + it.name);
                        require(deduct_budget(remaining_budget, bytes.size()), "fetch exceeds byte budget");
                        const auto done_now = completed_chunks.fetch_add(1, std::memory_order_relaxed) + 1;
                        if (done_now % progress_step == 0 || done_now == total_chunks)
                            events::progress("fetch", done_now, total_chunks);
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!first_error) first_error = std::current_exception();
                    failed.store(true, std::memory_order_release);
                }
            });
        }
        for (auto& th : pool) th.join();
        if (first_error) std::rethrow_exception(first_error);
    }

    // 5. Concurrently download missing chunks and pipeline SHA-256 + disk publish on worker threads.
    if (!missing_items.empty()) {
        const std::size_t rem_start = remaining_budget.load(std::memory_order_acquire);
        require(rem_start > 0, "fetch exceeds byte budget");
        std::vector<FetchRequest> requests;
        requests.reserve(missing_items.size());
        std::map<std::string, std::string> expected;
        for (const auto& it : missing_items) {
            requests.push_back({it.name, m.url + it.name, std::min(chunk_limit, rem_start)});
            expected.emplace(it.name, it.sha);
        }

        struct WorkItem {
            std::string name;
            std::string sha;
            std::string bytes;
        };
        const std::size_t nthreads = std::min(workers, missing_items.size());
        const std::size_t max_queue = std::max<std::size_t>(nthreads * 4, 32);
        std::mutex q_mu;
        std::condition_variable cv_not_empty, cv_not_full;
        std::deque<WorkItem> queue;
        std::set<std::string> delivered;
        bool producer_done = false;
        bool failed = false;  // Guarded by q_mu to prevent lost wakeups on cv_not_full/cv_not_empty.
        std::mutex err_mu;
        std::exception_ptr first_error;

        auto record_error = [&](std::exception_ptr ep) {
            {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!first_error) first_error = std::move(ep);
            }
            {
                std::lock_guard<std::mutex> lk(q_mu);
                failed = true;
            }
            cv_not_full.notify_all();
            cv_not_empty.notify_all();
        };

        std::vector<std::thread> pool;
        pool.reserve(nthreads);
        struct WorkerJoiner {
            std::mutex& mu;
            bool& f;
            bool& done;
            std::condition_variable& not_empty;
            std::condition_variable& not_full;
            std::vector<std::thread>& p;
            ~WorkerJoiner() {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    done = true;
                    f = true;
                }
                not_empty.notify_all();
                not_full.notify_all();
                for (auto& th : p) if (th.joinable()) th.join();
            }
        } joiner{q_mu, failed, producer_done, cv_not_empty, cv_not_full, pool};

        for (std::size_t t = 0; t < nthreads; ++t) {
            pool.emplace_back([&]() {
                try {
                    for (;;) {
                        WorkItem wi;
                        {
                            std::unique_lock<std::mutex> lk(q_mu);
                            cv_not_empty.wait(lk, [&]() {
                                return !queue.empty() || producer_done || failed;
                            });
                            if (failed) break;
                            if (queue.empty()) break;
                            wi = std::move(queue.front());
                            queue.pop_front();
                        }
                        cv_not_full.notify_one();
                        if (sha256(wi.bytes) != wi.sha) throw std::runtime_error("SHA-256 mismatch for " + wi.name);
                        publish(cache, root / wi.name, wi.bytes, false);
                        const auto done_now = completed_chunks.fetch_add(1, std::memory_order_relaxed) + 1;
                        if (done_now % progress_step == 0 || done_now == total_chunks)
                            events::progress("fetch", done_now, total_chunks);
                    }
                } catch (...) {
                    record_error(std::current_exception());
                }
            });
        }

        try {
            transport(requests, [&](const std::string& key, std::string&& bytes) {
                const auto it = expected.find(key);
                require(it != expected.end(), "unexpected object key in batch response");
                require(!bytes.empty() && bytes.size() <= chunk_limit, "fetched object outside budget");
                require(deduct_budget(remaining_budget, bytes.size()), "fetch exceeds byte budget");
                std::unique_lock<std::mutex> lk(q_mu);
                cv_not_full.wait(lk, [&]() {
                    return queue.size() < max_queue || failed;
                });
                if (failed) {
                    lk.unlock();
                    std::lock_guard<std::mutex> elk(err_mu);
                    if (first_error) std::rethrow_exception(first_error);
                    throw std::runtime_error("batch worker failed");
                }
                require(delivered.insert(key).second, "duplicate object key in batch response");
                queue.push_back({key, it->second, std::move(bytes)});
                lk.unlock();
                cv_not_empty.notify_one();
            });
        } catch (...) {
            record_error(std::current_exception());
        }

        {
            std::lock_guard<std::mutex> lk(q_mu);
            producer_done = true;
        }
        cv_not_empty.notify_all();
        for (auto& th : pool) th.join();
        if (first_error) std::rethrow_exception(first_error);
        require(delivered.size() == missing_items.size(), "incomplete batch download");
    }

    // 6. Batch-fsync all touched directories once before writing FETCH.json and atomic install.
    if (!existing) {
        for (const auto& dir : touched_dirs) sync(dir);
    }
    const auto record = root / "FETCH.json";
    if (!existing && !fs::exists(fs::symlink_status(record))) publish(cache, record, m.receipt);
    require(contents(record, 16 << 20) == m.receipt, "fetch receipt mismatch");
    verify_inventory(root, std::move(inventory));
    if (!existing) {
        install(root, target);
        std::error_code ignored;
        fs::remove(cache, ignored);
    }
    const std::size_t used_bytes = m.budget - remaining_budget.load(std::memory_order_acquire);
    events::log_info("fetch", "Zarr fetch verified and installed",
                     R"({"chunks":)" + std::to_string(total_chunks) +
                     R"(,"bytes":)" + std::to_string(used_bytes) +
                     R"(,"output":)" + quote_json(target.string()) + "}");
    watched.done("ok");
}

void fetch_zarr(const Path& manifest, const Path& output, bool online) {
    if (!online) return detail::stage_zarr_batch(manifest, output, {});
#if defined(WF_CURL) && WF_CURL
    detail::stage_zarr_batch(manifest, output, download_batch);
#else
    throw std::runtime_error("online fetching requires the optional libcurl build");
#endif
}

namespace {

constexpr std::string_view hf_origin = "https://huggingface.co/datasets/";

std::string canonical_remote_zarr_url(std::string_view url, bool& is_hf) {
    while (!url.empty() && url.back() == '/') url.remove_suffix(1);
    constexpr std::string_view safe = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-";
    if (url.starts_with(bucket) || url.starts_with(origin)) {
        is_hf = false;
        return base_url(url);
    }
    if (url.starts_with(hf_origin)) {
        is_hf = true;
        std::string_view tail = url.substr(hf_origin.size());
        require(!tail.empty() && tail.size() <= 2048, "invalid HuggingFace Zarr URL");
        std::vector<std::string_view> parts;
        auto cur = tail;
        while (!cur.empty()) {
            const auto slash = cur.find('/');
            const auto part = cur.substr(0, slash);
            require(!part.empty() && part != "." && part != ".." && part.size() <= 255 &&
                    part.find_first_not_of(safe) == std::string_view::npos,
                    "invalid HuggingFace Zarr URL path segment");
            parts.push_back(part);
            if (slash == std::string_view::npos) break;
            cur.remove_prefix(slash + 1);
        }
        // Require <owner>/<repo>/resolve/<rev>/<path...>
        require(parts.size() >= 5 && parts[2] == "resolve",
                "HuggingFace Zarr URL must follow https://huggingface.co/datasets/<owner>/<repo>/resolve/<rev>/<path>");
        return std::string(hf_origin) + std::string(tail) + "/";
    }
    // Strictly scoped loopback-only HTTP exception for local integration tests.
    constexpr std::string_view loopback_prefix = "http://127.0.0.1:";
    if (loopback_http_test_enabled() && url.starts_with(loopback_prefix)) {
        is_hf = false;
        const std::string_view rest = url.substr(loopback_prefix.size());
        require(rest.find_first_of("?#@ \t\r\n") == std::string_view::npos,
                "remote Zarr URL must not contain credentials, query, or fragment");
        const auto slash = rest.find('/');
        const std::string_view port_str = rest.substr(0, slash);
        unsigned port = 0;
        const auto [ptr, ec] = std::from_chars(port_str.data(), port_str.data() + port_str.size(), port);
        require(!port_str.empty() && ec == std::errc{} && ptr == port_str.data() + port_str.size() &&
                port >= 1 && port <= 65535, "invalid loopback test Zarr URL port");
        const std::string_view path = (slash == std::string_view::npos) ? std::string_view{} : rest.substr(slash + 1);
        require(path.size() <= 2048, "invalid remote Zarr URL path");
        auto cur = path;
        while (!cur.empty()) {
            const auto seg_slash = cur.find('/');
            const auto part = cur.substr(0, seg_slash);
            require(!part.empty() && part != "." && part != ".." && part.size() <= 255 &&
                    part.find_first_not_of(safe) == std::string_view::npos,
                    "invalid remote Zarr URL path segment");
            if (seg_slash == std::string_view::npos) break;
            cur.remove_prefix(seg_slash + 1);
        }
        std::string out = std::string(loopback_prefix) + std::string(port_str) + "/";
        if (!path.empty()) out += std::string(path) + "/";
        return out;
    }
    throw std::invalid_argument(
        "remote Zarr URL must target Vesuvius S3 or HuggingFace datasets /resolve/");
}

void ensure_nested_dirs(const Path& root, const Path& rel_file, std::set<Path>& touched) {
    const Path rel_parent = rel_file.parent_path();
    if (rel_parent.empty()) return;
    Path cur = root;
    for (const auto& part : rel_parent) {
        cur /= part;
        if (fs::exists(fs::symlink_status(cur))) {
            require(fs::is_directory(fs::symlink_status(cur)), "expected directory in Zarr cache");
        } else {
            ensure_directory(cur, false);
            touched.insert(cur.parent_path());
            touched.insert(cur);
        }
    }
}

std::uint32_t crc32c_bytes(const unsigned char* data, std::size_t n) {
    static constexpr auto table = [] {
        std::array<std::uint32_t, 256> entries{};
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t crc = i;
            for (int j = 0; j < 8; ++j) crc = (crc >> 1) ^ ((crc & 1u) ? 0x82f63b78u : 0u);
            entries[i] = crc;
        }
        return entries;
    }();
    std::uint32_t crc = 0xffffffffu;
    for (std::size_t i = 0; i < n; ++i) crc = table[(crc ^ data[i]) & 255u] ^ (crc >> 8);
    return ~crc;
}

std::uint64_t read_le64(const unsigned char* p) {
    std::uint64_t v = 0;
    for (unsigned i = 0; i < 8; ++i) v |= static_cast<std::uint64_t>(p[i]) << (8u * i);
    return v;
}

} // namespace

struct ZarrCache::Impl {
    RemoteZarrOptions opt;
#if defined(WF_CURL) && WF_CURL
    CurlMultiPool multi_pool;
#endif
    detail::RedirectCache redirect_cache;
    detail::StatusBatchTransport transport;
    std::string canonical_url;
    bool is_hf = false;
    Path local_root;
    Path staging_dir;
    Path absent_root;
    Path shard_idx_root;
    std::string format; // "v2" or "v3"
    std::string meta_filename;
    std::string meta_sha256;
    std::string local_meta_sha256;
    std::vector<std::size_t> shape;
    std::vector<std::size_t> chunks;
    std::string separator = "/";
    bool prefix_c = false;
    bool has_fill = false;
    bool byte_compatible = false;
    bool sharded = false;
    std::array<std::size_t, 3> chunks_per_shard{1, 1, 1};
    std::size_t total_inner_chunks = 0;
    std::size_t shard_index_bytes = 0;
    bool shard_index_at_end = true;
    bool shard_index_crc32c = false;
    static constexpr std::size_t max_shard_idx_cache_bytes = 32u << 20;
    struct ShardIdxCacheEntry {
        std::string key;
        FileStatSig sig{};
        std::shared_ptr<const std::string> bytes;
    };
    using ShardIdxLruList = std::list<ShardIdxCacheEntry>;

    std::mutex shard_idx_mu;
    std::condition_variable shard_idx_cv;
    std::unordered_set<std::string> shard_idx_in_flight;
    std::uint64_t shard_idx_publish_seq_ = 0;
    ShardIdxLruList shard_idx_lru_; // front = oldest (LRU), back = newest (MRU)
    std::unordered_map<std::string, ShardIdxLruList::iterator> shard_idx_cache_;
    std::size_t shard_idx_cache_bytes_ = 0;
    std::unique_ptr<ArrayReader> byte_reader;

    struct LruEntry {
        std::string key;
        Path path;
        std::size_t bytes = 0;
    };
    using LruList = std::list<LruEntry>;
    struct EvictVictim {
        std::string key;
        Path path;
        std::size_t bytes = 0;
    };

    mutable std::mutex io_mu;
    std::condition_variable io_cv;
    std::unordered_set<std::string> in_flight;
    std::uint64_t publish_seq_ = 0;
    std::unordered_map<std::string, std::size_t> active_pins;
    LruList lru_list_; // front = oldest (LRU), back = newest (MRU)
    std::unordered_map<std::string, LruList::iterator> lru_index_;
    std::size_t cached_bytes_ = 0;
    std::size_t chunks_hit = 0;
    std::size_t chunks_downloaded = 0;
    std::size_t chunks_absent = 0;
    std::size_t bytes_downloaded = 0;
    std::unordered_map<std::string, std::string> downloaded_hashes;
    bool eviction_pending = false;

    std::mutex pf_mu;
    std::thread pf_thread;

    struct ChunkCoord {
        std::size_t cz = 0, cy = 0, cx = 0;
        std::string key;
    };

    std::vector<ChunkCoord> coords_for_crop(Shape lo, Shape hi) const {
        for (std::size_t d = 0; d < 3; ++d) {
            require(lo[d] <= hi[d] && hi[d] <= shape[d], "remote Zarr crop out of bounds");
        }
        std::vector<ChunkCoord> out;
        if (lo[0] == hi[0] || lo[1] == hi[1] || lo[2] == hi[2]) return out;
        const std::size_t cz0 = lo[0] / chunks[0], cz1 = 1 + (hi[0] - 1) / chunks[0];
        const std::size_t cy0 = lo[1] / chunks[1], cy1 = 1 + (hi[1] - 1) / chunks[1];
        const std::size_t cx0 = lo[2] / chunks[2], cx1 = 1 + (hi[2] - 1) / chunks[2];
        out.reserve((cz1 - cz0) * (cy1 - cy0) * (cx1 - cx0));
        for (std::size_t cz = cz0; cz < cz1; ++cz)
            for (std::size_t cy = cy0; cy < cy1; ++cy)
                for (std::size_t cx = cx0; cx < cx1; ++cx) out.push_back({cz, cy, cx, chunk_key(cz, cy, cx)});
        return out;
    }

    std::vector<std::string> keys_for_crop(Shape lo, Shape hi) const {
        auto coords = coords_for_crop(lo, hi);
        std::vector<std::string> keys;
        keys.reserve(coords.size());
        for (auto& c : coords) keys.push_back(std::move(c.key));
        return keys;
    }

    std::string chunk_key(std::size_t cz, std::size_t cy, std::size_t cx) const {
        std::string key;
        if (prefix_c) {
            key = "c";
            key += separator;
        }
        key += std::to_string(cz);
        key += separator;
        key += std::to_string(cy);
        key += separator;
        key += std::to_string(cx);
        return key;
    }

    bool fetch_single_metadata(const std::string& filename, std::string& out_bytes, long& out_status) {
        if (filename == "zarr.json") {
            const Path remote_pin = local_root / ".remote_zarr.json";
            if (fs::exists(fs::symlink_status(remote_pin))) {
                out_bytes = contents(remote_pin, metadata_limit);
                out_status = 200;
                return true;
            }
        }
        const Path target = local_root / filename;
        if (fs::exists(fs::symlink_status(target))) {
            out_bytes = contents(target, metadata_limit);
            out_status = 200;
            return true;
        }
        if (!transport) return false;
        long got_status = 0;
        std::string got_bytes;
        transport({detail::FetchRequest{filename, canonical_url + filename, metadata_limit, {}}},
                  [&](const std::string&, detail::FetchResponse&& resp) {
                      got_status = resp.http_status;
                      got_bytes = std::move(resp.bytes);
                  });
        out_status = got_status;
        if (got_status == 200) {
            require(!got_bytes.empty() && got_bytes.size() <= metadata_limit, "invalid remote Zarr metadata size");
            out_bytes = std::move(got_bytes);
            return true;
        }
        return false;
    }

    void parse_and_pin_metadata(const std::string& filename, const std::string& raw) {
        const std::string digest = sha256(raw);
        if (!opt.metadata_sha256.empty()) {
            require(opt.metadata_sha256.size() == 64 &&
                    opt.metadata_sha256.find_first_not_of("0123456789abcdef") == std::string::npos,
                    "expected lowercase 64-hex metadata_sha256");
            require(digest == opt.metadata_sha256, "remote Zarr metadata SHA-256 mismatch");
        }
        const Json meta = parse_json(raw);
        std::string local_meta_raw = raw;
        if (filename == "zarr.json") {
            require(meta.at("zarr_format").integer() == 3 && meta.at("node_type").str() == "array",
                    "expected Zarr v3 array metadata");
            const auto& sh = meta.at("shape").array();
            require(sh.size() == 3, "remote Zarr cache requires rank-3 ZYX array");
            shape = {sh[0].size_value(), sh[1].size_value(), sh[2].size_value()};
            const auto& ch = meta.at("chunk_grid").at("configuration").at("chunk_shape").array();
            require(ch.size() == 3, "remote Zarr chunk_shape must be rank-3");
            chunks = {ch[0].size_value(), ch[1].size_value(), ch[2].size_value()};
            const auto& enc = meta.at("chunk_key_encoding");
            prefix_c = (enc.at("name").str() == "default");
            require(prefix_c || enc.at("name").str() == "v2", "unsupported Zarr v3 chunk_key_encoding");
            separator = (enc.has("configuration") && enc.at("configuration").has("separator"))
                            ? enc.at("configuration").at("separator").str()
                            : (prefix_c ? "/" : ".");
            require(separator == "/" || separator == ".", "invalid Zarr chunk separator");
            has_fill = meta.has("fill_value");
            format = "v3";

            const auto& codecs = meta.at("codecs").array();
            const Json::List* effective_codecs = &codecs;
            if (codecs.size() == 1 && codecs[0].at("name").str() == "sharding_indexed") {
                const auto& scfg = codecs[0].at("configuration");
                for (const auto& [k, v] : scfg.object()) {
                    (void)v;
                    require(k == "chunk_shape" || k == "codecs" || k == "index_codecs" || k == "index_location",
                            "unsupported sharding_indexed configuration key");
                }
                const auto& ich = scfg.at("chunk_shape").array();
                require(ich.size() == 3, "sharding_indexed inner chunk_shape must be rank-3");
                std::vector<std::size_t> inner_chunks{ich[0].size_value(), ich[1].size_value(), ich[2].size_value()};
                std::size_t total = 1;
                for (std::size_t d = 0; d < 3; ++d) {
                    require(inner_chunks[d] > 0 && chunks[d] >= inner_chunks[d] &&
                            chunks[d] % inner_chunks[d] == 0,
                            "sharding_indexed shard_shape must be a positive multiple of inner chunk_shape");
                    chunks_per_shard[d] = chunks[d] / inner_chunks[d];
                    require(chunks_per_shard[d] <= 65536 / total, "too many inner chunks per Zarr shard");
                    total *= chunks_per_shard[d];
                }
                const std::string iloc = scfg.has("index_location") ? scfg.at("index_location").str() : "end";
                require(iloc == "end" || iloc == "start", "unsupported sharding_indexed index_location");
                shard_index_at_end = (iloc == "end");
                const auto& icodecs = scfg.at("index_codecs").array();
                require(!icodecs.empty() && icodecs.size() <= 2 && icodecs[0].at("name").str() == "bytes",
                        "unsupported sharding_indexed index_codecs");
                require(icodecs[0].has("configuration") && icodecs[0].at("configuration").has("endian") &&
                        icodecs[0].at("configuration").at("endian").str() == "little",
                        "sharding_indexed index must declare little-endian bytes codec");
                shard_index_crc32c = false;
                if (icodecs.size() == 2) {
                    require(icodecs[1].at("name").str() == "crc32c", "unsupported sharding_indexed index checksum");
                    shard_index_crc32c = true;
                }
                sharded = true;
                total_inner_chunks = total;
                shard_index_bytes = total * 16u + (shard_index_crc32c ? 4u : 0u);
                chunks = inner_chunks;
                effective_codecs = &scfg.at("codecs").array();

                // Materialize an equivalent unsharded local zarr.json at inner-chunk granularity so
                // native ArrayReader/load_crop/LRU/PinGuard/.absent work unchanged per inner chunk!
                Json::Object local_obj = meta.object();
                Json::Object cg_obj = local_obj.at("chunk_grid").object();
                Json::Object cg_cfg = cg_obj.at("configuration").object();
                cg_cfg["chunk_shape"] = Json(Json::List{
                    Json(Json::Number{std::to_string(inner_chunks[0])}),
                    Json(Json::Number{std::to_string(inner_chunks[1])}),
                    Json(Json::Number{std::to_string(inner_chunks[2])})});
                cg_obj["configuration"] = Json(std::move(cg_cfg));
                local_obj["chunk_grid"] = Json(std::move(cg_obj));
                local_obj["codecs"] = scfg.at("codecs");
                local_meta_raw = Json(std::move(local_obj)).dump() + "\n";
                shard_idx_root = local_root / ".shard_idx";
                ensure_directory(shard_idx_root, false);
                ensure_directory(shard_idx_root / ".absent", false);
            }

            byte_compatible = meta.has("data_type") && meta.at("data_type").str() == "uint8";
            if (byte_compatible) {
                for (const auto& c : *effective_codecs) {
                    if (c.has("name") && c.at("name").str() == "transpose") {
                        byte_compatible = false;
                        break;
                    }
                }
            }
        } else {
            require(meta.at("zarr_format").integer() == 2, "expected Zarr v2 metadata");
            const auto& sh = meta.at("shape").array();
            require(sh.size() == 3, "remote Zarr cache requires rank-3 ZYX array");
            shape = {sh[0].size_value(), sh[1].size_value(), sh[2].size_value()};
            const auto& ch = meta.at("chunks").array();
            require(ch.size() == 3, "remote Zarr chunks must be rank-3");
            chunks = {ch[0].size_value(), ch[1].size_value(), ch[2].size_value()};
            prefix_c = false;
            separator = meta.has("dimension_separator") ? meta.at("dimension_separator").str() : ".";
            require(separator == "/" || separator == ".", "invalid Zarr chunk separator");
            has_fill = !meta.has("fill_value") || meta.at("fill_value").is_null() ||
                       meta.at("fill_value").is_number() || meta.at("fill_value").is_bool() ||
                       (meta.at("fill_value").is_string() &&
                        (meta.at("fill_value").str() == "NaN" ||
                         meta.at("fill_value").str() == "Infinity" ||
                         meta.at("fill_value").str() == "-Infinity"));
            format = "v2";
            const std::string dt = meta.has("dtype") ? meta.at("dtype").str() : std::string{};
            const std::string ord = meta.has("order") ? meta.at("order").str() : std::string("C");
            byte_compatible = (dt == "|u1" || dt == "u1") && ord == "C";
        }
        for (std::size_t d = 0; d < 3; ++d) {
            require(shape[d] > 0 && chunks[d] > 0, "remote Zarr dimensions must be positive");
        }
        meta_filename = sharded ? ".remote_zarr.json" : filename;
        meta_sha256 = digest;
        local_meta_sha256 = sha256(local_meta_raw);
        const Path target = local_root / filename;
        const Path pin_target = local_root / meta_filename;
        const bool newly_published_pin = !fs::exists(fs::symlink_status(pin_target));
        const bool newly_published_target = !fs::exists(fs::symlink_status(target));
        if (sharded && newly_published_pin) {
            publish_replace(staging_dir, pin_target, raw, true);
        }
        if (newly_published_target) {
            publish_replace(staging_dir, target, local_meta_raw, true);
        } else {
            require(sha256(contents(target, metadata_limit)) == local_meta_sha256,
                    "materialized cached Zarr metadata mismatch");
        }
        // Validate full codec / dtype support through native ArrayReader; clean up on failure.
        try {
            byte_reader = std::make_unique<ArrayReader>(local_root);
            require(byte_reader->shape() == shape, "cached Zarr metadata failed native validation");
        } catch (...) {
            byte_reader.reset();
            if (newly_published_target) (void)::unlink(target.c_str());
            if (sharded && newly_published_pin) (void)::unlink(pin_target.c_str());
            throw;
        }
    }

    void init() {
        require(!opt.cache_dir.empty(), "remote Zarr cache requires cache_dir");
        require(opt.format == "auto" || opt.format == "v2" || opt.format == "v3",
                "remote Zarr format must be auto, v2, or v3");
        canonical_url = canonical_remote_zarr_url(opt.url, is_hf);
        fs::create_directories(opt.cache_dir);
        const std::string url_key = sha256(canonical_url).substr(0, 32);
        local_root = fs::canonical(opt.cache_dir) / url_key;
        ensure_directory(local_root, false);
        staging_dir = local_root / ".staging";
        absent_root = local_root / ".absent";
        ensure_directory(staging_dir, false);
        ensure_directory(absent_root, false);

        std::string raw;
        long st = 0;
        if (opt.format == "v3") {
            require(fetch_single_metadata("zarr.json", raw, st), "remote Zarr v3 metadata zarr.json unavailable");
            parse_and_pin_metadata("zarr.json", raw);
        } else if (opt.format == "v2") {
            require(fetch_single_metadata(".zarray", raw, st), "remote Zarr v2 metadata .zarray unavailable");
            parse_and_pin_metadata(".zarray", raw);
        } else {
            if (fs::exists(fs::symlink_status(local_root / "zarr.json"))) {
                require(fetch_single_metadata("zarr.json", raw, st), "cannot read cached zarr.json");
                parse_and_pin_metadata("zarr.json", raw);
            } else if (fs::exists(fs::symlink_status(local_root / ".zarray"))) {
                require(fetch_single_metadata(".zarray", raw, st), "cannot read cached .zarray");
                parse_and_pin_metadata(".zarray", raw);
            } else if (fetch_single_metadata("zarr.json", raw, st)) {
                parse_and_pin_metadata("zarr.json", raw);
            } else if (st == 404 && fetch_single_metadata(".zarray", raw, st)) {
                parse_and_pin_metadata(".zarray", raw);
            } else {
                throw std::runtime_error("remote Zarr metadata (zarr.json / .zarray) unavailable (online=" +
                                         std::string(opt.online ? "true" : "false") + ")");
            }
        }
        if (opt.max_cache_bytes > 0) {
            seed_lru_index();
        }
    }

    void seed_lru_index() {
        if (opt.max_cache_bytes == 0) return;
        struct DiskEntry {
            std::int64_t mtime_ns = 0;
            std::size_t bytes = 0;
            Path path;
            std::string rel;
        };
        std::vector<DiskEntry> entries;
        std::error_code ec;
        for (auto it = fs::recursive_directory_iterator(local_root, fs::directory_options::none, ec);
             !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
            std::error_code st_ec;
            const auto st_type = it->symlink_status(st_ec).type();
            if (st_ec || st_type == fs::file_type::symlink) {
                if (st_type == fs::file_type::symlink) it.disable_recursion_pending();
                continue;
            }
            const Path rel = it->path().lexically_relative(local_root);
            if (rel.empty()) continue;
            const std::string top = rel.begin()->string();
            if (top == ".staging" || top == ".absent" || top == ".shard_idx" || top == ".pins" ||
                top == ".remote_zarr.json" || top == "zarr.json" || top == ".zarray") {
                if (st_type == fs::file_type::directory) it.disable_recursion_pending();
                continue;
            }
            if (st_type != fs::file_type::regular) continue;
            struct stat st{};
            if (::lstat(it->path().c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) continue;
            const std::size_t sz = static_cast<std::size_t>(st.st_size);
            const std::int64_t ts = stat_mtime_ns(st);
            entries.push_back({ts, sz, it->path(), rel.generic_string()});
        }
        std::sort(entries.begin(), entries.end(),
                  [](const DiskEntry& a, const DiskEntry& b) { return a.mtime_ns < b.mtime_ns; });
        lru_list_.clear();
        lru_index_.clear();
        lru_index_.reserve(entries.size());
        cached_bytes_ = 0;
        for (auto& e : entries) {
            lru_list_.push_back(LruEntry{e.rel, std::move(e.path), e.bytes});
            lru_index_.emplace(std::move(e.rel), std::prev(lru_list_.end()));
            cached_bytes_ += e.bytes;
        }
    }

    void touch_lru_locked(const std::string& key, std::size_t size, bool is_reg) {
        if (opt.max_cache_bytes == 0) return;
        auto it = lru_index_.find(key);
        if (it != lru_index_.end()) {
            lru_list_.splice(lru_list_.end(), lru_list_, it->second);
            return;
        }
        if (is_reg) {
            lru_list_.push_back(LruEntry{key, local_root / Path(key), size});
            lru_index_.emplace(key, std::prev(lru_list_.end()));
            cached_bytes_ += size;
        }
    }

    void erase_lru_locked(const std::string& key) {
        auto it = lru_index_.find(key);
        if (it == lru_index_.end()) return;
        const std::size_t sz = it->second->bytes;
        cached_bytes_ = (cached_bytes_ >= sz) ? (cached_bytes_ - sz) : 0;
        lru_list_.erase(it->second);
        lru_index_.erase(it);
    }

    void record_downloaded_locked(const std::string& key, const Path& path, std::size_t bytes) {
        if (opt.max_cache_bytes == 0) return;
        auto it = lru_index_.find(key);
        if (it != lru_index_.end()) {
            const std::size_t old_bytes = it->second->bytes;
            cached_bytes_ = (cached_bytes_ >= old_bytes) ? (cached_bytes_ - old_bytes) : 0;
            it->second->bytes = bytes;
            it->second->path = path;
            cached_bytes_ += bytes;
            lru_list_.splice(lru_list_.end(), lru_list_, it->second);
        } else {
            lru_list_.push_back(LruEntry{key, path, bytes});
            lru_index_.emplace(key, std::prev(lru_list_.end()));
            cached_bytes_ += bytes;
        }
    }

    std::vector<EvictVictim> select_eviction_victims_locked() {
        std::vector<EvictVictim> victims;
        if (opt.max_cache_bytes == 0 || cached_bytes_ <= opt.max_cache_bytes) return victims;
        for (auto it = lru_list_.begin(); it != lru_list_.end() && cached_bytes_ > opt.max_cache_bytes; ) {
            if (in_flight.contains(it->key) || active_pins.contains(it->key)) {
                ++it;
                continue;
            }
            in_flight.insert(it->key);
            EvictVictim v{std::move(it->key), std::move(it->path), it->bytes};
            cached_bytes_ = (cached_bytes_ >= v.bytes) ? (cached_bytes_ - v.bytes) : 0;
            lru_index_.erase(v.key);
            it = lru_list_.erase(it);
            victims.push_back(std::move(v));
        }
        return victims;
    }

    void unlink_victims(const std::vector<EvictVictim>& victims) {
        if (victims.empty()) return;
        struct EvictFlightGuard {
            std::mutex& mu;
            std::condition_variable& cv;
            std::unordered_set<std::string>& flight;
            std::uint64_t& seq;
            const std::vector<EvictVictim>& items;
            bool active = true;
            ~EvictFlightGuard() {
                if (!active) return;
                {
                    std::lock_guard<std::mutex> g(mu);
                    for (const auto& v : items) flight.erase(v.key);
                    ++seq;
                }
                cv.notify_all();
            }
        } evict_guard{io_mu, io_cv, in_flight, publish_seq_, victims, true};

        std::vector<EvictVictim> failed_still_present;
        for (const auto& v : victims) {
            if (::unlink(v.path.c_str()) != 0 && errno != ENOENT) {
                struct stat st{};
                if (::lstat(v.path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 0) {
                    failed_still_present.push_back(EvictVictim{v.key, v.path, static_cast<std::size_t>(st.st_size)});
                }
            }
        }
        {
            std::lock_guard<std::mutex> lk(io_mu);
            for (const auto& v : failed_still_present) {
                if (!lru_index_.contains(v.key)) {
                    lru_list_.push_front(LruEntry{v.key, v.path, v.bytes});
                    lru_index_.emplace(v.key, lru_list_.begin());
                    cached_bytes_ += v.bytes;
                }
            }
            for (const auto& v : victims) in_flight.erase(v.key);
            ++publish_seq_;
            evict_guard.active = false;
        }
        io_cv.notify_all();
    }

    void validate_shard_index_bytes(const std::string& bytes) const {
        require(bytes.size() == shard_index_bytes, "truncated or invalid remote Zarr shard index");
        if (shard_index_crc32c) {
            const auto* raw = reinterpret_cast<const unsigned char*>(bytes.data());
            const std::size_t payload = shard_index_bytes - 4u;
            std::uint32_t stored = 0;
            for (unsigned i = 0; i < 4; ++i)
                stored |= static_cast<std::uint32_t>(raw[payload + i]) << (8u * i);
            require(crc32c_bytes(raw, payload) == stored, "remote Zarr shard index CRC32C mismatch");
        }
    }

    void erase_shard_idx_cache_locked(const std::string& key) {
        const auto it = shard_idx_cache_.find(key);
        if (it == shard_idx_cache_.end()) return;
        const std::size_t sz = it->second->bytes ? it->second->bytes->size() : 0u;
        shard_idx_cache_bytes_ = (shard_idx_cache_bytes_ >= sz) ? (shard_idx_cache_bytes_ - sz) : 0u;
        shard_idx_lru_.erase(it->second);
        shard_idx_cache_.erase(it);
    }

    void put_shard_idx_cache_locked(const std::string& key, const FileStatSig& sig,
                                    std::shared_ptr<const std::string> bytes) {
        if (!bytes || bytes->size() > max_shard_idx_cache_bytes) {
            erase_shard_idx_cache_locked(key);
            return;
        }
        const std::size_t new_sz = bytes->size();
        const auto it = shard_idx_cache_.find(key);
        if (it != shard_idx_cache_.end()) {
            const std::size_t old_sz = it->second->bytes ? it->second->bytes->size() : 0u;
            shard_idx_cache_bytes_ = (shard_idx_cache_bytes_ >= old_sz) ? (shard_idx_cache_bytes_ - old_sz) : 0u;
            it->second->sig = sig;
            it->second->bytes = std::move(bytes);
            shard_idx_cache_bytes_ += new_sz;
            shard_idx_lru_.splice(shard_idx_lru_.end(), shard_idx_lru_, it->second);
        } else {
            shard_idx_lru_.push_back(ShardIdxCacheEntry{key, sig, std::move(bytes)});
            shard_idx_cache_.emplace(key, std::prev(shard_idx_lru_.end()));
            shard_idx_cache_bytes_ += new_sz;
        }
        while (shard_idx_cache_bytes_ > max_shard_idx_cache_bytes && !shard_idx_lru_.empty()) {
            const auto& front = shard_idx_lru_.front();
            const std::size_t old_sz = front.bytes ? front.bytes->size() : 0u;
            shard_idx_cache_bytes_ = (shard_idx_cache_bytes_ >= old_sz) ? (shard_idx_cache_bytes_ - old_sz) : 0u;
            shard_idx_cache_.erase(front.key);
            shard_idx_lru_.pop_front();
        }
    }

    std::shared_ptr<const std::string> load_shard_index(const std::string& sk) {
        const Path ip = shard_idx_root / Path(sk);
        const LstatInfo info = lstat_path(ip, "cannot stat cached remote Zarr shard index");
        if (!info.exists) {
            const Path ap = shard_idx_root / ".absent" / Path(sk);
            const LstatInfo ainfo = lstat_path(ap, "cannot stat absent remote Zarr shard index");
            require(ainfo.exists && ainfo.is_reg, "missing cached remote Zarr shard index");
            return nullptr;
        }
        if (info.is_reg) {
            std::lock_guard<std::mutex> lk(shard_idx_mu);
            const auto it = shard_idx_cache_.find(sk);
            if (it != shard_idx_cache_.end()) {
                if (it->second->sig == info.sig && it->second->bytes) {
                    shard_idx_lru_.splice(shard_idx_lru_.end(), shard_idx_lru_, it->second);
                    return it->second->bytes;
                }
                erase_shard_idx_cache_locked(sk);
            }
        }
        FileStatSig sig{};
        std::string idx_bytes = contents_with_sig(ip, shard_index_bytes, &sig);
        validate_shard_index_bytes(idx_bytes);
        auto ptr = std::make_shared<const std::string>(std::move(idx_bytes));
        {
            std::lock_guard<std::mutex> lk(shard_idx_mu);
            put_shard_idx_cache_locked(sk, sig, ptr);
        }
        return ptr;
    }

    void ensure_shard_indices(const std::set<std::string>& shard_keys) {
        if (shard_keys.empty()) return;
        const std::string idx_range = shard_index_at_end
            ? ("-" + std::to_string(shard_index_bytes))
            : ("0-" + std::to_string(shard_index_bytes - 1));
        const std::vector<std::string> all_keys(shard_keys.begin(), shard_keys.end());
        std::vector<detail::FetchRequest> needed;
        std::unordered_set<std::string> expected;
        {
            enum class ProbeState : std::uint8_t { Present, Absent, Missing };
            struct ProbeResult {
                std::size_t idx = 0;
                ProbeState state = ProbeState::Missing;
            };
            std::vector<std::size_t> to_probe;
            std::vector<std::size_t> waiting;
            std::vector<std::size_t> deferred_missing;
            std::vector<std::size_t> ready_missing;
            std::vector<ProbeResult> probes;
            to_probe.reserve(all_keys.size());
            probes.reserve(all_keys.size());

            std::unique_lock<std::mutex> lk(shard_idx_mu);
            for (std::size_t i = 0; i < all_keys.size(); ++i) {
                if (shard_idx_in_flight.contains(all_keys[i])) {
                    waiting.push_back(i);
                } else {
                    to_probe.push_back(i);
                }
            }
            std::uint64_t seq = shard_idx_publish_seq_;

            for (;;) {
                if (!to_probe.empty()) {
                    lk.unlock();
                    probes.clear();
                    for (const std::size_t idx : to_probe) {
                        const std::string& sk = all_keys[idx];
                        const LstatInfo info = lstat_path(shard_idx_root / Path(sk),
                                                          "cannot stat cached remote Zarr shard index");
                        if (info.exists) {
                            probes.push_back({idx, ProbeState::Present});
                        } else {
                            const LstatInfo ainfo = lstat_path(shard_idx_root / ".absent" / Path(sk),
                                                               "cannot stat absent remote Zarr shard index");
                            probes.push_back({idx, ainfo.exists ? ProbeState::Absent : ProbeState::Missing});
                        }
                    }
                    to_probe.clear();
                    lk.lock();

                    const bool seq_changed = (shard_idx_publish_seq_ != seq);
                    ready_missing.clear();
                    for (const auto& pr : probes) {
                        if (pr.state != ProbeState::Missing) continue;
                        const std::string& sk = all_keys[pr.idx];
                        if (shard_idx_in_flight.contains(sk)) {
                            waiting.push_back(pr.idx);
                        } else if (seq_changed) {
                            to_probe.push_back(pr.idx);
                        } else {
                            ready_missing.push_back(pr.idx);
                        }
                    }
                    if (!ready_missing.empty()) {
                        if (waiting.empty() && to_probe.empty() && deferred_missing.empty()) {
                            needed.reserve(ready_missing.size());
                            expected.reserve(ready_missing.size());
                            for (const std::size_t idx : ready_missing) {
                                const std::string& sk = all_keys[idx];
                                shard_idx_in_flight.insert(sk);
                                expected.insert(sk);
                                needed.push_back(detail::FetchRequest{sk, canonical_url + sk, shard_index_bytes, idx_range});
                            }
                            break;
                        }
                        deferred_missing.insert(deferred_missing.end(), ready_missing.begin(), ready_missing.end());
                    }
                }

                if (waiting.empty() && to_probe.empty() && deferred_missing.empty()) {
                    return;
                }
                if (!to_probe.empty()) {
                    seq = shard_idx_publish_seq_;
                    continue;
                }
                if (!waiting.empty()) {
                    auto drain_waiting = [&]() {
                        std::size_t keep = 0;
                        for (std::size_t j = 0; j < waiting.size(); ++j) {
                            const std::size_t idx = waiting[j];
                            if (shard_idx_in_flight.contains(all_keys[idx])) {
                                waiting[keep++] = idx;
                            } else {
                                to_probe.push_back(idx);
                            }
                        }
                        waiting.resize(keep);
                    };
                    drain_waiting();
                    while (to_probe.empty() && !waiting.empty()) {
                        shard_idx_cv.wait(lk);
                        drain_waiting();
                    }
                    if (waiting.empty() && !deferred_missing.empty()) {
                        for (const std::size_t idx : deferred_missing) {
                            if (shard_idx_in_flight.contains(all_keys[idx])) {
                                waiting.push_back(idx);
                            } else {
                                to_probe.push_back(idx);
                            }
                        }
                        deferred_missing.clear();
                    }
                    seq = shard_idx_publish_seq_;
                    continue;
                }
                for (const std::size_t idx : deferred_missing) {
                    if (shard_idx_in_flight.contains(all_keys[idx])) {
                        waiting.push_back(idx);
                    } else {
                        to_probe.push_back(idx);
                    }
                }
                deferred_missing.clear();
                seq = shard_idx_publish_seq_;
            }
        }
        struct IdxFlightGuard {
            std::mutex& mu;
            std::condition_variable& cv;
            std::unordered_set<std::string>& flight;
            std::uint64_t& seq;
            const std::unordered_set<std::string>& mine;
            bool active = true;
            ~IdxFlightGuard() {
                if (!active) return;
                {
                    std::lock_guard<std::mutex> g(mu);
                    for (const auto& k : mine) flight.erase(k);
                    ++seq;
                }
                cv.notify_all();
            }
        } idx_guard{shard_idx_mu, shard_idx_cv, shard_idx_in_flight, shard_idx_publish_seq_, expected, true};

        struct NewlyCachedIdx {
            std::string key;
            FileStatSig sig{};
            std::shared_ptr<const std::string> bytes;
        };
        std::mutex cb_mu;
        std::set<Path> touched_dirs;
        std::set<std::string> delivered;
        std::vector<NewlyCachedIdx> newly_cached;
        std::size_t dl_bytes = 0;
        transport(needed, [&](const std::string& key, detail::FetchResponse&& resp) {
            require(expected.contains(key), "unexpected shard index key in remote Zarr batch");
            {
                std::lock_guard<std::mutex> g(cb_mu);
                require(delivered.insert(key).second, "duplicate shard index in remote Zarr batch");
            }
            if (resp.http_status == 404) {
                require(opt.allow_sparse_404 && has_fill,
                        "remote Zarr shard returned 404 without sparse fill support");
                const Path ap = shard_idx_root / ".absent" / Path(key);
                {
                    std::lock_guard<std::mutex> g(cb_mu);
                    ensure_nested_dirs(shard_idx_root / ".absent", Path(key), touched_dirs);
                }
                publish_replace(staging_dir, ap, "", false);
                return;
            }
            require(resp.http_status == 206, "remote Zarr shard index requires HTTP 206 Partial Content");
            validate_shard_index_bytes(resp.bytes);
            const Path dst = shard_idx_root / Path(key);
            {
                std::lock_guard<std::mutex> g(cb_mu);
                ensure_nested_dirs(shard_idx_root, Path(key), touched_dirs);
            }
            publish_replace(staging_dir, dst, resp.bytes, false);
            const LstatInfo dst_info = lstat_path(dst, "cannot stat published remote Zarr shard index");
            const std::size_t sz = resp.bytes.size();
            auto ptr = std::make_shared<const std::string>(std::move(resp.bytes));
            std::lock_guard<std::mutex> g(cb_mu);
            dl_bytes += sz;
            if (dst_info.exists && dst_info.is_reg) {
                newly_cached.push_back(NewlyCachedIdx{key, dst_info.sig, std::move(ptr)});
            }
        });
        require(delivered.size() == needed.size(), "incomplete remote Zarr shard index download");
        for (const auto& dir : touched_dirs) sync(dir);
        {
            std::lock_guard<std::mutex> lk(shard_idx_mu);
            for (auto& entry : newly_cached) {
                put_shard_idx_cache_locked(entry.key, entry.sig, std::move(entry.bytes));
            }
            for (const auto& k : expected) shard_idx_in_flight.erase(k);
            ++shard_idx_publish_seq_;
            idx_guard.active = false;
        }
        shard_idx_cv.notify_all();
        if (dl_bytes > 0) {
            std::lock_guard<std::mutex> lk(io_mu);
            bytes_downloaded += dl_bytes;
        }
    }

    void ensure_crop(Shape lo, Shape hi, bool allow_evict = true) {
        ensure_coords(coords_for_crop(lo, hi), allow_evict);
    }

    void ensure_chunks(const std::vector<Shape>& chunk_coords, bool allow_evict = true) {
        if (chunk_coords.empty()) return;
        std::vector<ChunkCoord> dedup;
        dedup.reserve(chunk_coords.size());
        std::set<std::string> seen;
        const std::size_t nz_c = (shape[0] + chunks[0] - 1) / chunks[0];
        const std::size_t ny_c = (shape[1] + chunks[1] - 1) / chunks[1];
        const std::size_t nx_c = (shape[2] + chunks[2] - 1) / chunks[2];
        for (const auto& sc : chunk_coords) {
            if (sc[0] >= nz_c || sc[1] >= ny_c || sc[2] >= nx_c) continue;
            std::string key = chunk_key(sc[0], sc[1], sc[2]);
            if (seen.insert(key).second) {
                dedup.push_back(ChunkCoord{sc[0], sc[1], sc[2], std::move(key)});
            }
        }
        ensure_coords(dedup, allow_evict);
    }

    void ensure_coords(const std::vector<ChunkCoord>& all_coords, bool allow_evict = true) {
        if (all_coords.empty()) return;

        struct EnsurePinGuard {
            std::mutex& mu;
            std::unordered_map<std::string, std::size_t>& pins;
            const std::vector<ChunkCoord>& coords;
            bool active = false;
            void pin_locked() {
                for (const auto& c : coords) ++pins[c.key];
                active = true;
            }
            void unpin_locked() {
                if (!active) return;
                for (const auto& c : coords) {
                    const auto it = pins.find(c.key);
                    if (it != pins.end() && --it->second == 0) pins.erase(it);
                }
                active = false;
            }
            ~EnsurePinGuard() {
                if (!active) return;
                std::lock_guard<std::mutex> g(mu);
                unpin_locked();
            }
        } pin_guard{io_mu, active_pins, all_coords, false};

        std::vector<ChunkCoord> missing_coords;
        std::unordered_set<std::string> expected_keys;
        {
            enum class ProbeState : std::uint8_t { Present, Absent, Missing };
            struct ProbeResult {
                std::size_t idx = 0;
                ProbeState state = ProbeState::Missing;
                bool is_reg = false;
                std::size_t size = 0;
            };
            std::vector<std::size_t> to_probe;
            std::vector<std::size_t> waiting;
            std::vector<std::size_t> deferred_missing;
            std::vector<std::size_t> ready_missing;
            std::vector<ProbeResult> probes;
            to_probe.reserve(all_coords.size());
            probes.reserve(all_coords.size());
            std::size_t hits = 0;

            std::unique_lock<std::mutex> lk(io_mu);
            pin_guard.pin_locked();
            for (std::size_t i = 0; i < all_coords.size(); ++i) {
                if (in_flight.contains(all_coords[i].key)) {
                    waiting.push_back(i);
                } else {
                    to_probe.push_back(i);
                }
            }
            std::uint64_t seq = publish_seq_;

            for (;;) {
                if (!to_probe.empty()) {
                    lk.unlock();
                    probes.clear();
                    for (const std::size_t idx : to_probe) {
                        const auto& c = all_coords[idx];
                        const LstatInfo info = lstat_path(local_root / Path(c.key), "cannot stat cached Zarr chunk");
                        if (info.exists) {
                            probes.push_back({idx, ProbeState::Present, info.is_reg, info.size});
                        } else {
                            const LstatInfo ainfo = lstat_path(absent_root / Path(c.key),
                                                               "cannot stat absent Zarr chunk marker");
                            probes.push_back({idx, ainfo.exists ? ProbeState::Absent : ProbeState::Missing, false, 0u});
                        }
                    }
                    to_probe.clear();
                    lk.lock();

                    const bool seq_changed = (publish_seq_ != seq);
                    ready_missing.clear();
                    for (const auto& pr : probes) {
                        const auto& c = all_coords[pr.idx];
                        if (pr.state == ProbeState::Present) {
                            touch_lru_locked(c.key, pr.size, pr.is_reg);
                            ++hits;
                        } else if (pr.state == ProbeState::Absent) {
                            if (opt.max_cache_bytes > 0) erase_lru_locked(c.key);
                            ++hits;
                        } else if (in_flight.contains(c.key)) {
                            waiting.push_back(pr.idx);
                        } else if (seq_changed) {
                            to_probe.push_back(pr.idx);
                        } else {
                            ready_missing.push_back(pr.idx);
                        }
                    }
                    if (!ready_missing.empty()) {
                        if (waiting.empty() && to_probe.empty() && deferred_missing.empty()) {
                            require(static_cast<bool>(transport),
                                    "missing cached Zarr chunk(s) in offline mode; set online=true to stream");
                            missing_coords.reserve(ready_missing.size());
                            expected_keys.reserve(ready_missing.size());
                            for (const std::size_t idx : ready_missing) {
                                const auto& c = all_coords[idx];
                                if (opt.max_cache_bytes > 0) erase_lru_locked(c.key);
                                in_flight.insert(c.key);
                                expected_keys.insert(c.key);
                                missing_coords.push_back(c);
                            }
                            chunks_hit += hits;
                            break;
                        }
                        deferred_missing.insert(deferred_missing.end(), ready_missing.begin(), ready_missing.end());
                    }
                }

                if (waiting.empty() && to_probe.empty() && deferred_missing.empty()) {
                    chunks_hit += hits;
                    std::vector<EvictVictim> victims;
                    if (allow_evict && eviction_pending && opt.online) {
                        victims = select_eviction_victims_locked();
                        eviction_pending = (opt.max_cache_bytes > 0 && cached_bytes_ > opt.max_cache_bytes);
                    }
                    pin_guard.unpin_locked();
                    lk.unlock();
                    unlink_victims(victims);
                    return;
                }
                if (!to_probe.empty()) {
                    seq = publish_seq_;
                    continue;
                }
                if (!waiting.empty()) {
                    auto drain_waiting = [&]() {
                        std::size_t keep = 0;
                        for (std::size_t j = 0; j < waiting.size(); ++j) {
                            const std::size_t idx = waiting[j];
                            if (in_flight.contains(all_coords[idx].key)) {
                                waiting[keep++] = idx;
                            } else {
                                to_probe.push_back(idx);
                            }
                        }
                        waiting.resize(keep);
                    };
                    drain_waiting();
                    while (to_probe.empty() && !waiting.empty()) {
                        io_cv.wait(lk);
                        drain_waiting();
                    }
                    if (waiting.empty() && !deferred_missing.empty()) {
                        for (const std::size_t idx : deferred_missing) {
                            if (in_flight.contains(all_coords[idx].key)) {
                                waiting.push_back(idx);
                            } else {
                                to_probe.push_back(idx);
                            }
                        }
                        deferred_missing.clear();
                    }
                    seq = publish_seq_;
                    continue;
                }
                for (const std::size_t idx : deferred_missing) {
                    if (in_flight.contains(all_coords[idx].key)) {
                        waiting.push_back(idx);
                    } else {
                        to_probe.push_back(idx);
                    }
                }
                deferred_missing.clear();
                seq = publish_seq_;
            }
        }

        // Release io_mu during network download so concurrent readers of cached chunks
        // (e.g. BrickSampler threads on band k while band k+1 prefetches) never block!
        struct InFlightGuard {
            std::mutex& mu;
            std::condition_variable& cv;
            std::unordered_set<std::string>& flight;
            std::uint64_t& seq;
            const std::unordered_set<std::string>& mine;
            bool active = true;
            ~InFlightGuard() {
                if (!active) return;
                {
                    std::lock_guard<std::mutex> g(mu);
                    for (const auto& k : mine) flight.erase(k);
                    ++seq;
                }
                cv.notify_all();
            }
        } flight_guard{io_mu, io_cv, in_flight, publish_seq_, expected_keys, true};

        std::vector<detail::FetchRequest> missing;
        std::map<std::string, std::size_t> expected_sizes;
        std::set<Path> touched_dirs;
        std::vector<LruEntry> downloaded_entries;
        std::vector<std::pair<std::string, std::string>> downloaded_digests;
        std::size_t dl_ok = 0, dl_absent = 0, dl_bytes = 0;

        if (sharded) {
            std::set<std::string> shard_keys;
            for (const auto& c : missing_coords) {
                shard_keys.insert(chunk_key(c.cz / chunks_per_shard[0],
                                            c.cy / chunks_per_shard[1],
                                            c.cx / chunks_per_shard[2]));
            }
            ensure_shard_indices(shard_keys);

            std::unordered_map<std::string, std::shared_ptr<const std::string>> loaded_idx;
            loaded_idx.reserve(shard_keys.size());
            for (const auto& sk : shard_keys) {
                if (auto idx_ptr = load_shard_index(sk)) {
                    loaded_idx.emplace(sk, std::move(idx_ptr));
                }
            }
            for (const auto& c : missing_coords) {
                const std::string sk = chunk_key(c.cz / chunks_per_shard[0],
                                                 c.cy / chunks_per_shard[1],
                                                 c.cx / chunks_per_shard[2]);
                const auto it = loaded_idx.find(sk);
                std::uint64_t off = std::numeric_limits<std::uint64_t>::max();
                std::uint64_t nbytes = std::numeric_limits<std::uint64_t>::max();
                if (it != loaded_idx.end()) {
                    const std::size_t lz = c.cz % chunks_per_shard[0];
                    const std::size_t ly = c.cy % chunks_per_shard[1];
                    const std::size_t lx = c.cx % chunks_per_shard[2];
                    const std::size_t linear = ((lz * chunks_per_shard[1]) + ly) * chunks_per_shard[2] + lx;
                    const auto* raw = reinterpret_cast<const unsigned char*>(it->second->data()) + linear * 16u;
                    off = read_le64(raw);
                    nbytes = read_le64(raw + 8u);
                }
                if (off == std::numeric_limits<std::uint64_t>::max() &&
                    nbytes == std::numeric_limits<std::uint64_t>::max()) {
                    require(opt.allow_sparse_404 && has_fill,
                            "remote Zarr sharded chunk is absent without sparse fill support");
                    const Path ap = absent_root / Path(c.key);
                    ensure_nested_dirs(absent_root, Path(c.key), touched_dirs);
                    publish_replace(staging_dir, ap, "", false);
                    ++dl_absent;
                } else {
                    require(nbytes > 0 && nbytes <= chunk_limit &&
                            off <= std::numeric_limits<std::uint64_t>::max() - nbytes &&
                            (shard_index_at_end || off >= shard_index_bytes),
                            "invalid inner chunk byte range in remote Zarr shard index");
                    const std::string rng = std::to_string(off) + "-" + std::to_string(off + nbytes - 1u);
                    expected_sizes.emplace(c.key, static_cast<std::size_t>(nbytes));
                    missing.push_back(detail::FetchRequest{c.key, canonical_url + sk,
                                                           static_cast<std::size_t>(nbytes), rng});
                }
            }
        } else {
            missing.reserve(missing_coords.size());
            for (const auto& c : missing_coords) {
                missing.push_back(detail::FetchRequest{c.key, canonical_url + c.key, chunk_limit, {}});
            }
        }

        if (!missing.empty()) {
            std::mutex sink_mu;
            std::set<std::string> delivered;
            transport(missing, [&](const std::string& key, detail::FetchResponse&& resp) {
                require(expected_keys.contains(key), "unexpected chunk key in remote Zarr batch");
                {
                    std::lock_guard<std::mutex> slk(sink_mu);
                    require(delivered.insert(key).second, "duplicate chunk in remote Zarr batch");
                }
                if (!sharded && resp.http_status == 404) {
                    require(opt.allow_sparse_404 && has_fill,
                            "remote Zarr chunk returned 404 without sparse fill support");
                    const Path ap = absent_root / Path(key);
                    {
                        std::lock_guard<std::mutex> slk(sink_mu);
                        ensure_nested_dirs(absent_root, Path(key), touched_dirs);
                    }
                    publish_replace(staging_dir, ap, "", false);
                    std::lock_guard<std::mutex> slk(sink_mu);
                    ++dl_absent;
                    return;
                }
                if (sharded) {
                    const auto exp_it = expected_sizes.find(key);
                    require(exp_it != expected_sizes.end() &&
                            resp.http_status == 206 &&
                            resp.bytes.size() == exp_it->second,
                            "invalid remote Zarr sharded chunk payload");
                } else {
                    require(resp.http_status == 200 && !resp.bytes.empty() && resp.bytes.size() <= chunk_limit,
                            "invalid remote Zarr chunk payload");
                }
                const Path dst = local_root / Path(key);
                {
                    std::lock_guard<std::mutex> slk(sink_mu);
                    ensure_nested_dirs(local_root, Path(key), touched_dirs);
                }
                const std::string chunk_sha = sha256(resp.bytes);
                publish_replace(staging_dir, dst, resp.bytes, false);
                std::lock_guard<std::mutex> slk(sink_mu);
                ++dl_ok;
                dl_bytes += resp.bytes.size();
                downloaded_digests.emplace_back(key, chunk_sha);
                if (opt.max_cache_bytes > 0) {
                    downloaded_entries.push_back(LruEntry{key, dst, resp.bytes.size()});
                }
            });
            require(delivered.size() == missing.size(), "incomplete remote Zarr chunk download");
        }
        for (const auto& dir : touched_dirs) sync(dir);
        std::vector<EvictVictim> victims;
        {
            std::lock_guard<std::mutex> lk(io_mu);
            chunks_downloaded += dl_ok;
            chunks_absent += dl_absent;
            bytes_downloaded += dl_bytes;
            for (auto& [k, h] : downloaded_digests) {
                downloaded_hashes[k] = std::move(h);
            }
            if (opt.max_cache_bytes > 0) {
                for (const auto& d : downloaded_entries) {
                    record_downloaded_locked(d.key, d.path, d.bytes);
                }
            }
            for (const auto& k : expected_keys) in_flight.erase(k);
            ++publish_seq_;
            flight_guard.active = false;
            if (dl_ok > 0) {
                if (allow_evict && opt.online) {
                    victims = select_eviction_victims_locked();
                    eviction_pending = (opt.max_cache_bytes > 0 && cached_bytes_ > opt.max_cache_bytes);
                } else {
                    eviction_pending = true;
                }
            } else if (allow_evict && eviction_pending && opt.online) {
                victims = select_eviction_victims_locked();
                eviction_pending = (opt.max_cache_bytes > 0 && cached_bytes_ > opt.max_cache_bytes);
            }
            pin_guard.unpin_locked();
        }
        io_cv.notify_all();
        unlink_victims(victims);
    }

    struct PinGuard {
        std::mutex& mu;
        std::unordered_map<std::string, std::size_t>& pins;
        const std::vector<std::string>& keys;
        PinGuard(std::mutex& m, std::unordered_map<std::string, std::size_t>& p, const std::vector<std::string>& k)
            : mu(m), pins(p), keys(k) {
            std::lock_guard<std::mutex> lk(mu);
            for (const auto& s : keys) ++pins[s];
        }
        ~PinGuard() {
            std::lock_guard<std::mutex> lk(mu);
            for (const auto& s : keys) {
                const auto it = pins.find(s);
                if (it != pins.end() && --it->second == 0) pins.erase(it);
            }
        }
    };

    void bytes_pinned(Shape lo, Shape hi, unsigned char* output) {
        require(byte_compatible, "expected a C-order rank-three uint8 Zarr array");
        const auto all_keys = keys_for_crop(lo, hi);
        PinGuard pin_guard(io_mu, active_pins, all_keys);
        ensure_crop(lo, hi, true);
        byte_reader->bytes(lo, hi, output);
    }

    Array crop_pinned(Shape lo, Shape hi, ArrayReader* reader = nullptr) {
        const auto all_keys = keys_for_crop(lo, hi);
        PinGuard pin_guard(io_mu, active_pins, all_keys);
        ensure_crop(lo, hi, true);
        return reader ? reader->crop(lo, hi) : load_crop(local_root, lo, hi);
    }

    void wait_prefetch() {
        std::lock_guard<std::mutex> lk(pf_mu);
        if (pf_thread.joinable()) pf_thread.join();
    }

    void prefetch_crop(Shape lo, Shape hi) {
        std::lock_guard<std::mutex> lk(pf_mu);
        if (pf_thread.joinable()) pf_thread.join();
        pf_thread = std::thread([this, lo, hi]() {
            try {
                this->ensure_crop(lo, hi, false);
            } catch (const std::exception& e) {
                events::log_warn("fetch", std::string("background Zarr prefetch deferred: ") + e.what());
            } catch (...) {
            }
        });
    }

    void prefetch_chunks(std::vector<Shape> chunk_coords) {
        std::lock_guard<std::mutex> lk(pf_mu);
        if (pf_thread.joinable()) pf_thread.join();
        if (chunk_coords.empty()) return;
        pf_thread = std::thread([this, coords = std::move(chunk_coords)]() {
            try {
                this->ensure_chunks(coords, false);
            } catch (const std::exception& e) {
                events::log_warn("fetch", std::string("background Zarr chunk prefetch deferred: ") + e.what());
            } catch (...) {
            }
        });
    }
};

namespace detail {
namespace {
std::optional<std::string> normalized_https_origin(std::string_view url, std::size_t max_len) {
    if (url.empty() || url.size() > max_len || !url.starts_with("https://")) return std::nullopt;
    for (char raw_c : url) {
        const auto ch = static_cast<unsigned char>(raw_c);
        if (ch <= 0x20u || ch == 0x7fu) return std::nullopt;
    }
    const std::string_view rest = url.substr(8);
    const std::size_t auth_end = rest.find_first_of("/?#");
    const std::string_view auth = (auth_end == std::string_view::npos) ? rest : rest.substr(0, auth_end);
    if (auth.empty() || auth.find('@') != std::string_view::npos) return std::nullopt;
    std::string_view host;
    std::string_view port = "443";
    if (auth.front() == '[') {
        const std::size_t rb = auth.find(']');
        if (rb == std::string_view::npos || rb <= 1) return std::nullopt;
        host = auth.substr(0, rb + 1);
        const std::string_view tail = auth.substr(rb + 1);
        if (!tail.empty()) {
            if (tail.front() != ':' || tail.size() == 1) return std::nullopt;
            port = tail.substr(1);
        }
    } else {
        const std::size_t col = auth.rfind(':');
        if (col != std::string_view::npos) {
            if (auth.find(':') != col) return std::nullopt;
            host = auth.substr(0, col);
            port = auth.substr(col + 1);
            if (port.empty()) return std::nullopt;
        } else {
            host = auth;
        }
    }
    if (host.empty()) return std::nullopt;
    unsigned long pnum = 0;
    for (char c : port) {
        if (c < '0' || c > '9') return std::nullopt;
        pnum = pnum * 10ul + static_cast<unsigned long>(c - '0');
        if (pnum > 65535ul) return std::nullopt;
    }
    if (pnum == 0ul) return std::nullopt;
    std::string norm;
    norm.reserve(host.size() + 6);
    for (char c : host) {
        norm.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c);
    }
    norm.push_back(':');
    norm += std::to_string(pnum);
    return norm;
}
} // namespace

RedirectCache::RedirectCache(std::chrono::seconds ttl) : ttl_(ttl) {}

std::optional<std::string> RedirectCache::get(const std::string& origin, Clock::time_point now) const {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = entries_.find(origin);
    if (it == entries_.end()) return std::nullopt;
    if (now >= it->second.expires_at) {
        entries_.erase(it);
        return std::nullopt;
    }
    return it->second.target;
}

void RedirectCache::put(const std::string& origin, const std::string& target, Clock::time_point now) {
    if (ttl_.count() <= 0 || target == origin) return;
    const auto orig_key = normalized_https_origin(origin, max_url_bytes);
    const auto targ_key = normalized_https_origin(target, max_url_bytes);
    if (!orig_key || !targ_key || *orig_key == *targ_key) return;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = entries_.find(origin);
    if (it != entries_.end()) {
        it->second = Entry{target, now + ttl_};
        return;
    }
    if (entries_.size() >= max_entries) {
        for (auto eit = entries_.begin(); eit != entries_.end(); ) {
            if (now >= eit->second.expires_at) eit = entries_.erase(eit);
            else ++eit;
        }
        if (entries_.size() >= max_entries) {
            auto oldest = entries_.begin();
            for (auto eit = entries_.begin(); eit != entries_.end(); ++eit) {
                if (eit->second.expires_at < oldest->second.expires_at) oldest = eit;
            }
            entries_.erase(oldest);
        }
    }
    entries_.emplace(origin, Entry{target, now + ttl_});
}

void RedirectCache::erase(const std::string& origin) {
    std::lock_guard<std::mutex> lk(mu_);
    entries_.erase(origin);
}

void RedirectCache::erase_if_eq(const std::string& origin, const std::string& expected_target) {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = entries_.find(origin);
    if (it != entries_.end() && it->second.target == expected_target) {
        entries_.erase(it);
    }
}
} // namespace detail

ZarrCache::ZarrCache(RemoteZarrOptions opt) : impl_(std::make_unique<Impl>()) {
    impl_->opt = std::move(opt);
    bool is_hf = false;
    (void)canonical_remote_zarr_url(impl_->opt.url, is_hf);
    if (impl_->opt.online) {
#if defined(WF_CURL) && WF_CURL
        impl_->transport = [self = impl_.get(), is_hf](const std::vector<detail::FetchRequest>& reqs,
                                                       const detail::StatusBatchSink& sink) {
            download_batch_status(reqs, sink, is_hf, is_hf, &self->multi_pool,
                                  is_hf ? &self->redirect_cache : nullptr);
        };
#else
        throw std::runtime_error("online Zarr streaming requires the optional libcurl build (WF_CURL=ON)");
#endif
    }
    impl_->init();
}

ZarrCache::ZarrCache(RemoteZarrOptions opt, detail::StatusBatchTransport transport)
    : impl_(std::make_unique<Impl>()) {
    impl_->opt = std::move(opt);
    if (impl_->opt.online) impl_->transport = std::move(transport);
    impl_->init();
}

ZarrCache::~ZarrCache() {
    if (impl_) impl_->wait_prefetch();
}

const Path& ZarrCache::local_root() const { return impl_->local_root; }
const std::vector<std::size_t>& ZarrCache::shape() const { return impl_->shape; }
const std::vector<std::size_t>& ZarrCache::chunks() const { return impl_->chunks; }
std::size_t ZarrCache::max_cache_bytes() const noexcept { return impl_ ? impl_->opt.max_cache_bytes : 0; }
void ZarrCache::ensure_crop(Shape lo, Shape hi) { impl_->ensure_crop(lo, hi); }
void ZarrCache::ensure_chunks(const std::vector<Shape>& chunk_coords) { impl_->ensure_chunks(chunk_coords); }
void ZarrCache::prefetch_crop(Shape lo, Shape hi) { impl_->prefetch_crop(lo, hi); }
void ZarrCache::prefetch_chunks(std::vector<Shape> chunk_coords) { impl_->prefetch_chunks(std::move(chunk_coords)); }
void ZarrCache::wait_prefetch() { impl_->wait_prefetch(); }

Array ZarrCache::crop(Shape lo, Shape hi) {
    return impl_->crop_pinned(lo, hi);
}

Array ZarrCache::crop(Shape lo, Shape hi, ArrayReader& reader) {
    return impl_->crop_pinned(lo, hi, &reader);
}

bool ZarrCache::is_uint8() const noexcept {
    return impl_ && impl_->byte_compatible;
}

void ZarrCache::bytes(Shape lo, Shape hi, unsigned char* output) {
    impl_->bytes_pinned(lo, hi, output);
}

void ZarrCache::verify_metadata_pin() const {
    const std::string raw = contents(impl_->local_root / impl_->meta_filename, metadata_limit);
    require(sha256(raw) == impl_->meta_sha256, "cached Zarr metadata changed during execution");
    if (impl_->sharded) {
        const std::string local_raw = contents(impl_->local_root / "zarr.json", metadata_limit);
        require(sha256(local_raw) == impl_->local_meta_sha256,
                "materialized cached Zarr metadata changed during execution");
    }
}

std::size_t ZarrCache::absent_chunk_reads() const {
    return impl_->byte_reader ? impl_->byte_reader->absent_chunk_reads() : 0;
}

ZarrCacheStats ZarrCache::stats() const {
    std::lock_guard<std::mutex> lk(impl_->io_mu);
    return ZarrCacheStats{
        impl_->canonical_url, impl_->format, impl_->meta_sha256, impl_->local_root,
        impl_->chunks_hit, impl_->chunks_downloaded, impl_->chunks_absent, impl_->bytes_downloaded};
}

bool ZarrCache::downloaded_sha256(const std::string& key, std::string& out_sha256) const {
    std::lock_guard<std::mutex> lk(impl_->io_mu);
    const auto it = impl_->downloaded_hashes.find(key);
    if (it == impl_->downloaded_hashes.end()) return false;
    out_sha256 = it->second;
    return true;
}

} // namespace wf::flow
