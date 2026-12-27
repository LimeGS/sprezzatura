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
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <fcntl.h>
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
    std::size_t limit = 0;
    std::string data;
    bool oversized = false;

    static std::size_t write(char* p, std::size_t size, std::size_t count, void* ctx) noexcept {
        auto& b = *static_cast<Buffer*>(ctx);
        if (!size || count > (b.limit - b.data.size()) / size) {
            b.oversized = true;
            return 0;
        }
        try { b.data.append(p, size * count); }
        catch (...) { return 0; }
        return size * count;
    }

    static std::size_t header(char* p, std::size_t size, std::size_t count, void* ctx) noexcept {
        auto& b = *static_cast<Buffer*>(ctx);
        const std::size_t total = size * count;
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
    auto set = [&](CURLoption option, auto value) {
        require(curl_easy_setopt(handle, option, value) == CURLE_OK, "unsupported libcurl option");
    };
    set(CURLOPT_URL, url.c_str());
    set(CURLOPT_HTTP_VERSION, static_cast<long>(CURL_HTTP_VERSION_2TLS));
    set(CURLOPT_FOLLOWLOCATION, 0L);
#if defined(LIBCURL_VERSION_NUM) && LIBCURL_VERSION_NUM >= 0x075500
    set(CURLOPT_PROTOCOLS_STR, "https");
    set(CURLOPT_REDIR_PROTOCOLS_STR, "https");
#else
    set(CURLOPT_PROTOCOLS, static_cast<long>(CURLPROTO_HTTPS));
    set(CURLOPT_REDIR_PROTOCOLS, static_cast<long>(CURLPROTO_HTTPS));
#endif
    set(CURLOPT_SSL_VERIFYPEER, 1L);
    set(CURLOPT_SSL_VERIFYHOST, 2L);
    set(CURLOPT_NOSIGNAL, 1L);
    set(CURLOPT_TCP_NODELAY, 1L);
    set(CURLOPT_BUFFERSIZE, static_cast<long>(512u << 10));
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

void download_batch(const std::vector<detail::FetchRequest>& requests, const detail::BatchSink& sink) {
    if (requests.empty()) return;
    ensure_curl_global_init();

    const std::size_t concurrency = std::min<std::size_t>(fetch_concurrency(), requests.size());
    std::unique_ptr<CURLM, decltype(&curl_multi_cleanup)> multi(curl_multi_init(), curl_multi_cleanup);
    require(multi != nullptr, "cannot create HTTPS multi transport");
    (void)curl_multi_setopt(multi.get(), CURLMOPT_PIPELINING, CURLPIPE_MULTIPLEX);
    (void)curl_multi_setopt(multi.get(), CURLMOPT_MAX_HOST_CONNECTIONS, static_cast<long>(concurrency));
    (void)curl_multi_setopt(multi.get(), CURLMOPT_MAXCONNECTS, static_cast<long>(concurrency * 2));

    using Steady = std::chrono::steady_clock;
    struct Pending {
        std::size_t req_index = 0;
        int attempt = 0;
        Steady::time_point ready_at{};
        bool operator>(const Pending& o) const { return ready_at > o.ready_at; }
    };
    struct Slot {
        CURL* handle = nullptr;
        Buffer buffer;
        std::size_t req_index = 0;
        int attempt = 0;
        bool active = false;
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
    } cleanup{multi.get(), slots};

    std::priority_queue<Pending, std::vector<Pending>, std::greater<Pending>> retry_queue;
    std::size_t next_req = 0;
    std::size_t in_flight = 0;

    auto launch = [&](Slot& sl, std::size_t req_idx, int attempt) {
        if (!sl.handle) {
            sl.handle = curl_easy_init();
            require(sl.handle != nullptr, "cannot create HTTPS transport");
        } else {
            curl_easy_reset(sl.handle);
        }
        sl.req_index = req_idx;
        sl.attempt = attempt;
        sl.buffer = Buffer{requests[req_idx].limit, {}, false};
        configure_easy(sl.handle, requests[req_idx].url, sl.buffer);
        require(curl_easy_setopt(sl.handle, CURLOPT_PRIVATE, &sl) == CURLE_OK, "unsupported libcurl option");
        require(curl_multi_add_handle(multi.get(), sl.handle) == CURLM_OK, "cannot enqueue HTTPS transfer");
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
                launch(sl, p.req_index, p.attempt);
            } else if (next_req < requests.size()) {
                launch(sl, next_req++, 0);
            }
        }
    };

    refill();
    while (in_flight > 0 || !retry_queue.empty() || next_req < requests.size()) {
        int running = 0;
        const CURLMcode mc = curl_multi_perform(multi.get(), &running);
        if (mc != CURLM_OK) {
            throw std::runtime_error(std::string("HTTPS multi fetch failed: ") + curl_multi_strerror(mc));
        }

        int msgs = 0;
        while (CURLMsg* msg = curl_multi_info_read(multi.get(), &msgs)) {
            if (msg->msg != CURLMSG_DONE) continue;
            Slot* sl = nullptr;
            (void)curl_easy_getinfo(msg->easy_handle, CURLINFO_PRIVATE, &sl);
            const CURLcode result = msg->data.result;
            long http_code = 0;
            (void)curl_easy_getinfo(msg->easy_handle, CURLINFO_RESPONSE_CODE, &http_code);
            curl_multi_remove_handle(multi.get(), sl->handle);
            sl->active = false;
            --in_flight;

            // Check non-200 HTTP status before Buffer::oversized so 429/5xx error bodies are retried properly.
            if (http_code != 0 && http_code != 200) {
                if (is_transient_http_status(http_code) && sl->attempt < max_retries) {
                    const auto delay = std::chrono::milliseconds(100 << sl->attempt);
                    events::log_warn("fetch", "transient HTTP status " + std::to_string(http_code) +
                                     " for " + requests[sl->req_index].key + "; retrying",
                                     R"({"key":)" + quote_json(requests[sl->req_index].key) +
                                     R"(,"http_status":)" + std::to_string(http_code) +
                                     R"(,"retry":)" + std::to_string(sl->attempt + 1) +
                                     R"(,"delay_ms":)" + std::to_string(delay.count()) + "}");
                    retry_queue.push({sl->req_index, sl->attempt + 1, Steady::now() + delay});
                    continue;
                }
                events::log_error("fetch", "HTTP status " + std::to_string(http_code) +
                                  " for " + requests[sl->req_index].key);
                throw std::runtime_error("HTTPS response must be 200");
            }
            if (sl->buffer.oversized) {
                throw std::runtime_error("fetched object outside budget");
            }
            if (result != CURLE_OK) {
                if (is_transient_curl_error(result) && sl->attempt < max_retries) {
                    const auto delay = std::chrono::milliseconds(100 << sl->attempt);
                    events::log_warn("fetch", std::string("transient HTTPS error (") +
                                     curl_easy_strerror(result) + ") for " + requests[sl->req_index].key + "; retrying",
                                     R"({"key":)" + quote_json(requests[sl->req_index].key) +
                                     R"(,"curl_error":)" + quote_json(curl_easy_strerror(result)) +
                                     R"(,"retry":)" + std::to_string(sl->attempt + 1) +
                                     R"(,"delay_ms":)" + std::to_string(delay.count()) + "}");
                    retry_queue.push({sl->req_index, sl->attempt + 1, Steady::now() + delay});
                    continue;
                }
                events::log_error("fetch", std::string("HTTPS fetch failed (") +
                                  curl_easy_strerror(result) + ") for " + requests[sl->req_index].key);
                throw std::runtime_error(std::string("HTTPS fetch failed: ") + curl_easy_strerror(result));
            }
            if (http_code != 200) {
                throw std::runtime_error("HTTPS response must be 200");
            }
            sink(requests[sl->req_index].key, std::move(sl->buffer.data));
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
            const CURLMcode pc = curl_multi_poll(multi.get(), nullptr, 0, timeout_ms, nullptr);
            if (pc != CURLM_OK) {
                throw std::runtime_error(std::string("HTTPS poll failed: ") + curl_multi_strerror(pc));
            }
        }
    }
}

void download_batch_status(const std::vector<detail::FetchRequest>& requests,
                           const detail::StatusBatchSink& sink,
                           bool allow_redirects, bool hf_auth) {
    if (requests.empty()) return;
    ensure_curl_global_init();

    std::string auth_header;
    if (hf_auth) {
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

    const std::size_t concurrency = std::min<std::size_t>(fetch_concurrency(), requests.size());
    std::unique_ptr<CURLM, decltype(&curl_multi_cleanup)> multi(curl_multi_init(), curl_multi_cleanup);
    require(multi != nullptr, "cannot create HTTPS multi transport");
    (void)curl_multi_setopt(multi.get(), CURLMOPT_PIPELINING, CURLPIPE_MULTIPLEX);
    (void)curl_multi_setopt(multi.get(), CURLMOPT_MAX_HOST_CONNECTIONS, static_cast<long>(concurrency));
    (void)curl_multi_setopt(multi.get(), CURLMOPT_MAXCONNECTS, static_cast<long>(concurrency * 2));

    using Steady = std::chrono::steady_clock;
    struct Pending {
        std::size_t req_index = 0;
        int attempt = 0;
        Steady::time_point ready_at{};
        bool operator>(const Pending& o) const { return ready_at > o.ready_at; }
    };
    struct Slot {
        CURL* handle = nullptr;
        Buffer buffer;
        std::size_t req_index = 0;
        int attempt = 0;
        bool active = false;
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
    } cleanup{multi.get(), slots};

    std::priority_queue<Pending, std::vector<Pending>, std::greater<Pending>> retry_queue;
    std::size_t next_req = 0;
    std::size_t in_flight = 0;

    auto launch = [&](Slot& sl, std::size_t req_idx, int attempt) {
        if (!sl.handle) {
            sl.handle = curl_easy_init();
            require(sl.handle != nullptr, "cannot create HTTPS transport");
        } else {
            curl_easy_reset(sl.handle);
        }
        sl.req_index = req_idx;
        sl.attempt = attempt;
        sl.buffer = Buffer{requests[req_idx].limit, {}, false};
        configure_easy(sl.handle, requests[req_idx].url, sl.buffer);
        if (allow_redirects) {
            require(curl_easy_setopt(sl.handle, CURLOPT_FOLLOWLOCATION, 1L) == CURLE_OK, "unsupported libcurl option");
            require(curl_easy_setopt(sl.handle, CURLOPT_MAXREDIRS, 5L) == CURLE_OK, "unsupported libcurl option");
            require(curl_easy_setopt(sl.handle, CURLOPT_UNRESTRICTED_AUTH, 0L) == CURLE_OK, "unsupported libcurl option");
        }
        if (headers.list) {
            require(curl_easy_setopt(sl.handle, CURLOPT_HTTPHEADER, headers.list) == CURLE_OK, "unsupported libcurl option");
        }
        require(curl_easy_setopt(sl.handle, CURLOPT_PRIVATE, &sl) == CURLE_OK, "unsupported libcurl option");
        require(curl_multi_add_handle(multi.get(), sl.handle) == CURLM_OK, "cannot enqueue HTTPS transfer");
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
                launch(sl, p.req_index, p.attempt);
            } else if (next_req < requests.size()) {
                launch(sl, next_req++, 0);
            }
        }
    };

    refill();
    while (in_flight > 0 || !retry_queue.empty() || next_req < requests.size()) {
        int running = 0;
        const CURLMcode mc = curl_multi_perform(multi.get(), &running);
        if (mc != CURLM_OK) {
            throw std::runtime_error(std::string("HTTPS multi fetch failed: ") + curl_multi_strerror(mc));
        }
        int msgs = 0;
        while (CURLMsg* msg = curl_multi_info_read(multi.get(), &msgs)) {
            if (msg->msg != CURLMSG_DONE) continue;
            Slot* sl = nullptr;
            (void)curl_easy_getinfo(msg->easy_handle, CURLINFO_PRIVATE, &sl);
            const CURLcode result = msg->data.result;
            long http_code = 0;
            (void)curl_easy_getinfo(msg->easy_handle, CURLINFO_RESPONSE_CODE, &http_code);
            curl_multi_remove_handle(multi.get(), sl->handle);
            sl->active = false;
            --in_flight;

            if (http_code == 404) {
                sink(requests[sl->req_index].key, detail::FetchResponse{404, {}});
                continue;
            }
            if (http_code != 0 && http_code != 200) {
                if (is_transient_http_status(http_code) && sl->attempt < max_retries) {
                    const auto delay = std::chrono::milliseconds(100 << sl->attempt);
                    retry_queue.push({sl->req_index, sl->attempt + 1, Steady::now() + delay});
                    continue;
                }
                throw std::runtime_error("HTTPS response status " + std::to_string(http_code) +
                                         " for " + requests[sl->req_index].key);
            }
            if (sl->buffer.oversized) {
                throw std::runtime_error("fetched object outside budget");
            }
            if (result != CURLE_OK) {
                if (is_transient_curl_error(result) && sl->attempt < max_retries) {
                    const auto delay = std::chrono::milliseconds(100 << sl->attempt);
                    retry_queue.push({sl->req_index, sl->attempt + 1, Steady::now() + delay});
                    continue;
                }
                throw std::runtime_error(std::string("HTTPS fetch failed: ") + curl_easy_strerror(result));
            }
            if (http_code != 200) {
                throw std::runtime_error("HTTPS response must be 200");
            }
            sink(requests[sl->req_index].key, detail::FetchResponse{200, std::move(sl->buffer.data)});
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
            const CURLMcode pc = curl_multi_poll(multi.get(), nullptr, 0, timeout_ms, nullptr);
            if (pc != CURLM_OK) {
                throw std::runtime_error(std::string("HTTPS poll failed: ") + curl_multi_strerror(pc));
            }
        }
    }
}
#endif

struct ParsedManifest {
    std::string url;
    std::string zarray_sha;
    Shape lo;
    Shape hi;
    std::map<std::string, std::string> pins;
    std::size_t budget = default_budget;
    std::string receipt;
};

ParsedManifest parse_manifest(const Path& manifest) {
    const auto spec = parse_json(contents(manifest, 16 << 20));
    const std::set<std::string> allowed{"schema", "source", "zarray_sha256", "lo_zyx", "hi_zyx",
                                        "chunks", "max_bytes"};
    for (const auto& item : spec.object())
        require(allowed.contains(item.first), "unexpected fetch setting");
    require(spec.at("schema").str() == "sprezzatura-zarr-fetch-v1", "unsupported fetch schema");
    ParsedManifest out;
    out.url = base_url(spec.at("source").str());
    digest_format(spec.at("zarray_sha256"));
    out.zarray_sha = spec.at("zarray_sha256").str();
    out.lo = coordinate(spec.at("lo_zyx"));
    out.hi = coordinate(spec.at("hi_zyx"));
    for (unsigned d = 0; d < 3; ++d) require(out.lo[d] < out.hi[d], "empty Zarr crop");
    const auto& pins = spec.at("chunks").object();
    require(!pins.empty() && pins.size() <= 100000, "invalid chunk count");
    for (const auto& [key, sha] : pins) {
        require(key.size() <= 64 && key.find_first_not_of("0123456789./") == std::string::npos,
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
                                               const std::string& sep) {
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
                require(m.pins.contains(name), "missing expected chunk digest");
                inventory.insert(name);
            }
        }
    return inventory;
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
    get(".zarray", m.zarray_sha, metadata_limit);
    const auto meta = parse_json(contents(root / ".zarray", metadata_limit));
    const auto sep = meta.has("dimension_separator") ? meta.at("dimension_separator").str() : ".";
    auto inventory = validate_chunk_inventory(root, m, sep);
    events::Stage watched("fetch");
    std::size_t done = 0;
    const std::size_t total = m.pins.size();
    const std::size_t step = std::max<std::size_t>(1, total / 20);
    for (const auto& [name, sha] : m.pins) {
        if (sep == "/") {
            auto p = (root / name).parent_path();
            for (const auto& dir : {p.parent_path(), p}) {
                if (!existing) ensure_directory(dir);
                else require(fs::is_directory(fs::symlink_status(dir)), "invalid cached Zarr path");
            }
        }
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

    // 1. Fetch or verify .zarray first so inventory is validated before any chunk request (VOL-007).
    {
        const auto zpath = root / ".zarray";
        const std::size_t zlimit = std::min(metadata_limit, remaining_budget.load(std::memory_order_acquire));
        require(zlimit > 0, "fetch exceeds byte budget");
        const bool cached = fs::exists(fs::symlink_status(zpath));
        if (!cached) require(!existing && bool(transport), "missing object in local Zarr cache");
        std::string bytes;
        if (cached) {
            bytes = contents(zpath, zlimit);
        } else {
            bool got = false;
            transport({{".zarray", m.url + ".zarray", zlimit}}, [&](const std::string& key, std::string&& data) {
                require(key == ".zarray" && !got, "unexpected metadata batch response");
                bytes = std::move(data);
                got = true;
            });
            require(got, "missing .zarray response");
        }
        require(!bytes.empty() && bytes.size() <= zlimit, "fetched object outside budget");
        if (sha256(bytes) != m.zarray_sha) throw std::runtime_error("SHA-256 mismatch for .zarray");
        require(deduct_budget(remaining_budget, bytes.size()), "fetch exceeds byte budget");
        if (!cached) publish(cache, zpath, bytes);
    }

    const auto meta = parse_json(contents(root / ".zarray", metadata_limit));
    const auto sep = meta.has("dimension_separator") ? meta.at("dimension_separator").str() : ".";
    auto inventory = validate_chunk_inventory(root, m, sep);

    // 2. Pre-create or validate slash-separated parent directories once (avoiding O(N) dir fsyncs).
    std::set<Path> touched_dirs;
    if (!existing) touched_dirs.insert(root);
    if (sep == "/") {
        std::set<Path> level1, level2;
        for (const auto& [name, sha] : m.pins) {
            (void)sha;
            auto p = (root / name).parent_path();
            level1.insert(p.parent_path());
            level2.insert(p);
        }
        for (const auto& dir : level1) {
            if (!existing) { ensure_directory(dir, false); touched_dirs.insert(dir); }
            else require(fs::is_directory(fs::symlink_status(dir)), "invalid cached Zarr path");
        }
        for (const auto& dir : level2) {
            if (!existing) { ensure_directory(dir, false); touched_dirs.insert(dir); }
            else require(fs::is_directory(fs::symlink_status(dir)), "invalid cached Zarr path");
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

} // namespace

struct ZarrCache::Impl {
    RemoteZarrOptions opt;
    detail::StatusBatchTransport transport;
    std::string canonical_url;
    bool is_hf = false;
    Path local_root;
    Path staging_dir;
    Path absent_root;
    std::string format; // "v2" or "v3"
    std::string meta_filename;
    std::string meta_sha256;
    std::vector<std::size_t> shape;
    std::vector<std::size_t> chunks;
    std::string separator = "/";
    bool prefix_c = false;
    bool has_fill = false;
    bool byte_compatible = false;
    std::unique_ptr<ArrayReader> byte_reader;

    mutable std::mutex io_mu;
    std::condition_variable io_cv;
    std::set<std::string> in_flight;
    std::map<std::string, std::size_t> active_pins;
    std::size_t chunks_hit = 0;
    std::size_t chunks_downloaded = 0;
    std::size_t chunks_absent = 0;
    std::size_t bytes_downloaded = 0;

    std::mutex pf_mu;
    std::thread pf_thread;

    std::vector<std::string> keys_for_crop(Shape lo, Shape hi) const {
        for (std::size_t d = 0; d < 3; ++d) {
            require(lo[d] <= hi[d] && hi[d] <= shape[d], "remote Zarr crop out of bounds");
        }
        std::vector<std::string> keys;
        if (lo[0] == hi[0] || lo[1] == hi[1] || lo[2] == hi[2]) return keys;
        const std::size_t cz0 = lo[0] / chunks[0], cz1 = 1 + (hi[0] - 1) / chunks[0];
        const std::size_t cy0 = lo[1] / chunks[1], cy1 = 1 + (hi[1] - 1) / chunks[1];
        const std::size_t cx0 = lo[2] / chunks[2], cx1 = 1 + (hi[2] - 1) / chunks[2];
        keys.reserve((cz1 - cz0) * (cy1 - cy0) * (cx1 - cx0));
        for (std::size_t cz = cz0; cz < cz1; ++cz)
            for (std::size_t cy = cy0; cy < cy1; ++cy)
                for (std::size_t cx = cx0; cx < cx1; ++cx) keys.push_back(chunk_key(cz, cy, cx));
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
        const Path target = local_root / filename;
        if (fs::exists(fs::symlink_status(target))) {
            out_bytes = contents(target, metadata_limit);
            out_status = 200;
            return true;
        }
        if (!transport) return false;
        long got_status = 0;
        std::string got_bytes;
        transport({detail::FetchRequest{filename, canonical_url + filename, metadata_limit}},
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
            byte_compatible = meta.has("data_type") && meta.at("data_type").str() == "uint8";
            if (byte_compatible && meta.has("codecs")) {
                for (const auto& c : meta.at("codecs").array()) {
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
        meta_filename = filename;
        meta_sha256 = digest;
        const Path target = local_root / filename;
        const bool newly_published = !fs::exists(fs::symlink_status(target));
        if (newly_published) {
            publish_replace(staging_dir, target, raw, true);
        }
        // Validate full codec / dtype support through native ArrayReader; clean up on failure.
        try {
            byte_reader = std::make_unique<ArrayReader>(local_root);
            require(byte_reader->shape() == shape, "cached Zarr metadata failed native validation");
        } catch (...) {
            byte_reader.reset();
            if (newly_published) (void)::unlink(target.c_str());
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
    }

    void evict_lru_locked(const std::set<std::string>& pinned) {
        if (opt.max_cache_bytes == 0) return;
        struct Entry {
            std::int64_t mtime_ns = 0;
            std::size_t bytes = 0;
            Path path;
            std::string rel;
        };
        std::vector<Entry> entries;
        std::size_t total = 0;
        std::error_code ec;
        for (auto it = fs::recursive_directory_iterator(local_root, fs::directory_options::none, ec);
             !ec && it != fs::recursive_directory_iterator(); ++it) {
            const auto st_type = it->symlink_status(ec).type();
            if (ec || st_type == fs::file_type::symlink) {
                if (st_type == fs::file_type::symlink) it.disable_recursion_pending();
                continue;
            }
            const Path rel = it->path().lexically_relative(local_root);
            if (rel.empty()) continue;
            const std::string top = rel.begin()->string();
            if (top == ".staging" || top == ".absent" || top == "zarr.json" || top == ".zarray") {
                if (st_type == fs::file_type::directory) it.disable_recursion_pending();
                continue;
            }
            if (st_type != fs::file_type::regular) continue;
            struct stat st{};
            if (::lstat(it->path().c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) continue;
            const std::size_t sz = static_cast<std::size_t>(st.st_size);
            total += sz;
            const std::string rel_str = rel.generic_string();
            if (pinned.contains(rel_str) || in_flight.contains(rel_str) || active_pins.contains(rel_str)) continue;
#ifdef __APPLE__
            const std::int64_t ts = static_cast<std::int64_t>(st.st_mtimespec.tv_sec) * 1'000'000'000LL +
                                    static_cast<std::int64_t>(st.st_mtimespec.tv_nsec);
#else
            const std::int64_t ts = static_cast<std::int64_t>(st.st_mtim.tv_sec) * 1'000'000'000LL +
                                    static_cast<std::int64_t>(st.st_mtim.tv_nsec);
#endif
            entries.push_back({ts, sz, it->path(), rel_str});
        }
        if (total <= opt.max_cache_bytes) return;
        std::sort(entries.begin(), entries.end(),
                  [](const Entry& a, const Entry& b) { return a.mtime_ns < b.mtime_ns; });
        for (const auto& e : entries) {
            if (total <= opt.max_cache_bytes) break;
            if (::unlink(e.path.c_str()) == 0) {
                total = (total >= e.bytes) ? (total - e.bytes) : 0;
            }
        }
    }

    void ensure_crop(Shape lo, Shape hi, bool allow_evict = true) {
        const auto all_keys = keys_for_crop(lo, hi);
        if (all_keys.empty()) return;

        std::set<std::string> pinned(all_keys.begin(), all_keys.end());
        std::vector<detail::FetchRequest> missing;
        std::set<std::string> expected_keys;
        {
            std::unique_lock<std::mutex> lk(io_mu);
            for (;;) {
                missing.clear();
                expected_keys.clear();
                bool wait_other = false;
                for (const auto& key : all_keys) {
                    const Path p = local_root / Path(key);
                    if (fs::exists(fs::symlink_status(p))) {
                        if (opt.max_cache_bytes > 0) {
                            (void)::utimensat(AT_FDCWD, p.c_str(), nullptr, AT_SYMLINK_NOFOLLOW);
                        }
                        continue;
                    }
                    const Path ap = absent_root / Path(key);
                    if (fs::exists(fs::symlink_status(ap))) continue;
                    if (in_flight.contains(key)) {
                        wait_other = true;
                        break;
                    }
                    expected_keys.insert(key);
                    missing.push_back(detail::FetchRequest{key, canonical_url + key, chunk_limit});
                }
                if (wait_other) {
                    io_cv.wait(lk);
                    continue;
                }
                if (missing.empty()) {
                    chunks_hit += all_keys.size();
                    return;
                }
                require(static_cast<bool>(transport),
                        "missing cached Zarr chunk(s) in offline mode; set online=true to stream");
                chunks_hit += (all_keys.size() - missing.size());
                for (const auto& k : expected_keys) in_flight.insert(k);
                break;
            }
        }

        // Release io_mu during network download so concurrent readers of cached chunks
        // (e.g. BrickSampler threads on band k while band k+1 prefetches) never block!
        struct InFlightGuard {
            std::mutex& mu;
            std::condition_variable& cv;
            std::set<std::string>& flight;
            const std::set<std::string>& mine;
            ~InFlightGuard() {
                {
                    std::lock_guard<std::mutex> g(mu);
                    for (const auto& k : mine) flight.erase(k);
                }
                cv.notify_all();
            }
        } flight_guard{io_mu, io_cv, in_flight, expected_keys};

        std::mutex sink_mu;
        std::set<Path> touched_dirs;
        std::set<std::string> delivered;
        std::size_t dl_ok = 0, dl_absent = 0, dl_bytes = 0;
        transport(missing, [&](const std::string& key, detail::FetchResponse&& resp) {
            require(expected_keys.contains(key), "unexpected chunk key in remote Zarr batch");
            {
                std::lock_guard<std::mutex> slk(sink_mu);
                require(delivered.insert(key).second, "duplicate chunk in remote Zarr batch");
            }
            if (resp.http_status == 404) {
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
            require(resp.http_status == 200 && !resp.bytes.empty() && resp.bytes.size() <= chunk_limit,
                    "invalid remote Zarr chunk payload");
            const Path dst = local_root / Path(key);
            {
                std::lock_guard<std::mutex> slk(sink_mu);
                ensure_nested_dirs(local_root, Path(key), touched_dirs);
            }
            publish_replace(staging_dir, dst, resp.bytes, false);
            std::lock_guard<std::mutex> slk(sink_mu);
            ++dl_ok;
            dl_bytes += resp.bytes.size();
        });
        require(delivered.size() == missing.size(), "incomplete remote Zarr chunk download");
        for (const auto& dir : touched_dirs) sync(dir);
        {
            std::lock_guard<std::mutex> lk(io_mu);
            chunks_downloaded += dl_ok;
            chunks_absent += dl_absent;
            bytes_downloaded += dl_bytes;
            if (allow_evict) evict_lru_locked(pinned);
        }
    }

    void bytes_pinned(Shape lo, Shape hi, unsigned char* output) {
        require(byte_compatible, "expected a C-order rank-three uint8 Zarr array");
        const auto all_keys = keys_for_crop(lo, hi);
        struct PinGuard {
            std::mutex& mu;
            std::map<std::string, std::size_t>& pins;
            const std::vector<std::string>& keys;
            PinGuard(std::mutex& m, std::map<std::string, std::size_t>& p, const std::vector<std::string>& k)
                : mu(m), pins(p), keys(k) {
                std::lock_guard<std::mutex> lk(mu);
                for (const auto& s : keys) ++pins[s];
            }
            ~PinGuard() {
                std::lock_guard<std::mutex> lk(mu);
                for (const auto& s : keys) {
                    auto it = pins.find(s);
                    if (it != pins.end() && --it->second == 0) pins.erase(it);
                }
            }
        } pin_guard(io_mu, active_pins, all_keys);
        ensure_crop(lo, hi, true);
        byte_reader->bytes(lo, hi, output);
    }

    Array crop_pinned(Shape lo, Shape hi) {
        const auto all_keys = keys_for_crop(lo, hi);
        struct PinGuard {
            std::mutex& mu;
            std::map<std::string, std::size_t>& pins;
            const std::vector<std::string>& keys;
            PinGuard(std::mutex& m, std::map<std::string, std::size_t>& p, const std::vector<std::string>& k)
                : mu(m), pins(p), keys(k) {
                std::lock_guard<std::mutex> lk(mu);
                for (const auto& s : keys) ++pins[s];
            }
            ~PinGuard() {
                std::lock_guard<std::mutex> lk(mu);
                for (const auto& s : keys) {
                    auto it = pins.find(s);
                    if (it != pins.end() && --it->second == 0) pins.erase(it);
                }
            }
        } pin_guard(io_mu, active_pins, all_keys);
        ensure_crop(lo, hi, true);
        return load_crop(local_root, lo, hi);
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
};

ZarrCache::ZarrCache(RemoteZarrOptions opt) : impl_(std::make_unique<Impl>()) {
    impl_->opt = std::move(opt);
    bool is_hf = false;
    (void)canonical_remote_zarr_url(impl_->opt.url, is_hf);
    if (impl_->opt.online) {
#if defined(WF_CURL) && WF_CURL
        impl_->transport = [is_hf](const std::vector<detail::FetchRequest>& reqs,
                                   const detail::StatusBatchSink& sink) {
            download_batch_status(reqs, sink, is_hf, is_hf);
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
void ZarrCache::ensure_crop(Shape lo, Shape hi) { impl_->ensure_crop(lo, hi); }
void ZarrCache::prefetch_crop(Shape lo, Shape hi) { impl_->prefetch_crop(lo, hi); }
void ZarrCache::wait_prefetch() { impl_->wait_prefetch(); }

Array ZarrCache::crop(Shape lo, Shape hi) {
    return impl_->crop_pinned(lo, hi);
}

void ZarrCache::bytes(Shape lo, Shape hi, unsigned char* output) {
    impl_->bytes_pinned(lo, hi, output);
}

void ZarrCache::verify_metadata_pin() const {
    const std::string raw = contents(impl_->local_root / impl_->meta_filename, metadata_limit);
    require(sha256(raw) == impl_->meta_sha256, "cached Zarr metadata changed during execution");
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

} // namespace wf::flow
