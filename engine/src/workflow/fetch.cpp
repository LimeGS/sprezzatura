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

void configure_easy(CURL* handle, const std::string& url, Buffer& buffer) {
    auto set = [&](CURLoption option, auto value) {
        require(curl_easy_setopt(handle, option, value) == CURLE_OK, "unsupported libcurl option");
    };
    set(CURLOPT_URL, url.c_str());
    set(CURLOPT_HTTP_VERSION, static_cast<long>(CURL_HTTP_VERSION_2TLS));
    set(CURLOPT_FOLLOWLOCATION, 0L);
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
    static const auto initialized = curl_global_init(CURL_GLOBAL_DEFAULT);
    require(initialized == CURLE_OK, "cannot initialize libcurl");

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

} // namespace wf::flow
