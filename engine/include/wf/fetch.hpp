#pragma once
/// @file
/// @brief Stage a pinned Zarr crop.
///
/// Guide: docs/guides/field/native-fetch.md

#include "wf/workflow.hpp"
#include <chrono>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace wf::flow {

/// Verify or resume a local, hash-pinned Zarr v2 crop. Network access requires
/// both an explicit online request and an optional libcurl-enabled build.
void fetch_zarr(const Path& manifest, const Path& output, bool online = false);

/// Options for on-demand streaming and persistent local disk caching of a remote
/// Zarr v2 or Zarr v3 (unsharded or sharding_indexed) array (Vesuvius S3 or HuggingFace Datasets).
struct RemoteZarrOptions {
    std::string url;                    ///< Remote Zarr array URL (S3 or HuggingFace resolve URL).
    Path cache_dir;                     ///< Persistent local disk cache directory.
    std::string metadata_sha256;        ///< Optional pinned lowercase SHA-256 of zarr.json or .zarray.
    std::string format = "auto";        ///< Metadata format: "auto", "v3", or "v2".
    bool online = false;                ///< Explicit network opt-in (false uses local cache only).
    std::size_t max_cache_bytes = 0;    ///< Optional LRU eviction cap in bytes (0 keeps all cached chunks).
    bool allow_sparse_404 = true;       ///< Treat HTTP 404 chunk responses as declared Zarr fill values.
};

/// Telemetry and provenance snapshot reported by ZarrCache.
struct ZarrCacheStats {
    std::string canonical_url;          ///< Canonical HTTPS base URL (credentials never stored).
    std::string format;                 ///< Resolved Zarr format ("v2" or "v3").
    std::string metadata_sha256;        ///< Verified SHA-256 of zarr.json or .zarray.
    Path local_root;                    ///< Local Zarr directory backing the cache.
    std::size_t chunks_hit = 0;         ///< Chunks served from local disk cache without network I/O.
    std::size_t chunks_downloaded = 0;  ///< Chunks fetched over HTTPS and written atomically to cache.
    std::size_t chunks_absent = 0;      ///< Chunks confirmed absent (HTTP 404 sparse fill).
    std::size_t bytes_downloaded = 0;   ///< Total compressed bytes downloaded during this session.
};

namespace detail {
/// Inject a deterministic object transport without bypassing validation.
using Transport = std::function<std::string(const std::string&, std::size_t)>;
/// Request descriptor for concurrent batch object fetches.
struct FetchRequest {
    std::string key;   ///< Relative Zarr object key (e.g. "zarr.json", "c/0/1/2", "0.1.2").
    std::string url;   ///< Full HTTPS URL for this object.
    std::size_t limit = 0; ///< Maximum permitted response body size in bytes.
    std::string range{}; ///< Optional HTTP byte range for CURLOPT_RANGE (e.g. "0-1023" or "-2052").
};
/// Response payload returned by StatusBatchTransport (distinguishing HTTP 200, 206, and 404).
struct FetchResponse {
    long http_status = 200; ///< HTTP status code (200 full payload, 206 ranged partial payload, 404 sparse absent).
    std::string bytes;      ///< Response body when http_status is 200 or 206.
};
/// Callback invoked as each object in a batch completes downloading.
using BatchSink = std::function<void(const std::string& key, std::string&& bytes)>;
/// Callback invoked with status and body for each completed batch request.
using StatusBatchSink = std::function<void(const std::string& key, FetchResponse&& response)>;
/// Inject a concurrent batch object transport without bypassing validation.
using BatchTransport = std::function<void(const std::vector<FetchRequest>&, const BatchSink&)>;
/// Inject a status-aware concurrent batch transport for ZarrCache unit tests.
using StatusBatchTransport = std::function<void(const std::vector<FetchRequest>&, const StatusBatchSink&)>;

/// Thread-safe cache mapping origin HTTPS URLs to temporary signed redirect targets.
/// Enforces HTTPS scheme, rejects self-redirects, and expires entries after TTL so
/// callers never attach origin credentials to redirected CDN hosts.
class RedirectCache {
public:
    using Clock = std::chrono::steady_clock;
    explicit RedirectCache(std::chrono::seconds ttl = std::chrono::seconds{600});
    std::optional<std::string> get(const std::string& origin, Clock::time_point now = Clock::now()) const;
    void put(const std::string& origin, const std::string& target, Clock::time_point now = Clock::now());
    void erase(const std::string& origin);
    /// Remove origin only when its cached target still matches expected_target (avoids clobbering concurrent refreshes).
    void erase_if_eq(const std::string& origin, const std::string& expected_target);
private:
    struct Entry {
        std::string target;
        Clock::time_point expires_at;
    };
    static constexpr std::size_t max_entries = 4096;
    static constexpr std::size_t max_url_bytes = 8192;
    std::chrono::seconds ttl_;
    mutable std::mutex mu_;
    mutable std::unordered_map<std::string, Entry> entries_;
};

void stage_zarr(const Path& manifest, const Path& output, const Transport& transport);
void stage_zarr_batch(const Path& manifest, const Path& output, const BatchTransport& transport);
/// Run extract-sheet with an injectable status-aware batch transport for offline
/// remote-Zarr streaming and prefetch tests.
std::string extract_sheet_with_transport(const Path& config, const Path& output,
                                         StatusBatchTransport transport);
/// Run audit-surface with an injectable status-aware batch transport for offline
/// remote-Zarr streaming tests.
std::string audit_surface_with_transport(const Path& config, const Path& output,
                                         StatusBatchTransport transport);
/// Run calibrate-spiral with an injectable status-aware batch transport for offline
/// remote-Zarr streaming tests.
std::string calibrate_spiral_with_transport(const Path& config, const Path& output,
                                            StatusBatchTransport transport);
} // namespace detail

class ArrayReader;

/// Thread-safe on-demand Zarr v2/v3 streaming cache backed by a local Zarr directory.
/// Downloads missing chunks in parallel, persists them atomically to disk, supports
/// background crop prefetching (band k+1 while band k computes), and preserves
/// strict metadata SHA-256 verification.
class ZarrCache {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    /// Open or resume a ZarrCache using libcurl when opt.online is true (cache-only when false).
    explicit ZarrCache(RemoteZarrOptions opt);
    /// Open or resume a ZarrCache with an injectable status-aware batch transport (for offline tests).
    ZarrCache(RemoteZarrOptions opt, detail::StatusBatchTransport transport);
    /// Stop any background prefetch thread cleanly before destruction.
    ~ZarrCache();
    ZarrCache(const ZarrCache&) = delete;
    ZarrCache& operator=(const ZarrCache&) = delete;

    /// Path to the local Zarr v2/v3 directory inside cache_dir.
    const Path& local_root() const;
    /// Declared rank-3 ZYX array shape from zarr.json or .zarray.
    const std::vector<std::size_t>& shape() const;
    /// Declared rank-3 ZYX chunk shape (or inner chunk shape for sharding_indexed Zarr v3).
    const std::vector<std::size_t>& chunks() const;
    /// Configured LRU eviction cap in bytes (0 keeps all cached chunks).
    std::size_t max_cache_bytes() const noexcept;
    /// Ensure every chunk intersecting [lo, hi) is cached on disk (or confirmed sparse-absent).
    void ensure_crop(Shape lo, Shape hi);
    /// Ensure a specific list of ZYX chunk indices is cached on disk (surface-aware sparse prefetch).
    void ensure_chunks(const std::vector<Shape>& chunk_coords);
    /// Asynchronously prefetch chunks intersecting [lo, hi) on a background worker thread.
    void prefetch_crop(Shape lo, Shape hi);
    /// Asynchronously prefetch a list of ZYX chunk indices on a background worker thread.
    void prefetch_chunks(std::vector<Shape> chunk_coords);
    /// Wait for any in-flight background prefetch to finish.
    void wait_prefetch();
    /// Ensure chunks intersecting [lo, hi) are cached and return the decoded crop array.
    Array crop(Shape lo, Shape hi);
    /// Ensure chunks intersecting [lo, hi) are cached and decode via a caller-owned
    /// ArrayReader opened on local_root().
    Array crop(Shape lo, Shape hi, ArrayReader& reader);
    /// True when the backing Zarr array is C-order rank-3 uint8 compatible with bytes().
    bool is_uint8() const noexcept;
    /// Ensure chunks intersecting [lo, hi) are cached and copy rank-3 C-order uint8 bytes into output.
    void bytes(Shape lo, Shape hi, unsigned char* output);
    /// Re-verify that the cached metadata file still matches its initial SHA-256 digest.
    void verify_metadata_pin() const;
    /// Count of sparse/absent chunks satisfied during byte reads (online and offline).
    std::size_t absent_chunk_reads() const;
    /// Return a thread-safe snapshot of cache statistics and provenance.
    ZarrCacheStats stats() const;
    /// Look up the lowercase SHA-256 computed in memory when a chunk was downloaded during this session.
    bool downloaded_sha256(const std::string& key, std::string& out_sha256) const;
};

} // namespace wf::flow
