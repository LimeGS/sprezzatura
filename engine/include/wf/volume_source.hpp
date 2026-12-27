#pragma once
/// @file
/// @brief Unified local (NPY / Zarr v2/v3) and remote cached Zarr v2/v3 volume helper.

#include "wf/arrays.hpp"
#include "wf/fetch.hpp"
#include "wf/json.hpp"
#include "wf/workflow.hpp"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace wf::flow {

/// Optional top-level defaults inherited by remote Zarr volume specs in a workflow JSON config.
struct VolumeDefaults {
    Path cache_dir;                     ///< Default persistent local disk cache directory.
    bool online = false;                ///< Default explicit network opt-in (false = cache-only).
    std::size_t max_cache_bytes = 0;    ///< Default LRU cache cap in bytes (0 = keep all chunks).
};

/// Parse optional top-level cache_dir, online, and max_cache_bytes keys from a JSON config.
VolumeDefaults parse_volume_defaults(const Json& cfg, const Path& base_dir);

/// Options controlling how VolumeSource opens a local or remote volume entry.
struct VolumeOpenOptions {
    bool pin_local = true;                 ///< Compute and verify SHA-256 digest for local inputs.
    bool allow_crop_keys = false;          ///< Allow optional "lo"/"hi" keys inside an object spec.
    bool require_sha256_on_object = false; ///< Require "sha256" when a local spec is a JSON object.
    Path forbidden_output{};               ///< Optional output path rejected for bidirectional overlap before cache creation.
};

/// Unified handle for a local (NPY / Zarr v2/v3) or remote cached Zarr v2/v3 volume.
/// Provides identical shape, crop, bytes, prefetch, pin-verification, and receipt helpers
/// across extract-sheet, audit-surface, calibrate-spiral, multi_turn, winding, and fibres.
class VolumeSource {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    /// Construct an empty VolumeSource handle.
    VolumeSource();
    /// Destroy the VolumeSource handle (joins any active remote prefetch cleanly).
    ~VolumeSource();
    /// Move constructor.
    VolumeSource(VolumeSource&&) noexcept;
    /// Move assignment operator.
    VolumeSource& operator=(VolumeSource&&) noexcept;
    VolumeSource(const VolumeSource&) = delete;
    VolumeSource& operator=(const VolumeSource&) = delete;

    /// Open an optional volume entry cfg[key]; returns an empty handle if cfg lacks key.
    static VolumeSource open_optional(const Json& cfg, const char* key, const Path& base_dir,
                                      const VolumeDefaults& defaults = {},
                                      const VolumeOpenOptions& open_opt = {},
                                      const detail::StatusBatchTransport* test_transport = nullptr);
    /// Open a required volume entry cfg[key].
    static VolumeSource open_required(const Json& cfg, const char* key, const Path& base_dir,
                                      const VolumeDefaults& defaults = {},
                                      const VolumeOpenOptions& open_opt = {},
                                      const detail::StatusBatchTransport* test_transport = nullptr);
    /// Open directly from a JSON spec (string path, {path, sha256}, or {url, ...}).
    static VolumeSource open_spec(const Json& spec, const char* label, const Path& base_dir,
                                  const VolumeDefaults& defaults = {},
                                  const VolumeOpenOptions& open_opt = {},
                                  const detail::StatusBatchTransport* test_transport = nullptr);
    /// Open a local path directly without JSON parsing.
    static VolumeSource open_local(const Path& local_path, bool pin_local = false);

    /// True if no volume is attached.
    bool empty() const noexcept;
    /// True if backed by a remote ZarrCache rather than a purely local file/directory.
    bool is_remote() const noexcept;
    /// Local file/directory path (or the ZarrCache local_root directory for remote volumes).
    const Path& path() const noexcept;
    /// Verified local SHA-256 digest (empty if remote or opened with pin_local=false).
    const std::string& local_sha256() const noexcept;
    /// Canonical SHA-256 digest (local artifact hash or remote metadata SHA-256).
    std::string digest() const;
    /// Stable source identifier (canonical path if local, canonical URL + metadata digest if remote).
    std::string source_id() const;
    /// Number of sparse/absent chunks observed during reads (0 for dense/NPY inputs).
    std::size_t absent_chunk_reads() const;
    /// Non-null ZarrCache pointer if remote; nullptr if local.
    ZarrCache* cache() const noexcept;

    /// Stored array shape.
    const std::vector<std::size_t>& shape() const;
    /// Stored chunk shape (empty for NPY).
    const std::vector<std::size_t>& chunks() const;

    /// Reject if output overlaps or sits inside the backing source directory.
    void check_no_output_overlap(const Path& output) const;
    /// Ensure chunks intersecting [lo, hi) are cached locally (no-op for local volumes).
    void ensure_crop(Shape lo, Shape hi) const;
    /// Asynchronously prefetch chunks intersecting [lo, hi) (no-op for local volumes).
    void prefetch_crop(Shape lo, Shape hi) const;
    /// Wait for any active background prefetch (no-op for local volumes).
    void wait_prefetch() const;

    /// Read the half-open 3D crop [lo, hi). Thread-safe for remote caches (pinned against LRU).
    Array crop(Shape lo, Shape hi) const;
    /// Copy rank-3 C-order uint8 bytes in [lo, hi) into output. Thread-safe.
    void bytes(Shape lo, Shape hi, unsigned char* output) const;
    /// Load the full rank-3 volume into memory (ensuring all chunks are cached if remote).
    Array load_all() const;

    /// Re-verify that the local input hash or remote metadata SHA-256 did not change.
    void verify_pin() const;
    /// Provenance JSON object for remote_sources receipts (null Json if local or empty).
    Json remote_receipt_json() const;
};

} // namespace wf::flow
