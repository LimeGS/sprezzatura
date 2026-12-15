#pragma once

#include "wf/json.hpp"

#include <functional>
#include <memory>
#include <optional>

namespace wf::flow {
using ChunkPins = std::map<std::string,std::string>;
// Return the original encoded bytes. Only an authoritative fill or
// confirmed absence is nullopt. Propagate transport and decoding errors.
using EncodedReader = std::function<std::optional<std::string>(const std::string&)>;

// One connection per worker. Connections can share a local ledger file.
// Bind the same logical Zarr source and grid for the whole life of a file.
class ChunkLedger {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    ChunkLedger(Shape shape_zyx, Shape chunks_zyx, std::string array_path={}, char separator='.');
    ~ChunkLedger();
    ChunkLedger(const ChunkLedger&) = delete;
    ChunkLedger& operator=(const ChunkLedger&) = delete;

    void bind_ledger(const Path& file, std::optional<std::size_t> quota_bytes={});
    std::optional<std::string> read_chunk(const std::string& key, const EncodedReader& read);
    void record(const std::string& key, std::optional<std::string_view> encoded);
    std::optional<std::string> digest(const std::string& key) const;
    ChunkPins capture_pins(const std::function<void()>& consume, std::size_t budget=16U<<20);
    void merge_pins(const ChunkPins& pins);
    // Commit at most 128 new pins per transaction. On failure, only
    // the current unpublished batch rolls back.
    void chunk_batch(const std::function<void()>& consume);
    void validate_used(const EncodedReader& read) const;
    void verify_missing_ct(const Json& record, const EncodedReader& read) const;
    // Promote cache entries for source/key. Does not download a missing
    // entry or override the encoded cache's eviction budget.
    void keep_cached(const Path& root, const std::string& source,
                     std::span<const std::string> keys) const;
};
} // namespace wf::flow
