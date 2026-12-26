#pragma once
/// @file
/// @brief Stage a pinned Zarr crop.
///
/// Guide: docs/guides/field/native-fetch.md

#include "wf/workflow.hpp"
#include <functional>
#include <string>
#include <vector>

namespace wf::flow {

/// Verify or resume a local, hash-pinned Zarr v2 crop. Network access requires
/// both an explicit online request and an optional libcurl-enabled build.
void fetch_zarr(const Path& manifest, const Path& output, bool online = false);

namespace detail {
/// Inject a deterministic object transport without bypassing validation.
using Transport = std::function<std::string(const std::string&, std::size_t)>;
/// Request descriptor for concurrent batch object fetches.
struct FetchRequest {
    std::string key;
    std::string url;
    std::size_t limit = 0;
};
/// Callback invoked as each object in a batch completes downloading.
using BatchSink = std::function<void(const std::string& key, std::string&& bytes)>;
/// Inject a concurrent batch object transport without bypassing validation.
using BatchTransport = std::function<void(const std::vector<FetchRequest>&, const BatchSink&)>;

void stage_zarr(const Path& manifest, const Path& output, const Transport& transport);
void stage_zarr_batch(const Path& manifest, const Path& output, const BatchTransport& transport);
} // namespace detail
} // namespace wf::flow
