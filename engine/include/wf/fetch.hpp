#pragma once
/// @file
/// @brief Stage a pinned Zarr crop.
///
/// Guide: docs/guides/field/native-fetch.md

#include "wf/workflow.hpp"
#include <functional>

namespace wf::flow {

/// Verify or resume a local, hash-pinned Zarr v2 crop. Network access requires
/// both an explicit online request and an optional libcurl-enabled build.
void fetch_zarr(const Path& manifest, const Path& output, bool online = false);

namespace detail {
/// Inject a deterministic object transport without bypassing validation.
using Transport = std::function<std::string(const std::string&, std::size_t)>;
void stage_zarr(const Path& manifest, const Path& output, const Transport& transport);
} // namespace detail
} // namespace wf::flow
