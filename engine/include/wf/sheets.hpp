#pragma once
/// @file
/// @brief Render several levels of one field.
///
/// Guide: docs/guides/surfaces/native-sheets.md

#include "wf/pipeline.hpp"

namespace wf::flow {

/// Render the ordered levels of one pinned field. Repeat the same invocation
/// to resume a partial batch or verify all products of a completed batch.
std::string run_sheets(const Path& config, const RunOptions& options);

} // namespace wf::flow
