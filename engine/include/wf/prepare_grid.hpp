#pragma once
/// @file
/// @brief Prepare a disk-backed observation grid.
///
/// Guide: docs/guides/field/native-prepare-grid.md

#include "wf/pipeline.hpp"

namespace wf::flow {
/// Build pinned, aligned observations for scroll_solve. Repeat the same
/// request to resume. COMPLETE covers preparation only.
std::string scroll_prepare(const Path& config, const RunOptions& options);
} // namespace wf::flow
