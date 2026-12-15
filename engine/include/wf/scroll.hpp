#pragma once
/// @file
/// @brief Scroll planning and execution.
///
/// Guide: docs/guides/field/native-scroll.md
#include "wf/pipeline.hpp"

namespace wf::flow {

/// Geometric plan over a selected isotropic CT level. Node indices are
/// inclusive, CT regions and native array crops have exclusive upper bounds.
std::string scroll_plan(const Path& config);

/// Solve independent tiles in plan order. Repeating the same invocation
/// resumes a partial workspace or verifies a completed one. Global convergence
/// requires an explicit refinement solve after the join.
std::string scroll_tiles(const Path& config, const RunOptions& options);

/// Require a terminal receipt and replay integrity checks without resuming
/// or creating any stage. Returns the verified terminal receipt as JSON.
std::string verify_scroll_seal(const Path& root,const std::string& binary_sha256);

} // namespace wf::flow
