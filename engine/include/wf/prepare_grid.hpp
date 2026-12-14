#pragma once

#include "wf/pipeline.hpp"

namespace wf::flow {
// Build pinned, aligned observation files for scroll_solve. A paused
// preparation can be continued by repeating the same request.
std::string scroll_prepare(const Path& config, const RunOptions& options);
} // namespace wf::flow
