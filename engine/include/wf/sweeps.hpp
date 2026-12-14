#pragma once

#include "wf/pipeline.hpp"

namespace wf::flow {
// Resume a full-domain prepared grid solve. RunOptions::iterations is an
// absolute sweep target. Only a complete saved residual can yield COMPLETE.
std::string scroll_solve(const Path& config, const RunOptions& options);
} // namespace wf::flow
