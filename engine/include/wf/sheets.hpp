#pragma once

#include "wf/pipeline.hpp"

namespace wf::flow {

// The same invocation resumes a partial sweep or verifies a finished one.
std::string run_sheets(const Path& config, const RunOptions& options);

} // namespace wf::flow
