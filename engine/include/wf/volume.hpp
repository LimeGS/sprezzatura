#pragma once
#include "wf/pipeline.hpp"

namespace wf::flow {
// One resumable execution from bounded preparation or existing observations
// through global disk sweeps and an explicit single or multi-level product.
std::string scroll_run(const Path& config, const RunOptions& options);
} // namespace wf::flow
