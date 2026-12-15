#pragma once
#include "wf/workflow.hpp"

namespace wf::flow {
// Fit verified patches to open spiral turns, then publish fresh grids.
// Input and output XYZ coordinates are in micrometres.
std::string splice_turns(const Path& config, const Path& output);
} // namespace wf::flow
