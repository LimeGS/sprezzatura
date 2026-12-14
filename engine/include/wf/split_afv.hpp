#pragma once

#include "wf/workflow.hpp"

namespace wf::flow {
// Select whole AFV fibres by physical XYZ box. Publish all tiles together.
std::string export_afv(const Path& config,const Path& output);
std::string split_afv(const Path& config, const Path& output);
} // namespace wf::flow
