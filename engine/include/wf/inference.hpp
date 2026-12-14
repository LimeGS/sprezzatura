#pragma once
#include "wf/pipeline.hpp"

namespace wf::flow {
// Only a trusted caller may select the executable. No recipe contains a command.
std::string infer(const Path& config, const Path& provider, const Path& checkpoint,
                  const std::string& model, const std::string& device, const RunOptions&);
} // namespace wf::flow
