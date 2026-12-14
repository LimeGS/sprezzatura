#pragma once
#include "wf/pipeline.hpp"

namespace wf::flow {
// The provider path is selected explicitly by the trusted caller.
std::string infer_tiles(const Path& config,const Path& provider,const Path& checkpoint,
                        const std::string& model,const std::string& device,const RunOptions&);
} // namespace wf::flow
