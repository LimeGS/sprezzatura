#pragma once
/// @file
/// @brief Multi-window model inference.
///
/// Guide: docs/guides/models/native-infer-tiles.md
#include "wf/pipeline.hpp"

namespace wf::flow {
/// The trusted caller selects an absolute provider path. Keep the provider,
/// checkpoint, CT and recipe unchanged across retries. The JSON result reports
/// PAUSED or PREDICTED. A completed retry verifies tiles without starting a model.
std::string infer_tiles(const Path& config,const Path& provider,const Path& checkpoint,
                        const std::string& model,const std::string& device,const RunOptions&);
} // namespace wf::flow
