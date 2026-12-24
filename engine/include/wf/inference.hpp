#pragma once
/// @file
/// @brief Run an explicit model provider.
///
/// Guide: docs/guides/models/native-infer.md
#include "wf/pipeline.hpp"

namespace wf::flow {
namespace detail {
void check_inference_device(const std::string& device);
}
/// The trusted caller selects an absolute executable path. The child inherits
/// caller privileges. The recipe supplies data only. On success, return a JSON
/// receipt for one published window. Validation failures throw without fallback.
std::string infer(const Path& config, const Path& provider, const Path& checkpoint,
                  const std::string& model, const std::string& device, const RunOptions&);
} // namespace wf::flow
