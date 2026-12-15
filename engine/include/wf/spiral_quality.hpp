#pragma once
/// @file
/// @brief Check spiral geometry.
///
/// Guide: docs/guides/surfaces/native-spiral-quality.md
#include "wf/workflow.hpp"

namespace wf::flow {
/// Evaluate open, aligned spiral turns in physical XYZ micrometres.
/// Publish SPIRAL-QUALITY.json in a new directory and return its JSON text.
/// The diagnostic report makes no claim about physical layer separation.
std::string spiral_quality(const Path& config, const Path& output);
} // namespace wf::flow
