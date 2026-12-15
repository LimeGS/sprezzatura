#pragma once
/// @file
/// @brief From a calibrated CT to a verified sheet.
///
/// Guide: docs/tutorials/native-volume.md
#include "wf/pipeline.hpp"

namespace wf::flow {
/// Resume from bounded preparation or existing observations. Only a converged
/// global disk solve can supply a single-level or multi-level product.
/// A COMPLETE receipt leaves physical review unassessed.
std::string scroll_run(const Path& config, const RunOptions& options);
} // namespace wf::flow
