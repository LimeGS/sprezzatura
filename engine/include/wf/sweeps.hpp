#pragma once
/// @file
/// @brief Global sweeps over a prepared grid.
///
/// Guide: docs/guides/field/native-sweeps.md

#include "wf/pipeline.hpp"

namespace wf::flow {
/// Resume a full-domain prepared grid solve. RunOptions::iterations is an
/// absolute sweep target. Dense priors, seeds, anchors and pairs are read
/// in crops. Stencils are paged. Active groups must fit in local memory.
/// Only a complete saved residual can yield COMPLETE.
std::string scroll_solve(const Path& config, const RunOptions& options);
} // namespace wf::flow
