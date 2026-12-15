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

/// Audit a scroll_solve workspace under a shared lock with the original
/// prepared recipe and executable SHA-256. Recompute the latest FP64 residual
/// in bounded windows and return its verified COMPLETE or PAUSED receipt.
/// Never resume or repair. Throw for missing, changed or inconsistent data.
std::string verify_sweeps(const Path& config, const Path& output, const std::string& binary_sha256);
} // namespace wf::flow
