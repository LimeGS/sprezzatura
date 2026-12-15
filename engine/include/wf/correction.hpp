#pragma once
/// @file
/// @brief Correct a winding field.
///
/// Guide: docs/guides/field/native-correction.md

#include "wf/workflow.hpp"

namespace wf::flow {

/// Fit one correction on explicit physical curves, score independent held-out
/// chains, and publish a fresh sidecar. The field and all inputs are read-only.
/// If requested, corrected.npy contains W + sheet_step * c at global nodes.
std::string correct_field(const Path& config, const Path& output);

} // namespace wf::flow
