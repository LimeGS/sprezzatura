#pragma once
/// @file
/// @brief Recover a historical winding field.
///
/// Guide: docs/guides/field/native-recovery.md

#include "wf/workflow.hpp"

namespace wf::flow {
/// Transfer the field from a stopped, digest-pinned historical block run.
/// The source stays read-only. A restart begins a new numerical trajectory.
std::string recover_field(const Path& config, const Path& output,
                          const std::string& binary_sha256);
} // namespace wf::flow
