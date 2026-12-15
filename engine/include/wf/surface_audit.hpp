#pragma once
/// @file
/// @brief Check a rendered surface against the field and CT.
///
/// Guide: docs/guides/surfaces/native-surface-audit.md

#include "wf/workflow.hpp"

namespace wf::flow {
/// Check a native TIFXYZ product against a field and CT. Publish a report
/// in a fresh directory only after every configured numerical check passes.
std::string audit_surface(const Path& config, const Path& output);
} // namespace wf::flow
