#pragma once
/// @file
/// @brief Export aligned UVW images.
///
/// Guide: docs/guides/surfaces/native-uvw.md
#include "wf/workflow.hpp"

namespace wf::flow {
/// Publish a diagnostic aligned stack. Keep inputs immutable and repeat the
/// same request to validate and resume completed levels. Throws on failure.
std::string export_uvw(const Path& config, const Path& output);
/// Use revision-bound inputs after the worker validates the complete project trees.
std::string export_project_uvw(const Path& config, const Path& output);
} // namespace wf::flow
