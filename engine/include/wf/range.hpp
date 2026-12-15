#pragma once
/// @file
/// @brief Extract a continuous spiral surface.
///
/// Guide: docs/guides/surfaces/native-range.md

#include "wf/workflow.hpp"

namespace wf::flow {
/// Each command publishes a new directory and returns its JSON receipt.
/// Input paths in the JSON request are relative to the request file.
std::string extract_range(const Path& config,const Path& output);
/// Join extracted ranges into one continuous range.
std::string join_ranges(const Path& config,const Path& output);
/// Cut a range into smaller overlapping meshes.
std::string cut_range(const Path& config,const Path& output);
} // namespace wf::flow
