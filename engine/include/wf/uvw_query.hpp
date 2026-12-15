#pragma once
/// @file
/// @brief Query UVW and XYZ coordinates.
///
/// Guide: docs/guides/surfaces/native-uvw-query.md
#include "wf/workflow.hpp"

namespace wf::flow {
/// Resolve an ordered batch in either direction, preserving invalid rows.
/// The output is a fresh directory containing QUERIES.json.
std::string query_uvw(const Path& config, const Path& output);
} // namespace wf::flow
