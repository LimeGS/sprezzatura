#pragma once
/// @file
/// @brief Build and check a CT sheet atlas.
///
/// Guide: docs/guides/surfaces/native-atlas.md
#include "wf/workflow.hpp"

namespace wf::flow {
/// Compose independent UV sheets from a shared CT. Optional queries and
/// replay compare the same geometry, layout and verified CT intensities.
std::string build_atlas(const Path& config,const Path& output);
} // namespace wf::flow
