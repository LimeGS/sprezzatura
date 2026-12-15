#pragma once
/// @file
/// @brief Split a fibre archive into physical tiles.
///
/// Guide: docs/guides/field/native-split-afv.md

#include "wf/workflow.hpp"

namespace wf::flow {
/// Select whole AFV fibres by physical XYZ box. Publish all tiles together.
std::string export_afv(const Path& config,const Path& output);
/// Split a fibre archive into physical tiles and publish them together.
std::string split_afv(const Path& config, const Path& output);
} // namespace wf::flow
