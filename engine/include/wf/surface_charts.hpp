#pragma once
/// @file
/// @brief Divide a mesh into connected charts.
///
/// Guide: docs/guides/surfaces/native-surface-charts.md
#include "wf/workflow.hpp"

namespace wf::flow {
/// List of face indices.
using FaceList=std::vector<std::size_t>;
/// Connected components of the selected faces, sharing vertices.
std::vector<FaceList> face_components(const Mesh& m, const FaceList& indices);
/// Run split-charts: divide a mesh into connected charts in output.
std::string split_charts(const Path& config,const Path& output);
}
