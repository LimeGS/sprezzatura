#pragma once
#include "wf/workflow.hpp"

namespace wf::flow {
using FaceList=std::vector<std::size_t>;
std::vector<FaceList> face_components(const Mesh& m, const FaceList& indices);
std::string split_charts(const Path& config,const Path& output);
}
