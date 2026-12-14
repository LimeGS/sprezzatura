#pragma once
#include "wf/json.hpp"

namespace wf::flow {
Json build_split(const Json& request);
std::string split_geometry(const Path& config,const Path& output);
Json build_fibre_split(const Json& request);
void validate_fibre_split(const Json& request,const Json& manifest);
std::string split_fibres(const Path& config,const Path& output);
}
