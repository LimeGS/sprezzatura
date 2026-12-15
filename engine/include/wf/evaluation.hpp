#pragma once
/// @file
/// @brief Freeze a candidate evaluation split.
///
/// Guide: docs/guides/models/native-evaluation.md
#include "wf/json.hpp"

namespace wf::flow {
/// Build a frozen geometry split manifest from a request.
Json build_split(const Json& request);
/// Run split-geometry: write split.json to a new output directory.
std::string split_geometry(const Path& config,const Path& output);
/// Build a frozen fibre-family split manifest from a request.
Json build_fibre_split(const Json& request);
/// Check that a fibre split manifest matches its request. Throws on a mismatch.
void validate_fibre_split(const Json& request,const Json& manifest);
/// Run split-fibres: write split.json to a new output directory.
std::string split_fibres(const Path& config,const Path& output);
}
