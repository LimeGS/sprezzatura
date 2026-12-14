#pragma once

#include "wf/pipeline.hpp"

namespace wf::flow::projection {
// Share the CLI's validation for a field that has yet to be generated.
Recipe preview(const Json& source, const Json& volume, const Path& ct, bool shared);
void validate_levels(const Json::List& levels);
double validate_stitch(const Recipe& checked, const Json& input, const Json::List& levels);
} // namespace wf::flow::projection
