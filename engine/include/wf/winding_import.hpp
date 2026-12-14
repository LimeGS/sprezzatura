#pragma once

#include "wf/pipeline.hpp"

namespace wf::flow {
// Import a winding-tiles-v1 archive onto the recipe's existing lattice.
void import_winding(Recipe& recipe, const Path& manifest);
Array read_winding_member(const Source& source);
std::function<std::vector<double>(std::size_t)> winding_embedding(const Source& source);
} // namespace wf::flow
