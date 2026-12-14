#pragma once

#include "wf/pipeline.hpp"

namespace wf::flow {
// Import a winding-tiles-v1 archive onto the recipe's existing lattice.
void import_winding(Recipe& recipe, const Path& manifest);
// Check metadata and bind tile hashes without allocating a grid or decoding
// members. The disk workflow checks member values and coverage incrementally.
void index_winding(Recipe& recipe, const Path& manifest);
Array read_winding_member(const Source& source);
std::function<std::vector<double>(std::size_t)> winding_embedding(const Source& source);
} // namespace wf::flow
