#pragma once
/// @file
/// @brief Import historical winding tiles.
///
/// Guide: docs/guides/field/native-winding-import.md

#include "wf/pipeline.hpp"

namespace wf::flow {
/// Import a winding-tiles-v1 manifest onto the recipe's prediction lattice.
/// Both entry points require a recipe without prior winding predictions.
/// On success the recipe owns the ordered sources, hashes and tile descriptors.
void import_winding(Recipe& recipe, const Path& manifest);
/// Check metadata and bind tile hashes without allocating a grid or decoding
/// members. The disk workflow checks member values and coverage incrementally.
void index_winding(Recipe& recipe, const Path& manifest);
/// Read and check one NPZ member of an indexed winding tile.
Array read_winding_member(const Source& source);
/// The returned reader retains the decompressed embedding. Supply a flat
/// tile-local ZYX index to retrieve a normalized vector.
std::function<std::vector<double>(std::size_t)> winding_embedding(const Source& source);
} // namespace wf::flow
