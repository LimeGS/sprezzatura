#pragma once

#include "wf/ridge.hpp"

#include <functional>

namespace wf::flow {

// Greedy linking visits each admissible edge once, with original node indices
// i < j. Add a finite, non-negative cost in samples before sorting the edges.
// Thinning, geometric admission, deduplication and bridges use the usual rules.
using RidgePenalty = std::function<double(std::uint32_t, std::uint32_t)>;

std::vector<std::vector<std::uint32_t>> ridge_chains_cost(std::span<const RidgeNode> nodes,
                                                         const RidgeOptions& options,
                                                         const RidgePenalty& penalty);

} // namespace wf::flow
