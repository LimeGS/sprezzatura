#pragma once

#include "wf/ridge.hpp"

#include <functional>

namespace wf::flow {

// Cost-aware linking visits each admissible edge once, with original node indices
// i < j. Add a finite, non-negative cost in samples before sorting the edges.
// Thinning, geometric admission, deduplication and bridges use the usual rules.
using RidgePenalty = std::function<double(std::uint32_t, std::uint32_t)>;

std::vector<std::vector<std::uint32_t>> ridge_chains_cost(std::span<const RidgeNode> nodes,
                                                         const RidgeOptions& options,
                                                         const RidgePenalty& penalty);

// Approximate maximum-benefit matching of geometrically admissible node sides.
// A link earns twice the reach minus its geometric cost and penalty. Leaving a
// side unmatched earns zero. Resolve odd cycles in increasing cost order, then
// run a sparse auction on the resulting bipartite graph. Use the same options
// as ridge_chains_cost, including greedy=true to enable both-sided admission.
std::vector<std::vector<std::uint32_t>> ridge_chains_global(std::span<const RidgeNode> nodes,
                                                           const RidgeOptions& options,
                                                           const RidgePenalty& penalty);

} // namespace wf::flow
