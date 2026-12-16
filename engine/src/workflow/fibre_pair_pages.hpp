// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "wf/fibre_pairs.hpp"
#include "wf/pipeline.hpp"

namespace wf::flow {

// Share the resident recipe and its physical frame with the disk solver.
// Each caller resolves and pins the pair file relative to its own config.
void parse_fibre_pairs(const Json& fibres, Recipe& recipe, bool has_winding = false,
                       bool has_embedding = false);
FibrePairOptions fibre_pair_options(const Recipe& recipe);

// The support callback is serial. Discard every page if the import throws.
void fibre_pair_pages(const Recipe& recipe, const std::function<bool(Shape)>& support_at,
                      const std::function<void(Constraints&&)>& emit);

} // namespace wf::flow
