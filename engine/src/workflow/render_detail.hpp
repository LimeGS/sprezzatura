#pragma once

#include "wf/workflow.hpp"

namespace wf::flow::render_detail {
// After read_tifxyz checks masks and values, each missing sample is NaN.
std::vector<float> intensity(const Path& directory, const Grid& grid, std::size_t layer_index);
} // namespace wf::flow::render_detail
