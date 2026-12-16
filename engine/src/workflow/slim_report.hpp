#pragma once

#include "../../backends/cuda/slim/slim.h"

#include <cstddef>

namespace wf::flow::slim {
// Check a resident solve against the independently validated input chart.
void check_report(const wf_slim_output_v1& out, std::size_t vertices,
                  std::size_t faces, std::size_t edges, int max_iterations);
} // namespace wf::flow::slim
