#pragma once

#include "wf/mesh.hpp"

namespace wf::flow::detail {
class ScopedPool;
struct ChartCheck {
    std::size_t edges;
    bool metric_pass;
};

ChartCheck check_chart_details(const Mesh& mesh, bool enforce_distortion, ScopedPool* pool = nullptr);
} // namespace wf::flow::detail
