#pragma once

#include "wf/mesh.hpp"

namespace wf::flow::detail {
struct ChartCheck {
    std::size_t edges;
    bool metric_pass;
};

ChartCheck check_chart_details(const Mesh& mesh, bool enforce_distortion);
} // namespace wf::flow::detail
