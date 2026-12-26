#pragma once

#include "wf/workflow.hpp"

#include <array>
#include <cstddef>

namespace wf::flow::detail {

class ScopedPool;

struct ValidatedChart {
    std::array<double, 2> lo{};
    std::array<double, 2> hi{};
    bool metric_pass = false;
};

ValidatedChart flatten_validated(Mesh& mesh, bool strict);
ValidatedChart check_chart_bounds(const Mesh& mesh, bool enforce_distortion, ScopedPool* pool = nullptr);
Grid rasterize_validated(const Mesh& mesh, const ValidatedChart& box, std::size_t width, std::size_t height);
Grid rasterize_validated(const Mesh& mesh, const ValidatedChart& box, double pitch);
void write_validated_obj(const Path& path, const Mesh& mesh);

} // namespace wf::flow::detail
