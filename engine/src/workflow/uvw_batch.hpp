#pragma once
#include "wf/workflow.hpp"

namespace wf::flow::uvw_detail {
struct Result {
    std::string cause;
    Vec coordinates{}, barycentric{};
    std::size_t face{};
};
std::vector<Result> resolve(const Path& source, const Path& mask, Geometry geometry,
                            const Mesh& mesh, double reference, std::array<double,2> band,
                            bool inverse, std::span<const Vec> points);
} // namespace wf::flow::uvw_detail
