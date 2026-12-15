#pragma once
#include "wf/workflow.hpp"

namespace wf::flow {
struct GuideRoot {
    Vec xyz_um;
    double error_um;
    bool one_sided;
};
struct GuideRay {
    std::string status, reason;
    std::vector<GuideRoot> roots;
};

Shape guide_stride_schedule(Shape shape);
GuideRay guide_ray_roots(const Array& field, const Array& mask, const Geometry& geometry,
                         Vec origin, Vec direction, double lower, double upper,
                         double tolerance_um, double level);
Mesh build_guide(const Array& field, const Array& mask, const Geometry& geometry,
                 double level, std::size_t stride);
std::string project_guide(const Path& config, const Path& output);
} // namespace wf::flow
