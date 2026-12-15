#pragma once
/// @file
/// @brief Project a TIFXYZ guide onto a field on the CPU.
///
/// Guide: docs/guides/surfaces/native-guide.md
#include "wf/workflow.hpp"

namespace wf::flow {
/// One root of the field level along a guide ray.
struct GuideRoot {
    Vec xyz_um;       ///< Root position in micrometres, XYZ.
    double error_um;  ///< Bound of the root position error in micrometres.
    bool one_sided;   ///< True if the root touches the interval from one side only.
};
/// Result of a root search along one guide ray.
struct GuideRay {
    std::string status;            ///< Outcome of the search.
    std::string reason;            ///< Why the ray was rejected, or empty.
    std::vector<GuideRoot> roots;  ///< Roots found in [lower, upper].
};

/// Guide strides of the native schedule for a field of the given shape.
Shape guide_stride_schedule(Shape shape);
/// Find the roots of field - level along origin + t * direction for t in [lower, upper].
GuideRay guide_ray_roots(const Array& field, const Array& mask, const Geometry& geometry,
                         Vec origin, Vec direction, double lower, double upper,
                         double tolerance_um, double level);
/// Build the guide mesh of a field level with nodes every stride samples.
Mesh build_guide(const Array& field, const Array& mask, const Geometry& geometry,
                 double level, std::size_t stride);
/// Run the guide projection of a config into output and return its report.
std::string project_guide(const Path& config, const Path& output);
} // namespace wf::flow
