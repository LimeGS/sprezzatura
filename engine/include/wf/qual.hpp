#pragma once

#include "wf/workflow.hpp"

namespace wf::flow {

struct QualResult {
    std::size_t curves{}, seeds{};
    Array nodes, coefficients, weights;
};

// V, H probabilities on the observation grid in [2,Z,Y,X] order.
// Each output row compares two trilinear field samples along a validated fibre.
// Targets default to zero and the rows do not belong to consensus groups.
QualResult qual_constraints(const Array& probability, const Geometry& geometry,
                            double weight = 3., int downsample = 2);

} // namespace wf::flow
