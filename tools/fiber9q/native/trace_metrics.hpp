// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "wf/json.hpp"
#include <array>
#include <cstdint>
#include <vector>

namespace f9trace {

struct Point { double x, y, z; };
struct Curve {
    int family;           // 1 = V, 2 = H, 255 = ambiguous human family
    std::int64_t parent;  // Original human tree ID. Ignored for predictions.
    std::vector<Point> points;
};

// Physical ownership boundaries in voxel-centre coordinates, one list per X,Y,Z axis.
using Seams = std::array<std::vector<double>, 3>;

// One cube. Coordinates and tolerance in 9 µm samples, distances in the report in µm.
// Each distinct human run remains a separate curve, including runs from the same tree.
wf::flow::Json score(const std::vector<Curve>& truth, const std::vector<Curve>& prediction,
                     double tolerance, const Seams& seams = {});

} // namespace f9trace
