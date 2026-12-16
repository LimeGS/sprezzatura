// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include <vector>

namespace f9trace {
/// Outputs at the nearest voxel to the original, unshifted ridge position.
struct Aux {
    float centre;        ///< Centre probability.
    float direction[3];  ///< Unoriented XYZ vector, before normalisation.
    float offset[3];     ///< XYZ displacement from voxel centre, in samples.
    float affinity[6];   ///< Positive Z,Y,X at one sample, then Z,Y,X at four samples.
};
using AuxRows = std::array<std::vector<Aux>, 2>;
} // namespace f9trace
