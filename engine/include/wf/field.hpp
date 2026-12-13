#pragma once

#include "wf/consensus.hpp"
#include "wf/field.h"
#include "wf/grid.hpp"

namespace wf {
// A validated, resident block. Both backends use the same reduced right hand
// side and Jacobi inverse. No caller buffers are retained. The device ordinal
// and the output buffers are checked by the selected backend.
struct FieldSystem {
    explicit FieldSystem(const wf_field_input_v1& input);

    GridOperator grid;
    std::optional<ConsensusOperator> constraints;
    std::vector<std::uint8_t> fixed;
    Vector fixed_values, rhs, inverse, initial, reference_weight;

    // Vectors in the reduced space have zero at every fixed node.
    Vector matvec(std::span<const double> x) const;
};
}  // namespace wf
