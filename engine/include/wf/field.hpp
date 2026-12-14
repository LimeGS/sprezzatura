#pragma once

#include "wf/consensus.hpp"
#include "wf/field.h"
#include "wf/grid.hpp"

namespace wf {
namespace detail { struct FieldReplay; }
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
    // The vectors still have grid.nodes() entries in flat ZYX order.
    Vector matvec(std::span<const double> x) const;

private:
    friend struct detail::FieldReplay;
    FieldSystem(const wf_field_input_v1& input, const detail::FieldReplay* extra);
    Vector matvec(std::span<const double> x, const detail::FieldReplay* extra) const;
};

// Full b - A x before masking. Residuals on a crop need neither a gauge
// nor a positive free diagonal. Field blocks express penalties as CSR rows.
Vector field_residual(const wf_field_input_v1& input, std::span<const double> values);
}  // namespace wf
