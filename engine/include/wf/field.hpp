#pragma once
/// @file
/// @brief Resident field system and residual used by both backends.
///
/// Guide: docs/ref/field-cpu.md

#include "wf/consensus.hpp"
#include "wf/field.h"
#include "wf/grid.hpp"

namespace wf {
namespace detail { struct FieldReplay; }
/// A validated, resident block. Both backends use the same reduced right hand
/// side and Jacobi inverse. No caller buffers are retained. The device ordinal
/// and the output buffers are checked by the selected backend.
struct FieldSystem {
    /// Validate the input and build the reduced system.
    explicit FieldSystem(const wf_field_input_v1& input);

    GridOperator grid;                             ///< Gradient and pair operator.
    std::optional<ConsensusOperator> constraints;  ///< CSR constraint rows, if any.
    std::vector<std::uint8_t> fixed;               ///< 1 for each fixed node.
    Vector fixed_values;                           ///< Value of each fixed node, zero elsewhere.
    Vector rhs;                                    ///< Reduced right-hand side.
    Vector inverse;                                ///< Jacobi inverse diagonal.
    Vector initial;                                ///< Starting field.
    Vector reference_weight;                       ///< Weight of the reference term.

    /// Vectors in the reduced space have zero at every fixed node.
    /// The vectors still have grid.nodes() entries in flat ZYX order.
    Vector matvec(std::span<const double> x) const;

private:
    friend struct detail::FieldReplay;
    FieldSystem(const wf_field_input_v1& input, const detail::FieldReplay* extra);
    Vector matvec(std::span<const double> x, const detail::FieldReplay* extra) const;
};

/// Full b - A x before masking. Residuals on a crop need neither a gauge
/// nor a positive free diagonal. Field blocks express penalties as CSR rows.
Vector field_residual(const wf_field_input_v1& input, std::span<const double> values);
}  // namespace wf
