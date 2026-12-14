#pragma once

#include "amg.hpp"
#include "field_replay.hpp"
#include "wf/field.hpp"

#include <limits>

namespace wf::detail {
// A Schwarz tile reuses this reduced operator and preconditioner across
// sweeps. The caller refreshes fixed_values, rhs and initial before each solve.
wf_field_report_v1 run_pcg(const wf_field_input_v1& input, FieldSystem& system,
                           const Cycle& precondition, double* output,
                           double tolerance = std::numeric_limits<double>::infinity());
Matrix field_matrix(const wf_field_input_v1& input, const FieldSystem& system,
                    std::vector<std::size_t>& free, wf_field_preconditioner_v1& metadata,
                    const ScanRows& replay = {});

// Construct once per FP64 local solve. An empty cycle selects the existing
// diagonal multiply. Explicitly requested alternatives either build or throw.
Cycle field_preconditioner(const wf_field_input_v1& input, const FieldSystem& system,
                           int policy, wf_field_preconditioner_v1& metadata,
                           const ScanRows& replay = {});
}  // namespace wf::detail
