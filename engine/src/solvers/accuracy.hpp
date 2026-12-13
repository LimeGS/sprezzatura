#pragma once

#include "wf/field.h"

namespace wf::detail {
// Inputs must first pass FieldSystem validation. Every finite output is
// rounded outwards. Failure to enclose a residual gives positive infinity.
double field_factor(const wf_field_input_v1& input);
// Optional added intervals enclose an extra b - A x term, one per node.
double residual_upper(const wf_field_input_v1& input, const double* field, double* nominal = nullptr,
                      const double* added_lo = nullptr, const double* added_hi = nullptr);
double error_upper(double factor, double residual);
}  // namespace wf::detail
