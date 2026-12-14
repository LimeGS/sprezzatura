#pragma once

#include "wf/restrict.h"

#include <cstdint>
#include <map>

namespace wf {
// Common label map for all pages of one window. The caller gathers it
// from original support before restricting any page of the archive.
using StencilLabels = std::map<std::int64_t, std::int64_t>;

int restrict_page(const wf_stencils_v1* source, const std::int64_t* low,
                  const std::int64_t* high, const StencilLabels* labels,
                  wf_stencil_plan_v1** plan, wf_stencil_view_v1* view, char* error);
}  // namespace wf
