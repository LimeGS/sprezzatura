#pragma once

#include "wf/prepared.hpp"
#include "wf/solve.hpp"

namespace wf::flow::session_grid {

// Prepared quadratic grids with optional full-grid hard anchors and no extra rows.
// Read the checkpoint field before publication and the NPY products on replay.
Verification verify(const Path& prepared, const Path& solved, Shape shape,
                    const Geometry&, const SolveOptions&, const PagedVector* pending = nullptr,
                    const Path& fixed_path = {});
void save_field(const Path&, Shape, const PagedVector&);

}  // namespace wf::flow::session_grid
