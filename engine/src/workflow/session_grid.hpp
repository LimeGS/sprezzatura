#pragma once

#include "wf/prepared.hpp"
#include "wf/solve.hpp"

namespace wf::flow::session_grid {

// Quadratic grids with optional hard anchors and nodal references.
// Read the checkpoint field before publication and the NPY products on replay.
Verification verify(const Path& prepared, const Path& solved, Shape shape,
                    const Geometry&, const SolveOptions&, const PagedVector* pending = nullptr,
                    const Path& fixed_path = {}, const Path& prior_path = {},
                    const Path& weight_path = {});
struct ObservedGrid {
    std::array<PagedVector, 3> target;
    PagedVector weights;
    PagedVector fixed, reference, penalty;
    std::size_t penalties = 0;
    std::size_t observed = 0;
    std::size_t anchors = 0;
};
ObservedGrid stage_grid(const Path& dir, Shape shape, const Path& target,
                        const Path& weights, const Path& mask, const Path& fixed = {},
                        const Path& reference = {}, const Path& penalty = {});
void prepare_grid_rows(const Path& output, Shape shape, const Geometry&, const ObservedGrid&);
void save_field(const Path&, Shape, const PagedVector&);

}  // namespace wf::flow::session_grid
