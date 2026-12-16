#include "wf/mesh.hpp"
#include "wf/slabs.hpp"
#include "slabs_detail.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace wf::flow {
slabs::Volume::Volume(const Path& field, const Path& mask, const SlabGuardOptions& guard) : source(field) {
    if (source.shape().size() != 3) throw std::invalid_argument("expected a scalar ZYX field");
    std::copy_n(source.shape().begin(),3,size.begin());
    std::size_t count = 1;
    for (auto n : size) {
        if (n < 2 || n > std::numeric_limits<std::size_t>::max()/count)
            throw std::invalid_argument("invalid or oversized slab grid");
        count *= n;
    }
    if (!mask.empty()) {
        support.emplace(mask);
        if (support->shape() != source.shape()) throw std::invalid_argument("slab support shape mismatch");
    }
    if (guard.min_target_cosine) {
        if (guard.target.empty()) throw std::invalid_argument("target-normal guard requires a target path");
        target.emplace(guard.target);
        if (target->shape() != std::vector<std::size_t>{size[0], size[1], size[2], 3})
            throw std::invalid_argument("slab target shape mismatch");
    }
}

TurnField slabs::Volume::read(std::size_t start, std::size_t end) const {
    const Shape lo{start,0,0}, hi{end,size[1],size[2]};
    return {source.crop(lo,hi), support ? support->crop(lo,hi) : Array{}};
}

TurnField slabs::Volume::read_guarded(std::size_t start, std::size_t end, const Geometry& geometry,
                                      const SlabGuardOptions& guard, std::size_t* excised) const {
    if (!guard.active()) return read(start, end);
    auto block = read(start, end);
    const std::size_t dz = end - start;
    const std::size_t plane = size[1] * size[2];
    const Array original = block.mask;
    Array guarded = original.shape.empty()
        ? Array{block.field.shape, std::vector<double>(block.field.data.size(), 1.0)}
        : original;
    auto crop_target = [&](std::size_t z0, std::size_t z1) -> Array {
        if (!target) return {};
        const std::array<std::size_t, 4> lo4{z0, 0, 0, 0}, hi4{z1, size[1], size[2], 3};
        return target->crop(lo4, hi4);
    };
    if (dz >= 2)
        guarded = guard_surface_cells(block.field, guarded, geometry, guard.max_cell_span,
                                      crop_target(start, end), guard.min_target_cosine);
    if (start > 0) {
        const auto lo = read(start - 1, start + 1);
        const auto lo_m = guard_surface_cells(lo.field, lo.mask, geometry, guard.max_cell_span,
                                              crop_target(start - 1, start + 1), guard.min_target_cosine);
        for (std::size_t k = 0; k < plane; ++k)
            if (lo_m.data[plane + k] == 0) guarded.data[k] = 0;
    }
    if (end < size[0]) {
        const auto hi = read(end - 1, end + 1);
        const auto hi_m = guard_surface_cells(hi.field, hi.mask, geometry, guard.max_cell_span,
                                              crop_target(end - 1, end + 1), guard.min_target_cosine);
        const std::size_t offset = (dz - 1) * plane;
        for (std::size_t k = 0; k < plane; ++k)
            if (hi_m.data[k] == 0) guarded.data[offset + k] = 0;
    }
    if (excised) {
        const std::size_t own_end = (end == size[0] ? dz : dz - 1) * plane;
        for (std::size_t k = 0; k < own_end; ++k) {
            const bool before = original.shape.empty() || original.data[k] != 0;
            if (before && guarded.data[k] == 0) ++(*excised);
        }
    }
    return {std::move(block.field), std::move(guarded)};
}

Mesh extract_slabs(const Path& field, const Path& mask, const Geometry& geometry,
                   double level, std::size_t slab_cells, double step,
                   const std::optional<TurnOptions>& turn,
                   const SlabGuardOptions& guard, std::size_t* excised) {
    if (excised) *excised = 0;
    if (!slab_cells || !std::isfinite(level))
        throw std::invalid_argument("positive slab depth and finite level required");
    const double iso = turn ? turn_level(level,*turn) : level;
    const slabs::Volume volume(field, mask, guard);
    const auto& size = volume.size;
    slabs::Builder builder;
    for (std::size_t z = 0; z < size[0]-1;) {
        const auto next = z + std::min(size[0]-1-z,slab_cells);
        // The shared plane is sampled twice. Only the slab above owns the
        // cells starting there, so no triangle can be emitted twice.
        auto block = volume.read_guarded(z, next + 1, geometry, guard, excised);
        if (turn) block = slabs::derive(std::move(block.field),std::move(block.mask),
                                        geometry,step,*turn,z);
        builder.append(block.field,block.mask,geometry,iso,z);
        z = next;
    }
    auto mesh = builder.finish();
    if (turn) slabs::guard_cut(mesh,geometry,size[0],*turn);
    return mesh;
}

std::size_t recover_turn_neighbors(Grid& grid,const Path& field,const Path& mask,const Geometry& g,
                                   double step,double k,const TurnOptions& o,const SpiralOptions& p,
                                   double tolerance_um,bool recover_head,bool recover_tail,
                                   std::size_t slab_cells,const SlabGuardOptions& guard) {
    const auto count=[&](){ return std::count(grid.mask.data.begin(),grid.mask.data.end(),1.); };
    const auto before=count();
    if (recover_head) {
        auto tail=spiral_grid(extract_slabs(field,mask,g,k-o.h,slab_cells,step,o,guard),p);
        recover_turn_cut(tail,grid,field,mask,g,step,k,o,p,tolerance_um,guard);
    }
    if (recover_tail) {
        auto head=spiral_grid(extract_slabs(field,mask,g,k+o.h,slab_cells,step,o,guard),p);
        recover_turn_cut(grid,head,field,mask,g,step,k+o.h,o,p,tolerance_um,guard);
    }
    return static_cast<std::size_t>(count()-before);
}
} // namespace wf::flow
