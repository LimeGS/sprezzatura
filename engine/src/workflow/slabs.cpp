#include "wf/slabs.hpp"
#include "slabs_detail.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace wf::flow {
slabs::Volume::Volume(const Path& field, const Path& mask) : source(field) {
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
}

TurnField slabs::Volume::read(std::size_t start, std::size_t end) const {
    const Shape lo{start,0,0}, hi{end,size[1],size[2]};
    return {source.crop(lo,hi), support ? support->crop(lo,hi) : Array{}};
}

Mesh extract_slabs(const Path& field, const Path& mask, const Geometry& geometry,
                   double level, std::size_t slab_cells, double step,
                   const std::optional<TurnOptions>& turn) {
    if (!slab_cells || !std::isfinite(level))
        throw std::invalid_argument("positive slab depth and finite level required");
    const double iso = turn ? turn_level(level,*turn) : level;
    const slabs::Volume volume(field,mask);
    const auto& size = volume.size;
    slabs::Builder builder;
    for (std::size_t z = 0; z < size[0]-1;) {
        const auto next = z + std::min(size[0]-1-z,slab_cells);
        // The shared plane is sampled twice. Only the slab above owns the
        // cells starting there, so no triangle can be emitted twice.
        auto block = volume.read(z,next+1);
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
                                   std::size_t slab_cells) {
    const auto count=[&](){ return std::count(grid.mask.data.begin(),grid.mask.data.end(),1.); };
    const auto before=count();
    if (recover_head) {
        auto tail=spiral_grid(extract_slabs(field,mask,g,k-o.h,slab_cells,step,o),p);
        recover_turn_cut(tail,grid,field,mask,g,step,k,o,p,tolerance_um);
    }
    if (recover_tail) {
        auto head=spiral_grid(extract_slabs(field,mask,g,k+o.h,slab_cells,step,o),p);
        recover_turn_cut(grid,head,field,mask,g,step,k+o.h,o,p,tolerance_um);
    }
    return static_cast<std::size_t>(count()-before);
}
} // namespace wf::flow
