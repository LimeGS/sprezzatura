#pragma once

#include "wf/slabs.hpp"
#include "wf/turn.hpp"
#include "wf/arrays.hpp"

#include <map>

namespace wf::flow::slabs {
struct Volume {
    ArrayReader source;
    std::optional<ArrayReader> support, target;
    Shape size{};
    Volume(const Path& field, const Path& mask, const SlabGuardOptions& guard = {});
    TurnField read(std::size_t start, std::size_t end) const;
    TurnField read_guarded(std::size_t start, std::size_t end, const Geometry& geometry,
                           const SlabGuardOptions& guard, std::size_t* excised = nullptr) const;
};

// Intersections on an exact node use (id,id). All other keys are ordered
// global lattice endpoint IDs. The next slab reuses the last plane's keys.
struct Builder {
    Mesh mesh;
    std::map<std::array<std::size_t,2>,std::size_t> points;
    void append(const Array& field, const Array& mask, const Geometry& geometry,
                double level, std::size_t first_z);
    Mesh finish();
};

TurnField derive(Array field, Array mask, const Geometry& geometry, double sheet_step,
                 const TurnOptions& options, std::size_t first_z);
void guard_cut(const Mesh& mesh, const Geometry& geometry, std::size_t nz, const TurnOptions& options);
} // namespace wf::flow::slabs
