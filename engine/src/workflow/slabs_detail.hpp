#pragma once

#include "wf/slabs.hpp"
#include "wf/turn.hpp"
#include "wf/arrays.hpp"

#include <cstdint>
#include <vector>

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
    struct FallbackEntry {
        std::size_t key_a = 0;
        std::size_t key_b = 0;
        std::uint32_t val = 0;
    };
    Mesh mesh;
    std::size_t expected_z = 0;
    std::size_t expected_ny = 0;
    std::size_t expected_nx = 0;
    bool dense_seam = false;
    std::vector<std::uint32_t> seam_horiz;
    std::vector<std::uint32_t> seam_touched;
    std::vector<FallbackEntry> fallback_table;
    std::size_t fallback_count = 0;
    void append(const Array& field, const Array& mask, const Geometry& geometry,
                double level, std::size_t first_z);
    Mesh finish();
};

TurnField derive(Array field, Array mask, const Geometry& geometry, double sheet_step,
                 const TurnOptions& options, std::size_t first_z);
Mesh extract_turn_move(Array field, Array mask, const Geometry& geometry,
                       double sheet_step, double k, const TurnOptions& options);
void guard_cut(const Mesh& mesh, const Geometry& geometry, std::size_t nz, const TurnOptions& options);
} // namespace wf::flow::slabs
