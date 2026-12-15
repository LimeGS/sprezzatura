#pragma once

#include "wf/solve.hpp"

#include <functional>
#include <cstdint>

namespace wf::flow {

// Chain coordinates use physical XYZ micrometres. An empty family is unlabelled.
struct FibreChain {
    std::int64_t id;
    std::string family;
    std::vector<Vec> points;
};
std::vector<FibreChain> read_fibre_chains(const Path& afv, const Path& geometry,
    const std::string& family, std::size_t max_fibres, std::uint64_t seed);

// Aligned prediction tile for detecting sheet changes. Scalars are ZYX,
// embedding channels are last. Feather defaults to 1 everywhere.
struct AfvTile {
    const Array& probability;
    const Array& phase;
    Shape offset_zyx{};
    const Array* embedding = nullptr;
    const Array* feather = nullptr;
    // Alternative to embedding, addressed by tile-local ZYX linear index.
    std::function<std::vector<double>(std::size_t)> embedding_at{};
};

struct AfvOptions {
    Path geometry_path{};    // JSON source and XYZ voxel frame, required if absent in AFV
    std::string source{};    // expected source URI when known
    const Array* support = nullptr; // optional binary ZYX mask on the destination grid
    std::size_t max_pairs = 1U << 20;
    std::span<const AfvTile> winding{};
    double cut_phase_turns = 0.45, cut_min_cosine = 0.25;
    std::size_t* cuts = nullptr; // optional output, written only on success
    Shape winding_shape{};
    const Geometry* winding_grid = nullptr; // separate calibrated map grid
    std::vector<double> lags_um{}; // optional same-fibre arc lengths in request order
    double long_weight = 1;
    std::function<bool(Shape)> support_at{}; // alternative to support, in grid ZYX
    // The caller holds the SHA-256 of the AFV from before this call and compares it
    // again after the call. The import then omits its own two digests of the file.
    bool caller_confirms = false;
};

// Keep the AFV v1 database, masks, tiles and callbacks valid and unchanged
// until return. The reader opens the database read-only. Each consecutive
// pair of samples on a supported curve adds one 16-slot equality constraint.
// The grid origin and spacing are XYZ micrometres. An empty set of supported
// pairs yields empty arrays, as for an unconstrained grid. Use a finite
// nonnegative weight. A pair limit violation throws without returning rows.
Constraints afv_constraints(const Path& file, Shape shape, const Geometry& grid,
                            double weight = 1.0, const AfvOptions& options = {});

// Streams at most 4096 rows at a time. Discard every page if the call throws.
void afv_pages(const Path& file, Shape shape, const Geometry& grid, double weight,
               const AfvOptions& options, const std::function<void(Constraints&&)>& emit);

} // namespace wf::flow
