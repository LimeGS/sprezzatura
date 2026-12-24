#pragma once
/// @file
/// @brief AFV fibre constraints for a field solve.
///
/// Guide: docs/guides/field/native-afv.md

#include "wf/solve.hpp"

#include <functional>
#include <cstdint>

namespace wf::flow {

/// Chain coordinates use physical XYZ micrometres. An empty family is unlabelled.
struct FibreChain {
    std::int64_t id;  ///< Fibre ID.
    std::string family;  ///< Fibre family label, or empty.
    std::vector<Vec> points;  ///< Points in physical XYZ micrometres.
};
/// Read up to max_fibres chains of a family from an AFV archive. seed selects the sample.
std::vector<FibreChain> read_fibre_chains(const Path& afv, const Path& geometry,
    const std::string& family, std::size_t max_fibres, std::uint64_t seed);

/// Aligned prediction tile for detecting sheet changes. Scalars are ZYX,
/// embedding channels are last. Feather defaults to 1 everywhere.
struct AfvTile {
    const Array& probability;  ///< Surface probability, ZYX.
    const Array& phase;  ///< Winding phase, ZYX.
    Shape offset_zyx{};  ///< Tile origin in the destination grid, ZYX.
    const Array* embedding = nullptr;  ///< Optional embedding, channels last.
    const Array* feather = nullptr;  ///< Optional feather weights.
    /// Alternative to embedding, addressed by tile-local ZYX linear index.
    std::function<std::vector<double>(std::size_t)> embedding_at{};
};

/// Options of afv_constraints and afv_pages.
struct AfvOptions {
    Path geometry_path{};    ///< JSON source and XYZ voxel frame, required if absent in AFV
    std::string source{};    ///< expected source URI when known
    const Array* support = nullptr; ///< optional binary ZYX mask on the destination grid
    std::size_t max_pairs = 1U << 20;  ///< Largest number of pairs. More pairs throw.
    std::span<const AfvTile> winding{};  ///< Aligned prediction tiles for winding cuts.
    double cut_phase_turns = 0.45;  ///< Phase difference in turns that cuts a pair.
    double cut_min_cosine = 0.25;  ///< Smallest embedding cosine that keeps a pair.
    std::size_t* cuts = nullptr; ///< optional output, written only on success
    Shape winding_shape{};  ///< Shape of the winding map grid, ZYX.
    const Geometry* winding_grid = nullptr; ///< separate calibrated map grid
    std::vector<double> lags_um{}; ///< optional same-fibre arc lengths in request order
    double long_weight = 1;  ///< Weight of long same-fibre pairs.
    std::function<bool(Shape)> support_at{}; ///< alternative to support, in grid ZYX
    /// True when the caller holds the SHA-256 of the AFV from before this call and
    /// compares it again after the call. The import then omits its own two digests of the file.
    bool caller_confirms = false;
};

/// Select the AFV short-pair weight: "afv-v1" gives 1, "recipe-v1" gives 3.
double afv_weight(const std::string& profile);

/// Keep the AFV v1 database, masks, tiles and callbacks valid and unchanged
/// until return. The reader opens the database read-only. Each consecutive
/// pair of samples on a supported curve adds one 16-slot equality constraint.
/// The grid origin and spacing are XYZ micrometres. An empty set of supported
/// pairs yields empty arrays, as for an unconstrained grid. Use a finite
/// nonnegative weight. A pair limit violation throws without returning rows.
Constraints afv_constraints(const Path& file, Shape shape, const Geometry& grid,
                            double weight = 1.0, const AfvOptions& options = {});

/// Streams at most 4096 rows at a time. Discard every page if the call throws.
void afv_pages(const Path& file, Shape shape, const Geometry& grid, double weight,
               const AfvOptions& options, const std::function<void(Constraints&&)>& emit);

} // namespace wf::flow
