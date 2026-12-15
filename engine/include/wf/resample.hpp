#pragma once
/// @file
/// @brief Calibrated prediction sampling.
///
/// Guide: docs/guides/models/native-resample.md

#include "wf/json.hpp"
#include "wf/prediction.hpp"

#include <optional>

namespace wf::flow {

/// Input and output already use the same physical frame and field units.
/// Interpolate signed gradients after orientation. The observation mask
/// excludes samples with any unsupported, positive-weight corner. The
/// probability helper below handles channel values without an observation mask.
Observations resample_observations(Observations source, const Geometry& source_grid,
                                   Shape shape, const Geometry& grid);
/// Resample Qual channels onto the output grid.
Array resample_qual(Array channels, const Geometry& source_grid,
                    Shape shape, const Geometry& grid);

/// Scale levels and crops of the Lasagna channels.
struct LasagnaSampling {
    Shape base_shape_zyx{};          ///< Shape of the base level, ZYX.
    Geometry base;                   ///< Placement of the base level.
    std::size_t grad_mag{};          ///< log2 scaledown of grad_mag from base.
    std::size_t normals{};           ///< log2 scaledown of nx and ny from base.
    std::size_t cos{};               ///< log2 scaledown of cos from base.
    std::optional<std::size_t> presence;  ///< log2 scaledown of the presence product, if any.
    std::vector<std::array<std::size_t,6>> crops; ///< XYZ origin, XYZ size
};
/// Read the `lasagna.sampling` section of a recipe.
LasagnaSampling parse_lasagna_sampling(const Json& spec);

/// Channel arrays are sampled on independent grids. Validity is evaluated
/// on the output grid. An optional presence product gates support at source.
LasagnaMaps sample_lasagna_maps(const Array& grad_mag, const Array& nx, const Array& ny,
                                const Array& cos, const Array& validity,
                                const LasagnaSampling& sampling, Shape shape,
                                const Geometry& grid, double encode_scale,
                                double grad_mag_factor, const Array& presence = {});
/// Sample the Lasagna maps and convert them to observations with sheet_step.
Observations sample_lasagna(const Array& grad_mag, const Array& nx, const Array& ny,
                            const Array& cos, const Array& validity,
                            const LasagnaSampling& sampling, Shape shape, const Geometry& grid,
                            double sheet_step, double encode_scale, double grad_mag_factor,
                            const Array& presence = {});

} // namespace wf::flow
