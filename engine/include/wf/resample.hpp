#pragma once

#include "wf/json.hpp"
#include "wf/prediction.hpp"

#include <optional>

namespace wf::flow {

// Input and output already use the same physical frame and field units.
// Interpolate signed gradients after orientation. The observation mask
// excludes samples with any unsupported, positive-weight corner. The
// probability helper below handles channel values without an observation mask.
Observations resample_observations(Observations source, const Geometry& source_grid,
                                   Shape shape, const Geometry& grid);
Array resample_qual(Array channels, const Geometry& source_grid,
                    Shape shape, const Geometry& grid);

struct LasagnaSampling {
    Shape base_shape_zyx{};
    Geometry base;
    std::size_t grad_mag{}, normals{}, cos{}; // log2 scaledown from base
    std::optional<std::size_t> presence;
    std::vector<std::array<std::size_t,6>> crops; // XYZ origin, XYZ size
};
LasagnaSampling parse_lasagna_sampling(const Json& spec);

// Channel arrays are sampled on independent grids. Validity is evaluated
// on the output grid. An optional presence product gates support at source.
LasagnaMaps sample_lasagna_maps(const Array& grad_mag, const Array& nx, const Array& ny,
                                const Array& cos, const Array& validity,
                                const LasagnaSampling& sampling, Shape shape,
                                const Geometry& grid, double encode_scale,
                                double grad_mag_factor, const Array& presence = {});
Observations sample_lasagna(const Array& grad_mag, const Array& nx, const Array& ny,
                            const Array& cos, const Array& validity,
                            const LasagnaSampling& sampling, Shape shape, const Geometry& grid,
                            double sheet_step, double encode_scale, double grad_mag_factor,
                            const Array& presence = {});

} // namespace wf::flow
