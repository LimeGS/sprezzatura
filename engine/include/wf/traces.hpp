// SPDX-License-Identifier: Apache-2.0
#pragma once
/// @file
/// @brief Trace fibres and prepare field priors.
///
/// Guide: docs/guides/field/native-traces.md
#include "wf/json.hpp"
#include <functional>

namespace wf::flow {

/// Inputs use ZYX storage. The final dimension of each vector field is XYZ.
/// Seed coordinates are fractional ZYX indices. Curves are physical XYZ.
std::vector<std::vector<Vec>> streamlines(const Array& presence,const Array& tangents,
    const Array& support,std::span<const Vec> seeds_zyx,const Geometry& grid,
    double threshold=.5,std::size_t max_steps=128);

/// Return [8,Z,Y,X] raw prediction values for a half-open reduced-grid box.
/// The callback supplies [8,32,32,32] model cores by full-grid ZYX origin.
Array lasagna_raw(Shape shape,Shape lo,Shape hi,std::size_t factor,
                  const std::function<Array(Shape)>& core);

/// Counted sheet density and normals from a cosine channel.
struct CountedDensity {
    Array density;  ///< Sheet density.
    Array normals;  ///< Unit normals, XYZ.
    Array support;  ///< Support mask.
};
/// Threshold a byte-valued cosine channel at 127 and trim the given halo.
CountedDensity density_normals(const Array& cosine,std::size_t halo=40);
/// Output order is grad_mag, nx, ny.
std::array<Array,3> encode_density(const CountedDensity&,unsigned scaledown,
                                  double encode_scale,double grad_mag_factor);

/// A prior resampled onto the destination grid, from prepare_prior.
struct PriorGrid {
    Array sampled;  ///< Prior sampled on the destination grid.
    Array valid;  ///< Mask of valid samples.
    Array gradient;  ///< Prior gradient, XYZ.
    Array defined;  ///< Mask of defined gradient samples.
    Array initial;  ///< Starting field.
    Array fixed;  ///< Fixed values. NaN marks a free node.
    Shape anchor{};  ///< Anchor node, ZYX.
    std::vector<Shape> owned;  ///< Chunk origins owned by this preparation, ZYX.
};
/// The prior and its observation mask share a source grid. Fallback and
/// support share a destination grid. Empty order selects all chunks in ZYX.
PriorGrid prepare_prior(const Array& prior,const Array& observed,const Geometry& source,
    const Array& fallback,const Array& support,const Geometry& destination,
    std::size_t chunk,std::span<const Shape> order={});

/// The prior gradient and its mask include a symmetric ZYX margin of
/// ceil(6 * mean(spacing) / spacing - 1e-9) on each axis.
Array sheet_inconsistent(const Array& normals,const Array& density,const Array& along,
    const Array& candidates,const Array& gradient,const Array& defined,Vec spacing,
    double max_disagreement=1,std::size_t min_probes=0);

/// Correction values sampled at points, from sample_correction.
struct CorrectionSamples {
    Json manifest;  ///< Correction manifest.
    std::vector<double> values;  ///< Value at each point.
    std::vector<bool> supported;  ///< True where the point lies inside support.
};
/// Check a correction against the supplied binding entries. Sample in the
/// physical XYZ frame of the sidecar. Values outside support are clamped.
CorrectionSamples sample_correction(const Path& directory,std::span<const Vec> points,
                                   const Json::Object& expected,bool allow_no_gain=false);
} // namespace wf::flow
