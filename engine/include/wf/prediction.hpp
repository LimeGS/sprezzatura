#pragma once
/// @file
/// @brief Adapters from prediction maps to field observations.
///
/// Guide: docs/guides/models/native-prediction.md

#include "wf/workflow.hpp"

#include <string_view>

namespace wf::flow {

/// Pass 2ZYX or ZYX2 explicitly, vertical then horizontal. The returned
/// array uses 2ZYX and preserves the input dtype. Validate even masked values.
Array qual_channels(Array probability, std::string_view layout);

/// Decode the normal at a channel node before interpolating directors.
std::array<float,3> lasagna_direction(double nx, double ny);

/// Density uses turns per micrometre. Normals have trailing XYZ components.
/// surface_phase holds cos / 255. This scalar differs from phase in turns.
struct LasagnaMaps {
    Array density;        ///< Sheet density in turns per micrometre.
    Array normals;        ///< Unit normals, XYZ last.
    Array support;        ///< Valid nodes.
    Array surface_phase;  ///< cos / 255. Not a phase in turns.
};

/// Decode the encoded Lasagna channels on their common grid.
LasagnaMaps decode_lasagna(const Array& grad_mag, const Array& nx, const Array& ny,
                           const Array& cos, const Array& validity, const Geometry& geometry,
                           double encode_scale, double grad_mag_factor);

/// Aligned full-resolution Lasagna products. Spacing is the input pitch in um.
Observations lasagna(const Array& grad_mag, const Array& nx, const Array& ny, const Array& cos,
                     const Array& validity, const Geometry& geometry, double sheet_step,
                     double encode_scale, double grad_mag_factor);

/// Aligned SD2 / Qual surface presence. An omitted validity mask means all valid.
Observations from_presence(const Array& probability, const Geometry& geometry,
                           double sheet_step, const Array& validity = {});

} // namespace wf::flow
