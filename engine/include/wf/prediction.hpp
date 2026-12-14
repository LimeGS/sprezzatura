#pragma once

#include "wf/workflow.hpp"

#include <string_view>

namespace wf::flow {

// Aligned V,H probabilities from a frozen prediction. Layout is mandatory.
Array qual_channels(Array probability, std::string_view layout);

// Decode the normal at a channel node before interpolating directors.
std::array<float,3> lasagna_direction(double nx, double ny);

// Physical outputs of the Lasagna decoder before choosing a field direction.
struct LasagnaMaps {
    Array density, normals, support, surface_phase;
};

LasagnaMaps decode_lasagna(const Array& grad_mag, const Array& nx, const Array& ny,
                           const Array& cos, const Array& validity, const Geometry& geometry,
                           double encode_scale, double grad_mag_factor);

// Aligned full-resolution Lasagna products. Spacing is the input pitch in um.
Observations lasagna(const Array& grad_mag, const Array& nx, const Array& ny, const Array& cos,
                     const Array& validity, const Geometry& geometry, double sheet_step,
                     double encode_scale, double grad_mag_factor);

// Aligned SD2 / Qual surface presence. An omitted validity mask means all valid.
Observations from_presence(const Array& probability, const Geometry& geometry,
                           double sheet_step, const Array& validity = {});

} // namespace wf::flow
