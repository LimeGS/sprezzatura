#pragma once

#include "wf/workflow.hpp"

namespace wf::flow {

// CT and prediction lattices are ZYX. XYZ origin and spacing are in micrometres.
// One turn spans sheet_step raw field units. The target has units of raw field
// per micrometre. Masked-out nodes carry zero target and the background weight.
Observations classical(const Array& ct, const Geometry& geometry, double sheet_step);
Observations classical(const Array& ct, const Geometry& geometry, double sheet_step,
                       double threshold);
double classical_threshold(const Array& ct);

// Orient calibrated XYZ unit normals on a ZYX grid using the global axis.
// The raw weights and mask carry physical density and support, respectively.
Observations orient_maps(Observations raw, const Geometry& geometry, double sheet_step);

// Aligned, frozen winding-surface predictions. Probability and phase in turns
// are ZYX, and normals are ZYX by 3, XYZ last. The supplied global sign must
// be +1 or -1. No inference, resampling or embedding constraints are implicit.
Observations winding(const Array& probability, const Array& normal, const Array& phase,
                     const Geometry& geometry, double sheet_step, int sign = 1);

struct WindingTile {
    const Array& probability;
    const Array& normal;
    const Array& phase;
    Shape offset_zyx;
};

// The first tile of each connected component fixes its phase gauge.
// All tiles must lie on this same lattice and jointly cover every output node.
Observations winding_tiles(std::span<const WindingTile> tiles, Shape output_shape,
                           const Geometry& geometry, double sheet_step,
                           std::vector<int>* signs = nullptr);

} // namespace wf::flow
