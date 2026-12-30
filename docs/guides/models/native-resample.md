# Calibrated prediction sampling

A [native recipe](../../tutorials/native-workflow.md) can specify an observation lattice
using `map_grid`. The solver reads the physical field lattice from `grid`.
Use the same frame for the two grids.

For each grid, supply the XYZ origin and pitches in µm.
Give the array extents in ZYX order. The [sampling API](../../../engine/include/wf/resample.hpp)
assumes matching field units. Resampling changes where the solver evaluates
a gradient. The components keep raw field units per micrometre.

If you do not supply `map_grid`, the solver uses `grid` for the two lattices. The optional `lasagna.sampling` object describes the
independent source grids of encoded Lasagna products.

The [CPU fixture](../../../engine/tests/resample.cpp) writes the following
recipe and NPY inputs.

```sh
build/engine/tests/workflow_resample_test --fixture sample
build/sprezzatura run --config sample/recipe.json --output result
build/sprezzatura verify --output result --chunk 2
```

```json
{
  "schema": "sprezzatura-native-v1",
  "frame": "synthetic/lasagna",
  "calibration": "calibrated synthetic channels",
  "sheet_step": 1,
  "grid": {
    "shape_zyx": [3,4,4],
    "origin_xyz": [11.75,22.625,33.5],
    "spacing_xyz": [3.5,4.25,5.5]
  },
  "map_grid": {
    "shape_zyx": [4,5,6],
    "origin_xyz": [10.5,20.75,31],
    "spacing_xyz": [2.5,3.75,5]
  },
  "lasagna": {
    "grad_mag": "grad.npy", "nx": "nx.npy", "ny": "ny.npy", "cos": "cos.npy",
    "validity": "validity.npy", "presence": "presence.npy",
    "encode_scale": 1000, "grad_mag_factor": 2,
    "sampling": {
      "base_shape_zyx": [5,7,9],
      "origin_xyz": [10,20,30],
      "spacing_xyz": [2,3,4],
      "scaledown": {"grad_mag": 0, "normals": 1, "cos": 1, "presence": 1},
      "crops": [[0,0,0,9,7,5]]
    }
  }
}
```

## Prediction grid to field grid

Classical CT, SD2 or Qual presence, Lasagna and Winding Surface first
produce oriented physical observations at the prediction pitch. If the solver has a different
resolution or origin, use `map_grid` to keep that calibration. Grid nodes must fit in the prediction volume, up to
1e-8 sample units of roundoff. Calibrate a selected source crop by using
the position of its first retained sample as the origin.

* The engine samples signed XYZ gradients and weights by trilinear
  interpolation. Every corner with positive interpolation weight must be
  observed. An unsupported result has a zero gradient and a background
  weight of 0.001. Removing all observation support is an error.
* [Qual fibre extraction](../field/native-qual-workflow.md) traces the masked
  vertical and horizontal channels in `2ZYX` order on their original
  lattice. Set `fibres.layout` to `ZYX2` for channels last. Use
  `fibres.support` for an explicit boolean mask on the source grid.
  Without `fibres.support`, preparation preserves the source observation
  mask for solving and verification. The field receives trilinear constraints
  from the clipped physical curves. The separate C++ `resample_qual` helper interpolates
  probability images for callers that need those values on another grid.
* For prepared `observations` supply field-grid arrays directly. This
  resident path assumes axis-aligned grids in a common coordinate frame.
  Arbitrary image registration, rotations and automatic rescaling of
  raw files are outside this contract.

## Lasagna channels to prediction grid

If products differ from `map_grid` in resolution, origin or coverage, use
`sampling`. Each channel level L must be an integer in
[0,30]. Its sampling stride is 2^L and each extent is the corresponding
base extent divided by the stride, rounded up. Both normal components
use the same level.

`validity` is a boolean array on the output map
grid. The optional `presence` array requires its own scaledown level.
Use the base grid spacing for physical density and normal conversion.

Each crop gives XYZ start and XYZ size in base nodes. At least one
declared crop must contain the full requested map lattice. Interpolation
uses only contributing corners. Each corner needs coverage by a declared crop.

Omitting crops covers the base volume. Zero gradient or zero presence
at any contributing corner clears support. Samples outside a decimated
array's last node also lose support. To average unsigned normals, decode
the hemisphere representation at each corner, align to the lower
corner, then interpolate and normalize. This sequence avoids cancellation
at sign reversals.

The fixture uses opposing encoded directions, unequal channel levels,
missing support, anisotropic pitch and fractional shifts on all three
axes. Comparing against the historical CPU implementation at 2.1.1 gave
identical density, normal, phase, support, target and weight arrays
across 960 stored values. This check covers synthetic data, separately
from trained model or full-volume qualification.
