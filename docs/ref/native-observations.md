# Native observations

[The C++20 API](../../engine/include/wf/observations.hpp) accepts a CT volume in memory or frozen winding-surface predictions.
It supplies the target, weights and mask to the field solver. It uses only the C++ standard library.

Supply a regular ZYX lattice with a minimum of two samples on each axis. Geometry is in
XYZ micrometres. Use finite, positive spacing. Set `sheet_step` to a
finite, positive number of raw field units per turn, normally one.

The three interleaved target channels are X, Y, Z in raw field units per
micrometre. An observed node has weight 1. Other nodes have zero target, mask
zero and the binary32 background weight 0.001. Empty support is an error.

## Classical CT

`classical_threshold(ct)` computes an Otsu threshold on up to 27 evenly
placed 16³ patches, counting overlap. Integer intensities use their actual
bins. Floating types use 256 bins. Histogram edges and bin centers use
the input precision.

Weighted sums use float32 for float16 and float32
input and float64 for float64 input. The upper class accumulates from the highest
bin down. These details matter when an intensity lies on a float32 bin
edge, where rounding can change which voxels exceed the threshold.

Calibration returns the common value for a constant sample. For a
nonconstant sample it rejects repeated bin edges in the input precision.

Pass an explicit threshold as the fourth
argument to `classical` to use a prior calibration. Samples must be finite.
Before you select a valid crop, process the invalid-value sentinels independently.

For SDK-123, run the [geometry comparison](../guides/surfaces/native-spiral.md#compare-synthetic-cpu-geometry)
with `Geometry.test_otsu_calibration` to compare with scikit-image. The
[SDK test](../../python/sprezzatura/tests/native_ct.py) independently computes
the Otsu threshold with NumPy and compares the automatic and fixed-threshold
products from `commands.scroll_prepare`. The [C++ test](../../engine/tests/observations.cpp)
checks the expected bins and rejection of repeated edges.

The predictor selects values strictly above the cutoff. It uses first Gaussian
derivatives at sigma 1 and a structure tensor at sigma 2.
It uses symmetric fractional crossings on either side of the principal axis. Coherence requires occupancy
above 0.02 and anisotropy above 0.3. The predictor filters density and coherence with sigma 6. A supported sample requires filtered coherence above 0.2 and a
resolved physical director and density.

Intermediate arrays use at most a
144³ working grid. A 64³ publication block keeps up to 40 real
samples per face. At a CT boundary, the engine repeats 25 samples or more.
The engine needs these samples for the last Gaussian radius of 24 and the fractional crossing.

For small CT volumes, publication blocks can share the prepared records.
The limits are 64³ samples in total and 94 samples per axis. The input and output stay resident. Plan for about 126 MiB of
scratch in addition to the input and result.

A dominant orientation concentration above 0.65 selects the planar rule.
Otherwise the sign follows the outward XY direction from the supported
centroid. The absolute alignment must exceed 0.15. This path implements
the field observations. Fibre tangents, model inference and optional prior
gradient supervision are separate operations.

## Winding-surface predictions

`winding(probability, normal, phase, geometry, sheet_step)` takes ZYX
probability in [0, 1], ZYX × 3 raw XYZ normals and ZYX phase in turns.
The optional `sign` accepts +1 or −1 and defaults to +1. The optional `confidence_weights` boolean defaults to `false`.
By default, the weights above the threshold are binary.

If you set it to `true`, the weights at observed nodes vary continuously from 0.05 to 1.0.
Probability and unit-normal coherence determine the weights.

Finite differences use physical
spacing, centered interior samples and first-order boundary differences.
A nearest-edge Gaussian with sigma 1 smooths derivatives for orientation.
Low-confidence signs use the probability-weighted vote over the tile.

The adapter blends the initial derivative with its nonnegative
projection on the signed director. Support requires a probability of 0.2 or more and a derivative magnitude above 1e-7 turns per micrometre. The implementation blends overlapping contributions
before it rounds the effective probability to binary32. It compares that value with `0.2f`.

For `winding_tiles`, pass nonnegative offsets in ZYX nodes. All inputs must
align with the same lattice and cover the complete output.
The optional final
`confidence_weights` boolean applies the same continuous nodal weighting as
`winding`. The caller owns
the arrays throughout the call. Keep those arrays unchanged until return.

The function writes the optional `signs` vector only after successful
assembly. Each entry corresponds to the tile at the same input index.

Intersections use feathered directional
agreement and centered phase correlation. A maximum spanning forest sets
the first tile of each component positive. Frustrated components also use
64 shifted spectral iterations and deterministic one-sign optimization.
The CPU reference uses a dense eigensolver for small frustrated components.
Those choices can be different.

Examine the signs that the function returns.
If you need a common orientation, use overlap to connect the components. The output does not
establish a physical gauge. Preparation keeps the tile gradients and
directors resident. The number of possible overlap checks increases with the square of the tile count.
Resampling between lattices, centerline anchoring and learned constraints
are outside this API.

The optional trailing `unobserved_weight` of `winding` and `winding_tiles`
lies in (0, 1] and defaults to `1e-3`. It sets the weight of unsupported nodes.
Supported nodes and targets do not change.

The `robust_sync` argument of
`winding_tiles` defaults to `false`. If you set it to `true`, the function multiplies the feathered normal and phase overlap score by the two probabilities.
It ignores an overlap if either probability is less than 0.2.
A virtual gauge node then orients components by radial outward coherence
in the XY plane. A tile on the centroid axis gives no gauge coupling.

## Checks

[The native tests](../../engine/tests/observations.cpp) exercise planar and
radial calibration, support thresholds, normal flips, anisotropic spacing,
sheet scaling and tile synchronization.
They also test incomplete coverage and malformed arrays.

A separate development comparison against installed Core and CLI 2.1.1 used
five synthetic CT volumes and frozen prediction arrays. Masks and weights
matched. Maximum absolute target differences were 8.95e-8 or less for CT and
zero on one and three aligned prediction tiles. FP32 filter accumulation,
analytic eigenvectors and interpolation can change results near thresholds.
These small cases leave real-volume parity and physical review open.
