# Trace fibres and prepare field priors in C++20

Use [wf/traces.hpp](../../../engine/include/wf/traces.hpp) with the native workflow
library. These CPU functions operate on arrays in memory. They need no
Python interpreter, model weights or GPU. They do not read a historical
run directory or publish a Lasagna Zarr manifest.

## Trace a tangent field

Give `streamlines` a presence volume, tangent vectors and a binary support
mask. Store volumes in ZYX order and vectors in XYZ order on the last
axis. Give the seeds as fractional ZYX indices. The output curves contain
physical XYZ points.

```cpp
using namespace wf::flow;
const Vec seeds[]{{3, 2, 1}};
const Geometry frame{{100, 200, 300}, {2, 2, 4}};
auto curves = streamlines(presence, tangents, support, seeds, frame);
```

The tracer steps 0.75 index units in both directions. It samples support
at the nearest node. It interpolates probabilities and directions.

The default threshold is 0.5. It follows each half for at most 128 steps
by default. Set a positive step budget up to 1,048,576 per half.
A turn over 60 degrees stops a trace after direction alignment.
The result omits curves with fewer than four points.

## Count sheets

Pass a byte-valued cosine volume to `density_normals`. The function
thresholds at 127 and estimates unsigned directors from a structure
tensor. It counts crossings on both sides and smooths the counts.

Each density sample uses sheets per input voxel. The default halo removes
40 samples from each face. Provide a larger input box than the requested
core. A smaller halo can change the values near the edge.

Use `encode_density` to get three byte channels in the order
`grad_mag`, `nx`, `ny`. Supply the base-two reduction exponent, encoding
scale and gradient factor. The function flips negative Z normals before
encoding. Unsupported samples give zero in all channels.

For raw network products, use `lasagna_raw`. Supply the full ZYX shape and the lower and exclusive upper bounds on the reduced grid.
Also supply a power of two and a callback. The callback receives a full-grid ZYX origin and
returns an eight-channel 32³ core with channels first.

The function
averages overlaps before each reduction. It reflects the outer samples
and applies the five-tap filter. It returns an eight-channel crop.
The callback owns model execution.

## Prepare an initial field

Call `prepare_prior` with the prior, its observation mask and source
geometry. Supply the destination fallback, support, geometry and chunk
edge. Pass a complete permutation of chunk keys to change the default
ZYX visit order. A chunk with any destination support is owned. For a
full solve, give an all-ones destination support mask.

The function samples the prior where all eight corners have observations.
It shifts fallback values by the median difference within each chunk.
A chunk without valid prior values keeps its original fallback.

The first valid prior node in the owned chunks fixes the gauge.
Every node in an unowned chunk retains its initial value. NaN in the
fixed array identifies a free node. No valid anchor raises an error.

The gradient uses finite stored corners, including unobserved samples.
For `sheet_inconsistent`, prepare a larger gradient and validity grid.
On each axis add a margin of
`ceil(6 * mean(spacing) / axis_spacing - 1e-9)` to both faces.
The check takes eight tangent probes at each of two radii.
A disagreement fraction of 1 disables rejection.

## Check a correction before use

Call `sample_correction` with a [correction](native-correction.md)
directory, physical XYZ points and expected binding entries.
Include the field digest, geometry, umbilicus, handedness and sheet
step to bind an extraction request. Only supplied entries are checked.
The function verifies the manifest fingerprint and lattice payloads.
It requires a gain by default. Enable `allow_no_gain` only for diagnostics.

The result contains the manifest, correction values in sheets and support
flags. Even if the value is finite, examine the flags. Coordinates outside
the model are clamped. A lattice point needs all eight supported corners.

## Check the implementation

Run `ctest --test-dir build -R '^workflow-traces$' --output-on-failure`.
The [tests](../../../engine/tests/traces.cpp) include planar and oblique sheets,
a seam between network windows, anchor selection, tangent probes,
a support hole and corrupt correction data.
