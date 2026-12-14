# Qual constraints for a local volume

[The C++20 array entry point](../engine/include/wf/qual.hpp) converts two
aligned probability channels into trilinear equality constraints on a field.
The input order is vertical then horizontal in a contiguous `[2,Z,Y,X]`
array. Use finite probabilities in [0,1] with acquisition validity already
applied. Supply the geometry of this same observation grid. Origin and
spacing use physical XYZ coordinates, normally in micrometres.
The pair weight defaults to 3 and accepts finite nonnegative values.
The downsampling factor defaults to 2. Keep probability data unchanged
until return. The caller owns the returned arrays.

```cpp
auto q = wf::flow::qual_constraints(probability, geometry, 3., 2);
constraints.nodes = std::move(q.nodes);
constraints.coefficients = std::move(q.coefficients);
constraints.weights = std::move(q.weights);
```

For a solver at a different resolution or origin, supply both lattices.
Here a `[2,64,32,32]` prediction covers a smaller field at four times
the acquisition spacing.

```cpp
const wf::flow::Geometry map_grid{{1.,2.,3.}, {1.,1.5,2.}};
const wf::flow::Geometry field_grid{{5.,8.,15.}, {4.,6.,8.}};
auto q = wf::flow::qual_constraints(probability, map_grid, {13,6,6}, field_grid, 2.5, 2);
```

The field needs at least two samples per axis. The reader allows `1e-8`
prediction sample units of roundoff at the prediction grid boundary.
The adapter traces both channels at acquisition pitch through family validation.
The adapter converts each accepted curve to physical XYZ. It clips each
segment to the closed field box. It samples retained segments at intervals
up to the minimum **field** pitch. The resulting stencils index field nodes in
ZYX order. A curve outside the field still contributes to input coverage
and the curve count, while producing zero constraint rows.

Use a fresh constraint set for this example. Each row compares two nearby
points on a fibre. Its 16 slots hold the eight coefficients of one sample
and the negative coefficients of the next. A constant field cancels exactly.
Targets default to zero and groups remain unset. The weight applies to
each pair. The result counts all candidate seeds and all validated pieces
after splitting. Empty support yields zero rows.

## Processing and dependencies

The facade uses [the pinned Qual kernels](../components/cli/src/winding_field/native/qual_spline.cpp)
for pooling, structure tensors, ridge scores, tracing, coverage, sampling
and fitting. The implementation includes that source in a single translation
unit to retain its private dense-source ABI. Link the facade with `wf_cpu`
and the platform dynamic loader. Compile with `-fno-fast-math -ffp-contract=off`.
Tensor axes use LP64 LAPACK `dsyevd_` from `liblapack.so.3` on Linux
or Accelerate on macOS. The basis selected at repeated eigenvalues may
vary between implementations. A missing runtime library is an error for
inputs requiring axes.

Downsampling accepts factors 2 and 4. Each axis has at least two complete
pooled cells. The source grid has up to 16,777,216 nodes, including
for elongated volumes. Pooling and structure tensor kernels process
bounded blocks. Ridge priority, coverage and tracing use the global
lattice so a block boundary does not end a fibre. Incomplete high-end cells
remain available for full-resolution family validation. Within each
family, seeds run in decreasing ridge priority and centrality with ties
in ascending ZYX order. Raw paths update coverage before fitting. Every
segment must stay in its family on both lattices at sample intervals of
at most one quarter of a pooled voxel. A fitted path that crosses another
family falls back to its validated raw piece.

The pooled index maps to the native voxel index by
`index * factor + (factor - 1) / 2`. The facade uses the Core
`PhysicalGrid` interpolation and exact binary64 constraint normalization.
A request exceeding 1,048,576 pairs fails without returning a partial set.
This local workflow keeps input, fields and results resident. Crops define
their own checkerboard origin and coverage history. For larger aligned
acquisitions, use the [disk solver](native-sweeps.md). It pools blocks
on a common lattice, tracks coverage globally and writes constraint
pages to scratch space. Probability inference and durable trace journals
are outside this interface.

## Checks

[Native tests](../tests/native/qual.cpp) cover straight and crossing traces,
anisotropy, odd dimensions, both downsampling factors, empty fields,
exact cancellation, invalid arrays and the pair limit. During development,
21 synthetic cases also ran against the installed CLI orchestration with
the same native kernels, NumPy eigensolver, Core stencils and CLI pair
sampling. Counts and node indices matched in every case. The largest
absolute coefficient difference was 2.23e-16 or less. This comparison
uses shared kernels and leaves real acquisition validation open.

The field transfer checks compare four synthetic inputs (straight,
crossing, interrupted crossing and factor-four tracing) on five fields
each. The 2.1.1 CPU reference used the same native tracing kernels with
NumPy tensor axes, `finish_curves`, `spline_pairs` and Core
`constraint_stencils`. All 20 cases matched in seed and curve counts,
row counts, indices and weights. Coefficients matched exactly across the
16 transfers to a different grid. The largest difference over all 20
cases was 2.23e-16 or less.
