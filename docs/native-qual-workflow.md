# Qual constraints for a local volume

[The C++20 array entry point](../engine/include/wf/qual.hpp) converts two
aligned probability channels into trilinear equality constraints on a field.
The input order is vertical then horizontal in a contiguous `[2,Z,Y,X]`
array. Use finite probabilities in [0,1] with acquisition validity already
applied. Supply the geometry of this same observation grid. Origin and
spacing are physical XYZ, normally in micrometres.

```cpp
auto q = wf::flow::qual_constraints(probability, geometry, 3., 2);
constraints.nodes = std::move(q.nodes);
constraints.coefficients = std::move(q.coefficients);
constraints.weights = std::move(q.weights);
```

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
pooled cells and at most 256 original samples. Incomplete high-end cells
remain available for full-resolution family validation. Within each
family, seeds run in decreasing ridge priority and centrality with ties
in ascending ZYX order. Raw paths update coverage before fitting. Every
segment must stay in its family on both lattices at sample intervals of
at most one quarter of a pooled voxel. A fitted path that crosses another
family falls back to its validated raw piece.

The pooled index maps to the native voxel index by
`index * factor + (factor - 1) / 2`. The facade samples physical segments
at intervals bounded by the smallest grid spacing. It uses the Core
`PhysicalGrid` interpolation and exact binary64 constraint normalization.
A request exceeding 1,048,576 pairs fails without returning a partial set.
This local workflow keeps input, fields and results resident. Crops define
their own checkerboard origin and coverage history. Larger acquisitions
need global seed ordering and replay across crop boundaries. Probability
inference and durable trace journals are outside this interface.

## Checks

[Native tests](../tests/native/qual.cpp) cover straight and crossing traces,
anisotropy, odd dimensions, both downsampling factors, empty fields,
exact cancellation, invalid arrays and the pair limit. During development,
21 synthetic cases also ran against the installed CLI orchestration with
the same native kernels, NumPy eigensolver, Core stencils and CLI pair
sampling. Counts and node indices matched in every case. The largest
absolute coefficient difference was 2.23e-16 or less. This comparison
uses shared kernels and leaves real acquisition validation open.
