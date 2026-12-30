# Qual constraints for a local volume

[The C++20 array entry point](../../../engine/include/wf/qual.hpp) converts two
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

Use a new constraint set for this example. Each row compares two nearby
points on a fibre. Its 16 slots hold the eight coefficients of one sample
and the negative coefficients of the next. A constant field cancels exactly.

Targets default to zero and groups remain unset. The weight applies to
each pair. The result counts all candidate seeds and all validated pieces
after splitting. Empty support yields zero rows.

## Lock traces to a sheet

The reference tracer follows a probability ridge. Where two sheets touch,
the ridge can continue on the neighbouring sheet. Enable `SheetLock` to
cut each fibre at such a place. The default leaves the lock disabled, and
a disabled lock returns the same rows as the call without it.

```cpp
wf::flow::SheetLock lock;
lock.enabled = true;
auto rows = wf::flow::qual_constraints(probability, map_grid, shape, field_grid, 3., 2, lock);
auto fibres = wf::flow::qual_curves(probability, map_grid, 2, lock);
```

The lock uses the two probability channels alone. It reads no field,
surface model or other product, so the field can still treat fibres and
surfaces as independent evidence. Two estimates of the sheet normal must
agree within 20 degrees in each tracing cell. The first is the cross
product of the dominant vertical and horizontal fibre directions within
a Gaussian slab of three cells.

The second is the main axis of the slab
structure tensor of the signed field V minus H. Its largest eigenvalue
must be at least twice the next. A cell with one family alone has no normal.

The lock holds one normal per two tracing cells on each axis
(`normal_step`). Set `normal_step` to 1 for one normal per tracing cell.
That keeps a layer about one tracing cell closer to a volume face and
takes about four times as long to prepare.

The lock tests each raw path before the path marks coverage. It removes
a point with no normal. It removes a point whose tangent leaves the sheet
plane by more than 20 degrees. It removes a window of 12 steps whose net
displacement along the normal exceeds one tracing cell.

It also removes
four points on each side of a removed point. A remaining stretch needs
eight points. Only remaining stretches mark coverage, so a later seed
can trace the fibre that a removed stretch covered. The lock does not join two
stretches. A seed without a normal starts no trace
(`seed_normal`). `skipped_seeds` counts these seeds.

The neighbour pass then compares each curve with same-family curves
within 250 physical units and 150 units along the normal.
The cut test requires at least three neighbours. It uses windows of 300 or 600 units along the curve.
The pass cuts the curve if at least two thirds of the neighbours shift more than 35 units in a window.

The shifts must follow the same direction along the normal.
It removes 100 units on each side of the cut. Give the geometry in
micrometres for these defaults. Set `consensus` to false to skip the pass.
`sheet_neighbour_cut` applies this pass alone to curves from another
source. Supply the normal through a callback.

`qual_curves` returns the validated curves in physical XYZ with their
family, the seed count and the number of removed stretches per rule.
`normal_coverage` is the share of cells near both families that received
a normal. The lock needs a resident grid. The disk solver does not offer it.

On seven synthetic scenes with known sheets, the unlocked tracer made
5.0 to 60.2 sheet changes per metre of fibre. The locked tracer made none
and kept 72 to 93 percent of the traced length. These scenes share the
assumptions of the lock. The measurements exclude real acquisitions.

### Worker threads

`qual_curves` and the lock overload of `qual_constraints` accept a worker
count from 1 to 64. The default is 1. The curves, their order and the
rows do not depend on the count. The workers prepare the tensors, the
ridges and the normals in parallel and trace the two families at the
same time. With four or more workers, each family traces a window of 256 seeds against the coverage of the last commit.

It commits the window in seed order. A seed that read a coverage tile marked earlier in its window
is traced again. This follows the windowed tracing of `fibrs`.

```cpp
auto fibres = wf::flow::qual_curves(probability, map_grid, 2, lock, 4);
```

The seven scenes had 144 by 320 by 320 source nodes.
The test used four cores of a shared cloud host.

A complete run took 1.0 to 1.5 seconds without the lock and 1.1 to 1.6 seconds with it.
`fibrs` 0.6.0 took 0.8 to 1.2 seconds
on the CPU and the Python reference took 12 seconds on one scene. One
worker took 2.2 to 3.2 seconds without the lock and 2.6 to 3.8 seconds
with it. These times are not production measurements. The paged route
and the GPU do not use the workers.

## Processing and dependencies

The facade uses [the pinned Qual kernels](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/src/winding_field/native/qual_spline.cpp)
for pooling, structure tensors, ridge scores, tracing, coverage, sampling
and fitting. The implementation includes that source in a single translation
unit to keep its private dense-source ABI. Link the facade with `wf_cpu`
and the platform dynamic loader. Compile with `-fno-fast-math -ffp-contract=off`.

Tensor axes use LP64 LAPACK `dsyevd_` from `liblapack.so.3` on Linux
or Accelerate on macOS. The basis selected at repeated eigenvalues may
vary between implementations. A missing runtime library is an error for
inputs requiring axes.

Downsampling accepts factors 2 and 4. Each axis has at least two complete
pooled cells. The source grid has up to 16,777,216 nodes, including
for elongated volumes. Pooling and structure tensor kernels process
bounded blocks.

Ridge priority, coverage and tracing use the global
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

[Native tests](../../../engine/tests/qual.cpp) cover straight and crossing traces,
anisotropy, odd dimensions, both downsampling factors, empty fields,
exact cancellation, invalid arrays and the pair limit. During development,
21 synthetic cases also ran against the installed CLI orchestration with
the same native kernels, NumPy eigensolver, Core stencils and CLI pair
sampling. Counts and node indices matched in each case. The largest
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
