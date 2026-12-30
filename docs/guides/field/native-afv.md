# AFV fibre constraints in C++20

[`wf::flow::afv_constraints`](../../../engine/include/wf/afv.hpp) reads an AFV v1 file.
It returns equal-value trilinear stencils for `wf::flow::solve`, `verify_field`
and `prepare_rows`. Supply a ZYX field shape with at least two nodes per axis.
Express the origin and positive spacing in XYZ micrometres. The observations
and optional binary support mask share this destination grid.

The pair weight defaults to 1.0 and accepts finite nonnegative values.
Keep the file, masks and prediction tiles unchanged during the call.

```cpp
wf::flow::AfvOptions options;
options.geometry_path = "geometry.json";
options.source = "scan-01";
options.support = &observations.mask;
auto rows = wf::flow::afv_constraints("fibres.afv", shape, grid, 3.0, options);
auto solution = wf::flow::solve(observations, grid, solver_options, rows);
```

## Calibration and integrity

The file can declare a selected-source voxel frame with `frame.source`.
If the frame is absent, supply a local JSON geometry descriptor.
An embedded frame MUST include its complete source calibration. The importer
rejects a partial frame even with a descriptor. If declared, `root.coordinate_units`
MUST be `voxel`. An embedded frame requires this declaration.

If `root.source` is present, its scan identity MUST match the descriptor
even when the caller omits `options.source`.
The descriptor accepts up to 65,536 bytes and exactly these three keys.

```json
{
  "source": "scan-01",
  "origin_xyz_um": [100, 200, 300],
  "spacing_xyz_um": [9, 9, 9]
}
```

If both sources specify geometry, the embedded frame and descriptor must
agree. Set `options.source` to check the expected scan identity. The importer
accepts S3 paths and their virtual-hosted HTTPS equivalents. The destination
grid can cover a crop or use a different resolution. Its shape and calibration
alone cannot establish the source scan identity.

Before import, checkpoint the AFV and close the writer. The importer loads
SQLite 3 at runtime through `libsqlite3.so.0` on Linux or the system SQLite
library on macOS. SQLite needs the `trusted_schema` pragma. The importer
opens an immutable read-only URI. It rejects nonempty write-ahead logs
and rollback journals.

The reader uses the engine's OpenSSL dependency for
SHA-256 checks before and after processing. A caller that already holds the
digest sets `caller_confirms` in the options. The reader then computes no
digest, and the caller compares the file again after the import. The
workflow does this, so each run reads a large AFV for hashing at admission
and at confirmation only. The importer computes fibre segment rows on up to eight threads.

It appends the rows in file order, so the rows do not depend on the thread count.
Under a finite address-space
limit, the page importer emits rows on the calling thread. Resident
imports do the same at 128 MiB or below. If the limit query fails,
both paths use the calling thread. A segment of 65,536 rows or more
bypasses the parallel batch and keeps its original interpolation grid.

The fibre stream writes a second fibre source. See
[same-fibre pairs](native-fibre-pairs.md).

The reader validates the application ID, schema version, integrity result,
header, calibration, inventory and JSON annotations. Each block holds
2 through 257 finite little-endian binary64 XYZ points. The reader rejects
invalid block sizes, discontinuous segments and mismatched repeated endpoints.

## Numerical path

1. The reader visits fibres and blocks in sorted order. It converts source
   voxel coordinates to destination grid coordinates. It clips each segment
   at the grid boundary. Equal origins and spacings keep the input
   coordinate on that axis, including points on either outer face.
2. With a mask, the reader splits each segment at integer cell boundaries.
   The reader uses the exact integer coordinate on each crossing axis.
   Support requires all positive-weight trilinear corners at the midpoint
   of each interval. The reader merges consecutive supported intervals
   within the original edge. This test detects single-node holes between
   widely separated endpoints.
3. With `AfvOptions::winding` predictions, the reader chooses the tile
   with the strongest minimum endpoint feather. For a separate prediction
   lattice, specify `winding_grid` and `winding_shape`. The reader maps
   endpoints through physical coordinates before it tests for cuts.
4. The reader samples each retained edge uniformly in physical space,
   including both endpoints. The step does not exceed the minimum grid pitch.

    If any coordinate has a zero step, the [short-edge sampler](../surfaces/native-product-inputs.md#sample-physical-fibre-paths)
    divides the sample index by the interval count. It then scales the displacement.
    This can change the
    last bits of older short-pair weights. After you upgrade, rebuild the cached rows.

    Each pair yields one 16-slot row. The first eight slots hold the first
    endpoint's weights. The remaining slots negate the second endpoint's
    weights. Binary64 stencil normalization preserves the constant-field
    nullspace. Each target is zero and each group is −1.

A cut requires both endpoint surface probabilities to reach 0.3. The
default rule cuts an absolute phase jump of at least 0.45 turns. For
embeddings, a jump of at least 0.25 turns also triggers a cut when both
vector norms exceed `1e-6` and the cosine falls below 0.25.
`cut_phase_turns` sets the positive primary threshold. `cut_min_cosine`
sets the cosine threshold in [−1, 1]. The reader writes the optional
`cuts` count only on success.

The default maximum is 1,048,576 pairs. Exceeding the configured budget
fails the whole call. A fully clipped input produces empty constraint arrays.
The resident reader keeps the resulting rows in memory.

## Global pairs and long pairs

The resident solver and [disk sweeps](native-sweeps.md) accept this recipe
fragment. The AFV file in this example contains its own calibration.

```json
{
  "fibres": {
    "afv": "scan.afv",
    "weight": 3,
    "lags_um": [90, 180],
    "long_weight": 1,
    "max_pairs": 1048576
  }
}
```

Omit `lags_um` and `long_weight` for short pairs only. To add long pairs,
give 1 to 64 positive distances in micrometres. The default long weight is 1.
The pair budget covers short and long rows together.

The reader samples the entire prepared grid before a sweep. It emits short
pairs first. A second pass visits each continuous supported run in fibre
order. It restarts the distance at each support gap, grid exit or winding
cut. AFV blocks of one fibre must share an exact endpoint. For each lag in
request order, a pair starts at zero and then at steps of half the lag.

The other endpoint is one lag farther along the piecewise linear curve.
Interpolation computes the segment slope before it multiplies by the distance from the segment start. Reversing this order changed the
binary64 weights on an angled [comparison fibre](native-field-inputs.md#compare-with-the-installed-sdk).

For a comparison with an earlier executable, generate the long-pair rows again.
Both endpoints must fit on the run. Their straight-line distance must reach
the minimum grid pitch. Long pairs are experimental.

The C++ function `afv_pages` sends up to 4,096 rows per call to a sink.
Discard all pages if the function throws. Each supported run for long
pairs can contain up to 1,048,576 vertices. Disk sweeps cache a support
region of at most 32 nodes per axis and write private stencil pages.

A window can use a row through either endpoint. The solver reads the far
endpoint from the global iterate. For dense CPU or CUDA windows, use
[`solver.spill_rows`](native-sweeps.md#page-the-local-rows) to page the local matrix.
Sweeps rebuild the pages on restart. They accept AFV v1 directly.

With prediction-based cuts, [grid preparation](native-prepare-grid.md)
stores the pinned `winding_manifest` or aligned `winding` arrays under
`fibres`. The aligned inputs are `probability`, `phase` and optional
`feather` and `embedding`. Both `run` and `scroll solve` accept these
references with prepared observations and active cuts. Supply exactly
one cut source. The observations remain the source of the gradient and
mask. Each prediction tile must fit in memory.

The sweep reader retains one decoded tile at a time. The sweep receipt counts
each cut once, including when long pairs require a second pass.

## Evidence

The [AFV test](../../../engine/tests/afv.cpp) builds SQLite fixtures in a private
temporary directory. Cases include embedded and explicit geometry, nonzero
origins, anisotropic spacing, multi-block continuity and fractional stencils.
The suite checks clipping in both directions, holes, winding cuts and
invalid inputs. It checks lag interpolation on a bend, paging, sweep restart,
streamed verification and agreement with a resident CPU solve.
On Linux without sanitizers, `workflow-afv-bounded-pages` checks 65,552
rows from alternating fibres and 131,073 rows from two consecutive
segments at a 44 MiB address-space limit.
After you build the workflow tests, run
`ctest --test-dir build -R '^workflow-afv(-bounded-pages)?$' --output-on-failure`.
