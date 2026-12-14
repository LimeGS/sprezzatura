# AFV fibre constraints in C++20

[`wf::flow::afv_constraints`](../engine/include/wf/afv.hpp) reads an AFV v1 file.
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
alone cannot establish the original scan identity.

Before import, checkpoint the AFV and close the writer. The importer loads
SQLite 3 at runtime through `libsqlite3.so.0` on Linux or the system SQLite
library on macOS. SQLite needs the `trusted_schema` pragma. The importer
opens an immutable read-only URI. It rejects nonempty write-ahead logs
and rollback journals. The reader checks SHA-256 before and after processing
using the engine's OpenSSL dependency.

The reader validates the application ID, schema version, integrity result,
header, calibration, inventory and JSON annotations. Each block holds
2 through 257 finite little-endian binary64 XYZ points. The reader rejects
invalid block sizes, discontinuous segments and mismatched repeated endpoints.

## Numerical path

1. The reader visits fibres and blocks in sorted order. It converts source
   voxel coordinates to destination grid coordinates. It clips each segment
   at the grid boundary.
2. With a mask, the reader splits each segment at integer cell boundaries.
   Support requires all positive-weight trilinear corners at the midpoint
   of each interval. The reader merges consecutive supported intervals
   within the original edge. This test detects single-node holes between
   widely separated endpoints.
3. With `AfvOptions::winding` predictions, the reader chooses the tile
   with the strongest minimum endpoint feather. For a separate prediction
   lattice, specify `winding_grid` and `winding_shape`. The reader maps
   endpoints through physical coordinates before testing for cuts.
4. The reader samples each retained edge uniformly in physical space,
   including both endpoints. The step never exceeds the minimum grid pitch.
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
The reader keeps the resulting rows in memory. It saves no imported curves,
prediction embeddings, fibre labels or import resume ledger.

## Evidence

The [AFV test](../tests/native/afv.cpp) builds SQLite fixtures in a private
temporary directory. Cases include embedded and explicit geometry, nonzero
origins, anisotropic spacing, multi-block continuity and fractional stencils.
The suite checks clipping in both directions, holes, winding cuts and
invalid inputs. It independently verifies a constrained CPU solve.
After building the workflow tests, run
`ctest --test-dir build -R '^workflow-afv$' --output-on-failure`.
