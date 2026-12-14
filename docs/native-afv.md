# AFV fibre constraints in C++20

`wf::flow::afv_constraints` reads an AFV v1 file and produces equal-value trilinear stencils for `wf::flow::solve`, `verify_field` and `prepare_rows`. The field shape is ZYX and the physical origin and spacing are XYZ micrometres. Supply at least two nodes along each destination axis. The observations and optional support mask share this destination grid.

```cpp
wf::flow::AfvOptions options;
options.geometry_path = "geometry.json";
options.source = "scan-01";
options.support = &observations.mask;
auto rows = wf::flow::afv_constraints("fibres.afv", shape, grid, 3.0, options);
auto solution = wf::flow::solve(observations, grid, solver_options, rows);
```

## Calibration and integrity

The file can declare a selected-source voxel frame with `frame.source`. Otherwise supply a local JSON geometry descriptor up to 65,536 bytes with exactly these three keys.

```json
{
  "source": "scan-01",
  "origin_xyz_um": [100, 200, 300],
  "spacing_xyz_um": [9, 9, 9]
}
```

The embedded frame and descriptor must agree when both are present. Set `options.source` to check the expected scan identity. S3 paths and their virtual-hosted HTTPS equivalents are accepted. The destination grid may be a crop or a different resolution. Its shape and calibration do not establish the original scan identity.

The importer loads SQLite 3 at runtime through `libsqlite3.so.0` on Linux or the system SQLite library on macOS. It requires the `trusted_schema` pragma. It opens an immutable read-only URI and rejects nonempty WAL or rollback journals. Close the writer and checkpoint the AFV before import. The reader checks SHA-256 before and after processing using the engine's OpenSSL dependency. It rejects an invalid application ID, schema version, integrity result, header, calibration, inventory, JSON annotation, block size, nonfinite coordinate, discontinuous segment or mismatched repeated endpoint. A block holds 2 through 257 little-endian binary64 XYZ points.

## Numerical path

1. Read fibres and blocks in sorted order. Convert source voxel coordinates into destination grid coordinates and clip each segment at the grid boundary.
2. When a mask is supplied, split at every integer cell boundary. A supported interval needs every positively weighted trilinear corner of its midpoint. Merge consecutive supported intervals within the original edge. This catches a one-node hole even between widely separated endpoints.
3. For optional aligned `AfvOptions::winding` predictions, choose the tile with the strongest minimum endpoint feather. If both surface probabilities reach 0.3, cut phase jumps of at least 0.45 turns by default. With embeddings, a jump of at least 0.25 turns also cuts when the cosine lies below 0.25. The phase and cosine cutoffs are configurable. A caller can request a cut count through `cuts`.
4. Sample each retained edge uniformly in physical space, including the endpoints, with step at most the smallest grid spacing. Each pair yields one 16-slot row with the first endpoint's eight weights and the negative of the second endpoint's eight weights. The native physical grid normalizes each stencil on the binary64 lattice to preserve the constant-field nullspace. Each target is zero and each group is -1.

The default maximum is 1,048,576 pairs. Exceeding the configured budget fails the whole call. A fully clipped input produces empty constraint arrays. This direct reader keeps the resulting rows in memory. It does not persist imported curves, prediction embeddings, fibre labels or an import resume ledger.

## Evidence

`tests/native/afv.cpp` builds SQLite fixtures in a private temporary directory. It covers embedded and explicit geometry, nonzero origins, anisotropic spacing, multi-block continuity, fractional stencils, clipping in both directions, holes, winding cuts, a constrained CPU solve with independent field verification and invalid inputs. Run `ctest --test-dir build -R '^workflow-afv$' --output-on-failure` after building the workflow tests.
