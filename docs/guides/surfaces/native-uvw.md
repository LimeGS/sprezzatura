# Export aligned UVW images

Use `export-uvw` to follow a flattened reference sheet through a scalar
field. Each pixel keeps the same U and V on all requested levels. W is a
value of the field. The program does not divide W by a sheet step.

```sh
sprezzatura export-uvw --config stack.json --output stack
```

## Select the inputs

Use a private local workspace. Keep the inputs unchanged during the run.
Put the output outside all input directories. The program resolves relative
paths from the directory of the JSON file. This example uses an OBJ mesh
with one texture coordinate per vertex.

```json
{
  "field": "field.npy",
  "ct": "ct.zarr/0",
  "grid": {"origin_xyz": [10, 20, 30], "spacing_xyz": [1, 1, 1]},
  "output_frame": {"id": "scan", "origin_xyz_um": [10, 20, 30], "voxel_um": 2},
  "reference": {"mesh": "sheet.obj", "w": 35, "u0_um": 2, "v_top_um": 8, "span_um": 6},
  "levels": [34, 35, 36],
  "canvas_samples": 7
}
```

- Use local NPY files or Zarr v2 array directories. Each volume has ZYX
  storage order and at least two samples on each axis. Supply grid origins
  and spacings in XYZ order in micrometres. The origin is the first node.

    If the CT grid differs, add `ct_grid`. Add `mask` for field support
    with 1 for valid nodes and 0 for invalid nodes. For a pinned input,
    replace the path string with an object with `path` and `sha256`. Directory
    digests use the native workflow inventory.
- Use physical micrometres for both OBJ positions and texture coordinates.
  The square canvas starts at `u0_um`, `v_top_um`. Columns increase U.
  Rows decrease V. The pitch equals `span_um / (canvas_samples - 1)`.

    Use 2 through 1024 samples per axis. The default is 512.
- Give 1 through 16 distinct finite levels in output order. The interval
  from the minimum to the maximum must contain the reference W.
- For a local historical Original export, replace the reference object
  with `{"original":"original/level-0000"}` and omit `output_frame`.
  Use the source CT path and grid. Close the Original writer first.

    This mode requires a checkpointed SQLite 3 ledger. The importer checks
    the ledger against `ORIGINAL.json`, the level receipt, all product hashes,
    the CT metadata digest and the grid. It reads the canvas, frame and W
    from the receipt. A metadata encoding that differs from the canonical
    digest can cause rejection.
- In Studio, bind the complete Original directory and CT source as
  verified project revisions. Keep the CT source directory name and
  level layout. The worker checks the source name, level, grid, shape
  and metadata against the ledger-bound receipt. It reads only the
  staged CT.

    The writer's absolute path is never resolved. The revision
    pins the supplied bytes. The historical metadata digest alone cannot
    establish that the writer saw those same CT samples.
- For a detached Original map, replace `mesh` with `map` and
  `map_sha256`. Give the path to `map.npz` and its trusted SHA-256.
  Keep the canvas, W and output frame in the recipe. The map stores
  coordinates in output voxels. The conversion uses the frame origin
  only for XYZ. This mode has no Original ledger to verify.

## Read the results

Open `UVW.json` after publication. `UVW_READY_DIAGNOSTIC` means that at
least one level has geometric support. `UVW_EMPTY_DIAGNOSTIC` means that
all levels are empty. Read `quality.json` for common counts across levels.
Each `level-0000`, `level-0001` and subsequent directory contains these files.

| Product | Meaning |
| --- | --- |
| `image.png` | CT intensity scaled from 0 through 180 to 0 through 255 and clipped |
| `geometry-mask.png`, `ct-mask.png` | 255 for valid pixels and 0 for excluded pixels |
| `cause-mask.png` | Reason for geometric exclusion. See the codes in `tifxyz/meta.json` |
| `cell-mask.png` | Accepted cells between adjacent pixels, one fewer row and column |
| `tifxyz/x.tif`, `y.tif`, `z.tif` | IEEE binary64 coordinates in output voxels. Invalid coordinates are NaN |
| `tifxyz/valid-mask.png` | Geometry support, including positions with missing CT |
| `quality.json`, `LEVEL.json` | Residuals, round trips, sampled Jacobians, coverage and product hashes |

Convert a stored position to micrometres with
`origin_xyz_um + voxel_um * position`. Use the CT mask to distinguish a
missing sample from black material. An absent Zarr CT chunk removes CT
support. A malformed chunk stops the export.

## Stop or resume

Create an empty `STOP` file in the output directory to request a pause.
To resume, remove it. Run the command again. The program checks the
identity and completed level hashes. It restarts the unfinished level.

If an input or a setting changes, use a new directory. The native
workspace has its own receipts. It cannot resume a Python workspace.

## Scope and checks

The CPU implementation interpolates W and its analytic gradient over
supported cells. It uses adaptive midpoint integration in both directions,
checks the stored coordinates, and searches for other reference triangles
along the local trajectory. An unresolved intersection excludes the pixel.
Each accepted cell passes two sampled orientation tests. These local checks
cannot establish global invertibility or physical accuracy.

The exporter keeps the reference mesh and one canvas of results in memory.
It reads volume crops and rechecks source hashes before publication. Allow
time for complete input reads, including on resume. This command does not
fetch remote data or run GPU workers.

The native test in `engine/tests/uvw.cpp` checks a plane, the curved field
`W = X * Z`, ambiguous sheets, absent CT chunks, a changed request,
interruption, resume and damaged output.
