# Check spiral geometry

Use this CPU command to examine open turns before you combine them.
It measures geometry. It cannot identify a physical sheet or approve a scan.

```sh
sprezzatura spiral-quality --config quality.json --output diagnostic
```

Save the following example as `quality.json`. Replace the sample axis and
row pitch with the values from the [spiral projection](native-spiral.md).
Use a new output directory. Keep the sources immutable until publication.

```json
{
  "schema": "sprezzatura-spiral-quality-v1",
  "umbilicus": [[6000, 6000, 0], [6020, 6010, 2000]],
  "z_step_um": 10,
  "turns": [
    {"turn": 2, "tifxyz": "run/sheet-0000/render/data/tifxyz"},
    {"turn": 3, "tifxyz": "run/sheet-0001/render/data/tifxyz"}
  ]
}
```

## Inputs

Use a common XYZ frame in micrometres. Provide at least two axis points
with strictly increasing Z. The reader interpolates between points and
uses the nearest endpoint outside the interval. Supply a positive row
pitch and distinct integer turn indices. The program sorts the turns.

Paths are relative to the recipe. You can replace a path string with
`{"path": "name", "sha256": "digest"}`. Use `sprezzatura hash --source name`
to get the digest.

Each entry uses one input form.

* Set `tifxyz` to the [native product](../../ref/native-render.md). The reader
  verifies the product before it uses the published XYZ coordinates.
* Set `xyz` and `mask` to numeric NPY or Zarr v2 arrays with shapes
  `[rows, columns, 3]` and `[rows, columns]`. The mask contains 0 or 1.
  Covered positions must be finite. For either native form, the optional
  `recovered` array records the subset of covered nodes that came from
  cut recovery. Set `first_row` for a cropped grid. The default is zero.
* For a historical export, set `tifxyz` to a `turns/turn_K` directory.
  Supply the original projected turn, including `meta.json`, float32
  XYZ, `mask.tif` and `cut_recovered.tif`. The reader supports the pinned
  writer's little-endian classic TIFF with 256 × 256 deflate tiles. It
  applies the recorded catalog flips and reads the row range, output voxel
  size and origin. This path checks the geometry files and records their
  directory hash. It does not verify the historical solver or mesh ledger.

All grids must use the same angular cut, sampling and global row origin.
Rows increase in Z. Columns advance around the axis from +X toward +Y.

The caller is responsible for registration. Supply at most 32,768 turns,
65,536 nodes per axis and 16,777,216 positions per grid. Use at least
three columns. The program holds one grid, statistics buffers and the
preceding radius grid in memory. Keep the report below 16 MiB.

## Read SPIRAL-QUALITY.json

Studio publishes `data~SPIRAL-QUALITY.json`. Its `sources` keys use
paths relative to the project job workspace. Each value retains the
digest of the corresponding input.

* `per_turn[].qc` records fill, 8-connected pieces, largest piece share,
  median radius, stretch percentiles and the share of reversed quadrilaterals.
  The first and last columns do not touch. Stretch compares an edge with
  its expected arc length or row pitch. An edge is degenerate when the
  ratio is below 0.2 or above 5. An interior row counts as empty when its
  fill is below 2% and each adjacent row exceeds 20%.
* `pairs` compares consecutive indices on common covered nodes. An absent
  pair has no common support or a missing turn. The signed radial gap
  equals the radius of the next turn minus the current radius. A crossing
  has a zero gap or a sign opposite to the median. A zero median selects
  the positive direction. Before you accept a change, examine the CT.
* A missing median, stretch distribution or edge share is JSON null.
  With no quads, the flipped share is zero. A post-export check measures
  the published precision. It can differ from pre-encoding metrics.

The [C++ API](../../../engine/include/wf/spiral_quality.hpp) returns the same
JSON. The [regression test](../../../engine/tests/spiral_quality.cpp) covers
open turns, orientation, gaps, partial support, historical flips, output
precision and damaged inputs.
