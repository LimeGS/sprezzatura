# Add verified surface patches to spiral turns

Use this CPU command after spiral projection. Supply patches that you have
checked against the scan. The command places them on existing turn grids.
It cannot fit an axis or establish that two surfaces belong to the same sheet.

Save a recipe as `job.json`. Replace the paths and geometry with your values.
Keep the sources unchanged. Use a new directory for each command.

```sh
sprezzatura splice-turns --config job.json --output spliced
sprezzatura spiral-quality --config spliced/quality.json --output checked
```

```json
{
  "schema": "sprezzatura-splice-v1",
  "h": 1,
  "umbilicus": [[50, 60, 0], [50, 60, 50]],
  "z_origin_um": 0,
  "z_step_um": 2,
  "turns": [
    {"turn": 0, "xyz": "base.npy", "mask": "base-mask.npy"},
    {"turn": 1, "tifxyz": "second-turn"}
  ],
  "patches": [{"tifxyz": "verified-patch"}],
  "blend_cells": 16,
  "max_distance_um": 150,
  "min_quad_fraction": 0.9,
  "fill_max_nodes": 0,
  "write_mesh": false
}
```

## Check the coordinate system

Use a common XYZ frame in micrometres. Supply at least two umbilicus
points in order of increasing Z. Use the Z coordinate of global row zero
for `z_origin_um`. Give the positive pitch between rows in `z_step_um`.
Each turn starts at the positive X axis. Column c has angle
`2π (c + 0.5) / width` toward positive Y. A patch that crosses the last
column of turn k continues on turn k + h. Set `h` to 1 or −1.
Rotated seams are unsupported.

Use the [spiral quality input formats](native-spiral-quality.md) for turns.
All turns must have the same width and at least two rows and three columns.
Set `first_row` for a crop. For each patch, give a native TIFXYZ product
or a pair of numeric NPY or Zarr v2 arrays. Use shape [rows, columns, 3]
for `xyz` and a binary [rows, columns] array for `mask`. Use at least
two rows and two columns. Paths are relative to the recipe. You can pin
a source with `{"path":"name","sha256":"digest"}`.

## Review the result

The command groups adjacent valid patch cells and unwraps the angle of
each group. For each possible placement it measures distances between
cell centres and the turn grid where both have data. The smallest median
distance wins. Ties favour more overlap, then the lower turn index.

At least `min_quad_fraction` of the overlapping cells must pass both tests.

* Distance must be at most `max_distance_um`.
* Where an adjacent turn has data, distance must be less than 49.5% of
  the local gap to that turn.

A passing group can also cover holes beyond the overlap. The command
splits cells along the shorter diagonal and samples the triangles on the
grid. At a conflict it prefers the point closest to the original valid
node. Input order resolves ties. A cosine taper spreads displacement
to nearby valid nodes. Set `blend_cells` to zero to disable the taper.

To repair small holes after blending, set `fill_max_nodes` from 1 to 1024.
You can use an empty `patches` list for repair alone. The solver interpolates
XYZ from the rim by solving the discrete Laplace equation. It skips
four-connected holes that reach an edge or exceed the node limit.
When both median edge lengths are available, it also skips rims whose
bounding box diagonal exceeds four times the expected span.

Inspect `SPLICE.json` for placement decisions, counts and hashes.
The command always sets `physical_acceptance` to false. Check the geometry
and inspect changes against the scan before you accept a surface.

For each turn K, the output includes these files.

* `turn_K_xyz.npy` and `turn_K_valid.npy` hold the new grid.
* `turn_K_splice.npy` marks untouched nodes with 0, the taper with 1–254
  and patch nodes with 255. Check the separate `turn_K_filled.npy` mask
  for harmonic repairs when enabled. A value of 1 marks a repair.
* `turn_K_recovered.npy` preserves any input recovery mask.
* Set `write_mesh` to true to export `turn_K.obj` with an open seam.
  Mesh validation can reject an empty or invalid surface.

The command keeps the turn grids in memory. Use crops for large scans.
A job can contain up to 1024 turns with 16,777,216 nodes in total and
65,536 patches. The job stops if matching requires more than one billion
cell comparisons or rasterization requires more than one billion grid visits.
