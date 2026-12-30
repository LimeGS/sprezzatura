# Continuous multi-turn sheets

The native `sheets` command accepts an optional top-level `stitch` object.
Start from the [spiral turn example](native-turn.md). Use 256 columns
per turn and supply the following keys alongside the field and CT.

```json
{
  "stitch": {"tolerance_um": 0.2},
  "surface": {
    "levels": [2, 3],
    "turn": {
      "umbilicus": [[32, 32, 0], [32, 32, 4]],
      "h": 1, "phase": 0.37
    },
    "spiral": {
      "umbilicus": [[32, 32, 0], [32, 32, 4]],
      "columns": 256, "rows": 5,
      "z_start": 0, "z_step": 1, "smoothing_um": 0
    },
    "offsets_um": [-1, 0, 1]
  }
}
```

The combined output contains `complete/stitched/mesh.obj` and
`complete/stitched/tifxyz`. Keep `surface.recover_cut` disabled. Stitching
needs the original open projections and handles their internal cuts.
The first and last edges of the combined grid remain open.

## Requirements and checks

* Supply two or more consecutive integer levels, ascending or descending.
  Set `tolerance_um` to a finite positive distance. The current
  [batch validator](../../../engine/src/workflow/sheets.cpp) requires at least
  20 columns per turn.
  Columns follow the winding sense. For levels [2, 3] and `h = -1` the
  first block is turn 3 and the second is turn 2.
* Use one set of physical XYZ axis samples, consecutive native Z planes
  and the positive X cut. Before you join the turns, make sure that the two outside columns
  of each native grid lack support. The signed contour recovery operates once
  per internal cut. Its eight anchor distances must be within
  `tolerance_um`. Original samples keep their coordinates and normals.
* Each internal cut must contribute at least one complete, observed
  four-corner cell. Missing rows stay open. Gaps between overlapping turns
  must have a consistent nonzero radial sign. An invalid projection row,
  angular bin, normal or support mask fails the join.
* Each complete raster cell uses its shorter 3D diagonal. Adjacent faces
  reuse the same vertex index at each common sample, including recovered
  flanks. The generator checks outward orientation, agreement with the
  supplied normals, connectedness and a single incident fan at each vertex.
  The nominal edge limit is five times the median in its raster direction.
  The current [edge check](../../../engine/src/workflow/stitch.cpp) accepts finite
  lengths in µm with `0 < length <= 5 * max(1e-9, median)`.

    The output mesh represents the projected raster. It has
    distinct topology from the per-turn tetrahedral extraction meshes.
* Combined output limits are 65,536 columns, 16,777,216 grid positions,
  1,000,000 referenced vertices and 2,000,000 triangles. The combined
  [TIFXYZ stack](../../ref/native-render.md) permits 64,000,000 total samples.
  If a single sheet exceeds these limits, use shorter runs.

The [native test](../../../engine/tests/stitch.cpp) covers both winding senses,
reverse input order, three turns, partial and missing support, invalid
normals, displaced nodes, coinciding radii and nonmanifold vertices.
Run `workflow_stitch_test --fixture NEW_DIR` for OBJ round trips and
NPY grids. On these two-turn fixtures the historical `grid_mesh`
produced identical indexed triangles and vertices. These checks do not
establish physical continuity in a real scan or detect each off-grid
self-intersection.
