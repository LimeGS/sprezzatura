# Extracting open spiral turns

`surface.turn` unwraps a volume before native mesh extraction. Use it with
a measured or solved field, its support and an explicit winding calibration.
The independent [spiral projection](native-spiral.md) can then map that
mesh to an angular raster. For example, use this surface in a `run` recipe.

```json
{
  "surface": {
    "level": 2,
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

For a `sheets` batch replace `"level": 2` with `"levels": [2, 3]`.
The [test executable](../../../engine/tests/turn.cpp) accepts `--fixture NEW_DIR`
to write both recipes and their NPY inputs. The example has a radial field
with 5.5 µm per turn and a top-level `sheet_step` of 2 field units.

## Coordinates and support

* Supply at least two finite XYZ umbilicus samples in µm in strictly
  increasing Z order. The extractor interpolates XY linearly between
  samples. For half-slice and cropped-volume calculations beyond the
  endpoints, it holds XY constant.
* Use a positive finite `sheet_step` in field units per turn. Measure theta in [0, 2π) from +X toward +Y about the local axis.
  For a signed winding sense `h` of +1 or −1, calculate `s = field / sheet_step - h * theta / (2π)`.
* The level is an integer turn index `k`, including negative indices.
  Extract `s = k + phase + offset`. Phase is in [0, 1), default 0.5.
  The default `surface_side` is `"mid"` with zero offset. For `"recto"`
  and `"verso"`, supply a signed `hv_offset_sheets` of magnitude less
  than one. Recto subtracts half that value and verso adds half.
* Exclude the core within 1.5 times the larger XY spacing.
  Exclude the +X cut within 1.5 Y spacings of the swept axis. The sweep samples the
  center and both half-slice boundaries. The current
  [extractor](../../../engine/src/workflow/turn.cpp) excludes
  `r < 1.5 * max(dx, dy)` around the center.

    The cut excludes
    `x > min(axis_x)` with `min(axis_y) - 1.5 * dy < y < max(axis_y) + 1.5 * dy`
    across those three samples. Original holes remain excluded.
    A cell requires all eight nodes to be observed. An additional check
    rejects triangles whose bounds may cross the cut inside a Z interval,
    including sharp axis bends missed by the half-slice samples.

The mesh remains open at the cut. A continuation from the tail of turn
`k` belongs to the head of `k + h`. Do not close a turn onto itself.
This path uses the native tetrahedral extractor. Matching the historical
field and mask does not imply identical vertex ordering or triangulation.
The caller owns axis, sense, phase and side calibration.

## Recovering observed nodes at a cut

Add this optional object inside `surface` to recover the end of turn 2
against turn 3 in the example. Supply a finite positive tolerance in µm.

```json
{"recover_cut": {"head": false, "tail": true, "tolerance_um": 0.2}}
```

For turn `k`, `head` requests the neighbour at `k - h` and `tail` requests
`k + h`. Request either or both. Each enabled flank re-extracts
and projects its neighbour, even when it is outside the requested batch.
Select neighbours present in the volume. For C++ callers retaining both
native rasters, `recover_turn_cut` updates a distinct pair in place.
It returns the count of newly supported grid nodes.

Use the same umbilicus for extraction and projection. Set the projection
seam angle to zero. Align consecutive rows with native Z planes. The signed angular
chart examines the whole observed positive X ray.

A row requires a
single continuous contour matching four original samples on each flank
within the supplied tolerance. The check excludes possible competing
roots near the axis, ambiguous marching squares cells and exact-level
contacts without an X crossing. Each new face requires an observed
strictly monotone bracket across the two Z planes. Insufficient angular
resolution can leave each row open.

Only missing grid samples can change. New normals use neighbouring
angular and vertical samples and must point outward. Rows lacking an
adjacent sample to estimate a normal stay open. Recovery leaves the
original 3D mesh untouched. Comparing both winding senses in the test
fixture against the historical signed-chart algorithm gives identical
support and a maximum coordinate difference below 1e-12 µm.
