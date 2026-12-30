# Check a rendered surface against the field and CT

Use `audit-surface` after a native [TIFXYZ export](../../ref/native-render.md).
The command checks the delivered geometry, field values and CT intensity
at the requested depths. It runs on CPU. It needs the local CT and field.
The result is numerical evidence only. Examine the surface on the original
scan before you accept the reconstruction.

## Try the planar example

Use the same executable for both commands. Start in an empty directory.

```sh
sprezzatura demo --output scan
cat >audit.json <<'JSON'
{
  "schema": "sprezzatura-surface-audit-v1",
  "tifxyz": "scan/run/render/data/tifxyz",
  "ct": "scan/ct.npy",
  "field": "scan/run/field/data/field.npy",
  "mask": "scan/run/field/data/observed.npy",
  "grid": {"origin_xyz":[0,0,0], "spacing_xyz":[1.5,2.75,3.75]},
  "level": 2.15,
  "sheet_step": 1,
  "pitch_um": 1,
  "max_error_sheets": 0.001,
  "max_stretch": 1.01
}
JSON
sprezzatura audit-surface --config audit.json --output checks
cat checks/AUDIT.json
```

The example limits apply to this plane. Set limits for your data before
the run. For C++ use `wf::flow::audit_surface(config, output)` from
[wf/surface_audit.hpp](../../../engine/include/wf/surface_audit.hpp).
The function returns the report as JSON. A failed check throws an
exception. The CLI exits with a nonzero status on failure.

## Specify the inputs

Use a new output path outside the source directories. Its parent must
exist. The command resolves relative paths from the configuration file.
Use local NPY, Zarr v2/v3 arrays, or remote cached Zarr v2/v3 objects via the
shared `VolumeSource` helper (`{"url":"...","cache_dir":"...","online":true}`).

Keep sources immutable. Replace a local path with `{"path":"...","sha256":"..."}`
(or pin a remote Zarr with `zarr_json_sha256`, `zarray_sha256`, or
`metadata_sha256`) to require a specific source digest. Remote `ct`, `field` and `mask` inputs can use shared defaults.

The optional top-level keys are `cache_dir`, `online` (default `false`) and `max_cache_bytes`.
The command records the remote sources under `remote_sources` in `AUDIT.json`.
To verify the source identity, use this option with the source CT digest
and the verified field digest. A path alone records the input
digest but cannot identify a previously approved scan.

| Input | Meaning |
| --- | --- |
| `tifxyz`, `ct` | Native product directory and the source CT. The checked product supplies the CT shape, XYZ origin, spacing and offsets. |
| `field`, `grid` | Scalar W and its `origin_xyz` and `spacing_xyz` in micrometres. You can supply `shape_zyx` to check the dimensions. |
| `mask` | Optional binary observation mask on the field grid. If omitted, the report sets `support_checked` to false. |
| `max_unobserved` | Only with a mask. Maximum total number of field samples that touch an unobserved corner. Default 0. All samples still need finite field values and must pass the error check. At least one vertex must have full support. |
| `sheet_step` | Positive W change per sheet. |
| `level` | Raw field value for an isosurface. With `turn`, use the integer turn index instead. |
| `turn` | Optional [turn recipe](native-turn.md). Keep the original handedness, axis, side and phase. |
| `turn_end` | Optional inclusive last integer turn. Requires `turn` and a value greater than `level`. Omit for a single open chart. |
| `pitch_um` | Positive nominal raster pitch in micrometres. This profile assumes square raster cells. |
| `diagnostic_maps` | Optional boolean for a joint interval with a mask. Keep maps on numerical failures. Default `false`. |
| `max_error_sheets` | Maximum absolute field error in sheets. Use a finite value from zero up to, but excluding, half a sheet. |
| `max_stretch` | Maximum factor for local extension or compression. Use a finite value of at least 1. |

## Interpret the report

1. The command verifies the input inventory, TIFF metadata, masks, values
   and hashes. It rebuilds XYZ and unit normals from the shipped files.
2. It splits full raster cells on the upper-left to lower-right diagonal.
   Three covered corners define one triangle. Each covered pixel must
   belong to a triangle. Each triangle must have positive area. Its
   orientation relative to all three normals must agree across the chart.

    The report gives the total area and the smallest absolute cosine.
    It also reports the maximum local stretch for the mapping from physical UV to XYZ.
    Local stretch is the larger of the largest singular value and the reciprocal of the smallest singular value.
3. It checks each pair of triangles that shares no raster vertex. It
   first compares bounding boxes in XYZ. `nonlocal_box_overlaps` counts
   the pairs whose boxes overlap or touch. For each such pair, the command searches for a separating axis.
   The gap on that axis must remain positive after the rounding allowance.
   Contact or uncertain separation fails the check.
4. It samples W at each covered vertex and triangle center. It checks
   the trilinear field against the requested level.

    For an open turn, it
    subtracts the signed angle in revolutions from W divided by the sheet
    step. The reference level includes the phase and side offset. It
    rejects turn samples in the [excluded core and cut](native-turn.md).
    The command reports the peak and root mean square errors in sheets.
    It counts a sample as unobserved if any corner with positive weight
    lacks support. It records vertex and center counts separately.
5. At field boundaries, float32 delivery and rasterization can move a point
   slightly outside the volume. Per axis, the allowed distance in grid cells
   is the smaller of 0.001 and `1e-9 + 2^-23 * abs(X - O) / S`. Here X is
   the physical coordinate, O is the output origin and S is field spacing.
   The report records the number of clamped samples and the maximum change.
6. An independent scalar sampler replays each CT layer at its original
   offset. It compares each support bit and requires the same float32
   intensity for each valid sample. CT positions outside the volume get
   no boundary allowance. The command rechecks the sources before it
   publishes `AUDIT.json`.

### Joint interval

With `turn_end`, the positive X ray is an internal boundary. The core stays excluded.
At each covered vertex and triangle center, subtract the phase, side offset and signed angle from W in sheets.

Select the nearest integer turn. Reject indices outside the interval and residuals above the configured tolerance.
The unwrapped coordinate equals the index plus the signed angle in revolutions.
Its range on each raster edge and each triangle including its center must stay below half a revolution.

| Additional array | Value at a supported pixel |
| --- | --- |
| `support.npy` | With a mask, sum of observed trilinear weights. Only fully observed vertices have value one. |
| `turn_index.npy` | Signed integer turn stored as float64 |
| `field_error.npy` | Absolute vertex residual in sheets |
| `distortion.npy` | Largest adjacent triangle value of `max(sigma_max, 1/sigma_min) - 1` for the physical UV to XYZ map |
| `seam_error_px.npy` | Absolute difference between the 3D step in pixel units and one, at the right end of a horizontal turn crossing |

With `diagnostic_maps`, the command records excess residuals, out-of-range labels, continuity violations, isolated pixels and excessive stretch.
An out-of-range label is clamped to the nearest requested endpoint for display. The residual uses that endpoint.

The receipt reports `REVIEW_REQUIRED` for any such failure or a support failure.
The notebook saves the summary. Then it rejects the result. Source changes, invalid geometry, folds, contact and CT mismatches still abort the audit.
The diagnostic reader can cache up to 96 MiB per NPY source.

Missing values are NaN. The median and 95th percentile use individual raster triangles before the adjacent maximum.
The [notebook cut search](../../../notebooks/README.md#choose-the-cut) compares alternative internal boundaries on these same samples.

The native turn and seam maps remain in the +X convention. The notebook writes separate piece labels and cut errors.
The crossing error measures local spacing. It cannot establish correspondence between unrelated physical sheets.

Contact tests apply within each TIFXYZ tile in `audit-surface`. For multi-turn tiled atlases, `wf::flow::audit_atlas_contacts` checks 3D triangle intersections across distinct tiles using per-tile bounding volume hierarchies and separating-axis tests.
The diagnostic reader caches `|u1` and `|b1` masks up to 96 MiB per NPY source. The shared function `wf::flow::classify_support` classifies stencil support as `absent`, `partial` or `complete`.

The command keeps the geometry, triangle indices, a tree of bounding boxes,
one intensity plane, small interpolation blocks and the current decoded
chunks in memory. It also hashes all files
in each source directory. Plan for this I/O on full volumes.

The [native tests](../../../engine/tests/surface_audit.cpp) cover an anisotropic plane, a changing turn axis, support gaps, folds and distortion.
They also cover inverted normals, changed inputs, wrong turns, tangencies, coplanar overlaps and transverse crossings.
The contact check skips pairs with a common raster
vertex. A passing result does not establish global injectivity, connectivity,
acquisition accuracy, exact mesh correspondence or continuous coverage
between samples. It does not replace the historical direct-field intersection
and coverage proof.
`physical_acceptance` stays false.
