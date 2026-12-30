# Inspect and preserve a reconstructed sheet

Use this procedure for the checks on a native TIFXYZ product.
Trace a feature in the flat image to the source CT.
It is a review aid. Physical acceptance depends on your study and independent evidence.

## Check what was verified

1. Identify the source CT revision, recipe, coordinate frame and executable.
2. Examine the [workflow result](monitor.md) for the stages you requested.
3. If the workflow included a solve, examine the solver report for convergence.
4. Set `SURFACE` to the TIFXYZ directory.
5. Use `verify-tifxyz` on the exported files.

```sh
sprezzatura verify-tifxyz --source "${SURFACE:?}"
```

A `PASS` establishes integrity under the [TIFXYZ format checks](../ref/native-render.md).
For an imported field, get a separate solver record.
For a supported product, run the [surface audit](../guides/surfaces/native-surface-audit.md) with the matching field, mask and CT.
Compare the error, stretch and support results against limits set before the run.
If `support_checked` is false, the audit lacks a support check.
Keep any `REVIEW_REQUIRED` diagnostics.

## Locate one pixel in the scan

Use a viewer that reads 32-bit floating-point TIFF values without a change of scale.
Use original pixel coordinates. Before you read positions, disable display rotation, cropping and resizing.

1. Read `depth_offsets_um` in `meta.json`. If the list includes zero, find its position.
2. Record the row and column of the feature as zero-based indices.
3. Read `mask.tif` at that pixel. A value of 255 indicates mapped geometry. Stop at a hole (0).
4. Examine the corresponding layer mask, for example `layers/0001-mask.tif`. If the sample is invalid, stop.
5. Read `x.tif`, `y.tif` and `z.tif` at the same row and column.
6. Read `voxel_um` and `output_origin_xyz_um` from `meta.json`.
7. Compare `ct_origin_xyz_um` and `ct_spacing_xyz_um` with the acquisition record.

The coordinate planes describe the surface in output voxels. For each axis, use the [recorded transform](../ref/native-render.md).

```text
surface position (µm) = output coordinate × voxel size (µm) + output origin (µm)
layer position (µm)   = surface position + signed offset (µm) × unit normal
CT index              = (layer position − CT origin) / CT spacing
```

For a nonzero offset, use the normalized direction from the three `normal-*.tif` planes.
The CT index can be fractional. Calculate the position in XYZ order. Then use ZYX order for array access.

For example, the output X coordinate is 8 and the voxel size is 2 µm.
With an output origin of 10 µm, the X position is 26 µm.
At zero offset, a CT origin of 6 µm and spacing of 4 µm give X index 5.

## Inspect continuity

1. Locate the mapped point in a registered viewer of the source CT.
2. Follow nearby mapped points across several CT sections.
3. Examine both sides of each fold, gap, join or apparent change of sheet.
4. Compare neighboring depth samples where their masks permit it.
5. Mark unsupported or ambiguous regions for independent review.

A smooth image can cross between physical sheets. A dark pixel can also be a display of missing data.
Use the [failure atlas](../troubleshooting/atlas.md) to investigate these cases.
An automated result with `physical_review: "unassessed"` leaves the physical question open.

## Preserve the evidence

Keep the full TIFXYZ directory. It includes `VERIFIED.json`, metadata, normals, coordinates, masks and layers.
Copy it to authorized private storage. Run `verify-tifxyz` on the copy.

For a quick visual comparison, export a separate viewing copy of the selected TIFF layer and its mask.
Record any display scaling. Keep the original floating-point samples for measurement.
Keep the initial workspace intact for future verification or resumption.

Write a separate review record. Do not edit the engine receipts.

| Record | Include |
| --- | --- |
| Identity | Acquisition, source revision, recipe, field, product and executable identifiers |
| Location | Region, frame, level or turn, inspected offsets and registration transform |
| Evidence | Numerical checks, mask coverage, sections inspected, independent comparison and disagreements |
| Decision | Reviewer, date, scope, unresolved regions and next check |

Keep coordinates, CT images and records in the private data workspace. Use [product export](../guides/surfaces/native-product-export.md) for curves or prediction channels.
