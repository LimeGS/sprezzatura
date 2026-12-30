# Select a calibrated CT crop

Use this procedure to examine one bounded region before you process a larger volume.
For a reproducible exercise with an external archive, start with the [rectified PHerc0139 patch](../tutorials/native-real-crop.md).
Its local coordinates apply only to the regression example.

## Check the acquisition

1. Record the scan ID, acquisition, resolution level and authorization for this use.
2. Identify the [local NPY file or supported Zarr array](../ref/native-arrays.md), for example `scan.zarr/2`.
3. Examine the stored shape in Z, Y, X order.
4. Obtain the first sample position and spacing in X, Y, Z order from the acquisition record.
5. Examine the units in micrometres (µm).
6. Compare the required chunks against the acquisition inventory.

If the frame, handedness, scale or a required chunk is unknown, stop.
A missing chunk can look like air on some [byte read paths](../ref/native-arrays.md).
Keep the complete acquisition immutable.

## Choose a region

Open the scan in a CT viewer. Find a section where the target and adjacent layers are visible.
Select a small box with material on both sides of the target. If nearby folds affect the interpretation, include them.

For `--crop`, use three index intervals in Z, Y, X order. Include the lower bound and exclude the upper bound.
For example, `40:56,80:112,120:168` selects 16 planes, 32 rows and 48 columns.
The last included voxel has index `[55,111,167]`. Compare each bound against the array.

Use the full CT origin with `--crop`. If the input is already a cropped array, use its own first sample position.
Do not apply the crop translation twice.
For unequal axis spacing, use a [calibrated grid recipe](../tutorials/native-workflow.md#a-recipe-is-a-reproducible-input) instead of one voxel size.

## Solve the field first

Use an installed `sprezzatura` on `PATH` and an unused private output path.
This example assumes an isotropic volume. Before you run this example, set the shell variables from your measurements.
If you omit a required value, Bash stops expansion.

| Variable | Required value |
| --- | --- |
| `CT`, `FRAME` | Input path and unique acquisition frame label |
| `VOXEL_UM`, `ORIGIN_XYZ` | Positive voxel size and comma-separated full origin in µm |
| `CROP_ZYX` | Three half-open intervals without spaces |
| `SHEET_STEP` | Positive change of the field per turn in raw field units |
| `JOB` | New output path under an existing private parent, outside the input |

Examine the array shape before you start. If the dimensions differ from the acquisition record, stop.

```sh
sprezzatura inspect --source "${CT:?}"
```

Then run the field calculation.

```sh
sprezzatura reconstruct --ct "${CT:?}" --frame "${FRAME:?}" \
  --voxel-um "${VOXEL_UM:?}" --origin "${ORIGIN_XYZ:?}" \
  --crop "${CROP_ZYX:?}" --sheet-step "${SHEET_STEP:?}" \
  --until field --output "${JOB:?}"
```

This path uses classical CT observations. This method does not use a trained model.
If the result is `PAUSED`, read the stage and [check progress](monitor.md).

For `COMPLETE` at `field`, examine `stages.field.global_converged` in `RECONSTRUCT.json`.
Compare `lo_zyx` and `hi_zyx` in that receipt with the requested bounds.
Examine the grid in `configs/source.json`. You have a field at this point. No flat image exists yet.

## Select one candidate

Read the field path from `stages.field.field` in `RECONSTRUCT.json`.
Locate the observation mask under `observations.observed` in `prepare/complete/solve.json`.
Examine the field at a supported location of the target in the registered CT.

Use a field viewer that respects the field grid, origin and spacing.
Read the raw field value there. Compare the value at other points along that candidate.
If you cannot identify a consistent level, ask for a [calibration review](../advanced/surfaces.md) before extraction.

For a local patch, set `LEVEL` to the selected raw field value.
For one continuous turn, use the [spiral workflow](../advanced/surfaces.md) instead. Repeat the same field options in the same shell.

A continuation can reuse the stored crop. Make sure that the source CT still matches the input from the first run.
Remove the stage limit. Request a single-level audit with `--level`.

A non-spiral `--levels` batch only verifies the TIFXYZ files, even with one entry.
A repeated command can [reuse the original report](../guides/field/native-reconstruct.md#coordinate-conventions-and-limits).

```sh
sprezzatura reconstruct --ct "${CT:?}" --frame "${FRAME:?}" \
  --voxel-um "${VOXEL_UM:?}" --origin "${ORIGIN_XYZ:?}" \
  --crop "${CROP_ZYX:?}" --sheet-step "${SHEET_STEP:?}" \
  --level "${LEVEL:?}" --audit --output "${JOB:?}"
```

Look for `COMPLETE` with an `audit-surface` entry under `stages.audit`.
Examine `audit/AUDIT.json` and the product at `products/render/data/tifxyz`.
The built-in audit limits describe this command. Define separate scientific acceptance criteria for your study.
If you change a stage that already has a saved configuration, use a new path.

See the [full command guide](../guides/field/native-reconstruct.md) for alternate inputs.
Before you increase the region, do a [physical inspection](review.md).
