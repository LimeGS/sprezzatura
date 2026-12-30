# 01 · Calibrate the CT volume

Locate each CT sample in the same physical frame as the field and the eventual surface.

## Inputs and outputs

Start with the acquisition metadata, a specific image level and a scalar volume.
The result is a calibrated input description. This step can leave the original array unchanged.

| Native recipe entry | Meaning |
| --- | --- |
| `frame` | Name of the physical coordinate system |
| `calibration` | Description of the calibration used |
| `grid.shape_zyx` | Number of field nodes along Z, Y and X |
| `ct_grid` | Geometry of a separate CT for rendering |
| `map_grid` | Geometry of a CT or prediction lattice for observation preparation |
| `grid.origin_xyz` | Physical position of the first sample in micrometres |
| `grid.spacing_xyz` | Positive distance between samples on each axis in micrometres |
| `sheet_step` | Positive change in raw winding field units per turn |

## How it works

![The first X sample moves from 24 to 38 µm if you add the displacement twice.](../assets/pipeline/calibration.svg)

The first X sample moves from 24 to 38 µm if you add the displacement twice.

[Enlarge the diagram](../assets/pipeline/calibration.svg) · [Test step 01](../notebooks/patch.ipynb)

**Related notebooks** · [Whole scroll](../../notebooks/00_end_to_end/01_full_scroll_pipeline.ipynb)

### Real CT example

Use the 17-plane PHerc0139 crop with a local pitch of 9.362 µm. Local plane 8 corresponds to source depth 14.
The control applies the depth offset a second time. The section moves by 56.172 µm.

[Replay step 01 on PHerc0139](../notebooks/real-ct.ipynb) · [Show private figures](../notebooks/README.md#replay-a-real-crop)

<div data-ct-stage="calibration"></div>

### Method

A CT array gives the order of the samples. A mesh gives positions in space.
Express the mesh vertex and CT sample in the same physical frame and units.
Each grid can have its own origin and spacing.
For an axis-aligned grid, the origin is the center of the first sample.
Each step along an axis adds the spacing for that axis.

Read the array index in ZYX order. Apply the spacing in XYZ order.
For a point between samples, reverse this calculation to find the fractional index.
An error in the origin shifts the whole patch. An error in spacing increases with distance from the origin.

### Worked example

Use the [example crop](../science/foundations.md#worked-crop) with full CT origin `(10, 20, 30)` µm and spacing `(2, 3, 5)` µm.
The crop starts at full CT index `[4, 2, 7]`.

```text
X = 10 + 7 × 2 = 24 µm
Y = 20 + 2 × 3 = 26 µm
Z = 30 + 4 × 5 = 50 µm
```

The first two X samples in the crop have positions 24 and 26 µm.
In this example the field nodes coincide with the CT samples in the crop.
If the grids differ, use the field spacing for the [field differences](field.md#worked-example).

## Procedure

1. Identify the scan, image level and stored axis order from the source metadata.
2. Compare the [array format](../ref/native-arrays.md) with the requirements of the intended command.
3. Record the array extent in ZYX order.
4. Compute the first retained sample position for an independent crop. Use the [worked example](../science/foundations.md).
5. Supply explicit geometry for each distinct lattice.
6. Compare two known locations against the source scan. Include a point away from the origin.

### Select the source grid

Use these commands for a local array. Replace `ct.npy` with the selected file or array directory.

```sh
sprezzatura inspect --source ct.npy
sprezzatura hash --source ct.npy
```

Compare `shape` with the expected ZYX dimensions. Keep `sha256` with the acquisition record.
The two results give no spacing or direction. Obtain those values from the scan metadata.

| Case | Native recipe setting |
| --- | --- |
| One lattice | Use `grid` alone. Set `origin_xyz` and `spacing_xyz` in µm. |
| CT or predictions on a different observation grid | Supply `map_grid` with shape, origin and spacing. Give explicit geometry for both grids. Keep the field inside the source extent. |
| Prepared targets or an imported field with a separate sampling CT | Use `ct_grid.origin_xyz` and `ct_grid.spacing_xyz`. The CT array supplies its shape. Omit `ct_grid` for a CT-only solve. |

For example, the [plane recipe](README.md#create-the-inputs) has two origins.
Its target starts at the first retained sample. Its sampling CT starts at the full CT origin.

## Variants

Use a [native recipe](../tutorials/native-workflow.md) for anisotropic spacing.
For [direct reconstruction](../guides/field/native-reconstruct.md), `--origin` describes the full CT even with `--crop`.
The command applies the crop displacement. Applying it again misregisters the input.

For a [local Zarr crop](../guides/field/native-fetch.md), keep the published chunk inventory and original indices.
Reader support for a format can exceed the formats a specific model accepts.

## Check and recover

Compare the measured distance between the two known locations with the declared geometry.
Make sure that required chunks exist. Some byte readers can substitute zero for an absent chunk.

If a frame or scale is unknown, stop. Get the missing metadata.
A matching shape alone cannot show that the registration is correct.
Use a new workspace for revised geometry.

[Array checks](../../engine/tests/arrays.cpp) exercise the reader.
The operator supplies the scan calibration.

**Next** · Use [predictions](predictions.md) or go directly to [classical preparation](preparation.md).
