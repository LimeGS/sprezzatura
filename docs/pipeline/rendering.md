# 07 · Render CT layers and export TIFXYZ

Sample the source CT at signed distances from the surface. Keep geometry and sample validity with the images.

## Inputs and outputs

Use the surface XYZ grid, unit normals, geometric support and a registered CT.
Supply the CT origin and spacing in the same physical frame as the surface.
The native `run` product is `render/data/tifxyz/`.
A single-level `scroll run` places this path under `products/`.
A regular `sheets` batch has a separate path under each `sheet-NNNN/`.

## How it works

![A reversed normal exchanges 40 and 100. The center value stays at 70.](../assets/pipeline/rendering.svg)

A reversed normal exchanges 40 and 100. The center value stays at 70.

[Enlarge the diagram](../assets/pipeline/rendering.svg) · [Test step 07](../notebooks/patch.ipynb)

**Related notebooks** · [Extract and audit](../../notebooks/03_surfaces/01_extract_and_audit_from_drive.ipynb)

### Real CT example

The geometry covers 4,800 pixels. The three layers have 4,453, 4,800 and 4,796 samples in offset order.
At −9.362 µm, 347 geometry pixels have no valid CT sample. Keep these pixels separate from zero intensity.

[Replay step 07 on PHerc0139](../notebooks/real-ct.ipynb) · [Show private figures](../notebooks/README.md#replay-a-real-crop)

<div data-ct-stage="rendering"></div>

### Method

A flat pixel identifies a surface position. Its intensity depends on the depth that we select in the CT.
The exporter reads the position and unit normal from the encoded geometry.
For each depth, it multiplies the normal by the signed offset and adds that displacement to the position.

The [CT sampler](../science/flattening.md#locate-a-ct-sample) converts this point to a fractional array index.
Trilinear interpolation gives more weight to the nearer sample on each axis.
A point can lie inside the CT at one depth and outside it at another.
Thus each layer has its own mask.

### Worked example

Use the [surface point](flattening.md#worked-example) at `(27, 29, 55)` µm and the [full CT grid](calibration.md#worked-example).
Use CT values of 40 at index `[5, 3, 8]` and 100 at `[5, 3, 9]`.
Use the offset order `[-1, 0, 1]` µm and a normal of `(1, 0, 0)`.

| Layer | Offset (µm) | X (µm) | Full CT index in ZYX | Intensity |
| --- | ---: | ---: | --- | ---: |
| `0000` | −1 | 26 | `[5, 3, 8]` | 40 |
| `0001` | 0 | 27 | `[5, 3, 8.5]` | 70 |
| `0002` | +1 | 28 | `[5, 3, 9]` | 100 |

At zero offset the samples contribute equally. With the opposite normal, the three values are 100, 70 and 40.

## Procedure

1. Examine the CT identity and the direction of the normals.
2. Set the ordered `surface.offsets_um` values. Include zero to examine the surface itself.
3. Supply explicit `ct_grid` geometry if the CT uses a different sampling lattice.
4. Run the planned `render` stage or the [volume workflow](../tutorials/native-volume.md).
5. Match each layer number to its offset. If you included zero, open that layer first.
6. Examine the layer mask before you interpret intensities.

### Select depths and masks

Use `sprezzatura render --config recipe.json --output layers` for a new native workflow.
To sample a native TIFXYZ grid again, supply `tifxyz` and `ct` in the recipe.
Omit `surface.level`, the flattening options and raster dimensions for that input.

| Native control | Value | When to use it |
| --- | --- | --- |
| `surface.offsets_um` | 1 to 1024 finite distances in µm. Default `[0]`. | Use zero for the surface. Include both signs to compare sides. |
| `surface.max_sheet_fraction` | Above zero and at most 1. Omit to disable the clearance test. | If an offset could reach the next sheet, use this test with a field. |

For the [plane](README.md#reproduce-the-plane), use `[-1, 0, 1]`.
Read `depth_offsets_um` and `ct_pixels` in `meta.json` in the same order.
Layer `0000` is the first entry, even for an asymmetric list.

The clearance test uses the largest absolute offset. A failed test removes the pixel from the output geometry.
A CT sample outside the volume can leave the geometry intact and remove only that layer sample.
Compare `mask.tif` with each layer mask.

## Variants

To change only the depths, use an existing native `tifxyz` grid with a compatible CT.
The [sampling API](../guides/surfaces/native-ct.md) also exposes direct sampling.
For a field-based level, `surface.max_sheet_fraction` limits sampling to a fraction of the estimated local spacing.

Use a value greater than zero and at most one. Omit this option for existing meshes and TIFXYZ inputs.
When this setting is active, read `cleared_pixels`. A passing clearance check cannot identify the physical sheet.

## Check and recover

| File | Check |
| --- | --- |
| `meta.json` | Examine the output voxel size and origin before you convert coordinates. |
| `x.tif`, `y.tif`, `z.tif`, `mask.tif` | Read coordinates only where the geometry mask is 255. |
| `normal-x.tif`, `normal-y.tif`, `normal-z.tif` | Examine the physical direction of positive offsets. |
| `layers/0000.tif`, `layers/0000-mask.tif` | Examine support for the first depth. Repeat for each depth. |
| `VERIFIED.json` | Keep the inventory with the complete product. |

A valid geometric point can have no CT sample at a particular depth.
Examine the depth, frame and CT extent before you render again.
When you change the request, keep the initial product.

See [TIFXYZ](../ref/native-render.md), [sampling geometry](../science/flattening.md)
and [render tests](../../engine/tests/render.cpp).

**Next** · [Do the product checks](verification.md).
