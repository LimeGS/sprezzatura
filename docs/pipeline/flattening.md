# 06 · Flatten or project the mesh

Map a curved surface to a two-dimensional grid. Keep the link from each covered pixel to physical space.

## Inputs and outputs

Start with an indexed triangle mesh in physical XYZ micrometres.
For the native `run` workflow, `flatten/data/` contains `xyz.npy`, `normals.npy` and `mask.npy`.
The regular UV path also writes `uv.obj`. The cylindrical path constructs the grid directly.

## How it works

![A pixel maps to one XYZ point. If D crosses edge BC, the triangles overlap.](../assets/pipeline/flattening.svg)

A pixel maps to one XYZ point. If D crosses edge BC, the triangles overlap.

[Enlarge the diagram](../assets/pipeline/flattening.svg) · [Test step 06](../notebooks/patch.ipynb)

**Related notebooks** · [Extract and audit](../../notebooks/03_surfaces/01_extract_and_audit_from_drive.ipynb)

### Real CT example

The native chart has a median ratio of UV length to physical edge length of approximately 1.0001.
In a copy, double the U coordinate. The median ratio increases to approximately 1.5695.
The native audit measures triangle distortion separately.

The synthetic viewer also doubles U. The [synthetic notebook](../notebooks/patch.ipynb) tests a different defect.
It moves a vertex across the opposite edge to produce an overlap.

[Replay step 06 on PHerc0139](../notebooks/real-ct.ipynb) · [Show private figures](../notebooks/README.md#replay-a-real-crop)

<div data-ct-stage="flattening"></div>

### Method

Two folds can be close in space but far apart along the sheet.
A flat view needs coordinates that follow the surface. A projection along one CT axis can put the folds on top of each other.

For an open mesh, least squares conformal mapping (LSCM) assigns plane coordinates U and V to the vertices.
It fixes two boundary vertices on each component and fits the local angles.
[SLIM refinement](../science/flattening.md#assign-plane-coordinates) can reduce stretch and compression.
If the surface cannot fit in one chart without overlap, a cut can divide it into simpler patches.

For each covered pixel, the rasterizer finds its triangle in the flat chart.
The position within that triangle gives three weights that sum to one.
The same weights on the physical vertices give the XYZ point. The rasterizer also interpolates the normal and makes it a unit vector.

### Worked example

Take the [plane at X = 27 µm](extraction.md#worked-example).
For this example, set U along Y and V along Z. Set the chart origin at `(27, 26, 50)` µm.
The actual chart can have a different origin or orientation.

```text
flat position      (U, V) = (3, 5) µm
physical position  (X, Y, Z) = (27, 26 + 3, 50 + 5) = (27, 29, 55) µm
```

The normal points along positive X. [Stage 07](rendering.md#worked-example) uses this direction to sample on each side of the sheet.

## Procedure

1. Examine face orientation, connectivity and boundary loops.
2. [Prepare a chart](../guides/surfaces/native-disk.md) if a closed component needs a cut. Keep the vertex mapping.
3. Select the projection and sampling settings.
4. Run the planned `flatten` stage.
5. Examine `flatten/receipt.json`.
6. Examine coverage, orientation and local stretch before you sample the CT.

### Select a chart and a raster

Use `sprezzatura flatten --config recipe.json --output chart` for a new native workflow.
Set `surface.flattening` before you start the workflow.
Use the [staged procedure](README.md#run-one-stage-at-a-time) to examine the mesh first.

| Value | When to use it |
| --- | --- |
| `lscm` | Default without spiral settings. Start here for an open mesh without a UV map. |
| `slim` | Refine a seed to reduce distortion. The default backend is the CPU. Compare the initial and final energies. |
| `cuda-slim` | Use a supported GPU library with the configured digest. Examine `slim_backend` in the receipt. |
| `existing` | Preserve the UV coordinates of an imported OBJ mesh. |
| `fibre-slim` | Compare orientation with the material directions. Examine `flipped_faces` and `stretch_p95`. |
| `turn-slim` | **Recommended for single-turn S-folds/hairpins** via `extract-sheet` (3D manifold flatten, Z-slab snap, and global Huber-IRLS sheet locking). |
| `spiral` | For an angular chart, supply `surface.spiral` with the axis, columns, rows and Z sampling. |

For `slim` and `cuda-slim`, start with `surface.seed` set to `lscm`.
Use `existing` only with an imported mesh that has UV coordinates.
For automatic cuts, select a [disk seed](../guides/surfaces/native-disk.md). Keep the vertex mapping in `parent.npy`.

| Seed | Selection |
| --- | --- |
| `pca` | Project a nearly flat patch onto its principal axes. |
| `tutte` | Use a circular boundary and uniform weights. |
| `mvc` | Refine the circular map with mean value weights for irregular triangles. |
| `arap` | Use MVC as the starting map. Compare the result after 20 local and global steps. |

The refinement budget `surface.iterations` defaults to 200. The range is 1 to 10,000.
The relative tolerance `surface.rtol` defaults to `1e-6`. The range is zero to less than 1.
Use zero for a fixed budget. Do not use these two keys for `fibre-slim`.

## Variants

| Path | Use | Examine |
| --- | --- | --- |
| [LSCM](../guides/surfaces/native-mesh.md) | Fit a conformal map to open components | Contact, flipped faces and metric distortion |
| [SLIM](../guides/surfaces/native-slim-cpu.md) | Refine a valid seed | `initial_energy`, `energy`, `iterations`, `converged` and `metric_pass` |
| `existing` | Reuse OBJ texture coordinates | Seam vertices and UV validity |
| [Cylindrical projection](../guides/surfaces/native-spiral.md) | Sample by angle and height | Axis, radial range, competing hits and cut location |
| [Fibre-aligned flattening](../guides/surfaces/native-sheet-extract.md) | Orient a chart with local fibre directions | Frame agreement, stretch and support |

For a regular raster, supply positive `pitch_um` or both `width` and `height` of at least two pixels.
The default pitch is the smallest spacing in the sampling geometry.
The `fibre-slim` raster uses pitch even when you supply dimensions.
For cylindrical projection, omit all three settings.
The optional direct CUDA SLIM plugin changes UV refinement independently of the field solver.

## Check and recover

A solver can stop with a poor chart. Review metric checks even when refinement converged.
If faces overlap, examine the topology and [divide the mesh](../guides/surfaces/native-surface-charts.md) where necessary.
Keep each attempt separate. Increased raster resolution cannot repair an invalid map.

See the [flattening model](../science/flattening.md), [implementation](../../engine/src/workflow/pipeline.cpp)
and [SLIM tests](../../engine/tests/slim_cpu.cpp).

**Next** · [Render the CT layers](rendering.md).
