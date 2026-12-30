# 05 · Extract a candidate sheet

Select a surface in the winding field. Determine whether the selection denotes a raw level or a calibrated turn.

## Inputs and outputs

Supply W, its physical grid and its support. For a turn, supply the calibrated axis, winding sense and phase.
A native `run` with a mesh stage writes `mesh/data/mesh.obj`.
An imported field needs its own convergence evidence. A successful import only validates the supplied input.

## How it works

![Crossings form a plane at X = 27 µm. A strip without support splits the mesh.](../assets/pipeline/extraction.svg)

Crossings form a plane at X = 27 µm. A strip without support splits the mesh.

[Enlarge the diagram](../assets/pipeline/extraction.svg) · [Test step 05](../notebooks/patch.ipynb)

**Related notebooks** · [CPU mesh](../../python/sprezzatura/examples/prepared_mesh.ipynb) · [Extract and audit](../../notebooks/03_surfaces/01_extract_and_audit_from_drive.ipynb)

### Real CT example

Level 0.5 gives 21,845 vertices and 42,774 faces. The notebook shows the XY projection by depth.
The viewer shows the first supported Z crossing and the edges in one XZ section.
It does not test all eight corners of a cell or build a new mesh.
The control requests a level above the maximum field value. No supported edge can cross that level.

[Replay step 05 on PHerc0139](../notebooks/real-ct.ipynb) · [Show private figures](../notebooks/README.md#replay-a-real-crop)

<div data-ct-stage="extraction"></div>

### Method

The field gives one number at each node. The desired sheet usually passes between nodes.
For the ordinary CPU method, the extractor divides each supported cell into six tetrahedra.
It finds the edges that cross the requested level.
Linear interpolation locates each crossing. The extractor connects the crossings into triangles and shares vertices on common edges.

A constant level can describe a local patch.
Around a roll, the same sheet can return to the same angle at a different radius.
The [turn method](../science/surfaces.md#follow-a-turn-around-the-axis) adjusts the target for the angle and winding sense.
At the cut, the next part of the sheet can belong to a different turn index.

### Worked example

Use the [row of field values](field.md#worked-example) with a zero reference.
The requested level of 0.75 lies between W values 0.5 and 1.

```text
fraction along edge = (0.75 − 0.5) / (1 − 0.5) = 0.5
X at crossing       = 26 + 0.5 × (28 − 26) = 27 µm
```

If the other rows have the same values, the crossings form a plane at X = 27 µm.
The supported part of that plane supplies the mesh for [stage 06](flattening.md#worked-example).

## Procedure

1. Locate the required region on registered CT sections.
2. Examine the sign, offset and `sheet_step` of W.
3. Select the [extraction method](../science/surfaces.md) below.
4. For a native recipe, set `surface.level`. Use `surface.levels` for a [batch](../guides/surfaces/native-sheets.md).
5. Examine the mesh on the source CT before you process more levels.

### Select a level and an extractor

Use `sprezzatura mesh --config recipe.json --output candidate` for a new native workflow.
For the [plane exercise](README.md#run-one-stage-at-a-time), use `sprezzatura resume --output staged --until mesh` after the field stage.
Compare the vertex and face counts in `mesh/receipt.json` with the visible support.

| Native setting | Selection rule |
| --- | --- |
| `surface.level` | For a raw level, choose a measured crossing on the required sheet. For `surface.turn`, supply an integer turn index. |
| `surface.extractor` | Use `tetra` by default. Select `surface-nets` for a dual mesh. Keep `unmasked_guide` off to retain mask checks. |
| `surface.slab_cells` | With tetrahedra, select 1 to Z − 1 cell layers. Allow memory for one extra plane. |
| `surface.jump_guard_turns` | Supply a positive span in turns to exclude cells with larger field jumps. Omit the key to disable this test. |
| `surface.min_target_cosine` | Use a value from −1 to 1 to test gradient agreement. For an imported field, supply the corresponding `surface.target`. |

For tetrahedra, an endpoint at the level belongs to the low side.
The other endpoint must exceed the level.
For Surface Nets, an endpoint at the level belongs to the high side.
The other endpoint must be below the level.

The guards change the mask. The `excised_nodes` count records that change.
With `unmasked_guide: true`, Surface Nets can retain those nodes.
For strict support, keep the mask active.

In the [native mesh stage](../../engine/src/workflow/pipeline.cpp), an active `sheet_lock` selects Surface Nets.
That path loads the full field even with `slab_cells`.
Supply a registered CT for the lock adjustment. Keep a separate result without adjustment for comparison.

## Variants

| Selection | Procedure | Check |
| --- | --- | --- |
| One raw W level | [CPU isosurface](../guides/surfaces/native-mesh.md) | Review disconnected pieces, holes and support. |
| Large Z extent | [Slab extraction](../guides/surfaces/native-slabs.md) | Budget memory for an XY plane and the assembled mesh. |
| One spiral turn | [Calibrate](../guides/surfaces/native-calibration.md) and [extract](../guides/surfaces/native-turn.md) an integer turn | Examine the axis and the cut. The next turn depends on handedness. |
| Consecutive open turns | [Stitch projected turns](../guides/surfaces/native-stitch.md) | Examine overlap and spacing across each seam after projection. |
| CT-guided adjustment | [Sheet-locked extraction](../guides/surfaces/native-sheet-extract.md) | Examine movement, local support and crossings. This command can include flattening and rendering. |
| Whole-scroll multi-level batch | [Whole-scroll CUDA solver](../guides/field/native-whole-scroll-cuda.md) | Runs `scroll whole-extract` from `PHASE_A_RECEIPT.json` with optional audits. |

## Check and recover

For calibrated turns, compare `SPIRAL-CALIBRATION.json` with independent measurements.
For ordinary tetrahedral extraction, a cell needs eight supported corners.
An empty mesh can indicate a level outside the supported range.
Examine the units and mask before you change the level.
For a gap bridged by Surface Nets, identify the unobserved region explicitly.
Do not infer physical continuity from connected triangles.

Keep the field unchanged. Use a separate output for a different level or policy.
See the [mesh tests](../../engine/tests/mesh.cpp), [turn tests](../../engine/tests/turn.cpp)
and [sheet extraction checks](../../engine/tests/sheet_extract.cpp).

**Next** · [Flatten or project the mesh](flattening.md).
