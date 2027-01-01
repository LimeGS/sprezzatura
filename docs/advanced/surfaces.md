# Select, flatten and sample a surface

Use this guide after a field solve or a verified field import.
Examine the source grid, support mask, sign, additive offset and positive `sheet_step` before you interpret a level.

## Choose the geometry

| Question | Route | Decision before a batch |
| --- | --- | --- |
| Which region follows one raw field value? | [Constant-W mesh](../guides/surfaces/native-mesh.md) | Examine support and connectivity on a small crop. |
| How do nearby levels compare? | [`sheets`](../guides/surfaces/native-sheets.md) | Supply strictly ordered raw levels. Compare their mapped positions in the CT. |
| How does one sheet wind around the roll? | [Open spiral turn](../guides/surfaces/native-turn.md) | Examine the axis, handedness, phase, cut and signed integer turn. |
| Can adjacent turns form a continuous mesh? | [Stitch consecutive turns](../guides/surfaces/native-stitch.md) | Examine support, gap sign and registration at each join. |
| Can a field guide follow local CT peaks? | [Sheet locking](../guides/surfaces/native-sheet-extract.md) | Compare displacement and coverage with a separate unlocked baseline. |

Independent constant levels do not identify consecutive physical turns.
For a spiral, run [`calibrate-spiral`](../guides/surfaces/native-calibration.md) before extraction.
Examine the estimated core and Z range on registered sections.
Examine sample counts and estimates in `SPIRAL-CALIBRATION.json`.
Use the selected calibration in the extraction recipe. Keep estimates separate from independent measurements.

Start with two adjacent turns. Use [`spiral-quality`](../guides/surfaces/native-spiral-quality.md) to examine the per-turn geometry and common support.
A missing pair can indicate no shared coverage. Investigate radial crossings before you join the turns.
Keep the original open grids for comparison.

## Choose the projection

- **Recommended for single-turn S-folds and hairpins:** Use [`extract-sheet` with `turn-slim`](../guides/surfaces/native-sheet-extract.md) (with `--sheet-lock`, `--pixel-lock`, `--surface-cuda`, and `--surface-precision mixed`). Add `--tiff-compression-level 1` and `--no-write-npy` for faster batch exports without intermediate FP64 arrays.
- Use [LSCM](../guides/surfaces/native-mesh.md#parameterization-and-sampling) for an initial conformal chart on a suitable open mesh.
- Use [SLIM](../guides/surfaces/native-slim-cpu.md) to refine a compatible initial map. Compare `initial_energy` with `energy`. Examine `iterations`, `converged` and `metric_pass`.
- If the measured directions support the orientation, use [fibre-aligned flattening](../guides/surfaces/native-sheet-extract.md).
- Use [spiral projection](../guides/surfaces/native-spiral.md) for cylindrical coordinates around a calibrated axis.
- Use `existing` for suitable OBJ texture coordinates. Before you sample the CT, examine the units and distortion.

For a closed component, [prepare a cut chart](../guides/surfaces/native-disk.md).
For long volumes, use [Z slabs](../guides/surfaces/native-slabs.md) to limit field reads.
The final mesh and raster still need memory. Before you increase the area, make sure you have sufficient memory.

## Sample the CT

1. Select a physical pixel pitch or the dimensions allowed by your projection.
2. Include a zero offset in `offsets_um` to sample the surface.
3. Add signed depths along the normal according to your measured layer spacing.
4. Read the layer masks and geometry mask separately.
5. Compare the observed area and local stretch with the baseline.

A finer output pitch increases the number of pixels. It cannot recover detail absent from the CT.
If you use `surface.max_sheet_fraction`, examine `cleared_pixels` for pixels that the clearance test excludes.
If the maps become sparse, compare the local field gradient and your offset range.
Review all bridged regions when extraction permits unobserved cells.

## Check the scope of the audit

For [`reconstruct --audit`](../guides/field/native-reconstruct.md), examine `stages.audit.kind` in `RECONSTRUCT.json`.
A rerun can reuse a saved audit report. Use a separate output directory for a new numerical check.
The [dispatcher](../../engine/src/workflow/reconstruct.cpp) selects different checks.

| Request | Check | Follow-up |
| --- | --- | --- |
| Non-spiral `--level` or implicit median | `audit-surface` | Examine support, field error, stretch and sampled intensities. |
| Non-spiral `--levels`, even with one entry | `verify-tifxyz` | Run a separate [surface audit](../guides/surfaces/native-surface-audit.md) for each supported level. |
| Spiral turns | `spiral-quality` | Examine the open turns. Then examine any stitched output separately. |

Finish with [independent physical review](../operator/review.md).
