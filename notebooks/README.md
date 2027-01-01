# Sprezzatura Notebook Collection

The [local workflow check](../tests/integration/colab_workflow.sh) runs the Bash cells of all 6 workflows on CPU.
It checks synthetic CT and imported predictions, early convergence, pause and refusal of altered inputs.
It does not run Colab, Drive or a trained model.

This directory holds **Colab and GPU execution workflows** (`%%bash` cells with Google Drive storage).
For the **portal calculation and local PHerc0139 exercises**, use [docs/notebooks/README.md](https://limegs.github.io/sprezzatura/notebooks/).
Each notebook uses controlled English documentation adapted from ASD-STE100 Issue 9 and the [project glossary](https://limegs.github.io/sprezzatura/glossary/).

- **Colab GPU notebooks (`00_end_to_end/` to `03_surfaces/`):** These 6 notebooks use `%%bash` cells in a Colab or Jupyter kernel.
  They store inputs and outputs on Google Drive and cache compiled C++20 and CUDA binaries.
- **Local SDK notebooks (`python/sprezzatura/examples/`):** These 2 notebooks run the Python software development kit (`SDK`) in local memory.
  They use small synthetic arrays without a `GPU` or a computed tomography (`CT`) volume.

> **NOTE:** Numerical convergence, seam overlap statistics, `verify-tifxyz`, and `audit-surface` reports provide numerical evidence only.
> Physical sheet identity always stays unassessed (`physical_review: "unassessed"`) until you inspect the original CT scan.
> See the [qualification guide](https://limegs.github.io/sprezzatura/migration/qualification/) for campaign requirements.

## Workflow Dataflow

Each stage reads outputs from the previous stage under one shared folder on Google Drive.

```text
CT Volume (Zarr v2 or NPY) + Pinned Weights (.pt)
  │
  ├──▶ 01_inference       (01: fibres + tracing -> handoff.json, 02: WSM v3 -> handoff.json)
  │         │
  │         ▼
  ├──▶ 02_field           (05: build field from Drive -> field/solved/, optional 04: spiral calibration)
  │         │
  │         ▼
  └──▶ 03_surfaces        (01: extract-sheet, verify-tifxyz, audit-surface, PNG previews, optional DZI)
```

For a single all-in-one whole-scroll run, start in `00_end_to_end/01_full_scroll_pipeline.ipynb`.

## Joint turns

Use [03.1](03_surfaces/01_extract_and_audit_from_drive.ipynb) with an existing field or [00.1](00_end_to_end/01_full_scroll_pipeline.ipynb) for a new solve.
Use the same source revision for the notebooks and the engine.
In Colab, unpack a trusted source archive under `/content/sprezzatura` before Step 1 if you have local changes.
For a test without scan data, set `MULTI_TURN=true` and `SYNTHETIC_SMOKE=true`.
The test uses three turns and a 5 µm pixel pitch.

1. Run [01.1](01_inference/01_fibres_ridge_and_qual.ipynb) with `TRACER=ridge` on the same CT, frame and voxel spacing.
2. Set `HV_HANDOFF=fibres/handoff.json`. Joint extraction reads H and V polylines from `fibres.bin`.
3. Select the matching field. In compact mode, keep `USE_FIBRES=false` for the field solver.
4. Set `MULTI_TURN=true` and `SYNTHETIC_SMOKE=false`. Enter inclusive integer bounds in `TURN_START` and `TURN_END`.
5. Set `SPIRAL_DIR` to the relative directory with `recipe.json` and `SPIRAL-CALIBRATION.json`. Leave `TURN_H` and `TURN_PHASE` empty.
6. Alternatively, leave `SPIRAL_DIR` empty and enter the measured `TURN_H` sign. An empty `TURN_PHASE` requests CT estimation.
7. Include zero in `OFFSETS_UM`. Start with a short supported field interval, for example `JOINT_Z_RANGE=0,48` and `Z_BAND_PLANES=0`.
8. Check the axis, sign, phase and sheet spacing against the scan before extending the interval.

The bounds select consecutive turns of one continuous spiral. Independent isovalues in `TARGET_LEVELS` do not select turns.
Each Z band has one joint solve for the entire interval.

Use a single band when memory permits. For longer scans start with 72 planes and 16 planes of overlap.
Increase the overlap if the fit lacks common points.
The [extraction guide](https://limegs.github.io/sprezzatura/guides/surfaces/native-sheet-extract/) describes the fibre sample and the UV checks.

### Calibrate and flatten

- `JOINT_CONTINUOUS=true` extracts the continuous field. It smooths the guide with `GUIDE_SIGMA=1.0` cell and discards components below 1% of the largest face count. The audit reads the original field and observation mask. With locking enabled, each stage limits normal motion to 0.005 turns in continuous mode and 0.02 in strict mode.
- `LOCAL_CALIBRATION=true` uses pairs of observed CT peaks near the nominal period. Each correction is bounded by 0.015 turns. Check `accepted_probes` and `probes` for each band. Zero accepted pairs requires review.
- `ADAPTIVE_HV=true` reduces the weight of sparse or conflicting fibre directions. `HV_WEIGHT=0.25` sets the upper bound.
- `BORDER_WEIGHT=64` reinforces the metric and axial direction near the positive X reference during flattening. Both sides share the same mesh. Weighted flattening runs on CPU for up to 1200 iterations.

To reproduce the original mask restriction, set `JOINT_CONTINUOUS=false`, `LOCAL_CALIBRATION=false`, `ADAPTIVE_HV=false` and `BORDER_WEIGHT=0`.
Keep `HV_WEIGHT=0.25`. Re-run the parameters and extraction cells before auditing.

### Extend paired tracking with CT surfaces

Set `MULTI_TURN=true` and `HYBRID=true` in 00.1 or 03.1. Run the parameters cell and the joint audit.
The default is false. Hybrid mode runs both experiments and enables guarded paired recovery at 2%.
Set `TRACK_RECOVER_LIMIT` to `0.02` or `0.06` for new faces. Earlier points keep their original positions and CT values.

Inspect `hybrid/source.npy`. Zero marks gaps, one marks paired samples and two marks additions.
Use `hybrid/track_flat_ct.npy` with `hybrid/track_flat_distortion.png`. The audit requires physical review.

### Extract material directly from CT

Set `MULTI_TURN=true` and `CT_FIRST=true` in 00.1 or 03.1. Run the parameters cell and the joint audit.
The default is false. You can reuse the same atlas. Use `TRACK_CT_FLOOR` for the CT minimum.

This experiment runs independently of `TRACK_3D`. Enable both for a comparison.

The material graph uses only the registered CT and H/V stream.
The audit then matches the extracted surfaces to the existing atlas and checks the winding there.
A dark guide cannot receive a projected sample. Inspect the native mesh separately at gaps.
This experiment always requires review.

In the quality directory, open `material/report.json` and `material/track_flat_ct.npy`.
Use `material/material_local.npy == 1` for the subset with local anchors and two paths.
The [CT extraction guide](https://limegs.github.io/sprezzatura/guides/surfaces/native-sheet-extract/#ct-surface-experiment) describes graph limits, files and checks.

### Track the material in a CT crop

Set `MULTI_TURN=true` and `TRACK_3D=true` in either joint notebook. Run the parameters cell and the joint audit.
You can reuse the extracted atlas after changing only `TRACK_3D`, `TRACK_GUARD`, `TRACK_RECOVER`, `TRACK_RECOVER_LIMIT`, `TRACK_PAIR`, `TRACK_CT_FLOOR` or `CUT_MODE`.

The default is `TRACK_3D=false`. Tracking produces a separate XYZ grid and raster on the same pixel lattice.
It leaves the verified TIFXYZ, original audit and cut unchanged. It uses the registered CT and H/V stream without M7.

The default `TRACK_CT_FLOOR=0` uses local calibration. Nonpositive material thresholds stop the tracker.
Set a positive minimum in native CT units to exclude low signal in masked scans.
Use the same minimum for both variants.

Use one isotropic CT voxel per pixel. This CPU pass holds the crop in memory.
Limit each input volume to 128 million voxels and the atlas to four million pixels and 16384 rows.
Supply at most 200000 polylines with both families and at least 100 usable CT samples.
Use the same crop and frame for the volume and the fibres.

Inspect `tracking.json` and the arrays in the new quality directory.
An incomplete track adds an issue to `audit-summary.json` and requires review.
The [tracking checks](https://limegs.github.io/sprezzatura/guides/surfaces/native-sheet-extract/#bidirectional-ct-tracking) describe the thresholds and failure cases.

| File | Meaning |
| --- | --- |
| `track_xyz_um.npy`, `track_ct.npy` | Tracked XYZ in physical micrometres and CT at those points. Rejected pixels are NaN. |
| `track_offset.npy` | Signed offset in voxels along the XY projection of the atlas normal. |
| `track_left.npy`, `track_right.npy` | Best offsets from increasing and decreasing column sweeps. These are hypotheses. |
| `track_anchors.npy` | V bit 1, H bit 2. A shared anchor resets both sweeps. |
| `track_code.npy` | 0 outside the search or unsuitable normal, 1 retained, 2 missing path, 3 disagreement, 4 low CT, 5 turn conflict, 6 geometric or CT discontinuity, 7 insufficient connected support, 8 lost path after filtering, 9 withheld by the guard. |

`TRACK_GUARD=true` is the default when tracking is on. Set it to `false` to repeat the previous search.
The guard compares three offset candidates from each direction. The offset maps show the selected pair when a match exists.
Only code 1 gives a retained sample.

New joint notebooks set `TRACK_RECOVER=true`. This option requires both tracking and the guard to have an effect.
Set it to `false` for a comparison with the previous guarded search. Older parameter files omit it and skip recovery.

Recovery retries the CT sample at the guide. It preserves all previously accepted samples before UV refinement.
Set `TRACK_RECOVER_LIMIT=0.02` (default) or `0.06` to bound distortion on new faces. Existing faces keep their previous limit.
Both fibre families must support each connected patch. The original sweep flags remain available after recovery.

Set `TRACK_PAIR=true` to test two adjacent CT bands together. The default is false.
This pass requires guarded recovery. It keeps previously accepted XYZ samples fixed before UV refinement.
Compare the two settings on the same atlas and with the same recovery limit.
Use the [paired checks](https://limegs.github.io/sprezzatura/guides/surfaces/native-sheet-extract/#ordered-ct-bands) to interpret the maps.

| Additional file | Meaning |
| --- | --- |
| `track_risk.npy`, `track_risk.png` | Ordinal risk from 0 to 1. Transparent pixels are outside the atlas. |
| `track_flags.npy` | Bits 1 missing path, 2 leading estimates differ by more than two voxels, 4 guide between bands, 8 competing or separated paths, 16 weak guide, 32 missing WSM support, 64 alternative selected, 128 rejected. |
| `track_recovered.npy` | With recovery enabled, the previous rejection code for each recovered pixel. Zero elsewhere. |
| `track_pair_group.npy` | Selected connected pair per pixel. Zero means no supported pair around the guide. |
| `track_pair_centers.npy` | Two ordered offsets in voxels along the projected normal. Missing pairs use NaN. |
| `track_pair_role.npy` | Assigned band 1 or 2. Zero means unresolved. Assignment alone does not admit a pixel. |
| `track_pair_added.npy` | Rejection code before paired recovery. Zero outside the additions from this pass. |
| `track_source_uv.npy` | Source column and row per output pixel after local inverse flattening. |
| `track_flat_ct.npy`, `track_flat_xyz_um.npy` | CT and physical XYZ on the refined raster. The retained mask stays fixed. |
| `track_flat_distortion.npy`, `track_flat_distortion.png` | Worst incident triangle distortion per pixel. Pixels without triangles have no value. |
| `evidence_state.npy` | Hybrid evidence state per pixel: 0 observed, 1 inferred, 2 forbidden. |
| `exploratory_code.npy`, `exploratory_xyz_um.npy`, `exploratory_ct.npy` | Separate exploratory hybrid raster with relaxed continuity checks. Keep separate from validated `track_flat_*` files. |

Compare distortion on the same retained triangles. Report the missing area and inspect both sides of each gap.

Inspect `post_track_cut` in `tracking.json` and `hybrid/report.json`. A valid cut requires one triangulated component spanning all turn joins. Otherwise it reports `NO_VALID_CUT`.
The original audit metrics apply to the input atlas. A tracked component alone cannot establish the identity of a sheet.

### Choose the cut

Use `CUT_MODE=auto` for a shared cut or `CUT_MODE=positive_x` for the original partition.
To compare them on the same atlas, change only this setting, run the parameters cell again and repeat the audit.
The audit creates a new quality directory. The field, calibrated phase, XYZ samples and CT layers stay fixed.

The search tests signed angles from −180° to +180° in one-degree increments.
Positive angles go from +X toward +Y about the calibrated axis at each sample height.
The two half-turn offsets move different internal boundaries.
Only internal cuts move. The first and last pieces absorb the change in length.

The score uses horizontal crossings of each pair.

| Contribution | Measurement |
| --- | --- |
| 35% | Mean of the smaller observed weight at the two endpoints |
| 25% | Fraction of crossings with both endpoints fully observed |
| 15% | P95 of the angle between the adjacent 3D tangents on either side, scale 10° |
| 15% | P95 of the larger incident distortion at the endpoints, scale 2% |
| 10% | P95 of the 3D spacing error, scale 0.02 pixels |

For each of the last three terms the contribution is the weight divided by one plus the measurement over its scale.
The angle measures local bending at the raster pitch. It includes physical curvature.
The search balances the worst pair and the mean of all pairs equally.

Each pair needs at least two rows, consistent direction and no internal gaps or duplicate crossings.
At least 90% of its crossings must have valid tangent samples.
It must meet both spacing limits. Crossings on horizontal and vertical edges must respect the residual and winding limits.
Each pair must retain at least 90% of its +X rows, both support measures and its score.
Pairs with complete +X row coverage must keep complete coverage.

When +X qualifies, a move needs a score gain of at least 0.01. Ties favor the smaller absolute shift.
If no angle qualifies, the notebook keeps +X and requests review.
Local eligibility does not replace the full audit. In particular, the common-row test can still fail.
See `cut_scores.json` for all angles and `cut.positive_x_joins` for the original boundaries.

### Read the quality report

Open the printed `joint.*/quality.*/audit-summary.json`. Inspect every entry in `issues`.
The [native audit](https://limegs.github.io/sprezzatura/guides/surfaces/native-surface-audit/) checks support, orientation, CT samples and field projection first.
In continuous mode, numerical failures retain diagnostic maps. A hard failure such as a folded cell, contact or CT mismatch stops the cell and writes the error to the tile log.
The subsequent checks retain the maps and stop with `REVIEW_REQUIRED` if a limit fails.

| Check | Limit for a numerical pass |
| --- | --- |
| Mesh in each band | One connected chart, both H and V observations, convergence, no inverted faces or UV overlaps |
| Stretch in each band and raster tile | Median below 1%, 95th percentile below 2%, maximum below 10% |
| Fibre frame angle | 95th percentile below 5 degrees |
| Adjacent Z bands | At least 8 inliers, no skipped gaps, 95th percentile below 1 pixel |
| Consecutive turns | One crossing per common row, at least two rows, consistent direction |
| Crossing spacing error | 95th percentile below 0.02 pixels, maximum below 0.10 pixels |

Each tile contains numeric NPY maps and fixed-scale PNG previews.
Yellow and red mark 2% and 10% on `distortion.png`, and 0.025 and 0.05 sheets on `field_error.png`.
On `cut_error_px.png` and the +X control `seam_error_px.png` they mark 0.02 and 0.10 pixels. Transparent pixels have no value for that map.

On `support.png`, teal means full field support, yellow means half and red means none.
The float32 `support.npy` stores the observed interpolation weight at each covered vertex.
It does not describe the smoothing kernel or prove the presence of papyrus.

For each pair, compare `joined_rows` to the intersection of the two vertical extents, `common_rows`.
A curved cut can occupy fewer rows than the intersection. The conservative quality limit still applies.
Inspect `gaps_inside_span` between the first and last crossings and `both_observed` for crossings with two fully supported vertices.
Check the corresponding CT samples near each crossing. A numerical pass cannot establish physical sheet identity.

### Place the pieces

Keep `atlas/` as the common raster for all CT offsets. The audit also saves the zero-offset layer in pieces.
Read `layout.json` in the quality directory. Each `pieces[].file` identifies one `turn_K.npy` crop of a tile.

For each piece, copy its finite samples into `[row_start,row_end)` and `[col_start,col_end)` from `row_range` and `col_range`.
Use `grid_shape` for the full image. Leave NaN padding transparent.

The bounding boxes can overlap because the cuts follow the spiral.
Keep the integer positions and the original pitch. Do not scale, rotate or blend the pieces.
The audit reads the saved pieces back and checks each position and CT value once.

For other offsets, use `piece_index.npy` and the same tile ownership rule.
The native `turn_index.npy` always retains the original +X labels.
Use angle `t` in [0,1), cut angle `a` in revolutions and direction `h`.
Clamp the piece label `turn_index + h * floor(t - a)` to the original interval.
Skip the first row or column of a tile if its corresponding global start is positive.

## Coordinate, Unit, and Integrity Rules

| Concept | Standard in Sprezzatura | Requirement |
| --- | --- | --- |
| Array index | `Z, Y, X` order (`shape_zyx`) | X is the fastest axis in C order. |
| Physical position | `X, Y, Z` in micrometres (`µm`) | Use micrometres for origins, spacings, and offsets. |
| File integrity | Secure Hash Algorithm 256-bit (`SHA-256`) | Keep inputs, recipes, and executables unchanged during a run. |
| Pause signal | Empty `STOP` file in the workspace | Create `STOP` to pause safely before the next checkpoint. |
| Physical claim | Separate from residual tolerances | Confirm physical sheet identity directly on the CT volume. |

## Shared Google Drive Layout

All 6 Colab notebooks share one root directory (`DRIVE_ROOT = "/content/drive/MyDrive/sprezzatura-runs"`).

```text
/content/drive/MyDrive/sprezzatura-runs/
├── _cache/
│   └── bin/<git_sha12>-<arch>-<cuda>/    # Reused C++20/CUDA binaries and shared libraries
└── <SCROLL_ID>/<SCAN_ID>/                 # For example: PHerc1447/20250521151220
    ├── ct/                                # Zarr v2 CT array (scan.zarr/0)
    ├── models/                            # fibre-unet.pt, winding_surface_model_v3.pt
    ├── fibres/                            # fibres.bin, pairs.bin, handoff.json
    ├── winding_plan/                      # winding-surface/PLAN.json, winding_tiles.json, compact_obs/, handoff.json
    ├── field/                             # solved/{field.npy,observed.npy,field_handoff.json}, calibration.json
    └── exports/                           # sheets-*/{sheets/,audit-summary.json,*.png,pyramid_*/}
```

## Local checks

Use a Linux Release build with `WF_WORKFLOW=ON`. Install Bash, jq, zip and the development files for SQLite, libpng and libtiff.
The [fixture utility](fixtures.cpp) links the C++ SDK archives from that build.
The [structure check](../tests/unit/notebooks_test.sh) also parses the two Python SDK examples with Python 3.12.

```sh
export SPREZZATURA_BIN="$PWD/build/release/sprezzatura"
bash tests/unit/notebooks_test.sh
bash tests/integration/colab_workflow.sh "$SPREZZATURA_BIN"
```

## How to Run a Notebook in Google Colab

1. Click an **Open in Colab** badge from the table below.
2. Open **Runtime**, select **Change runtime type**, and pick a GPU (`L4`, `A100`, or `T4`).
3. Mount Google Drive from the Files pane (or set `DRIVE_ROOT=/content/sprezzatura-runs`).
4. Stage a trusted checkout at `/content/sprezzatura` or authorize Git access with a Colab secret.
5. Edit the `NAME=value` lines in Step 1. Do not add quotation marks.
6. To test without external inputs, set `SYNTHETIC_SMOKE=true`.
7. Run all cells in order.

## Notebook Index

| Notebook | Purpose | Commands | Open in Colab |
| --- | --- | --- | --- |
| [Whole-scroll pipeline](00_end_to_end/01_full_scroll_pipeline.ipynb) | All-in-one whole-scroll solve, extract, and audit (`PHerc1447` defaults) | `winding`, `fibres`, `extract-sheet`, `verify-tifxyz`, `audit-surface` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/00_end_to_end/01_full_scroll_pipeline.ipynb) |
| [Fibres (ridge and Qual)](01_inference/01_fibres_ridge_and_qual.ipynb) | Trace fibres on GPU and save `fibres/handoff.json` to Drive | `fibres`, `export-afv`, `split-afv` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/01_inference/01_fibres_ridge_and_qual.ipynb) |
| [Whole-scroll winding (WSM v3)](01_inference/02_winding_surface_scroll.ipynb) | Infer WSM v3 tiles on GPU and save `winding_plan/handoff.json` to Drive | `winding`, compact `SPZOBS1` pack | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/01_inference/02_winding_surface_scroll.ipynb) |
| [Spiral calibration and correction](02_field/04_spiral_calibration_and_field_correction.ipynb) | Optional umbilicus calibration, crossings, and drift correction | `calibrate-spiral`, `export-spiral-crossings`, `correct-field`, `field-topology` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/02_field/04_spiral_calibration_and_field_correction.ipynb) |
| [Build field from Drive inputs](02_field/05_build_field_from_drive.ipynb) | Combine Drive WSM tiles and fibre pairs into a solved field | `scroll prepare/solve/verify`, multi-GPU Schwarz | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/02_field/05_build_field_from_drive.ipynb) |
| [Extract and audit from Drive](03_surfaces/01_extract_and_audit_from_drive.ipynb) | Extract, flatten, render, verify, audit sheets, and build optional DZI pyramids | `extract-sheet`, `verify-tifxyz`, `audit-surface`, `build-pyramid` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/03_surfaces/01_extract_and_audit_from_drive.ipynb) |

### Minimal Local SDK Examples

| Notebook | Purpose | Reference guide |
| --- | --- | --- |
| [Prepared CPU solver notebook](../python/sprezzatura/examples/prepared_cpu.ipynb) | Solve a 3-voxel problem in memory with `solve_rows` | [Sprezzatura SDK](https://limegs.github.io/sprezzatura/ref/sdk/) |
| [Prepared mesh notebook](../python/sprezzatura/examples/prepared_mesh.ipynb) | Run a synthetic CPU reconstruction to a mesh | [Standalone scientific workflow](https://limegs.github.io/sprezzatura/tutorials/native-workflow/) |

See the [documentation map](https://limegs.github.io/sprezzatura/) for all specifications, API references, and command guides.
