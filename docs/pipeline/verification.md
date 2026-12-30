# 08 · Verify the reconstruction

Select the check that matches the producer and the claim.
Keep execution status, file integrity, numerical convergence and geometric agreement separate.

## Inputs and outputs

Keep the initial workspace, executable, recipes and input files.
Record the command, exit code and full result for each check in a private location.
Keep the exact product and the reports from failed attempts.

## How it works

![A shift of 1 µm gives an error of 0.125 turns. The example limit is 0.001 turns.](../assets/pipeline/verification.svg)

A shift of 1 µm gives an error of 0.125 turns. The example limit is 0.001 turns.

[Enlarge the diagram](../assets/pipeline/verification.svg) · [Test step 08](../notebooks/patch.ipynb)

**Related notebooks** · [Extract and audit](../../notebooks/03_surfaces/01_extract_and_audit_from_drive.ipynb) · [Whole scroll](../../notebooks/00_end_to_end/01_full_scroll_pipeline.ipynb)

### Real CT example

The maximum field error is approximately 0.002647 turns. One triangle center lacks full support.

The crop test permits that one center. The map shows the errors at vertices only.
The control requests level 0.55 on the same export.
The projection check rejects the request.

[Replay step 08 on PHerc0139](../notebooks/real-ct.ipynb) · [Show private figures](../notebooks/README.md#replay-a-real-crop)

<div data-ct-stage="verification"></div>

### Method

A complete set of files can describe the wrong surface.
Each test answers a different question.

- **Did the solve meet its numerical target?** For a quadratic solve, the verifier evaluates the equations on the free nodes.
  It compares the residual with the applicable [stopping criterion](../science/field.md#interpret-the-stopping-decision).
- **Did the files change?** The TIFXYZ verifier compares the files with the recorded inventory and hashes.
  It also examines the layout, masks and normals.
- **Does the delivered geometry agree with the sources?** For a raw level, the surface audit evaluates W at the delivered positions.
  It also reconstructs triangles to measure distortion. An independent sampler repeats the CT sampling at each depth.
  These tests can show a coordinate error even if the file hashes agree.

### Worked example

At [X = 27 µm](rendering.md#worked-example), the expected raw level is 0.75. The expected zero-offset intensity is 70.
Suppose an export error moves the point to X = 28 µm before the writer calculates the hashes.
The field there has value 1. With `sheet_step = 2`, the absolute error is `|1 − 0.75| / 2 = 0.125` turns.

A field error limit below 0.125 turns exposes this shift in the ideal example.
At the shifted position, an independent CT sample also gives 100.
The ordinary raw-level audit stops at the failed field test before CT replay.

Keep the shifted export for diagnosis. For the next example, return to the original point at X = 27 µm.

## Procedure

1. Identify the producer from the run records.
2. Select the matching workflow or solver check below.
3. Examine each delivered TIFXYZ directory separately.
4. Where the projection has support, compare the geometry with the source CT and field.
5. Record missing checks and any unobserved regions.

### Select the evidence and limits

For the [disk solve](field.md#set-the-sweep-budget), use the original configuration and workspace.

```sh
sprezzatura scroll verify --config grid/complete/solve.json --output solution
```

Exit 3 means that the checkpoint is valid but the solve is incomplete.
Use `--chunk` only for the separate merge check in `scroll verify`. Omit it with `--config`.
For a native workflow, follow the [plane verification commands](README.md#compare-the-output-with-the-calculation).

Set limits in the [surface audit recipe](../guides/surfaces/native-surface-audit.md) before you inspect the result.
Use the source field grid and the actual positive raster pitch in µm for a square raster.

| Key | Allowed values | Selection |
| --- | --- | --- |
| `max_error_sheets` | At least 0 and less than 0.5 turns | Use the largest permitted departure from the requested level. |
| `max_stretch` | Factor of at least 1 | Specify the maximum local extension or compression that the application permits. |
| `max_unobserved` | Nonnegative count. Default 0. Requires `mask`. | Count unsupported vertices and triangle centers together. Keep zero for full support. |

For the [crop test](../../tests/scripts/native-real-crop.sh), these values are 0.003, 1.03 and 1.
In `AUDIT.json`, `max_error_sheets` and `max_stretch` give the measured maxima.
Compare them with `error_limit_sheets` and `stretch_limit`. Keep these example limits separate from the limits for a new scan.

## Variants

| Evidence needed | Check | Interpretation |
| --- | --- | --- |
| Native workflow history and solved field | [`verify`](../tutorials/native-workflow.md#interpret-process-results) | Exit 3 indicates a pause. `status` alone skips numerical rechecking. |
| Global disk sweep | [`scroll verify --config`](../guides/field/native-sweeps.md#verify-a-sweep-workspace) | Use the prepared solve recipe and the sweep directory. This check excludes upstream preparation and downstream rendering. |
| Merged or refined tile field | [`scroll verify`](../guides/field/native-scroll.md) without a sweep configuration | Exit 4 indicates a failed global check. |
| Native TIFXYZ integrity | [`verify-tifxyz`](../ref/native-render.md) | Expect `PASS`. This does not replay inference or establish physical accuracy. |
| Surface agreement | [`audit-surface`](../guides/surfaces/native-surface-audit.md) | Examine `AUDIT.json` for support, stretch, field error and CT agreement. |
| Cylindrical turn spacing | [`spiral-quality`](../guides/surfaces/native-spiral-quality.md) | Examine `SPIRAL-QUALITY.json` for coverage and radial gap reversals. |

For [direct reconstruction](../guides/field/native-reconstruct.md), request the audit with `--audit` or `--until audit`.
Examine the recorded audit kind in `RECONSTRUCT.json`.
The [dispatcher](../../engine/src/workflow/reconstruct.cpp) selects `spiral-quality` for spiral runs with an audit.
For a non-spiral run, a single `--level` selects `audit-surface` when you request an audit.
Without a level or list, this path uses the median field value on observed nodes.

A non-spiral `--levels` batch records `verify-tifxyz` even for a list of one level.
To measure field and CT agreement for those products, run separate surface audits.

## Check and recover

Define numerical limits before the run. The planar fixture thresholds apply only to that example.
For a surface audit without a mask, `support_checked` is false.
For a diagnostic joint interval, `REVIEW_REQUIRED` leaves unresolved failures even if the command saved the maps.

Resume only a validated pause. Keep a failed workspace and diagnose the first inconsistent input or stage.
Do not edit committed files to repair the result.

See [evidence limits](../science/validation.md), [volume recovery tests](../../tests/scripts/native-volume.sh)
and [surface audit tests](../../engine/tests/surface_audit.cpp).

**Next** · [Review the physical sheet](review.md).
