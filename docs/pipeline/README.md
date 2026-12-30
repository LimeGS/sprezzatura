# Reconstruction pipeline

Follow a candidate sheet from the original computed tomography (CT) volume to a physical review.
The numbers below identify concepts in this manual. The executable reports its own stage names.

[Test all nine steps](../notebooks/patch.ipynb) with Python 3.12.
Each stage has a diagram. Select a panel name to enlarge it. Select **All** to restore the full diagram.

Read the input and the method first.
Compare the expected result with the failure in the lower row.
The drawings use synthetic data. The bands and contact illustrate assumptions. The plane exercise does not reproduce them.

[Replay a real CT crop](../notebooks/real-ct.ipynb) to compare measurements with these diagrams.
The [private preview](../notebooks/README.md#replay-a-real-crop) adds CT figures and interactive measurements.

Select **Synthetic** to change one input. Select **Real CT** to inspect the measured samples in the private guide.
Select **Failure case** to examine a limitation or a deliberate error.
Use **Failure input** in the private guide to change the source.

Select **Open notebook** to read the related cells. Use **Reset example** or **Reset view** to restore the initial settings.
The standard site contains the measurements and the code. Keep the images outside Git.

Use the [notebook guide](../notebooks/README.md) for the SDK and native workflows.

## Follow one patch

A CT scan records intensity. It cannot tell us which sheet contains a sample.
We estimate a field W that changes slowly along the material and increases across layers.
A selected field level gives a candidate surface. A flat chart retains the link from the image to the CT.

The nine examples use parallel layers in a small region. We select one plane.
The layers are 8 µm apart along X. One turn corresponds to two raw field units.
The example has full support around the point and no noise.

These values illustrate the method. Use the [numerical exercise](#reproduce-the-plane) to test the calculation.
The [first sheet demo](../operator/first-sheet.md) uses a different grid and level.

| Stage | Question | Result for the example |
| --- | --- | --- |
| [01 · Calibration](calibration.md#how-it-works) | Where does the crop start? | At XYZ `(24, 26, 50)` µm |
| [02 · Predictions](predictions.md#how-it-works) | Which way does the sheet extend? | A possible fibre runs along Y. The normal points along X. |
| [03 · Preparation](preparation.md#how-it-works) | What change in W do we want? | 0.25 raw units per µm along X |
| [04 · Field](field.md#how-it-works) | How do we reconcile local measurements? | With a zero reference at X = 24 µm, W reaches 1 at X = 28 µm. |
| [05 · Extraction](extraction.md#how-it-works) | Where does W reach 0.75? | Halfway between two samples, at X = 27 µm |
| [06 · Flattening](flattening.md#how-it-works) | Which 3D point belongs to the flat location? | UV `(3, 5)` µm maps to XYZ `(27, 29, 55)` µm. |
| [07 · Rendering](rendering.md#how-it-works) | What does the CT show at three depths? | Intensities of 40, 70 and 100 |
| [08 · Verification](verification.md#how-it-works) | Can the files agree with the CT at the wrong level? | A 1 µm shift can leave a field error of 0.125 turns. |
| [09 · Physical review](review.md#how-it-works) | Can we trace that material through a contact? | The pixel maps back to CT index `[5, 3, 8.5]`. Sheet identity still needs evidence. |

## Where to start

| Available input | Enter here | Examine first |
| --- | --- | --- |
| No data | [CPU demonstration](../tutorials/quick-start.md) | Use a new private workspace. The synthetic example needs no model. |
| CT volume | [01 · Calibration](calibration.md) | Identify the acquisition, level, units, crop and frame. |
| Trained model and CT | [02 · Predictions and fibres](predictions.md) | Examine the calibrated CT and the model identity. |
| Frozen maps or fibre archive | [03 · Preparation](preparation.md) | Register the maps. Fibres need a separate observation source. |
| Prepared observations | [04 · Field solution](field.md) | Keep the solve recipe, target, weights, support and constraints. |
| Winding field | [05 · Extraction](extraction.md) | Examine its support, units, gauge and earlier solver evidence. |
| Indexed triangle mesh | [06 · Flattening](flattening.md) | Establish the physical frame, topology and scale. |
| Supported grid with normals and CT | [07 · Rendering](rendering.md) | Examine the relative registration and normal direction. |
| Native TIFXYZ product | [08 · Verification](verification.md) | Keep the complete directory. An independent surface audit also needs W and CT. |
| Checked product and source scan | [09 · Physical review](review.md) | Identify the checks that ran and any coverage gaps. |

```text
Calibrated CT ──► classical preparation
      ├────────► optional predictions ────► preparation of maps
      └────────► optional fibre constraints

Prepared observations + optional constraints
      │
      ▼
   solve W ──► extraction ──► flattening ──► surface grid
                                                 │
                                    original CT ─┤
                                                 ▼
   physical review ◄── technical checks ◄── TIFXYZ
```

## Choose the execution path

- [Direct reconstruction](../guides/field/native-reconstruct.md) accepts flags and generates stage configurations. Examine `RECONSTRUCT.json`.
- [Native recipes](../tutorials/native-workflow.md) support selective execution and existing inputs. Read `plan` before you select a stage.
- [Volume reconstruction](../tutorials/native-volume.md) combines disk preparation, global sweeps, slab extraction and rendering. Read `VOLUME.json` and `complete/receipt.json`.
- [Sheet batches](../guides/surfaces/native-sheets.md) reuse a field across several levels. Read `SHEETS.json` and the individual products.
- [Notebooks](../notebooks/README.md) connect stages with files. Keep the source revisions together.

For native `run`, the possible stage names are `prepare`, `field`, `mesh`, `flatten` and `render`.
A recipe can omit stages. Each committed stage contains `data/`, `receipt.json` and `COMMITTED`.
Independent commands have different publication and recovery rules.
Keep the original executable, inputs, recipes and workspace paths unchanged.

Use the [operator manual](../operator/README.md) for daily tasks.
Use the [advanced manual](../advanced/README.md) for configuration choices.
See the [scientific handbook](../science/README.md) for the model behind each decision.

## Run one stage at a time

The [command catalogue](../ref/commands.md) gives the flags for each executable operation.
A name in this manual can cover several operations.
For example, physical review has no automatic acceptance command.

Use the [plane inputs](#create-the-inputs) below to try these commands.
Choose the unused path `staged` for the output. Let the first run create it.
Examine the JSON after each command. Before each continuation, examine the last stage receipt.

```sh
sprezzatura plan --config patch/recipe.json
sprezzatura run --config patch/recipe.json --output staged --until prepare
sprezzatura resume --output staged --until field
sprezzatura resume --output staged --until mesh
sprezzatura resume --output staged --until flatten
sprezzatura resume --output staged --until render
sprezzatura verify --output staged
sprezzatura verify-tifxyz --source staged/render/data/tifxyz
```

| Control | Meaning in this exercise |
| --- | --- |
| `--config` | Path to the native JSON recipe. Its input paths start at the recipe directory. |
| `--output` | Workflow directory. Use the same path for each continuation and for verification. |
| `--until` | Last stage to execute. Select a name from the `stages` array in the plan. |
| `--source` | Complete TIFXYZ directory for the independent file check. |

Expect `PLANNED`, four pauses at the specified limits, then `COMPLETE` for the render.
Expect `COMPLETE` from workflow verification and `PASS` from the file check.
The [plane audit](#compare-the-output-with-the-calculation) uses the separate output path `result`.
To audit this run, change the field, product and mask paths in a copy of `audit.json`.

The commands `prepare`, `field`, `mesh`, `flatten` and `render` each start a new native workflow.
They include the preceding steps in the plan.
Use `resume` to continue an existing native workflow.
The disk commands `scroll prepare` and `scroll solve` have separate workspaces and restart rules.

## Connect the stages to code

Use the [workflow SDK](../ref/workflow-sdk.md) for command execution in C, C++ or Python.
Python exposes the command functions below in `sprezzatura.commands`.
The C++ column identifies related operations in `wf::flow`.
Direct library operations can require caller-managed storage, validation and publication.

| Task | Python command | C++ operation |
| --- | --- | --- |
| Examine the planned stages | `plan` | [`plan`](../../engine/include/wf/pipeline.hpp) |
| Predict orientation | `winding` | [`winding_stream`](../../engine/include/wf/winding_stream.hpp) |
| Trace fibres | `fibres` | [`fibre_stream`](../../engine/include/wf/fibre_stream.hpp) |
| Prepare a disk grid | `scroll_prepare` | [`scroll_prepare`](../../engine/include/wf/prepare_grid.hpp) |
| Solve a disk grid | `scroll_solve` | [`scroll_solve`](../../engine/include/wf/sweeps.hpp) |
| Extract a level | `mesh` | [`extract_mesh`](../../engine/include/wf/mesh.hpp) |
| Map a mesh to UV | `flatten` | [`flatten`](../../engine/include/wf/mesh.hpp) |
| Write CT layers | `render` | [`export_tifxyz`](../../engine/include/wf/render.hpp) |
| Examine the integrity of the files | `verify_tifxyz` | [`verify_tifxyz`](../../engine/include/wf/render.hpp) |
| Examine surface agreement | `audit_surface` | [`audit_surface`](../../engine/include/wf/surface_audit.hpp) |

Use the [developer portal](../developers/README.md) for installation and integration.
Physical acceptance remains a human decision.

## Reproduce the plane

This optional exercise starts with the targets from [stage 03](preparation.md#worked-example).
It supplies two CT columns for the depth samples. The solver receives a constant gradient and full observation support.
The exercise tests the numerical steps from the field to the exported layers.
It cannot test the quality of a prediction or the identity of a physical sheet.

Use the [Linux CPU build](../tutorials/quick-start.md#2-build-the-c-command) with `sprezzatura` on `PATH`.
For the example files, use Python 3.12 with NumPy.
Start in an empty private directory. Keep the same directory for all commands.

### Create the inputs

Save this code as `plane.py`. The field uses the spacing of the full CT and the origin of the crop.

```python
import json
from pathlib import Path

import numpy as np

root = Path("patch")
root.mkdir()
shape = (6, 8, 5)
ct = np.zeros((12, 12, 16), dtype=np.uint8)
ct[:, :, 8] = 40
ct[:, :, 9] = 100
target = np.zeros((*shape, 3), dtype=np.float64)
target[..., 0] = 0.25
np.save(root / "ct.npy", ct)
np.save(root / "target.npy", target)
np.save(root / "weights.npy", np.ones(shape))
np.save(root / "observed.npy", np.ones(shape, dtype=np.uint8))

spacing = [2, 3, 5]
recipe = {
    "schema": "sprezzatura-native-v1",
    "frame": "synthetic/patch",
    "calibration": "One turn in 8 micrometres along positive X",
    "sheet_step": 2,
    "grid": {"shape_zyx": shape, "origin_xyz": [24, 26, 50], "spacing_xyz": spacing},
    "ct_grid": {"origin_xyz": [10, 20, 30], "spacing_xyz": spacing},
    "ct": "ct.npy",
    "observations": {
        "target": "target.npy",
        "weights": "weights.npy",
        "observed": "observed.npy",
    },
    "solver": {"mode": "resident", "rtol": 1e-12},
    "surface": {"level": 0.75, "pitch_um": 1, "offsets_um": [-1, 0, 1]},
}
(root / "recipe.json").write_text(json.dumps(recipe), encoding="utf-8")

audit = {
    "schema": "sprezzatura-surface-audit-v1",
    "tifxyz": "result/render/data/tifxyz",
    "ct": "patch/ct.npy",
    "field": "result/field/data/field.npy",
    "mask": "result/field/data/observed.npy",
    "grid": recipe["grid"],
    "level": 0.75,
    "sheet_step": 2,
    "pitch_um": 1,
    "max_error_sheets": 0.001,
    "max_stretch": 1.01,
}
Path("audit.json").write_text(json.dumps(audit), encoding="utf-8")
```

### Compare the output with the calculation

Run one command at a time. Stop at the first error.
The audit limits apply only to this plane.

```sh
python3.12 plane.py
sprezzatura run --config patch/recipe.json --output result
sprezzatura verify --output result
sprezzatura verify-tifxyz --source result/render/data/tifxyz
sprezzatura audit-surface --config audit.json --output checks
```

Expect `COMPLETE` from the run and workflow verification. Expect `PASS` from the file check.
Expect the audit to report `NUMERICAL_CHECKS_PASSED`.
Examine `checks/AUDIT.json` for the field error, support and CT comparison.

For a numerical comparison, run this code in the same directory.

```python
import numpy as np

field = np.load("result/field/data/field.npy")
np.testing.assert_allclose(field[0, 0], [0, 0.5, 1, 1.5, 2], atol=1e-8, rtol=0)
```

Open `result/render/data/tifxyz/` in a TIFF viewer.
Select a pixel with geometry mask 255 and valid samples at all three depths.
The X coordinate in `x.tif` is 8.5 output voxels. The expected layer values are 40, 70 and 100 in order.

For the exact example point, find the pixel with values `(8.5, 4.5, 12.5)` in `x.tif`, `y.tif` and `z.tif`.
In the Linux ARM64 example, this was row 5, column 3 with zero-based indices.
Use the [coordinate calculation](review.md#worked-example) to return to the CT.
If a comparison fails, keep the files. Use [diagnostics](../troubleshooting/README.md) before another attempt in a new directory.

### Test a wrong level

The [example in stage 08](verification.md#worked-example) moves the point and keeps the level constant.
This test keeps the point at X = 27 µm and changes the requested level.

After a successful audit, copy `audit.json` to `wrong-level.json`.
In the copy, change only `level` from 0.75 to 1. Leave the product and the first report intact.

```sh
sprezzatura audit-surface --config wrong-level.json --output mismatch
```

Expect a nonzero exit and `projection error exceeds sheet tolerance`.
The difference between the two levels is 0.25 raw units, or 0.125 turns.
The file inventory still agrees with the product. The [field comparison](verification.md#worked-example) detects the mismatch.
