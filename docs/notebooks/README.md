# Pipeline notebooks

Start with [one patch in nine steps](patch.ipynb).
This directory holds the **portal calculation and local PHerc0139 exercises**.
For the **six Colab and GPU whole-scroll workflows**, see [notebooks/README.md](../../notebooks/README.md).
Each step compares the expected result with a failure in the [pipeline diagrams](../pipeline/README.md#follow-one-patch).
Select a notebook to read the cells and download the file. The site does not run the cells.

## Try the calculations

1. Open the patch notebook in Jupyter with a Python 3.12 kernel.
2. Select **Run All**. Expect nine lines with no assertion errors.
3. Find step 07. Compare the intensities `40, 70, 100` with the reverse order.
4. In step 08, change the example limit from `0.001` to `0.2`. Run that cell again.
5. Expect an `AssertionError`. The new limit admits the shifted point.
6. Restore `0.001` and run the cell again.

The exercise needs only standard Python. The [native plane exercise](../pipeline/README.md#reproduce-the-plane) tests the reconstruction with prepared observations.
For a [first sheet](../operator/first-sheet.md), use the native CPU demo.

## Replay a real crop

Use [the private CT notebook](real-ct.ipynb) to follow PHerc0139 through all nine stages.
The [fixture guide](../tutorials/native-real-crop.md) gives the source, credit, data terms and regression limits.
Read it before use. Keep the notebook with outputs and all images outside Git.
The standard site build never needs a scan or a checkpoint.

1. Use a Linux Release build with `WF_WORKFLOW=ON`, `WF_CT=ON` and `WF_NN=ON`.
2. Install the [crop test tools](../tutorials/native-real-crop.md#run-on-linux).
3. Save the [pinned WSM v3 checkpoint](../guides/field/native-networks.md#winding-surface-v3) in private storage.
4. Use a separate Python 3.12 environment for the notebook. Install the packages below.
5. Set `SPZ_ROOT`, `BUILD` and `WF_WSM_MODEL`. Use absolute paths for the model and optional local archive.
6. Use an existing Jupyter frontend with that kernel. For a new frontend, install JupyterLab in the same environment.
7. Open a private copy of the notebook. Run all cells in order.

```sh
python -m pip install numpy==2.3.5 matplotlib==3.10.8 pillow==13.0.0 nbformat==5.10.4 nbclient==0.10.2 ipykernel==6.30.1
export SPZ_ROOT="$PWD"
export BUILD=build/release
export WF_WSM_MODEL=/private/models/winding_surface_model_v3.pt
```

The script downloads the pinned CT archive. For an offline run, set `WF_CT_FIXTURE` to the local archive path.

The fixture has 17 planes. The model uses one window. The classical solve uses the CT directly.
Expect nine figures and the refusal at the wrong level. The numerical audit leaves sheet identity unassessed.

### Build a private copy

For a terminal run, use the command below from the checkout. Supply a new output directory.
To include the figures in the guide, first [build the site](../api.md#build-the-documentation-site) in its own environment.
Then return to the notebook environment. Omit `CT_SITE` for the notebook alone.

```sh
make docs-real-ct PYTHON=python OUT="$HOME/pherc0139-test" CT_SITE=build/site
python -m http.server 8736 --bind 127.0.0.1 --directory "$HOME/pherc0139-test/site"
```

Only start the server if you built the private site. Open `http://127.0.0.1:8736/pipeline/` on the same machine.
Keep this server local. Do not publish the private site.

Open a stage page. Select **Real CT** to examine the crop.
Use the arrow keys on a map to move the sample point.

In step 06, drag the mesh to rotate it. Move the slider to examine the flat chart.
The interpolation shows the change of shape. It does not reproduce solver iterations.

The output directory also contains `real-ct.ipynb` with results and a new workspace with receipts.
Use a new path after a failure. Keep the earlier files for diagnosis.

## Use the local SDK

Install the [Python SDK and matching libraries](../ref/sdk.md) in the kernel environment.
Set the library paths before you start Jupyter. The mesh example also needs NumPy.

| Notebook | Input | Expected result |
| --- | --- | --- |
| [CPU field](../../python/sprezzatura/examples/prepared_cpu.ipynb) | `WF_SOLVER_LIBRARY` and three synthetic voxels | Field values of 1, 1.5 and 2 |
| [CPU mesh](../../python/sprezzatura/examples/prepared_mesh.ipynb) | `SPREZZATURA_LIBRARY` and a synthetic gradient | A checkpoint, a verified field and a mesh with triangles |

## Run the Colab workflows

Use a private runtime. The Bash cells can install packages, build the engine and write to storage.
Examine the source before you run the cells. Keep tokens, scans and weights private.

1. Open the notebook in Colab. For a private revision, use the download and upload the file to Colab.
2. Put a trusted checkout of the same revision at `/content/sprezzatura` before the first cell.
3. In the parameters cell, set `SYNTHETIC_SMOKE=true` and `DRIVE_ROOT=/content/sprezzatura-runs`.
4. Run the cells in order. Examine the printed paths and results before you continue.
5. For a real job, use the [storage and hardware instructions](../../notebooks/README.md) and a separate workspace.

For a single workflow, select [Whole scroll](../../notebooks/00_end_to_end/01_full_scroll_pipeline.ipynb). Examine the mask, the middle layer and the audit report.
For separate jobs, use the table below. The synthetic cases use fixtures. They cannot establish model accuracy.

| Notebook | Real input | What to examine |
| --- | --- | --- |
| [Fibre traces](../../notebooks/01_inference/01_fibres_ridge_and_qual.ipynb) | CT and fibre model | Traces, pairs and the fibre handoff |
| [Winding predictions](../../notebooks/01_inference/02_winding_surface_scroll.ipynb) | CT and winding model | Tile signs, normal vectors and the winding handoff |
| [Field from Drive](../../notebooks/02_field/05_build_field_from_drive.ipynb) | Winding tiles and fibre pairs | Field, support mask and field handoff |
| [Spiral calibration](../../notebooks/02_field/04_spiral_calibration_and_field_correction.ipynb) | Field and calibration inputs | Optional correction and the difference map |
| [Extract and audit](../../notebooks/03_surfaces/01_extract_and_audit_from_drive.ipynb) | Field, support and CT | Layers, masks and surface audit |

Match the scan, frame and input identities before you transfer a result. Different notebooks can use different scan defaults.
If a check fails, keep the failed run. Find the first failed cell and check its inputs.
For `REVIEW_REQUIRED`, inspect the maps and [trace the material on CT](../pipeline/review.md).

## Test from a checkout

Run these commands from the repository root with Python 3.12.
The first command tests the nine calculations. The second checks the eight workflow and SDK files.

```sh
make docs-portal-test PYTHON=python3.12
PYTHON=python3.12 bash tests/unit/notebooks_test.sh
```

To run the nine synthetic notebooks, use a [Linux CPU build](../../notebooks/README.md#local-checks) with `WF_WORKFLOW=ON` and `WF_CT=ON`.
Use Python 3.12 with NumPy (`>=1.26,<3`). Supply the build directory that contains the executable and shared libraries.

The command runs the calculations, both SDK examples and all six Bash workflows.
It uses synthetic inputs in temporary storage. It does not mount Drive or start Jupyter.
Expect a zero exit status. The workflow tests also check refusals, so the log includes errors from invalid inputs.

```sh
make docs-notebooks PYTHON=python3.12 BUILD=build/release
```
