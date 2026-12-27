# Sprezzatura Notebook Collection

The [local workflow check](../tests/integration/colab_workflow.sh) runs the Bash cells of all 6 workflows on CPU.
It checks synthetic CT and imported predictions, early convergence, pause and refusal of altered inputs.
It does not run Colab, Drive or a trained model.

This directory holds interactive Jupyter and Google Colab notebooks for scroll surface reconstruction.
Each notebook uses controlled English documentation adapted from ASD-STE100 Issue 9 and the [project glossary](../docs/glossary.md).

- **Colab GPU notebooks (`00_end_to_end/` to `03_surfaces/`):** These 6 notebooks use `%%bash` cells in a Colab or Jupyter kernel.
  They store inputs and outputs on Google Drive and cache compiled C++20 and CUDA binaries.
- **Local SDK notebooks (`python/sprezzatura/examples/`):** These 2 notebooks run the Python software development kit (`SDK`) in local memory.
  They use small synthetic arrays without a `GPU` or a computed tomography (`CT`) volume.

> **NOTE:** Numerical convergence, seam overlap statistics, `verify-tifxyz`, and `audit-surface` reports provide numerical evidence only.
> Physical sheet identity always stays unassessed (`physical_review: "unassessed"`) until you inspect the original CT scan.
> See the [qualification guide](../docs/migration/qualification.md) for campaign requirements.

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
| [Prepared CPU solver notebook](../python/sprezzatura/examples/prepared_cpu.ipynb) | Solve a 3-voxel problem in memory with `solve_rows` | [Sprezzatura SDK](../docs/ref/sdk.md) |
| [Prepared mesh notebook](../python/sprezzatura/examples/prepared_mesh.ipynb) | Run a synthetic CPU reconstruction to a mesh | [Standalone scientific workflow](../docs/tutorials/native-workflow.md) |

See the [documentation map](../docs/README.md) for all specifications, API references, and command guides.
