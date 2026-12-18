# Sprezzatura Notebook Collection

The [local workflow check](../tests/integration/colab_workflow.py) runs the scientific cells from the full pipeline and sweep notebooks.
It checks synthetic CT and imported predictions, early convergence, pause and refusal of altered inputs.
It does not run Colab, Drive or a trained model.

This directory holds interactive Jupyter and Google Colab notebooks for scroll surface reconstruction.
Each notebook uses controlled English documentation adapted from ASD-STE100 Issue 9 and the [project glossary](../docs/glossary.md).

- **Colab GPU notebooks (`00_end_to_end/` to `04_flattening_and_export/`):** These 15 notebooks run on a Google Colab graphics processing unit (`GPU`).
  They store inputs and outputs on Google Drive and cache compiled C++20 and CUDA binaries.
- **Local SDK notebooks (`prepared_cpu.ipynb`, `prepared_mesh.ipynb`):** These 2 notebooks run the Python software development kit (`SDK`) in local memory.
  They use small synthetic arrays without a `GPU` or a computed tomography (`CT`) volume.

> **NOTE:** Numerical convergence, seam overlap statistics, `verify-tifxyz`, and `audit-surface` reports provide numerical evidence only.
> Physical sheet identity always stays unassessed (`physical_review: "unassessed"`) until you inspect the original CT scan.
> See the [qualification guide](../docs/migration/qualification.md) for campaign requirements.

## Workflow Dataflow

Each stage reads outputs from the previous stage under one shared folder on Google Drive.

```text
CT Volume (Zarr v2 or NPY) + Pinned Weights (.pt)
  │
  ├──▶ 01_inference       (fibres, winding, infer-tiles, export-lasagna, solve-arrival)
  │         │
  │         ▼
  ├──▶ 02_field           (prepare, fine/coarse solvers, scroll tiles/merge/solve, calibrate, correct)
  │         │
  │         ▼
  ├──▶ 03_surfaces        (mesh, Z-slabs, spiral ranges/splice, handle cutting, charts)
  │         │
  │         ▼
  └──▶ 04_flattening_and_export  (LSCM, SLIM, spiral, TIFXYZ render, UVW, audit, DZI pyramid, atlas)
```

For full single-volume or whole-scroll runs, start in `00_end_to_end/`.

## Coordinate, Unit, and Integrity Rules

| Concept | Standard in Sprezzatura | Requirement |
| --- | --- | --- |
| Array index | `Z, Y, X` order (`shape_zyx`) | X is the fastest axis in C order. |
| Physical position | `X, Y, Z` in micrometres (`µm`) | Use micrometres for origins, spacings, and offsets. |
| File integrity | Secure Hash Algorithm 256-bit (`SHA-256`) | Keep inputs, recipes, and executables unchanged during a run. |
| Pause signal | Empty `STOP` file in the workspace | Create `STOP` to pause safely before the next checkpoint. |
| Physical claim | Separate from residual tolerances | Confirm physical sheet identity directly on the CT volume. |

## Shared Google Drive Layout

All 15 Colab notebooks share one root directory (`DRIVE_ROOT = "/content/drive/MyDrive/sprezzatura-runs"`).
Because they share paths, downstream stage notebooks read files that upstream stage notebooks write.

```text
/content/drive/MyDrive/sprezzatura-runs/
├── _cache/
│   └── bin/<git_sha12>-<arch>-<cuda>/    # Reused C++20/CUDA binaries and shared libraries
└── <SCROLL_ID>/<SCAN_ID>/                 # For example: PHerc0175A/20250521115057
    ├── ct/                                # Zarr v2 CT array (scan.zarr/0) or fetch-zarr crop
    ├── models/                            # fibre-unet.pt, winding_surface_model_v3.pt, sd2.pt
    ├── fibres/                            # fibres.bin, pairs.bin, fibres.afv, geometry.json
    ├── winding_plan/                      # winding-surface/PLAN.json, tiles/, winding_tiles.json
    ├── field/                             # prepare/, scroll_grid/, solve/, calibration/, correction/
    ├── surfaces/                          # mesh/, slabs/, turn/, range/, spliced/, charts/, handles/
    ├── flattening/                        # lscm/, slim/, cuda-slim/, spiral/, recovered/
    └── exports/                           # render/tifxyz/, sheets/, uvw/, audit/, pyramid/, atlas/
```

When you run a notebook outside Colab, it creates a local temporary workspace with the same directory tree.

## How to Run a Notebook in Google Colab

1. Click an **Open in Colab** badge from the tables below.
2. Open **Runtime**, select **Change runtime type**, and pick a GPU (`L4`, `A100`, or `T4`).
3. In Step 1, enter `DRIVE_ROOT`, `SCROLL_ID`, `SCAN_ID`, and the stage parameters.
4. To test without external files on Google Drive, set `SYNTHETIC_SMOKE` to `True`.
5. Run the notebook cells in order from Step 1 through Step 4.

> **CAUTION:** Do not change input files, recipes, or binaries inside an active workspace. A changed SHA-256 digest stops resumption.

## Runtimes and Model Checkpoints

- **Colab L4 or A100 with high random-access memory (`RAM`):** Select this runtime for whole-scroll runs, BF16 model inference, and multi-sweep solves.
- **Colab T4 or high-RAM central processing unit (`CPU`):** Select this runtime for crops, calibration, mesh extraction, flattening, and audits.
- **Model checkpoints (`models/`):** Real streams require compatible local weights and independent trusted pins in `SPREZZATURA_FIBRES_SHA256` and `SPREZZATURA_WINDING_SHA256`. The published legacy weights are retired. Replacement weights have no production qualification. Tiled inference needs an absolute path to an external provider in `SPREZZATURA_BATCH_PROVIDER`. Set `SPREZZATURA_MODEL_DEVICE` explicitly for a GPU in the fibre and tiled examples.
  The winding notebooks default to [WSM v3](../docs/guides/field/native-networks.md#winding-surface-v3). Use its SHA-256 for `SPREZZATURA_WINDING_SHA256` and leave `SPREZZATURA_NN_SURFACE_INPUT` unset. Batch inference needs an external provider.

## Notebook Index

### 00 — End-to-End Workflows

| Notebook | Purpose | Commands and SDK calls | Open in Colab |
| --- | --- | --- | --- |
| [Whole-scroll pipeline](00_end_to_end/01_full_scroll_pipeline.ipynb) | Run Zarr CT and weights to sheets and audits | `fetch-zarr`, `fibres`, `winding`, `scroll plan/run/verify`, `verify-tifxyz`, `audit-surface` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/00_end_to_end/01_full_scroll_pipeline.ipynb) |
| [Single-volume run and resume](00_end_to_end/02_single_volume_run_and_resume.ipynb) | Run one crop, pause with `STOP`, and resume | `plan`, `run`, `status`, `verify`, `resume`, `monitor`, `report` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/00_end_to_end/02_single_volume_run_and_resume.ipynb) |

### 01 — Model Inference and Arrival Time

| Notebook | Purpose | Commands and SDK calls | Open in Colab |
| --- | --- | --- | --- |
| [Fibres (ridge and Qual)](01_inference/01_fibres_ridge_and_qual.ipynb) | Trace fibres on GPU and split AFV archives | `fibres`, `export-afv`, `split-afv` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/01_inference/01_fibres_ridge_and_qual.ipynb) |
| [Whole-scroll winding](01_inference/02_winding_surface_scroll.ipynb) | Infer scroll winding tiles and align Z2 signs | `winding`, `winding_manifest` import | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/01_inference/02_winding_surface_scroll.ipynb) |
| [Tiled models, Lasagna, and arrival](01_inference/03_tiled_models_lasagna_and_arrival.ipynb) | Run tiled models, Lasagna export, splits, and arrival | `infer`, `infer-tiles`, `export-lasagna`, `split-fibres`, `split-geometry`, `solve-arrival` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/01_inference/03_tiled_models_lasagna_and_arrival.ipynb) |

### 02 — Winding Field Solvers, Scroll Scaling, and Correction

| Notebook | Purpose | Commands and SDK calls | Open in Colab |
| --- | --- | --- | --- |
| [Prepare observations and constraints](02_field/01_prepare_observations_and_constraints.ipynb) | Build resident, paged `WFROWS1`, and disk grids | `prepare`, `prepared build`, `scroll prepare` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/02_field/01_prepare_observations_and_constraints.ipynb) |
| [Coarse and fine solvers (GPU/CPU)](02_field/02_coarse_and_fine_solvers_gpu_cpu.ipynb) | Compare PCG, AMG, Schwarz, and Huber relations | `wfrows`, `solve_field`, `solve_schwarz`, `solve_with_relations` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/02_field/02_coarse_and_fine_solvers_gpu_cpu.ipynb) |
| [Scroll tiles, merge, and sweeps](02_field/03_scroll_tiles_merge_and_global_sweeps.ipynb) | Solve tiles, merge overlaps, run sweeps, and recover | `scroll plan`, `scroll tiles`, `scroll merge`, `scroll solve`, `scroll verify`, `recover-field` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/02_field/03_scroll_tiles_merge_and_global_sweeps.ipynb) |
| [Spiral calibration and field correction](02_field/04_spiral_calibration_and_field_correction.ipynb) | Calibrate axis, export crossings, and correct drift | `calibrate-spiral`, `export-spiral-crossings`, `correct-field`, `field-topology` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/02_field/04_spiral_calibration_and_field_correction.ipynb) |

### 03 — Surface Extraction and Topology Preparation

| Notebook | Purpose | Commands and SDK calls | Open in Colab |
| --- | --- | --- | --- |
| [Mesh and Z-slab extraction](03_surfaces/01_mesh_and_slab_extraction.ipynb) | Extract isosurface meshes, bounded Z-slabs, and decimate | `mesh`, `surface.slab_cells`, `decimate-obj` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/03_surfaces/01_mesh_and_slab_extraction.ipynb) |
| [Spiral turns, ranges, stitch, and splice](03_surfaces/02_spiral_turns_ranges_stitch_and_splice.ipynb) | Extract spiral ranges, join, cut, and splice patches | `extract-range`, `join-ranges`, `cut-range`, `splice-turns` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/03_surfaces/02_spiral_turns_ranges_stitch_and_splice.ipynb) |
| [Charts, topology, and handle cutting](03_surfaces/03_charts_topology_and_handle_cutting.ipynb) | Cut topological handles, split charts, and seed disks | `split-charts`, `cut-handles`, `prepare-chart` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/03_surfaces/03_charts_topology_and_handle_cutting.ipynb) |

### 04 — Flattening, CT Rendering, and Quality Audits

| Notebook | Purpose | Commands and SDK calls | Open in Colab |
| --- | --- | --- | --- |
| [Flattening (LSCM, SLIM, and spiral)](04_flattening_and_export/01_flattening_lscm_slim_and_spiral.ipynb) | Run LSCM, CPU or cuDSS SLIM, and spiral flattening | `flatten`, `recover-chart`, `recover-tiles` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/04_flattening_and_export/01_flattening_lscm_slim_and_spiral.ipynb) |
| [Render TIFXYZ, sheets, and UVW](04_flattening_and_export/02_render_tifxyz_sheets_and_uvw.ipynb) | Sample CT offsets, export TIFXYZ, query UVW, and preview | `render`, `sheets`, `verify-tifxyz`, `export-uvw`, `query-uvw`, `tifxyz-guide` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/04_flattening_and_export/02_render_tifxyz_sheets_and_uvw.ipynb) |
| [Surface audits and pyramids](04_flattening_and_export/03_surface_audit_pyramids_and_atlas.ipynb) | Check stretch and field error, build DZI | `audit-surface`, `spiral-quality`, `build-pyramid` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/04_flattening_and_export/03_surface_audit_pyramids_and_atlas.ipynb) |

### Minimal Local SDK Examples

| Notebook | Purpose | Reference guide |
| --- | --- | --- |
| [Prepared CPU solver notebook](prepared_cpu.ipynb) | Solve a 3-voxel problem in memory with `solve_rows` | [Sprezzatura SDK](../docs/ref/sdk.md) |
| [Prepared mesh notebook](prepared_mesh.ipynb) | Run a synthetic CPU reconstruction to a mesh | [Standalone scientific workflow](../docs/tutorials/native-workflow.md) |

See the [documentation map](../docs/README.md) for all specifications, API references, and command guides.
