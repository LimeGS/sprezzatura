# Sprezzatura Notebook Collection

Interactive Jupyter and Google Colab notebooks covering the full Herculaneum scroll reconstruction pipeline as well as isolated single-stage workflows.

- **Colab GPU stage notebooks (`notebooks/00_end_to_end/` – `notebooks/04_flattening_and_export/`):** Designed for Google Colab (`L4`, `A100`, or `T4`) with persistent **Google Drive** storage, Drive-cached C++20/CUDA engine compilation, real Zarr v2 / NPY CT scans and `.pt` checkpoints, and a `SYNTHETIC_SMOKE` boolean toggle for fast self-contained testing before committing to a multi-hour scan.
- **Minimal local SDK notebooks (`notebooks/prepared_cpu.ipynb`, `notebooks/prepared_mesh.ipynb`):** Standalone examples for the lightweight Python SDK (`sprezzatura`) running in memory on small synthetic arrays without a GPU or CT volume.

> **Physical Review Notice:** Numerical convergence, seam overlap statistics, `verify-tifxyz`, and `audit-surface` reports provide geometric and numerical evidence only. Physical sheet identity always remains unassessed (`physical_review: "unassessed"`) until inspected directly against the CT scan. See [qualification](../docs/migration/qualification.md).

## Pipeline Dataflow

```text
CT Volume (Zarr v2 / NPY) + Checkpoints (.pt)
  │
  ├──▶ 01_inference       (fibres, winding, infer-tiles, lasagna, arrival)
  │         │
  │         ▼
  ├──▶ 02_field           (prepare, fine/coarse solvers, scroll tiles/merge/solve, calibrate & correct)
  │         │
  │         ▼
  ├──▶ 03_surfaces        (mesh, slab streaming, spiral turns/ranges/splice, handle cutting & charts)
  │         │
  │         ▼
  └──▶ 04_flattening_and_export  (LSCM / SLIM / cuDSS / spiral, TIFXYZ, UVW, audit, DZI pyramid, atlas)
```

For full single-volume or whole-scroll orchestration with Drive checkpoint recovery, start in `00_end_to_end/`.

## Shared Google Drive Workspace Convention

All 15 Colab notebooks share one canonical directory hierarchy under Google Drive (`DRIVE_ROOT = "/content/drive/MyDrive/sprezzatura-runs"`) so outputs produced by an upstream stage serve directly as inputs to downstream stages:

```text
/content/drive/MyDrive/sprezzatura-runs/
├── _cache/
│   └── bin/<git_sha12>-<arch>-<cuda>/    # Reused C++20/CUDA binaries & libwf_*.so
└── <SCROLL_ID>/<SCAN_ID>/                 # e.g. PHerc0175A/20250521115057
    ├── ct/                                # Zarr v2 CT array (scan.zarr/0) or fetch-zarr crop
    ├── models/                            # qual-v2.pt, atlas_joint_192_v4_step9000.pt, sd2.pt
    ├── fibres/                            # fibres.bin, pairs.bin, fibres.afv, geometry.json
    ├── winding_plan/                      # winding-surface/PLAN.json, tiles/, winding_tiles.json
    ├── field/                             # prepare/, scroll_grid/, solve/, calibration/, correction/
    ├── surfaces/                          # mesh/, slabs/, turn/, range/, spliced/, charts/, handles/
    ├── flattening/                        # lscm/, slim/, cuda-slim/, spiral/, recovered/
    └── exports/                           # render/tifxyz/, sheets/, uvw/, audit/, pyramid/, atlas/
```

When run outside Colab, each notebook falls back cleanly to a local POSIX temporary directory while running the identical pure-Python CLI/SDK code cells.

## Recommended Runtimes & Checkpoints

- **Google Colab L4 / A100 (High-RAM):** Recommended for `00_end_to_end/01_full_scroll_pipeline.ipynb`, `01_inference/*` (BF16 channels-last inference via [PyTorch provider](../providers/pytorch/README.md)), and large multi-sweep `02_field/03_scroll_tiles_merge_and_global_sweeps.ipynb` runs.
- **Google Colab T4 / CPU High-RAM:** Suitable for crop workflows (`00_end_to_end/02_single_volume_run_and_resume.ipynb`), post-solve calibration/correction, surface extraction, flattening, UVW export, and numerical audits.
- **Checkpoints (`models/`):** Place pinned weights (`qual-v2.pt`, `atlas_joint_192_v4_step9000.pt`, `sd2.pt`) on Drive when setting `SYNTHETIC_SMOKE = False` in inference notebooks. The C++ runtime verifies SHA-256 hashes before executing workers.

## Notebook Index

### 00 — End-to-End Workflows

| Notebook | Purpose | Key Subcommands / SDK | Open |
| --- | --- | --- | --- |
| [Whole-scroll pipeline](00_end_to_end/01_full_scroll_pipeline.ipynb) | Zarr CT & `.pt` weights to multi-sheet `tifxyz` & numerical audit | `fetch-zarr`, `fibres`, `winding`, `scroll plan/run/verify`, `verify-tifxyz`, `audit-surface` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/00_end_to_end/01_full_scroll_pipeline.ipynb) |
| [Single-volume run & resume](00_end_to_end/02_single_volume_run_and_resume.ipynb) | Transactional crop execution, `--until`, `STOP` pause & Colab disconnect recovery | `plan`, `run`, `status`, `verify`, `resume`, `monitor`, `report` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/00_end_to_end/02_single_volume_run_and_resume.ipynb) |

### 01 — Model Inference & Arrival Pre-Processing

| Notebook | Purpose | Key Subcommands / SDK | Open |
| --- | --- | --- | --- |
| [Fibres (ridge & Qual)](01_inference/01_fibres_ridge_and_qual.ipynb) | Streamed Qual V2 fibre tracing (`fibres.bin` + `pairs.bin`) and AFV tile splits | `fibres`, `export-afv`, `split-afv` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/01_inference/01_fibres_ridge_and_qual.ipynb) |
| [Whole-scroll winding](01_inference/02_winding_surface_scroll.ipynb) | Scroll lattice winding-surface GPU inference & global $Z_2$ sign sync | `winding`, resident `winding_manifest` import | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/01_inference/02_winding_surface_scroll.ipynb) |
| [Tiled models, Lasagna & arrival](01_inference/03_tiled_models_lasagna_and_arrival.ipynb) | Single/tiled inference, OME-Zarr Lasagna export, splits & arrival times | `infer`, `infer-tiles`, `export-lasagna`, `split-fibres`, `split-geometry`, `solve-arrival` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/01_inference/03_tiled_models_lasagna_and_arrival.ipynb) |

### 02 — Winding Field Solvers, Scroll Scaling & Correction

| Notebook | Purpose | Key Subcommands / SDK | Open |
| --- | --- | --- | --- |
| [Prepare observations & constraints](02_field/01_prepare_observations_and_constraints.ipynb) | Resident, `WFROWS1` spill-row & disk grid assembly with anchors, pairs & cuts | `prepare`, `prepared build`, `scroll prepare` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/02_field/01_prepare_observations_and_constraints.ipynb) |
| [Coarse & fine solvers (GPU/CPU)](02_field/02_coarse_and_fine_solvers_gpu_cpu.ipynb) | Jacobi, AMG, spectral, 2-level coarse+fine Schwarz & Huber relations | `wfrows`, `solve_field`, `solve_schwarz`, `solve_with_relations` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/02_field/02_coarse_and_fine_solvers_gpu_cpu.ipynb) |
| [Scroll tiles, merge & sweeps](02_field/03_scroll_tiles_merge_and_global_sweeps.ipynb) | Multi-tile solving, overlap/coarse merge, global CUDA/CPU sweeps & recovery | `scroll plan`, `scroll tiles`, `scroll merge`, `scroll solve`, `scroll verify`, `recover-field` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/02_field/03_scroll_tiles_merge_and_global_sweeps.ipynb) |
| [Spiral calibration & field correction](02_field/04_spiral_calibration_and_field_correction.ipynb) | Umbilicus estimation, ray crossings, fibre drift removal & transverse charts | `calibrate-spiral`, `export-spiral-crossings`, `correct-field`, `field-topology` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/02_field/04_spiral_calibration_and_field_correction.ipynb) |

### 03 — Surface Extraction & Topology Preparation

| Notebook | Purpose | Key Subcommands / SDK | Open |
| --- | --- | --- | --- |
| [Mesh & Z-slab extraction](03_surfaces/01_mesh_and_slab_extraction.ipynb) | Constant-$W$ conforming tetrahedra meshes, bounded Z-slabs & decimation | `mesh`, `surface.slab_cells`, `decimate-obj` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/03_surfaces/01_mesh_and_slab_extraction.ipynb) |
| [Spiral turns, ranges, stitch & splice](03_surfaces/02_spiral_turns_ranges_stitch_and_splice.ipynb) | Open turn unwrapping, multi-turn radial meshes, joining, cutting & splicing | `extract-range`, `join-ranges`, `cut-range`, `splice-turns` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/03_surfaces/02_spiral_turns_ranges_stitch_and_splice.ipynb) |
| [Charts, topology & handle cutting](03_surfaces/03_charts_topology_and_handle_cutting.ipynb) | Connected chart splitting, genus-0 handle cutting & disk UV seeding | `split-charts`, `cut-handles`, `prepare-chart` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/03_surfaces/03_charts_topology_and_handle_cutting.ipynb) |

### 04 — Flattening, CT Rendering & Quality Audits

| Notebook | Purpose | Key Subcommands / SDK | Open |
| --- | --- | --- | --- |
| [Flattening (`lscm`, `slim`, `spiral`)](04_flattening_and_export/01_flattening_lscm_slim_and_spiral.ipynb) | Conformal LSCM, CPU/cuDSS SLIM, cylindrical spiral unwrapping & Flatboi recovery | `flatten`, `recover-chart`, `recover-tiles` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/04_flattening_and_export/01_flattening_lscm_slim_and_spiral.ipynb) |
| [Render `tifxyz`, `sheets` & `uvw`](04_flattening_and_export/02_render_tifxyz_sheets_and_uvw.ipynb) | Level-0 normal-offset CT sampling, batch sheets, aligned UVW stacks & guides | `render`, `sheets`, `verify-tifxyz`, `export-uvw`, `query-uvw`, `tifxyz-guide` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/04_flattening_and_export/02_render_tifxyz_sheets_and_uvw.ipynb) |
| [Surface audits, pyramids & atlas](04_flattening_and_export/03_surface_audit_pyramids_and_atlas.ipynb) | Stretch & field discrepancy audits, spiral spacing checks, Deep Zoom & atlases | `audit-surface`, `spiral-quality`, `build-pyramid`, `build-atlas` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LimeGS/sprezzatura/blob/main/notebooks/04_flattening_and_export/03_surface_audit_pyramids_and_atlas.ipynb) |

### Minimal Local SDK Examples (No GPU / CT Required)

| Notebook | Purpose | Documentation |
| --- | --- | --- |
| [Prepared CPU solver notebook](prepared_cpu.ipynb) | Solve a 3-voxel `FieldProblem` in memory via `sprezzatura.solver.solve_rows` | [Sprezzatura SDK](../docs/ref/sdk.md) |
| [Prepared mesh notebook](prepared_mesh.ipynb) | Synthetic CPU field reconstruction stopping at mesh extraction | [Standalone scientific workflow](../docs/tutorials/native-workflow.md) |

See [Documentation map](../docs/README.md) for all architecture specifications, API references, and CLI guides.
