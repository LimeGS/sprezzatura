# Sprezzatura

**Sprezzatura** is the native C++20 and CUDA successor to `winding-field` and `winding-field-cli`.
It unwraps rolled papyrus scrolls from 3D computed tomography (CT) scans into flat, readable `TIFXYZ` sheets.
It solves one continuous 3D **winding field** `W(x, y, z)` across the volume, then extracts many sheets from that field.
Use it as a standalone alternative to parametric spiral fitting, or export crossings directly to `villa`.

<div class="start-links" markdown="1">

[Explore the 9-stage pipeline](pipeline/README.md)
[Optimized GPU `reconstruct`](guides/field/native-reconstruct.md)
[Full-scroll CUDA solver](guides/field/native-whole-scroll-cuda.md)
[Use Studio](operator/studio.md)

</div>

## How the full pipeline works

Start from raw CT (`NPY`, Zarr v2, or cached Zarr v3), or import existing AFV traces, prediction maps, or saved fields.
One C++20 binary (with optional CUDA) runs the full sequence and records SHA-256 resumable receipts at each step.

| Stage | What happens | Main tool / output |
| --- | --- | --- |
| [01 · Calibrate](pipeline/calibration.md) | Set voxel spacing, frame, origin, and axis order (`XYZ` physical, `ZYX` array). | Validated crop or Zarr stream |
| [02 · Predict & trace](pipeline/predictions.md) | Run native **WSM v3** surface orientation and **Qual V2** or ridge fibre tracing on GPU/CPU. | Orientation windows and `SPZFIBR1` / `SPZPAIR1` pairs |
| [03 · Prepare](pipeline/preparation.md) | Register observations onto one grid with confidence weights and robust sync guards. | Disk-backed observation grid or compact `SPZOBS1` slabs |
| [04 · Solve the field](pipeline/field.md) | Solve one global 3D scalar winding field `W(x, y, z)` with overlapping tiles or 2-level Schwarz sweeps. | Verified `field.npy` and support mask |
| [05 · Extract sheets](pipeline/extraction.md) | Extract single levels, open turns, or stitched multi-turn surfaces using dual Surface Nets and bounded CT/fibre sheet locking. | Manifold 3D mesh (`mesh.obj`) |
| [06 · Flatten](pipeline/flattening.md) | Unfold tight folds and hairpins with **`turn-slim`** (recommended), `fibre-slim`, `cuda-slim`, LSCM, or cylindrical spiral projection. | Locally injective UV chart |
| [07 · Render & export](pipeline/rendering.md) | Sample CT offsets on both sides of the sheet and export coordinates, masks, and layers. | `TIFXYZ` (ready for VC3D or `sprezzatura-ink`), Deep Zoom, UVW |
| [08 · Verify](pipeline/verification.md) | Measure numerical residual, stretch, jump error, and turn spacing. | `verify-tifxyz`, `audit-surface`, `spiral-quality` |
| [09 · Physical review](pipeline/review.md) | Inspect each candidate sheet directly on the original CT scan. | `physical_review` (automated runs leave this `"unassessed"`) |

- **One-command GPU slice workflow:** Use [`sprezzatura reconstruct`](guides/field/native-reconstruct.md) with `--solver-device cuda:0 --flatten turn-slim --sheet-lock --pixel-lock --surface-cuda ... --surface-precision mixed --tiff-compression-level 1 --no-write-npy`.
- **Full 21 cm scroll workflow:** Use [`scroll whole-solve`](guides/field/native-whole-scroll-cuda.md) (`SPZOBS1` 12 B/voxel, multi-GPU 2-level Schwarz, `--delete-raw-npz`) and `scroll whole-extract`.
- **Interop with `villa`:** Call [`export-spiral-crossings`](guides/surfaces/native-crossings.md) to supply dense `winding_inference_crossings` v1 rays, AFV curves, or Lasagna OME-Zarr to a spiral fitter.

## Spiral fit vs. Sprezzatura

| Dimension | Parametric spiral fit (`villa`) | Sprezzatura winding-field pipeline |
| --- | --- | --- |
| **Core model** | Fits a cylindrical spiral surface to sparse patches and tracks. | Solves a dense 3D scalar winding field `W(x, y, z)` first. |
| **Tight folds and hairpins** | Overhangs and compressed layers can crowd or slip across turns. | Dual Surface Nets and `turn-slim` unfold S-folds in 3D without cylindrical overhang projection. |
| **Re-extraction cost** | New targets often require a new fit. | Extract many levels or turns from one solved field. |
| **CT and fibre locking** | Depends on upstream tracks and patch anchors. | Locks vertices and pixels to CT peaks and H/V fibres (`recto` / `verso` / `mid`). |
| **Runtime** | Python and VC3D toolchain. | Single native C++20 binary with optional CUDA, SDK, Studio Web UI, and MCP server. |

## Measured speed highlights

| Stage | Speedup / throughput | Scope |
| --- | --- | --- |
| **WSM v3 inference** | **5.14× faster** (`1.06` → `5.45` win/s, ~3.01 h PHerc1447 ETA) | 192³, RTX 5090 BF16 vs. initial native FP32 |
| **Fibre inference + trace** | **39.62 win/s** (`25 ms`/win, ~1.94 h PHerc1447 ETA) | 128³, RTX 5090 |
| **3D field solve** | **35.6× faster** (`1,995.2 s` CPU → `56.0 s` CUDA wall) | 331.6M nodes, Paris4, RTX 4090 |
| **CUDA SLIM solve** | **23–42× faster** (`0.18–0.89 s` vs. `7.46–20.39 s` Flatboi) | 18,432 faces FP64, L4 (`0.000025 µm` parity, 0 flips) |
| **PHerc1447 turn extract** | **9.54 min/turn**, `39.55 GB` peak RAM (down from `95.3 GB`) | 210 mm `turn_-0081`, sparse `FieldBrickSampler` |

## Where are you starting?

<div id="route-map" markdown="1">

| Available input | Next step | Check before you continue |
| --- | --- | --- |
| No data yet | [Examine a synthetic sheet](operator/first-sheet.md) | Use Linux and a new private workspace. |
| CT volume | [Select a calibrated crop](operator/scan.md) | Examine the frame, spacing and array order. |
| Predictions or fibres | [Prepare observations](pipeline/preparation.md) | Register the inputs on a common grid. |
| Prepared observations | [Solve the field](pipeline/field.md) | Examine the support and solver budget. |
| Winding field | [Extract surfaces](pipeline/extraction.md) | Examine the previous solve and field calibration. |
| Triangle mesh | [Flatten the mesh](pipeline/flattening.md) | Examine the topology, scale and orientation. |
| TIFXYZ directory | [Examine the exported surface](operator/review.md) | Keep the original CT and the field for an audit. |
| Interrupted job | [Recover a run](ref/recovery.md) | Preserve the original producer, inputs and receipts. |

</div>

## Choose a manual

<div class="reader-paths" markdown="1">

- [Get started](getting-started/README.md) Install a build, read the [repository map and maturity](getting-started/overview.md), and choose an example.
- [Operator manual](operator/README.md) Run a job and inspect a candidate sheet.
- [Advanced operation](advanced/README.md) Select a solver, manage storage and tune the result.
- [Reconstruction pipeline](pipeline/README.md) Follow the inputs and outputs of nine stages.
- [Scientific handbook](science/README.md) Study the assumptions and mathematics.
- [Developer portal](developers/README.md) Compare a workflow in four clients.
- [Technical reference](ref/README.md) Find commands, APIs and file formats.
- [Engineering and qualification](engineering/README.md) Extend the engine and check the evidence.

</div>

**Open-source research software (MIT).** Keep real CT scan data and local experiment results outside Git.
A complete run leaves [physical review](pipeline/review.md) open.
[Production qualification](qualification/README.md) remains open.

## Complete documentation map

Use the [glossary](glossary.md) for terminology and the [archive](archive/README.md) for earlier revisions.
This index follows [Diátaxis](https://diataxis.fr/). Use the [writing guide](engineering/writing.md) to contribute a page.

<details markdown="1">
<summary>Browse all tutorials, task guides, references and records</summary>

| Section | Use it to |
| --- | --- |
| [Tutorials](#tutorials) | Learn the workflow with a complete example |
| [How-to guides](#how-to-guides-field) | Do one task with your own data |
| [Reference](#reference) | Find a command, function, format or contract |
| [Explanation](#explanation) | Understand a method or a design decision |
| [Records](#records) | Read decisions, audits and handoff notes |

## Tutorials

Start with the synthetic CPU example. The real crop requires a separate fixture. GPU examples need compatible hardware.

- [Install Sprezzatura and reconstruct a sheet on CPU](tutorials/quick-start.md)
- [From a calibrated CT to a verified sheet](tutorials/native-volume.md)
- [Standalone scientific workflow](tutorials/native-workflow.md)
- [Native single-GPU smoke test](tutorials/native-gpu.md)
- [Replay a real CT crop](tutorials/native-real-crop.md)
- [Pipeline exercises, SDK and Colab notebooks](notebooks/README.md)

## Manuals and stage pages

- [Operator manual](operator/README.md)
- [Inspect your first sheet on CPU](operator/first-sheet.md)
- [Monitor, pause and reopen a run](operator/monitor.md)
- [Inspect and preserve a reconstructed sheet](operator/review.md)
- [Select a calibrated CT crop](operator/scan.md)
- [Run and reopen a Studio job](operator/studio.md)
- [Advanced operator manual](advanced/README.md)
- [Size a field solve and select the backend](advanced/compute.md)
- [Compare two reconstructions reproducibly](advanced/experiments.md)
- [Align observations and constrain the field](advanced/inputs.md)
- [Select, flatten and sample a surface](advanced/surfaces.md)
- [Reconstruction pipeline](pipeline/README.md)
- [01 · Calibrate the CT volume](pipeline/calibration.md)
- [02 · Predict orientation and trace fibres](pipeline/predictions.md)
- [03 · Prepare observations](pipeline/preparation.md)
- [04 · Solve the winding field](pipeline/field.md)
- [05 · Extract a candidate sheet](pipeline/extraction.md)
- [06 · Flatten or project the mesh](pipeline/flattening.md)
- [07 · Render CT layers and export TIFXYZ](pipeline/rendering.md)
- [08 · Verify the reconstruction](pipeline/verification.md)
- [09 · Review the candidate on the original CT](pipeline/review.md)
- [Scientific handbook](science/README.md)
- [1 · From a CT sample to physical space](science/foundations.md)
- [2 · From predictions to observations](science/observations.md)
- [3 · Winding field equations and solvers](science/field.md)
- [4 · Isosurfaces, turns and continuity](science/surfaces.md)
- [5 · From a curved mesh to a CT image](science/flattening.md)
- [6 · Evidence for a reconstructed sheet](science/validation.md)
- [Diagnose a failed or paused job](troubleshooting/README.md)
- [Illustrated failure atlas](troubleshooting/atlas.md)
- [Developer portal](developers/README.md)
- [Compare one workflow in four clients](developers/first-workflow.md)
- [Integrate models and notebooks](developers/models.md)
- [C and C++ SDK](developers/native.md)
- [Python SDK](developers/python.md)
- [Connect to a worker or Studio](developers/services.md)
- [Engineering manual](engineering/README.md)
- [Architecture and state](engineering/architecture.md)
- [Extend the native workflow](engineering/extensions.md)
- [Build, verify and hand off a change](engineering/verification.md)
- [Get started](getting-started/README.md)
- [Repository map, CLI tiers, and maturity](getting-started/overview.md)
- [Documentation delivery plan](getting-started/delivery.md)
- [Research status and qualification](qualification/README.md)
- [Historical material](archive/README.md)
- [Writing guide](engineering/writing.md)

## How-to guides: field

Tasks around the winding field.

- [Unified flag-driven reconstruction](guides/field/native-reconstruct.md)
- [Prepare field inputs in C++](guides/field/native-field-inputs.md)
- [Staging a pinned Zarr crop](guides/field/native-fetch.md)
- [Preparing a disk-backed observation grid](guides/field/native-prepare-grid.md)
- [Split a fibre archive into physical tiles](guides/field/native-split-afv.md)
- [Trace fibres and prepare field priors in C++20](guides/field/native-traces.md)
- [Qual constraints for a local volume](guides/field/native-qual-workflow.md)
- [Compile fibre and separation constraints in C++](guides/field/native-coherence.md)
- [AFV fibre constraints in C++20](guides/field/native-afv.md)
- [Verify retained AFV imports and read raw Qual curves](guides/field/native-retained.md)
- [Fibre presence and tracing in one stream](guides/field/native-fibres.md)
- [Read same-fibre pairs](guides/field/native-fibre-pairs.md)
- [Ridge-graph fibre tracer](guides/field/native-ridge.md)
- [Native whole-scroll winding-surface inference](guides/field/native-winding.md)
- [Historical precision calibration and profile search](guides/field/native-precision.md)
- [Historical BF16 agreement benchmark](guides/field/native-quant-bench.md)
- [Winding input scale study](guides/field/winding-input.md)
- [Native model worker](guides/field/native-networks.md)
- [Native scroll planning and execution](guides/field/native-scroll.md)
- [Whole-scroll CUDA solver and sub-2 TB workflow](guides/field/native-whole-scroll-cuda.md)
- [Global sweeps over a prepared grid](guides/field/native-sweeps.md)
- [Correct a winding field](guides/field/native-correction.md)
- [Recover a historical winding field](guides/field/native-recovery.md)
- [Importing historical winding tiles in C++](guides/field/native-winding-import.md)
- [Migrating a scientific block checkpoint](guides/field/checkpoint-migration.md)
- [Streamed verification of a saved solve](guides/field/native-stream-verify.md)

## How-to guides: surfaces and products

Tasks that extract, flatten, check and export sheets.

- [Render several levels of one field](guides/surfaces/native-sheets.md)
- [Examine a constant-W sheet](guides/surfaces/native-sheet-checks.md)
- [Bounded extraction along Z](guides/surfaces/native-slabs.md)
- [CPU isosurfaces, charts and XYZ grids](guides/surfaces/native-mesh.md)
- [Sheet-locked, fibre-aligned extraction](guides/surfaces/native-sheet-extract.md)
- [Divide a mesh into connected charts](guides/surfaces/native-surface-charts.md)
- [Prepare one chart from a triangle mesh](guides/surfaces/native-disk.md)
- [Cut handles before you flatten a sheet](guides/surfaces/native-handles.md)
- [Resume from a Flatboi chart](guides/surfaces/native-chart-recovery.md)
- [Native SLIM refinement](guides/surfaces/native-slim-cpu.md)
- [Historical GPU SLIM for sheet and chart export](migration/slim.md)
- [Cylindrical projection of one indexed sheet](guides/surfaces/native-spiral.md)
- [Extract a continuous spiral surface](guides/surfaces/native-range.md)
- [Extracting open spiral turns](guides/surfaces/native-turn.md)
- [Continuous multi-turn sheets](guides/surfaces/native-stitch.md)
- [Add verified surface patches to spiral turns](guides/surfaces/native-splice.md)
- [Calibrate a spiral from a winding field](guides/surfaces/native-calibration.md)
- [Export winding crossings for a spiral fit](guides/surfaces/native-crossings.md)
- [Check spiral geometry](guides/surfaces/native-spiral-quality.md)
- [Examine a rendered surface against the field and CT](guides/surfaces/native-surface-audit.md)
- [Inspect local charts and transverse profiles](guides/surfaces/native-topology.md)
- [Project a TIFXYZ guide on a CPU](guides/surfaces/native-guide.md)
- [Examine a guide or query winding tiles](guides/surfaces/native-query-checks.md)
- [Export aligned UVW images](guides/surfaces/native-uvw.md)
- [Query UVW and XYZ coordinates](guides/surfaces/native-uvw-query.md)
- [Resampling CT from a saved surface grid](guides/surfaces/native-ct.md)
- [Reduce a mesh and build a Deep Zoom pyramid](guides/surfaces/native-pyramid.md)
- [Register and weld UV patches](guides/surfaces/native-patches.md)
- [Import historical mesh levels and patch keys](guides/surfaces/native-patch-keys.md)
- [Prepare product inputs with the C++ API](guides/surfaces/native-product-inputs.md)
- [Export curves and prediction channels](guides/surfaces/native-product-export.md)

## How-to guides: models

Tasks that run or sample a trained model.

- [Explicit model provider](guides/models/native-infer.md)
- [Multi-window model inference](guides/models/native-infer-tiles.md)
- [Native prediction adapters](guides/models/native-prediction.md)
- [Calibrated prediction sampling](guides/models/native-resample.md)
- [Freeze a candidate evaluation split](guides/models/native-evaluation.md)
- [Estimate unsigned arrival time](guides/models/native-arrival.md)
- [Measure fibre tracer quality](guides/models/fibre-quality.md)

## How-to guides: operations

Install, verify, run CI and recover hosts.

- [C++ source and binary archives](guides/operations/native-package.md)
- [Releases and artifact verification](guides/operations/releases.md)
- [Independent CPU installation check](guides/operations/native-isolation.md)
- [Configure the self-hosted GPU runner](migration/ci-runner.md)
- [Historical GPU checks for the Python CLI](migration/gpu-runner.md)
- [Running a verification campaign](migration/qualification.md)
- [Isolated Linux CPU pilot](migration/private-cpu.md)
- [Local Studio worker image](migration/image.md)
- [Historical CLI and Studio loopback](migration/studio-loopback.md)
- [Recovery and rollback](migration/rollback.md)
- [Record encoded Zarr chunks for a resumable run](guides/operations/native-chunk-ledger.md)
- [Local event log and watchdog](guides/operations/native-events.md)
- [Compare the stage throughput of two machines](guides/operations/benchmark.md)

## Studio and development

- [Studio architecture and documentation boundaries](guides/studio/architecture.md)
- [Run and troubleshoot the native stack](guides/studio/runbook.md)
- [OpenCode, Hindsight and documentation checks](guides/development/opencode.md)
- [Architecture decisions](adr/README.md)
- [Public MIT release](adr/0013-public-mit-release.md)

## Reference

Interfaces, file formats and contracts. Doxygen generates the [engine API reference](api.md) from the public headers.

- [Technical reference](ref/README.md)
- [Command catalogue](ref/commands.md)
- [Native recipe fields](ref/recipe.md)
- [Runtime environment variables](ref/environment.md)
- [Python signatures](ref/python.md)
- [Recipes and products](ref/formats.md)
- [Recovery by interface](ref/recovery.md)
- [Engine API reference](api.md)
- [Sprezzatura SDK](ref/sdk.md)
- [Native field solves from Python](ref/field-sdk.md)
- [In-process workflow SDK (C, C++ and Python)](ref/workflow-sdk.md)
- [C++ field solves in the scientific CLI](ref/field-pipeline.md)
- [Native block sweeps in Core](ref/field-dispatch.md)
- [In-memory CPU field solve](ref/field-cpu.md)
- [Native CUDA field solver](ref/field-cuda.md)
- [Native FP64 grids](ref/grid.md)
- [Native field operators](ref/grid-operators.md)
- [Weighted sparse constraints on CPU](ref/consensus.md)
- [SDK capability diagnostics](ref/diagnostics.md)
- [C++20 field solves](ref/native-solve.md)
- [Native numeric arrays](ref/native-arrays.md)
- [Native observations](ref/native-observations.md)
- [Filter bounded geometry batches on the CPU](ref/native-predicates.md)
- [Orient grids and prepare scroll products in C++](ref/native-orientation.md)
- [Native TIFXYZ and CT layer export](ref/native-render.md)
- [Native tile merge](ref/native-tile-merge.md)
- [Native prepared-row pilot](ref/native.md)
- [Native scientific worker](ref/native-worker.md)
- [Local workflow tools over MCP](ref/native-mcp.md)
- [C++20 engineering, SEI CERT, and MISRA C++ coding standards](ref/coding-standards.md)
- [Shared terminology](glossary.md)
- [Native interfaces and recovery](specs/interfaces.md)
- [Numerical operators, field solvers and scientific evidence](specs/science.md)
- [Native volume workflows and surface products](specs/volume.md)
- [Python SDK, scientific adapters and prediction exchange](specs/sdk.md)
- [Operational qualification and recovery](specs/operations.md)
- [Imported components and Studio interfaces](specs/imports.md)
- [Repository changes and verification reports](specs/governance.md)

## Explanation

Why the methods and boundaries are the way they are.

- [FP64 CPU field preconditioners](explanation/field-preconditioners.md)
- [Mesh extraction and flattening performance](explanation/surface-extraction-flattening-performance.md)
- [Managed Schwarz sweep recovery](explanation/recovery.md)
- [Prepared constraint storage](explanation/prepared-spill.md)
- [Prepared tile merge oracle](explanation/tiles.md)
- [Exact CPU pilot](explanation/oracle.md)
- [Native exact-minimum witnesses](explanation/certificate.md)
- [Specification and verification standard](specification.md)
- [Working with the imported components](imports.md)
- [Paired CPU experiments](migration/benchmarks.md)
- [Iterative C++ cuDSS comparison](migration/slim-direct.md)
- [Specification migration audit](spec-audit.md)
- [Architecture decision records](adr)

## Records

Decisions, audits and the current handoff. Read them for history, not for instructions.

- [Sprezzatura integration · 20261212-main-01](migration/STATUS.md)
- [Paris4 34.56 um winding-field campaign report](migration/PARIS4_REPORT.md)
- [Historical integration notes](migration/december-2026.md)
- [P02 isolated product installs](migration/isolated-products.md)
- [Native Studio release checklist](migration/native-studio.md)
- [Studio contract audit, 20261211-main-01](migration/studio.md)
- [P03 web experiment, 20261211-main-01](migration/studio-web-radix.md)


</details>
