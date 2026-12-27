# Documentation map

The documents follow the [Diátaxis](https://diataxis.fr/) structure.
Start with the [installation and CPU demo](tutorials/quick-start.md).
Then choose the section that matches your task.
Use the [current status](migration/STATUS.md) for release limits.
Historical pages describe earlier revisions. Retired commands and weights
are unavailable in the candidate. Experimental procedures need separate evidence.
The same guides are published at <https://limegs.github.io/sprezzatura/>.

| Section | Use it to |
| --- | --- |
| [Tutorials](#tutorials) | Learn the workflow with a complete example |
| [How-to guides](#how-to-guides-field) | Do one task with your own data |
| [Reference](#reference) | Look up a command, function, format or contract |
| [Explanation](#explanation) | Understand a method or a design decision |
| [Records](#records) | Read decisions, audits and handoff notes |

## Tutorials

Learning paths. Each one runs from start to finish on data that the repository provides.

- [Install Sprezzatura and reconstruct a sheet on CPU](tutorials/quick-start.md)
- [From a calibrated CT to a verified sheet](tutorials/native-volume.md)
- [Standalone scientific workflow](tutorials/native-workflow.md)
- [Native single-GPU smoke test](tutorials/native-gpu.md)
- [Replay a real CT crop](tutorials/native-real-crop.md)
- [Google Colab notebook collection](../notebooks/README.md)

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
- [Global sweeps over a prepared grid](guides/field/native-sweeps.md)
- [Correct a winding field](guides/field/native-correction.md)
- [Recover a historical winding field](guides/field/native-recovery.md)
- [Importing historical winding tiles in C++](guides/field/native-winding-import.md)
- [Migrating a scientific block checkpoint](guides/field/checkpoint-migration.md)
- [Streamed verification of a saved solve](guides/field/native-stream-verify.md)

## How-to guides: surfaces and products

Tasks that extract, flatten, check and export sheets.

- [Render several levels of one field](guides/surfaces/native-sheets.md)
- [Check a constant-W sheet](guides/surfaces/native-sheet-checks.md)
- [Bounded extraction along Z](guides/surfaces/native-slabs.md)
- [CPU isosurfaces, charts and XYZ grids](guides/surfaces/native-mesh.md)
- [Sheet-locked, fibre-aligned extraction](guides/surfaces/native-sheet-extract.md)
- [Divide a mesh into connected charts](guides/surfaces/native-surface-charts.md)
- [Prepare one chart from a triangle mesh](guides/surfaces/native-disk.md)
- [Cut sheet handles before flattening](guides/surfaces/native-handles.md)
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
- [Check a rendered surface against the field and CT](guides/surfaces/native-surface-audit.md)
- [Inspect local charts and transverse profiles](guides/surfaces/native-topology.md)
- [Project a TIFXYZ guide on a CPU](guides/surfaces/native-guide.md)
- [Check a guide or query winding tiles](guides/surfaces/native-query-checks.md)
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

- [Private C++ source and binary archives](guides/operations/native-package.md)
- [Independent CPU installation check](guides/operations/native-isolation.md)
- Verify the delivery on a private Linux host
- [Set up the private Linux runner](migration/ci-runner.md)
- [Historical GPU checks for the Python CLI](migration/gpu-runner.md)
- [Running a verification campaign](migration/qualification.md)
- [Private Linux CPU pilot](migration/private-cpu.md)
- [Local Studio worker image](migration/image.md)
- Historical Studio operation replay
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

## Reference

Interfaces, file formats and contracts. The [engine API reference](api.md) is generated from the public headers.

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
- Core and CLI import boundary
- Validation boundaries
- [Paired CPU experiments](migration/benchmarks.md)
- [Iterative C++ cuDSS comparison](migration/slim-direct.md)
- [Specification migration audit](spec-audit.md)
- [Architecture decision records](adr)

## Records

Decisions, audits and the current handoff. Read them for history, not for instructions.

- [Sprezzatura integration · 20261212-main-01](migration/STATUS.md)
- [Paris4 34.56 um winding-field campaign report](migration/PARIS4_REPORT.md)
- [Historical integration notes](migration/december-2026.md)
- P00 static inventory
- P01 CLI CPU golden comparison
- [P02 isolated product installs](migration/isolated-products.md)
- Find Python functions and possible C++ replacements
- [Studio contract audit, 20261211-main-01](migration/studio.md)
- [P03 web experiment, 20261211-main-01](migration/studio-web-radix.md)

