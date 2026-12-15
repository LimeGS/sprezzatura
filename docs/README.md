# Documentation map

The documents follow the [Diátaxis](https://diataxis.fr/) structure.
Start with the [quick start](../README.md#quick-start) in the root guide.
Then choose the section that matches your task.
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

- [From a calibrated CT to a verified sheet](native-volume.md)
- [Standalone scientific workflow](native-workflow.md)
- [Native single-GPU smoke test](native-gpu.md)
- [Replay a real CT crop](native-real-crop.md)

## How-to guides: field

Tasks around the winding field.

- [Prepare field inputs in C++](native-field-inputs.md)
- [Staging a pinned Zarr crop](native-fetch.md)
- [Preparing a disk-backed observation grid](native-prepare-grid.md)
- [Split a fibre archive into physical tiles](native-split-afv.md)
- [Trace fibres and prepare field priors in C++20](native-traces.md)
- [Qual constraints for a local volume](native-qual-workflow.md)
- [Compile fibre and separation constraints in C++](native-coherence.md)
- [AFV fibre constraints in C++20](native-afv.md)
- [Verify retained AFV imports and read raw Qual curves](native-retained.md)
- [Fibre presence and tracing in one stream](native-fibres.md)
- [Read same-fibre pairs](native-fibre-pairs.md)
- [Ridge-graph fibre tracer](native-ridge.md)
- [Native whole-scroll winding-surface inference](native-winding.md)
- [Native model worker](native-networks.md)
- [Native scroll planning and execution](native-scroll.md)
- [Global sweeps over a prepared grid](native-sweeps.md)
- [Correct a winding field](native-correction.md)
- [Recover a historical winding field](native-recovery.md)
- [Importing historical winding tiles in C++](native-winding-import.md)
- [Migrating a scientific block checkpoint](checkpoint-migration.md)
- [Streamed verification of a saved solve](native-stream-verify.md)

## How-to guides: surfaces and products

Tasks that extract, flatten, check and export sheets.

- [Render several levels of one field](native-sheets.md)
- [Check a constant-W sheet](native-sheet-checks.md)
- [Bounded extraction along Z](native-slabs.md)
- [CPU isosurfaces, charts and XYZ grids](native-mesh.md)
- [Divide a mesh into connected charts](native-surface-charts.md)
- [Prepare one chart from a triangle mesh](native-disk.md)
- [Cut sheet handles before flattening](native-handles.md)
- [Resume from a Flatboi chart](native-chart-recovery.md)
- [Native SLIM refinement](native-slim-cpu.md)
- [Native GPU SLIM for sheet and chart export](migration/slim.md)
- [Cylindrical projection of one indexed sheet](native-spiral.md)
- [Extract a continuous spiral surface](native-range.md)
- [Extracting open spiral turns](native-turn.md)
- [Continuous multi-turn sheets](native-stitch.md)
- [Add verified surface patches to spiral turns](native-splice.md)
- [Calibrate a spiral from a winding field](native-calibration.md)
- [Export winding crossings for a spiral fit](native-crossings.md)
- [Check spiral geometry](native-spiral-quality.md)
- [Check a rendered surface against the field and CT](native-surface-audit.md)
- [Inspect local charts and transverse profiles](native-topology.md)
- [Project a TIFXYZ guide on a CPU](native-guide.md)
- [Check a guide or query winding tiles](native-query-checks.md)
- [Export aligned UVW images](native-uvw.md)
- [Query UVW and XYZ coordinates](native-uvw-query.md)
- [Resampling CT from a saved surface grid](native-ct.md)
- [Reduce a mesh and build a Deep Zoom pyramid](native-pyramid.md)
- [Register and weld UV patches](native-patches.md)
- [Import historical mesh levels and patch keys](native-patch-keys.md)
- [Build and check a CT sheet atlas](native-atlas.md)
- [Prepare product inputs with the C++ API](native-product-inputs.md)
- [Export curves and prediction channels](native-product-export.md)

## How-to guides: models

Tasks that run or sample a trained model.

- [Explicit model provider](native-infer.md)
- [Multi-window model inference](native-infer-tiles.md)
- [Native prediction adapters](native-prediction.md)
- [Calibrated prediction sampling](native-resample.md)
- [Freeze a candidate evaluation split](native-evaluation.md)
- [Estimate unsigned arrival time](native-arrival.md)

## How-to guides: operations

Install, verify, run CI and recover hosts.

- [Private C++ source and binary archives](native-package.md)
- [Independent CPU installation check](native-isolation.md)
- [Verify the delivery on a private Linux host](remote-cpu.md)
- [Set up the private Linux runner](migration/ci-runner.md)
- [Private GPU checks](migration/gpu-runner.md)
- [Running a verification campaign](migration/qualification.md)
- [Private Linux CPU pilot](migration/private-cpu.md)
- [Local CLI image inputs](migration/image.md)
- [Replay the Studio operation routes on a host](migration/operation-replay.md)
- [Check the installed CLI and Studio together](migration/studio-loopback.md)
- [Recovery and rollback](migration/rollback.md)
- [Record encoded Zarr chunks for a resumable run](native-chunk-ledger.md)
- [Local event log and watchdog](native-events.md)
- [Compare the stage throughput of two machines](benchmark.md)

## Reference

Interfaces, file formats and contracts. The [engine API reference](api.md) is generated from the public headers.

- [Engine API reference](api.md)
- [Sprezzatura SDK](sdk.md)
- [Native field solves from Python](field-sdk.md)
- [C++ field solves in the scientific CLI](field-pipeline.md)
- [Native block sweeps in Core](field-dispatch.md)
- [In-memory CPU field solve](field-cpu.md)
- [Native CUDA field solver](field-cuda.md)
- [Native FP64 grids](grid.md)
- [Native field operators](grid-operators.md)
- [Weighted sparse constraints on CPU](consensus.md)
- [SDK capability diagnostics](diagnostics.md)
- [C++20 field solves](native-solve.md)
- [Native numeric arrays](native-arrays.md)
- [Native observations](native-observations.md)
- [Filter bounded geometry batches on the CPU](native-predicates.md)
- [Orient grids and prepare scroll products in C++](native-orientation.md)
- [Native TIFXYZ and CT layer export](native-render.md)
- [Native tile merge](native-tile-merge.md)
- [Native prepared-row pilot](native.md)
- [Native scientific worker](native-worker.md)
- [Local workflow tools over MCP](native-mcp.md)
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

- [FP64 CPU field preconditioners](field-preconditioners.md)
- [Managed Schwarz sweep recovery](recovery.md)
- [Prepared constraint storage](prepared-spill.md)
- [Prepared tile merge oracle](tiles.md)
- [Exact CPU pilot](oracle.md)
- [Native exact-minimum witnesses](certificate.md)
- [Specification and verification standard](specification.md)
- [Working with the imported components](imports.md)
- [Core and CLI import boundary](migration/core-boundary.md)
- [Validation boundaries](migration/validation.md)
- [Paired CPU experiments](migration/benchmarks.md)
- [Iterative C++ cuDSS comparison](migration/slim-direct.md)
- [Specification migration audit](spec-audit.md)
- [Architecture decision records](migration/decisions)

## Records

Decisions, audits and the current handoff. Read them for history, not for instructions.

- [Sprezzatura integration · 20261212-main-01](migration/STATUS.md)
- [P00 static inventory](migration/catalog.md)
- [P01 CLI CPU golden comparison](migration/golden-cpu.md)
- [P02 isolated product installs](migration/isolated-products.md)
- [Find Python functions and possible C++ replacements](migration/science-inventory.md)
- [Studio contract audit, 20261211-main-01](migration/studio.md)
- [P03 web experiment, 20261211-main-01](migration/studio-web-radix.md)

