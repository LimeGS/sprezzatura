# Standalone scientific workflow

This open-source C++20 tool processes calibrated CT volumes or numerical
inputs on a local POSIX filesystem. It includes its own readers, numerical
operators, stage coordinator, command-line interface and local MCP server.
Reconstruction, verification and export run without an interpreter.
[infer](../guides/models/native-infer.md) and [infer-tiles](../guides/models/native-infer-tiles.md)
require an explicit model provider. For model stages, `fibres`, `winding`, `reconstruct` and `benchmark` can use `--provider`.
Without that option, these commands look for the local `sprezzatura-nn` worker.

Use the
[local worker](../ref/native-worker.md) for queued CPU jobs. The historical
application, Web UI services and release tooling run separately.

The native `doctor` reports the executable digest. Its `cuda_runtime`
value of `NOT_RUN` gives no GPU test result.

## Work with an existing field

Most commands use `sprezzatura COMMAND --config FILE --output DIR`. Select the command
by the product you need. Each `--config` command has its own JSON input format.
`cut-handles`, `decimate-obj` and `build-pyramid` accept `--input` or `--component` with `--output DIR`, not `--config`.

Most functions in these headers take the same two paths and return JSON.
`prepare_handles`, `decimate_obj` and `recover_field` also accept an optional `collar`, a `factor`,
or the SHA-256 digest of the calling binary.

| Product | Command and instructions | C++ entry point |
| --- | --- | --- |
| Scroll axis and turn parameters | [calibrate-spiral](../guides/surfaces/native-calibration.md) | `wf/calibration.hpp` · `wf::flow::calibrate_spiral` |
| Measured correction from fibres | [correct-field](../guides/field/native-correction.md) | `wf/correction.hpp` · `wf::flow::correct_field` |
| Ray crossings for a spiral fit | [export-spiral-crossings](../guides/surfaces/native-crossings.md) | `wf/crossings.hpp` · `wf::flow::export_spiral_crossings` |
| Aligned image stack | [export-uvw](../guides/surfaces/native-uvw.md) | `wf/uvw.hpp` · `wf::flow::export_uvw` |
| Spiral geometry | [spiral-quality](../guides/surfaces/native-spiral-quality.md) | `wf/spiral_quality.hpp` · `wf::flow::spiral_quality` |
| Surface, field and CT agreement | [audit-surface](../guides/surfaces/native-surface-audit.md) | `wf/surface_audit.hpp` · `wf::flow::audit_surface` |
| Historical solver checkpoint | [recover-field](../guides/field/native-recovery.md) | `wf/recovery.hpp` · `wf::flow::recover_field` |
| Disk chart | [prepare-chart](../guides/surfaces/native-disk.md) | `wf/disk.hpp` · `wf::flow::prepare_chart` |
| Chart recovery | [recover-chart](../guides/surfaces/native-chart-recovery.md) | `wf/chart_checkpoint.hpp` · `wf::flow::import_checkpoint` |
| Tile recovery | [recover-tiles](../guides/surfaces/native-chart-recovery.md) | `wf/chart_checkpoint.hpp` · `wf::flow::continue_export` |
| Chart partition | [split-charts](../guides/surfaces/native-surface-charts.md) | `wf/surface_charts.hpp` · `wf::flow::split_charts` |
| Handle removal | [cut-handles](../guides/surfaces/native-handles.md) (`--input`, optional `--collar`) | `wf/handles.hpp` · `wf::flow::prepare_handles` |
| Transverse hypotheses | [field-topology](../guides/surfaces/native-topology.md) | `wf/topology.hpp` · `wf::flow::field_topology` |
| Guided surface | [tifxyz-guide](../guides/surfaces/native-guide.md) | `wf/guide.hpp` · `wf::flow::project_guide` |
| Arrival field | [solve-arrival](../guides/models/native-arrival.md) | `wf/arrival.hpp` · `wf::flow::solve_arrival` |
| UVW and XYZ | [query-uvw](../guides/surfaces/native-uvw-query.md) | `wf/uvw_query.hpp` · `wf::flow::query_uvw` |
| Physical fibre tiles | [split-afv](../guides/field/native-split-afv.md) | `wf/split_afv.hpp` · `wf::flow::split_afv` |
| Export curves or prediction maps | [export-afv and export-lasagna](../guides/surfaces/native-product-export.md) | `wf/split_afv.hpp` and `wf/lasagna_export.hpp` |
| Evaluation | [split-fibres and split-geometry](../guides/models/native-evaluation.md) | `wf/evaluation.hpp` · `wf::flow::split_fibres` and `wf::flow::split_geometry` |
| Mesh reduction and Deep Zoom | [decimate-obj and build-pyramid](../guides/surfaces/native-pyramid.md) (`--input` and `--factor`, or `--component`) | `wf/pyramid.hpp` · `wf::flow::decimate_obj` and `wf::flow::build_pyramid` |
| Adjacent turns | [splice-turns](../guides/surfaces/native-splice.md) | `wf/splice.hpp` · `wf::flow::splice_turns` |
| Radial mesh | [extract-range](../guides/surfaces/native-range.md) | `wf/range.hpp` · `wf::flow::extract_range` |
| Combined mesh | [join-ranges](../guides/surfaces/native-range.md) | `wf/range.hpp` · `wf::flow::join_ranges` |
| Mesh pieces | [cut-range](../guides/surfaces/native-range.md) | `wf/range.hpp` · `wf::flow::cut_range` |

Review the calibration and correction reports before you extract surfaces.
The crossing store is input to a separate fitter. It contains no fitted mesh.

## Build and try a complete run

On Linux use a C++20 compiler, CMake 3.20+, OpenSSL 3 and zlib development
files. Install LP64 LAPACK for Qual. Install SQLite 3 for AFV.

For the Zarr codecs, install the runtime libraries for Blosc and Zstandard. The shell tests
use Bash, coreutils, findutils, awk, sed, grep, cmp, flock and mkfifo.
Running CTest on a full checkout also requires Python 3.
To build without Python, pass `-DBUILD_TESTING=OFF` to CMake and skip the `ctest` step.
The standalone archive includes the needed component C++ sources and
notices. See [packaging](../guides/operations/native-package.md).

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DWF_WORKFLOW=ON -DWF_CT=ON
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure --no-tests=error
cmake --install build --prefix "$PWD/dist" --component cpp
cmake --install build --prefix "$PWD/dist" --component cpp-sdk
dist/bin/sprezzatura doctor
dist/bin/sprezzatura demo --output scan
dist/bin/sprezzatura verify --output scan/run
dist/bin/sprezzatura verify-tifxyz --source scan/run/render/data/tifxyz
```

The demo writes `scan/ct.npy`, `scan/recipe.json` and an independently
reopened workflow in `scan/run`. The scan is an artificial sequence of
bright and dark layers. No physical claim follows from this test. CPU
workflows require neither the CUDA SDK nor a GPU. On a full checkout
`WF_WORKFLOW` defaults to ON. Set it to OFF for the small prepared target
and legacy integration build without the new zlib requirement.

## A recipe is a reproducible input

This recipe uses the demo data. Save it beside `ct.npy`. Create each
workflow at an unused path under an existing parent outside the inputs.
Use an ordinary final directory name without a trailing slash.

Use micrometres for grid spacing, coordinates and sampling offsets in
`sprezzatura-native-v1`. Supply coordinates in XYZ order and indices in ZYX
order. Each grid dimension contains at least two samples. The origin
locates the first sample.

If you omit `grid.origin_xyz`, the origin is
`[0,0,0]`. If you omit `grid.spacing_xyz`, the spacing is `[1,1,1]`.
For `map_grid`, supply both origins and both spacings explicitly.

```json
{
  "schema": "sprezzatura-native-v1",
  "frame": "synthetic/planar",
  "calibration": "Two bright and two dark samples per period",
  "sheet_step": 1,
  "grid": {
    "origin_xyz": [0, 0, 0],
    "spacing_xyz": [1.5, 2.75, 3.75],
    "shape_zyx": [6, 8, 32]
  },
  "ct": "ct.npy",
  "solver": {"mode": "session", "maxiter": 1000},
  "surface": {"level": 2.15, "pitch_um": 1, "offsets_um": [-1.5, 0, 1.5]}
}
```

```sh
exe=dist/bin/sprezzatura
"$exe" plan --config scan/recipe.json
"$exe" run --config scan/recipe.json --output job --iterations 2
"$exe" status --output job
"$exe" resume --output job --until field --iterations 1000
"$exe" resume --output job
"$exe" verify --output job
```

For an isotropic CT with zero origin, use the short form.
The demo CT above has unequal spacings. Use a separate volume with 1 µm spacing for this example.

```sh
dist/bin/sprezzatura field --source isotropic.npy --voxel-um 1 \
    --sheet-step 1 --frame fixture --calibration synthetic --output direct
```

The short form accepts `--device`, `--dtype`, `--method`, `--mode`,
`--preconditioner`, `--rtol` and `--maxiter`. Use `--iterations` only for
an absolute CPU session budget. `field` stops at the field stage. To set
an explicit stage limit, use `run --until`. Set `solver.profile` in a
resident recipe.

Select `--level` for a surface. Only then can you set `--pitch-um` and `--flattening`.
Choose `--threshold` to replace the Otsu estimate. Use `--fibres` for an AFV archive and `--fibres-geometry` for its external frame.

For resident Schwarz, select `--method schwarz` and tune `--chunk` and `--halo`.
For a block session, use `--mode session --block-size` with a positive block size and optional `--workers`.
Both routes accept `--coarse-factor`. Use `--reserve-bytes` to leave free space on the output volume.

Use `--config` for anisotropy, nonzero origins, predictions, constraints
or sampling a second source. The reader resolves relative inputs from
the canonical recipe parent. Supply nonblank `frame` and `calibration`
strings. Specify a positive `sheet_step` in raw field units per turn.
Express the selected isovalue in raw field units. With `surface.turn`, supply an integer turn index instead.

## JSON input

Supply one UTF-8 JSON value per file. Use a regular file of at most
16 MiB. The parser counts up to 500,000 values including containers.

The root has depth zero. The maximum depth is 64. Object keys must
be unique after escape decoding. The parser rejects trailing data,
invalid Unicode and numbers outside finite `double` conversion.

A number can occupy up to 256 bytes. Use decimal integer tokens for
counts. Integer accessors check the original digits and target range.
For example, `1.0` and `1e0` fail the nonnegative integer check.

## C++ interface

For the C++ SDK, include `wf/pipeline.hpp`. In `wf::flow`, call
`read_recipe(read_json(file), base)` with the recipe directory as `base`.

Keep the recipe and sources unchanged. Use `plan` to examine the selected
stages. The plan alone gives no numerical result. Set `RunOptions.output`
and `RunOptions.binary_sha256` before `run`, `resume` or `verify`.
Supply the executable SHA-256 in 64 lowercase hexadecimal digits.

The CLI computes this digest. The SDK caller supplies it.

`plan`, `run`, `resume`, `verify` and `status` return JSON strings.
Parse the result and examine `status`.
A true result from the optional `stop` callback requests a pause.
If validation, computation or I/O throws an exception, examine the
published directories before you try again. A failed call can leave committed
work. See [workflow recovery](#recover-a-workflow).

Use these C++ interfaces for individual steps.

| Task | Guide |
| --- | --- |
| Read observations and constraints | [Calibrated inputs and archives](../guides/field/native-field-inputs.md) |
| Trace tangent fibres and apply priors | [Fibre and density arrays](../guides/field/native-traces.md) |
| Compile trace and separation constraints | [Coherence](../guides/field/native-coherence.md) |
| Select field levels and compare coordinate frames | [Product inputs](../guides/surfaces/native-product-inputs.md) |
| Locate a turn in the scroll | [Orientation and ranges](../ref/native-orientation.md) |
| Examine candidate ray intersections and tile bounds | [Projection checks](../guides/surfaces/native-query-checks.md) |
| Classify triangle batches | [CPU predicates](../ref/native-predicates.md) |
| Compare a calibrated chart against CT samples | [Sheet checks](../guides/surfaces/native-sheet-checks.md) |
| Audit saved CT chunks | [Chunk ledger](../guides/operations/native-chunk-ledger.md) |
| Do the checks for a saved AFV. Read curve journals | [Retained data](../guides/field/native-retained.md) |
| Read a historical mesh and trace its source identifiers | [Patch keys](../guides/surfaces/native-patch-keys.md) |

## Select inputs and numerical policies

An [array](../ref/native-arrays.md) source is a path or an object containing
`path` and an optional lowercase `sha256`. For an NPZ member add `key`.

For a half-open NPY or Zarr crop add `lo` and `hi` in storage order.
Set the physical origin to the first retained sample. The reader does
not infer a new origin. Use `inspect --source` for a shape and
`hash --source` for a digest. The default build is offline. An optional
`-DWF_CURL=ON` build with libcurl can [stage pinned public Zarr chunks](../guides/field/native-fetch.md)
using `fetch-zarr --config manifest.json --output cache --online`.

Select exactly one of the following routes. For a route other than
classical CT, add `ct` for sampling a surface. TIFXYZ requires `ct`.
Outside the mesh and TIFXYZ routes, a secondary CT requires a level.
Use `threshold` only with classical CT. A different CT sampling
frame can supply `ct_grid.origin_xyz` and `ct_grid.spacing_xyz` in the same
physical coordinate system.

| Input | Interpretation |
| --- | --- |
| `ct` alone | [Classical observations](../ref/native-observations.md) with an optional numerical `threshold`, otherwise Otsu. |
| `observations` | `target` shaped ZYX×3 in XYZ order, positive `weights` and binary `observed`. |
| `winding` | Aligned `probability`, `normal` and `phase` arrays with optional `sign` equal to 1 or −1. Provide frozen predictions. |
| `winding_manifest` | [Historical winding_tiles.json](../guides/field/native-winding-import.md) with aligned NPZ files, optional AFV embeddings and explicit calibration. |
| `presence` | [Aligned probability maps](../guides/models/native-prediction.md) with `probability` and optional boolean `validity`. |
| `lasagna` | [Encoded maps](../guides/models/native-prediction.md) with `grad_mag`, `nx`, `ny`, `cos`, `validity`, `encode_scale` and `grad_mag_factor`. |
| `winding_tiles` | List of aligned predictions with a ZYX `lo` per tile. Synchronizes signs over overlaps. |
| `field` | Import a field with optional binary `mask`. An imported field has no solver convergence certificate. |
| `merge` | [Merge tiles](../ref/native-tile-merge.md) with `tiles` containing `lo`, `field` and optional `mask`, plus `overlap`. Select `join` from `overlap`, `coarse` with a `prior`, or `none`. |
| `mesh` | Read an indexed XYZ triangle OBJ. Select `surface.flattening` or use LSCM. |
| `tifxyz` | Resample a supported TIFXYZ grid in the supplied CT. |

Merged field values and proposed levels use the raw field unit. Affine
corrections, seam errors and phase offsets in the receipt use turns.
Use `phase_weights` in the merge object for circular phase calibration.
The command `scroll merge` requires an explicit tile list.

The result reports `anchors` in tile order. Each label identifies the orientation rule for that tile.
For example, `coarse` indicates a shared prior. With `provided`, the command keeps the supplied orientation.

Use [scroll plan and scroll tiles](../guides/field/native-scroll.md) for automatic
partitioning and restartable processing. [Scroll run](native-volume.md)
combines [blockwise preparation](../guides/field/native-prepare-grid.md), constrained
[global sweeps](../guides/field/native-sweeps.md) and [slab extraction](../guides/surfaces/native-slabs.md).
It accepts cross-block pairs, anchors, reference penalties and sparse
stencils. The alternative tiled workflow supports joint refinement with
`refine: true` on grids within its limits. A completed join may still fail
the [global check](../guides/field/native-stream-verify.md).

Run `scroll verify --output
batch --chunk 32` on a compatible batch. Exit 4 reports a field outside
the specified tolerance. For a single solve use `verify --output run
--chunk 32` to bound the residual calculation by windows.

[Turn extraction](../guides/surfaces/native-turn.md) unwraps a calibrated field before
meshing. [Sheet batches](../guides/surfaces/native-sheets.md) can reuse the same field over
several consecutive turns.

For a solve, add `fixed` with NaNs at free nodes, integer `pairs` with
`pair_weight`, or both `reference` and `reference_weight`. A `constraints`
NPZ requires `nodes`, `coefficients`, `shape_zyx`, `weights`, `targets`
and `groups`. For lower bounds use `lower` with `nodes`, `coefficients`,
`weights` and `targets` under the relations method. Native recipes accept
an additional `indptr_v1` in either archive for [CSR stencils](../ref/native-solve.md#inputs).
Omit it for rectangular stencils. Historical recipes require rectangular stencils.

Instead of a constraint file, supply `fibres` with an [AFV v1](../guides/field/native-afv.md)
path in `afv`, optional `geometry`, `source`, `max_pairs` and `weight`.
With winding predictions, phase cuts default to enabled. Add `embedding`
or `feather` to the corresponding prediction, and configure
`winding_cuts`, `cut_phase_turns` and `cut_min_cosine` under `fibres`.

For [Qual](../guides/field/native-qual-workflow.md), supply V/H probabilities in
`fibres.qual`. Select `layout` of `2ZYX` (default) or `ZYX2`. Use
`downsample` 2 or 4. Before tracing, the workflow masks both channels
on the source grid.

Use `fibres.support` for an explicit boolean source
mask. Otherwise the workflow uses observation support. On a single grid,
the workflow excludes rows with unsupported contributing corners. With
`map_grid`, it clips source-supported fibres in physical coordinates.

## Solve, stop and resume

* The default `solver.mode` is `resident`. [PCG](../ref/native-solve.md) runs
  in CPU FP64 with Jacobi, `rtol` 1e-8 and `maxiter` 4000 by default.
  The CPU also supports FP32 Jacobi, FP64 AMG, geometric, spectral
  and automatic preconditioning, Schwarz, robust grouped relations and
  an optional `field_atol` certificate. Method-specific restrictions are
  checked. A failed residual or certificate prevents field publication.
* The `session` mode writes WFROWS1 and uses the checkpoint engine for
  CPU FP64. Its relative tolerance is fixed at 1e-12. Select `spill_rows`
  for paged rows and solver vectors. `block_size` selects ordered
  multiplicative Schwarz with optional `workers` and `coarse_factor`.

    Supply an absolute `--iterations` budget, including zero for an initial
    checkpoint. The default budget is `maxiter`. Set the target from 0 to
    1,000,000. A target below the cursor fails.

    For additional steps,
    use a target above the cursor. AMG requires an unpartitioned,
    non-paged session. `wfrows --help` exposes the underlying
    lower-level commands.
* The prepared adapter also accepts a restricted, SHA-pinned
  `winding-field-run-v1` CPU recipe. It preserves declared grid units,
  rounds observations through FP32, requires a boolean mask and uses
  its original independent residual tolerance. The historical chunk,
  halo and sweep metadata do not select a new CPU schedule. It selects
  spill storage when the node or grid edge count exceeds resident limits.
  Unsupported advice, cache and execution settings are rejected.
* Use `--until prepare|field|mesh|flatten|render` with `run` or `resume` to limit new work.
  Select a stage from the plan. An earlier limit leaves later committed
  stages intact.

### Read a historical prepared recipe

Use `winding-field-run-v1` only to replay a compatible prepared input.
For new work, use the [native recipe](../ref/recipe.md).
Keep the original grid and pins. The [reader](../../engine/src/workflow/recipe.cpp) selects a CPU session.
Supply the `execution` object. The `solver` object is optional.

| Parameter | Values and units | Default or condition | Selection and effect |
| --- | --- | --- | --- |
| `schema` | `winding-field-run-v1` | Required | Select the historical reader. |
| `frame`, `calibration` | Nonblank strings | Required | Preserve the original frame and calibration. |
| `voxel_um`, `sheet_step` | Positive numbers | Required | Keep the voxel pitch in µm separate from the field change per sheet. |
| `grid` | Object with `shape_zyx`, `origin_xyz` and `spacing_xyz` | Required | Use the original dimensions, origin and positive spacings. |
| `observations` | Object with `target`, `weights` and `observed` | Required | Use finite targets `[Z,Y,X,3]` and positive weights `[Z,Y,X]`. The adapter rounds FP32 or FP64 inputs to FP32. Use a Boolean mask `[Z,Y,X]`. Keep at least two samples per axis. |
| `fixed`, `constraints` | File descriptors | Optional | Use original FP32 or FP64 fixed values and compatible constraint rows. |
| `source_identity` | Object | Optional | Retain the source record. It cannot replace the input digests. |
| `solver.device`, `solver.dtype` | `cpu`, `float64` respectively | Both fixed | Use this pair for the prepared session. |
| `solver.rtol` | At least `1e-12` and below 1 | `1e-5` | Preserve the historical verification tolerance. The session has its own tolerance. |
| `solver.maxiter` | Integer 0–1000000 | 4000 | Specify the iteration budget here. |
| `solver.preconditioner` | `jacobi` or `amg` | `jacobi` | Limit AMG to compatible resident problems with at most 8192 nodes. Use Jacobi for spill storage. |
| `solver.kernel`, `solver.nonconvergence_policy` | `eager`, `fail` respectively | Both fixed | Omit these keys or retain these exact values. |
| `execution.chunk`, `execution.sweeps` | Positive integers | Both required | Preserve the historical values. They do not set the session schedule. |
| `execution.halo` | Nonnegative integer | Required | If any dimension exceeds the chunk, use a positive halo. |
| `execution.read_workers` | 1 | 1 | The adapter rejects other team sizes. |
| `execution.cache_bytes`, `execution.constraint_cache_bytes`, `execution.prepared_cache_bytes`, `execution.reserve_bytes` | 0 bytes each | 0 | Omit the keys for a run without these reservations. |
| `execution.max_bytes` | `null` | Optional | Omit a numeric cap. |
| `execution.status_policy`, `execution.field_advice` | `all`, `false` respectively | Both fixed | The adapter rejects other policies. |

For each file, supply an object with `path` and `sha256`. Use the SHA-256 of the original input.
Above 65536 nodes or 131072 grid edges, the adapter selects spill storage.
Use [prepared limits](../ref/native.md) to assess the larger problem.

### Recover a workflow

Use a private workspace with reliable POSIX locks, fsync and atomic
renames that reject replacement. The workflow publishes `RUN.json` and
`PLAN.json` together. Each stage directory contains `data/`, `receipt.json`
and `COMMITTED`. One directory rename publishes these members together.

SHA-256 binds the executable, saved recipe, resolved paths, input contents
and stage ancestry. The checks detect accidental corruption. They do not
authenticate a writer.

The workflow hashes input and output files on up to eight threads.
When the process address space limit is at most 128 MiB or the limit
query fails, the calling thread hashes each file in order. This avoids
reserving extra stacks during preparation, resume and verification.

Both paths use the same SHA-256 and directory manifest order. A
resident run that reaches the field stage in the invocation that prepared
it reuses the constraint rows in memory. A resumed run, a persistent run
and a paged grid rebuild the rows from the sources. The field is the same
in each case.

1. To request a pause, create `STOP` in the output directory. The workflow
   checks for a stop before a new stage and at session callbacks.
2. Wait for the writer to exit. Keep the binary and initial inputs.
   Use `status` to check the stored plan and stage history.
3. Run `verify`. It reads the saved recipe from `RUN.json`, rechecks inputs
   and validates committed output. It reruns numerical checks for solved
   fields. If checks fail, keep the workspace for diagnosis.
4. For a valid pause, remove `STOP` if present. Use `resume` with the
   original output path. Resident execution restarts from the last
   committed stage. A session also saves numerical progress under `state/`.
   The session publishes generation zero and each completed Schwarz sweep.

    For PCG, it publishes at intervals of 32 steps and on a stop or final advance.
    After an abrupt stop, the session can repeat unpublished work.

The workflow holds an exclusive directory lock during stage updates.
`status` and `verify` use shared locks. A conflicting lock fails the call.
After an abrupt stop, ignore hidden staging directories. A gap in the
stage history blocks recovery. If initialization did not publish the
output path, start a new run after all writers stop.

### Interpret process results

Examine both the process exit code and the JSON result. The following
values apply to normal returns from the standalone workflow CLI.

| Command | Exit 0 | Other outcomes |
| --- | --- | --- |
| `run`, `resume` and stage commands | `COMPLETE` or `PAUSED` | Before you continue, examine `reason` and `last_stage`. |
| `status` | `COMPLETE` or `PAUSED` | `numerical_recheck` is false. |
| `verify` | `COMPLETE` | Exit 3 means `PAUSED`. |
| `scroll verify` | Global tolerance met on a merge or refinement | Exit 4 means the field failed the global check. |
| [`scroll verify --config`](../guides/field/native-sweeps.md#verify-a-sweep-workspace) | A sealed global sweep passed verification | Exit 3 means `PAUSED`. |
| `wfrows verify` | Converged | Exit 2 means unconverged. See [prepared rows](../ref/native.md). |

A command error returns 1 with a diagnostic on stderr. If the workflow
CLI catches SIGINT or SIGTERM and emits a result, it returns 128 plus
the signal number. After interruption, check durable progress before
retrying. [Workers](../ref/native-worker.md) report pauses separately. Physical
review remains unassessed.

## Surface, export and hardware

A level enables [mesh extraction](../guides/surfaces/native-mesh.md). The six-tetrahedron
interpolant can produce different connectivity from Lewiner.
Use `lscm` for the initial chart or `existing` for precomputed OBJ texture coordinates.
Use [`spiral`](../guides/surfaces/native-spiral.md) with an explicit axis and optional radius limits.

The default SLIM seed is LSCM. Other seeds include `mvc`, `tutte`, `pca`, `arap` and `existing` for an OBJ with UVs.

Use [`slim` or `cuda-slim`](../guides/surfaces/native-slim-cpu.md) for distortion refinement. Their receipts distinguish convergence from completion of
a fixed iteration budget. Examine the UV and coverage reports.

For a regular chart, supply `pitch_um` or the pair `width`, `height`.
If you omit both, the raster uses the smallest CT spacing or source spacing.
The `fibre-slim` route uses pitch even if you specify dimensions. It uses normals and an optional axis here.

Select `surface.extractor` equal to `surface-nets` for a smooth guide.
An active `surface.sheet_lock` also selects Surface Nets. This path loads the full field even with `slab_cells`.
Mesh shifts require a CT. Pixel refinement also requires `fibre-slim` and `pixel_lock`.

With CT,
[rendering](../ref/native-render.md) writes `render/data/tifxyz` with
signed offsets in `offsets_um`. Use [`sheets`](../guides/surfaces/native-sheets.md) for
multiple explicit levels. It solves or imports the field once and
stores a separate local field copy for each surface by default. With an
external field, set `surface.slab_cells` to share pinned arrays across
levels. The
[stdio MCP adapter](../ref/native-mcp.md) exposes 70 local CPU tools
across six families. These cover core workflow, diagnostics, scroll and
reconstruction, mesh and field utilities, geometry operations and
config-driven scientific operations.

For the optional CUDA field plugin, configure `-DWF_CUDA=ON`.
Set `WF_CUDA_LIBRARY` to the absolute canonical library path.

In resident mode, request one `solver.device` such as `cuda:0`. Use Jacobi in
FP32 or FP64, or geometric preconditioning in FP64.

cuDSS SLIM is a separate `-DWF_CUDSS=ON` build. Set `WF_SLIM_LIBRARY` to the
canonical path and `surface.cudss` to the matching SHA-256.
Alternatively, pin `WF_SURFACE_CUDA_LIBRARY` with `surface.surface_cuda`.
This plugin can also select GPU refinement for `slim`. For `cuda-slim`, cuDSS takes priority when both pins are present.

Examine the GPU backend in the receipt. GPU accuracy, memory and
performance require device tests. Use the [single-device smoke test](native-gpu.md)
for the CPU comparison and optional cuDSS check.

## Scope and remaining work

The resident array reader admits arrays up to the
[resident limit](../ref/native-arrays.md), which follows the usable memory.
Each XYZ vector needs three values. An in-memory session problem admits
up to 65,536 nodes and 131,072 rows. The spill profile admits up to 16,777,216 nodes
within its separate byte, row and term budgets.

See the
[storage limits](../ref/native.md#wfrows1). A session with AMG admits at most
8,192 nodes and 32,768 rows. Even with `spill_rows`, the ordinary `run`
path materializes observations and constraints in RAM during preparation.

Plain quadratic spill sessions with an implicit gauge now use
[strip verification and paged publication](../guides/field/native-stream-verify.md)
on resume. Use
[map_grid](../guides/models/native-resample.md) for calibrated maps with a different
pitch or origin. Examine [disk workflow](native-volume.md) memory limits
separately. Staging only the required Zarr chunks avoids hashing a
complete large scan. Before you plan a production volume, examine the limits
for each module.

The native worker uses a local queue. Remote scheduling, additional
model families, automatic multi-turn segmentation and seam repair remain
outside this workflow. The complete historical CLI and REST API, Web UI
services and release qualification suite still require separate work
or the historical stack.
Keep the previous integrated workflow available for comparisons and
existing runs. Do not reuse a workspace across versions or algorithms.
