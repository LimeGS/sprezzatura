# Standalone scientific workflow

This private C++20 product processes calibrated CT volumes or numerical
inputs on a local POSIX filesystem. It includes its own readers, numerical
operators, stage coordinator, command-line interface and local MCP server.
Reconstruction, verification and export run without an interpreter.
Only [infer](native-infer.md) and [infer-tiles](native-infer-tiles.md)
start an explicitly selected external model provider. Use the
[local worker](native-worker.md) for queued CPU jobs. The historical application, Web UI
services and release tooling are separate.

## Build and try a complete run

On Linux use a C++20 compiler, CMake 3.20+, OpenSSL 3 and zlib development
files. Install LP64 LAPACK for Qual, SQLite 3 for AFV and the runtime
libraries for Blosc and Zstandard for their Zarr codecs. The shell tests
use Bash, coreutils, findutils, awk, sed, grep, cmp, flock and mkfifo.
The standalone archive includes the needed component C++ sources and
notices. See [packaging](native-package.md).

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

This recipe uses the demo data. Save it beside `ct.npy`. Use a fresh
directory for each experiment. All lengths and sampling offsets in the
native schema are micrometres. Coordinates are XYZ and array indices are
ZYX. The origin is the position of the first sample.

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

For uniform isotropic sampling a short form is available.

```sh
dist/bin/sprezzatura field --source scan/ct.npy --voxel-um 1 \
    --sheet-step 1 --frame fixture --calibration synthetic --output direct
```

Use `--config` for anisotropy, nonzero origins, predictions, constraints
or sampling a second source. Relative paths are resolved against the
canonical recipe parent. The frame and calibration are mandatory.
`sheet_step` is the number of raw field units per turn. The selected
isovalue is expressed in raw field units.

## Select inputs and numerical policies

An [array](native-arrays.md) source is a path or an object containing
`path` and an optional lowercase `sha256`. For an NPZ member add `key`.
For a half-open NPY or Zarr v2 crop add `lo` and `hi` in storage order.
Set the physical origin to the first retained sample. The reader does
not infer a new origin. Use `inspect --source` for a shape and
`hash --source` for a digest. The default build is offline. An optional
`-DWF_CURL=ON` build with libcurl can [stage pinned public Zarr chunks](native-fetch.md)
using `fetch-zarr --config manifest.json --output cache --online`.

Select exactly one of the following routes. For a route other than
classical CT, add `ct` for sampling a surface. A different CT sampling
frame can supply `ct_grid.origin_xyz` and `ct_grid.spacing_xyz` in the same
physical coordinate system.

| Input | Interpretation |
| --- | --- |
| `ct` alone | [Classical observations](native-observations.md) with an optional numerical `threshold`, otherwise Otsu. |
| `observations` | `target` shaped ZYX×3 in XYZ order, positive `weights` and binary `observed`. |
| `winding` | Aligned `probability`, `normal` and `phase` arrays with optional `sign` equal to 1 or −1. Provide frozen predictions. |
| `winding_manifest` | [Historical winding_tiles.json](native-winding-import.md) with aligned NPZ files, optional AFV embeddings and explicit calibration. |
| `presence` | [Aligned probability maps](native-prediction.md) with `probability` and optional boolean `validity`. |
| `lasagna` | [Encoded maps](native-prediction.md) with `grad_mag`, `nx`, `ny`, `cos`, `validity`, `encode_scale` and `grad_mag_factor`. |
| `winding_tiles` | List of aligned predictions with a ZYX `lo` per tile. Synchronizes signs over overlaps. |
| `field` | Import a field with optional binary `mask`. An imported field has no solver convergence certificate. |
| `merge` | [Merge tiles](native-tile-merge.md) with `tiles` containing `lo`, `field` and optional `mask`, plus `overlap`. Choose `join` from `overlap`, `coarse` with a `prior`, or `none`. |
| `mesh` | Read an indexed XYZ triangle OBJ. Select `surface.flattening` or use LSCM. |
| `tifxyz` | Resample a supported TIFXYZ grid in the supplied CT. |

Merged field values and proposed levels use the raw field unit. Affine
corrections, seam errors and phase offsets in the receipt use turns.
Use `phase_weights` in the merge object for circular phase calibration.
The command `scroll merge` requires an explicit tile list.
Use [scroll plan and scroll tiles](native-scroll.md) for automatic
partitioning and restartable processing. [Scroll run](native-volume.md)
combines [blockwise preparation](native-prepare-grid.md), constrained
[global sweeps](native-sweeps.md) and [slab extraction](native-slabs.md).
It accepts cross-block pairs, anchors, reference penalties and sparse
stencils. The alternative tiled workflow supports joint refinement with
`refine: true` on grids within its limits. A completed join may still fail
the [global check](native-stream-verify.md). Run `scroll verify --output
batch --chunk 32` on a compatible batch. Exit 4 reports a field outside
the specified tolerance. For a single solve use `verify --output run
--chunk 32` to bound the residual calculation by windows.

[Turn extraction](native-turn.md) unwraps a calibrated field before
meshing. [Sheet batches](native-sheets.md) can reuse the same field over
several consecutive turns.

For a solve, add `fixed` with NaNs at free nodes, integer `pairs` with
`pair_weight`, or both `reference` and `reference_weight`. A `constraints`
NPZ has exactly `nodes`, `coefficients`, `shape_zyx`, `weights`, `targets`
and `groups`. The file interface uses rectangular stencils. The SDK
also accepts CSR. For lower bounds use `lower` with `nodes`,
`coefficients`, `weights` and `targets` under the relations method.

Instead of a constraint file, supply `fibres` with an [AFV v1](native-afv.md)
path in `afv`, optional `geometry`, `source`, `max_pairs` and `weight`.
With winding predictions, phase cuts default to enabled. Add `embedding`
or `feather` to the corresponding prediction, and configure
`winding_cuts`, `cut_phase_turns` and `cut_min_cosine` under `fibres`.
For [Qual](native-qual-workflow.md) use `fibres.qual` for V/H
probabilities shaped 2×Z×Y×X with `downsample` 2 or 4. The workflow masks
both channels before tracing and excludes rows with unsupported corners.

## Solve, stop and resume

* The default `solver.mode` is `resident`. [PCG](native-solve.md) runs
  in CPU FP64 with Jacobi. The CPU also supports FP32 Jacobi, FP64 AMG
  and spectral preconditioning, Schwarz, robust grouped relations and
  an optional `field_atol` certificate. Method-specific restrictions are
  checked. A failed residual or certificate prevents publication.
* The `session` mode writes WFROWS1 and uses the checkpoint engine for
  CPU FP64. Its relative tolerance is fixed at 1e-12. Select `spill_rows`
  for paged rows and solver vectors. `block_size` selects ordered
  multiplicative Schwarz with optional `workers` and `coarse_factor`.
  Supply an absolute `--iterations` budget, including zero for an initial
  checkpoint. A later budget can extend the run. AMG requires an
  unpartitioned, non-paged session. `wfrows --help` exposes the underlying
  lower-level commands.
* The prepared adapter also accepts a restricted, SHA-pinned
  `winding-field-run-v1` CPU recipe. It preserves declared grid units,
  rounds observations through FP32, requires a boolean mask and uses
  its original independent residual tolerance. The historical chunk,
  halo and sweep metadata do not select a new CPU schedule. It selects
  spill storage when the node or grid edge count exceeds resident limits.
  Unsupported advice, cache and execution settings are rejected.
* Use `--until prepare|field|mesh|flatten|render` to stop after a selected
  stage. The stage must exist in the plan. Creating `STOP` in the output
  directory pauses at a stage boundary or a session callback. Remove it
  before resuming. Resident work can restart from the last committed
  stage. Only the session persists numerical iterations.
* The output holds `RUN.json` and `PLAN.json`. Each stage is an atomic
  directory with `data/`, `receipt.json` and `COMMITTED`. Keep the same
  binary and original inputs for resume. The executable, recipe, resolved
  paths, file contents and stage ancestry are bound by SHA-256. The
  checks detect accidental corruption. They do not authenticate an
  untrusted writer. Use a private workspace with reliable POSIX locks,
  fsync and atomic renames.
* `status` checks stored history. `verify` also reopens the input recipe,
  reruns numerical checks for solved fields and validates stored output.
  A pause returns structured progress. Verification exits 3 when incomplete,
  1 for errors and 0 on completion. Physical review remains unassessed.

## Surface, export and hardware

A level enables [mesh extraction](native-mesh.md). The six-tetrahedron
interpolant can produce different connectivity from Lewiner. Choose
`lscm`, [`slim` or `cuda-slim`](native-slim-cpu.md), `existing` for
precomputed OBJ texture coordinates, or [`spiral`](native-spiral.md)
with an explicit axis and radial range. Both SLIM profiles start from
an LSCM seed. Their receipts distinguish convergence from completion of
a fixed iteration budget. Check the UV and coverage reports.

Specify `pitch_um` or the pair `width`, `height`. With CT,
[rendering](native-render.md) writes `render/data/tifxyz` with
signed offsets in `offsets_um`. Use [`sheets`](native-sheets.md) for
multiple explicit levels. It solves or imports the field once and
stores a separate local field copy for each surface by default. With an
external field, set `surface.slab_cells` to share pinned arrays across
levels. The
[stdio MCP adapter](native-mcp.md) exposes six local CPU tools.

For the optional CUDA field plugin configure `-DWF_CUDA=ON`, set
`WF_CUDA_LIBRARY` to the absolute canonical library path and request
`solver.device` such as `cuda:0` with Jacobi and resident mode. cuDSS
SLIM is a separate `-DWF_CUDSS=ON` build. Set `WF_SLIM_LIBRARY` to the
canonical path and `surface.cudss` to the matching SHA-256. An explicit
GPU request fails if the backend cannot run. GPU accuracy, memory and
performance require device tests. Use the [single-device smoke test](native-gpu.md)
for the CPU comparison and optional cuDSS check.

## Scope and remaining work

Each resident array holds at most 67,108,864 values. Each XYZ vector
needs three values. An in-memory session problem admits up to 65,536
nodes and 131,072 rows. The spill profile admits up to 16,777,216 nodes
within its separate byte, row and term budgets. The ordinary `run` path
materializes observations and constraints in RAM. Use
[map_grid](native-resample.md) for calibrated maps with a different
pitch or origin. Check [disk workflow](native-volume.md) memory limits
separately. Staging only the
required Zarr chunks avoids hashing a complete large scan. Check
module-specific limits before planning a production volume.

The native worker uses a local queue. Remote scheduling, additional
model families, automatic multi-turn segmentation and seam repair, the complete
historical command and REST surface, Web UI services and the release
qualification suite still require separate work or the historical stack.
Keep the previous integrated workflow available for comparisons and
existing runs. Never reuse a workspace across versions or algorithms.
