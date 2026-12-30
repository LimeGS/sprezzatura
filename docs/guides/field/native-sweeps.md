# Global sweeps over a prepared grid

If a prepared gradient field exceeds the node capacity of one resident solve,
use `sprezzatura scroll solve`. The solver minimizes one global
quadratic objective by multiplicative Schwarz sweeps in ZYX order. Every
sweep reopens the saved FP64 field and measures the global residual.

## Example

Use a private local POSIX directory. Keep the inputs and executable
unchanged. Save this recipe as `global.json` alongside the prepared
arrays with matching shapes. The example shows the current solver defaults.

```json
{
  "schema": "sprezzatura-native-v1",
  "frame": "scan/level-0",
  "calibration": "physical turn gradients per micrometre",
  "sheet_step": 1,
  "grid": {
    "shape_zyx": [32, 48, 129],
    "spacing_xyz": [2, 3, 4],
    "origin_xyz": [0, 0, 0]
  },
  "observations": {
    "target": "target.npy",
    "weights": "weights.npy",
    "observed": "observed.npy"
  },
  "solver": {
    "method": "schwarz",
    "chunk": 32,
    "halo": 1,
    "rtol": 1e-8,
    "maxiter": 32,
    "local_rtol": 1e-12,
    "local_maxiter": 4000
  }
}
```

```sh
sprezzatura scroll solve --config global.json --output global-run --sweeps 0
sprezzatura scroll solve --config global.json --output global-run --sweeps 4
sprezzatura scroll solve --config global.json --output global-run --sweeps 32
```

`--sweeps` sets an **absolute** target and overrides `maxiter`.
Start with a new workspace. Sweep zero initializes the field from the
supplied seed or zero, imposes hard values and checks the result.

The current [solver](../../../engine/src/workflow/sweeps.cpp) rejects an explicit
target below the last committed sweep. It accepts `maxiter` and `--sweeps`
from 0 to 1,000,000 and `local_maxiter` from 1 to 1,000,000. Both
`rtol` and `local_rtol` lie strictly between 0 and 1. An optional positive
`robust_delta` enables iteratively reweighted Huber L2 weights on ungrouped
stencil and fibre rows at the start of each sweep (rejected on grouped
`constraints` archives).

An optional `min_normal_rate` in (0, 0.9] adds quadratic-hinge monotonicity rows.
The solver considers adjacent supported nodes when at least one node lies in the core.
It skips pairs with two fixed nodes or a zero mean target vector.
The absolute component along the pair axis must reach half the magnitude of the mean target vector.

The threshold equals `min_normal_rate` times the absolute component times the grid spacing along that axis.
The solver measures the field step in the direction of that component.
The row weight is four times the mean weight of the two nodes.

The solver skips the pair if the row weight is nonpositive or the step reaches or exceeds the threshold.
Otherwise, it adds a row with the threshold as its target.
The receipt records `min_normal_rate` only when the
value is set. This term cannot reverse strong contaminated rows. It penalizes weak foldback between sheets.
Examine the field for remaining reversals.

The solver stops early when the saved solution passes. A `PAUSED` receipt
indicates an incomplete solve. Increase the target to continue. A local
preconditioned conjugate gradient (PCG) failure aborts the current sweep
without publishing it.

Its message names the window origin and the CPU or
CUDA lane. A file named
`STOP` under the output directory requests a pause between blocks. Remove
it to continue from the last complete sweep.

## Verify a sweep workspace

Use the original prepared recipe, executable and inputs. For example, after
the commands above, run

```sh
sprezzatura scroll verify --config global.json --output global-run
```

For a grid from `scroll prepare`, supply its `complete/solve.json` file.
For `scroll run` with raw input, use `--config volume/prepare/complete/solve.json`
and `--output volume/solve`. For a volume with prepared observations,
supply the original prepared source recipe. The audit checks the sweep
workspace and its input arrays. It does not check upstream preparation
or downstream surface products.

The verifier acquires a shared lock. It checks the recipe, executable,
input identities, receipt chain and retained field hashes. It reopens the
latest committed FP64 field and recomputes the global residual and anchor
error with the original chunk size. It requires the entire recomputed
report to agree with the latest receipt. The audit uses the same scratch
space and device requirements as a restart. It never advances the solver,
removes staging files or publishes a completion seal.

| Exit | Decision | Next action |
| --- | --- | --- |
| 0 | `COMPLETE`, globally converged, matching `complete/receipt.json` | Read `field` from the verified JSON relative to the sweep workspace. |
| 3 | `PAUSED`, a valid checkpoint with no global convergence | Resume the paused solve. Use the product only after verification reports `COMPLETE`. |
| 1 | Missing data, a changed input, inconsistent evidence or another error | Examine diagnostics and keep the workspace for investigation. |

The field can be `sweep-0/field.npy` or any earlier generation than
the requested sweep budget. A converged field without a seal fails the
audit. A subsequent matching solve can verify and seal an interrupted
publication. The [merge audit](native-stream-verify.md) omits `--config`
and accepts `--chunk`. Do not combine these two options.

## Parallel windows and CUDA

Keep `solver.device` at `"cpu"` for the default. To run independent windows
in parallel on CPU, set `solver.workers` to an integer from 1 through 8.

For CUDA, set `WF_CUDA_LIBRARY` to the canonical absolute path of the
trusted solver library. Omit `workers`. Set `solver.device` to `"cuda:0"`
or a list such as `["cuda:0","cuda:1"]`.

Use at most eight distinct visible
ordinals. The engine probes each device. It binds the library hash, ordered device
UUIDs, compute capabilities, CUDA runtime and driver API versions to the
run. The driver API version identifies compatibility, not a driver patch.

Use a matching build of the CUDA library with `wf_cuda_get_identity_v1`.
On Linux the solver checks the loaded library against its device and inode
using `/proc/self/maps`. After you replace the library, start the process again.

The receipt records `cuda_graph`. When you resume resident Jacobi sweeps,
keep the same `WF_CUDA_PCG_GRAPH` value. Start a new workspace for CUDA
checkpoints created before this profile was recorded.
A changed device assignment requires a new workspace. A failed probe or solve stops the run. Global verification uses CPU FP64.

With several lanes and local observations, the coordinator groups cores
by `4*z + 2*y + x` in chunk coordinates. The one-node halos of cores in
one group cannot read a core that another lane writes in the same group.
Earlier ZYX neighbours have smaller group numbers. The coordinator publishes
each batch in a fixed order.

Allow one solver workspace per lane. Pairs
or sparse rows can cross the halo. They select serial ZYX updates and rotate
through the selected devices. The receipt records the lanes and schedule
for a multi-lane run or a CUDA run. A small grid can leave devices idle.

## Objective and limits

The input uses the [native recipe](../../tutorials/native-workflow.md) with prepared
`observations` only. Paths are relative to the recipe. Each input may also
be a pinned object with `path` and `sha256`. The solver reads crops from
whole numeric [NPY and Zarr v2 arrays](../../ref/native-arrays.md).

The finite
target has shape ZYX × 3 and XYZ components in physical units. The target
already includes the sheet calibration. Weights are finite, strictly positive and have shape ZYX.

The binary ZYX support mask contributes to observed counts. Encode
uncertainty in the weights. All grid nodes participate in the equations.

The solver uses FP64 and a one-node halo. The default local
`solver.preconditioner` is `jacobi`. CPU windows also accept `auto`, `geometric`, `amg`
and `spectral` with the [field preconditioner limits](../../explanation/field-preconditioners.md).
Each spectral window needs one fixed node, exactly six fixed faces or
all nodes fixed. Interior and boundary windows can have different masks.

An unsupported mask stops that sweep and leaves the last checkpoint intact.
CUDA accepts Jacobi and FP64 geometric with resident window rows.
When parallel CPU windows use all available cores, set `WF_FIELD_THREADS=1`.
The receipt names a nondefault preconditioner.

The recipe supports the following optional entries alongside `observations`.

| Entry | Contract |
| --- | --- |
| `fixed` | ZYX array of exact hard values, with NaN for each free node. |
| `initial` | Finite ZYX warm start. Hard values override corresponding seed entries. |
| `reference`, `reference_weight` | Finite ZYX preferred values and a nonnegative penalty stored in a scalar NPY or matching ZYX array. Supply both together. |
| `pairs`, `pair_weight` | Integer array of shape [N,2] with flat C-order ZYX node IDs and a nonnegative scalar penalty in JSON. The default penalty is 3. |
| `constraints` | The [native constraint NPZ](../../tutorials/native-workflow.md) containing `nodes`, `coefficients`, `shape_zyx`, `weights`, `targets` and `groups`. Includes relative observations with an eliminated common offset per group. |
| `fibres` | An [AFV v1 file with optional long pairs](native-afv.md), [SPZPAIR1 rows](native-fibre-pairs.md) or a Qual probability map on the prepared grid. Select either `fibres` or `constraints`. |

For example, add the following fields to the example recipe when
`anchors.npy` and `fibre-pairs.npy` are available.

```json
{
  "fixed": "anchors.npy",
  "pairs": "fibre-pairs.npy",
  "pair_weight": 3.0
}
```

A point or penalty in the final window can anchor the entire field.
For a stencil crossing the crop, the solver shifts its target using the
latest exterior field samples. The residual check makes a separate
restriction using only exterior hard values for the reduced RHS. Every
member of a touching consensus group contributes to its mean, including
rows with no columns inside the crop. The solver checks absolute
responses on the full stencil archive before it selects a gauge.

Qual accepts two channels of finite probabilities in [0, 1]. For example,
`"fibres": {"qual":"qual.npy","layout":"ZYX2","support":"valid.npy"}`
uses an explicit boolean ZYX mask for tracing. By default the trace uses
`observations.observed`. In both cases each nonzero interpolation corner
must lie on an observed node. The default layout is `2ZYX`. The optional
positive `weight` defaults to 3 and `downsample` accepts 2 (default) or 4.

Each axis must contain at least twice the downsample factor and at most
16,777,216 nodes. Divide each axis length by the factor and round down.
The product of those three lengths must be at most 715,827,882 pooled
cells. The signed kernel offsets include three coverage channels.

The solver reads probabilities and masks in blocks of up to 32³ nodes.
It checks both channels even on masked nodes and the incomplete upper
fringe. It pools only complete cells and keeps the global seed order,
coverage and LAPACK fit. Traces can cross block boundaries. A trace
without supported fibres contributes no rows.

The disk tracer stores the pooled channels, directions, presence,
centrality and coverage in private scratch files beside the constraint
pages. Allow up to 10 bytes per pooled cell and 8 bytes per seed in
the larger family on disk. Use a disk-backed workspace. A RAM file
system can consume the same amount of memory as these files.

Each channel caches eight 32³ tiles. A trace updates the coverage tiles
that overlap its three-cell neighbourhood. The tracer sorts up to
262,144 seed keys at a time. A larger family uses a merge with 128 keys
per run in memory. The order is descending priority, descending
centrality and ascending global ZYX index. Allow additional memory for
temporary tensors, trace buffers, LAPACK and decoded source chunks.

The solver writes up to 4,096 rows per page to one private scratch file.
Allow 256 bytes per Qual row or 264 bytes per AFV or SPZPAIR1 row,
plus filesystem overhead. Each window loads the
pages that can touch it. A restart regenerates the pages from the
verified inputs.

This route consumes prepared gradients directly. Raw CT, model inputs,
nonquadratic objectives, lower bounds and surface generation require
separate operations.

A local solve freezes halo values at their latest field values, including
updates from earlier cores in the same sweep. Each solve writes only its
own core nodes. For translation-invariant objectives, each multi-block sweep
subtracts the value at the global first node to select a common zero
gauge. A single block fixes the first node directly. Hard anchors,
positive priors and absolute stencil observations suppress this shift.

The global verification counts each free node once, including nodes
outside the observed mask. With `robust_delta` active, verification applies hard anchors to the saved post-sweep field.
It uses that field to reweight ungrouped rows.
It forms the active right-hand side and evaluates the final residual with those weights.

`COMPLETE` requires all hard values to match
exactly and the residual norm to be no larger than `rtol` times the
reduced RHS norm. A zero RHS requires zero residual. For a nonzero seed
with zero RHS, the next sweep substitutes the exact homogeneous solution.

The receipt includes `implicit_gauge` and `max_anchor_error`, and records
`robust_delta` and `min_normal_rate` only when set.
This nominal FP64 check does not provide an interval error certificate
or physical review.

## Storage and recovery

Each `sweep-N` directory contains `field.npy` and `receipt.json`. Resolve
the returned `field` relative to the output directory. Receipts bind the
config bytes, absolute source paths, input hashes, executable identity,
field digest and previous receipt hash. Replaying the invocation verifies
the chain and recomputes the latest saved residual. A completed run also
has a matching `complete/receipt.json`. Keep the history unchanged.

The working set includes one expanded core, local PCG vectors, reader
buffers and decoded source chunks. The solver scans pair tables in
batches of 4,096 rows per window. By default, for more than 65,536 pairs with
positive weight, it first counts the local rows and entries. It then
reserves space for the local matrix. Duplicate rows keep their order
and weight. A dense window still needs RAM for each local row.

For explicit stencils, allow temporary disk space for all six uncompressed
NPY members beside the workspace. The solver checks the size and checksum
of each member. It reads pages of up to 4,096 rows and 65,536 slots.

If a row is wider, the page contains one complete row. The solver keeps
a small index of page bounds. It reads the pages that can touch the
current window and the pages with other members of the same groups.
It also checks the global gauge in batches of labels. Scattered rows
and interleaved groups can increase disk traffic.

By default, allow RAM for one page, the page index, and the local compressed sparse
row (CSR) matrix. The matrix includes all rows in each affected group.
A dense window or a group that spans the full domain can still require
substantial RAM. Keep the [NPZ limits](../../ref/native-arrays.md) in mind.

The solver unlinks its scratch files before it writes stencil data.
The OS reclaims the space when the last descriptor closes, including
after a hard stop. A restart rebuilds the pages from the verified inputs.
It leaves any `.constraints-*` directories from earlier versions untouched.

### Page the local rows

For dense windows set `"spill_rows": true` in `solver` before the first
run. The default is false. This experimental option accepts priors, pairs,
Qual, AFV and independent or grouped NPZ stencils. It applies to local PCG
and the global residual. A restart regenerates these pages from the
verified inputs and the last committed field.

Each window writes its local rows and both target vectors to a private
file beside the workspace. On a 64-bit system, allow 40 bytes per row,
16 bytes per term and 24 bytes per page. The solver ends a page after
4,096 rows or when its term count reaches 65,536. A row stays intact.

Each matrix product reads the rows in source order. For consensus rows,
a first pass calculates weighted means. A second pass accumulates the
centered product. Both passes include exterior-only group members.

The diagonal correction processes consecutive groups in batches of at most 4,096 labels.
A second limit applies to the number of distinct group-column entries per batch.
That limit is the larger of 65,536 and the number of crop nodes.

Allow RAM for the largest page, the page index, crop vectors and metadata
proportional to the number of touching groups. This includes the label map,
group masses, means and local gauge bounds. AMG streams the local rows
during setup but retains the sparse matrix, group projections and hierarchy
in RAM. Fill and group count can still dominate memory. The option gives
no fixed process memory limit.

A CUDA request with `spill_rows` selects the hybrid
[CUDA replay entry point](../../ref/field-cuda.md#paged-schwarz-rows).
The GPU runs the grid product, PCG updates and reductions. The host
streams the sparse rows and transfers one input and one output crop per
product. The receipt records `spill_rows` and, for CUDA,
`"row_operator":"host-paged-fp64"`. A missing plugin entry point fails
before checkpoint creation.

### Reserve storage

Each target window can contain at most 67,108,864 scalar values.
The largest crop on each axis is at most the
smaller of that axis and `chunk + 2`. The limit applies independently
to any decoded Zarr chunk. Zarr directory integrity checks also track
the file inventory. The solver keeps the full field on disk.

Budget **8 × node count + 128 bytes per generation** on disk, including
generation zero, plus receipts and filesystem overhead. A new sweep
temporarily needs another generation. The writer locks the workspace
and synchronizes the data and receipt before it publishes each directory
atomically. A process killed before publication can leave a private
`.sweep-*` staging directory. The next invocation removes it under the
workspace lock and records a `stale_staging` warning in the event log.

Before each sweep, the solver checks that the output filesystem has room for one more generation.
If space is insufficient, the solver stops immediately and reports the required and available bytes.
On Linux it reserves each block of the new field with
`posix_fallocate`. Allow separate space for scratch files and receipts.

`--keep-sweeps K` keeps the latest K field files. Use K of at least one.

On restart the solver checks the history and the sweep target first.
It applies the retention limit before it reserves the next field, even
if the target is unchanged or the solve has converged. To reclaim space
after a disk error, repeat the solve with a smaller retention limit.
Reserve some space for markers, receipts and scratch files. Increasing
the limit cannot restore a field that a previous run removed.

For each older sweep the solver publishes and synchronizes a `PRUNED`
marker before it removes `field.npy`. The receipt chain still binds
each field digest. A missing field requires a valid marker. The latest
field must always be present and unmarked.

If both files remain after
an interruption, verification still checks the field. A subsequent
solve with the same retention limit finishes the removal. Verification
alone does not remove fields. Each repeat hashes all retained fields, so
long histories can involve significant I/O.

## Optional capacity probes

On Linux run `bash tests/scripts/native-qual-capacity.sh build` with a Release
build and 450 MiB of free temporary space on a file system that supports
sparse files. The first test traces a fibre through the corners of
several tiles on a 384 × 512 × 512 grid. The old pooled arrays needed
132 MiB before seed sorting. This test applies a 128 MiB address limit.

The second synthetic grid has
257 × 256 × 256 nodes. The FP32 probability channels alone require
128.5 MiB. With a 128 MiB virtual memory limit the CLI must trace 12,166
rows and verify all 576 windows. The starting field is stationary.

A separate trace increases the Z spacing to generate more than 1,048,576
rows under the same memory limit. It counts the rows but does not store them.
The probe compares both receipts after replay. It tests the global
check and scratch regeneration. It does not measure iterative throughput
or physical accuracy.

On Linux run `bash tests/scripts/native-capacity.sh build` from the source root
with a Release build and at least 520 MiB of free temporary space.
The script first solves one dense window with 524,288 pair rows under a
128 MiB virtual memory limit. It then checks a 524,288-row consensus
group with half its rows outside the crop. The CLI probes use the same limit.

The 192³ FP64 target alone is 162 MiB. The compressed constraint archive
adds 524,288 rows of 16 slots each. The two decoded slot tables alone need 128
MiB. Each row links two neighbors of equal value.

The solver writes the initial sweep, resumes, checks 216 windows, then
reopens the sealed result. The fixture
helper runs separately to generate the inputs and compare each output
voxel to the analytic unit cube. The gradient is localized to eight
nodes.

The second run uses an 8,192 × 16 × 48 grid and a 144 MiB target.
The initial field equals the Z coordinate. The test requires zero global
residual and checks the entire saved field. It checks the height of each
mesh vertex at levels 123.25 and 8,000.75, the mesh boundaries and face
counts, and both TIFXYZ products. It then compares the reports on replay.

These synthetic checks cover the memory limit and durable I/O.
Production convergence and runtime require separate measurements.

## Explicit CUDA discovery

Set `solver.device` to `"auto"` to select each visible Linux CUDA ordinal
with matching compute capability and total VRAM. Use an explicit list for
mixed hardware. Missing devices or probe errors stop automatic selection.
The existing backend and model requirements still apply. This mode does
not measure throughput, test free VRAM, or change the numerical method.
When you resume, keep the initial device list.

Run `sprezzatura resources inspect --json` to read the host CPU estimate,
available host bytes (null if unknown), probe status and visible GPU capacities.
The command does not allocate model weights or start a solve.
The limit is eight devices. Nonlocal rows still use serial updates.
