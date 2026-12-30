# Native whole-scroll winding-surface inference

`sprezzatura winding` infers the winding-surface model once for the whole scroll on the
window grid supplied in
`<plan>/winding-surface/PLAN.json`. It replaces the per-tile inference, where each field
tile inferred its own overlapping CT-resolution windows and stored about 550 MB per window.

```
SPREZZATURA_NN_CHECKPOINT_SHA256="${SURFACE_PIN:?}" \
    sprezzatura winding --config WINDING.json --checkpoint winding_surface_model_v3.pt --device cpu --output PLAN_DIR
```

Use the [WSM v3 checkpoint and pin](native-networks.md#winding-surface-v3).
Leave `SPREZZATURA_NN_SURFACE_INPUT` unset. The native worker selects
`zscore_nonzero`. WSM v1 and v2 remain retired.

Without `--provider`, the
command uses `SPREZZATURA_PROVIDER` if set to a nonempty value. Otherwise
it looks for the [native model worker](native-networks.md). If that worker
is missing, the command fails.

`WINDING.json`:

| Key | Default | Meaning |
| --- | --- | --- |
| `schema` | required | `sprezzatura-winding-v1` |
| `ct` | required | Rank-three C-order uint8 NPY or supported Zarr v2/v3 at the plan's CT level with matching voxel indices |
| `batch` | plan `batch` | windows per worker request (1 to 64) |
| `readers` | half the CPU budget, 1 to 64 | CT read threads |
| `writers` | a quarter of the CPU budget, 1 to 16 | archive write threads |
| `engine` | plan `compile` | Stream protocol setting: `eager` or `compile` |
| `robust_sync` | `false` | When you synchronize signs, use radial coherence. |
| `fast_fsync` | `false` | Defer directory `fsync` until manifest publication. |
| `sparse_air` | `false` | For air windows, the command skips worker IPC and NPZ archives. It writes `"air": true` with an empty `"sha256"`. |

The `--output` directory must already contain `winding-surface/PLAN.json`.
Without a plan, use [reconstruction](native-reconstruct.md) with `--wsm` and `--until winding` to plan and run inference.

## Remote CT input

For cached remote Zarr, set `ct.url` and provide `cache_dir` in the object or at the top level.
The defaults are `online: false` and `max_cache_bytes: 0`.
Use at most one metadata digest. A metadata digest does not authenticate the data chunks.
Examine the [source options](../surfaces/native-sheet-extract.md#configuration-keys-sprezzatura-sheet-extract-v1) before you enable online access.

## Flow

1. The host takes an exclusive lease on the private local plan directory.
   It checks the run identity, CT bytes and worker device against each record in `tiles/<id>.json`.
   If the record identifies an archive, the host also checks that archive.
   Only matching windows are reusable.
2. Read threads decode the remaining windows in batches grouped by shape.
   A window contains air if all samples equal the plan's `invalid_value` or no sample exceeds `air_max`.
3. The host starts one worker per device.
   The native command is `sprezzatura-nn winding-surface DEVICE CHECKPOINT STAGE --stream RATIO SPACING INVALID BATCH ENGINE`.
   The worker reduces each window to field nodes.
   Each node has an oriented normal, phase, unsmoothed phase gradient, feather weights and an optional embedding.

    For air windows, the [native model worker](native-networks.md) skips inference.
    It writes zero prediction maps with the planned node shape and feather weights.
    Each worker reply contains one uncompressed NPZ archive per window.
    With `sparse_air: true`, the host bypasses the worker for air windows.

    It writes only the tile record with `"air": true` and an empty `"sha256"`.
    On resume, the host checks the decoded CT digest, `run_sha256`, device, air flag and empty archive digest.
    WSM v3 and v2 fixtures have no embedding.
    The native worker prefers the averaged `ema_model` weights of v2. It uses raw
    `model` weights only when the checkpoint contains no averaged tensors.

    If both
    groups are present, the worker checks matching parameter names and shapes in
    both directions, including optional biases. A mismatch fails before the first window.
4. Write threads publish each archive and its record atomically.
5. Synchronisation loads two grid layers at a time. Before publication, it checks each
   embedding's ZIP checksum, lattice, channel count and each value for finite FP32 range.

    All windows, including air, must agree on `sync.embedding_channels`. Zero means that
    each tile omits the embedding (and an all-air grid under `sparse_air` reports `0`). Otherwise AFV needs at least two channels.
    The core function `compute_overlap_coupling` measures signed agreement between neighbouring windows.

    The native algorithm estimates the Z2 signs with a spanning forest, spectral rounding and local flips.
    Some local conflicts can remain. Examine `sync.frustrated_edges`.
    With positive surface weight, the `radial_xy` rule selects one global sign.

    It uses radial flux about the weighted XY center of the samples.
    With zero weight, `sync.outward.applied` is false and the reason is
    `no surface`. An all-air grid gives no orientation. On a crop the
    center can be far from the scroll axis. Compare orientation against
    independent references.
6. The `winding-tiles-v1` manifest `winding_tiles.json` lists the tiles, `tile_signs` and the audit.
   [Large native plans](#large-native-plans) can instead store tiles and signs in separate pages.
   The native resident and disk importers select tiles by their intersection
   with the requested grid.

## Recovery and publication

Use immutable inputs for the duration of each call. Keep the provider environment fixed.
The run identity includes the SHA-256 of the executable or SDK and the digests of the provider, checkpoint and plan.
It records the source identity digest, CT shape, model, effective batch size, engine and device profiles.

A local source uses the resolved CT path. A remote source uses the canonical URL and metadata digest.
The plan fixes the window grid, CT spacing, origin, frame, reduction and air rules.
Each version 2 record binds the window ID, box, actual device and decoded CT bytes to that run.
The record includes the NPZ digest when an archive exists. Unidentified legacy records do not qualify.

- An interrupted run has no manifest. The host replaces each unmatched window and
  recomputes signs across the entire grid. A changed CT sample affects each containing window.
- A malformed reply can match its recorded digest. When synchronisation rejects one,
  it removes that window's reuse record from the unpublished grid. Conflicting embedding
  layouts invalidate all reuse records because the host cannot tell which layout is correct.
  The archives remain available for inspection until the retry replaces them.
- The host saves `winding_receipt.json` before the final atomic rename of `winding_tiles.json`.
  The receipt contains the run identity, SHA-256 of the ordered concatenated record digests
  and SHA-256 of the exact manifest bytes.
- A published grid is immutable. When you reopen it, the command reads the requested CT windows.
  It checks the archives and calculates the signs again.

    Before it reports `READY`, it compares the receipt and manifest.
    This costs I/O but does not run the model. A legacy publication without the receipt fails.
    Keep old outputs for review. Use a new plan directory for changed inputs, changed software
    or a damaged publication. Regenerate dependent field products under that new identity.

Archived `winding-python-receipt-v2` records belong to the retired CLI.
Keep them with the initial workspace. Use a new plan for native execution.

The host checks the provider executable digest and the identity reply separately.
A compiled worker declares support by retaining the schema string in its binary.
The native worker reports its effective precision, layout, input scale and backend.
The command summary separates `requested_engine` (`eager` or `compile`)
from `effective_engine` (`native` for the native worker, `null` without
an identity reply). The receipt retains the request in `identity.engine`
and the implementation in `identity.runtime.devices[device].engine`.
A device that echoes a different `requested_engine` or reports a precision
profile digest without a selected profile stops inference.

A script can declare `# sprezzatura-winding-identity-v1` in its
first 512 bytes. The host runs that provider with `--winding-identity ENGINE DEVICE...`
before any inference. It reads a little-endian uint32 byte count and up to 65536 bytes
of UTF-8 JSON on the private socket. The reply has schema `sprezzatura-winding-identity-v1`,
a lowercase `implementation_sha256` and a `devices` map giving `precision` and `engine`
for each device. The former Python provider is retired. A compatible external
provider without that declaration can predict once.

The result reports `reusable: false`. An interrupted run with that provider repeats all windows.

When a device reports a `profile_sha256`, the host appends that digest after `ENGINE`.
The native worker checks the actual profile before it loads the checkpoint.
A mismatch stops inference. Keep the provider environment immutable during the run.

## Wire protocol

The request starts with `B` and a little-endian uint32 count.
Each window contains four uint32 values (Z, Y, X, flags) and the uint8 CT.
Flag 1 indicates air. The reply starts with `Y`. Each window then has a uint64 length and the NPZ.

After it loads the weights, the worker sends `R` once. `stream_worker.hpp` holds the socket
transport and the bounded channel shared with `sprezzatura fibres`.

## Limits

- Resident field grids and [disk preparation](native-prepare-grid.md) import
  global manifests. Both skip tiles outside the grid and crop the rest.
  Both use stored gradients, feather weights and signs without another synchronisation.
  Each retained archive still needs to fit in memory during decoding.
  AFV winding cuts read the cropped probability, phase, embedding and feather
  but ignore the signs.
- Several disconnected components are turned outward together, not one by one.
- Keep the CT grid, level and calibration identical to those in the plan.
- See [verification and limits](../../migration/STATUS.md#verification-and-limits)
  for the tested GPU profiles. Physical sheet identity requires a separate review.

## CT concurrency

The native reader uses a persistent pool across batches. It keeps the plan order
and the requested batch size. Explicit reader and writer counts override the CPU
defaults. On Linux the defaults use process affinity and visible cgroup v2 CPU
quotas. The read queue uses up to twice the worker count plus one batch.

An eighth of observed available memory limits lookahead, with a one-batch
minimum. This estimate covers queued input bytes only. Allow additional space
for workers, active and ready batches, decode buffers, archives and sign sync.
Without a memory reading the pool prepares one batch at a time.

For new inference work, the result reports `readers`, `writers` and
`read_ahead_batches`. While the producer issues work, it checks the available
memory each second. Pressure reduces new submissions while scheduled reads drain.
Two successive samples with headroom allow one additional batch.

The result
records `read_ahead_peak` and `read_ahead_changes`. The read timer measures submission and wait time on
the producer. Decoding can overlap network execution.

## Explicit CUDA discovery

Pass `--device auto` to use the visible Linux CUDA devices, including mixed
capacities. Workers take the next available request from a shared queue.
Use a common supported precision. Winding rejects conflicting precision or
engine reports. Probe errors and missing devices stop automatic selection.

The native CUDA worker starts with one window. It measures free VRAM,
allocator peaks and elapsed time per input shape. It tests larger microbatches
up to the configured `batch` limit and backs off under pressure or lower
throughput. A failed CUDA pool allocation retries a smaller group. Failure at
one window stops the worker. This policy preserves the requested precision.

For fixed batches set `SPREZZATURA_NN_ADAPTIVE=0`. With a manual CUDA list,
set it to `1` to enable tuning. A custom provider controls its own batches.
When you resume, keep the initial device list.

Run `sprezzatura resources inspect --json` to read the host CPU estimate,
available host bytes (null if unknown), probe status and visible GPU capacities.
The command does not allocate model weights or start a solve.

## Large native plans

The native command reads a legacy PLAN.json over 16 MiB (up to 256 MiB)
one window object at a time. Use the literal top-level key `"windows"`.
Each record and the remaining metadata must meet the normal JSON bounds.
The general JSON reader still rejects files over 16 MiB.

For explicit paging use schema `winding-surface-scroll-paged-v1`.
Replace `windows` with `count` and `pages`. Each element of `pages` is
the lowercase SHA-256 of the exact bytes of `windows-N.json` next to
PLAN.json. N starts at zero.

Each file holds an array of 2048 windows
except for the last file which holds the remainder. The limit is 1048576
windows. The engine still holds window coordinates and the sign graph in RAM.

Paged input, oversized legacy plans and grids over 16384 windows publish
`winding-tiles-paged-v1`. The global signs are solved across page boundaries.
The root has `count` and `pages` instead of `tiles` and `tile_signs`.

Each `signed-tiles-N.json` holds an array of [tile, sign] pairs in plan
order. Keep these files with the manifest. Native field import checks each
page digest. Grid preparation accepts up to 450000 globally signed paged
tiles after cropping. The original limit of 65536 remains for other inputs.

The restricted service worker and external readers need separate support for
paged manifests. Use the native local workflow. Use a new directory for a
new binary or format. Do not replace an active or sealed plan.

## Read a winding manifest

Use this table to diagnose an import. Keep the original files and their digests.
The [reader](../../../engine/src/workflow/winding_import.cpp) requires coverage of the source grid.
Without global signs, each tile must fit inside the grid.
With global signs, the reader skips external tiles and crops partial tiles.

| Parameter | Values and units | Default or condition | Selection and effect |
| --- | --- | --- | --- |
| `schema` | `winding-tiles-v1` or `winding-tiles-paged-v1` | Required | Use the format that the producer wrote. |
| `frame` | String | Required | Match the frame in the recipe. |
| `voxel_um` | Positive number in µm | Required | Preserve the scan pitch. |
| `spacing_xyz` | Three positive numbers | Required | Match the source spacing on each axis within a relative tolerance of `1e-12`. |
| `model`, `sync` | String and object respectively | Optional | Keep the model identity and synchronization record. |
| `checkpoint_sha256`, `ct_sha256` | 64 lowercase hex digits each | Optional | Identify the checkpoint and the CT source. |
| `tiles` | Array of tile objects | Required for a single file | Keep the original order. |
| `tile_signs` | One number per tile, 1 or −1 | Optional for a single file | Supply the global signs for sparse air tiles or a crop of a larger grid. |
| `count` | Integer 1–1048576 | Required for pages | Count all tiles before the crop. |
| `pages` | Ordered list of SHA-256 strings | Required for pages | Use one digest per [page](../../../engine/src/workflow/winding_pages.hpp). Limit each file to 16 MiB. |
| `id` in a tile | Nonblank string | Required | Use a distinct ID for each tile. |
| `origin_xyz` in a tile | Three coordinates | Required | Align to the source grid within `1e-8` of a grid interval. |
| `shape_zyx` in a tile | Three integers of at least 2 | Required | Record full dimensions before the crop. |
| `spacing_xyz` in a tile | Three positive spacings | Optional | Match the same source grid. |
| `air` in a tile | Boolean | `false` | Use true only for sparse air with global signs. |
| `path`, `sha256` in a tile | Strings | Required for all air tiles and for data tiles in the grid | For data, use a relative NPZ path without links or `..`. Match the file digest. For air, supply a path string and an empty digest. The reader does not open that path. |

Each data tile needs `surface_prob` or `band_p`, `normal_xyz` or `normal`, and `phase`.
The `embedding` member is optional. A tile with `grad_phi_xyz` also needs `feather`.
Global signs require `grad_phi_xyz` for each data tile in the grid.
