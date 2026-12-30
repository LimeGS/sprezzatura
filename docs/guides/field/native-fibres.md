# Fibre presence and tracing in one stream

`sprezzatura fibres` predicts fibre presence and traces the fibres
in one run. The default tracer is the [ridge graph](native-ridge.md). The
worker measures fibre centers on its device and the coordinator links
them. Windows, nodes and curves stay in memory.

The run writes a fibre file and a receipt. The ridge path with nonempty pair lags also writes `pairs.bin`. Use it for a whole scan or for
a selection. For frozen probability maps on disk, use
[tiled inference](../models/native-infer-tiles.md) and the [Qual tracer](native-qual-workflow.md).

```sh
SPREZZATURA_NN_CHECKPOINT_SHA256="${FIBRE_PIN:?supply the trusted digest}" \
    sprezzatura fibres --config fibres.json --device cpu \
    --checkpoint /absolute/path/to/fibre-unet.pt --output fibres
```

The checkpoint must contain either a `fibre_unet` or `network_weights` tensor
group, and not both. The published
[Qual V2 checkpoint](native-networks.md#qual-v2) (`checkpoint_final.pth`,
SHA-256 `b8519a4ce4044c93ed98af0c278628fdcdfdd8808275b3c8becd7211f38b7967`) is
accepted when pinned through `SPREZZATURA_NN_CHECKPOINT_SHA256`. It has no
production qualification. Without `--provider`, the
command uses `SPREZZATURA_PROVIDER` if set to a nonempty value. Otherwise
it looks for the [native model worker](native-networks.md). If that worker
is missing, the command fails.

The command starts one [trusted worker](native-networks.md)
for each listed device. Each worker loads the pinned checkpoint once.
The output directory must not exist.

## Configure the stream

```json
{
  "schema": "sprezzatura-fibres-v1",
  "ct": {"path": "scan.zarr/0", "lo": [0, 0, 0], "hi": [14000, 7800, 7800]},
  "spacing_xyz": [7.91, 7.91, 7.91],
  "precision": "bf16", "batch": 4
}
```

`ct` is a path or an object with `path` and optional half-open ZYX bounds
`lo` and `hi`. Use a rank-three C-order uint8 NPY file or a supported Zarr v2/v3 array.
For a [cached remote source](native-winding.md#remote-ct-input), use a URL and cache directory. `spacing_xyz` gives the sample pitch in micrometres. The
[sheet lock](native-qual-workflow.md#lock-traces-to-a-sheet) reads its
distances in the same unit.

| Key | Default | Meaning |
| --- | --- | --- |
| `window` | 128 | Samples per window axis. A multiple of 64, from 64 to 512. |
| `border` | 16 | Samples discarded on each face. Use an even number from 0 to 96, less than half the window. `ridge` requires at least 8. |
| `batch` | 4 | Windows per request to one worker, from 1 to 64. |
| `precision` | `bf16` | Select BF16 or FP32 activation storage in the native worker with `bf16` or `fp32`. |
| `engine` | `eager` | Stream protocol setting: `eager` or `compile`. |
| `air` | 0 | A window whose samples are all at or below this value is not predicted. |
| `readers` | a quarter of the CPU budget, 1 to 8 | Threads that decode CT and cut windows. |
| `tracers` | remaining CPU budget, at least one | Threads that trace blocks. |
| `trace_block` | 256 | Nominal width of a trace block in tracing cells. |
| `trace_halo` | 16 | Tracing cells that each block reads beyond its own cells. |
| `tracer` | `ridge` | `ridge` links measured fibre centers. `qual` runs the pinned Qual tracer on the pooled lattice. |
| `pair_lags_um` | 250, 500, 1000, 2000 | Rising arc lengths of the [same-fibre pairs](native-ridge.md#write-same-fibre-pairs) of the tracer `ridge`. An empty list writes no pairs. |
| `sheet_lock` | `true` | Applies the sheet lock with its default options. With `ridge` it applies the ridge consensus cut only. |
| `source_check` | `true` | With `qual`: checks the fibre family of each segment on the unpooled probabilities also. |
| `sheet_spacing_um` | 105.6 | With `ridge`: distance between neighbouring sheets for the [consensus cut](native-ridge.md#trace-a-block). |
| `tracing` | Stream defaults | Optional `tracing-v1` object. The receipt records its active values. |

Each window keeps its core, `window - 2 * border` samples per axis. The
cores start at the first selected sample and step by one core. The last
window of an axis moves back and ends at the last tracing cell. It supplies
only the cells that no earlier core holds.

A border beyond the selection
mirrors the selection about its edge sample and does not repeat that
sample. The villa and fibrs predictors use the same window lattice and
the same padding. With the defaults a window is 128 samples wide and
keeps 96. One tracing cell holds two samples per axis.

The sum of `trace_block` and twice `trace_halo` is at most 640 cells.

## Configure the tracer

Copy `tracing` from the receipt to repeat the settings with the same tracer
and lock. For example, `{"schema":"tracing-v1","reach":2.6,"bridge_reach":0}`
changes the ridge link radius and disables bridging. Unknown and inactive
options in this object fail before the provider starts.

- `ridge` accepts the members of `RidgeOptions` in `wf/ridge.hpp`. Lengths
  are acquisition samples. A zero `bridge_reach` excludes the other
  `bridge_` keys. A zero offset limit requires an exact match.

    Such a
    match gives full confidence for that limit. The other limits still apply. Near an offset boundary, Ridge compares the squared
    projection with the squared limit before it rounds the displacement.
    The limit is `slope × distance + slack`.

    For links, distance is the
    absolute displacement projected on the fibre direction. For bridges,
    it is the Euclidean gap. The boundary comparison uses the represented
    endpoints and coefficients without first rounding the distance or
    limit to binary64. Equality is allowed.

    `kink_flank_um`, `kink_degrees` and `min_length_um`
    default to 69.12, 50 and 150. With the lock enabled, `consensus` defaults
    to true. `passes` defaults to 3 (0 to 64). Positive passes enable
    `radius`, `window`, `step`, `threshold` and `sustain` in sheet spacings,
    `cross_degrees`, `min_common`, `drop` in sample steps and `cut_min_length_um`.
- With `qual` and the lock enabled, use the `SheetLock` names in `wf/qual.hpp`
  for the normal and path rules. Lengths are tracing cells. `consensus` enables
  `radius_um`, `layer_um`, `shift_um`, `drop_length_um`, `sample_um`,
  `min_length_um`, `window_0_um`, `window_1_um`, `agreement` and `min_neighbours`.
- The stream limits counts to 65536 and real values to [0, 1000000].
  Active ridge cell widths, the consensus step and Qual normal filter
  widths must be at least 0.000001. Normal filter widths are at most 640
  cells. Qual consensus sampling requires at least 0.01 micrometres.
  The native tracer also checks each option's range.

`engine` and `requested_engine` record the protocol request. The native
provider uses the same implementation for `eager` and `compile`. The
receipt reports `effective_engine: "native"` when all workers confirm it
and exit cleanly. The coordinator gives each worker a separate stage
directory and reads only `timing-<pid>.json` for the process it launched.

Repeated device names still require separate reports. An extra file cannot
replace a missing report. A missing, linked or malformed report suppresses
`worker_stages` and gives `effective_engine: null`. A valid timing report
without an engine declaration also leaves `effective_engine` unknown.

## How the stream runs

Steps 3 and 5 below describe the tracer `qual`. With the tracer `ridge`
each worker returns the [ridge nodes](native-ridge.md#measure-the-nodes) of
each window instead of probabilities. The coordinator keeps the nodes with
the layer, and each block [links its nodes](native-ridge.md#trace-a-block).
The stream [joins the fibres](native-ridge.md#join-the-blocks) of
neighbouring blocks, so a fibre can be longer than one block.
A node takes 40 bytes, so the memory table below does not apply.

1. Reader threads decode one layer of windows at a time and decode the
   next layer in advance. An absent Zarr chunk yields zeros if the fill
   value is zero or null. Any other chunk error fails the run.
2. The coordinator skips air windows and sends the other windows to the
   workers in batches over a private socket. No window reaches the disk.
3. Each worker returns the vertical and the horizontal fibre probability
   of each core, pooled by two and scaled to uint8. The coordinator
   assembles these cores into layers of the tracing lattice. With
   `source_check` the worker also returns the unpooled uint8 probabilities.
   One store thread per worker packs them as run-length deflate streams
   and keeps them with the layer. The device does not wait for that work.
4. A row of trace blocks starts when its layers are complete. Tracer
   threads run while the workers predict later layers.
5. Each block reads its own cells and a halo, and traces them with
   `qual_lattice_curves`. With `source_check`, the tracer compares unpooled probabilities.
   It rejects a segment unless its family has the higher probability.

    The reference Qual tracer and the resident adapter use the same test.
    Each fibre point goes to the block that owns its tracing cell.
    The `qual` tracer splits a fibre in two at a block face.
    No fibre extends beyond one block.
6. The coordinator releases a layer when no pending block reads it.

The coordinator holds two CT slabs of `window` planes, the live layers of
the tracing lattice and the maps of the active blocks. The number of live
layers is at most the layer span of one block row plus three. With the
defaults that is 9 or 10 layers.

| Memory | Without `source_check` | With `source_check` |
| --- | --- | --- |
| One predicted window in a live layer, defaults | 0.22 MB | 0.22 MB and the packed core, at most 2.0 MB |
| One active block of 288 cells per axis | less than 0.7 GiB | about 0.4 GiB more |

A scan of 8,000 by 8,000 samples has about 7,000 windows per layer. Ten
live layers of such a scan with no air hold about 15 GB without the source
check. With it they hold at most 140 GB, divided by the packing ratio. On
synthetic maps with 6 percent noise the ratio was 2.2 to 2.8.

On
synthetic maps with saturated values it was 6 to 15. No output of the
real model supports a ratio. A smaller `trace_block` holds fewer layers.
The receipt reports `source_maps.plain_bytes` and `source_maps.held_bytes`
for the whole run, and the peak resident memory of the coordinator in
`peak_resident_bytes`.

## Read the result

`fibres.bin` starts with the eight bytes `SPZFIBR1`. Each record holds one
family byte (0 vertical, 1 horizontal), a little-endian uint32 point
count of at least two, then that many XYZ triples of little-endian FP32.
Coordinates are sample indices of the source array. An integer value is
the center of a sample. The order of records can change between runs.

`fibres.json` records the selection, options, device count, window counts,
fibre totals and SHA-256 digests of the recipe and the checkpoint. The
coordinator takes both digests before the first window.

| Field | Meaning |
| --- | --- |
| `block_counters` | Seeds and sheet lock cuts, summed over blocks. A halo cell counts in each block that reads it. `kinks` counts the kink cuts of the tracer `ridge`. |
| `absent_chunk_reads` | Reads of Zarr chunks that are absent and yield the fill value. |
| `worker_exit` | `clean`, or `failed after the last reply` if a worker failed while it closed. |
| `peak_resident_bytes` | Peak resident memory of the coordinator without the workers. |
| `source_maps` | Bytes of the unpooled probabilities of all predicted windows, plain and as held in memory. |
| `tracer` | The tracer of the run. |
| `ridge_nodes` | Nodes that the windows own, for the tracer `ridge`. `block_counters.seeds` counts the nodes that the blocks read. |
| `block_faces` | For the tracer `ridge`: `joined` counts the joins of two runs at a block face. `open_ends` counts the ends that found no run in the other block. |
| `pairs` | For the tracer `ridge`: the lags in micrometres and the number of pairs of each lag. `pairs_bytes` is the size of `pairs.bin`. |

The receipt records these times in seconds.

| Field | Meaning |
| --- | --- |
| `model_load_seconds` | From launch until each worker reports its weights. |
| `timing.wall_seconds` | From the first window to the last fibre. |
| `timing.read_seconds` | CT decoding, summed over layers. |
| `timing.worker_seconds` | Round trips to the workers, summed over workers. |
| `timing.trace_thread_seconds` | Block tracing, summed over tracer threads. |
| `worker_stages` | Workers, batches and the seconds of each worker stage, summed over workers. Present when each worker wrote its stage times. |
| `windows.per_second` | Predicted windows divided by the wall time. |

## Limits

* A stop request returns `STOPPED`. A stopped or failed run leaves no
  receipt and cannot resume. Start again in a new directory. A tracer
  thread finishes its current block before it stops.
* The coordinator sets no time limit for a worker that stays silent.
* Where the last window of an axis overlaps the previous core, the villa
  predictor averages both predictions. The stream keeps the earlier core.
* Windows start at the first selected sample. The tiled route anchors its
  cores at index zero of the source. Results at core faces can differ.
* On seven synthetic scenes, the `qual` tracer used one block as the reference.
  Blocks of 64 cells kept 95 to 97 percent of the reference fibre length.
  Blocks of 32 cells kept 90 to 93 percent. No trace changed
  sheet. No real scan supports this.
* A window other than 128 changes the statistics that the model normalizes
  with. No measurement of the effect on fibres exists.
* No measurement of BF16 against FP32 on sheet changes exists.
* The times in this guide come from CPU checks with a synthetic network.
  See [Paris4 fibre measurements](../models/fibre-quality.md) for separate
  hardware runs and their limits.
* The command writes no AFV database and no field constraint rows.

## Checks

`engine/tests/fibre_stream.cpp` runs the coordinator with a stand-in
worker. It checks separate worker reports, including one duplicate report
and one silent worker. A 45-degree bend tests lateral link limits, kink
cuts and pair weights against the static ridge functions. A track that
changes sheets tests whether consensus removes the pair across the cut.
The Qual fixture makes the acquisition and pooled maps disagree on one
family and compares all four `sheet_lock` and `source_check` combinations
with `qual_lattice_curves`.

The [synthetic integration fixture](../../../engine/tests/native_inference_chain.cpp)
checks the native stream. Published model comparisons remain historical.
[Contract C-SDK-019](../../specs/sdk.md#c-sdk-019-streamed-fibre-presence-and-tracing)
lists the requirements.

On Linux the default reader and tracer counts account for process affinity
and visible cgroup v2 CPU quotas. Set both counts to override the defaults.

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
