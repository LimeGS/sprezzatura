# Fibre presence and tracing in one stream

`sprezzatura fibres` predicts Qual V2 fibre presence and traces the fibres
in one run. Windows, pooled probabilities and curves stay in memory. The
run writes one fibre file and one receipt. Use it for a whole scan or for
a selection. For frozen probability maps on disk, use
[tiled inference](native-infer-tiles.md) and the [Qual tracer](native-qual-workflow.md).

```sh
sprezzatura fibres --config fibres.json --device cuda:0,cuda:1 \
    --provider /absolute/path/to/providers/pytorch/sprezzatura-ai \
    --checkpoint /absolute/path/to/qual-v2.pt --output fibres
```

The command starts one [trusted worker](../providers/pytorch/README.md#streamed-qual-v2-presence)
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
`lo` and `hi`. The source is a rank-three C-order uint8 NPY file or Zarr v2
array. `spacing_xyz` gives the sample pitch in micrometres. The
[sheet lock](native-qual-workflow.md#lock-traces-to-a-sheet) reads its
distances in the same unit.

| Key | Default | Meaning |
| --- | --- | --- |
| `window` | 128 | Samples per window axis. A multiple of 64, from 64 to 512. |
| `border` | 16 | Samples that each window discards on every face. An even number. |
| `batch` | 4 | Windows per request to one worker, from 1 to 64. |
| `precision` | `bf16` | `bf16` runs the network under BF16 autocast. `fp32` does not. |
| `engine` | `eager` | `compile` applies `torch.compile` and keeps one batch shape. |
| `air` | 0 | A window whose samples are all at or below this value is not predicted. |
| `readers` | a quarter of the threads, 2 to 8 | Threads that decode CT and cut windows. |
| `tracers` | the other threads | Threads that trace blocks. |
| `trace_block` | 256 | Nominal width of a trace block in tracing cells. |
| `trace_halo` | 16 | Tracing cells that each block reads beyond its own cells. |
| `sheet_lock` | `true` | Applies the sheet lock with its default options. |

Each window keeps its core, `window - 2 * border` samples per axis. The
cores partition the selection, starting at its first sample. A border
beyond the selection repeats the edge samples of the selection. With the
defaults a window is 128 samples wide and keeps 96. One tracing cell
holds two samples per axis.

## How the stream runs

1. Reader threads decode one layer of windows at a time and decode the
   next layer in advance. An absent Zarr chunk yields zeros if the fill
   value is zero or null.
2. The coordinator skips air windows and sends the other windows to the
   workers in batches over a private socket. No window reaches the disk.
3. Each worker returns the vertical and the horizontal fibre probability
   of each core, pooled by two and scaled to uint8. The coordinator
   assembles these cores into layers of the tracing lattice.
4. A row of trace blocks starts when its layers are complete. Tracer
   threads run while the workers predict later layers.
5. Each block reads its own cells and a halo, and traces them with
   `qual_lattice_curves`. Each fibre point goes to the block that owns its
   tracing cell. A fibre that crosses a block face becomes two fibres.
6. The coordinator releases a layer when no pending block reads it.

The coordinator holds two CT slabs of `window` planes, the live layers of
the tracing lattice and the lattices of the active blocks. On a synthetic
block of 288 cells per axis one tracer thread held less than 0.7 GiB.

## Read the result

`fibres.bin` starts with the eight bytes `SPZFIBR1`. Each record holds one
family byte (0 vertical, 1 horizontal), a little-endian uint32 point
count of at least two, then that many XYZ triples of little-endian FP32.
Coordinates are sample indices of the source array. An integer value is
the centre of a sample. The order of records can change between runs.

`fibres.json` records the selection, options, device count, window counts,
fibre totals, sheet lock counters, SHA-256 digests of the recipe and the
checkpoint, and these times in seconds.

| Field | Meaning |
| --- | --- |
| `model_load_seconds` | From launch until each worker reports its weights. |
| `timing.wall_seconds` | From the first window to the last fibre. |
| `timing.read_seconds` | CT decoding, summed over layers. |
| `timing.worker_seconds` | Round trips to the workers, summed over workers. |
| `timing.trace_thread_seconds` | Block tracing, summed over tracer threads. |
| `windows.per_second` | Predicted windows divided by the wall time. |

## Limits

* A stop request returns `STOPPED`. A stopped or failed run leaves no
  receipt and cannot resume. Start again in a new directory.
* The blocks trace the pooled lattice only. The resident Qual adapter also
  checks each segment on the acquisition samples.
* Windows start at the first selected sample. The tiled route anchors its
  cores at index zero of the source. Results at core faces can differ.
* A window other than 128 changes the statistics that the model normalizes
  with. No measurement of the effect on fibres exists.
* No measurement of BF16 against FP32 on sheet changes exists.
* No GPU has run this command. The times in this guide come from CPU
  checks with a synthetic network and are not production measurements.
* The command writes no AFV database and no field constraint rows.

## Checks

`tests/native/fibre_stream.cpp` runs the coordinator with a stand-in
worker. `providers/pytorch/smoke.py` compares the stream worker with the
pinned adapter on CPU. [Contract C-SDK-019](specs/sdk.md#c-sdk-019-streamed-fibre-presence-and-tracing)
lists the requirements.
