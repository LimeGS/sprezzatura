# Stage benchmark

`tools/bench.py` measures the throughput of the three heavy stages on one
machine in a few minutes. Run it on each setup and compare the `bench.json`
files. It scales each rate to a whole scroll.

| Stage | Command | Work | Rate |
| --- | --- | --- | --- |
| `fibres` | [`sprezzatura fibres`](native-fibres.md) | Presence and tracing on a crop of 1024 samples per axis, 1,331 windows and 8 trace blocks | Predicted windows per second and trace seconds per block |
| `winding` | [`sprezzatura winding`](native-winding.md) | Winding-surface inference on 4 by 4 by 4 windows of 192 samples and stride 128 | Windows per second |
| `coarse` | `sprezzatura field` | Prepare and resident PCG on a synthetic grid of 256 nodes per axis for 500 iterations | Node iterations per second |

## Run it

Build the C++ command and, for CUDA, the field libraries
([CUDA field solver](field-cuda.md)). Install the PyTorch provider of
[`providers/pytorch`](../providers/pytorch/README.md). Use a local copy of the
scan. The output directory must not exist.

```sh
python tools/bench.py --exe build/cuda/sprezzatura --output bench-$(hostname) \
    --ct /data/175A.zarr/0 --air-level /data/175A.zarr/4 --air 0 --spacing-um 7.91 \
    --provider "$PWD/providers/pytorch/sprezzatura-ai" --device cuda:0 \
    --fibres-checkpoint /weights/qual-v2.pth \
    --winding-checkpoint /weights/atlas_joint_192_v4_step9000.pt
```

Select stages with `--stages fibres,winding,coarse`. List several devices,
for example `--device cuda:0,cuda:1`, to measure two GPUs. Set
`WF_CUDA_CELL_ROWS=1` and `--coarse-dtype` to compare solver variants.
Use `--at Z,Y,X` to move the crop from the scan centre to another region.

The command prints a short summary and writes `bench.json`. It holds the
host (CPU, threads, RAM, GPUs, driver and PCIe link), the binary digest,
the options and one entry per stage. A failed stage records its error and
the other stages still run. The exit code is 1 if any stage failed.

## Read the result

Each stage reports the time of its own receipt or event log, without the
model load. The `scroll_*` values scale that time to the scan.

- `fibres.scroll_seconds_stream` scales the wall time of the stream by the
  predicted windows. It includes the overlap of prediction and tracing.
  `scroll_seconds_trace_floor` divides the trace time of all blocks by the
  tracer threads. If the floor is the larger value, tracing limits the run.
- `winding.scroll_seconds` scales the windows per second to the windows of
  the scan.
- `coarse.scroll_seconds_solve` scales the seconds per iteration to the
  nodes of the scan at `--coarse-um` for `--scroll-iterations` iterations.
  The synthetic grid has no fibre rows. Real fibre rows add work to each
  iteration, so the value is a lower bound.

With `--air-level`, the scroll values count only the boxes of 96 samples
that hold a sample above `--air`. The level is a Zarr v2 array or NPY file
of a coarser pyramid level. Without it, every box counts and the values are
upper bounds. Content changes the tracing time, so choose a crop with
papyrus. The crops are small, so the values are estimates. A
whole-scroll run decides a target.
