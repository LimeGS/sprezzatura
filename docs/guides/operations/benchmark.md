# Stage benchmark

Select a benchmark for the stages you want to measure.

1. **`sprezzatura benchmark`** measures up to five stages in the CLI (`winding`, `fibres`, `field`, `mesh` and `slim`).
   Use `--seconds` to set the target duration per stage. The default is `120` s.
   The command writes `BENCHMARK.json` and prints a summary table to `stderr`.
   It estimates whole-scroll times for the target and the presets `PHerc1447`, `PHerc0175A` and `Paris4_fibres`.
2. **`build/benchmarks/bench`** is an [external harness](../../../tools/repo/bench.cpp).
   It measures rates for `fibres`, `winding` and `coarse` PCG.

## Built-in CLI command (`sprezzatura benchmark`)

| Stage | Work measured | Key throughput metric | Whole-scroll extrapolation |
| --- | --- | --- | --- |
| `winding` | WSM v3 inference (`winding_stream`) on cubic windows of side 192 by default | `windows_per_second`, bytes/window | `scroll_seconds` (`min/p10/mean/p90/max` occupancy) and raw `.npz` GB |
| `fibres` | Fibre presence inference and ridge/qual tracing (`fibre_stream`) | `presence_windows_per_second`, `stream_windows_per_second`, `trace_seconds_per_block_thread` | `scroll_seconds_presence_stream`, `scroll_seconds_trace_floor`, `scroll_seconds` |
| `field` | 3D cylindrical spiral grid solve (`schwarz-cuda`, `amg`, `geometric`, `jacobi` or `schwarz`) | `prepare_nodes_per_second`, `node_iterations_per_second`, `stream_gbps` and `effective_gbps` for the external solver | `scroll_seconds_prepare`, `scroll_seconds_solve`, `scroll_seconds` |
| `mesh` | Dual Surface Nets extraction and optional `--sheet-lock` | `cells_per_second`, `faces_per_second`, `seconds_per_million_faces` | `per_turn_seconds` and `scroll_seconds` (`--scroll-turns`) |
| `slim` | `fibre-slim`, `slim`, `cuda-slim`, or `lscm` flattening and rasterization | `faces_per_second`, `face_iterations_per_second`, `pixels_per_second` | `per_turn_seconds` and `scroll_seconds` (`--scroll-turns`) |

Select the model workers with `--device`. Select the field solver with `--solver-device`.
The CPU default is `amg`. For CUDA, the default is `schwarz-cuda` with a compatible external solver or `geometric` without one.

To specify the external solver, use `--cuda-solver` or `SPREZZATURA_CUDA_SOLVER`.
Otherwise the command looks for `sprezzatura-scroll-cuda` (or legacy `paris4_wsm_ridge_global_cuda`) beside the executable and in the adjacent `bin` directory.
Use `--cuda-solver none` for the internal CUDA solver with `geometric` or `jacobi`.

Without `--wsm`, the command marks `winding` as `SKIPPED`.
Without `--fibres-model`, it marks `fibres` as `SKIPPED`.
If you omit both checkpoints and keep the default stages, the command measures only `field`, `mesh` and `slim`.

```sh
# Quick synthetic baseline without checkpoints (field, mesh, slim; 30 s per stage).
sprezzatura benchmark --output bench-quick --seconds 30 \
    --scroll-shape 24300,6400,6400 --voxel-um 8.64 --field-spacing-um 17.28

# Full five-stage GPU baseline (2 minutes per stage, 4 GPUs for WSM/fibres).
sprezzatura benchmark --output bench-gpu --seconds 120 \
    --device cuda:0,cuda:1,cuda:2,cuda:3 --solver-device cuda:0 \
    --wsm /weights/winding_surface_model_v3.pt \
    --fibres-model /weights/fibre-unet.pt \
    --sheet-lock --scroll-shape 24300,6400,6400 --voxel-um 8.64 --field-spacing-um 17.28
```

For real CT inference, use `--mode real --ct /data/scroll.zarr/0` and the applicable model checkpoint.
Real mode always requires `--ct`. Its dimensions replace `--scroll-shape` in the target estimate.
The field, mesh and flattening tests still use synthetic inputs.

Use `--at Z,Y,X` to select material for inference.
Use `--occupied X` to replace the 39-scroll occupancy band with a measured fraction.
The default mean is 0.243.

Select a new output directory for each run.
A measurement pass can exceed the target duration.
A failed stage can leave a report. Examine each stage status in `BENCHMARK.json`.
A time estimate gives no evidence of reconstruction accuracy.

## External harness (`build/benchmarks/bench`)

The [stage benchmark](../../../tools/repo/bench.cpp) measures the throughput of the three heavy stages on one
machine in a few minutes. Run it on each setup. Compare the `bench.json`
files. It scales each rate to a whole scroll.

| Stage | Command | Work | Rate |
| --- | --- | --- | --- |
| `fibres` | [`sprezzatura fibres`](../field/native-fibres.md) | Presence and tracing on a crop of 1024 samples per axis, 1,331 windows and 8 trace blocks | Predicted windows per second and trace seconds per block |
| `winding` | [`sprezzatura winding`](../field/native-winding.md) | Winding-surface inference on 4 by 4 by 4 windows of 192 samples and stride 128 | Windows per second |
| `coarse` | `sprezzatura field` | Prepare and a fixed budget of PCG iterations, 500 by default | Node iterations per second |

## Choose a mode

| Mode | Scan | Coarse field | Use it to |
| --- | --- | --- | --- |
| `synthetic` (default) | A generated spiral scroll of 1024 samples per axis | A planar grid of 256 nodes per axis without fibre rows | Compare machines without data |
| `real` | A crop of the real scan, `--ct` | The real recipe of the whole scroll with all its inputs, `--coarse-recipe` | Predict a real whole-scroll run |

Inference requires compatible operator-pinned checkpoints in both modes.
In `synthetic` mode the results
scale to `--scroll-shape`, by default the 175A scan of 12,750 by 9,376 by
9,376 samples. In `real` mode they scale to the shape of `--ct`.

In `real` mode the coarse stage runs the real recipe on its whole grid. It
prepares each input as a full run does, so `scroll_seconds_prepare` is the
measured prepare time. The solve stops after `--coarse-iterations`. The
harness copies the recipe into a directory of links to the recipe's own
directory, so relative input paths still resolve. It overrides `maxiter`,
`rtol` for resident solves, and `device` if you give `--coarse-device`. It does not change
the initial files.

## Run it

Build the [native benchmarks](../../migration/benchmarks.md#commands) against
the same workflow build as the CLI. The synthetic `coarse` stage needs no model or scan.
Run from the repository root and substitute the path of your built executable.

Build the C++ command and, for CUDA, the field libraries
([CUDA field solver](../../ref/field-cuda.md)). Use separate processes
for each inference stage so each worker receives its own trusted pin.
For winding, set `SURFACE_PIN` to the [WSM v3 digest](../field/native-networks.md#winding-surface-v3).
Replacement weights are unqualified. Use a new output directory for each run.

```sh
# Synthetic: no scan or recipe needed.
make bench-build BUILD=build/release
build/benchmarks/bench --exe build/release/sprezzatura --output bench-cpu \
    --stages coarse --device cpu --coarse-device cpu --coarse-dtype float64 \
    --coarse-nodes 48 --coarse-iterations 50

# Real: a local copy of the scan and a separately authorized device.
make bench-build BUILD=build/cuda BIN=build/cuda-benchmarks
SPREZZATURA_NN_CHECKPOINT_SHA256="${SURFACE_PIN:?}" \
build/cuda-benchmarks/bench --mode real --exe build/cuda/sprezzatura --output bench-winding \
    --ct /data/175A.zarr/0 --air-level /data/175A.zarr/4 --spacing-um 8.64 \
    --stages winding --provider "$PWD/build/cuda/sprezzatura-nn" --device cuda:0 \
    --winding-checkpoint /weights/winding_surface_model_v3.pt
```

Select one of `--stages fibres`, `--stages winding` or `--stages coarse`.
List several devices,
for example `--device cuda:0,cuda:1`, to measure two GPUs. Set
`WF_CUDA_CELL_ROWS=0` or `1` and `--coarse-dtype` to compare solver variants.
Use `--at Z,Y,X` to move the real crop from the scan center to another
region with papyrus.

The command prints a short summary and writes `bench.json`. It holds the
mode, the host (CPU, threads, RAM, GPUs, driver and PCIe link), the binary
digest, the options and one entry per stage. A failed stage records its
error and the other stages still run. The exit code is 1 if any stage
failed.

The coarse rate counts PCG iterations. The benchmark rejects Schwarz
sweeps, including sessions with a nonzero `block_size`. The receipt must
confirm PCG and match the requested mode, device and data type.

For resident PCG, the native failure diagnostic must identify
`reason: iteration_limit` before the benchmark can count an unconverged
solve. A session must report `PAUSED` at the iteration limit with a
generation digest. Both paths require the requested iteration count,
zero anchor error, a residual above tolerance and matching field events.
An early failure supplies no rate. Rebuild the CLI with the harness.

## Read the result

Each stage reports the time of its own receipt or event log, without the
model load.

- `fibres.scroll_seconds_stream` scales the wall time of the stream by the
  predicted windows. It includes the overlap of prediction and tracing.
  `scroll_seconds_trace_floor` divides the trace time of all blocks by the
  tracer threads. If the floor is the larger value, tracing limits the run.
- `winding.scroll_seconds` scales the windows per second to the windows of
  the scroll.
- `coarse.scroll_seconds_solve` multiplies the seconds per iteration by
  `--scroll-iterations`, 5,000 by default. This count is an assumption.
  In `synthetic` mode the grid has no fibre rows, so the value is a lower
  bound.

### Air

Air windows cost almost nothing, so the fibre and winding values count only
the boxes of 96 samples that hold papyrus. They report one value for each
share of such boxes in the scan box: `min`, `p10`, `mean`, `p90` and `max`.

- With `--air-level` (real mode), the harness measures the share on a
  coarse pyramid level, a Zarr v2 array or NPY file, with `--air` as the
  threshold. All five values are equal.
- With `--occupied X`, the share is X.
- Otherwise the band of measured scrolls applies (see the table below).

The band comes from level 5 of the 39 public masked scans of the open-data
bucket, measured on 2026-12-15. A box counts as papyrus if any sample is
above 0. Absent chunks are air.

| Key | Share | Scan |
| --- | --- | --- |
| `min` | 0.029 | MANBp, a small object in a large field of view: the most air |
| `p10` | 0.130 | |
| `mean` | 0.243 | Close to 175A (0.253), 306B (0.257) and Paris 4 (0.254) |
| `p90` | 0.330 | |
| `max` | 0.574 | 1667, a scan cropped tight to the papyrus: the least air |

A typical whole scroll fills 13 to 33 percent of its box. Use `mean` for a
typical scroll and `p10` to `p90` as its range. The extremes come from how
the scan was cropped, not from the papyrus.

The crops are small, so the values are estimates. A whole-scroll run
decides a target.
