# Size a field solve and select the backend

Use this guide to select a memory strategy before you submit a large job.
Keep a small CPU comparison with the same observations and scientific controls.

## Choose how to store progress

| Strategy | Suitable case | What survives an interruption |
| --- | --- | --- |
| [`scroll whole-solve`](../guides/field/native-whole-scroll-cuda.md) *(recommended for full scrolls)* | Full 21 cm scroll on 1–4 GPUs with compact `SPZOBS1` slabs (sub-2 TB disk) | Completed super-bands (`--resume`, optional `--delete-raw-npz`). |
| Native `run` with `solver.mode` set to `resident` | Grid, observations and solver workspace fit in memory | Committed stages. The interrupted field calculation can restart. |
| Native `run` with `solver.mode` set to `session` | CPU FP64 solve with numerical checkpoints | Committed progress under `state/`. Use an absolute iteration budget. |
| `scroll solve` | One global field with local window updates | Completed sweeps. A restart can repeat work from the unfinished sweep. |
| `scroll tiles` | Independent overlapping tile solves | Use the [tile recovery rules](../guides/field/native-scroll.md) before you merge the tiles. |

Examine [session limits](../tutorials/native-workflow.md#scope-and-remaining-work).
A paged session can still materialize observations and constraints during preparation.
For a large CT, use the [volume workflow](../tutorials/native-volume.md) to connect disk preparation, solving and surface export.

## Estimate working space

For a global FP64 sweep, multiply the three field dimensions to obtain the node count.
Each field generation needs `8 × node count + 128` bytes before filesystem overhead.
Include generation zero and space for the next generation.

For example, a `256 × 512 × 512` grid contains 67,108,864 nodes.
One generation takes 512 MiB plus 128 bytes.
If you keep three fields, the next write brings the total to approximately 2 GiB for field data alone.

Include space for each of these items.

- Input chunks, decoded tiles, observation arrays and temporary constraint files.
- One expanded window and local solver vectors per active lane.
- Mesh vertices, topology checks, projection grids, CT layers and audit buffers.
- Receipts, event logs, staging directories and filesystem overhead.

**Caution** — If you must keep all generations, do not set `--keep-sweeps`.
The retention policy can permanently remove previous fields.
A lower retention limit can prune earlier fields even on a completed solve.
Read the [storage rules](../guides/field/native-sweeps.md#reserve-storage) before you change the limit.

## Check the global solver

Start in a new directory with a calibrated `scan.json` from the [preparation guide](../guides/field/native-prepare-grid.md).
Run each command only after you examine the previous result.

```sh
sprezzatura scroll prepare --config scan.json --output grid
sprezzatura scroll solve --config grid/complete/solve.json --output solution --sweeps 1
sprezzatura scroll verify --config grid/complete/solve.json --output solution
```

Preparation must publish `grid/complete/solve.json` before the solve.
For this verification command, exit 3 and `PAUSED` indicate a valid, unconverged checkpoint.
Review the global relative residual and anchor error.
For a larger approved budget, repeat `scroll solve` with a higher absolute target, then repeat verification.
Exit 0 with `COMPLETE` verifies the sealed solve. Use the returned field path relative to `solution/`.

A local solver failure aborts a sweep. Examine the named window, input rows and local iteration limit.
Changing the recipe requires a new workspace. See the [preconditioner constraints](../explanation/field-preconditioners.md).

## Select the device for each stage

| Stage | Control | Verification |
| --- | --- | --- |
| Model inference | `reconstruct --device` or the model command | Examine worker identity, precision, batch and effective device. |
| Field calculation | `reconstruct --solver-device` or `solver.device` in a recipe | Examine the field receipt and the matching solver library. |
| UV refinement | [Direct CUDA SLIM](../guides/surfaces/native-slim-cpu.md#optional-direct-cuda-solver) (`--surface-cuda`, `--surface-precision mixed`; `WF_GPU_SLIM_PCG=1` forces low-VRAM FP64 Jacobi PCG) | Examine the library digest, projection, energy and convergence in the flattening receipt. |

Run the [single-GPU comparison](../tutorials/native-gpu.md) before you use a device for production.
A working model backend gives no evidence for the field solver or flattening backend.

For CPU global sweeps, `solver.workers` accepts one to eight workers.
For CUDA sweeps, omit `workers` and select up to eight distinct visible ordinals.
Keep the ordered devices, plugin and execution settings on resume.
Sparse rows can require serial updates even with multiple devices.
Examine the recorded [schedule](../guides/field/native-sweeps.md#parallel-windows-and-cuda) before you investigate idle hardware.
Global verification uses CPU FP64.
