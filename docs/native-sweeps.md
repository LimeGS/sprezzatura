# Global sweeps over a prepared grid

Use `sprezzatura scroll solve` when a prepared gradient field spans more
nodes than one resident solve can hold. This CPU route solves one global
quadratic objective by multiplicative Schwarz sweeps in ZYX order. Every
sweep reopens the saved FP64 field and measures the global residual.

## Example

Save this as `global.json` alongside prepared arrays with matching shapes.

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

The last argument sets an **absolute** sweep target, overriding `maxiter`.
Start with a new workspace. Zero initializes and checks the zero field.
The solver stops early when the saved solution passes. A `PAUSED` receipt
indicates further work is needed. Increase the target to continue. A local
PCG failure aborts the current sweep without publishing it. A file named
`STOP` under the output directory requests a pause between blocks. Remove
it to continue from the last complete sweep.

## Objective and limits

The input uses the [native recipe](native-workflow.md) with prepared
`observations` only. Paths are relative to the recipe. Each input may also
be a pinned object with `path` and `sha256`. Whole numeric NPY and Zarr v2
arrays are read by crop. The finite target has shape ZYX × 3 and XYZ
components in physical units. The target already includes the sheet
calibration. Weights are finite, strictly positive and have shape ZYX.
The binary ZYX support mask contributes to observed counts. Encode
uncertainty in the weights. All grid nodes participate in the equations.
This profile accepts CPU FP64 Jacobi and a one-node halo. Explicit anchors,
references, other constraints, raw CT, prediction tiles, merges, external
seeds and surfaces are outside its scope.

A local solve freezes every halo value at the latest field value. Earlier
cores in the same sweep have already been updated. Only owned core nodes
are written. Each multi-block sweep subtracts the value at the global first
node to choose a common zero gauge. This preserves all edge differences.
A single block fixes the first node directly. The global verification
counts each free node once, including nodes outside the observed mask.
`COMPLETE` requires the exact anchor and a residual norm no larger than
`rtol` times the zero-field RHS norm. A zero RHS requires zero residual.
This nominal FP64 check does not provide an interval error certificate
or physical review.

## Storage and recovery

Each `sweep-N` directory contains `field.npy` and `receipt.json`. The
returned `field` is relative to the output directory. Receipts bind the
config bytes, absolute source paths, input hashes, executable identity,
field digest and previous receipt hash. Replaying the invocation verifies
the chain and recomputes the latest saved residual. A completed run also
has a matching `complete/receipt.json`. Keep the history unchanged.

The working set includes one expanded core, local PCG vectors, reader
buffers and decoded source chunks. The target window is limited to
67,108,864 scalar values. The largest crop on each axis is at most the
smaller of that axis and `chunk + 2`. The limit applies independently
to any decoded Zarr chunk. Zarr directory integrity checks also track
the file inventory. No full field array is allocated in RAM.

Budget **8 × node count + 128 bytes per generation** on disk, including
generation zero, plus receipts and filesystem overhead. A new sweep
temporarily needs another generation. The writer locks the workspace
and publishes a new directory atomically after all data and the receipt
are synchronized. A process killed before publication can leave a private
staging directory. Recovery ignores that unfinished work. Each repeat
hashes all retained fields, so long histories can involve significant I/O.

## Optional capacity probe

On Linux run `bash tests/native-capacity.sh build` from the source root
with a Release build and at least 340 MiB of free temporary space.
The script sets a 128 MiB virtual memory limit for the CLI only. The
192³ FP64 target alone is 162 MiB. The solver writes the initial sweep,
resumes, checks 216 windows, then reopens the sealed result. The fixture
helper runs separately to generate the inputs and compare every output
voxel to the analytic unit cube. The gradient is localized to eight
nodes. This test exercises the memory boundary and durable I/O. Dense
production convergence and runtime require separate measurements.
