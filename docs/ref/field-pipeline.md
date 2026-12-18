# C++ field solves in the scientific CLI

**Historical interface.** This page describes the retired Python CLI.
For the current C++ workflow use [the native tutorial](../tutorials/native-workflow.md).

Use `--field-kernel native` on `winding-field run` to run the
[C++20 block engine](field-dispatch.md) in process. The host library
schedules overlapping solves, restricts fibre and model constraints,
applies coarse corrections, checks energy, publishes checkpoints and
verifies saved fields. Python supplies observation and geometry providers,
manages workflow callbacks and serializes the existing file formats.
Prediction, mesh generation and chart export keep their own backends.

## Select the solver

| Scientific command | Default | Explicit native selection | Budget unit |
| --- | --- | --- | --- |
| `winding-field run` | `eager`, or `fused` with `--field-coarse-factor` | `--field-kernel native` | Field sweeps |
| `winding-field prepared build` with the block workflow | `eager` kernel | `--kernel native` | Field sweeps |
| `winding-field prepared build --engine native` | Jacobi PCG for the default prepared configuration | `--engine native` selects the standalone workflow | Absolute PCG iterations or committed Schwarz sweeps |

For [prepared observation arrays](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/docs/PREPARED.md#build-and-resume-a-prepared-field),
select `solver.kernel = "native"` in the recipe or pass `--kernel native`.
Keep the default prepared workflow for these block checkpoints. The separate
[`prepared --engine native` workflow](sdk.md#scientific-npy-recipes) uses the
standalone executable, a different iteration budget and a different workspace
format. Give each workflow its own output directory.

## Build and check the CPU path

Start at the root of a clean checkout with the
[Python 3.12 build tools](../../CONTRIBUTING.md#reproduction), CMake, a C++20 compiler
and OpenSSL 3. Set `SCIENCE_PYTHON` to the absolute interpreter path in a
fresh scientific environment with the locked CPU dependencies installed.
The build environment needs `uv` for the offline wheel install below.

```sh
work=$(mktemp -d)
cmake -S . -B "$work/cpu" -DCMAKE_BUILD_TYPE=Release
cmake --build "$work/cpu" --target wf_solver --parallel 2
export WF_SOLVER_LIBRARY="$work/cpu/libwf_solver.so"
make test-packages PYTHON=python OUT="$work/products"
python -m build --wheel --no-isolation -o "$work/sdk" python/sprezzatura
uv pip install --python "$SCIENCE_PYTHON" --offline --no-index --no-deps \
  "$work/products/core/"*.whl "$work/products/cli/"*.whl "$work/sdk/"*.whl
"$SCIENCE_PYTHON" -I python/sprezzatura/tests/native_field_pipeline.py
```

These commands target Linux. Build the shared libraries and all three
wheels from the same checkout. Native Jacobi accepts `--field-dtype float32`
or the default `float64`. Use `--dtype` on `prepared build`. Restart with the
same arithmetic. A positive `--prepared-cache-bytes` lets the host reuse
unchanged observations. It does not bound temporary solve memory. AMG requires
FP64. On CPU choose `--preconditioner jacobi` (the
default) or `--preconditioner amg`. Spectral preconditioning is available
for [compatible in-memory grids](../explanation/field-preconditioners.md) only.

For [CUDA](field-cuda.md), build both `wf_solver` and `wf_cuda`, set
`WF_SOLVER_LIBRARY` and `WF_CUDA_LIBRARY`, and use Jacobi. Even when
the local solves run on CUDA the host library runs the sweep. A missing
library or unsupported policy fails the request without a fallback.

## Run from synthetic CT to an atlas

This offline example generates a small Zarr volume, runs the classical
predictor, solves one field block and renders chart previews on CPU.
The atlas choice keeps CUDA sheet flattening out of this example.

```sh
"$SCIENCE_PYTHON" -I -c 'import sys
from winding_field.demo import synthetic
synthetic(sys.argv[1])' "$work/ct.zarr"
"$SCIENCE_PYTHON" -I -m winding_field run \
  --source "$work/ct.zarr" --output "$work/atlas" --cache "$work/cache" \
  --offline --reserve-gib 0 --prediction classical --seed-stride 4 \
  --device cpu --threads 1 --field-kernel native --preconditioner jacobi \
  --prepared-cache-bytes 0 --field-chunk 64 --sweeps 1 --surface-output atlas
```

Open `$work/atlas/index.html` to inspect the chart previews. In
`FIELD.json`, check `solver.solver_kernels` for `{"native-cpu-v1": 1}` and
`solver.native_solver.library_sha256` for the local solver digest.
`solver.native_solver.engine_sha256` identifies the host engine. The two
digests match in this CPU example. The field stage also records its
checkpoint digest. For an interrupted CT run, wait for the previous writer to exit.
Remove any user-created `STOP` file. Run
`"$SCIENCE_PYTHON" -I -m winding_field resume "$work/atlas"`.

## Resume and verify prepared blocks

Use a local `winding-field-run-v1` recipe with calibrated grid geometry,
SHA-256-pinned NPY observations and a positive halo for multiple cores.
Set `RECIPE` to its path. The flags below set the solver options explicitly.

```sh
"$SCIENCE_PYTHON" -I -m winding_field prepared build \
  --config "$RECIPE" --output "$work/blocks" --kernel native \
  --device cpu --dtype float64 --preconditioner jacobi --prepared-cache-bytes 0
"$SCIENCE_PYTHON" -I -m winding_field prepared verify --output "$work/blocks"
```

To stop and resume the block workflow, follow these steps.

1. Create `$work/blocks/STOP` during construction.
2. Wait for `CHECKPOINTED_STOP`.
3. Remove the marker.
4. Run `"$SCIENCE_PYTHON" -I -m winding_field prepared resume --output "$work/blocks"`.

Keep the sibling request file, inputs, runtime, `CHECKPOINT.json` and all its
referenced chunks together. The [checkpoint identity](field-dispatch.md#identity-and-recovery)
binds the kernel, Core and SDK adapters, and library digests. Changing
kernels or preconditioners requires a fresh output. In
`STATUS.json`, `solver_kernels` counts committed local solves in the current
process. `completed_sweeps` includes earlier work.

`SWEEP_BUDGET_REACHED` means the configured sweeps finished. Local residuals
describe the solve before checkpoint encoding. Run `prepared verify` on the
stored field to check the global free-node residual and fixed values. This
CLI check streams the decoded field and reports the nominal FP64 residual.
Core's optional [final residual check](field-dispatch.md#check-the-saved-field)
uses exact or interval arithmetic. Exit 3 from `prepared verify` indicates
an unconverged field. The installed test compares an interrupted run
with a continuous run, the eager solver and an analytic field. Synthetic CPU
checks leave physical acceptance, real-volume performance and GPU qualification
open.
