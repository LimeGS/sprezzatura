# C++ field solves in the scientific CLI

Use `--field-kernel native` on `winding-field run` to solve each overlapping
field block in C++. The [installed SDK](field-sdk.md) calls `libwf_solver`
in process. Core schedules the blocks, applies the overlap and commits each
owned core.
The CLI prepares observations and fibre constraints, reads the field checkpoint
and produces meshes and charts.

For [prepared observation arrays](../components/cli/docs/PREPARED.md#build-and-resume-a-prepared-field),
select `solver.kernel = "native"` in the recipe or pass `--kernel native`.
Keep the default prepared workflow for these block checkpoints. The separate
[`prepared --engine native` workflow](sdk.md#scientific-npy-recipes) uses the
standalone executable, a different iteration budget and a different workspace
format. Give each workflow its own output directory.

## Build and check the CPU path

Start at the root of a clean checkout with the
[Python 3.12 build tools](../README.md#reproduction), CMake, a C++20 compiler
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
"$SCIENCE_PYTHON" -I tests/native_field_pipeline.py
```

These commands target Linux. Keep the shared library and the three project
wheels from the same checkout. The CPU route uses FP64 Jacobi-preconditioned
conjugate gradients with `prepared_cache_bytes=0`. An explicit native request
fails if the library is unavailable, the precision is float32, the
preconditioner is AMG or the prepared operator cache is enabled.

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
`solver.native_solver.library_sha256` for the digest of the loaded library.
The field stage also records its checkpoint digest. For an interrupted CT
run, remove any user-created `STOP` file and run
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

To request a stop during construction, create `$work/blocks/STOP`. Wait for
`CHECKPOINTED_STOP`, remove the marker and run
`"$SCIENCE_PYTHON" -I -m winding_field prepared resume --output "$work/blocks"`.
Keep the sibling request file, inputs, runtime, `CHECKPOINT.json` and all its
referenced chunks together. The checkpoint records the kernel, SDK adapter
and library digests. Changing kernels requires a fresh output. In
`STATUS.json`, `solver_kernels` counts committed local solves in the current
process. `completed_sweeps` includes earlier work.

`SWEEP_BUDGET_REACHED` means the configured sweeps finished. Local residuals
describe the solve before checkpoint encoding. Run `prepared verify` on the
stored field to check the global free-node residual and fixed values. Exit 3
indicates an unconverged field. The installed test compares an interrupted run
with a continuous run, the eager solver and an analytic field. Synthetic CPU
checks leave physical acceptance, real-volume performance and GPU qualification
open.
