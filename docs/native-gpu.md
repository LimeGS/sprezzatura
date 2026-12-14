# Native single-GPU smoke test

[tests/native-gpu.sh](../tests/native-gpu.sh) runs the resident field solver
on CPU and then on `cuda:0`. It exits unsuccessfully if any requested backend
is missing or fails, with no retry on CPU. Set `CUDA_VISIBLE_DEVICES` before
launch to select one allocated GPU. The campaign runs locally without Python.

## Run from a native build

Use a trusted Linux Release build from this checkout. The harness requires
Bash, coreutils, `cmp` and the [native C++20 build dependencies](native-workflow.md).
The harness compiles a small comparison program with `CXX` (default `c++`)
and the static SDK libraries. Use an unpacked source archive or the full
checkout. The binary archive alone lacks the source harness.
For each `--output`, use a new directory under an existing parent on an
executable filesystem. Keep the inputs, libraries and results outside Git.

For a fresh field build, configure CUDA for the target GPU and use the
following commands from the source root.

```sh
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release -DWF_WORKFLOW=ON -DWF_CUDA=ON
cmake --build build-gpu --target sprezzatura wf_cuda --parallel 2
tests/native-gpu.sh --build build-gpu --output /tmp/native-smoke
```

By default the script uses `build-gpu/libwf_cuda.so`. An explicit
`--cuda-library FILE` selects a trusted alternate build of that plugin.
The default synthetic CT exercises preparation, field solving, meshing,
flattening, rendering and TIFXYZ verification. To check the harness without
a GPU, use `--cpu-only` with a native build. That mode produces `CPU_ONLY`
and rejects GPU options. The check still needs the CLI and static libraries.

```sh
tests/native-gpu.sh --build build-gpu --cpu-only --output /tmp/native-smoke-cpu
```

For optional SLIM coverage, configure the same build with
`-DBUILD_TESTING=ON -DWF_CUDSS=ON -DWF_CUDSS_ROOT=/path/to/cudss` and the
[CUDA 12.8 or 12.9 and cuDSS 1.0.0.35 dependencies](native-slim-cpu.md).
Build the additional targets and request both GPU checks.

```sh
cmake --build build-gpu --target workflow_slim_cpu_test wf_cudss --parallel 2
tests/native-gpu.sh --build build-gpu --cudss --output /tmp/native-smoke-slim
```

The separate cuDSS test checks energy and convergence on the small fixture
and a fixed budget on a rolled sheet of 18,432 triangles. It leaves the CT
recipe's flattening settings unchanged.

## Supply a local CT crop

Pass `--recipe FILE` to replace the synthetic scan with a native CT template.
Use the actual frame, calibration, sheet step and micrometre geometry of your
crop. The example below selects a subvolume of the demo scan. Bounds are
half-open ZYX and the XYZ origin describes the first retained sample.

```json
{
  "schema": "sprezzatura-native-v1",
  "frame": "synthetic/planar",
  "calibration": "Two bright and two dark samples per period",
  "sheet_step": 1,
  "grid": {
    "shape_zyx": [4, 6, 28],
    "spacing_xyz": [1.5, 2.75, 3.75],
    "origin_xyz": [3, 2.75, 3.75]
  },
  "ct": {"path": "demo/ct.npy", "lo": [1, 1, 2], "hi": [5, 7, 30]}
}
```

Save the example as `/tmp/native-smoke/crop.json` after the default run.

```sh
tests/native-gpu.sh --build build-gpu --recipe /tmp/native-smoke/crop.json \
  --output /tmp/native-smoke-crop
```

The template accepts the keys shown plus `threshold` and `surface`.
Omit solver settings. The harness rejects other top-level keys.
It generates the same solver controls for both devices.
Omit `surface` for a field-only run. The script resolves CT paths relative
to the template and pins the source SHA-256 for both runs. Hashing covers
the whole input, even when using a crop. Prefer a locally staged subset of
a large scan. Both solvers and the field comparison require resident memory.

## Read the evidence

Both runs must report nonzero iterations and independently verified convergence
with FP64 Jacobi PCG, relative tolerance `1e-10` and at most 4,000 iterations.
Targets, weights and masks must match byte for byte. For each finite field
sample the smoke threshold is `abs(cuda - cpu) / max(1, abs(cpu)) <= 1e-6`.
This threshold is a regression check. It provides no physical accuracy bound.

Inspect `cpu/field/receipt.json`, `cuda/field/receipt.json`, the verification
reports, `comparison.json` and `tools.sha256`. The optional cuDSS check writes
`cudss.log`. A successful GPU run publishes `summary.json` with
`GPU_SMOKE_PASS` and a separate `cudss_tested` flag. The harness checks
`tools.sha256` again before publishing the summary.
For a GPU run, keep `environment.txt` and any device inventory private.

If argument or directory validation fails, read the terminal diagnostic.
After the harness creates the output directory, inspect `FAILED` and
`stderr.log` for the failing stage. For `preflight`, check the CLI, libraries
and optional test binary. For `compare`, preserve both fields and receipts.
Correct the cause and choose a fresh output path.

This smoke test leaves physical review, production-scale memory and timing,
full-volume reconstruction and release qualification open.
