# Fibre quality on the CPU

Build the C++20 benchmark against a local Sprezzatura CPU build with `WF_WORKFLOW=ON`.
The benchmark uses LP64 LAPACK for the crossing directions, SQLite for AFV and
classic MiniZip for Unicode NPZ identifiers. Use the same compiler as the workflow.

```sh
cmake -S benchmarks/fibre_quality -B build/quality -DWF_BUILD_DIR="$PWD/build/release" -DCMAKE_BUILD_TYPE=Release -DWF_WERROR=ON
cmake --build build/quality -j1
ctest --test-dir build/quality --output-on-failure
OPENBLAS_NUM_THREADS=1 build/quality/fibre-quality demo --seed 0 --out build/quality/demo
build/quality/fibre-quality score --trace ridge=runs/ridge/fibres.bin --reference eval_fibers/ --voxel-um 9.6 --sheet-spacing 11 --workers 3 --out build/quality/score
```

Use `fibre-quality score --help` for the frame and crop options. Each worker is
a CPU thread. The program writes `fibre_quality.json` and `fibre_quality.md`.
See the [measurement guide](../../docs/guides/models/fibre-quality.md) for the
ranking, units and limits on interpretation. No physical threshold is approved.

The optional `--spiral-fit` projection still uses the Python implementation.
The native program rejects that option when no field is given.
It reads local NPY and Zarr arrays through the
[workflow array reader](../../docs/ref/native-arrays.md). The native JSON reader
limits each file to 16 MiB and 500,000 values. NPZ identifiers and family tags
can be numeric or fixed-width NumPy Unicode. Use a nonnegative 64-bit seed.

## Replay the original integration tests

Use an isolated directory and a Python environment with NumPy and SciPy.
Restore only the benchmark and its test from the pre-port Git revision:

```bash
set -eo pipefail
mkdir -p build
reference=$(mktemp -d "$PWD/build/quality-reference.XXXXXXXX")
git archive c48d8c1865541826388c0f5e819169fb8ef3260e benchmarks/fibre_quality tests/integration/fibre_quality.py | tar -x -C "$reference"
(
  cd "$reference"
  python -I -B tests/integration/fibre_quality.py
  python -E -s -B -m benchmarks.fibre_quality demo --seed 0 --out demo
)
```

Compare `$reference/demo` with the native `build/quality/demo` directory.
Check the Markdown files and every JSON field, including nulls, ranks, counts
and ordered identifiers. Floating-point reductions and fit coefficients can
differ in the last digits. Keep both reports with the comparison evidence.
