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

The original Python implementation remains available for comparisons and the
optional `--spiral-fit` projection. The native program rejects that option when
no field is given. It reads local NPY and Zarr arrays through the
[workflow array reader](../../docs/ref/native-arrays.md). The native JSON reader
limits each file to 16 MiB and 500,000 values. NPZ identifiers and family tags
can be numeric or fixed-width NumPy Unicode. Use a nonnegative 64-bit seed.

For a differential check, run `python -m benchmarks.fibre_quality demo --seed 0`
with a separate `--out` directory in an environment with NumPy and SciPy.
Compare the Markdown files and every JSON field, including nulls, ranks, counts
and ordered identifiers. Floating-point reductions and fit coefficients can
differ in the last digits. Keep both reports with the comparison evidence.
