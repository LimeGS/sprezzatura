# Fibre quality on the CPU

Build the C++20 benchmark against a local Sprezzatura CPU build with `WF_WORKFLOW=ON`.
The benchmark uses LP64 LAPACK for the crossing directions, SQLite for AFV and
classic MiniZip for Unicode and 64-bit integer NPZ identifiers. Use the same compiler as the workflow.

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

For an `eval_fibers/` directory, the reader first converts L0 positions to L2
voxel centres. It then applies the declared trace or reference scale and XYZ
offset. Cropping uses the transformed positions. In `SPZFIBR1` each record
needs a family byte of 0 (V) or 1 (H) and at least two points.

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

## CPU differential check

The review reproduced four failures at `c6b525c`. The comparison used the
Python sources at `c48d8c1`, restored as above. Their bytes matched the Python
modules at `c6b525c`. The native build used GCC 14.2, Release, `WF_HARDEN=ON`,
`WF_WERROR=ON` and `-ffp-contract=off`. The scientific reference used CPython
3.13.5, NumPy 2.2.4 and SciPy 1.15.3. `LD_DEBUG=bindings` showed that
NumPy `eigh` and `fibre-quality score` both resolved `dsyevd_` to LP64
`openblas-pthread/liblapack.so.3` with OpenBLAS 0.3.29 (Haswell).
`OPENBLAS_NUM_THREADS` and `OMP_NUM_THREADS` were both 1.

The comparison checked the entire JSON key set. It required exact counts,
strings, null positions, rankings and ordered lists of curve IDs. It compared
each floating value with `math.isclose(rel_tol=1e-10, abs_tol=1e-10)` and
the Markdown summaries byte for byte. These are local differential checks.
They do not establish a physical acceptance threshold.

All eight reports passed. Each row counts JSON values by reference type.
Discrete values include integers and strings. Lists include the ranking and
the ordered IDs, including empty lists. Error is `abs(native - reference) /
max(1, abs(reference))`, rounded here to three significant digits.

| Case | Floats | Discrete | Nulls | Lists | Max error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Demo, seed 0 | 164 | 54 | 0 | 13 | 1.53e-13 |
| Small scene, seed 3 | 162 | 54 | 2 | 13 | 9.74e-14 |
| Small scene, seed 4294967299 | 162 | 54 | 2 | 13 | 5.72e-14 |
| N50 and ranking tie | 25 | 9 | 3 | 1 | 0 |
| NPZ jump ties | 42 | 20 | 11 | 5 | 0 |
| Cropped score, integer IDs | 75 | 22 | 2 | 7 | 3.12e-14 |
| Cropped score, Unicode IDs and families | 75 | 22 | 2 | 7 | 3.12e-14 |
| Reduction sizes | 54 | 33 | 14 | 1 | 0 |

The 60 lists contained 105 entries. The largest difference was in
`tracers.drifter.reference.on_reference_length_vox` in the demo. All eight
Markdown files matched exactly.

The synthetic runs used the five tracers with a planted fraction of 0.25,
8.64 µm voxels, the exact winding label, reference curves and consensus with
spacing 14. The demo uses size 200 and six sheets. The smaller scenes use
size 120 and four sheets. Seeds 3 and 4294967299 share their low 32 bits
and produced 20 and 11 planted sheet jumps respectively. Both cropped
scores used three workers, a perfect JSON trace set, 50 NPZ fragments,
JSON references and a 64 × 120 × 120 ZYX field with sheet step 14.

The focused checks use 10 µm voxels:

- The eight lengths `[100,40,10,10,10,10,10,10]` gave N50 0.4 mm before
  the repair. NumPy gives 1 mm. The single 205-voxel line precedes
  `[100,45,10,10,10,10,10,10]` in a stable tie. Both total 2.05 mm.
- The reduction check drew X-axis lengths from `default_rng(7).uniform(0.01, 1, n)`
  for successive sizes 7, 8, 9, 127, 128, 129, 257, 8192, 8193, 12345 and 20000.
- Two 119-voxel lines cross the field step at X = 60. Equal jump counts
  sort integer IDs as `2, 1000000`, floating IDs as `1.2, 1.0` and
  Unicode IDs as `β, α`, in descending string order.
- Two intentional changes use direct checks because the historical reader
  had the same faults. The 20 L0 points `(i,0,0)` with scale 2 and offset
  `(1,2,3)` retain endpoints `(0.25,1.25,2.25)` and `(9.75,1.25,2.25)`.
  Cropping to `[0,10) × [1,4) × [2,4)` kept one curve of length 0.095 mm.
  Family byte 2 and records with zero or one point each returned exit code 1
  without creating a report.

Separately, the native NPZ reader matched NumPy `str` for all 63,488 finite
binary16 encodings and for 49,804 binary32 and 49,980 binary64 samples.
For each wider type, `default_rng(7)` drew 50,000 unsigned bit patterns
of the corresponding width. The check excluded nonfinite values.
The comparator rejected a changed string, a missing row and an extra row
in separate negative controls. The integration test covers signed and
unsigned 64-bit extremes in both byte orders for `chain_ids` and `family`.
It checks a valid NPY dictionary without a trailing comma, invalid
`fortran_order: None` with a recomputed CRC, and corrupted member data.
