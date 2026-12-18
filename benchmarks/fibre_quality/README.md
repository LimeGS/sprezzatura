# Fibre quality on the CPU

Build the C++20 benchmark against a local Sprezzatura CPU build with `WF_WORKFLOW=ON`.
The benchmark uses LP64 LAPACK for the crossing directions, SQLite for AFV,
libtiff for spiral meshes and classic MiniZip for Unicode and 64-bit integer
NPZ identifiers. Use the same compiler as the workflow.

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

The native program reads local NPY and Zarr fields through the
[workflow array reader](../../docs/ref/native-arrays.md). The native JSON reader
limits each file to 16 MiB and 500,000 values. NPZ identifiers and family tags
can be numeric or fixed-width NumPy Unicode. Use a nonnegative 64-bit seed.

For an `eval_fibers/` directory, the reader first converts L0 positions to L2
voxel centres. It then applies the declared trace or reference scale and XYZ
offset. Cropping uses the transformed positions. In `SPZFIBR1` each record
needs a family byte of 0 (V) or 1 (H) and at least two points.

## Spiral fit reference

`spiral.cpp` adapts the default `load_fit` and `Fit.project` path from
[jo-tud/spiralfiteval at 747e1a9](https://github.com/jo-tud/spiralfiteval/blob/747e1a94ed3fe219f7015632aa3b2f645da31618/tools/spiralfiteval/src/spiralfiteval/fit.py)
([author's announcement](https://discord.com/channels/1079907749569237093/1560763750661886165/1560763750661886165)).
Copyright © 2026 jo-tud. The [MIT license](LICENSE.spiralfiteval) applies.
The CPU benchmark needs no Python installation or fit checkpoint.

Pass `--spiral-fit` a directory of `wNNN` TIFXYZ meshes or an NPZ containing
`wNNN` grids of shape `(3,H,W)`. The TIFF reader accepts scalar planes in
strips or tiles, with 32/64-bit real or 8/16/32-bit integer samples.
Grids require at least two rows and columns and at most 67,108,864 pixels
each before and after refinement. The fit and search index reside in RAM.
In both formats, nonfinite coordinates, `z <= 0` and `x == -1` mark holes.
NPZ also treats `y == -1` as missing.
Each winding number may occur only once in either format. The native command
rejects a fit containing both `w3` and `w003`, regardless of their order.

The reader compares consecutive winding seams to determine column direction.
It refines grids with median horizontal spacing above five voxels, preserving
holes in all affected quads. Vertex time is the winding number plus the
fractional column in spiral order. The search uses `k=16`, `tol_n=10.0`,
and radius `hypot(median_step, 10) + 1e-6`. It uses the benchmark defaults
without `exclude_f`. Ties in normal distance follow neighbour order.

### Differential protocol

The reference used the Git export below and the author's unmodified `fit.py`
(SHA-256 `d2904fc857835cbb3d8de7beb3db5877fca266dcf6f7fdadd4517f2551457a36`).
The local CPU environment used CPython 3.13.5, NumPy 2.2.4, SciPy 1.15.3
and tifffile 2025.6.11. The author's published environment used other
versions. Exact distance ties can depend on the spatial index implementation.

Each of nine cases used TIFXYZ and compressed NPZ. The author's synthetic Archimedean
spiral covered windings 2–7 with 180 columns, 36 columns for refinement,
and a separate 180-column fit shifted by one turn in columns `[60,90)`.
The other cases covered a four-vertex square, a regular plane, reversed
seams, dense parallel planes, holes in a coarse grid and warped surfaces.
The probes included edge and outside points, ties, exact normal and lateral
limits and points just beyond each limit. The projection check required the
same missing samples and absolute errors at most `1e-10` in spiral time and
normal distance. Report checks used the JSON and Markdown rules below.

The reference gave the same 108,318 projections within that tolerance under
CPython 3.12.16, NumPy 2.4.6, SciPy 1.18.1 and tifffile 2026.10.15.
A separate tilted plane used Deflate-compressed 16 × 16 TIFF tiles, including
partial edge tiles. All 6,560 probes per sample type (`>i2`, `>f8`, `u1`,
`<u4`) agreed with the reference. Both readers rejected eight invalid fits:
an all-hole grid, a singular grid, a single row, two coordinate channels,
only spliced grids, a missing plane, unequal plane sizes and malformed JSON.
The native command returned 1 without publishing a report in each case.

The first comparison found a coverage regression in six reports, also
reproducible without a fit. The target uses NumPy's pairwise sum of covered
weights. The prefix search accumulates weights sequentially by curve rank.
For parallel lines of length 12.2 and 8 voxels separated by 10 voxels,
the longer line sets a target of `0.5988295261468756`. Its sequential sum
falls just below that target, so the matched prefix includes both lines.

After the correction, all 18 native reports matched. The JSON comparisons
covered 1,122 floating values, 342 discrete values, 66 nulls and 72 ordered
lists with 54 entries. The maximum normalized error was `4.18e-14`. All
Markdown summaries matched byte for byte. Spiral times matched exactly,
including the same 37,371 unlabelled samples. The largest absolute error
in normal distance was `1.78e-15` voxels. On the torn grid, `y == -1`
accounted for the expected difference between formats: 4,027 labelled
samples for TIFXYZ and 4,014 for NPZ.

## Replay the original integration tests

Use an isolated directory and a Python environment with NumPy and SciPy.
Restore only the benchmark and its test from the pre-port Git revision:

```bash
set -eo pipefail
mkdir -p build
reference=$(mktemp -d "$PWD/build/quality-reference.XXXXXXXX")
git archive c48d8c1865541826388c0f5e819169fb8ef3260e benchmarks/__init__.py \
  'benchmarks/fibre_quality/*.py' tests/integration/fibre_quality.py | tar -x -C "$reference"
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

For a spiral comparison, restore the Python reader at `eb81346` in a
separate directory. Use an extracted archive or
checkout of `jo-tud/spiralfiteval` at `747e1a94ed3fe219f7015632aa3b2f645da31618`
and an environment with NumPy, SciPy and tifffile. Set `FIT`,
`TRACE` and `SPIRALFITEVAL` to absolute paths. Use the same voxel size in
both runs. The example uses level-0 Paris 4 coordinates.

```bash
set -eo pipefail
reference=$(mktemp -d "$PWD/build/spiral-reference.XXXXXXXX")
git archive eb81346aa4001eeb599f3239269c1610445a9bfb benchmarks/__init__.py \
  'benchmarks/fibre_quality/*.py' | tar -x -C "$reference"
src="$SPIRALFITEVAL/tools/spiralfiteval/src"
expected=d2904fc857835cbb3d8de7beb3db5877fca266dcf6f7fdadd4517f2551457a36
printf '%s  %s\n' "$expected" "$src/spiralfiteval/fit.py" | sha256sum -c -
args=(score --trace "ridge=$TRACE" --voxel-um 2.4 --spiral-fit "$FIT")
(
  cd "$reference"
  PYTHONPATH="$src" python -s -B -m benchmarks.fibre_quality "${args[@]}" --out python
)
build/quality/fibre-quality "${args[@]}" --out "$reference/native"
cmp "$reference"/{python,native}/fibre_quality.md
```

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
An additional check accepted 36 compressed `>i8` vectors: NPY versions
1–3, all six key orders and both forms of the optional dictionary comma.
