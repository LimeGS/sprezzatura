# Prepared tile merge oracle

The [tile contract](../specs/science.md#c-num-011-tile-merge-and-initialization-experiment)
identifies the evidence for each experiment. For the native in-memory
merge, build the [tile probe](../../tools/oracles/README.md#in-memory-tile-merge)
against the selected workflow build. Run the checker from the repository root.

```sh
bash tools/oracles/run.sh tiles_oracle build/oracles/tile_probe
```

See [the E2 experiment](#e2-experiment-with-tile-initialization)
for local reconstruction and initialization of Schwarz from a merged field.

## Historical stored tile comparison

This CPU check compares the retired CLI and Core against reference A on
one synthetic scroll. It starts from finished tile checkpoints and covers
the merge and its readers. Use the [pinned replay](oracle.md#historical-core-comparison).
Set `SCIENCE_PYTHON` to the interpreter with the historical candidate CLI
and Core wheels.
Use a second interpreter with the original CLI-pinned Core and the same
numerical libraries. Set `CLI` to the clean reference A CLI checkout from
[the source lock](../../provenance/sources.lock.json). The reference interpreter
takes the CLI from that checkout. Keep both interpreter paths inside their
virtual environments. Run from the repository root.

```sh
ORACLE_PYTHON="$SCIENCE_PYTHON" bash tools/oracles/replay.sh tiles_oracle \
  --reference-python "$REFERENCE_PYTHON" --reference-cli "$CLI"
ORACLE_PYTHON="$SCIENCE_PYTHON" bash tools/oracles/replay.sh tiles_readers
```

`tiles_readers` runs the reader regression tests with NumPy.
For `tiles_oracle`, the reference completes before the candidate imports the scientific stack.
Each uses the ordinary single-worker merge in a separate temporary directory.
The check requires no AFV export, CT data, model weights or GPU. It writes
one JSON verdict to stdout on success and exits nonzero on failure.

## Fixture and checks

The field decreases by 1/16 turn per X node on a 9 × 9 × 128 grid with 2 µm
spacing. Two tiles overlap across 32 X nodes. One is reversed. Each has
a level error and a slope error along every axis. The gradient of a shared
4 µm prior fixes the component sign. Check the receipt for use of this prior.

The oracle fits two affine corrections by dense augmented least squares on
71 common observations on the four-node sampling lattice. It uses the
published tilt penalty of 0.1 per observation and ridge of 1e-9 per
observation. It blends the corrected fields analytically across the overlap.
For this fixture the absolute coefficient tolerance is 1e-7 turn to allow
for the weakly constrained common level. The absolute decoded field tolerance
is 3e-7 turn, allowing for this fit and rounding of FP32 deltas below
two turns in magnitude. Both relative tolerances are zero.

One node is unobserved on both tiles and another on just one. Both runs
require all 10,368 stored nodes, exactly the 10,367 expected observations
and all 2,592 stored seam samples. The check compares the observed reader
and stored reader for exact FP64 equality on that support. Both views require
the exact grid shape and boolean masks.
Check the sole pair against both worst-seam summaries. Compare the seam
95th percentile with the analytic error. The tolerance allows one 0.001-turn
histogram bin and coefficient rounding.

The comparison requires identical canonical NPY payloads inside each chunk,
decoded fields, geometry, signs, masks and seam reports. It excludes random
generation names, ZIP metadata and timing. It checks levels and phase offset
to 1e-7 turn. The comparison requires both global convergence and physical
acceptance to remain false. This check does not replace the separate absolute or free-gauge route
criteria in the [Schwarz comparison](../../components/core/benchmarks/winding/README.md).

## E2 experiment with tile initialization

Run the isolated CPU experiment from the checkout with the
[native benchmarks](../migration/benchmarks.md#commands). Build `sprezzatura`
and `sprezzatura-native` in the same workflow build directory.
Choose an unused output path. Use a fixed CPU on a dedicated host for timing
decisions. The experiment never changes a production default.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
make bench-build BUILD=build/cpp
build/benchmarks/tiles_e2 build/cpp/sprezzatura-native /tmp/new-tile-experiment
```

Both arms start with the same synthetic 5 × 5 × 48 observations. Their
objective is the sum of squared differences from the observations plus
one quarter of the sum of squared nearest-neighbor gradient errors. The
target gradient is −1/16 turn per X step and zero on Y and Z. All 1,200
nodes are observed. Natural boundaries and the scalar observations give a
unique solution. The independent reference subtracts the target ramp and
diagonalizes the resulting Neumann problem with an orthonormal cosine
transform. A separate reflected Laplacian checks its stationarity.

The reference starts at zero. The candidate solves two overlapping 5 × 5 × 32
restrictions independently with native FP64 Jacobi PCG. The second tile has
reversed orientation. The native `scroll merge` command merges the two fields
and masks from the generated recipe. The historical reader check above
remains separate. The measured merge must report `COMPLETE`, signs
`[1,-1]` and both orientation anchors as `coarse` in `merge.stdout`.
The harness checks the published arrays against the CLI receipt and
reads `merged/field/data/field.npy` again before the first global sweep.
Every node must equal the seed used to construct the correction.
A coarse ramp determines polarity. Its values never enter the global
objective. The candidate requires full merged support and a finite
initial relative residual above 1e-9.

For a seed s, write u = s + d and solve for d. Each original row target b
becomes b − A s, leaving row weights and coefficients fixed. This permits
both starts through the public zero-start executable. The physical objective
hash is shared. Each correction has its own problem hash and private
workspace. Keep the seed to decode its checkpoint. Neither workspace is
interchangeable with an unshifted production run.

Both arms use multiplicative Schwarz with 96-node blocks. After each
published sweep the harness reconstructs u and checks the original
normal-equation residual relative to the same zero-start norm. The stopping
criterion is 1e-9 within 32 sweeps. The native correction's own relative
norm has a different denominator and does not decide this comparison.
The comparison requires agreement with the cosine solution to 1e-8 turn
at every node. The harness rereads the published NPY array before recording success.

Two warm-up pairs precede ten measured pairs in balanced order.
The pair-order seed is 723. Times include the tile solves, recipe and array
creation, actual merge and CLI startup. They also include correction
encoding, process startup on each sweep, checkpoint publication,
verification and result output. Fixture generation and the common
independent solution are outside both measurements. Inspect `protocol.json`,
`samples.csv`, `samples.json` and `report.json`. The paired timing screen
compares total elapsed time and uses 10,000 bootstrap resamples. Its status
is independent of `numerical_status`. Failure to converge stops the campaign
and retains the failed sample. Exit zero means numerical checks completed.
Production CT throughput, database recovery and hardware scaling remain
outside this experiment.

### Reproducibility and memory

After timing, the harness runs each arm once more in a fresh process.
It verifies the digest, problem, partition and cursor of every generation
from zero through the committed sweep. The audit requires identical generation
sequences after continuous replay and after a repeated absolute resume
target. Both checks reload the seed from the corresponding merged field for
the candidate and reconstruct the published physical values. The audit requires
matching inputs, seed, correction, checkpoint sequence, output and sweep
count across timed samples and the separate run.

The `restart` section in `report.json` records these identities and separate
peak resident set sizes (RSS) in bytes for each adapter and its largest child. The
measurements end before continuous replay. They can include pages inherited
at launch, exclude temporary storage and do not measure simultaneous
process-tree memory. To inspect one arm independently, append
`--audit reference` or `--audit candidate` to the command above. Its fresh
directory receives `restart.json` with no paired timing verdict.

### Historical observation

In a historical Python run on a shared Linux x86-64 host, ten measured pairs
passed the numerical comparison and both fresh restarts matched. The
tile seed reduced the sweep count from 13 to 8. End-to-end median times
were 310 ms from zero and 1,931 ms with tile initialization. The median
paired time ratio was 6.19 with a 95% bootstrap interval from 5.97 to
6.59. The worst field error was 3.644e-9 turns. This synthetic case
does not justify enabling tile initialization by default. The summary lacks
the exact CPU model, executable digest, compiler flags and dependency versions.
Use the original campaign records to establish those details before comparing
another run.
