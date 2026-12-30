# Prepared tile merge oracle

The [tile contract](../specs/science.md#c-num-011-tile-merge-and-initialization-experiment)
identifies the evidence for each experiment. For the native in-memory
merge, build the [tile probe](../../tools/oracles/README.md#in-memory-tile-merge)
against the selected workflow build. Run the checker from the repository root.

```sh
bash tools/oracles/run.sh tiles_oracle build/oracles/tile_probe
```

Refer to [the E2 experiment](#e2-experiment-with-tile-initialization)
for local reconstruction and initialization of Schwarz from a merged field.

## Stored tile comparison

The historical stored tile comparison used the retired CLI and Core.
Use the native tile probe and the fixture checks below.
These checks run without a Python Core runtime.

## Fixture and checks

The field decreases by 1/16 turn per X node on a 9 × 9 × 128 grid with 2 µm
spacing. Two tiles overlap across 32 X nodes. One tile has the reverse orientation. Each has
a level error and a slope error along each axis. The gradient of a shared
4 µm prior fixes the component sign. Make sure that the receipt shows this prior.

The oracle fits two affine corrections by dense augmented least squares on
71 shared observations on the four-node sampling lattice. It uses the
published tilt penalty of 0.1 per observation and ridge of 1e-9 per
observation. It blends the corrected fields analytically across the overlap.

The shared level has a weak constraint. Thus the absolute tolerance for the coefficients is 1e-7 turn.
The absolute tolerance for the decoded field is 3e-7 turn.
This value includes the effects of the fit and FP32 rounding for deltas with a magnitude below two turns.
The two relative tolerances are zero.

One node has no observation on either tile. A different node has an observation on one tile only.
Each run must include all 10,368 stored nodes and all 2,592 stored seam samples.
The observations must match the 10,367 expected observations exactly.

The check compares the observed reader and the stored reader for exact FP64 equality on that support.
Each view must have the exact grid shape and Boolean masks.

Compare the single pair with each of the two worst-seam summaries. Compare the seam
95th percentile with the analytic error. The tolerance allows one 0.001-turn
histogram bin and coefficient rounding.

The canonical NPY payloads in each chunk must be the same.
The decoded fields, geometry, signs, masks and seam reports must also be the same. The comparison excludes random generation names, ZIP metadata and timing.
It uses a tolerance of 1e-7 turn for levels and phase offset.
Global convergence and physical acceptance must each stay false. This check does not replace the separate absolute or free-gauge route.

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

The two arms start with the same synthetic 5 × 5 × 48 observations. Their
objective is the sum of squared differences from the observations plus
one quarter of the sum of squared nearest-neighbor gradient errors. The
target gradient is −1/16 turn per X step and zero on Y and Z. The observations cover all 1,200 nodes. Natural boundaries and the scalar observations give a
unique solution.

The reference method subtracts the target ramp independently of the solver.
Then it diagonalizes the Neumann problem with an orthonormal cosine transform.
The stationarity check uses a reflected Laplacian.

The reference starts at zero. The candidate solves two overlapping 5 × 5 × 32
restrictions independently with native FP64 Jacobi PCG. The second tile faces
the opposite direction. The native `scroll merge` command merges the two fields
and masks from the generated recipe. The experiment does not include the historical reader check above.

For the measured merge, `merge.stdout` must show `COMPLETE`, signs `[1,-1]` and the two orientation anchors as `coarse`.
The harness compares the published arrays with the CLI receipt.
Before the first global sweep, it reads `merged/field/data/field.npy` again.
Each node must have the same value as in the seed for the correction.

A coarse ramp determines polarity. Its values never enter the global
objective. The candidate requires full merged support and a finite
initial relative residual above 1e-9.

For a seed s, write u = s + d. Solve for d.
Each initial row target b becomes b − A s. The row weights and coefficients stay fixed.
Thus the public zero-start executable can use the two starts.

The two starts have the same hash for the physical objective. Each correction has its own problem hash and private
workspace. Keep the seed to decode its checkpoint. Neither workspace is
interchangeable with an unshifted production run.

Each arm uses multiplicative Schwarz with 96-node blocks.
After each published sweep the harness reconstructs u.
It evaluates the residual of the initial normal equations relative to the same zero-start norm. The stopping
criterion is 1e-9 within 32 sweeps. The native correction's own relative
norm has a different denominator and does not decide this comparison.

At each node the result must agree with the cosine solution to 1e-8 turn. The harness reads the published NPY array again before it records success.

Two warm-up pairs precede ten measured pairs in balanced order.
The pair-order seed is 723. Times include the tile solves, recipe and array
creation, actual merge and CLI startup. They also include correction
encoding, process startup on each sweep, checkpoint publication,
verification and result output. Fixture generation and the common
independent solution are outside both measurements.

Examine `protocol.json`,
`samples.csv`, `samples.json` and `report.json`. The paired timing screen
compares total elapsed time and uses 10,000 bootstrap resamples. Its status
is independent of `numerical_status`.

If convergence fails, the campaign stops and keeps the failed sample. Exit zero means numerical checks completed.
Production CT throughput, database recovery and hardware scaling remain
outside this experiment.

### Reproducibility and memory

After the measurements, the harness runs each arm once more in a new process.
It validates the digest, problem, partition and cursor of each generation
from zero through the committed sweep.
Continuous replay and a repeated absolute resume target must give the same sequence of generations.
For the candidate, each check reloads the seed from the associated merged field and reconstructs the published physical values.
The timed samples and the new run must agree on inputs, seed, correction, checkpoint sequence, output and sweep count.

The `restart` section in `report.json` records these identities.
It also gives the peak resident set size (RSS) in bytes for each adapter and for its largest child. The
measurements end before continuous replay. They can include pages inherited
at launch, exclude temporary storage and do not measure simultaneous
process-tree memory.

To examine one arm independently, append
`--audit reference` or `--audit candidate` to the command above. Its new
directory receives `restart.json` with no paired timing verdict.

### Historical observation

A historical Python run used a shared Linux x86-64 host.
Ten measured pairs passed the numerical comparison. The results of the two restarts agreed.

The tile seed reduced the sweep count from 13 to 8. End-to-end median times
were 310 ms from zero and 1,931 ms with tile initialization. The median
paired time ratio was 6.19 with a 95% bootstrap interval from 5.97 to
6.59. The worst field error was 3.644e-9 turns.

This synthetic case gives insufficient evidence for tile initialization as the default. The summary lacks
the exact CPU model, executable digest, compiler flags and dependency versions.
Before you compare runs, get these details from the source records of the campaign.
