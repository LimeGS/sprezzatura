# Prepared tile merge oracle

This CPU check compares the installed CLI and core against reference A on one
synthetic scroll. It starts from finished tile checkpoints. It covers the merge
and its readers, leaving tile inference, local reconstruction and initialization
of Schwarz from a merged field for separate experiments.

Use a candidate science environment containing installed CLI and core wheels.
Use a second interpreter with the original CLI-pinned core and the same
numerical libraries. Set CLI to the clean reference A CLI checkout recorded
in [the source lock](../provenance/sources.lock.json). The reference interpreter
takes the CLI from that checkout. Keep both interpreter paths inside their
virtual environments. Run from the repository root.

```sh
"$SCIENCE_PYTHON" -I -B tools/tiles_oracle.py \
  --reference-python "$REFERENCE_PYTHON" --reference-cli "$CLI"
```

For reader regression checks run
`"$SCIENCE_PYTHON" -m unittest discover -s tests -p 'tiles_readers.py'`.

The reference completes before the candidate imports the scientific stack.
Each uses the ordinary single-worker merge in a separate temporary directory.
The check requires no AFV export, CT data, model weights or GPU. It writes
one JSON verdict to stdout on success and exits nonzero on failure.

## Fixture and checks

The field decreases by 1/16 turn per X node on a 9 × 9 × 128 grid with 2 µm
spacing. Two tiles overlap across 32 X nodes. One is reversed. Each has
a level error and a slope error along every axis. The gradient of a shared
4 µm prior fixes the component sign. The receipt must confirm that the
component actually used this prior.

The oracle fits two affine corrections by dense augmented least squares on
71 common observations on the four-node sampling lattice. It uses the
published tilt penalty of 0.1 per observation and ridge of 1e-9 per
observation. It blends the corrected fields analytically across the overlap.
For this fixture the absolute coefficient tolerance is 1e-7 turn to allow
for the weakly constrained common level. The absolute decoded field tolerance
is 3e-7 turn, allowing for this fit and rounding of FP32 deltas below
two turns in magnitude. Both relative tolerances are zero.

One node is unobserved on both tiles and another on just one. Both runs
must retain all 10,368 stored nodes, exactly the 10,367 expected observations
and all 2,592 stored seam samples. The observed reader must return the same
FP64 values as the stored reader on that support. Both views require
the exact grid shape and boolean masks.
The sole pair and both worst-seam summaries must agree. The seam p95 must
agree with the analytic error up to a 0.001-turn histogram bin and
coefficient rounding.

The comparison requires identical canonical NPY payloads inside each chunk,
decoded fields, geometry, signs, masks and seam reports. It excludes random
generation names, ZIP metadata and timing. It checks levels and phase offset
to 1e-7 turn. The merge must leave global convergence and physical acceptance
false. This check does not replace the separate absolute or free-gauge route
criteria in the [Schwarz comparison](../components/core/benchmarks/winding/README.md).

## E2 experiment with tile initialization

Run the isolated CPU experiment from the checkout with the current installed
science wheels. The solver is the release build described in [native.md](native.md).
Choose an unused output path. Use a fixed CPU on a dedicated host for timing
decisions. The experiment never changes a production default.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$SCIENCE_PYTHON" -I -B benchmarks/tiles_e2.py \
  build/runtime/sprezzatura-native /tmp/new-tile-experiment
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
reversed orientation. The installed single-worker CLI merges the resulting
checkpoints using the same overlap, sign and tilt logic as the reader check
above. A coarse ramp determines polarity. Its values never enter the global
objective. The candidate must have full merged support and a nontrivial
initial residual.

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
The final field must agree with the cosine solution to 1e-8 turn at every
node. The harness rereads the published NPY array before recording success.

Two warm-up pairs precede ten measured pairs in balanced order. The seed is
723. Times include the tile solves, plan and map creation, actual merge and
worker startup, correction encoding, process startup on each sweep, checkpoint
publication, verification and result output. Fixture generation and the common
independent solution are outside both measurements. Inspect `protocol.json`,
`samples.csv`, `samples.json` and `report.json`. The paired timing screen
compares total elapsed time and uses 10,000 bootstrap resamples. Its status
is independent of `numerical_status`. Failure to converge stops the campaign
and retains the failed sample. Exit zero means numerical checks completed.
Production CT throughput, database recovery and hardware scaling remain
outside this experiment.
