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
