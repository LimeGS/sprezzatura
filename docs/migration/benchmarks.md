# Paired CPU experiments

This harness measures one trusted POSIX CPU case per campaign. The harness alone establishes no Winding Field speedup. The synthetic copy tests validate the harness only.

## Before running

Use a dedicated runner with isolated reference, candidate and verifier installations. Keep the frozen protocol, dependencies and verifier on read-only storage outside the candidate's control. Record the lock digest independently. The local file seals detect accidental drift and do not authenticate an untrusted producer. Only run reviewed commands. The harness executes the supplied adapters directly, without a shell or sandbox.

Provide a JSON object with exactly these keys.

| Key | Meaning |
|---|---|
| `case`, `phase` | Nonempty case ID and phase |
| `input` | Absolute path to the frozen problem or input manifest. Include case-specific quality criteria, units, tolerances, masks, memory budget and seeds before timing |
| `warmups`, `pairs` | Even integer counts. Warmup pairs can start at zero. Measured pairs start at two. Timing acceptance requires at least two warmup pairs and ten measured pairs. |
| `timeout_s`, `threads`, `seed` | Positive integer timeout per process and CPU thread count, nonnegative integer seed |
| `reference`, `candidate`, `verifier` | Objects with `entry` (absolute executable), `implementation` (absolute file for the effective algorithm), `revision` (full lowercase Git SHA or SHA-256) and `dependencies` (list of absolute paths). Include scripts, external data, libraries and interpreter dependencies actually used |

### Runner interface

For a self-contained executable, set `entry` and `implementation` to the same file.
Supply different executables and implementations across roles.
Each runner receives two positional arguments, the absolute input and absolute output paths.
The harness uses a new directory, fresh `HOME` and `TMPDIR`, system `PATH`,
C locale, `SP_SEED` and fixed BLAS/OpenMP thread variables.
Use absolute paths for runtime interpreters.

1. Write one regular output file.
2. Include the actual implementation and backend provenance in the result.
3. Record preprocessing, transfers, solve, publication, iteration counts and memory for the phases in use.
4. Finish all work, including internal verification and durable publication, before returning zero.

### Independent verifier

The verifier receives the same paths. Validate the decoded result against
the frozen criteria. Include coverage, residual and memory constraints
when the case defines them. Verify implementation identity against observed
execution evidence. On success, return zero and emit one JSON object on stdout.

| Field | Accepted value |
| --- | --- |
| `status` | `PASS` |
| `backend` | `cpu` |
| `implementation_sha256` | SHA-256 of the role's locked implementation |
| `input_sha256`, `output_sha256` | SHA-256 of the input and verified result respectively |
| `metrics` | Nonempty object with the case measurements |

Fail the check on any discrepancy. The harness checks status and hashes.
The verifier owns scientific acceptance. Review its independence and all
transitive dependencies externally. Distinct wrapper bytes alone cannot establish independence.

## Commands

Use GNU Make, a POSIX C++20 compiler, OpenSSL 3 and the nlohmann JSON
and Boost headers. On Debian install `libssl-dev`, `openssl`,
`nlohmann-json3-dev` and `libboost-dev`. Build only the paired executable
with `make -f benchmarks/Makefile build/benchmarks/paired`.
`make bench-check` runs the CPU unit tests without the workflow libraries.
For all executables, first build the [native workflow](../../README.md#quick-start)
with `WF_WORKFLOW=ON`. Run `make bench-build BUILD=build/cpp` with that
build directory. `make bench-workflow-check BUILD=build/cpp` also needs
the native test targets, Bash and jq. Use a fresh binary directory when
switching builds (`BIN=build/other-benchmarks`).

Set `SPEC` to the protocol JSON path and `CASE` to its case ID.
Use new paths for `LOCK` and `NEW_CAMPAIGN`. Run from the repository root.

```sh
build/benchmarks/paired freeze "$SPEC" "$LOCK"
build/benchmarks/paired run "$LOCK" "$NEW_CAMPAIGN" --case "$CASE"
build/benchmarks/paired report "$NEW_CAMPAIGN"
make bench-check
```

The lock pins the native harness binary. Keep that executable for reporting.
Freeze a new lock after a rebuild or a change from the historical Python harness.
`make bench LOCK=... OUT=... CASE=...` and `make bench-report OUT=...` use
the default executable. Read the exit codes below from the executable directly:
Make maps a failed recipe to its own status.

The [harness test](../../tests/unit/bench_paired_test.cpp) runs a complete example
with real subprocesses. It exercises rejection of changed data, self-comparisons,
incorrect implementations, failed quality checks and altered samples.

## Interpretation

The harness adds adapter and verifier process durations in nanoseconds,
including launch through exit with a timeout watchdog. It retains both
durations separately. Integrity checks between launches fall outside the sum.
Input and binary hashing warms filesystem caches outside timing.
For each two pairs, the harness randomizes the first order between reference-first
and candidate-first. It reverses that order for the second pair.
Failed samples and raw logs remain on disk. Do not exclude or retry individual
samples. After host contamination, preserve the run and predeclare a new campaign.

Inspect `host.json`, `samples.csv`, `samples.json`, individual sample
directories and `report.json`. Before recomputing statistics, the report
checks the harness digest, host record, sample records and successful output bytes.

* Q equals candidate time divided by reference time. S is the reciprocal of Q.
* Time reduction in percent is 100 × (1 − Q).
* Summary statistics include medians and interquartile ranges.
  The 95th percentile requires at least 20 pairs.
* The percentile bootstrap resamples complete pair indices 10,000 times with
  the locked seed. It uses linear interpolation at 2.5% and 97.5%.

| Exit for run or report | Meaning |
| --- | --- |
| 0 | `PASS` for this single timing case |
| 1 | Failure |
| 2 | `INCONCLUSIVE` timing evidence on a valid invocation |

Timing acceptance requires all receipts, at least two warmup pairs and
at least ten measured pairs. The median Q must be ≤ 0.95. The lower
95% bound for S must exceed 1. The upper 95% bound for Q must be ≤ 1.05.
The harness cannot promote a default. Require separate evidence for multi-case
non-regression, contention, temperature, energy, process-tree RSS, cold starts,
GPU, multi-GPU and scientific qualification.

## Guarded storage

On Linux, use a fresh directory with
`build/benchmarks/row_storage /absolute/path/sprezzatura-native /new/campaign`.
The protocol fixes a diagonal 65,536-node problem, a 128 MiB child address-space
ceiling, two warm-up pairs, ten measured pairs and seed 723. It uses the paired
harness to balance order and bootstrap median time ratios. Each child starts
from a fresh process and publishes its session. The timing includes the parent
receipt and field check. The case verifies every node, the problem hash, energy,
convergence, output hash and generation hash. The paired reference uses the
same executable and partition with resident rows. The candidate spills rows.
Peak RSS comes from wait4 and includes the short fork phase before exec. A
shared host and anonymous temporary files limit interpretation of memory and
storage throughput. Do not promote a default based on this fixture.

The storage, spill and coarse comparisons require CPU FP64 multiplicative
Schwarz receipts with the expected partition and canonical WFROWS1 digest.
The integer storage fixtures have pinned canonical bytes. The [exact
oracle](../../tools/oracles/exact.cpp) generates the canonical ramp and
coupled inputs independently of the executable.
