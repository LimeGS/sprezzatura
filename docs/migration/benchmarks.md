# Paired CPU experiments

This harness measures one trusted POSIX CPU case per campaign. No Winding Field speedup has been measured. The synthetic copy tests validate the harness only.

## Before running

Use a dedicated runner with isolated reference, candidate and verifier installations. Keep the frozen protocol, dependencies and verifier on read-only storage outside the candidate's control. Record the lock digest independently. The local file seals detect accidental drift and do not authenticate an untrusted producer. Only run reviewed commands. The harness executes the supplied adapters directly, without a shell or sandbox.

Provide a JSON object with exactly these keys.

| Key | Meaning |
|---|---|
| `case`, `phase` | Nonempty case ID and phase |
| `input` | Absolute path to the frozen problem or input manifest. Include case-specific quality criteria, units, tolerances, masks, memory budget and seeds before timing |
| `warmups`, `pairs` | Even counts of warmup pairs and measured pairs. Use 2 and 10 or more. Shorter experiments remain exploratory |
| `timeout_s`, `threads`, `seed` | Positive integer timeout per process and CPU thread count, nonnegative integer seed |
| `reference`, `candidate`, `verifier` | Objects with `entry` (absolute executable), `implementation` (absolute file for the effective algorithm), `revision` (full lowercase Git SHA or SHA-256) and `dependencies` (list of absolute paths). Include scripts, external data, libraries and interpreter dependencies actually used |

For a self-contained executable set entry and implementation to the same file. Supply different executables and implementations across roles. Each runner receives two positional arguments, the absolute input and the absolute output. It runs in a new directory, with a fresh HOME and TMPDIR, system PATH, C locale, SP_SEED and fixed BLAS/OpenMP thread variables. Use absolute paths for runtime interpreters. Write one regular output file and finish all work, including internal verification and durable publication, before returning zero. Include actual implementation and backend provenance in the result. Record preprocessing, transfers, solve, publishing, iteration counts and memory in the result as applicable.

The independent verifier receives the same paths. Validate the decoded result against the frozen criteria, including coverage, residual and memory constraints when applicable. Verify the actual implementation identity against observed execution evidence. On success return zero and emit a single JSON object on stdout containing `status` equal to `PASS`, `backend` equal to `cpu`, `implementation_sha256`, `input_sha256`, `output_sha256` and a nonempty `metrics` object. Otherwise fail. The harness checks hashes and status. The verifier owns the scientific judgment. Review its independence and all transitive dependencies externally. Distinct wrapper bytes alone cannot establish independence.

## Commands

```sh
python benchmarks/paired.py freeze "$SPEC" "$LOCK"
python benchmarks/paired.py run "$LOCK" "$NEW_CAMPAIGN" --case "$CASE"
python benchmarks/paired.py report "$NEW_CAMPAIGN"
python -B -m unittest discover -s tests -p 'bench*.py'
```

Use new paths for the lock and campaign. The executable test in `tests/bench_paired_test.py` builds an entire example with real subprocesses and intentionally rejects changed data, self-comparisons, incorrect implementations, failed quality and altered samples.

## Interpretation

The paired time in nanoseconds sums the adapter and independent verifier process durations, including launch through exit with the timeout watchdog. Raw adapter and verifier times are also retained. Harness integrity checks between launches are outside the sum. Input files and binaries are hashed outside timing, warming filesystem caches. Each group of two pairs randomly starts with RC or CR then reverses order. Failed samples and raw logs remain on disk. No post hoc exclusions or retries are made. Preserve the failed campaign and predeclare another campaign if the host is contaminated.

Inspect `host.json`, `samples.csv`, `samples.json`, individual sample directories and `report.json`. The report checks the harness digest, host record, sample records and successful output bytes before recomputing statistics. Q is candidate time divided by reference time, S is its reciprocal. Time reduction in percent is 100 × (1 − Q). Summary statistics use medians, IQR and p95 from 20 pairs onward. The percentile bootstrap resamples complete pair indices 10,000 times with the locked seed, using linear interpolation at 2.5% and 97.5%.

Exit 0 for a run or report means the single-case timing screen passed. This requires all receipts, two warmup pairs, ten measured pairs, median Q ≤ 0.95, lower S bound > 1 and upper Q bound ≤ 1.05. Exit 1 reports failure. Exit 2 denotes insufficient or inconclusive timing evidence on a valid invocation. No automatic promotion is possible. Multi-case non-regression, host contention, temperature, energy, process-tree RSS, cold-start, GPU, multi-GPU and scientific qualification require separate evidence. No defaults change based on this screen.

## Guarded storage

On Linux, use a fresh directory with
`python benchmarks/row_storage.py /absolute/path/sprezzatura-native /new/campaign`.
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
