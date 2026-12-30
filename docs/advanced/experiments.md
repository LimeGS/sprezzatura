# Compare two reconstructions reproducibly

Use this protocol for local research comparisons.
The [paired benchmark protocol](../migration/benchmarks.md) governs formal timing evidence.
A successful comparison does not qualify a release.

## Define the question

Select one change. For example, compare the same field extraction with and without a cell jump guard.
Record the expected effect and the cost to measure. Specify when to reject the change.

1. Freeze the input revision and calibration.
2. Separate development regions from evaluation regions before you tune the parameters.
3. Record shared fibres, surfaces, model training data and any uncertain lineage.
4. Specify the metric, unit, mask, denominator and decision limit for each outcome.
5. Select a baseline and an independent output directory for each run.

Use [evaluation splits](../guides/models/native-evaluation.md) to keep related sources together.
A split cannot detect unknown training overlap. Record that limitation.
Use new comparisons after a change to an acceptance limit.

## Classify the change

| Control | Likely effect | Compare |
| --- | --- | --- |
| Model weights, threshold, fibre selection or constraint weight | Changes the evidence used to estimate W | Support, pair counts, field agreement and held-out drift |
| Regularization, solver tolerance or precision | Can change the numerical solution or stopping point | Global residual, anchor error and field difference on common support |
| Level, offset, chart or guard | Changes the candidate, sampling or coverage | Mapped area, exclusions, stretch, field error and CT alignment |
| Window partition, hardware, batch or parallelism | Can affect both throughput and numerical behavior | Effective schedule, arithmetic, output differences, peak memory and time |
| Sweep retention | Changes recoverable history and storage | Retained generations, disk use and verification of the latest field |

## Keep the evidence

Use a separate private record for each run. Copy this outline into the experiment directory.

```text
Question and decision rule
Baseline and candidate revisions
Build options, binary and plugin identities
CT acquisition, bounds, grid, frame and input digests
Model and provider identities, precision and seed
Recipe bytes, command, working directory and effective device
Host, memory limit, worker count and storage
Warm-up, repetitions, timing boundaries and cache state
Convergence, coverage, failures, warnings and skipped stages
Receipts, verification output and reviewer observations
Decision, uncertainty and conditions for another run
```

Record original commands without secrets. Keep recipe and input paths for later recovery.
Use [event reports](../guides/operations/native-events.md) for attempt durations.
Use [stage benchmarks](../guides/operations/benchmark.md) to isolate throughput. Identify skipped model stages.
A whole-scroll estimate from a small sample remains an extrapolation.

Compare the same support first. Then report lost and gained coverage separately.
A lower error on fewer pixels can hide a failure on the excluded region.
Keep failed and inconclusive runs in the record. Review the candidate against the [failure atlas](../troubleshooting/atlas.md) before adoption.
