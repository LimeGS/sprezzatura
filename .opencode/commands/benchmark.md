---
description: Compare a baseline and candidate under the existing measurement protocol
agent: scientist
subagent: true
---
Comparison: $ARGUMENTS

Follow AGENTS.md. Use .opencode/templates/experiment.md for the plan and
result. Check Hindsight for prior
decisions. Identify both revisions, an approved input and the acceptance
criteria before running. If any are missing, report the missing prerequisites.
For a paired CPU case follow docs/migration/benchmarks.md. Inspect the trusted
specification, adapters and independent verifier. Use build/benchmarks/paired
with freeze SPEC LOCK, run LOCK NEW_CAMPAIGN --case CASE and report NEW_CAMPAIGN.
Verify the lock digest independently before execution. Require at least two
warm-up pairs and ten measured pairs for timing acceptance. Require a valid
JSON report for this campaign and verify its status against the exit code:
0 PASS, 1 FAIL, 2 INCONCLUSIVE. Use the executable's exit code directly.
Treat missing, malformed or inconsistent reports as execution failures with
no timing verdict. Never infer speedup from a fixture.

For a stage estimate follow docs/guides/operations/benchmark.md and use
build/benchmarks/bench with approved inputs and a new --output path.
Check model availability for inference even in synthetic mode. Run each stream
with its own trusted digest. Synthetic coarse-only runs need no model.
If an executable is missing, report the build prerequisite to the parent.
Separate measured rates in
bench.json from extrapolated durations. Do not apply CPU timing gates to GPU runs.

Use isolated, unused output directories. Match hardware, threads, precision,
inputs, seeds and warm-up. Record the effective backend and commands.
Compare numerical outputs with the independent reference before interpreting
timings. Report sample count, median, spread, peak memory and discrepancies.
Label estimates and incomplete comparisons. Keep raw data outside Git.
