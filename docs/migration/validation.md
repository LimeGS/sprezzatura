# Validation boundaries

Baseline A is the historical Python API and CLI. Its solver calls enter
`components/cli/src/winding_field/cli.py`, dispatch through the workflow,
reach `field.solve` and `block_solver.solve_blocks`, and use the single-writer
BlockStore to publish CHECKPOINT.json atomically. The default prepared command also
calls solve_blocks via field_workflow.py. The opt-in native path delegates
to PreparedRun and checks the independent scientific residual before export.
See [Studio](studio.md) for the other end of the product. The pilot implements a separate explicit weighted
row problem. It does not replace this pipeline.

## Frozen CPU experiment

The ramp, coupled and constant fixtures compare the decoded field with an
independent rational solve. The cases enforce exact support and hard anchors.
The [oracle](../../tools/oracles/exact.cpp) includes a fresh matrix residual, voxel
statistics, coordinate and per-case criteria. The coupled case tests long
edges in memory. No tile boundary or multi-block claim follows.

| Case | Maximum absolute difference from API, turns | Worst ZYX | Maximum difference from rational, turns | Relative residual |
|---|---:|---|---:|---:|
| Ramp | 2.6645352591003757e-15 | 1,0,0 | 1.942890293094024e-15 | 2.3354979120070897e-16 |
| Coupled | 8.881784197001252e-16 | 0,0,2 | 6.959633937868883e-16 | 3.020424308681467e-16 |
| Constant | 0 | All equal | 0 | 0 |

The ramp and coupled run produced identical checkpoint bytes after an
interruption. The constant is already stationary. Mutations cover missing
support, numerical changes, a corrupt generation and rehashed cursor errors.
Independent review exposed numerical underflow in small row products. The
old executable accepted a zero residual for a nonzero solution. The guarded
build refuses those inputs before publication. The SDK rejects a contradictory
successful report above tolerance plus one ULP. Rejections are tested. Keep the
same trusted binary on resume. See [native limits](../ref/native.md).

## Two-level Schwarz measurements

The historical Python harness ran on one Linux CPU with two
warmup pairs then ten balanced pairs per prepared 12-node problem.
Timing includes process startup, all durable sweep publications, reload and
in-process comparison against a precomputed exact rational solution.
The ratio is paired two-level over one-level time. Intervals use the
paired bootstrap. The executable and block widths are fixed within each
pair. Use the [C++ harness](../../benchmarks/coarse.cpp) and
[rational oracle](../../tools/oracles/exact.cpp) for new measurements.
Factor 2 is experimental. These runs say little about larger grids,
physical disk latency or GPU throughput.

| Case | One level median ms | Two levels median ms | Median ratio | 95% interval | Timing gate |
|---|---:|---:|---:|---:|---|
| ramp | 18.511 | 4.250 | 0.230 | 0.223–0.239 | PASS |
| coupled | 7.672 | 5.054 | 0.657 | 0.641–0.674 | PASS |

See evidence/multiscale for protocols, samples and verification records.
The 45-node reference uses the frozen Python CoarseSpace on the rational
normal matrix and performs ordered scalar updates. The complete historical
persistent solver is outside this comparison.

## Exploratory measurements

One warm-cache Linux x86-64 process campaign used two warmup pairs followed
by ten balanced pairs of the 12-node ramp. Per-sample elapsed time includes
the external verifier. The median was 2381.48 ms on the Python API adapter
and 196.19 ms on the native adapter, with IQR 153.64 and 42.28 ms. Median
adapter peak RSS was 228732 and 17920 KiB. These exclude descendant peak
memory. Python imported Torch and checked the reference repository. The
candidate invoked the executable and persisted a prepared problem's field.
The host was shared, and the pipelines do different preparation and I/O.
No solver throughput, total-memory, production or speedup claim is justified.
No promotion. See [protocol](../../benchmarks/ramp.md) and the delivered
`evidence/ramp-v3` directory. The v2 harness rejected a change to its verifier.
The corrected harness seals host metadata and verifies its own identity.

The staged [Radix experiment](studio-web-radix.md) reduced production lock
entries from 86 to 47. Installed bytes fell by 3,987,231. Compressed JS grew
by 1,356 bytes. No web default changed. Cold and warm installation statistics,
browser regressions and end-to-end timings remain open.

## Recheck original packages

Use separate, clean reference environments. Run each command inside its
original reference checkout. Confirm that isolated child processes can
import the installed packages.

1. For Core, install the test extra with the pinned checkout editable and CPU PyTorch.
2. Run the source CI commands, including `python -m pytest -q --cov=src --cov-report=term-missing`.
3. Run `python tools/verify.py --baseline 3107852b06012b55603d8ffd274ead4bee573999` in Core.
4. For the original CLI, install Core at `16b95c1` and the pinned CT dependencies.
5. Run `python tools/verify.py --baseline ce32ca0981124f48cdaff64d4c01411054ab105e` in the original CLI.
6. Inspect each step status and `core.matches_pin`.

These original verifiers exercise only the source references.
Original flags contain historical TIFXYZ approvals.
A parser check cannot establish end-to-end execution.

The evidence records a control-only Studio install and a separate combined
test environment for the original in-process fixtures. Run `make client-check`
and `make verify` from Studio in the documented environments. Use an isolated,
authorized container host for `make contract-check`, `make e2e`, `make smoke`,
`make backup` and `make restore-test`. Use the container capture for the
[deployed contract](qualification.md#release-evidence).
Check SQLite and PostgreSQL independently.

## Integrated CLI comparison

Export `REFERENCE_PYTHON` with the absolute path of the interpreter containing
the historical candidate CLI wheel and its science dependencies.
Run from a clean full checkout. Provide the local CLI
reference clone and a new output directory outside both checkouts.
The default comparison includes real CUDA execution. For the CPU subset,
append `--steps review,flags,golden,e2e-demo,cross-version`.

```sh
bash tools/qualification/verify_cli_import.sh --reference ../winding-field-cli --output /tmp/sprezzatura-cli-verification
```

The adapter checks the baseline commit and tree and constructs a disposable
local Git checkout of the [archived candidate CLI subtree](https://github.com/LimeGS/sprezzatura/tree/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli). The synthetic commit
allows the existing verifier to compare its normal root layout to the source
commit. `source.json` records the relation to the monorepo and the verifier
digest. Inspect each step in `receipt.json`, including `WARN` and the
installed Core pin. Review the requested steps, candidate, CUDA, historical
SLIM and full-comparison verdicts in `assessment.json`. An exit of 2 can
indicate an inconclusive comparison. Partial results cannot establish the
full comparison. Hardware and golden checks retain their original limits.
