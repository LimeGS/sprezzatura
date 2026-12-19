# Running a verification campaign

Use an isolated, disposable runner with a clean checkout. Never point a campaign
at a production deployment. Run commands from the repository root.
See the [operational contracts](../specs/operations.md) for acceptance criteria.

## Plan a run

1. Select the interpreters in [Environments](#environments).
2. Inspect the jobs, dependencies and missing inputs with `make qualify PLAN=1`.
   For a smaller plan, replace `qualify` with the target name.
3. Set `OUT` to a new absolute directory outside the checkout.
   Create its parent first. Without `OUT`, the launcher selects a temporary path.
4. Run the selected target without `PLAN=1`.
5. Retain the directory for review. Keep paths and service logs private.

A plan returns `NOT_RUN`. It does not import Torch, start containers or modify
the selected output. A zero plan exit confirms only plan generation.

## Inspect a result

The launcher writes a JSON record for each job. A blocked job can lack a log.
`result.json` records the revision, command fingerprints, requested backends
and individual outcomes. `SHA256` covers `result.json` alone. On Linux, run
`(cd "$OUT" && sha256sum --check --strict SHA256)` against the retained output.
Check each log and JUnit digest against its job record before using the data.

| Campaign status | Interpretation and next action |
| --- | --- |
| `FAIL` | Inspect the first failing job, its exit code and its log. Check the report format if the command returned zero. |
| `BLOCKED` | Resolve missing prerequisites or unmet dependencies. Independent jobs can still run. |
| `INCONCLUSIVE` | Check `skipped_tests` and `unverified_tree`. Restore the required device, OS or privileges, or repeat from a clean checkout. |
| `PASS` | Review the exact scope and commit. A result covers only the selected campaign. |

The launcher checks JUnit counters and records skipped test names and reasons.
Invalid or incomplete JUnit data cannot yield a passing check. The launcher
clears inherited pytest selection and historical launcher settings.
Failure takes precedence over blocked and inconclusive outcomes.
The launcher checks Git status at entry and exit and compares the final HEAD.
It cannot detect a transient change that leaves both checks clean.
After investigating a problem, repeat in a fresh output directory.

## Environments

The [native release checklist](native-studio.md) describes the active campaign. Use a full checkout for the archived source audit. For differential checks, install the [comparison wheels](isolated-products.md) from `make reference-packages`, Core test dependencies and the pinned vc-reader for the Zarr test. Set `CORE_PYTHON` and `SCIENCE_PYTHON` to that interpreter. Keep Studio in its own locked environment. Studio uses the host solver library for checkpoint chunks. Its C++ execution checks require the retired CLI and Core modules to be absent.

Use `make qualify PLAN=1` to inspect the active matrix without allocating hardware or claiming a result. The release evidence check stays open until its independent requirements have been satisfied.

### Field verification and checkpoints

CTest runs `field-solver` and `field-checkpoint` directly against the CPU library.
They cover the streamed residual, encoded gauge, checkpoint codec, publication and writer lease.
The CPU campaign also runs [field-buffers](../../python/sprezzatura/tests/native_buffers.py).
Core calls the installed SDK for native block solves and reads back the saved field and support mask.

Use `bash tools/oracles/run.sh` for the native [PCG and Schwarz checks](../explanation/oracle.md)
and [AMG check](../ref/native.md#resident-smoothed-aggregation-pcg).
For historical comparisons, [replay the pinned Python oracles](../explanation/oracle.md#historical-core-comparison)
with `CORE_PYTHON` for the upstream checkout or `SCIENCE_PYTHON` for installed AMG.

Use an isolated environment with the current SDK and reference Core.
Set `WF_SOLVER_LIBRARY` to the matching host library. The checkpoint comparison
also requires the historical Python CLI from `d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2`.
Run [native_global.py](../../python/sprezzatura/tests/native_global.py) to compare the SDK with the independent Core field operator.
Run [native_checkpoint.py](../../python/sprezzatura/tests/native_checkpoint.py) to compare the SDK writer with Core readers and test CLI budget extension.

The [prepared workflow test](../../python/sprezzatura/tests/native_prepared.py) compares two installed producers.
Install the current SDK and reference Core in `SCIENCE_PYTHON`.
In a separate environment, install Core, CLI and SDK from the same historical revision.
Export `SPREZZATURA_PREPARED_REFERENCE_PYTHON` with that environment's absolute Python path.
Use a private copy of the CPU build for both tests. Put its `sprezzatura-native` on `PATH`
and set `SPREZZATURA_LIBRARY` to its `libsprezzatura`. Rebuilding in place can invalidate a session.

```sh
"$SCIENCE_PYTHON" -I python/sprezzatura/tests/native_prepared.py \
  NativePrepared.test_cross_frontend NativePrepared.test_masked_free_node
"$SPREZZATURA_PREPARED_REFERENCE_PYTHON" -I python/sprezzatura/tests/native_prepared.py NativePrepared.test_historical_mesh
```

The first case checks the current SDK field against the analytic solution and the historical producer.
The SDK receipt reports `max_abs_error` against the analytic solution and
`max_abs_vs_historical` against the field published by the historical producer.
It passes the original historical receipts to the [Studio reader](../../studio/tests/standalone/native_observation.py)
with `-I -S`. Expect `PAUSED`, `FAILED` for the stale receipt and `COMPLETE` for the resumed generation.
The masked corner has one free value. Its three edge weights are 2, 1 and 1.
Both producers must return −0.5 turns there. Removing its weight would give −0.6 turns.
The historical mesh case checks `extract()` and requires the CLI mesh dependencies, including `scikit-image`.
To record the two producers and the historical mesh separately, set
`SPREZZATURA_CROSS_FRONTEND_RECEIPT` and `SPREZZATURA_PREPARED_RECEIPT` to distinct new files.

### Current GPU checks

Reserve GPU 0 for `make test-cuda` or GPUs 0 and 1 for `make test-multigpu`.
Set `SPREZZATURA_GPU_AUTHORIZATION` to the full reviewed commit SHA followed
by `:0` or `:0,1` respectively. Both targets use the
[extended GPU checks](ci-runner.md#extended-gpu-checks). They build the
native solver and install pinned test dependencies in a fresh output
directory. The two-device job compares SDK fields and checkpoint history
on one and two workers, including restarts in both directions. The split CT crop checks
two sweeps and refusal of a changed device order.

The Core [Schwarz precision checks](https://github.com/LimeGS/sprezzatura/blob/2a158bd47a8ef9ac188b89c1467e47cd8d433306/components/core/benchmarks/winding/schwarz_precision.py)
run separately with `--device cuda:0` and `--kernel eager` or `--kernel fused`.
For the separate Core comparison, set `RUN` to an existing private directory
outside the checkout. Keep both devices reserved.

```sh
make test-multigpu PYTHON=python3.12 OUT="$RUN/multigpu"
```

After `make` succeeds, check `result.json`, `SHA256` and
`gpu-multi/receipts/checks.txt` under `$RUN/multigpu`. Select both physical
UUIDs in `CUDA_VISIBLE_DEVICES` for `compare-gpus`. Use a new log.

```sh
(set -C
 PYTHON="$RUN/multigpu/ci-python/bin/python" bash tools/qualification/qualification.sh compare-gpus > "$RUN/multigpu.log")
```

The standalone command emits the measurement only. The second colour
starts two solves together to exercise both workers. The
[checkpoint and field checks](#reproduce-the-multi-gpu-check) still apply.

## Archived qualification procedure

The remaining material documents earlier evidence formats and the pre-migration deployment for historical review. Do not install the old CLI or use these historical launch commands to deploy the native stack.



Use absolute paths. The four interpreter overrides default to `PYTHON`.
For `cli-cpu`, select a host without `/opt/vc3d/AppRun`. The launcher
blocks this job when it detects that historical executable.

| Variable | Environment or checkout |
| --- | --- |
| `PYTHON` | Root packaging environment from the [README](../../README.md), default `python3` |
| `CORE_PYTHON` | Core test stack |
| `SCIENCE_PYTHON` | Matching Core, CLI and SDK wheels plus test dependencies |
| `REFERENCE_PYTHON` | Historical A reference with Core 2.1.0 at `16b95c1` |
| `ACTIVE_REFERENCE_PYTHON` | Separate A1 reference with Core 2.1.1 at `9e43c8a` and CLI test dependencies |
| `CORE`, `CLI` | Read-only upstream checkouts for reference comparisons. Both apply to `verify` and `qualify`. |

The two reference pins have matching module hashes and different distribution
versions. The `installed-identity` job checks the candidate wheels before
the SDK and installed CLI tests. For full CPU and restart runs, the launcher builds
a native binary under `OUT`. It adds that directory to PATH for the installed client.

The upstream `test_installed_core_matches_frozen_source` requires the
original standalone Core commit, so `cli-frozen-core` runs that exact test
with `ACTIVE_REFERENCE_PYTHON`. The full CPU suite requires this test.
The narrower restart and CT suites omit it.
The candidate CLI suite uses `SCIENCE_PYTHON`. Both jobs retain their own
JUnit reports and require candidate installation identity.
The published Colab export and restart run in `cuda-cli`.
The `cuda-notebook` job exercises the integrated SDK, checks the native CUDA
library digest, exports the extracted turn and rechecks its receipts on resume.
The CPU notebook job runs the same form inputs with the native CPU solver
and compares spiral products against the installed command.

The full CPU suite records the [portable comparison](golden-cpu.md#portable-numerical-comparison)
under `portable-cpu/`. The migration workflow requires the
[exact CPU profile](golden-cpu.md#private-linux-ci), the portable comparison and
[isolated installs](isolated-products.md) on the same revision.
Release qualification also requires the separate historical `--recorded` replay.
Qualification
receipts include both source lock hashes. Keep historical A/B records
separate from the active A1/B1 campaign.

The installed-identity gate checks the recorded Python inventory, import
resolution and tracked resources for the three installed distributions.
The full CPU path ran the [AMG comparison](../ref/native.md#resident-smoothed-aggregation-pcg)
and the installed [prepared workflow](../ref/sdk.md). The historical `verify` and
`qualify` targets also compared a [stored tile merge](../explanation/tiles.md#historical-stored-tile-comparison)
against reference A using `REFERENCE_PYTHON` and `CLI`.

Full CPU campaigns build the C++ field library and run the native test,
[SDK comparison](../ref/field-sdk.md) and [synthetic CT pipeline](../ref/field-pipeline.md).
They build the optional Qual and geometry targets. The `native-crops` job
pins the two CMake libraries for the installed tests. Ordinary CLI jobs
clear the opt-in selectors before launching reference cases.
The CUDA and multi-GPU campaigns require a C++20-capable CUDA toolkit.
For local `make test-cuda`, `make test-multigpu` and `make qualify`,
the launcher checks `SPREZZATURA_GPU_AUTHORIZATION` before starting
each hardware job. After reserving physical device 0, set the value to
the full reviewed commit SHA followed by `:0`. Use `:0,1` only when
both physical devices are reserved. This permits both job widths.
Missing or mismatched authorization blocks the job. The launcher selects
physical indices on the host and sets visibility for the child processes.
Dry plans and CPU jobs need no reservation.
Set `CUDAARCHS` to the actual device architectures for the fresh CMake build.
Both run [the one-device comparison](../../python/sprezzatura/tests/cuda_field.py). The multi-GPU
campaign also checks [worker activity and restart](../../python/sprezzatura/tests/cuda_multi_field.py)
on ordinals 0 and 1. Keep the GPU SLIM and real-volume evidence separate.

## Local targets

For the separate minimal install, follow the [SDK profile](#minimal-sdk-profile).
For these examples, replace the upstream paths and select unused output directories.

```sh
make test-resume OUT=/tmp/sprezzatura-resume
make test-cpu OUT=/tmp/sprezzatura-cpu CORE=/path/to/winding-field
make verify CORE=/path/to/winding-field CLI=/path/to/winding-field-cli OUT=/tmp/sprezzatura-verification
```

- `test-cpu` covers the native, installed SDK and CLI route, rational
  oracles, Core tests and coverage, installed CLI tests, and decoded
  Schwarz FP32/FP64 comparison. The full CPU campaign runs the installed
  `scientific-sdk` case with `--sheets` to publish LSCM UV and CT products
  from the synthetic reconstruction. This requires a readable memory cgroup
  on Linux. The shorter `PYTHON="$SCIENCE_PYTHON" bash tools/qualification/qualification.sh field-sdk`
  check stops at the atlas for this fixture. Tests run with CUDA hidden. Explicit
  references enable the frozen Python comparison. `test-resume` is a
  smaller selection for checkpoint changes.
- `verify-lean` runs the pinned Lake build, axiom audit, bridges, precision
  test and native witnesses from newly installed Core wheel and source
  distributions. Use the pinned toolchain on PATH and a compatible package
  index or offline wheelhouse for build and runtime dependencies.
- `verify` combines the CPU and Lean suites with the fast checks, catalog,
  profile validation and frozen CLI CPU verifier. It selects the Core test
  suite once, runs only the additional Lean bridges, and builds and tests
  the native executable once. Fingerprints apply to this invocation only.
  This is local evidence. It does not authorize a release.

## Hardware and services

See [the private GPU runner](gpu-runner.md) for the two-device procedure.

- `test-cuda` exercises eager and fused Schwarz on CUDA device 0, checks
  the reported hardware, runs the installed FP64 SLIM planar solve, and
  tests CUDA selection, cancellation and fresh-process resume. It never requests
  the historical CPU launcher. Comparisons that need that executable
  remain a separate historical control. CLI verification reports missing
  historical evidence independently. No automatic provisioning occurs.
- `test-multigpu` requires a clean checkout, a CUDA build of Torch with
  device UUIDs, and `nvidia-smi` access to two distinct physical GPUs.
  The Core coloured Schwarz fixture runs three sweeps on one GPU, then
  on both GPUs. A third run stops at the first committed sweep on one GPU
  and resumes on both from that checkpoint. All three final FP64 fields
  must be finite and byte-identical. The fixture tests reproducibility and
  recovery. It does not measure production scaling or run the separate
  [SLIM real crop and CT export checks](slim.md).
- For Studio, set `WINDING_FIELD_CLI_IMAGE` to the candidate CUDA image
  matching the verified contract. Provide Docker access.
  [Capture the Studio contract](image.md#capture-the-studio-contract) in advance.
  Activate the Studio toolchain including its
  dedicated virtual environment and web dependencies. Set `PACKAGES`
  to the verified distribution directory or let the campaign build one.
  `runtime-check` delegates to Studio's image and runtime check.
  `contract-check` also checks the generated client. `test-studio` runs
  Studio verification and the explicit candidate API checks. `e2e`
  requires the runtime and contract checks before starting Studio's
  browser suite and live smoke test. Shut down the disposable stack with
  `make -C studio dev-down` after examining the logs.
- `qualify` adds the GPU checks, candidate CLI comparison, Studio checks
  and the browser/worker path to local verification. It uses freshly
  built distributions. Before accepting any result it also checks the
  phase, component identities, operation inventory and pending release
  evidence including real volumes, macOS and OIDC.
  See the [migration status](STATUS.md) for open gates.
  Review external receipts, hardware profiles, benchmark gates,
  recovery and physical evidence separately before a release decision.

### Reproduce the multi-GPU check

Select two authorized physical GPU UUIDs in `CUDA_VISIBLE_DEVICES`.
Set `RUN` to an existing private directory outside the checkout.
Use the CUDA-enabled Core test environment. Export `SCIENCE_PYTHON` for the
installed identity check. Select `CUDAARCHS` for the new build.

```sh
make test-multigpu CORE_PYTHON="$CORE_PYTHON" OUT="$RUN/multigpu"
```

After a successful exit, check `result.json` and `SHA256` under `$RUN/multigpu`. Keep
`multigpu.json` and `multigpu.log` in the same directory. Include both
relative paths and SHA-256 digests in the campaign's `multigpu` artifacts.
The checker requires the `multi-gpu` backend, exit code 0 and the same
measurement in the job JSON and its verified log. This measurement binds the
revision, hashed physical device UUIDs, runtime versions and four execution
segments. Each segment reports its committed boundaries, tensor counts,
synchronized elapsed time, peak PyTorch allocations and decoded field hash.
The release checker rejects a status-only receipt, missing GPU work, broken
checkpoint handoff or differing final fields. Keep a trusted execution log
as the receipt alone cannot authenticate hardware.

## Minimal SDK profile

Run `make test-profiles OUT=/new/path` with Python 3.12, the root build
dependencies from the README, and the candidate `sprezzatura-native` on
PATH. The [SDK profile check](../../python/sprezzatura/tests/sdk_profile.py)
exports the committed SDK tree twice, sets SOURCE_DATE_EPOCH
to its last commit time and runs `python -m build --no-isolation` in fresh
directories. It requires byte-identical wheels and equal source paths, file
modes and file contents in the two source distributions. Archive timestamps
can differ. Keep the first pair under `dist/` with `summary.json`.

The wheel is installed with `--no-index --no-deps` into a fresh virtual
environment. The check compares installed distributions to the bootstrap
inventory, runs `pip check`, checks the type marker and CLI help, plans the
coupled CPU fixture, and runs `python/sprezzatura/tests/sdk_integration.py` against that install.
A successful receipt covers only the minimal SDK and its native process.
Science, CUDA and Studio have separate checks.

The Linux pilot and `make qualify` require the
[Python-free CPU runtime comparison](../ref/native.md#run-without-python-in-the-image)
on an Ubuntu x86-64 host with `jq` and a local Docker daemon. For a standalone
profile add `BARE_RUNTIME=1`. A null `bare_runtime` entry means this check
was omitted. Other SDK builds, including the macOS pilot, remain independent
of Docker.

The migration workflow checks the generated Studio client in the installed
job. The separate web job uses Node 22 and `npm ci` in `studio/apps/web`,
then runs Prettier, TypeScript, the Vite build and selected Chromium cases
for retry identity, native inputs and mesh export against API fixtures.
Live browser and worker acceptance remains part of the release campaign.

The receipt includes artifact and native file sizes, installed SDK file
bytes, installation and build durations, and measurements for two launches
in fresh processes. Import timing covers the Python import. Peak RSS covers
the importing process up to that point. CLI help and plan durations include
process startup. The second launch may benefit from the OS file cache.
These observations do not establish a performance improvement.

## Release evidence

For a new release, set `QUALIFICATION_EVIDENCE` to a private campaign
directory outside the checkout. It holds `state.json`, `compatibility.csv`
and the evidence files listed in the state. The default is the checked-in
migration inventory. Its recorded revision and component trees describe
an earlier candidate. That inventory cannot qualify the current tree.
The integrated candidate's `monorepo` and each required check's `revision`
must equal HEAD. The component trees must match the lock and the Git trees.
Each required artifact path is relative to the campaign directory and
must name a nonempty regular file with the specified SHA-256. Exclude
symlinks and parent directory segments from artifact paths. Both operation
inventories must have unique IDs and identical coverage. The CSV must
contain unique column names, including `operation_id`, `C_contract`,
`C_UI_API_MCP`, `C_execution` and `C_science`. Each row must have exactly
the declared number of fields. The campaign state and deployed contract
must use unique JSON keys. Each operation needs `PASS` in all four acceptance
columns. The checker expects phase `P12`. Retain the actual phase until
the required evidence exists.

The deployed snapshot's runtime identity must equal the adjacent
`runtime.lock.json` generated by Studio. The matrix checks its revision
against HEAD, its CUDA variant, the contract digest and the source trees
for `core`, `engine`, `application` and `studio`. Use the restored Core tree,
`HEAD:engine`, `HEAD:apps/native` and `HEAD:studio`, respectively.
The separate Studio contract check still rebuilds the
capture from the actual image.

### Operation products

The release matrix checks the [reviewed commands](../../records/compatibility.csv)
against the deployed invocations. The [original 59](../../records/compatibility-59.csv)
and `wf.scroll_surface` each need their own execution and scientific assessment.
A host route replay or a host CPU product report cannot populate this gate.
The same exclusion applies to the native route comparison and its individual
rows, including copies under `history`. A completed restart may record an
earlier pause there.

Use one private campaign directory. Record a nonempty `campaign` identifier
in `state.json`. Its `operation_evidence` object holds these entries.

| Entry | Required value |
| --- | --- |
| `matrix_sha256` | SHA-256 of the campaign's completed `compatibility.csv`. |
| `contract_sha256` | SHA-256 of the deployed `cli-contract.snapshot.json`. |
| `runtime_sha256` | SHA-256 of its adjacent `runtime.lock.json`. |
| `receipts` | Map each operation ID claiming either execution or science success to an execution reference. |

A reference contains a campaign-relative `path` and its lowercase `sha256`.
The checker reads each referenced JSON document from those exact bytes.
Each document must be a regular file of at most 16 MiB. Keep large products
in separate files. Use unique JSON fields and canonical paths without symlinks.

Both documents for an operation must agree on all of these fields.

| Fields | Required values |
| --- | --- |
| `candidate`, `campaign`, `attempt` | Full HEAD SHA, common campaign ID, unique nonempty execution attempt ID. |
| `operation_id`, `command`, `backend` | Operation ID, its reviewed `host_path`, effective execution backend. |
| `image_id`, `contract_digest`, `runtime_sha256` | Immutable Docker image ID, normalized parser digest, runtime file digest. |
| `status`, `skipped` | `"PASS"` and `false`. |
| `products` | Nonempty map of actual product paths to SHA-256 values. Include the captured result for a read-only command. |

The execution document uses `schema` value `sprezzatura-operation-execution-v1`.
It records integer `exit` zero, `fallback` false and `requested_backend` equal to
`backend`. Its `assessment` is a reference to a separate document with
`schema` value `sprezzatura-operation-assessment-v1`. That document records
`reopened` true and a nonempty `checks` map. Each named scientific check
must have the result `"PASS"`. Include the exact assertion listed for the
operation in [operation-checks.json](../../records/operation-checks.json).
The first two segments identify the comparator in
[operation_science.py](https://github.com/LimeGS/sprezzatura/blob/b2fd36dc8a1ecc0592647b7349c203a0ff1da8dd/tools/qualification/operation_science.py) or
[operation_research.py](https://github.com/LimeGS/sprezzatura/blob/b2fd36dc8a1ecc0592647b7349c203a0ff1da8dd/tools/qualification/operation_research.py).
Use the [historical replay](operation-replay.md#run-the-installed-operations-on-synthetic-inputs)
to inspect those checks in isolation.
The final segment names the required observation. For `wf.scroll_surface`,
the assessment must record
`operation_science.check_surface_maps.reduced_windows_match_full_resolution_maps`.
A dispatch result alone leaves the check outstanding.

Keep each attempt's product paths separate. Read-only commands can retain their
own captured stdout. The gate rejects reused files, including hard links, and
reserves the campaign metadata, image lock, contract, matrix, check artifacts,
execution receipts and assessments. These documents cannot serve as products.
A stale assessment, mismatched attempt or skipped check leaves the operation
outstanding. The gate rehashes the products and checks the verdict bindings.
The operator must run and review the scientific comparators on the actual
products. The gate cannot authenticate the observer or rerun those experiments.

### Other release checks

The release matrix requires a hashed `.json` receipt for each of
`real-scroll-qualification`, `macos-arm64`, `playwright-oidc-stack`,
`gpu-slim-hardware` and `multigpu`. Each receipt must name the gate in
`check`, the full HEAD SHA in `candidate` and `PASS` in `status`.
The artifact list may include logs and additional JSON results. All
declared JSON files must parse with unique keys and every receipt naming
the gate must agree. Keep previous attempts in separate campaigns. This stricter
requirement applies to release qualification only. It checks consistency
with the submitted evidence. It cannot authenticate its producer or
independently reproduce the underlying experiment.

To inspect a prepared inventory without running hardware jobs, set
`QUALIFICATION_EVIDENCE` to the campaign directory and run the following.

```sh
bash tools/qualification/qualification.sh check-matrix "$QUALIFICATION_EVIDENCE"
```

The matrix command reports unresolved checks in `outstanding`. Exit 2
indicates gaps. Exit zero means this consistency check found none.
A missing or unreadable inventory can stop the check before it prints a result.

The CLI product check requires passing CPU and resident CUDA results.
The optional historical comparison retains its own verdict in
`cli-reference/assessment.json`. A verifier exit of 2 is accepted for the
product check only if the historical comparison is the sole outstanding
item and the candidate comparison passed. The receipt retains that exit
code and the separate verdicts. No skipped pytest test is exempted.

## Native CT and installed CPU checks

Run `make test-ct SCIENCE_PYTHON=/path/to/science/bin/python OUT=/new/output`
to configure the C++20 CT target, exercise its ABI and compare the shared
library against the installed scientific sampler. Use the same three wheels
as the other installed jobs. The comparison requires successful package
identity and CTest checks. CPU verification and release qualification also
run this chain. See [local grid sampling](../guides/surfaces/native-ct.md).

The migration workflow runs the Linux installation with the CLI's hashed lock.
It tests CT, restart and cross-host transfer through surface generation.
The Apple Silicon native and SDK job requires a separate manual run.
See the [runner setup and dispatch instructions](ci-runner.md).
A workflow definition does not establish that a remote job ran.

## Installed checks

The installed Linux CPU job runs the historical CLI cases from
[the replay list](../../tests/data/cli-regressions.txt). Pytest must report all
242 cases, including six default-selection checks and one worker admission
check, with no skips.
This replay supplements the full CLI and reference campaigns. The Studio
host suite runs in a disposable test environment with read access to the
installed scientific packages for its in-process preview fixture. The
candidate API test captures parsers using the isolated CLI interpreter.
Neither fixture supplies a production image contract.

Linux and Apple Silicon exercise the shared solver with the minimal installed
SDK. Set `WF_SOLVER_LIBRARY` to the absolute path of the matching build when
running `make test-profiles` locally. See the [SDK guide](../ref/sdk.md#in-process-cpu-solve).

The reverse-order preparation fixture models three CPU slots.
Its memory settings admit two worker processes. A separate admission test checks that reserving
one parent slot on a two-CPU host limits this workload to one worker.
The saved-run export case checks the precise missing-CuPy error and absence
of a published sheet on the CPU-only runtime. CUDA campaigns set
WINDING_REQUIRE_CUDA=1 and require both publication and resume. A CPU pass
does not certify successful GPU rendering.

## Incremental CI

Each change passes through four tiers on `gpu-1` after activation:

| Tier | Trigger | Checks | Target |
|---|---|---|---|
| Local | Before a push | `make affected`, `make check-fast` | Under 1 minute |
| Fast | Pull request, push to `main` | `check-fast`, documentation, Release CTest for the solver, CT and CPU inference, and `verify-pilot` | 15-minute job limit |
| Lean | 06:30 UTC on `main`; manual | Proofs, bridges, installed certificate | 25 minutes |
| Nightly | 06:00 UTC on `main`; manual Linux run | Full Release CTest including CLI, SDK and fuzzers, Core, Studio, sanitizers, clang-tidy when installed, coverage and installed science | Overnight |

`bash tools/repo/check.sh affected` selects the fast checks from the changed paths.
A pull request that changes only guides skips the engine build. The 15 minutes
start when the runner starts the job. Queue time is separate.
The nightly run tests the tip of `main`. A failure there blocks the next release.
GPU and Apple Silicon checks remain manual.
Check the tested commit and individual results before promotion.
The installed science job caches uv downloads and native builds
for the locked CPU dependencies. The [cache fingerprint](isolated-products.md#hosted-cpu-dependency-cache)
covers the installation script, its uv pin, both dependency inputs and
the build environment. The key includes the runner architecture.
A workflow edit alone does not invalidate the cache.
The job still synchronizes with hash checking and installs the current
wheels into a fresh environment. A cache hit never replaces a job result.

The separate [Lean workflow](../../.github/workflows/lean-pilot.yml) runs the
proof build, axiom audit, bridges, precision checks and installed certification.
Use its logs to assess that commit. A passing proof job does not qualify
runtime performance or deployment.
