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

The [native release checklist](native-studio.md) describes the active campaign. Use a full checkout for the source audit. Keep Studio in its own locked environment. Studio uses the host solver library for checkpoint chunks. Its C++ execution checks require the retired CLI and historical Core modules to be absent.

Use `make qualify PLAN=1` to inspect the active matrix without allocating hardware or claiming a result. The release evidence check stays open until its independent requirements have been satisfied.

### Field verification and checkpoints

CTest runs `field-solver` and `field-checkpoint` directly against the CPU library.
They cover the streamed residual, encoded gauge, checkpoint codec, publication and writer lease.

Use `bash tools/oracles/run.sh` for the independent native [PCG and Schwarz checks](../explanation/oracle.md)
and [AMG check](../ref/native.md#resident-smoothed-aggregation-pcg).
The rational oracles are C++ programs; they do not use Python Core.

### Current GPU checks

Reserve GPU 0 for `make test-cuda` or GPUs 0 and 1 for `make test-multigpu`.
Set `SPREZZATURA_GPU_AUTHORIZATION` to the full reviewed commit SHA followed
by `:0` or `:0,1` respectively. Both targets use the
[extended GPU checks](ci-runner.md#extended-gpu-checks). They build the
native solver and CUDA plugin and install pinned test dependencies in a fresh
output directory. The two-device job runs the native two-device sweep replay
and SDK field checks, comparing fields and restarts. The split CT crop check
verifies two sweeps and refuses a changed device order.

## Local targets

For the separate minimal install, follow the [SDK profile](#minimal-sdk-profile).
For these examples, replace the upstream paths and select unused output directories.

```sh
make test-resume OUT=/tmp/sprezzatura-resume
make test-cpu OUT=/tmp/sprezzatura-cpu
make verify OUT=/tmp/sprezzatura-verification
```

- `test-cpu` covers the native tests, installed SDK checks, independent
  native oracles, SDK field checks, profiles, and decoded Schwarz FP32/FP64
  comparison. Tests run with CUDA hidden. `test-resume` is a smaller
  selection for checkpoint changes.
- `verify-lean` runs the pinned Lake proof build, the native axiom audit,
  the native certificate and packages. It uses no Python Core environment.
- `verify` combines the native CPU suite, Lean proofs and axiom audit,
  SDK/Studio checks, packaging and browser checks with the fast checks and
  catalog. It uses no Core Python restoration or historical comparison
  scripts. Fingerprints apply to this invocation only. This is local
  evidence. It does not authorize a release.

## Hardware and services

For hardware checks, follow the [current GPU procedure](#current-gpu-checks).
The [earlier wrapper](gpu-runner.md) is a separate path.

- `test-cuda` selects the single-device profile of the [extended checks](ci-runner.md#extended-gpu-checks).
- `test-multigpu` requires two idle, distinct physical GPUs.
  It checks field agreement and restart behavior. Use a separate study for production scaling.
- `runtime-check`, `contract-check` and `test-studio` use the same native API path.
  The [campaign](../../tools/qualification/qualification.cpp) builds and tests the CT target.
  It builds new distributions and checks them in isolated environments.
  It validates the Compose configuration, installs Studio from its lock and runs the Studio tests.
  It also installs the web dependencies, builds the client and runs `native_studio.sh --api-only`.
  Supply Docker Compose, uv, Node.js and npm. This path does not capture a parser from a CUDA image.
- `e2e`, `verify` and `qualify` install Chromium and run the [native Studio checks](../../tools/ci/native_studio.sh) with the browser.
- `qualify` adds the GPU checks, Studio checks and the browser/worker path
  to local verification. It uses freshly built distributions. Before
  accepting any result it also checks the phase, component identities,
  operation inventory and pending release evidence including real volumes,
  macOS and OIDC.
  See the [migration status](STATUS.md) for open gates.
  Review external receipts, hardware profiles, benchmark gates,
  recovery and physical evidence separately before a release decision.

### Reproduce the multi-GPU check

Use a clean checkout of the authorized revision. Reserve physical GPUs 0 and 1.
Set `REVIEWED_SHA` to the approved full commit ID. Set `RUN` to a private directory outside the checkout.
Choose an unused output directory. The [launcher](../../tools/ci/ci_gpu.sh) checks device usage and selects the UUIDs.
It sets device visibility and detects the supported GPU architectures.

```sh
test "$(git rev-parse HEAD)" = "${REVIEWED_SHA:?}" &&
  SPREZZATURA_GPU_AUTHORIZATION="$REVIEWED_SHA:0,1" make test-multigpu OUT="${RUN:?}/multigpu"
```

After a successful exit, check `result.json` and `SHA256` under `$RUN/multigpu`.
Keep `gpu-multi.json`, `gpu-multi.log` and the private GPU receipts together.
The native two-device replay binds the revision, physical device UUIDs,
runtime versions, compared fields and restart receipts. A dispatch result
alone is not hardware evidence; keep a trusted execution log and review the
receipts separately.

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
environment. The check compares installed distributions with the bootstrap inventory.
It runs `pip check` and checks the type marker and CLI help.
It plans the coupled CPU fixture and runs `python/sprezzatura/tests/sdk_integration.py` against that installation.
A successful receipt covers only the minimal SDK and its native process.
Science, CUDA and Studio have separate checks.

The Linux pilot and `make qualify` require the
[Python-free CPU runtime comparison](../ref/native.md#run-without-python-in-the-image)
on an Ubuntu x86-64 host with `jq` and a local Docker daemon. For a standalone
profile add `BARE_RUNTIME=1`. A null `bare_runtime` entry means this check
was omitted. Other SDK builds, including the macOS pilot, remain independent
of Docker.

The migration workflow checks the generated Studio client in the installed
job. The separate web job uses Node 22 and `npm ci` in `studio/apps/web`.
It runs Prettier, TypeScript and the Vite build.
Chromium tests cover retry identity, native inputs and mesh export against API fixtures.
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
for `core`, `engine`, `application` and `studio`. Use
`bash tools/repo/sources.sh --core-tree HEAD`, `HEAD:engine`,
`HEAD:apps/native` and `HEAD:studio`, respectively. The native `contract-check` does not produce this historical CUDA image capture.

OPS-012 requires passing comparisons on both CPU and CUDA.
The matrix fixture checks the CUDA image variant. That check alone does not exercise the CPU-only verdict in OPS-012.
Keep this criterion open until a specific comparison supplies the missing evidence.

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
The first two segments identify the comparator and the final segment names
the required observation. For `wf.scroll_surface`,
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
For `multigpu`, the [matrix](../../tools/qualification/matrix.cpp) checks the digest of `multigpu.log`.
It checks four segments. Run from 0 to 3 on one device and on two devices.
For the restart comparison, stop at 1 on one device. Resume from 1 to 3 on two devices.
The checkpoint digests must link the two segments. All three final field digests must agree.
A successful `gpu-multi` campaign alone does not supply this full release record.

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

## Native CT and installed CPU checks

Run `make test-ct SCIENCE_PYTHON=/path/to/science/bin/python OUT=/new/output`
to configure the C++20 CT target, exercise its ABI and compare the shared
library against the installed scientific sampler. Use the same SDK wheel as
the other installed jobs. The comparison requires successful package
identity and CTest checks. CPU verification and release qualification also
run this chain. See [local grid sampling](../guides/surfaces/native-ct.md).

The nightly Linux migration job builds the engine with CT, inference, workflow and offline suites enabled.
It runs CTest and the Colab workflow check. It runs clang-tidy when available.
The installed Studio, worker, REST, MCP and browser checks exercise that build.
The Apple Silicon native and SDK job requires a separate manual run.
See the [runner setup and dispatch instructions](ci-runner.md).
A workflow definition does not establish that a remote job ran.

## Installed checks

The Studio suite uses the newly built native engine through `STUDIO_TEST_ENGINE`.
The API path checks a disposable environment. It does not establish production readiness.

For local `make test-profiles`, set `WF_SOLVER_LIBRARY` to the absolute path of the matching solver.
See the [SDK guide](../ref/sdk.md#in-process-cpu-solve).
A CPU pass does not certify GPU rendering.

## Incremental CI

Each change passes through four tiers (GitHub-hosted `ubuntu-latest` for CPU and Lean suites, self-hosted `gpu-1` for manual GPU qualification):

| Tier | Trigger | Checks | Target |
|---|---|---|---|
| Local | Before a push | `make install-hooks`, `make check-local`, `make affected`, `make check-fast` | Under 1 minute |
| Fast | Pull request (branches and forks), push to `main` | Eight `ubuntu-latest` jobs: `plan`, `docs`, `native`, `workflow-cpp`, `python-lint`, `studio-web`, `studio-backend`, `fast` | 30-minute maximum job timeout |
| Lean | 06:30 UTC on `main`; manual | Proofs and axiom audit | 25 minutes |
| Nightly | 06:00 UTC on `main`; manual Linux run | Full Release CTest including SDK and fuzzers, Studio, sanitizers, clang-tidy when installed, coverage and installed science | Overnight |

`bash tools/repo/check.sh affected` selects the fast checks from the changed paths.
A pull request that changes only guides skips the engine build.
The 30-minute maximum job timeout starts when the runner starts each job.
Queue time is separate.
The nightly run tests the tip of `main`. A failure there blocks the next release.
GPU and Apple Silicon checks remain manual.
Check the tested commit and individual results before promotion.
The nightly pilot job builds the distributions.
It checks the SDK hashes before installation and runs the array checks in a fresh NumPy-only environment.
It checks the isolated products and compares the Python-free runtime. The installed
science job runs the full native suite and installed Studio/browser checks.
A passing job result stands on the executed receipt, not a cached outcome.

The separate [Lean workflow](../../.github/workflows/lean-pilot.yml) runs the
proof build and native axiom audit. Use its logs to assess that commit. A
passing proof job does not qualify runtime performance or deployment.
