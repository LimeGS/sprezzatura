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
The CPU campaign also runs [field-buffers](../../python/sprezzatura/tests/native_buffers.py).

Use `bash tools/oracles/run.sh` for the independent native [PCG and Schwarz checks](../explanation/oracle.md)
and [AMG check](../ref/native.md#resident-smoothed-aggregation-pcg).
The rational oracles are C++ programs; they do not use Python Core.

### Current GPU checks

Reserve GPU 0 for `make test-cuda` or GPUs 0 and 1 for `make test-multigpu`.
Set `SPREZZATURA_GPU_AUTHORIZATION` to the full reviewed commit SHA followed
by `:0` or `:0,1` respectively. Both targets use the
[extended GPU checks](ci-runner.md#extended-gpu-checks). They build the
native solver and install pinned test dependencies in a fresh output
directory. The two-device job compares SDK fields and checkpoint history
on one and two workers, including restarts in both directions. The split CT crop checks
two sweeps and refusal of a changed device order.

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

See [the private GPU runner](gpu-runner.md) for the two-device procedure.

- `test-cuda` exercises eager and fused Schwarz on CUDA device 0, checks
  the reported hardware, runs the installed FP64 SLIM planar solve, and
  tests CUDA selection, cancellation and fresh-process resume. It never requests
  the historical CPU launcher. No automatic provisioning occurs.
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
Use the CUDA-enabled SDK environment. Export `SCIENCE_PYTHON` for the
installed identity check. Select `CUDAARCHS` for the new build.

```sh
make test-multigpu OUT="$RUN/multigpu"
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
for `core`, `engine`, `application` and `studio`. Use
`bash tools/repo/sources.sh --core-tree HEAD`, `HEAD:engine`,
`HEAD:apps/native` and `HEAD:studio`, respectively. The separate Studio
contract check still rebuilds the capture from the actual image.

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
# historical reference removed
# historical reference removed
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

The Studio host suite runs in a disposable test environment with read access
to the installed scientific packages for its in-process preview fixture. The
candidate API test captures parsers using the isolated SDK environment.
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
| Lean | 06:30 UTC on `main`; manual | Proofs and axiom audit | 25 minutes |
| Nightly | 06:00 UTC on `main`; manual Linux run | Full Release CTest including SDK and fuzzers, Studio, sanitizers, clang-tidy when installed, coverage and installed science | Overnight |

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
proof build and native axiom audit. Use its logs to assess that commit. A
passing proof job does not qualify runtime performance or deployment.
