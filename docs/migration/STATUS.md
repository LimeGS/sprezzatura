# Sprezzatura integration · 20261212-main-01

**Private candidate. Hold production.** P00 and the P02 import are closed
for this cut. P01 is the first incomplete qualification gate. Consult the
[release checklist](native-studio.md) before interpreting local results.

## Current workflow

- The 288 auxiliary Python files tracked at `c5ec3d1` have moved to native
  tools, shell checks, SDK or Studio tests. Tracked Python remains limited to
  the SDK and Studio. The 15 Colab workflows run Bash cells; two Python examples
  belong to the SDK. Regenerate older sheet renders before audit: both the field
  and mask need digests.
- The [standalone oracles](../../tools/oracles/README.md) check CPU results
  independently with native programs. The historical Core Python restore,
  comparison scripts, reference packages and their checks were removed.
  Enable `WF_FIBRE_QUALITY` and `WF_QUANT_OFFLINE` for the offline suites.
  The local installed Zarr differential passed 288 v2 and 384 v3 cases.
  The `vc_reader` source archive matched the checked-in CUDA lock pins.
  All 40 files under `src/vc_reader` matched the installed sources.
- [Fast CI](ci-runner.md#operation) tests the solver, CT and CPU inference
  with a 15-minute job limit. After two pilot timeouts, fast CI builds the
  tools first and runs four groups of checks. The full Release CTest suite runs in the
  Linux workflow. Linux and Lean run nightly and on manual dispatch.
- [Reconstruct a synthetic sheet](../tutorials/quick-start.md) with the C++ CLI.
  The Python SDK installs `sprezzatura-sdk`. The former Python CLI is archived.
  The [Python binding tests](../../python/sprezzatura/tests) run from the
  checkout. The SDK wheel contains only the package under `src/` and its metadata.
- Historical Core Python is not restored or used. `make test-packages` builds
  native artifacts and the SDK and Studio wheels. The Lean proofs remain in
  the checkout under `components/core/lean-verification`.
  Studio reads stored mesh chunks through the SDK. Archive and rollback
  validate every chunk with the library bound to the writer lease.
  The arrays SDK uses NumPy
  and `WF_SOLVER_LIBRARY` for stencil preparation and checkpoint validation.
  [Archive and rollback](../guides/field/checkpoint-migration.md) verify
  the traversal for interrupted first sweeps and preserve coarse corrections.
  Historical warm-start conversion remains unavailable.
- [Studio](../guides/studio/architecture.md) dispatches through the SDK and a
  private native worker queue. Use the [runbook](../guides/studio/runbook.md)
  for local checks.
- [Native inference](../guides/field/native-networks.md) supports the
  explicitly pinned [Qual V2](../guides/field/native-networks.md#qual-v2)
  and [ScrollPrize WSM v3](../guides/field/native-networks.md#winding-surface-v3)
  checkpoints. WSM v1 and v2 weights remain retired.
- [OpenCode](../guides/development/opencode.md) supports independent review,
  experiment records, handoff and documentation audits.

## Verification and limits

On `feat/reconstruct-cli` (base `8085fe1`), `sprezzatura reconstruct` and
`sprezzatura.commands.reconstruct` orchestrate fibre tracing, WSM inference,
field solving, spiral calibration, surface extraction, flattening, rendering,
and audit purely from flags, generating immutable configs under `configs/`,
storing stages in disjoint subdirectories, and publishing `RECONSTRUCT.json`
with `physical_review: "unassessed"`. Worker subprocesses receive per-child
`SPREZZATURA_NN_CHECKPOINT_SHA256` overrides without mutating parent `environ`,
and omitted `--wsm-sha256` / `--fibres-sha256` default to the published WSM v3
and `fibre-v2` (Qual V2) digests. Verified on CPU: Release `-DWF_WERROR=ON`
build (`sprezzatura`, `sprezzatura_sdk`, `sprezzatura-nn`,
`workflow_reconstruct_test`, `native_inference_chain`), targeted CTest
(`workflow-fibre_stream`, `workflow-winding_stream`, `workflow-reconstruct`,
`workflow-reconstruct-nn`, `workflow-volume`, `workflow-sheets`, `workflow-sdk`,
`workflow-sdk-python`), `native_inference_chain`, Python SDK tests (`31/31`),
`generate_commands.py --check`, `tools/ci/run_clang_tidy.sh` (`0` diagnostics
on `reconstruct.cpp` and `workflow.cpp`), `make docs-check`, `make docs-audit`,
and independent read-only diff re-review (`APPROVED` after fixing 5 blockers).
Pending: CUDA runtime, macOS arm64, full real-scroll evaluation, and
`make verify` release qualification.

On `feat/accept-qual-v2-checkpoint` (base `b16108f`), `sprezzatura-nn` accepts
explicitly pinned Qual V2 (`network_weights/`) checkpoints alongside
`fibre_unet/` checkpoints and rejects ambiguous archives containing both.
WSM v1 and v2 remain retired, and Qual V2 has no production qualification.
Verified on CPU: Release `-DWF_WERROR=ON` build (`sprezzatura`,
`sprezzatura-nn`, `nn_test`, `native_inference_chain`), targeted CTest
(`11/11`), `native_inference_chain` (including synthetic `network_weights/`
stream, unpinned rejection, and ambiguous rejection), real unmodified
`checkpoint_final.pth` smoke test (rejected without pin; `TRACED` with pin,
`8/8` windows, `73` ridge nodes), `tools/ci/run_clang_tidy.sh` on
`engine/src/nn/serve.cpp` (`0` diagnostics), `make docs-check`,
`make docs-audit`, and independent read-only diff review (`APPROVED`, static
only). Pending: CUDA runtime, macOS arm64, full real-scroll evaluation, and
`make verify` release qualification.

At `96e138a`, the qualification tooling rejects native route comparison
reports and their rows, including copies in restart history, and reads ctest
JUnit suites without the optional errors attribute. Fast checks and the
documentation site pass on `main`. `make verify` uses independent native
oracles, the native certificate checker and Lean proof plus axiom audit
without Python Core. Historical comparison scripts and reference packaging
were removed. The private matrix still reports 247 open requirements.

At `09c5f5c` on `feat/remove-python-core`, a clean-tree local `make verify`
passed all 35 jobs with Lean 4.19.0, native and field oracles, Lean witness
certification, installed SDK profiles and isolated wheel checks, Studio tests
and browser checks. The receipt has no failures, blocked jobs or
inconclusive results (`result.json` SHA-256
`f40326a00c02681f281b7170f4b1745564f1930c57924442310082e5adb4b912`).
This is local verification evidence, not release qualification. The private
matrix remains open.

At `f74b311` on `feat/remove-python-core`, a clean-tree local `make verify`
passed all 36 jobs, including the installed arrays SDK checks in a NumPy-only
environment (10 tests; log SHA-256
`3af2b1672d912c9601c5d22f12a06bcb9ea5d86128dd081d171535ee8200f3f9`).
The receipt is recorded at
[`records/evidence/native-verify-f74b311.json`](../../records/evidence/native-verify-f74b311.json)
with SHA-256
`615b90910a53455f6b3af0cd82614d4927d4f586d8db7b1cf7828634460a2a54`.
This is local verification evidence, not release qualification. The private
matrix remains open.

At `0c150c2` on `feat/remove-python-core`, a clean-tree local `make verify`
passed all 36 jobs, including the installed arrays SDK checks in a NumPy-only
environment (10 tests; log SHA-256
`0e4dddde38faafe5b0ea51edd41ab5658b0922217e66d79af850159f24a24ef0`). The receipt is recorded at
[`records/evidence/native-verify-0c150c2.json`](../../records/evidence/native-verify-0c150c2.json)
with SHA-256
`e45b717881c84d80cc85a4380edf15c448750f738932c5940aa49c96e02abafa`.
This is local verification evidence, not release qualification. The private
matrix remains open.

At `e382466` on `feat/remove-python-core`, a clean-tree local `make verify`
passed all 37 jobs, including the restriction/gauge parity oracle
(`field-restrict`, 8 tests; log SHA-256
`e34e1871f4c67fd4f96d47dce96c402a3260cd5418bd001eaab29cf1be9bb2a5`) and the installed arrays SDK checks in a NumPy-only
environment (10 tests; log SHA-256
`d7251bfb0294181096cda6db422b5434155ba286f62cd2928f0ca1c205842f9a`). The receipt is recorded at
[`records/evidence/native-verify-e382466.json`](../../records/evidence/native-verify-e382466.json)
with SHA-256
`5d841e899d7355aca830490122a359f2a7ac1ed8ee74fa88bab821032cf94a5d`.
This is local verification evidence, not release qualification. The private
matrix remains open.

At `457ac5f`, the private matrix used the reviewed revision and all four
component trees. It reported 247 open requirements: 240 operation checks,
the Studio inventory, five campaign checks and P01. Of the 60 historical
routes, 31 kept the same path, 17 had alternatives, eight had no mapping
and four were retired. No operation received credit for a route match.

The installed SDK passed 56 tests on Linux. The coupled case passed in
a rootless Docker scratch image with the previously built solver.
The ordinary and reference SDK and Studio wheels matched byte for byte
under the same file creation mask. The extracted source file contents
matched, but the compressed archives had different SHA-256 values.

At `64cda87`, all 112 Linux Release tests passed with the offline quantization
and fibre quality suites enabled. The tests used tmpfs for temporary data.

At `40b31c7`, the native and historical [SLIM profilers](slim-direct.md#pinned-comparisons)
produced identical UV hashes for seven meshes on each of two GTX 1660 cards.
The largest difference in initial or final FP64 energy was `1.78e-15`.
Other clients used the cards during the checks. Keep both profilers and exclude timing claims.

At `9dddd64`, the installed SDK passed 56 integration tests. The ordinary and
reference builds produced identical SDK wheels. The local Docker socket was
unavailable for the scratch image check. The science inventory
still lists one gap: historical block conversion needs an independent observation operator.

The installed SDK and historical producer agreed on the mask of 71 observed
nodes with zero anchor error. The SDK field differed from the analytic solution
by at most `3.30e-13` turns. The largest difference between producers was
`5.38e-13` turns or less. `FieldSource` returned the exact mask for the
historical field used in the comparison.
The masked corner test recovered `-0.5` turns. The extracted CPU solver and
reconstruction each initialized eight shared objects without Python or CUDA.

Two [paired ramp runs](benchmarks.md) on shared storage timed out with nine
and five valid pairs. The same protocol passed all ten pairs on tmpfs.
These measurements do not establish a general speedup.

WSM v3 specifies `zscore_nonzero`. The previous worker applied the v2
`scaled` input to that checkpoint. After the correction, the FP32 band,
orientation, refined phase and half-resolution phase matched the PyTorch
reference on two synthetic 32³ cubes, including one with zero padding.
The largest absolute difference divided by the peak absolute reference
value of each map was below `1.4e-5` on CPU and `1.3e-5` on a GTX 1660.
Both streams reused the completed window on replay. The backend
self-tests passed on CPU and on the GTX 1660 in FP32 in both layouts.

At `9bf1c3f`, refined phase on a padded PHerc0139 crop exceeded the
exploratory `2e-4` peak-relative limit on both backends. Constructing
the Compass mixing matrix in FP64 in PyTorch reproduced the discrepancy.
WSM v3 now uses the published FP32 matrix. Legacy fixtures retain FP64.
All four maps passed on the same crop. The largest peak-relative errors
were `7.60e-5` or less on CPU and `4.63e-5` or less on the GTX 1660.
The largest phase differences were below `0.000043` and `0.000027`
turns, respectively. Rounding gave the same nearest integer on all
17,408 nonzero samples. Full-scroll accuracy, physical sheet identity
and production qualification remain open.

Field construction now shares CT observations and supports threaded PCG on
regular CPU grids. Geometric cycles and CUDA Graphs are optional. See the
[benchmark procedure](../ref/field-cpu.md#measure-field-construction).
CUDA sweep recovery binds the graph profile and checks the loaded
library on Linux. Large-volume throughput and physical review remain open.

Candidate `ec7698a` passed `make verify-lean` with Lean 4.19.0. The audit
covered 280 declarations. All 153 bridge and related tests passed. The
installed wheel and source distribution each certified ten valid native
results and rejected ten altered results.

`make test-cuda` passed on a GTX 1660. The SDK compared ordinary launches
and CUDA Graphs in FP32 and FP64. The native replay checked recovery and
refused a changed graph profile. The maximum absolute field difference from
the CPU on the PHerc0139 crop was `4.12e-14`. Separate eager and fused
Schwarz checks passed in both precisions.

`make test-multigpu` passed on two GTX 1660 cards at the same revision.
The SDK reproduced the field and checkpoint history when it resumed
from one GPU on two and from two on one in both precisions. The split
crop checked two sweeps only. It did not reach global convergence.

The separate [Core comparison](qualification.md#current-gpu-checks) at
`ec7698a` rejected a run that used only GPU 0. At `f958a90`, the test
coordinated the two workers after warm-up. Both GPUs returned solves
in the full and resumed runs. The three final FP64 fields matched byte
for byte.

Studio storage recovery: see the [upload and backup rules](../../studio/README.md#upload-and-backup-recovery)
and [failure cases](../../studio/tests/integration/test_storage_recovery.py).
The project restore checks archive contents in scratch storage. It does not
restore a running installation.

Local restart measurement with `build/release/sprezzatura worker --once`:
an empty queue took 0.049 s. Three restarts with 10,000 synthetic completed
attempts took 2.05, 2.16 and 2.16 s on warm local storage. These measurements
exclude history generation. Keep all [queue records](../ref/native-worker.md)
together for digest checks. Measure cold storage on the target host before
setting a recovery deadline.

Candidate `9336d10` passed all 13 local steps. The
[pilot result](../../records/evidence/private-cpu-9336d10.json) identifies
the tested binaries, images and logs. All eight starts matched across
CLI, SDK, HTTP, MCP and Chromium for the selected products. Two starts
paused. The PHerc0139 replay had zero maximum XYZ deviation. Physical
review remains unassessed. The isolated PostgreSQL upgrade and rollback
rehearsal passed with synthetic data.

The P0 branch starts at `c4335f5`. The [private CPU pilot](native-studio.md#private-linux-cpu-pilot)
requires a trusted HTTPS origin, two OIDC identities, a private project and
a verified backup from the running deployment. These inputs were unavailable.
Keep private access closed. The private matrix has 240 operation checks and
seven global checks open.

The [fibre CPU evidence](https://github.com/LimeGS/sprezzatura/blob/1f5d45c068a63b9c35d9c647d3f62f680c3aad5f/records/evidence/native-fibre-cpu.json)
records synthetic SDK-072 and SDK-082 checks on `15ab3f0`. The engine and
integration test sources match `020114d`. The contact check covers both
Z orientations. The adapter comparison uses synthetic weights only.

Run `make docs-audit` for the current guides and `make docs-site` for rendered
links. See [contributing](../../CONTRIBUTING.md) for isolated product checks.
The [qualification plan](qualification.md) separates pilot results from
installed products, hardware measurements and release approval.

Open work includes reviewing the [historical operation comparison](../../records/native-operations.csv),
testing the actual deployment and validating sheet identity against real scans.
Keep measured performance specific to the tested profile.

## Records

Use [machine-readable state](../../records/state.json) for individual results,
[December integration notes](december-2026.md) for dated investigations and
[the earlier archive](../../records/status-history.md) for the original handoffs.
The published site includes a navigable copy of the earlier archive.
