# Sprezzatura integration · 20261211-main-01

**Private checkpoint. Release qualification is open.** The code under review is
`7fb48a7cbfcd795c7546f45cd74d3e94d9ff6f4e` on `migration/p07-multiscale`.
P01 remains the first unmet gate. All three products still rely on Python
for parts of the original workflow. The autonomous engine covers prepared
CPU problems only. No deployment or remote write was performed.

| Product | Active identity |
|---|---|
| Core 2.1.0 | Git tree `aeefff15f74851626b94c84980da5e8a209749f8` |
| CLI 2.1.0 | Git tree `ae6bfd368340ffc3a9488778024ba37b55efef0f` |
| Studio 2.0.0 | Git tree `0a1c9d1788f0bf004d620c5934021fd16bbed85c` |
| Native Linux x86-64 | SHA-256 `081507892dde405bd9883f64e13d02e03323fdf647480dc0a17438c5dc8f5594` |
| SDK 0.0.1.dev0 | Python 3.11/3.12 standard library and the matching executable |

The source lock records the original Git commits. The local distribution
index binds the active trees to individual wheel and archive hashes. A second
build reproduced all three wheel hashes. All extracted source files matched,
although compressed source archive bytes differed. Scope and receipts are
in [state.json](state.json) and the delivery's evidence/multiscale directory and earlier guarded and integration directories. The Core, CLI and Studio trees are unchanged from 3343ea1.

## Phase status

| Phase | Verified work and remaining conditions |
|---|---|
| P00 | Frozen inventory, provenance, updated catalog and dependency audit passed. |
| P01 | CLI review, 1,482 options, demo and cross-version resume passed. Six diagnostic products matched, including 864 decoded nodes exactly. Three products remain blocked by missing cgroup visibility. The golden verifier failed and the native path reported a CUDA warning. |
| P02 | Core, CLI and Studio built from the same checkout. Candidate images and complete installed profiles still need qualification. |
| P03 | The local parser exposes 59 operations across 39 roots. Calibration, correction, cutting and spiral extraction have candidate bindings. The archived 55-operation contract remains a control. Capture from a verified runtime image remains open. |
| P04 | The command registry, public core imports, lazy optional dependencies, stage identity checks and observation SDK are integrated. Remaining CLI business logic and notebooks still require migration to the shared SDK. |
| P05 | Native locked snapshots, absolute budgets, stop signals, sweep notifications and replay checks passed. Event consumer reconciliation is still required. Cross-format compatibility and the full cache, prefetch and concurrency matrix remain open. |
| P06 | C++20 FP64 Jacobi PCG handles WFROWS1. The full operator and precision matrix and macOS arm64 remain open. |
| P07 | Guarded batches preserve distant coupling order. Global and restricted rows can use temporary files. The full field, diagonal and indices remain resident. Two-level trilinear correction and scale-bound restart passed on prepared rows. Full-volume streaming, mixed-precision storage, coarse support policies and tiles equivalence remain open. |
| P08 | The candidate selects the project's resident FP64 CUDA SLIM and cuDSS for native Linux flattening. Hardware execution, GPU field solver migration and multi-GPU qualification remain open. |
| P09 | Full-support observations convert to prepared rows. CT preparation, extraction, UV and TIFXYZ still require native migration and comparison on real inputs. |
| P10 | 280 declarations audited. All 153 selected checks passed in groups. Both installed distribution smoke tests passed. Isolating the source distribution run resolved the previous memory interruption. Lean certified four-node native PCG and both Schwarz fields and withheld certification after perturbation. General correspondence to every operator remains open. |
| P11 | Installed Studio passed 841 Python tests and 27 host candidate cases. All 22 selected local browser tests passed including empty audit history. The full browser suite encountered unavailable remote scan data. Live OIDC, worker images and production CT runs remain open. |
| P12 | Local bundle, package hashes and rollback are available. The production release remains blocked. |

## Two-level pilot

The [opt-in correction](../native.md) reduced sweeps on the frozen 12-node
ramp from 286 to 1 and on the coupled case from 66 to 12 at width 4
and 63 to 12 at width 5. All eight one-level and two-level runs passed
the rational checks. At 45 nodes, one full sweep differed by at most
1.544e-15 turns from rational projection and 2.221e-15 turns from a
reference using the frozen Python transfer and direct sparse solve.
These checks exercise prepared rows. Legacy block storage, sampled pairs,
AMG and real scroll data need separate evidence.

The first large diagonal comparison missed eight exact values by at most
4.441e-16 turns. A guarded final refinement resolved them. Regression
tests also cover duplicate CLI factors, the legacy response shape and
nonfinite numerical references. The final SDK passed 17 installed tests.
Earlier development results are under evidence/multiscale/initial.

## Numerical scope

In three FP64 PCG cases the largest difference against the frozen Python
solver was 2.665e-15 turns. Four ordered Schwarz cases passed the independent
oracle. The largest error against the exact solution was 3.5742964144e-11
turns on the ramp at ZYX (0, 0, 2). The worst relative residual was
9.52678e-13. Restarted and continuous results agreed. A two-level diagonal
case solved 65,536 nodes in 512 blocks with zero residual and 16,428 KiB
peak RSS under a 128 MiB address-space cap. Its dense matrix alone would
require 32 GiB. This case exercises sparse storage only. End-to-end real CT
speed and GPU memory remain unmeasured.

## Validation and next action

Run `bash CHECK.sh` from the unpacked private delivery. The check covers
archive integrity, source and distribution identities, the native oracle,
restart and the installed SDK. See [rollback](rollback.md) for recovery.
Repeat the frozen CLI golden verifier with a readable memory controller
before any release decision. See the [validation guide](validation.md)
and the machine-readable next commands for the remaining environment checks.

### Guarded CPU validation

The installed SDK passed 15 tests including SIGTERM and replay, altered
checkpoint vectors, oversized rows and mixed worker counts. The clean source
build and CMake release and sanitizer tests passed. Address and undefined
behavior checks ran with leak detection disabled. The source distribution
verifier ran in an isolated environment with system scientific dependencies
and the pinned compiler. The GitHub workflow was checked locally only.

In ten measured pairs after two warm-up pairs on the same CPU, the median
elapsed times including output checks were 199.82 ms resident and 209.96 ms
with row spill. Peak child RSS medians were 14,092 and 12,520 KiB. The paired
median time ratio was 1.043 with a 95% bootstrap interval of 0.972 to 1.061.
The speed criterion failed. File-backed rows remain opt-in. All 24 runs had
identical generation and output hashes. This is a diagonal input on a host
with memory-backed temporary storage. RSS omits host page-cache costs.

### Previous integrated product checks

The complete Core CPU suite passed 1,671 tests with 92.63% coverage.
The proof selection overlaps some test groups. No aggregate test count is
reported. The Studio browser cases ran against the host contract in local
development mode. The later dispatch policy change passed the complete
installed Python suite and the explicit contract selection. The isolated
pre-change reproducer returned 202 for operator retry, clone and experiment
launch. The integrated service returned 403 in all three cases.

### Previous paired dispatch benchmark at 3343ea1

On the same Linux CPU, the twelve-node ramp ran two warm-up pairs and ten
measured pairs pinned to CPU 8. Both versions converged in eleven iterations.
Median process time including verification was 1,352.95 ms for the Python
reference and 171.44 ms for the prepared executable adapter. Median adapter
peak RSS was 228,740 and 17,920 KiB respectively. Verification alone rose
from 80.65 to 82.10 ms. These runs include different import, preparation and
publication costs. CLI tests were active elsewhere on the same host.
The recorded paired median ratio of 7.93 applies only to this startup-heavy
fixture. It does not establish field solver speed, process-tree peak memory,
GPU performance or CT throughput. The protocol marks the result ineligible
for promotion.

Two CLI tests that passed at the frozen source regressed when CUDA was
requested before checking a changed CT or recording an empty CT failure.
The revised workflow validates the recipe first and resolves the GPU in
the native worker. A regression case also rejects any GPU probe before an
invalid resume configuration is refused. The remaining whole-sheet LSCM
failure reproduced on the frozen source and the candidate. The host lacks
a readable cgroup memory controller. No resource checks were disabled.

The final focused CLI pass ran 245 tests successfully and skipped five.
A separate broader selection stopped at the first failed resource check
after 260 passes and one skip. The full CLI suite is incomplete. The initial
concurrent runs of Core, Studio and CLI were interrupted by memory pressure.
The complete Core and Studio Python suites subsequently finished in isolated
environments. No hardware qualification follows from the CPU tests.

## Historical evidence through 2008076

The remainder records earlier attempts and open items at that revision. The phase table above supersedes these historical dispositions.

Work is local to the private Sprezzatura checkout. The evidence below covers
the Python products and C++ pilot through `86e26d370a8a4f1f6971103cb6126e4e40dad02a`.
The CUDA SLIM dispatch and image checks below cover CLI tree
`0994903287fa59b8b851d6a151d75e377dcc8a37` in monorepo commit
`3a355a456faf8a8d1cce4aeb930ee7d35f68bb8d`. Source history,
wheel hashes and image identities refer to different artifacts.

| Product | Frozen source | Verified use |
|---|---|---|
| Core 2.1.0 | `3107852b06012b55603d8ffd274ead4bee573999` | Installed CPU wheel, imported core test suite, independent field comparison |
| CLI 2.1.0 | `ce32ca0981124f48cdaff64d4c01411054ab105e` | Reference uses core `16b95c1b9d6879c9128b86315ba09368a0c8f649`, with identical Git tree to core above. Local wheel pins the staged core distribution. |
| Studio 2.0.0 | `f2dd65b675a577e1ebf332934c1a18a2d3e0fb5c` | Python suite used current science wheels in a combined test environment and the explicit historical B contract. Historical image declares CLI 2.0.3 and core 2.0.1. Production candidate image and contracts await qualification. |
| Standalone CPU and SDK | `047545ca34ecbfd4d13784dd8efc1f8cfda204ec05d2d97516e1f6a50d2d2425` | Linux x86-64 native executable SHA-256. SDK 0.0.1.dev0 launches the same binary for prepared full-support FP64 row systems. |

The immutable import at `6413a51647ddc15fd644cb1b91fb347265f32d90` accounts
for all 1,120 files. Six Git identities cover A, B and the historical pins.
A1 and B1 matched A and B at the source cut. Active component tree hashes
and accepted path changes live in [import provenance](../../provenance/import.json).
The [source lock](../../provenance/sources.lock.json) preserves the original identities.

## Integrated CUDA-default candidate

Checkout `d0e4c6a2b65339a9b44274189b8f0bc6e4f79de3` contains the reviewed CLI and Studio changes. Studio requires
an explicit candidate image, applies GPU routing at the flatten stage and checks
the solver source identity in the worker. New native jobs cannot substitute
the historical CPU executable. Resource preparation and rendering from committed
UV coordinates can run without CUDA. Use the candidate Studio runbook to build
and select the image. [GPU procedure](slim.md) · [Studio runbook](../../studio/docs/RUNBOOK.md)

All three local wheels and source distributions were rebuilt. The installed
Studio suite passed 834 tests with the staged core, CLI and Studio wheels.
A separate source-tree run showed a timing-sensitive monitor assertion (833
passed, one failed). It passed individually after checking the file timestamp
freshness condition. The installed CLI SLIM module passed ten tests and skipped four hardware cases.
The six pilot checks passed, including 41 root unit tests and the independent
numerical comparisons. The image has not run on NVIDIA in this environment.

The candidate CLI verifier preserved all 1,482 flags and passed demo and
cross-version resume. Its golden probe required 4,640 bytes with zero effective
headroom. The native end-to-end step reported WARN after seven LSCM levels.
The installed-package CUDA check exited nonzero because CuPy was unavailable.
Candidate GPU runtime, peak device memory and end-to-end CT export remain unmeasured.

## Checks and phase gates

| Phase | Evidence and outstanding gate |
|---|---|
| P00 | Source inventory, profile owners, static dependency and operation maps verified. See [catalog](catalog.md) and [Studio matrix](compatibility.csv). |
| P01 | Three exact-field fixtures passed with support, hard anchors, independent residual and restart checks. Historical core verifier passed all five steps. Native CLI reference verification has an unexecuted SLIM step. The historical golden step failed because the sandbox cannot establish effective cgroup memory. |
| P02 | Immutable source import and local distribution builds passed. The staged CLI sdist includes the requested notebook. The installed wheels ran the CPU demo. The full CLI suite, container install and isolated profile matrix remain open. |
| P03 | Fixed Studio’s CT reader identity, PostgreSQL backup URI handling and lock version. Removed an unused development validator. Historical contract has 55 operations. The host parser has 59, with four additions and nine changed. Candidate image introspection, operation dispatch and UI/API/MCP receipt checks remain open. |
| P04 | Minimal SDK and native entry point run. Full CLI restructuring, elimination of private imports and stage-specific identity remain open. |
| P05 | Native single-writer generations, an input-bound resume cursor, rollback on a disposable copy, corrupt checkpoints and invalid residual receipts were exercised. Historical multi-block session interchange remains open. |
| P06 | Standalone C++20 CPU Jacobi-PCG ran without Python or CUDA at execution time. Portable package tests on macOS arm64 and the remaining solver/operator matrix remain open. |
| P07 | Python Schwarz ran on a small 4×4×8 volume. Decoded FP32 and FP64 maxima versus the dense solve were 1.840e-7 and 1.401e-8 turns respectively. Autonomous multi-block Schwarz and out-of-core recovery remain open. |
| P08 | The CLI includes the project’s FP64 symmetric-Dirichlet GPU SLIM with CuPy, CUDA kernels and cuDSS. This host lacks an NVIDIA device. GPU solve, repeatability, UV quality, cuDSS memory and multi-GPU qualification are blocked here. |
| P09 | The prepared CPU pilot and CLI demo do not cover the full CT, surface extraction, UV and TIFXYZ matrix. Flatboi is a historical comparison for SLIM. The CUDA candidate requires a real mesh comparison with identical inputs and iterations. |
| P10 | Lean 4.19.0 built 37 targets, and the axiom audit checked 280 declarations. Across the initial bridge run and diagnosed retries, 94 of 96 tests passed. Two certificate tests still returned inconclusive verdicts. Installed-wheel and sdist certification remain open. |
| P11 | Studio Python tests, generated client and disposable SQLite/PostgreSQL recovery ran. Full-stack OIDC, browser, image identity, MCP-to-CLI and real CT workloads remain open. |
| P12 | Local bundles, hashes, failure logs and rollback procedures are available for the pilot. Final cut, mandatory release checks and hardware/product qualification remain open. |

Core passed **1,664 tests**, including all tests required by the imported CPU
workflow, with **93.04%** coverage. The isolated Studio Python run passed **806
tests**, with 85 warnings. The historical CLI preflight passed 67 tests with
one skip. Seven selected CLI test modules passed 87 tests with two skips.
The CLI demo and cross-version resume passed with the pinned reader wheel.
The verifier's native step reported WARN because only LSCM ran. These results
refer to the candidate and reference versions above.

Studio’s control profile passed 84 contract tests and live client generation
after removing seven development lock records. A synthetic PostgreSQL restore
matched all 37 tables and rows and passed 6,403 block checks. SQLite rejected
a corrupted payload. The staged Radix experiment removed 39 production lock
entries and added 1,356 bytes of compressed JavaScript. Browser acceptance
remains open. [Validation](validation.md) and [Studio tests](studio.md)

## CUDA SLIM dispatch

On Linux x86-64 native sheet and chart SLIM select the project's resident FP64
CUDA solver by default. Its recipe is `cuda-resident-fp64-v1`. The GPU performs
the local SLIM update, normal-equation assembly and cuDSS factorization. Field
or mesh work can finish before GPU initialization. When flattening starts, a
missing runtime raises an error. Existing matrix, patch and checkpoint routes
can reproduce historical CPU results by explicit selection.

The focused CLI run passed 68 tests and skipped 15. In the broader sample the
reference and candidate each had 21 passes, six skips and the same 37 failed
node IDs. The resource guards require visible effective memory and cgroup
limits. Rerun these cases with those limits available. Image and installation
configuration tests passed 71 cases with one skip. These checks exercised
dependency pins and image definitions on the host. A built image and a real
GPU remain mandatory qualification gates.

For the hardware check, install the candidate wheel in the CLI environment
with its pinned CUDA dependencies. From the root, with
`WINDING_SLIM_BACKEND` unset, run
`make test-slim-cuda PYTHON=/path/to/cli/bin/python`. This command verifies
the installed dispatcher, chart/global exporters, kernels and cuDSS binding
against the candidate, runs the actual solver and compares the decoded UV
orientation and energy. Save the JSON receipt with device and library versions.
[GPU SLIM qualification and original L4 evidence](slim.md)

## Numerical and timing evidence

The CLI source includes an upstream NVIDIA L4 measurement from 2026-12-10.
Against the improved CPU reference, whole-sheet flattening on the 1447 and
0306B fixtures was **10.84×** and **10.02×** faster respectively. These values
belong to that recorded geometry, solver and hardware. Timing for the
migration's own CUDA candidate is pending.
[Original CUDA measurements](../../components/cli/tools/flatboi-recovery/slim-cuda-observations.json)

The worst absolute C++ versus Python difference was **2.6645352591003757e-15
turns** at ZYX (1, 0, 0) on the synthetic FP64 ramp. Against the exact rational
field the C++ maximum was 1.942890293094024e-15 turns. The ramp and coupled
cases resumed to the same checkpoint bytes as a continuous run.

On the same shared Linux x86-64 CPU, median elapsed time including independent
verification was 2,381.48 ms for the Python adapter and 196.19 ms for C++ over
ten measured pairs following two warmup pairs. Median peak RSS of the adapter
process was 228,732 KiB and 17,920 KiB respectively. Setup, repository checks
and output differ. Total process-tree memory, production solver speedup and GPU
timings for the migration candidate remain unmeasured. [Measurement protocol](benchmarks.md)

## Resume and recovery

From a restored checkout run `make sources-check`, `make deps-audit` and
`make verify-pilot`. From the historical CLI checkout run `python tools/verify.py
--baseline ce32ca0981124f48cdaff64d4c01411054ab105e` with visible effective
cgroup limits. Preserve the existing oracle campaigns. On a CUDA runner with
the declared dependencies, run `WINDING_REQUIRE_CUDA=1 python -m pytest -q
tests/test_slim_cuda.py` from the candidate CLI. Record the GPU and native
library versions, UVs and acceptance metrics. Use
`benchmarks/slim_cuda_latency.py --help` for the seeded end-to-end comparison.

On rollback, start with a separate checkout of the immutable import. Restore
the tested generation on a stopped private copy of a pilot run. For Studio
restore the database and managed payloads together and verify the application
revision before starting clients. The machine-readable checklist includes
relative evidence paths and hashes. [Rollback](rollback.md) · [State](state.json)
