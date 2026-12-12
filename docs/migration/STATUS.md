# Migration checkpoint · 20261211-main-01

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
