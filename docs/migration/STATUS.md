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
- [Native winding inference](../guides/field/native-networks.md#winding-surface-v3)
  supports the pinned ScrollPrize WSM v3 checkpoint. The published Qual V2
  and WSM v1 and v2 weights remain retired.
- [OpenCode](../guides/development/opencode.md) supports independent review,
  experiment records, handoff and documentation audits.

## Integration review and Paris4 preparation

The local integration commit `6588bbf37ed1b2a9368c89ead948268c0b563957`
consolidates the parity changes against `b16108f`. The independent static
review **blocks integration**. The earlier results below apply to their
individual batches. Reproduce these cases on the same candidate before
changing the implementation:

| Case | Observation | Acceptance check |
| --- | --- | --- |
| Studio run schema | The saved HTTP and MCP WSM states from `parity.ro4bz4JJ` include `checkpoint_sha256` and `inference_cuda`. The closed `ENGINE_RUN` schema omits them, `precision_profile_sha256` and `online`. | Validate queued and terminal CPU, CUDA, profiled and fetch responses against OpenAPI and MCP. Reject invalid digest and boolean types. |
| Inline Schwarz | The queue checks zero halo before the inline CT reader has derived the shape. | Compare `plan` and `run` on a 6 × 8 × 32 CT in both forms. Accept one block of width 32. Reject width 16 with zero halo. |
| Incompatible solver options | The queue checks `coarse_factor` and root fibre keys. Inline options use `coarse-factor`. Native recipes nest the inputs under `fibres`. | Reject factor 1 and incompatible Schwarz fibre inputs before an attempt is published. Check both representations. |
| Prepared storage | The SDK-009 budget regression calls a private converter. | Test public `PreparedRun` with 191,488 edges. Distinguish explicit resident row limits from automatic historical spill and record when observation files are read. |

The documentation pass covered selected SDK examples, dispatch, inference,
Studio and the [real crop procedure](../tutorials/native-real-crop.md).
The complete documentation audit, generated help review, site build and
combined checks are pending. Both SSH routes to the temporary compute server
refused connections. Work stops at preparation. Authorization for the
existing runner covers automatic PR and merge workflows only.

The private Paris4 inventory includes a density map, three development
regions, one validation region, one reserve and an extra absolute control.
Only the first CT crop is staged. The 60/20/20 split counts the five main
regions. It does not establish independent ancestry or model training
exclusion. The static geometry review covered a summary of the plan.
No inference, field solve or physical assessment has run on these crops.
PHerc0139 remains reserved for external evaluation.

## Verification and limits

The parity audit at `b16108f` found five P0, 40 P1 and 18 P2 issues.
Independent reviews cover all five P0, 40 P1 and 17 P2 issues within
the scopes below. `HIS-1` remains open.
`CAT-4` passed CPU review on `parity.JNpVhQRC/results.KgU969ke`.
The comparison covered 269 cases and bound 72 fields in 19 cases to
their producers. It rejected a common boolean-to-integer change, missing
or altered worker PIDs and CRLF in `COMMITTED`. Historical response
checks cover only the fields retained by the baseline.
Independent CPU review passed the five P0 cases on the frozen change
`edges-p0.diff`: Zarr decoding, Zarr edges, coarse norms, verification
recovery and C++ argument validation. On CPU candidate `parity.Rw3RfxwN`,
independent review also passed `NUM-1` through `NUM-7` and `ABI-2`.
On `parity.aVpE7UTZ`, `ABI-3` passed CPU review. The C11, C++20 and
ctypes layouts matched for 33 structures and 246 offsets. The C callback
probe passed Memcheck with zero errors and zero suppressions.
`SDK-7` passed CPU review on `parity.L24txcKK`. The field receipt has
16 common keys and five certificate keys. A requested bound that cannot
be represented is present with a null value.
`OPS-1` passed pilot review across separate CPU, GPU, TLS and recovery
candidates. Release qualification still requires a single frozen revision.
The callback regression on `parity.jKVskSKS` passed review. A stop
marker created by `before_publish` prevented delivery and left the
inbox empty. A later concurrent stop remains outside this test.
`WEB-5` passed 25 identifier cases and 15 isolation cases on SQLite
(`parity.JQEwdplk`). `CAT-2` passed 180 discovery queries and installed
signature checks on `parity.1TXI1j48` with curl enabled.
On `parity.kx4cFRjr`, CPU review passed `SDK-6` for the five compatibility
arguments and both Zarr sampling modes, `CAT-5` for 16 producer identity
crossovers, and `STU-12` for 22 continuations and three refinement cases.
The same candidate reproduced a confidence collision between a bridge
and a measured point on a different chain in the same family.
On `parity.wUTxn2h1`, `API-6` passed 44 SQLite cases per transport.
Two incompatible concurrent geometry declarations returned 200 and 409
and produced one audit event. For `CFG-5`, 12 AFV downloads from verified
revisions matched 24 local exports across six inputs. `CAT-6` passed
discovery and denial checks for local MCP and Studio MCP. Typed inventory
access through the main catalogue remains open.
`SDK-9` passed local CPU review on `parity.JNpVhQRC`. The 710 calls
included 14 typed WFROWS calls and 181 negative cases with independently
specified causes. The checks covered PCG iterations, Schwarz sweeps,
events and recovery from a previous generation.
`CFG-4` passed CPU review on `parity.VGGLCi5b` for 87 cases and six
additional page checks. Of the 87 cases, 59 included Studio. All six
interfaces distinguished invalid width, invalid height and a conflict
between pixel dimensions and physical pitch.
On `parity.e7bHNccz`, the package, documentation, fast and pilot checks
passed after restoring the approved Ridge requirements. This candidate
precedes the prediction and winding metadata checks.
On `parity.JNpVhQRC`, `CAT-3` passed CPU review for 694 arguments,
92 aliases, 19 paused cases and eight stage comparisons. On
`parity.Yj86JBKW`, 87 archive, rollback and conversion cases passed.
Additional tests exposed invalid cursors accepted without `--order`.
`SDK-10` passed review for historical uncompressed generations on
`parity.ahvz5qah`. The 36 cursor checks include both order modes.
The native reader also accepts DEFLATE with zlib. BZIP2 and LZMA
remain Python-only. Conversion to `blocks` or `prepared` remains closed.
`parity.9RwJtBHF` passed the package, documentation, fast and pilot
checks before the bridge angle and Studio response schema changes.
`CFG-3` passed CPU review on `parity.vdePBESg` with the subsequent
profile documentation. The 200 cases covered 800 calls through the
CLI and the C, C++ and Python interfaces.
On `parity.erN6wrjS`, review passed `STU-4` for the 100 historical
control cases: 44 completions, 41 pauses and 15 rejections.
On `parity.GJbAAfki`, review passed `STU-3` for five prepared resume
stages from two starting positions.
On `parity.VoTFbLP6`, review passed `SDK-3` for the eight prepare and
submit combinations and `SDK-5` for the installed CPU residual, including
four device rejections. The installed module and library hashes are in
`results.OMybVXrq` and `results.cyKMJvwW`.
On `parity.oSV8yoGR`, review passed `SDK-2` for resident execution,
session continuation, block verification and rejection of recipe changes
and cursor rollback before workspace mutation.
`SDK-4` passed for retention across 125 generations. A zero retention
request left the paused workspace unchanged before a valid continuation.
The same CPU review batch passed `STU-2` for 41 option comparisons and
four alternatives, `STU-5` for nine input representations and 157 file
pairs, and `STU-7` for delivery and isolation across 22 attempts per
transport. `parity.emgALyi6` resolves the two `observed.npy` paths in
the integration test and records eight passing browser tests.
On `parity.Y3mQxGBP`, `WEB-3` passed 32 HTTP and MCP checks for UTF-8
request sizes, revision integrity, document digests and worker progress.
On `parity.eexJwLUc`, `CFG-1` passed independent CPU review across 77
preparation contexts. The 25 controls and 237 mutations preserved 47 valid
follow-up solves and rejected all 17 previously deferred failures at preparation.
On `parity.LJl7nRJ3`, `NN-1` passed synthetic CPU review for profile
selection and isolation across six interfaces (`results.mkgSxWca`).
`NN-2` passed synthetic CPU review for fibre maps
at depths 5 and 3. `API-2` and `API-3` passed review on SQLite with
development identities. The checks included 688 role combinations and
432 additional requests to real handlers. PostgreSQL 16 also passed 59
filter cases and 32 additional checks on `parity.VuIJysFG`. OIDC and
inference with authorized weights remain pending.
On `parity.GodFsAzO`, `CAT-1` passed CPU review for 462 command and
option pairs and 49 retirements, including the nine additional geometry
commands. `API-4` passed CPU review for import recovery after interruption,
remote consent and revocation over HTTP and MCP.
On `parity.VuIJysFG`, `WEB-2` and `WEB-4` passed review for 38 transfer
cases, 242 historical GET requests and nine mesh bindings.
`API-5` passed CPU review for restoration, retention and the 64 TiB
reservation limit on SQLite with development identities.
On `parity.LZpCn93G`, `CFG-2` passed CPU review for 17 JSON and
Schwarz cases across the six interfaces.
`API-1` passed review for the six log streams, UTF-8 boundaries,
historical attempts and SSE reconnection in both Studio modes.
`STU-8` passed CPU review on `parity.GodFsAzO` for repeated stop requests,
checkpoint recovery, verification and the distinct audit failure exit code 4.
The same candidate passed `HIS-2` for eight historical actions, administrative
permissions and idempotency. `SDK-8` passed for 134 geometry and site cases
across six interfaces, including repeated inputs.
On `parity.qfmQjMWB`, `WEB-1` passed CPU review for 2,125 HTTP/MCP
comparisons and 38 additional cases. `STU-10` passed review for local
development transport across 89 tools. HTTPS and OIDC remain pending.
On `parity.rVJSMFWv`, `STU-10` also passed review for multipart downloads
through six interfaces and rejection of a truncated response.
On `parity.pdit0fSK`, all 37 `STU-1` starts ran through six interfaces.
Tests reused the portable recovery recipe and a private WFROWS session.
All six interfaces also loaded a WFROWS seed, evaluated five inline plans
and retrieved a pinned Zarr chunk from Vesuvius Challenge Open Data
(PHerc0009B, CC BY-NC 4.0). HTTP and MCP returned the original bytes
in ranges. Both rejected online access without administrative authorization.
`parity.uoOwHvdC` linked 109 pairs and 420 fields to 1,693 cases.
Earlier comparisons included private worker errors and partial MCP downloads.
The public comparison in `parity.pkvJCDgC/results.NBH87pDI` combined
1,402 cases from `parity.wUTxn2h1` with 291 from `parity.pkvJCDgC`.
It checked 10,158 diagnostics and 14,458 downloads per transport.
The response schema pilot on `parity.jJa8aYb0` compared 418 cases and
reproduced 1,344 observations. It checked the absence of 69 retired
observations. A separate queue test exposed an undeclared session cursor.
`STU-11` passed CPU review after the fix. `parity.5oVmeSlW` repeated
the matrix and `parity.6fABSLQ9` rejected string iteration counts at
both cursor locations. `STU-1` recorded the 14 inferred options in
`parity.pkvJCDgC/results.utZWFhIF`. A separate test showed that
`audit-surface` admitted a recipe with `args`.
`parity.pkvJCDgC/results.DKTMeodG` repeated the public comparison on
one candidate with the same counts. After the admission fix,
`parity.7z5RtwF4` checked 294 exact rejection causes per transport across
all 37 operations. `parity.LGD4FRpB` checked 66 assignments, their products
and cross-project session rejection. `parity.FKnPsfJX` verified UVW
diagnostics for CT level and spacing. `parity.GckVDN4l` passed 28 SDK
tests. `STU-1` passed CPU review for that worker and the frozen matrix.
`parity.Jed5NFhg` reconstructed the 1,402 general recipes to check the
admission change. It did not repeat their scientific execution.
The historical Studio suite had 25 failures on `parity.q9FPGVLH`.
On `parity.aUaE3RtH`, 24 affected tests passed with the complete native
build and frozen sources. The remaining profile test passed with uv
0.13.13 in `results.iSqgjOhv`. The subsequent JSON admission fix passed
review on `parity.6M0lQ0jB` (two targeted tests and three queue tests).
HTTP accepted a registered Winding manifest. HTTP and MCP rejected an
extra document even when its name matched a frame identifier.
The `HIS-1` inventory (`parity.vdePBESg/results.zR3gxOv4/his1.json`)
lists 1,381 parameters from 60 historical operations. The original
comparison identified 31 matching paths, 17 alternatives, eight unmatched
operations and four retired Atlas operations. Parameter conversion and
physical equivalence require separate evidence.
The parser replay in `results.htTDlmLz` stopped at a missing `tifffile`
import. The temporary server became unreachable before a retry. The
available synthetic inputs cannot establish physical equivalence.
`parity.2BMuvBD1` passed fast checks, pilot verification, distribution
tests, documentation checks and qualification planning before the final
UVW diagnostic and Studio admission edits. Full checks on the combined
candidate remain pending.
On `parity.G8wREwyG`, `STU-6` passed CPU review for AFV geometry,
9,234 physical rows and the analytical solution. `STU-9` passed for
attempt events, cursors and diagnostics. Studio exposes `status`,
`report` and `monitor` through run state and filtered events.
These decisions cover the frozen changes and their stated CPU cases.
Later interface changes require separate review.

On tree `a961b1aaa1c32569a3ecb723b89c1cd4090152e9`, the native field
pilot on two RTX 5090 GPUs passed (`parity.wA0l9gFx`). One and two GPUs
produced identical field hashes through 11 sweeps on 209,475 nodes.
On `parity.olfnhyL8`, both devices passed the FP32 and FP64 field oracles.
One device passed the SLIM volume, planar and direct checks with
cuDSS 1.0.0.35 (`results.Kh85sTST`).
The full CT crop converged on one GPU. The two-sweep split crop tested
restart and device order; it did not converge on CPU or two GPUs.
WSM v3 with published weights and synthetic CT produced identical archives
and manifests on one and two GPUs. Both runs reused all eight windows.
The extended campaign `parity.lgDOe3Al` stopped at the device occupancy
check. Physical review and release qualification remain open.
The extended `make test-multigpu` repeat (`parity.qlP0FgPD`) passed on
`c72fe610efb1627bbff473f29cb62aa7c75f38d8`. Its final receipts include
the native pipeline, real crop, both device oracles, SLIM and its profile.
`parity.ncEhKmBZ` passed both device oracles and workers, the pipeline,
real crop, heuristic WSM FP32 and BF16, CUDA quantization and SLIM.
These builds precede the fix for coincident points on different chains.
`parity.G5pAke4s` repeated both workers, both oracles, the pipeline,
the crop, heuristic WSM, both CUDA tests and SLIM after that fix.
It precedes the corrections for rounded reach and weak links next to bridges.
`parity.XLwz8Ov9` passed the same GPU checks after both corrections.
It precedes the angular and nearest-neighbour fixes. The CPU reproduction
on `parity.pkvJCDgC` rejected a straight diagonal and chose a more distant
neighbour when both squared distances rounded to one.
`parity.curTic3H` passed the GPU checks after those fixes. Reversing the
device order also gave identical WSM archives and manifests on one and
two GPUs with heuristic selection in FP32 and BF16. This build precedes
the bridge angle correction. On CPU, `parity.ahvz5qah/results.ISzCNffB`
split a straight diagonal into two chains at a turn limit of 1e-7 degrees.
`parity.Ht7bsp8i` passed the GPU checks after the diagonal fix. Subsequent
CPU tests on `parity.UHq6JELz` and `parity.64HG2Tuv` showed that rounding
could erase a turn or a gap increment above 1.5 samples.
`NN-3` passed CPU review on `parity.d1zrtd8Z` with eight gap checks,
67 tracing cases and six interfaces. The same diff on `parity.ro4bz4JJ`
passed the two CUDA tests, both device oracles, pipeline and crop checks.
Heuristic WSM FP32 and BF16 passed through HTTP on one GPU and MCP
on two GPUs on that candidate.
On `parity.olfnhyL8/results.lDGZ535c`, Studio completed WSM v3 inference
over HTTP on one GPU and MCP on two. With measured BF16 algorithms,
the two tiles had identical probabilities, normals and feather weights.
Phase differed by up to 0.00007439 and gradient components by up to
0.000000984 (`results.sPINuGgG`). This comparison varies both transport
and device count. It does not isolate the source of the differences.

On tree `2a24bccee39173bc76a6302af905fc482846e9cd` (`parity.rLJtjoxj`),
the heuristic algorithm selection produced equal values for all five
arrays in both tiles over HTTP on one GPU and MCP on two GPUs, in FP32
and BF16. The input was synthetic CT with published WSM v3 weights.
The reverse comparison used MCP on the second GPU and HTTP on both.
It also passed in both precisions. With channels last, both routes
passed on two GPUs. The CUDA BF16 and quantization tests passed.
Each GPU separately passed the Studio field comparison over both routes
on 1,536 nodes. The largest absolute difference from CPU was below
1.217e-13. These checks do not establish equivalence for measured algorithms.

On CPU, `parity.xdi9RfO9` reproduced a rejected Ridge link at a positive
slope. The corrected comparison retains the slope, slack and displacement
separately. The Ridge, AFV and fibre stream tests passed. Independent
review accepted the slope correction within this scope.
On `parity.aVpE7UTZ`, 67 instrumented CPU cases checked that 32 Ridge
and 24 Qual settings reached the native calls. `parity.JQEwdplk`
repeated those checks and passed review for independent confidence
at coincident positions across families. A separate translation test
exposed a missed neighbor during lateral thinning (`results.qIhOgaeG`).
The GPU build of the same diff (`parity.3XSsBARX`) passed the WSM
heuristic FP32 and BF16 comparisons, field checks on both devices,
pipeline, real crop, quantization and SLIM volume, planar and direct tests.

On `parity.v7AE7qOD`, 36 HTTP and MCP checks passed for Original CT
exports and rejections. A separate standalone array named `0` under a
directory named `0` failed with its own attributes. `parity.1TXI1j48`
passed review for 48 cases including a container with distinct attributes.
The event writer
test failed in parallel and passed ten isolated runs. Its cause remains
open. On `parity.L24txcKK`, the SDK rejected submission and recovery
while the queue stop marker was present.

On `parity.6TTAz0cq`, WFROWS seed and resume matched the CLI in both
HTTP/MCP orders. Each route rejected an incompatible seed and preserved
the parent session. Both routes rejected invalid online Zarr origins,
budgets and hashes. The build without curl rejected both online starts
on `parity.jqiFcCPn`. A separate local HTTPS pilot (`parity.8A2ih752`)
used two ephemeral OIDC identities and a private CA. Project lists and
details matched through REST and the native MCP client. On
`parity.uoOwHvdC/results.PP5uIV20`, both the CLI and shared library
matched four REST responses each. Both rejected a missing private CA,
an invalid PEM file and a hostname mismatch with a trusted CA. Production
identity, runtime lock and deployment checks remain pending.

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
