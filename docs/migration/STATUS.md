# Sprezzatura integration · 20261212-main-01

**Private candidate. P00 and the P02 import are closed for this cut.**
P01 is the first incomplete qualification gate. The full release remains open.

## Ensemble diagnostic before B4

The [diagnostic](../guides/field/fiber9-precision.md#ensemble-diagnostic-before-b4)
uses three S5 calibration cubes to choose tracer settings for three
checkpoints and 18 ensembles. It compares them with Qual V2 on
eight S1A cubes. The CPU worker self-test and fusion tests passed.
The SM120 worker compiled. A trained Blackwell run remains open.
S3 remains reserved.

## Matched maps and traces

The [map comparison](../guides/field/fiber9-precision.md#matched-maps-and-traces-for-b3-v2-and-qual-v2)
uses B3 steps 6000 and 10000, V2 step 6000 and Qual V2. It applies
five temperatures to each model's predictions on eight S1A cubes.
All four use 256³ windows and a 12-voxel halo. CPU tests cover
checkpoint identity and selection consistency. The 160 full traces
with trained models on Blackwell and independent evaluation remain open.

## B3 training and selection

The [B3 experiment](../guides/field/fiber9-precision.md#b3-training-and-native-selection)
uses paired 96³ patches, a second full-resolution block and four
additional training losses. A CPU update on real S5 data passed the
64³ and 96³ native parity checks. A separate two-step probe tested
restart and export. Whole-cube selection uses the native tracer with
264³ windows and halo 8. B3 Blackwell results and S3 remain open.

## V2 tracing and map controls

The [264³ experiment](../guides/field/fiber9-precision.md#refining-v2-traces-and-comparing-presence-maps)
compares 24 S1A configurations and two pairs of untraced maps. The
native CPU controls include baseline byte equality and an assignment
oracle. The CUDA worker compiled for SM120. The supplied Blackwell log
completed all 24 configurations and four physical batches.

## Auxiliary tracing

The [tracing ablation](../guides/field/fiber9-precision.md#auxiliary-predictions-and-wide-windows)
repeats the 192³ controls with V2 step 6000 and Qual V2. S5 calibrates
the ridge threshold before S1A comparison. The CPU control reproduced
the original 96³ trace with one-update weights. CUDA built for SM120.
The supplied Blackwell run completed 27 configurations. Independent evaluation remains open.

## Trace context sizes

The [size comparison](../guides/field/fiber9-precision.md#comparing-inference-context-sizes)
profiles Fiber9Q V2 at 96³, 128³, 160³ and 192³ and Qual V2 at 128³
and 192³. Both CPU models reproduced the previous 128³ crop traces
with profiling enabled. The SM120 build and simulated recovery tests
passed. The supplied S1A run on Blackwell measured 18.201% balanced
continuity for V2 step 6000 at 192³ and 22.728% for Qual V2 at 192³.

## Paired trace comparison

The [whole-cube benchmark](../guides/field/fiber9-precision.md#paired-whole-cube-tracing-at-9-µm)
compares S1A traces with human geometry. The CPU scorer passed the
reversed-reference control across eight cubes. Both networks ran on a
single real crop with the published Qual V2 and one-update Fiber9Q
weights. CUDA compiled for SM120. GPU timings, trained model rankings,
independent generalization and background precision remain open.

## Fiber9Q V2

The [V2 BF16 experiment](../guides/field/fiber9-precision.md#v2-bf16-training-on-a-blackwell-gpu)
uses 96³ physical pairs on S5 and compares checkpoints on fixed S1A views.
One full CPU update on real paired patches passed. The resulting weights
passed one native CPU parity check per side at 64³ and 96³. A small CPU
run covered interruption, recovery, validation and export. The supplied
Blackwell benchmark used the prior loss. V2 CUDA training, quality,
reviewed background, S3 and downstream evidence remain open.

## Fiber9Q at 9 µm

The [matched pilot](../guides/field/fiber9-precision.md#matched-cpu-pilot)
compared seven arms and two schedule controls on 40 validation windows
with the CPU reference. None qualified. The best compressed diagnostic
still failed 10 windows. The small BF16 control lacked interior H mask
support. The existing production route is unchanged. The larger model
passed two training updates and native export at 24³. The CUDA SM100
build linked. Device measurements, reviewed background, real downstream
reconstruction, the full training campaign and S3 assessment remain open.
The [pilot record](../../records/fiber9q-pilot.json) and the
[replay](../../records/fiber9q-replay.json) agree on geometry after the
BF16 kernel update to `f38dda9`.
## Qual ridge integration

The [margin measurement](../guides/field/native-ridge.md#measure-ambiguous-peaks-in-native-qual-profiles)
uses the final node count after the weak-normal rule. The native test
compares nodes with and without margin measurement and checks the score
when weak nodes are excluded. The CPU pilots below used the earlier
tracer. Recalibrate Qual retry thresholds with the integrated worker.
No precision profile is enabled by default.

## Zero sheet contamination and full-scroll guards · 16 December 2026

Implemented opt-in sheet-contamination protections across the native C++20 field and surface stages on `feat/zero-sheet-contamination` from local `main` (`73f47327`), keeping default configurations and receipts unchanged (`0a0dd43`, `69bcc4b`, `543d0fd`, `cf30093`, plus full-scroll slab/sheet follow-ups): confidence-weighted fibre/winding fusion and Huber sweeps (`robust_delta`); path-integral fibre winding cuts (`fibres.path_cuts`); robust tile sign synchronization (`winding_robust_sync`); quadratic-hinge sweep monotonicity (`solver.min_normal_rate`); `unobserved_weight` air decoupling; held-out dislocation audit (`dislocation_span_sheets`); cell jump and target-normal cosine guards (`guard_surface_cells`, `SlabGuardOptions`, `surface.jump_guard_turns`, `surface.min_target_cosine`, `surface.target`) across resident extraction, `slab_cells` streaming, cut recovery, and `stitch`; resident and `slab_cells` render clearance (`clear_render_offsets`, `surface.max_sheet_fraction`, including stitched `sheets`); and opt-in chart bridge-neck excision and pruning (`max_stretch`, `min_chart_faces`, `lscm_face_stretch`).

- Synthetic benchmarks: `[fusion-benchmark]` reduced `rmse_turns` `0.677611 -> 0.183783`, `damaged_rmse` `0.327012 -> 0.144614`, and `max_err` `1.41017 -> 0.292732`; `zero_contamination_e2e` reduced `foldback` `64 -> 0` and `contaminated` `147 -> 0`.
- Verified CPU checks: `Release` `-DWF_WERROR=ON -DWF_CT=ON -DWF_FUZZ=ON -DWF_HARDEN=ON -DWF_STRICT_CONVERSIONS=ON` (`103/103` CTest), `tools/ci/run_clang_tidy.py` (`50/50` hardened TUs), `RelWithDebInfo` ASan+UBSan (`12/12` workflow CTest targets), `make docs-check`, `make check-fast`, and `make verify-pilot`.
- Open checks: CUDA runtime execution (`-DWF_CUDA=ON`), macOS `arm64`, full real-scroll CT qualification, and `make verify` release campaign.

## Ridge-graph tracer and fibre-quality benchmark · 16 December 2026

Audited and upgraded the ridge-graph fibre tracer (`engine/src/nn/`, `engine/src/workflow/ridge.cpp`, `engine/src/workflow/fibre_stream.cpp`, `providers/pytorch/sprezzatura-ai`) and `benchmarks/fibre_quality` (`sheet.py`, `reference.py`, `report.py`) on `claude/project-thread-gsy80o`: added coarse 3D orientation-tensor weak-normal regularisation, Darboux curved-sheet bridges with `trust` propagation into `pairs.bin`, canonical clamped Cubic Hermite bridge interpolation, halo-fit (`24 + 8 = 32`) options, anisotropic non-destructive dedup, 3D lexicographical position tie-breaking (`SDK-079`), `FlatGrid` spatial hashes, and single-pass cross-sectional consensus cutting; fixed benchmark empty/zero-coverage ranking, jump-ramp drift masking, curved inner-core normal transport, bidirectional consensus symmetry, `consensus_floor_on_reference`, and AABB/single-pass reference scoring.

## BF16 kernel pilot

The [paired CPU comparison](../guides/field/native-networks.md#paired-bf16-benchmark)
measured 8.71× for Qual 64³ and 7.04× for Winding 32³ with a host-specific
build, four threads and six timed passes per model. The portable build
also improved in a single check. All tested maps matched byte for byte.
The level-4 replay had no changed field levels and raster Dice 1.
All 98 CPU CTest cases and 68 Python precision tests passed. Both SM 120
test binaries built and skipped device execution. CUDA throughput,
device geometry and Winding 192³ remain open. Production is unchanged.

## BF16 layer timing and geometry

The [cost-ranked pilot](../guides/field/native-precision.md#cost-ranked-cpu-pilot-on-phercparis4)
used 18 Winding and 14 Qual profiles. None at a modeled 1.25× or
higher passed search. Winding failed validation and the diagnostic
reconstruction. Qual validation returned `rejected`.
The CPU build passed 97 CTest cases and 62 Python quantization tests.
The SM 120 test built and skipped device execution. No profile was
promoted. GPU speed and memory savings remain unmeasured.

## Precision corrections and matched replay

The [corrective trials](../guides/field/native-precision.md#corrective-cpu-trials-on-phercparis4)
use full-window and edge checks, native ridge margins, frozen-output
distillation, selective channel protection and native reconstruction
scores. The original two-block FP8 profile changed 94 rounded levels on
two further Winding crops. An isolated projection with protected channels
changed 24. One crop still failed core Dice. Qual flagged every evaluated
window for a retry. No new profile qualified. The CPU build passed
97 CTest cases and 50 quantization tests. The SM 120 smoke binary built
and skipped execution without an accessible GPU.

## Mixed precision and native replay

The [profile workflow](../guides/field/native-precision.md) adds calibration,
mixed precision search, optional BF16 retries and packed CUDA dispatch.
The CPU build passed 97 CTest cases and 28 Python quantization tests.
Qual FP8 failed the node-count limit. Winding FP8 passed a window check
but failed the paired field and raster checks. The NVFP4 ablation failed
on a separate window. No profile is promoted. Full-cohort inference and
on-device CUDA qualification remain open.

## Native precision benchmark

The [CPU pilot](../guides/field/native-quant-bench.md) compares FP8 Qual V2
and NVFP4 winding-surface V2 with native BF16 on three PHercParis4 cubes.
The NN module passed six isolated CTest cases. CUDA and release qualification remain open.

## C++20 engine Wave-2 hardening · 15 December 2026

Implemented Wave-2 mission-critical hardening items 7–12 and `engine/src/nn/` audit fixes against `main` `cf6ab212` without touching `components/`, `studio/`, `provenance/`, or `docs/specification.lock.json`. Added `WF_TSAN`, `WF_COVERAGE`, `WF_FUZZ`, `WF_LIBFUZZER`, and `WF_STRICT_CONVERSIONS`; removed global `std::cout.rdbuf()` capture and `SPREZZATURA_SDK` signal leaks with concurrent stream testing in `engine/tests/sdk.cpp`; added descriptor-confined I/O (`engine/src/workflow/safe_io.hpp`) + `engine/tests/safe_io.cpp`; cleaned `-Wconversion -Wsign-conversion -Werror` across hardened targets with zero numerical changes; added `.clang-tidy` + `tools/ci/run_clang_tidy.py`; added 7 parser fuzz harnesses under `engine/fuzz/`; partitioned `wf_workflow` into 5 `OBJECT` sub-libraries preserving static library/SDK ABI compatibility; added `tools/ci/run_coverage.py` (`make coverage-native`), CI workflow checks in `.github/workflows/ci-fast.yml` and `.github/workflows/migration.yml`, and [C++20 coding standards](../ref/coding-standards.md).

- Verified checks: `Release` `-DWF_WERROR=ON -DWF_CT=ON -DWF_FUZZ=ON` (`103/103` post-merge CTest against `main` `cf6ab212`, including `workflow-safe_io`, concurrent `workflow-sdk`, `workflow-sdk-python`, `workflow-sdk-package`, `workflow-afv-bounded-pages`, `nn`, `nn-selftest-*`, and `7/7` `fuzz-*`), `tools/ci/run_clang_tidy.py` (`50/50` hardened TUs, `0` diagnostics), `RelWithDebInfo` ASan+UBSan+Fuzzers (`19/19` post-merge targeted tests passed across `7/7` `fuzz-*`, `nn`, `4/4` `nn-selftest-*`, `workflow-safe_io`, `workflow-sdk`, `workflow-events`, `workflow-afv`, `workflow-mcp`, `workflow-worker`, `workflow-queue`), `RelWithDebInfo` `-DWF_TSAN=ON` (`10/10` post-merge concurrent tests passed with zero data races/deadlocks), and `Debug` `-DWF_COVERAGE=ON` (`6/6` pre-merge targeted tests passed, `tools/ci/run_coverage.py`: `17.04%`, `6635/38943` lines across `185` files and `119` `.gcda` artifacts).
- Open checks: `make docs-check` (Doxygen 1.9+ unavailable on this VM), CUDA builds (`-DWF_CUDA=ON`), macOS `arm64`, Clang `-DWF_LIBFUZZER=ON` libFuzzer runtime (`libclang_rt.fuzzer-x86_64.a` absent on VM), and GitHub repository settings (branch protection on `main` + second CPU runner).

## Worker fixes after #66 · 15 December 2026

The [SDK-122 regression](../../engine/tests/sdk.cpp) detected temporary replacement
of the host SIGFPE handler in both direct and queued work on the previous library.
Both paths passed with event logging enabled after the fix.

NVCC 13.1.115 compiled the model worker for SM 89 with warnings as errors.
The CUDA executable linked with cuDNN and cuBLAS. All five CPU model checks passed.
The [compile check](../../engine/tests/cuda_flags.cu) also builds without cuDNN.
Device execution and numerical comparison remain open.

The installed Studio worker used the configured CA to reach the API over HTTPS.
It rejected unknown certificates and incorrect hostnames. The [local PostgreSQL 16.2
restore](../../records/evidence/worker-recovery-65.json) recovered 37 tables and
49 rows. The API verified 10 of 11 artifacts. The unknown receipt stayed unverified.
This run used a local worker and the host CLI. Container and remote checks remain open.

## Architecture repairs · 15 December 2026

The [CPU checks](../../records/evidence/architecture-65.json) use synthetic inputs.
The recorded local measurements precede the integration of the hardening changes in #66.
The [winding stream](../guides/field/native-winding.md) binds reusable windows to the CT,
plan, checkpoint, executable and provider identity. Regenerate legacy publications separately.
The integrated CLI rejects stale field inputs at tile reuse and at standalone merge.
The [disk workflow](../guides/field/native-prepare-grid.md) accepts reduced signed gradients
and physical SPZPAIR1 rows. Reopen the converged sweep with its exact config.
Only the explicitly selected CT mode can omit winding predictions.
The notebooks apply the same 0.05-sheet projection bound in both modes.

The [source and SDK check](../guides/operations/native-package.md) passed on Linux CPU.
The WFROWS1 SDK keeps host signals intact. See the [solver profiles](../ref/sdk.md#memory-and-solver-profiles)
for prepared AMG and local window limits. The integrated correction passed all twelve cases.
The frozen 58-chain CLI still disagrees at 714 nodes. Keep the original tolerances.
The two fold families passed 69 symmetric and 52 margin cases.
A separate PyTorch run passed nine CPU tests with synthetic weights.

Changing the signed gradient or removing an active subvoxel pair changed the
field and TIFXYZ coordinates separately on a fixed CT. Both capacity scripts
passed with a 128 MiB address limit. The installed CPU notebook now checks
the same package identity in its kernel and isolated worker. The SDK offers
[optional array and CSR adapters](../ref/sdk.md) without adding solver requirements.

The [installed route replay](../../records/evidence/host-routes-60.json) covered all 60 commands.
The [host product replay](../../records/evidence/host-products-65.json) failed.
The original 59 had 45 passes, six failures, three blocked and five unexecuted.
The extra `wf.scroll_surface` needs the pinned Atlas model.
The [isolated guest](../../records/evidence/guest-products-65.json) checked 15 products before
an additional multiprocessing group restarted the temporary driver. That attempt is incomplete.
Do not combine these counts. All 240 deployed acceptance cells remain open.

Next, run the [full campaign](operation-replay.md) with the pinned models, launcher,
verified scripts, memory and swap limits, and sufficient disk.
Check the [per-operation assertions](../../records/operation-checks.json) on reopened products.
Retain the candidate image, execution and assessment receipts for the [release matrix](qualification.md#operation-products).
The bare Docker comparison was blocked by the missing Docker executable.
Deployed PostgreSQL, OIDC, independent workers, device validation and release qualification remain open.

## C++20 engine and C ABI hardening · 15 December 2026

Implemented mission-critical hardening items 1–6 against `base` `7e3455151c879e6edd359145cf0eba727bff03bb` without touching `components/`, `studio/`, `provenance/`, or `docs/specification.lock.json`. Changes cover C ABI exception/digest-length guards in `sz_run_v1`/`sz_identity_v1`, async-signal-safe crash handling with restoration on `events::close()` and `SPREZZATURA_SDK` handler opt-out restoring `C-SDK-022`, compiler/linker hardening (`WF_WERROR`, `WF_HARDEN`) plus IEEE-754/endianness `static_assert`s, a PR ASan+UBSan gate in `ci-fast.yml`, `UniqueFd`/`SOCK_CLOEXEC` RAII and Rule of Five completion, `WF_NODISCARD`/`SZ_NODISCARD` annotations plus unified `wf::detail::abi_guard`/`abi_call` translation, and strict runtime `dlopen()` path validation plus a LAPACK LP64/ILP64 ABI probe.

- Verified checks: Release build with `-DWF_WERROR=ON -DWF_CT=ON` (`88/88` CTest, plus ELF `GNU_RELRO`/`BIND_NOW`/`__stack_chk_fail`; post-edit `engine/tests/sdk.cpp` `<regex>` removal syntax-checked under `-O3 -Werror` and executed in `RelWithDebInfo` ASan+UBSan `workflow-sdk`), `RelWithDebInfo` `-DWF_SANITIZE=ON -DWF_WERROR=ON -DWF_CT=ON` (`87/87` CTest passed across batched runs due to the 10-minute VM command limit with `workflow-sdk-python` gated off under sanitizers), post-merge against `35e1cdb` (`workflow-afv`, `workflow-afv-bounded-pages` at 44 MiB, `workflow-sdk`, and `workflow-sdk-python` `4/4` in Release `-DWF_WERROR=ON`; `workflow-afv` `1/1` under `RelWithDebInfo` ASan+UBSan), `make check-fast`, `tests/integration/ci_workflows.py` (`3/3`), `make spec-selftest`, `make deps-audit`, `make sources-check`, and `tools/packaging/package-cpp.sh`.
- Open checks: `make docs-check` (Doxygen 1.9+ unavailable on this VM), CUDA builds (`-DWF_CUDA=ON`), and macOS `arm64`.

## Bounded AFV pages · 15 December 2026

On Linux x86-64 the parallel importer on 11f66833 aborted at 44 MiB.
The [page tests](../guides/field/native-afv.md#evidence) now check every
row across a batch boundary and across a single oversized segment.
Both passed at 44 MiB and without that limit. A separate synthetic
262,272-row AFV reproduced the initial disk sweep receipt on replay at
44, 64, 96 and 128 MiB. This zero-sweep check was paused by design.
For a 77,250-row resident case, direct and resumed solves each took 56
iterations and matched the original field bytes. Recovery after ENOSPC
and SIGKILL passed. These CPU checks do not qualify other layouts,
production performance, broader scientific parity or deployment.

## Google Colab notebook collection · 15 December 2026

Added a 15-notebook Google Colab GPU collection under `notebooks/` organized by stage
(`00_end_to_end/`, `01_inference/`, `02_field/`, `03_surfaces/`, and
`04_flattening_and_export/`) alongside the [notebook index](../../notebooks/README.md).
The existing CPU solver and mesh SDK notebooks (`notebooks/prepared_cpu.ipynb` and
`notebooks/prepared_mesh.ipynb`) remain unchanged. Every Colab notebook documents each
step in ASD-STE100 Issue 9 controlled English (`Markdown -> Code` alternation, I/O
and parameter tables, `NOTE` and `CAUTION` blocks, and resolved documentation links).
Each notebook uses pure-Python subcommand execution, Google Drive persistence with
cached C++20/CUDA compilation, `# @param` form controls, and `SYNTHETIC_SMOKE` toggles
without asserting physical sheet identity (`physical_review: "unassessed"`).
`tests/unit/notebooks_test.py` validates format, unique cell IDs, Python AST syntax,
Colab badges, relative links, ASD-STE100 prose rules, and CLI subcommands against
`apps/native/workflow.cpp`.

## In-process workflow SDK · 15 December 2026

`libsprezzatura` runs every command of the native executable in process
through the C ABI `sz_*_v1` and also exports the whole host C ABI `wf_*_v1`.
The `cpp-sdk` install component adds the CMake package `Sprezzatura`
(`Sprezzatura::sdk`, `Sprezzatura::workflow`, `Sprezzatura::cpu`). Python
gains `sprezzatura.workflow` and the generated `sprezzatura.commands` (67
commands) plus bindings of `wf_robust_weights_v1`, `wf_last_error_v1`,
`wf_cuda_get_identity_v1` and the CUDA cell solves. See
[the workflow SDK](../ref/workflow-sdk.md) and contracts C-SDK-022 to C-SDK-024.
On this Linux x86-64 CPU VM: Release build, CTest 88 of 88 (with the new
`workflow-sdk` and `workflow-sdk-python`), an installed `find_package`
consumer, `make check-fast` and `make verify-pilot`. Open: Doxygen, the CUDA
cell and identity checks, the relation test with Core and PyTorch, macOS.

## Repository layout reorganization · 15 December 2026

The monorepo tree now separates Diátaxis docs (`docs/{tutorials,guides,ref,explanation,adr}`),
records (`records/{state.json,compatibility.csv,evidence,spec-reports,inventory,path-moves.csv,status-history.md}`),
domain subpackages (`tools/{repo,qualification,oracles,ci,packaging,studio}/`),
role-split tests (`tests/{unit,integration,scripts,data,fixtures}/`), and
modular CMake targets (`engine/{CMakeLists.txt,cmake/upstream.cmake,tests/CMakeLists.txt}`,
`apps/native/CMakeLists.txt`). See [ADR 0010](../adr/0010-repository-layout.md).

The provenance-locked trees (`components/core`, `components/cli`, `studio`),
historical evidence receipts, and upstream snapshot hash (`14837a90...`) remain
byte-identical. On this Linux x86-64 CPU VM, local checks verify `make check-fast`,
`make spec-selftest`, `make deps-audit`, static science inventory, CI workflow
parsing, Release C++20 builds (`WF_WORKFLOW=OFF` and `WF_WORKFLOW=ON`), CTest (12 pilot and 86 workflow cases),
the rational/Schwarz pilot oracles (`make verify-pilot`), and Python-free
`package-cpp.sh` packaging. Doxygen (`make docs-check`), Lean proofs, GPU jobs,
and isolated qualification remain open for `gpu-1` and release runners.

## Stored field residual · 15 December 2026

The installed CPU runner previously accepted a change of 0.001 turns
at one non-centre node after the test updated the hashes. The change
preserved the observation mask, row ordering and all sheet assignments.
The [residual check](operation-replay.md) rejects it and also rejects
a checkpoint that changes the tolerance. For the original synthetic field
the relative residual was `8.014705010529497e-7` at `rtol=1e-6` across
5,119 free nodes. This separate check uses the installed CLI operator.
Native parity, multi-tile convergence and physical acceptance remain open.

The [full operation replay](../../records/evidence/scroll-residual-60.json) with the
updated runner on the #60 base failed. It passed 46 of the 59 reviewed
operations. The current CLI also exposes `scroll surface`, outside this
matrix. The host contract check rejected the mismatch before recovery.
Five failed, three were blocked and five did not run. With 19 GiB free
on the temporary volume, sheet atlas verification passed without changing
its disk reserve. The host lacked a visible memory controller. Four
operations refused memory admission or headroom, and the geometry check
lacked its upstream grid. The historical launcher requires enforced
memory and swap limits. The pinned Qual checkpoint was unavailable.
The surface adapter supplies no historical equivalence evidence.

## Scroll tile products · 15 December 2026

The [installed CPU run](../../records/evidence/scroll-products-54.json) on the #54
wheels with the revised runner passed 45 operations. Six failed, three
were blocked and five did not run. The full profile failed. The surface
test adapter does not establish historical equivalence. Memory admission
and disk reserves prevented several products. The geometry gate lacked
its upstream atlas. The historical launcher still needs enforced cgroup
limits, and the pinned Qual checkpoint was unavailable.

The scroll test reopens the stored tile, checks all 5,120 mask entries
and verifies 1,280 sheet centre assignments against one common origin.
It rejects a missing or damaged payload, a rehashed empty mask, a shifted
sheet and a single shifted row. Local tile solves passed. The sweep budget
ended without a global residual measurement from the solver itself.
Physical acceptance remains open.

## Paged observation, anchor and reference preparation · 15 December 2026

Full NPY gradients, weights, masks and optional fixed grids now use
[bounded staging](../guides/field/native-stream-verify.md) for plain CPU spill sessions.
The Linux release build prepared, resumed and verified both an implicit
gauge and a hard anchor at 44 MiB per process. Each matched all 228,004
field values and 891 windows with zero residual and zero anchor error.
Nodal reference preparation failed with std::bad_alloc at the same
limit on 881b048. Both scalar and nodal penalties now pass all three
stages at 44 MiB. Thirty combinations of strip direction, fixed anchors
and penalties produced byte-identical rows to resident preparation.

An earlier staging build accepted subnormal inputs. The updated CLI
rejected both the target and weight probes before publishing prepare.
All 85 native tests and both interrupted sweep recovery probes passed.
Other layouts, AMG, wider parity, the
59-operation campaign and deployment still need work.

## Hashing under a process limit · 15 December 2026

On `d73c4bde`, the new parallel hash pool failed during preparation
at 44 MiB with `Resource temporarily unavailable`. The bounded path now
[hashes in the calling thread](../tutorials/native-workflow.md). The Linux Release
test repeats preparation, resume and both verification modes under the
same limit. It also checks that ordinary verification can read the same
receipts and that both paths reject a changed field mask.

## Whole-scroll winding-surface inference · 15 December 2026

`winding-field scroll plan` now infers winding-surface once per scroll by default (`--winding-inference scroll`). One window grid on the field lattice serves every field tile. The GPU reduces each window to field nodes, so a window archive holds about 1.5 MB instead of about 550 MB. Global tile signs go into `winding_tiles.json`, turned outward like the merge's anchor. `--winding-inference tile` keeps the old route.
`sprezzatura winding` runs the same grid natively: read threads, air windows, one model worker per device on a private socket, resumable records, layer-by-layer sign synchronisation. The [guide](../guides/field/native-winding.md) describes it. `stream_worker.hpp` now holds the worker transport and channel of both streams.
[Contract C-SDK-021](../specs/sdk.md#c-sdk-021-streamed-whole-scroll-winding-surface-inference) adds eight requirements. A Linux x86-64 Release build passed 85 CTest cases. At that revision, only resident grids imported reduced tiles. See the current disk profile above.
On gpu-1 (GTX 1660, windows of 96), a 175A box of 4 field tiles took 1,763 s of inference on each of 2 GPUs and 3.0 GB of disk in the Python scroll route, against about 0.16 windows per second and 48 GB per tile in the tile route. The comparison of the two fields is pending. No production GPU measured either route. On the same box the native command wrote tile archives bit-identical to the Python route at 0.67 windows per second, and the merged field differed by a mean |ΔW| of 2.3e-5.

## Native model worker · 15 December 2026

[`sprezzatura-nn`](../guides/field/native-networks.md) serves the fibre stream and the winding stream without Python. It reads the PyTorch checkpoint as data, runs the Qual V2 network or the winding-surface network `atlas_joint_192_v4` and reduces the output on its device. Select the PyTorch reference worker explicitly with `--provider`.
The PyTorch worker now writes its stage times and the fibre receipt reports them as `worker_stages`. Its ridge measurement uses a closed-form eigen solution in float32.
On the CPU with small test models the native replies agree with PyTorch: Qual within one byte level in `fp32`, equal ridge node counts, winding-surface arrays within 1e-5.
The worker also runs the upstream [winding-surface model v2](../guides/field/native-networks.md#winding-surface-v2). The model gives a band, an orientation tensor and a phase with the sheets at its integers. The worker takes the normal from the tensor and writes the same archive without the embedding. On the CPU with a test model its maps agree with the published implementation within 1.2e-5 and its field nodes within 5e-5.
One GTX 1660 built the CUDA backend and passed the self-test of 31 operations in `fp32`. Its cuDNN has no bfloat16 convolution, so the worker falls back to `fp32` there. With the published v2 checkpoint on that GPU, four windows of PHerc. 175A at side 96 agree with PyTorch `fp32`: phase within 6.8e-4 and the same integer level on all but 5.4e-6 of the sheet voxels. One A100 ran the v2 checkpoint in `bf16` with the fused attention of cuDNN: a window of side 192 took 0.32 s against 0.33 s to 0.36 s in PyTorch `bf16`, and the phase agreed with PyTorch `bf16` to a median of 1e-3 on 3 of 4 windows and 5.6e-3 on the fourth. The same A100 ran the published Qual V2 checkpoint on 16 windows of side 128: no probability byte differs by more than 1 level from the PyTorch worker in `fp32`, at 0.048 s for a window against 0.063 s; the worker found 56,432 ridge nodes against 56,693. The native model worker is the default provider of the fibre stream and the winding stream. No GPU ran the first winding-surface network. No whole scroll was timed. No field was built from v2 windows.
[Contract C-SDK-025](../specs/sdk.md#c-sdk-025-native-model-worker) adds ten requirements.

## Ridge-graph fibre tracer · 14 December 2026

The fibre stream has a new default tracer, the [ridge graph](../guides/field/native-ridge.md). It does not use the pinned Qual kernel. The recipe key `tracer` selects `ridge` or `qual`.
The PyTorch worker measures ridge nodes in each window on its device: a sub-sample fibre centre, a direction, a sheet normal and a strength. It drops nodes at contacts, fused fibres and places without a normal. The dense probabilities stay in the worker.
`ridge_chains` links two nodes only if each picks the other as its nearest admissible node. It integrates no path, bridges no gap and has no seed order. The neighbour consensus of the sheet lock audits the chains.
[Contract C-SDK-020](../specs/sdk.md#c-sdk-020-ridge-graph-fibre-tracer) adds seven requirements.

A Linux x86-64 Release build passed 83 CTest cases. The provider smoke suite passed on CPU with a new case for the nodes.
On seven synthetic crops with known layers (outside this repository), a Python prototype gave no sheet change and 99, 113 and 115 percent of the fibre length of the Qual tracer with the sheet lock on the easy, hard and noisy sets. The rules were tuned on these crops.
No GPU ran the tracer. No real scan or real checkpoint supports it. The link and measuring options are constants.

On 15 December 2026 the stream gained two parts of the design. It [joins the parts of a chain](../guides/field/native-ridge.md#join-the-blocks) across trace blocks, so a ridge fibre can be longer than one block. It writes [same-fibre pairs](../guides/field/native-ridge.md#write-same-fibre-pairs) at the lags of the recipe key `pair_lags_um` to `pairs.bin`. The weight of a pair is the least link confidence between its points.
Requirements SDK-083 to SDK-086 cover the joins, the pairs, the confidence and the refusals. The 83 CTest cases passed. The original tracer check did not exercise a solver. Current solvers accept SPZPAIR1. Physical weight calibration remains open.

## Parallel affine correction in the integrated CLI · 15 December 2026

The [installed comparison](../guides/field/native-correction.md) now runs both
helical and parallel cases by default. All twelve matched the integrated reference on Linux x86-64.
The [drift scores](../guides/field/native-correction.md#drift-on-synthetic-fibres) answer a separate question.
Eight synthetic cases met the gain criteria. Four had fewer than 30 held-out chains.
At 58 parallel chains and seed zero, the maximum difference from the
native result was 1.67e-16 sheets. The independent scalar check passed.
The original CLI still differs at 714 nodes. Its source pin and the
1e-8 and 1e-12 bounds remain unchanged.

The integrated fit removes only columns that are constant within every
piece, retaining all columns in the ridge scale. All 29 correction tests
passed, including weighted axes, tiny within-piece variation and steep
slope refusal. Both fold families passed on this host. Historical CLI
verification remains incomplete. Review, flags and demo passed with the
pinned Core. Missing Numba metadata blocked the baseline golden and
cross-version probes. Some candidate products lacked observable memory
headroom. Deployment and broader scientific qualification remain open.


---

Earlier dated status entries (14 December 2026 and earlier) live verbatim in the [historical status archive](../../records/status-history.md).
