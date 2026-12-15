# Sprezzatura integration · 20261212-main-01

**Private candidate. P00 and the P02 import are closed for this cut.**
P01 is the first incomplete qualification gate. The full release remains open.

## Stored field residual · 15 December 2026

The installed CPU runner previously accepted a change of 0.001 turns
at one non-centre node after the test updated the hashes. The change
preserved the observation mask, row ordering and all sheet assignments.
The [residual check](operation-replay.md) rejects it and also rejects
a checkpoint that changes the tolerance. For the original synthetic field
the relative residual was `8.014705010529497e-7` at `rtol=1e-6` across
5,119 free nodes. This separate check uses the installed CLI operator.
Native parity, multi-tile convergence and physical acceptance remain open.

The [full operation replay](evidence/scroll-residual-52.json) with the
updated runner on the #52 base failed. It passed 46 of 59 operations.
Five failed, three were blocked and five did not run. With 19 GiB free
on the temporary volume, sheet atlas verification passed without changing
its disk reserve. The host lacked a visible memory controller. Four
operations refused memory admission or headroom, and the geometry check
lacked its upstream grid. The historical launcher requires enforced
memory and swap limits. The pinned Qual checkpoint was unavailable.
The surface adapter supplies no historical equivalence evidence.

## Scroll tile products · 15 December 2026

The [installed CPU run](evidence/scroll-products-54.json) on the #54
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
[bounded staging](../native-stream-verify.md) for plain CPU spill sessions.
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
[hashes in the calling thread](../native-workflow.md). The Linux Release
test repeats preparation, resume and both verification modes under the
same limit. It also checks that ordinary verification can read the same
receipts and that both paths reject a changed field mask.

## Whole-scroll winding-surface inference · 15 December 2026

`winding-field scroll plan` now infers winding-surface once per scroll by default (`--winding-inference scroll`). One window grid on the field lattice serves every field tile. The GPU reduces each window to field nodes, so a window archive holds about 1.5 MB instead of about 550 MB. Global tile signs go into `winding_tiles.json`, turned outward like the merge's anchor. `--winding-inference tile` keeps the old route.
`sprezzatura winding` runs the same grid natively: read threads, air windows, one PyTorch worker per device on a private socket, resumable records, layer-by-layer sign synchronisation. The [guide](../native-winding.md) describes it. `stream_worker.hpp` now holds the worker transport and channel of both streams.
[Contract C-SDK-021](../specs/sdk.md#c-sdk-021-streamed-whole-scroll-winding-surface-inference) adds eight requirements. A Linux x86-64 Release build passed 85 CTest cases. Native resident field grids import the reduced tiles with their global signs; the disk workflow refuses them.
On gpu-1 (GTX 1660, windows of 96), a 175A box of 4 field tiles took 1,763 s of inference on each of 2 GPUs and 3.0 GB of disk in the Python scroll route, against about 0.16 windows per second and 48 GB per tile in the tile route. The comparison of the two fields is pending. No production GPU measured either route. On the same box the native command wrote tile archives bit-identical to the Python route at 0.67 windows per second, and the merged field differed by a mean |ΔW| of 2.3e-5.

## Ridge-graph fibre tracer · 14 December 2026

The fibre stream has a new default tracer, the [ridge graph](../native-ridge.md). It does not use the pinned Qual kernel. The recipe key `tracer` selects `ridge` or `qual`.
The PyTorch worker measures ridge nodes in each window on its device: a sub-sample fibre centre, a direction, a sheet normal and a strength. It drops nodes at contacts, fused fibres and places without a normal. The dense probabilities stay in the worker.
`ridge_chains` links two nodes only if each picks the other as its nearest admissible node. It integrates no path, bridges no gap and has no seed order. The neighbour consensus of the sheet lock audits the chains.
[Contract C-SDK-020](../specs/sdk.md#c-sdk-020-ridge-graph-fibre-tracer) adds seven requirements.

A Linux x86-64 Release build passed 83 CTest cases. The provider smoke suite passed on CPU with a new case for the nodes.
On seven synthetic crops with known layers (outside this repository), a Python prototype gave no sheet change and 99, 113 and 115 percent of the fibre length of the Qual tracer with the sheet lock on the easy, hard and noisy sets. The rules were tuned on these crops.
No GPU ran the tracer. No real scan or real checkpoint supports it. The link and measuring options are constants.

On 15 December 2026 the stream gained two parts of the design. It [joins the parts of a chain](../native-ridge.md#join-the-blocks) across trace blocks, so a ridge fibre can be longer than one block. It writes [same-fibre pairs](../native-ridge.md#write-same-fibre-pairs) at the lags of the recipe key `pair_lags_um` to `pairs.bin`. The weight of a pair is the least link confidence between its points.
Requirements SDK-083 to SDK-086 cover the joins, the pairs, the confidence and the refusals. The 83 CTest cases passed. No field solver reads the pairs. The weight has no calibration.

## Parallel affine correction in the integrated CLI · 15 December 2026

The [installed comparison](../native-correction.md) now runs both
helical and parallel cases by default. All twelve passed on Linux x86-64.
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

## Fibre presence and tracing in one stream · 14 December 2026

`sprezzatura fibres` predicts Qual V2 presence and traces sheet-locked fibres in one run. The [guide](../native-fibres.md) describes the recipe, the worker protocol and the output.
The coordinator decodes CT by window layers, skips air windows and sends batches to one PyTorch worker per device over a private socket. Windows and pooled maps do not reach the disk.
Each window keeps a core of 96 samples from 128. The tiled route keeps 48. The worker runs the segmentation head only, with optional BF16 autocast, and returns pooled uint8 probabilities.
Tracer threads trace blocks of the pooled lattice while the workers predict later layers. `qual_lattice_curves` traces one block. `ArrayReader::bytes` reads uint8 crops without the FP64 copy.
[Contract C-SDK-019](../specs/sdk.md#c-sdk-019-streamed-fibre-presence-and-tracing) adds twelve requirements. The pinned Qual kernels and the model adapter in `components/cli` did not change.

A Linux x86-64 Release build passed 82 CTest cases. A ThreadSanitizer build of the stream test reported no race. The two Qual cases of the provider smoke suite passed on CPU.
The native command ran end to end on CPU with the PyTorch worker and a narrow synthetic network, in FP32 and under BF16 autocast.
No GPU ran this command. No real scan, real checkpoint or whole scroll exercised it. The target of one hour per scroll has no measurement.
A stopped run cannot resume. A fibre that crosses a block face becomes two fibres. The command writes no AFV database.

A logic review before the first GPU run compared the stream with the villa and fibrs predictors and the reference Qual tracer. It changed three behaviours.
Window borders now mirror the selection as the reference predictors do. The last window of an axis now ends at the last tracing cell. Blocks now check the fibre family on the unpooled probabilities also, through `source_check`.
The review also fixed a default of zero tracer threads on hosts with few threads, silent zeros for unreadable Zarr chunks, a stop during the model load and a discarded result after a late worker failure. The digests are now taken before the run.
On seven synthetic crops with known layers (outside this repository), one block gave the fibre length of the resident trace within 0.1 percent and no sheet change. Blocks of 64 cells kept 95 to 97 percent of that length with no sheet change.
With the source check, ten live layers of a scan of 8,000 by 8,000 samples would hold about 140 GB of plain unpooled maps. The coordinator now packs each core as a run-length deflate stream on a store thread.
The packing ratio was 2.2 to 2.8 on noisy synthetic maps. The seven synthetic crops gave the same fibres with packing. No output of the real model supports a ratio.

## Sheet lock for Qual traces · 14 December 2026

`wf::flow::qual_curves` and a new `qual_constraints` overload accept a `SheetLock` option and a worker count. The default leaves every existing route unchanged.
With the lock, the facade estimates a sheet normal from the vertical and horizontal fibre evidence alone, removes path stretches that leave the sheet plane or lack a normal, and cuts a curve where its neighbours of the same family shift along the normal. It reads no field, surface or Lasagna input.
The workers prepare the lattices in parallel, trace the two families at the same time and trace seed windows ahead of an ordered commit. The curves and rows do not depend on the worker count.
The pinned Qual kernels in `components/cli` did not change. The rules live in `engine/src/workflow/qual_sheet.hpp`.
[Contract C-SDK-015](../specs/sdk.md#c-sdk-015-qual-fibre-tracing-and-field-transfer) adds eight requirements. The [Qual guide](../native-qual-workflow.md#lock-traces-to-a-sheet) describes the options.

A Linux x86-64 Release build passed 81 CTest cases. `make check-fast` and `make verify-pilot` passed. A ThreadSanitizer build of the Qual test reported no race.
On seven synthetic crops with known layers (outside this repository), the unlocked native trace gave 5.0 to 60.2 sheet changes per metre and the locked trace gave none, keeping 72 to 93 percent of the traced length.
With four workers on a shared cloud host, a locked run of one crop took 1.1 to 1.6 seconds. One worker took 2.6 to 3.8 seconds and `fibrs` 0.6.0 took 0.8 to 1.2 seconds on the CPU.
The lock and the workers support resident grids only. No real scan, paged grid or GPU exercised them, and the lock has no command line entry or curve file writer.
## Paged reference penalties · 15 December 2026

The [CPU session test](../native-stream-verify.md) reproduced an allocation
failure on resume when a reference weight was positive only at the last
node. The updated code resumed and verified that case, a scalar penalty,
a hard anchor and an implicit gauge at 44 MiB per process. Each case
matched all 228,004 field values and all 891 streamed windows. All 82
native tests passed, including resident comparisons for mixed constraints.
A separate attempt to include preparation in the same memory limit failed.
Preparation, other constraint formats, AMG, scientific parity, the full
product campaign and deployed services remain open.

## Paged hard anchors · 15 December 2026

The [capacity regression](../native-stream-verify.md) reproduced an
allocation failure during resume with one hard anchor. The updated
CPU session resumed and verified both 228,004-node fields at 44 MiB
per process with exact values, zero residual and zero anchor error.
The check covers the implicit gauge and one full-grid NPY anchor source
with no other constraints. Preparation ran outside the limit. Other
constraint layouts, AMG and the full scientific campaign remain open.

## Restored mesh binding · 15 December 2026

The [local recovery run](evidence/restore-mesh.json) matched 37 tables,
49 rows and 146 files. The isolated CLI reader checked the one API entry
marked `unknown_receipt`, the mesh database binding at `meshes/RUN.json`,
against the SQLite database and manifest before backup and after restore.
A separate reader check rejected changes to each of the three files.
The API still verified ten of eleven entries. This [rehearsal](studio-loopback.md)
used a local issuer and host CLI. Docker execution, deployed PostgreSQL,
OIDC, remote workers and scientific acceptance remain open.

## Restored artifact identity · 15 December 2026

The [local PostgreSQL rehearsal](evidence/restore-index.json) matched
eleven unique artifact paths, IDs, kinds, sizes, hashes and verification
flags before backup and after the HTTPS API restart. The API marked ten
as verified, including the field receipt. One `unknown_receipt` remains
unverified. A matching digest proves preservation of its bytes only.
The [test](studio-loopback.md) rejected duplicate and aliased paths in
unit cases. Deployed service and scientific checks remain open.

## CPU evidence for PR 43 · 15 December 2026

**Software work remains open.** The [state record](state.json) identifies
the tested code. Earlier reports describe prior revisions.

- All 82 native tests, six installed geometry tests, 69 symmetric and 52
  ordinary fold windows passed. Six helical and five parallel fibre cases
  passed. The pinned affine fit still fails at 58 chains. The two bounds
  conflict at 714 nodes. The [isolated proposal](../native-correction.md)
  preserves both bounds. It has no effect on the pinned comparison.
- [Session recovery](../native-stream-verify.md) reproduced 228,004 exact
  values with 44 MiB per resume and verification process. Initial preparation
  ran outside the limit. The capacity and disk exhaustion and process kill
  tests passed. AMG, constrained sessions and preparation retain resident data.
- The [selected product run](evidence/selected-products-43.json) exercised
  the twelve previously missing operations in an isolated Linux guest with
  a memory limit and zero swap. It used the C++ SLIM test adapter for surface
  export and the pinned historical binary for flattening. The other 47 did
  not run in that receipt. A broader CPU attempt had missing modules and
  no final receipt. A single 59-operation campaign remains open.
- The [local recovery check](evidence/local-recovery-43.json) restored
  37 PostgreSQL tables and 146 files. The check matched 11 restored files
  to the API sizes and hashes and checked the field verification flag. The worker refused a missing image. Deployed Docker,
  PostgreSQL, OIDC and remote worker acceptance remain open.

## Scientific checks and paging · 14 December 2026

**Software work remains open.** The [source inventory](science-inventory.md)
covers 3,429 definitions. The [helper map](science-helpers.csv) now traces
the 1,713 previously unclassified sites. Of 1,369 public sites, 302 have
candidate counterparts and 373 have alternatives. Classification alone
does not establish equivalence. Earlier entries below describe prior cuts.

### Evidence from this Linux CPU integration

The following checks used code from [PR 41](https://github.com/LimeGS/sprezzatura/pull/41).
The [state record](state.json) identifies the tested tree. Counts from
different campaigns can overlap.

- The clean standalone source archive passed 81 tests. The installed
  CLI and MCP checks passed with a competing executable on the search path.
  Recovery preserved the previous checkpoint after disk exhaustion and
  forced process termination.
- The single-process Core run with coverage and an initial CLI batch
  exited with code 137. Eleven smaller Core runs passed all 1,720 distinct
  cases without coverage. Triton used the CPU interpreter. The five-step
  restart campaign passed, including 171 Core and 103 CLI tests.
- Of 439 selected CLI cases, 437 passed. The two skipped spiral turns
  failed on rerun with the verified historical Flatboi image. The chart
  records show memory admission errors. A separate historical SLIM suite
  passed 10 tests and failed 6. These failures remain open.
- All 82 native tests passed with CT and HTTP enabled. The 18 installed
  field and SDK suites, 40 Qual and geometry adapter checks, 12 AMG cases
  and the five steps of the CT campaign passed. The installed Python
  payloads matched this checkout. The local dependency versions differ
  from the release lock. The [state record](state.json) lists the versions.
- [Fibre assembly](../native-afv.md) matched the reference on 319 AFV pairs
  and 1,090 stacked rows. The maximum field difference was `2.22e-16`.
  Checks include original slots, replacement targets, spline sampling and
  a CLI catalog built from SQLite.
- The [ordinary fold comparison](../native-spiral.md) passed 52 windows.
  A separate strict test failed at 6 of 13 symmetric widths. A different
  selected sheet displaced a node by up to 70 µm. All six helical
  [correction cases](../native-correction.md) passed. Parallel fibres
  failed one affine case with a maximum difference of `1.716e-8` sheets
  against a `1e-8` limit. Both diagnostics retain their original bounds.
- The real PHerc0139 w035 CPU crop converged. The maximum projection
  error was 0.002647 sheets against a 0.003 limit. Physical review remains
  open. The packaged C++ executable replayed a historical field byte for
  byte and completed the demo and verification without Python on PATH.

### Scope of memory and deployment checks

The [paged solver](../native-sweeps.md) and [streamed audit](../native-stream-verify.md)
handled 524,288 pairs under a 128 MiB address-space limit. This excludes
disk and the OS page cache. The iterative case used 216 windows and
7,077,888 observed nodes. The maximum absolute error was `5.08e-13`.
A stationary Qual input used 576 windows and 16,842,752 observed nodes
under the same limit. Both checks replayed identically.

The solver streams grouped rows. It keeps a window and group metadata
in memory. AMG also retains the sparse matrix and hierarchy.
The FP64 [CUDA replay](../field-cuda.md#paged-schwarz-rows) uses Jacobi
and host row projections. NVCC 13.0.88 built the sm_75 library. Execution
on a device is pending. Persistent sessions and checks outside the
quadratic, aligned-grid audit can still load the full problem.

All 59 [host routes](operation-replay.md) passed contract checks.
The installed CLI product campaign on synthetic data reached 45 passes
on its first run. A retry exited with code 137. The final run used a
larger scratch volume and the verified Qual V2 checkpoint. Atlas
verification and the model digest check both passed. The campaign
still failed with the following results.

| Result | Count | Scope |
| --- | ---: | --- |
| Passed | 47 | Products or command diagnostics checked |
| Failed | 4 | Memory admission refused constant-sheet preparation, sheet export, surface probe and TIFXYZ with no visible cgroup mount |
| Unexecuted | 5 | Setup or prerequisite failures |
| Blocked | 3 | Two operations with historical AppRun and enforced cgroup limits, original Helena tools and pins |

The portable CPU matrix also failed memory admission. Resource guards
remain active. The [local service rehearsal](studio-loopback.md) exercised
PostgreSQL 17.12, SQLite, HTTPS, competing claims and publication of
11 CPU demo artifacts. A separate local OIDC provider completed the
authorization code flow with PKCE. Container and remote worker acceptance,
production-scale performance and macOS ARM64 remain open.

## Resident array limit · 15 December 2026

The fixed resident limit of 67,108,864 values per array stopped a resident
grid at 22,369,621 nodes with an XYZ target. The limit now
[follows the usable memory](../native-arrays.md): one array may use a quarter
of it, between 67,108,864 and 4,294,967,296 values. The upper bound admits an
XYZ target for 1,431,655,765 nodes. `WF_MAX_ARRAY_VALUES` sets an explicit
count inside the same bounds. NPZ members, streamed sweep windows, tile
inference maps, tile merges and the session row profiles keep their fixed
bounds. A resident CPU run with prepared observations on a 96 × 496 × 496
grid of 23,617,536 nodes passed admission and preparation on a machine with
15 GiB. The previous build rejected that recipe. No grid above 2^31 values
and no production grid has run. Thirty-two-bit index use beyond the checked
paths remains unreviewed.

## Preparation speed · 15 December 2026

A profile of preparation on a 175A coarse slab of 7.79 million nodes with
3.96 million fibre rows took 111.6 s on one thread. SHA-256 took about 40 %
of it, because the run hashed the 2.4 GB AFV four times. The workflow now
[hashes the AFV at admission and at confirmation only](../native-afv.md),
hashes files on up to eight threads, and
[reuses the rows of preparation](../native-workflow.md#recover-a-workflow) in
the field stage of the same invocation. Fields are equal with and without
the reuse. The gain on that slab and on a production grid is unmeasured.
The importer builds segment rows on up to eight threads in file order.
AFV reading and long pairs still run on one thread.

## Same-fibre pairs · 15 December 2026

The field can read the [same-fibre pairs](../native-fibre-pairs.md) of the
fibre stream. The recipe key `fibres.fibre_pairs` names a `pairs.bin` file.
Each kept pair gives one row with weight 250 times the pair weight. The
route needs a resident run. The weights have no calibration, and no run has
used the pairs of a real scan.

## CUDA cell rows · 14 December 2026

The CUDA library gained [cell row entry points](../field-cuda.md#cell-rows) for
resident solves. A fibre row is described as the difference of two cell
stencils. Array sizes give 44 bytes per point and 16 bytes per row in FP32.
The CSR form needs 24 bytes per row and 32 bytes per nonzero entry.
The host packing, its checks and the kernel arithmetic passed on a CPU.
NVCC 12.0 compiled and linked the library for compute capability 7.5.
A manual run at revision 7cf0d75 passed the hardware check on one GTX 1660
with NVCC 13.5. CSR and cell rows took 56 iterations in FP64 and 40 in FP32.
The largest field difference was 1.0e-15 in FP64 and 4.8e-7 in FP32.
This fixture has 210 nodes. Device memory and solve time on a production
grid remain unmeasured. The workflow keeps CSR rows unless
`WF_CUDA_CELL_ROWS=1` selects cell rows.
The native GPU profile now runs the hardware check after a merge to main.

## Public entry review and product exchange · 14 December 2026

All 1,369 public-name definition sites in the three selected Python trees
have a review category. The index includes 286 possible direct counterparts
and 389 alternatives among those sites. Alternatives can have API, algorithm,
format and memory differences. The remaining public categories include
orchestration, optional AI, reference, vendor and signature rows. A total
of 1,713 non-public or nested sites lacked a classification at that cut.
The absence of an explicit gap row cannot establish functional parity.

The integrated CPU build passed 81 native tests. A separate local comparison
matched the decoded values in 48 sets of Lasagna channels. An AFV test
preserved 300 points and an integer ID above 2^53 across two blocks.
See [product export](../native-product-export.md) and the
[scientific library guide](../native-workflow.md#c-interface).

The 59 host operation checks verify contracts and routing. The 71 empty
project plans report missing inputs or invalid plans by design. These checks
do not populate the deployed acceptance matrix. Run the [release campaign](qualification.md)
on the final revision. Keep field recovery, scientific parity, physical
review and hardware evidence separate.

## Native coverage and limits · 14 December 2026

The [inventory](science-inventory.md) now classifies every public name in the
selected modules. Review the [documented differences](science-map.csv) before choosing
a migration path. The later helper map covers private and nested definitions.
A native alternative can change file formats, numerics or memory limits.

The standalone source archive passed 71 CPU tests. The packaged binary
replayed a historical field and 25 groups of eight competing recoveries.
The experimental independent-row CPU path handled 524,288 pairs in one
window with a 128 MiB address-space limit. This excludes the operating
system page cache and scratch storage. That test covered only independent CPU rows.
See [coherence](../native-coherence.md), [predicates](../native-predicates.md) and
[patch assembly](../native-patches.md) for the native library interfaces.

## Native data and geometry routes · 14 December 2026

The [command table](../native-workflow.md) includes physical AFV tiles,
arrival fields, evaluation splits, UVW queries, atlas replay and mesh reduction.
CPU comparisons covered 80 fibre and 70 spatial split manifests, 25 arrival
fields, 128 Huber examples and 125 Deep Zoom cases. One real PHerc0139
crop passed in CPU mode. Mesh reduction can produce different triangles.
A historical chart restart uses the UV map and rebuilds solver state.
These observations do not establish physical acceptance or deployed parity.

## Scientific migration and local interface checks · 14 December 2026

The [definition inventory](science-inventory.md) identifies possible replacements
and missing cases. A matching symbol cannot establish numerical equivalence.
The [operation replay](operation-replay.md) checks the installed CLI, plans
and argument routing. The [local browser run](studio-loopback.md) checks
sessions, worker claims and the same operation catalog over HTTPS.

CPU checks covered interrupted historical restarts, bounded Qual pooling,
[disk parameterization](../native-disk.md) and [turn splicing](../native-splice.md).
On the local mesh comparison, Python used a fixed 64 MiB memory report.
All 12 MVC and nine valid ARAP maps agreed within 2e-9. Three historical
ARAP maps had boundary crossings. Native validation rejected all three.
The candidate still needs per-operation execution, deployment checks,
physical review and release receipts on the same revision.

## Failure handling · 14 December 2026

Failures now carry a class (`resource`, `io`, `input` or `failure`) in the [event log](../native-events.md) and on standard error. System call errors carry errno text and, at file, sync and publication calls, the path.
`scroll solve` checks free space and reserves each new field before a sweep, removes stale staging copies, and accepts `--keep-sweeps K`.
A second interrupt ends a command at once. Commands without checkpoints keep the default signal action.
An unusable queue entry moves to `rejected/` instead of stopping the consumer.
The Studio worker no longer kills a job when the API is unreachable. It pauses after 900 s, and the API reattaches the original process by its fencing token. Failed attempts record the engine error from the event log or stderr.
[Contract C-OPS-018](../specs/operations.md#c-ops-018-failure-handling-in-the-standalone-command) adds six requirements. The Studio tree pin in `provenance/import.json` records the reviewed changes.

A Linux x86-64 Release build passed 54 CTest cases. `make check-fast` and `make verify-pilot` passed.
Studio's new and lifecycle tests passed. The full Studio suite showed the same 113 environment failures on this branch and on main (no `winding_field` in the container).
No real scan, GPU, full disk or Studio redeploy exercised these paths.

## Tiered CI · 14 December 2026

Pull requests and pushes to `main` run the [fast checks](../../.github/workflows/ci-fast.yml) on `gpu-1`.
Core and CLI suites run only when their sources change. The heavy Linux suites run nightly.
Lean runs on its own paths. See [incremental CI](qualification.md#incremental-ci).
Hosted runners are unavailable for this account. The fast checks have not run on `gpu-1` yet.

## Extended two-card replay · 14 December 2026

[Run 49326484215](https://github.com/LimeGS/sprezzatura/actions/runs/49326484215)
on `ac71788` failed its final SDK check. The CPU producer fed all 32
small jobs to one worker. The test now synchronizes two real calls after
the serial warm-up. It still requires successful solves on both cards.
A delayed input reader reproduced the original failure in a CPU harness.

The preceding checks passed on two GTX 1660 cards.

* The 209,475-node case converged in 11 sweeps. The maximum difference
  from CPU was 8.89e-16 or less. One GPU and two GPUs produced the
  same sequence of field hashes in both repeats.
* On PHerc0139, one CUDA window converged. Its field differed from CPU
  by at most 8.99e-14. The split case tested two sweeps and restart.
  Its maximum difference was 2.67e-15. It did not reach convergence.
* Both field oracles, the native demo, cuDSS and 42 Triton tests passed.

The event reader now groups interleaved records by attempt. The CLI
reads the backend diagnostic after the call returns. An injected failure
previously gave an empty message and now returns the original text.

## Concurrent recovery and event logs · 14 December 2026

Eight simultaneous recovery commands could reuse an attempt number in
the same log. The [writer](../native-events.md) now locks the log until
it publishes the start record. A test with 25 groups of eight processes
produced 200 distinct attempts across 25 logs. Each group published one
field. All fields matched the reference. Holding an external lock
prevented logging but did not prevent recovery. The new regression test
failed on the previous writer and passed with the lock.

## Scientific workflows and device replay · 14 December 2026

* P04. Use [spiral-quality](../native-spiral-quality.md) to check turn continuity.
  The native diagnostic matched 25 historical test cases.
  [Range extraction](../native-range.md) matched roots and coordinates
  in 36 comparisons with the historical implementation.
* P05. [recover-field](../native-recovery.md) restored a stopped historical
  field and observation mask exactly. A fresh native solve converged in 24
  sweeps. Recovery does not reproduce an interrupted inner iteration.
* P07. The [Qual probe](../native-sweeps.md#optional-capacity-probes)
  checked 16,842,752 observed nodes and 12,166 generated rows across 576
  windows under 128 MiB. This stationary case exercises acquisition and
  residual evaluation. The separate 192³ case exercises an update.
* P08. [Attempt 2](https://github.com/LimeGS/sprezzatura/actions/runs/49315164114/attempts/2)
  passed on two GTX 1660 cards at `a863975`. The one-card and two-card
  hashes matched across three repeats in each precision. The three-sweep
  check tested replay without convergence. Repeat the
  [extended profile](ci-runner.md#extended-gpu-checks) for the new code.
* P09. The [PHerc0139 crop](../native-real-crop.md) converged on CPU.
  [audit-surface](../native-surface-audit.md) checked 4,800 vertices and
  9,188 triangle centers. One center lacked full observed support. The
  crop permits one exception. The default permits none. All 2,730
  nonlocal candidate pairs were disjoint.

These results cover bounded numerical cases. Full scans need a larger host.
Review physical sheet identity on the original scan. The release remains open.

## Local event log · 14 December 2026

The standalone command and the worker write a [local event log](../native-events.md) beside each output path.
A watchdog thread records heartbeats and warnings for stalls, residuals, disk, memory and idle GPUs.
The `monitor` and `report` commands read that log alone. `wf_last_error_v1` returns complete solver error text.
Contracts C-OPS-015 to C-OPS-017 in the [operations register](../specs/operations.md) add 24 requirements.

A clean Linux x86-64 Release build passed 50 CTest cases, including five new cases.
The event test also passed under ASan, UBSan and TSan in a separate single-test build.
`make check-fast` and `make verify-pilot` passed. No real scan, GPU or long run exercised the log.
A stand-in library supplied the GPU counters. No NVIDIA driver was present.
The CUDA plugin and cuDSS keep their bounded error text. No CUDA toolkit was available to rebuild them.
The imported Python command and Studio do not use this format. Their sources are pinned imports.

## Field workflows and recovery · 14 December 2026

The [native CLI and SDK](../native-workflow.md#work-with-an-existing-field)
provide calibration, field correction, spiral crossings and UVW export.
The [prepared interface](../native.md) can restart a pinned generation
with a new solve. The [global solver](../native-sweeps.md) pages NPZ
stencils and schedules independent windows across CPU or CUDA lanes.
The [renderer](../native-render.md) samples one layer at a time in batches.

CPU fixtures covered historical prepared formats, concurrent writers,
two complete synthetic grids under 128 MiB and a 245-layer stack under
64 MiB. The [first device job](https://github.com/LimeGS/sprezzatura/actions/runs/49313120804)
failed during toolkit discovery. The native job now invokes the resolved
compiler directly. See the later two-card result above. Full-volume scans,
historical application imports and full release qualification remain open.

## Native device replay · 14 December 2026

The optional [native profile](ci-runner.md#native-field-replay) checks the field solver
on one or two idle GTX 1660 cards. It does not certify a production sweep or the installed stack.
The package and image checks refresh import caches before inspecting the installed modules.
This covers a stale directory listing observed in [the pilot](https://github.com/LimeGS/sprezzatura/actions/runs/49302578032/job/151722204468).

## Linux CPU replay · 14 December 2026

The [preflight](https://github.com/LimeGS/sprezzatura/actions/runs/49292033234) passed on `gpu-1`.
The [first Linux run](https://github.com/LimeGS/sprezzatura/actions/runs/49292737330/job/151664123838)
matched all nine products across the three trees. Three Haswell UV hashes differed from the SkylakeX recording.
The independent portable check passed. The [CI profile check](golden-cpu.md#private-linux-ci) keeps nine exact comparisons.
The separate historical replay still requires all original hashes. Release qualification remains open.

## Private CI runner · 14 December 2026

The [setup guide](ci-runner.md) describes the Debian service, preflight and activation.
The Linux and Lean jobs require an explicit readiness variable. GPU and Apple Silicon runs are manual.
A skipped job supplies no evidence. Live service, Docker, numerical replay and hardware checks remain open.
The [routing tests](../../tests/ci_workflows.py), [host tests](../../tests/ci_runner_test.py)
and [device tests](../../tests/gpu_launcher_test.py) cover configuration and simulated failures.

## README verification · 14 December 2026

The [quick start](../../README.md#quick-start) uses the standalone CPU executable.
A clean Linux x86-64 build from [a163495](https://github.com/LimeGS/sprezzatura/commit/a1634952c60286c4e749bb408f80328902929dae)
passed 41 CTest cases. The demo, TIFXYZ check, recipe replay and both prepared examples passed.
The root pilot passed 169 tests. Package builds passed. The release plan remained `NOT_RUN`.
The README changes the repository digest. Use the preceding revision to replay the historical evidence.

## Specification review · PR 22 · 14 December 2026

[PR 22](https://github.com/LimeGS/sprezzatura/pull/22) adds the [contract register](../specification.md),
[controlled terms](../glossary.md) and [review findings](../spec-audit.md).
The [tested revision](https://github.com/LimeGS/sprezzatura/commit/1151ff0fc63c8576d523715e158312c493ce3da4)
has tree `3036fe9a99339e94c64bf378150c30d32cbfcbd2`.
The subsequent handoff adds the audit and scoped evidence. It preserves the checked inputs.

The register links 324 requirements to 78 contracts. Use `make spec-check` and `make spec-trace`.
The [evidence index](../spec-reports/2026-12-14-cpu/index.json) covers 21 passing checks and one blocked cuDSS check.
The local CPU run passed all 41 CTest cases. The final pilot passed 169 root tests including 17 specification tests.
The SDK CPU profile recorded 37 tests. Do not add counts from overlapping suites.

At the tested revision, [Migration checks](https://github.com/LimeGS/sprezzatura/actions/runs/49280042135)
and [Lean numerical contracts](https://github.com/LimeGS/sprezzatura/actions/runs/49280042134)
reported nine failed jobs with no assigned runner and zero recorded steps.
No runner diagnosis follows from these records. Remote validation remains outstanding.

The historical release matrix returned exit 2 with 245 outstanding entries.
The plan ran without launching qualification. Keep deployment and release blocked.
See [qualification](qualification.md) for the separate hardware, service and real-data requirements.

## Native CT-to-sheet pipeline · PR 21

[PR 21](https://github.com/LimeGS/sprezzatura/pull/21) integrates the
[scientific workflow](../native-volume.md) from
[81e8241](https://github.com/LimeGS/sprezzatura/commit/81e8241e9541f99b9e731c7594393de0215c73fd).
The optional provider formatting change at
[db5a2a6](https://github.com/LimeGS/sprezzatura/commit/db5a2a6a051da20626fe7bb48032a2125a86f7a9)
preserves its Python syntax tree. The
[standalone export](https://github.com/LimeGS/sprezzatura/tree/6331bdb251ee912b82f07a0fa04cbfc546e362c8)
matches all 223 files and modes of the indexed source archive. It has
no Python or notebooks. Keep this distribution branch separate from main.

```sh
git clone --depth 1 --single-branch --branch distribution/cpp-81e8241 \
  https://github.com/LimeGS/sprezzatura.git sprezzatura-cpp
cd sprezzatura-cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DWF_WORKFLOW=ON -DWF_CT=ON
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure --no-tests=error
bash tests/native-capacity.sh build
tests/native-gpu.sh --build build --output /tmp/native-smoke --cpu-only
```

### Implementation and limits

| Path | Available in this revision | Remaining boundary |
| --- | --- | --- |
| [Preparation](../native-prepare-grid.md) and [global solve](../native-sweeps.md) | CT, presence and winding maps or manifests, hard values, initial field, references, nonlocal pairs, grouped rows and Qual | CPU Schwarz for the quadratic objective. Budget for the pooled Qual grid, seed order and the local matrix in each active window |
| [Calibrated maps](../native-resample.md) | Mixed Lasagna scales, physical map-to-grid interpolation and source-lattice Qual tracing | Axis-aligned inputs in one reference frame. Qual supports up to 16,777,216 input nodes |
| [Volume](../native-volume.md) and [slabs](../native-slabs.md) | Restart, residual verification, direct slab extraction, single and multiple levels, cut recovery, stitching and TIFXYZ | Final mesh, raster and depth stack still use RAM. Real scroll topology needs review |
| [Tiled inference](../native-infer-tiles.md) | Reusable external AI provider for SD2, Qual and Winding. Frozen inputs use the C++ executable alone | Validate trained checkpoints, edges and preprocessing on real scans |
| [Worker](../native-worker.md) | Pinned local CPU attempts, durable claims, STOP, cancellation and recovery | Remote Web UI claims, fencing, heartbeat and publication remain on the existing services |
| [GPU smoke](../native-gpu.md) | Single-device native field comparison and optional cuDSS check | Hardware, multi-GPU qualification and physical review remain open |

### Evidence for this cut

* The release build with warnings as errors and HTTPS support passed 40
  CTests plus the prepared pilot. A separate rebuild with no Python or
  libpython passed 41/41 CTests, installed CLI and MCP verification.
  That filesystem used the host network namespace and disabled HTTPS.
* ASan and UBSan covered 32 distinct workflow tests across runs.
  An initial compilation exceeded available memory. A serial build
  completed. Three evolving CLI tests hit older binaries or argument
  lists. All eight affected checks passed after rebuilding, as did the
  separate rolled-sheet case. LeakSanitizer was unavailable under ptrace.
* With a 128 MiB virtual address limit per process, the analytic
  192³ field reached a relative residual of 8.83e-13 in 216 windows.
  A separate 16,385 × 64 × 64 Zarr fixture produced 31,752 triangles.
* The resident and disk routes were independently checked against
  historical CPU 2.1.1 on three synthetic scans. Each matched nine
  masks and 3,609 of 3,610 CT samples exactly. The largest sample
  difference was 7.63e-6 and the largest field difference was 4.80e-7.
  The triangulations differ. Geometry checks used surface bounds,
  interpolated coordinates and area.
* The two-window Qual fixture preserved 152 constraints through the
  global solve and produced two verified sheets. Five CPU PyTorch tests
  passed with synthetic checkpoints. The calibrated transfer checks
  covered 20 grid cases and three elongated maps up to 647 samples.
* `make check-fast`, `make verify-pilot`, `make test-packages`,
  installed-product isolation, 37 SDK checks and CPU/CUDA context staging
  passed. `make qualify PLAN=1` inspected the campaign only. The host
  had no Docker engine to execute the image builds.
* CUDA 13.0.88 compiled the field plugin for SM 75, 80, 89 and 90.
  The CPU smoke and crop template passed. The explicit CUDA probe
  failed at the driver check and never reported success. The cuDSS
  route needs its separate supported CUDA 12 toolchain and hardware.
* [Migration checks](https://github.com/LimeGS/sprezzatura/actions/runs/49260306538)
  and [Lean](https://github.com/LimeGS/sprezzatura/actions/runs/49260306721)
  failed on the code revision. All nine jobs had runner ID zero and
  zero steps. The job log endpoint returned HTTP 404. Review the current
  revision on a functioning runner before treating CI as passed.

## Scientific workflow and optional inference · PR 20

[PR 20](https://github.com/LimeGS/sprezzatura/pull/20) extends the
[standalone C++20 workflow](../native-workflow.md). Local tests used
the exact tree of [7c7a6ef](https://github.com/LimeGS/sprezzatura/commit/7c7a6ef39726eaf60d1d902d515d14537444c644).
The [private source export](https://github.com/LimeGS/sprezzatura/tree/09ab5044d95c1f3fe3c20642b3a97d0aaccc6ffc)
matches the source archive at all 188 paths including file modes.
It has no Python or notebooks. Keep distribution branches separate from main.

```sh
git clone --depth 1 --single-branch --branch distribution/cpp-7c7a6ef \
  https://github.com/LimeGS/sprezzatura.git sprezzatura-cpp
cd sprezzatura-cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DWF_WORKFLOW=ON -DWF_CT=ON
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure --no-tests=error
bash tests/native-capacity.sh build
```

### Implementation checklist

| Path | Delivered | Remaining scope |
| --- | --- | --- |
| [Winding Surface](../native-winding-import.md) | Aligned NPZ, signs, coverage, hashes and sampled FP16 embeddings for AFV | Arbitrary input registration and full production archives |
| [Frozen maps](../native-prediction.md) and [inference](../native-infer.md) | Native Lasagna, presence and Qual adapters. Explicit one-window PyTorch provider for SD2, Qual V2 and Winding Surface | Trained checkpoints and parity for all inference and resampling modes |
| [Scroll execution](../native-scroll.md) | Planning, strided CT, overlapping tiles and restart. Shared-grid refinement handles cross-tile pairs, anchors and references | Refinement requires resident preparation and merge |
| [Global residuals](../native-stream-verify.md) and [sweeps](../native-sweeps.md) | Reopen sealed fields, audit the global objective and resume disk-backed CPU Schwarz | Disk sweeps accept prepared observations without external constraints. No complete out-of-core CT-to-sheet claim |
| [Turns](../native-turn.md) and [stitching](../native-stitch.md) | Signed cut recovery and continuous supported raster mesh and TIFXYZ | Real topology, physical continuity and original slab mesh equivalence |
| [Isolation](../native-package.md) | Standalone CLI, SDK and local MCP. Only explicit infer launches a provider | Legacy application, service paths, notebooks and historical qualification tooling still use Python |

### Evidence and limits

* 34/34 CTests and the installed CLI and MCP passed in a filesystem
  without Python or libpython. The HTTP backend was off. The host
  network namespace remained available. A separate Release build
  with libcurl and warnings as errors passed 33 tests plus the prepared
  pilot. All 25 workflow tests passed under ASan and UBSan across the
  suite and a targeted scroll retry with reduced ASan quarantine.
  LeakSanitizer was off. Concurrent builds exhausted memory during
  the first isolated compile, one provider run and the scroll test.
  Each affected check passed separately.
* The capacity probe reopened a 192³ field in 216 windows under a 128 MiB
  CLI address-space limit. Maximum absolute error was 5.08e-13. The
  prescribed gradient has local support. A separate nonconservative
  example failed the merged residual and passed after constrained
  refinement. The two-turn fixture recovered 40 nodes and eight seam
  triangles. A damaged joined mesh failed verification.
* Three synthetic volumes were compared to the historical CPU code
  at 2.1.1. Maximum absolute field error was 4.80e-7. All nine masks
  and 3,609 of 3,610 valid intensity samples matched when resampling
  the native XYZ coordinates. One differed by one FP32 ULP. The mesh
  triangulations differ. Four [provider checks](../../providers/pytorch/README.md)
  used synthetic weights. No trained-model accuracy or UV parity claim.
* `make check-fast` passed 152 tests. `make verify-pilot`,
  `make test-packages`, isolated installation and `make test-profiles`
  passed, including 37 SDK checks. CPU and CUDA image contexts were
  staged. NVCC 13.0.88 compiled the CUDA field backend for SM 75, 80,
  89 and 90. Docker, cuDSS, device execution, Lean, real volumes and
  physical review remain open. `make qualify PLAN=1` only listed the campaign.
* On the code revision [Migration checks](https://github.com/LimeGS/sprezzatura/actions/runs/49203915578)
  and [Lean](https://github.com/LimeGS/sprezzatura/actions/runs/49203915562)
  reported failure. All nine jobs had runner ID zero and zero steps.
  Local results cannot establish a hosted CI pass. Digests and scope
  are recorded in [state.json](state.json) under `scientific_native`.

## Standalone C++20 workflow · 2026-12-13

[PR 19](https://github.com/LimeGS/sprezzatura/pull/19) adds a
[native product](../native-workflow.md) at
[5266bd8](https://github.com/LimeGS/sprezzatura/commit/5266bd89eb85b07353873875a8ec6dcf194a26df).
The [private source snapshot](https://github.com/LimeGS/sprezzatura/tree/2d543e16dad0be62333044ce6800929af7c2623f)
contains 152 files, zero Python files and zero notebooks. Its Git tree is
`388b87a07df4793e9a6ebc9a8a0f00f068ce3b78`. All file IDs and modes matched
the [source archive](../native-package.md). A shallow checkout retrieves
only that snapshot. Never merge the export branch back into main.

```sh
git clone --depth 1 --single-branch --branch distribution/cpp-5266bd8 \
  https://github.com/LimeGS/sprezzatura.git sprezzatura-cpp
cd sprezzatura-cpp
cmake -S . -B build -DWF_WORKFLOW=ON -DWF_CT=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure --no-tests=error
build/sprezzatura demo --output scan
build/sprezzatura verify --output scan/run
```

### Local evidence

* GCC 14.2, C++20 and CMake 4.5 built the extracted sources on Linux
  x86-64 in a minimal filesystem with no Python executable or libpython.
  All 25 CTests passed. The fixture required Linux UAPI headers, flock
  and mkfifo in that environment. The offline binary used no HTTP backend.
  A separate Release build with libcurl and warnings as errors passed
  24 CTests and the prepared test through `make verify-pilot`. The
  installed CLI completed the scan and verification with an empty PATH.
* The 16 workflow tests passed under ASan and UBSan. The first CLI test
  discarded the sanitizer settings and hit the environment's LeakSanitizer
  restriction. Its targeted repeat passed after propagating the options.
  Leak detection remains untested. The 18,432-triangle CPU regression,
  300 seeded solves, CLI restart, corrupted history, MCP boundaries and
  multi-level checks are included.
* The CPU demo prepared 1,536 observations, solved the field and rendered
  three CT layers. A separate 64³ synthetic prepared recipe with half the
  nodes fixed in a checkerboard pattern paused at zero iterations, resumed
  from paged rows and produced the exact linear field with zero residual.
  This case checks serialization and grounding. It is not a performance
  benchmark. The [TIFXYZ](../native-render.md), [AFV](../native-afv.md),
  [tile](../native-tile-merge.md), [observation](../native-observations.md)
  and [Qual](../native-qual-workflow.md) notes describe module boundaries.
* `make check-fast` (152 unit tests), `make verify-pilot`,
  `make test-packages`, isolated product installs and `make test-profiles`
  passed. Both CPU and CUDA image contexts were staged. The separate
  `BARE_RUNTIME=1` comparison requires Docker, unavailable here.
  `make qualify PLAN=1` produced the plan only.
* [Migration checks](https://github.com/LimeGS/sprezzatura/actions/runs/49192276577)
  and [Lean](https://github.com/LimeGS/sprezzatura/actions/runs/49192276581)
  failed on the code revision with zero assigned runners and zero steps.
  The two log requests for the C++ and Lean jobs returned 404. No CI
  success is claimed.

### Open work

The full integration repository has 907 tracked Python files and three
notebooks. Its Python application, model inference and service backends
remain in use. The native product handles calibrated subsets and frozen
predictions. Large-volume orchestration, full model and application parity,
automatic turn separation, topology differences from Lewiner, Docker,
Lean, live downloads, device qualification and real CT review remain open.
No previous acceptance gate is closed by this development evidence.

## CPU integration and GPU handoff · 2026-12-13

[PR 18](https://github.com/LimeGS/sprezzatura/pull/18) builds on
[the previous merge](https://github.com/LimeGS/sprezzatura/commit/cb3afa6112cf8ceda05dd1a1e5cda881fa013178).
The [code revision](https://github.com/LimeGS/sprezzatura/commit/e896b4ce032d81ef4ca728137dfbafed1b049329)
has tree `6461732abbaf1fdb4a0ec90af6b67badf2198f9c`. The handoff records
the active trees and installed payload digests in [state.json](state.json).
The evidence below is for development. Release qualification remains open.

The Linux checks used cached scientific dependencies, including Matplotlib
3.10.8. Repeat the CPU replay in an isolated environment with the pinned
versions, including Matplotlib 3.11.2.

### What changed

* The [integrated scroll notebook](../sdk.md) uses the installed SDK, checks
  the checkout and replays local predictions. The published profile still
  uses the released pins. Each has a separate CUDA export check.
* The [block coordinator](../field-dispatch.md) separates planning, crop
  loading, workspace retention, coarse reduction, local guards, ordered
  commits and recovery. The identity covers each phase. Verification can
  measure the owned equations with known exterior values and independently
  check custom providers that declare their original stencil. A subdomain
  result cannot certify global convergence. An opaque objective remains
  unverifiable. Worker errors now unwind the CUDA stream before the device.
* [Checkpoint migration](../checkpoint-migration.md) imports complete stopped
  CPU sweeps into a new native session. It compares decoded values and
  residuals and preserves a rollback generation. Restarting a partial sweep
  still requires its original matching runtime.
* [Qual](../../components/cli/docs/NATIVE_QUAL.md) adds bounded C++20 tensor
  preparation and retains the reference LAPACK eigensolve. The optional
  [geometry library](../../components/cli/docs/NATIVE_GEOMETRY.md) handles
  surface lattice recovery and spiral rasterization. The [iterative cuDSS
  comparison](slim-direct.md) leaves the resident CuPy production path intact.
  Python remains in the SDK, orchestration, data adapters and reference paths.
  The standalone executable consumes prepared inputs.

### Local evidence

* Source reconstruction, catalog and history checks, 152 root unit cases,
  `make verify-pilot`, isolated packages and all 314 installed files passed.
  The final Core verifier passed review, API, golden, end-to-end and
  cross-version checks. Ruff and mypy passed. The full Core run passed
  1,717 cases with 92.01% coverage before the final bound and stream fixes.
  All 97 affected cases passed after those fixes, including three new tests.
* Release and ASan/UBSan passed nine CTests each with leak detection disabled
  in the latter. The installed `field-sdk` suite passed 126 cases across
  17 scripts. The dedicated CMake Qual and geometry checks passed 40 cases
  and two publication and restart checks. Both `make test-ct` and
  `make test-resume` passed all five checks. The installed notebook produced
  the same X, Y, Z and mask TIFF bytes as the command.
* The [certificate preflight](../certificate.md) exercised ten sessions,
  21 committed states, five exact-model translations and 32 malformed inputs.
  Lean and Lake were unavailable. The 280 declarations were counted statically.
  The formal build and axiom audit still require execution.
* CLI workflow checks passed 466 cases. Spiral, surface and Colab checks
  passed 164 with two historical Flatboi skips and one CUDA skip.
  TIFXYZ checks passed 82 with 1 skipped.
  Installation and container-layout checks passed 71 with one skip.
* The Web UI passed the frontend build, formatting, 989 backend tests and
  88 installed API checks. The host capture matched 59 operations across
  39 roots. The frozen 55-operation comparison stays intact. Chromium 158
  covered 173 distinct cases across runs, with 148 using fixtures and 25
  using local services and the candidate contract. Seven remain open, two
  for public S3, four for the Docker worker and one for an authorized Paris4 OBJ.
* CUDA compiled for SM 75, 80, 86, 89 and 90. The cuDSS loop passed its
  host tests with a CPU linear solver. The integrated CUDA notebook refused
  a missing device. No local check establishes physical GPU behavior.

### Open checks and recovery

The CLI verifier passed flag, demo and cross-version checks. It warned
about the missing CuPy runtime and refused the same three products as the
baseline in the golden comparison. The portable comparison also refused
LSCM patches, the LSCM sheet and the native mean-value map. This host
reports a cgroup without a readable controller and has less free scratch
space than the default reserve. The installed historical replay passed
14 cases and failed 228 with the same case outcomes as both earlier local
captures. We traced 203 rejections to memory accounting, 22 to CPU slots and three
to disk space. Each of the 228 cases passed separately with simulated
controller or disk telemetry in disposable diagnostic environments. This
is diagnostic evidence only. Keep these cases open until the real
[CPU replay and GPU campaigns](gpu-runner.md) run on a suitable host.

The initial [migration](https://github.com/LimeGS/sprezzatura/actions/runs/49182117267)
and [Lean](https://github.com/LimeGS/sprezzatura/actions/runs/49182117296)
jobs had no assigned runner and executed zero steps. Check the latest SHA
independently. Docker was unavailable. CPU and CUDA image contexts staged
successfully, but the CPU archive gate refused packaging without a passing
bare-runtime result. Run the remaining [qualification campaign](qualification.md)
including deployed identity, database restore, macOS arm64, real CT, independent
physical review, performance and final release checks. Use the previous
matching checkout and a stopped data copy for [rollback](rollback.md).

## Pre-GPU integration · 2026-12-13

Base [PR 16](https://github.com/LimeGS/sprezzatura/pull/16) merged at
`b10bc2464ebd735863370d861927b5e0a409e07a`. All older receipts below
describe their original inputs. The following checks used the updated
component trees identified in [the import record](../../provenance/import.json).

The [private integration PR](https://github.com/LimeGS/sprezzatura/pull/17)
adds [isolated GPU setup](gpu-runner.md#fresh-cu128-host). Local wheel
installation matched all 301 files. Launcher tests cover one-device scope,
physical device identity, failure propagation and checkout changes using
fixtures. On the first PR head, [migration](https://github.com/LimeGS/sprezzatura/actions/runs/49178670942)
and [Lean](https://github.com/LimeGS/sprezzatura/actions/runs/49178670896)
reported eight failed jobs with zero steps and no runner names. Check the
newest run independently.

### Changes

* Rebuilt the [host matrix](compatibility.csv) from the shared CLI and SDK
  configuration. Independent wheel capture matched 39 roots, 59 operations
  and digest `45fb9c497ac433837f569995a7c8f937d877e213af5657ff682bbf339b6edef8`.
  The frozen 55-operation contract stays unchanged. Image checks remain open.
* [Native Jacobi](../field-cpu.md#fp32-jacobi) supports FP32 iterations, exact
  anchors and FP64 stopping checks. FP64 is the default. AMG requires FP64
  CPU. The optional [observation cache](../field-dispatch.md) validates the
  contents of each crop and refreshes exterior values on every visit.
* [Spill conversion](../prepared-spill.md) streams prepared constraints to
  disk. The standalone solver pages its schedule. The 256-cubed grid limit
  is an admission ceiling. A synthetic run used 1,048,576 nodes, 2,097,153
  rows and 1,024 blocks under a 24 MiB address-space limit per child. It
  reproduced the continuous field after a pause. Disk space and filesystem
  cache remain separate requirements. [E2](../tiles.md) stays opt-in because
  tile initialization reduced sweeps but increased total time on this fixture.
* The [scientific SDK](../sdk.md) exposes reconstruction, continuation,
  independent residual verification, surface extraction, spirals and sheet
  export. Configuration, field preparation, scroll processing, spiral geometry
  and publication are separated from argument parsing. The optional
  [C++20 Qual kernels](../../components/cli/docs/NATIVE_QUAL.md) cover bounded
  fibre generation. YAML, model code and reference generation have separate
  installation extras. Full installs retain them.

### Local evidence and remaining checks

* Linux x86-64 passed the fast and pilot checks, source reconstruction,
  wheel and source packaging, isolated product installation, Core verification
  and 1,690 Core tests. Release and ASan/UBSan each passed nine CTests with
  leak detection disabled for the sanitized run. CUDA compiled for SM 75,
  80, 86, 89 and 90. Physical device execution is pending.
* The 16 installed scientific suites passed 108 cases. Synthetic CT, AFV,
  Lasagna, field continuation, mesh, spiral and atlas ran through the SDK.
  Local and HTTP Zarr checks reproduced the masks and returned zero maximum
  sampled error. CT and restart campaigns passed all five checks each.
  The Web UI backend passed 989 tests including dependency-related retries.
  The separate installed CLI contract suite passed all 88 cases.
* The Linux host reports a cgroup but has no readable controller mount.
  The same 23 CLI cases failed on this tree and the base. The portable and
  component comparisons refused three products (LSCM patches, LSCM sheet and
  the native sheet mean-value map). Keep memory admission enabled. Rerun
  `make test-cpu` on a host with a readable memory controller, including
  `tests/scientific_sdk.py --sheets`. Docker is required for the bare runtime,
  images and deployment. Local context staging did not build the images.
* The [Lean retry on the base](https://github.com/LimeGS/sprezzatura/actions/runs/49172886939)
  returned zero steps and no runner name. Recheck CI on the integrated SHA.
  Run [GPU qualification](gpu-runner.md) with two visible devices, including
  the [direct cuDSS comparison](slim-direct.md), followed by real CT,
  deployment, browser, Lean, platform, performance and rollback checks.
  No production defaults have been switched to experimental kernels.

## Prior native field integration · 2026-12-13

The [scientific CLI](../field-pipeline.md) accepts `--field-kernel native`.
The [host library](../field-dispatch.md) runs the C++20 sweep plan, block
and stencil restrictions, coarse assembly, energy decisions, decoded residual
checks and durable checkpoint transactions. The [SDK](../field-sdk.md) exposes
CPU FP64 Jacobi, AMG and spectral field solves, Schwarz and nonlinear relations.
A positive `field_atol` requests an additional absolute error bound on supported
CPU solves. [CUDA](../field-cuda.md) handles FP64 Jacobi local PCG. CUDA runs
also require the matching host library. A native request fails if unsupported.

Python still supplies observations, user callbacks, worker dispatch and v1
JSON, NPY and NPZ serialization. The existing eager and fused paths remain
available as references. For a prepared problem without Python, use the
[standalone executable](../native.md) in its own workspace. The scientific
format and the standalone format have different restart contracts.

The CPU regressions cover interrupted publication inside a colour, reuse of
observation and index buffers, failure to preserve an anchor, worker-count
changes on restart and cancellation in the physical residual. Binary and
adapter digests bind scientific restarts to the implementation.

The Linux x86-64 development check passed all 14 installed SDK suites
(96 cases), the Core reference and restart checks, `make test-ct` and
`make test-resume`. The standalone spill test used a 131,072-node synthetic
system, 32 blocks and 262,143 rows. A pause after sweep one and a change
of worker count reproduced the continuous generation after six sweeps.
Release and ASan/UBSan CTests passed with leak detection disabled under
the debugger. The local CLI comparison stopped at three memory checks
on both sides because the host exposes no cgroup limits. The strict CPU
profile also requires the recorded Python build. CUDA compiled for SM
75, 80, 86, 89 and 90, with no usable driver in this environment.

These development results cover synthetic inputs. Run the installed CPU,
CUDA and multi-GPU campaigns on this revision before promotion. CUDA device
memory outside the PyTorch allocator is unmeasured. Restore the matching
wheels, libraries and a stopped workspace copy together for rollback.

## First sign-in and GPU preflight · 2026-12-13

Concurrent REST and MCP requests can race when creating the same user.
The API now resolves conflicts on the unique subject and reads the winning
row in the request transaction. The regression test interleaves two real
SQLite sessions. Recheck deployment authentication on the candidate image.

The [GPU launcher](gpu-runner.md) checks the paired cu128 locks or the CUDA
12.9 extra according to the installed PyTorch runtime. A package check alone
does not qualify hardware. Both device campaigns and real CT remain pending.

## Portable CPU and recovery follow-up · 2026-12-13

The [second PR 16 run](https://github.com/LimeGS/sprezzatura/actions/runs/49115743602/job/151085482405)
on merge ref `6b2df67` matched all nine CPU hashes and failed five Web UI
tests during unbound field inspection. This revision guards that path,
checks signed OIDC tokens over REST and MCP with a loopback key server,
and keeps key retrieval off the event loop. Deployment evidence is pending.

The [portable check](golden-cpu.md#portable-numerical-comparison) covers
native CPU dispatch and preserves the strict replay as a separate gate.
The CLI now resolves nearly tied planar centroid projections consistently.
The SDK admits the constraint archive before loading and publishes initial
state atomically. The [private pilot](private-cpu.md) verifies a restored
copy and retains a separate receipt. The disposable PostgreSQL rehearsal
now includes an upgrade and rollback. Image capture checks all 59 operation
IDs and the parser digest. No matrix cell is promoted by these changes alone.

Use [manual GPU checks](gpu-runner.md) on an isolated, authorized host.
The comparison requires physical devices, one- and two-device results and a
restart across device counts. Real CT, GPU SLIM crops, live authentication,
worker and operator review remain open. Review receipts for the current SHA
before promotion. Retain the previous binaries and stopped copies for rollback.

## Integration for release review · 2026-12-13

This branch combines PRs 14 and 15 with the changes below. It starts from
main `3060a36` and the stack at `681fdc7`. The source branches still match
the active source lock. The new Studio tree is recorded in
[`provenance/import.json`](../../provenance/import.json). Historical scopes
and receipts below retain their original identities.

* P01. The three CPU discrepancies on [main](https://github.com/LimeGS/sprezzatura/actions/runs/49021877350)
  reproduce by changing OpenBLAS dispatch with fixed inputs and wheels.
  [Recorded replay](golden-cpu.md) preserves every pinned hash. A host without
  the required flags can still fail. Review the installed job on this revision.
* P03 and P11. Studio handles same-origin HTTPS sessions and MCP routing.
  It validates exact OIDC group membership. Use the [runbook](../../studio/docs/RUNBOOK.md)
  for the trusted gateway, Playwright session and stopped data backup.
  The Docker rehearsal uses a disposable database. An isolated fixture
  does not qualify a live deployment or the full operation matrix.
* P05–P07. Publish a new session with a durable initial cursor and admit
  prepared grids by node and row budgets before materializing inputs.
  Retain the previous executable and SDK to resume old workspaces.
  This earlier check used the resident NPZ converter. See the current spill path above.
* P08–P09. The [resident CUDA replay](slim.md) checks pinned crop inputs
  and the [sheet comparison](../../tools/compare_sheet_exports.py) validates
  stopped exports. Run on authorized hardware and real data before claiming
  GPU or physical results.
* P10. [Certificate checks](../certificate.md) now include a coupled edge
  across proof owners for AMG and one- and two-level Schwarz.
* P12. The [CPU pilot](private-cpu.md) is private and limited to prepared
  inputs. Check the exact revision, build artifacts and all required checks.
  The release matrix and the separate hardware campaign remain open.

### Additional checks on PR 16

The first [Linux pilot](https://github.com/LimeGS/sprezzatura/actions/runs/49112643407/job/151075753292)
ran on merge ref `64c9737`. It unpacked the private archive, verified the
checksums and compared a restarted session to the continuous result.
The disposable Compose bind and PostgreSQL restore passed on that ref.
Do not reuse its archive as the release of a later commit.
The downloaded archive's SHA-256 matched the assembly log, and a restored
copy of sweep 2 converged at sweep 66 with the same CURRENT and report
as the original session. The relative residual was 7.11e-13.
The [Lean job](https://github.com/LimeGS/sprezzatura/actions/runs/49112643430)
passed 153 tests and both installed certificate checks on this ref.
The [recorded CPU comparison](https://github.com/LimeGS/sprezzatura/actions/runs/49112643407/job/151075752947)
failed. Preserve its receipt and compare dispatch before promoting a new build.

The follow-up requires separate production service credentials and tests
SQLite schema upgrade and restoration on a disposable copy. Studio now
checks all 59 installed operation routes up to Docker argument generation.
The two module entry points require matching operation IDs. The
[host matrix](studio.md) uses the 2.1.1 parser and keeps image qualification
open. Local testing covered the launch routes. The host demo requires the
locked `vc_reader` build in the installed job. The release check rejects a
stale runtime lock, and CUDA qualification rejects low precision or incomplete
coordinates before restoring the chart origin. The worker and preview
check the resident solver directly. Local LeakSanitizer could not start
in the isolated environment. The Linux pilot runs all three native tests
in a separate instrumented build.

The dedicated module routes accept project inputs and use image-owned
compilers. The browser treats patch identity as a checksum, and the API
rechecks bindings before dispatch. A CPU TIFXYZ build from the installed
wheel produced a verified manifest and library. The patch receipt tests
use synthetic data. Run a real continuation before qualifying its outputs.

Next, inspect [PR 16](https://github.com/LimeGS/sprezzatura/pull/16)'s
latest migration and Lean jobs. Keep the original
distributions, image digests and stopped data snapshots together. For a
rollback restore the last accepted set in isolation following [rollback](rollback.md).

## Evidence on main

[PR 9](https://github.com/LimeGS/sprezzatura/pull/9),
[PR 10](https://github.com/LimeGS/sprezzatura/pull/10) and
[PR 11](https://github.com/LimeGS/sprezzatura/pull/11) were merged in order.
The main merge `66244e87e444d4197c94a3e2efafe33e75753e96` and the reviewed
PR 11 merge ref share tree `55f3f2f582b1bc85f4db6e6741223196602fa804`.
All seven PR checks passed. The [main CPU workflow](https://github.com/LimeGS/sprezzatura/actions/runs/49000981346)
and [Lean rerun](https://github.com/LimeGS/sprezzatura/actions/runs/49000981420) also passed.
The [Linux receipts](evidence/20261212-cpu.json)
record the actual product hashes, wheel identities and installed demo.
See [migration](https://github.com/LimeGS/sprezzatura/actions/runs/48996171007)
and [Lean](https://github.com/LimeGS/sprezzatura/actions/runs/48996171011).

The installed job passed 242 CLI cases, five CT and five restart controls,
the Studio suite and 27 candidate API cases. Fourteen Colab checks ran on
CPU. The native GPU export is assigned to the CUDA campaign. Physical
acceptance remains false for the synthetic demonstration.

## Changes following PR 11

The Ubuntu job now compares all
three computations to the pinned hashes so a shared change cannot silently
replace the reference. The isolated installs report wheel and installed
sizes, metadata startup time, install time and peak RSS. Runtime dependencies
and real product startup need separate full installations.

Studio now uses the installed CPU demonstration in a host-side MCP and REST
test. It compares the claimed arguments, checkpoint, field and publication
digests. An unverified status-only receipt cannot establish success. The
test uses a disposable host process and leaves real image, worker, UI and
OIDC verification open.

The SDK revokes a stale advance on pause. The spill path streams canonical
CSR contrasts. The native consensus comparison covers two restrictions.
Zarr crops reuse one CT binding. The installed Lean checks include resumed
Schwarz fields and idempotent target replay. These changes do not establish
a speedup or full-volume equivalence.

The [PR 12 Lean run](https://github.com/LimeGS/sprezzatura/actions/runs/49001899987)
passed 153 tests. Both the installed wheel and sdist accepted the
recovered PCG and Schwarz fixtures and rejected their altered fields.
These proofs cover the encoded problems in that job.

## SDK surface handoff

The [prepared mesh example](../../notebooks/prepared_mesh.ipynb) generates
its own small NPY problem. The SDK checks the native generation and
recomputed global residual before extraction. The [handoff](../sdk.md#from-a-verified-field-to-ct-and-tifxyz)
preserves the existing scientific recipe and keeps the source directory
separate. Only a matching scan can supply the CT for native CUDA export.
The hosted installed job now collects the CPU graph and prepared output
hashes alongside the reference receipt. Check that job for the new SDK
revision before assigning coverage.

## Standalone runtime and browser checks

The follow-up to [PR 12](https://github.com/LimeGS/sprezzatura/pull/12)
adds a [scratch runtime](../native.md#run-without-python-in-the-image)
to the Linux profile. It compares a restarted three-block Schwarz run
with an uninterrupted installed SDK and a rational oracle. The Studio
web job builds the locked frontend and checks browser requests against
fixtures. Studio waits for mesh outputs before enabling submission and
keeps the default native whole-sheet route. The installed job checks the
generated client. A, A1 and the candidate record separate wall times and peak RSS with one shared
dependency inventory. Review the new job receipts before assigning
coverage. Input provenance, live services and physical data are still
required for release.

On [PR 13](https://github.com/LimeGS/sprezzatura/pull/13) the first
[Linux pilot](https://github.com/LimeGS/sprezzatura/actions/runs/49002518867/job/150722367952)
stopped at runtime assembly when the Ubuntu 26.04 loader printed an
address without a filename. The parser now handles an address-only line,
requires the core libraries and rejects unknown or unresolved dependencies.
The [corrected run](https://github.com/LimeGS/sprezzatura/actions/runs/49002900203)
passed the Linux pilot, Apple Silicon profile and five Chromium cases
on merge ref `b537c7a`. The [scoped receipts](evidence/20261212-standalone.json)
bind that tree to PR 13 head `c85c5f9`.

* **P06 standalone CPU** passed for the coupled fixture. The process
  paused at sweep 2 and converged at sweep 66. Its checkpoint bytes and
  report matched the uninterrupted SDK. The independently recomputed
  relative residual was 7.11e-13 with zero field tolerance violations.
  Both platforms produced identical SDK wheel bytes and extracted sdist
  contents. This scope leaves other operator and resource checks open.
* **P03 browser** passed five request-level Chromium cases covering
  idempotency in both modes, prepared inputs, native whole-sheet selection
  and experimental LSCM. These fixtures cannot validate the deployed
  worker, production authentication, CUDA execution or physical results.

## Release evidence and install time

The [release matrix](qualification.md#release-evidence) now requires a
matching verdict inside each hashed gate receipt. Duplicate keys,
contradictory results and ambiguous CSV rows block qualification. The
[install cache](isolated-products.md#hosted-cpu-dependency-cache) uses the
locked inputs and build toolchain independently of unrelated workflow
edits. Review the first cold build and a compatible cache hit separately.

## Source cut and phase decisions

The [active source lock](../../provenance/active.lock.json) records the three
main branches and the Core pin used by CLI 2.1.1. Studio and its original
compatibility pins are unchanged, so B1 equals B. The
[historical lock](../../provenance/sources.lock.json) remains byte-for-byte
unchanged. CLI history diverged after the first cut. Comparing the full Git
trees recorded three additions, thirteen modifications and zero deletions
across 1,120 original and 1,123 current paths. The two Core pins list the
same 14 module digests. Their distribution versions differ.

Run `python tools/sources.py` in a full checkout. It matches the four
upstream tree IDs using the historical snapshot and the new delta.
Seven original blobs are represented by hash only in the upstream audit.
They cover two author maps, three documentation files, the upstream
notebook and its test. This keeps the upstream launcher out of the
reference export. The candidate includes its own CUDA notebook and test.
The A1 CPU export contains 522 CLI and 201 Core files. The original
launcher and binary stay in the frozen snapshot only. The candidate CLI
and the two CPU reference exports exclude them. The import manifest
separately pins every adapted product tree.

| Scope | Decision and evidence |
|---|---|
| P00 | Inventory complete for this cut. Core has 203 files, CLI 529 and Studio 391 before local adaptations. |
| P01 | The [comparison](golden-cpu.md) matched all nine products across A, A1 and the PR 11 candidate. Full original profiles, measurements and real inputs remain open. |
| P02 | Closed for this source cut. The 2.1.1 delta, three distribution builds, [isolated installs](isolated-products.md) and installed CPU demo passed on PR 11. |
| P04 | Shared configuration, typed reconstruction and field SDK, surface and sheet adapters, split CLI processing | Validate remaining notebook and deployment entry points against the installed SDK |
| P05 | The child process keeps the managed journal lock if the SDK exits during a sweep. The original recovery case passed on PR 11. Legacy recovery and concurrency coverage remain open. |
| P10 | PR 11 verified the installed Lean artifacts and selected bridges. This evidence is scoped to those cases. Other operators and complete recovery still require correspondence checks. |

Colab supports public, custom and inferred AFV inputs. Its standalone
installation targets the pinned public 2.1.1 release. The notebook selects
resident CUDA SLIM for sample and full exports. The CPU workflow handles
input selection and spiral recovery. Real export and resume run in
`cuda-cli` with a device. No GPU result is recorded for this cut.

Review the pilot and installed-science jobs for the current revision first. For rollback
use a fresh checkout of `66244e87e444d4197c94a3e2efafe33e75753e96` and
rebuild its matching products. Use stopped data copies and the
[recovery procedure](rollback.md).

| Product | Active identity |
|---|---|
| Core 2.1.1 | Git tree `877cb04c9886201f130d9de055c42b8e8991fe24` |
| CLI 2.1.1 | Git tree `bf82600c8087736dad43a1ef8af0fc7aa3d1be1b` |
| Studio 2.0.0 | Git tree `0dd4cf2d09f7c933dc99b135c9b9a914676a32ed` |
| Historical Linux x86-64 binary | SHA-256 `e7d582b4cc285407ec2071a4c87baf26d91288de6289db15b5ad86e565c3b07f` |
| SDK 0.0.1.dev0 | Standard library client and matching executable. The scientific adapter needs matching Core and CLI wheels. |

The [source lock](../../provenance/sources.lock.json) preserves the upstream
commits. [Import records](../../provenance/import.json) pin the locally adapted trees.
See [state.json](state.json) for checksums and `evidence/recovery/README.md` plus `evidence/wave/README.md` in
the private delivery for the commands and exact scope of individual runs.

## SDK and native operators · 2026-12-12

[PR 10](https://github.com/LimeGS/sprezzatura/pull/10) at `c800023` builds
on PR 9 at `93d1787`. All seven jobs passed on the PR 10 merge ref
`574dafb793293a0e5ec41d2641c01594f74d732a`.

* [Migration checks](https://github.com/LimeGS/sprezzatura/actions/runs/48991691891)
  passed the Linux pilot, macOS ARM64, CLI preflight and both Core CPU
  jobs with 1,671 tests each on Python 3.11 and 3.12.
* [Installed science](https://github.com/LimeGS/sprezzatura/actions/runs/48991691891/job/150687510891)
  passed all 242 replay cases, five CT and five restart checks, the Studio
  suite and 27 candidate API cases. An expected CPU refusal of a CUDA-only
  export demonstrates the guard only.
* [Lean](https://github.com/LimeGS/sprezzatura/actions/runs/48991691905)
  passed 153 cases, the 280-declaration audit and the wheel and sdist checks.

These results apply to PR 10 before the 2.1.1 source update.

* P04 adds [profile diagnostics](../diagnostics.md) and the installed
  [CT sampling module](../native-ct.md).
* P06 exposes [grid operations](../grid.md) and [group consensus](../consensus.md)
  through C and Python. Existing solver selection and checkpoint formats
  are unchanged. Sparse consensus is a standalone operator.
* P07 reuses CSR membership during prepared export. Input NPZ and the
  full CSR restriction still require memory. See [limits](../prepared-spill.md).
* P09 includes the CT library in the native CPU and CUDA image definitions.
  Image builds and runtime validation remain outstanding.
* CI reuses locked CPU builds and cancels superseded PR runs. No speedup
  measurement is available for this change.

Before promotion, compare operators with Core, verify restart and CT parity,
and collect the remaining phase evidence from the exact candidate build.

## Integration update · 2026-12-12

[PR 9](https://github.com/LimeGS/sprezzatura/pull/9) builds on main at
79cfe6d. The prior campaign and counts below remain scoped to their recorded
revisions. Consult the PR checks for results on each new commit.

* P01 and P11. Replay all 235 recorded failures on installed CPU wheels.
  Seven additional cases check defaults and CPU admission. CUDA SLIM remains the
  native Linux default. The CPU rendering tests select CPU charts explicitly.
  Saved-run export has no CPU chart switch. On the locked CPU runtime
  this case must refuse both the first attempt and resume without
  publishing a sheet. The CUDA suite requires the complete render and
  resume. The release plan now contains 35 jobs.
* P03. Studio can submit and resume the prepared CPU engine with a locked
  candidate image. The UI collects revision IDs for each declared array.
  Validate the checkpoint, receipt metrics and publication hashes before
  displaying verified completion. Host tests use a simulated image identity.
* P04–P07. Added the [CPU binding](decisions/0009-solver-binding.md), doctor,
  notebook, FP64 grid operators, managed startup recovery and contention
  checks. Spill mode maps the mask and field and streams results. The
  constraint archive still resides in memory. Local checks passed for 35
  SDK cases, five binding cases and 13 installed prepared cases.
* P09 and P10. Added native CT crop planning with the existing Zarr reader.
  The installed Lean bridge includes a resumed coupled case. Each artifact
  accepted five small fields and refused five altered fields.
* No production promotion. The checks below still require their own inputs
  and receipts. Staged CPU and CUDA contexts do not establish image parity.

## Earlier recovery and sampling update

At the time of this update the product trees and solver binary matched the CPU checkpoint
`a760d01`. This branch updates the SDK, adds an optional CT shared library,
extends certificate checks and includes [private SSH commands](../remote-cpu.md).
The local pilot passed 93 tests, including simulated transport. No external
SSH, macOS, production CT, Docker, OIDC or GPU runs occurred in this update.

* P05 and P07. NPY gradients and pins stream through bounded crops. The
  constraint archive, output mask and snapshot can still reside in memory.
  The SDK holds a read lock through publication and journals managed Schwarz
  decisions under an exclusive lock. Callbacks must tolerate repetition before
  a decision is durable. Avoid raw native mutations on managed runs.
  Restart checks passed on 171 Core, 102 CLI and 10 prepared cases. The
  isolated SDK passed 25 cases. The prepared 3×4×6 field had maximum error
  4.2455e-13 turns and relative residual 3.5385e-13 before Python extraction.
* P07. On a fixed synthetic objective, tiles and CLI merge reduced Schwarz
  sweeps from 13 to 8. Over ten measured pairs the total median increased
  from 277.67 to 1,988.99 ms. Median paired time ratio was 7.22
  (95% interval 6.93 to 7.53). Worst error was 3.644e-9 turns at ZYX
  (0, 1, 0). Numerical checks passed. No promotion. E2 memory was unmeasured.
* P09. C++ sampling matched the installed CLI exactly for values and masks
  on 4,042 synthetic NPY samples and 450 Zarr samples repeated locally,
  over loopback HTTP and offline. The CLI still supplies Zarr decoding.
* P10. Each installed Core artifact verified four small fields including
  AMG and rejected all four altered fields. Further checks refused an
  incorrect objective and partial support.
* P11. The 33-job plan is unexecuted as a full campaign. The matrix command
  exited 2 with 244 open checks. CI now defines Linux science and Apple
  Silicon jobs. Local validation covered workflow syntax only.

For rollback use a fresh checkout at `a760d01`, the matching previous SDK
from `evidence/recovery/previous-sdk` and a stopped copy of the previous
session. Do not assume downgrade support for a managed journal.

## Historical qualification by phase · 20261211-main-01

The sections below preserve earlier observations, including superseded
failures. See the phase decisions above for the current disposition.
Reproduce the prior local receipts at `645f20a26bb970777a59d0979bbaf54a1c6a6e9d`
on `migration/p05-recovery`.

| Phase | Verified locally | Open work |
|---|---|---|
| P00 | Frozen inventory, provenance, catalog and dependency audit | Complete for this import |
| P01 | CLI review, 1,490 options, demo and cross-version resume. Six CPU products matched by hash | Three CPU products refused admission on both revisions. Restore a visible memory cgroup, rerun all reference gates and complete the A/B profiles |
| P02 | Reconciled historical imports and built Core, CLI and Studio from this checkout | Complete the installed comparison and image checks |
| P03 | Host parser mapped 59 operations across 39 roots. Split Studio control, worker and preview profiles. Added native binary and SDK identity checks | Capture the real candidate image and demonstrate UI, API and MCP execution for each operation. Exercise the opt-in native prepared launcher on the real image |
| P04 | Registry, public imports, lazy loading, observation SDK, explicit native prepared CLI and SDK, installed module comparison | Finish extracting the remaining CLI logic and notebook paths. Validate all profiles |
| P05 | Native snapshots, budgets, process signals, event delivery, replay checks and same-format upgrade probes, managed restart journal | Complete event reconciliation, cache and concurrency matrix and legacy cross-format recovery |
| P06 | C++20 FP64 and FP32 Jacobi, FP64 AMG, spectral grids, nonlinear relations and absolute bounds | Complete the platform and real-input precision matrix |
| P07 | Paged schedules, streamed NPZ conversion, bounded cache, Schwarz restart and paired tile initialization | Measure full-volume memory, disk traffic, concurrency and numerical parity |
| P08 | FP32 and FP64 CUDA Jacobi, resident SLIM and isolated direct cuDSS comparison | Run the hardware, multi-device, determinism and memory campaigns |
| P09 | Native CT sampling and optional bounded Qual tracing and fitting. SDK surface and sheet workflows | Validate LSCM and full-volume products, profile remaining Python geometry and verify GPU flattening |
| P10 | Historical Core audit of 280 declarations and 153 selected checks. Both installed artifacts accepted four small native fields each and rejected their modified counterparts | Correspondence for other operators and the full recovery path |
| P11 | Installed Studio suite passed 870 tests before the last inventory change. All 41 affected tests and 27 candidate API cases passed on the updated wheel | Real Docker workers, remote scan browser cases, live OIDC, production CT and upgrade drills |
| P12 | Private Git bundle, distributions, evidence index and rollback procedure | Release evidence matrix, production measurements, physical review and independent acceptance |

## CPU comparison and recovery

The CLI accounting covers 4,039 cases across installed runs with targeted
rechecks. There were 3,725 passes, **235 failures** and 79 skips. The earlier
CLI tree differs in usage text and documentation. All affected README and
verifier cases passed after preserving prepared subcommand discovery. The
frozen Core distribution test passed with its own required upstream commit.
The integrated Core, CLI and SDK payloads passed separate installed checks.

The same 235 tests failed on the frozen CLI with its pinned Core. The
test frame and initial error token matched in all 235. The first error
line matched verbatim in 233 cases. The two remaining lines differed in
the temporary directories for missing MAP.json and RESULT.json. This
comparison cannot establish parity in code after the failing assertions.

The separate clean-checkout `make test-resume` campaign passed all five jobs,
including 171 Core and 102 CLI tests. It covers the selected restart contracts.
The cross-host surfaces failure is outside that selection.

The CPU golden verifier failed. Both revisions rejected
`matrix.lscm.patches`, `matrix.lscm.sheet` and `native_sheet.mean_value_map`
because the memory controller was unavailable. Repeating the cross-version
probe separately passed. The native end-to-end probe reported a warning
for missing CuPy and executed LSCM. This gives no CUDA evidence.
The Linux product selects the project's resident implementation. The
historical Flatboi reference remains isolated.

The [native adapter](decisions/0008-prepared-cpu.md) passed all eight installed
cases. The 72-node anchored example had maximum absolute error 4.2455e-13
turns, relative residual 3.5385e-13 and 12 extracted faces. Paused and
uninterrupted output matched. AMG agreed with Core across 12 anchored graph
examples to 2.4367e-11 turns at worst on the 16 × 16 × 32 grid. The prepared
tile merge exactly matched reference A on 10,367 supported nodes. The largest
difference against the independent fit was 7.1893e-8 turns at ZYX (5, 0, 72).
These comparisons cover different fixtures and objectives.

| CPU comparison | Before | After | Scope |
|---|---:|---:|---|
| Ramp | 13.440 ms | 4.137 ms | Median of ten measured pairs, one level versus two |
| Coupled | 6.377 ms | 4.760 ms | Same protocol, 12 prepared nodes |
| Peak child RSS | 39,404 KiB | 10,848 KiB | One observation per build, same CPU, 96 MiB virtual address limit and identical final generation |

The memory comparison uses an intermediate row-streaming build and the new
paged implementation. At a tighter 20 MiB address cap the intermediate build
failed and the new one resumed 524,288 nodes in 512 blocks with zero residual
and 10,832 KiB peak child RSS. Files were on tmpfs. Host file storage and
Python conversion are outside that child measurement. Production CT time,
physical disk performance, GPU time and memory remain unmeasured. No default
was promoted from these experiments.

Run `bash CHECK.sh` in the unpacked delivery to verify the offline pilot.
For P01, use a Linux runner with a readable memory controller, enough disk
reserve and the [isolated environments](qualification.md). Run the original
and candidate verifier and `make verify`. The plan from `make qualify PLAN=1`
contains 29 unexecuted jobs. The separate release matrix check returned 2.
Keep the known-good workspace, binary, SDK and scientific distributions
together. Restore a copy and verify its generation before resuming. Use a
fresh workspace to return to Python. See [rollback](rollback.md).

## Prior multiscale pilot at 7fb48a7

All sections below record earlier observations. The identities, timing,
coverage and open items above supersede the older entries where they differ.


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
