# Native volume workflows and surface products

The key words MUST, MUST NOT, SHOULD, SHOULD NOT and MAY are to be interpreted as described in BCP 14, RFC 2119 and RFC 8174, when they appear in uppercase.

The linked profiles define numerical conventions, limits and invocation examples. The tests use synthetic inputs on the native CPU build unless a row specifies CUDA. Fixture tolerances apply to those comparisons only. Numerical agreement does not establish bitwise identity, physical accuracy or performance on a scan.

Use a trusted private local POSIX filesystem for workspaces. Keep paths, inputs and the executable immutable for replay. A completed stage binds its own products. Later stages verify the chain before reuse. The C++ entry points throw exceptions for invalid requests. The C sampling interface returns status codes.

**OBSERVED** The [chart validator](../guides/surfaces/native-mesh.md) adds `1e-10` to the nominal distortion limit. The [stitcher](../guides/surfaces/native-stitch.md) floors the directional median at `1e-9` µm before scaling it.

**UNRESOLVED** Both guards can admit values above the nominal limits. The requirements below preserve the chart and seam checks. Extending the nominal limits to include either guard requires a separate decision.

## C-VOL-001 Numeric arrays and crops

**Scope** The native reader supplies dense arrays to preparation, solvers and renderers. `save_array` publishes new NPY files.

**Inputs** Use [numeric NPY, flat NPZ members or Zarr v2](../ref/native-arrays.md). Crop bounds use stored axis order, including channels. The default output dtype is `<f8`.

**Preconditions** Give each `ArrayReader` an immutable source. Keep the reader alive while using shape and chunk references.

**Postconditions** The caller owns binary64 values and the result shape. Whole arrays and crops allow up to eight axes and the resident value limit.

**Invariants** Boolean values are zero or one. Integer conversion is exact. Callers decide which floating-point values their numerical role permits.

**Failures** Malformed data, absent requested chunks, invalid crops and inexact integer conversions raise exceptions. A missing chunk never supplies a fill value.

**Effects** Concurrent `crop()` and `bytes()` calls share a thread-safe, byte-budgeted LRU cache of decoded Zarr chunks between calls. The default budget sizes to one decoded Z-layer clamped between 64 MiB and min(512 MiB, usable memory / 8). A positive decimal `WF_ZARR_CACHE_MIB` value overrides the budget, while invalid or non-positive values fall back to the adaptive budget. When `RLIMIT_AS` is at most 512 MiB or unreadable, the budget is capped at 8 MiB. The cache retains at least one decoded chunk even when a single chunk exceeds the budget. The writer synchronizes the file before linking it into the destination directory.

**Implementation** `engine/src/workflow/arrays.cpp`, `engine/src/workflow/arrays_zarr.cpp`, `engine/include/wf/arrays.hpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| VOL-001 | `docs/ref/native-arrays.md` | The array reader MUST return half-open crops in C order. | Crop `[0,1,1]` to `[2,2,3]` from the 2 × 2 × 3 NPY ramp. Require shape `[2,1,2]` and exact values `[4,5,10,11]`. | TEST | `engine/tests/arrays.cpp` |
| VOL-002 | `docs/ref/native-arrays.md` | IF a requested Zarr chunk is missing, THEN the reader MUST reject the read. | Remove the edge chunk. Require whole-array failure and exact value zero for the unaffected origin crop. | TEST | `engine/tests/arrays.cpp` |
| VOL-003 | `docs/ref/native-arrays.md` | IF a selected NPZ member fails integrity validation, THEN the reader MUST reject that member. | Corrupt the fixture member `nodes`. Require `load_npz` to throw for the damaged payload. | TEST | `engine/tests/arrays.cpp` |
| VOL-004 | `docs/ref/native-arrays.md` | The NPY writer MUST NOT overwrite an existing destination. | Repeat `save_array` at each occupied round-trip path. Require an exception. | TEST | `engine/tests/arrays.cpp` |
| VOL-005 | `docs/ref/native-arrays.md` | IF an integer conversion would round a value, THEN the writer MUST reject the conversion. | Save `1.2` as unsigned byte. Require rejection and no new file. | TEST | `engine/tests/arrays.cpp` |
| VOL-067 | `docs/ref/native-arrays.md` | The array reader MUST limit each array to the resident value limit of the machine. | Evaluate the memory rule at 0, 16 GiB, 128 GiB minus one byte and 1024 GiB. Require 67,108,864, 536,870,912, 4,294,967,295 and 4,294,967,296 values. Require rejection of a shape one value above the process limit. | TEST | `engine/tests/arrays.cpp` |
| VOL-068 | `docs/ref/native-arrays.md` | IF `WF_MAX_ARRAY_VALUES` is not a decimal count from 67,108,864 to 4,294,967,296, THEN the reader MUST reject the limit. | Supply eight invalid texts, including both neighbours of the bounds, a leading zero and surrounding spaces. Require rejection of each. Require acceptance of both bounds. | TEST | `engine/tests/arrays.cpp` |
| VOL-073 | `docs/ref/native-arrays.md` | The reader MUST undo supported Zarr v2 filters in reverse encoding order. | Compare C++ and installed SDK reads of 288 padded arrays with the source and vc_reader. Include Delta, Shuffle and their composition across six codecs and both storage orders. Confirm metadata, chunk and decoder hashes. | TEST | `python/sprezzatura/tests/native_zarr.py` |

## C-VOL-002 Pinned Zarr acquisition

**Scope** The fetcher stages encoded Zarr v2 chunks for local cropped reads under C-VOL-001.

**Inputs** The [manifest](../guides/field/native-fetch.md) gives a permitted public source, half-open ZYX bounds, SHA-256 digests and an encoded byte budget. The default budget is 8 GiB.

**Preconditions** Authenticate the manifest independently. Use a private parent. Online access requires a libcurl build and an explicit request.

**Postconditions** Atomic rename publishes the staged crop with its normalized `FETCH.json`. Repeating the request verifies the existing inventory and hashes.

**Invariants** Staging retains the original array coordinates. Byte accounting includes metadata and cached objects.

**Failures** A digest mismatch stops acquisition. A damaged destination requires investigation. For a new acquisition, use a fresh destination under a new parent.

**Effects** Interrupted downloads can leave verified objects in the adjacent cache. The online transport uses the documented HTTPS host. Injected tests exercise no live service.

**Implementation** `engine/src/workflow/fetch.cpp`, `engine/include/wf/fetch.hpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| VOL-006 | `engine/include/wf/fetch.hpp` | WHILE offline mode is active, the fetcher MUST NOT download objects. | Inspect `fetch_zarr` with its default flag. Require an empty transport in the offline branch. | INSPECTION | `engine/src/workflow/fetch.cpp` |
| VOL-007 | `docs/guides/field/native-fetch.md` | IF the inventory contains an unnecessary chunk, THEN the fetcher MUST reject the manifest. | Stage the oversized inventory fixture. Require rejection after metadata and before any chunk request. | TEST | `engine/tests/fetch.cpp` |
| VOL-008 | `docs/guides/field/native-fetch.md` | WHEN a transfer resumes, the fetcher MUST reuse verified cached objects. | Interrupt the second fixture chunk. Repeat the request. Require `0.0.1` as the only new transfer. | TEST | `engine/tests/fetch.cpp` |
| VOL-009 | `docs/guides/field/native-fetch.md` | WHEN the destination already exists, the fetcher MUST verify its integrity without downloading objects. | Reopen the staged crop with a recording transport. Require zero requests for intact and corrupted outputs. Only the intact output passes. | TEST | `engine/tests/fetch.cpp` |

## C-VOL-003 Dense and cropped CT sampling

**Scope** The synchronous CPU C interface samples CT layers for C-VOL-014 and external adapters. The [shared library](../guides/surfaces/native-ct.md) requires `WF_CT=ON`.

**Inputs** Use native-endian C-order ZYX voxels, optional byte support, XYZ points, unit normals and signed offsets. Dense inputs support uint8, uint16, FP32 and FP64. Crop callbacks supply FP64.

**Preconditions** Use aligned, disjoint caller-owned buffers. Preserve them throughout the call. Express origin, spacing, points and offsets in one world unit.

**Postconditions** Success returns zero and layer-major FP32 values with byte validity. The kernel interpolates in FP64 at `(point + offset * normal - origin) / spacing`.

**Invariants** Only positive-weight corners contribute. Unsupported or nonfinite samples, holes and samples outside the volume or FP32 range yield NaN and false validity.

**Failures** Discard both outputs on failure. Status 1 denotes invalid input. Crop status 2 denotes reader failure and 3 denotes scratch allocation failure.

**Effects** The callback borrows half-open ZYX boxes of 1 to 33 samples per axis. It runs on the calling thread. Neither entry point retains pointers.

**Implementation** `engine/src/sampling/ct.cpp`, `engine/include/wf/ct.h`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| VOL-010 | `docs/guides/surfaces/native-ct.md` | The CT sampler MUST ignore interpolation corners with zero weight. | Sample the anisotropic uint16 ramp with its final corner masked. Require a valid bottom layer and invalid middle and top layers. | TEST | `engine/tests/ct.cpp` |
| VOL-011 | `docs/guides/surfaces/native-ct.md` | WHEN a sample lies outside the volume, the sampler MUST mark the result invalid. | Use the dense ramp at offset 3. Require NaN and a zero validity byte. | TEST | `engine/tests/ct.cpp` |
| VOL-012 | `engine/include/wf/ct.h` | IF the crop callback fails, THEN the sampler MUST return status 2. | Fail the first crop read. Require one callback and status 2. | TEST | `engine/tests/ct.cpp` |
| VOL-013 | `docs/guides/surfaces/native-ct.md` | WHEN an exact voxel lies at a chunk endpoint, the crop planner MUST avoid an unnecessary forward chunk. | On the large ramp set X to 62 with spacing 2. Require no read past index 31 and values `[36,86,136,161]`. | TEST | `engine/tests/ct.cpp` |

## C-VOL-004 Disk preparation

**Scope** `scroll_prepare` produces pinned observation inputs for C-VOL-005. It runs no inference.

**Inputs** Choose exactly one [source](../guides/field/native-prepare-grid.md) from CT, aligned presence, aligned winding and a registered winding manifest. Grid shape uses ZYX. Physical coordinates use XYZ micrometres.

**Preconditions** Provide the frame, sheet calibration and aligned arrays. Choose at most one of explicit stencils, Qual fibres and SPZPAIR1 rows.

**Postconditions** `complete/solve.json` names the prepared target, weights, observed mask and optional solver terms. `COMPLETE` covers preparation only.

**Invariants** Each block owns up to 64³ nodes. CT and presence read 40 halo nodes per axis. Winding reads five. Orientation reduction precedes final target construction.

**Failures** Uncovered manifest nodes prevent publication. Changed identities or damaged receipts prevent resumption. Reuse the original inputs or choose a new directory.

**Effects** An exclusive writer saves records, alignment caches and receipts. `STOP` pauses at a checkpoint. Repetition verifies committed work before continuing.

**Implementation** `engine/src/workflow/prepare_grid.cpp`, `engine/include/wf/prepare_grid.hpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| VOL-014 | `docs/guides/field/native-prepare-grid.md` | The preparer MUST preserve observation values across block boundaries. | Prepare the CT, presence and winding fixtures across the 64-node boundary. Require exact shapes and values against the resident CPU outputs. | TEST | `engine/tests/prepare_grid.cpp` |
| VOL-015 | `docs/guides/field/native-prepare-grid.md` | The preparer MUST bind each external solver term to its identity (canonical path, SHA-256 digest). | Prepare the external terms fixture. Compare paths and hashes in `PREPARE.json` and `complete/solve.json` with the original inputs. | TEST | `engine/tests/prepare_grid.cpp` |
| VOL-069 | `docs/guides/field/native-prepare-grid.md` | The preparer MUST preserve the resident observation arrays for reduced winding tiles. | Compare every value on the overlap and the globally signed one-column crop. Resume after the first tile. | TEST | `engine/tests/winding_import.cpp` |
| VOL-016 | `docs/guides/field/native-prepare-grid.md` | IF a pinned source changes, THEN the preparer MUST reject resumption. | Modify a fixture source before replay. Require an exception. Restore the original source before continuing. | TEST | `engine/tests/prepare_grid.cpp` |

## C-VOL-005 Global disk sweeps

**Scope** `scroll_solve` minimizes one quadratic objective by multiplicative Schwarz sweeps. C-VOL-016 consumes its saved solution.

**Inputs** The [CPU FP64 profile](../guides/field/native-sweeps.md) accepts finite calibrated XYZ targets on a ZYX grid, positive weights and a binary observed mask. Optional terms include hard values, seeds, priors, pairs and grouped constraints.

**Preconditions** Supply two or more nodes per axis, Jacobi preconditioning and a one-node halo. Budget 8 bytes per node plus 128 bytes per generation, apart from receipts.

**Postconditions** The solver checks the saved field against the global equations. `COMPLETE` requires exact hard values and `residual <= rtol * rhs_norm`. Zero RHS requires zero residual.

**Invariants** ZYX sweeps write only their core nodes. Each local solve freezes exterior values at the latest update. Every free node counts once, including unobserved nodes. Translation-invariant problems use the global first node as gauge.

**Failures** Local solver failure aborts publication of that sweep. `STOP` preserves the last complete generation. A damaged chain prevents continuation.

**Effects** The writer locks the workspace and atomically publishes synchronized generations. `--sweeps` overrides `maxiter` with an absolute target. Replay rehashes fields and recomputes the latest residual.

**Implementation** `engine/src/workflow/sweeps.cpp`, `engine/src/workflow/sweep_constraints.hpp`, `engine/include/wf/sweeps.hpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| VOL-017 | `docs/guides/field/native-sweeps.md` | The global solver MUST preserve hard anchor values exactly. | Run the constrained fixtures at successive budgets. Require zero maximum anchor error in both the saved report and the resident check. | TEST | `engine/tests/sweeps.cpp` |
| VOL-070 | `docs/guides/field/native-fibre-pairs.md` | The disk solver MUST preserve the SPZPAIR1 objective across page boundaries. | Resume a two-window solve with 4,097 rows. Require resident convergence at 1e-10 and rejection of the same field after removing the last subvoxel row. | TEST | `engine/tests/fibre_pairs.cpp` |
| VOL-018 | `docs/guides/field/native-sweeps.md` | The solver MUST evaluate convergence on the saved global field. | Compare constrained sweep reports with independent resident checks. Require identical decisions and absolute residual and RHS norm differences below `1e-11`. | TEST | `engine/tests/sweeps.cpp` |
| VOL-019 | `docs/guides/field/native-sweeps.md` | IF the RHS is zero, THEN the solver MUST reject convergence at any nonzero residual. | Start the homogeneous fixture with a nonzero seed. Require `global_converged=false` initially and zero residual on the next sweep. | TEST | `engine/tests/sweeps.cpp` |
| VOL-020 | `docs/guides/field/native-sweeps.md` | WHEN a stop interrupts a sweep, the solver MUST retain the previous committed generation. | Interrupt the third sweep. Require the unchanged second report and no `sweep-3` directory. | TEST | `engine/tests/sweeps.cpp` |
| VOL-071 | `docs/guides/field/native-sweeps.md` | WHEN checking global sweeps, the verifier MUST recompute the latest committed residual. | Replace the final field with its unconverged predecessor. Update both final field hashes. Require rejection. | TEST | `engine/tests/sweeps.cpp` |
| VOL-072 | `docs/guides/field/native-sweeps.md` | The sweep verifier MUST NOT modify the workspace. | Check a paused sweep and a missing completion seal. Require unchanged staging files and no new generation or seal. | TEST | `engine/tests/sweeps.cpp` |
| VOL-079 | `docs/guides/field/native-recovery.md` | WHEN the solver dies during a paged constraint write, the operating system MUST reclaim the temporary payload. | Kill the solver during the write. Check for leaked data. Resume and compare the workspace with an uninterrupted solve. | TEST | `tests/scripts/native-recovery-faults.sh` |

## C-VOL-006 Scroll planning and tiled execution

**Scope** The [scroll commands](../guides/field/native-scroll.md) plan one isotropic CT level and solve tiles for optional merging under C-VOL-007.

**Inputs** Use half-open ZYX voxel bounds and an XYZ origin in micrometres. The field-to-CT spacing ratio is a positive integer within relative tolerance `1e-9`.

**Preconditions** Set the positive core limit in multiples of 64 and the nonnegative halo in multiples of 16. Multiple merged tiles require overlap. Refinement requires a merge and explicit observations.

**Postconditions** The plan reports inclusive core and halo indices with exclusive upper CT bounds. The terminal receipt identifies tile and requested downstream results.

**Invariants** Tiles use local gauges. Only verified refinement can set `global_converged` to `true` in the terminal receipt. `physical_review` remains `unassessed`.

**Failures** Invalid geometry prevents planning. Changed inputs or damaged stages prevent replay. The seal verifier rejects incomplete runs without advancing them.

**Effects** Planning reads geometry only. Tile execution locks the batch, writes child workspaces in ZYX order and resumes at checkpoints. Seal verification takes a shared lock.

**Implementation** `engine/src/workflow/scroll.cpp`, `engine/include/wf/scroll.hpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| VOL-021 | `docs/guides/field/native-scroll.md` | The planner MUST report CT regions with exclusive upper bounds. | Plan the example at ratio four. Require shape `[9,9,256]`, X cores 0–127 and 128–255, and CT X bounds `[3,640)` and `[387,1024)`. | TEST | `engine/tests/scroll.cpp` |
| VOL-022 | `docs/guides/field/native-scroll.md` | WHEN an unrefined batch completes, the terminal receipt MUST report null global convergence. | Finish the two-tile merge without refinement. Require `COMPLETE` and `global_converged=null`. | TEST | `engine/tests/scroll.cpp` |
| VOL-023 | `engine/include/wf/scroll.hpp` | IF a batch is incomplete, THEN the seal verifier MUST reject it without resuming execution. | Pause before the second tile. Require `verify_scroll_seal` to throw without creating that workspace. | TEST | `engine/tests/scroll.cpp` |
| VOL-024 | `docs/guides/field/native-scroll.md` | WHEN refinement passes independent verification, the terminal receipt MUST report global convergence. | Resume the anchored refinement fixture with a cross-tile pair. Require the verified terminal receipt to report `global_converged=true`. | TEST | `engine/tests/scroll.cpp` |

## C-VOL-007 Tile merge

**Scope** `merge_tiles` combines overlapping field estimates for C-VOL-006 and downstream surface work.

**Inputs** Tile origins use ZYX node indices. Values use turns. Physical geometry uses XYZ micrometres. The [join profile](../ref/native-tile-merge.md) defines `overlap`, `coarse` and `none`.

**Preconditions** Use aligned tiles with binary or absent masks. A different prior grid needs explicit geometry. Keep optional phase weights alive during the call.

**Postconditions** The returned field includes a support mask, separate observed and stored counts, applied signs, affine coefficients and seam statistics.

**Invariants** Finite masked values contribute to blending and seam statistics. The fit excludes them. Masked NaN denotes absence. Each fitted pair needs 16 or more observed samples on the global four-node lattice.

**Failures** Invalid tiles, unsupported joins and failure of the projected fit to reach its `1e-12` relative residual raise exceptions.

**Effects** The CPU merge holds the result in memory. Its sign heuristic can select a different optimum from a dense eigensolver. A merge gives no global convergence certificate.

**Implementation** `engine/src/workflow/tile_merge.cpp`, `engine/include/wf/tile_merge.hpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| VOL-025 | `docs/ref/native-tile-merge.md` | The merger MUST return the union of observed node masks. | Merge the opposed two-tile fixture. Require 10,367 observed nodes, 10,368 stored nodes and the expected hole and overlap flags. | TEST | `engine/tests/tile_merge.cpp` |
| VOL-026 | `docs/ref/native-tile-merge.md` | WHERE overlap fitting is enabled, the merger MUST fit four affine coefficients per tile. | Fit the prior-anchored drift fixture. Require absolute coefficient errors at most `1e-7` and field errors at most `3e-7` turns against the dense reference. | TEST | `engine/tests/tile_merge.cpp` |
| VOL-027 | `docs/ref/native-tile-merge.md` | WHEN a node lacks any stored value, the merger MUST mark the node unobserved. | Merge disconnected fixture tiles. Require false mask entries at indices 7 and 9 and a true mask at index 14. | TEST | `engine/tests/tile_merge.cpp` |

## C-VOL-008 Streamed verification and scroll audit

**Scope** `verify_streamed` checks a committed quadratic solve. `verify_scroll` audits a sealed merge or refinement independently of the original completion status.

**Inputs** Supply a positive chunk edge, the field, binary masks and the [supported quadratic terms](../guides/field/native-stream-verify.md). A scroll audit accepts chunk edges 1 through 65,536 and requires explicit global observations.

**Preconditions** For direct `verify_streamed` calls, hold the workflow lock and check receipt, session and input identities. A scroll audit obtains a shared lock.

**Postconditions** Reports give FP64 norms, counts, anchor error and convergence. Scroll audits additionally identify the field, gauge shift and receipts.

**Invariants** A one-node halo supplies incident edges. Only core nodes contribute to counts and norms. Unrefined audit subtracts the value at node zero in memory. Refined audit retains saved anchors.

**Failures** Both paths reject damaged or unsupported inputs. `verify_streamed` throws above tolerance. An intact scroll above tolerance returns a negative audit result.

**Effects** The audit reads the original workspace without resealing it. Only the full-domain residual calculation uses bounded windows. Child checks can load resident state.

**Implementation** `engine/src/workflow/stream_verify.cpp`, `engine/include/wf/stream_verify.hpp`, `apps/native/workflow.cpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| VOL-028 | `docs/guides/field/native-stream-verify.md` | The streamed verifier MUST count each free core node once. | Use four chunk sizes on the partial-support fixture. Require the expected free count, 160 observed nodes and absolute residual difference below `1e-11` from the resident check. | TEST | `engine/tests/stream_verify.cpp` |
| VOL-029 | `docs/guides/field/native-stream-verify.md` | IF the saved support differs from the prepared mask, THEN the verifier MUST reject the field. | Change one mask in the saved solve. Require a support mismatch exception. | TEST | `engine/tests/stream_verify.cpp` |
| VOL-030 | `docs/guides/field/native-stream-verify.md` | WHEN an intact scroll exceeds tolerance, the scroll auditor MUST report `global_converged=false`. | Audit the varying-gradient two-tile merge. Require the same negative decision as the independent global calculation and an unchanged terminal receipt digest. | TEST | `engine/tests/stream_verify.cpp` |
| VOL-031 | `docs/guides/field/native-stream-verify.md` | WHEN the scroll audit reports failed convergence, the CLI MUST return exit code 4. | Inspect the `scroll verify` report branch. Require exit code 4 for false and 0 for true. | INSPECTION | `apps/native/workflow.cpp` |

## C-VOL-009 Extraction, charts and rasterization

**Scope** The native CPU extractor supplies indexed triangles. Chart construction and rasterization map an open mesh to a physical grid for C-VOL-014.

**Inputs** Use a scalar ZYX field, matching binary mask or full support, a level in field units and XYZ sample geometry. [Slab extraction](../guides/surfaces/native-slabs.md) reads NPY or Zarr. [Mesh exchange](../guides/surfaces/native-mesh.md) accepts triangular OBJ.

**Preconditions** Use positive spacings. Keep slab inputs immutable. Cut closed components before conformal mapping. Assign one UV per vertex for rasterization.

**Postconditions** Six conforming tetrahedra per supported cell generate faces toward increasing potential. Equal samples lie on the low side. Endpoint intersections share one vertex.

**Invariants** Adjacent slabs share boundary keys by lattice endpoint identity. Raster holes retain NaN coordinates and normals. The nominal 95th percentile distortion limit is 2 percent.

**Failures** Empty or nonmanifold meshes, invalid contacts and failed strict metric checks raise exceptions. A failed conformal solve preserves the original UVs.

**Effects** The extractor retains the mesh in memory. Slab reads span at most `slab_cells + 1` Z planes. The OBJ writer publishes a new file without replacement.

**Implementation** `engine/src/workflow/mesh.cpp`, `engine/src/workflow/slabs.cpp`, `engine/include/wf/mesh.hpp`, `engine/include/wf/slabs.hpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| VOL-032 | `docs/guides/surfaces/native-mesh.md` | The extractor MUST exclude cells with unsupported corners. | Extract the fixture with a masked strip. Require every retained vertex to lie at Y ≤ −17 or Y ≥ −11. | TEST | `engine/tests/mesh.cpp` |
| VOL-033 | `docs/guides/surfaces/native-mesh.md` | The extractor MUST orient faces toward increasing potential. | Extract the anisotropic X-ramp planes. Require positive signed areas and total area within `1e-8` of 144. | TEST | `engine/tests/mesh.cpp` |
| VOL-034 | `docs/guides/surfaces/native-slabs.md` | The slab extractor MUST preserve the resident order of each sequence (vertices, faces). | Run the plane and tilted spiral fixtures at the tested depths. Require exact vertex coordinates and ordered face indices against resident extraction. | TEST | `engine/tests/slabs.cpp` |
| VOL-035 | `engine/include/wf/mesh.hpp` | IF chart construction fails, THEN the conformal mapper MUST preserve the original UVs. | Call `flatten` with the invalid fixture. Require an exception and exact equality with the saved UV vector. | TEST | `engine/tests/mesh.cpp` |
| VOL-036 | `docs/guides/surfaces/native-mesh.md` | The rasterizer MUST reject charts that fail the distortion gate. | Rasterize after the first SLIM step on the distorted fixture. Require `metric_pass=false` and a rasterization exception. | TEST | `engine/tests/slim_cpu.cpp` |
| VOL-080 | `docs/guides/surfaces/native-mesh.md` | The rasterizer MUST preserve local sample spacing under a representable translation of the input chart. | Translate the fixture by powers of two. Compare the grid, mask and three CT layers to the reference interpolation. | TEST | `engine/tests/render.cpp` |

## C-VOL-010 SLIM refinement on CPU and CUDA

**Scope** `refine_slim` and `refine_cudss` improve a mesh chart under C-VOL-009. The [SLIM profile](../guides/surfaces/native-slim-cpu.md) defines symmetric Dirichlet energy, trial bounds and stopping.

**Inputs** Supply one oriented UV per vertex, 1 to 10,000 iterations and finite `rtol` in `[0,1)`. Zero disables relative early stopping.

**Preconditions** Use a valid seed. CUDA additionally requires an absolute trusted library path, CUDA 12.8 or 12.9 and cuDSS 1.0.0.35 for CUDA 12.

**Postconditions** Success replaces UVs and returns an energy history, stopping decision, step counts and separate metric result. Convergence alone does not authorize rasterization.

**Invariants** Accepted steps strictly lower energy. From iteration two, relative improvement below `rtol` triggers convergence. The one-hour limit applies between iterations and trials.

**Failures** Invalid configuration, failed solves and inconsistent reports raise exceptions without changing the mesh. CUDA failure never selects the CPU solver.

**Effects** The CPU uses a matrix-free solve. CUDA dynamically loads the selected library and compiles pinned kernels with NVRTC. Each backend needs separate execution evidence.

**Implementation** `engine/src/workflow/slim_cpu.cpp`, `engine/include/wf/slim_cpu.hpp`, `engine/backends/cuda/slim/solver.cpp`, `engine/backends/cuda/slim/step.cpp`, `engine/backends/cuda/slim/factor.cpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| VOL-037 | `docs/guides/surfaces/native-slim-cpu.md` | The CPU refiner MUST record a strict energy decrease for each accepted step. | Run the distorted chart at `rtol=1e-6`. Require nine accepted steps and ten history entries. Compare the nine new energies to the dense calculation within `1e-10`. | TEST | `engine/tests/slim_cpu.cpp` |
| VOL-038 | `docs/guides/surfaces/native-slim-cpu.md` | IF refinement fails, THEN the refiner MUST preserve the input UVs. | Use invalid budgets, inverted UVs and invalid CUDA library paths. Require exceptions and unchanged UV arrays. | TEST | `engine/tests/slim_cpu.cpp` |
| VOL-039 | `docs/guides/surfaces/native-slim-cpu.md` | IF the CUDA library cannot load, THEN the CUDA refiner MUST NOT switch to CPU. | Use the missing absolute library path. Require an exception. This loader test does not execute CUDA kernels. | TEST | `engine/tests/slim_cpu.cpp` |
| VOL-040 | `docs/guides/surfaces/native-slim-cpu.md` | WHERE direct CUDA refinement is selected, the host MUST validate the reported stopping history. | Inspect `refine` after `wf_slim_solve_v1`. Require the accepted count to equal strict decreases and the convergence flag to match the relative rule. | INSPECTION | `engine/src/workflow/slim_cpu.cpp` |
| VOL-041 | `engine/include/wf/slim_cpu.hpp` | WHEN `rtol` equals zero, the CUDA refiner MUST disable relative early stopping. | Run `workflow_slim_cpu_test --cudss` with the absolute library path on compatible CUDA hardware. Require 12 rolled-sheet iterations, `converged=false` and final energy within `1e-8` of 8.00051277984696. | TEST | `engine/tests/slim_cpu.cpp` |
| VOL-074 | `docs/tutorials/native-volume.md` | WHERE the volume selects CUDA SLIM, the command MUST reject a library with a different digest. | Supply a file with a mismatched SHA-256. Expect refusal before workspace creation. | TEST | `tests/scripts/native-volume.sh` |
| VOL-075 | `docs/guides/surfaces/native-slim-cpu.md` | WHERE direct CUDA refinement is selected, the host MUST reject inconsistent resident solve reports. | Check the four-vertex buffer counts. Reject one-byte discrepancies, incorrect matrix size, impossible trial counts and invalid timings. | TEST | `engine/tests/slim_cpu.cpp` |
| VOL-076 | `docs/guides/surfaces/native-slim-cpu.md` | WHERE direct CUDA refinement is selected, the host MUST require zero minima on both UV axes. | Translate each axis separately by one unit. Require rejection even though the chart energy stays constant. | TEST | `engine/tests/slim_cpu.cpp` |

## C-VOL-011 Open spiral turns and signed recovery

**Scope** The turn extractor unwraps a calibrated volume before C-VOL-009. Optional cut recovery updates adjacent projected grids from C-VOL-012.

**Inputs** Use a positive sheet step, winding sense `h` of +1 or −1, integer index `k` and a physical axis. The [turn profile](../guides/surfaces/native-turn.md) defines phase, side offsets and exclusions.

**Preconditions** Use a common axis, zero seam angle and consecutive native Z planes for recovery. Pass distinct grids and a finite positive tolerance in micrometres.

**Postconditions** The extractor samples `field / sheet_step - h * theta / (2π)` at `k + phase + offset`. Recovery returns the number of newly supported nodes.

**Invariants** Angles run from +X toward +Y. Original holes remain excluded during extraction. The tail of `k` continues at the head of `k + h`.

**Failures** Invalid calibration or geometry raises an exception. Ambiguous contours and insufficient normal support leave gaps open.

**Effects** Recovery changes projected samples in place. It leaves the extraction mesh unchanged. Each enabled flank can require a neighbouring extraction outside the requested batch.

**Implementation** `engine/src/workflow/turn.cpp`, `engine/src/workflow/slabs.cpp`, `engine/include/wf/turn.hpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| VOL-042 | `docs/guides/surfaces/native-turn.md` | The turn extractor MUST apply the signed angular correction. | Derive the fixture field for both winding senses. Require absolute error below `1e-12` at retained nodes against the analytic correction. | TEST | `engine/tests/turn.cpp` |
| VOL-043 | `docs/guides/surfaces/native-turn.md` | The turn extractor MUST leave the branch cut open. | Project the radial fixture into 96 columns. Require zero support in columns 0 and 95 for both winding senses. | TEST | `engine/tests/turn.cpp` |
| VOL-044 | `docs/guides/surfaces/native-turn.md` | The recovery operation MUST preserve originally supported samples. | Recover each flank of the paired fixtures. Require exact equality of original supported coordinates and normals. | TEST | `engine/tests/turn.cpp` |

## C-VOL-012 Cylindrical projection

**Scope** `spiral_grid` maps a single indexed sheet to the angular raster for recovery, stitching or CT sampling.

**Inputs** Use [spiral settings](../guides/surfaces/native-spiral.md) with physical XYZ in micrometres, angles in radians and component area in square millimetres. Supply at least three columns and two rows.

**Preconditions** Provide at least two axis samples in strictly increasing Z spanning the rows. Set a positive Z step. Separate competing turns by mesh or radius band.

**Postconditions** Row `r` lies at `z_start + r * z_step`. Column `c` samples `seam_radians + 2π * (c + 0.5) / columns`. Covered hits carry outward unit normals.

**Invariants** Smoothing selects a hit without creating coverage. Ties prefer larger connected area, then earlier source order.

**Failures** Invalid axes, empty usable geometry and excessive projection work raise exceptions. Holes have zero mask and NaN geometry.

**Effects** The projection allocates a resident raster of at most 16,777,216 positions. It bypasses UV refinement.

**Implementation** `engine/src/workflow/spiral.cpp`, `engine/include/wf/spiral.hpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| VOL-045 | `docs/guides/surfaces/native-spiral.md` | The projector MUST sample angular column centres relative to the seam. | Project the moving-axis fixture with a shifted seam. Require absolute position errors below `1e-9` µm per coordinate. | TEST | `engine/tests/spiral.cpp` |
| VOL-046 | `docs/guides/surfaces/native-spiral.md` | The projector MUST orient supported normals outward. | Reverse the fixture winding. Require positive radial dot products and absolute normal-length errors below `1e-12`. | TEST | `engine/tests/spiral.cpp` |
| VOL-047 | `docs/guides/surfaces/native-spiral.md` | The projector MUST NOT fill missing columns during smoothing. | Project the split-strip fixture. Require an unsupported column with NaN position and normal entries. | TEST | `engine/tests/spiral.cpp` |

## C-VOL-013 Multi-turn stitching

**Scope** `stitch_turns` joins native open projections from C-VOL-012. The sheet batch can publish the joined mesh and raster alongside individual turns.

**Inputs** Supply consecutive integer levels, original projections in level order, field support and a finite positive `tolerance_um`. The [stitch profile](../guides/surfaces/native-stitch.md) defines combined limits.

**Preconditions** Use the C-VOL-011 recovery geometry. Leave both outside columns unsupported. Disable individual `recover_cut` requests for the batch.

**Postconditions** Joined columns follow `k` to `k + h`. Each internal cut supplies at least one fully observed quadrilateral. Both outer edges remain open.

**Invariants** Original samples retain their coordinates and normals. Adjacent faces share vertex indices. Overlapping radii have a consistent nonzero gap sign.

**Failures** Nonconsecutive turns, invalid projections, radial crossings and nonmanifold or disconnected results raise exceptions.

**Effects** The operation takes grids by value and returns a resident mesh, raster and seam counts. The projected mesh can differ from the original tetrahedral meshes.

**Implementation** `engine/src/workflow/stitch.cpp`, `engine/src/workflow/sheets.cpp`, `engine/include/wf/stitch.hpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| VOL-048 | `docs/guides/surfaces/native-stitch.md` | The stitcher MUST order turns by winding sense. | Reverse the input order for each winding fixture. Require identical ordered vertex and face arrays. | TEST | `engine/tests/stitch.cpp` |
| VOL-049 | `docs/guides/surfaces/native-stitch.md` | The stitcher MUST keep both exterior edges open. | Join the 5 × 256 turn pair. Require an unsupported first and last column in all five rows and eight internal seam faces. | TEST | `engine/tests/stitch.cpp` |
| VOL-050 | `docs/guides/surfaces/native-stitch.md` | IF adjacent turns coincide radially, THEN the stitcher MUST reject the join. | Supply coinciding radii in the paired fixture. Require a crossing or coincidence exception. | TEST | `engine/tests/stitch.cpp` |

## C-VOL-014 TIFXYZ export and readback

**Scope** `export_tifxyz` samples CT along grid normals using C-VOL-003. `verify_tifxyz` checks the product. `read_tifxyz` recovers the verified grid for reuse.

**Inputs** Supply XYZ grid coordinates, CT voxel-centre origin, positive spacing and signed offsets in micrometres. [TIFXYZ](../ref/native-render.md) accepts a resident CT or local ZYX NPY or Zarr crops.

**Preconditions** Create an empty private staging directory. Provide covered neighbours along both grid directions. Keep source arrays immutable.

**Postconditions** The product includes tiled FP32 coordinates, unit-normal components, geometry and layer masks, depth planes, metadata and `VERIFIED.json`.

**Invariants** Sampling uses decoded output coordinates and normalized directions. Masks encode support as 255 and holes as zero. Unsupported CT samples carry NaN.

**Failures** Missing chunks, an entirely unsupported stack and corrupt files raise exceptions. A failure can leave partial data. Retry in a fresh directory.

**Effects** The writer checks each encoded plane by bitwise readback. The caller verifies the staged directory before publication and authenticates the surrounding run separately.

**Implementation** `engine/src/workflow/render.cpp`, `engine/include/wf/render.hpp`, `engine/src/sampling/ct.cpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| VOL-051 | `docs/ref/native-render.md` | The exporter MUST preserve requested depth order. | Export the anisotropic fixture. Require first-pixel values 5.5, 55.5, 105.5 and NaN in that order. | TEST | `engine/tests/render.cpp` |
| VOL-052 | `docs/ref/native-render.md` | IF no layer has support, THEN the exporter MUST reject the stack. | Export the uncovered fixture at offset 4. Require an exception and no `VERIFIED.json`. | TEST | `engine/tests/render.cpp` |
| VOL-053 | `docs/ref/native-render.md` | IF a product file changes, THEN the verifier MUST reject the product. | Corrupt the fixture files in turn. Require `verify_tifxyz` to throw for each damaged product. | TEST | `engine/tests/render.cpp` |
| VOL-054 | `docs/ref/native-render.md` | The exporter MUST use the delivered grid for CT sampling. | Inspect `render` before sampling. Require decoded coordinates and normalized directions as inputs to the layer loop. | INSPECTION | `engine/src/workflow/render.cpp` |

## C-VOL-015 Ordered sheet batches

**Scope** `run_sheets` renders multiple levels of a single pinned field and optionally joins consecutive turns under C-VOL-013.

**Inputs** The [sheet recipe](../guides/surfaces/native-sheets.md) accepts 1 to 32,768 finite levels in strictly increasing or decreasing order. Turn recipes use signed integer indices.

**Preconditions** Provide explicit field geometry and CT sampling. Keep the configuration, executable and input files available. Choose a fresh directory for revised levels.

**Postconditions** `sheet-0000` and subsequent workspaces follow input order. After all requested products succeed, the batch publishes the terminal receipt atomically.

**Invariants** Each sheet uses the same field, support and projection settings. An imported field requires separate evidence of its earlier convergence.

**Failures** Missing or modified outputs invalidate a completed batch. An unusable level leaves earlier completed levels available.

**Effects** The writer locks the batch. `STOP` pauses at a checkpoint. `--iterations` limits only the shared session solve. Repeating an unchanged invocation resumes or verifies the batch.

**Implementation** `engine/src/workflow/sheets.cpp`, `engine/include/wf/sheets.hpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| VOL-055 | `docs/guides/surfaces/native-sheets.md` | The sheet batch MUST reuse one field across requested levels. | Run the two-level session fixture. Compare each imported `field.npy` byte for byte with the shared source field. | TEST | `tests/scripts/native-sheets.sh` |
| VOL-056 | `docs/guides/surfaces/native-sheets.md` | The sheet batch MUST preserve the requested level order. | Reverse the imported levels. Require the first product digest inventory to match the original second inventory byte for byte. | TEST | `tests/scripts/native-sheets.sh` |
| VOL-057 | `docs/guides/surfaces/native-sheets.md` | IF a sealed sheet loses a product, THEN the batch MUST reject replay. | Remove the final render under the original seal. Require failure without regeneration. | TEST | `tests/scripts/native-sheets.sh` |
| VOL-058 | `docs/guides/surfaces/native-sheets.md` | WHILE requested stitching remains incomplete, the batch MUST NOT publish a terminal receipt. | Stop the slab fixture after the individual renders. Require a pause at `stitch` and no `complete` directory. | TEST | `tests/scripts/native-volume.sh` |

## C-VOL-016 End-to-end volume reconstruction

**Scope** `scroll_run` combines preparation (C-VOL-004), global sweeps (C-VOL-005), slab extraction (C-VOL-009) and single or multiple renders (C-VOL-014 or C-VOL-015). Prepared observations bypass preparation.

**Inputs** The [volume recipe](../tutorials/native-volume.md) supplies a source, rendering CT and surface. Set `slab_cells` in `[1,Z-1]` and choose one level or an ordered level array.

**Preconditions** Keep shared CT calibration unchanged. For a separate CT with different sampling, supply `ct_grid` in physical XYZ micrometres.

**Postconditions** The terminal receipt links stage digests, field digest, product recipe, global residual ratio, pair and stencil row counts. Physical review remains `unassessed`.

**Invariants** Only a globally converged solution supplies products. `PAUSED` identifies the unfinished stage. A numerical pass supplies no segmentation accuracy claim.

**Failures** Incompatible calibration prevents execution. Changed inputs and damaged receipt chains prevent reuse. Use a fresh workspace for revised inputs.

**Effects** The writer locks the root and retains preparation, solve and product stages. After removing `STOP`, repeat the invocation to resume. Reopening a sealed run checks its receipts.

**Implementation** `engine/src/workflow/volume.cpp`, `engine/include/wf/volume.hpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| VOL-059 | `docs/tutorials/native-volume.md` | WHILE the global solve is incomplete, the volume workflow MUST NOT publish surface products. | Run the demo with `--sweeps 0`. Require `PAUSED` and no `products` directory. | TEST | `tests/scripts/native-volume.sh` |
| VOL-060 | `docs/tutorials/native-volume.md` | IF a shared CT receives conflicting geometry, THEN the volume planner MUST reject the recipe. | Override the demo CT spacing with `[1,1,1]`. Require CLI exit code 1 and no output workspace. | TEST | `tests/scripts/native-volume.sh` |
| VOL-061 | `docs/tutorials/native-volume.md` | WHEN the volume workflow completes, the receipt MUST report global convergence. | Resume the demo without the zero budget. Require `global_converged=true`, successful TIFXYZ verification and an unchanged report on replay. | TEST | `tests/scripts/native-volume.sh` |
| VOL-062 | `docs/tutorials/native-volume.md` | The volume workflow MUST leave physical review unassessed. | Inspect the terminal report construction. Require `physical_review` to equal `unassessed` for single and multiple levels. | INSPECTION | `engine/src/workflow/volume.cpp` |

## C-VOL-017 Paged local constraints and managed restart

**Scope** This extension to C-VOL-005 covers grouped rows, additional CPU preconditioners and the explicit CUDA replay path.

**Inputs** The [sweep profile](../guides/field/native-sweeps.md) supplies the FP64 grid, support, constraints, solver configuration and restart identities.

**Preconditions** Each lane needs space for its halo crop and group metadata. CPU supports Jacobi, auto, geometric, AMG and eligible spectral masks. CUDA requires a compatible plugin and either Jacobi or FP64 geometric with resident rows.

**Postconditions** The convergence and publication criteria of C-VOL-005 apply to each profile. A managed recovery writes a new recipe.

**Invariants** The solver retains group membership and the order of sparse rows. A CUDA request keeps the grid operator and PCG iteration on the device.

**Failures** Unsupported configurations, incomplete page reads and backend errors prevent publication of the affected sweep.

**Effects** Each lane reads local rows from private scratch files. CUDA transfers crop vectors to apply the row operator on the host.

**Implementation** `engine/src/workflow/sweeps.cpp`, `engine/src/workflow/sweep_constraints.hpp`, `engine/src/workflow/row_replay.hpp`, `engine/src/solvers/field_replay_cuda.hpp`, `engine/backends/cuda/field.cu`, `engine/src/workflow/recovery.cpp`, `engine/src/workflow/prepare_grid.cpp`, `engine/src/solvers/field_preconditioners.cpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| VOL-063 | `docs/guides/field/native-sweeps.md` | WHEN a window pages grouped rows, the solver MUST retain the weighted group projection across page boundaries. | Compare both right-hand sides, the diagonal and the matrix product exactly with the resident operator on 4,103 groups. | TEST | `engine/tests/sweeps.cpp` |
| VOL-064 | `docs/guides/field/native-sweeps.md` | WHEN a CPU window pages rows, the solver MUST use the selected local preconditioner. | For AMG and spectral fixtures compare the field digest, sweep count and residual exactly with the corresponding resident run. Reject a partial spectral mask. | TEST | `engine/tests/sweeps.cpp` |
| VOL-065 | `docs/ref/field-cuda.md` | WHEN a CUDA window pages rows, the solver MUST include the host row product in each local operator evaluation. | Run --devices on one or two matching GPUs. Require identical continuous and resumed fields. Compare with CPU and resident CUDA within 1e-9 per node. | TEST | `engine/tests/sweeps.cpp` |
| VOL-066 | `docs/guides/field/native-recovery.md` | WHEN a managed restart specifies solver resources, the importer MUST preserve those settings in the new recipe. | Recover the interrupted seed with row paging, AMG and two CPU lanes. Verify all three settings after convergence. Reject chunk overrides. | TEST | `engine/tests/recovery.cpp` |

## C-VOL-018 Local Zarr v3 arrays

**Scope** Extend the numeric crop interface in C-VOL-001 to [regular local v3 arrays](../ref/native-arrays.md).

**Inputs** Supply a directory with array metadata, a fixed-width numeric type, a supported codec sequence and chunk keys.

**Preconditions** Keep the directory immutable for the reader lifetime. Use one consumer per reader.

**Postconditions** Numeric crops follow logical axis order. The byte reader counts each absent zero-filled CT chunk.

**Invariants** The stored axis permutation changes strides only. Endianness applies to each serialized value.

**Failures** Numeric reads reject missing chunks. A broken key path, a damaged checksum or an unsupported codec fails the read.

**Effects** The reader caches at most one decoded numeric chunk. It does not fetch remote data or change a pinned acquisition manifest.

**Implementation** `engine/src/workflow/arrays_zarr.cpp`, `engine/include/wf/arrays.hpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| VOL-077 | `docs/ref/native-arrays.md` | The reader MUST return local regular Zarr v3 crops in logical axis order. | Compare crops with the reference reader for each supported codec, both endiannesses and all six permutations of three axes. | TEST | `python/sprezzatura/tests/native_zarr.py` |
| VOL-078 | `docs/ref/native-arrays.md` | IF the stored CRC32C differs from the calculated checksum, THEN the reader MUST reject the chunk. | Corrupt the checksum of a v3 chunk. Require rejection. | TEST | `python/sprezzatura/tests/native_zarr.py` |
| VOL-081 | `docs/ref/native-arrays.md` | The byte reader MUST reject malformed chunk key directories. | Replace a directory with a file or symbolic link. Require an error on a sparse CT crop. | TEST | `engine/tests/arrays.cpp` |
