# Python SDK, scientific adapters and prediction exchange

The key words MUST, MUST NOT, SHOULD, SHOULD NOT and MAY are to be interpreted as described in BCP 14, RFC 2119 and RFC 8174, when they appear in uppercase.

Each Source names an existing interface guarantee or decision. Contract descriptions also identify observed limits and unresolved evidence.
Use the installed CPU SDK from the same checkout as the executable for session tests.
C++ checks use the native CPU test build unless the criterion names a different backend. A check path identifies a procedure. Its presence alone establishes no result.

## C-SDK-001 Full-support row conversion

**Scope** The [standard-library converter](../ref/sdk.md) builds WFROWS1 input for a CPU session without scientific dependencies.

**Inputs** Supply positive ZYX extents, XYZ gradients in turns per micrometre, positive weights, XYZ spacing in micrometres and anchors in turns. X varies fastest.

**Preconditions** Supply full support, positive spacing and at least one unique anchor index. The resident limits are 65,536 nodes and 131,072 rows. Optional pairs connect distinct nodes with positive equality weights.

**Postconditions** `FieldProblem.from_observations` returns a frozen problem. `write` returns the new file path.

**Invariants** Each forward edge uses the arithmetic means of the endpoint gradients and weights. Axis spacing converts the mean gradient component into turns.

**Failures** Invalid inputs raise `ValueError`. Publication at an existing path raises `FileExistsError`.

**Effects** The converter materializes rows in memory. The writer uses a local hard link to publish the file.

**Implementation** `python/sprezzatura/src/sprezzatura/problem.py`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SDK-001 | `docs/ref/sdk.md` | The converter MUST scale each edge target by its physical axis spacing. | Solve the two-node X edge with gradients 1 and 3, spacing 3 and anchor 2. Expect exactly (2, 8). | TEST | `python/sprezzatura/tests/sdk_integration.py` |
| SDK-002 | `docs/ref/sdk.md` | IF an edge target underflows, THEN the converter MUST reject publication. | With gradient and spacing both 1e-200, expect ValueError and no output file. | TEST | `python/sprezzatura/tests/sdk_integration.py` |
| SDK-003 | `docs/ref/sdk.md` | The writer MUST NOT replace a published row file. | Write the converted fixture twice at the same path. Expect FileExistsError on the second call. | TEST | `python/sprezzatura/tests/sdk_integration.py` |

## C-SDK-002 Durable CPU sessions and SDK command

**Scope** `Session` and the [SDK command](../ref/sdk.md#solve-resume-and-verify) invoke the standalone CPU executable. Use `sprezzatura-sdk` for the Python console. The C++ workflow executable is `sprezzatura`.

**Inputs** Use WFROWS1, a private workspace and an integer budget from 0 to 1,000,000. Default Jacobi PCG uses FP64. AMG and ordered Schwarz require explicit selection.

**Preconditions** Keep the inputs, executable and solver partition fixed. Across processes compare the binary digest with a trusted external value.

**Postconditions** The SDK returns an immutable report. `snapshot` includes the generation digest. CLI commands emit JSON on success.

**Invariants** `resume` adds a budget to the committed cursor. `extend_budget` and `resume-to` use an absolute target. One unit means one PCG iteration or committed Schwarz sweep.

**Failures** Native or receipt failures raise `EngineError`. A failed receipt can follow publication. Inspect a preserved workspace copy before retrying.

**Effects** The child reads inputs and manages persistent state. Updates require writer exclusion. [Managed recovery](../explanation/recovery.md) also binds decisions to the journal.

**Implementation** `python/sprezzatura/src/sprezzatura/__init__.py`, `python/sprezzatura/src/sprezzatura/cli.py`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SDK-004 | `docs/ref/sdk.md` | WHEN verification finds an incomplete session, the SDK command MUST return exit status 2. | Verify the coupled fixture after one step. Expect exit 2 and a JSON receipt with converged=false. | TEST | `python/sprezzatura/tests/sdk_integration.py` |
| SDK-005 | `docs/ref/native.md` | WHEN the absolute target equals the committed cursor, the session MUST NOT advance the solver. | Call extend_budget(2) twice on the snapshot fixture. Expect equal reports with cursor 2. | TEST | `python/sprezzatura/tests/sdk_integration.py` |
| SDK-006 | `docs/ref/sdk.md` | IF a requested AMG strategy conflicts with spill mode, THEN the SDK MUST reject the request. | Inspect the coupled fixture with amg=True and spill_rows=True. Expect EngineError. | TEST | `python/sprezzatura/tests/sdk_integration.py` |
| SDK-007 | `docs/ref/sdk.md` | IF the Schwarz partition differs, THEN the session MUST reject resume. | Resume the saved Schwarz fixture with another width. Expect EngineError. | TEST | `python/sprezzatura/tests/sdk_integration.py` |

## C-SDK-003 In-process prepared solver

**Scope** The [CPU binding](../ref/sdk.md#in-process-cpu-solve) exposes the standalone solver in the caller process.

**Inputs** `solve_rows` accepts WFROWS1 bytes or a `FieldProblem`, an iteration budget and an explicitly selected library. Optional controls select AMG or ordered Schwarz.

**Preconditions** Use a trusted CPU library and executable from one build. The caller supplies resident input.

**Postconditions** Each successful call returns a verified report. Inspect `converged` before consuming the result.

**Invariants** Each call starts from the initial iterate. Concurrent callers have separate buffers. No progress carries across calls.

**Failures** Invalid options or malformed data fail the call. This binding has no CUDA, spill, signal or resume interface.

**Effects** The binding loads a shared library and releases the Python interpreter lock during the native call. It writes no checkpoint.

**Implementation** `python/sprezzatura/src/sprezzatura/solver.py`, `engine/include/wf/solver.h`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SDK-008 | `docs/adr/0009-solver-binding.md` | The binding MUST return the same verified report as the corresponding executable solve. | Compare fresh ramp reports exactly for Jacobi, AMG and both tested Schwarz configurations at budgets 0, 3 and 100. | TEST | `python/sprezzatura/tests/solver_binding.py` |

## C-SDK-004 Scientific prepared conversion and verification

**Scope** `PreparedRun` connects the [scientific recipe](../ref/sdk.md#scientific-npy-recipes) to durable CPU sessions. The scientific CLI selects this path with `--engine native`.

**Inputs** Use an original `winding-field-run-v1` recipe, calibrated CPU FP64 arrays and optional constraints. See [prepared limits](../explanation/prepared-spill.md) for resident and spill admission.

**Preconditions** Preserve the recipe, arrays, executable, adapter and partition. Use an existing private parent with directory locks, atomic rename and fsync.

**Postconditions** The adapter publishes the mask separately from the field. The report includes the independent residual against original stencils and the recipe tolerance.

**Invariants** Positive weights survive masking. Each positive pair in a group contributes weight `a*b/W`. Exact weighted centering does not guarantee bitwise equality of different reductions.

**Failures** A failed build before publication can leave staging files. After publication check `state/CURRENT` before resuming at the original absolute target. Verification cannot repair missing products.

**Effects** The adapter stages the initial workspace. A parent lock protects final publication of that workspace. A shared native lock protects verification through product publication. Spill uses temporary files and mapped arrays.

**Implementation** `python/sprezzatura/src/sprezzatura/prepared.py`, `python/sprezzatura/src/sprezzatura/problem.py`, `python/sprezzatura/src/sprezzatura/restrict.py`, `python/sprezzatura/src/sprezzatura/global_residual.py`, `engine/src/workflow/recipe.cpp`, `engine/src/workflow/pipeline.cpp`, `engine/src/workflow/solve.cpp`, `engine/src/workflow/stream_verify.cpp`, `engine/src/solvers/restrict.cpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SDK-009 | `docs/adr/0008-prepared-cpu.md` | IF grid edges exceed the selected row budget, THEN the adapter MUST reject the grid before loading observations. | Present a resident 32 × 32 × 64 `sprezzatura-native-v1` session recipe with non-NPY observation files. Expect `prepared session grid exceeds selected storage profile` before any NPY array loads. | TEST | `python/sprezzatura/tests/sdk_without_core.py` |
| SDK-010 | `docs/adr/0008-prepared-cpu.md` | The adapter MUST preserve the observation mask independently of positive gradient weights. | Resume the 3 × 4 × 6 prepared fixture. Expect the original mask exactly and 71 observed nodes. | TEST | `python/sprezzatura/tests/sdk_without_core.py` |
| SDK-011 | `docs/adr/0008-prepared-cpu.md` | The adapter MUST preserve finite fixed values exactly. | Verify the resumed cross-frontend fixture. Expect fixed_storage_max_error equal to zero. | TEST | `python/sprezzatura/tests/sdk_without_core.py` |
| SDK-012 | `docs/adr/0008-prepared-cpu.md` | The adapter MUST verify the decoded field against the original constraints. | Resume the cross-frontend fixture to 128. Expect global_converged=true and an equal independent verification report. | TEST | `python/sprezzatura/tests/sdk_without_core.py` |
| SDK-013 | `docs/ref/sdk.md` | WHILE the verifier checks a prepared publication, the adapter MUST retain the shared workspace lock. | Run chunked prepared verification and try a nonblocking exclusive lock on the workspace. Expect BlockingIOError during verification and a successful completion after it. | TEST | `python/sprezzatura/tests/sdk_without_core.py` |
| SDK-132 | `docs/ref/sdk.md` | The arrays SDK MUST run without the historical Python Core. | Install NumPy and the SDK with the matching host library. Check stencil restriction, resident and spilled rows, global residuals and byte-exact archive restoration. | TEST | `python/sprezzatura/tests/sdk_without_core.py` |

## C-SDK-005 Resident field solve

**Scope** The [in-process SDK](../ref/field-sdk.md) dispatches one array problem through the CPU or CUDA field library. This interface differs from the prepared row binding.

**Inputs** Supply `(Z,Y,X,3)` XYZ gradients, positive ZYX weights and positive XYZ spacing. Optional anchors use NaN for free nodes. The default uses FP64 Jacobi, `rtol=1e-5` and `maxiter=4000`.

**Preconditions** Keep caller buffers unchanged until return. Use the [CPU](../ref/field-cpu.md) or [CUDA](../ref/field-cuda.md) numerical domain. CUDA accepts Jacobi and resident FP64 geometric preconditioning. FP32 and compact cell rows require Jacobi.

**Postconditions** The caller receives an independent FP64 field and a receipt. The receipt identifies the device, kernel, precision, library digest and stopping reason.

**Invariants** The solver checks the original free residual in FP64. It uses the reduced right-hand-side norm as scale, or 1 for zero. FP64 CPU can also require `field_atol`.

**Failures** Invalid arguments raise `ValueError`. Engine failures raise `EngineError`. An exhausted budget can return an unconverged field.

**Effects** The call loads a trusted library, stages noncontiguous or device buffers and creates no checkpoint. Successful device probes can persist in process memory.

**Implementation** `python/sprezzatura/src/sprezzatura/field.py`, `engine/include/wf/field.h`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SDK-014 | `docs/ref/field-sdk.md` | WHEN the budget is zero, the solver MUST check the initial field. | For the free-node CPU fixture expect reason maxiter with zero iterations. With every node fixed expect convergence and scale 1. | TEST | `python/sprezzatura/tests/native_field.py` |
| SDK-015 | `docs/ref/field-sdk.md` | The SDK MUST return independent field storage. | Solve from the read-only initial array at zero budget. Expect no shared memory with the returned field. | TEST | `python/sprezzatura/tests/native_field.py` |
| SDK-016 | `docs/ref/field-sdk.md` | The CUDA adapter MUST preserve the original hard values in both iteration precisions. | On CUDA solve the grouped fixture in FP32 and FP64. Compare the returned anchor values with the original values exactly. | TEST | `python/sprezzatura/tests/cuda_field.py` |

## C-SDK-006 Block dispatch and scientific CLI

**Scope** The native workflow orchestrates [sweeps](../guides/field/native-sweeps.md) through the C++ executable and library.

**Inputs** Supply fixed problem identity, block order, geometry and deterministic observation providers. Cache capacity defaults to zero. Jacobi supports CPU or CUDA. CPU AMG needs FP64.

**Preconditions** Use matching scientific wheels and shared libraries. Preserve all implementation hashes across restart. Each CUDA worker needs a supported visible device.

**Postconditions** The host commits block or sweep checkpoints. `solver_kernels` counts local solves in the current process. `completed_sweeps` includes prior work.

**Invariants** Progress before storage encoding differs from verification on the decoded field. Partial-domain evidence cannot establish global convergence.

**Failures** Changed identity or unsupported dispatch fails the request. A stop preserves committed progress. Sweep resume discards unpublished work.

**Effects** The host schedules workers, refreshes exterior values and controls checkpoint publication. A preparation cache bounds retained entries only. Callbacks can run more than once per block.

**Implementation** `engine/src/workflow/sweeps.cpp`, `engine/src/workflow/pipeline.cpp`, `python/sprezzatura/src/sprezzatura/blocks.py`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SDK-017 | `docs/ref/field-dispatch.md` | The native block preparation MUST refresh exterior reads on every visit. | Exercise frozen and guarded colour batches with a reused provider buffer. Expect refresh events for guarded hazards and matching serial and parallel fields. | TEST | `python/sprezzatura/tests/native_plan.py` |
| SDK-018 | `docs/ref/field-dispatch.md` | WHEN a sweep checkpoint resumes, the scheduler MUST continue from the committed cursor. | Resume a paused workspace. Compare the final field, receipt and retained sweep hashes with an uninterrupted run. | TEST | `engine/tests/sweeps.cpp` |
| SDK-019 | `docs/ref/field-pipeline.md` | IF a selected native library is unavailable, THEN the SDK MUST reject the native solve without CPU fallback. | Use a missing library path. Expect EngineError and a library diagnostic. | TEST | `python/sprezzatura/tests/native_field.py` |

## C-SDK-007 Scientific checkpoint migration and rollback

**Scope** The [migrator](../guides/field/checkpoint-migration.md) describes the historical conversion contract. SDK-020 and SDK-021 remain unmet in the native candidate. Conversion refuses the request before writing. Rollback copies the original committed generation from a pinned archive.

**Inputs** Supply the exact recorded recipe, source, new destination and optional trusted checkpoint SHA-256. Rollback requires the trusted pin. The target defaults to `blocks`. Standalone `prepared` requires compatible FP64 data.

**Preconditions** Stop writers. Use a complete domain and sweep, matching construction record and local storage with locks and atomic rename. Retain external arrays.

**Postconditions** The migration tree contains the new field, recipe, rollback data and `MIGRATION.json`. The prepared target adds `problem.rows`.

**Invariants** Decoded values and support survive conversion. Compare both norms using relative tolerance 1e-10 and absolute tolerance 1e-12. The fixed-value error is zero.

**Failures** Invalid, partial or changing sources fail validation. A pin mismatch blocks restoration. Neither operation replaces an existing destination.

**Effects** The migrator takes a source lease, stages a sibling tree and publishes by rename. Rollback writes a separate copy without restoring historical logs.

**Implementation** `python/sprezzatura/src/sprezzatura/migration.py`, `python/sprezzatura/src/sprezzatura/cli.py`, `python/sprezzatura/src/sprezzatura/checkpoint.py`, `engine/src/storage/checkpoint.cpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SDK-020 | `docs/guides/field/checkpoint-migration.md` | The migrator MUST preserve the decoded field exactly. | Historical conversion remains unmet; the SDK refuses migration before writing and preserves archive restoration separately. | INSPECTION | `python/sprezzatura/src/sprezzatura/migration.py` |
| SDK-021 | `docs/guides/field/checkpoint-migration.md` | The migrator MUST initialize the destination cursor at zero. | Historical conversion remains unmet; the SDK refuses migration before creating a destination. | INSPECTION | `python/sprezzatura/src/sprezzatura/migration.py` |
| SDK-022 | `docs/guides/field/checkpoint-migration.md` | IF the checkpoint pin differs, THEN the rollback command MUST refuse restoration. | Use the all-zero pin on the migration fixture. Expect ValueError and no restored directory. | TEST | `python/sprezzatura/tests/sdk_rollback.py` |
| SDK-023 | `docs/guides/field/checkpoint-migration.md` | The rollback command MUST restore the committed generation byte for byte. | Restore the archive with the original pin. Compare each restored file byte for byte against the committed snapshot. | TEST | `python/sprezzatura/tests/sdk_rollback.py` |

## C-SDK-008 Scientific reconstruction, independent field and mesh

**Scope** The [scientific SDK](../ref/sdk.md#scientific-workflow-from-ct) prepares observations through `Reconstruction`. `GlobalField` uses a separate workspace and convergence policy. Surface extraction consumes verified fields.

**Inputs** Use a calibrated CT source or compatible frozen predictions. Select the kernel and sweep budget explicitly for `GlobalField.solve`. The observed default global tolerance is `1e-6`.

**Preconditions** Install matching scientific wheels. Keep preparation receipts and pinned inputs intact. Select a separate mesh destination.

**Postconditions** Preparation records observations and fibres. A verified global result identifies the decoded field, verification kernel and relative residual. Mesh output includes per-level face counts.

**Invariants** Numerical convergence leaves physical review open. A completed atlas supplies no independent proof of global convergence.

**Failures** `PAUSED` permits resume. `SWEEP_LIMIT` permits a budget extension into a separate workspace. Extraction rejects unqualified prepared fields.

**Effects** Preparation and solving write independent receipts and products. Verification reads the published generation. Sheet export has separate CPU and CUDA prerequisites.

**Implementation** `python/sprezzatura/src/sprezzatura/science.py`, `python/sprezzatura/src/sprezzatura/surfaces.py`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SDK-024 | `docs/ref/sdk.md` | The global verifier MUST leave the published generation unchanged. | Resume a paused native workspace and verify it. Expect the same receipt and an unchanged workspace snapshot. | TEST | `python/sprezzatura/tests/workflow_sdk.py` |
| SDK-025 | `docs/ref/sdk.md` | WHEN the caller extends a sweep budget, the SDK MUST preserve the original generation. | Extend a paused native sweep in a separate workspace. Expect matching committed fields and an unchanged source snapshot. | TEST | `python/sprezzatura/tests/workflow_sdk.py` |
| SDK-026 | `docs/ref/sdk.md` | IF a prepared field lacks global convergence, THEN the adapter MUST report the incomplete publication without publishing a field. | Verify a prepared build paused after the first step. Expect status PAUSED with reason incomplete and no published field directory. | TEST | `python/sprezzatura/tests/sdk_without_core.py` |

## C-SDK-009 Integrated scroll notebook

**Scope** The [integrated notebook](../ref/sdk.md#whole-scroll-reconstruction-in-colab-or-jupyter) runs scroll requests through the installed scientific SDK. The published profile uses the historical public distributions.

**Inputs** Supply a clean trusted checkout, a work directory outside it and compatible CT, AFV and predictions. The optional revision pin is a 40-character Git commit.

**Preconditions** Use fresh matching wheels in the kernel and isolated worker. Restart the kernel after changing libraries or distributions.

**Postconditions** The plan identifies the checkout and selected solver. Tile and merge receipts describe the observed overlaps. Physical acceptance requires separate review.

**Invariants** The integrated and published profiles have different source identities. Synthetic CPU turn geometry establishes no CUDA export result.

**Failures** A checkout or runtime mismatch prevents integrated execution. Damaged turn data invalidate restart.

**Effects** The notebook launches separate tile workers and writes plan, field and turn products. Optional CUDA export adds separate outputs.

**Implementation** `python/sprezzatura/src/sprezzatura/scroll.py`, `python/sprezzatura/src/sprezzatura/surfaces.py`, `python/sprezzatura/src/sprezzatura/commands.py`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SDK-027 | `docs/ref/sdk.md` | The integrated scroll workflow MUST bind the resolved revision to the plan. | Run the synthetic CPU scroll workflow. Expect plan_inputs.revision to equal the checkout commit exactly. | TEST | `tests/unit/notebooks_test.sh` |
| SDK-028 | `docs/ref/sdk.md` | The integrated scroll workflow MUST identify the active native field library in the plan. | For the same CPU fixture, compare native_solver.library_sha256 with the SHA-256 of the loaded host library. Expect exact equality. | TEST | `tests/unit/notebooks_test.sh` |

## C-SDK-010 Oriented CT and winding observations

**Scope** The CPU [observation adapter](../ref/native-observations.md) converts classical CT or aligned Winding Surface maps to a solver target.

**Inputs** Use finite ZYX samples, XYZ origin and positive spacing in micrometres. `sheet_step` gives raw field units per turn. Winding inputs include dimensionless probabilities, XYZ normals and phase in turns.

**Preconditions** Keep borrowed buffers valid. Use at least two samples per axis. Align tile offsets to a common ZYX lattice. An explicit winding sign is +1 or −1.

**Postconditions** The result holds trailing XYZ gradients in raw field units per micrometre, scalar weights and a binary mask. Optional tile signs follow input order. OBSERVED. The adapter rounds the blended probability to binary32 before the support comparison.

**Invariants** Observed weight equals 1. Unsupported nodes use zero target and the binary32 background weight 0.001. The first tile of each component sets its phase gauge.

**Failures** Invalid inputs, incomplete tile coverage and empty observation support fail assembly. A failed assembly leaves the optional signs vector unchanged.

**Effects** The call uses resident arrays and scratch storage. It neither trains a model nor establishes a common physical gauge across disconnected components.

**Implementation** `engine/src/workflow/observations.cpp`, `engine/include/wf/observations.hpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SDK-029 | `docs/ref/native-observations.md` | The classical predictor MUST classify intensities strictly above the cutoff as foreground. | For the planar binary CT fixture, expect Otsu threshold 0 and observed weight 1 throughout the lattice. | TEST | `engine/tests/observations.cpp` |
| SDK-030 | `docs/ref/native-observations.md` | WHEN the effective binary32 winding probability falls below 0.2, the adapter MUST exclude the node from support. | With a resolved phase gradient compare fixture indices 3 and 4. Expect mask 0 at probability 0.199 and mask 1 at 0.2. | TEST | `engine/tests/observations.cpp` |
| SDK-031 | `docs/ref/native-observations.md` | IF tiles leave output nodes uncovered, THEN the adapter MUST reject assembly. | Extend the three-tile fixture from X extent 12 to 13. Expect invalid_argument and the prior signs [1,−1,1]. | TEST | `engine/tests/observations.cpp` |

## C-SDK-011 Frozen prediction decoding

**Scope** The [prediction adapter](../guides/models/native-prediction.md) accepts aligned surface probabilities, Lasagna products or paired Qual probabilities without a model runtime.

**Inputs** Use finite maps, probabilities in [0,1] and boolean ZYX validity. Qual uses vertical then horizontal order. Lasagna needs nonnegative gradient magnitude and encoded normal and cosine values in [0,255].

**Preconditions** Specify the Qual layout. For Lasagna provide the input pitch, validity and finite positive scale factors. Missing presence validity means all samples are valid.

**Postconditions** Qual output uses `2ZYX` with the original dtype. Lasagna returns physical density, XYZ normals, support and normalized surface phase.

**Invariants** Decode unsigned normals on the positive Z hemisphere before physical calibration. Lasagna `cos/255` is dimensionless. The winding adapter uses phase measured in turns.

**Failures** An unknown layout, invalid value or incompatible lattice raises an exception. Empty support prevents field preparation.

**Effects** The CPU adapter returns resident arrays. The caller handles inference, input acquisition and product storage.

**Implementation** `engine/src/workflow/prediction.cpp`, `engine/include/wf/prediction.hpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SDK-032 | `docs/guides/models/native-prediction.md` | The Qual adapter MUST preserve the declared channel order. | Convert the 2 × 2 × 2 × 2 interleaved fixture. Compare even and odd inputs with the first and second volumes within absolute error 1e-7. | TEST | `engine/tests/prediction.cpp` |
| SDK-033 | `docs/guides/models/native-prediction.md` | IF the Qual layout is unknown, THEN the adapter MUST reject the array. | With ambiguous end dimensions, pass layout auto. Expect invalid_argument. | TEST | `engine/tests/prediction.cpp` |
| SDK-034 | `docs/guides/models/native-prediction.md` | The Lasagna decoder MUST normalize encoded cosine by 255. | Decode 255, 91 and 0 on valid fixture nodes. Expect 1, 0.35686275 and 0 with absolute error at most 1e-7. | TEST | `engine/tests/prediction.cpp` |
| SDK-035 | `docs/guides/models/native-prediction.md` | WHEN validity excludes a sample, the presence adapter MUST exclude its 40-node neighbourhood on each axis. | Invalidate ZYX (1,1,44) on the 2 × 3 × 96 stripe fixture. Expect support exactly where X < 4 or X > 84. | TEST | `engine/tests/prediction.cpp` |

## C-SDK-012 Physical transfer between prediction and field grids

**Scope** The [resampler](../guides/models/native-resample.md) transfers oriented observations between axis-aligned grids in one coordinate frame. Lasagna source channels can have independent grids.

**Inputs** Use ZYX extents and XYZ origins and pitches in micrometres. `map_grid` defaults to `grid`. Optional Lasagna channel levels range from 0 through 30.

**Preconditions** Use one common coordinate frame. Keep field nodes inside the prediction volume within 1e-8 sample units. For declared crops, one crop contains the requested map lattice.

**Postconditions** The interpolator returns a field-grid observation set. The separate `resample_qual` helper interpolates probabilities for image consumers.

**Invariants** Trilinear interpolation follows orientation. Only corners with positive weights determine observation support. Fibre tracing retains the acquisition pitch.

**Failures** Removing all support or exceeding the grid boundary beyond tolerance fails the call. Unavailable decimated channel corners clear support.

**Effects** The adapter returns resident arrays. It performs no registration and creates no files.

**Implementation** `engine/src/workflow/resample.cpp`, `engine/include/wf/resample.hpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SDK-036 | `docs/guides/models/native-resample.md` | IF a contributing corner lacks support, THEN the resampler MUST mark the destination sample unsupported. | Transfer the anisotropic fixture. Expect 37 supported nodes, with mask entries 0 and 8 both zero. | TEST | `engine/tests/resample.cpp` |
| SDK-037 | `docs/guides/models/native-resample.md` | The resampler MUST assign a zero gradient to each unsupported output. | For every masked destination in the same transfer, compare all three target components exactly with zero. | TEST | `engine/tests/resample.cpp` |

## C-SDK-013 Historical winding archive import

**Scope** The [archive importer](../guides/field/native-winding-import.md) binds a `winding-tiles-v1` manifest to the prediction lattice of a native recipe.

**Inputs** Use matching frame, pitch and positive nominal voxel size. Each tile supplies a unique ID, relative path, digest, physical XYZ origin and ZYX shape.

**Preconditions** Use a recipe without prior winding predictions. Keep archives under the manifest directory. Align tile offsets to integer sample positions within the documented roundoff allowance.

**Postconditions** On success the recipe owns ordered sources, tile descriptors and hashes. Resident import checks coverage. The disk workflow checks coverage during preparation.

**Invariants** The reader accepts scalar aliases and both vector layouts. Channel-last takes precedence for ambiguous shapes. Metadata hashes alone cannot authenticate a model.

**Failures** The importer rejects conflicting frame, misalignment, checksum mismatch and unsafe paths. A completed disk index alone leaves member contents unverified.

**Effects** The reader accesses local NPZ archives. The embedding reader retains the decompressed array at its original storage precision.

**Implementation** `engine/src/workflow/winding_import.cpp`, `engine/include/wf/winding_import.hpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SDK-038 | `docs/guides/field/native-winding-import.md` | IF a tile path traverses a parent directory, THEN the importer MUST reject the manifest. | Substitute tiles/../tiles/left.npz in the two-tile manifest. Expect import refusal even when the path resolves inside the directory. | TEST | `engine/tests/winding_import.cpp` |
| SDK-039 | `docs/guides/field/native-winding-import.md` | IF the declared tile digest differs, THEN the importer MUST reject the archive. | Replace the left archive hash with 64 zeros. Expect import refusal. | TEST | `engine/tests/winding_import.cpp` |
| SDK-040 | `docs/guides/field/native-winding-import.md` | The resident importer MUST enforce complete prediction grid coverage. | Shift the right tile to X origin 24 in the planar fixture. Expect rejection of the uncovered final column. | TEST | `engine/tests/winding_import.cpp` |

## C-SDK-014 AFV constraint import

**Scope** The [AFV reader](../guides/field/native-afv.md) converts AFV v1 curves to field equality constraints. Optional winding maps supply cut evidence. The [pair reader](../guides/field/native-fibre-pairs.md) also accepts binary pairs. SDK-097 excludes zero weights, weights below the minimum, unselected lags, off-grid points and identical interpolation stencils. With `require_support`, exclude a stencil with an unobserved nonzero corner.

**Inputs** Use a stopped SQLite database, selected-source geometry and a calibrated destination grid. Optional inputs include binary support, winding tiles and a cut-count destination. Pair weight defaults to 1.

**Preconditions** Close writers after checkpointing. Keep data immutable. Provide at least two nodes per field axis. Use the documented SQLite and OpenSSL dependencies.

**Postconditions** The reader returns resident 16-slot rows with zero targets and group −1. Fully clipped curves yield empty arrays. The default pair budget is 1,048,576.

**Invariants** AFV intervals require supported positive-weight corners. Binary pairs require support at nonzero stencil corners only with `require_support` enabled. The reader samples at most one minimum grid spacing apart and preserves the constant-field nullspace.

**Failures** Conflicting source metadata, invalid blocks or excess pairs fail the entire import. On failure the optional cut counter retains its prior value.

**Effects** The reader opens SQLite read-only and checks hashes. The caller owns the output. The reader stores no trace journal.

**Implementation** `engine/src/workflow/afv.cpp`, `engine/include/wf/afv.hpp`, `engine/src/workflow/fibre_pairs.cpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SDK-041 | `docs/guides/field/native-afv.md` | The importer MUST NOT connect samples across a support gap. | Apply the one-node mask hole. Expect exactly 21 rows with the fixture index jump at the gap. | TEST | `engine/tests/afv.cpp` |
| SDK-042 | `docs/guides/field/native-afv.md` | IF the pair count exceeds the configured limit, THEN the importer MUST reject the whole request. | Import the four-pair fixture at limits four and three. Expect four rows first and an exception second. | TEST | `engine/tests/afv.cpp` |
| SDK-043 | `docs/guides/field/native-afv.md` | WHEN both endpoint probabilities reach 0.3, the default AFV rule MUST cut phase jumps of at least 0.45 turns. | With unit probabilities and the 0.6-turn jump, expect one cut and two remaining rows. | TEST | `engine/tests/afv.cpp` |
| SDK-095 | `docs/guides/field/native-afv.md` | WHEN the caller confirms the AFV digest, the importer MUST return the same rows as the checked import. | Import the long-pair fixture with and without `caller_confirms`. Require equal row count, slots and coefficients. | TEST | `engine/tests/afv.cpp` |
| SDK-096 | `docs/guides/field/native-fibre-pairs.md` | The pair reader MUST give one row per kept pair, in record order, with weight `weight` times the pair weight. | Read the six-pair fixture with lags 2 and 3. Require weights 250 and 125, the two node pairs and unit coefficients. Read 70,000 pairs and check the order. | TEST | `engine/tests/fibre_pairs.cpp` |
| SDK-097 | `docs/guides/field/native-fibre-pairs.md` | The pair reader MUST NOT emit a row for a pair that fails an applicable selection check. | Test low weight, an unselected lag, an off-grid point, a repeated point and a stencil with a missing observation. With support required, check one exclusion per case. Repeat without the mask hole. | TEST | `engine/tests/fibre_pairs.cpp` |
| SDK-098 | `docs/guides/field/native-fibre-pairs.md` | IF the magic, size, value, weight or tag is invalid, THEN the reader MUST reject the pair file. | Supply a wrong magic, a partial record, a NaN, weight 2, family 2 and a high tag bit. Require rejection of each. | TEST | `engine/tests/fibre_pairs.cpp` |
| SDK-099 | `docs/guides/field/native-fibre-pairs.md` | WHEN a recipe names `fibre_pairs`, the resident workflow MUST build its rows from that file. | Read a recipe with the fixture. Require weights 250 and 125. Require rejection without `spacing_um`. | TEST | `engine/tests/fibre_pairs.cpp` |

## C-SDK-015 Qual fibre tracing and field transfer

**Scope** The [Qual adapter](../guides/field/native-qual-workflow.md) traces supported source probabilities and converts validated segments into field constraints. An optional sheet lock cuts each fibre where it can change sheet.

**Inputs** Supply contiguous vertical and horizontal probabilities in `[2,Z,Y,X]` order with validity already applied. The pair weight defaults to 3. The pooling factor defaults to 2. The sheet lock is disabled by default. Its neighbour lengths use the physical unit of the geometry. A curve request and the lock overload accept 1 to 64 workers. The default is 1.

**Preconditions** Provide two complete pooling cells per axis at factor 2 or 4. The source limit is 16,777,216 nodes. Tensor axes require the documented LAPACK runtime.

**Postconditions** The result contains seed and validated curve counts before clipping plus rows on the field lattice. Empty support yields zero rows. A curve request returns the validated curves in physical XYZ with the removed stretches per rule.

**Invariants** Each equality row contains two trilinear stencils of opposite sign. The sheet lock reads the two probability channels alone and never joins two stretches. The curves, their order and the rows do not depend on the worker count. Repeated eigenvalues can yield different axes across numerical libraries.

**Failures** Invalid layouts, unsupported grids and more than 1,048,576 pairs fail without a partial result. A valid field crop can exclude every curve. A sheet lock option or a worker count outside its domain fails the request. The lock can remove every curve.

**Effects** The adapter uses resident buffers. With the lock, only accepted stretches mark coverage. Each crop has its own pooling origin and coverage history. The caller owns the returned arrays.

**Implementation** `engine/src/workflow/qual.cpp`, `engine/src/workflow/qual_sheet.hpp`, `engine/include/wf/qual.hpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SDK-044 | `docs/guides/field/native-qual-workflow.md` | The Qual adapter MUST preserve exact constant-field cancellation in each row. | Sum each half of every tested 16-slot row. Expect exactly 1 and −1. | TEST | `engine/tests/qual.cpp` |
| SDK-045 | `docs/guides/field/native-qual-workflow.md` | WHEN a validated curve lies outside the field, the adapter MUST retain its contribution to the curve count. | Use the outside crop of the straight fixture. Expect 15 seeds, one curve and zero rows. | TEST | `engine/tests/qual.cpp` |
| SDK-046 | `docs/guides/field/native-qual-workflow.md` | IF the request exceeds 1,048,576 pairs, THEN the adapter MUST reject the complete request. | Set the straight fixture Z spacing to 1e9. Expect length_error and no returned rows. | TEST | `engine/tests/qual.cpp` |
| SDK-056 | `docs/guides/field/native-qual-workflow.md` | WHERE the sheet lock is disabled, the Qual adapter MUST return the rows of the call without a lock. | Compare both calls on the straight fixture. Expect equal counts, nodes, coefficients and weights. | TEST | `engine/tests/qual.cpp` |
| SDK-057 | `docs/guides/field/native-qual-workflow.md` | WHERE the sheet lock is enabled, the Qual adapter MUST NOT return a curve that changes layer. | Trace the relay fixture. Expect a Z extent above 96 without the lock and below 16 for each locked curve. | TEST | `engine/tests/qual.cpp` |
| SDK-058 | `docs/guides/field/native-qual-workflow.md` | WHERE the sheet lock is enabled, the Qual adapter MUST NOT return a curve from one fibre family alone. | Trace the straight fixture with the lock. Expect zero curves, skipped seeds and zero normal coverage. | TEST | `engine/tests/qual.cpp` |
| SDK-059 | `docs/guides/field/native-qual-workflow.md` | WHERE the sheet lock is enabled, the Qual adapter MUST keep regular layers. | Trace the layered fixture. Expect no plane, drift or neighbour cut. Expect over 80 percent of the unlocked length with one normal per tracing cell and over 75 percent with the default lattice. | TEST | `engine/tests/qual.cpp` |
| SDK-060 | `docs/guides/field/native-qual-workflow.md` | The neighbour pass MUST cut only the curve that shifts against its neighbours. | Shift the middle of five parallel curves by 80 units. Expect one cut, four unchanged curves and no shifted stretch. | TEST | `engine/tests/qual.cpp` |
| SDK-061 | `docs/guides/field/native-qual-workflow.md` | IF a sheet lock option is outside its domain, THEN the Qual adapter MUST reject the request. | Set the shift to 0, the minimum points to 1, then the normal step to 0 and 9. Expect invalid_argument each time. | TEST | `engine/tests/qual.cpp` |
| SDK-062 | `docs/guides/field/native-qual-workflow.md` | The Qual adapter MUST return the same result for each worker count. | Trace the relay fixture and a fixture of 280 nodes on X with 1, 2, 3 and 8 workers, with and without the lock. Expect equal curves, counts and rows. | TEST | `engine/tests/qual.cpp` |
| SDK-063 | `docs/guides/field/native-qual-workflow.md` | IF the worker count is outside 1 to 64, THEN the Qual adapter MUST reject the request. | Request 0 and 65 workers. Expect invalid_argument each time. | TEST | `engine/tests/qual.cpp` |

## C-SDK-016 One-window inference and frozen prediction reuse

**Scope** The [native infer command](../guides/models/native-infer.md) dispatches a single calibrated CT window to a trusted external provider. The caller alone selects the executable.

**Inputs** Supply a native CT recipe, absolute provider path, local checkpoint, model, device and new destination. The provider receives C-order ZYX CT and writes the listed NPY outputs.

**Preconditions** Match the crop to the grid. Use uint8 for SD2. The generated recipe uses compatible CPU reconstruction settings.

**Postconditions** Successful publication returns `PREDICTED` and a recipe path. The recipe pins predictions and `PREDICTION.json` for later offline use.

**Invariants** The model, frame, calibration, shape, spacing and file digests bind the maps. These checks do not determine physical reconstruction accuracy.

**Failures** Missing providers, unsuccessful exits, incomplete inventories and invalid predictions prevent publication. Reconstruction rejects altered receipts.

**Effects** The child inherits the caller environment and permissions. The host stages the crop, runs the provider and publishes a new directory after validation.

**Implementation** `engine/src/workflow/inference.cpp`, `engine/src/workflow/pipeline.cpp`, `engine/include/wf/inference.hpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SDK-047 | `docs/guides/models/native-infer.md` | IF the caller omits the provider path, THEN the command MUST reject inference. | Run the calibrated fixture with a local checkpoint and no provider option. Expect a nonzero exit. | TEST | `tests/scripts/native-integration.sh` |
| SDK-048 | `docs/guides/models/native-infer.md` | IF the provider writes an unexpected file, THEN the command MUST refuse publication. | Run the extra-file provider fixture. Expect a nonzero exit and no frozen directory. | TEST | `tests/scripts/native-integration.sh` |
| SDK-049 | `docs/guides/models/native-infer.md` | The generated recipe MUST remain usable after removal of the inference dependencies. | After successful inference remove both files. Expect the offline run to report COMPLETE and verification to report global_converged. | TEST | `tests/scripts/native-integration.sh` |
| SDK-050 | `docs/guides/models/native-infer.md` | IF the prediction receipt digest changes, THEN the verifier MUST reject the run. | Append bytes to PREDICTION.json after offline verification. Expect the next verification to fail. | TEST | `tests/scripts/native-integration.sh` |

## C-SDK-017 Tiled inference and recovery

**Scope** The [native batch coordinator](../guides/models/native-infer-tiles.md) owns CT windows, borders, tile validation and publication. The caller selects the trusted executable as for single-window inference.

**Inputs** Supply local NPY or Zarr v2 CT, explicit geometry and `inference_tiles`. SD2 uses fixed 32³ cores with 40-node halos.

**Preconditions** Keep the executable, provider, model, checkpoint, recipe and input unchanged across retries. The batch limit is 16,384 windows.

**Postconditions** `PAUSED` reports retained progress. `PREDICTED` includes the preparation descriptor. Resident grids up to 22,369,621 nodes also receive a reconstruction recipe.

**Invariants** The host sends one ASCII P per staged crop. The worker replies with ASCII Y after closing the files. Winding tiles include the embedding.

**Failures** Malformed replies fail inference. The coordinator rechecks committed tile identities on retry. An out-of-range Qual grid requires explicit selection of any presence-only route.

**Effects** A private duplex socket connects host and worker. Windows share the provider process during an invocation. The coordinator retains tiles and publishes the complete directory after validation.

**Implementation** `engine/src/workflow/infer_tiles.cpp`, `engine/include/wf/infer_tiles.hpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SDK-051 | `docs/guides/models/native-infer-tiles.md` | WHEN a stopped batch resumes, the coordinator MUST verify the checkpoint identity. | Pause the two-tile fixture after one tile. Change the checkpoint and expect refusal. Restore it and expect PREDICTED with two tiles. | TEST | `engine/tests/infer_tiles.cpp` |
| SDK-052 | `docs/guides/models/native-infer-tiles.md` | WHEN a completed batch repeats, the coordinator MUST verify it without launching a model. | Repeat the completed two-tile call. Expect an identical result and an unchanged count of two provider starts. | TEST | `engine/tests/infer_tiles.cpp` |
| SDK-053 | `docs/guides/models/native-infer-tiles.md` | IF a selected Qual axis has fewer than four samples, THEN the coordinator MUST report AXIS_OUT_OF_RANGE. | Select the three-sample Z crop. Expect AXIS_OUT_OF_RANGE and separate primary and presence-only descriptors. | TEST | `engine/tests/infer_tiles.cpp` |

## C-SDK-018 Optional PyTorch provider and model evidence

**Scope** These criteria describe the [retired Python provider](../../providers/pytorch/README.md). Its interpreter, exception checks and seed apply only to that historical profile. The current C++ fixture cannot establish SDK-054 or SDK-055 for Python. See the [native streaming worker](../guides/field/native-networks.md). External batch inference requires a separate provider.

**Inputs** Supply an installed pinned model adapter, local checkpoint, explicit device and staged CT. Preprocessing, channel order, crop rules and precisions depend on the model.

**Preconditions** Use the trusted isolated interpreter and installed model dependencies. Keep the expected SHA-256 independent of the supplied checkpoint. Synthetic tests substitute pins only within their process.

**Postconditions** The provider creates C-order FP32 maps. Tiled Winding Surface also emits FP16 embeddings. Masks and fibre labels derived from predictions cannot serve as independent ground truth.

**Invariants** The CPU smoke fixture sets PyTorch seed 2. Synthetic checks cover file exchange and forward passes. They establish neither statistical reproducibility nor CPU and GPU parity.

**Failures** Missing or unpinned checkpoints stop loading. Unresolved model evidence includes training and validation provenance, independent test and holdout membership, ground truth, leakage controls and accuracy thresholds.

**Effects** The worker loads model weights and allocates host or device buffers. It writes maps in the private staging directory. It supplies no training or evaluation dataset.

**Implementation** `engine/src/nn/serve.cpp`, `apps/native/catalogue.json`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SDK-054 | `providers/pytorch/README.md` | BEFORE loading a checkpoint, the bundled provider MUST verify its pinned SHA-256. | For each supported model supply invalid bytes under the original pins. Expect a SHA-256 ValueError and an empty staging directory. | TEST | `engine/tests/native_inference_chain.cpp` |
| SDK-055 | `providers/pytorch/README.md` | IF the local checkpoint is absent, THEN the offline provider MUST NOT download weights. | Block network calls in the CPU smoke fixture. With each checkpoint absent expect FileNotFoundError and no download attempt. | TEST | `engine/tests/native_inference_chain.cpp` |

## C-SDK-019 Streamed fibre presence and tracing

**Scope** The [fibre stream](../guides/field/native-fibres.md) uses trusted workers. The default ridge tracer receives nodes. The `qual` tracer uses pooled probabilities in memory. With the source check it also reads the unpooled probabilities. `qual_lattice_curves` traces one block that already lies on the tracing lattice.

**Inputs** Use a rank-three uint8 [volume](../guides/field/native-fibres.md). Supply a C-order NPY file or a supported Zarr v2 or v3 array. Specify the sample pitch, stream options and optional ZYX selection. Supply one device for each worker.

**Preconditions** Use a trusted absolute provider path and a new output directory. Each selected axis has 4 to 16,777,216 samples. The window is a multiple of 64 and the border is even.

**Postconditions** `TRACED` reports `fibres.bin` and `fibres.json`. Fibre coordinates are XYZ sample indices of the source. The receipt records window counts, fibre totals, block counters and absent chunk reads. It reports worker exit, digests, times, unpooled map size and peak resident memory.

**Invariants** Cores step from the first selected sample. The last window of an axis ends at the last tracing cell and supplies only the cells that no earlier core holds. Borders beyond the selection mirror it about its edge sample. Each fibre point belongs to the block that owns its tracing cell. With the source check, blocks check the fibre family on the tracing lattice and on the unpooled probabilities.

**Failures** An invalid option, an existing output directory, a worker that does not start, a malformed reply and an unreadable Zarr chunk fail the run. A stop request returns `STOPPED`. A stopped or failed run leaves no receipt and cannot resume.

**Effects** One private duplex socket connects the host and each worker. Windows and pooled maps do not reach the disk. Reader and tracer threads run while the workers predict. No GPU run and no real scan support these statements.

**Implementation** `engine/src/workflow/fibre_stream.cpp`, `engine/include/wf/fibre_stream.hpp`, `engine/src/workflow/qual.cpp`, `engine/src/workflow/arrays_zarr.cpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SDK-064 | `docs/guides/field/native-fibres.md` | WHEN one trace block covers the selection, the fibre stream MUST return the curves of the direct lattice trace. | Stream the layered fixture from NPY with two workers and from Zarr with one, with and without the lock. Expect the curves of `qual_lattice_curves` on the directly pooled maps. | TEST | `engine/tests/fibre_stream.cpp` |
| SDK-065 | `docs/guides/field/native-fibres.md` | The fibre stream MUST mirror the selection about its edge sample in each window border. | Use the stand-in worker that predicts from samples one border lower. Expect the curves of the trace of the shifted, mirrored maps. | TEST | `engine/tests/fibre_stream.cpp` |
| SDK-066 | `docs/guides/field/native-fibres.md` | The fibre stream MUST NOT send an air window to a worker. | Stream the fixture of 72 windows with 12 windows of zeros. Expect 12 air windows and 60 predicted windows. | TEST | `engine/tests/fibre_stream.cpp` |
| SDK-067 | `docs/guides/field/native-fibres.md` | WHEN a selection starts at an offset, the fibre stream MUST report fibre coordinates as indices of the source. | Select ZYX 1, 2, 3 to 94, 127, 122, with the plain and with the shifted stand-in worker. Expect the curves of the direct trace of that crop at its source offset. On the whole fixture expect a mean distance below 0.2 samples from the fibre lanes and layers. | TEST | `engine/tests/fibre_stream.cpp` |
| SDK-068 | `docs/guides/field/native-fibres.md` | WHEN several trace blocks cover the selection, the fibre stream MUST write each fibre point once. | Stream with blocks of 32 cells and a halo of 16. Expect 12 blocks, 4 of them empty, and 85 to 102 percent of the single-block fibre length. Expect each point within 0.75 samples of the single-block trace and no repeated point. | TEST | `engine/tests/fibre_stream.cpp` |
| SDK-069 | `docs/guides/field/native-fibres.md` | IF a stream option is outside its domain, THEN the fibre stream MUST reject the request. | Supply an unknown key, a window of 100, a border of 15 and precision fp16. Supply a block of 400 with a halo of 128. Supply a relative provider, then an existing output directory. Expect a refusal each time. | TEST | `engine/tests/fibre_stream.cpp` |
| SDK-070 | `docs/guides/field/native-fibres.md` | IF a worker fails to start or returns a short reply, THEN the fibre stream MUST fail. | Start the stand-in worker in its failing mode, then in its short-reply mode. Expect a failure each time. | TEST | `engine/tests/fibre_stream.cpp` |
| SDK-071 | `docs/guides/field/native-fibres.md` | IF a stop request arrives, THEN the fibre stream MUST return STOPPED without a receipt. | Request a stop after 40 polls, then while a slow stand-in worker loads. Expect STOPPED, no `fibres.json` and no `fibres.bin` each time. | TEST | `engine/tests/fibre_stream.cpp` |
| SDK-073 | `docs/guides/field/native-fibres.md` | WHERE the source check is on, the fibre stream MUST check the family of each segment on the unpooled probabilities. | Stream the layered fixture with and without `source_check`. Expect the curves of `qual_lattice_curves` with and without the unpooled maps. Expect the held unpooled maps below half of their plain size. | TEST | `engine/tests/fibre_stream.cpp` |
| SDK-074 | `docs/guides/field/native-fibres.md` | The fibre stream MUST return fibres that do not depend on the run schedule. | Stream a selection of 448 by 64 by 64 samples in 56 blocks with one reader, one tracer and one device. Repeat with four readers, five tracers, batches of seven and three devices. Expect the same fibres. | TEST | `engine/tests/fibre_stream.cpp` |
| SDK-075 | `docs/guides/field/native-fibres.md` | The fibre stream MUST pass the sample pitch of each axis to the sheet lock in XYZ order. | Stream the layered fixture with a pitch of 8, 11 and 23. Expect the curves of the direct trace with that pitch. | TEST | `engine/tests/fibre_stream.cpp` |

## C-SDK-020 Ridge-graph fibre tracer

**Scope** The [ridge-graph tracer](../guides/field/native-ridge.md) measures fibre centres in each window and links them into chains. It is the default tracer of the fibre stream.

**Inputs** Supply ridge nodes with a position in samples, a unit direction, a unit sheet normal and a strength. The stream worker measures them from the two fibre probabilities.

**Preconditions** Node values are finite. The sample pitch of the three axes agrees within 5 percent. The window border holds at least 8 samples.

**Postconditions** `ridge_chains` returns the node indices of each chain of two or more nodes and, on request, a confidence for each node. The fibre stream writes the chains as fibres in source sample coordinates. It joins the parts of a chain across trace blocks. With nonempty `pair_lags_um`, the ridge tracer writes weighted pairs to `pairs.bin`.

**Invariants** A link exists only if both nodes pick each other. Each node has at most one link on each side. No link is longer than the reach. No step joins two chain ends.

**Failures** Invalid options and nonfinite nodes fail `ridge_chains`. A node reply that is malformed or too long fails the stream.

**Effects** The dense probabilities stay in the worker. The coordinator holds 40 bytes for each node. No GPU run and no real scan support these statements.

**Implementation** `engine/src/workflow/ridge.cpp`, `engine/include/wf/ridge.hpp`, `engine/src/workflow/fibre_stream.cpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SDK-076 | `docs/guides/field/native-ridge.md` | The ridge graph MUST link two nodes only if each node picks the other. | Supply four straight fibres, 1.5 samples apart along the normal and 2 samples apart laterally. Expect four chains, each with the nodes of one fibre in order. | TEST | `engine/tests/ridge.cpp` |
| SDK-077 | `docs/guides/field/native-ridge.md` | The ridge graph MUST NOT link nodes across a gap wider than the reach. | Remove three nodes from a straight fibre. Expect two chains. | TEST | `engine/tests/ridge.cpp` |
| SDK-078 | `docs/guides/field/native-ridge.md` | IF a link leaves the sheet plane, THEN the ridge graph MUST end the chain. | Shift half of a fibre by 0.5 samples along the normal, then turn the normal of half of a fibre by 0.5 radians. Expect two chains each time. Expect one chain for a slope of 0.05. | TEST | `engine/tests/ridge.cpp` |
| SDK-079 | `docs/guides/field/native-ridge.md` | The ridge graph MUST return chains that do not depend on the node order. | Shuffle the nodes of 24 fibres with gaps and reverse the sign of directions and normals. Expect the same chains. | TEST | `engine/tests/ridge.cpp` |
| SDK-080 | `docs/guides/field/native-ridge.md` | WHERE the tracer is `ridge`, the fibre stream MUST return the chains of the nodes that the workers measure. | Stream the layered fixture in one block with the node stand-in worker, with and without the lock. Expect the chains of `ridge_chains` on all nodes. Stream an offset selection. Expect each node at most once, on those chains. | TEST | `engine/tests/fibre_stream.cpp` |
| SDK-081 | `docs/guides/field/native-ridge.md` | IF the ridge tracer receives an unsupported recipe or an oversized node reply, THEN the fibre stream MUST fail. | Supply an unknown tracer, a border of 4 samples and a pitch of 8, 8 and 9. Use the stand-in worker that announces too many nodes. Expect a failure each time. | TEST | `engine/tests/fibre_stream.cpp` |
| SDK-082 | `providers/pytorch/README.md` | The stream worker MUST measure ridge nodes on the centre lines of separated fibre layers. | Measure a window of crossed synthetic layers with one contact zone. Expect each node within 0.2 samples of its lane and layer, with its direction and normal. Expect no node in the contact zone. | TEST | `engine/tests/native_inference_chain.cpp` |
| SDK-083 | `docs/guides/field/native-ridge.md` | The fibre stream MUST join the parts of a ridge chain across trace blocks. | Stream the layered fixture in 12 blocks of 32 cells with a halo of 16. Expect the fibres of one block, more than 20 joins and no open end. | TEST | `engine/tests/fibre_stream.cpp` |
| SDK-084 | `docs/guides/field/native-ridge.md` | WHERE the recipe has pair lags, the fibre stream MUST write same-fibre pairs for each lag. | Stream the layered fixture with lags of 100 and 250 micrometres in one block and in 12 blocks. Expect the same records. Expect both points of each pair on one chain, at least one lag apart, with a weight from 0 to 1. Expect no pair file for an empty list. | TEST | `engine/tests/fibre_stream.cpp` |
| SDK-085 | `docs/guides/field/native-ridge.md` | The ridge graph MUST report the least link confidence of each chain node. | Link a straight fibre. Expect a confidence of 1 at each node. Shift half of the fibre by 0.1 samples along the normal. Expect a confidence between 0.4 and 0.6 at the two nodes of the step and 1 elsewhere. | TEST | `engine/tests/ridge.cpp` |
| SDK-086 | `docs/guides/field/native-fibres.md` | IF the pair lags are invalid, THEN the fibre stream MUST fail. | Supply lags that do not rise, a lag below two samples and lags with the tracer `qual`. Expect a failure each time. | TEST | `engine/tests/fibre_stream.cpp` |

## C-SDK-021 Streamed whole-scroll winding-surface inference

**Scope** The [winding stream](../guides/field/native-winding.md) infers the winding-surface window grid of a scroll plan once for the whole scroll. Trusted workers reduce each window to field nodes. The host writes the tile archives and publishes one manifest with global tile signs.

**Inputs** Supply the scroll plan directory that holds `winding-surface/PLAN.json`, a rank-three uint8 CT source at the plan's level and the stream options. Use a local C-order NPY file or a supported local or cached remote Zarr v2 or v3 array. Supply one device for each worker.

**Preconditions** Use a trusted absolute provider path. Supply the binary SHA-256. Keep inputs, installed code and device settings immutable during a call. Use a private local plan directory. Every window lies inside the source and on the plan's field lattice.

**Postconditions** `READY` reports `winding-surface/winding_tiles.json`. The manifest identifies each tile, its origin, shape and sign, directly or through signed pages. It reports the synchronisation audit. In the default profile, SDK-087 binds each tile to its archive digest. Each record identifies the CT window, device and run. With `sparse_air: true`, an air tile has `air: true`, an empty digest and no archive. A receipt binds that identity to the ordered records and the signed manifest. The last rename publishes the manifest.

**Invariants** A window contains air if all samples equal the invalid value or none exceeds the air limit. The default worker returns zero prediction maps of the planned shape with feather weights. Sparse air windows bypass the worker. The host estimates signs from weighted overlaps. With positive total weight, the global sign favors outward radial flux about the probability-weighted XY centre. Local conflicts can remain. At zero weight the outward rule does not apply.

**Failures** An invalid option, a window outside the source, a worker that does not start and a malformed reply fail the run. A stop request returns `PAUSED`. Before publication, a rerun keeps each window whose record matches the run, CT and archive. After publication, a mismatch fails without replacing the grid.

**Effects** One private duplex socket connects the host and each worker. The stream does not publish CT windows or full-resolution maps. A remote source can cache input chunks on disk. Synchronisation holds two grid layers of tiles. Resident and disk grids skip tiles outside the grid and crop the rest. They use the stored gradients, feathers and signs without another synchronisation. No GPU run and no real scan support these statements.

**Implementation** `engine/src/workflow/winding_stream.cpp`, `engine/include/wf/winding_stream.hpp`, `engine/src/workflow/stream_worker.hpp`, `engine/src/workflow/winding_import.cpp`, `engine/src/workflow/observations.cpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SDK-087 | `docs/guides/field/native-winding.md` | The winding stream MUST publish one manifest tile for each plan window with the SHA-256 of its archive. | Stream 36 windows of the radial fixture with two workers. Expect 36 tiles, node shapes of 16 cubed and hashes that match the archives and the records. | TEST | `engine/tests/winding_stream.cpp` |
| SDK-088 | `docs/guides/field/native-winding.md` | The winding stream MUST NOT send a window of invalid samples to the model. | Stream the fixture with 9 windows of invalid samples. Expect 9 air windows. | TEST | `engine/tests/winding_stream.cpp` |
| SDK-089 | `docs/guides/field/native-winding.md` | The winding stream MUST assign each tile a sign that corrects reversed predictions for an outward phase gradient. | Use the stand-in worker that turns some windows over. Expect no frustrated edge and sign minus one exactly for the turned windows. | TEST | `engine/tests/winding_stream.cpp` |
| SDK-090 | `docs/guides/field/native-winding.md` | WHEN a run resumes, the winding stream MUST infer only the windows without a matching record. | Remove one archive, corrupt one record or change one window of CT. Expect one inferred window per case. Change the weights or script package. Expect all windows to run again. | TEST | `engine/tests/winding_stream.cpp` |
| SDK-128 | `docs/guides/field/native-winding.md` | WHEN a partial archive contains a nonfinite embedding, the stream MUST recompute the affected window. | Inject a NaN with a valid CRC in the last slot. Expect one inference and 35 reused windows. | TEST | `engine/tests/winding_stream.cpp` |
| SDK-091 | `docs/guides/field/native-winding.md` | IF options, provider paths or window bounds are invalid or a worker fails, THEN the winding stream MUST fail. | Test an invalid option, a relative provider path, a failed worker and a window outside the source. Use a wrong schema, an unknown key and a window at Z 90 of 96. Expect refusal in each case. | TEST | `engine/tests/winding_stream.cpp` |
| SDK-092 | `docs/guides/field/native-winding.md` | WHEN the published grid matches all inputs and the receipt, the winding stream MUST return READY without starting inference. | Disable the model worker and reopen the intact grid. Expect READY. A script can report its identity without loading a model. | TEST | `engine/tests/winding_stream.cpp` |
| SDK-093 | `docs/guides/field/native-winding.md` | WHEN importing a globally signed manifest, the resident grid MUST reproduce the full window grid's observations at shared nodes. | Observe a box of 20 by 18 by 22 nodes that cuts windows, then the node lattice of all windows. Expect the same mask and weights and targets within one part per million. | TEST | `engine/tests/winding_stream.cpp` |
| SDK-094 | `docs/guides/field/native-winding.md` | The resident field grid MUST apply the manifest's tile signs. | Observe the radial fixture with the published signs. Expect every supported target away from the axis to point outward. Add one sign to the list and expect a refusal. | TEST | `engine/tests/winding_stream.cpp` |
| SDK-120 | `docs/guides/field/native-winding.md` | IF a published winding grid fails identity or integrity checks, THEN the stream MUST refuse reuse. | Change the CT, plan, weights, host, provider, device, engine, archive, sign, receipt or script package independently. Expect refusal in each case. | TEST | `engine/tests/winding_stream.cpp` |
| SDK-129 | `docs/guides/field/native-winding.md` | The stream MUST reject inconsistent embedding widths in a completed grid. | Mix window layouts. Require rejection before reuse. | TEST | `engine/tests/winding_stream.cpp` |

## C-SDK-022 In-process workflow library

**Scope** The [workflow SDK](../ref/workflow-sdk.md) runs catalogue commands in process through `libsprezzatura`. The `mcp` server requires the executable. The CMake package `Sprezzatura` supplies the C and C++ interfaces.

**Inputs** Supply the command words as on the command line. See the [catalogue limits](../ref/commands.md#coverage-limits) for additional parser options.

**Preconditions** Use a library built from the same revision as the inputs and receipts. Run one command at a time in a process.

**Postconditions** `sz_run_v1` returns the exit code of the executable, the printed result and the failure text with its class.

**Invariants** The library installs no signal handler. Receipts bind the SHA-256 of the library.

**Failures** A null pointer returns `SZ_INVALID`. A second concurrent call returns `SZ_BUSY` and runs nothing. The `mcp` server fails as an input error.

**Effects** The call captures command output in a private stream. `sz_cancel_v1` requests a pause at the next checkpoint. No CUDA run supports these statements.

**Implementation** `apps/native/workflow.cpp`, `apps/native/main.cpp`, `apps/native/catalogue.json`, `apps/native/CMakeLists.txt`, `engine/include/sprezzatura/sprezzatura.h`, `engine/include/sprezzatura/sdk.hpp`, `engine/cmake/SprezzaturaConfig.cmake.in`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SDK-100 | `docs/ref/workflow-sdk.md` | The library MUST bind receipts to its own SHA-256. | Run doctor in process. Expect exit 0 and the digest of `sz_identity_v1` as the binary digest. | TEST | `engine/tests/sdk.cpp` |
| SDK-101 | `docs/ref/workflow-sdk.md` | The catalogue MUST list only commands that the library dispatches. | Run each catalogue command with an unknown option. Expect an input error from its own option parser each time. | TEST | `engine/tests/sdk.cpp` |
| SDK-102 | `docs/ref/workflow-sdk.md` | The library MUST reproduce the executable's response (result, exit code, failure class). | Run the demo, its status, an unknown command, the MCP server and a null argument. Expect COMPLETE twice, then exit 1 with an input error twice, then SZ_INVALID. | TEST | `engine/tests/sdk.cpp` |
| SDK-103 | `docs/ref/workflow-sdk.md` | WHILE a command runs, the library MUST refuse a second call. | Follow an open event log. Expect `SZ_BUSY` for a concurrent `doctor` call. | TEST | `engine/tests/sdk.cpp` |
| SDK-133 | `docs/ref/workflow-sdk.md` | WHEN the caller requests cancellation with `sz_cancel_v1`, the library MUST stop the active command at its next checkpoint. | Follow an open event log. Request cancellation. Expect exit 130. | TEST | `engine/tests/sdk.cpp` |
| SDK-121 | `docs/ref/workflow-sdk.md` | The workflow library MUST preserve host signal handlers during prepared solves. | Install handlers for SIGINT, SIGTERM and SIGPIPE. Check all three after a missing input, at the first event, after cancellation and after resumption. | TEST | `engine/tests/sdk.cpp` |
| SDK-122 | `docs/ref/workflow-sdk.md` | The SDK MUST preserve host signal handlers while a worker logs an assignment. | Install a SIGFPE handler. Check it during a direct assignment and a queued assignment. Verify both logs exist. | TEST | `engine/tests/sdk.cpp` |

## C-SDK-023 Python workflow commands

**Scope** `sprezzatura.workflow` and the generated `sprezzatura.commands` call `libsprezzatura` from Python with one typed function for each catalogue command.

**Inputs** Supply options as keyword arguments and a configuration as a path or a mapping. Set `SPREZZATURA_LIBRARY`.

**Preconditions** Keep `sprezzatura.commands` generated from the committed catalogue.

**Postconditions** Each call returns the exit code, the printed result and the failure text.

**Invariants** A mapping configuration is written once under a name derived from its content. Equal mappings give the same file.

**Failures** Exit code 1 raises `WorkflowError` unless `check` is false. A busy library raises `EngineError`. A flag with a value other than a boolean raises `TypeError`.

**Effects** The call runs in a helper thread. An interrupt in the caller requests a pause.

**Implementation** `python/sprezzatura/src/sprezzatura/workflow.py`, `python/sprezzatura/src/sprezzatura/commands.py`, `python/sprezzatura/generate_commands.py`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SDK-104 | `docs/ref/workflow-sdk.md` | The Python package MUST provide one function for each catalogue command with every option of that command. | Regenerate the module in check mode. Expect no change, a function per command and each option as a parameter that is required exactly when the catalogue requires it. | TEST | `python/sprezzatura/tests/sdk_commands_test.py` |
| SDK-105 | `docs/ref/workflow-sdk.md` | The Python package MUST run a mapping configuration as a file in the configuration directory. | Run the demo recipe as a mapping to the field stage, then resume and verify. Expect one configuration file equal to the mapping and a complete verified run. | TEST | `python/sprezzatura/tests/workflow_sdk.py` |

## C-SDK-024 Python bindings of the remaining host and CUDA functions

**Scope** The Python package binds `wf_robust_weights_v1`, `wf_last_error_v1`, `wf_cuda_get_identity_v1`, `wf_field_solve_cells_v1` and `wf_field_solve_cells_fp32_v1`.

**Inputs** Supply a field and CSR relation rows for robust weights. Supply a CUDA device for the identity. Supply cell points and row indices with CSR constraints for a cell solve.

**Preconditions** Cell solves and the identity need `WF_CUDA_LIBRARY`. Robust weights need `WF_SOLVER_LIBRARY`.

**Postconditions** `robust_weights` returns the effective weights and factors of each row. `cuda_identity` returns the device UUID, compute capability and versions.

**Invariants** The CSR rows remain the definition of each row of a cell solve.

**Failures** Invalid inputs raise `ValueError`. A cell description that differs from its CSR row fails the solve. A CPU device with cells raises `ValueError`.

**Effects** Robust weights perform no solve. No GPU run in the cloud container supports the CUDA statements.

**Implementation** `python/sprezzatura/src/sprezzatura/relations.py`, `python/sprezzatura/src/sprezzatura/field.py`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SDK-106 | `docs/ref/workflow-sdk.md` | The cell solve MUST return the field of the equivalent CSR solve. | Solve two rows as CSR and as cells in FP64 and FP32 on CUDA. Expect equal fields within 1e-5 and a refusal for wrong cell weights. Expect the identity of the device. | TEST | `python/sprezzatura/tests/cuda_field.py` |
| SDK-107 | `docs/ref/workflow-sdk.md` | The factors from `robust_weights` at the solved field MUST match the final Huber factors of the relation solve. | Evaluate the weights at the solved grouped Huber field. Compare factors with the solver at `rtol=1e-6`. Compare effective weights with ten times those factors at `rtol=1e-12`. Expect 0.1 for an absolute row ten deltas away. | TEST | `python/sprezzatura/tests/native_relations.py` |


## C-SDK-025 Native model worker

**Scope** The [native model worker](../guides/field/native-networks.md) `sprezzatura-nn` serves the fibre stream and the winding stream without Python. It reads the PyTorch checkpoint, runs the network and reduces the output on one device. It supports the pinned WSM v3 checkpoint and compatible legacy fixtures.

**Inputs** Supply the arguments of the stream protocol: the model name, the device, the checkpoint, the stage directory and the stream options.

**Preconditions** The checkpoint is an uncompressed `torch.save` archive. Its SHA-256 matches `SPREZZATURA_NN_CHECKPOINT_SHA256`. Retired digests are forbidden.

**Postconditions** Each reply has the layout of the PyTorch worker for the same request. WSM v3 and v2 fixtures have no `embedding` array. The worker writes its stage times to the stage directory when the stream closes.

**Invariants** The reader evaluates no pickled call. One set of kernels defines every operation for the CPU and the CUDA backend.

**Failures** An unreadable checkpoint, an unknown digest, an unsupported network, a non-finite output and a build without the named backend fail the worker.

**Effects** The worker writes only the timing file. One GPU ran the CUDA self-test and the published winding-surface v2 checkpoint in `fp32`. No timing supports a speed statement.

**Implementation** `engine/src/nn/serve.cpp`, `engine/src/nn/engine.hpp`, `engine/src/nn/pth.cpp`, `engine/src/nn/cpu.cpp`, `engine/src/nn/cuda.cu`, `engine/src/nn/qual.cpp`, `engine/src/nn/layers.cpp`, `engine/src/nn/backbone.cpp`, `engine/src/nn/surface.cpp`, `engine/src/workflow/fibre_stream.cpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SDK-108 | `docs/guides/field/native-fibres.md` | WHEN every worker writes its stage times, the fibre stream MUST report their sum in the receipt. | Stream with two stand-in workers that write stage times. Expect two workers and the summed seconds. Stream with a broken timing file. Expect no stage report. | TEST | `engine/tests/fibre_stream.cpp` |
| SDK-109 | `docs/guides/field/native-networks.md` | The checkpoint reader MUST give each selected tensor as float32 in C order. | Read a contiguous tensor and its transposed view from a written archive. Expect both value orders and the filter result. | TEST | `engine/tests/nn.cpp` |
| SDK-110 | `docs/guides/field/native-networks.md` | The checkpoint reader MUST NOT evaluate a pickled call. | Read an archive that holds a call of `os.system`. Expect no leaf for it. | TEST | `engine/tests/nn.cpp` |
| SDK-111 | `docs/guides/field/native-networks.md` | IF an archive is compressed, truncated or malformed, THEN the checkpoint reader MUST reject it. | Supply each case. Expect three refusals. | TEST | `engine/tests/nn.cpp` |
| SDK-112 | `docs/guides/field/native-networks.md` | The backend MUST compute each operation within the self-test limit of the CPU float32 reference. | Run the self-test on the CPU in both precisions and both layouts. The limit is 2e-4 of the largest value in `fp32` and 4e-2 in `bf16`. Expect 33 passes each. | TEST | `engine/src/nn/selftest.cpp` |
| SDK-113 | `docs/guides/field/native-networks.md` | The archive writer MUST store each array as an uncompressed NPY 1.0 member with an aligned header. | Write two arrays. Expect the member names, the header text and the data bytes. | TEST | `engine/tests/nn.cpp` |
| SDK-114 | `docs/guides/field/native-networks.md` | IF the SHA-256 of the checkpoint is not accepted, THEN the model worker MUST fail before it reads a request. | Inspect the digest checks of `fibres` and `winding` in the worker. | INSPECTION | `engine/src/nn/serve.cpp` |
| SDK-124 | `docs/guides/field/native-networks.md` | The separate CPU worker MUST reproduce the scientific outputs of the combined CLI package. | Run the synthetic CT fixture in both installations. Compare SHA-256 values of the pairs, field, OBJ and TIFF files. Require exact equality. | TEST | `tests/scripts/check-cpp-package.sh` |
| SDK-115 | `docs/guides/field/native-networks.md` | The backend MUST compute the surface model operations as their definitions state. | Supply inputs with known results in both precisions: an orientation tensor, a projection, means, bins, phase sums and pooled phasors. Expect each result. | TEST | `engine/tests/nn.cpp` |
| SDK-131 | `docs/guides/field/native-networks.md` | WHEN the operator pins WSM v3, the worker MUST select `zscore_nonzero` for each cube. | Check the identity, refusal of legacy scales and normalized values for padded, empty and constant cubes in both precisions. | TEST | `engine/tests/nn.cpp` |
| SDK-116 | `docs/guides/field/native-networks.md` | WHEN the checkpoint holds the winding-surface v2 model, the model worker MUST reply without an `embedding` array. | Inspect `Winding::maps` and `archive` in the worker. | INSPECTION | `engine/src/nn/serve.cpp` |
| SDK-130 | `docs/guides/field/native-networks.md` | The v2 worker MUST use the supplied complete averaged model. | Set different training and averaged biases. Check the output keys and the averaged prediction at 4,096 nodes. | TEST | `engine/tests/native_inference_chain.cpp` |
| SDK-125 | `docs/guides/field/native-networks.md` | IF an averaged v2 checkpoint is incomplete, THEN the worker MUST reject that checkpoint. | Supply a partial EMA alongside a complete training model. Expect failure. | TEST | `engine/tests/native_inference_chain.cpp` |
| SDK-117 | `docs/guides/field/native-networks.md` | WHEN the checkpoint holds the winding-surface v2 model, the model worker MUST fill each window with zeros to a cube. | Inspect `Winding::padded` and `Winding::pad` in the worker. | INSPECTION | `engine/src/nn/serve.cpp` |
| SDK-118 | `docs/guides/field/native-networks.md` | WHEN `--provider` is absent, the fibre stream MUST start the native model worker. | Inspect `model_worker` in the workflow program. | INSPECTION | `apps/native/workflow.cpp` |

## C-SDK-026 Native coarse buffers

**Scope** The [coarse adapter](../ref/sdk.md) exchanges the ordered Schwarz operator with the host solver.

**Inputs** Supply the grid shape, factor, canonical CSR buffers, factorization controls and a binary64 right-hand side.

**Preconditions** Use native byte order, contiguous one-dimensional buffers and the matching host library. Match the grid and factor at restore.

**Postconditions** The caller owns the exported arrays and the computed correction. The solver owns a copy of the imported operator.

**Invariants** Index buffers use unsigned integers of the host `size_t` width. Values use binary64. The native solver controls factorization and the step.

**Failures** The adapter rejects invalid sizes, layouts and effective index widths. Native checks reject invalid CSR entries.

**Effects** The export seals the matrix. The adapter writes no files.

**Implementation** `python/sprezzatura/src/sprezzatura/coarse.py`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| SDK-126 | `docs/ref/sdk.md` | The buffer adapter MUST solve a restored coarse system without Python scientific packages. | With site packages disabled, restore a two-row operator. Expect the solution (1, 2) at unit step. | TEST | `python/sprezzatura/tests/solver_binding.py` |
| SDK-127 | `docs/ref/sdk.md` | The buffer adapter MUST reproduce the existing array correction. | Compare correction bytes and step for direct and AMG solves. | TEST | `python/sprezzatura/tests/native_coarse.py` |
