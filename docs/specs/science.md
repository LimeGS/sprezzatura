# Numerical operators, field solvers and scientific evidence

The key words MUST, MUST NOT, SHOULD, SHOULD NOT and MAY are to be interpreted as described in BCP 14, RFC 2119 and RFC 8174, when they appear in uppercase.

Each requirement applies within its contract. Numerical examples use the named fixture and its units.
An exact identity describes the mathematical model. A tolerance bounds an observed difference.
Only a byte comparison checks bitwise identity. A repeated run tests determinism within the stated execution conditions.
A timing distribution describes the measured workload and host. None of these comparisons establishes physical accuracy.

## C-NUM-001 Grid operators and physical sampling

**Scope** The resident CPU operator supplies unanchored grid equations and trilinear stencils to field and constraint callers.

**Inputs** Use the [grid definitions](../ref/grid-operators.md) for axes, lengths and units. Pass binary64 arrays in C order. The optional mask contains one boolean per node.

**Preconditions** Use positive extents and nodal weights. Use valid flat pair indices and a nonnegative penalty. Interpolation needs at least two nodes per axis.

**Postconditions** The gradient and adjoint map between nodes and edges. Physical sampling returns a value or an explicit absence.

**Invariants** The grid has no periodic wrap. An axis of length one contributes no edges. A repeated pair contributes once per occurrence.

**Failures** Invalid shapes, signs or indices raise `std::invalid_argument` in C++. The [Python interface](../ref/grid.md) maps native validation failures to `EngineError`.

**Effects** The operator owns edge weights and pairs. Calls borrow inputs. Keep the operator alive while using its weight span.

**Implementation** `engine/src/solvers/grid.cpp`, `engine/include/wf/grid.hpp`, `engine/src/solvers/grid_binding.cpp`, `python/sprezzatura/src/sprezzatura/grid.py`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| NUM-001 | `docs/ref/grid-operators.md` | The grid gradient MUST order forward differences by axis (Z, Y, X), with ascending lower node indices per axis. | On the native ramp, check 46 entries with values 12, 4 and 1 at indices 0, 12 and 28 respectively. | TEST | `engine/tests/grid.cpp` |
| NUM-002 | `docs/ref/grid-operators.md` | The grid operator MUST include every nontrivial pair occurrence in the weighted Laplacian. | Apply the line operator with duplicate and self-pairs. Expect exactly [−11, −12, 23]. | TEST | `engine/tests/grid.cpp` |
| NUM-003 | `docs/ref/grid-operators.md` | IF a required corner lacks support, THEN the interpolator MUST return no value. | Mask one contributing corner of the cube. Reject the midpoint and retain the supported endpoint value 111. | TEST | `engine/tests/grid.cpp` |
| NUM-004 | `docs/ref/grid-operators.md` | The constraint stencil MUST preserve an exact unit coefficient sum on the binary64 lattice. | In the small-corner fixture, check the positive coefficient 2⁻⁵³ and the exact sum 1. | TEST | `engine/tests/grid.cpp` |

## C-NUM-002 Quadratic consensus and restriction

**Scope** The CPU consensus operator supplies full and conditional sparse equations to the field solver and SDK.

**Inputs** Provide [rows and groups](../ref/consensus.md) with finite coefficients, targets and nonnegative weights. Use group −1 for absolute rows. Restriction takes ordered local nodes and the previous global field.

**Preconditions** Supply one group per row or omit the vector in C++. For the C interface, follow the [buffer sizes](../../engine/include/wf/consensus.h).

**Postconditions** Products use the weighted group projection. Restriction shifts each target by its exterior contribution and returns an independent operator.

**Invariants** Absolute rows have zero offset. Zero-mass groups use zero mean. Sparse group labels do not imply contiguous identifiers.

**Failures** C creation or restriction returns a null handle on error. After a failed evaluation, use only the error message.

**Effects** The operator copies its rows. Immutable handles support concurrent reads. Release each handle once after all readers return.

**Implementation** `engine/src/solvers/consensus.cpp`, `engine/src/solvers/consensus_binding.cpp`, `engine/include/wf/consensus.h`, `python/sprezzatura/src/sprezzatura/consensus.py`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| NUM-005 | `docs/ref/consensus.md` | The consensus operator MUST eliminate one weighted mean per positive-mass group. | On the dyadic fixture, compare every matrix column, right-hand side and energy exactly with the independent pair expansion. | TEST | `python/sprezzatura/tests/native_grid.py` |
| NUM-006 | `engine/include/wf/consensus.hpp` | WHEN a caller restricts the operator, the restriction MUST retain exterior-only observations in group means. | For both exterior fields, compare the restricted equations exactly with the dense calculation that includes every group member. | TEST | `python/sprezzatura/tests/native_grid.py` |

## C-NUM-003 Resident CPU field solve

**Scope** The [field ABI](../../engine/include/wf/field.h) solves one declared system with preconditioned conjugate gradients (PCG). The caller supplies the gauge.

**Inputs** Supply contiguous disjoint buffers, device −1, positive spacing, positive nodal weights and the [field data](../ref/field-cpu.md). A null initial field starts free nodes at zero.

**Preconditions** Keep inputs alive until return. Supply output capacity in doubles and 256 bytes for a non-null error buffer. Use a valid gauge and a supported [preconditioner](../explanation/field-preconditioners.md).

**Postconditions** Status zero supplies a binary64 field and a report, including after budget exhaustion. Check convergence separately. Certification also requires the accuracy decision.

**Invariants** For ordinary PCG, the residual threshold is `rtol × scale`. The scale is the reduced right-hand side norm or one for zero. Certification can tighten this threshold.

**Failures** Invalid input, allocation failure and numerical breakdown return nonzero. Discard all numerical outputs on failure. Unsupported masks fail explicitly.

**Effects** Each call allocates resident workspace. The mixed-precision solver retains a binary64 validation operator. Calls create no durable iteration state.

**Implementation** `engine/src/solvers/field.cpp`, `engine/src/solvers/field_system.cpp`, `engine/src/solvers/field_fp32.hpp`, `engine/src/solvers/field_preconditioners.cpp`, `engine/src/solvers/accuracy.hpp`, `engine/include/wf/field.h`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| NUM-007 | `engine/include/wf/field.h` | The field solver MUST preserve all declared hard values exactly. | Run the coupled system with budgets 0, 1 and 2. Expect values 2 and −1 at the two fixed nodes for every budget. | TEST | `engine/tests/field.cpp` |
| NUM-008 | `docs/ref/field-cpu.md` | The ordinary PCG solver MUST decide convergence from a fresh free residual against the original system. | For the large initial iterate that loses residual information, expect residual 1 after one step and convergence after two. | TEST | `engine/tests/field.cpp` |
| NUM-009 | `engine/include/wf/field.h` | The mixed-precision solver MUST evaluate convergence in binary64. | On the rounded two-node case, exhaust three steps with residual 2⁻²⁸ and a false convergence flag. | TEST | `engine/tests/field.cpp` |
| NUM-010 | `engine/include/wf/field.h` | IF the spectral policy excludes the fixed mask, THEN the solver MUST reject that request. | Present the partial mask to the spectral entry point. Require nonzero status. The AMG control completes on that mask. | TEST | `engine/tests/field.cpp` |
| NUM-011 | `docs/ref/field-cpu.md` | The certified solver MUST require both acceptance conditions (residual convergence, error bound within `field_atol`). | At tolerance 0.01, reject the field with zero reported PCG residual and bound at least 1. Accept the ramp with error bound at most 0.01. | TEST | `engine/tests/field.cpp` |

## C-NUM-004 CUDA field solve and worker replay

**Scope** The optional CUDA library solves one resident PCG problem per call with Jacobi or FP64 geometric preconditioning. The host block engine can schedule independent solves on several devices.

**Inputs** Use the [field ABI](../../engine/include/wf/field.h) with an explicit visible ordinal. Select FP64 or mixed FP32. Use the [hardware procedure](../ref/field-cuda.md) for library selection and device checks.

**Preconditions** The operator and vectors fit on the selected device. Use matching libraries, driver and supported hardware. Worker replay comparisons need matching devices.

**Postconditions** The caller receives a host FP64 field and a convergence report. A completed local solve establishes no global convergence result.

**Invariants** A fresh FP64 residual decides convergence in both modes. Repeatability applies to fixed inputs, binary, device and runtime. CPU reductions can use a different order.

**Failures** Device selection, allocation and kernel errors fail the call. The SDK reports a failed native request to the caller.

**Effects** CUDA allocates device workspace and transfers data. The host coordinator publishes block checkpoints. A build or CPU run supplies no CUDA execution evidence.

**Implementation** `engine/backends/cuda/field.cu`, `engine/backends/cuda/geometric.cuh`, `engine/src/solvers/field_cells.hpp`, `engine/include/wf/field.h`, `engine/include/wf/field_cells.h`, `python/sprezzatura/src/sprezzatura/field.py`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| NUM-012 | `docs/ref/field-cuda.md` | IF the requested CUDA device is unavailable, THEN the SDK MUST fail the solve without CPU fallback. | On a CUDA host, request the invalid ordinal in the hardware check. Expect an SDK error. | TEST | `python/sprezzatura/tests/cuda_field.py` |
| NUM-013 | `docs/ref/field-cuda.md` | The CUDA solver MUST decide convergence from the original binary64 free residual. | On one GPU, match the dense decision at budgets 0, 1 and 500 in each precision. Compare norms with relative and absolute tolerances 2e-13. | TEST | `python/sprezzatura/tests/cuda_field.py` |
| NUM-014 | `docs/ref/field-cuda.md` | The replay check MUST exercise both selected devices. | Run the native GPU campaign on two matching GPUs. Require evidence of work on each device. | TEST | `engine/tests/sweeps.cpp` |
| NUM-040 | `docs/ref/field-cuda.md` | The replay check MUST compare the two-device final field with the single-device final field. | Run the native GPU campaign on two matching GPUs. Require matching replay metadata within each configuration. Compare final field hashes across device counts for equality. | TEST | `engine/tests/sweeps.cpp` |
| NUM-037 | `engine/include/wf/field_cells.h` | The CUDA solver MUST reject a cell row description that differs from the CSR rows of its input. | Pack the chained fixture without a device. Change one weight by one unit in the last place. Then move one cell, share one point, remove one first point and add one unused point. Then add one group and place one cell outside the grid. Require a failure for each change. | TEST | `engine/tests/field_cells.cpp` |
| NUM-038 | `docs/ref/field-cuda.md` | The cell row kernels MUST reproduce the normal product of the described CSR rows. | Run the kernel arithmetic on the host for 64 described rows. Compare with the CSR product. Require a maximum difference of at most 1e-13 of the largest entry in FP64 and 2e-5 in FP32. | TEST | `engine/tests/field_cells.cpp` |
| NUM-039 | `docs/ref/field-cuda.md` | WHEN the caller supplies cell rows, the CUDA solver MUST decide convergence from the binary64 CSR rows on the host. | On one GPU, solve the chained fixture through the cell row entry points at budgets 0, 1 and 5000 in each precision. Recompute the free residual of the CSR rows on the host. Compare the reported norm with relative and absolute tolerances 2e-13. Require equal repeated results. | TEST | `engine/tests/field_cells.cpp` |

## C-NUM-005 C++ field workflow

**Scope** The [C++ workflow](../ref/native-solve.md) constructs equations for resident PCG, Schwarz or relations solves and independently checks saved fields.

**Inputs** Supply observations, geometry, options and optional [constraints](../../engine/include/wf/solve.hpp). The [option declarations](../../engine/include/wf/workflow.hpp) define defaults.

**Preconditions** Match nodal shapes and use binary support. Encode confidence in positive weights. Select a compatible method, device, precision and preconditioner.

**Postconditions** A solve returns its field, iteration count, residual scale and convergence decision. Verification evaluates the supplied field with the original objective.

**Invariants** Hard values remain exact. The workflow supplies a zero gauge for translation-invariant quadratic problems. Relations selects each frozen system's gauge independently.

**Failures** Invalid profiles, invalid arrays and backend failures raise exceptions. A finite iteration budget can return an unconverged field. Verify the saved result before reuse.

**Effects** Calls borrow input arrays. Verification runs on the host without advancing the iterate. Preparing rows creates a separate quadratic input file.

**Implementation** `engine/src/workflow/solve.cpp`, `engine/include/wf/solve.hpp`, `engine/src/solvers/schwarz.cpp`, `engine/src/solvers/relations.cpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| NUM-015 | `docs/ref/native-solve.md` | IF multiple Schwarz tiles have zero halo, THEN the workflow MUST reject the configuration. | Run the multiblock case in the Schwarz fixture with halo zero. Expect an exception identifying the halo. | TEST | `engine/tests/solve.cpp` |
| NUM-016 | `docs/ref/native-solve.md` | WHERE relations uses profiled Huber loss, the verifier MUST evaluate the original profiled score. | With the two-node Huber fixture, accept the solution near 3 with scale 3. Reject that field under the quadratic check. | TEST | `engine/tests/solve.cpp` |
| NUM-017 | `docs/ref/native-solve.md` | WHERE `field_atol` is positive, the verifier MUST reject fields whose error bound exceeds that tolerance. | Add 1e-6 to the certified pair solution. At `field_atol=1e-8`, expect rejection despite the passing residual. | TEST | `engine/tests/solve.cpp` |
| NUM-018 | `engine/include/wf/solve.hpp` | The prepared row writer MUST NOT replace an existing file. | Prepare the line fixture twice at one path. Require a publication error and unchanged first-file bytes. | TEST | `engine/tests/solve.cpp` |

## C-NUM-006 Block scheduling and guarded updates

**Scope** The host coordinator plans [persistent sweeps](../ref/field-dispatch.md), evaluates local proposals and orders publication.

**Inputs** Provide ZYX boxes with exclusive upper bounds, a stable visitor table and [synchronous events](../../engine/include/wf/plan.h). Supply the [energy guard](../../engine/include/wf/energy.h) with original rows and exterior values.

**Preconditions** Use one traversal writer. Preserve provider buffers for the declared call lifetime. Serialize mutations of [coarse operators](../../engine/include/wf/coarse.h).

**Postconditions** A prepared job has a correction stamp. A refresh rebuilds its rows after conflicting work retires. A guarded update evaluates the decoded proposal.

**Invariants** The coordinator reduces coarse contributions in block order. Staging the next cursor does not advance durable progress.

**Failures** The plan returns 0 for completion, 1 for failure and 2 for requested stop. Join outstanding jobs even after a stop or error. Discard failed mutable coarse handles.

**Effects** Workers consume immutable snapshots in the coarse pass. The caller owns scratch storage. Only a published checkpoint changes the restart position.

**Implementation** `engine/src/solvers/plan.cpp`, `engine/src/solvers/blocks.cpp`, `engine/src/solvers/coarse.cpp`, `engine/src/solvers/energy.cpp`, `engine/src/solvers/restrict.cpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| NUM-019 | `engine/include/wf/plan.h` | The coordinator MUST NOT publish a block outside its commit event. | Raise a provider exception before the first submission. Check the propagated exception, empty checkpoint chunks and next block 0. | TEST | `python/sprezzatura/tests/native_plan.py` |
| NUM-020 | `engine/include/wf/energy.h` | IF the energy bound is infinite, THEN the guard MUST NOT authorize the proposed move. | Use the maximum binary64 target in the two-node fixture. Expect an unavailable upper bound and retention of the feasible core. | TEST | `python/sprezzatura/tests/native_energy.py` |
| NUM-021 | `engine/include/wf/coarse.h` | The coarse coordinator MUST reduce worker contributions in original block order. | Compare the ordered reduction fixture across worker counts and restart. Require identical resumed and uninterrupted snapshots. | TEST | `python/sprezzatura/tests/native_coarse.py` |

## C-NUM-007 Saved-field residual verification

**Scope** The host checks the [saved block field](../ref/field-dispatch.md#check-the-saved-field) independently of local solver reports.

**Inputs** Use the original gradients, weights, spacing, anchors, stencil slots and decoded values. The reference keeps fixed values and sets free nodes to zero.

**Preconditions** The [exact interface](../../engine/include/wf/exact.h) accepts up to 4,096 nodes and 8,192 slots. For streaming checks, visit each owned box once with its halo.

**Postconditions** The exact check compares squared free norms using the binary input values. The streaming ABI reports a nominal ratio separately from the outward interval certificate.

**Invariants** An exactly zero reference in the exact test requires zero residual. The exact C report uses NaN for its relative residual. The Python wrapper displays `None`. With zero reference, the separate streaming C report uses 0 for zero residual and −1 otherwise. The PCG scale convention belongs to C-NUM-003.

**Failures** Discard the exact report after a nonzero status. An inconclusive interval leaves global convergence unconfirmed.

**Effects** Exact checks borrow host arrays for one call. In the [streaming ABI](../../engine/include/wf/global.h), only the add operation advances traversal.

**Implementation** `engine/src/solvers/exact.cpp`, `engine/src/solvers/global.cpp`, `engine/src/solvers/energy.cpp`, `engine/include/wf/exact.h`, `engine/include/wf/global.h`, `python/sprezzatura/src/sprezzatura/exact.py`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| NUM-022 | `docs/ref/field-dispatch.md` | The small-grid verifier MUST compare the free residual using exact arithmetic on binary inputs. | With unit target and tolerance 0.5, accept the value 0.5 and reject the next representable value toward zero. | TEST | `python/sprezzatura/tests/native_exact.py` |
| NUM-023 | `engine/include/wf/exact.h` | WHEN the exact reference norm is zero, the verifier MUST report NaN for the relative residual. | Inspect the zero-reference branch. Require a quiet NaN in the C report before any Python display conversion. | INSPECTION | `engine/src/solvers/exact.cpp` |

## C-NUM-008 File-backed stencil conversion

**Scope** The native workflow validates a constraint NPZ archive, converts it to `WFROWS1` rows for resident or paged solves, and streams original coalesced observations during verification.

**Inputs** Use the six numeric NPY members (plus optional `indptr_v1` for CSR) and the [archive limits](../explanation/prepared-spill.md). Choose row spill explicitly in `sprezzatura-native-v1`. Sparse group identifiers can exceed the node count.

**Preconditions** Keep the source stable through validation and encoding. Supply writable scratch storage for unpacked NPZ members, `WFROWS1` staging and native paged files.

**Postconditions** Positive plain rows precede group contrasts. Group order follows the first positive source member. Streamed verification uses original coalesced rows.

**Invariants** Each selected group of k positive members costs k(k − 1)/2 potential rows. Output row width caps apply after column cancellation.

**Failures** Unsupported types, duplicate names, malformed lengths and excess budgets reject conversion. Resolve input or capacity errors before retrying.

**Effects** Unlinked scratch files hold unpacked NPZ members and paged verification buffers in spill mode.

**Implementation** `engine/src/workflow/arrays.cpp`, `engine/src/workflow/solve.cpp`, `engine/src/workflow/sweep_archive.hpp`, `engine/src/workflow/stream_verify.cpp`, `engine/src/solvers/prepared.cpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| NUM-024 | `docs/explanation/prepared-spill.md` | IF a group exceeds the row budget, THEN the converter MUST reject it before enumerating pairs. | Present a 514-member positive group to resident `prepare_rows` (131,841 contrast rows). Expect a group row budget rejection and no published file. | TEST | `engine/tests/solve.cpp` |
| NUM-025 | `docs/explanation/prepared-spill.md` | The converter MUST apply the output width limit after coefficient cancellation. | In spilled `prepare_rows` with two 36,000-slot grouped rows, accept 60,000 surviving terms after cancellation and reject 66,000 surviving terms with `prepared stencil too wide`. | TEST | `engine/tests/solve.cpp` |
| NUM-026 | `docs/explanation/prepared-spill.md` | The spill verifier MUST evaluate the original coalesced observations independently of the expanded contrasts. | Verify a `stencils.npz` with coalesced slots, a zero-weight row and a sparse group label in resident and spilled `verify_streamed` without `problem.rows`, matching resident `verify_field`. | TEST | `engine/tests/stream_verify.cpp` |

## C-NUM-009 Rational CPU oracle

**Scope** The [rational oracle](../explanation/oracle.md) checks full-support CPU Jacobi PCG fixtures independently of either implementation.

**Inputs** Use the frozen ramp, coupled and constant cases with their manifests. Each grid has 12 nodes. Use the native oracle without a historical reference environment.

**Preconditions** Keep inputs read-only. Select each implementation explicitly. A fixture check alone produces no solver evidence.

**Postconditions** Each comparison checks the complete field, declared anchors and reduced residual. The native comparison also checks the energy receipt and checkpoint.

**Invariants** Rational elimination fixes the reference. Absolute field tolerance depends on the inverse matrix norm. The relative field tolerance is zero.

**Failures** A comparison failure exits nonzero. Investigate the discrepancy against the frozen inputs before changing any reference.

**Effects** Native sessions use temporary workspaces. The tool reports results without preserving the checkpoints.

**Implementation** `tools/oracles/oracle.cpp`, `tools/oracles/exact.cpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| NUM-027 | `docs/explanation/oracle.md` | The oracle MUST enforce the normalized residual limit independently of the pointwise field tolerance. | Displace node [0, 1, 1] by half the field tolerance in the regression fixture. Expect zero out-of-range nodes and a failed comparison. | TEST | `tools/oracles/oracle_test.cpp` |
| NUM-028 | `docs/explanation/oracle.md` | The native oracle MUST compare resumed checkpoint bytes with uninterrupted checkpoint bytes for each nonconstant fixture (ramp, coupled). | Run the native comparison on ramp and coupled. Require identical checkpoints for budgets 1 plus 99 and 100. | DEMONSTRATION | `tools/oracles/oracle.cpp` |

## C-NUM-010 Exact-minimum witnesses

**Scope** The [witness checks](../explanation/certificate.md) validate five declared quadratic fixtures with the native certificate test, Lean owner proofs and the pinned Lean proof library.

**Inputs** Use the fixture declarations, original operands, optional seed, expected trajectories and a native executable with seed support.

**Preconditions** Use the pinned Lean toolchain for the proof build and the native executable under test. Check the published declarations and ownership partition against the concrete fixture.

**Postconditions** The native checker validates decoded fields, trajectories, receipts and proof bundles. Lean independently certifies each decoded witness field as an exact minimum; a unit perturbation of the final value fails the owner proof.

**Invariants** An imported seed changes the initial iterate. The original objective and the zero-free reference remain fixed.

**Failures** A changed objective or rewind fails without changing the journal. A malformed bundle or mismatched Lean declaration fails the checker. A perturbed witness field fails the owner proof.

**Effects** The test executes native sessions, generates temporary Lean proof files and creates temporary workspaces. Keep the campaign summary with the native executable hash.

**Implementation** `tools/qualification/native_certificate.cpp`, `tests/unit/native_certificate_test.cpp`, `components/core/lean-verification/WindingPilot/Owned.lean`, `components/core/lean-verification/WindingPilot/Optimality.lean`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| NUM-029 | `docs/explanation/certificate.md` | The campaign MUST require ten accepted fields across the five fixtures. | Run the certificate test with a native executable and the pinned Lean toolchain. Check all fixture witnesses, decoded sessions, receipts, journals and successful Lean owner proofs. | TEST | `tests/unit/native_certificate_test.cpp` |
| NUM-030 | `docs/explanation/certificate.md` | The campaign MUST reject each of the ten field perturbations. | For each of ten sessions, increase the final entry by one. Require a failed owner proof in each case. | TEST | `tests/unit/native_certificate_test.cpp` |
| NUM-041 | `docs/explanation/certificate.md` | The campaign MUST reject malformed witness bundles. | Mutate bundle members, owner partitions, hashes and declared rows. Require rejection for each mutation. | TEST | `tests/unit/native_certificate_test.cpp` |
| NUM-031 | `docs/explanation/certificate.md` | AFTER a lost commit event, the recovery run MUST reproduce the uninterrupted journal bytes. | Retry each committed cursor and compare all generation payloads and current pointers with continuous replay. Require byte equality. | TEST | `tests/unit/native_certificate_test.cpp` |

## C-NUM-011 Tile merge and initialization experiment

**Scope** Two [CPU tile checks](../explanation/tiles.md) assess reader compatibility and the effect of tile initialization on a synthetic Schwarz solve.

**Inputs** The merge oracle uses two overlapping tiles and a shared polarity prior. The initialization experiment uses full 5 × 5 × 48 observations.

**Preconditions** Use separate reference and candidate environments for the reader comparison. Use an unused workspace for the initialization experiment. Retain each seed for decoding.

**Postconditions** The merge oracle reports a JSON comparison. The initialization experiment reports numerical status independently of paired timing.

**Invariants** Both initialization arms solve the same physical objective. The correction problems have distinct hashes. Both arms normalize by the zero-start residual norm.

**Failures** A changed merge payload fails comparison. A failed numerical run stops the initialization campaign and retains the failed sample.

**Effects** The reader check uses temporary files. The experiment writes per-arm checkpoints, measured samples, restart audits and a report.

**Implementation** `tools/oracles/tiles_oracle.cpp`, `tools/oracles/tile_checks.hpp`, `benchmarks/tiles_e2.cpp`, `benchmarks/tiles_e2.hpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| NUM-032 | `docs/explanation/tiles.md` | The merge comparison MUST preserve each declared support mask (stored, observed). | With the two-tile fixture, require the exact masks for 10,368 stored nodes and 10,367 observed nodes in each environment. | DEMONSTRATION | `tools/oracles/tiles_oracle.cpp` |
| NUM-033 | `docs/explanation/tiles.md` | The merge MUST NOT assert global convergence from tile compatibility. | Inspect both merge receipts for a false global convergence flag on the synthetic scroll. | DEMONSTRATION | `tools/oracles/tiles_oracle.cpp` |
| NUM-034 | `docs/explanation/tiles.md` | The initialization experiment MUST check each final field against the independent cosine solution. | For each arm, require a maximum absolute error of at most 1e-8 turn and exact readback of the published array. | DEMONSTRATION | `benchmarks/tiles_e2.cpp` |

## C-NUM-012 Paired CPU timing

**Scope** The [paired protocol](../migration/benchmarks.md) screens a single declared CPU workload. The ramp pilot measures process-level time to a verified result.

**Inputs** Freeze the case, revisions, executable hashes, host, environment, sample counts, timing boundaries, order seed and verifier. Use trusted executables on an isolated host.

**Preconditions** Use balanced pairs and distinct output paths. Preserve the frozen lock and original sample logs.

**Postconditions** Reports separate failures from inconclusive timing and a passing screen. The protocol defines ratios, bootstrap intervals and decision thresholds.

**Invariants** Each timed pair compares the same workload. Failed attempts stay in the record. A passing screen never changes a production default.

**Failures** Invalid locks, changed inputs or inconsistent sample identities prevent a valid comparison. A failed quality check invalidates the timing claim.

**Effects** Runs start child processes and write artifacts. Pre-run hashing can warm filesystem caches. The results describe only the measured host and case.

**Implementation** `benchmarks/paired.cpp`, `benchmarks/paired.hpp`, `benchmarks/bench.hpp`, `benchmarks/coarse.cpp`, `tools/oracles/exact.cpp`, `benchmarks/row_storage.cpp`

| ID | Source | Statement | Acceptance | Method | Check |
| --- | --- | --- | --- | --- | --- |
| NUM-035 | `docs/migration/benchmarks.md` | IF a warm-up fails, THEN the paired timing screen MUST report failure. | After the simulated timing regression, set the first warm-up status to `FAIL`. Expect status `FAIL`. | TEST | `tests/unit/bench_paired_test.cpp` |
| NUM-036 | `docs/migration/benchmarks.md` | The timing screen MUST NOT promote a candidate automatically. | For ten measured pairs with reference time 10 and candidate time 5, expect `PASS` with `promoted` false. | TEST | `tests/unit/bench_paired_test.cpp` |
