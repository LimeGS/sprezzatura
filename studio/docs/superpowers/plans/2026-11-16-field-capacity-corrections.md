# Post-import field capacity corrections Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans for native execution, or superpowers:subagent-driven-development if the user chooses delegation. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove the three proven capacity blockers and safely resume the existing 175A run through `until=field` without losing retained work.

**Architecture:** Build an isolated candidate from the hash-matched deployed CLI/Core, not the inactive monitoring candidate. Allocate export/catalog storage from remaining aggregate workspace capacity, retaining conservative SQLite rollback-journal accounting. Build restrictions in bounded batches with the existing `StencilConstraints` and `combine_constraints`; use narrow hash-bound admission only after completed import and process exit.

**Tech Stack:** Existing Python 3.11/3.12, NumPy, SciPy, Torch CUDA, SQLite, pytest and Studio API/MCP; no new dependencies.

**Spec:** `docs/superpowers/specs/2026-11-16-field-capacity-corrections.md`

## Global Constraints

- Preserve ROI `[4249,8498,0,9363,0,9363]`, original AFV, 64 crops, sealed inputs, CT binding, support and all fibre/pair geometry.
- Preserve float64, `rtol=1e-6`, `maxiter=2000`, `sweeps=4`, `field_chunk=64`, halo2, `nonconvergence_policy=fail`, `until=field` and the exact selected GPU UUID.
- Preserve `bounded_bytes=12884901888`, `reserve_bytes=1073741824`; retain aggregate disk, journal, host-memory and GPU safeguards.
- No geometry replay, silent CPU fallback, API/worker restart, monitoring-runtime activation, commits or cleanup of unrelated work.
- All production run actions go through Studio; source replacement alone is not activation.
- Treat numerical nonconvergence as a distinct outcome, never as a capacity success or permission to relax science.

## Review Focus

- Partial AFV export at the handoff: retain committed rows and reject changed source/payload on resume (Tasks 1, 3).
- Disk exhaustion mid-transaction: include old retained files, rollback journal, atomic metadata and future field storage; roll back without publishing completion (Task 1).
- More than 65,536 rows, including cross-block endpoints: no loss, reordered rows, stale exterior targets or batch-boundary changes (Task 2).
- Missed import boundary or existing field work: do not force admission; stop and inspect rather than discard work (Tasks 3, 4).
- Shared GPU/cgroup memory and numerical failure: actual dense-block qualification, no CPU fallback and no false `FIELD_READY` (Tasks 2, 4).

## Workspace and source map

Use `using-git-worktrees` before execution. Keep the parent dirty tree unchanged.
The scientific candidate goes under `.superpowers/sdd/2026-11-16-field-capacity/`:

- CLI baseline: `.superpowers/sdd/2026-11-15-runtime-progress/baseline-cli/` (107 Python files).
- Core baseline: `.superpowers/sdd/2026-11-15-afv-numba-cache/core/src/` (23 Python files).
- Reuse test fixtures from `.superpowers/sdd/2026-11-15-runtime-progress/cli/tests/`, but override pytest `pythonpath` explicitly to the new candidate.
- Change CLI `util.py`, `exports.py`, `bounded_constraints.py`, `field.py`, `workflow.py`, `implementation_transition.py` only as necessary. Keep Core byte-identical if its existing composition API suffices.
- Add focused candidate tests for workspace capacity and dense restrictions; extend export, transition and workflow regressions. Keep an implementation ledger and test/evidence logs in the candidate directory.
- Existing callers: workflow → exporter; field → pair builder/provider; solver and global verifier → provider; workflow resume → transition admission. Direct/export tests and nonbounded callers retain their existing API/default behavior.

## Task 1: Shared remaining-workspace storage allocation

**Files:** candidate CLI `util.py`, `exports.py`, `workflow.py`, `field.py`, `bounded_constraints.py`; candidate `tests/test_workspace_capacity.py`, `tests/test_exports.py`, `tests/test_bounded_constraints.py`.

**Interfaces:** Keep `sqlite_quota(db, quota_bytes)` and its full-journal reservation. Add `workspace_quota(root, quota_bytes, *, replacing, keep_bytes=0) -> int` to account regular retained files and return capacity for the named mutable product, rejecting unsafe paths/symlinks or insufficient space. Add keyword-only `reserve_bytes=0` to `export_afv`; preserve unbounded defaults. Reserve the unchanged field-store allowance (`bounded_bytes//8`) while building the export and pair catalog.

- [ ] Write RED tests: unrelated retained products reduce the available quota; a resumed target is counted exactly once; symlinks/escapes and exhausted budgets fail before writes.
- [ ] Reproduce scaled old-fraction failures with complete export/catalog data that fit the aggregate cap, including source annotations/indexes; verify every fibre and pair is present.
- [ ] Run the new tests against the baseline and retain the expected failure log.
- [ ] Allocate only remaining aggregate capacity for AFV export and pair SQLite; account journals, ledgers/atomic metadata, field headroom and the configured disk reserve. Do not weaken `sqlite_quota` to make the fixture pass.
- [ ] Test low disk during a write and pause/resume: last committed prefix and original input bytes survive, no completion marker is published, and capacity never exceeds the cap.
- [ ] Run export, bounded-constraints and workflow tests. Leave changes uncommitted.

## Task 2: Complete local restrictions with bounded construction memory

**Files:** candidate CLI `bounded_constraints.py`, `field.py`; candidate `tests/test_bounded_constraints.py`, `tests/test_global_residual.py`.

**Interfaces:** Preserve `PairCatalog(root, grid, *, max_bytes=...)`, `__call__(lo, hi, read_nodes)` and `prepared_key(lo, hi)`. Reuse `StencilConstraints.pairs(...).restrict(...)` and `combine_constraints(terms)` from unchanged Core. Forward the existing bounded allocation (`bounded_bytes//8`) as the provider working-memory ceiling rather than the old implicit 256 MiB row-count heuristic.

- [ ] Write RED fixtures with at least 65,537 rows, fractional/noncubic/nonzero-origin geometry, duplicate pairs, exact upper endpoints and nonzero exterior values.
- [ ] Compare CSR `indptr`, `indices`, coefficients, weights, targets, groups, diagonal, RHS, matvec and residual against a single reference construction. Change exterior values and require target rebinding; preserve row order and multiplicity.
- [ ] Run to capture the old 65,536-row failure.
- [ ] Read/validate endpoint batches in deterministic pair-ID order, restrict each with current exterior values and combine using the existing helper. Bound retained compact CSR plus combination copies, per-batch stencil temporaries and dense diagonals; reject true exhaustion without returning a partial row set.
- [ ] Test empty and outside-only selections, malformed payloads, insufficient memory and batch-boundary parity. Confirm the global verifier sees exactly the same objective.
- [ ] Measure synthetic dense-case RSS, then the actual densest complete-catalog block on Linux/CUDA before production admission. Record row/nnz counts, construction peak, operator/solve GPU peak and free-memory headroom; do not infer it from sparse data size alone.
- [ ] Run focused CLI and unchanged Core constraint/solver suites. Leave changes uncommitted.

## Task 3: Narrow, provenance-preserving completed-import admission

**Files:** candidate CLI `implementation_transition.py`; candidate `tests/test_implementation_transition.py`, `tests/test_field_workflow.py`.

**Interfaces:** Preserve `admit(root, state, candidate) -> copied_state` and the legacy exact-AFV admission. Add a separate `FIELD_CAPACITY_TRANSITION.json` / `FIELD_CAPACITY_VALIDATION.json` schema so the original support-acceleration receipts are never overwritten.

- [ ] Write RED cases for a stopped `active_stage=fibres`, completed `FIBRES.json`, `stages={'prepare'}`, absent field products, and a retained partial AFV export.
- [ ] Bind candidate/previous implementation, exact RUN/config, completed fibre receipt/catalog, import identity, preparation/source inventories, all retained export state and sealed qualification evidence. Preserve prior history and original producer identities.
- [ ] Reject RUNNING, missing/incomplete FIBRES, live SQLite journals/WAL, symlink/path escapes, changed config/products/evidence, repeated/mismatched admission and existing field work. Preserve all legacy transition tests.
- [ ] Run to capture the existing post-import rejection.
- [ ] Implement the new stopped, completed-import branch without relaxing legacy guards or accepting an incomplete retained import. Normal `import_fibres` receipt validation must return before geometry walking.
- [ ] Integration-test resume through export and field setup with a trap that fails if preparation/geometry import is called again. Retain original receipt hashes/history; test interruption during export and same-output retry.
- [ ] Run transition/workflow/export suites. Leave changes uncommitted.

## Task 4: Qualify, stage and activate at the authorized boundary

**Files:** candidate qualification tools/tests and evidence; production staging release only after qualification.

**Interfaces:** Studio `run_state`, `run_monitoring`, stop action and same-run resume with fresh revision/idempotency checks. Never use `retry` (new output), process signals or filesystem STOP as substitutes for Studio control.

- [ ] Recheck deployed 107/23 source hashes and baseline implementation `a010387747187083553da7ec5199acce1f973d346d13d952278f964467a68b1f`; freeze candidate source manifest before final evidence.
- [ ] Run focused regressions with explicit candidate CLI/Core import paths, no monitoring sources; run an end-to-end synthetic `until=field` interruption/resume case with global publication gating.
- [ ] Request one independent whole-change review. Fix findings with RED→GREEN cases, re-seal and rerun affected gates. Do not claim full numerical convergence from these tests.
- [ ] Stage hash-verified inactive sources/evidence without touching active processes. Prepare/test a bounded boundary observer that only requests Studio stop once `FIBRES.json` is complete; it must not auto-resume an unqualified candidate.
- [ ] At completed import, request Studio cooperative stop using current revision and wait for terminal attempt/process exit; acquire the run lock and verify clean databases plus unchanged frozen inputs/config. If the boundary has advanced into incompatible work, stop and inspect instead of forcing admission.
- [ ] Preserve the exact RUN and all old transition/evidence files; write the new hash-bound admission. Validate aggregate disk feasibility, full-catalog density and actual host/GPU peaks in isolated staging with no production geometry replay.
- [ ] Deploy only qualified source changes; verify installed implementation identity and compiled resume argv still ends at field. Resume the same run/output through Studio, without API or worker restart.
- [ ] Verify import receipt/catalog hashes stay unchanged; inspect new attempt, export completion, pair publication, field initialization/cursor and global verification. Report resource passage separately from local/global numerical status.

## Evidence and progress

- [x] Root cause audited in deployed code and data for all three blockers.
- [x] User approved all corrections and end-of-import Studio pause/resume.
- [x] Plan self-review: scope, shared interfaces, scientific invariants and failure classes covered.
- [x] User reviews this plan and chooses native or delegated implementation.
- [ ] Implementation, independent review, staging and activation completed.

No automatic commits or cleanup. Unqualified real-data memory, full-region
convergence and deferred monitoring backend/runtime must remain explicitly pending.
