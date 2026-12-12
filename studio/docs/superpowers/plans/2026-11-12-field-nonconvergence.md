# Per-run field nonconvergence Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Choose at run creation whether nonconverged local solves stop execution or allow the entire field budget to complete.

**Architecture:** Add one policy to the existing block solver and thread it through CLI configuration and Studio's frozen contract. Keep completion and numerical diagnostics separate, including bounded-field publication and resumed progress.

**Tech Stack:** Python, NumPy/PyTorch, pytest, Studio API, React/TypeScript, Playwright.

**Spec:** `docs/superpowers/specs/2026-11-12-field-nonconvergence-design.md`

## Global Constraints

- Policies: `fail` (default) and `continue`; continuation applies only to finite iteration-budget exhaustion.
- Tolerance stays fixed per run and is not a geometric quality criterion.
- Preserve unrelated changes and historical artifacts; leave changes uncommitted and unpushed.
- Use existing linked worktrees and dependencies.
- Scientific remote execution/control/results use Studio MCP/API; no deployment or remote launch in this implementation.
- Payload reverification stays explicit-only; CPU runtime and resource baselines remain untouched.

## Review Focus

- Historical checkpoint without policy must resume as fail only (Task 1).
- Interrupted solve must not inflate committed counters on resume (Task 1).
- Finite residual with curvature breakdown must still fail in continue mode (Task 1).
- Bounded global residual failure must distinguish tolerance from invalid field/gauge (Task 2).
- Local nonconvergence must remain visible alongside independently measured global convergence (Task 3).

## File map

Core root: `/Users/user/Software.nosync/Factory/vesubius-challenge/release/winding-field-core-cli-separation`.
CLI root: `/Users/user/Software.nosync/Factory/winding-field-cli`.
Studio paths below are relative to the current linked worktree.

### Task 1: Core policy, diagnostics and resume

**Files:** core `src/block_solver.py`, `src/field_solver.py` (publication contract docstring), `tests/test_block_solver.py`.

**Interfaces:** `solve_blocks(..., nonconvergence_policy: Literal["fail", "continue"] = "fail")`; status/checkpoint/result contain `nonconvergence_policy`, committed `nonconverged_solves`, and `local_solves_converged`. Retain existing per-solve diagnostics and scope; failure status additionally records failing block/sweep and solver details.

- [x] Inspect all `solve_blocks` callers and checkpoint/status readers before editing; record any additional affected callers here.
- [x] Add failing tests: default fail leaves cursor unchanged; continue with `maxiter=1` completes the fixture's two blocks/two sweeps with truthful counts; invalid policy rejects before work; nonfinite/curvature breakdowns fail regardless of policy.
- [x] Add resume tests: interrupted/uncommitted work does not count, committed counts survive restart, changed policy rejects, old policy-less checkpoints resume only with fail.
- [x] Run core `python -m pytest tests/test_block_solver.py -q` and confirm new tests fail for missing behavior.
- [x] Implement validation, policy-bound identity compatible with historical fail checkpoints, commit-only counters and retained failure diagnostics. Permit only `reason == "maxiter"` with finite result/residual when not converged.
- [x] Rerun core block-solver tests and relevant solver tests; require passing results.

### Task 2: CLI settings and truthful field publication

**Files:** CLI `src/winding_field/{cli,config,field,reuse,global_residual}.py`; existing parser/config/bounded-field tests, `tests/test_stage_reuse.py`; inspect `src/winding_field/field_workflow.py` and its callers for any direct solver entry point needing propagation.

**Interfaces:** `--nonconvergence-policy {fail,continue}` maps to config `nonconvergence_policy`, default `fail`. FIELD receipt retains numerical facts from Task 1 separately from existing `global_converged` and `physical_acceptance`.

- [x] Locate parser/config and bounded-publication test fixtures and all field execution entry points; extend the file list with exact test paths before edits.
- [x] Add failing tests for parser default/enum, invalid config, policy reaching core, completed approximate receipts, and fail-mode unchanged behavior.
- [x] Add bounded tests: finite residual above tolerance publishes only in continue mode; nonfinite field, invalid gauge and integrity failures never publish; no physical acceptance inferred. Add reuse test allowing policy changes while retaining donor validation.
- [x] Run those tests to confirm the new assertions fail.
- [x] Thread policy through configuration and field-only reuse exceptions. Preserve global verification, distinguish unsuccessful numerical tolerance from invalid results, and publish completed continue-mode fields with truthful local/global diagnostics.
- [x] Run affected CLI tests, including workflow/resume and stage reuse, in the existing disposable test environment; require passing results or explicitly verified pre-existing failures.

### Task 3: Studio creation and numerical reporting

**Files:** `apps/web/src/screens/Simple.tsx`, schema-driven `apps/web/src/screens/Plan.tsx` only if necessary, `packages/adapters/studio_adapters/publications.py`, `services/api/studio_api/services/monitoring.py`, `apps/web/src/components/RunMonitor.tsx`, frozen contract artifacts, `tests/contract/test_contract_snapshot.py`, `tests/integration/test_monitoring.py`, `apps/web/e2e/studio.spec.ts` and existing publication tests found during inspection.

**Interfaces:** Simple payload supplies `nonconvergence_policy`, `rtol`, `maxiter`, `sweeps`; defaults mirror CLI (`fail`, `1e-6`, `2000`, `4`). Expert consumes the regenerated enum/default schema. Observation retains independent local/global metrics and classifies any observed local nonconvergence as `NOT_CONVERGED`, even if global verification separately passes.

- [x] Add failing creation tests selecting each policy and budgets and checking the submitted payload and plan invalidation.
- [x] Add observation tests for completed approximate FIELD, fail-fast failure diagnostics, legacy receipts without new fields, and local false/global true preserving both facts.
- [x] Run targeted tests and confirm failure for new behavior.
- [x] Regenerate the actual CLI contract using the existing freeze command; update its expected digest. Implement Simple controls and numerical reporting using existing components and receipt projection.
- [x] Run Studio backend tests, contract check, frontend typecheck/build and affected browser tests using repository scripts. Run diff/lint checks for touched code across all three worktrees.

### Task 4: Review and handoff

- [x] Review the combined changes against the spec, especially restart identity, counters, bounded publication and donor integrity; fix findings and rerun affected checks.
- [x] Record commands/results and remaining limitations here; summarize implementation without claiming remote validation or deployment.

## Plan self-review

- [x] Covers both execution policies, creation-time controls, diagnostics, resume, bounded publication and reuse.
- [x] Policy/config names agree across layers; review-focus cases have owning tests.
- [x] No dependency addition, remote launch, deployment or commit is part of this plan.

## Implementation evidence

CLI fixtures: `tests/test_nonconvergence_config.py`, `tests/test_field.py`,
`tests/test_bounded_pipeline.py`, `tests/test_field_workflow.py`,
`tests/test_field_budget.py`, `tests/test_stage_reuse.py` (128 passing).
Prepared workflow accepts `solver.nonconvergence_policy`; other solver callers keep
the fail default. Expert enum rendering uses the regenerated contract unchanged.

Studio: 367 backend tests passing; 11 focused Playwright cases passing; build and
typecheck passing. Final review found a missing UI distinction for local-false /
global-true; `Run.tsx` now displays both, covered by a RED→GREEN browser test.
Core: 1216 passing, four baseline failures reproduced using HEAD solver modules
(three empty-CSR PyTorch cases and legacy mesh-workload availability).

Compatibility decisions: keep the current directories and dirty changes; retain
the ledger because changes are uncommitted. Core identity omits the default fail
key for historical equality, while progress/status record it. Prepared configs
accept the optional key without injecting a new identity default.

Full CLI: 1800 passed, 31 failed, 49 skipped. Thirty failures reproduced with the
changed core/CLI modules loaded from HEAD: Linux `/proc` requirements, missing
optional `vc_reader`, and disk guards. The other failure,
`test_native_terminal_error::test_terminal_error_is_binary_bound_and_exact[True-Negative diagonal term-True]`,
timed out in the broad suite but passed both baseline and unchanged isolated rerun.
Exact failure names/traces and baseline comparison are retained in
`.superpowers/sdd/2026-11-12-field-nonconvergence/{core-tests,cli-tests,cli-baseline}.log`.
No claim of a green broad suite, GPU validation or deployment. The implementation
is left uncommitted with all prior work preserved.
