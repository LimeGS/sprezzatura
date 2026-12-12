# Field outcomes and additional sweeps implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: use executing-plans, implementing
> natively in the existing worktree. No commits or repeated scientific review.

**Goal:** Show finished, nonconverged field executions as completed work, provide
their measured specifications, and support explicit additional field-only sweeps.

**Architecture:** An attempt-bound report projects existing read-only receipts;
UI separates execution, convergence and readiness without rewriting history.
Studio continues through the installed workflow's existing field-only API using
a small server-owned launcher outside the hash-bound scientific package.

**Tech Stack:** Existing FastAPI/SQLAlchemy, Python CLI workflow, React/TypeScript,
pytest and Playwright. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-11-17-field-outcomes-design.md`.

## Global constraints

- Preserve original inputs, CT/fibres/catalog, same output/checkpoint and history.
- Preserve float64,rtol1e-6,maxiter2000,halo2 and the qualified CUDA GPU UUID.
- Only a user-submitted positive additional-sweeps count changes the sweep budget.
- until=field: no mesh,SLIM,render or generic terminal resume.
- No real-run action as a deployment test; no rewriting scientific implementation
  identity,receipts or the original4-sweep configuration.
- No active-science interruption,service restart during scientific work,commits,
  broad cleanup or repeated full scientific suites.

## Review focus

- Operator-paused or failed work must not become a successful completion.
- Stale/cross-attempt/mismatched residual receipts cannot qualify a result.
- Invalid or repeated submissions must not extend the budget twice.
- Current CUDA interpreter and trusted wrapper path must be admitted explicitly;
  unsupported runtimes fail closed,never silently use CPU.
- More work must preserve source identity and stop at field,even after convergence.

## Task 1 — Bounded completion report

**Files:** modify `services/api/studio_api/services/monitoring.py`,
`services/api/studio_api/services/field_progress.py`;
create `services/api/studio_api/services/field_results.py`;
extend `tests/integration/test_field_monitoring.py`.

**Interfaces:** `project_result(reader, *, attempt, config, checkpoint, status,
verification, now) -> dict | None`; attach as optional `field_monitor.result`.
Result includes `execution_finished`, `global_converged`, `ready`,
`completed_sweeps`, `sweep_budget`, `completed_solves`, `blocks_per_sweep`,
and `specs` (bounded label/value rows,units explicitly included).

- [ ] Add RED fixtures for exit0,exhausted4×256,matching NONCONVERGED residual:
  execution_finishedtrue,global_convergedfalse,readyfalse,real residual/grid/bytes.
- [ ] Add rejects for operator pause,nonzero exit,wrong checkpoint hash,stale
  attempt,symlink/malformed/oversized metadata and incomplete sweep budget.
- [ ] Record SHA of already-read bounded metadata in `Metadata`; bind residual
  to checkpoint bytes without a second payload scan or scientific-file writes.
- [ ] Populate table from existing checkpoint/config/status/result/timing fields.
  Unknown verification elapsed stays Not recorded; stored_bytes is payload only.
- [ ] Run focused field/monitoring tests; require all pass and unchanged fixtures.

## Task 2 — Explicit same-output continuation

**Files:** modify `services/api/studio_api/services/runs.py`,
`services/api/studio_api/services/worker_service.py`;
create `services/api/studio_api/services/field_continue.py`;
extend `tests/contract/test_resume_goal.py`;
create `tests/unit/test_field_continue.py` and focused action/dispatch regressions.

**Interfaces:** existing resume action accepts optional
`payload.additional_field_sweeps`; internal resume parameters carry absolute
`field_sweeps`. Launcher `main(argv=None) -> int` accepts run path and absolute
target and invokes installed `workflow.run(config,resume=True,until='field',
field_sweeps=target)` with existing error/JSON/stop semantics.

- [ ] RED tests: completed4 + additional4 compiles absolute8,same output and
  admitted CUDA interpreter/GPU; plain Resume remains backwards compatible.
- [ ] Reject bool,float,zero,negative,oversized counts; active/published/unsupported
  cases; absolute target>2**20; stale revision; changed checkpoint/problem;
  insufficient storage.
- [ ] Read effective budget and embedded extension history from the checkpoint,
  validate at action and dispatch,retain revision/idempotency/fencing rules.
- [ ] Compile a trusted absolute server-owned script path through the existing
  executable policy; include target and launcher identity in compiled provenance.
  Do not add unknown flags to the frozen CLI parser or patch its package.
- [ ] Probe runtime API capability without starting science. Reject interpreter/
  CUDA mismatch or unavailable workflow before exposing an enabled control.
- [ ] Exercise the launcher on isolated tiny/test modules: same config,
  resumeTrue,untilfield,target8; propagation of cooperative stop/failure;
  no downstream invocation or modifications to the installed scientific package.
- [ ] Run focused resume/action/dispatch/launcher tests,not the real run.

## Task 3 — Finished panel,field table and additional-sweeps control

**Files:** modify `apps/web/src/api/types.ts`,
`apps/web/src/components/FieldProgress.tsx`,
`apps/web/src/components/RunMonitor.tsx`,
`apps/web/src/screens/Run.tsx`;
extend `apps/web/e2e/run-detail-style.spec.ts`,
`apps/web/e2e/run-monitoring.spec.ts`.

- [ ] RED producer-shaped fixture: lifecyclePAUSED + trusted finished report
  shows Completed · not converged,not Interrupted/Paused as the execution outcome.
- [ ] Completed verification has a full bar/completed milestone and Finished
  ETA; no waiting counters,active shimmer or fake qualified-ready claim.
- [ ] Replace convergence/checkpoint footnotes with visible results/specs table:
  actual0.35864852490356036 vs1e-6,grid214×470×470,recorded spacing/origin,
  residual/RHS norms,node counts,payload size,precision/GPU,sweeps and times.
- [ ] Explicit additional-sweeps form previews effective budget+n; submit only
  after operator/admin confirmation. No POST on render,refresh or input changes.
  Use expected revision/idempotency and show errors without losing existing data.
- [ ] Hide the empty Resume shortcut for this outcome; keep raw lifecycle/history
  accessible. If server/runtime support is unavailable,show explicit disabled
  reason instead of sending an ignored payload.
- [ ] Browser cases cover viewer permissions,invalid values,POST target/payload,
  errors,mobile layout,live progress/history isolation and no automatic launch.
- [ ] Run focused Playwright cases and `npm run build`.

## Task 4 — Guarded activation

- [ ] Verify all Studio scientific jobs/claims idle; block new claims during any
  controlled API activation. If this cannot be established,stage backend only.
- [ ] Keep old releases/scientific runtime/source; verify installed scientific
  implementation SHA and input/checkpoint hashes unchanged after activation.
- [ ] Activate static assets with manifests,API consumers/launcher only at the
  safe idle gate; revalidate API/worker identities and run revision/output.
- [ ] Confirm authenticated read-only report and UI affordance. Leave the real
  run PAUSED until the user explicitly submits additional sweeps.
- [ ] Record focused checks,deployment limitations and pending cache/telemetry
  work in the existing runtime-progress ledger. No automatic commits.
