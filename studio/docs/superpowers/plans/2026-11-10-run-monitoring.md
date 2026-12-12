# Stage-based run monitoring implementation plan

> **For agentic workers:** Use executing-plans to implement task by task. User approved the design in chat and explicitly requested immediate end-to-end execution; execute inline without another planning approval round.

**Goal:** Make every run's work, progress, timing, output and intervention evidence visible without changing execution.

**Architecture:** Read existing CLI RUN.json and bounded, allowlisted progress/checkpoint metadata through a project-scoped monitoring endpoint. Persist optional worker resource telemetry in the existing attempt supervisor JSON, and render a stage-first monitor alongside existing actions, artifacts and independent scientific statuses. Legacy workers/runs remain readable and missing telemetry stays explicitly unknown.

**Tech stack:** Existing FastAPI, SQLAlchemy, Python standard library, React, TanStack Query, local UI components and Playwright; no new dependency or schema migration.

**Spec:** Approved proposal in this conversation: current activity; stage pipeline (Lasagna/fibres reused or calculated, field, requested exports); measured counters/timings; process resources; output search/follow/download; health evidence; preserve execution/numerical/publication distinction.

## Global constraints
- Preserve scientific parameters, authentication, role/action gates, existing data and unrelated dirty work.
- Do not restart, stop, retry or alter an active run as part of implementation or verification.
- Missing or invalid telemetry never implies zero progress, successful completion, convergence, or a recoverable checkpoint.
- No unbounded recursive scans, payload reads, subprocesses without timeout, arbitrary paths or FIFO reads.
- Timings identify their source; reuse is not calculation; stdout/stderr ordering is not fabricated.
- No production deployment until tested; never restart an active worker to obtain new telemetry.

## Review focus
- Legacy/partial/corrupt CLI metadata and unsupported operations remain readable with explicit limitations.
- New attempts cannot inherit the previous attempt's progress or logs as current activity.
- Permission/path/FIFO/oversize boundaries fail promptly and do not expose unrelated files.
- Stale telemetry and quiet computation are distinguished from proven failure.
- Monitoring must not change scientific qualification, request revision, execution or action permissions.

## Task 1: Read-only monitoring API and actual stage metadata
**Files:** services/api/studio_api/services/monitoring.py (new); routers/execution.py; tests/integration/test_monitoring.py (new); generated apps/web/src/api/schema.ts.
**Interface:** GET /v1/projects/{project_id}/runs/{run_id}/monitoring?attempt_id=... returns generated_at, attempt_id, timing, heartbeat, stages, resources, diagnostics, logs metadata and allowlisted progress summaries. Use actual CLI plan/stages when present; conservative operation-specific fallback otherwise. API never invokes the CLI.
- [ ] Write API tests for actual stages, imported input reuse, field counters, elapsed timing, terminal state, stale heartbeat, corrupt metadata, cross-project denial, retry isolation and read-only behavior.
- [ ] Run `.venv/bin/python -m pytest tests/integration/test_monitoring.py -q`; expect missing route failures.
- [ ] Implement bounded fixed-file reads and monitoring projection; expose it under existing ViewerProject gate.
- [ ] Run tests and regenerate client with `.venv/bin/python tools/generate_client.py`.

## Task 2: Worker resources and per-attempt output
**Files:** services/worker/studio_worker/telemetry.py (new); main.py; services/api/studio_api/services/worker_service.py; services/api/studio_api/services/runs.py; routers/execution.py; tests/unit/test_worker_telemetry.py (new); monitoring integration tests.
**Interface:** Optional heartbeat `telemetry` stores bounded validated numeric measurements in attempt.supervisor; started_at recorded on first heartbeat. New assignments receive dedicated log directories; log endpoint supports selected attempt and bounded tail. Legacy logs retain compatibility.
- [ ] Write and run failing tests for worker sampling, invalid telemetry, per-attempt and tail reads, ownership and history.
- [ ] Implement fail-open telemetry sampling independent of execution/heartbeat safety; Linux process-group CPU/RAM/I/O, host output disk space and optional GPU metrics with explicit scope. Unsupported platforms return unavailable.
- [ ] Wire telemetry on heartbeat and completion; never let unavailable metrics terminate a run.
- [ ] Verify focused worker/lifecycle tests and regenerate client.

## Task 3: Stage-first monitoring screen and live output
**Files:** apps/web/src/components/RunMonitor.tsx (new); screens/Run.tsx; api/types.ts; e2e/run-monitoring.spec.ts (new).
**Interface:** RunMonitor uses project/run/selected attempt, polling monitoring every 3s; stage selection shows detailed counters, timing, diagnostics and latest checkpoint metadata. Run page output can select attempt, both/stdout/stderr, follow/pause, search and download bounded tail; retains permission-gated actions and existing artifacts.
- [ ] Write browser tests for stage progress/reuse, resource/freshness labels, unknown telemetry, attempt switching, failure output and narrow viewport; run and watch failures.
- [ ] Implement UI using existing components, accessible labels and semantic progress, with no invented ETA or percent.
- [ ] Run browser tests, existing run-detail regression tests and typecheck/build.

## Task 4: Full verification and review
- [ ] Run `.venv/bin/python -m pytest -q`, lint, client generation check, web build and full Playwright suite; report every pre-existing failure separately.
- [ ] Fresh-context read-only review of monitoring changes only; fix important issues with regression tests.
- [ ] Preserve evidence and ledger. Report shipped source vs live deployment truthfully; no claim of scientific qualification.

## Baseline and execution ledger
- Existing isolated worktree: feat/server-path-assets; existing uncommitted server-path changes preserved.
- Baseline backend: 284 tests passed, 2026-11-10.
- Scope reaches API route/client schema, worker heartbeat/storage, log consumers, Run UI and tests. No numerical core or dependency changes.
