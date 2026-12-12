# End-to-end runtime progress implementation plan

> Execute natively with executing-plans. User approved the full audit proposal including auxiliary operations. Preserve unrelated work; no automatic commits or production service restarts.

**Goal:** Truthful attempt-scoped phase/counter monitoring across runtime, API, MCP, existing frontend and auxiliary jobs.
**Architecture:** Reuse existing journals/status fields; add a bounded atomic observational progress sidecar outside scientific outputs, tied to worker attempt. Emit explicit phase/units and separate inherited/rechecked/new work. Do not turn heartbeats, file mtimes or solver iteration budgets into completion percentages.
**Spec:** Approved conversation description: all scientific/auxiliary stages, current design unchanged, justified rates/ETA only, test pause/resume and final publication, never interrupt active calculations to deploy monitoring.

## Constraints/review focus
- No scientific values/checkpoints/validation policy change; no live run pause or API/worker restart.
- Missing total means indeterminate; total0 explicitly handled, no fabricated overall percentage. Scientific completion still requires its receipt/publication.
- Old/historical/cross-attempt metadata cannot impersonate current progress; malformed/oversized/symlink files fail closed without crashing monitoring.
- Progress file activity timestamp differs from monotone work advancement and cached telemetry freshness.
- Old runtimes remain supported; observational writes must not become hash-bound scientific products.

## Tasks
- [ ] T1 RED→GREEN existing API projections: stage-path precedence, AFV export completion, native counters, standalone operation states, resource-stale/quiet detection; fix exited process vs stale RUNNING receipt.
- [ ] T2 RED→GREEN protocol writer, worker attempt/path environment, bounded API projection and same-attempt/resume/inherited validation. Stable stage/phase/unit/done/total, elapsed/rate/ETA, actual advance timestamp.
- [ ] T3 Runtime emission: startup/source validation, prepare/calibration/maps, imported AFV replay/new/export, tracing/fitting/support, field pairs/init/solve/global residual, hashes/publication. Reuse callbacks/central metadata writes and throttle at2s; do not reimplement science.
- [ ] T4 Auxiliary adapters: native/mesh/flatten/original/TIFXYZ/sheet/UVW/range and standalone routes; imports/upload/verify/restore hash/copy progress separate from runs. Matrix documents exact measured vs phase-only coverage; no unsupported claim of fully quantified opaque external solvers.
- [ ] T5 Frontend existing layout: stage-generic bars/phase counters, actual-unit labels, honest ETA, activity/advance distinctions; API/MCP same payload; regression fixtures include resume, failures, unknown totals and publication tail.
- [ ] T6 Focused API/MCP/worker/runtime/browser verification + fresh review. Candidate only; provide guarded rollout artifacts but do NOT deploy while current run is active. Completion report lists any phase-only external operations and deployment limitations.

Testing starts from existing31 monitoring/MCP tests. Runtime baseline: .superpowers/sdd/2026-11-15-afv-numba-cache/cli/src/winding_field. Runtime candidate isolated in .superpowers/sdd/2026-11-15-runtime-progress; API/frontend edits layered only on existing user work.

## Approved live field-monitoring addendum — November 16

The user approved the field-only scope in chat and explicitly permits an API-only
restart provided the worker/scientific process is never reset, paused, stopped or
restarted. This supersedes the API-restart prohibition above only; scientific code,
requests, controls, checkpoints, worker and numerical acceptance remain untouched.
Continue natively in the existing worktree; do not repeat completed implementation,
scientific suites or the prior review. No commits or cleanup.

- [ ] F1: `field_progress.py` projects catalog, initialization, scheduled sweep/block
  and global-verification phases from existing bounded read-only metadata/SQLite.
  Extend `monitoring.py` only at its existing field branch. Regression tests in
  `tests/integration/test_field_monitoring.py`: pre-checkpoint catalog, initialization,
  completed sweeps without convergence, latest solve/failure, historical attempt,
  busy/malformed/symlink catalogs, unchanged database bytes.
  Run `.venv/bin/python -m pytest tests/integration/test_field_monitoring.py tests/integration/test_monitoring.py -q`.
  Expected: new cases RED before implementation, then all focused cases pass.
- [ ] F2: Add `FieldProgress.tsx`, optional field types and its existing RunMonitor
  integration. Reuse layout; show phase-specific progress, cumulative/retained work,
  latest reported solve and global result, bounded observed activity beside existing
  raw logs. Only calculate a phase ETA from consecutive advancing samples; reset by
  attempt/phase/counter regression, never infer inner PCG progress from `maxiter`.
  Add producer-shaped browser fixtures; run focused Playwright and `npm run build`.
  Expected: measured bars/log entries, no invented totals or convergence.
- [ ] F3: One narrow fresh-context review of the new field additions, fix Important
  findings with regressions. Stage only read-only API consumers and static frontend.
  Capture worker1406931's parent4066530 and scientific1406931/start97120493 identities
  before activation; signal ONLY the verified API PID, reusing its exact environment,
  cwd, executable and logs. Verify health/authenticated monitoring/UI plus unchanged
  worker/solver identities and run request/revision; no run action calls.

Review focus: no expensive scans of pair payloads on every poll; no writer lock or
WAL-ignoring immutable reads of live databases; historical data never becomes live;
scheduled work is not convergence; an API restart must not signal a shared process
group or activate inactive scientific/worker instrumentation.
