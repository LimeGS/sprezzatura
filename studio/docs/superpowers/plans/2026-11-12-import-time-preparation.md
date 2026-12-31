# Import-time bounded asset preparation implementation plan

> **For agentic workers:** Use executing-plans to implement task by task.

**Goal:** Prepare imported AFV/Lasagna asset sets once during import, under a storage cap, then run fields using immutable prepared assets.

**Architecture:** A prepared asset set pins both source revisions, CT binding, ROI and spacing. Reuse the bounded coarse observation producer and native-resolution AFV support clipping. Publish a prepared revision only after both stages and their provenance are complete. Runtime admission consumes the prepared set and rejects incompatible bindings; it does not silently redo preparation.

**Tech stack:** Existing Python CLI, SQLite journals, Studio import jobs, React asset/run forms.

**Spec:** User instruction: preparation happens when importing assets, not at runtime. Prepared grids currently depend on ROI and pitch; expose those bindings at import instead of pretending a grid is universally reusable.

## Global constraints

- Preserve original input files, revisions, hashes and existing runs.
- Never replace native-resolution support checks with coarse support.
- Estimate and enforce simultaneous retained + temporary writes + reserve; do not bypass admission.
- Incomplete imports cannot become runnable revisions. Resume must bind to identical inputs/configuration.
- All remote scientific operations go through Studio API/MCP.
- Existing asset revisions require explicit preparation into new revisions.

## Review focus

- Sparse AFV edges crossing a one-voxel unsupported gap remain split.
- Interrupted writes retain only committed data and do not publish readiness.
- SQLite rollback journals and export copies count toward peak storage.
- Changing ROI, pitch or source revisions invalidates prepared-set compatibility.
- Concurrent imports cannot each assume the same available disk reservation.

## Tasks

- [x] Extend CLI bounded preparation to external AFV using native lazy Lasagna maps, quota-aware transactional clipping and existing coarse output. Tests: support gaps, odd ROI origins, pause/resume parity, quota exhaustion and no native maps retained.
- [x] Define a sealed prepared-set receipt with input/geometry/producer bindings and retained inventory; validate it on reuse without copying native-resolution maps. Tests: mutation, incomplete receipts, changed bindings and source immutability.
- [x] Add import-time prepared-set jobs to Studio, using selected immutable AFV/Lasagna revisions and explicit ROI/spacing. Show progress/failures; publish only complete results. Account for peak storage and reservations before dispatch.
- [x] Make field preflight and execution consume prepared revisions, with the same storage requirements as the CLI; reject unprepared or incompatible inputs rather than doing preparation at runtime.
- [x] Add asset import/run UI bindings and truthful preparation/storage states. Verify CLI fixtures, API import→plan→run integration, browser behavior, typecheck/build, and preserved dirty work.

## Evidence before implementation

Failed run a9c8b056-756f-4976-93e1-29912649c01b used external AFV + Lasagna, bounded_preparation=false. Current predict.py retains native maps. Commit b92576c introduced bounded native Qual preparation, but config.py explicitly excludes external fibres. Deployed predict/config/bounded_pipeline/bounded_coarse hashes match local sources. Existing bounded coarse/pipeline/constraint/prediction tests: 26 passed.

## Execution evidence (2026-11-12)

- Imported bounded preparation, resume and field reuse pass real CLI parity against unbounded AFV curve rows; producer files remain unchanged and runtime producers are forbidden by the test.
- Added SQLite page caps for AFV import/export and source/channel ledgers, including rollback-journal allowance. Ledger exhaustion preserves committed rows; export exhaustion cannot publish an AFV.
- Studio import queues a bounded producer, retains its identity across failed/resumed runs, and validates the sealed file hashes before publication. Browser import history links to the preparation run.
- Prepared field requests pin their import geometry and source revisions. Dispatch expands the pinned inputs before resolving them.
- Storage tests cover held reservations and capacity loss between preflight and run creation; invalid numeric budgets are rejected at import.
- Verification: Studio full suite 378 cases green; CLI focused import/reuse/bounded/IO/Lasagna/AFV/export suite 141 passed; prepared-assets browser tests 2 passed; frontend typecheck/build passed (existing bundle-size warning); both repositories' diff checks passed.
- Fresh review identified five important defects, all reproduced then fixed: effective inputs now re-expand during plan consumption; CLI resume preserves the preparation-only goal; incomplete pauses remain recoverable blocked imports; retained Lasagna metadata has an aggregate quota before writes; terminal reservations release and resume reacquires capacity.
- Concurrent SQLite admission initially reproduced a recipe-revision race. Admission now takes a transaction-wide writer lock before planning (PostgreSQL uses an advisory transaction lock); the concurrent two-request test admits only one reservation. PostgreSQL concurrency was not exercised locally.
- Final verification: Studio full suite 380 cases green; focused CLI suite 142 passed; 10 related browser tests passed; frontend typecheck/build passed; touched Studio Python lint passed. Full core/CLI suites and a remote large-ROI run were not repeated.
- Additional odd-origin parity variant passed with the complete imported-assets test file (4 passed); both repository diff checks remain clean.
- No import-preparation deployment, scientific retry, or commit performed. Existing unrelated dirty work preserved.

## Deployment (2026-11-12, subsequently authorized)

- Deployed 17 guarded backend/CLI files and built web assets on self-hosted Linux runner in `releases/20261112-import-time-preparation`; retained previous bytes for rollback. Manifest and verification evidence are in `.superpowers/sdd/2026-11-12-import-time-preparation/` and the remote release directory.
- API/scheduler/worker restarted with unchanged environment and GPU binding. New PIDs: 3793095 / 3793096 / 3793097. Fast4 mount guard passed before and after cutover; runtime.env hash and original donor RUN receipt unchanged.
- Verified every deployed source hash, API OpenAPI prepared-import enum, fresh MCP tool schema, expected 422 for an incomplete preparation request, worker ONLINE, and served HTML/JS/CSS hashes through authenticated TLS. CPU and CUDA CLI environments both import the new preparation helpers.
- No scientific import or large-ROI computation launched as part of deployment. This session's existing MCP tool catalog retains its old import schema; a fresh MCP connection exposes the new fields correctly.
