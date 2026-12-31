# Studio defaults and Assets Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans or superpowers:subagent-driven-development to implement these tasks with test-first checks.

**Goal:** Finish the user's requested defaults, presets, simpler Assets table, navigation, and imported-field guidance.
**Architecture:** Keep Studio's existing API, registry and resource permissions. Resolve automatic devices against the CLI runtime, freeze concrete device choices in plans, and add SLIM to the CLI's existing native branch rather than introduce a new pipeline.
**Tech Stack:** Python/FastAPI/pytest, React/TypeScript/Playwright, existing NumPy/libigl CLI geometry.
**Spec:** User requests in this session (CUDA > MPS > CPU; default SLIM in run; third presets; filterable Assets table; Start/Runs/Viewer/Assets; explain field requirements).

## Global constraints
- Do not change saved runs or reinterpret their flattening selection.
- Never select an accelerator based only on installed hardware or silently fall back after starting.
- Top/bottom/central thirds span full XY; top is high Z in the 3D view.
- Field extraction requires spacing and explicit raw-phi levels; origin defaults to zero; blank levels are not all levels.
- Keep import, verification, resource details and authorization available. The Assets table lists registered project/server assets, not an arbitrary filesystem crawl.
- No new dependency for UI or device selection.

## Review focus
- CPU-only torch on an NVIDIA server must not become runnable CUDA.
- Explicit device choices must survive defaults; previews and dispatch must agree.
- Old saved runs must keep historical flattening behavior.
- Filter changes and zero matches must not hide import errors or destroy resource data.
- Third presets must be bounded on non-divisible Z depths and preserve full XY.

### Task 1: CLI SLIM support (independent repository)
**Files:** `/Users/user/Software.nosync/Factory/winding-field-cli/src/winding_field/{cli.py,workflow.py,native_geometry.py,native_pipeline.py}` and their connected configuration/geometry tests and docs.
**Interface:** new runs accept/default `--flattening-method slim`; explicit `default`/`original` and old saved configs retain behavior. Actual native UV optimization uses existing libigl SLIM, with valid initialization and existing geometry gates.
- [ ] Read all callers and write/run failing parser and real numerical regression tests.
- [ ] Implement smallest complete support and compatibility; update CLI docs.
- [ ] Run focused and full CLI tests; report files, commands and dependency limitations.

### Task 2: Device priority in Studio
**Files:** API `services/capabilities.py`, `services/plans.py`, router validation; adapter defaults/base as needed; `tests/unit/test_capabilities.py`, integration plan tests.
**Interface:** capabilities resolve actual CLI-runtime CUDA/MPS usability. Missing/automatic device resolves CUDA, then MPS, then CPU once at plan creation; explicit values remain explicit.
- [ ] Write failing tests for CPU-only CUDA, usable CUDA, usable MPS, neither, unknown state, explicit override and frozen preview/claim device.
- [ ] Implement resolution shared by plan/validation and truthful badges.
- [ ] Run focused tests and backend suite.

### Task 3: Assets and navigation
**Files:** `apps/web/src/screens/Resources.tsx`, `apps/web/src/ui.tsx`, `apps/web/e2e/studio.spec.ts`.
**Interface:** Simple Assets opens on full-width table with kind filter and search; import tools/history collapsed; Expert preserves its existing controls. Simple sidebar order Start, Runs, Viewer, Assets.
- [ ] Add failing UI tests for filters, empty match, accessible detail and navigation order.
- [ ] Implement using existing resource listing and components; preserve permissions/import safety.
- [ ] Run focused UI tests.

### Task 4: ROI presets and field guidance
**Files:** `apps/web/src/screens/{RoiPicker,Simple}.tsx`, `apps/web/e2e/studio.spec.ts`.
**Interface:** Top 33%, Bottom 33%, Central 33% select one-third Z/full XY. Field spacing required in micrometres; origin optional with zero defaults; levels required, blank does not select all.
- [ ] Add failing preset-bound and required-field UI assertions.
- [ ] Implement presets and accurate labels/hints without changing field import/extraction semantics.
- [ ] Run focused UI tests.

### Task 5: Integrate, review and deploy
**Files:** Studio recipe defaults, frozen CLI snapshot/client artifacts if CLI contract changes require them; deployment artifacts.
- [ ] Refresh frozen CLI contract against the changed CLI; set native recipe SLIM default, without changing original/atlas special recipes.
- [ ] Run typecheck/build, all pytest and Playwright tests; request read-only review and resolve important findings.
- [ ] Deploy API/frontend/CLI source to self-hosted Linux runner without exposing dev auth or interrupting active work.
- [ ] Verify live asset filters/navigation, presets, field guidance and concrete plan defaults. Use a small numerical SLIM smoke test; do not launch full-scroll computation.
- [ ] Report only verified outcomes, plus runtime/environment limitations.

## Execution ledger
- Task 1: delegated to CLI-only worker; no shared Studio files.
- Task 2: concrete CUDA/MPS/CPU resolution and explicit-device refusal verified RED→GREEN through real plan/claim endpoints; full backend suite currently green.
- Task 3: delegated to Resources/navigation-only worker, including its main Playwright file.
- Task 4: third presets and field guidance verified RED→GREEN in separate defaults.spec.ts; typecheck and backend suite green.
- Tasks 3/4: frontend built and deployed; live browser verified asset kind/search/no-match filters, collapsed imports, exact sidebar order, all third bounds and field guidance without browser errors. Full local browser suite: 15 passed.
- Task 5: existing optional libigl==2.6.3 installed into self-hosted Linux runner CLI venv for the requested SLIM default. Direct numerical SLIM smoke produced finite, positive-area UVs. CLI worker's final full-suite/wheel results pending before contract freeze and API deployment.
- Task 5: updated parser snapshot integrates SLIM/automatic-device surface; `make test` passes contract/client/typecheck and 139 backend tests. Local API restarted and full browser suite passes against new defaults.
- Final review: two Assets findings fixed RED→GREEN: all resource-list callers now share cursor traversal (51st-resource regression), and Assets remounts on project switch to clear project-specific filters/state. Full browser suite now 17 passed; build/typecheck green.
- CLI review: one installer finding sent to CLI worker: libigl==2.6.3 must be a base dependency when SLIM is the default, not only a TIFXYZ extra. No other important numerical/compatibility finding; final base-wheel verification pending.
- Deployed API/adapters/parser snapshot and reviewed CLI numerical source after confirming no active runs; preserved a source backup before restart. Live native CT plan is READY with concrete CPU and SLIM, retaining until=field. CPU selection matches current CPU-only PyTorch, with CUDA/MPS correctly unavailable.
- Deployed CLI tested directly on a tiny local Zarr through prepare with no explicit device or method: RUN.json saves cpu/slim. Deployed `_slim` ran 10 iterations with finite UVs and edge stretch approximately 1.0. No full-scroll compute launched.
- Latest live frontend verified exact navigation, asset filtering, required spacing/levels, blank-origin default and extraction preflight; no browser page errors. Mobile field form has no horizontal overflow at 390 px.
- Task 2: complete (Studio commit 3687150; `make verify`: 139 backend tests, contract/client/typecheck/lint/build pass).
- Task 3: complete (Studio commit 3687150; 17-browser-test suite and live Assets/navigation checks pass).
- Task 4: complete (Studio commit 3687150; preset/field requirement browser tests and live checks pass).
- Resume at Task 5: functional deployment verified, awaiting CLI worker's final base-wheel/dependency verification and commit, then refresh frozen provenance and record final CLI test limitations. Do not repeat completed Studio implementation.
- Task 1: complete at CLI commit c357f62bc8a98f79bee489843bf4aa837727d98f. Base dependency now includes libigl==2.6.3; clean ordinary base-wheel installation plus final focused numerical/device/default/render/resume checks: 39 passed; pip check passed.
- CLI broader verification is NOT all green: 169 passed, 2 skipped, 1 unrelated timing failure in a broader base-wheel run. Earlier full tree: 1745 passed/44 skipped/32 failed versus clean HEAD 1699 passed/44 skipped/30 failed; the 30 shared failures are macOS /proc/disk-reserve environment failures. Two additional terminal-error timing cases passed when isolated but one recurred in the broader wheel run. They are not claimed fixed. Full log: /private/var/folders/s_/nnzqmcgs1sdffgsfx68wj7wr0000gn/T/opencode/native-cli-slim-full-final.log.
- Refreshed Studio frozen provenance to the clean CLI commit; parser digest remains 2a0e4986299012e416477c025e081451db385670a2c102ef44e15e53728c38d8.
- Task 5: complete. Final `make verify` passes (139 backend tests, contract/client drift checks, lint/typecheck/build); final Playwright suite: 17 passed. Final deployed CLI required-libigl metadata and 10-iteration numerical SLIM smoke pass. Live capabilities identify clean CLI commit c357f62 and native CT preflight is READY with device selected by actual availability and flattening=slim. Full-scroll/GPU execution and physical sheet correctness were not claimed or tested.
- All requested functional changes implemented and deployed. The earlier pending/resume lines above are historical progress entries; no implementation task remains open. Remaining limitations are the documented CLI macOS/timing suite failures and the current CPU-only self-hosted Linux runner PyTorch runtime.
- Ruling: accelerator availability includes the field solver's required float64 norm operation, not merely torch device discovery. Current MPS can allocate float32 tensors but cannot perform this operation, so it is correctly unavailable until the numerical runtime supports it; selecting it anyway would create failing runs.
- Ruling: user asked to continue all requested work and report when finished; execute without another planning/approach confirmation. Assets/UI and CLI work are independent, so two workers run while parent handles Studio default resolution and integration.
