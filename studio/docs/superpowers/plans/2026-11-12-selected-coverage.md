# Selected Asset Coverage Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Color the existing scroll preview using the currently selected fibre and Lasagna acquisition coverage.

**Architecture:** Extend the existing coverage response with per-input boxes; its top-level intersection continues to control ROI limits. Classify preview points in native CT coordinates before projection, caching classification outside the animation loop. Pass selected-query data through Simple → RoiPicker → Scroll3D.

**Tech Stack:** Python API, React/TypeScript canvas, pytest, Playwright; existing dependencies.

**Spec:** Approved mockup `.superpowers/brainstorm/31427-1794512087/content/selected-coverage.html` and design below.

## Approved design

- Currently selected pair only. Fibres `#42d3ed`, Lasagna `#ffbd58`, overlap `#c599ff`; uncovered points retain grayscale shading.
- Two labeled checkboxes toggle layers independently. Both enabled by default. Overlap depends on visible layers.
- Colors represent declared acquisition coverage, not fibre detections or quality. Preserve gaps between boxes.
- Keep rotation, pause, drag, zoom, reduced motion and ROI wireframe behavior.
- Missing/unverified coverage displays an explicit unavailable state, never an invented full-volume region.

## Global Constraints

- Native CT half-open ZYX bounds; use preview ratios to map XYZ points into that frame.
- Preserve existing ROI enforcement and selected-resource authorization.
- No new dependencies or scientific computations.
- Preserve existing uncommitted work; no automatic deployment or broad commits.

## Review Focus

- Unequal preview ratios and upper-exclusive box edges: classify correctly.
- Disjoint assets: show each layer even when their shared ROI is empty.
- Selection changes and failed requests: remove stale colors immediately.
- Missing declarations or wrong CT binding: show unavailable, not uncovered.
- Rotation and layer toggles: keep colors attached to points and preserve ROI controls.

### Task 1: Expose per-input validated regions

**Files:** `services/api/studio_api/services/coverage.py`, `apps/web/src/api/types.ts`, `tests/integration/test_coverage.py`.

**Interfaces:** Extend `InputCoverage.inputs` entries with optional `regions?: RoiBounds[]`. Only attach regions after that input passes CT-frame validation; missing property means unavailable, an empty array means known empty. Keep top-level status/regions semantics unchanged.

- [x] Add integration assertions that each selected input returns its own boxes, top-level regions remain their intersection, gaps survive, disjoint inputs retain separate boxes, and invalid CT binding never returns boxes for the invalid input.
- [x] Run `.venv/bin/pytest tests/integration/test_coverage.py -q` and confirm new assertions fail.
- [x] Attach validated per-input boxes in `input_coverage`; extend the browser type. Inspect route response declarations and update only if they otherwise strip the added field.
- [x] Rerun the coverage integration file; require all passing.

### Task 2: Render selected coverage and controls

**Files:** `apps/web/src/screens/Simple.tsx`, `apps/web/src/screens/RoiPicker.tsx`, `apps/web/e2e/fixtures/reference-ui.ts`, new `apps/web/e2e/scroll-coverage.spec.ts`.

**Interfaces:** Add optional `coverage?: InputCoverage` prop through RoiPicker to Scroll3D. Simple supplies only the current selection's resolved coverage, clearing it while fetching or on error. Per-input parameter names are `fibres` and `lasagna_input`.

- [x] Add browser tests with unequal ratios and disjoint/gapped per-input boxes. Pause rotation and assert cyan/amber/purple pixel classes, grayscale gaps, checkbox effects, and unavailable status. Change selected revisions and simulate a failed response; assert old colors disappear. Exercise half-open edges using deterministic fixture points and confirm rotation changes positions without changing classification.
- [x] Run `npx playwright test e2e/scroll-coverage.spec.ts` from `apps/web`; confirm expected failures.
- [x] Wire current-query coverage into the preview. Cache a two-bit classification per point using native `(z*ratioZ,y*ratioY,x*ratioX)` membership in each box union; do not recompute box membership every frame. Apply approved RGB colors with existing intensity shading, selected by enabled-layer bits.
- [x] Add labeled checkboxes, color/text legend and declared-coverage explanation alongside the preview; label unavailable inputs explicitly. Keep ROI wireframe visually distinct from amber coverage if necessary using a white outline.
- [x] Run `npx playwright test e2e/scroll-coverage.spec.ts e2e/scroll-rotation.spec.ts` and `npm run build` from `apps/web`; require all passing.
- [x] Review the scoped diff for unrelated changes and document verification. Leave commits/deployment for explicit user instruction.

## Plan review

The approved visual design maps to Task 2; separate validated regions and gap/CT semantics map to Task 1. Review-focus cases are covered by the listed integration/browser tests. The current API exposes only the shared intersection, so adding per-input regions is required to distinguish the three colors accurately.

## Implementation verification

- Per-input boxes and independent validation implemented; an invalid declaration leaves the other validated layer visible while shared ROI remains unavailable.
- Point classifier lives in existing `scanPreview.ts` for direct half-open-boundary and unequal-ratio tests. Colors/checkboxes render in Scroll3D, with a white ROI outline and matching legend.
- 383 Studio tests passed; 6 focused browser/classifier tests passed; frontend build/typecheck and touched Python lint passed.
- Fresh reviewer findings addressed. One parallel suite run transiently failed `test_completed_import_is_a_bound_reusable_asset[False]`; isolated and final serial full-suite reruns passed. Cause not established.
- Existing dirty work preserved; no deployment, commit or push.

## Deployment (subsequently authorized)

- Deployed coverage.py and frontend build to self-hosted Linux runner via guarded release `releases/20261112-selected-coverage`, retaining rollback bytes and prior web link.
- API/scheduler/worker PIDs 3849897/3849898/3849899, start token 61210232; identities verified after deployment. Runtime configuration, mount guards, and donor receipt preserved.
- Live MCP coverage query for the registered 175A selected pair returned 64 Lasagna crop boxes and the declared fibre box Z1490–11485, with known shared coverage.
- Authenticated TLS HTML/JS/CSS hashes match the local build; deployed Python hash verified; worker ONLINE. No scientific run launched; live browser rendering not manually rechecked.
