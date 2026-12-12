# Mesh Viewer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans
> inline, task by task, with one final fresh-context review. The user explicitly
> requested implementation after approving the design; no further plan approval
> loop. No commits or cleanup.

**Goal:** Replace Viewer with a read-only, four-mode full-mesh/CT-texture viewer.

**Architecture:** A project-authorized catalog resolves committed CLI geometry,
UV and CT publications into immutable model descriptors. Read-only endpoints
serve original OBJ or bounded binary arrays and existing texture pixels; a worker
and WebGL2 canvas display all admitted triangles without scientific processing.

**Tech Stack:** Existing FastAPI, NumPy/Pillow/SQLite, React/TypeScript, WebGL2,
Web Workers, pytest and Playwright; no new runtime dependency.

**Spec:** `docs/superpowers/specs/2026-11-17-mesh-viewer-design.md`

## Global Constraints

- Four modes: `3d`, `flat`, `3d-ct`, `flat-ct`; no CT adjustments or automatic jobs.
- Preserve frames, masks, geometry, cuts, raw inputs, all admitted faces and originals.
- Keep `/viewer` and explicit existing run/mesh links; rename labels only.
- Encoded geometry256MiB; display working set512MiB; texture4096×4096RGBA.
- Missing/unsupported products remain explicit; no fabricated texture or fallback flattening.
- Existing CLI owns algorithms; no scientific package edits, commits or cleanup.

## Review Focus

- Stale/cross-project model selection must not show another run's geometry/texture.
- Receipt/hash-correct but mismatched UV/topology must not texture unrelated geometry.
- Genuine observed zero and original mask codes0/1/2/3 must remain distinct.
- Large/seamed geometry must be admitted before allocation and never silently reduced.
- Aborted loads/context loss must release memory and leave usable download/error states.

## Files and shared contract

Backend: create `services/api/studio_api/services/mesh_viewer.py` (catalog/binding),
`mesh_viewer_formats.py` (bounded format readers), and
`services/api/studio_api/routers/viewer.py`; register router in `main.py`.
Frontend: create `apps/web/src/mesh/geometry.ts`, `mesh.worker.ts`,
`MeshCanvas.tsx`; replace `screens/Viewer.tsx` and update navigation/link copy.
Tests: new `tests/unit/test_mesh_viewer_formats.py`,
`tests/integration/test_mesh_viewer.py`, `apps/web/e2e/mesh-viewer.spec.ts`;
update connected existing navigation/viewer/extractor expectations.

GET `/v1/projects/{project_id}/runs/{run_id}/mesh-models?limit=50&cursor=...`
returns `{models:MeshModel[],next_cursor}`. GET same path `/{model_id}` resolves
one model (including a linked relative `mesh` path via list query `mesh`).
GET `/{model_id}/components/{part}` has fixed parts `geometry|texture|original`.
All routes require ViewerProject, use the actual attempt output root and no writes.

`MeshModel` has `{id,name,path,format:"obj"|"packed",binding,bytes,faces?,
modes:Record<ViewMode,{available:boolean,reason:string|null}>,texture?:{
width,height,uv_to_pixel:[a,b,c,d,e,f]},notice?:string}`.
IDs are URL-safe digests of server-resolved relative publication identities.
Never expose/accept absolute paths or external OBJ material URLs.

OBJ response is original bytes. Packed response: LE uint32 JSON-header byte
length, padded-to4 UTF8 JSON header, then contiguous typed buffers. Header schema
`studio-mesh-display-v1`, `arrays:{positions,indices,flat?,texcoords?}` each
`{offset,count,item_size,dtype}`; offsets relative to data section. positions
float32Nx3,indicesuint32Fx3,flatfloat32Nx2,texcoordsnormalizedfloat32Nx2.
Header preserves `center_xyz`/`flat_center` for display-only recentering and
declares vertex/face counts. Texture response is verified existing PNG, or its
read-only RGBA representation using the saved validity mask; no CT volume read.
All component responses bind `X-Studio-Mesh-Binding` to the selected descriptor.

### Task 1: Bound CLI publications and read-only serving

**Interfaces:** `list_models(session,run,limit,offset,mesh=None)->(list[dict],bool)`,
`resolve_model(session,run,model_id)->dict`,
`component(session,run,model_id,part)->Response`; internal bounded readers return
positions/faces/UV and texture transform from existing publication families.

- [ ] Write RED tests for raw OBJ, linked-chart atlas, successful surface-export,
  original/matrix levels, all mode states and explicit missing texture/UV.
  Assertions: mask2 observed, zero preserved; unrelated PNG/UV/topology rejected.
- [ ] Run `uv run python -m pytest tests/unit/test_mesh_viewer_formats.py
  tests/integration/test_mesh_viewer.py --tb=short`; expected missing-module/route failures.
- [ ] Implement bounded metadata/NPZ/SQLite/PNG reads with existing helpers,
  `allow_pickle=False`, stable handles/stat snapshots and receipt identities.
  Metadata catalog does not repeatedly hash all payloads; validate content while
  consuming it for display against declared hashes, not an unrelated pre-scan.
- [ ] Implement family bindings/transforms from spec, all-face canonical arrays,
  pixel-centre coordinates, observed-only alpha and packed responses. Retain
  originals and separate raw meshes from charts; no source writes or new artifacts.
- [ ] Add project/viewer GET-only, traversal/symlink, mutation, live-journal,
  failed-gate, array/ZIP/image budget and retry-root regressions.
- [ ] Regenerate API schema using existing generator and verify
  `uv run python -m pytest tests/contract/test_generated_client.py
  tests/unit/test_mesh_viewer_formats.py tests/integration/test_mesh_viewer.py`;
  expected all PASS.

### Task 2: Off-thread geometry and full-mesh WebGL2

**Interfaces:** `MeshGeometry` contains typed positions/indices/optional flat/
normalized texcoords plus original centres and face count. Worker accepts
`{url,headers,model}`; returns geometry with transferables or bounded error.
`MeshCanvas` accepts `{geometry,mode,texture?,onError}` and owns all GPU resources.

- [ ] Write RED browser checks for OBJ seams/negative indices, malformed/
  nonfinite indices, packed offsets, bounded payloads and no face sampling.
- [ ] Run `npx playwright test e2e/mesh-viewer.spec.ts --reporter=line` with
  isolated output under this plan's `.superpowers/sdd` directory; expected RED.
- [ ] Implement incremental/two-pass OBJ parsing in `geometry.ts` without
  splitting the entire text into lines; validate counts/budgets before allocation.
  Preserve all triangles, seams, supplied UV and centres; worker performs fetch/
  decode/normal preparation away from main thread and transfers buffers.
- [ ] Implement WebGL2 indexed drawing, simple shaded untextured geometry,
  unlit nearest-filter CT with neutral unsupported pixels, flat face-on camera,
  pointer/keyboard navigation/reset, resize and context-loss/disposal handling.
- [ ] Add asymmetric coordinate-coded texture assertions, original mask
  transparency, emitted face counts above40000, large inputs, cancellation and
  unavailable WebGL. Use actual software WebGL where hardware-independent
  deterministic checks are needed; do not replace the critical path with mocks.
- [ ] Run focused browser checks and `npm run build`; expected PASS.

### Task 3: Mesh viewer integration and old-link compatibility

**Consumes:** Task1 descriptor/endpoints and Task2 worker/canvas interfaces.
**Produces:** Four-mode read-only ViewerScreen at existing `/viewer`.

- [ ] Write RED browser cases for all four modes, missing/failed products,
  paginated runs/models, linked run outside recent page, project switch and
  viewer-role GET-only behavior; no POST on any viewing action.
- [ ] Run focused browser tests; expected old Viewer heading/controls to fail.
- [ ] Replace current canvas/40k-face/32MiB path with worker/canvas. Keep one
  selected model resident, cancel obsolete loads and clear stale data immediately.
  Fetch texture only when CT is selected; show saved limitations, measured counts
  and original download. Update types/generated operations/navigation/link labels.
- [ ] Update old viewer/navigation/extractor tests and preserve plain mesh deep
  links. For legacy `view=sheets`, show honest new default with compatibility
  notice; rendered image downloads remain accessible through existing run outputs.
- [ ] Run connected viewer/extractor/navigation browser suites and build;
  expected PASS with only documented existing warnings.

### Task 4: Final review and acceptance evidence

- [ ] One read-only fresh-context increment review; fix consequential findings
  in one RED→GREEN pass. Preserve all unrelated existing dirty work.
- [ ] Run `uv run python -m pytest --tb=short`, relevant Ruff, API generator check,
  connected browser suites and build. Record every failure, not only new ones.
- [ ] Read existing Paris4 OBJ from completed run
  `fcb1d330-97db-4fd3-aaaf-e3a635f5c426`; no extraction. Validate all
  1051165 vertices/2102206 faces,72154584 encoded bytes and no reduction.
- [ ] Exercise four modes with deterministic CLI-produced fixtures and, only if
  already authorized/available, an existing real CT-textured publication. Record
  missing real texture/browser authentication explicitly rather than generating it.
- [ ] Report implementation/verification honestly. Leave production untouched;
  User subsequently requested “Let me know once deployed”; deploy after verification
  with a fresh idle/claim gate, retained rollback and unchanged scientific runtime.
