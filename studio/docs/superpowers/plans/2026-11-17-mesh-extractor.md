# Mesh extractor implementation plan

> **For agentic workers:** Execute in this existing isolated worktree, with parallel
> source-reader/UI tasks and inline API integration. Use TDD and a final new-scope
> review. User requested end-to-end delivery without more intermediate approvals.

**Goal:** Implement, deploy and prove the Mesh extractor for NPY, pinned streamed
Zarr v2, and stable diagnostic checkpoints.

**Architecture:** One curated `prepared.field.mesh` recipe uses existing Studio
plan/run/admission and the existing CLI tiled `extract_mesh` algorithm. A trusted,
Studio-owned extraction launcher supplies a read-only Zarr source when needed;
no active scientific package is patched. Source revisions/checkpoints and stream
metadata are frozen and revalidated at plan/create/claim.

**Tech stack:** Existing FastAPI/SQLAlchemy, React/TypeScript, numpy/numcodecs/httpx,
CLI mesh extraction; pytest and Playwright. No new framework or dependencies.

**Spec:** `docs/superpowers/specs/2026-11-17-mesh-extractor-design.md`

## Global constraints

- Preserve active 175A science, all inputs, checkpoints, runtime identity and prior dirty work.
- No commits, cleanup, solver changes, automatic renders/flattening or broad dataset download.
- Geometry XYZ / array ZYX; preserve raw phi and valid support, including genuine zero.
- `observed` sentinel on the linked dataset is unavailable, not a mask.
- Project/role boundaries, URL/path safety, bounded IO/cache and stale-plan rejection are mandatory.
- Activate backend only under a verified idle/claim gate; do not stop/pause science.

## Review focus

- Source resume/mutation between plan, create and worker claim must reject.
- Remote pin/checksum/mask/edge-chunk errors must never publish a complete mesh.
- Display-only cached state must never enable a stale or cross-project launch.
- No private URL/token or server filesystem path accepted from the browser into argv.
- Completed geometry is diagnostic, not physical or numerical field qualification.

## Interfaces shared by tasks

- GET `/v1/projects/{project_id}/mesh-sources?cursor=...` returns
  `{sources: MeshSource[], next_cursor:string|null}`. Source:
  `{id,name,kind:"npy"|"chunks"|"zarr",available,reason,diagnostic,geometry}`.
  IDs are `asset:<revision_id>` or `run:<run_id>`; geometry has
  frame, voxel_um, origin_xyz, spacing_xyz, shape_zyx, sheet_step.
- POST `/v1/projects/{project_id}/mesh-streams`, body `{url,name?}`, registers
  bounded metadata and returns a source. Operator/admin only.
- Existing plan/run endpoints take recipe `prepared.field.mesh`,
  parameters `{source_id,levels,geometry?,support_policy,execution?,diagnostic_ack}`,
  input_revisions `{}`. Source resolution is server-only.
- Frozen source descriptor: `{id,kind,geometry,field,binding,diagnostic}`.
  NPY/chunks `field` is the existing CLI artifact descriptor. Zarr `field`
  references a small local hash-bound stream descriptor, not volume data.
- `studio_adapters.zarr_field.inspect_stream(url, ...) -> dict` resolves/pins
  public HTTPS/HF metadata. `ZarrFieldSource(descriptor, *, cache_dir, cache_bytes,
  memory_bytes, ...)` supports context management, identity, shape, origin,
  spacing, read(lo,hi)->(float64 values,bool support), validate(hashes=False).
- `studio_adapters.mesh_extract.main(argv=None)` trusted standalone launcher
  uses the existing FieldSource/extract_mesh, validates frozen config and produces
  real mesh outputs only. CLI installed source bytes stay unchanged.

## Task 1 — Pinned read-only Zarr source and extraction launcher

Files: new `packages/adapters/studio_adapters/zarr_field.py`,
`packages/adapters/studio_adapters/mesh_extract.py`,
`tests/unit/test_zarr_field.py`, `tests/integration/test_mesh_extract_runner.py`.

- [ ] RED: metadata-only pinning, sentinel handling, exact NPY parity, boundary
  masks/zero/padded edges, corruption, missing chunk, bounded cache, safe URLs.
- [ ] Verify failure, then implement with existing codecs and mesh algorithm.
- [ ] Cover real mesh-only lifecycle, source/config identity, STOP/resume, failures.
- [ ] Run focused tests; retain independently derived expected fixtures.

## Task 2 — Source catalog, frozen admission and mesh recipe

Files: new `services/api/studio_api/services/mesh_extraction.py`,
`services/api/studio_api/routers/mesh.py`; modify `main.py`, recipes,
`plans.py`, `runs.py`, `worker_service.py`, output discovery if needed.
Tests: new `tests/integration/test_mesh_extraction.py`.

- [ ] RED: paginated sources, project/role authorization, unknown geometry,
  explicit diagnostics, forbidden active donors, source changes, resume races,
  exact config/argv, disjoint output, idempotency and current admission.
- [ ] Implement shared metadata-only source resolver at plan/create/claim.
- [ ] Register streams as existing Resource/Revision/Location records with a
  small local descriptor and field component taxonomy, not a copied volume.
- [ ] Integrate recipe with frozen surface config; filter recipe-only values.
- [ ] Compile trusted launcher with admitted interpreter and server-owned config.
- [ ] Reuse existing donor-consumer locking for producer actions.
- [ ] Run connected backend tests and Studio suite.

## Task 3 — Sidebar, extraction page and output navigation

Files: new `apps/web/src/screens/MeshExtractor.tsx` and
`apps/web/e2e/mesh-extractor.spec.ts`; update `App.tsx`, `router.tsx`, `ui.tsx`,
API schema/types, and Viewer deeplinks.

- [ ] RED: both nav modes, asset/run selection, streamed registration, levels and
  ranges, geometry, diagnostics, preflight invalidation, submit once, viewer roles,
  project switch, outputs/download/deeplink, failures and mobile navigation.
- [ ] Implement using shared UI/API/query/RunMonitor patterns, no viewer rewrite.
- [ ] Preserve originals and preview limits; show measured job state only.
- [ ] Run new and connected browser tests; build.

## Task 4 — New-scope review, deployment and real checks

- [x] One read-only review of this increment; single test-first fix pass.
- [x] Verify synthetic NPY/Zarr extraction geometry parity and native checkpoint
  handling without touching actual science.
- [x] Run bounded real 175A Zarr reader smoke (two phi/valid spatial chunks max,
  encoded32MiB max), no full-field preload.
- [x] Stage exact candidate API/adapter/static artifacts; preserve rollback.
- [x] Check all active science/claims and activate only safely; never signal a
  shared process group or alter active worker/scientific modules.
- [x] Register verified Paris4 coarse copy on fast4 if needed, using Studio.
- [ ] Through Studio run controls, perform one raw-phi0 Paris4 mesh extraction;
  verify nonempty OBJ, metadata, output download and deployed UI.
- [ ] Report implemented/deployed only on actual evidence; disclose a real blocker
  rather than claiming staging is end-to-end completion.
