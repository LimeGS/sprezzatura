# Lasagna streaming import implementation plan

> **For agentic workers:** Use executing-plans inline and test-driven-development. Keep the existing uncommitted coverage work and `tmp/` artifacts intact.

**Goal:** Import a Lasagna manifest URL as a usable Studio asset and read only ROI-required channel chunks through the existing CLI `vc_reader` transport.

**Architecture:** Add a metadata-only `lasagna_stream` mode to the existing import jobs. Store the original manifest/provenance and a managed CLI-compatible manifest with absolute channel URLs, a verified CT grid identity and an explicitly recorded user binding assertion when the producer omitted `ct_source`. Existing Simple/Expert resource selection, coverage and CLI readers consume that managed manifest; streaming plans require a usable native reader and a bounded server-owned cache.

**Tech Stack:** Existing FastAPI/SQLAlchemy/httpx/React and the CLI's already-pinned `ct` extra (`vc-reader` at villa `baf5e605bb42a3d55a62b7c5c728e0908137225c`). No new general client or Gradio dependency.

**Spec:** User-approved URL-import description in this conversation; concrete invariants below.

## Global Constraints
- No TAR bundle download, no `/make_field`, no ZeroGPU use or HF-token collection.
- Fetch bounded JSON metadata only at import. Initial supported provider is the public `SharpMeow/lasagna-fields` HF bucket; do not enable general remote imports or private URLs.
- Validate every manifest/provenance/channel metadata URL and redirects; forbid path escapes, credentials and arbitrary query strings on source URLs. Redirects may only target public HF delivery hosts, never arbitrary/private hosts.
- Require all four channels (`nx`, `ny`, `cos`, `grad_mag`); retain their distinct `scaledown` values independently of CT level 0.
- A missing producer CT identity requires an explicit confirmation against the selected CT, recorded as user-supplied binding, never inferred from shape alone. Verify the actual native CT identity and channel-grid shapes.
- Preserve original producer JSON and imported metadata hashes; rewrite only the managed execution manifest. CLI snapshots and encoded-byte ledgers record actual consumed remote data and enforce resume integrity.
- Preserve crop unions and reject validity masks until supported. Merge only exactly adjacent/overlapping boxes with identical extents on the other axes, never bridge gaps.
- Existing fields, Demo, imported local inputs and ordinary remote-reference policy keep their current semantics.
- Streaming planning blocks without usable `vc_reader`; cache must be at least 0.25 GiB (the native Volume activation floor), default 2 GiB, and server-owned. Explicit smaller budgets produce an error rather than a portable fallback.

## Review Focus
- Relative group/provenance URL escape or redirects to private endpoints.
- Partial/malformed metadata or missing channels; don't materialize a seemingly usable asset.
- Producer identity conflicting with user CT selection, or silently adding CT and channel pyramid levels.
- Recorded original provenance versus managed binding; mutable remote chunks must remain resume-bound.
- Import UI project switching and selection of the resulting resource without changing Demo/field behavior.

### Task 1: Metadata-only import and coverage
**Files:** create `services/api/studio_api/services/lasagna_stream.py`, `tests/integration/test_lasagna_stream.py`; modify `schemas.py`, `services/resources.py`, `services/coverage.py`.
**Interface:** `materialize_stream(session, project_id, request, destination) -> (manifest_path, inspection)` called from the import job. Request adds `stream_ct_revision_id` or `stream_scroll`/`stream_scan`, and `confirm_ct_binding`. Managed revision remains a `receipt`, with `inspection.streaming_lasagna = true`.
- [x] Add failing tests for metadata-only import, full CLI CT identity, channel resolution/scaledown, crop merging without holes, source mismatch, confirmation, URL security and unchanged remote policy.
- [x] Run `.venv/bin/python -m pytest tests/integration/test_lasagna_stream.py -q`; observe missing-mode failures.
- [x] Implement bounded/safe metadata loading and managed manifest storage through existing resource revisions.
- [x] Run the new tests and backend suite; expect PASS.

### Task 2: Runtime and UI
**Files:** modify `services/plans.py`, `services/capabilities.py`, `apps/web/src/screens/Resources.tsx`, `apps/web/src/screens/Simple.tsx`; regenerate API schema; create browser streaming import regression.
**Interface:** planning recognizes the revision's streaming flag, probes the CLI Python for the real native module/disk-budget API, and assigns the managed shared cache. Assets offers a streaming mode with manifest URL, CT selection and explicit alignment confirmation; Simple lists the resulting receipt and links to import.
- [x] Add failing preflight and browser tests for missing native transport, small cache budgets and URL/CT/confirmation payloads.
- [x] Implement the controls and native runtime guard; install only the already-pinned CLI `ct` dependency on the deployed runtime, without changing unrelated environments.
- [x] Run backend, browser, lint/types/build and contract/client checks; expect PASS (initial candidate: 190 backend tests, 25 browser tests).

### Task 3: Review and bounded live verification
- [x] One independent whole-change review; fix important findings with RED→GREEN regressions.
- [x] Read a tiny ROI from the supplied PHerc0483A source using actual `vc_reader`, recording native transport, requested chunks, bounded cache use and replay equality; never launch a full-scroll computation.
- [x] Deploy via the existing private tunnel with a backup; verify authentication, import/selection and coverage. Preserve previous coverage work; no merge/push without user choice.

### Review follow-up: execution trust boundary
- [x] Reproduce import acceptance of malformed layout/codec configuration with nine failing integration cases.
- [x] Reject invalid order/separators and non-raw/non-Blosc codecs; validate full Blosc configuration. All 32 streaming import tests pass.
- [x] Prove an oversized Blosc header cannot reach the decompressor on either Volume read path; valid raw/Blosc reads preserve samples.
- [x] Protect execution-time metadata and native cache revalidation; send native cache misses through an authenticated loopback relay. Native redirect failures cannot become authoritative sparse fill.
- [x] Run native security and existing native transport regressions on Linux: 30 passed (isolated candidate; pytest installed under its temporary test-libs only).
- [x] Independent follow-up review and final protected native/offline smoke.
- [x] Re-freeze final CLI identity and rerun full verification before deploy.

## Ledger
- Ruling: Build inline on the current Studio feature branch and leave prior uncommitted work intact; the existing CLI reader already implements remote bounded channel reads, so avoid inventing a second reader or changing the numerical pipeline.
- Ruling: A user-confirmed CT binding is explicit provenance, not a claim that the producer supplied an identity. Original manifest and receipt stay available alongside the managed wrapper.
- Ruling: Initial streaming URLs are limited to the supplied public HF bucket; arbitrary remote ingestion remains disabled. Expansion to other hosts needs a separately reviewed policy, not a generic allow-all switch.
- Ruling: Extend the existing CLI reader with optional per-channel metadata digests, a required-transport declaration and a capability version. Without these checks, imported metadata could change before execution or a missing reader could silently fall back. Legacy manifests remain unchanged; this adds validation, not a new reader or numerical method.
- Review changed the execution boundary: required-transport manifests now use streaming contract 2, with protected metadata/revalidation requests, an authenticated loopback relay around the pinned native redirect-following GET, and raw/Blosc-only bounded decoding. Native cache paths and receipts remain keyed by the original channel URL. Legacy manifests retain their existing network/codec behavior.
- User clarification: Assets means components (AFV files, Lasagna, Winding Fields, Meshes, Flattened sheets, Renders), not receipt/bundle file formats. This defines the scientific taxonomy; no filesystem-wide discovery was authorized.
- Assets now exposes `component_kind` separately from unchanged storage `kind`, classifying registered revisions from their inspection metadata. Simple filters show the six scientific categories, retaining CT and Other; Expert retains raw formats. No arbitrary receipt is labelled Lasagna, and no per-file output discovery is claimed. Eleven backend component cases and the browser taxonomy regression pass.
- Follow-up review closed proxy interception, slow upstream retry poisoning and Python-optimization capability bypass. Upstream bytes are bounded/validated before native's loopback stall timer starts; both NO_PROXY spellings retain their effective exclusions and add loopback. A local disconnect cannot become a policy failure or leak a returned native descriptor. Final native/security suite: 33 passed on Linux; reviewer independently passed proxy-preservation regressions.
- Final real managed-manifest read: 99.427 s cold, 2,738,565 bytes downloaded, five native readers, 4,096 supported samples; 0.052 s offline, zero downloads, five identical hashes, streaming contract 2. Evidence: `/mnt/bulk/vesuvius/winding-field-studio-20261109/tmp/stream-secure-RZxip1/STREAM_FINAL_RESULT.json`.
- Final Studio verification: `make verify` passed 213 backend tests, lint, types, generated-client/contract checks and production build; full Playwright suite passed 26 tests. Production bundle: `index-v2Jor2J4.js`.
- Deployed after confirming no active runs and matching reviewed remote source hashes. Backup: `/mnt/bulk/vesuvius/winding-field-studio-20261109/backups/lasagna-stream-20261109T193925Z.tar.gz`. All 12 deployed source/contract hashes match the verified candidate, deployed CLI imports streaming contract 2, and `pip check` passes. Existing preview/Caddy listeners and authentication remained unchanged.
- Live authenticated browser imported `PHerc0483A · streamed Lasagna`, filtered it as Lasagna, selected it in Simple and preflighted native ROI `[7000,7016,4400,4416,6000,6016]` to READY with the server-owned cache. Resource `39f57204-c65b-44e5-bb4d-a6ece9b9894e`; revision `38abd8f3-f0ad-4a4e-ac4f-98a2e66aa242`; plan `84a0bc67-9640-4cc7-9f3a-8d837ed3b3a9`. Browser errors: none. Unauthenticated and dev-header-only requests both return 401. Evidence: local `live-lasagna-stream-result.json` and screenshot under the approved OpenCode temp directory. Start run was deliberately not clicked.
- Limits retained: full-scroll/GPU/scientific reconstruction quality and actual Docker execution remain unverified. Assets classification covers registered components, not automatic per-file discovery of outputs. Both repositories' changes remain uncommitted; no merge or push was performed.
- Full CLI follow-up log: `/private/var/folders/s_/nnzqmcgs1sdffgsfx68wj7wr0000gn/T/opencode/lasagna-stream-cli-final.log`: 56 failed / 1,702 passed / 77 skipped. Fifty-five failures match clean HEAD; `tests/test_uvw_performance.py::test_parallel_publication_resume_and_worker_error` additionally rejected changed implementation identity while source edits were occurring. Its isolated rerun after edits passed (95.03 s); `workflow.implementation_sha()` hashes package files, so concurrent source editing invalidates this resume contract. Final targeted local run: 71 passed / 5 native-only skipped / 10 deselected. Do not describe the full CLI suite as green.
- CLI comparison before the security follow-up: modified suite 55 failed / 1,695 passed / 75 skipped; clean HEAD 56 failed / 1,691 passed / 75 skipped. All 55 modified failures also occur in clean HEAD; the baseline additionally failed `test_native_slim.py::test_base_distribution_installs_pinned_slim_without_tiff_extra`. Missing `igl`/`matplotlib`, disk reserves and platform/process failures are not a green CLI suite. Final post-follow-up suite is running separately.
- Native dependency installed from a clean snapshot of pinned villa `baf5e605bb42a3d55a62b7c5c728e0908137225c`, built for the deployed Python 3.12 with CUDA disabled. Existing Python 3.13 historical artifacts were not overwritten. The CLI venv lacked pip; standard-library ensurepip bootstrapped the installer in that venv only.
- Initial real-source check: 16³ PHerc0483A samples at native ZYX `[7000,4400,6000]`, 4,096 supported samples, all five readers reported `vc_reader.DiskCache`, 2,738,565 payload bytes downloaded; offline replay downloaded zero and preserved five hashes exactly (105.665 s cold / 0.061 s offline). Evidence: `/mnt/bulk/vesuvius/winding-field-studio-20261109/tmp/lasagna-stream-check-757jbx3i/RESULT.json`. This checks streaming, not full-scroll performance or scientific reconstruction quality.
