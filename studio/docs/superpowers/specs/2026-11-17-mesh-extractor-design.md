# Studio Mesh extractor

Status: design for approval. No implementation, extraction or deployment yet.

## Intent and agreed scope

Add **Mesh extractor** to Studio's sidebar in both Simple and Expert views.
Provide the complete flow from selecting an existing field to creating and
inspecting 3D mesh extractions, without constructing another field.

The user wants this reusable across fields, not hardcoded to a scroll, and
selected **Paris4 coarse** for the real end-to-end test. The user also approved
stable stopped/nonconverged checkpoints as diagnostic sources. Active mutable
fields must not be read for extraction. The user subsequently explicitly required
**NPY and streamed Zarr v2 fields**, giving the public
`LimeGS/winding-field-PHerc.175A-Q1-138.24um` Hugging Face dataset as the Zarr example.

Reuse the existing UI styling, resource catalog, plan/run APIs, worker scheduler,
CLI mesh extraction, run monitoring, outputs and 3D Viewer. No mockups, new mesh
algorithm or framework migration; reuse installed codecs/dependencies.
The read-only Zarr source adapter may extend a **separate candidate extraction
runtime**, never the active scientific package, solver or installed runtime.
Preserve all earlier uncommitted work; no commits, cleanup or source mutation.

## Sources and compatibility

The field picker lists project-authorized:

- Registered `field_array` NPY revisions.
- Registered Zarr v2 field descriptors, including immutable remote Hugging Face
  datasets streamed over HTTPS.
- Registered compatible `field_blocks_checkpoint` revisions.
- Saved native block checkpoints from exited Studio workflow attempts.

Paginate input inventories rather than hiding sources after the first page.
Show source name, format, shape, geometry availability and scientific status.
Unavailable, actively written or unsupported sources have a specific reason,
not a misleading empty list or silently coerced format.

“Any field” means any compatible source across datasets, not every file format.
Support NPY, streamed Zarr v2, and the already-agreed stable native checkpoints.
The currently installed CLI `FieldSource` accepts only `npy` and `chunks`;
Zarr is an explicit new read-only input capability, not an already working path.
Do not silently convert a remote Zarr field into a dense NPY download.
Zarr v3, arbitrary codecs, mutable unversioned remote sources without an
admissible immutable identity, and experimental checkpoint formats are excluded.
NPY files lacking geometry can be selected but cannot launch until the user
supplies the missing explicit geometry. Stable native checkpoints must have
producer-compatible metadata and enough supported cells; no invented geometry.

No client filesystem paths reach CLI arguments. Resolve resource revisions and
run/attempt IDs through Studio's existing project authorization and safe roots.
Frozen requests bind the exact resource revision or checkpoint SHA/attempt,
source geometry, selected levels and support policy.

For a stopped source, require a terminal run and exited latest attempt, with no
writer/import/resume/consumer that can mutate that same source. Revalidate at
preflight, run creation and claim. Use the existing donor/consumer coordination
pattern so producer Resume/retry cannot race a queued or active mesh consumer.
The CLI's existing source hash/stat validation remains in force. A changed
source blocks the job; it is never silently rebound to the newest checkpoint.

Extraction writes only a new mesh-run workspace. Preserve the source checkpoint,
block payloads, NPY, sidecars, receipts and original scientific/publication status.
Do not copy an entire native field just to expose it in the picker.

## Page behavior

Route: `/mesh-extractor`, visible as **Mesh extractor** in both sidebars,
including keyboard/mobile navigation. Project switches reset source, admission,
draft extraction and displayed job state so nothing crosses project boundaries.

1. **Field source.** Search/select an asset or saved checkpoint. Include an Assets
   link for registering another field through existing import controls. Add a
   **Zarr v2 stream** registration flow accepting a Hugging Face dataset URL or
   supported versioned HTTPS source. Show repository/revision, array paths,
   grid metadata and streaming/cache mode before registration.
2. **Extraction settings.** Enter one or more raw field isovalues. A list and a
   start/end/positive-step range are two entry modes for the same validated list.
   Expand ranges with an explicit count, bounded to the CLI's 4096-level limit;
   reject blank, nonfinite, duplicate and zero/negative-step input, and ambiguous
   simultaneous modes. Bounds are inclusive only where the step actually reaches
   the end; never fabricate an extra endpoint.
3. **Geometry.** Show original frame, XYZ origin/spacing, ZYX shape, units and
   calibration when known. Preserve producer metadata exactly. Do not silently
   multiply by `voxel_um`, rescale raw phi, assume CT alignment or replace unknown
   spacing with 1. Missing NPY geometry requires user-declared frame and positive
   units/spacing, with finite origin (explicit zero default permitted).
4. **Advanced settings**, collapsed: existing CLI tile, level batch, field cache,
   mesh-memory and disk-reserve budgets. Defaults come from the existing CLI.
   For chunk sources, expose **Stored field support** (default) versus
   **Observed-only support**. Explain that missing/invalid cells remain holes.
   For Zarr, use the declared `valid` array and finite `phi`, with observation
   support offered only when genuinely available. Keep encoded disk-cache and
   decoded-memory budgets separate; show their bounds without promising an ETA.
   No smoothing, decimation, component deletion or resampling.
5. **Preflight and launch.** Operator/admin only. Show requested level count,
   pinned source, geometry and support, resource requirements, warnings and clear
   errors. Start requires current successful preflight for the exact request.
   Changing source, levels, geometry, support, settings or project invalidates
   admission; late responses cannot re-enable Start. Idempotent submission creates
   one independent Studio `wf.prepared_mesh` run, never `wf.run` or surfaces/render.
6. **Progress and results.** Show the submitted job's actual lifecycle, measured
   counters if available, logs, errors and links to its existing Run detail.
   Reuse existing Stop/Resume behavior only where admitted by the mesh producer.
   Do not invent percent, ETA, completed meshes or scientific success.
   Keep the new job on the extractor page so its output list is easy to find.
7. **Meshes.** List actual completed OBJ outputs with level labels and file sizes;
   offer download and an **Open in 3D Viewer** link selecting that job/mesh and the
   mesh tab. Reuse the existing viewer and its explicit size/face-preview limits;
   never simplify downloaded geometry to satisfy a browser preview limit.

Stopped/nonconverged/unknown-verification sources require an explicit diagnostic
acknowledgment before launch. Derived outputs retain source status and provenance;
successful extraction is not convergence, publication readiness or physical-sheet
validation. Do not mark an imported field verified merely because its bytes hash.

## Streamed Zarr v2 contract

Stream requested regions through a bounded, read-only source adapter into the
existing tiled mesh extractor. Do not add another marching-cubes implementation.
Metadata inspection/registration/preflight fetch only bounded metadata, not a
volume scan. Extraction fetches chunks as needed; a full-domain extraction can
eventually visit every spatial chunk, but must never preload the full field or
materialize it as an intermediate NPY.

For the linked Hugging Face bundle, resolve a branch/tag to an immutable commit
before registration and pin it in the resource revision, plan, cache keys, job
receipts and resume identity. All subsequent URLs use that revision, never a
moving `main`. Changing the URL/revision invalidates preflight.

Validate `field.json`, `COMPLETE.json`, its declared manifest hash/size and
binding, array metadata and applicable chunk receipts. Each fetched encoded
chunk must match its expected byte count/hash before decoding/caching. Missing,
corrupt, truncated, wrong-shaped or wrong-revision chunks are errors, never
implicit fill values or invented zero field. Scalar zero is valid.

The user supplied this concrete acceptance fixture, inspected metadata-only:

- Dataset: `LimeGS/winding-field-PHerc.175A-Q1-138.24um`.
- Inspected immutable commit: `6c5a4df66245d28671dc6f4c6cd31897ac5aa7ba`.
- Bundle schema: `winding-field-zarr-v1`; arrays `field.zarr/phi` and
  `field.zarr/valid`. `field.zarr/observed` is explicitly unavailable support:
  an all-zero sentinel, **not** a reason to discard the field.
- Grid ZYX `[201,587,587]`, chunk ZYX `[128,128,128]`, 50 spatial chunks.
- `phi` dtype `<f4`, `valid` dtype `|u1`; Zarr v2, C order, hierarchical `/`
  chunk keys, Blosc/Zstd with bitshuffle. `phi` fill is NaN; `valid` fill is 0.
- Frame `PHerc0175A/20250521115057`, XYZ origin `[0,0,0]`, XYZ spacing
  `[16,16,16]` CT L0 units, `voxel_um=8.64`, `sheet_step=1.0`.
  Physical spacing is 138.24 µm. Preserve frame/units without double scaling.
- Valid support excludes Z padding at CT L0 Z=3200. Coverage is Q1, not the
  whole scroll. Do not bridge invalid cells; retain all legitimate components.
- `DATA_UPLOAD_COMPLETE` is storage status only; physical/scientific acceptance
  and field-coverage certification remain false.

Support the linked bundle format plus compatible versioned 3-D Zarr v2 sources
with explicit scalar-array selection, geometry and optional genuine mask.
For sources without the published bundle contract, require a frozen metadata/
object-identity descriptor; per-object strong identity/hash must be available or
registration explains why the source cannot be safely pinned. Never claim the
bundle's checksum verification for an ordinary array lacking that evidence.
An absent optional mask means finite stored support, not physical validation.
A declared mask cannot be silently ignored or replaced if missing.

Respect ZYX indexing, original dtype, XYZ geometry, edge/padded chunks, byte
order, C/F order and valid v2 chunk separators using existing tested codec/Zarr
facilities where suitable. Reject object dtypes, unsupported filters/codecs,
dimension/path escapes and incompatible masks before output publication.
Bound individual responses, decoded chunks, retained cache, prefetch/concurrency,
aggregate metadata and cache disk usage. Use safe atomic cache writes and
identity-aware cache keys. Preserve original field values, masks and resolution.

Use existing URL-validation/transport safety patterns: HTTPS, approved source
hosts, safe redirects and network destinations, bounded reads/timeouts, and no
URLs containing credentials. Public datasets require no token. Any future private
access uses server-held credentials, never browser tokens or tokens embedded in
frozen requests, URLs, logs or receipts. Do not broaden existing Lasagna URL rules
to make a field URL pass. Offline operation may use verified cached chunks; a
missing chunk fails explicitly, never triggers a covert full download.

## Implementation boundaries

Add the smallest curated field-to-mesh recipe over `wf.prepared_mesh` and reuse
the existing generated `winding-surfaces-v1` configuration pattern. It must emit
only a mesh bundle/OBJs, not automatic renders, flattening, SLIM or CT sampling.
Preserve the earlier Simple existing-field surfaces workflow.

Extend server-side source resolution and admission for native stable checkpoints;
prefer one shared resolver used by picker/preflight/create/claim over duplicated
checks. Source selection is catalog/metadata based, never broad filesystem scans.
Do not automatically rehash resource payloads in Studio admission; retain the
existing import/manual-verification policy and CLI's own scientific checks.
For remote streams, validate only metadata/pinned identities at Studio admission
and verify payload hashes lazily when those chunks are actually read. Expose a
runtime capability gate for the new Zarr reader. Build/test any required CLI input
adapter in an isolated candidate runtime, with no solver or extraction-algorithm
changes and no edits to active installed `.py`/`.json` scientific bytes.
NPY/native jobs must retain their behavior. Never spoof implementation identities
to resume an existing scientific run under the new extraction runtime.

Keep outputs/downloads project-authorized and path-safe. Extend existing bounded
output enumeration only if the prepared-mesh layout needs it. No new database
schema is expected; use existing recipes, frozen request/source descriptors,
attempts and run records.

Builder decides helper/component boundaries, endpoint naming, icon, exact layout
within current styling, and sensible error wording. Do not add unrelated input
formats, GPU fallback policy or general-purpose workflow editors.

## Paris4 coarse test

Read-only discovery located the source and sidecar at:
`/mnt/bulk/vesuvius-vast-backup-20261025/files/root/wrev/afv-comparison-20261015/B/field-v2/field.npy`
and `field.npy.json`. It is not yet a registered Studio asset.

The sidecar records shape `[593,256,256]`, frame
`PHercParis4/20260411134726:L2`, origin `[0,0,0]`, spacing `[32,32,32]` in L2
coordinates, `voxel_um=9.6`, and calibration step `1.192497988541921`.
Physical node spacing is 307.2 µm, but original coordinate units must be preserved.
Expected field SHA:
`ab3d3dc19d16eaac3ff7512aaa0ddfcc85ac3728c9cc594e03e07c8f7b2dd505`.
These are saved metadata, not a fresh numerical verification.

The builder's proposed smoke test is **one raw phi level, 0**, full field at
unchanged resolution, all components, geometry only. Do not confuse this with
calibrated W=0 or claim any physical identity. Verify actual source bytes against
the sidecar at registration and validate geometry/calibration consumption through
the installed CLI. No new field solve or downloading a dataset is needed.

The archive remains untouched. If no authorized fast4 copy already exists,
stage one source/sidecar copy into a new fast4 namespace, verify it and register
through Studio rather than making an archive path an active scientific input.
Preserve permissions/provenance; no moving originals or changing dataset access.
Use Studio plan/run controls for the real test, never an ad-hoc scientific launch.

First prove synthetic NPY and stopped native-checkpoint flows, including resumed
producer rejection and source changes between preflight and claim. Then execute
the one-level Paris4 test when existing work/resource admission permits.
Success requires real nonempty OBJ output, matching geometry/level provenance,
download and successful 3D-viewer handling (or an explicit genuine preview limit).
No full 172-level extraction is authorized by this smoke test.

Also prove streaming with a small deterministic HTTP-served Zarr v2 field:
request logs must show metadata-only admission and bounded on-demand chunk reads,
not snapshot download/materialization. Compare exact extracted geometry with its
equivalent NPY fixture, including genuine zero values, invalid support, edge
chunks, corruption, network failure and cache reuse/eviction.
After design approval, test actual interoperability against the pinned 175A
bundle with a bounded reader smoke check: at most two spatial chunks' `phi` and
`valid` payloads, at most32MiB encoded bytes, verified against the manifest.
Include an edge region and prove masked/finite values and repeat-read cache
behavior; do not download the unavailable `observed` sentinel.
A real full 175A mesh extraction is not implied by the link or substituted for
the user-selected one-level Paris4 smoke test.

## Verification and activation

Tests cover both sidebars/routes, all-page source search, project and role
isolation, list/range validation, raw-level/coordinate preservation, diagnostic
acknowledgment, stale preflight and double submission, unsupported inputs,
source mutation/producer-resume races, mesh-only argv, real output discovery,
download/Viewer links, and honest failure/partial/resume states.
Stream tests additionally cover revision pinning across upstream updates,
manifest/receipt binding, the unavailable-observed sentinel, per-chunk integrity,
nonfinite values, mask/geometry mismatches, cache bounds, SSRF/redirects and
no credential leakage. Streaming must survive tile boundaries without seams
or output differences from the equivalent local NPY field.

Run relevant backend/browser tests and build; report blocked environment checks
honestly. Do not repeat completed scientific suites or prior reviews.
Any necessary backend activation requires a tested candidate and verified idle/
claim gate. Do not interrupt the active 175A field run, restart its worker or
change its scientific package/configuration. Stage changes if activation is unsafe.
