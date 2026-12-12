# Studio Mesh viewer

Status: implemented and deployed as `20261117-mesh-viewer`; local/built-browser
and live server verification passed. Authenticated public-browser and real
scientific CT visual acceptance remain unverified.

## Intent and approved scope

Replace **Viewer** with **Mesh viewer**. Display an existing mesh in four modes:
**3D**, **Flattened**, **3D + CT**, and **Flattened + CT**. The CT is the existing
CLI-produced surface texture, not an independently positioned CT slice or volume.

The user wants to see the texture, with no adjustment controls. This is read-only:
no automatic CT sampling, flattening, extraction, rendering jobs, source edits,
or invented textures. Missing products explicitly say **Flattening unavailable**
or **CT texture unavailable**. Keep original downloads.

Normal rotate/pan/zoom/reset navigation is display-only. Do not alter scientific
coordinates, masks, calibration, source geometry, component membership or results.
Viewing a texture is not physical validation or an ink prediction.

## What exists and what is missing

Verified in local source and the installed scientific CLI:

- `winding_field.flatten` publishes corresponding 3D/flat OBJ files with `vt`
  coordinates, correspondence NPZ, optional CT PNG, and hashes in `atlas.sqlite`.
- `surface_export` publishes `surface.obj`, `surface.npz`, `uv.npz`, `grid.npz`,
  optional `ct_preview.png`/`ct_stack.npz`, and `receipt.json`.
- `original_pipeline` publishes committed per-level `map.npz`, `image.png`,
  `mask.png`, and `LEVEL.json` under `original/level-XXXX/`. Its map contains
  corresponding `world`, `faces`, and `uv` arrays; its receipt records the canvas.
- The generic `surface_workflow.render_bundle` is palette-coloured geometry,
  not a source of CT texture.
- Studio's current `Viewer.tsx` ignores OBJ texture coordinates, draws on a 2D
  canvas, skips faces above 40,000, and refuses meshes over 32 MiB.

This work connects existing products to an interactive browser renderer. It does
not add a second scientific sampler, parameterizer, or mesh extraction algorithm.

## Display and compatibility

Reuse the existing page layout, run selector, shared controls and authorization.
Rename the sidebar entry and heading in both navigation modes to **Mesh viewer**.
Keep `/viewer` as the route so existing bookmarks and `?run=...&view=mesh&mesh=...`
links continue to open the requested original mesh. Update extraction output links
to say **Open in Mesh viewer**. A new URL is not needed for a label change.

The selector lists actual published mesh models, not arbitrary images. A model is
one geometry with its corresponding saved UV/flat representation and optional
texture. Keep independently cut charts separate and labeled; do not pretend that
a small chart is a flattening of the entire original mesh. Raw extracted OBJs
remain available as plain 3D models even without UV/CT products.

Four mode buttons show availability and a specific missing/incompatible reason.
Default to plain 3D, preserving an explicit linked selection. Switching modes
retains the same model; flat uses its saved UV coordinates in a plane. No automatic
camera rotation. Flat starts face-on and supports pan/zoom; reset restores that
view. CT modes use the saved greyscale image without interactive contrast, depth,
opacity or registration controls. Missing/ambiguous CT pixels show the neutral
underlying mesh and are labeled unsupported, not painted as measured black air.

Rendered PNG sheets alone remain downloadable from run outputs; a screenshot is
not substituted for a flattened mesh or a CT-textured 3D model.

## Source catalog and binding

Add project-authorized, read-only run model discovery alongside the existing
output endpoints. Use stable server-owned model IDs and explicit component
references, never user-supplied absolute paths or arbitrary image/OBJ pairing.
Page results and preserve explicit linked runs outside the recent-run page.

Use the attempt's actual workspace-bound output root, including mesh retries.
Reject cross-project references, symlink/parent escapes, live journals, changed
sources, uncommitted pending directories, and unsupported publication formats.
Published immutable products may be viewed while other work runs; unreceipted
legacy OBJs require an exited, non-writing attempt. Unsupported products retain
original download access and a reason, rather than disappearing.

Admit these existing product families:

1. **Raw OBJ:** root-level or existing `meshes/` outputs; plain 3D only unless a
   separate supported publication explicitly binds it to UV/CT data.
2. **Linked charts:** `flat/chart-*.npz`, same-name 3D OBJ, `-flat.obj`, optional
   `.png`, `IDENTITY.json`, and the committed `atlas.sqlite` chart record. Verify
   declared hashes and topology/correspondence against the chart NPZ. A similarly
   named PNG is insufficient. Preserve source vertex/face IDs.
3. **Surface exports:** a successful `winding.surface-export.v1` receipt with
   verified artifact hashes. Geometry/UV must match the declared arrays and face
   order; failed UV gates do not enable flattened or textured modes. CT requires
   the actual published preview and its corresponding raster/preview record.
4. **Original/matrix level publications:** committed `LEVEL.json` plus source-bound
   `map.npz`, `image.png`, and `mask.png`, as indexed by their producer publication
   receipt/ledger. Preserve cuts, frame and all mapped faces. Never claim that
   intentionally unplaced producer components are present: expose recorded
   coverage/limitations and keep the original full mesh independently selectable.

Do not import private datasets, register external folders, or start jobs simply
to populate the viewer. Initial source scope is existing Studio run outputs;
new upload/import workflows are not part of this change.

## Texture coordinates and masks

Pairing and pixel transforms are format-specific and come from the producer:

- Linked chart PNGs use `preview.py`'s saved-format convention: UV bounding-box
  origin, scale `(256-3)/max(UV extent)`, one-pixel border, and actual image size.
- Surface-export previews use `grid.npz`'s `uv_origin` and world `pitch`, with
  the receipt-selected CT layer and the preview's existing alpha/support.
- Original/matrix textures use the level's recorded canvas:
  `column=(u-u0)/pitch`, `row=(v_top-v)/pitch`, including any explicit tile offsets.
  Only `mask==2` means observed CT; nonzero is NOT a valid-mask test.

Map raster grid nodes to texel centres. Test pixel-axis direction, UV seams,
image orientation and non-square images explicitly; do not guess a vertical flip.
No interpolation across unsupported texels may make them appear measured. Use
nearest filtering initially for exact saved texture pixels, with clamp-to-edge
and no mipmap averaging through holes. Do not fill holes or change producer
contrast/depth. Apply CT unlit, so display lighting does not change its greyscale.

## Browser and API implementation choices

Builder calls, not additional user requirements:

- Use platform **WebGL2**, a small dedicated canvas component, and a worker for
  OBJ parsing/array conversion. There is no installed 3D framework; do not add a
  large dependency for this one viewer.
- Preserve every admitted face/component. Remove the every-Nth-face preview path.
  Recentring and float32 GPU coordinates are display representations only;
  authoritative coordinates/downloads stay unchanged.
- Transfer typed arrays rather than JSON arrays or millions of JavaScript
  objects. Parse large OBJ files off the main thread without `text.split("\n")`
  materialization. Support OBJ texture-index seams and reject malformed indices,
  nonfinite values and inconsistent topology.
- Decode supported NPZ products on the API using installed NumPy with
  `allow_pickle=False`; validate archive/header sizes before allocating. Return
  bounded packed binary display arrays with explicit counts, dtype and content
  binding. This is read-only format conversion, not a scientific processing job.
- Read PNGs and masks from their verified publications; combine only display
  alpha if needed. Never fetch raw CT chunks or resample a volume.
- Use existing project membership/authenticated downloads and `secure_join`.
  Serving does not accept OBJ `mtllib`/external texture URLs or browser filesystem
  paths. The server resolves only cataloged model components and bounded members.
- Abort obsolete fetches and worker tasks; release GPU buffers, textures, image
  bitmaps, object URLs, observers and listeners on selection/project/unmount.
  Clear stale models immediately; context loss or unavailable WebGL is explicit.
  Provide keyboard-accessible navigation/reset and textual model/mode/status.

## Resource admission and useful scale

The deployed Paris4 coarse raw-phi0 OBJ is an acceptance input: **72,154,584 bytes,
1,051,165 vertices, 2,102,206 faces**. The replacement must display all its faces,
not tell the user to download it because of the old 32 MiB preview cap.

Initial conservative bounds: encoded geometry 256 MiB; display working set
512 MiB (charge input, parser scratch, positions/indices/normals, UV seam expansion,
and GPU copies); texture 4096×4096 RGBA plus its support. Inspect actual WebGL
limits before allocating. Load one model/texture at a time, with no hidden
resident model cache. A specific budget/capability error preserves download and
must never silently simplify or omit components. Oversized HD/tiled textures are
not silently resized; supporting their multi-resolution streaming is separate
work, unless an already-produced, correctly bound smaller texture exists.

## Tests and acceptance

- Synthetic CLI-produced fixtures for all four modes, including linked charts,
  surface-export previews, original/matrix mask semantics and raw untextured OBJ.
- Coordinate-coded, asymmetric CT texture on an oblique mesh and its flattening:
  verify the same mapped landmarks, non-square dimensions, texel centres, seams,
  orientation, invalid/ambiguous regions and a genuine observed zero.
- Reject mismatched mesh/UV/texture hashes and topology, failed gates, malformed
  arrays, ZIP bombs/object dtypes, directory/symlink escapes and changed files.
- Viewer-role GET-only behavior; no POST on load/mode/selection/navigation;
  explicit unavailable states; old links; run pagination; retry outputs;
  project switching, cancellation, mobile/keyboard navigation and WebGL failure.
- Large-mesh worker parsing/all-face draw, admission/cancellation and resource
  disposal. Verify exact declared rendered face counts; no screenshot-only gate.
- Run connected browser suites, generated API-client checks, build and the full
  Studio backend suite. Preserve existing user work and prior verification.
- Read the existing Paris4 result without extracting another mesh. Real CT
  display uses only a suitable already-published, project-authorized texture.
  If none exists, report that gap; do not generate one for a test implicitly.

## Delivery boundaries

No changes to scientific CLI/core package bytes, inputs, geometry, CT, checkpoints,
prior outputs or production services while designing/implementing. No commits,
pushes or cleanup. Production activation is a separately explicit approved step,
using a fresh idle/claim gate, retained rollback and honest browser-auth limits.

The subsequent “Let me know once deployed” authorized that activation. It completed
after verification with unchanged run state, retained worker/scheduler identities,
and the prior release retained as rollback. Assets category tabs were also requested
and shipped as a UI-only change, without altering asset data/import controls.

Once this design is approved, write the implementation plan and implement with
test-first checks; this document is not an implementation or deployment claim.
