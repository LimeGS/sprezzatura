# Sheet-locked, fibre-aligned extraction and CT render

`sprezzatura extract-sheet` uses three native stages in place of rigid tetrahedral extraction at constant `W`.
The stages aim to follow one papyrus sheet and align orthogonal H/V fibres with the flattened `(+U, +V)` grid.

All existing commands, recipes, and receipts remain unchanged unless you call
`extract-sheet` or opt in through `surface.extractor`, `surface.sheet_lock`,
`surface.flattening: "fibre-slim"`, or `reconstruct --sheet-lock`.

## Command

```sh
sprezzatura extract-sheet --config extract.json --output sheet_out
```

The command reads a strict `sprezzatura-sheet-extract-v1` JSON configuration.
It runs extraction as a transaction in a private staging directory.
Before publication, it rechecks local input digests and remote Zarr metadata pins.
A matching metadata digest does not establish the identity of remote chunks.
It writes `SHEET-EXTRACT.json` with `physical_acceptance: false` and `physical_review: "unassessed"`.

## Pipeline stages

### Extract a surface

`extract_surface_nets` uses a 12-edge union-find operation and an asymptotic decider on saddle faces.
It applies damped trilinear Newton projection to the dual isosurface.
By default, `require_mask: false` permits bridges across gaps in the observations.
Examine the recorded trilinear coverage before you accept a bridge.
With `multi_turn: true` and a `turn` specification, consecutive turns join across the positive X ray.

### Limit displacement during sheet locking

`lock_mesh_to_sheet` searches along the smooth normal at each vertex.
`refine_grid_to_sheet` applies a second search at each raster pixel.
Both searches stay in the connected interval where `abs(d) <= max_shift_sheets`.
For a constant level, `d = (W1 - W0) / sheet_step`.

For turn geometry, subtract `h * remainder(theta1 - theta0, 2*pi) / (2*pi)` from that value.
Here `h` is the handedness. The angles around the umbilicus are in radians.
With `multi_turn: false`, the original target also limits displacement.

The lock combines Gaussian matched-filter CT peaks, optional surface probability peaks and local fibre depth medians.
It uses a Laplacian smoother with Huber weights and iterative reweighting.
Select `recto` for V fibres, `verso` for H fibres or `mid` to blend both with CT and probability evidence.

Bisection limits displacement. An optional normal check detects foldovers.
The relative stretch checks use `mesh_max_stretch` and `pixel_max_stretch`.
The checks allow 48 passes. They reduce the displacement when `s_min_inv > max_stretch` or `pass >= 8`.

### Flatten and sample

`flatten_fibre_aligned` builds a right-handed frame from the umbilicus tangent and nearby fibre tangents.
Jacobi passes smooth the direction using `(cos 2a, sin 2a)`.
The first estimate uses a Poisson solve aligned with that frame.
The fallback uses a centered Tutte embedding with circular arcs of constant curvature.
It scales by powers of two and checks the Kabsch rotation.
If flips or underflow persist, the solver bisects the dual graph by geodesic distance and separates bowtie fans.

The SLIM objective combines symmetric Dirichlet energy with quadratic frame alignment.
The solver adjusts diagonal damping per vertex and rejects steps that flip triangles.
With `solver: "amg"`, it uses parallel aggregation multigrid to precondition conjugate gradients.
With `solver: "auto"`, it chooses that method when the problem exceeds the direct Cholesky limits.

Packing translates components without rotation.
Component and global votes orient normals against the field gradient. The algorithm avoids independent vertex flips.
`rasterize_smooth_grid` interpolates the normals.

### Join Z bands

With `z_band_planes`, the extractor processes overlapping bands independently.
It uses their actual Z intersection for a trimmed two-pass Kabsch alignment with local UV tangent projection.
It copies samples at integer offsets and blends the overlap with cosine weights.
With CT, grids larger than 16,777,216 pixels use verified TIFXYZ tiles of up to 4096 × 4096 pixels by default.
The `joint_tile_side` option can force smaller tiles. Examine `tiles/tile_rrrr_cccc/tifxyz/`.

## Configuration keys (`sprezzatura-sheet-extract-v1`)

| Key | Required | Description |
| --- | --- | --- |
| `schema` | yes | Must be `"sprezzatura-sheet-extract-v1"`. |
| `field` | yes | Winding field path (`path` / `{path, sha256}`) or remote Zarr v2/v3 object (`{url, cache_dir, zarr_json_sha256 \| zarray_sha256 \| metadata_sha256, format, online, max_cache_bytes, allow_sparse_404}`). |
| `mask` | no | Optional binary support mask path or remote Zarr v2/v3 object. |
| `cache_dir` | no | Optional top-level persistent local disk cache directory inherited by remote Zarr inputs (`field`, `mask`, `ct`, `surface_prob`) through the shared `wf::flow::VolumeSource` helper (also supported by `audit-surface`, `calibrate-spiral`, `multi_turn`, `winding`, and `fibres`). |
| `online` | no | Explicit network opt-in for remote Zarr streaming (default `false`, cache-only). Use a `WF_CURL=ON` build. The command reads the optional `HF_TOKEN` only from the environment. |
| `max_cache_bytes` | no | Optional LRU disk cache budget in bytes per remote Zarr input (default `0`, keep all cached chunks). |
| `grid` | yes | Field placement (`origin_xyz`, `spacing_xyz`). |
| `sheet_step` | yes | Positive field change per sheet. |
| `level` | yes | Target isosurface level (or starting integer turn). |
| `turn` | no | Spiral turn specification (`umbilicus`, `h`, `phase`). |
| `turn_end` | no | Inclusive final integer turn when `multi_turn` is `true`. |
| `multi_turn` | no | Enable branch-cut-free multi-turn stitching (default `false`). |
| `joint_checks` | no | Require an increasing multi-turn interval, a calibrated axis and both fibre families. Examine UV overlaps before rasterization. |
| `local_calibration` | no | With joint checks, use CT peak pairs and the binary observation mask to adjust the extraction guide. Default `false`. |
| `joint_tile_side` | no | With joint checks, select a TIFXYZ tile side from 8 to 4096 pixels. |
| `require_mask` | no | Skip cells without full corner mask support (default `false`). |
| `jump_guard_turns` | no | Reject a cell if the field span at its corners exceeds this limit in turns (default `0`, disabled). This test is independent of `require_mask`. Joint notebooks set `0.5`. |
| `guide_smooth_sigma` | no | Optional separable 3D Gaussian guide pre-smoothing radius in field cells used only for extraction (default `0`, disabled). Sheet locking always measures against the unsmoothed field. |
| `min_component_faces` | no | Discard connected components with fewer than this many faces when `> 0`, always keeping at least the largest component (default `0`). |
| `min_component_fraction` | no | Discard connected components smaller than `ceil(fraction * max_faces)` in `[0, 1]` (default `0`). |
| `ct`, `ct_grid` | no | CT volume for sheet locking and TIFXYZ rendering. The CT grid defaults to the field geometry. |
| `offsets_um` | no | Normal sampling offsets in micrometres (default `[0]`). |
| `surface_prob`, `surface_prob_grid` | no | Optional WSM surface probability volume. Its grid defaults to the field geometry. |
| `fibres` | no | Optional binary `SPZFIBR1` polyline file. |
| `fibre_family` | no | Fibre filter: `"V"`, `"H"`, or `"HV"` (default `"HV"`). |
| `pitch_um` | no | Output pixel pitch in micrometres. Default is the minimum CT spacing, or the minimum field spacing without CT. |
| `sheet_lock` | no | Boolean or options object (`max_shift_sheets`, `max_shift_um`, `ct_sigma_um`, `smoothness`, `huber_um`, `surface_side`, `side_offset_um`, `pixel_lock`, `pixel_max_shift_um`, `pixel_smoothness`, `pixel_iterations`, `pixel_max_stretch`, `mesh_max_stretch`, `anti_fold_min_cos`, etc.). The default for `mesh_max_stretch` is `1.45`. Set it to `0` to disable this limit. |
| `fibre_align` | no | Options object (`align_weight`, `adaptive_hv`, `border_weight`, `iterations`, `rtol`, `umbilicus`, `fibre_search_radius_um`, `frame_smooth_passes`, `max_p95_stretch`, `solver`: `"auto"`, `"direct"`, or `"amg"`, default `"auto"`). |
| `z_range` | no | Half-open crop from `z0` to `z1` (exclusive). Require `z0 + 2 <= z1 <= field depth`. |
| `z_band_planes` | no | Optional overlapping Z-band height in field planes (`>= 8`). This option enables band-by-band extraction and Kabsch/cosine seam stitching (recorded under `z_bands` in `SHEET-EXTRACT.json`). |
| `z_overlap_planes` | no | Overlap in planes. Require `4 <= z_overlap_planes < z_band_planes`. |

For band heights from 8 through 15, set `z_overlap_planes` explicitly, for example to 4.
The default `min(16, floor(z_band_planes / 4))` is below the minimum for those heights.
Omit the overlap key when you do not use bands.

## Opt-in integration in recipes and `reconstruct`

Standard workflow recipes (`sprezzatura-native-v1`) accept these optional keys
inside `surface`:

- `extractor`: `"tetra"` (default) or `"surface-nets"`.
- `unmasked_guide`: boolean (requires `extractor: "surface-nets"`).
- `sheet_lock`: boolean or tuning object.
- `flattening`: `"fibre-slim"` (optional `fibre_align` object).

In `sprezzatura reconstruct`, pass `--sheet-lock` and optionally
`--flatten fibre-slim` (non-spiral runs). For real scrolls, always get an independent visual and physical review of the alignment.
Automated receipts always report `physical_acceptance: false` and `physical_review: "unassessed"`.

The `reconstruct --sheet-lock` route selects an unmasked guide.
In this mode, jump and orientation tests can change the mask without a change to the extracted surface.
Compare the [coverage](../../pipeline/extraction.md#procedure) with a masked run.

## Joint notebook checks

With `joint_checks`, supply `multi_turn: true`, a `turn` recipe, two increasing integer bounds and an `HV` fibre stream.
The reader filters polylines against the crop 3D bounding box and retains an H/V-stratified reservoir (up to 100,000 curves per family with PCG64 seeds 0 and 1).
The receipt gives the eligible and retained counts.

If the 16M-vertex Z-band limit excludes a band, the receipt records `partial_mesh`.
It also gives the decoupled CT sheet-lock profile counts (`ct_profiles_attempted`, `ct_profiles_measured`, `ct_lock_active`).
The solver results include `stop_reason` and `grad_norm`.
The H and V counts refer to faces with local direction evidence. The same face can contribute to both counts.

With `local_calibration`, the engine probes the XY field normal each eight grid nodes near the interval.
It samples 49 CT values over three local periods, checks monotonic angularly corrected W, and rejects probes with interior second-harmonic peaks between the bracketing peaks.
Each of two bracketing peaks needs at least half of its interpolation weight on observed nodes.
Both peaks must exceed the profile mean by at least half a standard deviation and lie within 0.22 turns of consecutive levels.

The fitted spacing must be within 20% of one turn. The reported `mean_step_ratio` describes only accepted probes.
It cannot independently validate the nominal spacing or disambiguate harmonics.
The guide interpolates confidence-weighted affine corrections bounded by 0.015 turns before smoothing.
Missing evidence contributes zero. The source field remains the reference for sheet locking and audit.

With `adaptive_hv`, the solver combines axial votes from each family using segment length, distance and angle agreement.
The face weight ranges from 2% to 100% of `align_weight`. A single family contributes at most one of two votes.

For `border_weight` in (0,100], a quadratic taper reinforces symmetric Dirichlet isometry energy within four median edge lengths of the positive X ray.
The taper preserves skewed H/V fibre orientation.
The shared vertices fix relative position. Both options default to off and require CPU flattening when enabled.

The multi-turn tracking, CT-surface, cut search and hybrid passes live in the native engine under `engine/include/wf/multi_turn.hpp` and `engine/src/workflow/multi_turn.cpp`.
The tracking pass traverses the 3D grid with a streaming digital differential analyser (DDA) and cubic Bernstein bounds.
It checks `SupportClass` at all eight corners and rejects collinear H/V directions.
During pruning, only vertices connected by triangles in the output can share H/V support.
It rejects unbridged pinch contacts and gradual cumulative drift.

After tracking, the engine evaluates cuts. If no single triangulated component spans all joins, the result is `NO_VALID_CUT`.

The hybrid pass checks for finite flag bytes and verifies consistency with the baseline CT.
It separates the `OBSERVED`, `INFERRED` and `FORBIDDEN` states in `evidence_state.npy`.
It writes separate validated (`track_flat_*`) and exploratory (`exploratory_*`) rasters.

Each Z band includes the full turn interval. The engine checks the flattened chart for overlaps before sampling.
For tiled exports, adjacent tiles share one pixel so the [audit](native-surface-audit.md#joint-interval) sees each raster cell.

The receipt pins each TIFXYZ directory by SHA-256. Empty tiles are omitted.
If a narrow tile has no supported triangles, the audit stops. Change the tile side and repeat the extraction.
The [notebook](../../../notebooks/README.md#joint-turns) checks the band and tile metrics and verifies reassembly.

### Bidirectional CT tracking

The optional [notebook pass](../../../notebooks/README.md#track-the-material-in-a-ct-crop) runs after the atlas audit.
It checks the CT, field, fibre and TIFXYZ hashes. It joins tiles before the search and uses each halo once.

The search samples signed XY normal offsets at the original physical Z. The radius is 48 CT voxels.
This is a local search for a sheet that follows the guide. It cannot reconstruct overhangs with a vertical normal.

The first and fifth percentiles of CT intensity at registered fibre samples set the material and anchor thresholds.
A positive `TRACK_CT_FLOOR` can raise the material threshold for both trackers.
If it raises the threshold, use the remaining samples for the fifth percentile and median.
Require at least 100 such samples. Reject a nonpositive material threshold.

An anchor requires a fibre within four voxels and a tangent within 30 degrees of the tangent plane.
The segment to the fibre sample must pass the material threshold.
These checks assume that the material is brighter than the gaps. Fibre detections and CT intensities are correlated.

Two dynamic programs advance one column at a time in opposite directions.
They can change the row and the normal offset by one sample per step.
The 3D step must span 0.5 to 1.85 voxels. Both endpoints and the midpoint need material support.

Each anchor starts at zero displacement. Costs penalize weak CT, displacement, changes in row or offset and distance from an anchor.
Each map records the local minimum cost offset. Adjacent minima can belong to different paths.

Reject missing paths and differences above two voxels. Reject an unsupported mean and a change of half a turn from the nominal level.
The latter check uses the original W field with angular correction.
Smooth the remaining offsets for 48 passes within two voxels of both estimates and check the turn again.

Keep anchors fixed. Reject edges across low CT or reversed direction and triangles with an orientation reversal or stretch of 1.10 or more.
For anchors and final edges, split each segment at CT grid planes.
Within a cell, bound the trilinear interpolant along the line with the four Bernstein coefficients of a cubic.
Reject the segment if its lower bound falls below the material threshold.
This conservative test can discard a valid edge.

Keep only four-connected components with at least three pixels and anchors from both families.
Repeat reachability in both directions on surviving edges until the mask stops changing.
Diagonal steps need a surviving triangle. A point without a surviving path to an anchor on either side is invalid.

#### Guarded tracking and inverse flattening

With `TRACK_GUARD=true`, the audit also verifies the observation mask hash and dimensions.
Every transition must pass the segment test. Each sweep keeps the full cost frontier.
At each pixel, take the three cheapest reachable offsets at least three voxels apart.
Compare pairs within two voxels using the sum of costs plus half the offset difference in absolute units.
A pair needs CT support along its connecting segment.

Withhold a match if another band competes within one cost unit.
Examine CT support between the leading estimates and from each leader to its selected offset.
A material guide cannot cross a low CT gap to reach the selected band.
Withhold an unobserved guide if its central three samples fall below the floor and both sides contain three consecutive material samples.
Recheck the final path after smoothing. Use code 9 for the initial veto and code 4 for low CT after smoothing.

Risk is an ordinal diagnostic. It is not a probability of a layer switch.
Rejected samples score 1. Retained alternatives, disagreements and guides between bands score 0.75.

Other anchors score 0. Other weak or unobserved samples score 0.5. Remaining samples score 0.25.
The flags keep the reasons for review separate from the final value.

With `TRACK_RECOVER=true`, retry codes 2, 6, 7 and 8 at zero offset after pruning.
Require CT above the floor and either an observed field sample or a fibre anchor.
Exclude competing bands, alternatives, divergent estimates and guides between bands.
Each available arrival must connect through material within two voxels.
Keep previous samples fixed. Try anchors first, then strong guides and finally weak guides.

Examine CT along incident edges and both triangle diagonals.
Require absolute normal alignment of at least 0.94 and winding differences below 0.25 turns after angular correction.
Compare the layer labels after local angle unwrapping.
Require positive orientation and distortion below `TRACK_RECOVER_LIMIT` on faces with recovered vertices, including during UV refinement.
Use 0.02 by default or 0.06 for comparison.

Repeat component and path checks until stable. Each recovered vertex needs a triangle and each component needs both fibre families.
Allow up to three transverse steps per column after entry from the preceding column in each direction.

Record the original rejection in `track_recovered.npy` and the recovered count in `tracking.json`.
For recovered samples, assign anchors zero risk and other samples 0.5.
Raise the latter to 0.75 for weak guides or missing initial paths.
The original direction maps can still contain missing values.

The inverse flattening pass follows component pruning. Keep the extraction atlas unchanged.
Fix anchors, boundaries and the neighborhood of samples with risk of at least 0.75.

For twelve alternating passes, minimize the sum of squared relative length errors on eight incident edges.
Weight each edge by the product of its endpoint confidences, each equal to one minus risk.
Limit each UV displacement to 0.2 pixels times confidence. Interpolate XYZ on the original retained triangles.

If the energy does not decrease or a CT link breaks, reject the move.
If the turn becomes invalid or an incident face fails the geometric limits, reject the move.
Resample CT at the resulting XYZ. Keep holes. The initial audit still describes the input atlas.

The synthetic [tracking cases](../../../tests/integration/track_3d.cpp) check a dim continuous sheet, opposing anchors on separate layers,
an air gap, component support, shear and orientation. The [notebook checks](../../../tests/integration/colab_workflow.sh) exercise the audit and the maps.
These thresholds are diagnostic choices. A failed search leaves an explicit hole. Even agreement can follow the wrong layer at a contact.

#### Ordered CT bands

Set `TRACK_PAIR=true` for an experimental pass after guarded recovery. The default is false.
Search 64 voxels in each direction along the projected normal.
Pair adjacent complete runs of at least three material samples with at least two intervening dark samples.
Require a center separation of at least six voxels. Keep both centers in their original order.

Connect neighboring profiles only when both center segments stay in material and each spans at most three voxels.
Require normal alignment of at least 0.94 and a separation change of at most 2.5 voxels.
Reject ambiguous neighbor matches and components that revisit one pixel with another pair.
A crop may contain up to four million candidate pairs.

Each band needs both H and V evidence in its connected component.
Match neighboring centers to consecutive vertices of one fibre within four voxels of each center.
Examine CT along both attachment segments and the intervening fibre segment.
Require absolute tangent projection on the normal of at most 0.5 and tangent agreement of at least 0.8.
These checks give component support. They do not identify a physical sheet at each pixel.

Require consistent band assignments from guide anchors in distinct columns and a path from both directions.
Paths can traverse rows along paired links. Select a matching pair first, then favor smaller separation.
The group and role maps describe a local choice. The selected neighbor may change across the grid.
A pair without an assignment cannot supply a sample.

Retry codes 2, 6, 7 and 8 only. Keep the original vetoes for competing paths, divergence, alternatives and guides between bands.
Each available arrival must lie in the selected run and connect through CT to the candidate.

A bright guide stays at zero offset. A dark guide needs two arrivals within two voxels. Use their mean.
Recheck the winding, geometry, component support and bidirectional reach before UV refinement.
The new risk is 0.75 except at anchors. Examine `track_pair_added.npy` separately from the cumulative recovery map.

#### Hybrid audit

Enable `HYBRID` to run strict paired tracking and CT surface extraction on one manifest.
The joint audit MUST preserve paired coordinates and intensities. It MUST reject candidates with competing bands, bracketed guides, divergent arrivals or alternative paths.
New samples MUST connect to shared observations through the same material component after pruning.

The audit MUST check CT links, winding labels, two directional paths and both fibre families.
New triangles MUST meet `TRACK_RECOVER_LIMIT` on both raster splits. Existing triangles keep their previous bounds.

Examine `hybrid/report.json` and `hybrid/source.npy`. Source codes 0, 1 and 2 indicate missing, paired and added samples respectively.

For additions, `fraction.npy` records the fraction from the guide to the measured CT projection.
Zero retains the guide position. Other pixels have no fraction.
The hybrid audit MUST return `REVIEW_REQUIRED`. The checks cannot establish physical sheet identity.

#### CT surface experiment

Enable `CT_FIRST` in a joint notebook. Use the same CT and H/V requirements as guarded tracking.
The graph precedes atlas registration. It does not use turn labels, the field or the prior guide.
Keep crops below eight million candidate runs across both directions. The CT must be isotropic.

Scan complete material intervals along X and Y. Keep widths from three through 36 voxels.
Match overlapping runs across neighboring profiles and heights. Exclude branches and check segment intensity.

Smooth centers within the measured intervals. Join regular links first and keep distinct depths separate within one chart.
Connect perpendicular charts only with eight or more close matches and compatible tangents.
Require consecutive vertices of both fibre families within the resulting group, with CT support along the links.

A group can contain multiple charts, folds and repeated depths after a change of projection.
Its identifier does not certify physical identity. Examine both flanks on the source CT.
The atlas can omit valid material where the old guide crosses a dark region.
The common raster therefore measures registration as well as surface coverage.

If supported samples exist, read `material_mesh.npy`. Each row contains XYZ in micrometres, group, projection, three neighbors and patch identifier.
Projection zero uses longitudinal X with depth Y. Projection one uses longitudinal Y with depth X.
Neighbor indices start at one. Zero indicates an absent neighbor.

The neighbors follow the longitudinal direction, positive Z and the diagonal to the opposite corner.
If the diagonal is absent, do not use the two triangles of that square together. Cross-projection matches share group identifiers. They do not add mesh faces.

Match the guide to a native triangle at the same longitudinal position and height within four voxels.
Examine the CT along the registration segment. After extraction, apply the turn veto.
Reject conflicting matches, orientation changes and discontinuous CT, group or winding links.

Compare all incident faces against the 10% peak limit. Apply inverse UV refinement across the whole retained raster.
The stricter comparison mask requires local H/V anchors and paths from both directions.

Use `material_component.npy` for group identifiers, `material_xyz_um.npy` and `material_ct.npy` for the projected samples.
In `material_code.npy`, 1 means retained, 2 missing, 3 conflicting, 5 turn conflict and 6 geometric or link failure.
Zero marks the exterior. `material_local.npy` also uses codes 7 and 8 for lost support and missing paths.
The `track_flat_*` files contain the refined CT, XYZ and distortion. The graph and the projected raster require separate review.
