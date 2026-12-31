# Sheet-locked, fibre-aligned extraction and CT render

`sprezzatura extract-sheet` replaces rigid constant-`W` tetrahedral extraction
with a three-stage native pipeline designed to stay inside real papyrus sheets
and keep orthogonal H/V fibres aligned with the flattened `(+U, +V)` grid.

All existing commands, recipes, and receipts remain unchanged unless you call
`extract-sheet` or opt in through `surface.extractor`, `surface.sheet_lock`,
`surface.flattening: "fibre-slim"`, or `reconstruct --sheet-lock`.

## Command

```sh
sprezzatura extract-sheet --config extract.json --output sheet_out
```

The command reads a strict `sprezzatura-sheet-extract-v1` JSON configuration,
hashes all inputs, runs extraction transactionally into a private staging
directory, reconfirms every input hash before publishing, and writes
`SHEET-EXTRACT.json` with `physical_acceptance: false` and
`physical_review: "unassessed"`.

## Pipeline stages

See the [nine-stage operator pipeline](../../pipeline/extraction.md) for inputs, outputs, decision points and failure cases.
With an unmasked guide, jump and orientation guards change the mask but do not exclude the corresponding Surface Nets nodes. This also applies to `reconstruct --sheet-lock` with `--guards safe`. Examine the surface together with its support record.

1. **Dual Surface Nets (`extract_surface_nets`)**: extracts a manifold dual
   isosurface using 12-edge Union-Find with the asymptotic decider on saddle
   faces and damped trilinear Newton projection. With `require_mask: false`
   (the default), extraction bridges unobserved gaps across the smooth solved
   field instead of cutting holes, while recording trilinear mask coverage.
   With `multi_turn: true` and a `turn` specification, consecutive turns stitch
   across the `+X` ray without a seam cut.
2. **Bounded sheet locking (`lock_mesh_to_sheet` and `refine_grid_to_sheet`)**:
   scans each vertex (Stage 1) and raster pixel (Stage 2) along its smooth
   normal inside the contiguous interval where `|delta W| / sheet_step <=
   max_shift_sheets` (and relative to the original target `level` across both
   stages when `multi_turn` is `false`, using continuous bisection clamping,
   an optional anti-foldover normal guard, and 48-pass relative-stretch guards
   at `mesh_max_stretch` and `pixel_max_stretch`, shrinking when
   `s_min_inv > max_stretch` or `pass >= 8`). Combines Gaussian matched-filter
   CT peaks, optional
   `surface_prob` peaks, and local H/V `SPZFIBR1` fibre depth medians with
   global Huber-IRLS Laplacian smoothing (`recto` targets horizontal H fibres
   on the inner written face, `verso` targets vertical V fibres on the outer
   back face, `mid` blends both with CT/probability) and records H/V and
   umbilicus normal-orientation consistency in `SHEET-EXTRACT.json` (`consistent`
   or `inverted` when an umbilicus is provided with unambiguous normal direction
   and paired H/V fibres, otherwise `unassessed`). When remote
   Zarr CT or probability volumes are streamed, only chunks intersected by the
   extracted surface (plus lock/offset padding) and rasterized TIFXYZ grid/tiles
   are prefetched via `ZarrCache::ensure_chunks` unless `local_calibration` is active.
3. **Fibre-aligned SLIM flattening and smooth rasterization
   (`flatten_fibre_aligned`, `rasterize_smooth_grid`)**: constructs a local
   right-handed `(t_H, t_V)` frame aligned to the umbilicus tangent and nearby
   V/H fibre tangents (smoothed via `(cos 2a, sin 2a)` Jacobi passes), opens
   localized topological handles (`genus > 0 -> 0`) via Erickson-Whittlesey
   tree-cotree meridian cuts without slitting small internal holes, seeds
   with a frame-aligned Poisson solve (falling back to a hole-capped
   aspect-matched cylindrical barrel-rectangle or constant-curvature
   circular-arc lens Tutte embedding with `long double`
   refinement, bit-exact power-of-2 scaling, guarded Kabsch rotation, local
   1-ring flip-free inflation, and then adaptive geodesic dual-BFS bisection
   with bowtie fan splitting if conformal underflow or flips persist),
   minimizes symmetric-Dirichlet SLIM plus quadratic frame alignment
   (augmented with scale-invariant virtual hole-cap barrier triangles during
   CPU and GPU SLIM so internal holes stay open without self-overlap; on GPUs
   without cuDSS or above direct-VRAM limits, `libwf_surface_cuda.so` falls back
   automatically to low-VRAM FP64 Block-2x2 Jacobi PCG) with adaptive
   per-vertex relative diagonal damping (using parallel
   aggregation-MG PCG from `surface_amg.hpp` when `solver: "amg"` or when
   `solver: "auto"` exceeds direct Cholesky limits) and flip-free
   backtracking, packs components by translation only, orients
   vertex and raster normals with component/global majority voting against the
   field gradient (never per-vertex sign flips), and rasterizes smooth
   interpolated normals while unmasking only folded discrete pixel bridges
   whose edges demonstrably cross an open UV mesh gap (preserving interior
   mesh folds and oppositely oriented secondary charts). When `z_band_planes` is set, overlapping Z bands are
   extracted independently, rigidly aligned over their actual covered Z
   intersection via 2-pass trimmed Kabsch with local `(U, V)` tangent
   projection, copied at exact integer offsets, and cosine-blended across the
   overlap. For single-turn extractions (`turn` set, `multi_turn: false`,
   `joint_checks: false`), `flattening: "auto"` defaults to `"turn-slim"`,
   which extracts the full single-turn 3D manifold at adaptive coarse stride
   (stride `1` on small crops; coarse stride `>= 2` keeping the global mesh
   inside direct Cholesky budgets on full-scale scrolls, unfolding S-folds and
   hairpins without cylindrical overhang projection), flattens it globally in
   one piece via `flatten_fibre_aligned`, streams full-resolution 1x Z-slabs
   (`z_band_planes` controls slab height with no inter-band seams) to snap each
   raster pixel onto the exact 1x winding isosurface with full-resolution
   finiteness, `require_mask`, and `jump_guard_turns` vetoes, and runs global
   Huber-IRLS sheet-locking with CT-chunk-sorted slab scans and anti-fold /
   stretch guards. Explicit `"isospiral"` and `"spiral"` modes remain available
   for fast cylindrical projection with per-band Stage-2 refinement followed by
   cosine overlap blending and real raster distortion reporting. Grids larger than `16,777,216`
   pixels are automatically tiled into `4096 x 4096` verified TIFXYZ tiles
   under `tiles/tile_rrrr_cccc/tifxyz/`.

## Configuration keys (`sprezzatura-sheet-extract-v1`)

| Key | Required | Description |
| --- | --- | --- |
| `schema` | yes | Must be `"sprezzatura-sheet-extract-v1"`. |
| `field` | yes | Winding field path (`path` / `{path, sha256}`) or remote Zarr v2/v3 (unsharded or `sharding_indexed` via HTTP `Range:`) object (`{url, cache_dir, zarr_json_sha256 \| zarray_sha256 \| metadata_sha256, format, online, max_cache_bytes, allow_sparse_404}`). |
| `mask` | no | Optional binary support mask path or remote Zarr v2/v3 object. |
| `cache_dir` | no | Optional top-level persistent local disk cache directory inherited by remote Zarr inputs (`field`, `mask`, `ct`, `surface_prob`) through the shared `wf::flow::VolumeSource` helper (also supported by `audit-surface`, `calibrate-spiral`, `multi_turn`, `winding`, and `fibres`). |
| `online` | no | Explicit network opt-in for remote Zarr streaming (default `false`, cache-only). Requires a `WF_CURL=ON` build; optional `HF_TOKEN` is read only from the environment. |
| `max_cache_bytes` | no | Optional LRU disk cache budget in bytes per remote Zarr input (default `0`, retain all cached chunks). |
| `grid` | yes | Field placement (`origin_xyz`, `spacing_xyz`). |
| `sheet_step` | yes | Positive field change per sheet. |
| `level` | yes* | Target isosurface level (or starting integer turn). Specify exactly one of `level`, `levels`, or `level_range`. |
| `levels` | no | Ordered list of 1..1024 unique integer turn indices for shared multi-level batch extraction (`turn` set, `multi_turn: false`, `joint_checks: false`, `turn-slim`). Shares one input pin/hash, one coarse `field` pass, and waved full-resolution Z-slab + CT LRU passes across levels; outputs `sheet-0000/`, `sheet-0001/`, ... and a root `SHEET-EXTRACT.json` with `mode: "batch"`. |
| `level_range` | no | Inclusive integer pair `[start, end]` (up to 1024 levels, ascending or descending) expanded into `levels` for batch extraction. |
| `batch_size` | no | Optional positive integer (`>= 1`) specifying how many levels share each full-resolution Z-slab wave in batch mode (omit for auto: up to 8 levels per wave, or 2 under tight `RLIMIT_AS`). |
| `write_npy` | no | Write `mesh.obj`, `xyz.npy`, `normals.npy`, and `mask.npy` alongside TIFXYZ (default `true`). Set `false` (requires `ct`, disallowed with `joint_checks`) to export TIFXYZ only and avoid bulk FP64 disk writes during full-scroll batches. |
| `tiff_compression_level` | no | Zlib deflate level in `[1, 9]` for exported TIFXYZ tiles (default `6`; use `1` for ~3x faster batch export). |
| `turn` | no | Spiral turn specification (`umbilicus`, `h`, `phase`). |
| `turn_end` | no | Inclusive final integer turn when `multi_turn` is `true`. |
| `multi_turn` | no | Enable branch-cut-free multi-turn stitching (default `false`). |
| `flattening` | no | Flattening mode: `"auto"` (default: `"turn-slim"` for single-turn `turn` runs without `multi_turn`/`joint_checks`, `"fibre-slim"` otherwise), `"turn-slim"` (intrinsic coarse-to-fine 3D mesh SLIM + full-res 1x Newton projection and global Stage-2 CT lock), `"isospiral"` (1D isometric arc-length cylindrical spiral), `"spiral"` (uniform-angle cylindrical projection), or `"fibre-slim"` (full-resolution per-band SLIM). |
| `joint_checks` | no | Require an increasing multi-turn interval, a calibrated axis and both fibre families. Check UV overlaps before rasterization. |
| `local_calibration` | no | With joint checks, use CT peak pairs and the binary observation mask to adjust the extraction guide. Default `false`. |
| `phase_calibration` | no | Optional boolean or object configuring 3D complex-harmonic CT and/or H/V fibre-transition quadrature phase calibration (`delta_phi`, applied globally as `W_cal = W - sheet_step * delta_phi` before extraction, projection, and sheet locking). In `"scroll"` mode, Stage 1 partitions active nodes with anchor-first Prim MST (`16 * dphi^2` edge penalty, 2-hop bridges at factor `0.10`), downweights MST-vetoed edges by `0.01` in the Laplacian, unwraps cyclic components (`n_c >= 4`) with warm-started cycle-consistent Huber Edge-IRLS (`delta_e = max(0.08, huber_turns)`, SGS-preconditioned CG guarded by finiteness and Huber-cost monotonicity with MST fallback), and centers components by robust weighted median of open-sheet anchors (or weighted mean of external anchors); Stage 2 protects both external and open-sheet anchors from nodal IRLS integer reassignments and zeroes isolated zero-probe Laplacian components (`lap_has_data`); Stage 3A enforces one-sided local monotonicity (local edge stiffening plus cyclic Gauss-Seidel projection instead of global smoothing escalation or contraction); Stage 3B runs a single weighted-median recentering allowing minimax override only when it restores feasibility within `max_correction_turns` and stays within `0.60` turns of the anchor center; and Stage 3C applies local 1-Lipschitz tail clamping for `|delta_phi| > max_correction_turns`. In `"cartesian"` mode, open-sheet anchors are protected from nodal IRLS integer reassignments and recentering uses the weighted mean with the same `0.60` minimax gate, while slope and magnitude safeguards retain global smoothing escalation, two-sided slope damping, and global contraction (reporting `slope_edges_clamped = 0` and `tail_nodes_clamped = 0`). Requires `turn`, requires `ct` unless loading a frozen `lattice` bundle, and cannot be combined with `local_calibration`. Supported `mode` values: `"ct"` (CT density 1st harmonic, default), `"validate"` (CT-driven plus independent H/V quadrature audit diagnostics `hv_ct_agreement_rms`, `hv_ct_bias_turns`, `hv_consistent_fraction`, `hv_rescued_nodes` reporting rescuable CT-failed nodes), `"fuse"` (coherence-weighted CT + H/V phasor fusion), and `"hv"` (H/V quadrature only). H/V Scharr gradients are always evaluated on raw CT patches without Gaussian pre-smoothing. Tuning keys: `lattice_type` (`"cartesian"` default, or `"scroll"` extracting 2D `W / sheet_step` isocontours per Z slice to avoid radial aliasing across turns and preserve multi-limb S-folds), `lattice` (optional path to a frozen `phase_lattice.json` bundle verified by SHA-256, `sheet_step`, `turn.h`, `turn.phase`, and `umbilicus` for batch-invariant extraction without re-solving), `lattice_out` (optional non-existing directory outside `output` where the solved phase lattice bundle is published atomically immediately after calibration, preserving it even if later flattening or export fails), `level_band` (optional fixed `[L_lo, L_hi]` calibration level domain independent of requested `level`/`levels`), `lattice_spacing_um` (Cartesian default `1000`), `lattice_spacing_xyz_um` (optional Cartesian per-axis `[sx, sy, sz]` in `[40, 20000]`), `scroll_step_turns` (default `1.0`, `[0.25, 4.0]`), `scroll_tangent_step_um` (default `500`, `[20, 20000]`), `scroll_z_step_um` (default `250`, `[20, 20000]`), `max_lattice_nodes` (`250000`), `band_turns` (`6`, `0` probes full field and disables `chunk_idx` pruning when `level_band` is unset), `min_pitch_um` (`40`), `max_pitch_um` (`600`), `min_coherence` (`0.15`), `hv_min_coherence` (`0.15`), `hv_weight` (`0.5`), `hv_min_radial_cos` (`0.3`, minimum global radial polarity cosine for H/V quadrature and reinforced open-sheet anchors), `hv_patch_radius` (`4`), `smoothness` (`1.0`, `[0.01, 1e6]`), `radial_smoothness_scale` (optional anisotropic cross-sheet radial coupling scale in `[0.01, 1.0]`, defaulting to `1.0` cartesian / `0.25` scroll), `max_edge_dphi_turns` (optional MST edge-inconsistency veto `|wrap(phi_v - phi_u)|` in `(0.05, 0.50]`, defaulting to `0.50` cartesian / `0.30` scroll; reported in `mst_edges_rejected_dphi`), `huber_turns` (`0.15`), `irls_iterations` (`4`), `max_correction_turns` (`1.5`), `max_slope_ratio` (`0.25`), `tangent_rays` (`true`), `open_sheet_anchors` (`true`, reinforced multi-ray air-material-air anchors requiring `>= 3` of 5 rays when `tangent_rays` is active, material-center CT agreement, stable radial orientation, and CT-H/V agreement when H/V runs; keeps components on the nearest-to-raw-`W` integer branch rather than establishing absolute turn identity), `anchor_air_ct_max` (`80`), `anchor_material_ct_min` (`100`), `anchor_min_contrast` (`25`), `anchor_min_coherence` (`0.35`), `anchors` (optional array of explicit 3D geometric anchors `{xyz: [x,y,z], target_level: L, weight?: w}` or `[x, y, z, L]` fixing absolute integer turn identity independently of ink), `unanchored_policy` (`"extrapolate"`, `"zero"` which zeroes driving weights on unanchored components—yielding `delta_phi = 0` when none are anchored and smoothly extending anchored components in mixed volumes—or `"fail"`), `save_lattice` (`false`, writes frozen `phase_lattice.json` plus `phase_lattice.npy`/`phase_anchor_mask.npy` for `"cartesian"` or `phase_scroll_xyz.npy`/`phase_scroll_dp.npy`/`phase_scroll_mask.npy`/`phase_scroll_offsets.npy`/`phase_scroll_gxy.npy` for `"scroll"`). Receipts and bundle manifests include stage diagnostics `unwrapped_min`, `unwrapped_max`, `unwrapped_outside_limit_nodes`, `irls_int_jumps`, `irls_anchor_int_jumps`, `irls_wrapped_error_rms`, `slope_edges_clamped`, `tail_nodes_clamped`, `recenter_r_bar`, `recenter_k_pick`, `open_anchor_dp_median`, `open_anchor_dp_p05`, `open_anchor_dp_p95`, and `open_anchor_abs_gt_half_frac`. |
| `joint_tile_side` | no | With joint checks, choose a TIFXYZ tile side from 8 to 4096 pixels. |
| `require_mask` | no | Skip cells without full corner mask support (default `false`). |
| `jump_guard_turns` | no | Independent cell veto (in turns) that rejects cells whose corner field span exceeds this threshold without requiring `require_mask`; when `guide_smooth_sigma > 0`, enforced on both the smoothed guide and the unsmoothed raw field (default `0`, disabled; joint notebooks set `0.5`). |
| `guide_smooth_sigma` | no | Optional separable 3D Gaussian guide pre-smoothing radius in field cells used only for extraction (default `0`, disabled). Sheet locking always measures against the unsmoothed field. |
| `grid_smooth_sigma_px` | no | Optional post-refinement separable masked 2D Gaussian XYZ smoothing radius in raster pixels (`[0, 64]`, default `0`, disabled). Runs after `turn_metric` block refinement and immediately before `xyz.npy`/`normals.npy`/TIFXYZ export: smooths `Grid::xyz` as `G_sigma(mask * XYZ) / G_sigma(mask)` without enabling absent pixels, recomputes centered-difference unit normals, optionally propagates continuous outward normal orientation (controlled by `orient_grid_normals`), re-audits `turn_metric.export_xyz` and `turn_metric.tifxyz` on the delivered grid, and records `grid_smooth` diagnostics (`uv_normal_sign`, `displacement_um_*`, `negative_edges_*`, `normal_outward_fraction`, `d_normal_5x_*`) in single-sheet and batch receipts. Cannot be combined with `material_fit`. |
| `grid_smooth_max_normal_um` | no | Optional nonnegative cap in micrometres on `\|dot(xyz_smooth - xyz_orig, n_orig)\|` during post-refinement XYZ smoothing (`0` disables). When `grid_smooth_sigma_px > 0` and this cap is positive, each smoothed pixel with a valid pre-smoothing unit normal has its displacement along that normal clamped to the cap while keeping tangential smoothing, and receipts add `grid_smooth.max_normal_shift_um` and `grid_smooth.normal_clamped_pixels`. Cannot be combined with `material_fit` when positive. |
| `orient_grid_normals` | no | Propagate globally continuous outward normal orientation per 4-connected grid component (`d < 0` toward umbilicus/recto, `d > 0` outward/verso) via FIFO bucketed maximum-spanning-tree traversal (defaults to `true` when `grid_smooth_sigma_px > 0`, otherwise `false`; explicit `false` disables propagation even when `grid_smooth_sigma_px > 0`). On inward-wound (`dW/dr < 0`) charts oriented outward against an umbilicus, `grid_smooth.uv_normal_sign` records `-1` so `turn_metric.export_xyz` and `turn_metric.tifxyz` check consistent inward-handed normal agreement without false 100% disagreements. Cannot be combined with `material_fit`. |
| `min_component_faces` | no | Discard connected components with fewer than this many faces when `> 0`, always keeping at least the largest component (default `0`). |
| `min_component_fraction` | no | Discard connected components smaller than `ceil(fraction * max_faces)` in `[0, 1]` (default `0`). |
| `ct`, `ct_grid` | no | CT volume for sheet locking and TIFXYZ rendering. |
| `offsets_um` | no | Normal sampling offsets in micrometres (default `[0]`). |
| `surface_prob`, `surface_prob_grid` | no | Optional WSM surface probability volume. |
| `fibres` | no | Optional binary `SPZFIBR1` polyline file. |
| `fibre_family` | no | Fibre filter: `"V"`, `"H"`, or `"HV"` (default `"HV"`). |
| `pitch_um` | no | Output raster pixel pitch in micrometres. |
| `turn_metric` | no | Final grid fit and principal distortion limits for single and batch turns. See [Final turn metric](#final-turn-metric). |
| `sheet_lock` | no | Boolean or options object (`max_shift_sheets`, `max_shift_um`, `ct_sigma_um`, `smoothness`, `huber_um`, `surface_side`, `side_offset_um`, `pixel_lock`, `pixel_max_shift_um`, `pixel_smoothness`, `pixel_iterations`, `pixel_lock_stride`, `pixel_max_stretch`, `mesh_max_stretch`, `anti_fold_min_cos`, etc.; `mesh_max_stretch` defaults to `1.45`, `0` disables; `pixel_lock_stride` defaults to `1`, valid `[1, 8]`, subsampling Stage-2 CT/prob profile scanning and Huber-IRLS before masked bilinear upsampling to full resolution; anti-fold, stretch, and sheet bounds are enforced at coarse stride when `pixel_lock_stride > 1`). |
| `fibre_align` | no | Options object (`align_weight`, `adaptive_hv`, `border_weight`, `iterations`, `rtol`, `umbilicus`, `fibre_search_radius_um`, `frame_smooth_passes`, `max_p95_stretch`, `solver`: `"auto"`, `"direct"`, or `"amg"`, default `"auto"`). |
| `z_range` | no | Optional `[z0, z1]` field Z-plane crop (`z1 >= z0 + 2`). |
| `z_band_planes` | no | Optional overlapping Z-band height in field planes (`>= 8`); enables band-by-band extraction and Kabsch/cosine seam stitching (recorded under `z_bands` in `SHEET-EXTRACT.json`). |
| `z_overlap_planes` | no | Optional overlap height in field planes between adjacent `z_band_planes` bands. |

## Opt-in integration in recipes and `reconstruct`

Standard workflow recipes (`sprezzatura-native-v1`) accept these optional keys
inside `surface`:

- `extractor`: `"tetra"` (default) or `"surface-nets"`.
- `unmasked_guide`: boolean (requires `extractor: "surface-nets"`).
- `sheet_lock`: boolean or tuning object.
- `flattening`: `"fibre-slim"` (optional `fibre_align` object).

In `sprezzatura reconstruct`, pass `--sheet-lock` and optionally
`--flatten fibre-slim` (non-spiral runs). Physical alignment on real scrolls
always requires independent visual/physical review; automated receipts always
report `physical_acceptance: false` and `physical_review: "unassessed"`.

## Joint notebook checks

With `joint_checks`, supply `multi_turn: true`, a `turn` recipe, two increasing integer bounds and an `HV` fibre stream.
The reader filters polylines against the crop 3D bounding box and retains an H/V-stratified reservoir (up to 100,000 curves per family with PCG64 seeds 0 and 1).
The receipt records eligible and retained counts, `partial_mesh` when the 16M-vertex Z-band cap omits a band, decoupled CT sheet-lock profile counts (`ct_profiles_attempted`, `ct_profiles_measured`, `ct_lock_active`), and the solver `stop_reason` and `grad_norm`.
The H and V counts refer to faces with local direction evidence. The same face can contribute to both counts.

With `local_calibration`, the engine probes the XY field normal every eight grid nodes near the interval.
It samples 49 CT values over three local periods, checks monotonic angularly corrected W, and rejects probes with interior second-harmonic peaks between the bracketing peaks.
Each of two bracketing peaks needs at least half of its interpolation weight on observed nodes.
Both peaks must exceed the profile mean by at least half a standard deviation and lie within 0.22 turns of consecutive levels.

The fitted spacing must be within 20% of one turn. The reported `mean_step_ratio` describes only accepted probes.
It cannot independently validate the nominal spacing or disambiguate harmonics.
The guide interpolates confidence-weighted affine corrections bounded by 0.015 turns before smoothing.
Missing evidence contributes zero. The original field remains the reference for sheet locking and audit.

With `adaptive_hv`, the solver combines axial votes from each family using segment length, distance and angle agreement.
The face weight ranges from 2% to 100% of `align_weight`. A single family contributes at most one of two votes.
With `border_weight` in (0,100], a quadratic taper reinforces symmetric Dirichlet isometry energy within four median edges of the positive X ray without overriding skewed H/V fibre orientation.
The shared vertices fix relative position. Both options default to off and require CPU flattening when enabled.

The multi-turn tracking, CT-surface, cut search and hybrid passes live in the native engine under `engine/include/wf/multi_turn.hpp` and `engine/src/workflow/multi_turn.cpp`.
The tracking pass uses streaming 3D DDA traversal with cubic Bernstein bounds, unified 8-corner `SupportClass` checks, collinear H/V rejection, triangle-connected H/V pruning, unbridged pinch-contact and gradual cumulative drift vetoes, and post-tracking cut evaluation (`NO_VALID_CUT` when no single triangulated component spans all joins).
The hybrid pass validates finite flag bytes and baseline CT consistency, separates `OBSERVED`, `INFERRED` and `FORBIDDEN` states in `evidence_state.npy`, and emits separate validated (`track_flat_*`) and exploratory (`exploratory_*`) rasters.

Each Z band includes the full turn interval. The engine checks the flattened chart for overlaps before sampling.
For tiled exports, adjacent tiles share one pixel so the [audit](native-surface-audit.md#joint-interval) sees every raster cell.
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
Check CT support between the leading estimates and from each leader to its selected offset.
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

Check CT along incident edges and both triangle diagonals.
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
Reject a move unless the energy falls, CT links hold, the turn remains valid and all incident faces pass the geometric limits.
Resample CT at the resulting XYZ. Preserve holes. The initial audit still describes the input atlas.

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
Check CT along both attachment segments and the intervening fibre segment.
Require absolute tangent projection on the normal of at most 0.5 and tangent agreement of at least 0.8.
These checks give component support. They do not identify a physical sheet at every pixel.

Require consistent band assignments from guide anchors in distinct columns and a path from both directions.
Paths can traverse rows along paired links. Select a matching pair first, then favor smaller separation.
The group and role maps describe a local choice. The selected neighbor may change across the grid.
A pair without an assignment cannot supply a sample.

Retry codes 2, 6, 7 and 8 only. Keep the original vetoes for competing paths, divergence, alternatives and guides between bands.
Each available arrival must lie in the selected run and connect through CT to the candidate.
A bright guide stays at zero offset. A dark guide needs two arrivals within two voxels. Use their mean.
Recheck the winding, geometry, component support and bidirectional reach before UV refinement.
The new risk is 0.75 except at anchors. Inspect `track_pair_added.npy` separately from the cumulative recovery map.

#### Hybrid audit

Enable `HYBRID` to run strict paired tracking and CT surface extraction on one manifest.
The joint audit MUST preserve paired coordinates and intensities. It MUST reject candidates with competing bands, bracketed guides, divergent arrivals or alternative paths.
New samples MUST connect to shared observations through the same material component after pruning.
The audit MUST check CT links, winding labels, two directional paths and both fibre families.
New triangles MUST meet `TRACK_RECOVER_LIMIT` on both raster splits. Existing triangles keep their previous bounds.

Inspect `hybrid/report.json` and `hybrid/source.npy`. Source codes 0, 1 and 2 indicate missing, paired and added samples respectively.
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
Its identifier does not certify physical identity. Check both flanks on the original CT.
The atlas can omit valid material where the old guide crosses a dark region.
The common raster therefore measures registration as well as surface coverage.

Read `material_mesh.npy` when supported samples exist. Each row contains XYZ in micrometres, group, projection, three neighbors and patch identifier.
Projection zero uses longitudinal X with depth Y. Projection one uses longitudinal Y with depth X.
Neighbor indices start at one. Zero indicates an absent neighbor.
The neighbors follow the longitudinal direction, positive Z and the diagonal to the opposite corner.
Use both triangles of a square only when the diagonal exists. Cross-projection matches share group identifiers without adding mesh faces.

Match the guide to a native triangle at the same longitudinal position and height within four voxels.
Check CT along the registration segment and apply the turn veto after extraction.
Reject conflicting matches, orientation changes and discontinuous CT, group or winding links.
Check all incident faces against the 10% peak limit. Apply inverse UV refinement across the whole retained raster.
The stricter comparison mask requires local H/V anchors and paths from both directions.

Use `material_component.npy` for group identifiers, `material_xyz_um.npy` and `material_ct.npy` for the projected samples.
In `material_code.npy`, 1 means retained, 2 missing, 3 conflicting, 5 turn conflict and 6 geometric or link failure.
Zero marks the exterior. `material_local.npy` also uses codes 7 and 8 for lost support and missing paths.
The `track_flat_*` files contain the refined CT, XYZ and distortion. The graph and the projected raster require separate review.

## Final turn metric

The single-turn and batch paths run a CPU refinement on the final locked grid.
The coarse OBJ, its UV coordinates and the `fibre_align` statistics describe
the initial parametrization. Use `turn_metric` to assess the grid used to
render CT. Keep the field, phase, pitch and mask fixed when comparing runs.

This example adds a strict one percent limit to an existing single-turn recipe.

```json
{
  "flattening": "turn-slim",
  "turn_metric": {"iterations": 96, "limit": 0.01, "strict": true}
}
```

| Setting | Default | Meaning |
| --- | --- | --- |
| `iterations` | 96 | Maximum block iterations, 0 to 512. Zero keeps the post-lock samples and runs the audit. |
| `limit` | 0.01 | Absolute deviation of each principal stretch from 1. Use a fraction strictly between 0 and 1. |
| `strict` | false | Fail the transaction if any nonempty sheet fails the metric checks. The default keeps the output for inspection and records `passed`. |
| `coarse_stride` | 0 | Automatic extraction spacing. Values 1 to 24 force a spacing in field cells and bypass further automatic reduction. Check memory before forcing 1. |
| `tile_side` | 4096 | TIFXYZ delivery tile size in pixels, 8 to 4096. A smaller size forces tiling when either dimension exceeds it. Adjacent turn tiles share one row or column. |

For each complete four-pixel cell the CLI MUST check both triangles, split
along the northeast to southwest diagonal. A hole has no implied triangles.
On each triangle take an orthonormal basis of its physical tangent plane.
The two singular values of the map into physical UV give the minimum and
maximum length ratios over all tangent directions. The error is the larger
absolute deviation from 1. The check covers shear and arbitrary in-plane
rotations. It cannot measure displacement to a different sheet.

The solver uses 256 by 256 cell blocks. It holds each boundary and each
incomplete fan fixed. It fits rotations to the locked metric, then gives
extra weight to high errors. It backtracks updates to keep positive signed
UV areas. It samples the same 3D triangles by barycentric interpolation
and normalizes the interpolated normals. It MUST retain the mask. It MUST
reject candidates that increase peak or mean squared error over the locked
block, lose a sample, or increase the count of raster face normals that
disagree with the supplied normals. This last check is a warning for local
orientation. It cannot exclude a remote intersection.

The single or per-sheet receipt gives the maximum, RMS, number above the
limit and the worst zero-based row, column and half. Half 0 starts at the
northwest vertex and half 1 at the southeast vertex. A singular face gives
a null maximum and fails the check. The stages are `locked_xyz` before the
fit, `material_uv` on the same triangles, `export_xyz` on the resampled
grid and `tifxyz` with the renderer's float32 conversion where CT is present.
The strict check requires full material and output support, at least one
complete cell, zero singular faces, a maximum within the limit on the fitted
material and delivered grids, and consistent output normals.
The `pinned_face_lower_bound` field gives a lower bound from triangles with
three fixed vertices. Zero can mean no such triangle was tested.
`COMPLETE` indicates successful extraction. Physical acceptance stays separate.

With `sheet_lock.pixel_lock=false`, the coarse route still projects to
the full field but skips CT profile and side-offset refinement at the pixel
stage. The pixel stage uses `pixel_max_shift_um` as its own limit. A fibre
file is filtered by the crop before deterministic H/V sampling. Faces
without observations get zero alignment weight. Components with mixed
weights use the CPU solver because the v1 GPU interface takes one weight.
Zero frame smoothing passes preserve raw measurements.

To test if an intact triangulation can meet a requested maximum, use the
[fan certificate](../../../benchmarks/turn_slim/README.md). A bound applies
only to the specified vertices, metric and incident faces.

## Paired material surface

For single or batched turn-slim extraction, add these top-level keys to a
recipe with CT and a physical pitch. Both sheet lock stages must be active.
Use the normal JSON syntax of the existing extraction recipe.

```json
{
  "flattening": "turn-slim",
  "write_npy": true,
  "sheet_lock": {"enabled": true, "pixel_lock": true, "surface_side": "recto"},
  "material_fit": {"iterations": 32, "max_shift_px": 0.5, "tether": 0.025, "normal_weight": 0.12}
}
```

Omit `material_fit` to keep the original path. Set its iterations to 0 for
E9. The reference is the raster immediately before pixel lock. Mesh lock
has already run. Whenever the final turn metric accepts an inverse UV
mapping, it transports this reference with the same triangle and weights.
For E10 the solver adjusts the resulting material XYZ at fixed pixels.
It minimizes a regularized symmetric Dirichlet energy with a position
penalty and a penalty on the normal components of both tangents.
Four vertex colors allow independent updates. Each accepted step decreases
the local energy. The radius is measured from E9 in units of output pitch.
It does not bound distance to the CT. The sampler stays fixed.

Each nonempty export adds `material_xyz.npy` and
`material_to_sample_um.npy`. Both have the shape of `xyz.npy`. Their sum
recovers the CT sample in micrometres on the shared mask. Use `xyz.npy`
and `normals.npy` for rendering. The material arrays do not replace the
mesh OBJ or the TIFXYZ. The extra peak storage for the three dense float64
XYZ buffers is 72 bytes per raster position, plus block and solver storage.
Account for concurrent batch slots.

The receipt field `turn_metric.material_fit` gives `before`, `after`,
`reverted` and the parameters. A regular input reverts if peak or squared
error rises. The solver also rejects an increase in singularities or normal
disagreements. Strict mode checks the material output and retains every
previous check on the locked map and sampler exports. The pre-existing
`material_uv` score still refers to the locked 3D surface before inverse
rasterization. A request for `recto` can have unassessed side orientation.
Check the sheet-lock receipt before interpreting anatomical accuracy.

The [material experiments](../../../benchmarks/turn_slim/material.md)
also include offline forward UV and cut atlas solvers. These solvers do
not change the default CLI renderer.

## Experimental opposed CT edges

For the E16 and E17 experiments, merge these settings into a single-level
turn recipe with calibrated CT. Omit both new keys for the previous path.

```json
{
  "flattening": "turn-slim",
  "turn_metric": {"coarse_stride": 1},
  "sheet_lock": {
    "enabled": true,
    "surface_side": "recto",
    "recto_edges": "guarded",
    "recto_threshold": 80,
    "pixel_lock": false
  }
}
```

Use `pair` for E16 and `guarded` for E17. Both operate on the native mesh
before flattening. They require a unit field stride, no probability volume,
no side offset, automatic step size, active mesh guards and a positive phase
limit below half a turn. A unit stride can require more RAM than the automatic
stride. Use a crop first. Batch extraction and a second density lock are
unsupported. CT uses the existing resident or chunked reader.

The signed profile has 31 samples separated by the smallest CT spacing,
from −15 to +15 along the increasing-field normal. The profile uses the
negative-W edge as the recto hypothesis. The field sign and the inferred
side need independent confirmation for each scan. The default threshold
is 80 on the tested 8-bit CT. Recalibrate this positive intensity threshold
for other scans.

The estimator selects the nearest unambiguous band center within three
samples. It requires at least three bright samples and two dark samples
on each side. It interpolates both half heights against the local background.
The minimum contrast is 35 at threshold 80. It scales linearly with the
configured threshold. The accepted thickness is two to fourteen sample
spacings. Unsupported vertices stay fixed. The native solver regularizes
the displacements, bounded between zero and each proposed edge. The
existing phase, stretch and normal checks remain active.

Guarded mode also requires the starting point inside the fitted band.
It pins the mesh perimeter and rejects conflicting H/V medians in that
band when H lies more than half a sample toward increasing W from V.
It samples motion in steps of at most one quarter of a CT spacing,
stopping before a dark sample. These local guards do not establish global
sheet identity. This mode does not jointly reconstruct adjacent turns.

The `sheet_lock.recto_edges` receipt reports the threshold, direction,
observed pairs, median thickness and median lower bound on the smaller dark
gap. Those estimates precede motion. Counts of conflicts, outside origins
and pinned perimeter vertices can overlap. The `moved` count measures final
native mesh motion. The raster can differ in shape and physical support
after flattening. Compare both surfaces with fixed physical rays and check
the exported metric before using any candidate.

For the paired PHerc1447 study, use a parent with one folder per crop
and a sibling extraction recipe for each folder. Run the following command
with a new output path, using the same CPU build for the three extractions.

```sh
python benchmarks/turn_slim/recto_native.py "$BASE" "$OUT" --cli "$CLI"
```

The benchmark compares native OBJ motion to unlocked Surface Nets at
identical vertex indices. It also compares the new raster to the original
export on the original CT rays. The two measurements have different
reference surfaces. Each crop uses the 8-bit threshold of 80. Native mode
backs off residual stretch and orientation violations on each offending
face. It fails extraction if the backtracking budget is exhausted.
