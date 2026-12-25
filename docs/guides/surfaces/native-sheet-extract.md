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
   `surface_prob` peaks, and local V/H `SPZFIBR1` fibre depth medians with
   global Huber-IRLS Laplacian smoothing (`recto` targets V fibres, `verso`
   targets H fibres, `mid` blends both with CT/probability).
3. **Fibre-aligned SLIM flattening and smooth rasterization
   (`flatten_fibre_aligned`, `rasterize_smooth_grid`)**: constructs a local
   right-handed `(t_H, t_V)` frame aligned to the umbilicus tangent and nearby
   V/H fibre tangents (smoothed via `(cos 2a, sin 2a)` Jacobi passes), seeds
   with a frame-aligned Poisson solve (falling back to a centered
   constant-curvature circular-arc lens Tutte embedding with bit-exact
   power-of-2 scaling and guarded Kabsch rotation, and then adaptive geodesic
   dual-BFS bisection with bowtie fan splitting if conformal underflow or flips
   persist), minimizes symmetric-Dirichlet SLIM plus quadratic frame alignment
   with adaptive per-vertex relative diagonal damping (using parallel
   aggregation-MG PCG from `surface_amg.hpp` when `solver: "amg"` or when
   `solver: "auto"` exceeds direct Cholesky limits) and flip-free
   backtracking, packs components by translation only, orients
   vertex and raster normals with component/global majority voting against the
   field gradient (never per-vertex sign flips), and rasterizes smooth
   interpolated normals. When `z_band_planes` is set, overlapping Z bands are
   extracted independently, rigidly aligned over their actual covered Z
   intersection via 2-pass trimmed Kabsch with local `(U, V)` tangent
   projection, copied at exact integer offsets, and cosine-blended across the
   overlap. Grids larger than `16,777,216`
   pixels are automatically tiled into `4096 x 4096` verified TIFXYZ tiles
   under `tiles/tile_rrrr_cccc/tifxyz/`.

## Configuration keys (`sprezzatura-sheet-extract-v1`)

| Key | Required | Description |
| --- | --- | --- |
| `schema` | yes | Must be `"sprezzatura-sheet-extract-v1"`. |
| `field` | yes | Winding field path (or `{path, sha256}`). |
| `mask` | no | Optional binary support mask path (or `{path, sha256}`). |
| `grid` | yes | Field placement (`origin_xyz`, `spacing_xyz`). |
| `sheet_step` | yes | Positive field change per sheet. |
| `level` | yes | Target isosurface level (or starting integer turn). |
| `turn` | no | Spiral turn specification (`umbilicus`, `h`, `phase`). |
| `turn_end` | no | Inclusive final integer turn when `multi_turn` is `true`. |
| `multi_turn` | no | Enable branch-cut-free multi-turn stitching (default `false`). |
| `require_mask` | no | Skip cells without full corner mask support (default `false`). |
| `guide_smooth_sigma` | no | Optional separable 3D Gaussian guide pre-smoothing radius in field cells used only for extraction (default `0`, disabled). Sheet locking always measures against the unsmoothed field. |
| `min_component_faces` | no | Discard connected components with fewer than this many faces when `> 0`, always keeping at least the largest component (default `0`). |
| `min_component_fraction` | no | Discard connected components smaller than `ceil(fraction * max_faces)` in `[0, 1]` (default `0`). |
| `ct`, `ct_grid` | no | CT volume for sheet locking and TIFXYZ rendering. |
| `offsets_um` | no | Normal sampling offsets in micrometres (default `[0]`). |
| `surface_prob`, `surface_prob_grid` | no | Optional WSM surface probability volume. |
| `fibres` | no | Optional binary `SPZFIBR1` polyline file. |
| `fibre_family` | no | Fibre filter: `"V"`, `"H"`, or `"HV"` (default `"HV"`). |
| `pitch_um` | no | Output raster pixel pitch in micrometres. |
| `sheet_lock` | no | Boolean or options object (`max_shift_sheets`, `max_shift_um`, `ct_sigma_um`, `smoothness`, `huber_um`, `surface_side`, `side_offset_um`, `pixel_lock`, `pixel_max_shift_um`, `pixel_smoothness`, `pixel_iterations`, `pixel_max_stretch`, `mesh_max_stretch`, `anti_fold_min_cos`, etc.; `mesh_max_stretch` defaults to `1.45`, `0` disables). |
| `fibre_align` | no | Options object (`align_weight`, `iterations`, `rtol`, `umbilicus`, `fibre_search_radius_um`, `frame_smooth_passes`, `max_p95_stretch`, `solver`: `"auto"`, `"direct"`, or `"amg"`, default `"auto"`). |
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
