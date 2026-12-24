# Preparing a disk-backed observation grid

`sprezzatura scroll prepare` converts a calibrated CT, an aligned presence
map, an aligned winding prediction or a winding archive into hash-pinned inputs for
[global sweeps](native-sweeps.md). The CPU workflow uses local arrays.
It does not run a model. Only `scroll solve` evaluates global convergence.

Supply the scan calibration and physical geometry in the example below.
Save the recipe as `scan.json`. Choose a private local POSIX directory.
Keep the inputs and binary
unchanged throughout the run. When preparation reports `COMPLETE`, run
the second command.

```sh
sprezzatura scroll prepare --config scan.json --output grid
sprezzatura scroll solve --config grid/complete/solve.json --output solution
```

Coordinates and spacing use XYZ in micrometres. Storage dimensions use
ZYX. Source paths resolve relative to the recipe.

```json
{
  "schema": "sprezzatura-native-v1",
  "frame": "synthetic/stripes",
  "calibration": "four voxels per period",
  "sheet_step": 1,
  "grid": {
    "shape_zyx": [6, 8, 32],
    "origin_xyz": [0, 0, 0],
    "spacing_xyz": [1.5, 2.75, 3.75]
  },
  "ct": "ct.npy",
  "solver": {"method": "schwarz", "chunk": 32, "rtol": 1e-8}
}
```

Specify one source. Match each array to the grid. Use an
[NPY file or Zarr v2 array](../../ref/native-arrays.md). Supply a path or descriptor with
`path` and optional `sha256`. Preparation neither resamples nor crops
misaligned inputs.

* `ct` uses a global patch-based Otsu threshold unless an explicit
  numerical `threshold` accompanies it.
* `presence` takes `probability` and an optional boolean `validity`.
  Invalid samples remove all support within the 40-node halo on every axis.
* `winding` takes `probability`, `phase`, `normal`, an optional `sign`
  of +1 or −1, and an optional boolean `confidence_weights` (default `false`;
  or top-level `winding_confidence_weights`, but not both). Normal components
  append a trailing XYZ dimension of three. When enabled, observed nodal weights
  scale continuously over [0.05, 1.0] from probability and directional vector
  coherence instead of staying flat above the threshold.
* `winding_manifest` is a path or pinned descriptor for a
  [winding-tiles-v1 archive](native-winding-import.md). The registration
  rules for frame, lattice and tile hashes apply. A grid may exceed
  the resident size limit. Each individual NPZ tile still has to fit in
  memory during alignment. Reduced tiles supply `grad_phi_xyz` and
  `feather` in addition to probability, normal and phase. When the
  manifest supplies `tile_signs`, preparation preserves them even on
  cropped tiles. It skips tiles outside the grid. Globally signed or paged
  manifests also accept sparse air tiles (`"air": true` with empty
  `"sha256"`): alignment synthesizes zero prediction maps with analytical
  `feather` weights without reading an NPZ archive, and AFV cut checks and
  tile validation skip air tiles.

Optional solver terms are top-level fields. Preparation records each
term file's canonical absolute path and SHA-256 in both `PREPARE.json`
and the generated recipe. Changing a path or its contents prevents
resumption.

* `fixed`, `initial` and `reference` use the full ZYX grid. A reference
  requires a matching `reference_weight` grid or a scalar array file.
* `pairs` is an integer array with two columns of flattened node indices.
  A numerical `pair_weight` requires pairs.
* `constraints` is the grouped NPZ archive with `nodes`, `coefficients`,
  `shape_zyx`, `weights`, `targets` and `groups`. Add `indptr_v1` for
  [compressed sparse rows](../../ref/native-solve.md).
* `fibres.afv` selects an AFV database. Supply `geometry` when the file
  lacks a frame. `source`, `max_pairs`, `lags_um` and `long_weight`
  follow the resident AFV reader. Preparation checks the frame, support
  and pair budget before publishing the solve recipe. It pins the database
  and any separate geometry file by digest. Set `fibres.profile` to
  `afv-v1` for short-pair weight 1 or `recipe-v1` for weight 3 (default).
  An explicit positive `weight` takes precedence. With `winding` or
  `winding_manifest`, AFV cuts are on by default. Use `cut_phase_turns`
  and `cut_min_cosine` as in the [AFV reader](native-afv.md). Preparation
  pins the cut inputs under `fibres` in `complete/solve.json`. Each solve
  rebuilds the same rows and reports `afv_cuts`. Set `winding_cuts` to
  `false` only to keep pairs through phase jumps.
* `fibres.fibre_pairs` selects [same-fibre rows](native-fibre-pairs.md)
  from a `SPZPAIR1` stream. Supply the physical XYZ spacing and origin
  of the source samples. When `winding_cuts` is enabled, preparation
  streams the input against the prepared `winding` tiles,
  writes a filtered `pairs.bin` under `complete/`, and pins its digest in
  `solve.json`. The solver constructs stencils on the field grid.
* Alternatively, `fibres` takes `qual`, an aligned two-channel probability map. Set
  `layout` to `2ZYX` (default) or `ZYX2`. Optional controls include a
  positive `weight` (default 3), `downsample` of 2 (default) or 4, and
  an aligned boolean `support` mask. Each axis needs at least twice
  the downsampling factor. The [disk solver](native-sweeps.md) reads
  blocks and stores the pooled grid in scratch files. Check its axis and pooled
  cell limits before preparation. Choose either `fibres` or `constraints`
  when supplying these rows.

Preparation forwards optional `solver.spill_rows` and positive
`solver.robust_delta` into `complete/solve.json` for
[paged rows](native-sweeps.md#page-the-local-rows) and Huber IRLS sweeps.
For Huber sweeps each `groups` entry MUST be `-1`. Preparation rejects
grouped rows before publishing `complete/`.
Preparation also forwards `solver.min_normal_rate` in (0, 0.9] for
[monotonicity rows](native-sweeps.md).
The top-level boolean `winding_robust_sync` (requires `winding_manifest`)
selects robust tile sign synchronization. Overlap couplings multiply the
feathered normal and phase score by `pa * pb` and drop pairs with a
probability below 0.2 on either side.
A virtual radial gauge node in the XY plane connects tiles whose outward
coherence is at least 0.6 in magnitude. This assumes a scroll axis along Z.
The top-level `unobserved_weight` in (0, 1] (requires `winding` or
`winding_manifest`) replaces the default weight `1e-3` of unobserved nodes.
A smaller value decouples air and damaged regions from the observed sheets.
The top-level `inpaint_target_passes` in `[0, 64]` (default `0`; requires
`winding` or `winding_manifest`) runs that many streaming 3-plane passes of
masked 6-neighbour harmonic diffusion on `target.npy` strictly over
unobserved nodes (`observed == 0`), leaving every observed node bit-for-bit
unchanged. This prevents zero-target air gaps between adjacent sheets from
attenuating observed winding gradients across `obs-gap` and `gap-gap` edges.
The optional top-level `ct_pitch` object (requires `winding` or
`winding_manifest`) rescales observed target magnitudes strictly on
`observed == 1` nodes before `inpaint_target_passes` using blind 1D CT
autocorrelation along observed winding normals on a coarse probe lattice.
Supply `ct` (NPY or Zarr v2/v3 path or pinned descriptor) and optional
`ct_grid` (`origin_xyz` and `spacing_xyz` in micrometres when `ct` uses a
finer or shifted lattice than `grid`). Optional numeric fields default to
`min_pitch_um: 60`, `max_pitch_um: 400`, `window_um: 1200`,
`probe_spacing_um: 192`, `min_prominence: 0.2`, `min_coherence: 0.85`,
`min_obs_fraction: 0.15`, `min_scale: 0.6`, `max_scale: 1.8`,
`smooth_passes: 6` (in `[0, 64]`), and `prior_weight: 0.05`.
Preparation evaluates the coarse lattice using bounded 3D crops, skips empty
air blocks without reading CT, filters outliers with a 3×3×3 median,
applies damped log-scale diffusion, streams the rescaled `target.npy` before
inpainting, and re-pins the `target.npy` digest.
The optional top-level `prob_peaks` key (`true` or an options object;
requires `winding` or `winding_manifest`; rejects `false` and cannot be
combined with `ct_pitch`) rescales observed target magnitudes strictly on
`observed == 1` nodes before `inpaint_target_passes` by counting prominent
1D peaks in `surface_prob` along local observed winding normals on a coarse
probe lattice. Optional numeric fields default to `window_um: 1000`,
`sample_step_um: 0` (half of the minimum field spacing),
`probe_spacing_um: 192`, `min_height: 0.2`, `min_prominence: 0.1`,
`min_peak_distance_um: 48`, `min_coherence: 0.85`,
`min_obs_fraction: 0.15`, `min_scale: 0.6`, `max_scale: 1.8`,
`smooth_passes: 6` (in `[0, 64]`), and `prior_weight: 0.05`.
`PREPARE.json` records `confidence_weights`, `robust_sync`,
`unobserved_weight`, `inpaint_target_passes`, `ct_pitch` and `prob_peaks`
only when they are set.
Preparation checks registration and array shapes. The global solver
validates numerical contents, individual rows and solver controls.

## Reproduce a combined product

Use a new fixture directory in a test build. This example combines
globally signed reduced tiles, a fibre pair and a separate rendering CT.

```sh
build/engine/tests/workflow_winding_import_test --reduced-fixture reduced
build/sprezzatura scroll run --config reduced/volume.json --output reduced/run
build/sprezzatura verify-tifxyz --source reduced/run/products/render/data/tifxyz
```

Expect global convergence and one stencil row. This synthetic example
checks registration and product delivery. It does not calibrate a model.

## Execution and restart

The numerical core covers at most 64³ nodes per block. CT and presence
read 40 nodes of halo. Winding reads five for the central derivative and
Gaussian smoothing. Preparation reduces global orientation statistics
in C order before constructing final field targets. Low-confidence
winding nodes use one confidence-weighted fallback sign.
Tests compare every output element to the resident CPU implementation
across a 64-node boundary.

For a manifest, the reader hashes the source archives, then aligns one
tile at a time. It preserves each tile's full phase gradient and
orientation. The reader caches these products under `aligned-N` at
64 bytes per tile node or 72 for reduced tiles, including overlap.
Without global signs, pairwise agreement reads at most
65,536 samples per tile and pass, in storage order. The global sign
graph uses the resident synchronization algorithm and supports up to
65,536 tiles and 262,144 nonzero overlap edges. The sign vector is in
`alignment/receipt.json`. Blending follows original manifest order.
Any uncovered grid node prevents publication. Resume verifies committed
tile cache hashes and alignment before continuing. The cache is additional
to the per-grid storage below. It avoids decoding the source NPZ archives
again for every overlap, block or restart.

`PREPARE.json` binds configuration,
binary and input digests. Create `grid/STOP` to pause after an active
block or linear scan batch. To resume, remove `grid/STOP`. Repeat the
same command. The process checks the receipt chain and recomputes any
unfinished block. It repeats orientation and final output for unfinished
results. A sealed result checks
source and product digests again. Keep original inputs and the workspace
unchanged. Revised inputs require a new directory.

Private `records.bin` uses 16 bytes per CT or presence node and 64 bytes
per winding node. `complete` adds 33 bytes per node for FP64 target and
weights plus boolean support, along with small NPY headers and receipts.
Allow space for metadata, Zarr decompression and a separate solver
workspace. Full-source hashing reads all input bytes. A `COMPLETE`
receipt covers preparation only. Use `complete/solve.json` in the
[global solver](native-sweeps.md) to check convergence. Physical accuracy
and model quality need independent review.
