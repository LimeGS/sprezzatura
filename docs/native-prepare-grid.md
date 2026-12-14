# Preparing a disk-backed observation grid

`sprezzatura scroll prepare` converts a calibrated CT, an aligned presence
map, an aligned winding prediction or a winding archive into hash-pinned inputs for
[global sweeps](native-sweeps.md). The CPU workflow uses local arrays.
It does not run a model. Only `scroll solve` evaluates global convergence.

```sh
sprezzatura scroll prepare --config scan.json --output grid
sprezzatura scroll solve --config grid/complete/solve.json --output solution
```

Save a recipe like this as `scan.json`, supplying the scan's calibration
and physical geometry. Coordinates and spacing use XYZ in micrometres.
Storage dimensions use ZYX. Source paths resolve relative to the recipe.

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

Specify one source. Each array must match the grid and can be an NPY
file or a Zarr v2 array, expressed as a path or a descriptor with `path`
and optional `sha256`. There is no implicit resampling or crop.

* `ct` uses a global patch-based Otsu threshold unless an explicit
  numerical `threshold` accompanies it.
* `presence` takes `probability` and an optional boolean `validity`.
  Invalid samples remove all support within the 40-node halo on every axis.
* `winding` takes `probability`, `phase`, `normal` and an optional `sign`
  of +1 or −1. Normal components append a trailing XYZ dimension of three.
* `winding_manifest` is a path or pinned descriptor for a
  [winding-tiles-v1 archive](native-winding-import.md). The registration
  rules for frame, lattice and tile hashes apply. A grid may exceed
  the resident size limit. Each individual NPZ tile still has to fit in
  memory during alignment. Only its probability, normal, phase and
  optional feather members are needed.

Optional solver terms are top-level fields. Each file is pinned by
canonical absolute path and SHA-256 in both `PREPARE.json` and the
generated recipe. Changing a path or its contents prevents resumption.

* `fixed`, `initial` and `reference` use the full ZYX grid. A reference
  requires a matching `reference_weight` grid or a scalar array file.
* `pairs` is an integer array with two columns of flattened node indices.
  A numerical `pair_weight` requires pairs.
* `constraints` is the grouped NPZ archive with `nodes`, `coefficients`,
  `shape_zyx`, `weights`, `targets` and `groups`.
* `fibres` takes `qual`, an aligned two-channel probability map. Set
  `layout` to `2ZYX` (default) or `ZYX2`. Optional controls include a
  positive `weight` (default 3), `downsample` of 2 (default) or 4, and
  an aligned boolean `support` mask. The solver traces the entire map
  in memory. Each axis needs at least twice the downsampling factor.
  The map can have up to 16,777,216 nodes. Choose either `fibres` or
  `constraints` when supplying these rows.

Preparation checks registration and array shapes. The global solver
validates numerical contents, individual rows and solver controls.

## Execution and restart

The numerical core covers at most 64³ nodes per block. CT and presence
read 40 nodes of halo. Winding reads five for the central derivative and
Gaussian smoothing. Global orientation statistics are reduced in C order
before constructing any final field targets. This includes the single
confidence-weighted fallback sign used by low-confidence winding nodes.
Tests compare every output element to the resident CPU implementation
across a 64-node boundary.

For a manifest, the reader hashes the source archives, then aligns one
tile at a time. It preserves each tile's full phase gradient and
orientation. These products are cached under `aligned-N` at 64 bytes
per tile node, including overlap. Pairwise agreement reads at most
65,536 samples per tile and pass, in storage order. The global sign
graph uses the resident synchronization algorithm and supports up to
65,536 tiles and 262,144 nonzero overlap edges. The sign vector is in
`alignment/receipt.json`. Blending follows original manifest order.
Any uncovered grid node prevents publication. Resume verifies committed
tile cache hashes and alignment before continuing. The cache is additional
to the per-grid storage below. It avoids decoding the source NPZ archives
again for every overlap, block or restart.

Use a private local POSIX directory. `PREPARE.json` binds configuration,
binary and input digests. Create `grid/STOP` to pause after an active
block or linear scan batch. Remove it and repeat the same command. The
process checks the receipt chain, recomputes any unfinished block, then
repeats orientation and final output if needed. A sealed result checks
source and product digests again. Keep original inputs and the workspace
unchanged. Revised inputs require a new directory.

Private `records.bin` uses 16 bytes per CT or presence node and 64 bytes
per winding node. `complete` adds 33 bytes per node for FP64 target and
weights plus boolean support, along with small NPY headers and receipts.
Allow space for metadata, Zarr decompression and a separate solver
workspace. Full-source hashing reads all input bytes. A `COMPLETE`
receipt certifies preparation only. Physical accuracy and model quality
need independent review.
