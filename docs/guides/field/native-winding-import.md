# Importing historical winding tiles in C++

Use `winding_manifest` as the reconstruction input of a
[standalone recipe](../../tutorials/native-workflow.md). It accepts a path relative to the
recipe or an object with `path` and `sha256`. Reusing existing predictions
requires neither an inference runtime nor a model checkpoint.

```json
{
  "schema": "sprezzatura-native-v1",
  "frame": "synthetic/planar",
  "calibration": "four voxels per turn",
  "sheet_step": 1,
  "grid": {
    "shape_zyx": [6, 8, 24],
    "origin_xyz": [10, 20, 30],
    "spacing_xyz": [2, 3, 4]
  },
  "winding_manifest": "winding_tiles.json",
  "ct": "ct.npy",
  "solver": {"mode": "session", "maxiter": 1000},
  "surface": {"level": 2.125, "pitch_um": 1, "offsets_um": [-1, 0, 1]}
}
```

## Reproducible example

In a build with testing enabled, select a new output directory.

```sh
build/engine/tests/workflow_winding_import_test --fixture planar
build/sprezzatura run --config planar/recipe.json --output planar/run
build/sprezzatura verify --output planar/run
build/sprezzatura verify-tifxyz --source planar/run/render/data/tifxyz
```

Two overlapping tiles have opposite phase gradients and different phase
offsets. The expected field at zero-based X index x is x / 4. The requested
level intersects the grid at x = 8.5, or physical X = 27. This synthetic
example tests alignment, signs and units. Physical review requires real data.

## Manifest contract

The manifest schema is `winding-tiles-v1`. Its `frame` and `spacing_xyz`
must match the prediction lattice. The [recipe](../models/native-resample.md) uses
`map_grid` when present and `grid` otherwise. Positive `voxel_um` records the nominal voxel size.
Optional `model`, `checkpoint_sha256` and `ct_sha256` record provenance.
A digest in this metadata does not authenticate a model or a sampling CT.

Each item in `tiles` must provide a unique nonblank `id`, relative `path`,
`sha256`, physical `origin_xyz` and `shape_zyx`. The optional per-tile
`spacing_xyz` must agree with the grid. Paths stay beneath the manifest
directory. Parent traversal and symlink components are rejected.

The recipe
pins the manifest and each archive. Tile extents start at two nodes
per axis. Tile origins must map to integer offsets within `1e-8` lattice
units. Tiles must jointly cover each node. A tile must fit inside the
prediction lattice unless the manifest supplies global `tile_signs`.

Globally signed tiles require `grad_phi_xyz` and `feather`. The reader
clips them to the lattice and skips disjoint tiles. A retained crop can
be one node thick. This import performs no interpolation across mismatched grids.

The [resident importer](../../../engine/include/wf/winding_import.hpp) checks
coverage and decodes required members during import. The disk indexer
binds metadata and hashes and checks the union of the clipped tile extents
before a sweep. Disk preparation also checks the member data and the summed
feather weights. A successful index alone cannot establish positive weights.

NPZ archives contain `surface_prob` (alias `band_p`), `phase` and
`normal_xyz` (alias `normal`). Scalars use ZYX with an optional leading
singleton. Normals have three XYZ components. Channel-first and channel-last
vectors both work.

The reader chooses channel-last when both layouts fit.
Phase uses turns. The historical archive reader tolerates roundoff up to
`1e-6` outside [0, 1] for probability and feather values. It clamps those
values to [0, 1] before FP32 conversion. [Observation preparation](../../ref/native-observations.md) aligns normals to
the physical phase gradient, synchronizes signs over overlaps and feathers
the blend. A node requires blended probability at least 0.2 and nonzero
gradient magnitude above 1e-7 turns per micrometre to enter the observation mask.

[AFV cuts](native-afv.md) can use the optional `embedding` and `feather`
members. The reader normalizes embeddings on demand and supplies geometric
feather weights if absent. Observation preparation alone skips decoding
embeddings. For cuts, each tile retains the decompressed NPY embedding at
its original precision and expands only the vectors needed at interpolation
corners. A 192³ tile with 32 FP16 channels therefore requires 432 MiB for
the retained embedding, plus decompression workspace and other tile data.
The [resident array limits](../../ref/native-arrays.md) and NPZ size limits still apply.
