# From a calibrated CT to a verified sheet

Use `sprezzatura scroll run` to run [preparation](../guides/field/native-prepare-grid.md),
[global Schwarz sweeps](../guides/field/native-sweeps.md), [slab extraction](../guides/surfaces/native-slabs.md)
and CT projection in one workspace. This CPU route uses the native
executable throughout. Keep all files on a trusted local POSIX filesystem.
Repeat the invocation to continue a paused run or check an existing result.

## Reproducible example

Start in an empty directory with the C++ executable on PATH. The demo
provides a small synthetic CT with known sampling. For your own input,
substitute the actual frame, calibration, geometry, level and solver settings.

```sh
sprezzatura demo --output scan
cat >scan/source.json <<'EOF'
{
  "schema": "sprezzatura-native-v1",
  "frame": "synthetic/planar",
  "calibration": "two bright and two dark samples",
  "sheet_step": 1,
  "grid": {
    "origin_xyz": [0,0,0],
    "spacing_xyz": [1.5,2.75,3.75],
    "shape_zyx": [6,8,32]
  },
  "ct": "ct.npy",
  "solver": {"chunk":32,"rtol":1e-8,"local_rtol":1e-12,"maxiter":2}
}
EOF
cat >scan/volume.json <<'EOF'
{
  "schema": "sprezzatura-volume-v1",
  "source": "source.json",
  "surface": {
    "slab_cells": 2,
    "level": 2.15,
    "pitch_um": 1,
    "offsets_um": [-1.5,0,1.5]
  }
}
EOF
sprezzatura scroll run --config scan/volume.json --output volume --sweeps 0
sprezzatura scroll run --config scan/volume.json --output volume
sprezzatura verify-tifxyz --source volume/products/render/data/tifxyz
sprezzatura scroll run --config scan/volume.json --output volume
```

The initial zero budget exercises pause and restart on this fixture.
Examine the JSON status. `PAUSED` identifies the incomplete stage.
`COMPLETE` reports `global_converged` as `true`, the relative residual
in `relative` and `physical_review` as `unassessed`.
A numerical tolerance alone cannot establish segmentation accuracy.

## Input and result contract

* Resolve `source` relative to the volume file. Resolve paths inside the
  source file relative to that file. The source accepts a preparation
  request for CT, presence, aligned Winding Surface or a tiled winding
  manifest.
  A prepared observations file such as `grid/complete/solve.json` skips
  preparation. Use the solver and external constraint options documented
  for the corresponding command.
* The volume takes a separate `ct` for rendering when there is no source
  CT. This path resolves relative to the volume file. Supply `ct_grid`
  with explicit XYZ origin and spacing in µm when the rendering CT has
  different sampling. A shared CT must keep its initial calibration.

    For [tiled inference](../guides/models/native-infer-tiles.md) point `source` to the
    exported preparation file and `ct` to the corresponding source CT.
    Copy `ct_grid` from the prediction receipt for a cropped input.
    Different array extents require explicit CT geometry.
* The surface uses the [regular surface settings](native-workflow.md).
  Specify `slab_cells` in 1 through Z minus one. Use one explicit
  `level` or an ordered `levels` array for [sheet batches](../guides/surfaces/native-sheets.md).
  Consecutive open spiral turns can also use a top-level
  [stitch request](../guides/surfaces/native-stitch.md). This path uses CPU projection.
* `VOLUME.json` pins the source, CT, inputs and executable. The direct
  children are `prepare/` when needed, `solve/`, `surface_input/` and
  `products/`. Only a converged field reaches the product stage.
  The top-level `complete/receipt.json` links the verified stage receipts,
  field hash and product recipe. Examine `pair_rows` and `stencil_rows`
  to make sure that the requested constraints reached the objective.
  Keep the initial files and paths.
* To request a stop at a checkpoint, run `touch volume/STOP`. To resume,
  remove that marker. Repeat the command. A changed recipe, input or binary
  requires a new workspace. Each child enforces its own integrity checks.

## Optional GPU flattening

For a single level or a batch, the standalone CLI can refine each mesh
with [direct cuDSS SLIM](../guides/surfaces/native-slim-cpu.md#optional-direct-cuda-solver).
This experimental option affects only UV refinement. It leaves the global
field solver unchanged and needs no Python environment or CuPy.
Select a trusted library and compute its digest on the execution host.

```sh
export WF_SLIM_LIBRARY="$(realpath /path/to/libwf_cudss.so)"
sha256sum "$WF_SLIM_LIBRARY"
```

In the example above, add `"flattening": "cuda-slim"` and
`"cudss": "<64 lowercase hex digits>"` to `surface` using the printed digest.
Use a new output directory. Keep the canonical library path and hash
unchanged on resume and verification. The manifest pins both before any
sweeps.

Loading or solving errors stop projection and leave the volume
incomplete. Examine each `flatten/receipt.json` for `projection`, energy
and convergence. The spiral stitching profile still requires spiral projection.

## Capacity

Observation preparation, field updates and field reads are blockwise.
Budget disk for staging, preparation and solver generations. Reading a
compressed archive can still require one complete tile in RAM. The [global solver](../guides/field/native-sweeps.md#objective-and-limits) reads sparse
constraints and Qual inputs in pages.

Allow disk space for pooled coverage
and sorted seed runs. Allow memory for the page cache and all local
terms in each active window. The resulting mesh
and raster still need memory. The renderer samples one layer in batches. Plan slab depth with the full XY
plane size. A large Z dimension alone does not require a resident field.

Examine the [tests](../../tests/scripts/native-volume.sh) for corruption, restart
and calibration cases. Real scrolls require independent physical review.
