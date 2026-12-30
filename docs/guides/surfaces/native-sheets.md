# Render several levels of one field

Use a private local POSIX filesystem. Select a new output directory
whose parent already exists. Keep the workspace, configuration, executable
and sources in place throughout the run.

Start from a native recipe with a CT volume and explicit field geometry.
Replace `surface.level` with `surface.levels`. Supply one to 32,768
finite values in strictly increasing or decreasing order. These are
absolute isovalues in the calibrated field.

For `surface.turn`, use
[signed integer turn indices](native-turn.md) instead. Signed CT offsets
are in µm along surface normals. The algorithm extracts one surface per supplied
value. It does not estimate the number, order or spacing of physical turns.

This example reads a previously solved field and its support from a
workspace called `scan`. All array paths are relative to the configuration.

```json
{
  "schema": "sprezzatura-native-v1",
  "frame": "synthetic/planar",
  "calibration": "Two bright and two dark samples per period",
  "sheet_step": 1,
  "grid": {
    "shape_zyx": [6, 8, 32],
    "origin_xyz": [0, 0, 0],
    "spacing_xyz": [1.5, 2.75, 3.75]
  },
  "ct": "ct.npy",
  "field": "scan/field/data/field.npy",
  "mask": "scan/field/data/observed.npy",
  "surface": {
    "levels": [2.15, 3.15],
    "pitch_um": 1,
    "offsets_um": [-1.5, 0, 1.5]
  }
}
```

Save the recipe as `sheets.json`. Run
`sprezzatura sheets --config sheets.json --output scan-sheets`.
Repeat that command to continue interrupted work or verify completed outputs.

For a new reconstruction, replace the field and mask with the desired
native solver inputs or a tile-merge recipe. If the physical CT grid differs
from the field grid, use `ct_grid` for CT sampling. All sheets share the same
projection settings. [Cylindrical projection](native-spiral.md) accepts an
explicit axis and seam. The regular UV modes use each extracted mesh.

## Files and restart behavior

* `SHEETS.json` binds the exact configuration bytes, ordered levels,
  executable and input identities. A mismatch stops the batch.
* `source/` imports, assembles or solves one field. A supplied field
  receives input validation. Examine its earlier solver convergence and
  scientific calibration separately.
* `sheet-0000/`, `sheet-0001/` and subsequent directories follow the
  requested order. Each regular native workspace imports the same pinned
  field and support, then extracts, projects and renders one level.
  By default each retains its own field and mask copy.

    For a standalone field and optional mask, set [slab_cells](native-slabs.md) to read
    the original arrays directly. Keep those pinned sources available.
    [Scroll run](../../tutorials/native-volume.md) uses this mode for the solver output.
    The [TIFXYZ product](../../ref/native-render.md) lives in `render/data/tifxyz/`
    inside each workspace.
* After all renders and any requested stitching succeed, the batch
  publishes `complete/receipt.json` atomically. The receipt lists the
  source receipt and the ordered per-level receipts.
  Rerunning after publication verifies each chain and its TIFXYZ data.
  Missing or modified outputs fail verification. A completed batch
  carries no physical acceptance claim.

Create `scan-sheets/STOP` to pause at the next workflow checkpoint.
To resume, remove the file. Repeat the command. With a shared CPU
solver in session mode, `--iterations N` sets the absolute iteration
limit for that solve alone. Increase the limit on the next invocation
to continue a paused solve without changing the configuration.

If a selected level has no usable surface, earlier completed levels
remain available. For revised inputs or levels, use a new output directory.

For consecutive turns use the optional [continuous sheet](native-stitch.md)
mode. The `stitch` setting requests one additional mesh and TIFXYZ product
published with the terminal receipt. Both per-level outputs and `stitch` support
`slab_cells`, `jump_guard_turns`, `min_target_cosine` (with optional `surface.target`),
and `max_sheet_fraction`. When `max_sheet_fraction` is set, `stitch.json` adds
`cleared_pixels`. The original per-turn outputs remain available. Use
individual turn recovery or batch stitching separately.

[CLI tests](../../../tests/scripts/native-sheets.sh) exercise solver reuse, imported
support, ascending and descending levels, partial restarts, changed
inputs, swapped workspaces and damaged products.

## Parallel sheets

The default `SPREZZATURA_SHEET_WORKERS=auto` uses the available CPU threads,
level count and estimated host memory. It reserves half of available RAM
and estimates at least 256 MiB per level or 64 bytes per grid node, whichever
is larger. This estimate cannot bound mesh fill or factorization storage.

A positive integer caps the worker count. Use `1` for serial execution.
CUDA SLIM uses at most one worker per visible GPU. Limit visible ordinals
with `CUDA_VISIBLE_DEVICES`. Each worker takes another level when free.

Keep the same devices during recovery. The parent records results in level
order and stitches only after all levels pass. A single mesh stays on one device.
