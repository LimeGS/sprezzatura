# Native whole-scroll winding-surface inference

`sprezzatura winding` infers the winding-surface model once for the whole scroll on the
window grid that `winding-field scroll plan --winding-inference scroll` writes to
`<plan>/winding-surface/PLAN.json`. It replaces the per-tile inference, where every field
tile inferred its own overlapping CT-resolution windows and stored about 550 MB per window.

```
sprezzatura winding --config WINDING.json --provider /abs/providers/pytorch/sprezzatura-ai \
    --checkpoint atlas_joint_192_v4_step9000.pt --device cuda:0,cuda:1 --output PLAN_DIR
```

Without `--provider` the command starts the
[native model worker](native-networks.md), which needs no Python.

`WINDING.json`:

| Key | Default | Meaning |
| --- | --- | --- |
| `schema` | required | `sprezzatura-winding-v1` |
| `ct` | required | uint8 NPY or local Zarr v2 of the plan's CT level, same voxel indices |
| `batch` | plan `batch` | windows per worker request (1 to 64) |
| `readers` | 4 | CT read threads |
| `writers` | 2 | archive write threads |
| `engine` | plan `compile` | `eager` or `compile` (`torch.compile`) |

## Flow

1. The host keeps every window whose record (`tiles/<id>.json`) matches its archive.
2. Read threads decode the remaining windows, sorted by shape and grouped in batches. A
   window whose samples all equal the plan's `invalid_value`, or none exceeds `air_max`,
   is marked as air.
3. One PyTorch worker per device (`sprezzatura-ai winding-surface DEVICE CHECKPOINT STAGE
   --stream RATIO SPACING INVALID BATCH ENGINE`) runs the model in bf16 with channels-last
   layout and reduces each window on the device with
   `winding_surface_scroll.reduce_window`: oriented normals, phase, unsmoothed phase
   gradient, feather and embedding at every field node. Air windows get empty arrays
   without the model. The reply is one uncompressed NPZ per window, the same archive the
   Python scroll path writes. The [native model worker](native-networks.md) also serves
   this protocol. With a winding-surface v2 checkpoint its archives have no embedding.
4. Write threads publish each archive and its record atomically.
5. Synchronisation loads two grid layers at a time, computes the signed agreement of every
   pair of neighbouring windows (the core's `compute_overlap_coupling`), solves the Z2
   signs with the native spanning forest, spectral rounding and local flips, and turns the
   whole grid so that the phase gradient points away from the scroll centre in XY (the
   merge's `radial_xy` anchor). With that gauge a scroll merge flips no tile.
6. `winding_tiles.json` (`winding-tiles-v1`) lists the tiles, `tile_signs` and the audit.
   Field tiles of the Python scroll plan and native resident grids import it with a box
   filter.

## Wire protocol

Request: `B`, a little-endian uint32 count, then per window four uint32 (Z, Y, X, flags;
flag 1 = air) and the uint8 CT. Reply: `Y`, then per window a uint64 length and the NPZ.
The worker sends `R` once after loading the weights. `stream_worker.hpp` holds the socket
transport and the bounded channel shared with `sprezzatura fibres`.

## Limits

- Native resident field grids import the global manifest: tiles outside the grid are
  skipped, the rest are cropped to it, and the stored gradients, feathers and signs are
  used without another synchronisation. The disk (`scroll prepare`) workflow refuses
  reduced tiles for now. AFV winding cuts read the cropped probability, phase,
  embedding and feather but not the signs.
- Several disconnected components are turned outward together, not one by one.
- The CT must be a local uint8 copy; remote Zarr is not read.
- No GPU run and no real scan back these statements yet.
