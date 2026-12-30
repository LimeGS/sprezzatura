# Multi-window model inference

The C++ coordinator reads local NPY or Zarr v2 CT, computes the sampling
windows, owns borders and validates products. A trusted external provider
loads a checkpoint once per invocation. The model environment is optional.

For a single aligned model window see [infer](native-infer.md).
Use the native executable and a trusted provider. Start with a new
private output directory. The following example uses a resident grid.
Run reconstruction after inference returns `PREDICTED` and lists `recipe`.

```sh
sprezzatura infer-tiles --config model.json --model winding-surface --device cpu \
    --provider /absolute/path/to/batch-provider --checkpoint /absolute/path/to/weights.pt \
    --output frozen
sprezzatura run --config frozen/complete/recipe.json --output scan
sprezzatura verify --output scan --chunk 16
```

## Configure the batch

Start with a [native CT recipe](../../tutorials/native-workflow.md). Supply explicit
`grid.shape_zyx`, `grid.origin_xyz`, `grid.spacing_xyz`, calibration and
frame. Add a required top-level `inference_tiles` object. Set it to `{}`
to use the defaults. The CT and inference grid share one sampling pitch.

Optional `ct.lo` and `ct.hi` select half-open ZYX bounds. Set the grid
origin to the first retained sample and its shape to the selected size.

The coordinator reads through a single crop reader. It can hash an entire
large input several times for integrity.

## Winding Surface

```json
{
  "schema": "sprezzatura-native-v1", "frame": "synthetic/planar",
  "calibration": "four voxels per period", "sheet_step": 1,
  "ct": "ct.npy",
  "grid": {"shape_zyx": [6, 8, 24], "origin_xyz": [10, 20, 30], "spacing_xyz": [2, 3, 4]},
  "inference_tiles": {"shape_zyx": [6, 8, 16], "overlap_zyx": [0, 0, 8]},
  "surface": {"level": 2.125, "offsets_um": [-1, 0, 1]}
}
```

Window widths range from 2 to 192 nodes along each axis and default to
192. Overlap defaults to one third of the width, rounded down. Supply at
least one overlapping sample along each divided axis. The last full window
is aligned with the end of the CT selection. A short axis uses all its
samples. This reproduces the historical winding tile plan for matching
width and stride. The optional numeric `invalid_value` masks CT samples
by setting the predicted probability to zero.

The C++ writer packages `surface_prob`, `phase`, `normal_xyz` and
`embedding` as uncompressed NPZ members. It checks their contents and keeps the FP16 embeddings supplied by the external batch provider. The
[historical manifest](../field/native-winding-import.md) is
`complete/winding_tiles.json`. The consumer computes feather weights
and aligns normal and phase signs across overlapping windows. Inference
completion records the raw maps. The subsequent solve checks support and
performs numerical reconstruction.

## SD2

Use `--model sd2` with uint8 CT and `inference_tiles`
set to `{}` or an object containing only `invalid_value`. Canonical
cores use 32 voxels per axis and a 40-node halo on
both sides. They are anchored at index zero of the underlying CT, including
for a subregion. Sampling outside the CT replicates its edge. Only the
owned interior portion of each window is assembled into the final map.
The optional invalid sample value zeroes probability channels and
produces a boolean validity map.

`complete/presence.npy` holds ZYX probabilities.

### Fibre maps

Use `--model fibre-maps` with a trusted batch provider that implements
the Qual map protocol. This option applies to `infer-tiles` only. It uses
128-sample windows with 48-sample cores. Only `invalid_value` is optional
in `inference_tiles` for this model and `sd2`.

The coordinator checks the
checkpoint identity before reuse. Qual additionally writes
`complete/qual.npy` with two trailing fibre channels in vertical and
horizontal order. Native reconstruction uses the assembled presence map
for surface observations and the Qual maps for fibre constraints. The
provider protocol does not export the separate tangent prediction.

For Qual V2, `complete/prepare.json` and the resident
`complete/recipe.json` (when available) pin `fibres.qual` with layout
`ZYX2`. With their default settings
the native [Qual tracer](../field/native-qual-workflow.md) downsamples by two.
The observation mask supplies support for both channels. An invalid CT
sample excludes a 40-node neighbourhood along each axis, and any
interpolation row touching an unsupported corner with nonzero weight is
discarded. A valid prediction can yield zero accepted fibres.

Qual inference reports `qual_fibres` in its result and receipt.

* `INCLUDED` means each selected axis has at least four samples and the
  map fits the resident limit of 16,777,216 nodes.
* `DISK_ONLY` means the map exceeds the resident limit but fits the
  [disk tracer](../field/native-sweeps.md). Use `complete/prepare.json` with
  `scroll prepare`. The coordinator omits the resident recipe.
* `AXIS_OUT_OF_RANGE` indicates a short axis. `VOLUME_OUT_OF_RANGE`
  indicates too many nodes for native fibre tracing.
  Inference still exports the probabilities and retains the fibre descriptor
  in the primary configs. Reconstructing with those configs fails explicitly.

    Select a CT region in the permitted range.
    Alternatively, you can request only surface observations.
    To do this, give `scroll prepare` the separate `prepare_presence_only` path (`complete/prepare-presence-only.json`).
    Tracing a crop changes the origin of the pooling grid and local coverage.

For a cropped prediction, the result and receipt also include `ct_grid`
for the source CT. If you use that CT for projection, copy this geometry to
the [volume](../../tutorials/native-volume.md). The prediction grid origin is the
physical position of the first selected voxel.

## Publication and recovery

Each committed tile pins its input crop, model and output digests. The
coordinator publishes `complete/` only after successful provider shutdown
and model, input and metadata checks.

| State | Action | Coordinator behavior |
| --- | --- | --- |
| Running | Create `frozen/STOP`. | The coordinator checks for the stop request during processing. |
| `PAUSED` | Remove the marker. Repeat the original command. | The coordinator rechecks committed tiles and sampled CT digests. |
| Interrupted window or final assembly | Keep the tile workspace. Retry with the initial inputs. | The coordinator recomputes missing windows and can rebuild final maps from retained tiles. |
| `PREDICTED` | Repeat with the original executable, provider, recipe, CT and checkpoint available. | The coordinator verifies the completed batch. It does not start the model. |

Reconstruction of frozen maps requires neither checkpoint nor provider.
Keep the CT in place for surface sampling.

Every completed batch produces `complete/prepare.json` with the grid and frozen
prediction descriptors, including any Qual fibre channels.
The additional `complete/recipe.json` can keep CPU solver and surface
settings. It requires at most 22,369,621 nodes. For `fibre-maps`, the
limit is 16,777,216 nodes with at least four samples on each axis.
Outside the applicable range, omit `solver` and `surface` in this command.
Pass `complete/prepare.json` to `scroll prepare` for bounded preparation.

Select a solver within its documented grid and memory limits. Prediction batches
are limited to 16,384 windows. The host retains one model window at a
time plus validation buffers, per-window metadata and one decoded CT
chunk. Allocate disk space for all uncompressed tiles, staging and any
assembled maps. The host does not guarantee a device memory budget.

## Provider contract

Use a trusted executable and model environment. The provider inherits
the caller's permissions. Arguments are the model name, device, absolute
checkpoint, private staging directory, and `--tiles`. The coordinator sends one ASCII `P` per staged crop over a private
duplex socket on file descriptor zero. The provider reads `ct.npy`.

After the provider closes each NPY output, it replies with one ASCII `Y`
over the same socket. It exits successfully when the host
closes the socket. Winding adds `embedding.npy` with ZYX and trailing
feature channels to the [single-window outputs](native-infer.md).
Other model contracts are unchanged. A one-shot provider cannot be used
as a tiled worker. Unexpected files or malformed replies stop inference.

The [native fixture](../../../engine/tests/infer_tiles.cpp) accepts
`--fixture NEW_DIR` to create two opposing synthetic windows, their
historical manifest, inferred field and TIFXYZ product. The generated
test checkpoint is valid only for the fixture's own provider.
