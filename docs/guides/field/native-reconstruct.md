# Unified flag-driven reconstruction

Use `sprezzatura reconstruct` to run fibre tracing, WSM inference, field
solving, spiral calibration, surface extraction, flattening, rendering, and
audit from command-line flags. You supply only the CT volume and optional
model checkpoints or fibre archives. The command generates immutable per-stage
configuration files under `<output>/configs/`, stores each stage in its own
subdirectory, and writes `<output>/RECONSTRUCT.json`.

Re-run the same command to resume a paused run or verify completed stages.
Use a new output directory when you change inputs or stage flags.

## Examples

### Classical CT smoke run

```sh
sprezzatura reconstruct --ct ct.npy --voxel-um 1.0 --level 2.15 --audit --output run
```

### Thin Z-slice spiral reconstruction with Qual V2 and WSM v3

```sh
sprezzatura reconstruct \
  --ct scan.zarr/2 --voxel-um 9.6 --z-range 11392:11456 \
  --wsm winding_surface_model_v3.pt \
  --fibres-model checkpoint_final.pth \
  --device auto --spiral --turns 5 --stitch \
  --flatten slim --guards safe --audit --output slice_run
```

Without explicit `--wsm-sha256` or `--fibres-sha256`, the command defaults to
the published [WSM v3](native-networks.md#winding-surface-v3) (`wsm-v3`) and
[Qual V2](native-networks.md#qual-v2) (`fibre-v2`) digests. On single-model
runs, an already-set `SPREZZATURA_NN_CHECKPOINT_SHA256` overrides the default
when the corresponding flag is omitted. Each worker child process receives only
its own `SPREZZATURA_NN_CHECKPOINT_SHA256` value, so both models run in one
invocation without environment collisions.

### Local 3D crop stopped after the field solve

```sh
sprezzatura reconstruct \
  --ct scan.zarr/2 --voxel-um 9.6 --crop 11392:11520,2432:2560,4096:4224 \
  --flatten slim --guards safe --until field --output crop_run
```

Run again without `--until field` (and optionally add `--level`, `--flatten`,
or `--audit`) to continue from the verified field solve in `crop_run/solve/`.

## Guard preset (`--guards safe`)

The default is `--guards off`. Setting `--guards safe` applies these defaults
unless you override them with explicit flags:

| Stage | Setting | Value under `--guards safe` |
| --- | --- | --- |
| Winding inference | `robust_sync` | `true` |
| Field preparation | `winding_confidence_weights` | `true` |
| Field preparation | `winding_robust_sync` | `true` |
| Field preparation | `unobserved_weight` | `1e-4` |
| Fibre pairs (with WSM) | `winding_cuts`, `path_cuts` | `true` |
| Global sweeps | `solver.robust_delta` | `0.25` |
| Global sweeps | `solver.min_normal_rate` | `0.1` |
| Surface extraction | `surface.jump_guard_turns` | `0.5` |
| Surface extraction | `surface.min_target_cosine` | `0.5` |
| Render clearance | `surface.max_sheet_fraction` | `0.45` |

## Coordinate conventions and limits

- `--z-range` uses half-open `Z0:Z1` voxel indices. `--crop` uses half-open
  `Z0:Z1,Y0:Y1,X0:X1` voxel indices. You cannot pass both.
- `--origin` sets the XYZ origin of the full CT volume in micrometres.
- Fibre pairs from `sprezzatura fibres` use full-CT voxel indices, so
  `configs/source.json` binds the full-CT origin.
- `--field-spacing-um` must be an integer multiple (1 to 64) of `--voxel-um`.
- `--wsm-air-max` defaults to `0`. Windows whose uint8 CT samples do not exceed
  the threshold are skipped as air during WSM inference. Pass a negative value
  (for example `--wsm-air-max -1`) to disable air skipping.
- `--spiral` invokes `calibrate-spiral` automatically when `--umbilicus` or
  `--handedness` is omitted, and uses `sheets` with optional `--stitch` for
  consecutive integer turns (setting `flattening: "spiral"` and omitting
  `pitch_um`).
- `--sheet-lock` enables opt-in Surface Nets extraction (`unmasked_guide: true`)
  and bounded CT sheet locking. Combine with `--flatten fibre-slim` for
  right-handed fibre-aligned flattening on non-spiral runs; see
  [Sheet-locked, fibre-aligned extraction](../surfaces/native-sheet-extract.md).
- `--audit` runs `audit-surface` for single-level outputs and `spiral-quality`
  for spiral runs. Numerical checks do not constitute physical review.
- `RECONSTRUCT.json` reports `physical_review: "unassessed"`.

## Python SDK

The same command is exposed through `sprezzatura.commands.reconstruct`:

```python
from sprezzatura import commands

commands.reconstruct(
    ct="scan.zarr/2",
    voxel_um=9.6,
    z_range="11392:11456",
    wsm="winding_surface_model_v3.pt",
    fibres_model="checkpoint_final.pth",
    device="auto",
    spiral=True,
    turns=5,
    stitch=True,
    flatten="slim",
    guards="safe",
    audit=True,
    output="slice_run",
)
```
