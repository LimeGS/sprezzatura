# Unified flag-driven reconstruction

Use `sprezzatura reconstruct` to control the stages with command-line flags.
These stages include fibre tracing, WSM inference, the field solve and spiral calibration.
The command also supports surface extraction, flattening, rendering and the audit. Supply the CT volume, isotropic voxel spacing and output path. Model checkpoints and fibre archives are optional.

The command writes immutable files under `<output>/configs/`. Each stage has a separate directory.
After a complete run, read `<output>/RECONSTRUCT.json`. Examine the last stage and the status.

Repeat the command to continue a resumable stage. Completed stages can reuse saved results.
Increase the absolute `--sweeps` target after budget exhaustion.
A partial fibre directory without a completed receipt needs a new output path.
When you change inputs or stage flags, use a new output directory.

## Examples

### Classical CT smoke run

```sh
sprezzatura reconstruct --ct ct.npy --voxel-um 1.0 --level 2.15 --audit --output run
```

### Optimized GPU thin Z-slice reconstruction (`turn-slim` + CUDA solve)

Use this configuration for the fastest single-command GPU workflow with
S-fold unfolding, CT/fibre sheet locking, and fast TIFXYZ export.
For a full 21 cm scroll, use [`scroll whole-solve` and `scroll whole-extract`](native-whole-scroll-cuda.md) instead.

```sh
sprezzatura reconstruct \
  --ct scan.zarr/2 --voxel-um 9.6 --z-range 11392:11456 \
  --wsm winding_surface_model_v3.pt \
  --fibres-model checkpoint_final.pth \
  --device auto --solver-device cuda:0 --wsm-batch 4 \
  --spiral --flatten turn-slim --sheet-lock --pixel-lock \
  --surface-cuda /path/to/libwf_surface_cuda.so --surface-precision mixed \
  --tiff-compression-level 1 --no-write-npy \
  --guards safe --audit --output slice_run
```

If you omit `--levels` and `--level-range`, Stage 5 extracts the default rounded
median turn to `products/tifxyz` and `--audit` runs `spiral-quality` on that
turn. Pass `--levels` or `--level-range` to extract multiple turns into
`products/sheet-XXXX/tifxyz` and audit every extracted turn.

If you need stitched multi-turn cylindrical projection (`--stitch`), omit
`--flatten turn-slim`, `--no-write-npy`, and `--pixel-lock` (use
`--spiral --turns 5 --stitch` — note `--stitch` runs the legacy cylindrical
`spiral` route and cannot be combined with `extract-sheet`).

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
  --guards safe --until field --output crop_run
```

Run again without `--until field` (and optionally add `--level`, `--flatten`,
or `--audit`) to continue from the verified field solve in `crop_run/solve/`.

## Guard preset (`--guards safe`)

The default is `--guards off`. The winding and field preparation rows apply only to the WSM route. On the WSM route, `winding_cuts` is always enabled (`true`) for fibre pairs and AFV fibres regardless of `--guards`. Setting `--guards safe` applies these defaults
unless you override them with explicit flags:

| Stage | Setting | Value under `--guards safe` |
| --- | --- | --- |
| Winding inference | `robust_sync` | `true` |
| Field preparation | `winding_confidence_weights` | `true` |
| Field preparation | `winding_robust_sync` | `true` |
| Field preparation | `unobserved_weight` | `1e-4` |
| Fibre pairs (with WSM) | `path_cuts` (`winding_cuts` is always `true` with WSM) | `true` |
| Global sweeps | `solver.robust_delta` | `0.25` |
| Global sweeps | `solver.min_normal_rate` | `0.1` |
| Surface extraction | `jump_guard_turns` (`surface.jump_guard_turns` on legacy route) | `0.5` |
| Surface extraction (legacy non-`extract-sheet` route only) | `surface.min_target_cosine` | `0.5` |
| Render clearance (legacy non-`extract-sheet` route only) | `surface.max_sheet_fraction` | `0.45` |

With `--sheet-lock`, the guide can retain nodes that fail the jump or orientation test.
This applies even with `--guards safe`. Examine the [mask and the surface](../../pipeline/extraction.md#procedure) together.

## Coordinate conventions and limits

- **`--device` vs `--solver-device`:** `--device auto` controls *inference* (`WSM v3` and `Qual V2` fibres) only. **`--solver-device` defaults to `cpu`.** Pass `--solver-device cuda:0` to run the 3D field solve on GPU.
- **Inference & export performance flags:**
  - `--wsm-batch` defaults to `1` (increase when VRAM allows).
  - `--fibres-batch` defaults to `4` and `--fibres-precision` defaults to `bf16` on non-CPU devices (`1` and `fp32` on CPU).
  - `--tracer` defaults to `ridge` (accepts `ridge` or `qual`).
  - `--tiff-compression-level` defaults to `6` (pass `1` for faster batch exports).
  - `--no-write-npy` skips bulk FP64 `xyz`/`normals`/`mask` NPY writes on the `extract-sheet` route.
  - `--pixel-lock`, `--surface-side` (`mid`, `recto`, `verso`), `--level-range`, and `--batch-size` control `extract-sheet` locking and waved multi-level batches.
- **Full scrolls:** For whole 21 cm scrolls, prefer [`sprezzatura scroll whole-solve` and `scroll whole-extract`](native-whole-scroll-cuda.md) (`SPZOBS1` compact packing, multi-GPU 2-level Schwarz, and `--delete-raw-npz`).
- `--z-range` uses half-open `Z0:Z1` voxel indices. `--crop` uses half-open
  `Z0:Z1,Y0:Y1,X0:X1` voxel indices. You cannot pass both.
- `--origin` sets the XYZ origin of the full CT volume in micrometres.
- Fibre pairs from `sprezzatura fibres` use full-CT voxel indices, so
  `configs/source.json` binds the full-CT origin.
- For `--field-spacing-um`, use an integer multiple (1 to 64) of `--voxel-um`.
  This value overrides `--wsm-ratio`. The classical route validates it but keeps the voxel spacing.
- `--wsm-air-max` defaults to `0`. Windows whose uint8 CT samples do not exceed
  the threshold are skipped as air during WSM inference. Pass a negative value
  (for example `--wsm-air-max -1`) to disable air skipping.
- `--spiral` invokes `calibrate-spiral` automatically when `--umbilicus` or
  `--handedness` is omitted. On the legacy cylindrical spiral route (when
  `--flatten` and `extract-sheet` flags are omitted), it uses `sheets` with
  optional `--stitch` for consecutive integer turns (setting
  `flattening: "spiral"` and omitting `pitch_um`).
- For `--stitch`, use `--spiral` and at least two consecutive integer turns.
  The parser accepts `--stitch` with two ordinary levels. The sheet reader rejects that combination.
- For legacy cylindrical spiral runs, omit `--flatten` (spiral projection replaces
  `lscm` or `slim`). For `extract-sheet` spiral modes, pass `--flatten turn-slim`
  or `--flatten isospiral`; both require `--spiral` or `--umbilicus` with
  `--handedness`. On any `--spiral` route, the command rejects `cuda-slim`,
  `fibre-slim`, `--pitch-um`, and `--level`.
- `--sheet-lock` enables opt-in Surface Nets extraction (`unmasked_guide: true`)
  and bounded CT sheet locking. Combine with `--flatten fibre-slim` for
  right-handed fibre-aligned flattening on non-spiral runs. See
  [Sheet-locked, fibre-aligned extraction](../surfaces/native-sheet-extract.md).
- For a spiral run, `--audit` selects `spiral-quality`.
- For a non-spiral run, `--level` or the implicit median selects `audit-surface` with `--audit`.
  With `--levels`, the batch reports `verify-tifxyz` only, even for one entry.
  Run a separate [surface audit](../surfaces/native-surface-audit.md) for field and CT agreement.
- A rerun can reuse `AUDIT.json` or `SPIRAL-QUALITY.json` after checking `config_sha256`.
  This reuse does not repeat the numerical check.
  For a new check, run `audit-surface` with `configs/audit.json` or `spiral-quality` with `configs/spiral_quality.json`.
  Select a new output directory. Review the physical sheet separately.
- `RECONSTRUCT.json` reports `physical_review: "unassessed"`.

## Python SDK

Use `sprezzatura.commands.reconstruct` for the example below:

```python
from sprezzatura import commands

commands.reconstruct(
    ct="scan.zarr/2",
    voxel_um=9.6,
    z_range="11392:11456",
    wsm="winding_surface_model_v3.pt",
    fibres_model="checkpoint_final.pth",
    device="auto",
    solver_device="cuda:0",
    wsm_batch=4,
    spiral=True,
    flatten="turn-slim",
    sheet_lock=True,
    pixel_lock=True,
    surface_cuda="/path/to/libwf_surface_cuda.so",
    surface_precision="mixed",
    tiff_compression_level=1,
    no_write_npy=True,
    guards="safe",
    audit=True,
    output="slice_run",
)
```

As with the CLI example, `audit=True` audits the default single rounded median turn
in `products/tifxyz`, or every turn in `products/sheet-XXXX/tifxyz` when `levels`
or `level_range` is provided.
