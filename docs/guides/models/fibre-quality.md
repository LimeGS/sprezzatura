# Measure fibre tracer quality

Use `benchmarks/fibre_quality` to compare the outputs of several fibre tracers on one region.
The benchmark ranks the tracers by sheet jumps first. It reports every measurement next to the rank.
Status: PROPOSED. No acceptance threshold is approved.

## Run it

Score the planted synthetic tracers first. Each planted error has a known count.

```bash
python -m benchmarks.fibre_quality demo --out /tmp/fibre-quality-demo
```

Score real outputs in one voxel frame. Repeat `--trace` for each tracer.

```bash
python -m benchmarks.fibre_quality score \
  --trace qual-v2=qual.afv --trace ridge=ridge.afv \
  --reference eval_fibers/ --voxel-um 9.6 \
  --crop 1000 1000 8400 1512 1512 8912 \
  --field winding.npy --sheet-step 1.0 --field-scale 0.5 \
  --sheet-spacing 11 --out results/fibre-quality
```

The command writes `fibre_quality.json` and `fibre_quality.md` to `--out`.

| Input | Format |
| --- | --- |
| `--trace` | AFV v1 archive, `sprezzatura fibres` output `fibres.bin`, trace JSON (`curves` with `points_xyz`) or NPZ (`points_xyz`, `offsets`) |
| `--reference` | Organisers' `eval_fibers/` folder, fiber-continuity reference JSON or trace JSON |
| `--field` | Winding field `W` as NPY or Zarr, ZYX order |
| `--spiral-fit` | Spiral fit that `spiralfiteval` reads (optional package) |

Each input maps to the common frame as `xyz * scale + offset`.
The `eval_fibers/` reader converts the organisers' L0 points to level-2 voxel centres.
This rule comes from `spiralfiteval`. Use `--voxel-um 9.6` for the 2.4 µm Paris 4 scan.

## Measurements

| Family | Measurement | Needs | Source of the method |
| --- | --- | --- | --- |
| Sheet | Sheet jumps per metre, drift in wraps per cm | Field, spiral fit or synthetic truth | spiralfiteval H2, windbench `switch_rate` |
| Sheet | Consensus jumps per metre | `--sheet-spacing` only | Qual: the other fibres' consensus finds a divergent fibre |
| Sheet | Labelling floor on the reference fibres | Reference and a labelling | spiralfiteval floors |
| Reference | Coverage, switches between reference fibres, same-chain continuity | Reference fibres | fiber-continuity evaluator contract v1 |
| Reference | Same measurements after matching coverage between tracers | Reference, two or more tracers | fiber-continuity matched-coverage comparison |
| Reference | Re-seeds per mm of reference | Reference fibres | Hendrik Schilling's trace-to-annotation check |
| Geometry | Length, N50, curves of 1 mm or more, turns over 60° per metre | Nothing | hyper-fibre suspect-turn audit |

A sheet jump is a change of more than half a wrap between the median winding over 30 voxels before a point and over 30 voxels after it.
An excursion shorter than 15 voxels moves neither median. Slow change along a jump-free piece counts as drift.

Consensus works without a field. A neighbour trace that crosses the scored trace gives the sheet direction.
When the scored trace jumps one sheet, its neighbours move by one sheet spacing along the normal.
On the synthetic scene, consensus finds 90 to 100 % of the planted jumps when one trace in four jumps.
It reports no jump for lane switches or slow drift.

The reference measurements use radius 2 voxels, ambiguity margin 1 voxel and sustained support 8 voxels.
The re-seed check follows one chain along each reference fibre. It re-seeds when the chain is more than 10 voxels away.
Distances use points resampled every 0.5 voxel. A distance can be up to 0.25 voxel too large.

## Ranking

The benchmark sorts the tracers by these keys, in this order:

1. Sheet jumps per metre. The benchmark uses the labelling when one is given, else consensus.
2. Drift, in steps of 0.25 wraps per cm. This key needs a labelling.
3. Switches between reference fibres per metre.
4. Re-seeds per mm of reference.
5. Same-chain continuity at matched coverage.
6. Reference coverage.
7. Total length.

Values are rounded to two significant figures before sorting.

## Compare tracers on Paris 4

The organisers' evaluation fibres are traced on the ESRF scan `20260411134726`.
Run every tracer on that scan. Qual's published AFV of Paris 4 is on the DLS scan `20230205180739`.
The registration between the two scans has residuals up to 51 µm, so do not score that AFV against these fibres.

1. Download every `*.json` in `https://dl.ash2txt.org/datasets/spiral_datasets/PHercParis4/eval_fibers/` to `eval_fibers/`.
2. Copy a crop of level 2 (9.6 µm) of `PHercParis4/volumes/20260411134726-2.400um*.zarr` to a uint8 ZYX NPY file.
   Choose the crop where the evaluation fibres are densest.
3. Run [`sprezzatura fibres`](../field/native-fibres.md) once per tracer on the crop. Use `spacing_xyz` 9.6.
   Set `tracer` and `sheet_lock` per tracer, for example `qual` without the lock, `qual` with the lock and `ridge`.
4. Score the runs. `fibres.bin` holds indices of the cropped array, so offset them by the crop origin in XYZ.

```bash
python -m benchmarks.fibre_quality score \
  --trace qual-v2=runs/A/fibres.bin --trace qual-lock=runs/B/fibres.bin --trace ridge=runs/C/fibres.bin \
  --trace-offset 4096 2432 11392 --crop 4096 2432 11392 4608 2944 11904 \
  --reference eval_fibers/ --voxel-um 9.6 --sheet-spacing 11 --out score
```

Check that the coverage of at least one tracer is well above zero before you read the rank.
A coverage near zero means a wrong frame, offset or axis order.

### First result

OBSERVED on 2026-12-16 with commit `e021666`, two GTX 1660 GPUs, FP32 and batch 1.
The crop is level-2 XYZ (4096, 2432, 11392) to (4608, 2944, 11904). It holds 57 evaluation fibres and 224 mm of reference.
No winding field at 9.6 µm exists for this scan, so the sheet jumps come from consensus only.

| Rank | Tracer | Consensus jumps/m | Coverage | Continuity | Matched continuity | Re-seeds/mm | Length mm | N50 mm |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `qual`, sheet lock | 10.9 | 0.272 | 0.111 | 0.105 | 0.838 | 1590 | 0.333 |
| 2 | `ridge` | 13.2 | 0.202 | 0.069 | 0.069 | 0.834 | 1530 | 0.231 |
| 3 | `qual`, no lock | 131 | 0.791 | 0.470 | 0.125 | 0.178 | 5240 | 3.22 |

Switches between reference fibres and turns over 60 degrees were zero for all three tracers in this crop.
The sheet lock removed 70 % of the unlocked length. Most cuts came from points without a sheet normal.
Wall time per run was 77 s (`ridge`), 174 s (`qual`) and 234 s (`qual` with the lock).

## Limits

- Only Paris 4 has public human fibres. The sheet and geometry measurements run on any scroll.
- A field labelling inherits the field's own errors. Read the labelling floor before you compare tracers.
- A tracer and the field it is scored against can share an error. Prefer a labelling made without that tracer.
- Consensus loses recall where many neighbours jump at the same place.
- The readers load whole files into memory. Crop large archives to a region first.
