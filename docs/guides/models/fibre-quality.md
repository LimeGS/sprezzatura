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

## Limits

- Only Paris 4 has public human fibres. The sheet and geometry measurements run on any scroll.
- A field labelling inherits the field's own errors. Read the labelling floor before you compare tracers.
- A tracer and the field it is scored against can share an error. Prefer a labelling made without that tracer.
- Consensus loses recall where many neighbours jump at the same place.
- The readers load whole files into memory. Crop large archives to a region first.
