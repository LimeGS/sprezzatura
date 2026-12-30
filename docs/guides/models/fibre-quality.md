# Measure fibre tracer quality

Use the native `fibre-quality` command to compare the outputs of several fibre tracers on one region.
The benchmark ranks the tracers by sheet jumps first. It reports each measurement next to the rank.
Status: PROPOSED. No acceptance threshold is approved.

## Run it

Build the C++20 benchmark from the repository root. The example uses an existing
CPU workflow build in `build/release` with `WF_WORKFLOW=ON`. Set `WF_BUILD_DIR`
to your build directory. The benchmark also needs LP64 LAPACK, SQLite, libtiff and classic MiniZip.

```bash
cmake -S benchmarks/fibre_quality -B build/quality \
  -DWF_BUILD_DIR="$PWD/build/release" -DCMAKE_BUILD_TYPE=Release
cmake --build build/quality -j1
ctest --test-dir build/quality --output-on-failure
```

Score the synthetic tracers first. The JSON report gives the planted counts for
sheet jumps and lane switches. The seed is a nonnegative 64-bit integer.

```bash
OPENBLAS_NUM_THREADS=1 build/quality/fibre-quality demo --seed 0 --out build/quality/demo
```

Score real outputs in one voxel frame. Repeat `--trace` for each tracer.

```bash
build/quality/fibre-quality score \
  --trace qual-v2=qual.afv --trace ridge=ridge.afv \
  --reference eval_fibers/ --voxel-um 9.6 \
  --crop 1000 1000 8400 1512 1512 8912 \
  --field winding.npy --sheet-step 1.0 --field-scale 0.5 \
  --sheet-spacing 11 --out results/fibre-quality
```

The command writes `fibre_quality.json` and `fibre_quality.md` to `--out`.
`--workers N` distributes consensus scoring across up to N CPU threads.
The jump counts and ordered curve identifiers stay the same. Length sums can differ in the last digits.
Use `build/quality/fibre-quality score --help` to list the options.

| Input | Format |
| --- | --- |
| `--trace` | AFV v1 archive, `sprezzatura fibres` output `fibres.bin`, trace JSON (`curves` with `points_xyz`) or NPZ (`points_xyz`, `offsets`) |
| `--reference` | Organisers' `eval_fibers/` folder, fiber-continuity reference JSON or trace JSON |
| `--field` | Winding field `W` as a local [NPY or Zarr array](../../ref/native-arrays.md), ZYX order |
| `--spiral-fit` | Root directory of TIFXYZ winding meshes or an NPZ archive of XYZ grids |

Trace and reference positions map to the common frame as `xyz * scale + offset`.
The field transform maps common XYZ positions to field XYZ indices.
The crop includes its lower bounds and excludes its upper bounds.
For `eval_fibers/`, the reader first converts the organisers' L0 points to level-2
voxel centers using the `spiralfiteval` rule. It then applies the scale and XYZ
offset before cropping. Use `--voxel-um 9.6` for the 2.4 µm Paris 4 scan at level 2.

### Optional spiral fit

Use a fit in the same XYZ voxel frame as the transformed curves. For example,
with a level-0 mesh and traces already in level-0 voxels:

```bash
build/quality/fibre-quality score --trace ridge=ridge.afv \
  --spiral-fit meshes/mesh --voxel-um 2.4 --out results/fibre-fit
```

Pass the parent of `w000/`, `w001/`, …, each containing `x.tif`, `y.tif` and
`z.tif`. If `meta.json` contains a non-null `grid_orientation`, the reader
reverses columns. It also reverses rows when `z_direction_is_top_to_bottom`
is false. For NPZ, use `--spiral-fit grids.npz` with `w000`, `w001`, … arrays
of shape `(3, height, width)` in XYZ order.

The reader skips `_spliced` grids.
`--field` takes precedence over `--spiral-fit`. Field transforms apply only to fields.

The [projection](../../../benchmarks/fibre_quality/README.md#spiral-fit-reference)
uses the nearest 16 vertices within the search radius. It selects the smallest
absolute normal distance among candidates within one median grid step sideways
and at most 10 voxels along the normal. A sample without a candidate has no label.
Only intervals with labels at both ends contribute to labelled length.

## Measurements

| Family | Measurement | Needs | Source of the method |
| --- | --- | --- | --- |
| Sheet | Sheet jumps per metre, drift in wraps per cm | Field, synthetic truth or spiral fit | spiralfiteval H2, windbench `switch_rate` |
| Sheet | Consensus jumps per metre | `--sheet-spacing` only | Qual: the other fibres' consensus finds a divergent fibre |
| Sheet | Labelling floor on the reference fibres | Reference and a labelling | spiralfiteval floors |
| Reference | Coverage, switches between reference fibres, same-chain continuity | Reference fibres | fiber-continuity evaluator contract v1 |
| Reference | Same measurements after matching coverage between tracers | Reference, two or more tracers | fiber-continuity matched-coverage comparison |
| Reference | Re-seeds per mm of reference | Reference fibres | Hendrik Schilling's trace-to-annotation check |
| Sheet | Consensus floor on the reference fibres | Reference and `--sheet-spacing` | Same consensus measure run on reference paths |
| Geometry | Length, N50, curves of 1 mm or more, turns over 60° per metre | Nothing | hyper-fibre suspect-turn audit |

Compare the median winding over the 30 voxels before a point with the median over the 30 voxels after it.
A difference greater than half a wrap indicates a sheet jump.
An excursion shorter than 15 voxels moves neither median. Slow change along a jump-free piece counts as drift, with transition half-windows around jump events excluded from the linear fit.

Consensus works without a field. A neighbouring trace that crosses the scored trace gives the sheet direction.
The algorithm smooths this direction along the curve with parallel transport and a 5-tap Gaussian kernel.
It measures neighbour offsets inside the cross-sectional slab around the normal plane.
It checks the offsets symmetrically in backward and forward windows.

When the scored trace jumps one sheet, its neighbours move by one sheet spacing along the normal.
In the size-120 test scene with seed 3, consensus reports 18 jumps for 20 planted jumps.
In the default demo with seed 0, it reports 44 for 43 planted jumps.
These aggregate counts do not establish recall. The demo reports no consensus jumps for lane switches or slow drift.

The reference measurements use radius 2 voxels, ambiguity margin 1 voxel and sustained support 8 voxels.
The re-seed check follows one chain along each reference fibre. It re-seeds when the chain is more than 10 voxels away.
Distances use points at intervals of 0.5 voxel after resampling. A distance can be up to 0.25 voxel too large.

## Ranking

The benchmark sorts the tracers by these keys, in this order (unscored, empty or zero-coverage tracers rank last):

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
Run each tracer on that scan. Qual's published AFV of Paris 4 is on the DLS scan `20230205180739`.
The registration between the two scans has residuals up to 51 µm, so do not score that AFV against these fibres.

1. Download each `*.json` in `https://dl.ash2txt.org/datasets/spiral_datasets/PHercParis4/eval_fibers/` to `eval_fibers/`.
2. Copy a crop of level 2 (9.6 µm) of `PHercParis4/volumes/20260411134726-2.400um*.zarr` to a uint8 ZYX NPY file.
   Select the crop where the evaluation fibres are densest.
3. Run [`sprezzatura fibres`](../field/native-fibres.md) once per tracer on the crop. Use `spacing_xyz` 9.6.
   Set `tracer` and `sheet_lock` per tracer, for example `qual` without the lock, `qual` with the lock and `ridge`.
4. Score the runs. `fibres.bin` holds indices of the cropped array, so offset them by the crop origin in XYZ.

```bash
build/quality/fibre-quality score \
  --trace qual-v2=runs/A/fibres.bin --trace qual-lock=runs/B/fibres.bin --trace ridge=runs/C/fibres.bin \
  --trace-offset 4096 2432 11392 --crop 4096 2432 11392 4608 2944 11904 \
  --reference eval_fibers/ --voxel-um 9.6 --sheet-spacing 11 --out score
```

Make sure that the coverage of at least one tracer is well above zero before you read the rank.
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
These numbers predate the fixes below. Read the second result instead.

### Fixes after the first result

Three faults changed the counts. Each fix has a check in `tests/integration/fibre_quality.cpp`.

- A crop split a human fibre that leaves and re-enters the box into two references.
  A tracer that followed it scored a switch. Every piece now keeps the identity of its fibre.
- Paris 4 holds duplicate annotations of one fibre. Two references count as one when at least half
  of either lies within the match radius of the other. The second crop holds two such pairs.
- The consensus normal depended on the order of the curves, and the count on the direction of each curve.
  The same ridge fibres scored 7.6 to 24.7 jumps per metre by order alone.
  The normal now uses the main axis of the crossing directions, and each curve runs from its
  lexicographically smaller end.

### Consensus on the human fibres

Score the human fibres for consensus jumps, with the fibres of one tracer as their neighbours.
On the first crop, the human fibres gave 135 jumps per metre with `qual` traces as neighbours.
Before the order fix, the count ranged from 145 to 168 per metre across the four tracers.

On the second crop the human fibres gave 206 jumps per metre.
Of 37 jumps of one long ridge trace on human fibres, 28 had both window ends on the same human fibre.
The consensus count therefore grows with the trace length that it can score.
A tracer that cuts at each flagged jump scores few jumps and loses continuity and re-seeds.
Use a winding field or a spiral fit for sheet jumps where one exists.

### Second result

OBSERVED on 2026-12-16 with the ridge changes of the [ridge guide](../field/native-ridge.md),
two GTX 1660 GPUs, FP32 and batch 1. Crop 1 is the first crop and served to tune the ridge tracer.
Crop 2 was held out: level-2 XYZ (2560, 3456, 12416) to (3072, 3968, 12928), 53 evaluation fibres, 219 mm.
`ridge` runs with and without the sheet lock. Switches and turns are per metre.

Crop 1:

| Rank | Tracer | Jumps/m | Coverage | Continuity | Matched | Re-seeds/mm | Length mm | N50 mm | Switches | Turns |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `ridge`, sheet lock | 6.3 | 0.810 | 0.403 | 0.096 | 0.308 | 5709 | 2.11 | 0 | 0 |
| 2 | `ridge` before the changes | 9.8 | 0.202 | 0.069 | 0.069 | 0.834 | 1535 | 0.231 | 0 | 0 |
| 3 | `qual`, sheet lock | 12.7 | 0.272 | 0.111 | 0.105 | 0.838 | 1593 | 0.333 | 0 | 0 |
| 4 | `ridge`, no lock | 126 | 0.813 | 0.457 | 0.127 | 0.129 | 5768 | 2.79 | 0 | 0 |
| 5 | `qual`, no lock | 130 | 0.791 | 0.470 | 0.125 | 0.178 | 5244 | 3.22 | 0 | 0 |

Crop 2:

| Rank | Tracer | Jumps/m | Coverage | Continuity | Matched | Re-seeds/mm | Length mm | N50 mm | Switches | Turns |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `ridge`, sheet lock | 4.6 | 0.745 | 0.307 | 0.099 | 0.597 | 4732 | 1.43 | 0 | 0.3 |
| 2 | `qual`, sheet lock | 14.7 | 0.244 | 0.092 | 0.091 | 0.848 | 1336 | 0.317 | 0 | 0 |
| 3 | `ridge` before the changes | 17.9 | 0.191 | 0.062 | 0.062 | 0.889 | 1035 | 0.223 | 0 | 0 |
| 4 | `ridge`, no lock | 176 | 0.751 | 0.337 | 0.095 | 0.351 | 4806 | 1.93 | 0 | 0.2 |
| 5 | `qual`, no lock | 180 | 0.720 | 0.362 | 0.106 | 0.201 | 4310 | 2.48 | 6.8 | 0 |

The ridge consensus cut uses the benchmark's consensus measure, so the jumps of `ridge` with the lock
are not an independent check. Against `qual` without the lock, `ridge` with the lock still loses
continuity, matched continuity, re-seeds and N50 on both crops. `ridge` without the lock wins
coverage, length and, on crop 1, re-seeds and matched continuity.
Wall time per `ridge` run was 78 to 121 s.

## Limits

- Only Paris 4 has public human fibres. The sheet and geometry measurements run on any scroll.
- A field labelling inherits the field's own errors. Read the labelling floor before you compare tracers.
- A tracer and the field it is scored against can share an error. Prefer a labelling made without that tracer.
- Consensus loses recall where many neighbours jump at the same place.
- Consensus flags human fibres at 135 to 206 jumps per metre on Paris 4. Treat it as a relative count only.
- The trace readers load the curves before they apply `--crop`. Restrict large archives to a region first.
- The native JSON reader accepts up to 16 MiB and 500,000 values per file.
  NPZ `chain_ids` and `family` accept numeric arrays or fixed-width NumPy Unicode.
