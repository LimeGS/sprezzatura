# E16 through E20 on PHerc1447

## Question and decision

Can one continuous map keep the two principal stretches of **every**
triangle between 0.99 and 1.01 while preserving the CT observations?
Test the maximum absolute deviation from 1. Count every triangle once.
The metric includes oblique directions. Report p95 and mean separately.
Use [E12](material.md) as the uncut crop reference on branch revision
`9bacecf`. For the two existing complete meshes use the supplied OBJ UVs.
Do not compare the two starting points as equivalent baselines.

The 1% target failed. Keep native CT edge fitting optional. Keep the
offline map separate from the renderer. The following results refer to
the saved forward maps before any new rasterization.

| Input | Faces | Maximum % before / after | p95 % before / after | Mean % before / after | Above 1% after |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 grids | 480792 | 71.653 / 68.105 | 29.857 / 29.425 | 8.201 / 8.032 | 465731 |
| w058 | 3623502 | 66560.62 / 166.073 | 35.719 / 33.169 | 13.607 / 12.372 | 3595761 |
| w060 | 3761628 | 52032.33 / 574.498 | 34.114 / 27.977 | 13.468 / 10.873 | 3733504 |

## Experiments

- E16 samples 31 CT values along the oriented normal and identifies the
  opposed edges of one band. E17 adds perimeter pins, phase and motion
  guards and an H/V conflict test where traces exist. See the
  [native settings](../../docs/guides/surfaces/native-sheet-extract.md#experimental-opposed-ct-edges).
  This test does not solve for the two adjacent turns together.
- On 21850 measurable raw mesh vertices, native half-height MAE fell
  from 2.9633 to 1.7050 voxels for E16 and 1.7815 for E17. E17 moved
  18366 of 86169 vertices and kept all 3234 boundary vertices fixed.
  Relative to the old exported grid, the two new rasters lost 3654 and
  3690 previously unique rays. Both failed in all eight crops. A smaller
  error on retained rays can hide losses.
- E18 therefore also starts on the original support. The offline estimator
  finds the two threshold-80 edges on 8-bit CT. Strict mode requires four
  bright samples through the anchor and limits phase at sampled offsets.
  Unsupported positions stay fixed. The C++ solver jointly varies signed
  normal depth and UV. It penalizes principal stretch errors and deviation
  from the constrained depth target. A preliminary loose fit made 8557
  and 7636 half-height references worse. Reject that fit.
- E19 changes local cell diagonals around the largest angular obstruction
  on the eight grids. It refits on the original CT rays and frees the UV
  boundary. It checks the final embedding and the stretch bound. On the
  full turns retain the original topology. Test diagonal freedom separately
  in the local certificates below.
- E20 tests the same physical rays before and after each change, including
  rays through the original triangle centroids. A ray must keep its unique
  hit within ±12 voxels. The depth tolerance for merging coincident hits
  is 0.0001 voxel. Gains never cancel losses. Restore nearby shifts and
  repeat if a hit is lost. Require no individual half-height regression
  above 1e-9 voxel where the edge is measurable. Check orientation and
  UV overlap. Recompute all complete-turn singular values independently
  by SVD. The largest absolute difference from the optimizer was below
  3e-11. The final UV stages leave the signed depth column byte-identical.

| Input | Measurable vertices | MAE in voxels before / after | Improved | Worse |
| --- | ---: | ---: | ---: | ---: |
| w058 | 425960 | 3.39566 / 3.34531 | 210644 | 0 |
| w060 | 423213 | 3.36388 / 3.22172 | 202769 | 0 |

On the complete turns, 7 vertex and 18 centroid rays initially lost
uniqueness. Restoring 50 and 99 shifts respectively by turn preserved
all 11069260 previously unique probes. Of 11085658 probes, 16378 remain
ambiguous. The number of measurable vertices within one voxel stayed at
133838. The indicator uses the negative-W edge at local half-height. It
shares the CT with the estimator and favours separated bands. It measures
22.95% of all vertices. It cannot establish anatomical recto identity,
continuous coverage, subvoxel sheet changes, 3D collision freedom or ink
quality. Existing disagreements between face orientation and the sum of
original vertex normals remain. The fit adds none.

All eight grids passed the sampled guards. MAE over 81010 measurable
vertices fell from 3.4232 to 3.3556 voxels. On real4400 and real5550,
the maximum fell from 67.579% to 60.352% but p95 rose from 9.492% to
9.563%. These two crops had been used for evaluation. The study is
exploratory and has no independent blind anatomical test set.

## Geometric limits

For an interior vertex of a locally injective piecewise affine planar
map the incident angles sum to a full circle. For each allowed singular
value interval, bound the possible transformed angles. The fixed test
partitions edge stretches and keeps shared lengths consistent across
adjacent triangles. Each of four cells can use either diagonal. Take
the larger upper bound per cell and maximize over consistent intervals.
If the sum is below 2π even with outward rounding, no such map exists.
The motion test subdivides possible center positions and bounds the
directions to neighbours in independent balls. A failed exclusion would
be inconclusive. Each exclusion below succeeded.

| Original center, zero based | Fixed final XYZ lower bound | Isolated fixed patch feasible upper bound | Lower bound with 1.2 voxels of motion | Radius still excluding 1% |
| --- | ---: | ---: | ---: | ---: |
| w058, 1815621 | >74% | 75.031528% | >17% | 1.9 voxels |
| w060, 91413 | >91.3% | 91.838004% | >62% | 8.9 voxels |

The moving case permits each of the nine vertices to move in any direction
from its original position. This relaxes the normal and CT constraints.
Both tests retain all four complete cells, the nine vertices and local
continuity. They include all 16 diagonal patterns. The local upper bounds
do not apply to the complete surface. Cuts, new vertices or changes to
cell support require a new analysis. For the eight grids together, fixing
the nine points at p3ct row 220, column 21 gives a lower bound above 60.62%.
The saved maps attain at most 68.105094% by integer Gram tests.

As a diagnostic, a global UV scale of 2 divided by the sum of the smallest
and largest singular values balances peak compression and expansion.
The resulting maxima were 99.9194% and 99.9703%. Every face missed 1%.
The p95 errors reached 42.380% and 76.312%. Do not use these shrunken
maps for rendering. The reported full-turn outputs retain the unscaled
fit. No claim of global optimality follows from these bounds.

## Reproduce

Use Python 3.12, NumPy, SciPy, C++20 with 128-bit integers and Blosc 1.
Use empty output directories. Build the CPU CLI with the native changes.
For the eight grids set BASE to the E12 reference extraction parent and
CERT to its certified UV parent. Keep the sibling recipes and the original
CT and field arrays. See [the input procedure](material.md#run).

```sh
set -eu
b=benchmarks/turn_slim
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$OUT"
for s in atlas recto_joint recto_rays
do
  g++ -O3 -std=c++20 -ffp-contract=off -shared -fPIC "$b/$s.cpp" -o "$OUT/$s.so"
done
g++ -O3 -std=c++20 -ffp-contract=off "$b/recto_scan.cpp" -l:libblosc.so.1 -o "$OUT/scan"
python "$b/recto_native.py" "$BASE" "$OUT/native" --cli "$CLI"
for n in p0ct p1ct p2ct p3ct real4400 real4750 real5100 real5550
do
  python "$b/recto_joint.py" "$BASE/$n" "$OUT/grids/$n" "$OUT/recto_joint.so" \
    "$OUT/atlas.so" --rays "$OUT/recto_rays.so" --strict --mode fan \
    --steps 48 --weight .012 --cap 1.25 --iterations 70
done
python "$b/recto_study.py" "$BASE" "$CERT" "$OUT/grids" "$OUT/recto_rays.so" "$OUT/study.json"
d="$OUT/grids/p3ct"
python "$b/recto_bound.py" "$d" 220 21 --mobile "$d/target.npy" \
  --bins 300 --error .6062 --radius-um 3.9744 > "$d/proof.json"
```

For the complete turns use the original OBJ files in OBJ. Check their
SHA-256 digests in w058, w060 order.

```text
0a6b0bf5838ad6a697834ad62dc28012f201b78616030ba96dd4896c67cfe232
892c30daf6936d2c17a068a3b7874b80ffed189783a38e7b7b8016353e43fdb7
```

Use the level-zero CT array from
`20250521151220-8.640um-1.2m-116keV-masked.zarr` as CT and the staged
[WSM-only field](https://huggingface.co/datasets/LimeGS/PHerc.1447-winding-field/tree/c58fda022e2522da49bc8affa3eebdbbef437ad5)
as W. The snapshot tool accepts the specific local Zarr v2 fixtures
and shared OBJ indices only. Coordinates and UV lengths use CT voxels.
The experiment reused cached OBJ positions, triangles and normals and
resampled the real CT and field. All 3700528 original reference checks
matched. The standalone snapshot builder was cross-checked byte for byte
on 9894 complete vertex neighbourhoods from the two OBJ prefixes.

```sh
for n in w058 w060
do
  d="$OUT/$n"
  mkdir "$d"
  p="$d/input"
  "$OUT/scan" "$OBJ/$n.obj" "$CT" "$W" "$p"
  python "$b/recto_turn.py" "$p" "$p" "$OUT/recto_joint.so" "$d/fit" \
    --steps 18 --weight .05 --strict --cap 1.2
  python "$b/recto_rollback.py" "$p" "$d/fit/shift.npy" "$d/safe" --library "$OUT/recto_rays.so"
  cp "$d/fit/fan.json" "$d/safe/fan.json"
  python "$b/recto_peak.py" "$p" "$p" "$d/safe" "$d/p1" --free --levels 16 6 3 2 --iterations 130
  python "$b/recto_peak.py" "$p" "$p" "$d/p1" "$d/p2" --free --levels 2.6 2 1.7 1.55 1.4 --iterations 100
  python "$b/recto_peak.py" "$p" "$p" "$d/p2" "$d/p3" --free --levels 3 2.35 1.9 1.6 --iterations 160 --rings 3
  if [ "$n" = w058 ]
  then
    set -- 1.5 .74 .17 1.9 170
  else
    set -- 4 .913 .62 8.9 260
  fi
  python "$b/recto_local.py" "$p" "$p.uv" "$d/safe" "$d/p3" "$d/map" --level "$1" --sweeps 32 --seed 3
  python "$b/recto_whole_bound.py" "$p" "$p" "$d/safe" --fixed-error "$2" \
    --motion-error "$3" --radius "$4" --bins "$5" --local-witness > "$d/strong.json"
  python "$b/recto_scale.py" "$p" "$p.uv" "$d/map" > "$d/scale.json"
done
```

The whole-turn proof checks that the witness still agrees with the saved
XYZ after rollback. For a different input, locate a new witness if the
old one changed. A successful physical audit does not imply the 1% target.
Check both fields in the final recheck receipt.
