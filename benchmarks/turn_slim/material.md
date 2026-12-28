# E9 through E15 on PHerc1447

## Scope

The reference is the turn metric branch at `fc5cb6c` with main `62838cf`
integrated. Use a CPU build, explicit recto, CT pixel lock and the default
turn metric. Use 8.64 micrometres per pixel and the WSM-only field at
[LimeGS revision c58fda0](https://huggingface.co/datasets/LimeGS/PHerc.1447-winding-field/tree/c58fda022e2522da49bc8affa3eebdbbef437ad5).
The eight small CT crops are p0ct through p3ct and real4400, real4750,
real5100 and real5550. Only the last four have traced fibres. The test
uses a straight approximate axis. It does not qualify a complete winding.

Each complete quad supplies two triangles. All 480,792 triangles count,
including 17 that disagree with the sample normals. The 92 valid points
outside complete cells stay in the arrays. The maximum error is the larger
absolute deviation of the two principal stretches from one. This tests all
tangent directions. A position or normal error is a different metric.

| Surface and map | Maximum % | p95 % | RMS % | Faces above 1% |
| --- | ---: | ---: | ---: | ---: |
| Reference sampler | 844.731 | 40.793 | 18.632 | 467036 |
| E9 paired material | 1316.704 | 46.363 | 20.652 | 460240 |
| E10 paired material | 186.409 | 19.551 | 9.481 | 408234 |
| E12 joint, weight 0.25, sampler | 844.731 | 40.208 | 18.766 | 467557 |
| E12 free UV, fixed sampler | 71.653 | 29.857 | 12.775 | 467037 |
| E14 Lasagna, 96 steps, fixed sampler | 581.223 | 38.863 | 16.315 | 466094 |
| E15 cut atlas, fixed sampler | 0.999996 | 0.848 | 0.553 | 0 |

E9 and E10 have exactly the same CT sampler and raster as the reference.
All 192 comparisons of XYZ, normals, mask and TIFFs passed. An orientable
negative-W half-height proxy assessed 81,010 of 243,633 samples with MAE
3.423 voxels. Selection favours separated bands. Five crops lack a paired
orientation assessment. There are no independent anatomical labels.
The free and cut UV maps preserve sample indices. Their measurements apply
to triangle maps before any further image resampling.

## Run

Keep extraction directories and data outside Git. Use the paired config in
the [native guide](../../docs/guides/surfaces/native-sheet-extract.md).
For each recipe, store the outputs as BASE/NAME, E9/NAME and E10/NAME.
Keep the matching recipe as NAME.json beside its output directory. The
paired fit uses zero and 32 iterations respectively. Use the same binary
and `turn_metric` options throughout. The next steps require Python 3.12,
NumPy, SciPy and a C++20 compiler with 128-bit integers. Only the joint
solver and the Lasagna comparison require PyTorch. Use empty output paths.

```sh
b=benchmarks/turn_slim
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
g++ -std=c++20 -O3 -ffp-contract=off -fPIC -shared "$b/atlas.cpp" -o "$OUT/libatlas.so"
python "$b/recto_preservation.py" "$BASE" "$E9" "$E10" "$OUT/recto.json"
python "$b/reextract.py" "$BASE" "$OUT/reextract" --cli "$CLI"
python "$b/material_ablation.py" "$E9/$NAME" "$E10/$NAME" "$OUT/joint/$NAME" --steps 48
python "$b/free_uv.py" "$BASE/$NAME" "$OUT/libatlas.so" "$OUT/map/$NAME" --iterations 90 --multiscale
python "$b/certify_continuous.py" "$BASE/$NAME" "$OUT/map/$NAME/uv.npy" "$OUT/libatlas.so" "$OUT/cert/$NAME"
```

- E10 also tested radii 0.25 and 1 at 32 iterations, radius 0.5 at 128
  iterations and a relaxed radius 2 with 64 iterations, tether 0.002 and
  normal weight 0.01. The last reduces peak material error to 89.852%.
  The geometry budget changes. No change in sampling accuracy follows.
- E11 fits a bilinear control lattice on each connected island, then
  evaluates all original faces after projection to the movement budget.
  A separate CLI experiment re-extracts all eight surfaces at 4, 8, 12,
  16 and 20 CT voxels. Every new fixed grid has a certified obstruction
  above 1%. Just 31.1 to 48.9% of reference samples have a neighbour
  within one CT voxel. Compare the CT proxy only on reciprocal pairs
  inside the radius and with two valid profiles.
- E12 jointly optimizes material XYZ and UV with projected Adam. It uses
  radii 0.5 and 0.24 pixels, a pinned boundary and weights 0.25 and 4 on
  the fixed sampler. Both variants introduce material normal disagreements.
  The separate fixed-XYZ solver frees the UV boundary, preconditions with
  the screened inverse square root of the grid Laplacian and minimizes
  progressively higher powers of principal error. It tests every face
  for orientation and positive-area overlap. The certificate converts
  pixel UV to dyadic micrometres and checks both Gram inequalities with
  integers. Use the certified UV in micrometres for the exact bound.
- [E13](fibre_uv.md) tests traced fibre alignment on four crops. Supply
  E10 material_xyz.npy under the name xyz.npy with its mask in a separate
  directory and use BASE/NAME as the sampler. Direct trace support is
  1,288 of 52,957 vertices. No crop improves maximum, p95 and RMS together
  against the same prior without H/V.
- E14 runs the pinned upstream forward optimizer using lasagna_compare.py.
  The 96-step comparison uses the same eight recto grids. Additional
  tests use E10 material and the previous pre-lock mid grids. The full
  6,500-step schedule covers only four pre-lock mid grids. These supports
  differ. Do not transfer their scores to recto.
- [E15](atlas.md) uses independent chart domains. Its 4,649 recto charts
  cut 20.42% of internal grid-edge length excluding diagonals. The E10
  material atlas uses 2,963 charts. One shared map fails the 1% test on
  412,258 faces even with arbitrary edge cuts for these two fixed metrics.

## Fixed-grid obstruction

On p3ct the six sectors at row 220, column 21 sum to about 87.06 degrees.
In a continuous locally injective planar map the sectors must sum to 360.
The [integer ring verifier](README.md) bounds the attainable angle sum
while coupling the stretches on shared edges. At 71.56% the upper angle
sum is 6.283119 radians, strictly below a full turn. The uncut constructive
upper bound across all eight crops is 71.652650%. The isolated fan upper
bound applies only to its six faces. Two of these disagree with sample
normals. Restricting the check to interior fans with consistent normals,
angles at least 20 degrees and the central 80% of Z still gives a strict
lower bound of 25.408229% on p1ct. All reported map scores use full support.
Neither bound applies to a changed 3D metric or a cut through its witness.
