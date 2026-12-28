# E21. Cut selection and local charts for a frozen CT surface

## Scope and decision

This offline CPU experiment follows [E20](recto_reconstruction.md).
The inputs are two full PHerc1447 turn lattices, w058 and w060.
It changes UV only. The production extractor, winding field and recto fit
keep their current defaults. This adapter expects a four-voxel extraction
grid with two ordered triangles per occupied cell. It rejects an arbitrary
OBJ or a remeshed surface. The unit of length is one 8.64 µm CT voxel.

1. Keep the E20 surface and sampler. The new vertex map MUST recover each
   original corner in order. All triangles MUST retain positive orientation.
   No two triangles in the same domain may overlap in positive area.
2. The reading map MUST retain all source faces. Measure the forward 3D to UV
   differential in an orthonormal physical frame. Take the largest absolute
   deviation of its singular values from one. Test median, p95 and p99 against
   3%, 10% and 20% by both face count and 3D area. These are distribution
   targets. They permit severe local compression.
3. The separate strict test MUST have at most 1% error on every face, in
   every direction. A distance across different charts has no such bound.
   Do not assess a cut by concatenating independent UV systems.
4. Evaluate new pieces, split source edges, length and trails separately.
   Existing boundaries have zero cost. The four original connected
   components of each turn count as zero additional pieces.

## Method

The native fit starts with a free boundary and a multilevel preconditioner.
It aligns local triangle frames to rotations. Two subsequent stages optimize
smooth penalties around the three limits. The signed area projections and
boundary check repair inversions. The tail pass projects excessive stretches
in four rings around offending faces. It can still leave compressed faces.
The two tested tail schedules were tuned on these turns. They have no
held-out validation. An independent SVD check decides acceptance.

The split mode tests a faster fit on each box of a binary partition.
Each split bisects the longer occupied dimension. The selector can keep a
parent intact or choose both subtrees. It constrains all six global budgets,
minimizes connected charts, then minimizes broken edges. The final audit
uses the measured mesh. A second dynamic program excludes cheaper candidates
using only area above 20%, with exact arithmetic on binary64 catalog totals.
The certificate covers only that catalog, solver and depth. If the full
uncut fit passes, zero is the exact minimum of additional cuts for this test.

Strict mode assigns every cell to one horizontal or vertical strip.
A unit-capacity minimum cut counts strip starts. It gives a lower bound for
straight strips one cell wide before testing collisions. The solver unfolds
triangles across their shared edges, preserving edge lengths. It opens a new
strip at a collision. Independent sweeps check every chart after assembly.
For Q cells, B exterior edges and S strips, the broken edge count is
Q − B/2 + S. This follows by subtracting the Q − S shared cell boundaries
inside strips from the (4Q − B)/2 internal cell boundaries. Other cuts,
wider patches and charts with internal slits require other bounds.

## Reproduce

Use the frozen snapshots and receipts in the E20 procedure. Set TURN to
the directory containing w058.pos, w058.rays, w058.tri and the w060 files.
Set FULL to the directory with the raw extraction .uv and 31-layer .ct
files. SAFE and MAP contain per-turn E20 inputs and recheck outputs.
CT points to the staged level-zero array. Use a fresh OUT for each run.
The experiment uses the existing NumPy, SciPy, numcodecs and C++20 tools.
The compiler options below match the tested CPU.

```sh
b=benchmarks/turn_slim
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$OUT"
g++ -std=c++20 -O3 -march=native -ffp-contract=off -fno-math-errno \
    -shared -fPIC "$b/patch_fit.cpp" "$b/patch_strips.cpp" -o "$OUT/e21.so"
for n in w058 w060
do
    tail=conservative
    if [ "$n" = w060 ]; then tail=direct; fi
    for mode in uncut split strict
    do
        python "$b/patch_turn.py" "$TURN/$n" "$SAFE/$n" "$MAP/$n" \
            "$FULL/$n.uv" "$FULL/$n.ct" "$OUT/e21.so" "$OUT/$n/$mode" \
            --mode "$mode" --tail "$tail" --depth 6 --workers 2 --ct-zarr "$CT"
    done
    python "$b/patch_audit.py" "$TURN/$n" "$SAFE/$n" "$MAP/$n" \
        "$OUT/$n/strict" "$OUT/$n/check.json" --require-one-percent
done
python -m unittest discover -s "$b" -p 'test*.py'
```

Default auto tries uncut and then split if the first fit fails. Strict is
a separate experiment. A missing CT array skips the sparse raw-volume
cross-check. Run with the array to reproduce that evidence.

## Observations

All numbers below are percentages by triangle count. The maximum column
includes the worst face. The split ablation alone is unsafe for local scale.

| Turn | Method | New pieces | Median | p95 | p99 | Maximum |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| w058 | E20 | 0 | 8.736 | 33.169 | 71.266 | 166.073 |
| w058 | Continuous | 0 | 2.237 | 9.223 | 11.272 | 99.9986 |
| w058 | Fast split | 4 | 2.261 | 7.714 | 12.555 | 27832.24 |
| w058 | Strict | 1663 | <1e-8 | <1e-8 | <1e-8 | <1e-8 |
| w060 | E20 | 0 | 7.883 | 27.977 | 57.044 | 574.498 |
| w060 | Continuous | 0 | 2.238 | 9.204 | 11.312 | 99.9990 |
| w060 | Fast split | 2 | 2.678 | 8.322 | 13.841 | 63726.35 |
| w060 | Strict | 1659 | <1e-8 | <1e-8 | <1e-8 | <1e-8 |

The continuous area percentiles are 2.243%, 9.270%, 19.070% on w058
and 2.245%, 9.251%, 13.043% on w060. The area margins are small.
The split catalogs each tested 127 boxes. The optimal covers within those
catalogs split 2,832 and 1,944 edges, or 100.65 and 68.62 mm.

| Strict experiment | w058 | w060 |
| --- | ---: | ---: |
| Source faces | 3,623,502 | 3,761,628 |
| Lower bound on strips in this family | 1,664 | 1,655 |
| Strips after collision splits | 1,667 | 1,663 |
| Broken edges | 1,809,491 | 1,878,445 |
| Extra edges above family lower bound | 3 | 8 |
| Minimum trails on those edges | 1,662 | 1,658 |
| Maximum error as a fraction | 7.89e-12 or less | 2.17e-12 or less |

The strict output is useful for local metric checks. Each strip is about
four voxels wide on the extraction grid. A detached strip provides very
little context for reading. Overlay it on the continuous surface through
source face IDs and barycentric weights. No global minimum for unrestricted
chart shapes is claimed.

## Output and validation

Use chart.npy to select a domain and tri.npy to index uv.npy. For face f,
index[tri[f]] recovers the source triangle. Use the same barycentric weights
on that triangle to recover its CT location or coordinates in another chart.
Each row of seams.npy links two opposite directed corners. Corner k starts
at face k // 3, slot k % 3. The next slot is (k + 1) % 3.

Read audit.json for orientation, boundary sweeps, area and signed depths.
The pass field tests quantiles. The within_one_percent field tests the maximum.
The strict and continuous outputs keep all E20 faces and identical signed
depths. The E20 half-height proxy stays at 3.34531 and 3.22172 voxels on
425,960 and 423,213 measurable vertices. The test reuses the verified E20
ray receipts. It establishes preservation relative to E20. It cannot
identify the anatomical recto at an ambiguous contact.

The CT audit checks 27 interpolated layers and samples the actual Zarr array
at selected points. All 3,968 sampled source values per turn matched.
The unit-pitch raster misses a strict interior center on some triangles.
The continuous maps require 2,160 and 1,900 centroid anchors. The strict maps
require 309 and 645. The anchors.npz sidecar provides their face, chart, UV,
physical position and interpolated CT stack. All faces have a sample after
this supplement. A sample per face does not imply lossless rasterization.
Ink accuracy and readability remain unmeasured.
