# E15 adaptive charts

This offline benchmark keeps the same complete cells, NE–SW diagonals and
source coordinates as the native turn metric. It replaces one continuous UV
domain with multiple edge-connected charts. It measures the price of cuts.
It does not change extraction, produce a continuous image or test ink.

## Run and recheck

Use Python 3.12, NumPy and a C++20 compiler supporting 128-bit integers.
The example uses paired grids in micrometres and one common binary mask.
Use only grids with known pointwise correspondence. Different extractions
can have equal shapes and different physical positions.

```sh
tools=benchmarks/turn_slim
out=$(mktemp -d)
lib=$out/libatlas.so
g++ -std=c++20 -O3 -ffp-contract=off -Wall -Wextra -Wpedantic -fPIC -shared "$tools/atlas.cpp" -o "$lib"
python "$tools/test_atlas.py"
mkdir "$out/branch" "$out/fit"
for name in p0ct p1ct p2ct p3ct real4400 real4750 real5100 real5550
do
    src=/data/paired/$name
    for mode in branch fit
    do
        material=$src/xyz.npy
        if [ "$mode" = fit ]; then material=$src/material_xyz.npy; fi
        path=$out/$mode/$name
        python "$tools/atlas.py" "$lib" "$material" "$src/mask.npy" "$src/xyz.npy" "$path.npz" \
            --exact --normals "$src/normals.npy" >"$path.json"
        python "$tools/atlas.py" "$lib" "$material" "$src/mask.npy" "$src/xyz.npy" "$path.npz" \
            --verify --exact --normals "$src/normals.npy" >"$path.audit.json"
        cmp "$path.json" "$path.audit.json"
    done
done
python "$tools/atlas_compare.py" --pitch-um 8.64 --normal-root /data/paired "$lib" \
    "$out/branch" "$out/fit" p0ct p1ct p2ct p3ct real4400 real4750 real5100 real5550 >"$out/paired.json"
```

The `branch` run uses sampling XYZ directly as its reference metric. The
`fit` run uses E10 material XYZ for lengths and retains the same sampling
XYZ. The comparison independently checks both archives, including source
identity, and scores each UV map against both metrics. Use the actual
common raster pitch for the native baseline. Omit `--normal-root` to recheck
using only the two sets of archives. Hashes in each receipt tie it to its
inputs. External hashes are still needed to establish provenance.

## Read an archive

* `material`, `recto` and `mask` contain the input grids. Masked vertices
  with no complete cell are counted separately from chart coverage.
* `ids[c]` gives C-order vertex indices in NW, NE, SW, SE order. Faces are
  (0,1,2) and (3,2,1). Use the same barycentric weights and indices to
  interpolate the material surface and the paired CT sampling surface.
* `uv_um[c]` gives four 2D coordinates in micrometres in domain `chart[c]`.
  Domains are separate. Across a cut the same 3D vertex can have multiple UV
  addresses. Within one chart all occurrences of each vertex agree exactly.
  Boundary contact is allowed. No raster resampling is included.

## Algorithm and evidence

Start with two triangles unfolded along their common diagonal in each cell.
Favor merges with more shared edges and lower squared perimeter per cell.
Register common vertices by rigid least squares. Screen complete vertex fans
by angle closure. Sweep in alternating directions, projecting the signed
principal stretches of each triangle toward the requested interval. Accept
a merge only if every face meets the bound with positive orientation and
no triangles have overlapping interiors. Stop when a full round succeeds on
no pair. This greedy result gives a feasible cut set. It cannot certify the
minimum number or length of cuts.

Error is max |σᵢ−1| over both singular values of the map XYZ to UV on each
face, with no fitted global scale. Percentiles pool faces without area
weighting. The output counts interior grid edges once and measures physical
length in the optimized metric. Compactness is 4π times material area divided
by squared perimeter. Chart size counts cells. The solver never cuts the
diagonal of a cell.

Numerical optimization proposes coordinates. The verifier checks the saved
coordinates. They are multiples of 2⁻³⁴ µm up to magnitude 2¹⁸ µm.
Integer determinants test orientation and separating axes exactly in that
domain. With `--exact`, let M be the Gram matrix of the two 3D edges and U
that of the two corresponding UV edges. On each face the verifier uses
integer arithmetic on the binary coordinates to check both semidefinite
inequalities (1−e)²M ≤ U ≤ (1+e)²M. The decimal limit defaults to e = 0.01.
Normal disagreements on the source grid are a separate diagnostic. They
are preserved when only UV changes. No claim of physical recto identity
follows from a chart passing the UV checks.

## Can one UV map preserve both metrics?

For a fixed correspondence let R be the Gram matrix on the sampling surface.
A common U must satisfy the same inequalities for M and R. This requires both
(1−e)²R ≤ (1+e)²M and (1−e)²M ≤ (1+e)²R. For one isolated face these
conditions also suffice. In coordinates that make M the identity and R
diagonal, each pair of allowed diagonal intervals intersects. Choose an
entry in each intersection.

For relative length scales sᵢ this gives the single-face minimum
max |sᵢ−1|/(sᵢ+1). A numerical screen selects a witness. The integer verifier
then finds a strict lower bound on that face by rational bisection with
denominator 10¹⁰. A zero bound gives no strict obstruction. A positive
`joint.floor` applies even after cuts along edges, as long as each face keeps
the same two metrics and correspondence. The `--exact` check counts all
incompatible faces at the requested limit. These bounds do not apply after
changing the surfaces, their correspondence or the objective to only one
metric.

With normals available, the comparison also reports an interior sensitivity
check. It retains cells inside the central 80% of each grid's valid Z span
with all angles above 20° and all face orientations agreeing with the
sampling normals, on both surfaces. The filter is numerical. The witness
inequality remains exact. This subset never changes the main audit.
