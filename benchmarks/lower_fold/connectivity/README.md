# E23 · Lower-fold contacts in PHerc1447

This CPU benchmark compares local geometry with the E22 result at
`2b0f7ce30a2b397c4a04df5b686ef82b8b59e23a`. It does not change the field,
production defaults or archived grids. It uses the two archived TIFXYZ
surfaces and samples the real masked 116 keV CT at 8.64 µm per voxel.
The field has a two-voxel pitch. See [protocol](PROTOCOL.md).

## Decision

The geometric contact test passes in A, B and C. The protocol for physical
layer identity remains open. All outputs are experiment candidates. The
word accepted in a file name indicates the E22 patch format and geometry
checks only. Keep the original geometry for production.

| Zone | Strict triangle pairs before | After | Action |
| --- | ---: | ---: | --- |
| A | 136 | 0 | Fit -90 to its phase and a nearby CT ridge |
| B | 704 | 0 | Extend the CT window and refit -90 |
| C | 336 | 0 | Separate both surfaces with a smooth bounded displacement |
| D | 868 | 868 | Reject three solutions that create self-intersections |
| E | 212 | 212 | Leave the low-support extension unchanged |

In the original crop all 1,743 intersecting triangle pairs and their
coordinates match the unmodified archive after sorting. The extension
adds 513 unique pairs after excluding 403 duplicates. A union mesh check
confirms 2,256 to 1,080 pairs. Count each pair once. A pair is a geometric
event, not an independent fibre or tear. Strict interior tests omit tangency,
coplanar and edge-only contact. The union includes 3,129,250 anchors.
No new proper crossings between turns or self-crossings of changed faces
were found. No previously clear anchor newly crossed the seven-voxel
nearest-anchor threshold. Existing close contacts remain.

## Evidence

- In A all 136 witnesses on -90 originally round to phase -91. They move
  to phase -90 by a median 7.57 voxels. Both endpoints have CT at least 80.
  None of the triplets of held-out sections has bright endpoints and a
  gap below 80 in all three sections. These checks share anatomy and are
  not independent layer labels.
- Track the least-varying direction of a 3D structure tensor in the CT.
  Require material intensity at least 80 at each sample, eigenvalue
  separation and at most 25 degrees of direction change per step. Follow
  both directions up to 12 voxels each. The field does not steer the
  paths. The crossing seeds depend on the original meshes.
- A, B, C, D and E yield 0, 52, 0, 29 and 0 full-length paths at step 2.
  Compare the same endpoints to the continuous triangles of both meshes.
  Count a switch if opposite ends favor different turns by more than two
  voxels each. In B, 6/52 switch at step 2 and 9/48 at step 1 before
  correction. Five seeds among 41 common complete tracks give the same
  switch at both pitches. They form one neighborhood near XYZ
  (3445,4915,21457). The results after correction are 0/52 and 2/48,
  with zero shared events. In D, 5/29 switch at step 2 and 0/46 at step 1.
  This is unstable. The two path studies are sensitivity checks. A ridge
  can be a composite feature. The nearest surface can change without
  an anatomical layer exchange.
- D has 868 crossings of which 862 have CT at least 80. All are near
  phase -91. Fits with padding 4, 12 and 24 clear those pairs but introduce
  2,497, 3,525 and 3,154 new self-intersection pairs on -90. Keep all
  three rejected trials out of the patch. In E only 12/212 witnesses
  have CT at least 80.
- At 13,896 common persistent centres on the original six-pixel sampling
  grid, dual-scale tangent disagreements of at least 30 degrees change
  from 1,131 to 1,133. At 1,051 common short paths on changed anchors
  the corresponding counts are 136 to 145. In B alone they go from 35
  to 73. There is no overall continuity improvement.
- The four local views contain 10,614 moved anchors. CT support at 80
  changes from 8,429 to 9,181 with 1,032 gains and 280 losses. All source
  indices and faces remain. The 22,033 incident triangles lose 13.0%
  of their summed 3D area. 378 normals rotate by more than 90 degrees.
  Coverage of physical material and recto accuracy are unverified.
- The distortion statistic is the larger absolute deviation from unity
  of the two 3D-to-UV singular values, times 100, per incident triangle.
  P50, P95 and maximum change from 34.77, 87.93 and 105.87 percent to
  33.21, 82.13 and 99.52 percent. Using the old UVs on the new geometry
  instead gives a maximum of 249.01 percent. Use the adjusted map.
  The UV solver fixes the mask boundary. A separating-axis test checks
  positive-area overlap on every complete triangle in the four windows.

## Run

Use the [E22 replay](../README.md) first. Use its environment plus
Matplotlib for the CT plots. The extension fetches CT and field chunks
and checks their hashes and overlap. Its half-open ZYX bounds are
[21248,21632), [4736,5120), [3328,3712). Use a new destination.
Run in this directory with the WORK and BACKUP variables from E22.

```sh
for suite in . trace extra ..; do
  (cd "$suite" && python -m unittest discover -s . -p 'test*.py') || exit 1
done
bash replay.sh "$WORK/replay" "$WORK/inputs" "$WORK/base" \
  "$BACKUP/metadata/pherc1447_umbilicus_smooth.json" "$WORK/e23"
python verify_artifact.py "$WORK/e23"
```

The replay scripts use fixed locations for these archived turns. They
are not a general extractor. Diagnostics in paths.json and witness.json
use distances to anchors. Use surface.json and stability.json for the
continuous triangle and matched step-size comparison. The order of
each margin entry in surface.json is both ends favor -91, both favor
-90, opposite preferences. The remaining tracks have ambiguous ends.
Use uv.json for the adjusted UV. results.json reports the fixed-UV
intermediate. The compact NPZ files contain raw CT samples at the sparse
delta and display values in the local windows. Map the latter from
20 through 175 to 0 through 255. Preserve the E22 gauge. The display
uses one chart per window with no extra rotation.

For a delta against E22, check old_xyz at every (row,col) before replacing
it by new_xyz. The cumulative accepted files target the original archive.
Never apply both. For the four windows, origin_rc is the first row and
column of the original grid. Subtract 21120 from the row when indexing
the E22 native UV map. Write adjusted_uv only where changed is true.
