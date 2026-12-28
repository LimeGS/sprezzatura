# E25 · Measurement protocol and CPU results

D uses native CT coordinates in ZYX order. Extract the half-open field
region from (21534,5020,2848) to (21746,5272,3064) with a CT margin of 16.
Keep faces in the core from (21570,5056,2884) to (21710,5236,3028).
The other region is field block ZYX (100,5,4), with a 12-node halo.
The historical bright anchors belong to the smaller E24 box inside D.

Use the raw field as control. The second arm filters one common scalar
with Gaussian sigma 1 in field nodes. The third arm adds the E24 update
from even X planes, limited to 0.14 turns. At the angular branch cut,
smooth the winding component separately, then restore the angle. Skip
the CT correction closest to the cut. Four extra slab planes support
the gradient and the local update. The CT crop starts on even X using
integer lattice arithmetic. All arms use the same CLI with a guide sigma
of 1, minimum component size 24, guarded recto edges, stride 1, zero CT
offset and E21. The CLI uses the full CT, so odd X planes are reserved
only for the comparison against the E24 update.

For each owned face, use the larger absolute departure of its two
3D-to-UV principal stretches from unity. Use the 3D triangle area to
weight the root mean square. RMS and peak below refer to the continuous
UV before E21. The column for retention gives the proportion of unique
vertices on control faces within two voxels of a same-level trial triangle.
This is a geometric proxy. Area and vertex counts may change with shape.

| Site | Turn | Raw RMS % | Smooth RMS % | E24 RMS % | Raw → E24 peak % | Retention % | E24 strips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D | −90 | 36.598 | 41.761 | 35.873 | 2070.69 → 170.68 | 99.282 | 534 |
| D | −91 | 12.352 | 12.040 | 12.054 | 70.40 → 69.47 | 99.944 | 440 |
| 100 | −90 | 4.068 | 4.046 | 4.294 | 23.06 → 26.28 | 99.480 | 360 |
| 100 | −91 | 3.890 | 3.771 | 4.061 | 31.67 → 28.00 | 98.383 | 376 |

The cuts preserve every owned face. The E24 outputs have 1,710 independent
E21 strips with maximum within-strip error below 1e-10 percent. A shared
image meeting the 1 percent maximum has not been demonstrated. All
12 renders passed 4,096 CT samples each with absolute error below 1e-5
on the 0–255 scale. This tests interpolation, not layer identity.

For the edge proxy take the positive raw field gradient from each control
face centroid. Keep a unique intersection in each mesh in a ±12 voxel
window with displacement at most two voxels. Use the frozen E22 rising
edge detector on odd X planes at fixed coordinates. Mean absolute error
is per valid edge. The CT threshold fractions use the matched control
areas. All four p95 edge errors increase.

| Site | Turn | Matched rays | CT ≥ 80 % | Edge MAE in voxels |
| --- | ---: | ---: | ---: | ---: |
| D | −90 | 130020 | 92.02 → 93.21 | 1.735 → 1.757 |
| D | −91 | 91117 | 90.13 → 92.14 | 1.749 → 1.768 |
| 100 | −90 | 211135 | 43.67 → 49.81 | 1.405 → 1.373 |
| 100 | −91 | 203465 | 57.83 → 65.50 | 1.528 → 1.396 |

Both control and E24 produce zero proper inter-turn and nonadjacent
self-intersection pairs in the two owned regions. Tangency and layer
identity remain open. Within two voxels of either trial mesh in D, 18,129
of the 20,612 archived bright anchors remain, versus 18,281 in the native
control. Of the 2,217 previously unresolved anchors, 76 match both arms,
89 only E24, 20 only the control and 2,032 neither. At three voxels the
count changes from 490 to 479. Do not infer anatomical recovery from a
single threshold. Archive-only full grid RMS values of 28.273 and 27.049
percent have different support and cannot be compared to these crops.
