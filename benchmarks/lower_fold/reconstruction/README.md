# E24 · Paired reconstruction at the lower fold of PHerc1447

## Decision

Keep the E23 whole-sheet views. E24 is a local experiment on D. It does
not replace either sheet, modify the source field or change the CLI.
There is no verified transition to the surrounding grid or new full-sheet
UV map. Anatomical recto assignment and physical coverage remain open.

## Replay

Use the pinned CT, axis and WSM fibre field of [E22](../README.md) and
the verified [E23 replay](../connectivity/README.md) at baseline
`e666468216ccdb87dbf5d047513c3e3125d21172`. See the [protocol](PROTOCOL.md).
In this directory use the E23 Python environment, NumPy, SciPy,
Matplotlib and a C++20 compiler named g++. Select an unused destination.

```sh
export PYTHONPATH="$PWD:$PWD/../connectivity:$PWD/.."
python -m unittest discover -s . -p 'test*.py'
bash replay.sh "$WORK/inputs" "$BACKUP/metadata/pherc1447_umbilicus_smooth.json" \
    "$WORK/e23" "$WORK/e24"
```

The inputs contain frame.json, ct.npy and field.npy. The E23 root
contains aligned/union/refs, aligned/union/accepted90.npz,
aligned/union/accepted91.npz and verify/core/after.npz. This is a fixed
case in native XYZ coordinates at 8.64 µm per voxel. Arrays use ZYX.

## Scope and results

Use strict coordinate bounds about (2955, 5146, 21639) with half-widths
(64, 40, 40). Extract with at least 16 extra CT voxels on each side. Keep
every component. Attribute faces to the box by centroid, crossings by
their strict interior witness, and reference points by position. The
PLY and NPZ meshes also contain margin faces outside these bounds.

| Stage | Between turns | Self pairs -90 / -91 | CT support -90 | CT support -91 | Covered positions |
| --- | ---: | ---: | ---: | ---: | ---: |
| E23 archived grids with cumulative patches | 868 | 1146 / 25 | 83.64% | 89.44% | 20612 |
| Common contour, original field | 0 | 0 / 0 | 89.68% | 92.69% | 18417 |
| Common contour, smoothed field | 0 | 0 / 0 | 90.78% | 93.26% | 18316 |
| Common contour, CT update | 0 | 0 / 0 | 92.21% | 94.39% | 18395 |

E23 uses one triangle pair per complete grid cell. Check all E23 core
crossing faces against their containing field cells. Of 619 distinct
-90 face vertices, zero cells bracket -90, and 487 bracket -91. The
phase at those vertices ranges from -91.374 to -90.839. This measures
a mismatch with the stored field. The field can itself be wrong.

E24 uses both levels of one piecewise linear scalar on the same
Freudenthal tetrahedra. Different levels cannot cross in this model.
The kernel confirms zero strict crossings. It excludes edge-only and
coplanar contacts. Self pairs exclude faces with a shared vertex.
The unsmoothed field already eliminates crossings, but the main -90
component has Euler characteristic -74. The first tested Gaussian
sigma that gives Euler characteristic one on all components is one
field cell (two CT voxels). The sweep is in audit.json. Both final
turns have two components including the margin. Check edge valence,
induced direction on shared edges and boundary degree in metrics.json.

The CT update uses only even X planes. Sample density along the gradient
within three voxels of the predicted level. Weight nearby bright samples
and smooth the inferred change. Limit the move to 0.14 turn and 80% of
the distance to the nearest level at each node. Preserve both signs.
The update targets dense material. It cannot identify the writing face.

The CT columns estimate the fraction above or equal to 80 using
seven quadrature points per triangle, weighted by 3D area and sampled
by trilinear interpolation on odd X planes. Use audit.json. The ordering
also holds for thresholds 70, 90 and 100. The incremental CT update
adds 1.43 and 1.13 percentage points over smoothing alone. These planes
are correlated with the training planes and previous experiments used
the scan. This control tests the local update only. The separate centroid
metric is in metrics.json. Total selected triangle area falls from
57090 to 34882 square voxels. Geometry and sampling change together.

## Coverage and trajectories

Keep one E23 CT-bright vertex per occupied voxel using floor XYZ,
with -90 first, then -91 in original row-major order. Measure distance
to the nearest triangle on either turn, including edges and interiors.
At two voxels (17.28 µm), 18395 of 20612 positions remain close.
Of the 2217 missing, 158 lie near a smoothed -89 or -92 contour.
The other 2059 have no such explanation. See neighbors.json and
unresolved.npz. The diagnostic neighbors do not enter either mesh.

A second test uses all bright vertices within a quarter turn of their
stored phase before deduplication. It requires proximity to the same
turn. It retains 15304 of 15547 and 7060 of 7257. Its selection favors
the field model. Neither count is an estimate of physical surface area.

In coverage.json, within gives counts at 1, 2, 3 and 4 voxels.
Percentiles are 50, 95, 99 and 100. The E23 CT ridge tracer keeps
46 complete tracks at stride one and 29 at stride two. At stride two,
five endpoint switches fall to zero. At stride one there are zero
switches in both runs. No switch is stable across both step sizes.
The tangent check uses one nearest face per point. Ties at edges or
vertices can affect the result. These are secondary diagnostics.

## Inspect the artifact

Open PHerc1447-E24.html locally to compare identical YZ planes and toggle
the contours and unresolved points. The JPG selects four odd X planes.
The four binary PLY files store global XYZ in CT voxels with grayscale
vertex colors from CT 30 through 182. NPZ keys p and t contain global
XYZ and zero-based triangle indices. ct is the raw interpolated
intensity. E23 files include archive row and col. The new files include
a component index per vertex. Use the joint prefix for the CT update.
