# E22 · PHerc1447 lower fold

This is an offline CPU experiment. It keeps the archived TIFXYZ grid as
the material reference. Production extraction and turn-slim defaults stay
unchanged. See [the comparison protocol](PROTOCOL.md).

## Replay

Use Linux, Python 3.12, g++ with C++20 and OpenMP, NumPy, SciPy and Pillow.
The optional download step also uses aiohttp, numcodecs and google-crc32c.
Run these commands in this directory. Use a local copy of the private
LimeGS/PHerc.1447-sheets dataset with the two receipts, TIFXYZ tiles and
archived 44-point axis. Set BACKUP to the root with sheets and metadata.
Set WORK to an empty scratch directory outside the checkout.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
python -m unittest discover -s . -p 'test*.py'
python stitch.py "$BACKUP" "$WORK/base"
python stage.py "$WORK/inputs"
python run.py "$WORK/base" "$WORK/inputs" \
  "$BACKUP/metadata/pherc1447_umbilicus_smooth.json" "$WORK/replay"
```

The first step after testing assembles full XYZ, mask and layer-0 CT grids.
The CT display transfer maps 20..175 to 0..255. Stage fetches the native
8.64 µm CT crop and WSM+fibres field at their stored pitches. It verifies
the decoded payload hashes. The CT extent in ZYX is
`[20736:21888, 4480:5504, 2816:3456]`. The W grid has a two-voxel step,
a Y offset of 480 and a one-sample halo. The field convention is h = -1,
step = 1.016 and phase = 0. Keep inputs local for later runs. Use a fresh
destination for each replay. All names under out omit the minus sign.

## Measurements

1. The full-width lower sector starts at row 21120. Fit the surface metric
   and the cross direction of the CT texture on a 64-pixel grid. Alternate
   128-pixel windows between gradient fitting and spectral testing. These
   are estimated H/V axes. The fit does not use a fibre classifier. Refine
   each native vertex in three sweeps. Reuse the same UV for both layouts.
2. A dynamic program finds a transverse path through weak, distorted
   texture. A second path splits the lower lobes. Each cell belongs to
   exactly one of three charts. Rigid chart rotations change orientation
   but preserve local scale. The display leaves gaps between bounding boxes.
   There is no claim of a minimum seam count.
3. Recompute field crossings inside the crop only. Check CT edges, geometry
   and separation against both possible endpoints on the adjacent turn.
   Reject new moved anchors within 7 voxels of that turn. Existing close
   pairs can remain. Test the negative-W edge, contrast and all subsets of
   changed triangle vertices. Revert ray failures and repeat the final audit
   on the actual patch. The gate uses the same CT as the experiment.

Use out/angles.json, group uncut_chords, for the paired RMS direction error
modulo 90 degrees. Remove one mean angle per region and arm. The 48-pixel
chords stay inside material on one chart. The metric describes alignment of
source texture axes in UV. It cannot measure physical 3D twist. The group
ct_crop_centres uses the native crop footprint. The exploratory
out/sensitivity.json repeats that test with 64-pixel subwindows in the
held-out partition and resamples parent blocks with replacement 3000 times.
Local sign changes preclude a claim of reliable improvement in the core.

Use out/ref*.json and out/combined*.json for unweighted triangle statistics.
Distortion is 100 times the larger absolute deviation of the two singular
values of XYZ-to-UV from one. Use the same complete quads and NE-SW diagonal
in each arm. The crop table separates joint extraction and UV effects.
The per-triangle scale is sensitive to nearly collinear grid edges.
Geometry coverage counts supported vertices and faces. Isolated mask
pixels have no triangle in either display. PNG resampling is not a coverage
test. The before, continuous and after PNG files share pitch and CT transfer.
The accepted NPZ files store source rows and columns, XYZ and CT deltas as
old and new values. The final ray receipts bind to those files by SHA-256.

## Observations on the archived data

| Turn | RMS degrees, original / continuous / cuts with UV | Sector median % | Sector p95 % | CT crop median % |
| --- | --- | --- | --- | --- |
| -90 | 16.31 / 14.72 / 12.95 | 17.35 to 13.68 | 65.94 to 62.19 | 37.68 to 31.15 |
| -91 | 14.31 / 12.92 / 12.17 | 17.72 to 13.65 | 62.43 to 58.40 | 35.71 to 29.77 |

The paired counts are 357 and 356 angular windows. In the CT crop only
10 and 7 primary windows survive. RMS changes from 21.06 to 20.46 and
16.60 to 17.50 degrees. At 64 pixels the changes reverse direction.
The 1% maximum target fails on both turns. All 139,707,626 faces remain
with no UV inversion or collapse. Across 2,865,552 CT anchors the final
gate changes 4,397 positions. The half-height distance on those selected
anchors falls from 1.630 to 1.468 voxels. No previously unique ray loses
its unique hit and no new ambiguity appears on the 8,480,848 discrete
vertex and centroid probes in the crop. This does not certify continuous
coverage, anatomical recto accuracy or ink quality.
