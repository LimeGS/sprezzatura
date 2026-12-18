# Cylindrical projection of one indexed sheet

Use `surface.flattening = "spiral"` for an indexed mesh covering one
angular sweep around a supplied axis. This CPU projection works in physical
XYZ micrometres, produces a grid for [TIFXYZ export](../../ref/native-render.md) and
bypasses the LSCM and SLIM parameterizations. Supply a separate mesh or
select a radius band per sheet. Coincident turns in the same band compete
for one grid position.

Example surface settings for a 2 mm high region

```json
{
  "surface": {
    "flattening": "spiral",
    "spiral": {
      "umbilicus": [[6000, 6000, 0], [6020, 6010, 2000]],
      "columns": 1024,
      "rows": 201,
      "z_start": 0,
      "z_step": 10,
      "seam_radians": 0,
      "min_radius": 3500,
      "max_radius": 4000,
      "min_area_mm2": 0.05,
      "smoothing_um": 1000
    },
    "offsets_um": [-10, 0, 10]
  }
}
```

Provide at least two axis points in strictly increasing Z covering the
requested rows. Use a positive `z_step` and nonnegative `smoothing_um`.
The projector interpolates XY linearly at each Z. Row `r` has height
`z_start + r * z_step`. Column `c` is centred at
`seam_radians + 2π * (c + 0.5) / columns`, measured from +X toward +Y.
Keep the input cut clear of the intended region. The projector skips
triangles spanning more than half an angular sweep. The raster preserves
the full requested height. Empty nodes retain a zero mask and NaN
coordinates and normals.

The [native implementation](../../../engine/src/workflow/spiral.cpp) excludes
degenerate faces and computes connected areas using shared vertex indices.
Area and radius limits are inclusive. Set `max_radius` above `min_radius`.
Each hit needs a positive radius and an orientable radial normal.
The exporter receives the winning triangle's unit normal pointing
outward. This convention determines the sign of CT layer offsets.

When several surfaces intersect one node, the radius estimate uses the
midpoints of observed ranges narrower than 25 µm. A normalized separable
Gaussian uses nearest-edge padding and never crosses the cut. The Z filter
uses the first through last rows with accepted hits, as in the
[reference rasterizer](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/src/winding_field/spiral_raster.py).
Empty margins stay in the output. They do not influence sheet selection.
An internal gap remains part of the filter domain. For filtered
support at or below `1e-3`, the current implementation uses interpolated
column medians, then the overall median. The smallest absolute radial
error wins. Ties favour larger connected area, then earlier source order.
Smoothing only guides this choice. It never fills a hole.

Each axis has at most 65,536 nodes and a grid has at most 16,777,216
positions. Use at least three columns and two rows. If a projection exceeds
any limit below, reduce the region.

- 32,000,000 vertices
- 64,000,000 faces
- 32,000,000 accepted hits
- 1,000,000,000 candidate cells in projected face rectangles

The current projector estimates candidate cells by summing
`(angular_span + 2) * (row_span + 2)` over retained faces in grid units.
Gaussian filtering limits each sigma to 1,250,000 nodes. A kernel of
radius `floor(4 * sigma + 0.5)` up to 32 uses symmetric pairs, starting
with the centre and then working inward from the two ends, in the same
order as SciPy ndimage. For larger kernels the projector applies a mixed-radix
real FFT to the finite portion and adds normalized tails at both edges.
The effective radius is limited to the axis length minus one. The FFT pads
each line to the first length divisible only by 2, 3 and 5 that covers
the line plus its effective radius. Scratch storage scales with this length.
Per axis, `grid_size * effective_kernel_radius` cannot exceed 4,000,000,000.

[Native tests](../../../engine/tests/spiral.cpp) exercise a moving axis, reversed
winding, folds, area and radius filters, missing columns, a shifted seam,
invalid inputs and resuming a large batch of hits. Real scan validation,
automatic turn segmentation and seam repair are outside this projection.

## Compare synthetic CPU geometry

Run the [comparison](../../migration/operation-replay.md#compare-candidate-binaries-with-the-historical-wheels) with the installed
[scientific packages](../../migration/qualification.md) and a standalone build.
Leave `WF_GEOMETRY_LIBRARY` unset so the angular reference uses NumPy.

```sh
bash tools/qualification/operation_history.sh geometry "$PWD/build/sprezzatura"
```

The harness runs each native command with an empty executable search path.
The following synthetic comparisons use absolute differences with zero
relative tolerance. The bounds are regression checks for these fixtures.

| Input | Reference | Checked result |
| --- | --- | --- |
| Two overlapping cylindrical strips | `spiral_raster.rasterise` | Four output windows at each of 13 smoothing widths. Exact support and XYZ within `1e-9` µm. |
| Three open disks | CLI Dirichlet and mean value equations, libigl element ARAP | Parent indices, boundary, faces and metric decision agree. UV error stays within `1e-9` µm. |
| Open turn with holes | `spiral_sheets.fill_small_holes` and `grid_mesh` | Exact masks, original supported points and face order. Repaired XYZ within `1e-12` µm. |
| Anisotropic ramp | CLI Lewiner tile, `original.make_map`, `read_turn` and `sample_ct_stack` | Exact extent and oriented area. LSCM edge lengths and decoded XYZ within `1e-8` µm. Exact layer samples and masks. |

The disk test uses the numerical routines on meshes that already have a disk topology.
It does not exercise the historical memory admission checks or cut selection.
The ramp uses the native triangulation for both LSCM solvers.
The two extractors can return different faces. No general topology equivalence
or physical acceptance follows.

### Symmetric folds

The default comparison now includes folds with nearly equal radial
errors. Run the original 32-column diagnostic separately with this command. The command returns a failure for any node over the same
`1e-9` µm bound as the ordinary fold comparison.

```sh
bash tools/qualification/operation_history.sh geometry "$PWD/build/sprezzatura" Geometry.probe_symmetric_folds
```

Here the 110 µm sheet spans Z from 0 to 5 and the 180 µm sheet spans Z
from 3 to 6, in µm. At Z = 4 the smoothed estimate can land within a few
floating point steps of the midpoint. A different winner moves the
output by 70 µm. The following table records discrepancies before the
correction of the Gaussian and FFT paths on Linux x86-64 with
NumPy 2.4.6 and SciPy 1.18.1. Counts can vary with CPU math routines.

| Smoothing width (µm) | Nodes differing out of 224 |
| --- | --- |
| 1, 2, 3, 4, 5, 7, 8 | 0 at each width |
| 6 | 3 |
| 8.5 | 27 |
| 9 | 6 |
| 12 | 26 |
| 16 | 24 |
| 24 | 13 |

At width 6, the two implementations differed in two normalized Z kernel
coefficients by up to `6.94e-18`. In a diagnostic replay, using the
reference coefficients with the same symmetric sums removed the three
discrepancies. For widths above 8 in this sweep the reference switches
to FFT convolution along Z. The native projector now follows the same
factor order, kernel normalization, endpoint padding and order of sums.
The exact radial ordering and component-area tiebreak remain in force.

The C++ implementation uses the direct Gaussian and angle rounding
from NumPy 2.4.6 on Linux x86-64-v4. Other hosts use scalar math.
The comparison covers 13 widths at 32, 45, 64, 127 and 256 columns.
The wider test covers 1,024, 1,025, 2,048 and 10,000 columns, including
packed complex transforms of both the kernel and data. All 69 symmetric
windows passed locally at the original `1e-9` µm bound. Physical validation
remains open.

## Numerical notices

The [angle and exponential coefficients](../../../engine/src/workflow/spiral_math.hpp)
follow the high-accuracy Intel SVML tables distributed in NumPy 2.4.6,
`numpy/_core/src/umath/svml/linux/avx512`. The C++ scalar implementation
does not load NumPy. The source distribution's `svml/LICENSE` follows.

```text
Copyright 1996-2023 Intel Corporation.
Copyright (c) 2005-2021, NumPy Developers.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

    * Redistributions of source code must retain the above copyright
       notice, this list of conditions and the following disclaimer.

    * Redistributions in binary form must reproduce the above
       copyright notice, this list of conditions and the following
       disclaimer in the documentation and/or other materials provided
       with the distribution.

    * Neither the name of the NumPy Developers nor the names of any
       contributors may be used to endorse or promote products derived
       from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```


The [real transform](../../../engine/src/workflow/spiral_fft.hpp) and
[packed transform](../../../engine/src/workflow/spiral_packed.hpp) adapt
numerical methods from DUCC FFT in SciPy 1.18.1 under BSD-3-Clause.

```text
Copyright (C) 2010-2023 Max-Planck-Society
Copyright (C) 2019 Peter Bell
Authors: Martin Reinecke, Peter Bell

All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above copyright notice, this
  list of conditions and the following disclaimer in the documentation and/or
  other materials provided with the distribution.
* Neither the name of the copyright holder nor the names of its contributors may
  be used to endorse or promote products derived from this software without
  specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
