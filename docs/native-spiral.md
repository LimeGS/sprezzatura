# Cylindrical projection of one indexed sheet

Use `surface.flattening = "spiral"` for an indexed mesh covering one
angular sweep around a supplied axis. This CPU projection works in physical
XYZ micrometres, produces a grid for [TIFXYZ export](native-render.md) and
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
requested rows. XY is linearly interpolated at each Z. Row `r` has height
`z_start + r * z_step`. Column `c` is centred at
`seam_radians + 2π * (c + 0.5) / columns`, measured from +X toward +Y.
Keep the input cut clear of the intended region. Triangles spanning more
than half an angular sweep are skipped. The raster preserves the full
requested height. Empty nodes retain a zero mask and NaN coordinates.

The [native implementation](../engine/src/workflow/spiral.cpp) excludes
degenerate faces and computes connected areas using shared vertex indices.
Area and radius limits are inclusive. A hit must have an orientable radial
normal. The exporter receives the winning triangle's unit normal pointing
outward. This convention determines the sign of CT layer offsets.

When several surfaces intersect one node, the radius estimate uses the
midpoints of observed ranges narrower than 25 µm. A normalized separable
Gaussian uses nearest-edge padding and never crosses the cut. Weak support
falls back to interpolated column medians, then the overall median. The
closest hit wins, with ties resolved by larger connected area then source
order. Smoothing only guides this choice. It never fills a hole.

Each axis has at most 65,536 nodes and a grid has at most 16,777,216
positions. Use at least three columns and two rows. Project a smaller
region if the mesh exceeds 32 million vertices or 64 million faces, the
accepted hit count exceeds 32 million, or projected face rectangles
exceed one billion candidate cells. Direct Gaussian filtering limits
each sigma to 1,250,000 nodes and each axis to four billion products of
grid size and effective kernel radius.

[Native tests](../tests/native/spiral.cpp) exercise a moving axis, reversed
winding, folds, area and radius filters, missing columns, a shifted seam,
invalid inputs and resuming a large batch of hits. Real scan validation,
automatic turn segmentation and seam repair are outside this projection.
