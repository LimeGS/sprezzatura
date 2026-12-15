# Project a TIFXYZ guide on a CPU

Use this command to sample a single level of a scalar field. Select a crop
that fits in memory. The command reads the full field and the optional
support mask. It keeps the guide and the output grid in memory.

```sh
sprezzatura tifxyz-guide --config request.json --output projection
```

Use a new output directory. Input paths are relative to the configuration
file. Use a local NPY file or a Zarr v2 array for each input.

```json
{
  "schema": "sprezzatura-guide-v1",
  "field": "field.npy",
  "mask": "support.npy",
  "origin_xyz_um": [0, 0, 0],
  "spacing_xyz_um": [1, 1, 1],
  "level": 8.5,
  "pitch_um": 2,
  "stride": 4,
  "max_pixels": 1000000,
  "ct": "ct.npy"
}
```

- The field and binary mask have the same shape in ZYX order. Omit
  `mask` for full support. Use XYZ order for physical coordinates.
- `pitch_um` sets the distance between grid points in the UV chart.
- `stride` sets the distance between guide nodes in field samples. The
  minimum is 2. The last sample on each axis is always included.
  The default is the finest stride in the native schedule. The guide
  accepts at most 4 million nodes and 250,000 triangles.
- The maximum output size is 16,777,216 pixels. Use `max_pixels` for a
  smaller limit.
- Omit `ct` if you only need the projected arrays. The CT uses the field
  geometry unless you set `ct_origin_xyz_um` or `ct_spacing_xyz_um`.

## Inspect the result

Read `GUIDE.json` for the selected stride, dimensions, number of valid pixels
and maximum root error. The command publishes the following files together.

| Path | Contents |
| --- | --- |
| `guide.obj` | Cut triangle mesh with a single UV chart |
| `xyz.npy` | Projected XYZ positions in micrometres |
| `normals.npy` | Unit vectors along the projection rays |
| `mask.npy` | Points that participate in complete UV grid cells |
| `root_error_um.npy` | Per-point root error including the coordinate conversion error when CT is supplied |
| `tifxyz/` | Verified native product with the CT sampled at zero offset, only when CT is supplied |

The guide uses tetrahedral extraction, a cut to a disk and a harmonic map
with a circular boundary. The resulting UV coordinates can differ from
the historical marching cubes and SLIM guide. The guide excludes coarse
cells with unsupported samples and can also exclude adjacent cells.
Disconnected components stop the operation.

The ray solver normalizes each direction in binary64. It then uses exact
rational arithmetic for cell crossings and Bernstein subdivision of the
trilinear field along that ray. The search radius is twice the diagonal of
a full coarse cell. Each ray can cross at most 4096 cells. The solver
rejects missing support, absent roots, multiple roots, tangencies and
unresolved intervals. Reduce the stride if the search reaches other sheets.

The geometry audit stays pending. Run the separate surface audit before you
use the result as evidence of geometry quality. The `workflow-guide` CTest
case covers the ray classifications, closed and open guides, and a plane
projection with CT export. See [guide.hpp](../../../engine/include/wf/guide.hpp)
for the C++ interface.

The [projection precheck](native-query-checks.md) evaluates up to 64 ranked
rays first. The complete projection reuses those results. The receipt records
the number of prechecked rays in `precheck_samples`.
