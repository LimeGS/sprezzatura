# Extract a continuous spiral surface

Use a calibrated winding field to make a triangle mesh over a W interval.
Each vertex represents a radial intersection at one W value and one Z row.
The CPU commands use the [C++ API](../../../engine/include/wf/range.hpp).
They run without Python.

Use a new output name under an existing directory on a private local
POSIX file system. Keep all inputs unchanged. Paths in a request start at
the directory of the JSON file. To check a source before use, replace its
path string with `{"path":"field.npy","sha256":"DIGEST"}`. Get the digest
with `sprezzatura hash --source field.npy`. This option applies to fields,
masks and input range directories.

## Extract a range

Save this example as `extract.json`. Replace the values with the geometry
and [calibration](native-calibration.md) of your field. The example uses a
3 × 9 × 9 field. Use [corrected.npy](../field/native-correction.md) as the field if
you have already applied a correction.

```json
{
  "schema": "sprezzatura-extract-range-v1",
  "field": "field.npy",
  "origin_xyz": [11, -7, 19],
  "spacing_xyz": [2, 3, 5],
  "umbilicus": [[19, 5, 19], [19, 5, 29]],
  "sheet_step": 2,
  "h": 1,
  "samples_per_w": 8,
  "w_range": [-61, -59]
}
```

```sh
sprezzatura extract-range --config extract.json --output full
cat full/RANGE.json
```

- Supply a scalar NPY file or local Zarr v2 array in ZYX order. Each
  dimension must contain at least two samples. An optional binary
  `mask` has the same shape. Zero or a nonfinite field value removes support.
- Use XYZ micrometres for the first sample, spacing and scroll axis.
  Supply at least two axis points in order of increasing Z. The program
  interpolates the axis only between these points.
- Set `sheet_step` to the positive field difference per turn. Set `h`
  to 1 or −1. The reference ray points along positive X at W = −60.
  One turn changes the angle by `h × 2π`.
- Each decimal W bound times `samples_per_w` must give an integer tick.
  You can use a decimal string for exact input. Use 4 to 1,000,000 samples
  per turn. The default is 1,000. Each absolute tick can be at most 2⁵⁰.
  Each range permits up to 1,999,996 tick intervals.
- Each ray uses the bilinear field in each XY cell. The solver finds both
  possible roots of the quadratic on each segment. It rejects ambiguous
  roots, touches and roots at the axis. The default `ray_support` value
  `all` rejects a gap anywhere on the ray. With `root`, the solver skips
  gaps. It still rejects a root at a gap edge.
- A surface cell needs four unique intersections and two triangles with
  positive area. Set `max_edge_world` to a positive length in micrometres
  to reject long edges. The test includes the diagonal.
- Use `block_ticks` from 1 to 128 to select the checkpoint size. The
  default is 16. The default `cache_bytes` is 33,554,432. Use 0 to read
  individual cells or up to 1,073,741,824 to cache a plane. The cache
  limit excludes decoder memory, ray records and mesh columns.

After an interruption, repeat the command. The program checks
`full.partial` and reuses complete blocks with valid checksums.
Use the same sources, geometry, bounds and block size. Allow disk space
for both the checkpoints and final data. A changed request or damaged
block stops recovery. Use a new output name to start again.

## Join ranges

Extract two ranges with the same source content and calibration. For
example, use bounds `[-61,-60]` for `left` and `[-60,-59]` for `right`.
The ranges must share at least one tick. All common columns must match
exactly. Input order and duplicate inputs do not change the result.

```sh
echo '{"inputs":["right","left"]}' > join.json
sprezzatura join-ranges --config join.json --output joined
```

## Cut a range into smaller meshes

```sh
echo '{"input":"full","max_turns":1,"z_samples":2,"overlap_ticks":1}' > cut.json
sprezzatura cut-range --config cut.json --output parts
cat parts/PIECES.json
```

The default limits are three turns, all Z rows and zero overlap.
Each part includes its two endpoint nodes. Cells belong to the part
that contains their lower tick and row in its half-open core.
Padding adds context on both W sides within the source bounds. Twice
the overlap must be less than the tick limit. To select specific bands,
add ordered, disjoint W intervals such as `"columns":[[-61,-60.5],[-60,-59]]`.
Use `core_faces` to count faces once. One job can make up to 10,000
pieces. Keep each JSON receipt below 16 MiB.

## Check the results

Read `RANGE.json` for the source recipe, checksums, state counts and
area in square micrometres. The native format stores the following files
in `data`. Each piece has its own directory with the mesh and CSV files.

| File | Contents |
| --- | --- |
| `nodes/TICK.tsv` | Tick, Z index, state, gap count, root count, radii and XYZ for a unique root |
| `mesh.obj` | Accepted triangles and the vertices they use, in micrometres |
| `vertices.csv` | One-based OBJ vertex ID, W tick and Z index |
| `cells.csv` | Lower tick and Z index, state, core flag and first face ID. Zero means no face |

`vertices` counts every unique root. `mesh_vertices` counts only vertices
used by faces. An `EMPTY` result has no OBJ. You can pass a valid OBJ to
the [native mesh workflow](../../tutorials/native-workflow.md). Check the chart before
rendering. A `RANGE_READY` result does not certify a physical sheet or
exclude self-intersections. The native commands read their own range
format. Historical SQLite range directories require a new extraction.

The [native tests](../../../tests/native/range.cpp) check an analytic spiral
with unequal voxel spacing, both winding directions, mask gaps, ambiguous
roots, recovery, partition equivalence, flattening and rasterization.
