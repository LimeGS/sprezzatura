# Orient grids and prepare scroll products in C++

Use [orientation.hpp](../../engine/include/wf/orientation.hpp) with the native
workflow library. The functions in this header take C++ objects directly.
Use a new directory for each output and keep source files unchanged during
each operation.

## Command recipes

Run `sprezzatura COMMAND --config recipe.json --output result`. Set
`schema` to the command name followed by `-v1`. Each row lists all other
fields. Only fields marked `?` are optional. The marker is omitted in JSON.
Use relative paths below the recipe directory. Links, absolute paths,
empty path components, `.` and `..` are invalid. Keep the output outside
the inputs. Studio binds the first path component to a project revision.
See [workflow SDK](workflow-sdk.md#geometry-operations) for the adapters.

| Command | Fields | Products and result |
| --- | --- | --- |
| `micrometre-mesh` | `mesh`, `origin_xyz`, `spacing_xyz`, `umbilicus`, `voxel_um` | `mesh.obj` and `geometry.json` in micrometres, with their SHA-256 digests |
| `mesh-ct-chunks` | `mesh`, `origin_xyz`, `spacing_xyz`, `shape_zyx`, `chunk_zyx`, `margin?` | `chunks.npy`, an N × 3 uint64 array in ZYX order; default margin 1 voxel |
| `choose-human-seed` | `xyz`, `origin_xyz`, `spacing_xyz`, `shape_zyx` | `row_column`, `xyz`, `center` and the boolean `excluded.npy` |
| `save-cuts` | `mesh`, `owners`, `directories` | Edge count and `cuts/CUTS.json` |
| `materialize-predictions` | `shape_zyx`, `tiles` | `maps/probabilities.npy` and `maps/PROBABILITIES.json` |
| `mesh-store` | `tiles` | `store/mesh.obj`, `store/MESH.json`, numbered NPY blocks and `receipt_sha256` |
| `stream-triangles` | `store`, `receipt_sha256`, `batch` | `batches/BATCHES.json` and numbered NPY arrays |
| `build-ranges` | `field`, `mask?`, `chunk_zyx` | `index/ranges.npy`, `index/RANGES.json` and `receipt_sha256` |
| `query-ranges` | `field`, `mask?`, `index`, `receipt_sha256`, `lower_zyx`, `upper_zyx` | `bounds` as `[minimum,maximum]` or `null`, and the verified field and mask hashes |

`mesh` names a triangular OBJ. `xyz` names a YX3 array. Physical triples
use XYZ order and positive spacing. `umbilicus` is a list of XYZ triples.
`voxel_um` is positive. Shapes and chunk sizes are positive integer ZYX
triples. Offsets, chart owners, margins and crop limits are nonnegative
integers. Directory labels in `directories` are strings. Each element of
`owners` selects a zero-based label by face in OBJ order.

For `materialize-predictions`, each tile has exactly `offset_zyx`,
`probabilities` and `support`. The latter two name ZYX2 and ZYX arrays.
The frame holds at most 33,554,432 voxels. For `mesh-store`, each tile
has exactly `mesh` and `keys`, one nonempty string key per vertex:

```json
{"schema":"mesh-store-v1","tiles":[{"mesh":"part.obj","keys":["a","b","c"]}]}
```

Pass the digest of `MESH.json` to `stream-triangles`. Choose `batch`
from 1 to 65,536. Each callback yields one float64 N × 3 × 3 file
in XYZ order. A batch ends at a store block boundary even when short.
The command stages up to 65,536 files and publishes them together after
the final store check. Verify `batches_sha256` against `BATCHES.json`,
then check `sha256[i]` against `i.npy` in zero-based numerical order.

Pass the digest of `RANGES.json` and the original field and optional mask
to `query-ranges`. Use the half-open crop `[lower_zyx, upper_zyx)`.
The bounds include entire intersecting chunks. A changed input, table
or receipt invalidates the query.

## Publish a site

Use `sprezzatura scroll site --config viewer.json --output result` or
`commands.scroll_site(config=..., output=...)`. The same command words
work with `sz_run_v1`. Studio accepts `scroll site` with a directory
revision bound to `renders` in this example:

```json
{"schema":"scroll-site-v1","renders":"renders","title":"Scroll levels"}
```

Keep the `LEVEL.json` records, component folders and PNG tiles together.
Open `site/index.html` with `site/levels.json` and the `site/dzi` tree
in place. Studio replaces `/` with `~` in product names for downloads.

## Change the display order

Run `sprezzatura orient-grid --config orientation.json --output result`
or call `commands.orient_grid(config=..., output=...)`. C and C++ use
the same words with `sz_run_v1` and `sprezzatura::run`. In Studio, select
`orient-grid` and bind the grid name to a project revision.

```json
{
  "schema": "grid-orientation-v1", "grid": "grid.npy",
  "spiral_outward_sense": "CW", "z_direction_is_top_to_bottom": false,
  "left_handed_coordinates": true, "column_ranges": [[0, 1], [1, 3]]
}
```

Supply a nonempty array with at least two axes and a sense of `CW` or
`ACW`. The scan direction and handedness can be omitted or null.
The result contains the orientation metadata, transformed half-open
column ranges and the SHA-256 of `grid.npy`. The writer uses little-endian
values and expands float16 to float32. Applying the same transformation
twice restores the original sample order.

In spiral order, rows follow increasing Z and columns follow increasing
angle. In catalog order, clockwise winding reverses columns. A bottom-to-top
scan reverses rows. An unknown scan direction preserves the row order.

```cpp
using namespace wf::flow;
auto layout = GridLayout::catalog("CW", false);
auto display = layout.apply(source);
auto restored = layout.apply(display);
auto metadata = orientation_metadata("CW", false, true);
```

Store the metadata under `grid_orientation` in the outer document.
Pass that document to `GridLayout::from_metadata`. A document without the
key uses spiral order. Explicit reversal flags must be booleans.
The transform preserves the sample channels after the row and column axes.
Apply it to positions, normals and the mask together. Use `column_ranges`
to map the associated half-open intervals.

## Prepare geometry

- Use `micrometre_mesh` for a single level in source voxels. It scales
  vertices, origin, spacing and umbilicus points by the physical voxel
  size. It preserves indices and UV values.
- Use `mesh_ct_chunks` to get sorted ZYX chunk indices for the triangle
  bounds. The default margin is one voxel on each side. Increase it for
  samples farther from the surface.
- Use `choose_human_seed` with supplied XYZ geometry and the ROI frame.
  It selects the closest interior point to the physical center. Row-major
  order breaks ties. The minimum margin is 16 grid steps. The exclusion
  mask extends two pixels in each direction. Save the selection before
  you inspect field or CT values. This is a human-assisted test.
- Pass one chart owner per source face to `save_cuts`. Read `CUTS.json`
  for the global edges, chart pairs and directory labels. Edges use
  ascending vertex IDs. Chart pairs follow the edge occurrence order.

## Stage data and verify reuse

| API | Input and result |
| --- | --- |
| `materialize_predictions` | Supply disjoint ZYX2 probability tiles and a binary ZYX support array for each tile. The tiles must cover the grid. The output is a float32 array with vertical and horizontal channels first. Unsupported samples are zero. |
| `MeshStore::add` | Supply an untextured mesh tile and one key per vertex. A shared key must have identical coordinates on every tile. |
| `MeshStore::finish` | Publish one level as OBJ and blocks of at most 65,536 triangles. Keep the returned receipt digest. |
| `stream_triangles` | Supply the store and the saved digest. Consume XYZ batches with shape N × 3 × 3. Discard all batches if verification fails at any point. |
| `build_ranges` | Index a local NPY or Zarr v2 field with an optional binary mask. Set a ZYX chunk size and keep the returned receipt digest. |
| `load_ranges` | Supply the index directory, saved digest and original source paths. It checks the table and full source hashes. |

The prediction assembler and mesh writer use resident memory. They do
not resume an interrupted historical SQLite job. The range builder reads
one region at a time. Use an empty path for an absent support mask.
Call `validate_region` before reuse if the inputs could have changed.
It checks the crop bounds and hashes the full sources without decoding
the samples. `tile_bounds` returns the union of the extrema of all chunks
that intersect a half-open crop. An empty optional means that these
chunks contain no supported nodes.

## Publish a viewer

Pass the render root, a new output directory and a title to `scroll_site`.
The root contains level directories with `LEVEL.json`. Each component
must identify a local subdirectory with a [tiled render](../guides/surfaces/native-pyramid.md).
The builder writes `levels.json`, a pyramid per component and `index.html`.
Open the page locally to switch levels, pan and zoom. The viewer uses
local tiles and requires JavaScript in the browser.

Run the `workflow-orientation` CTest case to check these operations.
