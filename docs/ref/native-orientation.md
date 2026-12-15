# Orient grids and prepare scroll products in C++

Use [orientation.hpp](../../engine/include/wf/orientation.hpp) with the native
workflow library. The functions in this header take C++ objects directly.
Use a new directory for each output and keep source files unchanged during
each operation.

## Change the display order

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
