# Reduce a mesh and build a Deep Zoom pyramid

Use the [native executable](../../tutorials/native-workflow.md) for both operations.
Each operation publishes a new directory. Select a different output path
for each run. A failed operation does not replace an existing directory.

## Reduce an untextured mesh

Run this step before flattening. Use an indexed triangle OBJ with coordinates
in micrometres. Use one sheet level per file.

```sh
sprezzatura decimate-obj --input surface.obj --factor 4 --output reduced
```

The output contains `mesh.obj` and `DECIMATION.json`. A factor of 4 sets the
target to one quarter of the original face count, rounded down to at least
one face. A collapse can remove two faces. Examine the actual count in
`faces`. If the target requires a topology change, use a smaller factor.

The C++ function `wf::flow::decimate_mesh` takes an indexed mesh directly.
It removes triangles at or below one millionth of the median triangle area
and separates disconnected fans at a shared vertex. It rejects mixed winding,
duplicate triangles and edges with more than two incident faces.
The OBJ reader checks topology before these repairs. Use the indexed API for
a mesh that needs fan repair.

The method uses quadric error costs and checks each edge link and triangle
orientation. Independent contractions run in deterministic rounds. The
historical libigl QSlim implementation can select different edges.

The receipt records the target factor, source and output counts, repairs,
sample count and distances in micrometres. The distance is from each sampled
source vertex to the nearest output triangle. The check uses all source
vertices up to 200,000 and evenly spaced vertex indices above that limit.
Compare `deviation_um.p99` and `deviation_um.max` with your error budget.
This sample cannot establish a bound on the entire surface.

## Build the image pyramid

Use a tiled render component with `RENDER.json` and `png/Y-X.png`. Each
filename gives the row and column offsets in pixels. The offsets must align
with the tile grid. Select an output path outside the component.

```sh
sprezzatura build-pyramid --component render --output zoom
```

For a 300 by 600 image, the render metadata can contain this grid.

```json
{"grid":{"shape_yx":[300,600],"tile_pixels":256}}
```

Use noninterlaced 8-bit grayscale or RGB PNG files with optional alpha.
The tile size can be 1 to 4096 pixels. Crop edge tiles to the image bounds.
The reader checks chunk checksums, dimensions and the compressed pixel stream.

Open `zoom/w.dzi` in a Deep Zoom viewer. Keep `zoom/w_files` beside it.

The top level retains the original PNG bytes. Each lower level halves each
dimension and rounds up. The filter uses grayscale and premultiplied alpha.
Absent children contribute transparent pixels. Empty branches stay absent.

The builder processes one parent tile at a time and keeps the occupied tile
indices for the current and next levels. `PYRAMID.json` records the image
dimensions, tile size and descriptor name.

## Check the implementation

Run the `workflow-pyramid` CTest case. It checks a flat sheet, a curved
sheet, touching sheets, invalid topology, alpha filtering, sparse edges,
corrupt input and directory publication. The C++ API is in
[pyramid.hpp](../../../engine/include/wf/pyramid.hpp).
