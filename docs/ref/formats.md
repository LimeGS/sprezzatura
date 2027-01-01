# Recipes and products

Follow the writer of the file. A matching filename does not establish a compatible coordinate frame.

| Product | Reader or writer | Check before reuse |
| --- | --- | --- |
| NPY or Zarr array | [Native array readers](native-arrays.md) | Rank, dtype, axis order, chunks, origin and scale |
| Aligned prediction | [Prediction adapters](../guides/models/native-prediction.md) | Channel semantics, calibration and [sampling](../guides/models/native-resample.md) |
| AFV archive | [AFV importer](../guides/field/native-afv.md) | Source geometry, retained points and target grid |
| Fibre relations | [Pair reader](../guides/field/native-fibre-pairs.md) | Endpoints, frame, weights and support |
| Prepared observations | [Observation formats](native-observations.md) | Gradient units, masks, fixed values and dimensions |
| WFROWS1 | [Prepared rows](native.md#wfrows1) | Ordering, assembled coefficients and solver profile |
| Native recipe | [Native workflow](../tutorials/native-workflow.md#json-input) | Resolve input paths from the recipe directory |
| Volume request | [Volume workflow](../tutorials/native-volume.md#input-and-result-contract) | Follow the source file and rendering CT independently |
| Solved grid | [Sweep verification](../guides/field/native-sweeps.md#verify-a-sweep-workspace) | Compare the saved field with its receipt and initial inputs |
| Mesh and chart | [Mesh exchange](../guides/surfaces/native-mesh.md) | Vertex units, connectivity and UV mapping |
| TIFXYZ | [Layer export](native-render.md) | Check masks, normals, offsets and output voxel size |
| UVW | [Export](../guides/surfaces/native-uvw.md) and [query](../guides/surfaces/native-uvw-query.md) | Match the map, level and frame before a reverse lookup |
| `SPZOBS1` | [Whole-scroll CUDA solver](../guides/field/native-whole-scroll-cuda.md) | Check grid geometry, origin, spacing and slab Z ranges |
| `SPZFIBR1` | [Fibre stream](../guides/field/native-fibres.md) | Check voxel spacing, frame and H or V family tags |
| `SPZPAIR1` | [Pair reader](../guides/field/native-fibre-pairs.md) | Check endpoint coordinates, weights, frame and support |
| `sprezzatura-events-v1` | [Event log and watchdog](../guides/operations/native-events.md) | Check schema, attempt count, stage names and terminal status |
| `sprezzatura-sheet-extract-v1` | [Sheet extraction](../guides/surfaces/native-sheet-extract.md) | Check field grid, turn axis, calibration and lock bounds |
| `sprezzatura-phase-lattice-v1` | [Sheet extraction](../guides/surfaces/native-sheet-extract.md) | Check lattice type, grid geometry, anchor mask and SHA-256 pins |

## Trace one pixel

Read the geometry mask at the image row and column. If the value is zero, stop.
Use the corresponding layer mask for intensity support.

Read the three coordinate planes at the same row and column.
Convert each component with `XYZ_um = XYZ * voxel_um + output_origin_xyz_um` from [TIFXYZ metadata](native-render.md).
Subtract the CT origin and divide by the CT spacing along each axis to obtain fractional CT indices.
Reverse XYZ to ZYX for scalar array access. Keep the fractional part for interpolation.
For an offset layer, apply the signed physical offset along the normal before conversion to CT indices.
