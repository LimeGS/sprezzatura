# Cut sheet handles before flattening

Use one connected, oriented triangle mesh in micrometres. The OBJ must have no UV coordinates.
Run `sprezzatura cut-handles --input mesh.obj --output handles` with a new output directory.

The native solver contracts each existing boundary loop during the search.
It builds a shortest path tree and a complementary tree on the faces.

A remaining edge closes a loop. The solver chooses the shortest loop in this basis and duplicates the affected vertices.
It checks that the mesh stays connected and that its genus decreases by one.
It repeats until the genus is zero. Old holes can remain. A separate disk cut can still be necessary.

The selected seams can differ from the historical local search. The method gives no
global minimum length guarantee. It rebuilds the graph for each handle and keeps
one component in memory. The mesh must have consistent edge orientation, connected
vertex fans, no unused vertices and no degenerate triangles.

## Read the result

| File | Meaning |
| --- | --- |
| `HANDLES.json` | Method, initial and remaining genus, number of collar faces |
| `mesh.obj` | Cut mesh with the original face order |
| `parent.npy` | Input vertex index for each output vertex |
| `aside.npy` | Boolean collar flag for each input face |
| `lengths.npy` | Length of each seam in micrometres |
| `edges.npy`, `offsets.npy` | Input vertex pairs for each seam in the half-open interval between consecutive offsets |

The last three arrays are absent if the mesh had no handles.
Collars always include faces that touch the seam. They also include faces
whose vertices are all within the specified reach along edges of the source mesh.
The default reach for each seam is one quarter of its length.
The solver keeps collar faces in the mesh. Use the mask to process them separately.

See [the C++ API](../../../engine/include/wf/handles.hpp) and
[tests for punctured and closed tori, two handles, invalid meshes and publication](../../../engine/tests/handles.cpp).
