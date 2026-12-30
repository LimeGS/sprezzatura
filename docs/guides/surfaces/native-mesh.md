# CPU isosurfaces, charts and XYZ grids

The [native API](../../../engine/include/wf/mesh.hpp) consumes in-memory arrays.
It has no Python, libigl or CUDA dependency. Use a bounded local field or a
triangulated, cut OBJ. Keep the initial inputs. Use a new output path.

## Extraction

`extract_mesh` visits fully supported cells in ZYX order. The field contains
raw potential values. The level has the same units. The geometry gives the
world XYZ position of the first sample and the positive spacing along each
world axis.

There is no half-voxel shift. Omit support with an empty array
only for a completely populated field. Unsupported samples may contain NaN.

The interpolant uses six conforming tetrahedra per cube. Each face points
toward increasing potential. Equal nodes lie on the low side. A crossing
requires a strictly higher sample.

Exact endpoint intersections share one
vertex. Other vertices share the pair of lattice endpoints. Extraction
retains all components. It refuses empty surfaces, unresolved crossings,
degenerate triangles, duplicate faces, inconsistent orientation and
nonmanifold edges or fans.

The tetrahedral interpolant is a separate E2 option. It can introduce
diagonal intersections and a different topology from Lewiner marching
cubes. Do not reuse historical mesh or render receipts. Real-scroll
geometry, coverage and physical alignment require independent evaluation.
The optional [dual Surface Nets method](native-sheet-extract.md) can bridge gaps in field observations and flatten along H/V fibres.
It can lock the surface to layers from CT, probabilities or fibres.

### Surface cell guards

`guard_jumps(field, mask, max_cell_span)` clears the support of all eight
corners of each fully supported cell whose field range exceeds
`max_cell_span`. `guard_surface_cells` adds an optional geometry, `[Z, Y, X, 3]`
`target` array and `min_target_cosine` threshold in [-1, 1]. It also clears
cells where the trilinear gradient at the cell center has nonzero target mean
and either zero gradient norm or cosine below `min_target_cosine`. Pass the
result to `extract_mesh` or `extract_turn`.

The recipe keys `surface.jump_guard_turns` (scaling `sheet_step`) and
`surface.min_target_cosine` work in both resident extraction and `slab_cells`
streaming. Solved recipes use the prepared target automatically. Imported or
merged fields require `surface.target`. The mesh report adds `excised_nodes`
when either guard is set. Without these keys, extraction and receipts do not
change.

## Parameterization and sampling

`flatten` selects two boundary pins per connected component by farthest
point sweeps. It solves the area-weighted least squares conformal equations
with a matrix-free Jacobi PCG solver. It checks the recomputed free residual
against a relative tolerance of 1e-12. The budget is four iterations per
vertex plus 32, capped at 16,384. Closed components first require a cut.

A single scale per chart restores the sum of unique XYZ edge lengths.
A rigid rotation and translation orient and separate the charts. `lscm_face_stretch`
returns the per-triangle conformal Jacobian distortion of one connected disk
before overlap rejection, reporting infinity for collapsed or inverted triangles.

An accepted chart has finite counterclockwise UV triangles and no detected
nonlocal contact or overlap. The nominal distortion limit at the 95th
percentile is 2 percent. Distortion is the maximum absolute departure of
either singular value of the UV-to-world Jacobian from one.

The current [validator](../../../engine/src/workflow/mesh.cpp) sorts per-face
distortions in ascending order. It linearly interpolates at zero-based
position `0.95 * (face_count - 1)` and tests `p95 <= 0.02 + 1e-10`.
`check_chart(mesh, false)` returns the metric result. By default,
`check_chart(mesh)` throws on metric failure. Both calls throw on invalid
geometry or contact.

Intersection checks use floating-point orientations and a spatial
hierarchy. Verification stops
at the greater of two million candidate pairs and 32 pairs per face.
The native ordering, pins, packing and arithmetic can differ from libigl.
`seed_lscm` omits the metric gate solely to supply an optimization seed. `rasterize` always
checks the full gate.

The pitch overload samples grid nodes at UV minimum plus column and row
times physical pitch. Dimensions are the ceiling of each span divided by
pitch, plus one. The canvas overload uses one pitch to fit both requested
dimensions. Uncovered pixels remain masked with NaN XYZ and normals.
The rasterizer measures sample positions relative to the UV minimum.
This preserves subpixel spacing on imported charts with a large UV offset.

If the stored coordinates already round two vertices to the same point,
the chart still fails validation.
The rasterizer accepts barycentric weights down to `-1e-9` at a triangle edge.
It sets negative weights to zero and renormalizes the interpolation.
This keeps the point inside the mesh bounds without changing CT admission.

Barycentric interpolation normalizes area-weighted vertex normals.
Two triangles sharing a sampled point must agree in XYZ and normal within
1e-8 per coordinate. Sampling does not fill holes.

## Bounds and exchange

Resident limits are one million vertices, two million triangles and
16,000,000 pixels. Each raster axis needs at least two samples. These
ceilings do not guarantee available RAM. The OBJ loader accepts regular
files up to 512 MiB, lines under 8192 bytes,
three-coordinate vertices, optional two-coordinate textures, normals
and triangular faces. Indices may be negative relative references.

Duplicate vertices at texture seams before importing. The loader ignores
material references. It does not open them. The writer stores round-trip decimal
coordinates and atomically links a new file on a local POSIX filesystem.

The writer does not replace an existing target. Use OBJ for geometry
exchange only. Before you use imported texture coordinates, examine the UV gate separately.

[Native tests](../../../engine/tests/mesh.cpp) cover exact and oblique planes, anisotropic voxels, missing support, disconnected sheets and a developable half cylinder.
They also cover malformed objects, ambiguous mesh connectivity, inverted UVs and overlaps between sampled pixels.

The [reference comparison](native-spiral.md#compare-synthetic-cpu-geometry)
reopens the exported UV mesh of an anisotropic plane with two components
and a hole. It compares oriented area, boundary extents and topology with
the scikit-image surface using libigl. It covers levels on and between
grid nodes with resident extraction and slabs of one and three cells.
These fixtures do not establish equivalence on ambiguous cells or real scans.

For an imported square shifted by `(2^53, -2^53)`, the test compares
the decoded XYZ planes with libigl barycentric interpolation in local UV
coordinates. It checks the three layer images against the source CT.
The [native render test](../../../engine/tests/render.cpp) checks the same
translation against the exact local map `(column, row, 2)` and three CT planes.
