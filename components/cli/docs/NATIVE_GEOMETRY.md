# Bounded CPU geometry for surfaces and spirals

The optional C++20 library runs the cell support and range pass, the shift
to a float32 zero level and the reconstruction of exact global lattice keys
and world coordinates from the original float64 field. Both disk-backed mesh
writers and in-memory spiral slabs use this path. The spiral kernels also
enumerate projected triangle hits, resolve folds, compute fallback column
medians and interpolate isolated missing rows.

Build from the monorepo root with contraction and fast math disabled by
the target. Select a trusted immutable library before starting extraction.

```sh
cmake -S . -B build/geometry -DWF_GEOMETRY=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/geometry --target wf_geometry
export WF_GEOMETRY_LIBRARY="$PWD/build/geometry/libwf_geometry.so"
```

The existing mesh and spiral commands and SDK functions read the same
environment variable. Leave it unset to use the NumPy reference. An invalid
path, incompatible ABI or changed binary fails explicitly. The selected
library and adapter SHA-256 digests enter mesh identities, parallel collection
bindings, native surface manifests and the spiral recipe. Resume requires
the original selection. Spiral workers verify the recipe before computing
their assigned products. Imported meshes do not run the field extractor.

## Numerical and memory limits

* The field reader retains the existing 256-cell maximum tile edge. The
  native pass iterates the caller's tile without an auxiliary cell volume.
  Invalid samples are excluded from the range and zeroed after shifting.
* An edge rounded to the wrong node or a crossing that underflows float32
  signals the same precision exception as the reference. The extractor
  subdivides the cell range or flips a single cell and calls the selected
  kernel again. Global edge coordinates retain their ZYX key order. The
  physical transform outputs XYZ.
* Rasterization visits faces, rows and angular columns in order. It discards
  triangles crossing the open cut and writes at most 65,536 accepted hits
  per call. The cursor can stop inside one face. The native loop allocates
  no arrays for rejected candidates. The adapter still retains the accepted
  hit stream, sort indices, smoothed reference and output grid for one turn.
  A full turn therefore needs memory proportional to its hits and grid.
* Ties use the nearest reference radius, then the greatest component area,
  then the first face. The isolated-row pass uses the original occupied
  mask, so a repaired row cannot extend across a longer gap.

## Remaining roles in Python

The CLI reads CT and field blocks, schedules slab and turn work, checks
resume identities, welds persistent string keys, commits SQLite transactions
and writes TIFF and NPZ products. Scikit-image's compiled Lewiner marching
cubes owns the case table and topology. Changing face order or a single
ambiguous case would change the welded mesh. NumPy and SciPy retain the
existing compiled angle projection, connected components, stable sorting,
interpolation and FFT smoothing. The exact reference radius guides fold
selection. A different FFT or trigonometric implementation can change the
chosen hit near ties. The hash-pinned renderer is unchanged. GPU flattening,
physical quality and real-volume peak memory require separate qualification.

## Verification

The dedicated tests accept the configured library or build it from the
packaged source when the variable is absent. The first command compares
both paths in one process. The second exercises the selected implementation
through the existing surface and spiral integration tests.

```sh
cd components/cli
python -m pytest -q tests/test_geometry_native.py
python -m pytest -q tests/test_tile_preparation.py tests/test_surface_mesh.py \
  tests/test_surface_mesh_regressions.py tests/test_spiral_grid.py
```

The comparisons cover gaps and missing support, exact lattice endpoints,
near-node subdivision, large level offsets, open angular cuts, a triangle
spanning multiple output blocks, fold priorities, masked seam interpolation,
mesh OBJ and every per-turn product digest for both handedness choices.
They also verify binary replacement detection and rejection of mismatched
restart attempts before database changes.
