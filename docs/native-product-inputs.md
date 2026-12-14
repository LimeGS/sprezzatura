# Prepare product inputs with the C++ API

Include `wf/product_inputs.hpp` and use the functions in `wf::flow`.
Shapes and array indices have Z, Y, X order. Coordinates and spacing
have X, Y, Z order. Distances use micrometres.

## Select Lasagna samples

Call `input_geometry(source, roi_lo, sampled_shape, stride, sampled_spacing)`.
Supply the source dimensions and the first ROI index on the original grid.
Supply the ROI shape and spacing on the sampled grid. The result adds
up to 16 samples on each side. It clips the margins to the volume and
keeps the sampling phase. Use `source_start_zyx` for the first input
index and `roi_offset_zyx` to locate the ROI in the staged volume.

Call `check_ome(attributes, selected, scale, base)` before sampling a
multiscale channel. Use the dataset path for `selected` and the scale
factor for `scale`. For example, a channel at half resolution has scale 2.
The check composes the dataset transformations before the transformations
of the multiscale group. It accepts ZYX axes in pixels or micrometres.
A conflict throws an exception. A false result means that the metadata
contains no multiscale declaration. Do not treat it as verified geometry.

## Select surfaces and layers

Pass aligned ZYX arrays to `select_levels(field, supported, phase_weights)`.
Only supported samples contribute to the circular phase and the field
range. The result includes the phase concentration. If the supported
range has no interior level at the selected phase, the function returns
the midpoint. A constant field or more than 4096 automatic levels fails.
To keep an explicit level order, supply the levels as the fourth argument.

Use `layer_offsets(thickness_um, pitch_um)` for a centered CT slab.
The function rounds the half thickness in pitch units to the nearest
integer. A tie selects the even integer. The stack includes zero and at
most 511 layers on each side.

Call `summarize_mesh(level)` once per native mesh. Faces belong to the
same component if they connect through shared edges. The summary reports
area, boundary edges, nonmanifold edges, inconsistent edge directions and
duplicate triangles. It does not finalize a historical SQLite database
or export its components.

## Read pinned historical products

Use a trusted manifest SHA-256 from the producer. Keep the local product
directory immutable for the call. These readers use memory for the arrays
they load. They do not update the source files.

- `chain_pairs(points, lag)` places endpoints along one ordered fibre.
  The default step between starts is half the lag. The separation follows
  arclength. The caller selects chains and applies grid and chord limits.
- `LongPairs(root, grid, digest)` reads a finished `PAIRS.json` and its
  four NPY arrays. It checks the grid, hashes and endpoint postings.
  `candidates(lo, hi)` returns sorted unique IDs for a conservative
  neighborhood of the requested ZYX box. Use `read(ids)` to obtain XYZ
  endpoint pairs in request order. Check actual stencil overlap before
  applying a pair.
- `open_pieces(root, digest)` verifies a historical `PIECES.json` and
  the pinned NPZ files. `piece_trace(root, name, digest)` returns node
  ticks and face cell indices for one piece. It checks cell membership
  and core face counts. These checks do not certify a SQLite mesh bundle
  or accept the separate native range schema.

Run `ctest --test-dir build -R '^workflow-product_inputs$' --output-on-failure`
to check geometry, level selection, mesh summaries, lag catalogs and
range traces. The tests include tampered files and invalid geometry.
