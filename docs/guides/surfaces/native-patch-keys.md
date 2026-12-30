# Import historical mesh levels and patch keys

Include `wf/patch_keys.hpp` and use the functions in `wf::flow`. This
adapter requires the SQLite 3 shared library at run time. Use an immutable
local export with a checkpointed database. Obtain the expected SHA-256
from the producer. Keep the input and returned descriptor unchanged.

## Read one level

1. Call `open_mesh(root, digest)`. Pin the outer `RANGE.json` for a
   continuous range or `MESH.json` for a standalone mesh. Do not open
   the inner mesh of a continuous range directly.
2. Call `read_level(source, level, max_bytes)`. Select a stored level ID.
   A continuous range uses slot zero for the entire range. That slot does
   not specify the value of the winding field.
3. Use `vertex_ids` and `face_ids` to associate the returned geometry
   with its original database rows. The face indices in `mesh` start at
   zero and refer to the returned vertex vector.

The reader checks the database hash, run binding, completion marker,
level values and counts. For a range it checks the recipe, wrapper,
state counts, vertex coordinates and face orientation. It does not replay
the producer's per-tile audit. The native reader holds numeric rows in
memory. On a 64-bit host, allow 32 bytes per vertex and 32 bytes per
face. The budget excludes SQLite pages, strings and runtime overhead.

If the read fails, select a smaller level or a larger budget. There is
no disk-backed numeric scratch mode.

## Preserve source keys

Call `iter_pairs(source, kind, ids, sink)` to read keys in ID order as
supplied by the caller. Use `PatchKeyKind::vertices` or
`PatchKeyKind::faces`. To use a key after the call, copy it in the callback. Missing IDs fail the operation.

Call `write_key_mapping(source, level, map_npz, output)` to publish a new
directory outside the source tree. It contains a copy of `map.npz`,
the original level keys in `keys.sqlite` and their hashes in
`MAPPING.json`. The projection retains keys for omitted faces.
The map must contain flat little-endian int64 arrays
`source_vertex_ids` and `source_face_ids`. The numeric NPZ reader rejects
IDs that cannot round-trip through binary64.

Call `iter_keys(output, digest, kind, sink)` with the trusted SHA-256
of `MAPPING.json`. The reader checks both files and follows map row
order, including repeated IDs. It loads one numeric ID array at a time
and streams the corresponding strings. A legacy NPZ file with only
embedded strings requires a separate conversion.

Run `ctest --test-dir build -R '^workflow-patch_keys$' --output-on-failure`
to test scalar and continuous levels, Unicode keys and sparse IDs.
The test also covers budget rejection, omitted faces, changed inputs and atomic publication.
