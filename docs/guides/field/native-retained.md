# Verify retained AFV imports and read raw Qual curves

Use the [retained data API](../../../engine/include/wf/retained.hpp) on a
private local snapshot. Stop all writers and checkpoint each SQLite
database before you copy the files. Keep the files unchanged until the
call returns. The two functions read the initial files. They do not change the
historical run.

## Verify an imported AFV

Call `validate_retained(run, config, base)` with the historical run
directory and the parsed import configuration. Relative source paths
start at `base`. The function checks the AFV identity, input counts,
block continuity, coordinate frame and map digest. Supply a local
`fibres` path.

If the archive lacks a frame, supply `fibres_geometry`
as a local descriptor file or an inline object. Inline descriptors
require matching compact sorted JSON bytes. Use a local descriptor
file to avoid differences in number or Unicode formatting.

| Return value | Interpretation |
| --- | --- |
| `RetainedStatus::absent` | The run has no `fibres/IMPORT.json`. |
| `RetainedStatus::importing` | The import binding agrees with the prepared run. No final receipt exists. |
| `RetainedStatus::complete` | The final receipt also matches the binding and the retained SQLite file digest. |

The call throws on a mismatch. It checks local recipe source pins.
An offline recipe can use its frozen declarations for remote inputs.
The call does not fetch remote files or certify scientific accuracy.

## Query a raw curve journal

Call `journal_curves(database, identity, family, lo_zyx, hi_zyx)`.
Supply the original journal identity and Qual family 1 or 2. Use finite,
increasing bounds in ZYX order. The function verifies both families,
including commits for empty seeds, checksums of raw points and tangents,
spatial bounds and the progress cursor.

The result includes the next seed and the selected curves in database
ID order. Bounding boxes that touch the query are included. The points
and tangents keep their original XYZ order. Each curve is complete.
Before you update coverage, examine the individual points.

The default result budget is 4,194,304 points. Pass a different
`max_points` to change the limit. The reader limits each SQLite row to
64 MiB and requires the SQLite R-tree module. The call throws instead
of returning a partial selection.

See the [native tests](../../../engine/tests/retained.cpp) for examples.
