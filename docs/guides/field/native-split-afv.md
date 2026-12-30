# Split a fibre archive into physical tiles

Use `split-afv` to prepare a small AFV v1 archive for each region of a
scan. The command reads whole fibres. It keeps the original points in
source voxels. It does not clip or resample a curve.

## Prepare the inputs

1. Close the AFV writer. Checkpoint any pending SQLite journal before
   you copy the archive. Keep the input files unchanged during the split.
2. Examine the [AFV frame and calibration](native-afv.md). If the file
   has no embedded frame, supply a geometry file for the split.
   Use that same file for each subsequent tile import.
3. Save a recipe such as `split.json`. Relative file paths start in the
   recipe directory. Each box contains a low corner and a high corner.
   Specify both in **XYZ micrometres** in the scan frame.

   ```json
   {
     "schema": "sprezzatura-split-afv-v1",
     "afv": "fibres.afv",
     "geometry": "geometry.json",
     "margin_um": 18,
     "boxes": {
       "west": [[100, 200, 300], [199, 380, 480]],
       "east": [[199, 200, 300], [298, 380, 480]]
     }
   }
   ```

   Omit `geometry` if the archive includes the required frame. Add
   `sha256` with a trusted digest to check the input archive. The default
   margin is zero. Use a nonnegative margin to extend each face of each
   box. Tile IDs can contain up to 200 ASCII letters, digits, underscores,
   periods and hyphens. Do not use `.` or `..` as IDs.

## Run the split

Select a new directory in an existing local workspace. Provide temporary
space for a SQLite index, sorted rows and all output files. A fibre can
occur in more than one tile.

```sh
sprezzatura split-afv --config split.json --output tiles
cat tiles/SPLIT.json
```

The command scans the point blocks once to calculate a bounding box for
each fibre. It includes the fibre if its box touches or overlaps the
expanded tile on all three axes. A bounding box can intersect a tile even
when the curve does not. Use the destination grid during constraint
generation to clip the actual curve.

The example creates `west.afv`, `east.afv` and `SPLIT.json` together.
The report lists the relative path, SHA-256 and fibre, point and block
counts for each tile. A tile with no matching fibre has an empty archive.

Each archive includes updated counts and `scroll_split` metadata. The
command rebuilds the spatial index from points when the input has
`block_bounds`. It preserves fibre and block columns and copies the
metadata. It omits custom tables, triggers and views. The native reader
checks each archive before publication.

See the [C++ interface](../../../engine/include/wf/split_afv.hpp) and
[selection tests](../../../engine/tests/split_afv.cpp).
