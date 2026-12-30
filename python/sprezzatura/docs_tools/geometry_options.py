"""Geometry recipes read by apps/native/geometry.cpp and wf::flow."""

from __future__ import annotations

_REQUIRED = "Required"
_POSITIVE = "Three positive ZYX integers"
_COORD = "Three nonnegative ZYX indices"
_RECEIPT = "64 lowercase SHA-256 hex digits"
_FRAME = {
    "origin_xyz": (
        "Three XYZ numbers in µm",
        _REQUIRED,
        "Locate the first grid sample in the same physical frame as the geometry.",
    ),
    "spacing_xyz": (
        "Three positive XYZ spacings in µm",
        _REQUIRED,
        "Match the physical pitch on each axis. Shape and chunk indices use the reverse order.",
    ),
}
_FIELD = (
    "Relative NPY or Zarr path, ZYX",
    _REQUIRED,
    "Use the original scalar field. Each supported sample must be finite. Keep this source unchanged.",
)
_MASK = (
    "Relative binary array path, ZYX",
    "All nodes supported",
    "Use the field shape. Set unsupported nodes to 0. Omit the key for an unmasked index. Repeat the same choice on every query.",
)
_MESH = "Relative triangular OBJ path"


def _schema(value: str) -> tuple[str, str, str]:
    return (
        f"`{value}`",
        _REQUIRED,
        "Use this exact schema string to select the recipe version.",
    )


GEOMETRY: dict[str, dict[str, tuple[str, str, str]]] = {
    "micrometre-mesh": {
        "schema": _schema("micrometre-mesh-v1"),
        "mesh": (
            _MESH,
            _REQUIRED,
            "Use vertex positions in source voxels. The conversion preserves face indices and UV coordinates.",
        ),
        "origin_xyz": (
            "Three XYZ numbers in source voxels",
            _REQUIRED,
            "Locate the first sample before unit conversion.",
        ),
        "spacing_xyz": (
            "Three positive XYZ steps in source voxels",
            _REQUIRED,
            "Supply spacing at the selected level. The command multiplies each entry by voxel_um.",
        ),
        "umbilicus": (
            "Array of XYZ triples in source voxels",
            _REQUIRED,
            "Convert the axis with the mesh. Supply an empty array if no axis exists.",
        ),
        "voxel_um": (
            "Positive µm per source voxel",
            _REQUIRED,
            "Use a common physical scale for vertices, axis, origin and spacing. Avoid applying it twice.",
        ),
    },
    "mesh-ct-chunks": {
        "schema": _schema("mesh-ct-chunks-v1"),
        "mesh": (
            _MESH,
            _REQUIRED,
            "Use a mesh in the physical CT frame to list chunks that intersect expanded triangle boxes.",
        ),
        **_FRAME,
        "shape_zyx": (
            _POSITIVE + ", each ≤2^52",
            _REQUIRED,
            "Match the selected CT array extent.",
        ),
        "chunk_zyx": (
            _POSITIVE,
            _REQUIRED,
            "Match the CT storage chunks. The output can contain at most 4000000 distinct chunk indices.",
        ),
        "margin": (
            "Nonnegative integer in voxels",
            "1",
            "Expand each triangle box on both sides. Increase for distant normal offsets or wider interpolation support.",
        ),
    },
    "choose-human-seed": {
        "schema": _schema("choose-human-seed-v1"),
        "xyz": (
            "Relative YX×3 array path",
            _REQUIRED,
            "Supply physical XYZ samples. Only finite nonnegative coordinates qualify. The closest eligible point to the region center wins. Row order then column order break ties.",
        ),
        **_FRAME,
        "shape_zyx": (
            _POSITIVE,
            _REQUIRED,
            "Use the region extent. Each selected point must be at least 16 steps from every boundary. Each axis therefore needs at least 33 samples.",
        ),
    },
    "save-cuts": {
        "schema": _schema("save-cuts-v1"),
        "mesh": (
            _MESH,
            _REQUIRED,
            "Use the source mesh before chart separation. An edge can have at most two incident faces.",
        ),
        "owners": (
            "One nonnegative integer per face",
            _REQUIRED,
            "Use OBJ face order and zero-based indices into directories. Adjacent faces with different owners define cut edges.",
        ),
        "directories": (
            "Array of strings",
            _REQUIRED,
            "Supply chart labels in owner order. The receipt stores the labels but does not open the named directories.",
        ),
    },
    "materialize-predictions": {
        "schema": _schema("materialize-predictions-v1"),
        "shape_zyx": (
            _POSITIVE + ", product ≤33554432",
            _REQUIRED,
            "Declare the complete frame. Allow memory for two channels and coverage checks.",
        ),
        "tiles": (
            "Nonempty array of objects",
            _REQUIRED,
            "Cover the entire frame exactly once. Split overlapping predictions before assembly.",
        ),
        "tiles[].offset_zyx": (
            _COORD,
            _REQUIRED,
            "Place the first sample of this tile inside the frame. Keep the full tile within its bounds.",
        ),
        "tiles[].probabilities": (
            "Relative ZYX×2 array path, values in [0, 1]",
            _REQUIRED,
            "Supply vertical then horizontal probabilities. The output stores channels first in a float32 array.",
        ),
        "tiles[].support": (
            "Relative binary ZYX array path",
            _REQUIRED,
            "Match the tile extent. A zero clears both probabilities. Unsupported samples still count toward coverage.",
        ),
    },
    "mesh-store": {
        "schema": _schema("mesh-store-v1"),
        "tiles": (
            "Nonempty array of objects",
            _REQUIRED,
            "Use tiles from one mesh level. Keep enough memory for the combined mesh.",
        ),
        "tiles[].mesh": (
            _MESH,
            _REQUIRED,
            "Use an untextured mesh without UV coordinates.",
        ),
        "tiles[].keys": (
            "One nonempty string per vertex",
            _REQUIRED,
            "Use vertex order. Each tile needs unique keys. Reuse a key across tiles only for a shared vertex with identical coordinates.",
        ),
    },
    "stream-triangles": {
        "schema": _schema("stream-triangles-v1"),
        "store": (
            "Relative directory path",
            _REQUIRED,
            "Use the store directory from mesh-store. Keep the receipt and numbered blocks together.",
        ),
        "receipt_sha256": (
            _RECEIPT,
            _REQUIRED,
            "Supply the original MESH.json digest from mesh-store. Discard all output if verification fails.",
        ),
        "batch": (
            "Integer 1–65536 triangles",
            _REQUIRED,
            "Set the maximum triangles per output file. Batches stop at block boundaries. For more than 65536 files, increase the limit.",
        ),
    },
    "build-ranges": {
        "schema": _schema("build-ranges-v1"),
        "field": _FIELD,
        "mask": _MASK,
        "chunk_zyx": (
            _POSITIVE + ", product ≤67108864",
            _REQUIRED,
            "Use smaller chunks for tighter query bounds. Keep the total chunk count at or below 22369621.",
        ),
    },
    "query-ranges": {
        "schema": _schema("query-ranges-v1"),
        "index": (
            "Relative directory path",
            _REQUIRED,
            "Use the index directory from build-ranges. Keep ranges.npy with RANGES.json.",
        ),
        "receipt_sha256": (
            _RECEIPT,
            _REQUIRED,
            "Supply the original RANGES.json digest. The query also checks the range table and source hashes.",
        ),
        "field": _FIELD,
        "mask": _MASK,
        "lower_zyx": (
            _COORD,
            _REQUIRED,
            "Start the crop here, inclusive. Each start must be below the corresponding upper bound.",
        ),
        "upper_zyx": (
            _POSITIVE,
            _REQUIRED,
            "Stop before these indices. Do not exceed the field shape. Returned extrema include entire intersecting chunks. A null result indicates no support in those chunks.",
        ),
    },
    "orient-grid": {
        "schema": _schema("grid-orientation-v1"),
        "grid": (
            "Nonempty array path with at least two axes",
            _REQUIRED,
            "Use rows then columns. Apply the same orientation to geometry, normals and masks. Extra channel axes stay in order.",
        ),
        "spiral_outward_sense": (
            "`CW` or `ACW`",
            _REQUIRED,
            "Use the calibrated outward sense. Clockwise reverses columns. Anticlockwise preserves them.",
        ),
        "z_direction_is_top_to_bottom": (
            "Boolean or null",
            "Unknown",
            "Set false for bottom-to-top scans to reverse rows. True or null preserves row order.",
        ),
        "left_handed_coordinates": (
            "Boolean or null",
            "Unknown",
            "If you know the coordinate handedness, record it here. This flag checks sense metadata and does not change the sample order.",
        ),
        "column_ranges": (
            "Array of integer pairs [a, b] with 0 ≤ a ≤ b ≤ width",
            "Empty",
            "Supply half-open intervals. Clockwise reversal maps each interval to [width−b, width−a) and reverses the list.",
        ),
    },
    "classify-predicates": {
        "schema": _schema("predicates-v1"),
        "mode": (
            "`coverage`, `orientation` or `contact`",
            _REQUIRED,
            "Choose coverage for a point and box, orientation for a face and scalar cell, or contact for a triangle pair. A code of −1 requires an exact test.",
        ),
        "rows": (
            "Array path, 1–65536 rows by 24 columns",
            _REQUIRED,
            "Follow the mode-specific column table in the predicate guide. Fill unused columns with zero. Read codes.npy in row order.",
        ),
    },
    "assemble-patches": {
        "schema": _schema("patch-assembly-v1"),
        "world_unit_um": (
            "Positive µm per world unit",
            "1",
            "Match the source scale. Use the same units for XYZ and UV. Check seam registration after assembly.",
        ),
        "charts": (
            "1–256 chart objects",
            _REQUIRED,
            "Use charts from a common source mesh. The output numbers follow this order.",
        ),
        "charts[].mesh": (
            "Triangular OBJ path",
            _REQUIRED,
            "Supply a chart with one UV pair per vertex. Coordinates must match across shared seams.",
        ),
        "charts[].source_ids": (
            "One nonnegative integer per vertex",
            _REQUIRED,
            "Use original vertex IDs in local OBJ order. Distinct endpoints of an edge need distinct identifiers.",
        ),
    },
    "scroll site": {
        "schema": _schema("scroll-site-v1"),
        "renders": (
            "Render root directory path",
            _REQUIRED,
            "Keep each LEVEL.json with its component directories and PNG tiles. At least one component must have a render. Keep output separate.",
        ),
        "title": (
            "String",
            _REQUIRED,
            "Identify the scan and revision in the local viewer. Avoid private paths or credentials.",
        ),
    },
}
