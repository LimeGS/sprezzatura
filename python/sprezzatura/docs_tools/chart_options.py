"""Native JSON inputs for chart preparation, recovery and product export."""

from __future__ import annotations

_REQUIRED = "Required"
_HASH = "64 lowercase SHA-256 hex digits"
_MESH = "Triangular OBJ path"
_ARRAY = "NPY or Zarr array path, ZYX"
_VECTOR = "NPY or Zarr array path, ZYX × 3"
_GRID = "Number in UV units"
_OFFSET = "Integer from 0 to 999999999 pixels"


def _schema(value: str) -> tuple[str, str, str]:
    return f"`{value}`", _REQUIRED, "Use this exact version string in the input JSON."


CHART: dict[str, dict[str, tuple[str, str, str]]] = {
    "prepare-chart": {
        "schema": _schema("sprezzatura-chart-v1"),
        "mesh": (
            _MESH,
            _REQUIRED,
            "Use one connected, consistently oriented manifold in physical units. Use `split-charts` first for multiple components.",
        ),
        "sha256": (
            _HASH,
            "No supplied digest",
            "Use a trusted digest of the input OBJ to detect a different mesh before the cut.",
        ),
        "method": (
            "`cut`, `pca`, `tutte`, `mvc`, `arap`",
            _REQUIRED,
            "Use `cut` for a disk without UVs. Use `pca` for a nearly planar sheet. Use `tutte` for uniform weights or `mvc` for mean value weights on a circular boundary. Use `arap` to refine MVC for local rigidity. Check `metric_pass` after a fit.",
        ),
    },
    "split-charts": {
        "schema": _schema("sprezzatura-surface-charts-v1"),
        "mesh": (
            _MESH,
            _REQUIRED,
            "Use the full surface. Faces that share edges form components. Keep the source for the face and vertex index maps.",
        ),
        "max_faces": (
            "Positive integer, triangles per chart",
            _REQUIRED,
            "Set the largest chart that the next fit can process. Oversized components split at the median along the principal direction of face centers.",
        ),
        "max_depth": (
            "Integer from 0 to 3",
            "`3`",
            "Limit split rounds per path. Use 0 for existing components. Any final chart above the face limit causes failure.",
        ),
        "max_charts": (
            "Integer from 1 to 8",
            "`8`",
            "Include disconnected components in the budget. A split can yield more than two components. Excess charts cause failure.",
        ),
        "max_stretch": (
            "Positive finite number, dimensionless",
            "No stretch filter",
            "If you can accept face loss, use this option. Up to four LSCM rounds remove invalid faces and faces whose UV-to-world singular values differ from 1 by more than this limit. Examine the final distortion separately.",
        ),
        "min_chart_faces": (
            "Positive integer, triangles",
            "`1`",
            "Increase to discard small components before and after cuts. Either filter adds `excised_faces` and `dropped_faces` to the receipt.",
        ),
    },
    "recover-chart": {
        "schema": _schema("sprezzatura-chart-recovery-v1"),
        "source": (
            "Checkpoint directory path",
            _REQUIRED,
            "Stop the writer. Use a `symmetric_dirichlet` checkpoint with positive finite energy and 1 to 200 iterations. Keep the new output outside this directory.",
        ),
        "original": (
            "OBJ path relative to the JSON file",
            _REQUIRED,
            "Use the original file with the same digest, vertices and face order. Avoid symbolic links and `.` or `..` components.",
        ),
        "identity_sha256": (
            _HASH,
            _REQUIRED,
            "Use the trusted digest of `IDENTITY.json`. The identity must match the checkpoint record.",
        ),
        "latest_sha256": (
            _HASH,
            _REQUIRED,
            "Use the trusted digest of `LATEST.json`. The batch `CHECKPOINT.json` must agree. Use the recovered UVs as an `existing` seed in a new fit.",
        ),
    },
    "recover-tiles": {
        "schema": _schema("sprezzatura-tile-recovery-v1"),
        "levels": (
            "Array of 1 to 64 directory paths",
            _REQUIRED,
            "Use offline source levels with `map.npz` and `render`. Avoid symbolic links. Put output outside all source projects.",
        ),
        "identity_sha256": (
            _HASH,
            _REQUIRED,
            "Use the common digest of each parent `IDENTITY.json`. Use historical checked Zarr v2 CT data with sampler `vc_reader-float64-support-v1` and no TIFXYZ export.",
        ),
        "map_sha256": (
            _HASH,
            _REQUIRED,
            "Verify that every level has this digest for `map.npz`. The command copies one common map.",
        ),
        "tiles": (
            "Array of 1 to 65536 tile objects",
            _REQUIRED,
            "List completed PNG tiles with unique row and column pairs. Recovery checks file digests. It does not verify coverage or render missing pixels.",
        ),
        "tiles[].level_index": (
            "Integer from 0 to `len(levels) - 1`",
            _REQUIRED,
            "Select the source directory by position in `levels`. Use 0 for the first directory.",
        ),
        "tiles[].receipt_sha256": (
            _HASH,
            _REQUIRED,
            "Pin the tile's `TILE.json`. It must list `image.png`, `mask.png` and `mapping.npz`.",
        ),
        "tiles[].canvas": (
            "Object",
            _REQUIRED,
            "Copy the complete canvas from the receipt. It must match both `canvas` and `rendering.canvas`.",
        ),
        "tiles[].canvas.width": (
            "Positive integer, pixels",
            _REQUIRED,
            "Use the recorded number of columns in this tile.",
        ),
        "tiles[].canvas.height": (
            "Positive integer, pixels",
            _REQUIRED,
            "Use the recorded number of rows in this tile.",
        ),
        "tiles[].canvas.pitch": (
            "Positive UV units per pixel",
            _REQUIRED,
            "Use one common pixel pitch for all tiles.",
        ),
        "tiles[].canvas.global_u0": (
            _GRID,
            _REQUIRED,
            "Use the same U coordinate at column zero for all tiles.",
        ),
        "tiles[].canvas.global_v_top": (
            _GRID,
            _REQUIRED,
            "Use the same V coordinate at row zero for all tiles.",
        ),
        "tiles[].canvas.row_offset": (
            _OFFSET,
            _REQUIRED,
            "Count rows down from the top of the common grid.",
        ),
        "tiles[].canvas.column_offset": (
            _OFFSET,
            _REQUIRED,
            "Count columns from the left of the common grid.",
        ),
        "tiles[].canvas.u0": (
            _GRID,
            _REQUIRED,
            "The first tile column must start at `global_u0 + column_offset * pitch`.",
        ),
        "tiles[].canvas.v_top": (
            _GRID,
            _REQUIRED,
            "The first tile row must start at `global_v_top - row_offset * pitch`.",
        ),
    },
    "export-lasagna": {
        "schema": _schema("sprezzatura-lasagna-export-v1"),
        "chunk": (
            "Integer from 1 to 64 voxels",
            "`32`",
            "Set the cubic output chunk side. Reduce it to limit memory per tile. Larger chunks produce fewer files.",
        ),
        "origin_xyz": (
            "Three XYZ numbers in µm",
            _REQUIRED,
            "Locate voxel zero for all channels. OME metadata stores the translation in ZYX order.",
        ),
        "spacing_xyz": (
            "Three positive XYZ spacings in µm",
            _REQUIRED,
            "Use the physical pitch of the input grid. It scales normals and inversely scales tangents.",
        ),
        "density": (
            _ARRAY,
            _REQUIRED,
            "Use nonnegative density. Each axis has 1 to 2147483647 samples. Density times the scaled normal magnitude times 1000 must fit a nonnegative finite float32.",
        ),
        "normals": (
            _VECTOR,
            _REQUIRED,
            "Use physical XYZ normals on the density grid. The exporter orients the scaled vector toward positive Z and stores X and Y direction channels.",
        ),
        "support": (
            _ARRAY,
            _REQUIRED,
            "Use values from 0 to 1 on the density grid for surface presence. The exporter scales by 255 and clips to a byte.",
        ),
        "surface_phase": (
            _ARRAY,
            "No `surface_cos` channel",
            "Use normalized values from 0 to 1 on the density grid. The exporter scales by 255 and clips. It does not compute a cosine.",
        ),
        "tangents": (
            _VECTOR,
            "Required with `presence`",
            "Use XYZ fibre tangents on the density grid. Omit both fibre arrays for external fibres.",
        ),
        "presence": (
            _ARRAY,
            "Required with `tangents`",
            "Use normalized fibre presence from 0 to 1 on the density grid. The exporter scales by 255 and clips.",
        ),
    },
    "export-afv": {
        "schema": _schema("sprezzatura-export-afv-v1"),
        "source": (
            "Object",
            _REQUIRED,
            "Specify the CT frame for the entire fibre collection. Export requires SQLite with R-tree support.",
        ),
        "source.source": (
            "Nonempty source identifier",
            _REQUIRED,
            "Use the original CT identifier. The identity check removes trailing slashes and converts S3 URIs to HTTPS.",
        ),
        "source.level": (
            "Nonnegative integer",
            _REQUIRED,
            "Select the CT resolution level that matches the shape and physical calibration.",
        ),
        "source.shape": (
            "Three positive ZYX integers, voxels",
            _REQUIRED,
            "Use the selected level dimensions. They bound the converted points.",
        ),
        "source.origin_xyz": (
            "Three XYZ numbers in µm",
            _REQUIRED,
            "Locate voxel zero of the selected source level.",
        ),
        "source.spacing_xyz": (
            "Three positive XYZ spacings in µm",
            _REQUIRED,
            "Use the physical voxel size on each axis of that level.",
        ),
        "curves": (
            "Array of fibre objects",
            _REQUIRED,
            "Supply ordered points for each fibre. The exporter writes blocks of up to 256 segments and rebuilds the spatial index.",
        ),
        "curves[].id": (
            "Positive signed 64-bit integer",
            _REQUIRED,
            "Give each fibre a unique database identifier.",
        ),
        "curves[].family": (
            "`V`, `H`, `unknown`",
            _REQUIRED,
            "Use V for vertical or H for horizontal fibres. Use `unknown` to omit the manual classification tag.",
        ),
        "curves[].xyz_um": (
            "At least two XYZ triples in µm",
            _REQUIRED,
            "List points along the fibre. On each axis, `(coordinate - origin) / spacing` must be at least zero and less than the axis size.",
        ),
    },
}
