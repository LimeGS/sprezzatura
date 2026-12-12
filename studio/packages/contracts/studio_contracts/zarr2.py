"""Portable Zarr v2 region reader used for bounded previews.

Absent chunks are reported as missing, never silently treated as measured air.
Only the requested region is decoded, so a preview can never stream a whole CT
volume into the API process.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


class ZarrError(ValueError):
    pass


@dataclass(frozen=True)
class ArrayMeta:
    shape: tuple[int, ...]
    chunks: tuple[int, ...]
    dtype: str
    compressor: Any
    filters: Any
    fill_value: Any
    order: str
    separator: str


def read_meta(path: Path) -> ArrayMeta:
    payload = json.loads((path / ".zarray").read_text())
    if payload.get("zarr_format", 2) != 2:
        raise ZarrError("only portable Zarr v2 arrays are supported")
    shape = tuple(int(v) for v in payload["shape"])
    chunks = tuple(int(v) for v in payload["chunks"])
    if len(shape) != len(chunks) or len(shape) not in (2, 3):
        raise ZarrError("array must be 2D or 3D with matching chunk rank")
    if any(c <= 0 for c in chunks):
        raise ZarrError("chunk sizes must be positive")
    return ArrayMeta(
        shape=shape,
        chunks=chunks,
        dtype=payload["dtype"],
        compressor=payload.get("compressor"),
        filters=payload.get("filters"),
        fill_value=payload.get("fill_value", 0),
        order=payload.get("order", "C"),
        separator=payload.get("dimension_separator", "."),
    )


def _codec(compressor: Any):
    if not compressor:
        return None
    from numcodecs import get_codec

    return get_codec(compressor)


def _chunk_path(root: Path, key: tuple[int, ...], separator: str) -> Path:
    if separator == "/":
        return root.joinpath(*[str(item) for item in key])
    return root / ".".join(str(item) for item in key)


def read_region(
    root: Path, start: tuple[int, ...], stop: tuple[int, ...], *, level: str = "0"
) -> tuple[np.ndarray, np.ndarray]:
    """Return (values, present) for a half-open region of one level."""

    directory = Path(root) / level
    meta = read_meta(directory)
    if len(start) != len(meta.shape) or len(stop) != len(meta.shape):
        raise ZarrError("region rank differs from array rank")
    if (
        any(lo < 0 for lo in start)
        or any(hi > size for hi, size in zip(stop, meta.shape))
        or any(lo >= hi for lo, hi in zip(start, stop))
    ):
        raise ZarrError("region must be a non-empty half-open box inside the array")
    shape = tuple(hi - lo for lo, hi in zip(start, stop))
    dtype = np.dtype(meta.dtype)
    if dtype.hasobject:
        raise ZarrError("object arrays are not previewable")
    values = np.full(shape, meta.fill_value if meta.fill_value is not None else 0, dtype=dtype)
    present = np.zeros(shape, dtype=bool)
    codec = _codec(meta.compressor)
    for index in np.ndindex(*(int(np.ceil(size / chunk)) for size, chunk in zip(meta.shape, meta.chunks))):
        chunk_start = tuple(i * c for i, c in zip(index, meta.chunks))
        chunk_stop = tuple(min(s, c * (i + 1)) for s, c, i in zip(meta.shape, meta.chunks, index))
        overlap_start = tuple(max(chunk_start[a], start[a]) for a in range(len(start)))
        overlap_stop = tuple(min(chunk_stop[a], stop[a]) for a in range(len(stop)))
        if any(lo >= hi for lo, hi in zip(overlap_start, overlap_stop)):
            continue
        chunk_path = _chunk_path(directory, index, meta.separator)
        if not chunk_path.is_file():
            continue
        raw = np.frombuffer(chunk_path.read_bytes(), dtype=np.uint8)
        data = codec.decode(raw) if codec is not None else raw
        chunk = np.frombuffer(data, dtype=dtype)
        chunk_shape = tuple(s - c for s, c in zip(chunk_stop, chunk_start))
        chunk = chunk.reshape(chunk_shape, order=meta.order)
        source_slice = tuple(
            slice(overlap_start[a] - chunk_start[a], overlap_stop[a] - chunk_start[a]) for a in range(len(start))
        )
        target_slice = tuple(slice(overlap_start[a] - start[a], overlap_stop[a] - start[a]) for a in range(len(start)))
        values[target_slice] = chunk[source_slice]
        present[target_slice] = True
    return values, present


def levels(root: Path) -> list[str]:
    return sorted(
        (item.name for item in Path(root).iterdir() if item.is_dir() and (item / ".zarray").is_file()),
        key=lambda name: (len(name), name),
    )


PLANE_AXES = {"xy": (0, 1, 2), "xz": (1, 0, 2), "yz": (2, 0, 1)}


def plane_region(
    shape: tuple[int, ...], plane: str, index: int, window: tuple[int, int, int, int]
) -> tuple[tuple[int, int, int], tuple[int, int, int], int]:
    """Map a rendered-plane window to a half-open ZYX region.

    Windows are ``[row0, row1, col0, col1]`` of the displayed image:
    xy renders Y/X at a Z index, xz renders Z/X at a Y index and yz renders
    Z/Y at an X index.  The returned axis is the one collapsed by the slice.
    """

    if plane not in PLANE_AXES:
        raise ZarrError("plane must be xy, xz or yz")
    if len(shape) != 3:
        raise ZarrError("tiles require a 3D ZYX array")
    index_axis, row_axis, col_axis = PLANE_AXES[plane]
    row0, row1, col0, col1 = (int(value) for value in window)
    if not (0 <= index < shape[index_axis]):
        raise ZarrError("plane index is outside the array")
    if not (0 <= row0 < row1 <= shape[row_axis] and 0 <= col0 < col1 <= shape[col_axis]):
        raise ZarrError("window must be a non-empty half-open box inside the plane")
    start = [0, 0, 0]
    stop = [0, 0, 0]
    start[index_axis], stop[index_axis] = index, index + 1
    start[row_axis], stop[row_axis] = row0, row1
    start[col_axis], stop[col_axis] = col0, col1
    return tuple(start), tuple(stop), index_axis


def plane_to_png(
    values: np.ndarray,
    present: np.ndarray,
    *,
    vmin: float | None = None,
    vmax: float | None = None,
) -> tuple[bytes, dict]:
    """Render a 2D scalar plane. Missing chunks stay visibly marked."""

    from PIL import Image

    array = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(array) & present
    if vmin is None or vmax is None:
        if finite.any():
            low = float(np.percentile(array[finite], 1))
            high = float(np.percentile(array[finite], 99))
        else:
            low, high = 0.0, 1.0
        vmin = low if vmin is None else vmin
        vmax = high if vmax is None else vmax
    if high := (vmax - vmin):
        scaled = np.clip((array - vmin) / high, 0.0, 1.0)
    else:
        scaled = np.zeros_like(array)
    grey = (scaled * 255).astype(np.uint8)
    rgb = np.stack([grey, grey, grey], axis=-1)
    rgb[~present] = np.array([180, 40, 40], dtype=np.uint8)
    image = Image.fromarray(rgb, mode="RGB")
    import io

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue(), {"vmin": vmin, "vmax": vmax, "missing": bool((~present).any())}
