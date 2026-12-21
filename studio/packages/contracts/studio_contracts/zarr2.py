"""Portable Zarr v2 region reader used for bounded previews.

Absent chunks are reported as missing, never silently treated as measured air.
Only the requested region is decoded, so a preview can never stream a whole CT
volume into the API process.
"""

from __future__ import annotations

import ctypes as ct
import json
import math
import re
import sys
import zlib
from dataclasses import dataclass
from functools import cache
from itertools import product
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
    def number(token: str) -> int | float:
        if len(token) > 256:
            raise ZarrError("oversized Zarr metadata number")
        value = float(token)
        if not math.isfinite(value) or (value == 0 and re.search("[1-9]", token.lower().partition("e")[0])):
            raise ZarrError("invalid Zarr metadata number")
        return int(token) if token.removeprefix("-").isdigit() else value

    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ZarrError("duplicate key in Zarr metadata")
        return obj

    other = path / "zarr.json"
    metadata = path / ".zarray"
    if other.exists() or other.is_symlink() or metadata.resolve() != metadata.absolute() or not metadata.is_file():
        raise ZarrError("expected a single local Zarr v2 array")
    with metadata.open("rb") as stream:
        raw = stream.read((1 << 20) + 1)
    if len(raw) > 1 << 20:
        raise ZarrError("Zarr metadata exceeds 1 MiB")
    payload = json.loads(
        raw.decode("utf-8"), object_pairs_hook=unique, parse_constant=number, parse_float=number, parse_int=number
    )
    if not isinstance(payload, dict) or type(payload.get("zarr_format")) is not int or payload["zarr_format"] != 2:
        raise ZarrError("only portable Zarr v2 arrays are supported")
    if not {"order", "filters", "compressor"} <= payload.keys():
        raise ZarrError("missing Zarr layout or codec metadata")
    if not all(isinstance(payload.get(k), list) for k in ("shape", "chunks")) or not isinstance(
        payload.get("dtype"), str
    ):
        raise ZarrError("invalid Zarr shape, chunks or dtype")
    shape = tuple(payload["shape"])
    chunks = tuple(payload["chunks"])
    if len(shape) != len(chunks) or len(shape) not in (2, 3):
        raise ZarrError("array must be 2D or 3D with matching chunk rank")
    if any(type(c) is not int or not 0 < c <= 1 << 52 for c in shape + chunks):
        raise ZarrError("invalid Zarr dimension")
    if not re.fullmatch(r"\|?\?|[<>|]?[biu]1|[<>]?[iuf][248]", payload["dtype"]):
        raise ZarrError("unsupported Zarr dtype")
    if payload["order"] not in ("C", "F") or payload.get("dimension_separator", ".") not in (".", "/"):
        raise ZarrError("unsupported Zarr layout")
    return ArrayMeta(
        shape=shape,
        chunks=chunks,
        dtype=payload["dtype"],
        compressor=payload["compressor"],
        filters=payload["filters"],
        fill_value=payload.get("fill_value", 0),
        order=payload["order"],
        separator=payload.get("dimension_separator", "."),
    )


def _decoders(meta: ArrayMeta, dtype: np.dtype, size: int):
    """Match the length-preserving filter order in arrays_zarr.cpp."""
    from numcodecs import get_codec

    filters = [] if meta.filters is None else meta.filters
    if not isinstance(filters, list) or not all(isinstance(f, dict) for f in filters):
        raise ZarrError("invalid Zarr filters")
    ids = [f.get("id") for f in filters]
    if ids not in ([], ["delta"], ["shuffle"], ["delta", "shuffle"]):
        raise ZarrError("unsupported Zarr filters")
    for f in filters:
        if f["id"] == "delta":
            aliases = [dtype.str]
            if dtype.itemsize == 1:
                aliases.extend(prefix + dtype.str[1:] for prefix in ("<", ">", ""))
            elif dtype.str.startswith("<"):
                aliases.append(dtype.str[1:])
            if (
                dtype.kind not in "iu"
                or f.get("dtype") not in aliases
                or f.get("astype", dtype.str) not in aliases
                or f.keys() - {"id", "dtype", "astype"}
            ):
                raise ZarrError("unsupported Zarr delta filter")
        else:
            width = f.get("elementsize", 4)
            if type(width) is not int or not 1 <= width <= 8 or size % width or f.keys() - {"id", "elementsize"}:
                raise ZarrError("unsupported Zarr shuffle filter")
    chain = list(filters)
    if meta.compressor is not None:
        if not isinstance(meta.compressor, dict) or meta.compressor.get("id") not in (
            "blosc",
            "gzip",
            "lz4",
            "zlib",
            "zstd",
        ):
            raise ZarrError("unsupported Zarr compressor")
        chain.append(meta.compressor)
    try:
        return [get_codec(config) for config in reversed(chain)]
    except (TypeError, ValueError, KeyError) as exc:
        raise ZarrError("invalid Zarr codec configuration") from exc


@cache
def _zstd():
    lib = ct.CDLL("libzstd.1.dylib" if sys.platform == "darwin" else "libzstd.so.1")
    lib.ZSTD_findFrameCompressedSize.argtypes = (ct.c_char_p, ct.c_size_t)
    lib.ZSTD_findFrameCompressedSize.restype = ct.c_size_t
    lib.ZSTD_decompress.argtypes = (ct.c_void_p, ct.c_size_t, ct.c_char_p, ct.c_size_t)
    lib.ZSTD_decompress.restype = ct.c_size_t
    return lib


def _decode(codec, data, size: int):
    # Bound expansion before the codec allocates its output.
    name = codec.codec_id
    if name in ("gzip", "zlib"):
        stream = zlib.decompressobj(31 if name == "gzip" else 15)
        raw = stream.decompress(data, size + 1)
        if not stream.eof or stream.unused_data:
            raise ZarrError("invalid compressed stream")
        return raw
    if name == "blosc":
        if len(data) < 16 or int.from_bytes(data[12:16], "little") != len(data):
            raise ZarrError("invalid Blosc frame")
        length = int.from_bytes(data[4:8], "little")
    elif name == "lz4":
        length = int.from_bytes(data[:4], "little")
    elif name == "zstd":
        # Match arrays_zarr.cpp even when the frame omits its decoded size.
        lib = _zstd()
        if lib.ZSTD_findFrameCompressedSize(data, len(data)) != len(data):
            raise ZarrError("invalid Zstandard frame")
        raw = np.empty(size, dtype=np.uint8)
        if lib.ZSTD_decompress(raw.ctypes.data, size, data, len(data)) != size:
            raise ZarrError("invalid Zstandard payload")
        return raw
    else:
        return codec.decode(data)
    if length != size:
        raise ZarrError("wrong compressed chunk extent")
    return codec.decode(data)


def _chunk_path(root: Path, key: tuple[int, ...], separator: str) -> Path:
    if separator == "/":
        return root.joinpath(*[str(item) for item in key])
    return root / ".".join(str(item) for item in key)


def _indices(meta, start, stop):
    return product(*(range(lo // c, (hi - 1) // c + 1) for lo, hi, c in zip(start, stop, meta.chunks)))


def region_version(directory: Path, meta: ArrayMeta, start, stop) -> tuple:
    """Include changed, added and removed chunks in the preview cache key."""
    versions = []
    for index in _indices(meta, start, stop):
        path = _chunk_path(directory, index, meta.separator)
        if path.resolve() != path.absolute():
            raise ZarrError("invalid Zarr chunk path")
        try:
            info = path.stat()
        except FileNotFoundError:
            versions.append(None)
        except OSError as exc:
            raise ZarrError("invalid Zarr chunk path") from exc
        else:
            versions.append((info.st_dev, info.st_ino, info.st_ctime_ns, info.st_mtime_ns, info.st_size))
    return tuple(versions)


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
    size = math.prod(meta.chunks) * dtype.itemsize
    if size > 256 << 20:
        raise ZarrError("Zarr chunk exceeds 256 MiB")
    decoders = _decoders(meta, dtype, size)
    values = np.full(shape, meta.fill_value if meta.fill_value is not None else 0, dtype=dtype)
    present = np.zeros(shape, dtype=bool)
    for index in _indices(meta, start, stop):
        chunk_start = tuple(i * c for i, c in zip(index, meta.chunks))
        chunk_stop = tuple(min(s, c * (i + 1)) for s, c, i in zip(meta.shape, meta.chunks, index))
        overlap_start = tuple(max(chunk_start[a], start[a]) for a in range(len(start)))
        overlap_stop = tuple(min(chunk_stop[a], stop[a]) for a in range(len(stop)))
        if any(lo >= hi for lo, hi in zip(overlap_start, overlap_stop)):
            continue
        chunk_path = _chunk_path(directory, index, meta.separator)
        if chunk_path.resolve() != chunk_path.absolute():
            raise ZarrError("invalid Zarr chunk path")
        try:
            info = chunk_path.stat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise ZarrError("invalid Zarr chunk path") from exc
        if not chunk_path.is_file() or info.st_size > 257 << 20:
            raise ZarrError("invalid Zarr chunk")
        data = chunk_path.read_bytes()
        for decoder in decoders:
            try:
                data = _decode(decoder, data, size)
            except Exception as exc:
                raise ZarrError("invalid encoded Zarr chunk") from exc
            if memoryview(data).nbytes != size:
                raise ZarrError("wrong decoded Zarr chunk length")
        if memoryview(data).nbytes != size:
            raise ZarrError("expected a full padded Zarr chunk")
        chunk = np.frombuffer(data, dtype=dtype).reshape(meta.chunks, order=meta.order)
        source_slice = tuple(
            slice(overlap_start[a] - chunk_start[a], overlap_stop[a] - chunk_start[a]) for a in range(len(start))
        )
        target_slice = tuple(slice(overlap_start[a] - start[a], overlap_stop[a] - start[a]) for a in range(len(start)))
        selected = chunk[source_slice]
        if dtype.kind == "b" and (selected.view(np.uint8) > 1).any():
            raise ZarrError("invalid boolean array element")
        if dtype.kind in "iu" and dtype.itemsize == 8:
            with np.errstate(invalid="ignore"):
                if not np.array_equal(selected, selected.astype(np.float64).astype(dtype)):
                    raise ZarrError("array integer loses precision in binary64")
        values[target_slice] = selected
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
