"""Portable Zarr v2 and Zarr v3 region reader used for bounded previews.

Absent chunks are reported as missing, never silently treated as measured air.
Only the requested region is decoded, so a preview can never stream a whole CT
volume into the API process. Mixed directories containing both ``.zarray`` and
``zarr.json`` are refused.
"""

from __future__ import annotations

import contextlib
import ctypes as ct
import json
import math
import re
import sys
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from functools import cache
from itertools import product
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

try:
    from google_crc32c import value as _native_crc32c
except ImportError:  # pragma: no cover
    _native_crc32c = None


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
    zarr_format: int = 2
    prefix_c: bool = False
    v3_codecs: tuple[dict[str, Any], ...] = ()
    shard_shape: tuple[int, ...] | None = None
    shard_index_location: str = "end"
    shard_index_crc32c: bool = False


_V3_DTYPES = {
    "bool": "|b1",
    "int8": "|i1",
    "uint8": "|u1",
    "int16": "<i2",
    "uint16": "<u2",
    "int32": "<i4",
    "uint32": "<u4",
    "int64": "<i8",
    "uint64": "<u8",
    "float32": "<f4",
    "float64": "<f8",
}


def _build_crc32c_table() -> tuple[int, ...]:
    table: list[int] = []
    for i in range(256):
        crc = i
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 if (crc & 1) else 0)
        table.append(crc)
    return tuple(table)


_CRC32C_TABLE = _build_crc32c_table()


def _crc32c_table(data: bytes) -> int:
    crc = 0xFFFFFFFF
    table = _CRC32C_TABLE
    for b in data:
        crc = table[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return (~crc) & 0xFFFFFFFF


def _crc32c(data: bytes) -> int:
    if _native_crc32c is not None:
        return int(_native_crc32c(data)) & 0xFFFFFFFF
    return _crc32c_table(data)


def _read_v3_meta(payload: dict[str, Any]) -> ArrayMeta:
    if type(payload.get("zarr_format")) is not int or payload["zarr_format"] != 3:
        raise ZarrError("expected Zarr v3 array metadata")
    if payload.get("node_type") != "array":
        raise ZarrError("expected Zarr v3 array node")
    shape_raw = payload.get("shape")
    grid = payload.get("chunk_grid")
    if (
        not isinstance(shape_raw, list)
        or not isinstance(grid, dict)
        or grid.get("name") != "regular"
        or not isinstance(grid.get("configuration"), dict)
        or not isinstance(grid["configuration"].get("chunk_shape"), list)
    ):
        raise ZarrError("invalid Zarr v3 shape or chunk_grid")
    shape = tuple(shape_raw)
    outer_chunks = tuple(grid["configuration"]["chunk_shape"])
    if len(shape) != len(outer_chunks) or len(shape) not in (2, 3):
        raise ZarrError("array must be 2D or 3D with matching chunk rank")
    if any(type(c) is not int or not 0 < c <= 1 << 52 for c in shape + outer_chunks):
        raise ZarrError("invalid Zarr v3 dimension")
    dtype_name = payload.get("data_type")
    if not isinstance(dtype_name, str) or dtype_name not in _V3_DTYPES:
        raise ZarrError("unsupported Zarr v3 data_type")
    dtype_str = _V3_DTYPES[dtype_name]

    enc = payload.get("chunk_key_encoding")
    if not isinstance(enc, dict) or enc.get("name") not in ("default", "v2"):
        raise ZarrError("unsupported Zarr v3 chunk_key_encoding")
    prefix_c = enc["name"] == "default"
    cfg = enc.get("configuration") or {}
    if not isinstance(cfg, dict):
        raise ZarrError("invalid Zarr v3 chunk_key_encoding configuration")
    separator = cfg.get("separator", "/" if prefix_c else ".")
    if separator not in ("/", "."):
        raise ZarrError("unsupported Zarr v3 separator")

    codecs = payload.get("codecs")
    if not isinstance(codecs, list) or not codecs or not all(isinstance(c, dict) for c in codecs):
        raise ZarrError("invalid Zarr v3 codecs")

    shard_shape: tuple[int, ...] | None = None
    shard_index_location = "end"
    shard_index_crc32c = False
    chunks = outer_chunks
    effective_codecs = codecs

    if len(codecs) == 1 and codecs[0].get("name") == "sharding_indexed":
        scfg = codecs[0].get("configuration")
        if not isinstance(scfg, dict) or not isinstance(scfg.get("chunk_shape"), list):
            raise ZarrError("invalid Zarr v3 sharding_indexed configuration")
        inner = tuple(scfg["chunk_shape"])
        if len(inner) != len(outer_chunks) or any(
            type(c) is not int or not 0 < c <= 1 << 52 for c in inner
        ):
            raise ZarrError("invalid Zarr v3 inner chunk_shape")
        total_inner = 1
        for o, i in zip(outer_chunks, inner):
            if o < i or o % i != 0:
                raise ZarrError("Zarr v3 shard_shape must be a multiple of inner chunk_shape")
            total_inner *= o // i
        if total_inner > 65536:
            raise ZarrError("Zarr v3 shard has too many inner chunks")
        iloc = scfg.get("index_location", "end")
        if iloc not in ("end", "start"):
            raise ZarrError("unsupported Zarr v3 index_location")
        icodecs = scfg.get("index_codecs")
        if (
            not isinstance(icodecs, list)
            or not 1 <= len(icodecs) <= 2
            or icodecs[0].get("name") != "bytes"
            or (icodecs[0].get("configuration") or {}).get("endian", "little") != "little"
        ):
            raise ZarrError("unsupported Zarr v3 sharding_indexed index_codecs")
        if len(icodecs) == 2:
            if icodecs[1].get("name") != "crc32c":
                raise ZarrError("unsupported Zarr v3 sharding_indexed index checksum")
            shard_index_crc32c = True
        inner_codecs = scfg.get("codecs")
        if not isinstance(inner_codecs, list) or not inner_codecs:
            raise ZarrError("invalid Zarr v3 inner codecs")
        shard_shape = outer_chunks
        shard_index_location = iloc
        chunks = inner
        effective_codecs = inner_codecs

    order = "C"
    for codec in effective_codecs:
        cname = codec.get("name")
        ccfg = codec.get("configuration") or {}
        if cname == "bytes":
            endian = ccfg.get("endian", "little")
            if endian not in ("little", "big"):
                raise ZarrError("unsupported Zarr v3 bytes endianness")
            if dtype_str[0] in "<>":
                dtype_str = ("<" if endian == "little" else ">") + dtype_str[1:]
        elif cname == "transpose":
            perm = ccfg.get("order")
            if perm == list(range(len(shape))):
                order = "C"
            elif perm == list(reversed(range(len(shape)))):
                order = "F"
            else:
                raise ZarrError("unsupported Zarr v3 transpose order")
        elif cname not in ("gzip", "zstd", "blosc", "crc32c"):
            raise ZarrError(f"unsupported Zarr v3 codec: {cname}")

    fill = payload.get("fill_value", 0)
    if isinstance(fill, str) and fill in ("NaN", "Infinity", "-Infinity"):
        fill = float(fill)
    return ArrayMeta(
        shape=shape,
        chunks=chunks,
        dtype=dtype_str,
        compressor=None,
        filters=None,
        fill_value=fill,
        order=order,
        separator=separator,
        zarr_format=3,
        prefix_c=prefix_c,
        v3_codecs=tuple(effective_codecs),
        shard_shape=shard_shape,
        shard_index_location=shard_index_location,
        shard_index_crc32c=shard_index_crc32c,
    )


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

    v3_meta = path / "zarr.json"
    v2_meta = path / ".zarray"
    has_v3 = v3_meta.exists() or v3_meta.is_symlink()
    has_v2 = v2_meta.exists() or v2_meta.is_symlink()
    if has_v2 and has_v3:
        raise ZarrError("ambiguous directory containing both .zarray and zarr.json")
    if not has_v2 and not has_v3:
        raise ZarrError("expected a single local Zarr v2 or v3 array")
    metadata = v3_meta if has_v3 else v2_meta
    if metadata.resolve() != metadata.absolute() or not metadata.is_file():
        raise ZarrError("expected a single local Zarr array metadata file")
    with metadata.open("rb") as stream:
        raw = stream.read((1 << 20) + 1)
    if len(raw) > 1 << 20:
        raise ZarrError("Zarr metadata exceeds 1 MiB")
    payload = json.loads(
        raw.decode("utf-8"), object_pairs_hook=unique, parse_constant=number, parse_float=number, parse_int=number
    )
    if not isinstance(payload, dict):
        raise ZarrError("expected a JSON object for Zarr metadata")
    if has_v3:
        return _read_v3_meta(payload)
    if type(payload.get("zarr_format")) is not int or payload["zarr_format"] != 2:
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
        zarr_format=2,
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


def _decode_v3(codecs: tuple[dict[str, Any], ...], data: bytes, size: int) -> bytes | np.ndarray:
    from numcodecs import get_codec

    buf: Any = data
    for codec in reversed(codecs):
        name = codec.get("name")
        if name in ("bytes", "transpose"):
            continue
        if name == "crc32c":
            raw = bytes(buf)
            if len(raw) < 4:
                raise ZarrError("truncated Zarr v3 crc32c payload")
            stored = int.from_bytes(raw[-4:], "little")
            if _crc32c(raw[:-4]) != stored:
                raise ZarrError("Zarr v3 crc32c checksum mismatch")
            buf = raw[:-4]
        elif name == "gzip":
            stream = zlib.decompressobj(31)
            raw = stream.decompress(buf, size + 1)
            if not stream.eof or stream.unused_data:
                raise ZarrError("invalid Zarr v3 gzip stream")
            buf = raw
        elif name == "zstd":
            raw_in = bytes(buf)
            lib = _zstd()
            if lib.ZSTD_findFrameCompressedSize(raw_in, len(raw_in)) != len(raw_in):
                raise ZarrError("invalid Zarr v3 zstd frame")
            out = np.empty(size, dtype=np.uint8)
            if lib.ZSTD_decompress(out.ctypes.data, size, raw_in, len(raw_in)) != size:
                raise ZarrError("invalid Zarr v3 zstd payload")
            buf = out
        elif name == "blosc":
            raw_in = bytes(buf)
            if len(raw_in) < 16 or int.from_bytes(raw_in[12:16], "little") != len(raw_in):
                raise ZarrError("invalid Zarr v3 blosc frame")
            if int.from_bytes(raw_in[4:8], "little") != size:
                raise ZarrError("wrong Zarr v3 blosc chunk extent")
            buf = get_codec({"id": "blosc"}).decode(raw_in)
        else:
            raise ZarrError(f"unsupported Zarr v3 codec: {name}")
    return buf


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


def _chunk_path(root: Path, key: tuple[int, ...], separator: str, *, prefix_c: bool = False) -> Path:
    parts = (["c"] if prefix_c else []) + [str(item) for item in key]
    if separator == "/":
        return root.joinpath(*parts)
    return root / ".".join(parts)


def _indices(meta: ArrayMeta, start, stop):
    return product(*(range(lo // c, (hi - 1) // c + 1) for lo, hi, c in zip(start, stop, meta.chunks)))


def _shard_coords(meta: ArrayMeta, index: tuple[int, ...]) -> tuple[tuple[int, ...], int]:
    assert meta.shard_shape is not None
    per_shard = tuple(s // c for s, c in zip(meta.shard_shape, meta.chunks))
    shard_idx = tuple(i // p for i, p in zip(index, per_shard))
    local_idx = tuple(i % p for i, p in zip(index, per_shard))
    flat = 0
    for loc, dim in zip(local_idx, per_shard):
        flat = flat * dim + loc
    return shard_idx, flat


_MAX_OPEN_SHARDS = 64


@dataclass
class _CachedShard:
    path: Path
    fh: BinaryIO | None
    size: int
    raw_idx: bytes


class _ShardCache:
    """Request-scoped cache of verified shard indexes and open file handles."""

    def __init__(self, max_open: int | None = None) -> None:
        self._entries: dict[tuple[int, ...], _CachedShard | None] = {}
        self._open_order: OrderedDict[tuple[int, ...], _CachedShard] = OrderedDict()
        self._max_open = max(1, _MAX_OPEN_SHARDS if max_open is None else max_open)
        self._stack = contextlib.ExitStack()

    def __enter__(self) -> _ShardCache:
        self._stack.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            self._stack.__exit__(exc_type, exc, tb)
        finally:
            for entry in self._open_order.values():
                entry.fh = None
            self._open_order.clear()
            self._entries.clear()

    def _evict_if_needed(self) -> None:
        while len(self._open_order) >= self._max_open:
            _, oldest = self._open_order.popitem(last=False)
            if oldest.fh is not None:
                oldest.fh.close()
                oldest.fh = None

    def open_handle(self, shard_idx: tuple[int, ...], entry: _CachedShard) -> BinaryIO:
        if entry.fh is not None:
            self._open_order.move_to_end(shard_idx)
            return entry.fh
        if entry.path.resolve() != entry.path.absolute():
            raise ZarrError("invalid Zarr shard path")
        self._evict_if_needed()
        fh = self._stack.enter_context(entry.path.open("rb"))
        entry.fh = fh
        self._open_order[shard_idx] = entry
        return fh


def _read_shard_index(fh: BinaryIO, file_size: int, idx_bytes: int, meta: ArrayMeta) -> bytes:
    idx_offset = (file_size - idx_bytes) if meta.shard_index_location == "end" else 0
    fh.seek(idx_offset)
    raw_idx = fh.read(idx_bytes)
    if len(raw_idx) != idx_bytes:
        raise ZarrError("truncated Zarr shard index")
    if meta.shard_index_crc32c:
        stored = int.from_bytes(raw_idx[-4:], "little")
        if _crc32c(raw_idx[:-4]) != stored:
            raise ZarrError("Zarr shard index crc32c mismatch")
    return raw_idx


def _read_shard_entry(fh: BinaryIO, file_size: int, raw_idx: bytes, flat: int) -> bytes | None:
    entry_off = flat * 16
    off = int.from_bytes(raw_idx[entry_off : entry_off + 8], "little")
    nbytes = int.from_bytes(raw_idx[entry_off + 8 : entry_off + 16], "little")
    sentinel = (1 << 64) - 1
    if off == sentinel and nbytes == sentinel:
        return None
    if nbytes > (257 << 20) or off + nbytes > file_size:
        raise ZarrError("invalid Zarr shard entry bounds")
    fh.seek(off)
    payload = fh.read(nbytes)
    if len(payload) != nbytes:
        raise ZarrError("truncated Zarr shard chunk")
    return payload


def _read_sharded_chunk(
    directory: Path,
    meta: ArrayMeta,
    index: tuple[int, ...],
    *,
    shard_cache: _ShardCache | None = None,
) -> bytes | None:
    assert meta.shard_shape is not None
    per_shard = tuple(s // c for s, c in zip(meta.shard_shape, meta.chunks))
    total_inner = math.prod(per_shard)
    idx_bytes = total_inner * 16 + (4 if meta.shard_index_crc32c else 0)
    shard_idx, flat = _shard_coords(meta, index)
    if shard_cache is not None and shard_idx in shard_cache._entries:
        cached = shard_cache._entries[shard_idx]
        if cached is None:
            return None
        fh = shard_cache.open_handle(shard_idx, cached)
        return _read_shard_entry(fh, cached.size, cached.raw_idx, flat)
    shard_path = _chunk_path(directory, shard_idx, meta.separator, prefix_c=meta.prefix_c)
    if shard_path.resolve() != shard_path.absolute():
        raise ZarrError("invalid Zarr shard path")
    try:
        info = shard_path.stat()
    except FileNotFoundError:
        if shard_cache is not None:
            shard_cache._entries[shard_idx] = None
        return None
    except OSError as exc:
        raise ZarrError("invalid Zarr shard path") from exc
    if not shard_path.is_file() or info.st_size < idx_bytes:
        raise ZarrError("invalid Zarr shard")
    if shard_cache is None:
        with shard_path.open("rb") as fh:
            raw_idx = _read_shard_index(fh, info.st_size, idx_bytes, meta)
            return _read_shard_entry(fh, info.st_size, raw_idx, flat)
    shard_cache._evict_if_needed()
    fh = shard_cache._stack.enter_context(shard_path.open("rb"))
    raw_idx = _read_shard_index(fh, info.st_size, idx_bytes, meta)
    entry = _CachedShard(path=shard_path, fh=fh, size=info.st_size, raw_idx=raw_idx)
    shard_cache._entries[shard_idx] = entry
    shard_cache._open_order[shard_idx] = entry
    return _read_shard_entry(fh, info.st_size, raw_idx, flat)


def region_version(directory: Path, meta: ArrayMeta, start, stop) -> tuple:
    """Include changed, added and removed chunks in the preview cache key."""
    versions = []
    seen_shards: set[tuple[int, ...]] = set()
    for index in _indices(meta, start, stop):
        if meta.shard_shape is not None:
            shard_idx, _ = _shard_coords(meta, index)
            if shard_idx in seen_shards:
                continue
            seen_shards.add(shard_idx)
            path = _chunk_path(directory, shard_idx, meta.separator, prefix_c=meta.prefix_c)
        else:
            path = _chunk_path(directory, index, meta.separator, prefix_c=meta.prefix_c)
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
    decoders = [] if meta.zarr_format == 3 else _decoders(meta, dtype, size)
    values = np.full(shape, meta.fill_value if meta.fill_value is not None else 0, dtype=dtype)
    present = np.zeros(shape, dtype=bool)
    shard_ctx = _ShardCache() if meta.shard_shape is not None else contextlib.nullcontext(None)
    with shard_ctx as shard_cache:
        for index in _indices(meta, start, stop):
            chunk_start = tuple(i * c for i, c in zip(index, meta.chunks))
            chunk_stop = tuple(min(s, c * (i + 1)) for s, c, i in zip(meta.shape, meta.chunks, index))
            overlap_start = tuple(max(chunk_start[a], start[a]) for a in range(len(start)))
            overlap_stop = tuple(min(chunk_stop[a], stop[a]) for a in range(len(stop)))
            if any(lo >= hi for lo, hi in zip(overlap_start, overlap_stop)):
                continue
            if meta.shard_shape is not None:
                raw_chunk = _read_sharded_chunk(directory, meta, index, shard_cache=shard_cache)
                if raw_chunk is None:
                    continue
                data: Any = raw_chunk
            else:
                chunk_path = _chunk_path(directory, index, meta.separator, prefix_c=meta.prefix_c)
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
            if meta.zarr_format == 3:
                try:
                    data = _decode_v3(meta.v3_codecs, data, size)
                except ZarrError:
                    raise
                except Exception as exc:
                    raise ZarrError("invalid encoded Zarr v3 chunk") from exc
            else:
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
            target_slice = tuple(
                slice(overlap_start[a] - start[a], overlap_stop[a] - start[a]) for a in range(len(start))
            )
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
        (
            item.name
            for item in Path(root).iterdir()
            if item.is_dir() and ((item / ".zarray").is_file() != (item / "zarr.json").is_file())
        ),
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
