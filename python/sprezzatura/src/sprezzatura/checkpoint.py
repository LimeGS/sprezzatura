"""Typed host bindings for leased scientific checkpoint generations."""

from __future__ import annotations

import ctypes as ct
import math
import os
from contextlib import ExitStack
from functools import cache
from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import BadZipFile, ZipFile

import numpy as np
from numpy.typing import NDArray

from ._engine import library, session

_Size = ct.c_size_t
_Double = ct.c_double
_Int = ct.c_int
_Data = ct.c_void_p
_Name = ct.c_char_p
_Error = ct.POINTER(ct.c_char)
_Axes = _Size * 3
_Encoded = tuple[NDArray[np.float32] | NDArray[np.float64], float, NDArray[np.uint8]]


class _Chunk(ct.Structure):
    _fields_ = [
        ("shape", _Axes),
        ("count", _Size),
        ("delta", _Data),
        ("width", _Size),
        ("offset", _Double),
        ("observed", _Data),
        ("mask_bytes", _Size),
    ]


@cache
def _bind(lib: ct.CDLL) -> ct.CDLL:
    chunk = ct.POINTER(_Chunk)
    axes = ct.POINTER(_Size)
    signatures: dict[str, list[Any]] = {
        "encode": [
            _Data,
            _Data,
            _Size,
            _Data,
            ct.POINTER(_Double),
            ct.POINTER(_Double),
            ct.POINTER(_Int),
        ],
        "preview": [_Data, _Data, _Size, _Data],
        "pack": [_Data, _Size, _Data, _Size],
        "validate": [chunk],
        "box": [chunk, axes, axes, axes, _Data, _Size, _Int],
        "gather": [chunk, _Data, _Data, _Size, _Data, _Size],
        "open": [_Name, _Int, ct.POINTER(_Data)],
        "check": [_Data],
        "admit": [_Data, ct.c_uint64, ct.POINTER(ct.c_uint64), ct.c_uint64],
        "read": [
            _Data,
            _Name,
            _Name,
            ct.POINTER(_Size),
            ct.POINTER(_Data),
            ct.POINTER(_Size),
        ],
        "write": [_Data, _Name, _Name, _Size],
        "correction": [_Data, _Name, _Size, _Error],
        "publish": [_Data, _Name, _Size, _Name, _Name, _Size],
        "retire": [_Data, _Name, _Name, _Size],
    }
    for name, args in signatures.items():
        function = getattr(lib, f"wf_checkpoint_{name}_v1")
        function.argtypes = [*args, _Error]
        function.restype = _Int
    for function in (lib.wf_checkpoint_free_v1, lib.wf_checkpoint_close_v1):
        function.argtypes = [_Data]
        function.restype = None
    return lib


def _name(value: str) -> bytes:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ValueError("invalid checkpoint member or digest")
    return value.encode("ascii")


def _array(value: NDArray[Any], *dtypes: type) -> int:
    if (
        value.dtype not in tuple(np.dtype(t) for t in dtypes)
        or not value.flags.c_contiguous
        or not value.flags.aligned
    ):
        raise ValueError("invalid native checkpoint buffer")
    return value.ctypes.data


def _chunk(value: _Encoded) -> _Chunk:
    delta, offset, mask = value
    if delta.ndim != 3 or mask.ndim != 1:
        raise ValueError("invalid checkpoint geometry")
    return _Chunk(
        _Axes(*delta.shape),
        delta.size,
        _array(delta, np.float32, np.float64),
        delta.itemsize,
        offset,
        _array(mask, np.uint8),
        mask.size,
    )


def _inputs(
    values: NDArray[np.float64], exact: NDArray[np.bool_] | None
) -> tuple[NDArray[np.float64], NDArray[np.bool_] | None]:
    values = np.require(values, np.float64, ["C", "A"])
    if exact is not None:
        if exact.dtype != np.bool_ or exact.shape != values.shape:
            raise ValueError("exact_mask must be a matching boolean array")
        exact = np.require(exact, np.bool_, ["C", "A"])
    return values, exact


def _check(status: int, error: bytes, budget_error: type[Exception]) -> None:
    if not status:
        return
    message = error.decode(errors="replace")
    if status < 0:
        raise OSError(-status, message)
    if status == 1:
        raise ValueError(message)
    if status == 2:
        raise budget_error(message)
    raise RuntimeError(message)


def _chunk_arrays(raw: bytes, shape: tuple[int, int, int]) -> _Encoded:
    from .prepared import _array_header

    if len(shape) != 3 or any(type(n) is not int or n < 1 for n in shape):
        raise ValueError("invalid checkpoint chunk shape")
    count = math.prod(shape)
    mask = (count + 7) // 8
    specs = {
        "delta.npy": ((shape,), (np.float32, np.float64), count * 8),
        "offset.npy": (((),), (np.float64,), 8),
        "observed.npy": (((0,), (mask,)), (np.uint8,), mask),
    }
    arrays = {}
    try:
        with ZipFile(BytesIO(raw)) as archive:
            if len(archive.infolist()) != 3 or set(archive.namelist()) != specs.keys():
                raise ValueError("checkpoint NPZ members differ")
            for info in archive.infolist():
                shapes, types, limit = specs[info.filename]
                if info.file_size > limit + 10016 or info.flag_bits & 1:
                    raise ValueError("oversized or encrypted checkpoint member")
                with archive.open(info) as stream:
                    dims, fortran, dtype = _array_header(
                        stream, info.file_size, "checkpoint"
                    )
                    if dims not in shapes or dtype not in types:
                        raise ValueError("checkpoint array shape/dtype differs")
                    arrays[info.filename] = np.frombuffer(stream.read(), dtype).reshape(
                        dims, order="F" if fortran else "C"
                    )
    except (BadZipFile, EOFError, OSError, RuntimeError) as exc:
        raise ValueError("invalid checkpoint NPZ") from exc
    delta = np.require(arrays["delta.npy"], requirements=["C", "A"])
    return delta, float(arrays["offset.npy"]), arrays["observed.npy"]


def decode_chunk(raw: bytes, shape: tuple[int, int, int]) -> _Encoded:
    """Decode a hash-verified NPZ under the caller's shared read lease."""
    value = _chunk_arrays(raw, shape)
    error = ct.create_string_buffer(256)
    status = _bind(library()).wf_checkpoint_validate_v1(ct.byref(_chunk(value)), error)
    _check(status, error.value, RuntimeError)
    return value


class Writer:
    """One exclusive native lease. Python supplies JSON, NPY and NPZ containers."""

    def __init__(
        self,
        path: Path,
        resume: bool,
        budget_error: type[Exception],
        engine_digest: str | None = None,
    ) -> None:
        root = os.fsencode(path)
        if b"\x00" in root:
            raise ValueError("invalid checkpoint root")
        self._handle = _Data()
        self._budget_error = budget_error
        # Initialization and extension may run outside solve_blocks. Keep
        # the host library pinned until all readers and the flush have joined.
        with ExitStack() as lifetime:
            if engine_digest is not None:
                lifetime.enter_context(session(engine_digest))
            self._lib = _bind(library())
            self._call("open", root, int(resume), ct.byref(self._handle))
            self._lifetime = lifetime.pop_all()

    def _call(self, name: str, *args: Any) -> None:
        if (
            name in ("write", "correction", "publish", "retire")
            and self._lib is not library()
        ):
            raise RuntimeError("checkpoint host engine changed during writer lease")
        error = ct.create_string_buffer(256)
        status = getattr(self._lib, f"wf_checkpoint_{name}_v1")(*args, error)
        _check(status, error.value, self._budget_error)

    def close(self) -> None:
        if self._handle.value:
            self._lib.wf_checkpoint_close_v1(self._handle)
            self._handle = _Data()
            self._lifetime.close()

    def __del__(self) -> None:
        if getattr(self, "_handle", None):
            self.close()

    def check(self) -> None:
        self._call("check", self._handle)

    def admit(self, additional: int, cap: int | None, reserve: int) -> None:
        if not 0 <= additional < 2**64 or not 0 <= reserve < 2**64:
            raise self._budget_error("field checkpoint exceeds storage bounds")
        limit = None if cap is None else ct.c_uint64(min(cap, 2**64 - 1))
        self._call("admit", self._handle, additional, limit, reserve)

    def read(
        self, name: str, digest: str | None = None, size: int | None = None
    ) -> bytes:
        raw = _Data()
        length = _Size()
        if size is not None and not 0 <= size < 2 ** (8 * ct.sizeof(_Size)):
            raise ValueError("invalid checkpoint payload size")
        try:
            self._call(
                "read",
                self._handle,
                _name(name),
                None if digest is None else _name(digest),
                None if size is None else _Size(size),
                ct.byref(raw),
                ct.byref(length),
            )
            return ct.string_at(raw, length.value)
        finally:
            if raw.value:
                self._lib.wf_checkpoint_free_v1(raw)

    def write(self, name: str, raw: bytes) -> None:
        self._call("write", self._handle, _name(name), raw, len(raw))

    def correction(self, raw: bytes) -> str:
        digest = ct.create_string_buffer(65)
        self._call("correction", self._handle, raw, len(raw), digest)
        return "COARSE_CORRECTION." + digest.value.decode() + ".npy"

    def publish(self, metadata: bytes, payload: tuple[str, bytes] | None) -> None:
        name, data = (
            (None, None) if payload is None else (_name(payload[0]), payload[1])
        )
        self._call(
            "publish",
            self._handle,
            metadata,
            len(metadata),
            name,
            data,
            0 if data is None else len(data),
        )

    def retire(self, name: str, digest: str, size: int) -> None:
        self._call("retire", self._handle, _name(name), _name(digest), size)

    def encode(
        self, values: NDArray[np.float64], exact: NDArray[np.bool_] | None
    ) -> tuple[NDArray[np.float32] | NDArray[np.float64], float, float]:
        values, exact = _inputs(values, exact)
        delta = np.empty(values.shape, np.float32)
        offset, maximum, lossless = _Double(), _Double(), _Int()
        self._call(
            "encode",
            values.ctypes.data,
            None if exact is None else exact.ctypes.data,
            values.size,
            delta.ctypes.data,
            ct.byref(offset),
            ct.byref(maximum),
            ct.byref(lossless),
        )
        return values if lossless.value else delta, offset.value, maximum.value

    def preview(
        self, values: NDArray[np.float64], exact: NDArray[np.bool_] | None
    ) -> NDArray[np.float64]:
        values, exact = _inputs(values, exact)
        output = np.empty(values.shape, np.float64)
        self._call(
            "preview",
            values.ctypes.data,
            None if exact is None else exact.ctypes.data,
            values.size,
            output.ctypes.data,
        )
        return output

    def pack(self, observed: NDArray[np.bool_]) -> NDArray[np.uint8]:
        observed = np.require(observed, np.bool_, ["C", "A"])
        data = np.empty((observed.size + 7) // 8, np.uint8)
        self._call(
            "pack", observed.ctypes.data, observed.size, data.ctypes.data, data.size
        )
        return data

    def validate(self, value: _Encoded) -> _Encoded:
        delta, offset, mask = value
        arrays = np.require(delta, requirements=["C", "A"]), offset, mask
        self._call("validate", ct.byref(_chunk(arrays)))
        return arrays

    def box(
        self,
        value: _Encoded,
        origin: tuple[int, int, int],
        low: NDArray[np.integer],
        output: NDArray[Any],
        observed: bool,
    ) -> None:
        if (
            not output.flags.writeable
            or output.ndim != 3
            or len(origin) != 3
            or len(low) != 3
        ):
            raise ValueError("invalid checkpoint destination")
        self._call(
            "box",
            ct.byref(_chunk(value)),
            _Axes(*origin),
            _Axes(*low),
            _Axes(*output.shape),
            _array(output, np.bool_ if observed else np.float64),
            output.size,
            int(observed),
        )

    def gather(
        self,
        value: _Encoded,
        local: NDArray[np.int64],
        order: NDArray[np.int64],
        result: NDArray[np.float64],
    ) -> None:
        if not result.flags.writeable or local.size != order.size:
            raise ValueError("invalid checkpoint gather plan")
        self._call(
            "gather",
            ct.byref(_chunk(value)),
            _array(local, np.int64),
            _array(order, np.int64),
            local.size,
            _array(result, np.float64),
            result.size,
        )
