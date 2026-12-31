"""Stage immutable OME-Zarr v2 objects through the native ZarrCache session."""

from __future__ import annotations

import ctypes as ct
import hashlib
import json
import math
import os
import re
import tempfile
import weakref
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

from . import workflow

_SZ_NO_MEMORY = -3
_SZ_NOT_FOUND = -5
_SZ_TAMPERED = -6
_SZ_UNSUPPORTED = -7


def _hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _shape(values):
    if len(values) != 3 or any(
        type(n) is not int or not 0 < n <= 2**31 - 1 for n in values
    ):
        raise ValueError("Expected three positive ZYX dimensions")
    return tuple(values)


def _bind_zarr_abi(lib):
    lib.sz_zarr_open_v1.argtypes = [
        ct.c_char_p,
        ct.c_char_p,
        ct.c_char_p,
        ct.c_int,
        ct.c_char_p,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(ct.c_void_p),
    ]
    lib.sz_zarr_open_v1.restype = ct.c_int

    lib.sz_zarr_info_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(ct.c_void_p),
    ]
    lib.sz_zarr_info_v1.restype = ct.c_int

    lib.sz_zarr_crop_f64_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(ct.c_size_t),
        ct.POINTER(ct.c_double),
        ct.c_size_t,
        ct.POINTER(ct.c_void_p),
    ]
    lib.sz_zarr_crop_f64_v1.restype = ct.c_int

    lib.sz_zarr_verify_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(ct.c_void_p),
    ]
    lib.sz_zarr_verify_v1.restype = ct.c_int

    lib.sz_zarr_close_v1.argtypes = [ct.c_void_p]
    lib.sz_zarr_close_v1.restype = None


def _take_c_str(lib, ptr: ct.c_void_p) -> str | None:
    if not ptr.value:
        return None
    try:
        return ct.string_at(ptr.value).decode()
    finally:
        lib.sz_free_v1(ptr)


def _close_handle(lib, handle_val: int) -> None:
    if handle_val:
        lib.sz_zarr_close_v1(ct.c_void_p(handle_val))


class Volume:
    """One private read session backed by native ZarrCache and ArrayReader."""

    def __init__(self, source, level, cache, offline):
        import numpy as np

        self._lib = None
        self._session = None
        self._finalizer = None
        self._closed_pins: dict[str, str] = {}
        self._closed_stats: dict[str, object] = {}

        url = urlsplit(source)
        self.remote = bool(url.scheme)
        self.offline = offline
        self.source = (
            source.rstrip("/")
            if self.remote
            else str(Path(source).resolve(strict=True))
        )
        if url.scheme == "s3":
            if not re.fullmatch(r"[a-z0-9][a-z0-9.-]+", url.netloc):
                raise ValueError("Invalid public bucket")
            self.source = f"https://{url.netloc}.s3.amazonaws.com{url.path}".rstrip("/")
        if self.remote:
            self.root = (
                Path(cache) / "zarr" / hashlib.sha256(self.source.encode()).hexdigest()
            )
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        else:
            self.root = Path(self.source)
        self.metadata = {}
        attrs = self._metadata_zattrs()
        scales = attrs.get("multiscales", [])
        if (
            len(scales) != 1
            or type(level) is not int
            or level < 0
            or level >= len(scales[0]["datasets"])
        ):
            raise ValueError("Expected one OME image and a valid level")
        scale = scales[0]
        if [(a["name"], a["unit"]) for a in scale["axes"]] != [
            (axis, "micrometer") for axis in "zyx"
        ]:
            raise ValueError("Expected OME ZYX micrometer axes")
        dataset = scale["datasets"][level]
        self.name = dataset["path"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+(?:/[a-zA-Z0-9_-]+)*", self.name):
            raise ValueError("Invalid OME level path")
        transforms = dataset["coordinateTransformations"]
        if scale.get("coordinateTransformations") or [
            t["type"] for t in transforms
        ] not in (["scale"], ["scale", "translation"]):
            raise ValueError("Unsupported OME coordinate transformation")
        self.spacing_xyz = transforms[0]["scale"][::-1]
        self.origin_xyz = (
            transforms[1]["translation"][::-1]
            if len(transforms) > 1
            else [0.0, 0.0, 0.0]
        )
        if len(self.spacing_xyz) != 3 or len(self.origin_xyz) != 3:
            raise ValueError("Expected three OME axes")

        lib = workflow._library()
        _bind_zarr_abi(lib)
        self._lib = lib

        level_source = (
            (self.source + "/" + self.name).encode()
            if self.remote
            else os.fsencode(self.root / self.name)
        )
        cache_dir = os.fsencode(self.root) if self.remote else None
        session = ct.c_void_p()
        err = ct.c_void_p()
        rc = lib.sz_zarr_open_v1(
            level_source,
            cache_dir,
            b"v2",
            0 if self.offline else 1,
            None,
            ct.byref(session),
            ct.byref(err),
        )
        msg = _take_c_str(lib, err)
        if rc == _SZ_NO_MEMORY:
            raise MemoryError(msg or "Native Zarr session allocation failed")
        if rc == _SZ_NOT_FOUND:
            raise FileNotFoundError(
                msg
                or ("missing cached CT chunk" if self.remote else "missing local CT chunk")
            )
        if rc == _SZ_TAMPERED:
            raise ValueError(msg or "cached CT object changed")
        if rc == _SZ_UNSUPPORTED:
            raise RuntimeError(
                msg
                or "online Zarr streaming requires the optional libcurl build (WF_CURL=ON)"
            )
        if rc != 0 or not session.value:
            raise ValueError(msg or "Cannot open native Zarr session")

        self._session = session
        self._finalizer = weakref.finalize(self, _close_handle, lib, session.value)
        try:
            info = self._query_info()
            zarray_path = Path(info["local_root"]) / ".zarray"
            if zarray_path.stat().st_size > 1 << 20:
                raise ValueError("Zarr metadata too large")
            header = json.loads(zarray_path.read_bytes())
            self.shape = _shape(header["shape"])
            self.chunks = _shape(header["chunks"])
            self.dtype = np.dtype(header["dtype"])
            self.separator = header.get("dimension_separator", ".")
            if header["zarr_format"] != 2 or self.separator not in ("/", "."):
                raise ValueError("Expected a Zarr v2 array")
            self.metadata[self.name + "/.zarray"] = info["metadata_sha256"]
            self.identity = {
                "source": self.source,
                "level": level,
                "metadata_sha256": self.metadata,
                "decoder_sha256": workflow.identity(),
            }
        except Exception:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc, _tb):
        self.close()
        return False

    def close(self) -> None:
        """Deterministically close the native ZarrCache and ArrayReader handle."""
        if self._session is not None:
            try:
                info = self._query_info()
                self._closed_pins = {
                    f"{self.name}/{k}": v for k, v in info["chunks_sha256"].items()
                }
                self._closed_stats = {
                    "local_root": info["local_root"],
                    "metadata_sha256": info["metadata_sha256"],
                    "chunks_hit": info["chunks_hit"],
                    "chunks_downloaded": info["chunks_downloaded"],
                    "chunks_absent": info["chunks_absent"],
                    "bytes_downloaded": info["bytes_downloaded"],
                }
            except Exception:
                pass
            self._session = None
        if self._finalizer is not None:
            self._finalizer()
            self._finalizer = None

    def _query_info(self) -> dict:
        if self._session is None or self._lib is None:
            raise ValueError("Volume session is closed")
        out_json = ct.c_void_p()
        err = ct.c_void_p()
        rc = self._lib.sz_zarr_info_v1(
            self._session, ct.byref(out_json), ct.byref(err)
        )
        msg = _take_c_str(self._lib, err)
        raw = _take_c_str(self._lib, out_json)
        if rc == _SZ_NO_MEMORY:
            raise MemoryError(msg or "Native Zarr info allocation failed")
        if rc != 0 or raw is None:
            raise ValueError(msg or "Cannot query native Zarr session")
        return json.loads(raw)

    @property
    def pins(self) -> dict[str, str]:
        if self._session is None:
            return dict(self._closed_pins)
        info = self._query_info()
        return {f"{self.name}/{k}": v for k, v in info["chunks_sha256"].items()}

    @property
    def stats(self) -> dict[str, object]:
        if self._session is None:
            return dict(self._closed_stats)
        info = self._query_info()
        return {
            "local_root": info["local_root"],
            "metadata_sha256": info["metadata_sha256"],
            "chunks_hit": info["chunks_hit"],
            "chunks_downloaded": info["chunks_downloaded"],
            "chunks_absent": info["chunks_absent"],
            "bytes_downloaded": info["bytes_downloaded"],
        }

    def _get_zattrs(self, *, refresh=False):
        name = ".zattrs"
        path = self.root / name
        if not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("Zarr path escapes its source")
        pin = self.root / (".pin-" + hashlib.sha256(name.encode()).hexdigest())
        if (
            self.remote
            and path.is_file()
            and (not pin.is_file() or _hash(path) != pin.read_text())
        ):
            raise ValueError("cached CT object changed")
        if self.remote and not self.offline and (refresh or not path.exists()):
            path.parent.mkdir(parents=True, exist_ok=True)
            limit = 1 << 20
            with (
                urlopen(self.source + "/" + name, timeout=30) as response,
                tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as dst,
            ):
                tmp = Path(dst.name)
                try:
                    while block := response.read(1 << 20):
                        limit -= len(block)
                        if limit < 0:
                            raise ValueError("Zarr object too large")
                        dst.write(block)
                    dst.close()
                    if refresh and path.is_file() and _hash(path) != _hash(tmp):
                        raise ValueError("Remote CT metadata changed")
                    digest = _hash(tmp)
                    if pin.exists():
                        if pin.read_text() != digest:
                            raise ValueError("remote CT object changed")
                    else:
                        with pin.open("x") as file:
                            file.write(digest)
                    os.replace(tmp, path)
                finally:
                    tmp.unlink(missing_ok=True)
        if not path.is_file():
            raise FileNotFoundError(
                "missing cached CT chunk" if self.remote else "missing local CT chunk"
            )
        return path

    def _metadata_zattrs(self):
        path = self._get_zattrs(refresh=True)
        if path.stat().st_size > 1 << 20:
            raise ValueError("Zarr metadata too large")
        data = path.read_bytes()
        self.metadata[".zattrs"] = hashlib.sha256(data).hexdigest()
        return json.loads(data)

    def read(self, lo, hi):
        import numpy as np

        if self._session is None or self._lib is None:
            raise ValueError("Volume session is closed")
        shape = tuple(int(b) - int(a) for a, b in zip(lo, hi, strict=True))
        if len(shape) != 3 or any(
            not 0 <= a < b <= n for a, b, n in zip(lo, hi, self.shape, strict=True)
        ):
            raise ValueError("Invalid crop")
        bounds = ct.c_size_t * 3
        data = np.empty(shape, dtype=np.float64)
        err = ct.c_void_p()
        rc = self._lib.sz_zarr_crop_f64_v1(
            self._session,
            bounds(*lo),
            bounds(*hi),
            data.ctypes.data_as(ct.POINTER(ct.c_double)),
            math.prod(shape),
            ct.byref(err),
        )
        msg = _take_c_str(self._lib, err)
        if rc == _SZ_NO_MEMORY:
            raise MemoryError("Native crop allocation failed")
        if rc == _SZ_NOT_FOUND:
            raise FileNotFoundError(
                msg
                or ("missing cached CT chunk" if self.remote else "missing local CT chunk")
            )
        if rc == _SZ_TAMPERED:
            raise ValueError(msg or "cached CT object changed")
        if rc:
            raise ValueError("Cannot decode native CT crop")
        return data.astype(self.dtype.newbyteorder("="), copy=False)

    def confirm(self):
        if self._session is None or self._lib is None:
            raise ValueError("Volume session is closed")
        if _hash(self._get_zattrs(refresh=True)) != self.metadata[".zattrs"]:
            raise ValueError("source metadata changed")
        err = ct.c_void_p()
        rc = self._lib.sz_zarr_verify_v1(self._session, ct.byref(err))
        msg = _take_c_str(self._lib, err)
        if rc == _SZ_NO_MEMORY:
            raise MemoryError(msg or "Native verification allocation failed")
        if rc != 0:
            raise ValueError(msg or "source chunk changed")
        if workflow.identity() != self.identity["decoder_sha256"]:
            raise ValueError("native reader changed")
