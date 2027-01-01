"""Stage immutable OME-Zarr v2/v3 objects through the native ZarrCache session."""

from __future__ import annotations

import ctypes as ct
import hashlib
import ipaddress
import json
import math
import os
import re
import socket
import tempfile
import weakref
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import unquote, urljoin, urlsplit
from urllib.request import (
    HTTPDefaultErrorHandler,
    HTTPHandler,
    HTTPSHandler,
    OpenerDirector,
)

from . import workflow

_SZ_NO_MEMORY = -3
_SZ_NOT_FOUND = -5
_SZ_TAMPERED = -6
_SZ_UNSUPPORTED = -7

_VESUVIUS_S3_PREFIX = "s3://vesuvius-challenge-open-data/"
_VESUVIUS_HTTPS_PREFIX = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
_HF_HTTPS_PREFIX = "https://huggingface.co/datasets/"
_SAFE_SEG_RE = re.compile(r"^[A-Za-z0-9._-]{1,255}$")
_LOOPBACK_HTTP_RE = re.compile(r"^http://127\.0\.0\.1:([1-9][0-9]{0,4})(?:/(.*))?$")
_MAX_REDIRECTS = 5
_REDIRECT_CODES = frozenset({301, 302, 303, 307, 308})


def _validate_safe_path(path: str, label: str) -> None:
    if len(path) > 2048:
        raise ValueError(f"invalid {label} path")
    if not path:
        return
    for part in path.split("/"):
        if not part or part in (".", "..") or not _SAFE_SEG_RE.fullmatch(part):
            raise ValueError(f"invalid {label} path segment")


def _validate_remote_url(source: str) -> str:
    raw = source.rstrip("/")
    if any(c in "?#@" or c.isspace() or ord(c) < 32 or ord(c) == 127 for c in raw):
        raise ValueError(
            "remote Zarr URL must not contain credentials, query, fragment, or control characters"
        )
    if raw.startswith(_VESUVIUS_S3_PREFIX):
        tail = raw[len(_VESUVIUS_S3_PREFIX) :]
        if not tail:
            raise ValueError("invalid array object path")
        _validate_safe_path(tail, "S3 object")
        return _VESUVIUS_HTTPS_PREFIX + tail
    if raw.startswith(_VESUVIUS_HTTPS_PREFIX):
        tail = raw[len(_VESUVIUS_HTTPS_PREFIX) :]
        if not tail:
            raise ValueError("invalid array object path")
        _validate_safe_path(tail, "S3 object")
        return raw
    if raw.startswith(_HF_HTTPS_PREFIX):
        tail = raw[len(_HF_HTTPS_PREFIX) :]
        if not tail:
            raise ValueError("invalid HuggingFace Zarr URL")
        _validate_safe_path(tail, "HuggingFace Zarr URL")
        parts = tail.split("/")
        if len(parts) < 5 or parts[2] != "resolve":
            raise ValueError(
                "HuggingFace Zarr URL must follow "
                "https://huggingface.co/datasets/<owner>/<repo>/resolve/<rev>/<path>"
            )
        return raw
    if os.environ.get("WF_TEST_ALLOW_LOOPBACK_HTTP") == "1":
        m = _LOOPBACK_HTTP_RE.fullmatch(raw)
        if m:
            port = int(m.group(1))
            if 1 <= port <= 65535:
                tail = m.group(2) or ""
                _validate_safe_path(tail, "remote Zarr URL")
                return raw
    raise ValueError(
        "remote Zarr URL must target Vesuvius S3 or HuggingFace datasets /resolve/"
    )


def _resolve_public_host(host: str, port: int = 443) -> None:
    try:
        addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror:
        raise ValueError("remote Zarr host is unavailable") from None
    if not addresses or any(
        not ipaddress.ip_address(row[4][0].split("%", 1)[0]).is_global
        for row in addresses
    ):
        raise ValueError("private remote Zarr network destination")


def _validate_fetch_url(
    url: str, *, is_redirect: bool = False, allow_loopback: bool = False
) -> bool:
    if any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url):
        raise ValueError("unsafe remote Zarr URL")
    if allow_loopback and not is_redirect:
        m = _LOOPBACK_HTTP_RE.fullmatch(url)
        if m:
            port = int(m.group(1))
            if 1 <= port <= 65535:
                _validate_safe_path(m.group(2) or "", "remote Zarr URL")
                return True
    p = urlsplit(url)
    path = unquote(p.path, errors="strict") if is_redirect else p.path
    host = p.hostname or ""
    if (
        p.scheme != "https"
        or not host
        or p.username is not None
        or p.password is not None
        or p.port not in (None, 443)
        or p.fragment
        or (p.query and not is_redirect)
        or "%" in path
        or "\\" in path
        or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in path)
        or any(part in (".", "..") for part in path.split("/"))
    ):
        raise ValueError("unsafe remote Zarr URL")
    _resolve_public_host(host, 443)
    return False


def _build_remote_opener(*, allow_http: bool = False) -> OpenerDirector:
    opener = OpenerDirector()
    opener.add_handler(HTTPSHandler())
    if allow_http:
        opener.add_handler(HTTPHandler())
    opener.add_handler(HTTPDefaultErrorHandler())
    return opener


def _open_remote_url(url: str, *, timeout: float = 30.0):
    allow_loopback = os.environ.get("WF_TEST_ALLOW_LOOPBACK_HTTP") == "1"
    current = url
    for hop in range(_MAX_REDIRECTS + 1):
        is_loopback = _validate_fetch_url(
            current, is_redirect=(hop > 0), allow_loopback=allow_loopback
        )
        opener = _build_remote_opener(allow_http=is_loopback)
        try:
            response = opener.open(current, timeout=timeout)
        except HTTPError as exc:
            if exc.code in _REDIRECT_CODES:
                location = exc.headers.get("Location") if exc.headers else None
                exc.close()
                if not location:
                    raise ValueError(
                        "remote Zarr redirect has no destination"
                    ) from None
                current = urljoin(current, location)
                continue
            raise
        status = getattr(response, "status", None)
        if status in _REDIRECT_CODES:
            headers = getattr(response, "headers", None)
            location = headers.get("Location") if headers else None
            response.close()
            if not location:
                raise ValueError("remote Zarr redirect has no destination")
            current = urljoin(current, location)
            continue
        return response
    raise ValueError("remote Zarr redirect limit exceeded")


def _zarr_v3_dtype(np, name: str):
    mapping = {
        "bool": np.dtype("bool"),
        "int8": np.dtype("i1"),
        "int16": np.dtype("i2"),
        "int32": np.dtype("i4"),
        "int64": np.dtype("i8"),
        "uint8": np.dtype("u1"),
        "uint16": np.dtype("u2"),
        "uint32": np.dtype("u4"),
        "uint64": np.dtype("u8"),
        "float16": np.dtype("f2"),
        "float32": np.dtype("f4"),
        "float64": np.dtype("f8"),
    }
    if name not in mapping:
        raise ValueError(f"Unsupported Zarr v3 data_type: {name}")
    return mapping[name]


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
            _validate_remote_url(source)
            if self.remote
            else str(Path(source).resolve(strict=True))
        )
        if self.remote:
            self.root = (
                Path(cache) / "zarr" / hashlib.sha256(self.source.encode()).hexdigest()
            )
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        else:
            self.root = Path(self.source)
        self.metadata = {}
        self._group_meta_name, attrs = self._load_group_metadata()
        if self._group_meta_name == "zarr.json":
            if attrs.get("zarr_format") != 3 or attrs.get("node_type") != "group":
                raise ValueError("Expected a Zarr v3 OME group")
            gattrs = attrs.get("attributes", {})
            ome = gattrs.get("ome")
            if isinstance(ome, dict) and "multiscales" in ome:
                scales = ome.get("multiscales", [])
            else:
                scales = gattrs.get("multiscales", [])
        else:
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
            b"auto",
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
                or (
                    "missing cached CT chunk"
                    if self.remote
                    else "missing local CT chunk"
                )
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
            self.format = info.get("format", "v2")
            local_root = Path(info["local_root"])
            if self.format == "v3":
                zarr_json_path = local_root / "zarr.json"
                if zarr_json_path.stat().st_size > 1 << 20:
                    raise ValueError("Zarr metadata too large")
                header = json.loads(zarr_json_path.read_bytes())
                if header.get("zarr_format") != 3 or header.get("node_type") != "array":
                    raise ValueError("Expected a Zarr v3 array")
                self.shape = _shape(info["shape"])
                self.chunks = _shape(info["chunks"])
                self.dtype = _zarr_v3_dtype(np, header["data_type"])
                self.separator = info["separator"]
                if self.separator not in ("/", "."):
                    raise ValueError("Expected a valid Zarr v3 chunk separator")
                self.metadata[self.name + "/zarr.json"] = info["metadata_sha256"]
            else:
                zarray_path = local_root / ".zarray"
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
            except (ValueError, MemoryError, OSError, KeyError):
                self._closed_pins = {}
                self._closed_stats = {}
            self._session = None
        if self._finalizer is not None:
            self._finalizer()
            self._finalizer = None

    def _query_info(self) -> dict:
        if self._session is None or self._lib is None:
            raise ValueError("Volume session is closed")
        out_json = ct.c_void_p()
        err = ct.c_void_p()
        rc = self._lib.sz_zarr_info_v1(self._session, ct.byref(out_json), ct.byref(err))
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

    def _get_group_meta(self, name: str, *, refresh=False):
        path = self.root / name
        if not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("Zarr path escapes its source")
        pin = self.root / (".pin-" + hashlib.sha256(name.encode()).hexdigest())
        if (
            self.remote
            and path.is_file()
            and (pin.exists() or pin.is_symlink())
            and (not pin.is_file() or _hash(path) != pin.read_text())
        ):
            raise ValueError("cached CT object changed")
        if self.remote and not self.offline and (refresh or not path.exists()):
            path.parent.mkdir(parents=True, exist_ok=True)
            limit = 1 << 20
            with (
                _open_remote_url(self.source + "/" + name, timeout=30) as response,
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

    def _load_group_metadata(self):
        if (self.root / "zarr.json").is_file():
            candidates = ("zarr.json",)
        elif (self.root / ".zattrs").is_file():
            candidates = (".zattrs",)
        elif self.remote and not self.offline:
            candidates = (".zattrs", "zarr.json")
        else:
            candidates = (".zattrs", "zarr.json")
        last_exc: Exception | None = None
        for idx, name in enumerate(candidates):
            try:
                path = self._get_group_meta(name, refresh=True)
                if path.stat().st_size > 1 << 20:
                    raise ValueError("Zarr metadata too large")
                data = path.read_bytes()
                self.metadata[name] = hashlib.sha256(data).hexdigest()
                return name, json.loads(data)
            except HTTPError as exc:
                last_exc = exc
                if exc.code == 404 and idx + 1 < len(candidates):
                    continue
                raise
            except FileNotFoundError as exc:
                last_exc = exc
                if idx + 1 < len(candidates):
                    continue
                raise
        assert last_exc is not None
        raise last_exc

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
                or (
                    "missing cached CT chunk"
                    if self.remote
                    else "missing local CT chunk"
                )
            )
        if rc == _SZ_TAMPERED:
            raise ValueError(msg or "cached CT object changed")
        if rc:
            raise ValueError("Cannot decode native CT crop")
        return data.astype(self.dtype.newbyteorder("="), copy=False)

    def confirm(self):
        if self._session is None or self._lib is None:
            raise ValueError("Volume session is closed")
        if (
            _hash(self._get_group_meta(self._group_meta_name, refresh=True))
            != self.metadata[self._group_meta_name]
        ):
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
